"""Phase-0 Gate 2 (P0-G2): does E5's confidence sampling starve some classes, and are its consistency terms dead?
(NOTES.md N32)

    python -m src.gate2_e5_audit --data $DATA --out $OUT [--passes 5] [--grad-batches 10] [--workers 2] [--smoke]

Nothing is trained (no optimizer step anywhere). Inputs: the training split with E5's Fo-Mixup masks
(`data_cache/fomixup_masks.pt`), best.pt of E5 s0-2, E3 s0-2 and E6 s0, and the per-class results
(`per_class.csv`) of E3, E5, E6. GPU recommended. Pass rules fixed in N32 before any result was seen.

G2.1  Retention r_c. For each seed s and each of K passes: one shuffled epoch of the exact E5 training pipeline
      (training augmentation, batch 128, same-class partner, OHEM mask from the image's 3 stored clusters, Fo-Mixup
      with p ~ N(1, 0.1^2) conjugate-symmetric, src/fomixup.py). For every batch the mixed images x_t are scored
      twice, with no gradient and in eval mode: by E5 seed s on BN-B, exactly as `FreqDebias._confidence_keep`
      (keep the round(0.5 n) lowest-entropy images), and by E3 seed s (single BN; never trained with confidence
      sampling: the circularity control) with the same rule on the same x_t. r_c = kept_c / total_c, pooled over
      passes and seeds.
G2.2  Per-class deltas from per_class.csv, seed means: E5 - E3 and E5 - E6, clean and PGD-20.
      Spearman(r_c, delta) over the 43 classes for r_E5 and r_E3. Exact one-sided permutation test (715 splits):
      mean r over blue/yellow (12, 33-40) minus mean r over white (6, 32, 41, 42). Bottom-10 classes by r_E5.
G2.3  Gradient audit, 10 training batches, E5 seed 0 in train mode, float32: the exact E5 forward (EAEG on x and on
      the kept x_t), then the global L2 norm over all model parameters of the gradient of each term on its own:
      g1 = 0.5 L_AT(x), g2 = 0.5 L_AT(x_t), g3 = 1.0 KL_tau, g4 = 0.1 JS(CAM). Same for E6 seed 0:
      g1, g2 and g_JS = 2 JS(f(x), f(x_hat)). Shares (g3 + g4) / (g1 + g2) and g_JS / (g1 + g2), mean of the
      per-batch ratios.
Verdict:
  Condition 1  white-sign starvation: mean r(blue/yellow) - mean r(white) >= 0.15 with permutation p < 0.01, for
               BOTH r_E5 and r_E3.
  Condition 2  Spearman(r_E5, E5 - E6) >= +0.35 with p < 0.02, on clean or PGD-20 accuracy.
  Condition 3  (g3 + g4) / (g1 + g2) < 0.05.
  PASS: 1, 2 and 3.  PARTIAL PASS (dead terms only): 3 holds, 1 and 2 fail.
  FAIL: r_E5 within [0.40, 0.60] for every class and condition 1 fails, Spearman(r_E5, E5 - E6) < 0.25 or p > 0.05
        on both clean and PGD-20, and condition 3 fails.  Otherwise MIXED.
Outputs (OUT/results/phase0_gates/): gate2_report.md, gate2_retention_by_class.csv, gate2_grad_norms.csv,
gate2_retention_vs_delta.png, gate2_verdict.json; decision.md once both gates have a verdict.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASS_NAMES, COLOUR_GROUPS, NUM_CLASSES

WHITE = sorted(COLOUR_GROUPS["white"])
BLUE_YELLOW = sorted(COLOUR_GROUPS["blue"] + COLOUR_GROUPS["yellow"])
SEEDS = [0, 1, 2]
GAP_MIN, P_GAP, RHO_MIN, P_RHO, SHARE_MAX = 0.15, 0.01, 0.35, 0.02, 0.05
RHO_FAIL, P_RHO_FAIL, UNIFORM = 0.25, 0.05, (0.40, 0.60)


def colour_of(c):
    return next((g for g, cs in COLOUR_GROUPS.items() if c in cs), "other")


# ---------------------------------------------------------------------------------------------- G2.1
@torch.no_grad()
def keep_lowest_entropy(model, x_t, bn, frac=0.5):
    """Exactly FreqDebias._confidence_keep: entropy of softmax(f(x_t)) on the given BN branch, eval mode,
    keep the round(frac * n) lowest-entropy images. Returns a bool mask."""
    was = model.training
    model.eval()
    p = F.softmax(model(x_t, bn=bn).float(), dim=1)
    model.train(was)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(1)
    k = max(1, int(round(frac * len(x_t))))
    keep = torch.zeros(len(x_t), dtype=torch.bool, device=x_t.device)
    keep[torch.topk(-ent, k).indices] = True
    return keep


def mixed_batches(train_ds, masks, cfg, device, seed, workers, max_batches=None):
    """Yield (x_t, y) from one shuffled epoch of the E5 pipeline (src/methods/fd.py, steps 1)."""
    from torch.utils.data import DataLoader
    from .fomixup import choose_masks, fomixup
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=int(cfg.get("batch_size", 128)), shuffle=True, generator=g,
                        num_workers=workers, drop_last=False)
    seg, top = masks["seg_cluster"].to(device), masks["top_clusters"].to(device)
    torch.manual_seed(seed)
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x, y, idx, xj = (batch[k].to(device) for k in ("x", "y", "idx", "x_partner"))
        mask = choose_masks(seg[idx], top[idx], cfg.get("band_mode", "ohem"))
        yield fomixup(x, xj, mask, p_std=float(cfg.get("p_std", 0.1))).detach(), y


def retention(train_ds, masks, pairs, cfg, device, passes, workers, max_batches=None):
    """pairs: {seed: (e5_net, e3_net)}. Returns kept/total counts per class for E5 (BN-B) and E3."""
    kept = {"E5": np.zeros(NUM_CLASSES), "E3": np.zeros(NUM_CLASSES)}
    total = np.zeros(NUM_CLASSES)
    frac = float(cfg.get("confidence_keep", 0.5))
    for s, (e5, e3) in pairs.items():
        for k in range(passes):
            for x_t, y in mixed_batches(train_ds, masks, cfg, device, 1000 * s + k, workers, max_batches):
                yc = y.cpu().numpy()
                total += np.bincount(yc, minlength=NUM_CLASSES)
                for name, net, bn in (("E5", e5, "B"), ("E3", e3, "A")):
                    m = keep_lowest_entropy(net, x_t, bn, frac).cpu().numpy()
                    kept[name] += np.bincount(yc[m], minlength=NUM_CLASSES)
    return kept, total


# ---------------------------------------------------------------------------------------------- G2.3
def fd_terms(method, batch):
    """The four E5 loss terms, computed exactly as FreqDebias.train_step (float32, no autocast, no step). Honours
    the N33 switches of the method (confidence_sampling, confidence_keep_hard, kd_t2_scale), so it also audits E7."""
    from .fomixup import choose_masks, fomixup
    from .methods.base import _kl_from_logits, js_div
    x, y, idx, x_j = batch["x"], batch["y"], batch["idx"], batch["x_partner"]
    mask = choose_masks(method.seg_cluster[idx], method.top_clusters[idx], method.band_mode)
    x_t = fomixup(x, x_j, mask, p_std=method.p_std).detach()
    keep = method._confidence_keep(x_t)
    x_tk, y_k = x_t[keep], y[keep]
    x_adv = method.eaeg(x, y, bn="A")
    x_tk_adv = method.eaeg(x_tk, y_k, bn="B")
    method.model.train()
    logits_x, feat_x = method.model(x, bn="A", return_feat=True)
    l_at_x = method._branch_loss(logits_x, method.model(x_adv, bn="A"), y).mean()
    logits_t, feat_t = method.model(x_tk, bn="B", return_feat=True)
    l_at_t = method._branch_loss(logits_t, method.model(x_tk_adv, bn="B"), y_k).mean()
    t2 = method.tau ** 2 if getattr(method, "kd_t2", False) else 1.0
    log_p_x = F.log_softmax(logits_x[keep].float() / method.tau, dim=1)
    l_cons = t2 * _kl_from_logits(logits_t.float() / method.tau, log_p_x).mean()
    cam_x = method.model.cam(feat_x[keep], y_k) / method.tau
    cam_t = method.model.cam(feat_t, y_k) / method.tau
    l_att = t2 * js_div(cam_x, cam_t, "mean")
    return {"g1": 0.5 * l_at_x, "g2": 0.5 * l_at_t, "g3": method.w_cons * l_cons, "g4": method.delta * l_att}


def dat_terms(method, batch):
    """The E6 classifier-loss terms, computed exactly as DAT.train_step (float32, no autocast, no step)."""
    x, y, x_orig = batch["x"], batch["y"], batch["x_orig"]
    x_adv = method.eaeg(x, y, bn="A")
    x_hat = method.make_x_hat(x_orig, batch.get("x_partner_orig")).detach()
    x_hat_adv = method.eaeg(x_hat, y, bn=method.bn_b)
    method.model.train()
    _, _, (l_at_x, l_at_h, l_js) = method.dat_loss(x, x_adv, x_hat, x_hat_adv, y)
    return {"g1": 0.5 * l_at_x, "g2": 0.5 * l_at_h, "g_js": method.omega * l_js}


def grad_norms(model, terms):
    params = [p for p in model.parameters() if p.requires_grad]
    out = {}
    for k, t in terms.items():
        gs = torch.autograd.grad(t, params, retain_graph=True, allow_unused=True)
        out[k] = float(torch.sqrt(sum((g.float() ** 2).sum() for g in gs if g is not None)))
    return out


def grad_audit(method, term_fn, loader, device, n_batches, seed=0):
    torch.manual_seed(seed)
    rows = []
    for b, batch in enumerate(loader):
        if b >= n_batches:
            break
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        rows.append(grad_norms(method.model, term_fn(method, batch)))
    return rows


# ---------------------------------------------------------------------------------------------- G2.2 + verdict
def per_class_means(out, exp, seeds=SEEDS):
    acc = {}
    for s in seeds:
        p = os.path.join(out, "runs", exp, f"seed{s}", "per_class.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding="utf-8")):
                acc.setdefault(int(r["class_id"]), []).append((float(r["clean"]), float(r["pgd20"])))
    if len(acc) != NUM_CLASSES:
        return None
    return {m: np.array([np.mean([v[i] for v in acc[c]]) for c in range(NUM_CLASSES)]) for i, m in enumerate(("clean", "pgd20"))}


def verdict(c1, c2, c3, uniform, weak):
    if c1 and c2 and c3:
        return "PASS"
    if c3 and not c1 and not c2:
        return "PARTIAL PASS (dead terms only)"
    if uniform and not c1 and weak and not c3:
        return "FAIL"
    return "MIXED (no rule of N32 is met)"


def analyse(r, deltas, grads_e5, grads_e6, res_dir, quiet=False):
    """r: {"E5": r_c array, "E3": r_c array}; deltas: {("E5-E3"|"E5-E6", "clean"|"pgd20"): array of 43};
    grads_e5 / grads_e6: lists of per-batch dicts. Writes all Gate-2 outputs and returns the result dict."""
    from scipy.stats import spearmanr
    from .template_checks import permutation_test
    os.makedirs(res_dir, exist_ok=True)
    L = ["# Phase-0 Gate 2: E5 confidence-sampling starvation and dead consistency terms (NOTES.md N32)\n"]
    res = {}

    L.append("## G2.1 Retention r_c by colour group (pooled over passes and seeds; class-neutral = 0.50)\n")
    rows = []
    for name in ("E5", "E3"):
        gap, p = permutation_test(r[name], BLUE_YELLOW, WHITE)          # mean r(blue/yellow) - mean r(white)
        res[f"gap_{name}"], res[f"p_{name}"] = float(gap), float(p)
        rows.append([f"r_{name}" + (" (BN-B)" if name == "E5" else " (control)"), f"{r[name][WHITE].mean():.3f}",
                     f"{r[name][BLUE_YELLOW].mean():.3f}", f"{gap:+.3f}", f"{p:.4f}",
                     f"{r[name].min():.3f} - {r[name].max():.3f}"])
    L.append(_md(["score", "white mean", "blue/yellow mean", "gap (blue/yellow - white)", "permutation p (715)",
                  "range over classes"], rows))
    c1 = all(res[f"gap_{n}"] >= GAP_MIN and res[f"p_{n}"] < P_GAP for n in ("E5", "E3"))
    res["c1"] = c1
    L.append(f"\nCondition 1 (gap >= {GAP_MIN}, p < {P_GAP}, both): **{'met' if c1 else 'not met'}**\n")

    L.append("## G2.2 Retention vs accuracy deltas (Spearman over 43 classes)\n")
    rows, rho = [], {}
    for name in ("E5", "E3"):
        for (cmp_, m), d in deltas.items():
            rr, pp = spearmanr(r[name], d)
            rho[(name, cmp_, m)] = (float(rr), float(pp))
            rows.append([f"r_{name}", cmp_, m, f"{rr:+.3f}", f"{pp:.3g}"])
    L.append(_md(["retention", "delta", "accuracy", "Spearman rho", "p"], rows))
    keys = [("E5", "E5-E6", m) for m in ("clean", "pgd20") if ("E5", "E5-E6", m) in rho]
    c2 = any(rho[k][0] >= RHO_MIN and rho[k][1] < P_RHO for k in keys)
    weak = all(rho[k][0] < RHO_FAIL or rho[k][1] > P_RHO_FAIL for k in keys)
    res["c2"] = c2
    L.append(f"\nCondition 2 (rho(r_E5, E5 - E6) >= {RHO_MIN}, p < {P_RHO}, clean or PGD-20): "
             f"**{'met' if c2 else 'not met'}**\n")
    order = np.argsort(r["E5"])[:10]
    rows = [[f"{c} {CLASS_NAMES[c]}", colour_of(c), f"{r['E5'][c]:.3f}", f"{r['E3'][c]:.3f}",
             *[f"{deltas[k][c]:+.1f}" for k in deltas]] for c in order]
    L += ["\nBottom 10 classes by r_E5:\n",
          _md(["class", "colour", "r_E5", "r_E3", *[f"{a} {b}" for a, b in deltas]], rows)]

    L.append("## G2.3 Gradient norms over all model parameters (mean ± std over batches)\n")
    sh = {}
    rows = []
    for tag, gr in (("E5 s0", grads_e5), ("E6 s0", grads_e6)):
        if not gr:
            continue
        for k in gr[0]:
            v = np.array([g[k] for g in gr])
            rows.append([tag, k, f"{v.mean():.4g} ± {v.std():.2g}"])
    L.append(_md(["run", "term", "||grad||_2"], rows))
    if grads_e5:
        base = np.array([g["g1"] + g["g2"] for g in grads_e5])
        sh["g3"] = float(np.mean([g["g3"] for g in grads_e5] / base))
        sh["g4"] = float(np.mean([g["g4"] for g in grads_e5] / base))
        sh["g3+g4"] = float(np.mean([(g["g3"] + g["g4"]) for g in grads_e5] / base))
    if grads_e6:
        sh["g_js (E6)"] = float(np.mean([g["g_js"] / (g["g1"] + g["g2"]) for g in grads_e6]))
    L.append("\nShares of the AT gradient (mean of per-batch ratios): "
             + ", ".join(f"{k} / (g1 + g2) = {v:.4f}" for k, v in sh.items()) + "\n")
    c3 = "g3+g4" in sh and sh["g3+g4"] < SHARE_MAX
    res["c3"], res["shares"] = c3, sh
    L.append(f"Condition 3 ((g3 + g4) / (g1 + g2) < {SHARE_MAX}): **{'met' if c3 else 'not met'}**\n")

    uniform = bool(((r["E5"] >= UNIFORM[0]) & (r["E5"] <= UNIFORM[1])).all())
    res["verdict"] = verdict(c1, c2, c3, uniform, weak)
    L.append(f"\n## Gate 2 verdict: **{res['verdict']}**\n\nConditions: 1 {c1}, 2 {c2}, 3 {c3}; retention uniform "
             f"in [0.40, 0.60]: {uniform}; correlation weak (FAIL rule): {weak}.\n")
    L.append("Notes: the logged l_consistency is the KL at tau = 4 without the tau^2 factor of distillation; "
             "a small value does not by itself mean a small gradient, which is what G2.3 measures. Confidence "
             "sampling keeps exactly half of each batch, so r_c averages 0.50 over images by construction.\n")

    with open(os.path.join(res_dir, "gate2_retention_by_class.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "name", "colour_group", "r_E5", "r_E3", *[f"{a} {b}" for a, b in deltas]])
        for c in range(NUM_CLASSES):
            w.writerow([c, CLASS_NAMES[c], colour_of(c), f"{r['E5'][c]:.4f}", f"{r['E3'][c]:.4f}",
                        *[f"{deltas[k][c]:.2f}" for k in deltas]])
    with open(os.path.join(res_dir, "gate2_grad_norms.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "batch", "term", "grad_norm"])
        for tag, gr in (("E5_s0", grads_e5), ("E6_s0", grads_e6)):
            for b, g in enumerate(gr):
                for k, v in g.items():
                    w.writerow([tag, b, k, f"{v:.6g}"])
    _plot(res_dir, r, deltas)
    with open(os.path.join(res_dir, "gate2_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(os.path.join(res_dir, "gate2_verdict.json"), "w") as f:
        json.dump({k: v for k, v in res.items()}, f, indent=1)
    write_decision(res_dir)
    if not quiet:
        print("\n".join(L))
    return res


def _md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def _plot(res_dir, r, deltas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in deltas if k[0] == "E5-E6"]
    if not keys:
        return
    col = {"red": "C3", "blue": "C0", "yellow": "C1", "white": "0.5", "other": "k"}
    fig, ax = plt.subplots(2, len(keys), figsize=(5 * len(keys), 8), squeeze=False)
    for i, name in enumerate(("E5", "E3")):
        for j, k in enumerate(keys):
            a = ax[i, j]
            for c in range(NUM_CLASSES):
                a.scatter(r[name][c], deltas[k][c], color=col[colour_of(c)], s=18,
                          edgecolor="k" if c in WHITE else "none")
                if c in WHITE + [8, 29, 30]:
                    a.annotate(str(c), (r[name][c], deltas[k][c]), fontsize=7)
            a.axvline(0.5, color="0.7", lw=0.8)
            a.axhline(0, color="0.7", lw=0.8)
            a.set_xlabel(f"retention r_{name}")
            a.set_ylabel(f"{k[0]} {k[1]} (points)")
    fig.suptitle("G2.2 retention vs E5 - E6 (colour = sign group; white signs outlined)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "gate2_retention_vs_delta.png"), dpi=130)
    plt.close(fig)


MATRIX = [
    ("PASS", "PASS", "Contrast-decoupled repaired FreqDebias-AT (generator-free)"),
    ("PASS", "FAIL", "Contrast-decoupled frequency AT on top of E3 / E6"),
    ("PIVOT-TO-SCALE", "*", "Distance-aware / scale-stratified frequency AT (plus the E5 repair if Gate 2 passes)"),
    ("FAIL", "PASS", "A4 (no confidence sampling) with a restored consistency term on E5"),
    ("FAIL", "FAIL", "Close method exploration: E1 seeds 1-2 and ablations A1, A2, A5, A6; benchmark thesis"),
]


def write_decision(res_dir):
    """Combined Go/No-Go table once both gates have a verdict file."""
    p1, p2 = (os.path.join(res_dir, f"gate{i}_verdict.json") for i in (1, 2))
    if not (os.path.exists(p1) and os.path.exists(p2)):
        return None
    v1 = json.load(open(p1))["verdict"]
    v2 = json.load(open(p2))["verdict"]
    k1 = v1.split(" ")[0]
    k2 = v2.split(" ")[0]
    act = next((a for g1, g2, a in MATRIX if g1 == k1 and g2 in ("*", k2)), None)
    text = (f"# Phase-0 decision (NOTES.md N32)\n\nGate 1: **{v1}**\n\nGate 2: **{v2}**\n\n"
            + (f"Matrix row: **{act}**\n" if act else "This combination is not in the pre-set matrix: decide with "
               "the student before any GPU training.\n")
            + ("\nGate 1 PASS still needs the visual check of gate1_dead_tracks.png.\n" if k1 == "PASS" else ""))
    with open(os.path.join(res_dir, "decision.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


# ---------------------------------------------------------------------------------------------- CLI
def load_net(out, exp, seed, device, mean, std):
    from .models import build_model
    from .storage import get_syncer, rel_to_out
    p = os.path.join(out, "runs", exp, f"seed{seed}", "checkpoints", "best.pt")
    get_syncer(out).ensure(rel_to_out(out, p))
    if not os.path.exists(p):
        return None, None
    ck = torch.load(p, map_location="cpu", weights_only=False)
    net = build_model(ck["cfg"], mean, std).to(device).float().eval()
    net.load_state_dict(ck["model"])
    return net, ck


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--grad-batches", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="synthetic data, untrained models, 2 batches, CPU")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    from torch.utils.data import DataLoader
    from .common import get_device, load_config, set_seed
    from .data import load_stats, load_train_val, synthetic_train_val
    from .methods import build_method
    from .train import load_fomixup_masks
    set_seed(0)
    device = get_device(force_cpu=args.cpu or args.smoke)
    res_dir = os.path.join(args.out, "results", "phase0_gates" + ("_smoke" if args.smoke else ""))
    max_b = 2 if args.smoke else None
    if args.smoke:
        from .models import build_model
        train_ds, _, st = synthetic_train_val(with_partner=True)
        mean, std = st["mean"], st["std"]
        masks = load_fomixup_masks(args.out, True, train_ds, device)
        cfg5, cfg3, cfg6 = (load_config(f"configs/{n}.yaml") for n in ("E5_fd_at", "E3_base", "E6_dat"))
        torch.manual_seed(0)
        e5s = {0: build_model(cfg5, mean, std).to(device).eval()}
        e3s = {0: build_model(cfg3, mean, std).to(device).eval()}
        e6, ck6 = build_model(cfg6, mean, std).to(device).eval(), {"method_extra": {}}
        deltas = {(a, m): np.random.default_rng(1).normal(0, 3, NUM_CLASSES) for a in ("E5-E3", "E5-E6")
                  for m in ("clean", "pgd20")}
        args.workers, passes = 0, 1
    else:
        train_ds, _ = load_train_val(args.data, args.out, with_partner=True)
        mean, std = load_stats(args.out)
        masks = load_fomixup_masks(args.out, False, train_ds, device)
        e5s, e3s, cfg5 = {}, {}, None
        for s in SEEDS:
            n5, ck5 = load_net(args.out, "E5_fd_at", s, device, mean, std)
            n3, _ = load_net(args.out, "E3_base", s, device, mean, std)
            if n5 is not None and n3 is not None:
                e5s[s], e3s[s] = n5, n3
                cfg5 = cfg5 or ck5["cfg"]
        if not e5s:
            raise SystemExit("no seed with both E5 and E3 best.pt")
        e6, ck6 = load_net(args.out, "E6_dat", 0, device, mean, std)
        cfg6 = ck6["cfg"] if ck6 else None
        means = {e: per_class_means(args.out, e) for e in ("E3_base", "E5_fd_at", "E6_dat")}
        if any(v is None for v in means.values()):
            raise SystemExit("per_class.csv missing for E3, E5 or E6: evaluate them first")
        deltas = {(a, m): means["E5_fd_at"][m] - means[b][m] for a, b in (("E5-E3", "E3_base"), ("E5-E6", "E6_dat"))
                  for m in ("clean", "pgd20")}
        passes = args.passes

    # G2.1
    kept, total = retention(train_ds, masks, {s: (e5s[s], e3s[s]) for s in e5s}, cfg5, device, passes,
                            args.workers, max_b)
    r = {k: v / np.clip(total, 1, None) for k, v in kept.items()}
    print(f"[gate2] retention over {int(total.sum())} mixed images ({passes} passes, seeds {sorted(e5s)})", flush=True)

    # G2.3
    def loader(seed):
        g = torch.Generator().manual_seed(seed)
        return DataLoader(train_ds, batch_size=int(cfg5.get("batch_size", 128)), shuffle=True, generator=g,
                          num_workers=args.workers)
    s0 = min(e5s)
    m5 = build_method(cfg5, e5s[s0], device, {"fomixup_masks": {k: v for k, v in masks.items()}})
    grads_e5 = grad_audit(m5, fd_terms, loader(7), device, 2 if args.smoke else args.grad_batches)
    grads_e6 = []
    if e6 is not None:
        m6 = build_method(cfg6, e6, device, {})
        m6.load_state_dict_extra(ck6.get("method_extra", {}))
        grads_e6 = grad_audit(m6, dat_terms, loader(7), device, 2 if args.smoke else args.grad_batches)
    analyse(r, deltas, grads_e5, grads_e6, res_dir)
    if not args.smoke:
        from .storage import get_syncer
        get_syncer(args.out).push_now()


if __name__ == "__main__":
    main()
