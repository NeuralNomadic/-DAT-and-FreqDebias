"""E7 (repaired FreqDebias-AT) against its pre-registered criteria (NOTES.md N33). Nothing is trained.

    python -m src.e7_check --data $DATA --out $OUT [--seeds 0 1 2] [--grad-batches 10] [--no-grad] [--smoke]

Inputs (each optional; whatever is missing is reported as missing, never a crash): per_class.csv, metrics.json and
train_log.csv of E5_fd_at, E6_dat and E7_fd_fixed; best.pt of E5 and E7 seed 0 plus the Fo-Mixup masks for the
gradient audit; OUT/results/phase0_gates/gate2_retention_by_class.csv for the retention correlation.
All comparisons are seed-matched: only seeds where both runs exist enter a difference.

Fix checks (did the repair do what it was meant to do?)
  F1 curriculum   E7 train_log, mean over the last 5 logged epochs: l_at_xtilde - l_at_x >= 0 (E5 shown for
                  reference: 2.59 - 2.82 < 0 at seed 0).
  F2 gradient     Gate-2 G2.3 audit on E7 seed 0 (10 batches, float32, no step): (g3 + g4) / (g1 + g2) >= 0.05,
                  the threshold below which Gate 2 called the terms dead. E5 seed 0 is audited on the same batches.
Outcome
  P1 localisation per-class PGD-20 delta = E7 - E5. S = {6, 42, 32, 30, 8, 29}. Statistic = mean delta over S minus
                  mean delta over the other 37 classes; one-sided permutation p over 20,000 random 6-class sets
                  (seed 0). Met if mean delta over S > 0, statistic > 0 and p < 0.05.
  P2 retention    Spearman(r_E5, PGD-20 delta) over 43 classes (expected < 0: classes E5 starved recover more).
                  Reported, not part of the verdict.
  H  headline     AutoAttack delta E7 - E5 (seed-matched mean). Single seed: |delta| < 1 point is noise (CLAUDE.md §14.4).
Verdict
  INCOMPLETE              AutoAttack missing for E5 or E7 on every shared seed.
  RECOVERS (localised)    H >= +1.0 and P1 met.
  RECOVERS (not localised) H >= +1.0 and P1 not met.
  NO CLEAR CHANGE         -1.0 < H < +1.0.
  WORSE THAN E5           H <= -1.0.
  A failed F1 or F2 is attached as a caveat: the repair did not act as intended, so the verdict does not test it.
Outputs (OUT/results/e7_repair/): e7_report.md, e7_per_class.csv, e7_grad_norms.csv, e7_verdict.json.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

from .data import CLASS_NAMES, NUM_CLASSES

PARENT, VARIANT, REF = "E5_fd_at", "E7_fd_fixed", "E6_dat"
STARVED = [6, 42, 32, 30, 8, 29]
SHARE_ALIVE, P_LOC, H_MIN, N_PERM, LAST_EPOCHS = 0.05, 0.05, 1.0, 20000, 5


# ---------------------------------------------------------------------------------------------- readers
def _run(out, exp, s, name):
    return os.path.join(out, "runs", exp, f"seed{s}", name)


def read_per_class(out, exp, s):
    p = _run(out, exp, s, "per_class.csv")
    if not os.path.exists(p):
        return None
    rows = {int(r["class_id"]): (float(r["clean"]), float(r["pgd20"])) for r in csv.DictReader(open(p, encoding="utf-8"))}
    if len(rows) != NUM_CLASSES:
        return None
    return {m: np.array([rows[c][i] for c in range(NUM_CLASSES)]) for i, m in enumerate(("clean", "pgd20"))}


def read_metrics(out, exp, s):
    p = _run(out, exp, s, "metrics.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def read_curriculum(out, exp, s, last=LAST_EPOCHS):
    """Mean of l_at_xtilde - l_at_x over the last `last` logged epochs (None if the log or columns are missing)."""
    p = _run(out, exp, s, "train_log.csv")
    if not os.path.exists(p):
        return None
    vals = []
    for r in csv.DictReader(open(p, encoding="utf-8")):
        try:
            vals.append((float(r["l_at_xtilde"]), float(r["l_at_x"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not vals:
        return None
    v = np.array(vals[-last:])
    return {"l_at_xtilde": float(v[:, 0].mean()), "l_at_x": float(v[:, 1].mean()),
            "diff": float((v[:, 0] - v[:, 1]).mean()), "epochs": len(v)}


def read_retention(out):
    p = os.path.join(out, "results", "phase0_gates", "gate2_retention_by_class.csv")
    if not os.path.exists(p):
        return None
    r = {int(x["class_id"]): float(x["r_E5"]) for x in csv.DictReader(open(p, encoding="utf-8"))}
    return np.array([r[c] for c in range(NUM_CLASSES)]) if len(r) == NUM_CLASSES else None


def collect(out, seeds):
    """Everything e7_check needs from disk, as plain dicts/arrays (missing parts are None or absent)."""
    pc = {e: {s: read_per_class(out, e, s) for s in seeds} for e in (PARENT, VARIANT, REF)}
    mt = {e: {s: read_metrics(out, e, s) for s in seeds} for e in (PARENT, VARIANT, REF)}
    cur = {e: {s: read_curriculum(out, e, s) for s in seeds} for e in (PARENT, VARIANT)}
    return {"per_class": {e: {s: v for s, v in d.items() if v is not None} for e, d in pc.items()},
            "metrics": {e: {s: v for s, v in d.items() if v is not None} for e, d in mt.items()},
            "curriculum": {e: {s: v for s, v in d.items() if v is not None} for e, d in cur.items()},
            "retention": read_retention(out)}


# ---------------------------------------------------------------------------------------------- statistics
def paired_delta(per_class, a, b, metric):
    """Per-class mean over seeds present in both runs of (a - b). Returns (array of 43, seeds) or (None, [])."""
    seeds = sorted(set(per_class.get(a, {})) & set(per_class.get(b, {})))
    if not seeds:
        return None, []
    return np.mean([per_class[a][s][metric] - per_class[b][s][metric] for s in seeds], 0), seeds


def localisation(delta, group=STARVED, n_perm=N_PERM, seed=0):
    """Mean delta over `group` minus mean over the rest, one-sided permutation p (random class sets of equal size)."""
    g = np.zeros(len(delta), dtype=bool)
    g[group] = True
    stat = float(delta[g].mean() - delta[~g].mean())
    rng = np.random.default_rng(seed)
    k, n = int(g.sum()), len(delta)
    tot = delta.sum()
    null = np.empty(n_perm)
    for i in range(n_perm):
        pick = rng.choice(n, k, replace=False)
        s_in = delta[pick].sum()
        null[i] = s_in / k - (tot - s_in) / (n - k)
    p = float((1 + (null >= stat - 1e-12).sum()) / (n_perm + 1))
    return {"mean_S": float(delta[g].mean()), "mean_rest": float(delta[~g].mean()), "stat": stat, "p": p,
            "met": bool(delta[g].mean() > 0 and stat > 0 and p < P_LOC)}


def metric_delta(metrics, a, b, key):
    seeds = sorted(s for s in set(metrics.get(a, {})) & set(metrics.get(b, {}))
                   if metrics[a][s].get(key) is not None and metrics[b][s].get(key) is not None)
    if not seeds:
        return None, []
    return float(np.mean([metrics[a][s][key] - metrics[b][s][key] for s in seeds])), seeds


def share(rows, num=("g3", "g4"), den=("g1", "g2")):
    if not rows:
        return None
    return float(np.mean([sum(r[k] for k in num) / max(sum(r[k] for k in den), 1e-12) for r in rows]))


def verdict(h, loc_met):
    if h is None:
        return "INCOMPLETE"
    if h >= H_MIN:
        return "RECOVERS (localised)" if loc_met else "RECOVERS (not localised)"
    if h <= -H_MIN:
        return "WORSE THAN E5"
    return "NO CLEAR CHANGE"


# ---------------------------------------------------------------------------------------------- report
def _f(v, nd=2, sign=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "missing"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def analyse(inp, grads, res_dir, quiet=False):
    """inp: output of collect(); grads: {"E5": [per-batch dicts], "E7": [...]} (may be empty).
    Writes the outputs and returns the verdict dict."""
    os.makedirs(res_dir, exist_ok=True)
    pc, mt, cur = inp["per_class"], inp["metrics"], inp["curriculum"]
    L = ["# E7 repaired FreqDebias-AT against the pre-registered criteria (NOTES.md N33)\n"]
    caveats = []

    # F1
    L.append("## F1 curriculum: l_at_xtilde - l_at_x, mean of the last logged epochs\n")
    L.append("| run | seed | l_at_x | l_at_xtilde | diff |\n|---|---|---|---|---|")
    for e in (PARENT, VARIANT):
        for s, c in sorted(cur.get(e, {}).items()):
            L.append(f"| {e} | {s} | {c['l_at_x']:.3f} | {c['l_at_xtilde']:.3f} | {c['diff']:+.3f} |")
    f1 = [c["diff"] >= 0 for c in cur.get(VARIANT, {}).values()]
    f1_met = all(f1) if f1 else None
    L.append(f"\nF1 (E7 diff >= 0 at every seed): **{ {True: 'met', False: 'NOT met', None: 'missing'}[f1_met] }**\n")
    if f1_met is False:
        caveats.append("F1 not met: the perturbed branch is still easier than the clean branch.")

    # F2
    s5, s7 = share(grads.get("E5")), share(grads.get("E7"))
    f2_met = None if s7 is None else bool(s7 >= SHARE_ALIVE)
    L.append("## F2 gradient share (g3 + g4) / (g1 + g2), seed 0, same batches\n")
    L.append(f"E5: {_f(s5, 4)}   E7: {_f(s7, 4)}   (alive if >= {SHARE_ALIVE})  "
             f"**{ {True: 'met', False: 'NOT met', None: 'missing'}[f2_met] }**\n")
    if f2_met is False:
        caveats.append("F2 not met: the consistency terms are still below 5 % of the L_AT gradient.")

    # P1, P2
    d_pgd, seeds_pc = paired_delta(pc, VARIANT, PARENT, "pgd20")
    d_cln, _ = paired_delta(pc, VARIANT, PARENT, "clean")
    d_ref, seeds_ref = paired_delta(pc, REF, PARENT, "pgd20")
    loc = localisation(d_pgd) if d_pgd is not None else None
    L.append(f"## P1 localisation: per-class PGD-20 E7 - E5 (seeds {seeds_pc or 'none'})\n")
    if loc:
        L.append(f"mean over S = {{{', '.join(map(str, STARVED))}}}: {loc['mean_S']:+.2f}; other 37 classes: "
                 f"{loc['mean_rest']:+.2f}; statistic {loc['stat']:+.2f}, permutation p = {loc['p']:.4f} "
                 f"-> **{'met' if loc['met'] else 'NOT met'}**")
        if d_ref is not None:
            gap = d_ref[STARVED]
            closed = np.where(gap > 1e-9, d_pgd[STARVED] / np.where(gap > 1e-9, gap, 1), np.nan)   # only where E6 > E5
            L.append("\n| class | name | E7 - E5 PGD-20 | E6 - E5 PGD-20 | share of gap closed |\n|---|---|---|---|---|")
            for c, cl in zip(STARVED, closed):
                L.append(f"| {c} | {CLASS_NAMES[c]} | {d_pgd[c]:+.2f} | {d_ref[c]:+.2f} | {'n/a (E6 not ahead)' if np.isnan(cl) else f'{cl:.2f}'} |")
    else:
        L.append("missing: per_class.csv of E5 and E7 at a shared seed")
    rho = None
    if d_pgd is not None and inp.get("retention") is not None:
        from scipy.stats import spearmanr
        rr = spearmanr(inp["retention"], d_pgd)
        rho = (float(rr.statistic if hasattr(rr, "statistic") else rr[0]), float(rr.pvalue if hasattr(rr, "pvalue") else rr[1]))
    L.append(f"\n## P2 Spearman(r_E5, PGD-20 E7 - E5), expected < 0\n\n"
             f"{'missing (needs gate2_retention_by_class.csv)' if rho is None else f'rho = {rho[0]:+.3f}, p = {rho[1]:.4f}'}\n")

    # H
    L.append("## Headline, seed-matched means (E7 - E5, E7 - E6)\n")
    L.append("| metric | E7 - E5 | seeds | E7 - E6 | seeds |\n|---|---|---|---|---|")
    heads = {}
    for k in ("clean", "pgd20", "autoattack", "corruption_mean"):
        a, sa = metric_delta(mt, VARIANT, PARENT, k)
        b, sb = metric_delta(mt, VARIANT, REF, k)
        heads[k] = {"vs_E5": a, "seeds_E5": sa, "vs_E6": b, "seeds_E6": sb}
        L.append(f"| {k} | {_f(a, sign=True)} | {sa or '-'} | {_f(b, sign=True)} | {sb or '-'} |")
    h = heads["autoattack"]["vs_E5"]
    for s, m in sorted(mt.get(VARIANT, {}).items()):
        bad = [k for k, v in (m.get("sanity") or {}).items() if v is False]
        if bad:
            caveats.append(f"E7 seed {s} fails gradient-masking sanity checks: {', '.join(bad)}.")
    v = verdict(h, bool(loc and loc["met"]))
    if h is not None and len(heads["autoattack"]["seeds_E5"]) == 1:
        caveats.append("One seed: AutoAttack differences under ~1 point are noise (CLAUDE.md §14.4).")
    L.append(f"\n## Verdict: **{v}**\n")
    L += [f"* {c}" for c in caveats] or ["* no caveats"]
    L.append("\nRules fixed in NOTES.md N33 before E7 was trained. S was chosen from the Gate-2 retention and the "
             "E5/E6 per-class gaps, so P1 describes those classes rather than testing a blind prediction.")
    text = "\n".join(L) + "\n"
    with open(os.path.join(res_dir, "e7_report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    if d_pgd is not None:
        with open(os.path.join(res_dir, "e7_per_class.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["class_id", "name", "starved", "d_clean_E7_E5", "d_pgd20_E7_E5", "d_pgd20_E6_E5"])
            for c in range(NUM_CLASSES):
                w.writerow([c, CLASS_NAMES[c], int(c in STARVED), f"{d_cln[c]:.2f}", f"{d_pgd[c]:.2f}",
                            "" if d_ref is None else f"{d_ref[c]:.2f}"])
    if grads.get("E5") or grads.get("E7"):
        with open(os.path.join(res_dir, "e7_grad_norms.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["run", "batch", "g1", "g2", "g3", "g4"])
            for run, rows in grads.items():
                for b, r in enumerate(rows):
                    w.writerow([run, b, *[f"{r[k]:.6g}" for k in ("g1", "g2", "g3", "g4")]])
    out = {"verdict": v, "F1": f1_met, "F2": f2_met, "share_E5": s5, "share_E7": s7, "P1": loc, "P2": rho,
           "headline": heads, "caveats": caveats, "seeds_per_class": seeds_pc}
    with open(os.path.join(res_dir, "e7_verdict.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    if not quiet:
        print(text)
    return out


# ---------------------------------------------------------------------------------------------- CLI
def grad_audit_runs(args, device):
    """G2.3 on E5 and E7 seed 0 on identical batches; {} if a checkpoint or the masks are missing."""
    import torch
    from torch.utils.data import DataLoader
    from .data import load_stats, load_train_val, synthetic_train_val
    from .gate2_e5_audit import fd_terms, grad_audit, load_net
    from .methods import build_method
    from .train import load_fomixup_masks
    if args.smoke:
        from .common import load_config
        from .models import build_model
        train_ds, _, st = synthetic_train_val(with_partner=True)
        mean, std = st["mean"], st["std"]
        nets = {}
        for k, e in (("E5", PARENT), ("E7", VARIANT)):
            cfg = load_config(f"configs/{e}.yaml")
            torch.manual_seed(0)
            nets[k] = (build_model(cfg, mean, std).to(device).eval(), {"cfg": cfg})
    else:
        train_ds, _ = load_train_val(args.data, args.out, with_partner=True)
        mean, std = load_stats(args.out)
        nets = {k: load_net(args.out, e, 0, device, mean, std) for k, e in (("E5", PARENT), ("E7", VARIANT))}
    try:
        masks = load_fomixup_masks(args.out, args.smoke, train_ds, device)
    except (FileNotFoundError, RuntimeError) as e:
        print("[e7_check] gradient audit skipped:", e)
        return {}
    grads = {}
    for k, (net, ck) in nets.items():
        if net is None:
            print(f"[e7_check] gradient audit: no best.pt for {k} seed 0, skipped")
            continue
        m = build_method(ck["cfg"], net, device, {"fomixup_masks": masks})
        g = torch.Generator().manual_seed(7)
        loader = DataLoader(train_ds, batch_size=int(ck["cfg"].get("batch_size", 128)), shuffle=True, generator=g,
                            num_workers=0 if args.smoke else args.workers)
        grads[k] = grad_audit(m, fd_terms, loader, device, 2 if args.smoke else args.grad_batches)
    return grads


def _smoke_inputs(seeds):
    rng = np.random.default_rng(0)
    bases = {s: rng.uniform(40, 90, NUM_CLASSES) for s in seeds}          # same classes, same difficulty per seed
    pc, mt = {}, {}
    for e, shift in ((PARENT, 0.0), (VARIANT, 1.5), (REF, 2.0)):
        pc[e], mt[e] = {}, {}
        for s in seeds:
            base = bases[s] + rng.normal(0, 1.0, NUM_CLASSES)
            pc[e][s] = {"clean": base + 10 + shift, "pgd20": base + shift + (np.isin(np.arange(NUM_CLASSES), STARVED) * shift * 3)}
            mt[e][s] = {"clean": 90 + shift, "pgd20": 60 + shift, "autoattack": 55 + shift, "corruption_mean": 70 + shift,
                        "sanity": {"pgd100_le_pgd20": True}}
    cur = {PARENT: {s: {"l_at_x": 2.82, "l_at_xtilde": 2.59, "diff": -0.23, "epochs": 5} for s in seeds},
           VARIANT: {s: {"l_at_x": 2.80, "l_at_xtilde": 2.95, "diff": 0.15, "epochs": 5} for s in seeds}}
    return {"per_class": pc, "metrics": mt, "curriculum": cur, "retention": rng.uniform(0, 1, NUM_CLASSES)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--grad-batches", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-grad", action="store_true", help="skip the F2 gradient audit (no GPU / checkpoints)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="synthetic inputs, untrained models, 2 batches, CPU")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    from .common import get_device, set_seed
    set_seed(0)
    device = get_device(force_cpu=args.cpu or args.smoke)
    res_dir = os.path.join(args.out, "results", "e7_repair" + ("_smoke" if args.smoke else ""))
    if args.smoke:
        inp = _smoke_inputs(args.seeds)
    else:
        from .storage import get_syncer
        sync = get_syncer(args.out)
        for e in (PARENT, VARIANT, REF):
            for s in args.seeds:
                for n in ("per_class.csv", "metrics.json", "train_log.csv"):
                    try:
                        sync.ensure(os.path.relpath(_run(args.out, e, s, n), args.out).replace(os.sep, "/"))
                    except Exception:
                        pass
        try:
            sync.ensure("results/phase0_gates/gate2_retention_by_class.csv")
        except Exception:
            pass
        inp = collect(args.out, args.seeds)
    grads = {} if args.no_grad else grad_audit_runs(args, device)
    analyse(inp, grads, res_dir)
    if not args.smoke:
        from .storage import get_syncer
        get_syncer(args.out).push_now()


if __name__ == "__main__":
    main()
