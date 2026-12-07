"""Phase-0 Gate 1 (P0-G1): contrast and luminance as the cause of AT failures on clean images (NOTES.md N32).

    python -m src.gate1_contrast --data $DATA --out $OUT [--smoke]

Nothing is trained. Inputs: the 32x32 test cache, GT-final_test.csv (ROI of each test image in the original photo),
`eval_flags.pt` of E0 s0, E1 s0, E3/E5/E6 s0-2 (clean, PGD-20, AutoAttack on the first 2,000), and, for the
validation-track check, the best.pt of E3/E5/E6 s0-2 (clean forward on the 3,990 validation images).
Pass rules are fixed in N32 before any result was seen; they are repeated next to each check.

Per test image, on the BT.601 luminance Y of the 32 x 32 image:
    sigma_Y  RMS contrast (std of Y)            mu_Y   mean luminance
    NSR      (8/255) / (sigma_Y + 1e-6)          E_AC   ||FFT2(Y - mu_Y)||_2
    s_ROI    sqrt(ROI width x ROI height) in the original photo (camera distance before the resize)
    Lap      variance of the 4-neighbour Laplacian of Y (interior pixels; sharpness)
  NSR is a monotone function of sigma_Y and E_AC = 32 x 32 x sigma_Y exactly (Parseval), so neither adds information;
  both are kept in the CSV only. Within-class robust z-scores for sigma_Y, mu_Y, s_ROI, Lap:
  z = (f - median_class f) / (IQR_class f + 1e-6), over the test images of the image's class.

G1.1  Subset: images E0 (seed 0) classifies correctly. AT-Blind for arm M in {E3, E5, E6}: clean failure in at least 2
      of its 3 seeds (Universal: AT-Blind for all three arms). AUROC of -feature for AT-Blind vs the rest, Cliff's
      delta (= 2 AUROC - 1) and the two-sided Mann-Whitney p, for -sigma_Y, -mu_Y, -z_sigma, -z_mu (and -z_s, -z_Lap).
      Condition 1: for each of E3, E5, E6, AUROC(-z_sigma) or AUROC(-z_mu) >= 0.65 (the spec's alternative
      |delta| >= 0.30 with p < 0.001 is the same threshold; the direction must be low contrast / dark -> blind).
G1.2  Deciles D1 (lowest sigma_Y) ... D10 over all 12,630 test images. Clean accuracy of E0, E1, E3, E5, E6, PGD-20 and
      AutoAttack (first 2,000 only) of E3, E5, E6 (seed means). Delta_clean(b) = Acc_E0(b) - Acc_E6(b);
      rho_cliff = Delta_clean(D1) / mean(Delta_clean(D6..D10)). Condition 2: rho_cliff >= 2.5 (undefined, and not
      met, if the denominator is <= 0).
G1.3  E0-correct subset; per arm, logistic regression of clean AT-Blind (and separately PGD-20 failure in >= 2 of 3
      seeds) on [z_sigma, z_mu, z_s, z_Lap], each divided by its standard deviation, with one intercept per class
      (classes without within-class variation in the outcome carry no information and are dropped). Wald 95 % CI and
      p; partial Spearman of each feature with the outcome given the other three.
      Condition 3: for each of E3, E5, E6 (clean outcome), z_sigma or z_mu has beta < 0 with p < 0.01, AND
      gate1_dead_tracks.png shows the failed images as dark / low-contrast / washed out (a visual check by the
      student; the script reports "PASS pending visual check").
G1.4  Test classes 19, 27, 39, 9: E6 seed 0 clean-failed vs clean-passed images, median sigma_Y, mu_Y, s_ROI, Lap;
      contact sheet gate1_dead_tracks.png (10 failed + 10 passed per class). The test set has no track ids, so
      "whole-track" failures there are inferred from counts. Validation set (real tracks): Spearman between track
      median sigma_Y (and mu_Y) and track clean accuracy (seed mean) of E3, E5, E6.
Verdict:  PASS if conditions 1-3 hold. PIVOT-TO-SCALE if, for each arm, z_sigma and z_mu both have p > 0.05 in G1.3
          while AUROC(-z_s) >= 0.65 with p < 0.001 in G1.1. FAIL if no arm reaches AUROC >= 0.58 with -z_sigma,
          -z_mu or -z_s. Otherwise INCONCLUSIVE.
Outputs (OUT/results/phase0_gates/): gate1_report.md, gate1_per_image.csv, gate1_contrast_cliff.png,
gate1_dead_tracks.png, gate1_verdict.json.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

from .data import CLASS_NAMES, NUM_CLASSES

ARMS = ["E3_base", "E5_fd_at", "E6_dat"]
SEEDS = [0, 1, 2]
SINGLE = {"E0_standard": 0, "E1_pgdat": 0}
PRETTY = {"E0_standard": "E0", "E1_pgdat": "E1", "E3_base": "E3", "E5_fd_at": "E5", "E6_dat": "E6"}
EPS = 8 / 255
AUROC_PASS, AUROC_FAIL, CLIFF_PASS = 0.65, 0.58, 2.5
P_BETA, P_PIVOT_DROP, P_PIVOT_AUC = 0.01, 0.05, 0.001
DEAD_CLASSES = [19, 27, 39, 9]
Z_FEATURES = ["z_sigma", "z_mu", "z_s", "z_lap"]


# ---------------------------------------------------------------------------------------------- features
def luminance(X):
    """BT.601 luminance of B x 3 x H x W images in [0, 1] -> B x H x W."""
    w = torch.as_tensor([0.299, 0.587, 0.114], dtype=X.dtype).view(1, 3, 1, 1)
    return (X * w).sum(1)


def image_features(X):
    """sigma_Y, mu_Y, NSR, E_AC, Lap for each image (numpy float64 arrays)."""
    Y = luminance(X.float()).double()
    mu = Y.flatten(1).mean(1)
    sigma = Y.flatten(1).std(1, unbiased=False)
    e_ac = torch.fft.fft2(Y - mu.view(-1, 1, 1)).abs().flatten(1).pow(2).sum(1).sqrt()
    lap = (Y[:, :-2, 1:-1] + Y[:, 2:, 1:-1] + Y[:, 1:-1, :-2] + Y[:, 1:-1, 2:] - 4 * Y[:, 1:-1, 1:-1])
    return {"sigma_y": sigma.numpy(), "mu_y": mu.numpy(), "nsr": (EPS / (sigma + 1e-6)).numpy(),
            "e_ac": e_ac.numpy(), "lap": lap.flatten(1).var(1, unbiased=False).numpy()}


def within_class_z(f, labels):
    """Robust z within the class: (f - median) / (IQR + 1e-6)."""
    z = np.zeros_like(f, dtype=float)
    for c in np.unique(labels):
        m = labels == c
        q1, med, q3 = np.percentile(f[m], [25, 50, 75])
        z[m] = (f[m] - med) / (q3 - q1 + 1e-6)
    return z


def read_roi(data, relpaths):
    """s_ROI = sqrt((X2 - X1) (Y2 - Y1)) from GT-final_test.csv, aligned with the cache order (by file name)."""
    from .data import download_gtsrb, test_gt_csv
    path = test_gt_csv(data)
    if not os.path.exists(path):
        download_gtsrb(data, "test")
    roi = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            roi[r["Filename"]] = np.sqrt((int(r["Roi.X2"]) - int(r["Roi.X1"])) * (int(r["Roi.Y2"]) - int(r["Roi.Y1"])))
    return np.array([roi[os.path.basename(p)] for p in relpaths], float)


# ---------------------------------------------------------------------------------------------- statistics
def auroc_stats(score, positive):
    """AUROC of `score` for positive vs the rest, Cliff's delta = 2 AUROC - 1, two-sided Mann-Whitney p."""
    from scipy.stats import mannwhitneyu
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan"), float("nan")
    u, p = mannwhitneyu(pos, neg, alternative="two-sided")
    auc = u / (len(pos) * len(neg))
    return float(auc), float(2 * auc - 1), float(p)


def logit_fe(X, y, groups, iters=50, ridge=1e-8):
    """Logistic regression with one intercept per group (fixed effects), by Newton-Raphson.
    Groups whose outcome is constant are dropped (their intercept would be infinite and they carry no
    within-group information). Returns beta, se, p for the columns of X and the number of rows/groups used."""
    from scipy.stats import norm
    keep_g = [g for g in np.unique(groups) if 0 < y[groups == g].mean() < 1]
    m = np.isin(groups, keep_g)
    X, y, groups = X[m], y[m].astype(float), groups[m]
    G = (groups[:, None] == np.array(keep_g)[None, :]).astype(float)
    D = np.hstack([X, G])
    w = np.zeros(D.shape[1])
    for _ in range(iters):
        eta = np.clip(D @ w, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        H = D.T @ (D * (p * (1 - p))[:, None]) + ridge * np.eye(D.shape[1])
        step = np.linalg.solve(H, D.T @ (y - p))
        w += step
        if np.abs(step).max() < 1e-8:
            break
    cov = np.linalg.inv(H)
    k = X.shape[1]
    beta, se = w[:k], np.sqrt(np.diag(cov)[:k])
    pval = 2 * norm.sf(np.abs(beta / se))
    return beta, se, pval, int(m.sum()), len(keep_g)


def partial_spearman(F, y):
    """Spearman partial correlation of each column of F with y, controlling for the other columns."""
    from scipy.stats import rankdata, t as tdist
    R = np.column_stack([rankdata(F[:, j]) for j in range(F.shape[1])])
    ry = rankdata(y)
    out = []
    n, k = len(y), F.shape[1]
    for j in range(k):
        Z = np.column_stack([np.ones(n), np.delete(R, j, axis=1)])
        res_x = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]
        res_y = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        r = float(np.corrcoef(res_x, res_y)[0, 1])
        df = n - 2 - (k - 1)
        tval = r * np.sqrt(df / max(1e-12, 1 - r * r))
        out.append((r, float(2 * tdist.sf(abs(tval), df))))
    return out


def deciles(v):
    """Equal-count deciles 0..9 by rank."""
    order = np.argsort(v, kind="stable")
    d = np.empty(len(v), int)
    d[order] = (np.arange(len(v)) * 10) // len(v)
    return d


def cliff_ratio(delta):
    den = float(np.mean(delta[5:]))
    return (float(delta[0]) / den) if den > 0 else float("nan"), den


# ---------------------------------------------------------------------------------------------- inputs
def load_eval_flags(out, exp, seed, n):
    p = os.path.join(out, "runs", exp, f"seed{seed}", "eval_flags.pt")
    if not os.path.exists(p):
        return None
    f = torch.load(p, map_location="cpu", weights_only=False)
    if len(f.get("clean", [])) != n:
        return None
    res = {k: np.asarray(f[k], bool) for k in ("clean", "pgd20") if k in f}
    if "aa_all" in f:
        res["aa_all"] = np.asarray(f["aa_all"], bool)
    return res


def collect_flags(out, n):
    flags = {}
    for exp, s in SINGLE.items():
        f = load_eval_flags(out, exp, s, n)
        if f:
            flags[exp] = {s: f}
    for exp in ARMS:
        for s in SEEDS:
            f = load_eval_flags(out, exp, s, n)
            if f:
                flags.setdefault(exp, {})[s] = f
    return flags


@torch.no_grad()
def val_clean_correct(out, Xv, Yv, device):
    """{arm: {seed: bool array}} clean correctness of the validation images (BN-A, eval, float32)."""
    from .data import load_stats
    from .models import build_model
    from .storage import get_syncer, rel_to_out
    mean, std = load_stats(out)
    syncer, res = get_syncer(out), {}
    for exp in ARMS:
        for s in SEEDS:
            p = os.path.join(out, "runs", exp, f"seed{s}", "checkpoints", "best.pt")
            syncer.ensure(rel_to_out(out, p))
            if not os.path.exists(p):
                continue
            ck = torch.load(p, map_location="cpu", weights_only=False)
            net = build_model(ck["cfg"], mean, std).to(device).float().eval()
            net.load_state_dict(ck["model"])
            pred = torch.cat([net(Xv[i:i + 512].to(device), bn="A").argmax(1).cpu() for i in range(0, len(Yv), 512)])
            res.setdefault(exp, {})[s] = (pred == Yv).numpy()
    return res


# ---------------------------------------------------------------------------------------------- analysis
def majority_fail(by_seed, key):
    """Failure in at least 2 of 3 seeds (in general: at least ceil(2 n / 3) of the n available seeds)."""
    fails = np.stack([~by_seed[s][key] for s in sorted(by_seed)])
    need = max(1, int(np.ceil(2 * len(by_seed) / 3)))
    return fails.sum(0) >= need


def seed_mean_acc(by_seed, key, sel):
    return float(np.mean([100.0 * by_seed[s][key][sel].mean() for s in by_seed])) if sel.any() else float("nan")


def analyse(feat, labels, flags, aa_idx, res_dir, imgs=None, val=None, quiet=False):
    """feat: dict of per-image arrays incl. s_roi; labels: np array; flags: {exp: {seed: {clean, pgd20, aa_all}}};
    aa_idx: test indices of the AutoAttack subset (order of the aa flags); imgs: uint8 test images (contact sheet);
    val: optional dict(labels, tracks, sigma, mu, correct={arm: {seed: bool}}). Writes all outputs."""
    os.makedirs(res_dir, exist_ok=True)
    n = len(labels)
    for k, src in (("z_sigma", "sigma_y"), ("z_mu", "mu_y"), ("z_s", "s_roi"), ("z_lap", "lap")):
        feat[k] = within_class_z(feat[src], labels)
    arms = [a for a in ARMS if a in flags]
    L = ["# Phase-0 Gate 1: contrast / luminance and AT failures (NOTES.md N32)\n",
         "Runs: " + ", ".join(f"{PRETTY[e]} seeds {sorted(flags[e])}" for e in flags) + "\n"]
    res = {"arms": arms}

    # G1.1
    e0 = flags["E0_standard"][0]["clean"]
    blind = {a: majority_fail(flags[a], "clean") & e0 for a in arms}
    if arms:
        blind["Universal"] = np.all([blind[a] for a in arms], axis=0)
    preds = [("-sigma_Y", -feat["sigma_y"]), ("-mu_Y", -feat["mu_y"]), ("-z_sigma", -feat["z_sigma"]),
             ("-z_mu", -feat["z_mu"]), ("-z_s", -feat["z_s"]), ("+z_s", feat["z_s"]), ("-z_Lap", -feat["z_lap"])]
    rows, auc = [], {}
    for g, b in blind.items():
        for name, score in preds:
            a_, d_, p_ = auroc_stats(score[e0], b[e0])
            auc[(g, name)] = (a_, p_)
            rows.append([PRETTY.get(g, g), int(b[e0].sum()), name, f"{a_:.3f}", f"{d_:+.3f}", f"{p_:.2g}"])
    L += [f"## G1.1 AT-Blind vs AT-Surviving on the {int(e0.sum())} images E0 classifies correctly\n",
          _md(["arm", "AT-Blind images", "score", "AUROC", "Cliff's delta", "Mann-Whitney p"], rows)]
    c1 = {a: max(auc[(a, "-z_sigma")][0], auc[(a, "-z_mu")][0]) >= AUROC_PASS for a in arms}
    res["c1"] = bool(arms) and all(c1.values())
    L.append(f"\nCondition 1 (AUROC(-z_sigma) or AUROC(-z_mu) >= {AUROC_PASS} for each arm): "
             + ", ".join(f"{PRETTY[a]} {'yes' if c1[a] else 'no'}" for a in arms)
             + f" -> **{'met' if res['c1'] else 'not met'}**\n")

    # G1.2
    dec = deciles(feat["sigma_y"])
    in_aa = np.zeros(n, bool)
    in_aa[aa_idx] = True
    aa_pos = {int(i): k for k, i in enumerate(aa_idx)}
    rows, delta = [], []
    curves = {}
    for b in range(10):
        sel = dec == b
        r = [f"D{b + 1}", f"{np.median(feat['sigma_y'][sel]):.3f}"]
        accs = {}
        for e in ("E0_standard", "E1_pgdat", *arms):
            if e in flags:
                accs[e] = seed_mean_acc(flags[e], "clean", sel)
                r.append(f"{accs[e]:.1f}")
            else:
                r.append("-")
        d_ = accs["E0_standard"] - accs["E6_dat"] if "E6_dat" in accs else float("nan")
        delta.append(d_)
        r.append(f"{d_:+.1f}")
        for e in arms:
            pg = seed_mean_acc(flags[e], "pgd20", sel)
            sub = np.array([aa_pos[i] for i in np.flatnonzero(sel & in_aa)], int)
            aa = (float(np.mean([100.0 * flags[e][s]["aa_all"][sub].mean() for s in flags[e]
                                 if "aa_all" in flags[e][s]])) if len(sub) else float("nan"))
            curves.setdefault(("pgd20", e), []).append(pg)
            r += [f"{pg:.1f}", f"{aa:.1f}"]
        for e, v in accs.items():
            curves.setdefault(("clean", e), []).append(v)
        rows.append(r)
    delta = np.array(delta)
    rho, den = cliff_ratio(delta)
    res["rho_cliff"], res["c2"] = rho, bool(np.isfinite(rho) and rho >= CLIFF_PASS)
    head = ["decile", "median sigma_Y", "E0 clean", "E1 clean"] + [f"{PRETTY[a]} clean" for a in arms] + \
           ["Delta clean E0-E6"] + [f"{PRETTY[a]} {m}" for a in arms for m in ("PGD-20", "AA (sub)")]
    L += ["## G1.2 Accuracy by RMS-contrast decile (seed means)\n", _md(head, rows),
          f"\nrho_cliff = Delta(D1) / mean Delta(D6-D10) = {delta[0]:+.2f} / {den:+.2f} = "
          f"{rho:.2f} (pass >= {CLIFF_PASS}) -> **{'met' if res['c2'] else 'not met'}**\n"]
    _plot_cliff(res_dir, curves, feat["sigma_y"], dec, arms)

    # G1.3
    Z = np.column_stack([feat[k] for k in Z_FEATURES])[e0]
    Z = Z / Z.std(0).clip(min=1e-12)
    rows, c3, pivot_drop = [], {}, {}
    for a in arms:
        for outcome, key in (("clean", "clean"), ("PGD-20", "pgd20")):
            yv = (majority_fail(flags[a], key) & e0)[e0] if key == "clean" else majority_fail(flags[a], key)[e0]
            beta, se, pv, n_used, n_cls = logit_fe(Z, yv.astype(float), labels[e0])
            ps = partial_spearman(Z, yv.astype(float))
            for j, k in enumerate(Z_FEATURES):
                rows.append([PRETTY[a], outcome, k, f"{beta[j]:+.3f}", f"[{beta[j] - 1.96 * se[j]:+.3f}, "
                             f"{beta[j] + 1.96 * se[j]:+.3f}]", f"{pv[j]:.2g}", f"{ps[j][0]:+.3f}", f"{ps[j][1]:.2g}",
                             f"{n_used} / {n_cls}"])
            if key == "clean":
                c3[a] = any(beta[j] < 0 and pv[j] < P_BETA for j in (0, 1))
                pivot_drop[a] = pv[0] > P_PIVOT_DROP and pv[1] > P_PIVOT_DROP
    res["c3_stat"] = bool(arms) and all(c3.values())
    L += ["## G1.3 Logistic regression with class fixed effects (E0-correct subset; features per SD)\n",
          _md(["arm", "outcome", "feature", "beta (log-odds per SD)", "95 % CI", "Wald p", "partial Spearman",
               "p", "images / classes used"], rows),
          f"\nCondition 3, statistical part (clean outcome: z_sigma or z_mu with beta < 0 and p < {P_BETA}, each arm): "
          + ", ".join(f"{PRETTY[a]} {'yes' if c3[a] else 'no'}" for a in arms)
          + f" -> **{'met' if res['c3_stat'] else 'not met'}**. Visual part: see gate1_dead_tracks.png.\n"]

    # G1.4
    L.append("## G1.4 Classes 19, 27, 39, 9 under E6 seed 0 (clean)\n")
    rows = []
    if "E6_dat" in flags and 0 in flags["E6_dat"]:
        ok = flags["E6_dat"][0]["clean"]
        for c in DEAD_CLASSES:
            for grp, m in (("failed", (labels == c) & ~ok), ("passed", (labels == c) & ok)):
                med = [f"{np.median(feat[k][m]):.3f}" if m.any() else "-" for k in ("sigma_y", "mu_y", "s_roi", "lap")]
                rows.append([f"{c} {CLASS_NAMES[c]}" if grp == "failed" else "", grp, int(m.sum()), *med])
        L.append(_md(["class", "E6 s0", "images", "median sigma_Y", "median mu_Y", "median s_ROI", "median Lap"], rows))
        if imgs is not None:
            _contact_sheet(res_dir, imgs, labels, ok)
            L.append("\nContact sheet: `gate1_dead_tracks.png` (per class: 10 failed, then 10 passed).\n")
    if val is not None:
        rows = []
        tr = val["tracks"]
        ids = np.unique(tr)
        t_sigma = np.array([np.median(val["sigma"][tr == t]) for t in ids])
        t_mu = np.array([np.median(val["mu"][tr == t]) for t in ids])
        from scipy.stats import spearmanr
        for a, by_seed in val["correct"].items():
            t_acc = np.array([np.mean([by_seed[s][tr == t].mean() for s in by_seed]) for t in ids])
            for nm, v in (("sigma_Y", t_sigma), ("mu_Y", t_mu)):
                r_, p_ = spearmanr(v, t_acc)
                rows.append([PRETTY[a], nm, len(ids), f"{r_:+.3f}", f"{p_:.2g}", int((t_acc < 0.5).sum())])
        L += ["\nValidation tracks (real track ids): Spearman(track median feature, track clean accuracy)\n",
              _md(["arm", "feature", "tracks", "rho", "p", "tracks below 50 % clean"], rows)]

    # verdict
    auc_s = {a: auc[(a, "-z_s")] for a in arms}
    pivot = bool(arms) and all(pivot_drop[a] and auc_s[a][0] >= AUROC_PASS and auc_s[a][1] < P_PIVOT_AUC for a in arms)
    best = max([auc[(a, k)][0] for a in arms for k in ("-z_sigma", "-z_mu", "-z_s")] or [float("nan")])
    if res["c1"] and res["c2"] and res["c3_stat"]:
        v = "PASS (pending the visual check of gate1_dead_tracks.png)"
    elif pivot:
        v = "PIVOT-TO-SCALE"
    elif not best >= AUROC_FAIL:
        v = "FAIL"
    else:
        v = "INCONCLUSIVE (no rule of N32 is met)"
    res["verdict"], res["best_auroc"] = v, best
    L.append(f"\n## Gate 1 verdict: **{v}**\n\nConditions: 1 {res['c1']}, 2 {res['c2']}, 3 (statistical) "
             f"{res['c3_stat']}; pivot rule {pivot}; best within-class AUROC {best:.3f} (FAIL below {AUROC_FAIL}).\n")
    L.append("Notes: NSR = (8/255)/sigma_Y is monotone in sigma_Y and E_AC = 1024 sigma_Y (Parseval), so they repeat "
             "sigma_Y. AUROC >= 0.65 and Cliff's delta >= 0.30 are the same threshold. The AA column uses only the "
             "first 2,000 test images.\n")
    _write_csv(res_dir, feat, labels, flags, aa_idx)
    with open(os.path.join(res_dir, "gate1_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(os.path.join(res_dir, "gate1_verdict.json"), "w") as f:
        json.dump({k: (v_ if not isinstance(v_, float) or np.isfinite(v_) else None) for k, v_ in res.items()}, f, indent=1)
    from .gate2_e5_audit import write_decision
    write_decision(res_dir)
    if not quiet:
        print("\n".join(L))
    return res


# ---------------------------------------------------------------------------------------------- outputs
def _md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def _write_csv(res_dir, feat, labels, flags, aa_idx):
    n = len(labels)
    cols = ["sigma_y", "mu_y", "nsr", "e_ac", "s_roi", "lap"] + Z_FEATURES
    pos = np.full(n, -1)
    pos[aa_idx] = np.arange(len(aa_idx))
    with open(os.path.join(res_dir, "gate1_per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        head = ["idx", "class_id"] + cols
        for e in flags:
            head += [f"{PRETTY[e]}_clean_correct_seeds", f"{PRETTY[e]}_pgd20_correct_seeds", f"{PRETTY[e]}_aa_correct_seeds"]
        w.writerow(head)
        for i in range(n):
            row = [i, int(labels[i])] + [f"{feat[c][i]:.5g}" for c in cols]
            for e, by_seed in flags.items():
                row += [sum(int(by_seed[s]["clean"][i]) for s in by_seed), sum(int(by_seed[s]["pgd20"][i]) for s in by_seed),
                        sum(int(by_seed[s]["aa_all"][pos[i]]) for s in by_seed if "aa_all" in by_seed[s]) if pos[i] >= 0 else ""]
            w.writerow(row)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _plot_cliff(res_dir, curves, sigma, dec, arms):
    plt = _plt()
    x = [float(np.median(sigma[dec == b])) for b in range(10)]
    fig, ax = plt.subplots(figsize=(7, 4))
    for (mode, e), v in curves.items():
        ax.plot(x, v, marker="o", ls="-" if mode == "clean" else "--", label=f"{PRETTY[e]} {mode}")
    ax.set_xscale("log")
    ax.set_xlabel("median RMS contrast sigma_Y of the decile (log scale)")
    ax.set_ylabel("accuracy (%)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    ax.set_title("G1.2 accuracy by contrast decile (solid: clean, dashed: PGD-20)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "gate1_contrast_cliff.png"), dpi=130)
    plt.close(fig)


def _contact_sheet(res_dir, imgs, labels, ok, k=10):
    plt = _plt()
    fig, ax = plt.subplots(2 * len(DEAD_CLASSES), k, figsize=(1.1 * k, 1.25 * 2 * len(DEAD_CLASSES)))
    for r, c in enumerate(DEAD_CLASSES):
        for g, (grp, m) in enumerate((("failed", (labels == c) & ~ok), ("passed", (labels == c) & ok))):
            idx = np.flatnonzero(m)
            pick = idx[np.linspace(0, len(idx) - 1, min(k, len(idx))).round().astype(int)] if len(idx) else []
            row = 2 * r + g
            for j in range(k):
                a = ax[row, j]
                a.set_xticks([]); a.set_yticks([])
                if j < len(pick):
                    a.imshow(imgs[pick[j]].permute(1, 2, 0).numpy())
                    a.set_title(str(int(pick[j])), fontsize=5)
                else:
                    a.axis("off")
            ax[row, 0].set_ylabel(f"{c} {grp}", fontsize=7)
    fig.suptitle("G1.4 E6 seed 0, clean: failed (upper row) vs passed (lower row) per class", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "gate1_dead_tracks.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="synthetic images and flags, CPU, seconds")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    res_dir = os.path.join(args.out, "results", "phase0_gates")
    if args.smoke:
        imgs, labels, feat, flags, aa_idx, val = synthetic_inputs()
        analyse(feat, labels, flags, aa_idx, res_dir + "_smoke", imgs=imgs, val=val)
        return
    from .common import get_device
    from .data import build_cache, cache_path_for, load_train_val, read_split_file
    from .pifd_checks import track_index
    cache = build_cache(args.data, "test", cache_path_for(args.out, "test"))
    imgs, labels = cache["imgs"], cache["labels"].numpy()
    feat = image_features(imgs.float() / 255.0)
    feat["s_roi"] = read_roi(args.data, cache["relpaths"])
    flags = collect_flags(args.out, len(labels))
    if "E0_standard" not in flags:
        raise SystemExit("E0 seed 0 eval_flags.pt is missing: evaluate E0 first")
    aa_file = os.path.join(args.out, "split", "aa_subset.txt")
    aa_idx = np.array([int(l) for l in open(aa_file) if l.strip()]) if os.path.exists(aa_file) else np.arange(2000)
    _, va = load_train_val(args.data, args.out)
    va_items = read_split_file(os.path.join(args.out, "split", "val.txt"))
    tracks, _ = track_index([r for r, _ in va_items], [l for _, l in va_items])
    Xv = va.imgs.float() / 255.0
    vf = image_features(Xv)
    val = {"labels": va.labels.numpy(), "tracks": tracks, "sigma": vf["sigma_y"], "mu": vf["mu_y"],
           "correct": val_clean_correct(args.out, Xv, va.labels, get_device(force_cpu=args.cpu))}
    analyse(feat, labels, flags, aa_idx, res_dir, imgs=imgs, val=val)
    from .storage import get_syncer
    get_syncer(args.out).push_now()


def synthetic_inputs(n_per_class=12, seed=0):
    """Synthetic data in which AT failures follow low contrast (for the smoke run and the tests)."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(NUM_CLASSES), n_per_class)
    n = len(labels)
    gain = rng.uniform(0.05, 1.0, n)
    base = torch.rand(n, 3, 32, 32, generator=torch.Generator().manual_seed(seed))
    X = (0.5 + (base - 0.5) * torch.as_tensor(gain, dtype=torch.float32).view(-1, 1, 1, 1)).clamp(0, 1)
    imgs = (X * 255).round().to(torch.uint8)
    feat = image_features(imgs.float() / 255.0)
    feat["s_roi"] = rng.uniform(25, 120, n)
    flags = {"E0_standard": {0: {"clean": np.ones(n, bool), "pgd20": rng.random(n) < 0.2,
                                 "aa_all": rng.random(2000 if n >= 2000 else n) < 0.1}},
             "E1_pgdat": {0: {"clean": rng.random(n) < 0.9, "pgd20": rng.random(n) < 0.6,
                              "aa_all": rng.random(min(n, 2000)) < 0.6}}}
    for a in ARMS:
        flags[a] = {}
        for s in SEEDS:
            pf = np.clip(0.6 - gain, 0.02, 0.9)                    # low contrast -> more clean failures
            flags[a][s] = {"clean": rng.random(n) > pf, "pgd20": rng.random(n) > pf + 0.3,
                           "aa_all": rng.random(min(n, 2000)) > 0.4}
    aa_idx = np.arange(min(n, 2000))
    tracks = np.repeat(np.arange(n // 6), 6)
    val = {"labels": labels, "tracks": tracks, "sigma": feat["sigma_y"], "mu": feat["mu_y"],
           "correct": {a: {s: flags[a][s]["clean"] for s in SEEDS} for a in ARMS}}
    return imgs, labels, feat, flags, aa_idx, val


if __name__ == "__main__":
    main()
