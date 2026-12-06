"""Phase-0 gate for TDS-AT (template-discriminative spectral mixing; NOTES.md N28): three checks, CPU only.

    python -m src.template_checks --data $DATA --out $OUT [--icons DIR] [--checks 0.1 0.2 0.3]

Nothing is trained and no checkpoint is loaded. Inputs that already exist: the 32x32 training cache and split, E5's
Fo-Mixup band masks (`data_cache/fomixup_masks.pt`, from the frozen E0 model, §6.3) and the per-image test results
of E3, E5, E6 (`eval_flags.pt`, every available seed). Masks and distances follow `src/tds.py` exactly.

Templates T_c (43 x 3 x 32 x 32 in [0, 1])
  --icons DIR  the official StVO pictograms, one per class, named by class id (`0.png` ... `42.png`, or `00.png`).
               Alpha is composited on mid-grey (0.5) and the icon is resized to 32 x 32 (the orbit's scales 0.80-1.00
               then model the crop margin). Not in the repository: the student supplies them.
  default      the mean of each class's training images (the saved split): a data-derived stand-in, so the gate can
               run before the icons exist. A result from mean templates is provisional; re-run with --icons.

Check 0.1  d_min_c = min_{c' != c} d_{c,c'} (TDS cosine distance). Spearman(d_min_c, per-class PGD-20) over the 43
           classes for E3, E5 and E6, per-class accuracy averaged over the available seeds (each seed also shown).
           The p-value treats classes as the units (two-sided, scipy).
           PASS: rho > 0.30 and p < 0.05 for each of E3, E5 and E6.
           Secondary, not used for the gate: the same with a pixel distance of the standardised templates (keeps the
           layout information the amplitude-only S_c discards).
Check 0.2  H_c = the top q = 35 % of D_c's 3 x 32 x 32 values (the spectral budget P_c protects). For each training
           image and each of its 3 stored E5 masks B: exposure = sum_{H_c} D_c (1 - B) / sum_{H_c} D_c (E5 mixes
           outside B, §6.4); averaged over the 3 masks, then over the class's images. White "End of ..." signs
           (6, 32, 41, 42) vs blue and yellow signs (33-40, 12): one-sided exact permutation test over the 13 classes
           (all 715 splits into 4 + 9).
           PASS: white mean > blue/yellow mean, p < 0.05.
           Specificity, reported with the verdict: the same exposure with S_c (the template's whole log-amplitude
           spectrum) as weights. If white signs expose more of everything, the excess is not about discriminative
           content.
Check 0.3  figures/template_check_grid.png, white signs 6, 32, 41, 42 and warning signs 24, 27, 30: original,
           E5 Fo-Mixup, E7a TDS-Same, E7b TDS-Cross (all at xi = 0.5 with no amplitude noise, so only the mix
           differs), E5's mask B, the TDS protection mask P_c (channel mean) and the template. Visual check: strokes
           and pictograms stay crisp in the TDS columns while illumination and contrast change.

Gate: train a TDS variant only if Checks 0.1 and 0.2 both PASS.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import torch

from .class_size import per_class_acc
from .colour_groups import load_flags
from .data import CLASS_NAMES, COLOUR_GROUPS, cache_path_for, load_train_val
from .fomixup import band_mask, fomixup
from .fourier import N
from .tds import Q_PROTECT, build_masks, tds_mix

NUM_CLASSES = 43
RUNS = ["E3_base", "E5_fd_at", "E6_dat"]
SEEDS = [0, 1, 2]
WHITE = sorted(COLOUR_GROUPS["white"])                                    # 6, 32, 41, 42
BLUE_YELLOW = sorted(COLOUR_GROUPS["blue"] + COLOUR_GROUPS["yellow"])     # 12, 33-40
GRID_CLASSES = [6, 32, 41, 42, 24, 27, 30]
RHO_MIN, P_MAX = 0.30, 0.05


# ---------------------------------------------------------------------------------------------- templates
def templates_from_mean(imgs_uint8: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """T_c = mean training image of class c, float 43 x 3 x 32 x 32 in [0, 1]."""
    x = imgs_uint8.float() / 255.0
    T = torch.zeros(NUM_CLASSES, *x.shape[1:])
    T.index_add_(0, labels, x)
    cnt = torch.bincount(labels, minlength=NUM_CLASSES).clamp(min=1).float()
    return T / cnt.view(-1, 1, 1, 1)


def templates_from_icons(folder: str) -> torch.Tensor:
    """One StVO icon per class (`<id>.png`, `<id:02d>.png` or `<id:05d>.png`), alpha on grey 0.5, resized to 32x32."""
    from PIL import Image
    T = torch.empty(NUM_CLASSES, 3, N, N)
    for c in range(NUM_CLASSES):
        path = next((os.path.join(folder, f) for f in (f"{c}.png", f"{c:02d}.png", f"{c:05d}.png")
                     if os.path.exists(os.path.join(folder, f))), None)
        if path is None:
            raise FileNotFoundError(f"no icon for class {c} ({CLASS_NAMES[c]}) in {folder}")
        im = Image.open(path).convert("RGBA")
        bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
        im = Image.alpha_composite(bg, im).convert("RGB").resize((N, N), Image.BILINEAR)
        T[c] = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return T


def pixel_distance(T: torch.Tensor) -> torch.Tensor:
    """Secondary distance: L2 between templates standardised to zero mean and unit norm (brightness and contrast
    removed). By Parseval this is the complex-spectrum distance / 32, so it keeps layout (phase) information."""
    Z = T - T.mean(dim=(1, 2, 3), keepdim=True)
    Z = (Z / Z.flatten(1).norm(dim=1).clamp(min=1e-8).view(-1, 1, 1, 1)).flatten(1).double()
    return torch.cdist(Z, Z).float()


def nearest(dist: torch.Tensor):
    """d_min_c and nn(c), excluding c itself."""
    d = dist.clone()
    d.fill_diagonal_(float("inf"))
    dmin, nn = d.min(dim=1)
    return dmin, nn


# ---------------------------------------------------------------------------------------------- statistics
def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return float(getattr(r, "statistic", getattr(r, "correlation", np.nan))), float(r.pvalue)


def permutation_test(values, group_a, group_b):
    """One-sided exact test over classes: share of relabellings with mean(A) - mean(B) >= the observed difference."""
    a, b = list(group_a), list(group_b)
    pool = np.array(a + b)
    v = np.asarray(values, dtype=float)
    obs = v[a].mean() - v[b].mean()
    count = total = 0
    for pick in itertools.combinations(range(len(pool)), len(a)):
        m = np.zeros(len(pool), bool)
        m[list(pick)] = True
        count += (v[pool[m]].mean() - v[pool[~m]].mean()) >= obs - 1e-12
        total += 1
    return obs, count / total


def top_q_weights(E: torch.Tensor, q: float = Q_PROTECT) -> torch.Tensor:
    """Keep each class's top q fraction of values of E (C x 3 x 32 x 32), zero elsewhere, normalised to sum 1."""
    flat = E.flatten(1)
    thr = torch.quantile(flat, 1.0 - q, dim=1, keepdim=True)
    W = torch.where(flat >= thr, flat, torch.zeros_like(flat))
    return (W / W.sum(1, keepdim=True).clamp(min=1e-12)).view_as(E)


def class_exposure(seg_cluster, top_clusters, labels, W, bs=4096):
    """Per class: mean over its images and over each image's stored masks of 1 - sum(W_c * B).
    W: C x 3 x 32 x 32, each class summing to 1; B (1 = amplitude kept, Eq. 1) is shared by the 3 channels."""
    tot = torch.zeros(NUM_CLASSES, dtype=torch.float64)
    for s in range(0, len(labels), bs):
        sc, lab, top = seg_cluster[s:s + bs], labels[s:s + bs], top_clusters[s:s + bs]
        w = W[lab]                                                                # b x 3 x 32 x 32
        e = torch.zeros(len(lab), dtype=torch.float64)
        for m in range(top.shape[1]):
            B = band_mask(sc, top[:, m])                                          # b x 1 x 32 x 32
            e += (1.0 - (w * B).sum((1, 2, 3))).double()
        tot.index_add_(0, lab, e / top.shape[1])
    cnt = torch.bincount(labels, minlength=NUM_CLASSES).double()
    out = (tot / cnt.clamp(min=1)).numpy()
    out[cnt.numpy() == 0] = np.nan
    return out


# ---------------------------------------------------------------------------------------------- the checks
def check01(out, dmin, seeds=SEEDS, runs=RUNS):
    """Spearman(d_min, per-class PGD-20) per run: seed-averaged accuracy (the gate) and each seed."""
    labels = torch.load(cache_path_for(out, "test"), weights_only=False)["labels"].numpy().astype(np.int64)
    rows, verdicts = [], {}
    for exp in runs:
        accs = []
        for s in seeds:
            f = load_flags(out, exp, s, len(labels))
            if f is None:
                continue
            accs.append(per_class_acc(f["pgd20"], labels))
            rho, p = spearman(dmin, accs[-1])
            rows.append([exp, f"seed {s}", f"{rho:+.2f}", f"{p:.3f}", ""])
        if accs:
            rho, p = spearman(dmin, np.mean(accs, 0))
            verdicts[exp] = rho > RHO_MIN and p < P_MAX
            rows.append([exp, f"mean of {len(accs)} seed(s)", f"{rho:+.2f}", f"{p:.3f}",
                         "PASS" if verdicts[exp] else "fail"])
    passed = len(verdicts) == len(runs) and all(verdicts.values())
    return rows, passed


def check02(seg_cluster, top_clusters, labels, D, S):
    """High-D_c energy left unprotected by E5's masks, white vs blue/yellow; S_c-weighted exposure as control."""
    disc = class_exposure(seg_cluster, top_clusters, labels, top_q_weights(D))
    ctrl = class_exposure(seg_cluster, top_clusters, labels, S / S.flatten(1).sum(1).view(-1, 1, 1, 1))
    diff, p = permutation_test(disc, WHITE, BLUE_YELLOW)
    ex_diff, ex_p = permutation_test(disc - ctrl, WHITE, BLUE_YELLOW)
    passed = bool(diff > 0 and p < P_MAX)
    return {"disc": disc, "ctrl": ctrl, "diff": diff, "p": p, "excess_diff": ex_diff, "excess_p": ex_p,
            "passed": passed, "specific": passed and ex_diff > 0 and ex_p < P_MAX}


@torch.no_grad()
def grid(out, ds, masks, T, tds):
    """Check 0.3: one row per class in GRID_CLASSES (first training image, seeded random partners)."""
    from .make_grids import _save_grid
    g = torch.Generator().manual_seed(1234)
    rows = []
    for c in GRID_CLASSES:
        pool = ds.class_to_indices[c]
        if len(pool) == 0:
            continue
        i = int(pool[0])
        j_same = int(pool[1 + torch.randint(len(pool) - 1, (1,), generator=g)]) if len(pool) > 1 else i
        j_cross = int(torch.randint(len(ds.labels), (1,), generator=g))
        x, xs, xc = (ds.imgs[[k]].float() / 255.0 for k in (i, j_same, j_cross))
        B = band_mask(masks["seg_cluster"][[i]], masks["top_clusters"][[i], 0])
        ones = torch.ones_like(x)
        fm = fomixup(x, xs, B, xi=0.5, p=ones)
        same = tds_mix(x, xs, tds["P_same"][[c]], xi=0.5, p=ones)
        cross = tds_mix(x, xc, tds["P_cross"][[c]], xi=0.5, p=ones)
        rows.append([x[0], fm[0], same[0], cross[0], B[0], tds["P_same"][c].mean(0, keepdim=True), T[c]])
    titles = ["original", "E5 Fo-Mixup", "E7a TDS-Same", "E7b TDS-Cross", "E5 mask B (kept)", "TDS P_c (kept)",
              "template"]
    path = os.path.join(out, "figures", "template_check_grid.png")
    _save_grid(rows, titles, path, "Check 0.3 (xi = 0.5, no amplitude noise)")
    return path


def _md(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def run(data, out, icons=None, checks=("0.1", "0.2", "0.3"), quiet=False):
    """Run the requested checks; write OUT/results/template_checks.md; return {check: passed}."""
    from .storage import get_syncer, rel_to_out
    ds, _ = load_train_val(data, out)
    T = templates_from_icons(icons) if icons else templates_from_mean(ds.imgs, ds.labels)
    tds = build_masks(T)
    dmin, nn = nearest(tds["d"])
    src = f"StVO icons from {icons}" if icons else "class-mean training images (provisional; re-run with --icons)"
    report = [f"# Phase-0 gate for TDS-AT\n\nTemplates: {src}\n"]
    result = {}

    nn_rows = [[c, CLASS_NAMES[c], int(nn[c]), CLASS_NAMES[int(nn[c])], f"{float(dmin[c]):.4f}"]
               for c in sorted(range(NUM_CLASSES), key=lambda c: float(dmin[c]))]
    report += ["## Closest look-alike per class (TDS cosine distance, ascending)\n",
               _md(["class", "name", "nn", "nn name", "d_min"], nn_rows)]

    if "0.1" in checks:
        rows, passed = check01(out, dmin.numpy())
        sec_rows, _ = check01(out, nearest(pixel_distance(T))[0].numpy())
        result["0.1"] = passed
        report += ["## Check 0.1: Spearman(d_min, per-class PGD-20)\n",
                   _md(["run", "accuracy", "rho", "p", "verdict"], rows),
                   f"\nPASS needs rho > {RHO_MIN} and p < {P_MAX} for each of E3, E5, E6 (seed-averaged).\n",
                   "\nSecondary (pixel distance of standardised templates; not used for the gate):\n",
                   _md(["run", "accuracy", "rho", "p", ""], [r[:4] + [""] for r in sec_rows]),
                   f"\n**Check 0.1: {'PASS' if passed else 'FAIL'}**\n"]

    if "0.2" in checks or "0.3" in checks:
        mp = os.path.join(out, "data_cache", "fomixup_masks.pt")
        get_syncer(out).ensure(rel_to_out(out, mp))
        masks = torch.load(mp, weights_only=False)
        if masks.get("smoke") or len(masks["seg_cluster"]) != len(ds.labels):
            raise RuntimeError(f"{mp} does not match the training split (smoke run or stale masks)")

    if "0.2" in checks:
        r = check02(masks["seg_cluster"], masks["top_clusters"], ds.labels, tds["D"], tds["S"])
        result["0.2"] = r["passed"]
        rows = [[c, CLASS_NAMES[c], "white" if c in WHITE else "blue/yellow", f"{r['disc'][c]:.3f}",
                 f"{r['ctrl'][c]:.3f}", f"{r['disc'][c] - r['ctrl'][c]:+.3f}"] for c in WHITE + BLUE_YELLOW]
        verdict = "PASS" if r["passed"] else "FAIL"
        if r["passed"]:
            verdict += (" (discriminative-specific)" if r["specific"] else
                        " (but not specific: white signs expose more of their whole spectrum too)")
        report += ["## Check 0.2: high-D_c energy E5 leaves unprotected (1 - B)\n",
                   _md(["class", "name", "group", "exposure top-35 % D_c", "exposure whole S_c", "excess"], rows),
                   f"\nWhite mean {np.mean(r['disc'][WHITE]):.3f} vs blue/yellow mean "
                   f"{np.mean(r['disc'][BLUE_YELLOW]):.3f}: difference {r['diff']:+.3f}, exact one-sided "
                   f"permutation p = {r['p']:.4f} (715 splits).\n",
                   f"Specificity (excess = discriminative - whole-spectrum exposure): difference "
                   f"{r['excess_diff']:+.3f}, p = {r['excess_p']:.4f}.\n",
                   f"\n**Check 0.2: {verdict}**\n"]

    if "0.3" in checks:
        report += [f"## Check 0.3: visual grid\n\nSaved {grid(out, ds, masks, T, tds)}\n"]

    if {"0.1", "0.2"} <= set(result):
        report.append(f"\n## Gate: {'OPEN (0.1 and 0.2 pass)' if result['0.1'] and result['0.2'] else 'CLOSED'}\n")
    text = "\n".join(report)
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    with open(os.path.join(out, "results", "template_checks.md"), "w", encoding="utf-8") as f:
        f.write(text)
    if not quiet:
        print(text)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--icons", default=None, help="folder with one StVO icon per class (0.png ... 42.png)")
    ap.add_argument("--checks", nargs="+", default=["0.1", "0.2", "0.3"], choices=["0.1", "0.2", "0.3"])
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    run(args.data, args.out, args.icons, args.checks)
    from .storage import get_syncer
    get_syncer(args.out).push_now()


if __name__ == "__main__":
    main()
