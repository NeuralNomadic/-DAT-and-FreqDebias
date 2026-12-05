"""Phase 0 of the class-size-aware vMF extension (CLAUDE.md §15): are rare signs less robust? No training, no GPU.

    python -m src.class_size --out $OUT [--seed 0]

The vMF extension proposes to give rare classes extra protection through the class-size term n_i of FreqDebias's
vMF posterior (FreqDebias Eq. 10). That only makes sense if rare signs actually lose more robust accuracy than common
signs. This script checks that from results that already exist:

  * n_i = number of TRAINING images of class i, counted from OUT/split/train.txt (the split every run trained on);
  * per-image clean / PGD-20 correctness of every evaluated run (`eval_flags.pt`, from best.pt, all 12,630 test
    images) and the test labels (`data_cache/test32.pt`).

Class-size groups: the 43 classes are ranked by n_i (ties broken by class id, so the grouping is deterministic) and
cut into thirds: tail = the 14 smallest classes, head = the 14 largest, mid = the 15 in between.

Outputs in OUT/results/ (suffix `_seed<k>` for k != 0):

  table_class_size.md/.csv           per method: clean and PGD-20 accuracy on tail / mid / head, balanced accuracy
                                     (mean of per-class accuracies), worst class under PGD-20, Spearman correlation
                                     between per-class PGD-20 and n_i, and the Phase 0 verdict
  table_class_size_drop.md/.csv      E5 / E6 (and E4) minus their reference (E3 / E0) on tail and head, and whether the
                                     frequency arm widens or narrows the rare-sign gap
  table_class_size_per_class.csv     every class: n_train, n_test, clean and PGD-20 per method (sorted by n_train)
  fig_class_size.png                 per-class PGD-20 accuracy vs n_train (log axis) for E3, E5, E6

Phase 0 decision (see `verdict`), judged on E5, the run the vMF branch would be added to (E3 shown for reference):
  1. rare signs are less robust:   tail gap = PGD-20(tail) − PGD-20(head) < 0, interval excludes 0;
  2. ... and not only because they are harder in general:
     robust amplification = tail gap under PGD-20 − tail gap on clean images < 0, interval excludes 0.
  Both → the robustness motivation for the n_i term is SUPPORTED. Only 1 → rare signs are harder in general (an
  imbalance problem, not a robustness-specific one; balanced-softmax-style training could still help, but the
  "rare signs collapse under attack" claim is not supported). Neither → not supported.

All intervals: 95 % bootstrap over test images (2,000 resamples; tail and head images resampled separately, paired
across metrics and runs on the same images). They cover test-image noise only, one seed, and a correlation with n_i
is not proof that n_i causes it (rare classes may also differ in appearance). The training experiment itself
(E5-vMF vs E5, against the E3-vMF control) is what tests the cause.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

from .colour_groups import _md_table, load_flags, paired_bootstrap
from .data import CLASS_NAMES, cache_path_for, read_split_file

NUM_CLASSES = 43
METRICS = ["clean", "pgd20"]
GROUPS = ["tail", "mid", "head"]
ORDER = ["E0_standard", "E1_pgdat", "E2_trades", "E3_base", "E4_fd_clean", "E5_fd_at", "E6_dat",
         "E5_fd_at_ca", "E6_dat_ca"]
ADVERSARIAL = {"E1_pgdat", "E2_trades", "E3_base", "E5_fd_at", "E6_dat", "E5_fd_at_ca", "E6_dat_ca"}
REFERENCE = {"E5_fd_at": "E3_base", "E6_dat": "E3_base", "E4_fd_clean": "E0_standard"}
DECISION_RUN = "E5_fd_at"
N_BOOT = 2000


# ---------------------------------------------------------------------------------------------- class sizes
def train_counts(out):
    """n_i: training images per class in the saved split (OUT/split/train.txt)."""
    p = os.path.join(out, "split", "train.txt")
    labels = np.array([lab for _, lab in read_split_file(p)], dtype=np.int64)
    return np.bincount(labels, minlength=NUM_CLASSES)


def size_groups(counts):
    """{group: sorted list of class ids}: thirds of the classes ranked by n_i (ties by class id)."""
    order = sorted(range(len(counts)), key=lambda c: (counts[c], c))
    k = len(counts) // 3                                   # 43 -> 14 / 15 / 14
    return {"tail": sorted(order[:k]), "mid": sorted(order[k:len(counts) - k]), "head": sorted(order[len(counts) - k:])}


# ---------------------------------------------------------------------------------------------- statistics
def per_class_acc(flags, labels, n_classes=NUM_CLASSES):
    hit = np.bincount(labels, weights=flags.astype(np.float64), minlength=n_classes)
    tot = np.bincount(labels, minlength=n_classes)
    return hit / np.maximum(tot, 1) * 100


def gap_boot(d, in_tail, in_head, rng, n_boot=N_BOOT):
    """mean(d | tail) − mean(d | head) in %, with a 95 % interval; tail and head images resampled separately.
    d is a per-image quantity (a correctness flag, or a difference of flags)."""
    dt, dh = d[in_tail].astype(np.float64), d[in_head].astype(np.float64)
    it = rng.integers(0, len(dt), size=(n_boot, len(dt)))
    ih = rng.integers(0, len(dh), size=(n_boot, len(dh)))
    boots = (dt[it].mean(1) - dh[ih].mean(1)) * 100
    return (dt.mean() - dh.mean()) * 100, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def _rank(x):
    """Average ranks along the last axis (ties get the mean rank), as Spearman needs."""
    from scipy.stats import rankdata
    return rankdata(x, axis=-1)


def spearman_boot(flags, labels, counts, rng, n_boot=N_BOOT):
    """Spearman correlation across classes between per-class accuracy and n_i, with a 95 % interval from
    resampling test images (all images jointly, then per-class accuracy recomputed)."""
    def rho(acc):                                          # acc: (..., C)
        ra, rc = _rank(acc), _rank(counts.astype(np.float64))
        ra = ra - ra.mean(-1, keepdims=True)
        rc = rc - rc.mean()
        return (ra * rc).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rc ** 2).sum())
    point = float(rho(per_class_acc(flags, labels)))
    n = len(labels)
    boots = np.empty(n_boot)
    f = flags.astype(np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = rho(per_class_acc(f[idx], labels[idx]))
    return point, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def verdict(tail_gap, amplification):
    """Phase 0 decision from two (mean, lo, hi) triples in percentage points (see the module docstring)."""
    if tail_gap[2] < 0 and amplification[2] < 0:
        return "rare signs less robust, beyond their clean gap (motivation SUPPORTED)"
    if tail_gap[2] < 0:
        return "rare signs less robust, but no more than on clean images (imbalance, not robustness-specific)"
    if tail_gap[1] > 0:
        return "rare signs MORE robust than common ones (not supported)"
    return "no clear difference (not supported)"


def drop_verdict(gap_of_delta):
    _, lo, hi = gap_of_delta
    if hi < 0:
        return "widens the rare-sign gap (rare signs gain less / lose more)"
    if lo > 0:
        return "narrows the rare-sign gap"
    return "no clear change in the rare-sign gap"


# ---------------------------------------------------------------------------------------------- output
def _write(res_dir, name, header, rows, note="", md=True):
    os.makedirs(res_dir, exist_ok=True)
    with open(os.path.join(res_dir, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    if not md:
        return ""
    text = _md_table(header, rows) + (("\n" + note + "\n") if note else "")
    with open(os.path.join(res_dir, name + ".md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def _figure(res_dir, name, counts, accs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for exp, marker in (("E3_base", "o"), ("E5_fd_at", "s"), ("E6_dat", "^")):
        if exp in accs:
            ax.scatter(counts, accs[exp], s=18, marker=marker, alpha=0.8, label=exp)
    ax.set_xscale("log")
    ax.set_xlabel("training images of the class (n_i, log scale)")
    ax.set_ylabel("PGD-20 accuracy of the class (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, name + ".png"), dpi=150)
    plt.close(fig)


def analyse(out, seed=0, quiet=False, n_boot=N_BOOT):
    """Build the tables. Returns (size_rows, drop_rows) or None if the inputs are missing."""
    cp = cache_path_for(out, "test")
    sp = os.path.join(out, "split", "train.txt")
    for p, hint in ((cp, "the test cache"), (sp, "the training split")):
        if not os.path.exists(p):
            if not quiet:
                print(f"no {hint} at {p} - run the data cell (src.make_split) first")
            return None
    labels = torch.load(cp, weights_only=False)["labels"].numpy().astype(np.int64)
    counts = train_counts(out)
    groups = size_groups(counts)
    gmask = {g: np.isin(labels, groups[g]) for g in GROUPS}
    flags = {}
    for exp in ORDER:
        f = load_flags(out, exp, seed, len(labels))
        if f is not None:
            flags[exp] = f
    if not flags:
        if not quiet:
            print("no evaluated run with per-image results (eval_flags.pt) found under", os.path.join(out, "runs"))
        return None
    res_dir = os.path.join(out, "results")
    sfx = "" if seed == 0 else f"_seed{seed}"
    rng = np.random.default_rng(0)
    fmt = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
    rng_n = lambda g: f"{counts[groups[g]].min()}–{counts[groups[g]].max()}"

    # ---- table 1: per method
    header = (["Method"] + [f"{g} (n_i {rng_n(g)}) {m}" for g in GROUPS for m in ("clean", "PGD-20")]
              + ["balanced clean", "balanced PGD-20", "worst class PGD-20", "Spearman(PGD-20, n_i)",
                 "tail gap PGD-20 (tail − head)", "robust amplification", "verdict"])
    size_rows, per_class = [], {}
    for exp, f in flags.items():
        pc = {m: per_class_acc(f[m], labels) for m in METRICS}
        per_class[exp] = pc
        row = [exp]
        for g in GROUPS:
            for m in METRICS:
                row.append(f"{f[m][gmask[g]].mean() * 100:.2f}")
        worst = int(np.argmin(pc["pgd20"]))
        row += [f"{pc['clean'].mean():.2f}", f"{pc['pgd20'].mean():.2f}",
                f"{pc['pgd20'][worst]:.2f} (class {worst}, n_i={counts[worst]})"]
        if exp in ADVERSARIAL:
            rho = spearman_boot(f["pgd20"], labels, counts, rng, n_boot)
            tail_gap = gap_boot(f["pgd20"], gmask["tail"], gmask["head"], rng, n_boot)
            # per-image (PGD-20 − clean) correctness: −1 where the attack flipped a correct image (CLAUDE.md §15.1)
            amp = gap_boot(f["pgd20"].astype(int) - f["clean"].astype(int), gmask["tail"], gmask["head"], rng, n_boot)
            row += [f"{rho[0]:+.2f} [{rho[1]:+.2f}, {rho[2]:+.2f}]", fmt(tail_gap), fmt(amp), verdict(tail_gap, amp)]
        else:
            row += ["–", "–", "–", "not adversarially trained"]
        size_rows.append(row)
    note1 = (f"Groups: the 43 classes ranked by training images n_i and cut into thirds (tail {len(groups['tail'])}, "
             f"mid {len(groups['mid'])}, head {len(groups['head'])} classes; test images: tail "
             f"{int(gmask['tail'].sum())}, mid {int(gmask['mid'].sum())}, head {int(gmask['head'].sum())}). "
             "Balanced = mean of per-class accuracies. Tail gap = PGD-20 accuracy on tail minus head classes. Robust "
             "amplification = tail gap under PGD-20 minus tail gap on clean images: < 0 means the attack costs rare "
             f"signs more than common ones. 95 % bootstrap intervals over test images ({n_boot:,} resamples). Phase 0 "
             f"decision on {DECISION_RUN}: SUPPORTED needs both intervals below 0. One seed; test-image noise only.")
    md1 = _write(res_dir, "table_class_size" + sfx, header, size_rows, note1)

    # ---- table 2: frequency arms vs reference
    header2 = ["Method", "vs", "metric", "Δ tail", "Δ head", "Δ tail − Δ head", "reading"]
    drop_rows = []
    for exp, ref in REFERENCE.items():
        if exp not in flags or ref not in flags:
            continue
        for m in METRICS:
            a, b = flags[exp][m], flags[ref][m]
            dt = paired_bootstrap(a[gmask["tail"]], b[gmask["tail"]], rng, n_boot)
            dh = paired_bootstrap(a[gmask["head"]], b[gmask["head"]], rng, n_boot)
            gd = gap_boot(a.astype(int) - b.astype(int), gmask["tail"], gmask["head"], rng, n_boot)
            drop_rows.append([exp, ref, "clean" if m == "clean" else "PGD-20", fmt(dt), fmt(dh), fmt(gd),
                              drop_verdict(gd)])
    note2 = ("Δ = method minus reference, in percentage points, on the same test images (95 % paired bootstrap). "
             "Δ tail − Δ head < 0 means the method helps common signs more than rare ones.")
    md2 = _write(res_dir, "table_class_size_drop" + sfx, header2, drop_rows, note2) if drop_rows else ""

    # ---- per-class detail + figure
    n_test = np.bincount(labels, minlength=NUM_CLASSES)
    header3 = ["class", "name", "group", "n_train", "n_test"] + [f"{e} {m}" for e in flags for m in METRICS]
    rows3 = []
    for c in sorted(range(NUM_CLASSES), key=lambda c: (counts[c], c)):
        g = next(k for k in GROUPS if c in groups[k])
        rows3.append([c, CLASS_NAMES[c], g, int(counts[c]), int(n_test[c])]
                     + [f"{per_class[e][m][c]:.2f}" for e in flags for m in METRICS])
    _write(res_dir, "table_class_size_per_class" + sfx, header3, rows3, md=False)
    _figure(res_dir, "fig_class_size" + sfx, counts, {e: per_class[e]["pgd20"] for e in per_class})

    if not quiet:
        print(f"=== robustness by class size (seed {seed}); n_i from OUT/split/train.txt ===")
        print("tail classes:", groups["tail"])
        print("head classes:", groups["head"])
        print(md1)
        if drop_rows:
            print("=== difference from the reference run ===")
            print(md2)
        dec = next((r[-1] for r in size_rows if r[0] == DECISION_RUN), None)
        print(f"Phase 0 decision ({DECISION_RUN}):", dec if dec else f"{DECISION_RUN} not evaluated yet")
    return size_rows, drop_rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    analyse(args.out, args.seed)
    from .storage import get_syncer
    get_syncer(args.out).push_now()


if __name__ == "__main__":
    main()
