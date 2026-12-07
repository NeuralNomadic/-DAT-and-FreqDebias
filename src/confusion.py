"""Which wrong class do the signs flip into? Predicted-class dump and confusion analysis (NOTES.md N31).

    python -m src.confusion --data $DATA --out $OUT [--runs E1_pgdat E3_base E5_fd_at E6_dat] [--seeds 0 1 2]
                            [--force] [--smoke]

Part A (GPU recommended). For every run and seed with a `best.pt`: predicted class of each of the 12,630 test images,
clean and under PGD-20 (exactly the §7 setting: eps 8/255, alpha 2/255, 20 steps, random start, CE; float32, BN-A,
torch seed 0). Saved to `runs/<EXP>/seed<k>/predictions.pt` and skipped next time (unless --force). The PGD random
start differs from the one `evaluate.py` drew, so PGD-20 accuracy may differ from metrics.json by a few tenths;
the difference is printed.

Part B (CPU, descriptive; nothing here is a gate). Seeds are pooled (counts summed).
  * `confusion_<EXP>_{clean,pgd20}.csv`: 43 x 43 counts, rows = true class, columns = predicted class.
  * Focus classes (white "End of ..." signs 6, 32, 41, 42 and the largest E5/E6 gaps 3, 8, 29, 30): accuracy and the
    three most frequent wrong classes, as % of the class's test images.
  * Top confusion pairs under PGD-20 per run.
  * Flips on the white signs: images E3 classifies correctly but E5 (or E6) does not, same seed, and where they go;
    and the reverse.
  * Brightness: accuracy of the white signs by luminance tercile (BT.601 mean of the 32 x 32 image, terciles over
    the 360 white test images), against the same terciles for all other classes.
  * `fig_confusion_pgd20.png`: row-normalised PGD-20 errors (diagonal removed) for E3, E5, E6.
Outputs in OUT/results/confusion/ (`confusion_report.md` holds all tables).
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

from .attacks import pgd
from .common import fp32_ctx, get_device, read_json, run_dir, set_seed
from .data import CLASS_NAMES, COLOUR_GROUPS, NUM_CLASSES

RUNS = ["E1_pgdat", "E3_base", "E5_fd_at", "E6_dat"]
SEEDS = [0, 1, 2]
EPS, ALPHA, STEPS = 8 / 255, 2 / 255, 20
WHITE = sorted(COLOUR_GROUPS["white"])          # 6, 32, 41, 42
FOCUS = WHITE + [3, 8, 29, 30]
MODES = ["clean", "pgd20"]
PRETTY = {"E1_pgdat": "E1 PGD-AT", "E3_base": "E3 Base-AT", "E5_fd_at": "E5 FD-AT", "E6_dat": "E6 DAT"}


# ---------------------------------------------------------------------------------------------- Part A
def predict_all(model, X, Y, device, bs=256, steps=STEPS):
    """Clean and PGD-20 predicted classes (int64, CPU) for every image."""
    model.eval()
    clean, adv = [], []
    for i in range(0, len(Y), bs):
        x = X[i:i + bs].to(device).float()
        y = Y[i:i + bs].to(device)
        with torch.no_grad(), fp32_ctx(device):
            clean.append(model(x, bn="A").argmax(1).cpu())
        x_adv = pgd(model, x, y, EPS, ALPHA, steps, True, "ce")       # §7 PGD-20
        with torch.no_grad(), fp32_ctx(device):
            adv.append(model(x_adv, bn="A").argmax(1).cpu())
    return torch.cat(clean), torch.cat(adv)


def dump_predictions(data, out, runs, seeds, device, force=False):
    from .data import load_stats, load_test
    from .metrics import dataset_tensors
    from .models import build_model
    from .storage import get_syncer, rel_to_out
    X, Y = dataset_tensors(load_test(data, out))
    mean, std = load_stats(out)
    syncer = get_syncer(out)
    for exp in runs:
        for s in seeds:
            rd = run_dir(out, exp, s)
            path = os.path.join(rd, "predictions.pt")
            if os.path.exists(path) and not force:
                continue
            ck_path = os.path.join(rd, "checkpoints", "best.pt")
            syncer.ensure(rel_to_out(out, ck_path))
            if not os.path.exists(ck_path):
                continue
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            model = build_model(ck["cfg"], mean, std).to(device).float().eval()
            model.load_state_dict(ck["model"])
            set_seed(0)
            clean, adv = predict_all(model, X, Y, device)
            acc = {m: round(100.0 * float((p == Y).float().mean()), 2) for m, p in (("clean", clean), ("pgd20", adv))}
            ref = read_json(os.path.join(rd, "metrics.json"), {}) or {}
            torch.save({"clean": clean.to(torch.int8), "pgd20": adv.to(torch.int8), "acc": acc,
                        "best_epoch": ck.get("epoch")}, path)
            note = "  ".join(f"{m} {acc[m]:.2f} (metrics.json {ref.get(m, float('nan'))})" for m in MODES)
            print(f"[confusion] {exp} seed {s}: {note}", flush=True)
            syncer.maybe_push()


# ---------------------------------------------------------------------------------------------- Part B
def load_predictions(out, runs, seeds, n):
    """{exp: {seed: {"clean": np.int64[n], "pgd20": ...}}} for the predictions that exist."""
    preds = {}
    for exp in runs:
        for s in seeds:
            p = os.path.join(run_dir(out, exp, s), "predictions.pt")
            if os.path.exists(p):
                d = torch.load(p, weights_only=False)
                if len(d["clean"]) == n:
                    preds.setdefault(exp, {})[s] = {m: d[m].long().numpy() for m in MODES}
    return preds


def confusion(y, pred, k=NUM_CLASSES):
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def pooled(y, by_seed, mode):
    return sum(confusion(y, d[mode]) for d in by_seed.values())


def top_wrong(C, c, k=3):
    """The k most frequent wrong predictions for true class c: [(class, % of the class's images)]."""
    row = C[c].astype(float)
    tot = row.sum()
    row[c] = -1
    order = [j for j in np.argsort(-row) if row[j] > 0][:k]
    return [(int(j), 100.0 * row[j] / tot) for j in order]


def luminance(X):
    w = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (X * w).sum(1).flatten(1).mean(1).numpy()


def brightness_table(y, lum, preds, mode):
    """Accuracy (seed mean) by luminance tercile; terciles fixed on the white test images."""
    white = np.isin(y, WHITE)
    edges = np.quantile(lum[white], [1 / 3, 2 / 3])
    terc = np.digitize(lum, edges)                       # 0 dark, 1 mid, 2 bright
    rows = []
    for exp, by_seed in preds.items():
        for grp, sel in (("white", white), ("other classes", ~white)):
            accs = []
            for t in range(3):
                m = sel & (terc == t)
                accs.append(np.mean([100.0 * (d[mode][m] == y[m]).mean() for d in by_seed.values()]) if m.any() else np.nan)
            rows.append([PRETTY.get(exp, exp), grp, *[f"{a:.1f}" for a in accs]])
    n = [int((white & (terc == t)).sum()) for t in range(3)]
    return rows, edges, n


def flips(y, preds, a, b, mode, classes):
    """Images (in `classes`) right under run a but wrong under run b, same seed, pooled: count, where they go."""
    lost, gained, dest = 0, 0, np.zeros(NUM_CLASSES, int)
    common = sorted(set(preds.get(a, {})) & set(preds.get(b, {})))
    sel = np.isin(y, classes)
    for s in common:
        pa, pb = preds[a][s][mode], preds[b][s][mode]
        lose = sel & (pa == y) & (pb != y)
        gain = sel & (pa != y) & (pb == y)
        lost += int(lose.sum())
        gained += int(gain.sum())
        dest += np.bincount(pb[lose], minlength=NUM_CLASSES)
    return common, lost, gained, dest


def _md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def _name(c):
    return f"{c} {CLASS_NAMES[c]}"


def _wrong_str(lst):
    return "; ".join(f"{_name(j)} {p:.1f} %" for j, p in lst) or "-"


def _heatmaps(res_dir, y, preds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = [e for e in ("E3_base", "E5_fd_at", "E6_dat") if e in preds]
    if not shown:
        return None
    fig, ax = plt.subplots(1, len(shown), figsize=(5.2 * len(shown), 5), squeeze=False)
    for a, e in zip(ax[0], shown):
        C = pooled(y, preds[e], "pgd20").astype(float)
        R = C / C.sum(1, keepdims=True).clip(min=1)
        np.fill_diagonal(R, np.nan)
        im = a.imshow(100 * R, cmap="magma_r", vmin=0, vmax=30)
        a.set_title(f"{PRETTY[e]}: PGD-20 errors ({len(preds[e])} seeds)", fontsize=9)
        a.set_xlabel("predicted class"); a.set_ylabel("true class")
        a.set_xticks(range(0, 43, 3)); a.set_yticks(range(0, 43, 3))
        for c in WHITE:
            a.axhline(c, color="C0", lw=0.4, alpha=0.6)
    fig.colorbar(im, ax=ax[0].tolist(), fraction=0.015, label="% of the true class's images")
    path = os.path.join(res_dir, "fig_confusion_pgd20.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def analyse(y, X, preds, res_dir, quiet=False):
    """Part B on labels y (np.int64), test images X (float, for luminance) and the predictions dict."""
    os.makedirs(res_dir, exist_ok=True)
    L = ["# Confusion analysis (NOTES.md N31; descriptive)\n",
         "Predicted classes of the 12,630 test images, clean and under PGD-20 (eps 8/255), from each run's best.pt. "
         "Seeds pooled. Percentages are shares of the true class's test images.\n",
         "Runs: " + ", ".join(f"{PRETTY.get(e, e)} (seeds {sorted(d)})" for e, d in preds.items()) + "\n"]
    for e, by_seed in preds.items():
        for m in MODES:
            C = pooled(y, by_seed, m)
            with open(os.path.join(res_dir, f"confusion_{e}_{m}.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["true\\pred"] + list(range(NUM_CLASSES)))
                for c in range(NUM_CLASSES):
                    w.writerow([c] + C[c].tolist())

    for m in MODES:
        L.append(f"## Focus classes, {m}: accuracy and the 3 most frequent wrong classes\n")
        rows = []
        for c in FOCUS:
            for e, by_seed in preds.items():
                C = pooled(y, by_seed, m)
                acc = 100.0 * C[c, c] / max(C[c].sum(), 1)
                rows.append([_name(c) if e == next(iter(preds)) else "", PRETTY.get(e, e), f"{acc:.1f}",
                             _wrong_str(top_wrong(C, c))])
        L.append(_md(["true class", "run", "accuracy", "most frequent wrong predictions"], rows))

    L.append("## Top 15 confusion pairs under PGD-20 (share of the true class's images)\n")
    for e, by_seed in preds.items():
        C = pooled(y, by_seed, "pgd20").astype(float)
        R = C / C.sum(1, keepdims=True).clip(min=1)
        np.fill_diagonal(R, 0)
        idx = np.dstack(np.unravel_index(np.argsort(-R, axis=None)[:15], R.shape))[0]
        L.append(f"### {PRETTY.get(e, e)}\n")
        L.append(_md(["true", "predicted as", "%"], [[_name(i), _name(j), f"{100 * R[i, j]:.1f}"] for i, j in idx]))

    L.append("## White signs (6, 32, 41, 42): flips relative to E3, same seed\n")
    rows = []
    for b in ("E5_fd_at", "E6_dat", "E1_pgdat"):
        for m in MODES:
            common, lost, gained, dest = flips(y, preds, "E3_base", b, m, WHITE)
            if not common:
                continue
            top = [(int(j), int(dest[j])) for j in np.argsort(-dest)[:4] if dest[j] > 0]
            rows.append([PRETTY[b], m, str(common), lost, gained, gained - lost,
                         "; ".join(f"{_name(j)} ({k})" for j, k in top) or "-"])
    L.append(_md(["run vs E3", "mode", "seeds", "right under E3, wrong here", "wrong under E3, right here", "net",
                  "where the lost images go (count)"], rows))

    lum = luminance(X)
    for m in MODES:
        rows, edges, n = brightness_table(y, lum, preds, m)
        L.append(f"## Accuracy by image brightness, {m} (seed mean)\n")
        L.append(f"Luminance terciles fixed on the white test images: dark < {edges[0]:.3f} <= mid < {edges[1]:.3f} "
                 f"<= bright (white images per tercile: {n}).\n")
        L.append(_md(["run", "classes", "dark", "mid", "bright"], rows))

    fig = _heatmaps(res_dir, y, preds)
    if fig:
        L.append(f"\nHeatmap: `{os.path.basename(fig)}`.\n")
    text = "\n".join(L)
    with open(os.path.join(res_dir, "confusion_report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    if not quiet:
        print(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--force", action="store_true", help="recompute predictions even if predictions.pt exists")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="synthetic test set, untrained models, 2 PGD steps, CPU")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    device = get_device(force_cpu=args.cpu or args.smoke)
    if args.smoke:
        from .data import synthetic_test
        from .metrics import dataset_tensors
        from .models import ResNet18
        X, Y = dataset_tensors(synthetic_test(64))
        preds = {}
        for k, e in enumerate(("E3_base", "E5_fd_at", "E6_dat")):
            torch.manual_seed(k)
            net = ResNet18(dual_bn=False).eval()
            preds[e] = {0: dict(zip(MODES, (p.numpy() for p in predict_all(net, X, Y, device, steps=2))))}
        analyse(Y.numpy(), X, preds, os.path.join(args.out, "results", "confusion_smoke"))
        return
    dump_predictions(args.data, args.out, args.runs, args.seeds, device, args.force)
    from .data import load_test
    from .metrics import dataset_tensors
    X, Y = dataset_tensors(load_test(args.data, args.out))
    preds = load_predictions(args.out, args.runs, args.seeds, len(Y))
    if not preds:
        raise SystemExit("no predictions found: no best.pt for the requested runs")
    analyse(Y.numpy(), X, preds, os.path.join(args.out, "results", "confusion"))
    from .storage import get_syncer
    get_syncer(args.out).push_now()


if __name__ == "__main__":
    main()
