"""Phase 0 of the class-size-aware vMF extension (CLAUDE.md §15): robustness by class size."""
import os

import numpy as np
import torch

from src import class_size, data

# GTSRB-like long tail: 43 classes with 150 ... 2000 training images
COUNTS = np.linspace(150, 2000, 43).astype(int)[np.random.default_rng(0).permutation(43)]


def _fake_out(tmp_path, runs, n_test_per_class=120):
    out = str(tmp_path / "out")
    os.makedirs(os.path.join(out, "data_cache"))
    data.write_split_file([(f"{c:05d}/x_{i}.ppm", c) for c in range(43) for i in range(COUNTS[c])],
                          os.path.join(out, "split", "train.txt"))
    labels = np.repeat(np.arange(43), n_test_per_class)
    torch.save({"labels": torch.tensor(labels)}, data.cache_path_for(out, "test"))
    for exp, fn in runs.items():
        clean, pgd = fn(labels)
        d = os.path.join(out, "runs", exp, "seed0")
        os.makedirs(d)
        torch.save({"clean": torch.tensor(clean), "pgd20": torch.tensor(pgd)}, os.path.join(d, "eval_flags.pt"))
    return out, labels


def test_size_groups_are_thirds_by_count():
    g = class_size.size_groups(COUNTS)
    assert [len(g[k]) for k in ("tail", "mid", "head")] == [14, 15, 14]
    assert sorted(g["tail"] + g["mid"] + g["head"]) == list(range(43))
    assert COUNTS[g["tail"]].max() <= COUNTS[g["mid"]].min() <= COUNTS[g["mid"]].max() <= COUNTS[g["head"]].min()


def test_train_counts_read_from_split(tmp_path):
    out, _ = _fake_out(tmp_path, {})
    assert (class_size.train_counts(out) == COUNTS).all()


def _runs(rng):
    tail = set(class_size.size_groups(COUNTS)["tail"])

    def base(labels):                                    # 90 % clean, 65 % PGD-20 everywhere
        c = rng.random(len(labels)) < 0.90
        return c, c & (rng.random(len(labels)) < 0.72)

    def rare_collapse(labels):                           # same clean accuracy, but the attack breaks rare signs more
        c, p = base(labels)
        is_tail = np.isin(labels, list(tail))
        return c, p & ~(is_tail & (rng.random(len(labels)) < 0.4))

    def rare_harder(labels):                             # rare signs are harder on clean images; the attack costs the same
        c = rng.random(len(labels)) < np.where(np.isin(labels, list(tail)), 0.70, 0.95)
        return c, c & (rng.random(len(labels)) < 0.72)
    return base, rare_collapse, rare_harder


def test_phase0_verdicts(tmp_path):
    base, rare_collapse, rare_harder = _runs(np.random.default_rng(1))
    out, _ = _fake_out(tmp_path, {"E3_base": base, "E5_fd_at": rare_collapse, "E6_dat": rare_harder,
                                  "E0_standard": base})
    size_rows, drop_rows = class_size.analyse(out, quiet=True, n_boot=300)
    v = {r[0]: r[-1] for r in size_rows}
    assert "SUPPORTED" in v["E5_fd_at"]
    assert v["E6_dat"].startswith("rare signs less robust, but no more than on clean")
    assert v["E3_base"].startswith("no clear difference")
    assert v["E0_standard"] == "not adversarially trained"
    # E5 vs E3 under PGD-20: rare signs lose, common signs do not -> the gap widens
    d = {(r[0], r[2]): r[-1] for r in drop_rows}
    assert d[("E5_fd_at", "PGD-20")].startswith("widens")
    for name in ("table_class_size.md", "table_class_size_drop.md", "table_class_size_per_class.csv",
                 "fig_class_size.png"):
        assert os.path.exists(os.path.join(out, "results", name)), name


def test_spearman_detects_size_dependence():
    rng = np.random.default_rng(2)
    labels = np.repeat(np.arange(43), 150)
    p = np.interp(COUNTS, (COUNTS.min(), COUNTS.max()), (0.4, 0.9))[labels]      # accuracy rises with n_i
    rho = class_size.spearman_boot(rng.random(len(labels)) < p, labels, COUNTS, rng, n_boot=200)
    assert rho[0] > 0.7 and rho[1] > 0
    flat = class_size.spearman_boot(rng.random(len(labels)) < 0.7, labels, COUNTS, rng, n_boot=200)
    assert flat[1] < 0 < flat[2]


def test_verdict_rules():
    V = class_size.verdict
    assert "SUPPORTED" in V((-8.0, -10.0, -6.0), (-5.0, -7.0, -3.0))
    assert "no more than on clean" in V((-8.0, -10.0, -6.0), (-1.0, -3.0, +1.0))
    assert "MORE robust" in V((+3.0, +1.0, +5.0), (+1.0, -1.0, +3.0))
    assert "no clear difference" in V((-1.0, -3.0, +1.0), (-2.0, -4.0, -0.5))
