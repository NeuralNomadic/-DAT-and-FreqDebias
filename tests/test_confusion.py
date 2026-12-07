"""Tests for the confusion analysis (src/confusion.py, NOTES.md N31). Synthetic data, CPU."""
import os

import numpy as np
import torch

from src import confusion as cf


def test_confusion_counts_rows_true_columns_predicted():
    y = np.array([0, 0, 1, 2, 2, 2])
    p = np.array([0, 1, 1, 2, 0, 0])
    C = cf.confusion(y, p, k=3)
    assert C.tolist() == [[1, 1, 0], [0, 1, 0], [2, 0, 1]]
    assert C.sum() == len(y)


def test_top_wrong_excludes_correct_class_and_uses_class_share():
    C = np.array([[5, 3, 2], [0, 10, 0], [0, 0, 1]])
    assert cf.top_wrong(C, 0, k=3) == [(1, 30.0), (2, 20.0)]
    assert cf.top_wrong(C, 1) == []


def test_flips_counts_lost_and_gained_on_the_same_seed():
    y = np.array([6, 6, 32, 1])
    preds = {"E3_base": {0: {"clean": np.array([6, 0, 32, 1])}, 1: {"clean": np.array([6, 6, 32, 1])}},
             "E5_fd_at": {0: {"clean": np.array([7, 6, 32, 0])}}}
    common, lost, gained, dest = cf.flips(y, preds, "E3_base", "E5_fd_at", "clean", [6, 32])
    assert common == [0]                     # seed 1 has no E5 run
    assert (lost, gained) == (1, 1)          # image 0 lost (to 7), image 1 gained; class 1 is not a white sign
    assert dest[7] == 1 and dest.sum() == 1


def test_brightness_terciles_are_fixed_on_white_images():
    y = np.array([6, 6, 6, 32, 32, 32, 1, 1])
    lum = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.05, 0.9])
    preds = {"E3_base": {0: {"clean": y.copy()}}}
    rows, edges, n = cf.brightness_table(y, lum, preds, "clean")
    assert sum(n) == 6 and min(n) >= 1
    assert rows[0][1] == "white" and rows[0][2:] == ["100.0", "100.0", "100.0"]


def test_predict_all_shapes_and_range():
    from src.models import ResNet18
    torch.manual_seed(0)
    net = ResNet18(dual_bn=False).eval()
    X, Y = torch.rand(6, 3, 32, 32), torch.arange(6)
    clean, adv = cf.predict_all(net, X, Y, torch.device("cpu"), bs=4, steps=1)
    assert clean.shape == adv.shape == (6,)
    assert int(clean.min()) >= 0 and int(adv.max()) < 43


def test_analyse_writes_report_csvs_and_figure(tmp_path):
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(43), 3)
    X = torch.rand(len(y), 3, 32, 32)
    preds = {e: {s: {m: np.where(rng.random(len(y)) < 0.7, y, rng.integers(0, 43, len(y))) for m in cf.MODES}
                 for s in (0, 1)} for e in ("E3_base", "E5_fd_at", "E6_dat")}
    text = cf.analyse(y, X, preds, str(tmp_path), quiet=True)
    assert "Focus classes" in text and "flips relative to E3" in text
    assert os.path.exists(tmp_path / "confusion_report.md")
    assert os.path.exists(tmp_path / "fig_confusion_pgd20.png")
    C = np.loadtxt(tmp_path / "confusion_E5_fd_at_pgd20.csv", delimiter=",", skiprows=1)[:, 1:]
    assert C.shape == (43, 43) and C.sum() == 2 * len(y)       # two seeds pooled
