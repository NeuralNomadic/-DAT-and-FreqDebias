"""Tests for the Phase-0 gates (src/gate1_contrast.py, src/gate2_e5_audit.py; NOTES.md N32). Synthetic data, CPU."""
import copy
import json
import os

import numpy as np
import torch

from src import gate1_contrast as g1
from src import gate2_e5_audit as g2


# ---------------------------------------------------------------------------------------------- Gate 1
def test_e_ac_is_1024_sigma_and_nsr_is_monotone_in_sigma():
    X = torch.rand(5, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    f = g1.image_features(X)
    assert np.allclose(f["e_ac"], 1024 * f["sigma_y"], rtol=1e-6)            # Parseval
    order = np.argsort(f["sigma_y"])
    assert np.all(np.diff(f["nsr"][order]) < 0)


def test_laplacian_is_zero_on_a_linear_ramp():
    ramp = torch.linspace(0, 1, 32).view(1, 1, 1, 32).expand(1, 3, 32, 32).clone()
    assert g1.image_features(ramp)["lap"][0] < 1e-12


def test_within_class_z_is_zero_at_the_class_median():
    f = np.array([1.0, 2, 3, 10, 20, 30])
    z = g1.within_class_z(f, np.array([0, 0, 0, 1, 1, 1]))
    assert z[1] == 0 and z[4] == 0 and np.isclose(z[2], 1.0, atol=1e-5)


def test_auroc_matches_sklearn_and_cliff_is_2auc_minus_1():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    pos = rng.random(200) < 0.3
    score = rng.normal(0, 1, 200) + pos
    auc, delta, p = g1.auroc_stats(score, pos)
    assert np.isclose(auc, roc_auc_score(pos, score))
    assert np.isclose(delta, 2 * auc - 1) and p < 0.01


def test_logit_fe_recovers_sign_and_drops_constant_groups():
    rng = np.random.default_rng(1)
    n = 4000
    groups = rng.integers(0, 10, n)
    X = rng.normal(0, 1, (n, 2))
    eta = -1.0 * X[:, 0] + 0.0 * X[:, 1] + (groups - 5) * 0.3
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    y[groups == 9] = 0                                                       # constant outcome -> dropped
    beta, se, p, n_used, n_groups = g1.logit_fe(X, y, groups)
    assert n_groups == 9 and n_used == int((groups != 9).sum())
    assert abs(beta[0] + 1.0) < 0.15 and p[0] < 1e-6 and p[1] > 0.001


def test_deciles_equal_counts_and_cliff_ratio():
    d = g1.deciles(np.random.default_rng(0).random(1000))
    assert np.all(np.bincount(d) == 100)
    rho, den = g1.cliff_ratio(np.array([10.0, 5, 4, 3, 2, 2, 2, 2, 2, 2]))
    assert np.isclose(rho, 5.0) and np.isclose(den, 2.0)
    assert np.isnan(g1.cliff_ratio(np.array([10.0] + [0.0] * 9))[0])         # undefined -> condition not met


def test_read_roi_aligns_by_file_name(tmp_path):
    with open(tmp_path / "GT-final_test.csv", "w") as f:
        f.write("Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId\n"
                "00000.ppm;50;50;5;5;45;25;16\n00001.ppm;40;40;0;0;9;4;1\n")
    s = g1.read_roi(str(tmp_path), ["00001.ppm", "00000.ppm"])
    assert np.allclose(s, [6.0, np.sqrt(40 * 20)])


def test_gate1_end_to_end_on_synthetic_contrast_failures(tmp_path):
    imgs, labels, feat, flags, aa_idx, val = g1.synthetic_inputs()
    res = g1.analyse(feat, labels, flags, aa_idx, str(tmp_path), imgs=imgs, val=val, quiet=True)
    for f in ("gate1_report.md", "gate1_per_image.csv", "gate1_contrast_cliff.png", "gate1_dead_tracks.png",
              "gate1_verdict.json"):
        assert os.path.exists(tmp_path / f), f
    assert res["c1"] and res["c2"]                                          # failures were built from low contrast
    assert sum(1 for _ in open(tmp_path / "gate1_per_image.csv")) == len(labels) + 1


# ---------------------------------------------------------------------------------------------- Gate 2
def _fd_setup(tmp_path):
    from src.common import load_config
    from src.data import synthetic_train_val
    from src.methods import build_method
    from src.models import build_model
    from src.train import load_fomixup_masks
    ds, _, st = synthetic_train_val(with_partner=True, n=64)
    masks = load_fomixup_masks(str(tmp_path), True, ds, torch.device("cpu"))
    cfg = load_config("configs/E5_fd_at.yaml")
    torch.manual_seed(0)
    net = build_model(cfg, st["mean"], st["std"])
    method = build_method(cfg, net, torch.device("cpu"), {"fomixup_masks": masks})
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False)
    return cfg, net, method, masks, ds, st, next(iter(loader))


def test_keep_lowest_entropy_equals_freqdebias_rule(tmp_path):
    _, net, method, _, _, _, batch = _fd_setup(tmp_path)
    x = batch["x"]
    mine = g2.keep_lowest_entropy(net, x, "B", 0.5)
    ref = torch.zeros(len(x), dtype=torch.bool)
    ref[method._confidence_keep(x)] = True
    assert torch.equal(mine, ref) and int(mine.sum()) == 8


def test_fd_terms_reproduce_the_e5_training_loss(tmp_path):
    from src.methods import build_method
    cfg, net, method, masks, _, _, batch = _fd_setup(tmp_path)
    net2 = copy.deepcopy(net)
    m2 = build_method(cfg, net2, torch.device("cpu"), {"fomixup_masks": masks})
    torch.manual_seed(5)
    terms = g2.fd_terms(method, batch)
    total = float(sum(terms.values()))
    torch.manual_seed(5)
    opt = torch.optim.SGD(net2.parameters(), lr=0.0)
    out = m2.train_step(batch, opt, torch.amp.GradScaler("cpu", enabled=False), amp=False)
    assert abs(total - out["loss"]) < 1e-4
    norms = g2.grad_norms(net, terms)
    assert set(norms) == {"g1", "g2", "g3", "g4"} and all(v > 0 for v in norms.values())


def test_dat_terms_reproduce_the_e6_training_loss(tmp_path):
    from src.common import load_config
    from src.data import synthetic_train_val
    from src.methods import build_method
    from src.models import build_model
    ds, _, st = synthetic_train_val(with_partner=False, n=32)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)))
    cfg = load_config("configs/E6_dat.yaml")
    torch.manual_seed(0)
    net = build_model(cfg, st["mean"], st["std"])
    m1 = build_method(cfg, net, torch.device("cpu"), {})
    net2 = copy.deepcopy(net)
    m2 = build_method(cfg, net2, torch.device("cpu"), {})
    m2.G.load_state_dict(m1.G.state_dict())
    torch.manual_seed(3)
    total = float(sum(g2.dat_terms(m1, batch).values()))
    torch.manual_seed(3)
    out = m2.train_step(batch, torch.optim.SGD(net2.parameters(), lr=0.0),
                        torch.amp.GradScaler("cpu", enabled=False), amp=False)
    assert abs(total - out["loss"]) < 1e-4


def test_gate2_verdict_rules():
    assert g2.verdict(True, True, True, False, False) == "PASS"
    assert g2.verdict(False, False, True, True, True).startswith("PARTIAL")
    assert g2.verdict(False, False, False, True, True) == "FAIL"
    assert g2.verdict(True, False, False, False, False).startswith("MIXED")


def test_gate2_analyse_and_decision_matrix(tmp_path):
    rng = np.random.default_rng(0)
    r = {"E5": np.full(43, 0.5), "E3": np.full(43, 0.5)}
    r["E5"][g2.WHITE] = 0.2
    r["E3"][g2.WHITE] = 0.25
    d = {(a, m): (r["E5"] - 0.5) * 40 + rng.normal(0, 0.5, 43) for a in ("E5-E3", "E5-E6") for m in ("clean", "pgd20")}
    grads = [{"g1": 3.0, "g2": 4.0, "g3": 0.05, "g4": 0.02}] * 3
    res = g2.analyse(r, d, grads, [{"g1": 3.0, "g2": 4.0, "g_js": 1.0}], str(tmp_path), quiet=True)
    assert res["c1"] and res["c2"] and res["c3"] and res["verdict"] == "PASS"
    for f in ("gate2_report.md", "gate2_retention_by_class.csv", "gate2_grad_norms.csv", "gate2_retention_vs_delta.png"):
        assert os.path.exists(tmp_path / f), f
    with open(tmp_path / "gate1_verdict.json", "w") as f:
        json.dump({"verdict": "FAIL"}, f)
    assert "A4" in g2.write_decision(str(tmp_path))
