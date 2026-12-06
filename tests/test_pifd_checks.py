"""Tests for the PIFD Phase-0 checks (src/pifd_checks.py, NOTES.md N30). Synthetic data only, CPU."""
import os

import numpy as np
import torch

from src import pifd_checks as pc
from src.fourier import fft2_shift


def test_track_index_keys_by_class_and_track():
    rel = ["00001/00000_00000.ppm", "00001/00000_00001.ppm", "00002/00000_00000.ppm", "00001/00003_00000.ppm"]
    idx, keys = pc.track_index(rel, [1, 1, 2, 1])
    assert list(idx) == [0, 0, 1, 2]                 # track 0 of class 1 and track 0 of class 2 are different signs
    assert keys == [(1, 0), (2, 0), (1, 3)]


def test_variance_components_sum_to_total_variance():
    g = torch.Generator().manual_seed(0)
    L = torch.randn(60, 7, generator=g)
    labels = np.repeat([0, 1, 2], 20)
    tracks = np.repeat(np.arange(12), 5)
    r, mu_c, n_c, mu = pc.class_centre(L, labels)
    V_W, V_I, V_C = pc.variance_components(r, labels, tracks, mu_c, n_c, mu)
    total = L.var(0, unbiased=False)
    assert torch.allclose(V_W + V_I + V_C, total, atol=1e-5)


def test_shuffle_keeps_class_and_track_sizes():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 30)
    tracks = np.repeat(np.arange(6), 10)
    new = pc.shuffle_tracks(labels, tracks, rng)
    assert np.array_equal(np.bincount(new), np.bincount(tracks))
    for t in np.unique(new):                       # no track mixes classes
        assert len(np.unique(labels[new == t])) == 1
    assert not np.array_equal(new, tracks)


def test_h1_detects_real_track_structure_and_not_noise():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 40)
    tracks = np.repeat(np.arange(8), 10)
    centres = torch.randn(8, 20) * 3
    L = centres[tracks] + 0.1 * torch.randn(80, 20)            # frames of one track are near-identical
    r = pc.class_centre(L, labels)[0]
    assert pc.h1_test(r, labels, tracks, 49, rng)["passed"]
    L_noise = torch.randn(80, 20)                              # no track structure at all
    r = pc.class_centre(L_noise, labels)[0]
    assert not pc.h1_test(r, labels, tracks, 49, rng)["passed"]


def test_reconstruct_identity_and_full_swap():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(4, 3, 32, 32, generator=g)
    xj = torch.rand(4, 3, 32, 32, generator=g)
    A, P = fft2_shift(x)
    Aj, _ = fft2_shift(xj)
    M = torch.ones(32, 32)
    assert torch.allclose(pc.reconstruct(A, P, Aj, torch.zeros(4), M), x, atol=1e-5)   # lam = 0 -> x_i
    assert torch.allclose(pc.reconstruct(A, P, Aj, torch.ones(4), torch.zeros(32, 32)), x, atol=1e-5)  # M = 0


def test_match_lambda_hits_target_rms():
    g = torch.Generator().manual_seed(2)
    x = torch.rand(8, 3, 32, 32, generator=g)
    xj = torch.rand(8, 3, 32, 32, generator=g)
    A, P = fft2_shift(x)
    Aj, _ = fft2_shift(xj)
    lam, ach, ok = pc.match_lambda(x, A, P, Aj, torch.ones(32, 32), 0.04)
    assert ok.all()
    assert torch.allclose(ach, torch.full_like(ach, 0.04), atol=1e-3)
    assert ((lam > 0) & (lam <= 1)).all()
    _, _, ok_far = pc.match_lambda(x, A, P, A.clone(), torch.ones(32, 32), 0.04)    # donor = itself: unreachable
    assert not ok_far.any()


def test_pick_donors_respects_definitions():
    rng = np.random.default_rng(0)
    va_y = np.array([0, 0, 0, 1, 1, 2])
    va_t = np.array([0, 0, 0, 1, 1, 2])
    tr_y = np.array([0, 0, 1, 1, 2, 2])
    d = pc.pick_donors(va_y, va_t, tr_y, rng)
    si = d["same_instance"]
    assert si[5] == -1                                   # single-frame track
    for i in range(5):
        assert si[i] != i and va_t[si[i]] == va_t[i]
    assert (tr_y[d["same_class"]] == va_y).all()
    assert (tr_y[d["random"]] != va_y).all()


def test_ssim_is_one_for_identical_images_and_lower_for_noise():
    g = torch.Generator().manual_seed(3)
    x = torch.rand(2, 3, 32, 32, generator=g)
    assert torch.allclose(pc.ssim_y(x, x), torch.ones(2), atol=1e-5)
    noisy = (x + 0.2 * torch.randn(2, 3, 32, 32, generator=g)).clamp(0, 1)
    assert (pc.ssim_y(noisy, x) < 0.9).all()


def test_cluster_boot_interval_contains_mean():
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 1.0, 300)
    m, lo, hi = pc.cluster_boot(v, np.repeat(np.arange(30), 10), rng, 500)
    assert lo < m < hi and lo > 0


def test_nuisance_map_is_conjugate_symmetric():
    from src.fourier import conj_mirror_shifted
    full = pc.to_full(np.random.default_rng(0).random(pc.N_CANON))
    assert torch.allclose(full, conj_mirror_shifted(full))


def test_verdict_rules():
    base = {"h1": {"passed": True}, "h2": {"passed": True, "rho": 0.9}}
    go = dict(base, h3={"passed": True, "unmatched_passed": True})
    assert pc.verdict(go)[0] == "GO"
    assert pc.verdict(dict(go, h1={"passed": False}))[0] == "NO-GO"
    lost = dict(base, h3={"passed": False, "unmatched_passed": True})
    assert pc.verdict(lost)[0] == "NO-GO"
    none = dict(base, h3={"passed": False, "unmatched_passed": False})
    assert pc.verdict(none)[0] == "REVISE"
    unrep = dict(base, h2={"passed": False, "rho": 0.5}, h3={"passed": True, "unmatched_passed": True})
    assert pc.verdict(unrep)[0] == "REVISE"
    assert pc.verdict(dict(base, h3=None))[0] == "INCOMPLETE"


def test_analyse_end_to_end_writes_all_outputs(tmp_path):
    from src.models import ResNet18
    torch.manual_seed(0)
    inputs = pc.synthetic_inputs(n_classes=3, tracks_per_class=4, frames=4)
    net = ResNet18(dual_bn=False).eval()
    res = pc.analyse(*inputs, {pc.REFEREE: net, pc.AT_BASE: net}, str(tmp_path), n_shuffle=19, n_boot=100,
                     max_targets=8, quiet=True)
    for f in ("spectral_variance.csv", "track_vs_shuffled.png", "nuisance_map.png", "residual_comparison.png",
              "reconstruction_grid.png", "frozen_model_results.csv", "phase0_report.md"):
        assert os.path.exists(tmp_path / f), f
    assert res["h1"]["R"] < res["h1"]["R_shuf_median"]           # synthetic tracks are real instances
    assert res["verdict"] in {"GO", "NO-GO", "REVISE"}
