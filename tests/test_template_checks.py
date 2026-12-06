"""TDS building blocks (src/tds.py) and the Phase-0 gate (src/template_checks.py), NOTES.md N28."""
import os

import numpy as np
import torch

from src import data, template_checks as tc
from src.fomixup import cluster_segments
from src.fourier import N, conj_mirror_shifted, fft2_shift
from src.tds import build_masks, mean_log_spectrum, neighbour_weights, orbit, protection_mask, tds_mix


def _templates(seed=0):
    """43 synthetic 'icons': grey canvas with a class-specific bar pattern."""
    g = torch.Generator().manual_seed(seed)
    T = torch.full((43, 3, N, N), 0.5)
    for c in range(43):
        T[c, c % 3, 6:26, 6 + c % 10: 10 + c % 10] = 1.0
        T[c] += 0.05 * torch.rand(3, N, N, generator=g)
    return T.clamp(0, 1)


def test_orbit_and_mean_log_spectrum():
    T = _templates()
    assert orbit(T[:2]).shape == (2, 25, 3, N, N)
    S = mean_log_spectrum(T[:4])
    assert S.shape == (4, 3, N, N) and torch.isfinite(S).all()
    assert (S.flatten(1).norm(dim=1) <= 1 + 1e-5).all()               # mean of unit-norm poses
    assert torch.allclose(S, conj_mirror_shifted(S), atol=1e-5)        # amplitude of a real image is symmetric


def test_neighbour_weights_and_mask():
    m = build_masks(_templates())
    w = m["w"]
    assert torch.allclose(w.sum(1), torch.ones(43), atol=1e-5) and (w.diagonal() == 0).all()
    for key, dc in (("P_same", 0.0), ("P_cross", 1.0)):
        P = m[key]
        assert P.shape == (43, 3, N, N) and P.min() >= 0 and P.max() <= 1
        assert torch.allclose(P, conj_mirror_shifted(P), atol=1e-6)    # exact conjugate symmetry
        assert (P[..., N // 2, N // 2] == dc).all()                    # DC policy
    frac = (m["P_same"] > 0.5).float().mean().item()
    assert 0.25 < frac < 0.45                                           # ~ the q = 35 % protected budget
    # a lower temperature concentrates weight on the closest classes
    assert neighbour_weights(m["d"], 0.01).max(1).values.mean() > neighbour_weights(m["d"], 1.0).max(1).values.mean()


def test_tds_mix_identity_real_and_protected():
    g = torch.Generator().manual_seed(0)
    x, xj = torch.rand(4, 3, N, N, generator=g), torch.rand(4, 3, N, N, generator=g)
    P = build_masks(_templates())["P_same"][:4]
    assert torch.allclose(tds_mix(x, xj, P, xi=0.0, p=torch.ones_like(x)), x, atol=1e-5)       # xi = 0, p = 1
    assert torch.allclose(tds_mix(x, xj, torch.ones_like(x), xi=0.9), x, atol=1e-5)            # P = 1: untouched
    out, imag = tds_mix(x, xj, P, return_imag=True)
    assert imag < 1e-4 and out.min() >= 0 and out.max() <= 1
    # inside the protected band the amplitude stays x's own
    A_x, _ = fft2_shift(x)
    A_o, _ = fft2_shift(tds_mix(x, xj, (P > 0.5).float(), xi=1.0, p=torch.ones_like(x)))
    keep = (P > 0.5)
    assert ((A_o - A_x).abs()[keep]).mean() < ((A_o - A_x).abs()[~keep]).mean()


def test_permutation_test_exact():
    v = np.zeros(43)
    v[tc.WHITE] = 1.0
    diff, p = tc.permutation_test(v, tc.WHITE, tc.BLUE_YELLOW)
    assert diff == 1.0 and abs(p - 1 / 715) < 1e-12


def test_class_exposure_extremes():
    labels = torch.arange(86) % 43
    sc = torch.zeros(86, 144, dtype=torch.uint8)                       # every segment in cluster 0
    W = torch.ones(43, 3, N, N) / (3 * N * N)
    keep_all = tc.class_exposure(sc, torch.zeros(86, 3, dtype=torch.long), labels, W)
    keep_none = tc.class_exposure(sc, torch.ones(86, 3, dtype=torch.long), labels, W)
    assert np.allclose(keep_all, 0.0) and np.allclose(keep_none, 1.0)


def _fake_out(tmp_path, acc_of_class):
    out = str(tmp_path / "out")
    os.makedirs(os.path.join(out, "data_cache"))
    labels = np.repeat(np.arange(43), 100)
    torch.save({"labels": torch.tensor(labels)}, data.cache_path_for(out, "test"))
    rng = np.random.default_rng(0)
    for exp in tc.RUNS:
        for s in (0, 1):
            d = os.path.join(out, "runs", exp, f"seed{s}")
            os.makedirs(d)
            pgd = rng.random(len(labels)) < acc_of_class[labels]
            torch.save({"clean": torch.ones(len(labels), dtype=torch.bool), "pgd20": torch.tensor(pgd)},
                       os.path.join(d, "eval_flags.pt"))
    return out


def test_check01_detects_planted_proximity_effect(tmp_path):
    dmin = np.linspace(0.01, 0.2, 43)[np.random.default_rng(1).permutation(43)]
    out = _fake_out(tmp_path, 0.3 + 3 * dmin)                          # closer look-alike -> lower accuracy
    rows, passed = tc.check01(out, dmin)
    assert passed and sum(r[-1] == "PASS" for r in rows) == 3
    out2 = _fake_out(tmp_path / "flat", np.full(43, 0.6))
    assert not tc.check01(out2, dmin)[1]


def test_run_end_to_end_on_synthetic_data(tmp_path, monkeypatch):
    ds, va, _ = data.synthetic_train_val(n=430)
    monkeypatch.setattr(tc, "load_train_val", lambda d, o: (ds, va))
    dmin_like = np.linspace(0.3, 0.9, 43)
    out = _fake_out(tmp_path, dmin_like)
    A, _ = fft2_shift(ds.imgs.float() / 255.0)
    top = torch.stack([torch.randperm(8)[:3] for _ in range(len(ds.labels))])
    torch.save({"seg_cluster": cluster_segments(A), "top_clusters": top, "smoke": False},
               os.path.join(out, "data_cache", "fomixup_masks.pt"))
    res = tc.run("unused", out, quiet=True)
    assert set(res) == {"0.1", "0.2"}
    assert os.path.exists(os.path.join(out, "results", "template_checks.md"))
    assert os.path.exists(os.path.join(out, "figures", "template_check_grid.png"))
