"""Phase 0 for PIFD (physical-instance frequency debiasing; NOTES.md N30): does the same-physical-sign track
information in GTSRB say *where* and *how* to perturb the Fourier amplitude better than random or same-class mixing?

    python -m src.pifd_checks --data $DATA --out $OUT [--n-shuffle 99] [--n-boot 2000] [--max-targets N] [--smoke]

Nothing is trained. Inputs that already exist: the 32x32 training cache, the saved track split (§3.1) and the seed-0
`best.pt` of E0, E3, E5, E6 (frozen, BN-A, eval mode; a missing model is skipped and reported). GPU if available.
Pass rules are fixed in NOTES.md N30 before any result was seen; they are repeated next to each step.

P0.1  Tracks. Key = (class, track id from `TTTTT_IIIII.ppm`). Counts per split; check no key is in both splits.
P0.2  Spectra L = log(1 + |fftshift(fft2(x_c))|) per channel (float32, the §6.1 layout), on the canonical half of the
      conjugate pairs (514 positions x 3 channels). Per position, the total variance splits exactly into
          V_W  within a track          (same physical sign, different frames)
          V_I  between tracks of a class (different physical signs of one class)
          V_C  between classes
      R = sum V_W / (sum V_W + sum V_I): the share of within-class spectral variation that stays inside one sign.
P0.3  Shuffled-track control: images re-assigned to tracks at random *within their class*, track sizes kept
      (n_shuffle times). H1 PASS: p = (1 + #{R_shuf <= R_real}) / (1 + n_shuffle) < 0.05 (real tracks are tighter).
P0.4  Nuisance permission map pi = V_W / (V_W + V_I + V_C) per position (channel mean): where a large share of the
      spectral variation is frame-to-frame change of one physical sign. pi from the training tracks vs pi from the
      held-out validation tracks (unseen physical signs). H2 PASS: Spearman >= 0.80 over the 514 positions.
      Reported: the same correlation for a training-track subset of validation size vs the remaining training
      tracks (the noise ceiling at that size), and pi(real) vs pi(shuffled) (how much of the map is track-specific).
P0.5  Residual reconstruction on validation targets x_i (phase P_i kept):
          A' = A_i + lam * M * (A_j - A_i),   x~ = clip_[0,1](real(ifft2(ifftshift(A' exp(i P_i)))))
      donor x_j: same-instance (another frame of the same validation track), same-class (a training image of the
      same class, so another physical sign), random (a training image of another class). M = 1 everywhere (primary)
      or the top-35 % pi_train positions (secondary, "nuisance"). lam is bisected per image so that the pixel RMS
      ||x~ - x_i||_2 / sqrt(3 * 32 * 32) equals delta in {0.02, 0.04, 0.06}; delta = 0.04 is primary. Targets where a
      donor cannot reach delta at lam = 1 are counted, and each comparison uses only targets reachable for all three
      donors. Unmatched check: lam = 0.5 for every donor.
P0.6  Frozen models: accuracy, true-class logit margin z_y - max_{k != y} z_k, consistency with the clean prediction,
      and SSIM on luminance (7x7 Gaussian window, sigma 1.5; model-free structural preservation).
      H3 PASS: E0 margin, same-instance minus same-class, at delta = 0.04 (M = 1): lower end of the 95 % cluster
      bootstrap interval (validation tracks resampled, n_boot) > 0. E0 is the semantic referee: it was never trained
      on perturbed images, so its margin reads the class evidence left in x~.
      H4 (reported, not gating): at delta = 0.04, the E3 margin drop from clean (challenge for the AT base) and E0
      accuracy and SSIM (no semantic damage), per donor.
P0.7  Verdict (N30):  H1 fails -> NO-GO (tracks carry nothing beyond class);  H1, H2, H3 pass -> GO;
      the lam = 0.5 advantage is significant but the matched one is not -> NO-GO (the advantage was only a weaker
      perturbation);  otherwise -> REVISE.

Outputs (OUT/results/pifd/): spectral_variance.csv, track_vs_shuffled.png, nuisance_map.png, residual_comparison.png,
reconstruction_grid.png, frozen_model_results.csv, phase0_report.md.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .fourier import N, canonical_half_mask, fft2_shift, ifft2_shift, symmetrize_field

MODELS = ["E0_standard", "E3_base", "E5_fd_at", "E6_dat"]
REFEREE, AT_BASE = "E0_standard", "E3_base"
DONORS = ["same_instance", "same_class", "random"]
MASKS = ["full", "nuisance"]
DELTAS = [0.02, 0.04, 0.06]
DELTA_PRIMARY = 0.04
LAM_UNMATCHED = 0.5
Q_NUISANCE = 0.35            # share of positions the nuisance mask opens
P_MAX, RHO_MIN = 0.05, 0.80  # H1, H2 thresholds (N30)
N_SHUFFLE, N_BOOT = 99, 2000
BISECT_ITERS = 25


# ---------------------------------------------------------------------------------------------- P0.1 tracks
def track_index(relpaths, labels):
    """Dense track index per image; key = (class, track id from the file name). Returns (index array, key list)."""
    from .data import track_id
    keys, idx, pos = [], np.empty(len(relpaths), np.int64), {}
    for i, (rel, lab) in enumerate(zip(relpaths, labels)):
        k = (int(lab), track_id(rel))
        if k not in pos:
            pos[k] = len(keys)
            keys.append(k)
        idx[i] = pos[k]
    return idx, keys


def track_summary(labels, tracks):
    sizes = np.bincount(tracks)
    per_class = np.array([len(np.unique(tracks[labels == c])) for c in range(int(labels.max()) + 1)])
    return {"images": len(labels), "tracks": len(sizes), "size_min": int(sizes.min()),
            "size_median": float(np.median(sizes)), "size_max": int(sizes.max()),
            "tracks_per_class_min": int(per_class.min()), "tracks_per_class_max": int(per_class.max())}


# ---------------------------------------------------------------------------------------------- P0.2 spectra
CANON = canonical_half_mask(N)                    # 32 x 32 bool, shifted layout
N_CANON = int(CANON.sum())                        # 514


def log_amplitude(imgs_uint8: torch.Tensor, bs: int = 2048) -> torch.Tensor:
    """§6.1 layout: L = log(1 + |fftshift(fft2(x_c))|), canonical half only. Returns n x 3 x 514 float32."""
    out = []
    for s in range(0, len(imgs_uint8), bs):
        A, _ = fft2_shift(imgs_uint8[s:s + bs].float() / 255.0)
        out.append(torch.log1p(A)[..., CANON])
    return torch.cat(out).flatten(1) if out else torch.zeros(0, 3 * N_CANON)


def class_centre(L: torch.Tensor, labels: np.ndarray):
    """Residuals r = L - mu_class (centring keeps the float32 sums accurate), class means, overall mean."""
    y = torch.as_tensor(labels, dtype=torch.long)
    n_c = torch.bincount(y).float().clamp(min=1)
    mu_c = torch.zeros(len(n_c), L.shape[1]).index_add_(0, y, L) / n_c[:, None]
    return L - mu_c[y], mu_c, n_c, L.mean(0)


def variance_components(r, labels, tracks, mu_c=None, n_c=None, mu=None):
    """Exact decomposition per position (all / n):  V_W = sum r^2 - sum_t S_t^2 / n_t,  V_I = sum_t S_t^2 / n_t
    (S_t = track sum of the class-centred residuals; class means of r are 0),  V_C = sum_c n_c (mu_c - mu)^2."""
    t = torch.as_tensor(tracks, dtype=torch.long)
    n = len(t)
    n_t = torch.bincount(t).float().clamp(min=1)
    S = torch.zeros(len(n_t), r.shape[1]).index_add_(0, t, r)
    between = (S ** 2 / n_t[:, None]).sum(0) / n
    V_W = (r ** 2).sum(0) / n - between
    V_C = (n_c[:, None] * (mu_c - mu) ** 2).sum(0) / n if mu_c is not None else torch.zeros_like(V_W)
    return V_W.clamp(min=0), between, V_C


def within_share(V_W, V_I):
    return float(V_W.sum() / (V_W.sum() + V_I.sum()))


# ---------------------------------------------------------------------------------------------- P0.3 shuffled control
def shuffle_tracks(labels, tracks, rng):
    """Re-assign images to tracks at random within each class; every track keeps its size."""
    new = tracks.copy()
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        new[idx[rng.permutation(len(idx))]] = tracks[idx]
    return new


def h1_test(r, labels, tracks, n_shuffle, rng):
    V_W, V_I, _ = variance_components(r, labels, tracks)
    R = within_share(V_W, V_I)
    R_sh, share_sh = [], []
    for _ in range(n_shuffle):
        w, b, _ = variance_components(r, labels, shuffle_tracks(labels, tracks, rng))
        R_sh.append(within_share(w, b))
        share_sh.append((w / (w + b).clamp(min=1e-12)).numpy())
    R_sh = np.array(R_sh)
    p = (1 + int((R_sh <= R).sum())) / (1 + n_shuffle)
    return {"R": R, "R_shuf": R_sh, "p": p, "passed": p < P_MAX,
            "share_real": (V_W / (V_W + V_I).clamp(min=1e-12)).numpy(), "share_shuf": np.stack(share_sh)}


# ---------------------------------------------------------------------------------------------- P0.4 nuisance map
def nuisance_map(L, labels, tracks):
    """pi = V_W / (V_W + V_I + V_C), averaged over the 3 channels: 514 values (canonical half)."""
    r, mu_c, n_c, mu = class_centre(L, labels)
    V_W, V_I, V_C = variance_components(r, labels, tracks, mu_c, n_c, mu)
    pi = V_W / (V_W + V_I + V_C).clamp(min=1e-12)
    return pi.view(3, N_CANON).mean(0).numpy(), (V_W, V_I, V_C)


def to_full(v_canon) -> torch.Tensor:
    """514 canonical values -> 32 x 32 shifted map, conjugate mirror filled (pi is symmetric by construction)."""
    m = torch.zeros(N, N)
    m[CANON] = torch.as_tensor(v_canon, dtype=torch.float32)
    return symmetrize_field(m)


def subset_tracks(labels, tracks, k_per_class, rng):
    """Boolean image mask selecting k_per_class[c] random tracks of each class."""
    keep = np.zeros(len(labels), bool)
    for c in np.unique(labels):
        ts = np.unique(tracks[labels == c])
        k = min(int(k_per_class.get(c, 0)), len(ts) - 1)
        if k > 0:
            keep |= np.isin(tracks, rng.choice(ts, k, replace=False))
    return keep


# ---------------------------------------------------------------------------------------------- P0.5 reconstruction
def reconstruct(A_i, P_i, A_j, lam, M):
    """A' = A_i + lam * M * (A_j - A_i) with x_i's phase (residual mixing, §6.4 layout); real part, clipped."""
    lam = lam.view(-1, 1, 1, 1)
    return ifft2_shift(A_i + lam * M * (A_j - A_i), P_i).clamp(0.0, 1.0)


def rms(a, b):
    return (a - b).flatten(1).pow(2).mean(1).sqrt()


def match_lambda(x_i, A_i, P_i, A_j, M, delta, iters=BISECT_ITERS):
    """Bisect lam in [0, 1] per image so RMS(x~ - x_i) = delta. Returns lam, achieved RMS, reachable flag."""
    n = len(x_i)
    top = rms(reconstruct(A_i, P_i, A_j, torch.ones(n), M), x_i)
    lo, hi = torch.zeros(n), torch.ones(n)
    for _ in range(iters):
        mid = (lo + hi) / 2
        above = rms(reconstruct(A_i, P_i, A_j, mid, M), x_i) >= delta
        hi = torch.where(above, mid, hi)
        lo = torch.where(above, lo, mid)
    lam = hi
    return lam, rms(reconstruct(A_i, P_i, A_j, lam, M), x_i), top >= delta


def pick_donors(va_y, va_t, tr_y, rng):
    """Donor index per validation target: same_instance -> validation index (another frame, same track; -1 if the
    track has one image); same_class / random -> training index (same class / another class)."""
    n = len(va_y)
    same_inst = np.full(n, -1, np.int64)
    for t in np.unique(va_t):
        idx = np.flatnonzero(va_t == t)
        if len(idx) > 1:
            for k, i in enumerate(idx):
                others = np.delete(idx, k)
                same_inst[i] = others[rng.integers(len(others))]
    by_class = {c: np.flatnonzero(tr_y == c) for c in np.unique(tr_y)}
    same_cls = np.array([by_class[c][rng.integers(len(by_class[c]))] for c in va_y])
    rand = np.empty(n, np.int64)
    for i, c in enumerate(va_y):
        j = rng.integers(len(tr_y))
        while tr_y[j] == c:
            j = rng.integers(len(tr_y))
        rand[i] = j
    return {"same_instance": same_inst, "same_class": same_cls, "random": rand}


# ---------------------------------------------------------------------------------------------- P0.6 metrics
@torch.no_grad()
def logits_of(model, x, device, bs=512):
    out = []
    for s in range(0, len(x), bs):
        out.append(model(x[s:s + bs].to(device).float(), bn="A").float().cpu())
    return torch.cat(out)


def margin(z, y):
    zy = z.gather(1, y.view(-1, 1)).squeeze(1)
    other = z.clone()
    other.scatter_(1, y.view(-1, 1), -float("inf"))
    return zy - other.max(1).values


def ssim_y(x, ref, win=7, sigma=1.5):
    """SSIM of the BT.601 luminance, Gaussian window, 'valid' positions, data range 1. Returns one value per image."""
    w = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    a, b = (x * w).sum(1, keepdim=True), (ref * w).sum(1, keepdim=True)
    g = torch.exp(-((torch.arange(win) - win // 2).float() ** 2) / (2 * sigma ** 2))
    k = (g[:, None] * g[None, :]) / g.sum() ** 2
    k = k.view(1, 1, win, win)
    mu_a, mu_b = F.conv2d(a, k), F.conv2d(b, k)
    s_aa = F.conv2d(a * a, k) - mu_a ** 2
    s_bb = F.conv2d(b * b, k) - mu_b ** 2
    s_ab = F.conv2d(a * b, k) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return m.flatten(1).mean(1)


def cluster_boot(values, clusters, rng, n_boot=N_BOOT):
    """Mean of `values` with a 95 % bootstrap interval that resamples whole clusters (validation tracks)."""
    values = np.asarray(values, float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    _, cid = np.unique(clusters, return_inverse=True)
    s = np.bincount(cid, weights=values)
    n = np.bincount(cid).astype(float)
    k = len(s)
    draws = rng.integers(k, size=(n_boot, k))
    boot = s[draws].sum(1) / n[draws].sum(1)
    return float(values.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ---------------------------------------------------------------------------------------------- the analysis
def analyse(tr_imgs, tr_y, tr_t, va_imgs, va_y, va_t, models, res_dir, n_shuffle=N_SHUFFLE, n_boot=N_BOOT,
            device="cpu", seed=0, max_targets=None, quiet=False):
    """Run P0.1-P0.7 on uint8 image tensors with track indices; `models` maps run name -> frozen model (may be empty).
    Writes every output to res_dir and returns a dict with the hypothesis results and the verdict."""
    rng = np.random.default_rng(seed)
    tr_y, va_y, tr_t, va_t = map(np.asarray, (tr_y, va_y, tr_t, va_t))
    tr_t, va_t = (np.unique(t, return_inverse=True)[1].ravel() for t in (tr_t, va_t))   # dense track indices
    os.makedirs(res_dir, exist_ok=True)
    res = {"tracks": {"train": track_summary(tr_y, tr_t), "val": track_summary(va_y, va_t)}}

    # P0.2-P0.3 on the training tracks
    L_tr = log_amplitude(tr_imgs)
    r_tr, mu_c, n_c, mu = class_centre(L_tr, tr_y)
    V_W, V_I, V_C = variance_components(r_tr, tr_y, tr_t, mu_c, n_c, mu)
    h1 = h1_test(r_tr, tr_y, tr_t, n_shuffle, rng)
    res["h1"] = {k: h1[k] for k in ("R", "p", "passed")}
    res["h1"]["R_shuf_median"] = float(np.median(h1["R_shuf"]))

    # P0.4 nuisance maps
    pi_tr, _ = nuisance_map(L_tr, tr_y, tr_t)
    L_va = log_amplitude(va_imgs)
    pi_va, _ = nuisance_map(L_va, va_y, va_t)
    from scipy.stats import spearmanr
    rho = float(spearmanr(pi_tr, pi_va)[0])
    k_val = {c: len(np.unique(va_t[va_y == c])) for c in np.unique(va_y)}
    sub = subset_tracks(tr_y, tr_t, k_val, rng)
    if sub.any() and (~sub).any():
        pi_a, _ = nuisance_map(L_tr[torch.as_tensor(sub)], tr_y[sub], tr_t[sub])
        pi_b, _ = nuisance_map(L_tr[torch.as_tensor(~sub)], tr_y[~sub], tr_t[~sub])
        ceiling = float(spearmanr(pi_a, pi_b)[0])
    else:
        ceiling = float("nan")
    pi_sh, _ = nuisance_map(L_tr, tr_y, shuffle_tracks(tr_y, tr_t, rng))
    rho_shuf = float(spearmanr(pi_tr, pi_sh)[0])
    res["h2"] = {"rho": rho, "ceiling": ceiling, "rho_real_vs_shuffled": rho_shuf, "passed": rho >= RHO_MIN}
    _write_variance_csv(res_dir, V_W, V_I, V_C, pi_tr, pi_va, h1)
    _plot_tracks(res_dir, h1)
    _plot_nuisance(res_dir, pi_tr, pi_va, pi_sh, rho)

    # P0.5 reconstruction on validation targets
    donors = pick_donors(va_y, va_t, tr_y, rng)
    tgt = np.flatnonzero(donors["same_instance"] >= 0)
    if max_targets and len(tgt) > max_targets:
        tgt = np.sort(rng.choice(tgt, max_targets, replace=False))
    res["n_targets"], res["n_single_frame"] = len(tgt), int((donors["same_instance"] < 0).sum())
    x_i = va_imgs[tgt].float() / 255.0
    y_i = torch.as_tensor(va_y[tgt], dtype=torch.long)
    clus = va_t[tgt]
    A_i, P_i = fft2_shift(x_i)
    src = {"same_instance": va_imgs[donors["same_instance"][tgt]],
           "same_class": tr_imgs[donors["same_class"][tgt]], "random": tr_imgs[donors["random"][tgt]]}
    A_j = {d: fft2_shift(src[d].float() / 255.0)[0] for d in DONORS}
    M_nuis = (to_full(pi_tr) >= float(np.quantile(pi_tr, 1 - Q_NUISANCE))).float()
    masks = {"full": torch.ones(N, N), "nuisance": M_nuis}

    conds = {}   # (mask, delta or "lam0.5") -> {donor: dict(x, lam, ach, ok)}
    for mk, M in masks.items():
        for delta in DELTAS:
            conds[(mk, delta)] = {}
            for d in DONORS:
                lam, ach, ok = match_lambda(x_i, A_i, P_i, A_j[d], M, delta)
                conds[(mk, delta)][d] = {"lam": lam, "ach": ach, "ok": ok}
        lam = torch.full((len(tgt),), LAM_UNMATCHED)
        conds[(mk, "lam0.5")] = {}
        for d in DONORS:
            ach = rms(reconstruct(A_i, P_i, A_j[d], lam, M), x_i)
            conds[(mk, "lam0.5")][d] = {"lam": lam, "ach": ach, "ok": torch.ones(len(tgt), dtype=torch.bool)}

    def make_x(mk, d, lam, idx=slice(None)):
        """Rebuild x~ on demand (keeping all 24 perturbed copies in memory would cost > 1 GB)."""
        return reconstruct(A_i[idx], P_i[idx], A_j[d][idx], lam[idx], masks[mk])

    # P0.6 frozen models
    clean = {m: logits_of(net, x_i, device) for m, net in models.items()}
    rows, per = [], {}
    for m, z0 in clean.items():
        rows.append([m, "clean", "-", "-", len(tgt), *_stats(z0, y_i, z0.argmax(1)), 1.0, "", "", 0])
    for (mk, delta), by_d in conds.items():
        common = torch.stack([by_d[d]["ok"] for d in DONORS]).all(0)
        per[(mk, delta, "common")] = common.numpy()
        for d in DONORS:
            c = by_d[d]
            x_t = make_x(mk, d, c["lam"])
            s = ssim_y(x_t, x_i)
            per[(mk, delta, d, "ssim")] = s.numpy()
            for m, net in models.items():
                z = logits_of(net, x_t, device)
                mg = margin(z, y_i)
                per[(mk, delta, d, m)] = mg.numpy()
                per[(mk, delta, d, m, "acc")] = (z.argmax(1) == y_i).float().numpy()
                k = common
                rows.append([m, d, mk, delta, int(k.sum()), *_stats(z[k], y_i[k], clean[m].argmax(1)[k]),
                             f"{float(s[k].mean()):.4f}" if k.any() else "",
                             f"{float(c['lam'][k].mean()):.4f}" if k.any() else "",
                             f"{float(c['ach'][k].mean()):.4f}" if k.any() else "", int((~c["ok"]).sum())])
    header = ["model", "donor", "mask", "delta", "n", "accuracy", "margin_mean", "consistency", "ssim_y",
              "lam_mean", "rms_mean", "n_unreachable"]
    with open(os.path.join(res_dir, "frozen_model_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    # H3 (matched and unmatched), H4
    def diff(mk, delta, a, b, model):
        k = per[(mk, delta, "common")]
        return cluster_boot((per[(mk, delta, a, model)] - per[(mk, delta, b, model)])[k], clus[k], rng, n_boot)

    reach = {d: float(conds[("full", DELTA_PRIMARY)][d]["ok"].float().mean()) for d in DONORS}
    res["reachable_primary"] = reach
    if REFEREE in models:
        h3 = diff("full", DELTA_PRIMARY, "same_instance", "same_class", REFEREE)
        h3u = diff("full", "lam0.5", "same_instance", "same_class", REFEREE)
        res["h3"] = {"diff": h3, "passed": h3[1] > 0, "n": int(per[("full", DELTA_PRIMARY, "common")].sum()),
                     "vs_random": diff("full", DELTA_PRIMARY, "same_instance", "random", REFEREE),
                     "unmatched": h3u, "unmatched_passed": h3u[1] > 0,
                     "by_delta": {(mk, dl): diff(mk, dl, "same_instance", "same_class", REFEREE)
                                  for mk in MASKS for dl in DELTAS},
                     "other_models": {m: diff("full", DELTA_PRIMARY, "same_instance", "same_class", m)
                                      for m in models if m != REFEREE}}
    else:
        res["h3"] = None
    h4 = {}
    k = per[("full", DELTA_PRIMARY, "common")]
    for d in DONORS:
        h4[d] = {"ssim": float(per[("full", DELTA_PRIMARY, d, "ssim")][k].mean()) if k.any() else float("nan")}
        if AT_BASE in models:
            drop = margin(clean[AT_BASE], y_i).numpy() - per[("full", DELTA_PRIMARY, d, AT_BASE)]
            h4[d]["e3_margin_drop"] = cluster_boot(drop[k], clus[k], rng, n_boot)
        if REFEREE in models:
            h4[d]["e0_acc"] = float(per[("full", DELTA_PRIMARY, d, REFEREE, "acc")][k].mean()) if k.any() else float("nan")
    res["h4"] = h4
    res["verdict"], res["reasons"] = verdict(res)

    _plot_residuals(res_dir, per, models, clus, rng)
    _grid(res_dir, x_i, src, conds, y_i, make_x)
    text = _report(res, list(models))
    with open(os.path.join(res_dir, "phase0_report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    if not quiet:
        print(text)
    return res


def _stats(z, y, pred_clean):
    if len(y) == 0:
        return ["", "", ""]
    p = z.argmax(1)
    return [f"{float((p == y).float().mean()):.4f}", f"{float(margin(z, y).mean()):.4f}",
            f"{float((p == pred_clean).float().mean()):.4f}"]


def verdict(res):
    """P0.7 (N30). Returns (verdict, reasons)."""
    h1, h2, h3 = res["h1"]["passed"], res["h2"]["passed"], res["h3"]
    if not h1:
        return "NO-GO", ["real tracks are not tighter than shuffled tracks (H1 fails)"]
    if h3 is None:
        return "INCOMPLETE", [f"{REFEREE} best.pt missing: H3 not evaluated"]
    if h2 and h3["passed"]:
        return "GO", ["tracks are distinctive (H1), the map transfers to unseen signs (H2) and same-instance "
                      "residuals keep more class evidence at matched strength (H3)"]
    if h3["unmatched_passed"] and not h3["passed"]:
        return "NO-GO", ["the same-instance advantage at lam = 0.5 disappears at matched pixel strength: "
                         "it was only a weaker perturbation"]
    reasons = []
    if not h2:
        reasons.append(f"the nuisance map does not transfer to unseen signs (rho {res['h2']['rho']:.2f} < {RHO_MIN})")
    if not h3["passed"]:
        reasons.append("no reconstruction advantage at matched strength (H3 fails)")
    return "REVISE", reasons


# ---------------------------------------------------------------------------------------------- outputs
def _canon_coords():
    uv = torch.nonzero(CANON)
    return uv[:, 0].numpy(), uv[:, 1].numpy()


def _write_variance_csv(res_dir, V_W, V_I, V_C, pi_tr, pi_va, h1):
    u, v = _canon_coords()
    rad = np.sqrt((u - N // 2) ** 2 + (v - N // 2) ** 2)
    W, I, C = (t.view(3, N_CANON).numpy() for t in (V_W, V_I, V_C))
    sr, ss = h1["share_real"].reshape(3, N_CANON), h1["share_shuf"].mean(0).reshape(3, N_CANON)
    with open(os.path.join(res_dir, "spectral_variance.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["channel", "u", "v", "radius", "V_W", "V_I", "V_C", "within_share_real", "within_share_shuffled",
                    "pi_train_chmean", "pi_val_chmean"])
        for ch in range(3):
            for k in range(N_CANON):
                w.writerow([ch, int(u[k]), int(v[k]), f"{rad[k]:.3f}", f"{W[ch, k]:.6g}", f"{I[ch, k]:.6g}",
                            f"{C[ch, k]:.6g}", f"{sr[ch, k]:.4f}", f"{ss[ch, k]:.4f}", f"{pi_tr[k]:.4f}",
                            f"{pi_va[k]:.4f}"])


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _radial(values_canon):
    """Mean over positions in each integer radius bin (channels averaged first)."""
    u, v = _canon_coords()
    rad = np.floor(np.sqrt((u - N // 2) ** 2 + (v - N // 2) ** 2)).astype(int)
    vals = np.asarray(values_canon).reshape(-1, 3, N_CANON).mean(1)
    bins = np.unique(rad)
    return bins, np.stack([vals[:, rad == b].mean(1) for b in bins], 1)


def _plot_tracks(res_dir, h1):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(h1["R_shuf"], bins=20, color="0.6", label="shuffled tracks")
    ax[0].axvline(h1["R"], color="C3", lw=2, label=f"real tracks R = {h1['R']:.3f}")
    ax[0].set_xlabel("R = sum V_W / (sum V_W + sum V_I)")
    ax[0].set_title(f"P0.3 within-track share, p = {h1['p']:.3f}", fontsize=9)
    ax[0].legend(fontsize=7)
    b, real = _radial(h1["share_real"][None])
    _, sh = _radial(h1["share_shuf"])
    ax[1].fill_between(b, np.percentile(sh, 2.5, 0), np.percentile(sh, 97.5, 0), color="0.8", label="shuffled 95 %")
    ax[1].plot(b, real[0], color="C3", label="real tracks")
    ax[1].set_xlabel("frequency radius (DC = 0)")
    ax[1].set_ylabel("V_W / (V_W + V_I)")
    ax[1].set_title("within-track share by frequency", fontsize=9)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "track_vs_shuffled.png"), dpi=130)
    plt.close(fig)


def _plot_nuisance(res_dir, pi_tr, pi_va, pi_sh, rho):
    plt = _plt()
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
    vmax = float(max(pi_tr.max(), pi_va.max()))
    for a, p, t in zip(ax[:3], (pi_tr, pi_va, pi_sh), ("pi, training tracks", "pi, validation tracks (unseen signs)",
                                                         "pi, shuffled training tracks")):
        im = a.imshow(to_full(p).numpy(), cmap="viridis", vmin=0, vmax=vmax)
        a.set_title(t, fontsize=8)
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=ax[2], fraction=0.046, pad=0.03)
    ax[3].scatter(pi_tr, pi_va, s=4, alpha=0.5)
    ax[3].set_xlabel("pi train"); ax[3].set_ylabel("pi val")
    ax[3].set_title(f"P0.4 Spearman {rho:.3f} (pass >= {RHO_MIN})", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "nuisance_map.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def _plot_residuals(res_dir, per, models, clus, rng):
    plt = _plt()
    shown = [m for m in (REFEREE, AT_BASE) if m in models]
    fig, ax = plt.subplots(1, len(shown) + 1, figsize=(4.2 * (len(shown) + 1), 3.4), squeeze=False)
    ax = ax[0]
    for d, col in zip(DONORS, ("C3", "C0", "0.4")):
        for a, key in zip(ax, shown + ["ssim"]):
            mean, lo, hi = [], [], []
            for dl in DELTAS:
                k = per[("full", dl, "common")]
                vals = per[("full", dl, d, key)][k]
                m_, l_, h_ = cluster_boot(vals, clus[k], rng, 500)
                mean.append(m_); lo.append(l_); hi.append(h_)
            a.errorbar(DELTAS, mean, yerr=[np.subtract(mean, lo), np.subtract(hi, mean)], color=col, marker="o",
                       capsize=3, label=d)
            a.set_xlabel("pixel RMS delta (matched)")
            a.set_title(f"{key} true-class margin" if key != "ssim" else "SSIM (luminance)", fontsize=9)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "residual_comparison.png"), dpi=130)
    plt.close(fig)


def _grid(res_dir, x_i, src, conds, y_i, make_x, n=8):
    from .make_grids import _save_grid
    seen, pick = set(), []
    for i in range(len(y_i)):
        if int(y_i[i]) not in seen:
            seen.add(int(y_i[i]))
            pick.append(i)
        if len(pick) == n:
            break
    c = conds[("full", DELTA_PRIMARY)]
    rows = []
    for i in pick:
        row = [x_i[i]]
        for d in DONORS:
            row += [src[d][i].float() / 255.0, make_x("full", d, c[d]["lam"], slice(i, i + 1))[0]]
        rows.append(row)
    titles = ["original"] + [t for d in ("same-inst", "same-class", "random") for t in (f"{d} donor", f"x~ {d}")]
    if len(rows) >= 2:
        _save_grid(rows, titles, os.path.join(res_dir, "reconstruction_grid.png"),
                   f"PIFD P0.5: residual mixing at pixel RMS {DELTA_PRIMARY} (M = 1)")


def _ci(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def _report(res, model_names):
    L = ["# PIFD Phase 0 (NOTES.md N30)\n"]
    tr, va = res["tracks"]["train"], res["tracks"]["val"]
    L.append("## P0.1 Tracks\n")
    L.append("| split | images | tracks | size min / median / max | tracks per class min-max |\n|---|---|---|---|---|")
    for name, s in (("train", tr), ("val", va)):
        L.append(f"| {name} | {s['images']} | {s['tracks']} | {s['size_min']} / {s['size_median']:.0f} / "
                 f"{s['size_max']} | {s['tracks_per_class_min']}-{s['tracks_per_class_max']} |")
    h1 = res["h1"]
    L.append(f"\n## P0.2-P0.3 Within-track share of spectral variation (H1)\n\nR real = {h1['R']:.4f}, shuffled "
             f"median = {h1['R_shuf_median']:.4f}, p = {h1['p']:.4f}. **H1: {'PASS' if h1['passed'] else 'FAIL'}**\n")
    h2 = res["h2"]
    L.append(f"## P0.4 Nuisance map transfer (H2)\n\nSpearman(pi train, pi val) = {h2['rho']:.3f} (pass >= {RHO_MIN}); "
             f"noise ceiling at validation size = {h2['ceiling']:.3f}; pi real vs shuffled = "
             f"{h2['rho_real_vs_shuffled']:.3f}. **H2: {'PASS' if h2['passed'] else 'FAIL'}**\n")
    L.append(f"## P0.5 Reconstruction\n\nTargets: {res['n_targets']} validation images ({res['n_single_frame']} in "
             f"single-frame tracks skipped). Reachable at delta = {DELTA_PRIMARY}, M = 1: " +
             ", ".join(f"{d} {100 * v:.1f} %" for d, v in res["reachable_primary"].items()) + ".\n")
    L.append(f"## P0.6 Frozen models ({', '.join(model_names) or 'none found'})\n")
    h3 = res["h3"]
    if h3:
        L.append(f"E0 margin, same-instance minus same-class, delta = {DELTA_PRIMARY}, M = 1 (n = {h3['n']}): "
                 f"{_ci(h3['diff'])}. **H3: {'PASS' if h3['passed'] else 'FAIL'}**\n")
        L.append(f"- same-instance minus random: {_ci(h3['vs_random'])}")
        L.append(f"- unmatched (lam = {LAM_UNMATCHED}): {_ci(h3['unmatched'])}")
        for (mk, dl), t in h3["by_delta"].items():
            L.append(f"- mask {mk}, delta {dl}: {_ci(t)}")
        for m, t in h3["other_models"].items():
            L.append(f"- {m} margin, same-instance minus same-class: {_ci(t)}")
        L.append("")
    else:
        L.append(f"{REFEREE} missing: H3 not evaluated.\n")
    L.append(f"### H4 (reported, not gating), delta = {DELTA_PRIMARY}, M = 1\n")
    L.append("| donor | SSIM | E0 accuracy | E3 margin drop from clean |\n|---|---|---|---|")
    for d, h in res["h4"].items():
        L.append(f"| {d} | {h['ssim']:.3f} | {h.get('e0_acc', float('nan')):.3f} | "
                 f"{_ci(h['e3_margin_drop']) if 'e3_margin_drop' in h else '-'} |")
    L.append(f"\n## P0.7 Verdict: **{res['verdict']}**\n")
    L += [f"- {r}" for r in res["reasons"]]
    L.append("\nCaveats: tracks are consecutive frames of one sign, so within-track variation is mostly scale, blur "
             "and small shifts, and H1 is expected to pass. At a matched pixel budget, preserving class evidence (H3) "
             "and challenging the AT base (H4) pull in opposite directions. Only targets reachable by all three "
             "donors enter each comparison, so near-duplicate frames (same-instance donors too similar to reach "
             "delta) are excluded. PIFD training is not built.\n")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------- data and CLI
def load_inputs(data, out):
    from .data import load_train_val, read_split_file
    tr, va = load_train_val(data, out)
    tr_items = read_split_file(os.path.join(out, "split", "train.txt"))
    va_items = read_split_file(os.path.join(out, "split", "val.txt"))
    tr_t, tr_keys = track_index([r for r, _ in tr_items], [l for _, l in tr_items])
    va_t, va_keys = track_index([r for r, _ in va_items], [l for _, l in va_items])
    overlap = set(tr_keys) & set(va_keys)
    if overlap:
        raise RuntimeError(f"{len(overlap)} tracks are in both splits (e.g. {next(iter(overlap))}): split is broken")
    return tr.imgs, tr.labels.numpy(), tr_t, va.imgs, va.labels.numpy(), va_t


def load_models(out, device, seed=0):
    from .data import load_stats
    from .models import build_model
    from .storage import get_syncer, rel_to_out
    mean, std = load_stats(out)
    models, syncer = {}, get_syncer(out)
    for m in MODELS:
        p = os.path.join(out, "runs", m, f"seed{seed}", "checkpoints", "best.pt")
        syncer.ensure(rel_to_out(out, p))
        if not os.path.exists(p):
            print(f"[pifd] {m}: {p} not found, skipped")
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        net = build_model(ck["cfg"], mean, std).to(device).float().eval()
        net.load_state_dict(ck["model"])
        models[m] = net
    return models


def synthetic_inputs(n_classes=4, tracks_per_class=6, frames=6, seed=0):
    """Tiny data set with real track structure: each track is one random 'sign' seen at small shifts and gains."""
    g = torch.Generator().manual_seed(seed)
    imgs, ys, ts = [], [], []
    base = torch.rand(n_classes, 3, N, N, generator=g)
    for c in range(n_classes):
        for t in range(tracks_per_class):
            inst = (0.6 * base[c] + 0.4 * torch.rand(3, N, N, generator=g)).clamp(0, 1)
            for f in range(frames):
                x = torch.roll(inst, shifts=(f % 3 - 1, f % 2), dims=(1, 2)) * (0.8 + 0.05 * f)
                imgs.append((x.clamp(0, 1) * 255).round().to(torch.uint8))
                ys.append(c)
                ts.append(c * tracks_per_class + t)
    imgs, ys, ts = torch.stack(imgs), np.array(ys), np.array(ts)
    va = np.isin(ts % tracks_per_class, [0, 1])
    return imgs[~va], ys[~va], ts[~va], imgs[va], ys[va], ts[va]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-shuffle", type=int, default=N_SHUFFLE)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--max-targets", type=int, default=None, help="subsample validation targets (default: all)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="synthetic tracks and two untrained models, CPU, < 1 min")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    from .common import get_device, set_seed
    set_seed(0)
    device = get_device(force_cpu=args.cpu or args.smoke)
    res_dir = os.path.join(args.out, "results", "pifd")
    if args.smoke:
        from .models import ResNet18
        inputs = synthetic_inputs()
        models = {m: ResNet18(dual_bn=False).eval() for m in (REFEREE, AT_BASE)}
        analyse(*inputs, models, res_dir + "_smoke", n_shuffle=19, n_boot=200, device=device, max_targets=16)
        return
    inputs = load_inputs(args.data, args.out)
    models = load_models(args.out, device)
    analyse(*inputs, models, res_dir, n_shuffle=args.n_shuffle, n_boot=args.n_boot, device=device,
            max_targets=args.max_targets)
    from .storage import get_syncer
    get_syncer(args.out).push_now()


if __name__ == "__main__":
    main()
