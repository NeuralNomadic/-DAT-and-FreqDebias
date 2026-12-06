"""Template-Discriminative Spectral (TDS) masks and mixing, as specified by the student (NOTES.md N28).

Building blocks only: used by the Phase-0 gate (src/template_checks.py). No training method uses them yet (E7a/E7b
are proposals, to be built only if the gate opens). All spectra are in the §6.1 layout (fftshift, DC at (16, 16)),
the same layout as E5's band masks B, and computed in float32.

Step 1  Template orbit (25 poses):  scales {0.80, 0.85, 0.90, 0.95, 1.00} x rotations {-10, -5, 0, +5, +10} deg, grey
        (0.5) fill. Per pose g: subtract the per-channel mean, multiply by a 2-D Hann window W, and take the
        log-amplitude normalised by its L2 norm over all 3 x 32 x 32 values; average over the poses:
            S_c = (1/M) sum_m  log(1 + |F(W * g~_m(T_c))|) / || log(1 + |F(W * g~_m(T_c))|) ||_2      (TDS Eq. S)
Step 2  d_{c,c'} = 1 - cos(vec S_c, vec S_c')                                                       (TDS Eq. d)
        w_{c,c'} = softmax over c' != c of (-d_{c,c'} / tau_n),  tau_n = 0.05                        (TDS Eq. w)
        D_c      = sum_{c' != c} w_{c,c'} |S_c - S_c'|           per channel, 3 x 32 x 32              (TDS Eq. D)
        P_c      = sigmoid((D_c - eta_c) / (tau_m std(D_c))),  eta_c = (1 - q) quantile of D_c, q = 0.35  (TDS Eq. P)
        P_c^sym  = (P_c + P_c(-u, -v)) / 2;  DC: 0 for same-class mixing, 1 for cross-class mixing
Step 3  A~ = P A_i + (1 - P)((1 - xi) A_i + xi A_j),  xi ~ U(0, 1)                                  (TDS Eq. M1)
        A^ = max(0, (P + (1 - P) p) A~),  p ~ N(1, sigma_p^2) conjugate-symmetric                    (TDS Eq. M2)
        x_tds = clip(Re F^-1(A^ exp(i Phi_i)), 0, 1)                                                  (TDS Eq. M3)

Choices the specification leaves open (defaults here, recorded in NOTES.md N28): tau_m = 0.25 (sigmoid width in units
of std(D_c)); D_c and P_c are kept per channel (the specified lookup tensor is 43 x 3 x 32 x 32); sigma_p = 0.1 (E5's
value); rotation and scaling with bilinear interpolation about the image centre.
"""
import torch
import torch.nn.functional as F

from .common import fp32_ctx
from .fourier import N, conj_mirror_shifted, fft2_shift, ifft2_shift_complex, symmetrize_field

SCALES = (0.80, 0.85, 0.90, 0.95, 1.00)
ANGLES = (-10.0, -5.0, 0.0, 5.0, 10.0)
TAU_N, Q_PROTECT, TAU_M, SIGMA_P = 0.05, 0.35, 0.25, 0.1


def orbit(T: torch.Tensor, scales=SCALES, angles=ANGLES, fill: float = 0.5) -> torch.Tensor:
    """All poses of each template: C x 3 x 32 x 32 -> C x M x 3 x 32 x 32 (M = len(scales) * len(angles))."""
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode
    poses = [TF.affine(T, angle=a, translate=[0, 0], scale=s, shear=[0.0, 0.0],
                       interpolation=InterpolationMode.BILINEAR, fill=[fill] * T.shape[1])
             for s in scales for a in angles]
    return torch.stack(poses, 1)


def mean_log_spectrum(T: torch.Tensor, scales=SCALES, angles=ANGLES) -> torch.Tensor:
    """S_c (TDS Eq. S): orbit-averaged, L2-normalised log-amplitude, C x 3 x 32 x 32, shifted layout."""
    with fp32_ctx(T.device):
        G = orbit(T.float(), scales, angles)                                     # C x M x 3 x H x W
        G = G - G.mean(dim=(-2, -1), keepdim=True)                               # g~ = g - mu(g), per channel
        h = torch.hann_window(N, periodic=False, device=T.device)
        G = G * (h.view(-1, 1) * h.view(1, -1))                                  # Hann window W
        L = torch.log1p(torch.fft.fftshift(torch.fft.fft2(G), dim=(-2, -1)).abs())
        L = L / L.flatten(2).norm(dim=2).clamp(min=1e-12).view(*L.shape[:2], 1, 1, 1)
        return L.mean(1)


def cosine_distance(S: torch.Tensor) -> torch.Tensor:
    """d_{c,c'} = 1 - cos(vec S_c, vec S_c') (TDS Eq. d), C x C."""
    V = F.normalize(S.flatten(1).double(), dim=1)
    return (1.0 - V @ V.T).float()


def neighbour_weights(d: torch.Tensor, tau_n: float = TAU_N) -> torch.Tensor:
    """w_{c,c'} = softmax_{c' != c}(-d_{c,c'} / tau_n) (TDS Eq. w); zero on the diagonal, rows sum to 1."""
    logits = -d.double() / tau_n
    logits.fill_diagonal_(float("-inf"))
    return torch.softmax(logits, dim=1).float()


def discriminative_map(S: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """D_c = sum_{c'} w_{c,c'} |S_c - S_c'| (TDS Eq. D), per channel: C x 3 x 32 x 32."""
    diff = (S.unsqueeze(1) - S.unsqueeze(0)).abs()                               # C x C x 3 x H x W
    return torch.einsum("ck,ckxyz->cxyz", w, diff)


def protection_mask(D: torch.Tensor, q: float = Q_PROTECT, tau_m: float = TAU_M, dc: float = 0.0) -> torch.Tensor:
    """P_c^sym (TDS Eq. P): soft mask protecting the top q fraction of D_c, conjugate-symmetric, DC set to `dc`."""
    flat = D.flatten(1)
    eta = torch.quantile(flat, 1.0 - q, dim=1).view(-1, 1, 1, 1)
    sd = flat.std(dim=1).clamp(min=1e-12).view(-1, 1, 1, 1)
    P = torch.sigmoid((D - eta) / (tau_m * sd))
    P = 0.5 * (P + conj_mirror_shifted(P))                                       # exact conjugate symmetry
    P[..., N // 2, N // 2] = dc                                                  # DC policy
    return P


def build_masks(T: torch.Tensor, q: float = Q_PROTECT, tau_n: float = TAU_N, tau_m: float = TAU_M):
    """Everything Step 1-2 produces, from 43 templates: dict with S, d, w, D, P_same (DC 0), P_cross (DC 1)."""
    S = mean_log_spectrum(T)
    d = cosine_distance(S)
    w = neighbour_weights(d, tau_n)
    D = discriminative_map(S, w)
    return {"S": S, "d": d, "w": w, "D": D, "P_same": protection_mask(D, q, tau_m, 0.0),
            "P_cross": protection_mask(D, q, tau_m, 1.0)}


def tds_mix(x_i, x_j, P, xi=None, sigma_p: float = SIGMA_P, p=None, return_imag=False):
    """TDS-Mixup (TDS Eq. M1-M3): mix only in the nuisance complement (1 - P); keep x_i's phase.
    P: B x 3 x 32 x 32 (the rows P_same[y] or P_cross[y]). xi: None -> U(0, 1); p: None -> sampled."""
    with fp32_ctx(x_i.device):
        A_i, P_i = fft2_shift(x_i)
        A_j, _ = fft2_shift(x_j)
        Bn = x_i.shape[0]
        if xi is None:
            xi = torch.rand(Bn, 1, 1, 1, device=x_i.device)
        elif not torch.is_tensor(xi):
            xi = torch.full((Bn, 1, 1, 1), float(xi), device=x_i.device)
        P = P.float()
        A_t = P * A_i + (1.0 - P) * ((1.0 - xi) * A_i + xi * A_j)                 # Eq. M1
        if p is None:
            p = symmetrize_field(1.0 + sigma_p * torch.randn_like(A_t))
        A_h = F.relu((P + (1.0 - P) * p) * A_t)                                   # Eq. M2
        z = ifft2_shift_complex(A_h, P_i)
        x_t = torch.clamp(z.real, 0.0, 1.0)                                       # Eq. M3
        return (x_t, z.imag.abs().max()) if return_imag else x_t
