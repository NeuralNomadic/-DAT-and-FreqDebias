# NOTES — adaptations and paper/code discrepancies

Every entry here is a choice the student must be able to justify (CLAUDE.md tags: `[adaptation]`, or a
paper-vs-code difference resolved in favour of the official code, §5.7).

## N1. DAT generator architecture (official code vs CLAUDE.md §5.7)
* **Code:** `Generator_MLP` has **five** linear layers (128 → 256 → 512 → 1024 → 3·H·W), LeakyReLU(0.2), with
  `BatchNorm1d(out, 0.8)` after blocks 2–4 (the positional `0.8` is the `eps` argument of `BatchNorm1d`; it is
  reproduced as eps = 0.8). CLAUDE.md said "four linear layers"; the code (4 hidden blocks + output layer) is followed.
* Input = `z ~ N(0, I)` with 100 dims concatenated with the classifier **logits** of the clean image (143 dims).
* Output = sigmoid → values in (0, 1), reshaped to **3 × 32 × 32** and mixed with the raw fftshift-ed amplitude
  with **no rescaling**: `A_mix = λ·A_G + (1 − λ)·A`. Since the raw amplitude is O(1)–O(1000) while A_G ∈ (0,1),
  the mix mostly attenuates the amplitude by (1 − λ) plus a small learned term. This is what the official code
  does and is reproduced as-is (file `src/aag.py`, `src/methods/dat.py`).
* The official module also defines an unused `nn.Embedding` and `nn.Linear`; omitted.

## N2. DAT spectrum convention (code vs CLAUDE.md §5.7)
* CLAUDE.md wrote `rfft2` (3×32×17). The official code uses the **full** `fft.fftn` over (H, W), fftshift-s the
  amplitude only, keeps the phase unshifted, and reconstructs with `ifftshift(A)·exp(iP) → ifftn → real → clip[0,1]`.
  The code is followed (`src/fourier.py: fft2_dat / ifft2_dat`); the generator therefore outputs 3×32×32 and the
  output **is clipped** to [0, 1] (the code does).

## N3. DAT branch inputs (code)
* The code computes amplitude/phase and the conditioning logits from the **un-augmented** clean image (`img_o`,
  `transform_test`) and applies `RandomHorizontalFlip + RandomCrop(32, padding=3)` **after** the mix (kornia).
  Here: the dataset returns `x_orig`; the DAT branch mixes `x_orig` and then applies the project's random crop
  (32, padding 3, reflect) — **no flip** (CLAUDE.md §3.2). Rotation / colour jitter are not applied post-mix
  (the code does not either). The base branch uses the normally augmented `x`.

## N4. Label smoothing 0.5 in the shared adversarial base (official DAT code) — DECIDED 2026-11-14
* The official code sets `args.alpha = 0.5` and uses it as `label_smoothing=0.5` in **every** CE term: in the
  EAEG attack loss (`perturb_input`) and in both branches of the training loss (`one_step`, `criterion`).
* CLAUDE.md §4.5 writes `CE(f(v), y)` plainly, but §5.7 says to follow the code where paper and code disagree,
  and the fairness rule requires E3/E5/E6 to share one base. **Student decision (2026-11-14): follow the code.**
  `configs/_defaults.yaml` sets `label_smoothing: 0.5`; it is consumed only by the shared base, i.e. the EAEG
  attack CE and the L_AT CE of E3, E5, E6, A1–A6, and the plain CE that replaces L_AT in E4.
* E0 (standard CE), E1 (PGD-AT) and E2 (TRADES) do **not** use label smoothing, so they match their papers.
  Consequence for the thesis: part of any E3-vs-E2 gap may come from label smoothing rather than from EAEG;
  say so when discussing H1.

## N5. KL direction / reduction / detach (code, CLAUDE.md §4.5)
* Attack and loss β-terms use `F.kl_div(log_softmax(f(v')), softmax(f(v)), reduction='batchmean')`
  = KL( f(v) ‖ f(v') ). In the training loss neither side is detached (code). In the attack, f(v) is a
  constant w.r.t. v' (computed once under `no_grad`, equivalent to the code which recomputes it each step).
* JS term exactly as in the code: `m = clamp((p+q)/2, 1e-7, 1).log(); JS = (kl_div(m, p) + kl_div(m, q)) / 2`.

## N6. DAT generator step
* As in the code, the generator is updated **after** the classifier step with a **fresh forward pass** of all
  four inputs (x, x', x̂ attached, x̂') and `g_loss = −L_DAT`; BN running statistics are therefore updated twice
  per batch (code behaviour). The classifier's parameters are frozen (`requires_grad=False`) during this pass
  purely to save compute; in the code their gradients are simply discarded by the next `zero_grad()`.
* AWP (`awp_warmup=10000`) and the weight-averaging variables in the official script are inactive by default and
  are not ported. The code's 200-epoch schedule is replaced by the shared schedule (§4.3).

## N7. Fo-Mixup segment partition on the Nyquist row/column [adaptation]
* With a 32-point FFT the row/column at shifted index 0 (du = −16 or dv = −16) is its own conjugate mirror, so
  `atan2(dv, du) mod π` would place (−16, 5) and (−16, −5) in different sectors and break conjugate symmetry.
  On those positions the angle is computed from (|du|, |dv|). All 144-segment masks are verified
  conjugate-symmetric by `tests/test_fourier_fomixup.py`.
* Empty (ring, sector) combinations (e.g. inner rings have fewer than 12 sectors) are excluded from K-means
  and stored with cluster label 255.

## N8. Fo-Mixup Eq. 2 noise p [adaptation]
* `p ~ N(1, 0.1²)` is sampled **conjugate-symmetrically** (one half of the spectrum sampled, mirrored onto the
  other) so the mixed spectrum stays Hermitian and x̃ is real. Taking the real part of a non-symmetric spectrum
  is mathematically the same as symmetrising the spectrum, so this only makes the implementation explicit.

## N9. Confidence sampling implementation [adaptation]
* The entropy of f(x̃) is computed with BN-B in **eval** mode under `no_grad` (so BN-B running statistics are not
  polluted by an extra forward), then only the kept 50% of x̃ are attacked and forwarded through BN-B in train
  mode. This equals "mask and renormalise by the number kept" for every x̃ loss term, while BN-B batch
  statistics are computed on the kept subset only, and it halves the x̃-branch attack cost.
* The consistency KL (Eq. 3) is implemented literally as KL( σ(f(x̃)/τ) ‖ σ(f(x)/τ) ) with τ = 4, weight 1.0,
  no τ² factor, both sides attached.

## N10. K-means verification
* The test compares the batched torch K-means with scikit-learn's Lloyd algorithm started from the **same quantile
  centres** (`n_init=1, max_iter=20, tol=0`), i.e. it verifies the implementation, not k-means++ initialisation.

## N11. train_log.csv `train_clean_acc` for E1
* PGD-AT (E1) forwards only x′ during training; its logged training accuracy is measured on x′. All other
  methods log accuracy on the clean x (BN-A).

## N12. AutoAttack protocol
* `version='standard'` attacks (apgd-ce, apgd-t, fab-t, square) are each run **alone** via
  `attacks_to_run=[atk]` so that a standalone per-attack accuracy exists (needed for the Square sanity check,
  §7.1). The overall AutoAttack accuracy is the fraction of images robust to **all four** — the same quantity
  the sequential 'standard' run reports. Each attack's result is check-pointed (`eval_flags.pt`).

## N13. Corruptions implemented directly (the `imagecorruptions` package is broken on current Colab)
* `imagecorruptions` 1.1.2 (last release) calls `skimage.filters.gaussian(..., multichannel=True)`, removed in
  scikit-image 0.19, imports `pkg_resources`, and depends on `opencv-python`, which conflicts with Colab's
  preinstalled OpenCV. CLAUDE.md §3.3 allows implementing the corruptions directly when the package fails.
* `src/corruptions.py` implements the six corruptions with the package's formulas and severity constants
  (Hendrycks & Dietterich, ICLR 2019). Gaussian blur uses `scipy.ndimage.gaussian_filter` with
  `mode='nearest', truncate=4`, which is what `skimage.filters.gaussian` computes per channel; brightness uses
  matplotlib's RGB↔HSV, the same formulas as `skimage.color`.
* Corruptions are applied to the original-resolution test image (no upsampling of small images any more), then
  resized to 32×32. Randomness: one `np.random.RandomState(1000·corruption_index + severity)` per array.
* Cache: 30 uint8 arrays × 12,630 × 3 × 32 × 32 ≈ 1.1 GB, synced to storage and fetched on demand.
* Smoke runs keep their tiny synthetic cache under `OUT/.smoke/`, and a cache of the wrong size is rebuilt.

## N14. Patch attack details [adaptation]
* The patch is initialised at the image's own pixels (so the attack can only lower accuracy from clean), then
  100 signed-gradient steps of 0.05 in [0, 1]. Location: top-left corner uniformly inside the central 24×24
  region, `np.random.RandomState(image_index)`.

## N15. Model initialisation
* All methods use the DAT code's initialisation (Kaiming fan-out conv, Xavier linear, BN γ=1 β=0).

## N16. `--epochs` / `--max-batches` flags
* Exist only for the resume test and smoke runs. Real runs must use the shared schedule in `_defaults.yaml`.

## Open decisions for the student
1. ~~N4 label smoothing~~ decided: 0.5 (2026-11-14).
2. §4.3: 60 vs 100 epochs, decided at Milestone 2 from E3's validation PGD-20 curve.

## N17. Numerically safe KL / JS (value identical to the official code)
* `F.kl_div(log_q, p)` with `p = softmax(logits)` as a non-detached target has a NaN gradient when some `p_c`
  underflows to exactly 0 (the `xlogy` backward evaluates 0/0). This was reproduced in a CPU smoke run of E6
  (generator weights became NaN in one step while gradients were still ~1e-3). All KL/JS terms are therefore
  computed as `sum_c p_c (log p_c − log q_c)` with `log p = log_softmax(logits)`, which has the same value and a
  finite gradient; the KL direction, reduction and JS mixture clamp (1e-7) of the DAT code are unchanged.

## N18. Dataset archive: official 39,209-image training set, not torchvision's archive
* `torchvision.datasets.GTSRB` downloads `GTSRB-Training_fixed.zip`, which holds **26,640** training images
  (the online-competition training set). CLAUDE.md §3 requires the official **39,209**-image final training set,
  which is why the v1 notebook stopped with an `AssertionError` in `make_split`.
* `src/data.py` now downloads the official archives from the same server torchvision uses
  (`GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip`, `GTSRB_Final_Test_GT.zip`), checks their
  MD5 sums and the image counts (39,209 / 12,630), and fails with an explanation otherwise. Checked on
  2026-11-20 by downloading all archives and counting the images.
* The 32×32 caches carry a version number; a cache built from the old archive is detected and rebuilt.

## N19. Colab packages
* `torchattacks` was removed: it is never imported, and its metadata pins `requests~=2.25.1`, which conflicts
  with the `requests` version Colab's own packages require (the v1 install-cell conflict).
* `imagecorruptions` was removed (N13).
* On Colab only AutoAttack is installed, pinned to commit a3922004 and with `--no-deps`, so no preinstalled
  package (torch, numpy, …) is changed (`requirements-colab.txt`). CLAUDE.md §2.3 lists the extras; the two
  removals are deviations from that list.

## N20. Results storage: local disk + sync (instead of writing to Google Drive directly)
* Training writes to the local VM disk (`/content/out`). `src/storage.py` uploads new or changed result files to
  persistent storage at most every 10 minutes during training and after every step, and restores them in a new
  session. Checkpoints and corruption arrays are fetched only when a step needs them.
* Preferred backend: a private Hugging Face dataset repository (free account, `HF_TOKEN` Colab secret). Fallback:
  a Google Drive folder, chosen automatically when Hugging Face is not configured or fails.
* At most `OUT_SYNC_INTERVAL` (10 minutes) of training is lost on a disconnect; `last.pt` is still written every
  epoch locally. The Hugging Face history is squashed after each run so superseded checkpoints do not
  accumulate.
* This changes only where files are kept, not any result; CLAUDE.md §8.1's layout is unchanged inside OUT.

## N21. Observation at Milestone 1: E0 keeps about 10-17% robust accuracy at ε = 8/255
* E0 seed 0 (T4, 2026-11-22): clean 99.32, FGSM 60.51, PGD-20 17.09, PGD-100 14.40, CW∞ 14.71,
  AutoAttack 10.35 (n = 2,000; APGD-CE 12.50, APGD-T 10.55, FAB-T 11.25, Square 25.70). ε sweep:
  75.64 / 46.23 / 17.14 / 6.20 / 2.26 at ε = 2 / 4 / 8 / 12 / 16 (/255).
* CLAUDE.md §12 expects "PGD-20 near 0%". The value is above that. This is recorded as a result; no setting
  was changed for it.
* It does not look like gradient masking: all §7.1 checks pass, the margin-based attacks (CW∞, APGD-T, FAB-T)
  agree with CE-PGD, the black-box Square attack is much weaker than the white-box attacks, and accuracy goes
  to about 2% at ε = 16/255. The attack code was re-read: float32, eval mode, BN-A, projection then clamp.
* A likely reason is that many GTSRB images are very dark: for pixels near 0, the [0, 1] clamp removes half of
  the ε-ball, so the effective budget is smaller than on CIFAR-10. This has not been tested.
* Consequence for the thesis: the robust accuracies of E1-E6 should be read against E0's 10.35% AutoAttack
  baseline, not against 0%.

## N22. Decisions at Milestones 2-3: 60 epochs and float32 training attacks for every run
* **Epochs.** The student kept the 60-epoch schedule (LR ×0.1 at 40 and 50) for all experiments, for the Colab
  compute budget (on a T4, one adversarial run plus its evaluation takes about 3-4 h for E3 and more for E5/E6).
  E0, E3 and E5 (seed 0) were trained with it before the decision, so all runs share one schedule.
  The §4.3 check (is E3's validation PGD-20 still clearly rising at epoch 50?) has not yet been reviewed.
  E3's best epoch is 54, just after the second LR drop. If the curve shows a clear rise at epoch 50, this is
  reported as a limitation of the study rather than changed.
* **Attack precision.** The attacks used during training (EAEG, PGD-10, TRADES inner maximisation) run in
  float32 with autocast disabled, like evaluation. Only the outer training step uses fp16 autocast (§4.3).
  Running the training attacks in fp16 was considered for speed (~1.5-2× estimated) but not adopted, because E3
  and E5 had already been trained in float32 and every method must use the same setup.

## N23. Colour-aware frequency mixing (CLAUDE.md §14, student extension 2026-11-28)
* **Colour space.** ITU-R BT.601 full-range YCbCr (the JPEG convention), affine and exactly invertible
  (`src/color.py`); the inverse matrix is computed from the forward one. All conversions are float32, like the FFTs.
* **α knob.** α = `chroma_protect`: Y is always mixed fully; Cb and Cr are mixed with strength (1 − α) (Fo-Mixup:
  ξ and the Eq. 2 noise are scaled per channel; DAT: λ is scaled per channel). This differs from the original
  plan, which defined α = 0 as "the original RGB scrambling". Amplitude mixing is non-linear (it mixes |F|, not F),
  so mixing in YCbCr with α = 0 is not the same as mixing in RGB; an exact interpolation would need both pipelines
  and, for DAT, a 3-channel generator even at α = 1. The original RGB method therefore stays E5/E6 itself, and a
  trade-off curve uses E5/E6 (RGB) plus CA runs at chosen α values.
* **Fo-Mixup masks.** E5-CA reuses the per-image band masks selected by `precompute_fomixup.py` from the RGB
  spectrum with the frozen E0 model; they are not recomputed on Y. This keeps E5-CA identical to E5 except for the
  colour space of the mix.
* **DAT generator at α = 1.** The output layer produces 1 × 32 × 32 (the Y amplitude) instead of 3 × 32 × 32;
  the hidden layers, conditioning (classifier logits of the clean image), noise and optimiser are unchanged.
  Chroma is passed through exactly, then the code's post-mix crop is applied as in E6.
* **Clipping.** The mixed Y (and, for α < 1, Cb/Cr) is reconstructed by the inverse FFT, converted to RGB and
  clipped to [0, 1]. Where clipping is active, the output's chroma can differ slightly from the input's; the tests
  check exact chroma preservation on unclipped pixels.
* **Phase 0 statistics.** Group accuracies from `eval_flags.pt` (`best.pt`, full test set). Differences between
  runs use a paired bootstrap over test images (2,000 resamples, seed 0); the colour gap resamples the red+blue
  and white image sets separately. The white group has only 360 test images and yellow is one class, so their
  intervals are wide. Colour groups also differ in class mix and difficulty; comparing each method with E3 (same
  images) removes most of that, but not all.
* **Novelty.** Not claimed (CLAUDE.md §13). Frequency-domain augmentation in other colour spaces may exist in the
  literature; the student checks before any claim.

## N24. Phase 0 decision rule tightened (2026-11-28)
* **What was wrong.** The first version of `src/colour_groups.py` called the colour-aware motivation supported
  whenever the colour gap (Δ red+blue − Δ white) was below 0 with its interval excluding 0, and labelled that
  "colour-coded signs lose MORE". A negative gap can also come from white signs *gaining* more than colour-coded
  signs, with no loss on colour-coded signs at all.
* **What happened.** GTSRB, seed 0, E6 vs E3: red +1.95 clean / +1.53 PGD-20, blue −0.45 / −0.96, white +8.06 /
  +3.33. The colour-coded signs gained (about +1.6 clean together), white gained more, so the gap was −6.48 and
  the old rule said "supported". E5 vs E3 had a positive gap (white −7.78 clean). Neither arm shows a real loss on
  colour-coded signs, apart from E6 on blue under PGD-20 (−0.96 [−1.69, −0.23]).
* **New rule** (`colour_groups.verdict`): supported only if Δ red+blue < 0 (interval excludes 0) **and** the gap
  < 0 (interval excludes 0). The table gains a "Δ red+blue" column. For the CA rows (E5-CA vs E5, E6-CA vs E6) the
  verdict asks whether red+blue recovered (interval above 0). CLAUDE.md §14.1 updated to match.
* **Consequence.** Under the new rule Phase 0 does not support the colour-aware variants on GTSRB at seed 0.
  The largest per-group difference between the arms is on the white "End of …" signs (E5 −7.8, E6 +8.1 clean vs
  E3; 4 classes, 360 images); whether it repeats across seeds is checked with Tier 3.

## N25. Bold marks in table_main and table_safety_classes: adversarially trained models only (2026-12-02)
* **Change.** CLAUDE.md §8.4 asked to bold the best value per column. With every column open to every row, the
  bold went to E0's clean accuracy and to E4's FGSM (82.49) and Patch-6px (85.35). E0 and E4 have no adversarial
  training, and E4's attack numbers are inflated by gradient masking (PGD-20 26.59, PGD-100 19.28, AutoAttack
  10.30; validation PGD-20 rising to 58 % late in training), so those bold marks pointed readers to non-robust
  models. The bold is now chosen among the adversarially trained rows (E1, E2, E3, E5, E6 and the colour-aware
  variants), and a note under each table says so. The values themselves are unchanged and E0/E4 are still listed.
* **Not changed.** `table_corruption` still bolds across all rows: corruption accuracy is not affected by gradient
  masking, and the standard models really are best there (AT costs corruption accuracy).
* **Related caveat for H2.** E4 inherits label smoothing 0.5 from the DAT base defaults (N4); E0, E1 and E2 use
  plain cross-entropy. E4 vs E0 therefore differs in label smoothing as well as Fo-Mixup. H2 rests on AutoAttack
  (E4 10.30 vs E0 10.35), which is not inflated by this.

## N26. Class-size-aware vMF extension: paper facts and Phase 0 design (2026-12-05)
* **What FreqDebias's vMF branch is** (arXiv 2509.22412, Sec. 3.2, Eqs. 7–13). The embedding is a 1×1-conv fusion of
  all ResNet-34 stages, L2-normalised. Class-i density C_d(κ_i)·exp(κ_i·μ_iᵀz), with κ_i and μ_i **learned per class**
  and the Bessel normaliser C_d(κ) = κ^{d/2−1} / ((2π)^{d/2} I_{d/2−1}(κ)); the paper does not say how it computes
  I. Posterior (Eq. 10): p(y_i|z) = n_i·p_i(z) / Σ_j n_j·p_j(z) over **two** classes, n_i = class cardinality,
  **no rationale given**. Losses: vMF cross-entropy (μ = 1) and L_sphere = 1 − 1/(1 + KL(vMF_S ‖ vMF_T)) (ρ = 0.1),
  a *distribution-level* match between the Fo-Mixup domain and the original domain, not a per-image pull. κ value
  not reported. The long-tail argument comes from a cited work ([29]), not from FreqDebias's own experiments.
* **Why n_i alone does not protect rare classes.** Multiplying by n_i = adding log n_i to the logits. Kept at test
  time it is just the class prior. Protection needs log n_i in training and **not** at test (Balanced Softmax / logit
  adjustment: Ren et al. 2020; Menon et al. 2021). AT-BSL (CVPR 2024) found this to be the key component of
  long-tailed AT, so any vMF-AT run needs a control without Fo-Mixup (E3-vMF, CLAUDE.md §15.2).
* **Phase 0 choices** (`src/class_size.py`). n_i from the saved training split (what the models trained on, not the
  official counts). Groups by thirds of the class ranking rather than a fixed n_i threshold, so each group has
  ~14 classes and ~1/3 of the classes. Two criteria, both required: rare signs less robust (tail gap) **and** the gap
  is larger under attack than on clean images (robust amplification), because the extension's claim is about
  robustness ("rare signs collapse under attack"), and rare classes may also be harder for reasons unrelated to
  attacks. Decision run: E5. Intervals cover test-image noise only; a correlation with n_i is not causal.

## N27. Phase 0 outcomes over three seeds: vMF extension closed, white-sign swing reproducible (2026-12-05)
Decision rule fixed **before** seeds 1 and 2 were looked at: close the vMF extension unless both seeds give
"SUPPORTED" for E5. Result: no seed does. `src.class_size` and `src.colour_groups` run on seeds 0, 1, 2 (E3, E5, E6
have three seeds; the other runs only seed 0).

* **Class size (CLAUDE.md §15.1), E5:**

  | E5 | seed 0 | seed 1 | seed 2 | mean |
  | --- | --- | --- | --- | --- |
  | tail gap PGD-20 (tail − head) | −4.94 [−7.89, −2.00] | −2.93 [−5.94, +0.03] | −5.86 [−8.92, −2.79] | −4.58 |
  | robust amplification | +0.71 [−1.96, +3.27] | +1.75 [−0.97, +4.29] | −0.63 [−3.36, +1.98] | +0.61 |

  Rare signs (14 classes with n_i 180–360; 1,110 test images) are consistently ~4.6 points less robust, but they are
  as much less accurate on clean images: the attack does not cost them more. **The class-size-aware vMF branch is not
  built; reported as a tested, unsupported motivation.** E3's amplification leans negative (−2.39, −0.10, −2.44;
  mean −1.64, no single interval excludes 0) and E5's exceeds it in every seed (+3.10, +1.85, +1.81): Fo-Mixup does
  not leave a rare-sign robustness gap for vMF to close. Spearman(per-class PGD-20, n_i) is +0.08 to +0.18 in every
  run; its printed interval resamples images only, and with 43 classes |ρ| needs ≈ 0.30 for p < 0.05 at the class
  level, so class size is at most a weak predictor.
* **E5 vs E3, rare vs common signs, clean** (Δ tail − Δ head): −3.91, −1.06 [−2.14, +0.11], −1.21 [−2.23, −0.16];
  mean −2.06. Same direction every seed but smaller than seed 0 suggested, and mostly the white signs: classes 32,
  41, 42 are in the tail (≈ 210 of its 1,110 test images) and E5 loses ~8 points on white signs, which is roughly the
  whole tail effect at seeds 1 and 2. Under PGD-20 no change (−0.81, +0.78, +0.60).
* **E6 vs E3, PGD-20:** tail +1.35, +4.77, +3.51 (mean +3.2) vs head +1.56, +0.82, +0.65 (mean +1.0); Δ tail − Δ head
  −0.21, +3.95, +2.86 (mean +2.2; interval above 0 at seeds 1 and 2). DAT's robust gain is larger on rare signs in
  2 of 3 seeds; overlaps with E6's white-sign gain, so not separable from it.
* **White "End of …" signs (classes 6, 32, 41, 42; 360 test images), vs E3:**

  | | seed 0 | seed 1 | seed 2 | mean |
  | --- | --- | --- | --- | --- |
  | E5 clean | −7.78 | −7.78 | −9.44 | −8.3 |
  | E5 PGD-20 | −2.50 | −4.44 | −3.61 | −3.5 |
  | E6 clean | +8.05 | +8.89 | +8.89 | +8.6 |
  | E6 PGD-20 | +3.33 | +5.28 | +2.50 | +3.7 |

  Opposite directions, every seed, all intervals reviewed exclude 0: the largest per-group difference between the
  arms in the study and the most reproducible one. Not explained yet; hypothesis (unchecked): the thin diagonal
  stripe that separates "End of …" signs from their restriction signs is fine luminance structure that Fo-Mixup's
  mixing outside the band mask degrades. Needs the predicted classes (eval_flags.pt stores correctness only).
* **Colour-aware motivation (CLAUDE.md §14.1), seeds 1 and 2:** E5 and E6 gain on red+blue vs E3 in every seed
  (E5 PGD-20 at seed 2: +0.01, null); the colour gap is negative only when white moves more. Not supported at any
  seed, consistent with the negative E5-CA / E6-CA results (N24).
* `colour_groups` writes its tables without a seed suffix, so `results/table_colour_*` hold the last seed run; the
  numbers above are from the printed outputs.

## N28. Phase-0 gate for TDS-AT; extension cells removed from the notebook (2026-12-07)
* **Notebook.** At the student's request the colour-aware (§14) and class-size vMF (§15) cells were removed from
  `colab_runner_v2.ipynb` (both extensions are closed, N27). Their code, configs and tests stay; README lists the
  command lines. The 39 main cells are unchanged. Two cells were appended for the gate below.
* **Proposal under test (student's specification, not built as a training method).** TDS-AT (E7a same-class
  partner, E7b cross-class partner) replaces E5's band masks with soft protection masks from the 43 StVO pictograms.
  `src/tds.py` implements it as specified: 25-pose orbit (scales 0.80-1.00 x rotations ±10°, grey fill), per-channel
  mean removal, 2-D Hann window, L2-normalised log-amplitude averaged over poses (S_c); d = 1 − cos(S_c, S_c');
  softmax neighbour weights (τ_n = 0.05); D_c = Σ w |S_c − S_c'|; P_c = sigmoid((D_c − η_c)/(τ_m·std D_c)) with
  η_c the (1 − q) quantile, q = 0.35; conjugate-symmetrised; DC = 0 (same-class) or 1 (cross-class); mixing only in
  (1 − P) with amplitude noise only in (1 − P).
* **Choices the specification leaves open (defaults, change with care):** τ_m = 0.25; D_c and P_c kept per channel
  (the specified lookup tensor is 43 × 3 × 32 × 32); σ_p = 0.1 (E5's value); bilinear rotation/scaling about the
  centre. The StVO icons are not in the repository: the student supplies them (`--icons DIR`, `0.png` … `42.png`,
  alpha on grey, resized to 32 × 32). Until then class-mean training images stand in; that result is provisional.
* **Gate (`src/template_checks.py`), rules fixed before running:**
  - 0.1: Spearman(d_min_c, per-class PGD-20) over 43 classes, per-class accuracy averaged over the available seeds;
    PASS if ρ > 0.30 and p < 0.05 for each of E3, E5, E6. Classes are the units (fixes the image-only interval of
    `class_size`, N27). Secondary, not gating: a pixel (phase-aware) template distance.
  - 0.2: H_c = top 35 % of D_c; exposure = Σ_{H_c} D_c(1 − B) / Σ_{H_c} D_c over each image's 3 stored E5 masks;
    white (6, 32, 41, 42) vs blue/yellow (12, 33-40), one-sided exact permutation test over the 13 classes (715
    splits); PASS if white > blue/yellow with p < 0.05. Specificity reported: the same with S_c as weights.
  - 0.3: `figures/template_check_grid.png` (original, E5 Fo-Mixup, TDS-Same, TDS-Cross at ξ = 0.5 without noise,
    E5's B, P_c, template) for classes 6, 32, 41, 42, 24, 27, 30.
  - Train E7a/E7b only if 0.1 and 0.2 both pass.
* **Points to settle before any E7 run (for the student's review):**
  - E5 keeps one of 8 clusters, so it mixes ~85-90 % of every image's spectrum whatever the class; Check 0.2 can
    only show differences on top of that baseline (synthetic test: ~0.88 for every class).
  - S_c is an amplitude spectrum: it ignores where strokes are. Two signs with the same strokes in different places
    look alike to d, which is why the phase-aware pixel distance is reported next to it.
  - The specified E7 loss is E6's (L_AT on both views + 2·JS), without E5's KL, CAM term and confidence sampling.
    E7a vs E5 therefore changes the loss as well as the masks; only E7 vs E6 isolates the perturbation source.
  - Restricting E5's Eq. 2 noise to (1 − P) is a design change, not a bug fix: FreqDebias Eq. 2 applies p to the
    whole spectrum, and E5 implements it as printed (§6.4).
  - The conjugate symmetrisation of P_c is a no-op for masks built from amplitude spectra (already symmetric);
    harmless, kept as specified.
  - The specification's claims ("structurally unique", "exact", "fixing a flaw") are not checked; do not describe
    the method as novel (§13).

## N29. TDS Phase-0 gate result: CLOSED (2026-12-07)
Run with class-mean templates (`--icons` not given), so formally provisional; rules as fixed in N28.

* **Check 0.1 PASS.** Spearman(d_min, per-class PGD-20), 43 classes:

  | | seed 0 | seed 1 | seed 2 | 3-seed mean (gate) |
  | --- | --- | --- | --- | --- |
  | E3 | +0.48 (p 0.001) | +0.43 (0.004) | +0.45 (0.003) | +0.44 (0.003) |
  | E5 | +0.43 (0.004) | +0.43 (0.004) | +0.43 (0.004) | +0.43 (0.004) |
  | E6 | +0.41 (0.006) | +0.41 (0.007) | +0.42 (0.005) | +0.42 (0.005) |

  The phase-aware pixel distance gives the same (+0.39 to +0.49). Closest look-alikes are sensible: the curve and
  animal warning triangles (19, 31, 23, 21; d_min 0.014-0.018), speed limits (30↔50, 80↔120), pedestrian/children
  triangles, and the four white "End of …" signs pick each other. **Reportable finding:** template proximity
  predicts per-class robust accuracy (ρ ≈ 0.43, every run and seed), class size does not (ρ 0.08-0.18, N27): GTSRB's
  robustness failures follow confusable signs, not rare ones. Limits: equal for E3, E5, E6 (a property of the task,
  not of E5's masks); expected, since nearby classes are easier to push across; class size not partialled out.
* **Check 0.2 FAIL, opposite direction.** Exposure of the top-35 % D_c to mixing: white 0.944 (6: 0.952, 32: 0.923,
  41: 0.958, 42: 0.941) vs blue/yellow 0.969; difference −0.025, exact permutation p = 0.973. Specificity control
  also negative (−0.005, p = 0.951). Every class lies between 0.92 and 0.98: E5's kept cluster holds only a few
  percent of any class's discriminative energy, so E5 mixes almost the whole spectrum for every class and mask
  placement cannot plausibly explain a class-specific 8-point drop. An icon re-run would make the verdict final but
  is unlikely to reverse it (ceiling, and the effect points the wrong way).
* **Check 0.3 (grid).** With class-mean templates every P_c is a similar central low-frequency disc (means blur
  strokes), so TDS reduces to "mix only high frequencies"; TDS-Cross can add high-frequency grain from the other
  class (class 24). Fo-Mixup damages very dark images most (classes 6 and 30: brightening and colour noise), and
  several white-sign photos are dark or backlit.
* **Decision.** Gate CLOSED: TDS-AT (E7a/E7b) is not built. `src/tds.py` and `src/template_checks.py` stay as the
  record of the test. The white-sign swing remains unexplained; next candidates: ablation A4 (E5 without confidence
  sampling: rare, look-alike white signs may be dropped from the mixed branch more often), A3 (no CAM term), and a
  confusion / dark-image analysis of the 360 white test images with E3, E5, E6.

## N30. Phase 0 for PIFD (physical-instance frequency debiasing): definitions and pass rules (2026-12-07)
Rules fixed here before any run on real data. `src/pifd_checks.py`, tests in `tests/test_pifd_checks.py`, one
notebook cell appended. Nothing is trained; PIFD training (a "PIFD-DAT" arm) is not built.
* **Question (student's specification).** Does the GTSRB track structure (≈30 consecutive photos of one physical
  sign, §3.1) say where and how to perturb the Fourier amplitude better than random or same-class mixing?
* **Choices the specification leaves open (my defaults, change with care):**
  - Track key = (class, track id from `TTTTT_IIIII.ppm`); the split already keeps every track on one side.
  - Spectrum = log(1 + |fftshift(fft2(x_c))|) per channel (§6.1 layout), on the canonical half of the conjugate
    pairs (514 positions × 3 channels), float32 with class-centred sums.
  - V_W / V_I / V_C = within-track / between-track-within-class / between-class variance per position; they sum
    exactly to the total variance (tested). R = ΣV_W / (ΣV_W + ΣV_I).
  - Shuffled control: images re-assigned to tracks at random within their class, track sizes kept, 99 shuffles.
  - Nuisance map π = V_W / (V_W + V_I + V_C), channel mean. Secondary perturbation mask = top 35 % of π_train.
  - Residual reconstruction: A' = A_i + λ·M·(A_j − A_i) with x_i's phase, clipped to [0, 1] (Fo-Mixup's linear
    amplitude mixing, §6.4, without noise). Donors for a validation target: same-instance = another frame of the
    same validation track; same-class = a training image of the same class (another physical sign); random = a
    training image of another class.
  - Matched strength = pixel RMS ‖x̃ − x_i‖ / √3072 ∈ {0.02, 0.04, 0.06}, λ bisected per image (25 steps);
    δ = 0.04 primary. Each comparison uses only targets reachable by all three donors at λ ≤ 1 (counts reported).
    Unmatched check: λ = 0.5 for every donor.
  - Frozen models: seed-0 best.pt of E0, E3, E5, E6, BN-A. Metrics: accuracy, true-class logit margin, consistency
    with the clean prediction, SSIM of the luminance (7 × 7 Gaussian window, σ 1.5).
* **Pass rules:**
  - H1 (tracks are distinctive): p = (1 + #{R_shuf ≤ R_real}) / 100 < 0.05.
  - H2 (map transfers to unseen signs): Spearman(π from training tracks, π from validation tracks) ≥ 0.80 over the
    514 positions. Reported: the noise ceiling (training-track subset of validation size vs the rest) and π real vs
    π shuffled.
  - H3 (better class preservation at equal strength): E0 margin, same-instance − same-class, δ = 0.04, M = 1; PASS
    if the lower end of the 95 % cluster-bootstrap interval (validation tracks resampled, 2,000) is > 0. E0 is the
    referee because it never saw perturbed images. Other models, δ values, the nuisance mask and same-instance −
    random are reported, not gating.
  - H4 (challenging without semantic damage): reported, not gating: E3 margin drop from clean, E0 accuracy, SSIM.
  - Verdict: H1 fails → NO-GO; H1, H2, H3 pass → GO; λ = 0.5 advantage significant but matched advantage not →
    NO-GO (it was only a weaker perturbation); otherwise → REVISE.
* **Caveats to keep in mind when reading the result:**
  - Frames of one track differ mostly by scale, blur and small shifts, so H1 is expected to pass. It shows tracks
    carry information, not that the information is useful for augmentation.
  - Consecutive frames are near-duplicates: same-instance residuals are small, so at λ = 0.5 they perturb less
    (the reason for matching) and some cannot reach δ at all. Excluding those targets selects tracks with more
    frame-to-frame change.
  - At a matched pixel budget, H3 (keeps class evidence) and H4 (challenges the AT base) pull in opposite
    directions: a GO on H3 alone does not show that PIFD would improve robustness.
  - Validation tracks are 10 % of the tracks, so π_val is noisier than π_train; the noise ceiling is the fair
    reference for H2's 0.80.
  - Do not describe PIFD as novel (§13).

## N31. Confusion analysis: predicted classes clean and under PGD-20 (2026-12-07)
`src/confusion.py`, tests in `tests/test_confusion.py`, one notebook cell appended. Descriptive only: no pass rule,
no gate, nothing trained.
* **Why.** `evaluate.py` stores right/wrong per test image (`eval_flags.pt`), not the predicted class, so it cannot
  say which class a sign flips into. The open question (N27, N29) is the white "End of …" signs (6, 32, 41, 42):
  E5 loses clean and robust accuracy on them in every seed, E6 gains, and E1 (one seed) beats both on 6 and 42.
* **Part A.** For E1, E3, E5, E6 and every seed with a `best.pt`: predicted class of each of the 12,630 test images,
  clean and under PGD-20 exactly as in §7 (ε 8/255, α 2/255, 20 steps, random start, CE, float32, BN-A, torch seed
  0). Saved as `runs/<EXP>/seed<k>/predictions.pt` (int8). The random start differs from the one `evaluate.py`
  drew, so PGD-20 accuracy can differ from `metrics.json` by a few tenths; the script prints both. Reported
  accuracies stay the `metrics.json` ones.
* **Part B (CPU).** Seeds pooled. 43 × 43 confusion counts per run and mode; for the focus classes, accuracy and the
  three most frequent wrong classes; the top 15 PGD-20 confusion pairs per run; flips on the white signs relative
  to E3 on the same seed (right under E3 and wrong under E5/E6/E1, where they go, and the reverse); accuracy by
  luminance tercile (terciles fixed on the 360 white test images) for white signs vs all other classes;
  `fig_confusion_pgd20.png`. Outputs in `OUT/results/confusion/`.
* **Caveats.** Focus classes 3, 8, 29, 30 were picked after seeing the per-class E5/E6 gaps, so they describe, not
  test. White classes have 60-150 test images each (360 in all), and the 3 seeds share those images, so pooled
  counts are not independent samples. E1 has one seed.

## N32. Phase-0 Gates 1 and 2: definitions and pass rules (2026-12-07)
Student's specification, rules fixed here before any run on real data. `src/gate1_contrast.py`,
`src/gate2_e5_audit.py`, tests in `tests/test_phase0_gates.py`, two notebook cells. Nothing is trained.
* **Gate 1 (contrast / luminance and AT failures).** Features on the BT.601 luminance of the 32 × 32 test image:
  σ_Y, μ_Y, NSR, E_AC, s_ROI (√ROI area from GT-final_test.csv), Lap (variance of the 4-neighbour Laplacian,
  interior pixels); within-class robust z (median, IQR over the class's test images) for σ_Y, μ_Y, s_ROI, Lap.
  - G1.1: E0-correct subset; AT-Blind = clean failure in ≥ 2 of 3 seeds of an arm; AUROC, Cliff's δ, Mann-Whitney p.
    Condition 1: for each of E3, E5, E6, AUROC(−z_σ) or AUROC(−z_μ) ≥ 0.65.
  - G1.2: σ_Y deciles; ρ_cliff = Δclean(D1) / mean Δclean(D6-D10), Δclean = E0 − E6 (seed means). Condition 2:
    ρ_cliff ≥ 2.5; undefined (not met) if the denominator is ≤ 0.
  - G1.3: logistic regression with class fixed effects on [z_σ, z_μ, z_s, z_Lap] (each per SD), outcome clean
    AT-Blind (and PGD-20 failure in ≥ 2 of 3 seeds, reported). Classes with a constant outcome are dropped (their
    intercept is infinite). Condition 3: for each arm, z_σ or z_μ with β < 0 and p < 0.01 (clean outcome), plus the
    student's visual check of `gate1_dead_tracks.png`.
  - G1.4: classes 19, 27, 39, 9 under E6 seed 0 (medians, contact sheet); validation tracks: Spearman(track median
    σ_Y / μ_Y, track clean accuracy) of E3, E5, E6 (clean predictions of the 3,990 validation images, computed).
  - Verdict: PASS (1, 2, 3); PIVOT-TO-SCALE if, for each arm, z_σ and z_μ both have p > 0.05 in G1.3 while
    AUROC(−z_s) ≥ 0.65 with p < 0.001; FAIL if no arm reaches AUROC ≥ 0.58 with −z_σ, −z_μ or −z_s; otherwise
    INCONCLUSIVE.
* **Choices and corrections where the specification was open or redundant:**
  - NSR is a monotone function of σ_Y and E_AC = 1024 σ_Y exactly (Parseval; tested), so neither is a separate
    predictor; both stay in the CSV.
  - AUROC ≥ 0.65 and |Cliff's δ| ≥ 0.30 are the same threshold (δ = 2·AUROC − 1); the direction is fixed (low
    contrast / dark → blind).
  - "Across E3, E5, E6" is read as "for each of the three arms" in conditions 1 and 3 and in the pivot rule.
  - Direction for scale: −z_s (smaller, more distant signs fail); +z_s is reported.
  - The GTSRB test set has no track ids: "whole-track" failures on the test set are inferred from counts; only the
    validation part uses real tracks.
* **Gate 2 (E5 confidence sampling and consistency terms).**
  - G2.1: K = 5 shuffled epochs per seed of the exact E5 pipeline (training augmentation, batch 128, same-class
    partner, OHEM mask, Fo-Mixup with p ~ N(1, 0.1²)); each mixed batch is scored by E5 seed s on BN-B
    (`FreqDebias._confidence_keep`, tested identical) and by E3 seed s (single BN; circularity control) on the same
    images. r_c = kept / total, pooled over passes and seeds.
  - G2.2: Spearman(r_c, Δ) over 43 classes, Δ from per_class.csv seed means (E5 − E3, E5 − E6; clean, PGD-20);
    exact permutation test (715 splits) of mean r(blue/yellow) − mean r(white).
  - G2.3: 10 training batches, E5 seed 0 in train mode, float32, no optimizer step: global L2 gradient norm over all
    parameters of g1 = 0.5 L_AT(x), g2 = 0.5 L_AT(x̃), g3 = 1.0 KL_τ, g4 = 0.1 JS(CAM); E6 seed 0: g1, g2,
    g_JS = 2 JS. The term-wise forward reproduces the training losses of E5 and E6 exactly (tested). Shares are the
    mean of per-batch ratios.
  - Conditions: (1) gap ≥ 0.15 with p < 0.01 for both r_E5 and r_E3; (2) Spearman(r_E5, E5 − E6) ≥ +0.35 with
    p < 0.02 on clean or PGD-20; (3) (g3 + g4) / (g1 + g2) < 0.05. PASS: 1-3. PARTIAL PASS: 3 only. FAIL: r_E5 in
    [0.40, 0.60] for every class, 1 fails, Spearman < 0.25 or p > 0.05 on both, and 3 fails. Otherwise MIXED.
* **Combined decision** (`decision.md`, written when both verdicts exist): the student's matrix (PASS/PASS,
  PASS/FAIL, PIVOT/any, FAIL/PASS, FAIL/FAIL). Other combinations (INCONCLUSIVE, PARTIAL, MIXED) are not in the
  matrix and are decided with the student before any training. Gate 1 PASS also needs the visual check.
* **Caveats.**
  - Confidence sampling keeps exactly half of each batch, so r_c averages 0.50 over images by construction; only
    its spread across classes is informative.
  - The logged `l_consistency` is the τ = 4 KL without the τ² factor; G2.3 measures its gradient directly instead of
    inferring it from the logged value.
  - A small gradient share in G2.3 shows the terms barely steer training now, at the best checkpoint; early-training
    shares can differ.
  - Low contrast and blur are correlated in 32 × 32 images; G1.3 separates them only as far as the regression can.
  - Do not describe any resulting method as novel (§13).

## N33. E7: E5 with the two Gate-2 repairs; pre-registered criteria (2026-12-07)
Student's decision after Gates 1/2 (Gate 1 INCONCLUSIVE, Gate 2 PASS; a combination outside the N32 matrix). Rules
below are fixed before E7 is trained. Code: `src/methods/fd.py` (two switches), `configs/E7_fd_fixed.yaml`,
`src/e7_check.py`, tests in `tests/test_e7_repair.py`.
* **What is repaired (both measured by Gate 2 at E5's best.pt, seed 0).**
  1. Confidence sampling keeps the 50 % lowest-entropy mixed images, so the hard half never trains: white-sign
     retention 0.22 vs 0.74 for blue/yellow, and the perturbed branch is easier than the clean one
     (`l_at_xtilde` 2.59 < `l_at_x` 2.82, last epochs of E5 s0). Repair: `confidence_sampling: false` (keep all).
  2. The Eq. 3 KL and the CAM JS are taken at τ = 4 without τ²; soft-target gradients scale as 1/τ² (Hinton et al.,
     2015), and G2.3 measured (g3 + g4) / (g1 + g2) = 0.0066 (E6's JS: 0.204). Repair: `kd_t2_scale: true`
     multiplies both by τ² = 16. For the JS of the CAM this is the analogous rescaling, not KD theory [adaptation].
     The logged `l_consistency` and `l_att` of E7 include the factor, so they are 16× E5's scale by construction.
* **Switches** (default off, so E4, E5, E5-CA and A1-A4 are bit-for-bit unchanged; tested):
  `kd_t2_scale`; `confidence_keep_hard` (with `confidence_sampling: true`, keep the highest-entropy fraction; not
  used by E7, available for a hard-half variant).
* **Everything else identical to E5** (tested: the configs differ only in `exp`, `confidence_sampling`,
  `kd_t2_scale`): EAEG K = 5, β = 15, ε, α; 60 epochs and LR drops; dual BN; backbone; seed policy; the same
  `fomixup_masks.pt` (not recomputed). Keeping every mixed image doubles the x̃ batch (64 → 128), so sec/epoch rises;
  this is reported in table_cost.
* **Single-variable runs.** "Keep-all only" is exactly A4 (§5.8, already planned). E7 = A4 + τ². With A4 and E7
  both run, A4 − E5 isolates starvation and E7 − A4 isolates τ².
* **Run order.** E7 seed 0 (and A4 seed 0 if affordable); seeds 1-2 of E7 only if seed 0 shows a signal.
* **Criteria (`python -m src.e7_check`, seed-matched differences):**
  - F1 curriculum: E7 mean over the last 5 logged epochs of `l_at_xtilde − l_at_x` ≥ 0 at every seed.
  - F2 gradient: G2.3 on E7 s0, (g3 + g4) / (g1 + g2) ≥ 0.05 (the Gate-2 "dead" threshold); E5 s0 is audited on
    the same batches.
  - P1 localisation: per-class PGD-20 Δ = E7 − E5; S = {6, 42, 32, 30, 8, 29}; statistic = mean Δ(S) − mean Δ(other
    37); one-sided permutation p over 20,000 random 6-class sets. Met if mean Δ(S) > 0, statistic > 0, p < 0.05.
  - P2 (reported only): Spearman(r_E5 retention, Δ PGD-20) over 43 classes, expected < 0.
  - H headline: AutoAttack Δ E7 − E5. Verdict: RECOVERS (localised) if H ≥ +1.0 and P1 met; RECOVERS (not
    localised) if H ≥ +1.0 without P1; NO CLEAR CHANGE if −1.0 < H < +1.0; WORSE THAN E5 if H ≤ −1.0; INCOMPLETE if
    AutoAttack is missing. A failed F1 or F2 is a caveat: the repair did not act as intended, so the verdict does
    not test it. E7 − E6 is reported for every headline metric.
* **Instability guard.** A non-finite loss stops training (train.py). If E7 diverges or `l_consistency` dominates
  the loss, the fallback is `consistency_weight: 0.3` in a separate config, recorded here before it runs.
* **Caveats.**
  - S was chosen after seeing Gate-2 retention and the E5/E6 per-class gaps, so P1 describes those classes rather
    than testing a blind prediction.
  - One seed: differences under about 1 point are noise (§14.4).
  - Both outcomes are reportable: recovery means the E5/E6 gap was largely an adaptation artefact of E5;
    no recovery points to DAT's learned generator. Do not describe E7 as novel (§13).

## N34. Results: PIFD, confusion analysis, Gates 1-2, and E7 at three seeds (2026-12-11)
Outputs pasted by the student from Colab (2026-12-07 to 2026-12-11), judged by the rules fixed in N30, N32 and N33.

* **PIFD Phase 0 (N30): NO-GO.**
  - H1 PASS: R = 0.470 for the real tracks vs 0.968 shuffled (tracks are much tighter than random same-class groups).
  - H2 PASS: Spearman(π_train, π_val) = 0.925 against a noise ceiling of 0.935.
  - H3 FAIL, in the reverse direction: E0 margin, same-instance minus same-class donor, at matched δ = 0.04 (M = 1):
    −0.266, 95 % cluster interval [−0.382, −0.165]. Unmatched (λ = 0.5) the same difference is +0.316: the apparent
    advantage of same-instance donors came only from their smaller perturbation. Rule N30 → NO-GO.
  - Within-track variation is mostly high-frequency (DC within-share 0.12). The nuisance-mask rows (M = top-35 % π)
    have no target reachable for all donors (n = 0) and are display only. PIFD is not built.
* **Confusion analysis (N31), descriptive.** Seeds pooled; white = classes 6, 32, 41, 42 (360 test images).
  - Against E3 on clean white signs, E5 loses 108 images and gains 18 (net −90), going mainly to 41 (35), 5 (18),
    10 (18) and 32 (11). E6 is net +93, E1 +28.
  - 42 → 41 on clean images: E5 22.6 %, E3 11.1 %, E6 0.4 %.
  - White-sign clean accuracy by luminance tercile (dark / mid / bright): E5 54.2 / 77.5 / 77.8, E3 64.2 / 80.0 / 90.3,
    E6 75.3 / 86.7 / 98.3. The other classes are level across runs, so E5's loss is specific to white signs and
    present at every brightness, not a darkness effect.
  - Under PGD-20 very dark images drift to class 10 (≈ 50 % of 19 → 10; also 39, 30; E5 6 → 10 27.8 %). Dark white
    signs score 0 % under PGD-20 for E3, E5 and E6 (E1 13.3 %).
* **Gate 1 (N32): INCONCLUSIVE, close to FAIL.**
  - Condition 1 not met: within-class AUROC of −z_σ / −z_μ is 0.53–0.57 (best 0.589, just above the 0.58 FAIL bound);
    raw −μ_Y reaches 0.70, i.e. the effect is mostly between classes.
  - Condition 2 met: ρ_cliff = 4.37. The cliff sits in the lowest-contrast decile, whose median σ_Y (0.029) is below
    ε = 8/255 ≈ 0.031: there an ε-perturbation can cover the whole sign, so robustness is close to ill-posed. D1
    PGD-20 ≈ 12 %, AutoAttack ≈ 6.5 %.
  - Condition 3 met only statistically: z_σ has the wrong sign (β ≈ +0.9); z_μ β ≈ −0.55 with a non-significant
    partial Spearman; the strongest predictor is z_Lap (β ≈ −1.6, AUROC 0.65), which is unnormalised and partly
    measures contrast. Visual check mixed: failures of 19, 39, 9 are very dark (two class-9 images backlit); class-27
    failures are oversaturated / red-shifted with large ROIs.
  - Validation tracks: Spearman(track σ_Y or μ_Y, track accuracy) ≈ 0.13–0.25.
  - Reading: no support for a contrast-targeted method; the dark tail (σ_Y < ε) is reported descriptively.
* **Gate 2 (N32): PASS** (conditions 1, 2 and 3).
  - Retention white vs blue/yellow: r_E5 0.221 vs 0.737, r_E3 0.330 vs 0.747; exact permutation p = 0.0014. The E3
    control shows the same pattern, so the images, not E5's BN-B, cause it. Starvation is not white-only: the
    bottom 10 include red classes 24, 20, 29, 5, 8, 7 (20 and 5 at r ≈ 0 without an accuracy loss).
  - Spearman(r_E5, E5 − E6): PGD-20 +0.604 (p 1.8e-5), clean +0.32 (p 0.036). Against E3: clean +0.17 (n.s.),
    PGD-20 +0.38. Class difficulty may contribute; a partial correlation controlling for E3's per-class accuracy was
    not run.
  - Gradient shares: (g3 + g4)/(g1 + g2) = 0.0066 for E5; g_JS/(g1 + g2) = 0.204 for E6.
* **Decision (student, 2026-12-07).** INCONCLUSIVE / PASS is outside the N32 matrix. The student chose to build E7
  (E5 + keep-all + τ²) with criteria fixed in N33 before training.
* **E7 (N33), seeds 0, 1, 2: RECOVERS (localised), no caveats.**
  - F1 met: `l_at_xtilde − l_at_x` = +0.170 / +0.170 / +0.171 (E5: −0.231 / −0.232 / −0.232).
  - F2 met: (g3 + g4)/(g1 + g2) = 0.0838 for E7 vs 0.0066 for E5, seed 0, same batches (E6's JS share: 0.204).
  - P1 met: per-class PGD-20 E7 − E5 (3-seed mean) over S = {6, 42, 32, 30, 8, 29} +8.35 vs +0.21 on the other 37
    classes; statistic +8.14, permutation p < 1/20,001. Per class: 6 +6.23, 42 +5.93, 32 −1.67, 30 +6.66, 8 +14.81,
    29 +18.15 (E6 − E5: +6.67, +7.04, +12.22, +8.00, +12.52, +12.59). Class 32 does not recover.
  - P2: Spearman(r_E5, PGD-20 E7 − E5) = −0.591, p < 0.0001: classes E5 starved most recover most. This test does not
    depend on the post-hoc choice of S and is the strongest evidence that starvation caused E5's per-class losses.
  - Headline (seed-matched means over 0-2):

    | Metric | E7 − E5 | E7 − E6 |
    | --- | --- | --- |
    | Clean | +0.75 | −0.61 |
    | PGD-20 | +1.25 | +0.61 |
    | AutoAttack | +1.40 | +0.43 |
    | Corruption mean | +1.68 | +1.68 |

  - Seeds 1 / 2 (measured): clean 92.72 / 91.75, PGD-20 69.11 / 68.56, PGD-100 68.11 / 67.89, CW∞ 66.52 / 65.87,
    AutoAttack 63.70 / 63.35 (APGD-T the strongest single attack, Square 69.15 / 68.10), corruption mean 64.52 /
    63.30, patch-6px 57.45 / 56.60; best epoch 60 / 52. All §7.1 sanity checks pass.
  - Reading: E7 is level with E6 on adversarial robustness (the +0.43 AutoAttack difference is within seed noise,
    E6 std 0.28), ~1.7 points better on corruptions and ~0.6 lower on clean images. The 0.97-point AutoAttack gap
    between E5 and E6 (H3) was largely caused by two defects of E5's adaptation to adversarial training, not by
    DAT's learned generator. H3 is restated accordingly in the thesis: DAT beats FreqDebias-AT as specified in §5.6,
    not a corrected FreqDebias-AT.
* **Caveats.**
  - E7 changes two things; how much each contributes is not separated. A4 (keep-all only) gives A4 − E5
    (starvation) and E7 − A4 (τ²). P2 points to starvation as the main driver of the per-class recovery.
  - E7 was designed after analyses that used per-class test results (confusion, Gate 2 Δ). Model selection stayed
    on validation PGD-20 and the AutoAttack rule was fixed before training, but this test-informed design is stated
    in the thesis.
  - sec/epoch: E7 logged ~106 s/epoch, E5 seed 0 ~255 s, although E7 does more work per batch; most likely the
    runs used different GPUs (not yet checked: the `gpu` field of each metrics.json). Until checked, `table_cost` is
    not comparable across them.
  - Do not describe E7 as novel (§13): it is a corrected adaptation of FreqDebias to adversarial training.
* **Next.** A4 seed 0; class 32 in the confusion analysis; `src.aggregate` re-run so the tables include E7 s0-2.

## N35. TDS and PIFD cells removed from the notebook; final code overview (2026-12-14)
* At the student's request the cells of the two closed ideas, the TDS-AT gate (N28, N29) and PIFD Phase 0 (N30, N34),
  were removed from `notebooks/colab_runner_v2.ipynb` (4 cells, now 47). The colour-aware and vMF cells were already
  removed (N28). No other cell was changed.
* The source files stay: `gate1_contrast.py` imports `track_index` from `pifd_checks.py`, `gate2_e5_audit.py` imports
  `permutation_test` from `template_checks.py`, and `aggregate.py`, `fomixup.py` and `dat.py` import the colour modules.
* `docs/CODE_OVERVIEW.md` is the final description of the code and covers only the pipeline and the E7 analyses.

## N36. Colour-aware and PIFD cells restored in the notebook (2026-12-14)
* At the student's request the colour-aware cells (CLAUDE.md §14; 10 cells, removed in N28) and the PIFD Phase 0 cells
  (N30; 2 cells, removed in N35) were appended to the end of `notebooks/colab_runner_v2.ipynb`, with the text they had
  when they were removed (47 → 59 cells). No other cell was changed. The TDS-AT and vMF cells stay out.
* The conclusions do not change: the colour-aware motivation is not supported (N24, N27) and PIFD is NO-GO (N34).
