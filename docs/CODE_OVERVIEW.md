# Code overview: GTSRB frequency-domain adversarial robustness

The complete guide to the code of the study: what each file does, how each function works, which equation it
implements, and why it is written that way. It is meant to be enough to explain any line of the pipeline in a thesis
defence.

**Scope.** This file describes the final pipeline: experiments E0–E7, ablations A1–A6, and the analyses that led to
and checked E7. `src/`, `configs/` and `tests/` also contain files of closed side studies. They are not part of the
pipeline and are not described here; their record is in `NOTES.md`. Some of their small helper functions are still
imported by the code below, so those files should not be deleted.

**References.** "§" is a section of `CLAUDE.md` (the study design). "N1", "N2", … are entries of `NOTES.md` (every
adaptation and every paper/code difference). Code state: commit `b618f0c`.

## Contents

| Part | Sections |
| --- | --- |
| Orientation | [1 What the code does](#1-what-the-code-does) · [2 Repository map](#2-repository-map) · [3 How to run it](#3-how-to-run-it) · [4 Configuration](#4-configuration) |
| Building blocks | [5 Data](#5-data) · [6 Model](#6-model) · [7 Fourier toolkit](#7-fourier-toolkit) · [8 Attacks](#8-attacks) |
| Methods | [9 Shared base and baselines](#9-shared-base-and-baselines) · [10 Fo-Mixup](#10-fo-mixup) · [11 Arm A: E5, E4, A1–A4](#11-arm-a-freqdebias-at-e5-e4-a1a4) · [12 E7](#12-e7-the-repaired-arm-a) · [13 Arm B: E6, A5, A6](#13-arm-b-dat-e6-a5-a6) · [14 Cost per batch](#14-cost-per-batch) |
| Pipeline | [15 Training loop](#15-training-loop) · [16 Evaluation](#16-evaluation) · [17 Corruptions](#17-corrupted-test-set) · [18 Storage](#18-storage-and-sync) · [19 Tables and figures](#19-tables-figures-and-visual-checks) |
| Analysis | [20 Analysis scripts](#20-analysis-scripts) |
| Operation | [21 Colab notebook](#21-colab-notebook) · [22 Output folder](#22-output-folder) · [23 Tests](#23-tests) |
| Defence | [24 Design decisions](#24-design-decisions) · [25 Code vs design document](#25-where-the-code-differs-from-claudemd-or-the-papers) · [26 Likely questions](#26-likely-defence-questions) · [27 Recipes](#27-recipes) · [28 Symbols](#28-symbols) |

---

## 1. What the code does

Two methods change an image's Fourier **amplitude** (its style: colour, contrast, texture) and keep its **phase** (its
shape), and both add a consistency loss. The study asks which of the two perturbations makes a traffic-sign
classifier more robust. Both sit on the same adversarial-training base, so a difference between them comes from how
the amplitude is perturbed.

```mermaid
flowchart LR
    A[Official GTSRB archives] --> B[make_split<br/>track split, 32x32 caches, mean/std]
    B --> T[train.py<br/>E0-E7, A1-A6]
    T -->|E0 best.pt| M[precompute_fomixup<br/>band masks per image]
    M -->|fomixup_masks.pt| T
    T -->|best.pt| E[evaluate.py<br/>full test protocol]
    E -->|metrics.json| G[aggregate.py<br/>thesis tables, figures]
    E -->|eval_flags.pt, per_class.csv| P[confusion, gate1, gate2, e7_check]
```

| ID | Name | Class (`src/methods/`) | Loss in one line |
| --- | --- | --- | --- |
| E0 | Standard | `Standard` | CE on clean images |
| E1 | PGD-AT | `PGDAT` | CE on PGD-10 images |
| E2 | TRADES | `TRADES` | CE on clean + 6·KL(clean ‖ attacked) |
| E3 | Base-AT | `BaseAT` | L_AT(x): the shared base and the control |
| E4 | FreqDebias-Clean | `FreqDebias` | E5 without any attack |
| E5 | FreqDebias-AT (Arm A) | `FreqDebias` | ½(L_AT(x) + L_AT(x̃)) + KL + 0.1·JS on CAMs |
| E6 | DAT (Arm B) | `DAT` | ½(L_AT(x) + L_AT(x̂)) + 2·JS, with a generator that maximises it |
| E7 | FreqDebias-AT, repaired | `FreqDebias` | E5, trained on every mixed image, with τ² on both consistency terms |
| A1 | E5, whole spectrum | `FreqDebias` | B = 0 |
| A2 | E5, random band | `FreqDebias` | B drawn from all 8 clusters |
| A3 | E5, no CAM term | `FreqDebias` | δ = 0 |
| A4 | E5, no confidence sampling | `FreqDebias` | all mixed images kept |
| A5 | E6, single BatchNorm | `DAT` | one BN set for both branches |
| A6 | E6, no generator | `DAT` | A_G = amplitude of a same-class image |

**Fairness rule (§4.5, §13).** E3, E5, E6, E7 and the ablations use the same EAEG attack, L_AT loss, ε, α, K, β,
schedule, optimiser and backbone, and differ only in the second branch. All these values are in one file,
`configs/_defaults.yaml`, and no experiment file overrides them.

---

## 2. Repository map

| File | Lines | Role | Section |
| --- | --- | --- | --- |
| `CLAUDE.md` | 519 | Study design, hyper-parameters, rules | – |
| `NOTES.md` | – | Every adaptation, difference, decision and pre-registered rule | – |
| `README.md` | – | Short run instructions and credits | – |
| `configs/_defaults.yaml` | 20 | Settings shared by every run | 4 |
| `configs/E0…E7, A1…A6.yaml` | 4–13 | One file per experiment | 4 |
| `notebooks/colab_runner_v2.ipynb` | 59 cells | Colab driver | 21 |
| **Building blocks** | | | |
| `src/common.py` | 142 | Seeds, config loading, atomic writes, RNG state, environment record, float32 context | 4, 15, 24 |
| `src/data.py` | 325 | Download, 32×32 caches, split files, augmentation, dataset class, synthetic data | 5 |
| `src/make_split.py` | 98 | Track-aware split, statistics, AutoAttack subset | 5 |
| `src/models.py` | 126 | ResNet-18, input normalisation, dual BatchNorm, CAM | 6 |
| `src/fourier.py` | 119 | FFT conventions, conjugate symmetry, segment partition | 7 |
| `src/attacks.py` | 137 | FGSM, PGD, CW margin, TRADES inner step, EAEG, patch | 8 |
| **Methods** | | | |
| `src/methods/__init__.py` | 25 | Registry `METHODS`, `build_method`, `method_needs_partner` | 9 |
| `src/methods/base.py` | 84 | `Method` interface, KL, JS, L_AT | 9 |
| `src/methods/{standard,pgd_at,trades,base_at}.py` | 15–23 | E0, E1, E2, E3 | 9 |
| `src/fomixup.py` | 190 | Segment means, 1-D K-means, band masks, the mix | 10 |
| `src/precompute_fomixup.py` | 96 | Band masks of every training image from frozen E0 | 10 |
| `src/methods/fd.py` | 121 | Arm A: E4, E5, E7, A1–A4 | 11, 12 |
| `src/aag.py` | 58 | DAT amplitude generator | 13 |
| `src/methods/dat.py` | 192 | Arm B: E6, A5, A6 | 13 |
| **Pipeline** | | | |
| `src/train.py` | 253 | Resumable training, validation, model selection | 15 |
| `src/metrics.py` | 49 | Per-image correctness, accuracy | 16 |
| `src/evaluate.py` | 364 | Full test protocol, resumable | 16 |
| `src/corruptions.py` | 238 | Six corruptions × five severities | 17 |
| `src/storage.py` | 333 | Sync with Hugging Face or Google Drive | 18 |
| `src/aggregate.py` | 283 | Thesis tables and figures | 19 |
| `src/make_grids.py` | 171 | Visual check grids | 19 |
| **Analysis (nothing is trained)** | | | |
| `src/confusion.py` | 307 | Which wrong class each sign flips into | 20 |
| `src/gate1_contrast.py` | 537 | Are failures explained by contrast or brightness? | 20 |
| `src/gate2_e5_audit.py` | 445 | Does E5's sampling starve classes; are its consistency terms active? | 20 |
| `src/e7_check.py` | 367 | E7 against the criteria fixed before training | 20 |

---

## 3. How to run it

Every script is a module started from the repository folder. `DATA` holds the raw archives and `OUT` holds all
results.

```bash
python -m src.make_split          --data $DATA --out $OUT                      # once
python -m src.train --config configs/E0_standard.yaml --seed 0 --data $DATA --out $OUT --resume
python -m src.evaluate --exp E0_standard --seed 0 --data $DATA --out $OUT
python -m src.precompute_fomixup  --data $DATA --out $OUT                      # after E0, before E4/E5/E7/A1-A4
python -m src.train --config configs/E5_fd_at.yaml    --seed 0 --data $DATA --out $OUT --resume
python -m src.evaluate --exp E5_fd_at --seed 0 --data $DATA --out $OUT
python -m src.aggregate           --out $OUT
```

**Order that must be respected**

```mermaid
flowchart LR
    S[make_split] --> E0 --> F[precompute_fomixup] --> FD[E4, E5, E7, A1-A4]
    S --> O[E1, E2, E3, E6, A5, A6]
    FD --> AG[aggregate]
    O --> AG
    G2[gate2_e5_audit] --> C[e7_check]
    FD --> G2
    O --> G2
```

**Command-line flags**

| Script | Flags besides `--data` and `--out` |
| --- | --- |
| `train` | `--config`, `--seed`, `--resume`, `--smoke`, `--workers`, `--cpu`; tests only: `--epochs`, `--max-batches`, `--deterministic` |
| `evaluate` | `--exp`, `--seed`, `--smoke`, `--force` (recompute), `--skip-aa`, `--batch-size` (512), `--aa-bs` (250), `--cpu` |
| `precompute_fomixup` | `--smoke`, `--cpu` |
| `make_grids` | `--which` (`fomixup`, `dat`, `both`), `--smoke` |
| `confusion` | `--runs`, `--seeds`, `--force`, `--smoke` |
| `gate2_e5_audit` | `--passes` (5), `--grad-batches` (10), `--workers`, `--smoke` |
| `e7_check` | `--seeds`, `--grad-batches`, `--no-grad`, `--smoke` |
| `storage` | action `pull`, `push` or `status`; `--all` also fetches checkpoints |

`--smoke` runs a script end to end on a CPU with tiny settings, using synthetic images if GTSRB is absent. Its numbers
are never reportable.

---

## 4. Configuration

`common.load_config(path)` reads `configs/_defaults.yaml`, then overlays the experiment file with `cfg.update(exp)`.
`train.py` adds the seed. The merged dictionary is saved in `config.yaml` **and inside every checkpoint**, so
evaluation rebuilds the model from the settings it was trained with, even if a config file is edited later.

### 4.1 Shared settings (`_defaults.yaml`)

| Key | Value | Meaning | Source |
| --- | --- | --- | --- |
| `num_classes` | 43 | GTSRB classes | dataset |
| `epochs`, `milestones` | 60, [40, 50] | Learning rate ×0.1 after epochs 40 and 50 | adaptation, N22 |
| `lr`, `momentum`, `weight_decay` | 0.1, 0.9, 5e-4 | SGD | DAT paper |
| `batch_size` | 128 | 276 updates per epoch on 35,219 images | adaptation |
| `amp` | true | fp16 for the training step only | §4.3 |
| `eval_every` | 2 | Validation PGD-20 every second epoch | §4.4 |
| `eps`, `alpha` | 8, 2 | Attack radius and step, in units of 1/255 | DAT, Madry |
| `eaeg_steps`, `beta` | 5, 15.0 | K and β of EAEG and L_AT | DAT Alg. 1 |
| `label_smoothing` | 0.5 | In every CE of the shared base | DAT code, N4 |
| `pgd_steps`, `trades_beta` | 10, 6.0 | E1 and E2 | Madry, TRADES |

### 4.2 Keys set per experiment

| Key | Read by | Meaning |
| --- | --- | --- |
| `exp` | all | Name of the run folder |
| `method` | all | `standard`, `pgd_at`, `trades`, `base_at`, `fd`, `dat` |
| `dual_bn` | all | Two BatchNorm sets: on for E4–E7, A1–A4, A6; off for E0–E3, A5 |
| `select_metric` | all | `pgd20`, or `clean` for E0 and E4 |
| `adversarial` | `fd` | `false` only for E4 |
| `band_mode` | `fd` | `ohem` (E4, E5, E7), `all` (A1), `uniform` (A2) |
| `delta` | `fd` | Weight of the CAM term: 0.1; 0 for A3 |
| `tau`, `consistency_weight` | `fd` | Temperature 4; KL weight 1 |
| `confidence_sampling`, `confidence_keep` | `fd` | Keep the 50 % lowest-entropy mixed images; off for A4 and E7 |
| `confidence_keep_hard` | `fd` | Keep the highest-entropy part instead; not used by any run |
| `kd_t2_scale` | `fd` | Multiply both consistency terms by τ² = 16; E7 only |
| `p_std` | `fd` | Standard deviation 0.1 of the Eq. 2 noise |
| `generator` | `dat` | `learned` (E6, A5) or `partner` (A6) |
| `gen_lr`, `js_weight`, `dat_post_crop` | `dat` | 0.1, ω = 2, random crop after the mix |

### 4.3 What differs between the Arm A runs

| | `adversarial` | `band_mode` | `delta` | `confidence_sampling` | `kd_t2_scale` |
| --- | --- | --- | --- | --- | --- |
| E5 | true | ohem | 0.1 | true | off |
| E4 | **false** | ohem | 0.1 | true | off |
| A1 | true | **all** | 0.1 | true | off |
| A2 | true | **uniform** | 0.1 | true | off |
| A3 | true | ohem | **0** | true | off |
| A4 | true | ohem | 0.1 | **false** | off |
| E7 | true | ohem | 0.1 | **false** | **on** |

A test checks that E7's file differs from E5's only in `exp`, `confidence_sampling` and `kd_t2_scale`.

---

## 5. Data

Files: `src/data.py`, `src/make_split.py`.

### 5.1 From archives to tensors

| Step | Function | What it does |
| --- | --- | --- |
| 1 | `download_gtsrb` | Fetches the three official archives and checks their MD5 sums. torchvision's own GTSRB archive has only 26,640 training images, so it is not used (N18) |
| 2 | `list_split` | Lists (relative path, label, full path) in a fixed order: training by class folder and file name, test in `GT-final_test.csv` order. Stops if the count is not 39,209 / 12,630 |
| 3 | `resize32` | Bilinear resize to 32 × 32 with antialiasing |
| 4 | `build_cache` | Decodes every image once and stores uint8 images, labels and paths in `data_cache/train32.pt` and `test32.pt`. A cache with the wrong version or count is rebuilt |
| 5 | `GTSRB32` | Serves images from memory; they become floats in [0, 1] only when a batch is built |

### 5.2 The split: whole tracks, not images

GTSRB photographs each physical sign about 30 times in a row (a *track*). Neighbouring frames are nearly identical, so
a random image split would put copies of the same sign in training and validation and inflate validation accuracy.

`split_by_track(items, seed=1234, frac=0.10)` holds out, per class, `max(1, round(0.1 · number of tracks))` tracks with
all their images. `track_id` reads the track from the file name `TTTTT_IIIII.ppm`. Track numbers restart in each
class, so uniqueness is checked on the pair (class, track). Result: 35,219 training and 3,990 validation images.

`make_split.main` writes the split once, never recomputes an existing one, and stops if a track appears in both
parts. It also writes `stats.json` (mean and standard deviation of the training part), `aa_subset.txt` (test indices
0–1999) and `class_names.json`.

### 5.3 Augmentation

`train_transform()`: random crop with reflect padding 3, rotation up to ±10°, brightness and contrast jitter of 0.2
with probability 0.5. There are **no flips**: a mirrored "turn left" is a "turn right". A test checks that no flip
transform is present. Validation and test images are only converted to float.

### 5.4 What a training item contains

| Key | Content | Used by |
| --- | --- | --- |
| `x` | Augmented image | all |
| `x_orig` | The same image without augmentation | DAT takes its spectrum from it (N3) |
| `y` | Label | all |
| `idx` | Index in the training split | Looks up the image's Fo-Mixup masks |
| `x_partner` | Random training image of the **same class**, augmented | Fo-Mixup |
| `x_partner_orig` | The same partner without augmentation | A6 |

Partner images are added only when `method_needs_partner(cfg)` is true (all `fd` runs and A6).

### 5.5 Other contents of `data.py`
- `CLASS_NAMES`: the 43 official names. `SAFETY_CLASSES`: Stop 14, Yield 13, No entry 17 and the speed limits
  0–5, 7, 8. `COLOUR_GROUPS`: the dominant colour of each sign, used by the analysis scripts to define the white
  "End of …" signs (6, 32, 41, 42) and the blue/yellow signs (12, 33–40).
- `load_train_val`, `load_test`, `load_stats`: load from caches and split files with clear error messages.
- `synthetic_cache`, `synthetic_train_val`, `synthetic_test`: random images with a class-dependent square and GTSRB-style
  file names, so every script can be tested without the dataset.

---

## 6. Model

File: `src/models.py`. A CIFAR-style ResNet-18 with the architecture and initialisation of the DAT code (N15).

| Stage | Output for a 32 × 32 input |
| --- | --- |
| `Normalize` (x − mean)/std | 3 × 32 × 32 |
| `conv1` 3×3, stride 1, BN, ReLU (no max-pool) | 64 × 32 × 32 |
| `layer1`, two `BasicBlock`s | 64 × 32 × 32 |
| `layer2` | 128 × 16 × 16 |
| `layer3` | 256 × 8 × 8 |
| `layer4` = feature map **F(v)** | 512 × 4 × 4 |
| Global average pooling, `linear` | 43 logits |

11,190,891 parameters with one BatchNorm set, 11,200,491 with two (only 9,600 more, over 20 BN layers).

**Normalisation is the first layer.** Attacks therefore act on [0, 1] images and ε is a distance in pixel space.

**`DualBN2d`.** Every BN layer, including those on shortcuts, holds two complete sets: `bn_a` and `bn_b`. The
attribute `route` selects one. Clean images and perturbed images have different feature statistics; with separate sets
the perturbed branch does not disturb the statistics used at test time.

| Input | BN set |
| --- | --- |
| x, x′ | A |
| x̃, x̃′ (Arm A) and x̂, x̂′ (Arm B) | B |
| Validation and test | always A |

`forward(x, bn="A", return_feat=False)` sets the route, runs the network and **resets the route to A** before
returning. Any call that does not name a BN set, such as the one made by the AutoAttack package, therefore uses A.

**CAM.** `cam(feat, y)` computes CAM(v) = W_yᵀ F(v) with `einsum("bchw,bc->bhw")` and returns 16 values per image. For a
network that ends in average pooling and one linear layer, this is exactly the class activation map.

---

## 7. Fourier toolkit

File: `src/fourier.py`. All functions run inside `fp32_ctx`, which disables fp16 autocast, because half-precision FFTs
are too inaccurate.

### 7.1 Two conventions

| | Fo-Mixup (`fft2_shift`, `ifft2_shift`) | DAT (`fft2_dat`, `ifft2_dat`) |
| --- | --- | --- |
| Amplitude | \|fftshift(fft2(x))\| | fftshift(\|fftn(x)\|) |
| Phase | angle of the **shifted** spectrum | angle of the **unshifted** spectrum |
| Inverse | ifft2(ifftshift(A·e^{iP})) | ifftn(ifftshift(A)·e^{iP}), real part, clipped to [0, 1] |

In both, the zero frequency of the amplitude is at (16, 16). The two must not be mixed: pairing a DAT phase with
the Fo-Mixup inverse would scramble the image. The DAT version copies `get_fft` and `inverse_fft` of the official code (N2).

### 7.2 Conjugate symmetry

The spectrum of a real image satisfies A(k) = A(−k). If an edit breaks this, the inverse transform is complex, and
taking its real part silently changes the edit.

- `conj_mirror_shifted(m)`: the value of m at the mirrored frequency of each position.
- `canonical_half_mask(n)`: marks one position of each mirrored pair.
- `symmetrize_field(p)`: copies the marked half onto its mirror. Fo-Mixup uses it on the Eq. 2 noise (N8).

### 7.3 The segment partition (`segment_index`)

For position (u, v), with du = u − 16 and dv = v − 16:

```
ring    = floor( sqrt(du² + dv²) / 2 )                  rings 0–11
sector  = floor( (atan2(dv, du) mod π) / 15° )          sectors 0–11
segment = ring · 12 + sector,   DC → segment 0
```

- The angle is taken modulo π so that a frequency and its mirror fall in the same segment.
- The row and column at −16 are their own mirrors, so the angle there uses |du| and |dv| (N7).
- There are 144 labels, of which **108 contain at least one frequency**; a segment holds 1 to 20 positions. Empty
  segments are excluded from the clustering.

---

## 8. Attacks

File: `src/attacks.py`. Rules common to all attacks: float32; model in eval mode (`eval_mode` restores the previous mode
afterwards); images stay in [0, 1]; `_project` first clips to [x − ε, x + ε], then to [0, 1].

| Function | Start | Objective (maximised) | Steps | Used for |
| --- | --- | --- | --- | --- |
| `pgd(loss="ce")` | uniform in the ε-ball | CE(f(x′), y) | 10 / 20 / 100 | E1 training; validation and test PGD |
| `pgd(loss="cw")` | uniform in the ε-ball | CW margin | 30 | CW∞ |
| `fgsm` | x | CE | 1 of size ε | Test |
| `trades_inner` | x + 0.001·N(0, I) | KL(f(x) ‖ f(x′)) | 10 | E2 training |
| `eaeg` | clip(x + 0.001·N(0, I)) | CE_ls(f(x′), y) + 15·KL(f(x) ‖ f(x′)) | 5 | Training of E3, E5–E7, A1–A6 |
| `patch_attack` | the image itself | CE, free pixels inside the patch | 100 of 0.05 | Test |

**Update rule** of the L∞ attacks: x′ ← Proj(x′ + α·sign(∇ loss)), with α = 2/255.

**`cw_margin_loss`** = −ReLU(z_y − max_{j≠y} z_j). Maximising it lowers the true-class logit below the best other one.

**EAEG** (DAT Alg. 1) is the shared training attack. The KL term pushes the attacked prediction away from the clean
one, which makes five steps effective. f(x) is computed once without gradient, since it does not depend on x′. The CE uses
label smoothing 0.5, as in the official code (N4, N5).

**`patch_attack`** places a square of side 4, 6 or 8 px in the central 24 × 24 area. `patch_locations` seeds the
position with the image index, so every model is attacked at the same places (N14).

---

## 9. Shared base and baselines

### 9.1 The `Method` interface (`methods/base.py`)

`train.py` knows nothing about the losses. It calls `method.train_step(batch, optimizer, scaler, amp)`, which makes the
attacks, computes the loss, performs the update and returns `{"loss", "correct", "n", …}`.

| Member | Purpose |
| --- | --- |
| `__init__` | Reads ε, α, β, K and label smoothing from the config |
| `log_keys` | Extra columns for `train_log.csv` |
| `autocast(enabled)` | fp16 on a GPU, otherwise nothing |
| `eaeg(x, y, bn)` | The shared attack with the shared settings |
| `step(loss, optimizer, scaler)` | Zero gradients, scaled backward, optimiser step, scaler update |
| `state_dict_extra`, `load_state_dict_extra` | Extra state for checkpoints (the DAT generator) |

`methods/__init__.py` maps the config's `method` to a class in the dictionary `METHODS`.

### 9.2 Loss functions

```
KL(p ‖ q)  = Σ_c p_c (log p_c − log q_c)
JS(a, b)   = ½ [ KL(p ‖ m) + KL(q ‖ m) ],  p = softmax(a), q = softmax(b), m = clamp((p+q)/2, 1e-7, 1)
L_AT(v)    = CE_ls(f(v), y) + β · KL( f(v) ‖ f(v′) ),   v′ = EAEG(v),  β = 15        (DAT Eq. 6)
```

| Function | Computes |
| --- | --- |
| `_kl_from_logits(logits_p, log_q)` | KL per image, with log p taken from `log_softmax` |
| `kl_adv_vs_clean(logits_adv, logits_clean)` | KL(f(v) ‖ f(v′)); gradients flow through both sides |
| `js_div(a, b)` | JS as in the DAT code |
| `l_at_per_sample(...)` | L_AT per image, so a caller can average over a subset |

**Why not `F.kl_div`?** When a probability underflows to exactly 0, its gradient becomes 0/0 = NaN. This happened in an
E6 test run. The version above gives the same value with a finite gradient (N17).

### 9.3 The four methods without a frequency branch

| Class | Attack | Loss | Label smoothing |
| --- | --- | --- | --- |
| `Standard` (E0) | none | CE(f(x), y) | no |
| `PGDAT` (E1) | PGD-10, random start | CE(f(x′), y) | no |
| `TRADES` (E2) | TRADES inner step, 10 | CE(f(x), y) + 6·KL(f(x) ‖ f(x′)) | no |
| `BaseAT` (E3) | EAEG, 5 | mean of L_AT(x) | 0.5 |

E1 never sees the clean image in its forward pass, so its logged training accuracy is on x′ (N11). E1 and E2 follow
their papers and use no label smoothing, so part of a difference between E3 and E2 may come from label smoothing (N4).

---

## 10. Fo-Mixup

Files: `src/fomixup.py` (the operations), `src/precompute_fomixup.py` (the masks). Source: FreqDebias, implemented
from the paper because no official code exists.

### 10.1 The idea

Find the frequency bands that a standard model relies on, and mix the amplitude there with another image. The model
can then no longer depend on the exact content of those bands. "Band" means a cluster of segments with similar energy.

### 10.2 Choosing the bands (once, offline)

For each training image, in batches of 256 (FreqDebias Alg. 1, steps 3–10):

| Step | Function | Operation |
| --- | --- | --- |
| 1 | `segment_means` | μ_seg = mean of log(1 + A) over the positions of each segment, averaged over R, G, B |
| 2 | `kmeans1d` | Groups the 108 values into k = 8 clusters |
| 3 | `band_mask`, `band_filtered_image` | For each cluster z, the image that contains only band z: x_z = clip(real(ifft2(A·B_z·e^{iP}))) |
| 4 | `compute_masks` | Frozen E0 scores the 8 images with CE against the true label |
| 5 | `topk(3)` | Keeps the t = 3 clusters with the **highest** loss |

Output: `data_cache/fomixup_masks.pt` with `seg_cluster` (N × 144, uint8; 255 marks an empty segment) and `top_clusters`
(N × 3). The frozen scoring model is called the OHEM model. `train.load_fomixup_masks` refuses a mask file made by a
smoke run or of the wrong length.

**K-means.** `kmeans1d` handles a whole batch at once on the GPU: 20 Lloyd iterations, centres initialised at the
quantiles (i + 0.5)/8, an empty cluster keeps its centre. A test compares it with scikit-learn from the same starting
centres (N10).

### 10.3 The mix (`fomixup`)

```
A_i, P_i = spectrum of x_i ;  A_j = amplitude of the same-class partner x_j
ξ ~ U(0, 1), one per image
Â = A_i ⊙ B + ((1 − ξ)·A_i + ξ·A_j) ⊙ (1 − B)                Eq. 1
Â = max(0, p ⊙ Â),   p ~ N(1, 0.1²), conjugate-symmetric      Eq. 2
x̃ = clip[0,1]( real( ifft2( ifftshift( Â · e^{iP_i} ) ) ) )
```

- **B is kept and 1 − B is mixed.** B is the band whose band-only image E0 finds hardest, so it is the band E0 relies
  on least. The mixed region 1 − B therefore contains the bands it does rely on.
- **Only the amplitude changes.** The phase stays x_i's, so the sign's shape stays.
- **Noise.** The paper prints N(1, 0), which would be no noise; 0.1 is this project's choice. The noise is made
  symmetric so that x̃ is real (N8).
- With ξ = 0 and p = 1 the output equals the input; a test checks this.

`choose_masks(seg_cluster, top_clusters, mode)` draws B for a batch: one of the image's 3 stored clusters (`ohem`), one of
all 8 (`uniform`, A2), or an empty mask, so that everything is mixed (`all`, A1).

---

## 11. Arm A: FreqDebias-AT (E5, E4, A1–A4)

File: `src/methods/fd.py`, class `FreqDebias`.

### 11.1 One training step

```mermaid
flowchart TB
    X[x, y, idx, partner] --> M[choose_masks] --> F[fomixup → x̃]
    F --> K[confidence sampling<br/>BN-B, no gradient]
    X --> A1[EAEG on x, BN-A → x′]
    K --> A2[EAEG on kept x̃, BN-B → x̃′]
    A1 --> LA[L_AT x]
    A2 --> LB[L_AT x̃]
    X --> C[KL and CAM-JS between x and x̃]
    K --> C
    LA --> S[sum, one SGD step]
    LB --> S
    C --> S
```

1. **Mask and mix.** x̃ is computed in float32 and detached: no gradient flows through the mix.
2. **Confidence sampling** (`_confidence_keep`). In eval mode on BN-B without gradient, compute the entropy of
   softmax(f(x̃)) and keep the `round(0.5·n)` images with the **lowest** entropy, i.e. the ones the model is most
   certain about. Only these are attacked and used, which equals masking the loss and dividing by the number kept (N9).
3. **Attacks.** x′ = EAEG(x) on BN-A; x̃′ = EAEG(x̃ kept) on BN-B.
4. **Losses** (model in train mode, fp16):

| Log column | Formula |
| --- | --- |
| `l_at_x` | mean of L_AT(x), BN-A, all 128 images |
| `l_at_xtilde` | mean of L_AT(x̃), BN-B, kept images |
| `l_consistency` | KL( σ(f(x̃)/τ) ‖ σ(f(x)/τ) ), τ = 4 (FreqDebias Eq. 3) |
| `l_att` | JS( σ(CAM(x)/τ), σ(CAM(x̃)/τ) ) for the true class (adapted from Eq. 4–6) |

```
L_FD = 0.5·(l_at_x + l_at_xtilde) + 1.0·l_consistency + δ·l_att,   δ = 0.1   (FreqDebias Eq. 13)
```

5. One SGD step. Gradients flow through both sides of the KL and the JS.

### 11.2 How the variants are obtained

| Run | What changes in the code |
| --- | --- |
| E4 | `_branch_loss` returns CE_ls instead of L_AT and no attack is made. Label smoothing is still 0.5 |
| A1, A2 | Only `choose_masks` behaves differently |
| A3 | δ = 0: the CAMs are not computed |
| A4 | `_confidence_keep` returns every index |

### 11.3 What was adapted from FreqDebias

| FreqDebias | Here | Reason |
| --- | --- | --- |
| Deepfake detection, 2 classes | 43 traffic signs | Task |
| No attacks | CE replaced by L_AT on both branches | The study is about adversarial robustness |
| Partner from the same forgery class | Partner of the same sign class | Same principle |
| Precomputed pool for confidence sampling | Applied per batch | Works with online mixing |
| Separate CAM branch with K-means region mask | CAM from the linear head | Directly available for this network |
| Hypersphere consistency branch | Not used | Needs Bessel functions in 512 dimensions, numerically fragile (§5.6) |

---

## 12. E7: the repaired Arm A

E7 is the same class with two switches. `gate2_e5_audit.py` (section 20.3) found two defects in E5's adaptation to
adversarial training, and each switch repairs one.

| | Defect measured in E5 | Repair in E7 |
| --- | --- | --- |
| 1 | Keeping the most certain half removes hard classes from the mixed branch: 22 % of white-sign images are kept against 74 % of blue/yellow ones | `confidence_sampling: false`: every mixed image is used |
| 2 | Both consistency terms are computed at τ = 4 without a τ² factor. They give 0.66 % of the gradient of the adversarial terms, so they hardly steer training | `kd_t2_scale: true`: both are multiplied by τ² = 16 |

**Why τ².** Dividing logits by τ divides the gradient of a soft-target loss by about τ² (Hinton et al., 2015).
Multiplying by τ² restores its size. For the KL term this is standard; for the JS on CAMs it is the same rescaling by
analogy, not a result from that paper.

In code:

```python
t2 = self.tau ** 2 if self.kd_t2 else 1.0
l_cons = t2 * KL(softmax(f(x̃)/τ) ‖ softmax(f(x)/τ))
l_att  = t2 * JS(softmax(CAM(x)/τ), softmax(CAM(x̃)/τ))
```

Both switches are off by default, so E4, E5 and A1–A4 are unchanged; a test checks it. E7 uses the same
`fomixup_masks.pt` as E5. The logged `l_consistency` and `l_att` of E7 include the factor 16, so they cannot be compared
directly with E5's columns. A4 is E7 without τ², which makes the two repairs separable: A4 − E5 measures the first and
E7 − A4 the second.

**Outcome** (three seeds, N34): the repair acted as intended and the verdict was RECOVERS. AutoAttack rose by 1.40 points
over E5, which puts E7 level with E6 (+0.43, within seed noise).

---

## 13. Arm B: DAT (E6, A5, A6)

Files: `src/aag.py` (generator), `src/methods/dat.py` (training step). Ported from the official code (MIT licence). Where
paper and code disagree, the code is followed.

### 13.1 The generator (`AmplitudeGenerator`)

```
[ z (100) , logits (43) ] → Linear 128  → LeakyReLU(0.2)
                          → Linear 256  → BatchNorm1d(eps=0.8) → LeakyReLU
                          → Linear 512  → BatchNorm1d(eps=0.8) → LeakyReLU
                          → Linear 1024 → BatchNorm1d(eps=0.8) → LeakyReLU
                          → Linear 3072 → Sigmoid → 3 × 32 × 32
```

3,860,736 parameters, used only in training. The value 0.8 looks like a momentum, but the second positional argument of
`BatchNorm1d` is eps; the port reproduces this literally (N1).

### 13.2 One training step

| Step | Code | Operation |
| --- | --- | --- |
| 1 | `eaeg(x, y, "A")` | x′ |
| 2 | `make_x_hat(x_orig)` | Stage I: A, P = spectrum of the un-augmented image; logits f(x_orig) in eval mode, detached; A_G = G(z, logits), z ~ N(0, I); λ ~ U(0, 1) per image; **A_mix = λ·A_G + (1 − λ)·A**; x̂ = clip(real(ifft(A_mix, P))); random crop |
| 3 | `eaeg(x̂.detach(), y, "B")` | x̂′ |
| 4 | `dat_loss` | Stage III: **L_DAT = ½(L_AT(x) + L_AT(x̂)) + 2·JS(f(x), f(x̂))** |
| 5 | classifier update | Descends L_DAT, x̂ detached |
| 6 | generator update | Second forward pass with x̂ attached and the classifier frozen; loss −L_DAT; own SGD (0.1, 0.9, 5e-4) |

`batch_random_crop` crops each image at its own random offset and is differentiable, so the generator still receives
gradients. The official code also flips the images; this is left out because flips change sign meaning (N3).

The generator and its optimiser are stored in every checkpoint. The second forward pass updates the BatchNorm running
statistics a second time per batch, as in the official code (N6).

Log columns: `l_at_x`, `l_at_xhat`, `l_js`, `gen_loss`.

### 13.3 What the mix does to an image

The generator's output lies in (0, 1) and is mixed with raw amplitudes without rescaling. The inverse transform is
linear, so before clipping:

```
x̂ = (1 − λ)·x + λ·r,      r = real( ifft( A_G · e^{iP} ) )
```

By Parseval, the root-mean-square of r per channel is at most 1/32 ≈ 0.031, because every amplitude in A_G is below 1.
So x̂ is the original darkened by (1 − λ) plus a small learned pattern whose size is comparable to ε = 8/255. This
follows from the official code's scaling, and the project reproduces it unchanged.

### 13.4 Ablations

| Run | Change |
| --- | --- |
| A5 | `dual_bn: false`: x̂ uses the same BatchNorm set as x |
| A6 | `generator: partner`: A_G is the amplitude of a random same-class image, and there is no generator update. This amplitude has the natural scale of an image, so x̂ is not darkened as it is in E6 |

---

## 14. Cost per batch

Batch of 128. An attack step is one forward and one backward pass.

| Method | Attack steps | Other passes without training gradient | Training forwards |
| --- | --- | --- | --- |
| E0 | – | – | x |
| E1 | 10 on 128 | – | x′ |
| E2 | 10 on 128 | f(x) once | x, x′ |
| E3 | 5 on 128 | f(x) once | x, x′ |
| E4 | – | entropy on 128 | x, 64 x̃ |
| E5 | 5 on 128 + 5 on 64 | f(x), f(x̃), entropy on 128 | x, x′, 64 x̃, 64 x̃′ |
| E7, A4 | 5 on 128 + 5 on 128 | f(x), f(x̃) | x, x′, x̃, x̃′ |
| E6, A5 | 5 on 128 + 5 on 128 | f(x), f(x̂), conditioning logits | x, x′, x̂, x̂′, **twice** (classifier, then generator) |

`sec_per_epoch` is comparable only between runs on the same GPU. The runs used both Tesla T4 and L4 cards: E5 takes
243 s per epoch on a T4 (seed 0) and about 80 s on an L4 (seeds 1 and 2). The `gpu` field of each `metrics.json` records
the card.

---

## 15. Training loop

File: `src/train.py`. It is the same for every method.

### 15.1 Sequence

1. **Setup.** Load the config and seed Python, NumPy and torch. If a `DONE` file exists for the same number of epochs,
   stop: a finished cell can be run again safely.
2. **Data.** Load the saved split. Partner images only if the method needs them.
3. **Objects.** Model, masks (for `fd`), method, SGD, `MultiStepLR([40, 50], 0.1)`, `GradScaler`.
4. **Resume.** With `--resume`, fetch `last.pt` from storage if it is not on the local disk, and restore everything.
5. **Each epoch.** Train on all batches, step the schedule, validate, update `best.pt`, write the log and `last.pt`,
   and start an upload if 10 minutes have passed.
6. **End.** Write `DONE` and upload, waiting for the upload to finish.

### 15.2 Exact resume

The shuffle generator is seeded with `seed·100003 + epoch`, so the order of images depends only on the seed and the epoch.
All random states (Python, NumPy, torch, CUDA) are in `last.pt`. A test trains 2 + 1 epochs and 3 epochs in a row and
requires identical results.

### 15.3 Validation and model selection (§4.4)

`validate` measures clean accuracy every epoch and PGD-20 accuracy on the **full** validation split every second epoch and
at the last one, in float32 with BN-A. `best.pt` is the epoch with the highest validation PGD-20 (for E0 and E4, clean
accuracy). The test set is never used here, and the last epoch is never reported.

### 15.4 Files written

| File | Content |
| --- | --- |
| `last.pt` | model, optimiser, scheduler, scaler, `method_extra`, epoch, best metric and epoch, random states, training hours, config |
| `best.pt` | model, epoch, metric, `select`, config, `method_extra` |
| `train_log.csv` | `epoch, lr, train_loss, train_clean_acc, val_clean_acc, val_pgd20_acc, sec_per_epoch, is_best`, plus the method's columns |
| `env.json` | commit, torch, torchvision, Python, GPU |
| `DONE` | epochs, best epoch, best metric, hours |

### 15.5 Safety

- A loss that is not finite stops training with `FloatingPointError`, so a diverged run cannot be reported by accident.
- `atomic_save` writes to a temporary file and renames it. A disconnect cannot leave a half-written checkpoint.
- fp16 covers only the outer training step. Attacks, FFTs and evaluation are always float32 (N22).

---

## 16. Evaluation

Files: `src/evaluate.py` (class `Evaluator`), `src/metrics.py`.

`correct_flags(model, X, Y, attack)` applies the attack batch by batch and returns one true/false value per image, in eval
mode, BN-A and float32. Accuracies are means of these flags. The flags are saved in `eval_flags.pt`, so later analyses
can study individual images without attacking again.

### 16.1 Protocol, in execution order

| Step | Setting | Images | Keys in `eval_flags.pt` |
| --- | --- | --- | --- |
| `white_box` | clean; FGSM; PGD-20; PGD-100; CW∞ (PGD-30 on the CW margin); ε = 8/255, α = 2/255 | 12,630 | `clean`, `fgsm`, `pgd20`, `pgd100`, `cw_inf` |
| `eps_sweep` | PGD-20 at ε = 2, 4, 8, 12, 16 (/255), α = ε/4 | 12,630 | `pgd20_eps<e>` |
| `per_class` | clean and PGD-20 for each class; safety classes copied to `metrics.json` | 12,630 | – |
| `patch` | sides 4, 6, 8 px | first 2,000 | `patch_<side>` |
| `corruptions` | 6 corruptions × 5 severities | 12,630 each | `corr_<name>_s<severity>` |
| `autoattack` | APGD-CE, APGD-T, FAB-T, Square | first 2,000 | `aa_<attack>`, `aa_all` |
| `cost` | latency at batch 1 (20 warm-up, 200 timed runs); throughput at batch 256; GPU and CPU | – | – |
| `sanity` | see 16.3 | – | – |

### 16.2 AutoAttack

The standard protocol runs the four attacks one after another, each only on the images that survived so far. Here each
runs **alone on all 2,000 images**, and an image counts as robust if it survives all four. The overall definition is the
same, and the individual accuracies needed for the sanity check are also available. Each attack is saved when it
finishes, so a disconnect loses at most one (N12).

### 16.3 Gradient-masking checks (§7.1)

| Key | Rule | What a failure would suggest |
| --- | --- | --- |
| `pgd100_le_pgd20` | PGD-100 ≤ PGD-20 + 0.5 | More steps do not help: gradients are unreliable |
| `aa_le_pgd20` | AutoAttack ≤ PGD-20 on the same 2,000 images + 0.5 | Same |
| `square_not_stronger` | Square ≥ AutoAttack − 0.5 | – |
| `eps_monotonic` | Accuracy does not rise with ε | The attack fails at large ε |

Results are stored under `sanity`, and failures are printed in red. `square_not_stronger` always holds in this
implementation, because an image robust to all four attacks is also robust to Square. The informative comparison is
the size of the gap between the Square accuracy and the white-box accuracies.

### 16.4 Resuming
A metric that is already in `metrics.json`, or a flag vector already in `eval_flags.pt`, is skipped. `--force` recomputes
everything. Both files are rewritten atomically after each metric.

### 16.5 Contents of `metrics.json`

| Group | Keys |
| --- | --- |
| Identity | `exp`, `seed`, `git_commit`, `torch`, `torchvision`, `python`, `gpu` |
| Training | `epochs`, `best_epoch`, `select_metric`, `sec_per_epoch`, `train_hours` |
| Accuracy (%) | `clean`, `fgsm`, `pgd20`, `pgd100`, `cw_inf`, `autoattack`, `autoattack_n`, `autoattack_per_attack`, `eps_sweep` |
| Other robustness | `corruptions`, `corruption_mean`, `patch`, `safety_classes` |
| Cost | `latency_ms_bs1_gpu`, `throughput_bs256_gpu`, `latency_ms_bs1_cpu`, `throughput_bs256_cpu` |
| Checks | `sanity`; `smoke: true` marks a smoke run |

---

## 17. Corrupted test set

File: `src/corruptions.py`. The `imagecorruptions` package no longer works on Colab, so its formulas and severity constants
(ImageNet-C) are implemented directly (N13).

| Corruption | Operation | Severity 1 → 5 |
| --- | --- | --- |
| `gaussian_noise` | x + N(0, c²) | c = 0.08, 0.12, 0.18, 0.26, 0.38 |
| `gaussian_blur` | Gaussian filter | σ = 1, 2, 3, 4, 6 px |
| `brightness` | Value channel of HSV + c | c = 0.1 … 0.5 |
| `contrast` | (x − mean)·c + mean | c = 0.4, 0.3, 0.2, 0.1, 0.05 |
| `fog` | Adds a diamond-square fractal | (1.5, 2) … (3, 1.4) |
| `jpeg` | JPEG compression | quality 25, 18, 15, 10, 7 |

Each is applied to the test image at its **original resolution** and then resized to 32 × 32, because real fog or noise
happens before the resize. The random seed is 1000·corruption_index + severity, so every model sees the same images. The 30
arrays (about 1.1 GB) are cached in `data_cache/gtsrb_c/` and rebuilt if missing or of the wrong size. `make_figures`
draws 5 signs × 5 severities per corruption.

---

## 18. Storage and sync

File: `src/storage.py`. Colab deletes its disk when a session ends. Training writes to the fast local disk, and this module
copies results to permanent storage (N20).

| Part | Behaviour |
| --- | --- |
| Backend | `OUT_SYNC` = `hf:<user>/<repo>` (private Hugging Face dataset), `dir:<path>` (for example Google Drive), or `none` |
| `INCLUDE`, `EXCLUDE` | Which files are stored: splits, caches, masks, logs, metrics, figures, tables, checkpoints; never temporary files |
| `LAZY` | Checkpoints and corruption arrays are downloaded only when needed |
| `Syncer.ensure(rel)` | Makes sure a file is on the local disk, downloading it if necessary |
| `Syncer.maybe_push()` | Background upload, at most every `OUT_SYNC_INTERVAL` seconds (600) |
| `Syncer.push_now(squash)` | Upload that waits until it is finished |
| `Syncer.pull()` | Restores missing files at the start of a session; never overwrites a local file |
| Manifest | `.sync_manifest.json` records size and time of each uploaded file, so only changed files are sent |
| History squash | After a run and after every 6th upload, so that old checkpoints do not use up space |

A failed upload is logged and tried again later. It never stops training.

---

## 19. Tables, figures and visual checks

### 19.1 `src/aggregate.py`

Reads every `runs/*/seed*/metrics.json` and writes each table as `.md` (for reading) and `.csv` (with `_mean`, `_std`, `_n`
columns) to `OUT/results/`.

| Function | Output | Content |
| --- | --- | --- |
| `table_main` | `table_main` | Clean, FGSM, PGD-20, PGD-100, CW∞, AutoAttack, 6-px patch |
| `table_corruption` | `table_corruption` | Clean, mean over all corruptions, mean per corruption |
| `table_safety` | `table_safety_classes` | Clean and PGD-20 for each safety class |
| `table_cost` | `table_cost` | Seconds per epoch, hours, latency, throughput |
| `table_ablation` | `table_ablation` | A1–A6 and their difference from the parent's seed 0 |
| `table_ablation(paired=True)` | `table_e5_repair` | E7 against E5, over seeds that both have |
| `figures` | `fig_eps_curve.png` | PGD-20 against ε, shaded ± one standard deviation |
| | `fig_corruption_severity.png` | Accuracy against severity, mean over corruptions |
| | `fig_train_curves.png` | Validation curves of E3, E5, E6, E7, seed 0 |

Helpers: `load_all` (reads the runs), `summarise` (mean, population standard deviation, number of seeds), `fmt`,
`write_table`.

**Bold values** mark the best adversarially trained model in a column. E0 and E4 are excluded: they have no adversarial
training, and E4's PGD numbers are inflated by gradient masking (PGD-20 26.6 %, AutoAttack 10.3 %; N25).

### 19.2 `src/make_grids.py`

| Function | Figure |
| --- | --- |
| `fomixup_grid` | 16 signs of different classes: original, x̃ at ξ = 0.25, 0.5, 0.75 without noise, and the mask B |
| `dat_grid` | The same signs: original, x̂ at λ = 0.25, 0.5, 0.75, with the generator from E6's `last.pt` |

They show whether the sign stays readable after the perturbation (§6.5).

---

## 20. Analysis scripts

None of them trains a model. Gate 1, Gate 2 and the E7 check have pass rules that were written in `NOTES.md` **before** the
script saw real results, so the rules could not be adjusted to the outcome.

| Script | Question | Outcome |
| --- | --- | --- |
| `confusion.py` | Into which class do signs flip? | Descriptive. Against E3, E5 loses white signs at every brightness level (N31, N34) |
| `gate1_contrast.py` | Are failures caused by low contrast or darkness? | INCONCLUSIVE (N32, N34) |
| `gate2_e5_audit.py` | Does E5 starve classes, and are its consistency terms active? | PASS: both defects confirmed, which led to E7 (N32, N34) |
| `e7_check.py` | Did the repair work? | RECOVERS, localised, three seeds (N33, N34) |

### 20.1 `confusion.py`
- `predict_all`, `dump_predictions`: predicted class of every test image, clean and under PGD-20, saved in `predictions.pt`.
- `confusion`, `pooled`: 43 × 43 counts, rows = true class, added over seeds.
- `top_wrong`: the most frequent wrong classes. `flips`: images one run gets right and another gets wrong.
- `brightness_table`: accuracy by luminance tercile.

The PGD random start differs from the one in `evaluate.py`, so PGD-20 accuracy can differ by a few tenths.

### 20.2 `gate1_contrast.py`
- `image_features`: contrast σ_Y, mean luminance μ_Y and sharpness of each test image. `read_roi`: sign size in the original
  photo. `within_class_z`: robust z-score within a class, so classes are not compared with each other.
- `auroc_stats`: how well a feature separates failed from correct images; also Cliff's δ = 2·AUROC − 1.
- `logit_fe`: logistic regression with one intercept per class, solved by Newton–Raphson. It separates the effects of
  contrast, brightness, size and sharpness.
- `deciles`, `cliff_ratio`: size of the accuracy drop in the lowest-contrast tenth.

Why it was inconclusive: within a class, contrast and brightness separate failures only weakly (AUROC 0.53–0.57 against a
required 0.65), although the lowest-contrast tenth does much worse than the rest.

### 20.3 `gate2_e5_audit.py`
- **Retention.** `mixed_batches` repeats E5's data pipeline; `keep_lowest_entropy` applies E5's rule; `retention` counts the
  share of each class that is kept. The same rule with E3 as scorer is the control. It shows the same pattern, so the
  images cause the imbalance, not E5's own BatchNorm.
- **Link to accuracy.** Spearman correlation between retention and E5 − E6 per class, and an exact permutation test over all
  715 ways to choose 4 of the 13 white, blue and yellow classes.
- **Gradient audit.** `fd_terms` and `dat_terms` recompute each loss term exactly as in training (tested), and `grad_norms`
  measures the gradient of each term on its own. Result: (KL + CAM) / adversarial terms = 0.0066 in E5; the JS term of E6
  gives 0.204.

### 20.4 `e7_check.py`

| Check | Rule | Result |
| --- | --- | --- |
| F1 | `l_at_xtilde − l_at_x` ≥ 0 over the last 5 epochs: the mixed branch is no longer the easier one | met, about +0.17 (E5: −0.23) |
| F2 | Gradient share of the consistency terms ≥ 0.05 | met, 0.084 |
| P1 | PGD-20 gain larger on classes {6, 42, 32, 30, 8, 29} than elsewhere, permutation p < 0.05 | met, +8.35 against +0.21 points |
| P2 | Correlation between E5's retention and the gain (reported only) | −0.59: the most starved classes gained most |
| Headline | AutoAttack E7 − E5 ≥ +1 → RECOVERS; within ±1 → NO CLEAR CHANGE; ≤ −1 → WORSE | +1.40 |

`collect` reads whatever files exist; a missing input is reported as missing and never causes a crash. All differences use
only seeds that both runs have. One class of P1 did not recover: class 32 (−1.67).

---

## 21. Colab notebook

`notebooks/colab_runner_v2.ipynb`, 59 cells. It contains no mathematics; it only starts the scripts. Each code cell has a
text cell in front that explains it.

| Cells | Content |
| --- | --- |
| 0 | Introduction |
| 1–2 | Settings, paths, `run()` and `py()` |
| 3–4 | GPU check |
| 5–6 | Get the latest code from GitHub; install AutoAttack |
| 7–8 | Connect Hugging Face or Google Drive; restore earlier results |
| 9–10 | Dataset, split, caches |
| 11–12 | Helpers `train_eval`, `show`, `status`, `show_image` |
| 13–14 | Optional self-test |
| 15–28 | Tier 1: E0, E3, masks, E5, E6, tables, package versions |
| 29–30 | Tier 2: E1, E2, E4 |
| 31–32 | Tier 3: seeds 1 and 2 of E3, E5, E6 |
| 33–34 | Tier 4: ablations A1–A6 |
| 35–36 | Tier 5: seeds 1 and 2 of E1, E2 |
| 37–38 | Status and upload |
| 39–40 | Confusion analysis |
| 41–42 | Gates 1 and 2 |
| 43–46 | E7: explanation, seed 0, check and tables, seeds 1 and 2 |
| 47–58 | Closed side studies, not part of the pipeline (`NOTES.md` N36) |

- **Every session:** run cells 1–12, then the cell you need.
- `train_eval(exp, seed)` = train with `--resume` → evaluate → upload → print a summary.
- `run()` prints the output live and stops the notebook if a script fails.
- Cell 6 resets the Colab copy to GitHub's `main`. Changes must be pushed to have an effect.
- Only AutoAttack is installed, with `--no-deps`, so Colab's own packages are not changed (N19).

---

## 22. Output folder

```
OUT/
  split/        train.txt  val.txt  stats.json  aa_subset.txt  class_names.json     make_split
  env/          requirements.lock.txt                                               notebook
  data_cache/   train32.pt  test32.pt                                               data.build_cache
                fomixup_masks.pt                                                    precompute_fomixup
                gtsrb_c/<corruption>_s<1-5>.npy  labels.npy                         corruptions
  figures/      fomixup_grid.png  dat_grid.png  corruptions/                        make_grids, corruptions
  runs/<EXP>/seed<k>/
      config.yaml  env.json  train_log.csv  DONE                                    train
      checkpoints/last.pt  best.pt                                                  train
      metrics.json  eval_flags.pt  per_class.csv  corruptions.csv  patch.csv        evaluate
      predictions.pt                                                                confusion
  results/
      table_*.md  table_*.csv  fig_*.png                                            aggregate
      confusion/                                                                    confusion
      phase0_gates/                                                                 gate1, gate2
      e7_repair/                                                                    e7_check
```

---

## 23. Tests

`python -m pytest tests -q`: 125 tests on the CPU. The table covers the 88 that test the code described here.

| File | Tests | Main guarantees |
| --- | --- | --- |
| `test_data.py` | 6 | No track in both splits; no flips; partner has the same class; safety class IDs |
| `test_fourier_fomixup.py` | 7 | FFT round trip within 1e-5; symmetric masks; x̃ real and in [0, 1]; identity at ξ = 0, p = 1; B kept, 1 − B mixed; K-means equals scikit-learn |
| `test_model_attacks.py` | 6 | BN-A and BN-B differ and test time uses A; attacks stay inside ε and [0, 1]; the patch changes only the patch |
| `test_corruptions_and_loader.py` | 11 | Shape, range and determinism of corruptions; cache rebuild; dataset count checks |
| `test_storage.py` | 7 | Push, pull and fetch on demand; a failed upload does not raise |
| `test_smoke_resume.py` | 19 | Every config trains; **resume equals a straight run**; evaluate, masks, grids and tables run end to end |
| `test_aggregate_tables.py` | 1 | Bold only among adversarially trained models |
| `test_confusion.py` | 6 | Orientation of the matrix; flips; brightness groups |
| `test_phase0_gates.py` | 13 | Statistics against reference values; `fd_terms` and `dat_terms` equal the training losses; verdict rules |
| `test_e7_repair.py` | 12 | E7 differs from E5 only in the two switches; E5 is unchanged; τ² touches only the consistency terms; verdict rules |

`conftest.py` seeds torch before each test and provides temporary `OUT` and `DATA` folders.

---

## 24. Design decisions

| Decision | Where | Reason |
| --- | --- | --- |
| One file for all shared settings | `_defaults.yaml` | Fairness does not depend on remembering to copy a value |
| Config stored in the checkpoint | `train.py` | Evaluation always matches training |
| Attacks in eval mode | `attacks.eval_mode` | BatchNorm statistics are not changed while an attack is built |
| Attacks, FFT and evaluation in float32 | `fp32_ctx` | fp16 makes spectra and small gradients inaccurate |
| Normalisation inside the model | `Normalize` | ε is measured in pixels |
| BN route resets to A | `ResNet18.forward` | The test-time rule cannot be forgotten |
| Official code over paper | `aag.py`, `dat.py` | §5.7; differences are listed in section 25 |
| KL and JS written with `log_softmax` | `base.py` | Same value, no NaN gradients |
| Atomic writes | `common.py` | A disconnect cannot damage a file |
| Everything resumable | train, evaluate, storage | Colab sessions end without warning |
| Per-image flags saved | `evaluate.py` | New questions need no new attacks |
| Rules fixed before the results | `NOTES.md` N32, N33 | Prevents choosing the rule that fits the result |

---

## 25. Where the code differs from `CLAUDE.md` or the papers

| Topic | Document says | Code does | Entry |
| --- | --- | --- | --- |
| DAT generator | Four linear layers | Five, as in the official code | N1 |
| DAT spectrum | `rfft2`, 3 × 32 × 17 | Full FFT, 3 × 32 × 32; output clipped | N2 |
| DAT branch input | x | Un-augmented image, crop after the mix, no flip | N3 |
| CE in the shared base | Plain CE | Label smoothing 0.5 | N4 |
| KL in L_AT and EAEG | "KL(f(v′), f(v))", direction left to the official code | KL(f(v) ‖ f(v′)), as in that code | N5 |
| Segment angle at the Nyquist row/column | Plain formula | Uses absolute offsets to stay symmetric | N7 |
| Fo-Mixup noise | Paper prints N(1, 0) | N(1, 0.1²), made symmetric | N8 |
| AutoAttack | Sequential | Each attack alone, then combined | N12 |
| Corruptions | `imagecorruptions` package | Direct implementation | N13 |
| Dataset | torchvision download | Official archives (39,209 images) | N18 |
| Results folder | Google Drive directly | Local disk with sync | N20 |
| ε sweep file | `eps_sweep.csv` | Stored only in `metrics.json` | – |

---

## 26. Likely defence questions

1. **Why does Fo-Mixup keep band B and mix the rest?** B is the band that E0 can use least on its own. Mixing outside B
   perturbs the bands E0 depends on. This is FreqDebias Eq. 1 as printed.
2. **How strong is DAT's perturbation?** Mostly a darkening by (1 − λ) plus a small learned pattern (section 13.3).
3. **Why two BatchNorm sets?** Perturbed images have other feature statistics. One shared set would mix them into the
   statistics used at test time. A5 measures the effect for DAT.
4. **Is E3 a fair control?** Yes: it is E5, E6 and E7 without their second branch, with the same attack, loss and schedule.
   It has a single BN set, because it has only one branch.
5. **Why is E0's robust accuracy not zero?** AutoAttack gives 10.35 %. All masking checks pass. A likely but untested
   reason is that many GTSRB images are very dark, where clipping at 0 removes half of the ε-ball (N21). Robust
   accuracies should be read against this value.
6. **Why is E4's PGD accuracy higher than E0's?** Gradient masking: PGD-20 gives 26.6 % but AutoAttack only 10.3 %.
7. **Why was E5 worse than E6?** Largely because of two defects in its adaptation to adversarial training, not because of
   DAT's generator: E7 repairs them and reaches E6's level. E7 changes two things at once; only A4 can separate them.
8. **Was E7 designed on test data?** Partly: the analyses behind it used per-class test results. Model selection used only
   validation data, and the success rule was fixed before training. The thesis should state both.
9. **How sure are the differences?** E3, E5, E6 and E7 have three seeds. With one seed, less than about 1 point is noise.
10. **Can the running times be compared?** Only for runs on the same GPU (section 14).
11. **What is original here?** The study reimplements and adapts published methods. No component is claimed to be novel (§13).

---

## 27. Recipes

**Add a variant of an existing method.** Copy its config, change `exp` and the key under test, add the name to `PRETTY` and
to `MAIN_ORDER` or `ABLATIONS` in `aggregate.py`, then run `train_eval("<name>")`.

**Add a method.** Write a subclass of `Method` with `train_step`, register it in `METHODS`, add a config. Use `self.eaeg` and
`l_at_per_sample` so that the base stays shared. The smoke test picks up configs named `E*.yaml` and `A*.yaml`.

**Add a test metric.** Write a method in `Evaluator` that returns early if the metric exists, uses `flags_for`, stores the
value in `self.m` and calls `self.save()`; add it to `run()`.

**Load a trained model.**

```python
import torch
from src.data import load_stats
from src.models import build_model

ck = torch.load(f"{OUT}/runs/E6_dat/seed0/checkpoints/best.pt", map_location="cpu", weights_only=False)
mean, std = load_stats(OUT)
model = build_model(ck["cfg"], mean, std)
model.load_state_dict(ck["model"])
model.eval()                       # input: float images in [0, 1], N x 3 x 32 x 32; uses BN-A
```

**Common errors**

| Message | Cause and fix |
| --- | --- |
| `fomixup_masks.pt missing` | Run `precompute_fomixup` after E0 |
| `was produced by a --smoke run` | Run `precompute_fomixup` again without `--smoke` |
| `train E0 first` | E0's `best.pt` is missing |
| `split files cover … images but the dataset has …` | The split belongs to another copy of GTSRB: delete `OUT/split/` and run `make_split`. All runs must then be repeated |
| `non-finite loss` | Training diverged; the run must not be reported |
| `SANITY CHECK FAILED` | Possible gradient masking: investigate before reporting |

---

## 28. Symbols

| Symbol | Meaning |
| --- | --- |
| x, x′ | Image and its adversarial version |
| x̃, x̃′ | Fo-Mixup image (Arm A) and its adversarial version |
| x̂, x̂′ | DAT image (Arm B) and its adversarial version |
| v, v′ | Any of these images and its adversarial version |
| f(v), σ | Logits; softmax |
| F(v), W_y | Final feature map 512 × 4 × 4; row y of the linear layer |
| A, P | Fourier amplitude and phase |
| A_G | Amplitude produced by the generator |
| B | Band mask: 1 = kept, 0 = mixed |
| ξ, λ | Mixing weights of Fo-Mixup and DAT, uniform in [0, 1] |
| p | Amplitude noise N(1, 0.1²) |
| ε, α, K | Attack radius 8/255, step 2/255, 5 EAEG steps |
| β | Weight of the KL term: 15 (shared base), 6 (TRADES) |
| τ | Temperature 4 |
| δ, ω | CAM weight 0.1; JS weight 2 |
| k, t | 8 clusters; 3 kept |
| CE_ls | Cross-entropy with label smoothing 0.5 |
| BN-A, BN-B | BatchNorm sets of the clean and the perturbed branch |
| OHEM model | The frozen E0 network that scores the bands |
