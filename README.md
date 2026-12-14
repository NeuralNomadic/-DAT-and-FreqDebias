# Frequency-domain adversarial robustness for traffic-sign recognition (GTSRB)

FreqDebias-style dominant-band amplitude mixing (Arm A) vs DAT generative amplitude mixing (Arm B), both on
the same EAEG adversarial-training base, ResNet-18 (CIFAR variant), 32×32 GTSRB. The study design is in
`CLAUDE.md`; every deviation from it is in `NOTES.md`.

## Layout
```
configs/      _defaults.yaml (shared, never per-method) + E0…E6, A1…A6
src/          data, make_split, corruptions, models, attacks, fourier, fomixup, precompute_fomixup, aag,
              methods/ (standard, pgd_at, trades, base_at, fd, dat), train, evaluate, aggregate, make_grids
tests/        required tests (CLAUDE.md §11)
notebooks/    colab_runner_v2.ipynb   (use this one; colab_runner.ipynb is the old v1, kept for reference)
```

## Colab (recommended)
1. Colab → File → Open notebook → GitHub → `NeuralNomadic/-DAT-and-FreqDebias` → `notebooks/colab_runner_v2.ipynb`.
2. Runtime → Change runtime type → T4 GPU.
3. Optional but recommended: a free Hugging Face account and a **Write** access token stored as the Colab secret
   `HF_TOKEN`. Results then go to a private Hugging Face dataset; without it the notebook falls back to Google
   Drive automatically.
4. Run cells 1–6 (settings, GPU, code, storage, data, helpers), then one run cell at a time.

Training writes to the local VM disk (`/content/out`); `src/storage.py` syncs results to storage every
10 minutes and after every step. After a disconnect, run cells 1–6 again and re-run the step you were on: it
resumes from the last checkpoint (`--resume`).

Dependency order: `E0_standard` → `src.precompute_fomixup` → E4 / E5 / A1–A4.

**Step-by-step walkthrough of the notebook:** [`docs/colab_walkthrough.html`](docs/colab_walkthrough.html)
explains every cell, what `train_eval()` does inside training and evaluation, each method's per-batch recipe,
storage and resuming, and the output folder. GitHub shows HTML as source: download the file and open it in a
browser (the diagrams need an internet connection to render).

## Closed extensions
Both were tested with a Phase 0 check and closed as negative results. The colour-aware cells are at the end of the
notebook again (NOTES.md N36); the vMF check runs from the command line only (N28).
* **Colour-aware frequency mixing** (`CLAUDE.md` §14, `NOTES.md` N23, N24, N27): diagnosis
  `python -m src.colour_groups --out OUT [--seed k]`; training `python -m src.train --config configs/E5_fd_at_ca.yaml`
  (or `E6_dat_ca.yaml`) then `src.evaluate`, as for any run; grid `python -m src.make_grids --which ca`.
* **Class-size-aware vMF consistency** (`CLAUDE.md` §15, `NOTES.md` N26, N27): diagnosis only,
  `python -m src.class_size --out OUT [--seed k]`.

## Phase-0 gate for TDS-AT (template-discriminative spectral mixing)
Closed, not in the notebook (N35): `python -m src.template_checks --data DATA --out OUT [--icons DIR]` (CPU, no
training): Checks 0.1-0.3 on existing results before any TDS run is built. Masks and mixing in `src/tds.py`;
definitions, pass rules and the choices the specification leaves open in `NOTES.md` N28. Result: gate CLOSED (N29).

## Phase 0 for PIFD (physical-instance frequency debiasing)
Closed (NO-GO, N34); last cells of the notebook (N36), or `python -m src.pifd_checks --data DATA --out OUT` (no training; loads the seed-0
`best.pt` of E0, E3, E5, E6; GPU recommended): does GTSRB's track structure (same physical sign) guide amplitude
perturbation better than random or same-class mixing? Outputs in `OUT/results/pifd/`; definitions and pass rules in
`NOTES.md` N30.

## Confusion analysis
In the notebook, or `python -m src.confusion --data DATA --out OUT` (GPU recommended): saves the predicted
class of every test image, clean and under PGD-20, for E1, E3, E5, E6 (`runs/<EXP>/seed<k>/predictions.pt`), then
writes confusion matrices, the most frequent wrong classes for the white signs and other focus classes, white-sign
flips relative to E3 and accuracy by brightness to `OUT/results/confusion/`. Descriptive; `NOTES.md` N31.

## Phase-0 Gates 1 and 2
Last cells of the notebook, or `python -m src.gate1_contrast --data DATA --out OUT` and
`python -m src.gate2_e5_audit --data DATA --out OUT` (no training; GPU recommended). Gate 1: are clean AT failures
driven by low contrast / darkness, controlling for sign size and blur? Gate 2: does E5's confidence sampling starve
white signs, and do its consistency terms carry gradient? Outputs and `decision.md` in `OUT/results/phase0_gates/`;
pass rules in `NOTES.md` N32.

## E7: E5 with the Gate-2 repairs
`configs/E7_fd_fixed.yaml` is E5 with `confidence_sampling: false` and `kd_t2_scale: true` (τ² on the KL and CAM-JS
terms); both switches default to off, so every other config is unchanged. Last cells of the notebook, or
`python -m src.train --config configs/E7_fd_fixed.yaml --seed 0 ...`, then `python -m src.evaluate --exp E7_fd_fixed ...`
and `python -m src.e7_check --data DATA --out OUT` (report in `OUT/results/e7_repair/`). Criteria in `NOTES.md` N33.

## Local
```bash
pip install -r requirements.txt          # torch/torchvision: use what is installed (Colab: preinstalled)
python -m pytest tests -q                # all tests must pass before any GPU run (CPU, ~12 min)
python -m src.make_split --data DATA --out OUT
python -m src.train    --config configs/E0_standard.yaml --seed 0 --data DATA --out OUT --resume
python -m src.evaluate --exp E0_standard --seed 0 --data DATA --out OUT
python -m src.precompute_fomixup --data DATA --out OUT
python -m src.aggregate --out OUT
```
Every script accepts `--smoke` (CPU, 1 epoch, 2 batches, synthetic data if GTSRB is absent).
Optional sync outside Colab: set `OUT_SYNC=hf:<user>/<repo>` (with `HF_TOKEN`) or `OUT_SYNC=dir:<folder>`.

## Results
`OUT/runs/<EXP>/seed<k>/` holds `config.yaml`, `train_log.csv`, `checkpoints/{last,best}.pt`, `metrics.json`,
`per_class.csv`, `eps_sweep` (in metrics), `corruptions.csv`, `patch.csv`. `OUT/results/` holds the thesis
tables (`table_main`, `table_corruption`, `table_safety_classes`, `table_cost`, `table_ablation`, .md and .csv)
and figures (`fig_eps_curve.png`, `fig_corruption_severity.png`, `fig_train_curves.png`).

## Credits
* **DAT** — Li, Li, Wu, Tian, Zhou. *DAT: Improving Adversarial Robustness via Generative Amplitude Mix-up in
  Frequency Domain*, NeurIPS 2024. The generator (`src/aag.py`), EAEG attack, loss and training loop details
  are ported from the official code https://github.com/Feng-peng-Li/DAT (MIT License, © 2024 Fengpeng Li).
* **FreqDebias** — Kashiani et al. *Freqdebias: Towards generalizable deepfake detection via consistency-driven
  frequency debiasing*, CVPR 2025. Fo-Mixup (`src/fomixup.py`) is implemented from the paper as specified in
  `CLAUDE.md` §6 (no official code).
* PGD-AT: Madry et al., ICLR 2018. TRADES: Zhang et al., ICML 2019. AutoAttack: Croce & Hein, ICML 2020
  (`autoattack` package). Corruptions: Hendrycks & Dietterich, ICLR 2019 (formulas and constants of the
  `imagecorruptions` package, reimplemented in `src/corruptions.py`; NOTES.md N13).
* Dataset: GTSRB, Stallkamp et al., 2012 — official final training and test archives from the GTSRB server
  (NOTES.md N18).
