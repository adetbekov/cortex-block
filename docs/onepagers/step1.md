# One-pager: step 1 — imagination on images (I1, I2), variants 1a / 1b / 1c

Filled in before any step-1 model is trained (`docs/plan.md`, 9.1). The "Thresholds" table gets its numbers from the
two baselines, before 1a–1c are trained. After that this page changes only in "Outcome".

Date: 2026-12-07 · Commit: written against `8da8350` · Author: ML (JEB-2539)

## Hypothesis

Section 3 thesis: a model trained to invert a learned abstraction (1b, 1c) imagines better on I1 and I2 than
generative models of the same size trained differently: a conditional DDPM with the class swapped mid-generation
(SDEdit-style) and a hierarchical VAE.

Failure criterion (9.3): neither 1b nor 1c beats the baselines on I2, and neither beats either baseline on I1. Then
"imagination as inverting abstraction" gives nothing beyond existing generative models; that is recorded as the
result and the next candidate from section 4.3 is chosen.

## Model and loss

Variants of section 9.3. Their code comes with the next issue and must obey every rule on this page.

- **1a. Hand-crafted abstraction** (setup check): blur → downscale → contrast loss → class embedding; the reverse
  process as in Cold Diffusion, with noise at every step (deterministic destruction collapses to the mean).
- **1b. Learned abstraction with a label on top:** a hierarchical encoder, `z_T` tied to a class embedding.
- **1c. Learned abstraction without labels:** `z_T` is a small latent the model finds itself. The main candidate.
- Loss (section 4.1): at each level, reconstruct `z_{t-1}` from `z_t` plus noise. Stochasticity: noise at every
  reverse step, so one essence unfolds into different images.

## Baselines (same budget)

| Baseline | Parameters | Optimizer steps × batch | Code |
|---|---|---|---|
| conditional DDPM, class swapped mid-generation (SDEdit) | 2,590,689 | 10,000 × 128 | `models/ddpm.py` |
| hierarchical VAE, VDVAE-like, class-conditional | 2,516,977 | 10,000 × 128 | `models/hvae.py` |

Training: `scripts/train_model.py` (shared loop), workflow `.github/workflows/train-baselines.yml`.

## Shared budget: every step-1 model (baselines, 1a, 1b, 1c)

- **Parameters:** 2.40M–2.64M trainable parameters, so any two models are within ±10% of each other (and ≤ 3M).
  Counted: everything trained that generates or encodes at test time. Not counted: the frozen judge and the
  post-hoc style directions below.
- **Training:** 10,000 optimizer steps at batch 128 (an update skipped by a gradient guard still counts as a step),
  on MNIST train images 0–54,999. Images 55,000–59,999 are the **held-out tail**: never trained on, used only for the
  rules below. No augmentation, no pretrained weights, no other data. The evaluated weights may be an EMA (0.999).
- **Compute:** one training run = one job on a standard GitHub-hosted runner (`ubuntu-latest`: 4 vCPU, 16 GB, 6 h job
  limit), CPU only, $0. Measured before this page was written (seconds per step, batch 128, 4 threads): DDPM 0.85 on
  an AMD EPYC 9V74 runner and 1.45 on an EPYC 7763 one, HVAE 1.24 and 1.61; so a run takes at most ~4.5 h on the
  slower runner type.
- **Seeds and scoring:** training seeds 0, 1, 2 for every model; every checkpoint is scored by
  `uv run python -m bench.evaluate --model <module:factory> --dataset morpho-mnist --seeds 0 1 2` with the defaults
  (`n_per_class` 200, `n_swap` 1000). Tables show mean ± std across the three training seeds. No other bench settings
  in any comparison table.

## Rules for every step-1 model

**Ceiling rule** (style correlation under class swap, thickness and slant separately). Let `b` be the better
baseline's `i2_class_swap_<attribute>_corr`. If `b ≤ 0.89`, the 9.3 threshold stands: success iff
`corr ≥ b + 0.10`. If `b > 0.89`: success iff `1 − corr ≤ 0.5 × (1 − b)` (Oracle reaches 0.99, so `b + 0.10` would be
out of reach).

**Style handle** (`swap_style`). No model gets thickness or slant as a training input. After training every model
gets the same post-hoc handle, a direction in its own latent:

- the model exposes a deterministic encoder `u = E(x, y)` into its full latent and a decoder `D(u, y)`. DDPM: DDIM
  inversion to `x_T` and DDIM decoding (50 steps, no guidance). HVAE: posterior means of every latent group and the
  top-down pass with them. 1a–1c: every level of their ladder;
- on the 5,000 held-out-tail images and their Morpho-MNIST measurements, per class `c` and attribute `a`: the
  direction `d` = the covariance of `u` with `a` projected onto the top 32 principal components of the class's `u`
  (with 500 images per class and a latent of hundreds to tens of thousands of dimensions, the raw covariance is mostly
  noise), normalised; and the slope `k` of `a` regressed on `u·d`;
- `swap_style(x, y, a, δ) = D(E(x, y) + (δ / k)·d, y)`: the shift along `d` that moves the fitted attribute by `δ`,
  decoded under the same class.

**Operating points** (fitted on the held-out tail only, never on the bench test data; `scripts/calibrate.py`). Each
model declares its knobs and grids, least intervention first:

- `generate`: one sampling knob. Used value: the first on the grid whose judge plausibility on 1,000 generated
  images (100 per class, calibration seed 0) is ≥ 0.96; if none, the most plausible. DDPM: guidance
  `w ∈ {0, 0.5, 1, 2, 4}`. HVAE: prior temperature `τ ∈ {1.0, 0.9, 0.8, 0.7, 0.6}`.
- `swap_class`: a depth (how much of the input is regenerated) and a knob. On the first 500 held-out-tail images,
  each with a random new class (calibration seed 0): the judge's new-class share and the thickness and slant
  correlations at every grid point. Used point: the highest mean of the two correlations among the points with a
  new-class share ≥ 0.92; if none, the highest new-class share. DDPM: noise level `t*/T ∈ {0.2, 0.3, …, 1.0}` ×
  guidance `w ∈ {0, 1, 3}`. HVAE: number of top latent groups kept from the input (all … 0; the rest is redrawn under
  the new class) × temperature `τ ∈ {1.0, 0.8, 0.6}` of the redrawn groups.
- The whole swap grid is reported (the trade-off curve), not only the used point.

## Ablation

- 1a vs 1c: remove learning from the abstraction (hand-crafted ladder). Expected: 1a below 1c on I2.
- 1b vs 1c: make the essence the label. Expected: 1b close to the conditional baselines on I2 and lower on I1
  diversity within one essence; 1c above both if the thesis holds.
- 1c, essence is not the label: linear-probe class accuracy from `z_T` ≥ 0.90, and different `z_T` of one class give
  noticeably different images.

Added in JEB-2540, before any 1a–1c training run (the issue asks for it here); nothing above this line changed:

- **Ablation run, 1c with its ladder collapsed to one level** (`models/ladder_flat.py`). The same encoder and the same
  essence `z_T`; every layer below `z_T` is a deterministic residual block (more of them, to stay in the parameter
  budget), so one essence gives exactly one image. Same budget, training seeds, operating-point rules and bench as
  every step-1 model. Expected if the thesis holds: within-essence diversity 0 by construction, and the ablation
  below 1c on I1 (`i1_recall` and `i1_pairwise_distance`) and on the I2 class-swap correlations, because the style that
  1c can keep in the levels under the essence has nowhere to go but the essence. If the ablation matches 1c (within
  one training-seed std) on I2, the ladder itself adds nothing to I2.
- **How the 1c row is measured** (`scripts/essence.py`). Probe: multinomial logistic regression on `z_T` (posterior
  mean), fitted on the held-out tail, scored on the bench's reference half of the test set. "Different `z_T` of one
  class give noticeably different images": 50 essences per class at the generation operating point, each unfolded once
  with every level below `z_T` at its prior mean, so each image depends on its `z_T` alone; passes iff their mean
  pairwise judge-feature distance is ≥ 0.5 × that of 200 real test images of the class. Reported next to it: the
  distance among 20 images unfolded from one fixed `z_T` (9.3, "generation diversity from one `z_T`").

## Data and measurement

- Data: Morpho-MNIST only in this step (Fashion-MNIST and CIFAR-10 come after); bench splits as in
  `bench/README.md`, plus the held-out tail of the train split above.
- Measured: every bench key; the hypothesis is read on `plausibility`, `i1_recall`, `i1_pairwise_distance`,
  `i2_class_swap_new_class`, `i2_class_swap_thickness_corr`, `i2_class_swap_slant_corr`, `i2_style_swap_keep_class`
  (with `i2_style_swap_*_changed` as the control that the style moved).

## Thresholds (numbers, before 1a–1c are trained)

"Best baseline" = the better of the two baselines on that metric, mean over its three training seeds; a model is
read on its own mean over three training seeds. Baseline numbers: `docs/step1-baselines.md`; thresholds are computed
from the unrounded means (JSONs of Release `baselines-v1`) and shown to three decimals.

| Metric (JSON key) | Best baseline | Success | Failure |
|---|---|---|---|
| `plausibility` | 0.988 (HVAE) | ≥ 0.968 (best − 0.02) | < 0.968 |
| `i1_recall` | 0.861 (DDPM) | ≥ 0.861 | < 0.793 (below both) |
| `i1_pairwise_distance` | 26.510 (DDPM) | ≥ 26.510 | < 25.513 (below both) |
| `i2_class_swap_new_class` | — | ≥ 0.90 | < 0.90 |
| `i2_class_swap_thickness_corr` | 0.826 (HVAE) | ≥ 0.926 (`b ≤ 0.89`: `b + 0.10`) | ≤ 0.826 (not above both) |
| `i2_class_swap_slant_corr` | 0.897 (HVAE) | ≥ 0.949 (`b > 0.89`, ceiling rule: `1 − corr ≤ 0.5 × 0.103`) | ≤ 0.897 (not above both) |
| `i2_style_swap_keep_class` | 0.993 (HVAE) | ≥ 0.993 (and ≥ 0.95) | < 0.993 |
| `i2_style_swap_thickness_changed`, `i2_style_swap_slant_changed` (control) | worse baseline: DDPM, 0.656 / 0.218 | thickness ≥ 0.606 and slant ≥ 0.168, else `keep_class` does not count | |
| 1c only: linear probe on `z_T` | — | ≥ 0.90, and different `z_T` of one class give different images | < 0.90 |
| network evaluations per generated sample | DDPM: 100 (50 DDIM steps × 2; it reaches the 0.968 plausibility bar only with guidance: seed 2 at w = 0 gives 0.960) | ≤ 100 | > 100 |

Reading. Every claim needs the `plausibility` row. A variant passes I2 when it passes all I2 rows (class swap: new
class and both correlations; style swap: `keep_class` with its control), and passes I1 when it passes both I1 rows.
- Confirmed: 1b or 1c passes I2 and I1.
- Refuted (the failure criterion): neither 1b nor 1c passes I2, and neither is at least as good as either baseline on
  both I1 keys.
- Anything else: partial; written up with exactly which rows passed.

Decision on failure: the next candidate from section 4.3.

## Cost

- Budget for this step's baselines: ≤ 40 runner-hours on free GitHub-hosted runners, $0. GPU rental only through
  Yeldos.
- Generation steps: the DDPM uses 50 network evaluations per sample (100 with guidance); a step-1 variant passes
  the "Cost" row of 9.3 if it needs no more at equal quality.

## Outcome (after the run)

Mean over training seeds 0, 1, 2; ✅ / ❌ against the thresholds above (JEB-2540).

| Model | plausibility | i1_recall | i1_pairwise_distance | i2_class_swap_new_class | I2 corr (thickness / slant) | i2_style_swap_keep_class |
|---|---|---|---|---|---|---|
| DDPM (baseline) | 0.985 | 0.861 | 26.51 | 0.916 | 0.535 / 0.497 | 0.989 |
| HVAE (baseline) | 0.988 | 0.793 | 25.51 | 0.930 | 0.826 / 0.897 | 0.993 |
| 1a, hand-crafted | 0.988 ✅ | 0.667 ❌ | 24.84 ❌ | 0.934 ✅ | 0.439 / −0.001 ❌ | 0.939 ❌ |
| 1b, label on top | 0.966 ❌ | 0.357 ❌ | 21.62 ❌ | 0.883 ❌ | 0.735 / 0.605 ❌ | 0.977 ❌ |
| 1c, no labels | 0.825 ❌ | 0.049 ❌ | 17.38 ❌ | 0.622 ❌ | 0.577 / 0.759 ❌ | 0.949 ❌ |
| ablation, 1c with one level | 0.976 ✅ | 0.197 ❌ | 17.84 ❌ | 0.779 ❌ | 0.602 / 0.813 ❌ | 0.907 ❌ |

1c's essence row: probe 0.817 ❌ (< 0.90); different `z_T` of a class give different images ✅ (0.65 ≥ 0.50); one `z_T`
unfolds into nearly one image (distance 1.05). Cost: 1a 50 network evaluations per sample, 1b / 1c / ablation 1 (≤ 100).

Conclusion in one line: **refuted**. Neither 1b nor 1c passes I2 or is at least as good as either baseline on both I1
keys, and neither reaches the plausibility bar. In this architecture the essence is either empty (the ladder carries
everything) or, when forced to hold the class, unfolds into nearly one image. The ablation without the ladder does
better than 1c. Next, per 9.3: the next candidate from section 4.3.

Links:
- tables, reading and failure cases: `docs/step1-models.md`;
- checkpoints and JSONs: Release `step1-v1`;
- the PR that closes JEB-2540.
