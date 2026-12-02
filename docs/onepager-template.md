# One-pager: <step / model variant>

Filled in before the run (`docs/plan.md`, 9.1). Not edited after the run: the result goes into "Outcome" below, a negative one as thoroughly as a positive one.

Date: <YYYY-MM-DD> · Commit: <sha> · Author: <who>

## Hypothesis

One sentence: what exactly should happen and why.

> Example: "Variant 1c (learned abstraction without labels) keeps the style under I2 (essence swap) better than a conditional DDPM with a mid-generation class swap."

## Model and loss

- Architecture, parameter count: <N>.
- Forward process (how details are removed): <...>.
- Reverse process and loss (formula): `L = ...`.
- Where stochasticity comes from (one essence → different images): <...>.

## Baselines (same budget)

| Baseline | Parameters | Training steps | Code from |
|---|---|---|---|
| conditional DDPM (+ class swap mid-generation) | | | |
| hierarchical VAE (VDVAE-like) | | | |

Equal budget: the same parameter count (±10%) and training steps.

## Ablation

What is removed from the idea and what we expect to see: <...>.

## Data and measurement

- Data: Morpho-MNIST / Fashion-MNIST / CIFAR-10, splits as in `bench/README.md`.
- Command: `uv run python -m bench.evaluate --model <module:factory> --dataset <...> --seeds 0 1 2`.
- Seeds: at least 3, mean ± std in the table.
- Measure exactly what the hypothesis claims: <which bench JSON keys>.

## Thresholds (numbers, before the run)

From the 9.3 table; "best baseline" = the better of the two on that metric.

| Metric (JSON key) | Success | Failure |
|---|---|---|
| `plausibility` | ≥ best baseline − 0.02 | < best baseline − 0.02 |
| `i1_recall`, `i1_pairwise_distance` | ≥ best baseline | < both baselines |
| `i2_class_swap_new_class` | ≥ 0.90 | < 0.90 |
| `i2_class_swap_thickness_corr`, `i2_class_swap_slant_corr` | ≥ both baselines + 0.10 | not above both |
| `i2_style_swap_keep_class` | ≥ 0.95 and ≥ baselines | < 0.95 or below a baseline |
| <extra variant metric, if in 9.3> | | |

Decision on failure: <what next, e.g. the next candidate from 4.3>.

## Cost

- Time / money estimate before the run: <CPU/GPU hours, $>. GPU rental only through Yeldos.
- Generation steps at equal quality (compare with DDPM): <...>.

## Outcome (after the run)

| Model | plausibility | i1_recall | i1_pairwise_distance | i2_class_swap_new_class | I2 corr (thickness / slant) | i2_style_swap_keep_class |
|---|---|---|---|---|---|---|
| | | | | | | |

Conclusion in one line: hypothesis confirmed / refuted / undecided, and why. Links: MLflow run, JSON, PR.
