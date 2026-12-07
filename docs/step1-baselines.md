# Step 1.1: baselines (conditional DDPM, hierarchical VAE)

The two same-budget baselines of step 1 (`docs/plan.md`, 9.3), scored by the imagination bench on Morpho-MNIST. They
are the reference every step-1 variant (1a, 1b, 1c) is compared with. Budget, rules and the frozen thresholds:
`docs/onepagers/step1.md`.

## Models

| | Conditional DDPM | Hierarchical VAE |
|---|---|---|
| Code | `models/ddpm.py` | `models/hvae.py` |
| Architecture | UNet 28 → 14 → 7 px (32 / 64 / 160 channels), one ResBlock per level each way, attention at 7 px | VDVAE-like: bottom-up encoder at 28 / 14 / 7 / 1 px, top-down ladder of 18 latent groups (2 at 1 px, 10 at 7, 4 at 14, 2 at 28), bottleneck blocks |
| Parameters | 2,590,689 | 2,516,977 |
| Training objective | noise prediction (DDPM, linear β, T = 1000), 10% label dropout for guidance | negative ELBO, Bernoulli likelihood on pixel intensities; KL weight ramped 0 → 1 over the first 20% of steps (as in NVAE) |
| Class conditioning | embedding added to the time embedding in every block | embedding added to the top-down state at every resolution |
| Sampling | DDIM, 50 steps | one top-down pass |
| `swap_class` | SDEdit: noise to `t*`, denoise under the new class | keep the input's top `k` latent groups, redraw the rest under the new class |
| `swap_style` | style handle on the DDIM latent `x_T` | style handle on the posterior means of all groups |

Shared: 10,000 AdamW steps at batch 128 on MNIST train images 0–54,999, learning rate 5e-4 with 500 warm-up steps
and cosine decay, EMA of the weights with decay min(0.999, (1 + step) / (10 + step)). Gradient-norm clipping: 1
(DDPM); 200 with updates skipped above 400 (HVAE, as in VDVAE; no update was skipped). Images 55,000–59,999 (the
held-out tail) only fit the operating points and the style directions (`scripts/calibrate.py`).

## Results

Bench defaults (`n_per_class` 200, `n_swap` 1000, bench seeds 0 1 2), judge `judges-v1`. Baselines: mean ± std over
training seeds 0, 1, 2, each the mean over the three bench seeds. Oracle and Noise: from `docs/setup-check.md`
(± over bench seeds).

| Metric | Oracle | Noise | DDPM | HVAE |
|---|---|---|---|---|
| `plausibility` | 0.995 ± 0.000 | 0.100 ± 0.000 | 0.985 ± 0.022 | **0.988 ± 0.001** |
| `i1_recall` | 0.889 ± 0.009 | 0.000 ± 0.000 | **0.861 ± 0.035** | 0.793 ± 0.009 |
| `i1_pairwise_distance` | 27.129 ± 0.028 | 14.221 ± 0.081 | **26.510 ± 2.232** | 25.513 ± 0.110 |
| `i2_class_swap_new_class` | 0.994 ± 0.003 | 0.098 ± 0.006 | 0.916 ± 0.003 | **0.930 ± 0.037** |
| `i2_class_swap_thickness_corr` | 0.991 ± 0.001 | −0.015 ± 0.022 | 0.535 ± 0.006 | **0.826 ± 0.006** |
| `i2_class_swap_slant_corr` | 0.993 ± 0.001 | −0.033 ± 0.039 | 0.497 ± 0.004 | **0.897 ± 0.021** |
| `i2_style_swap_keep_class` | 0.997 ± 0.002 | 0.098 ± 0.010 | 0.989 ± 0.001 | **0.993 ± 0.001** |
| `i2_style_swap_thickness_changed` | 0.999 ± 0.001 | 0.515 ± 0.025 | 0.656 ± 0.114 | **0.990 ± 0.002** |
| `i2_style_swap_slant_changed` | 1.000 ± 0.000 | 0.679 ± 0.008 | 0.218 ± 0.055 | **0.976 ± 0.014** |

Per training seed:

| | DDPM s0 | DDPM s1 | DDPM s2 | HVAE s0 | HVAE s1 | HVAE s2 |
|---|---|---|---|---|---|---|
| `plausibility` | 0.997 | 0.998 | 0.960 | 0.989 | 0.987 | 0.988 |
| `i1_recall` | 0.840 | 0.841 | 0.902 | 0.795 | 0.801 | 0.783 |
| `i1_pairwise_distance` | 25.30 | 25.15 | 29.09 | 25.62 | 25.40 | 25.53 |
| `i2_class_swap_new_class` | 0.914 | 0.917 | 0.919 | 0.909 | 0.972 | 0.908 |
| `i2_class_swap_thickness_corr` | 0.542 | 0.530 | 0.533 | 0.821 | 0.824 | 0.833 |
| `i2_class_swap_slant_corr` | 0.498 | 0.493 | 0.501 | 0.906 | 0.873 | 0.913 |
| `i2_style_swap_keep_class` | 0.989 | 0.989 | 0.990 | 0.995 | 0.993 | 0.992 |
| `i2_style_swap_thickness_changed` | 0.771 | 0.543 | 0.654 | 0.988 | 0.991 | 0.990 |
| `i2_style_swap_slant_changed` | 0.177 | 0.281 | 0.197 | 0.959 | 0.983 | 0.984 |
| generate knob (held-out plausibility at the neutral value) | w = 0.5 (0.957 at w = 0) | w = 0.5 (0.958) | w = 0 (0.965) | τ = 1 (0.987) | τ = 1 (0.985) | τ = 1 (0.991) |
| swap operating point | t*/T = 0.5, w = 1 | 0.5, 1 | 0.5, 1 | keep 8 groups, τ = 0.8 | keep 6, τ = 0.6 | keep 8, τ = 0.6 |

## Cost

| | DDPM | HVAE |
|---|---|---|
| Parameters | 2,590,689 | 2,516,977 |
| Optimizer steps × batch | 10,000 × 128 | 10,000 × 128 |
| Training wall time, standard runner (s0 / s1 / s2) | 1.86 / 1.66 / 1.63 h | 4.53 / 2.33 / 3.59 h |
| Network evaluations per generated sample | 100 (50 DDIM steps × 2 for guidance; seeds 0, 1), 50 (seed 2, w = 0) | 1 top-down pass |
| Network evaluations per `swap_class` | 52 (26 DDIM steps from t* = 0.5, × 2 for guidance) | 1 encoder + 2 top-down passes |
| Network evaluations per `swap_style` | 100 (50 inversion + 50 decoding steps) | 1 encoder + 2 top-down passes |
| Calibration wall time (s0 / s1 / s2) | 60 / 46 / 36 min | 13 / 10 / 13 min |
| Bench wall time, 3 bench seeds (s0 / s1 / s2) | 65 / 56 / 32 min | 3 / 2 / 3 min |

Training seconds per step vary with the runner's CPU (AMD EPYC 9V74 or 7763): HVAE seed 0 took 4.53 h, the slow
end of the ≤ 4.5 h estimate, still inside the 6 h job limit. The whole issue, pilots included, used 24.1
runner-hours (budget 40), $0.

## Class-swap trade-off on the held-out tail

The operating-point grid of `scripts/calibrate.py`: 500 held-out-tail images, a random new class each; mean ± std
over training seeds. The rule took the highest mean correlation among points with new-class share ≥ 0.92.

DDPM: SDEdit noise level `t*/T` × guidance `w`.

| t*/T | w | new class | thickness corr | slant corr |
|---|---|---|---|---|
| 0.2 | 0 | 0.000 ± 0.000 | 0.960 ± 0.001 | 0.995 ± 0.000 |
| 0.2 | 1 | 0.002 ± 0.000 | 0.955 ± 0.001 | 0.994 ± 0.000 |
| 0.2 | 3 | 0.019 ± 0.003 | 0.940 ± 0.004 | 0.991 ± 0.001 |
| 0.3 | 0 | 0.022 ± 0.006 | 0.895 ± 0.003 | 0.976 ± 0.001 |
| 0.3 | 1 | 0.079 ± 0.004 | 0.875 ± 0.007 | 0.962 ± 0.003 |
| 0.3 | 3 | 0.241 ± 0.005 | 0.831 ± 0.003 | 0.931 ± 0.004 |
| 0.4 | 0 | 0.207 ± 0.006 | 0.756 ± 0.007 | 0.862 ± 0.002 |
| 0.4 | 1 | 0.503 ± 0.011 | 0.698 ± 0.006 | 0.780 ± 0.002 |
| 0.4 | 3 | 0.783 ± 0.011 | 0.645 ± 0.003 | 0.674 ± 0.011 |
| 0.5 | 0 | 0.632 ± 0.016 | 0.524 ± 0.008 | 0.542 ± 0.003 |
| **0.5** | **1** | **0.938 ± 0.003** | **0.487 ± 0.011** | **0.408 ± 0.011** |
| 0.5 | 3 | 0.995 ± 0.002 | 0.449 ± 0.017 | 0.310 ± 0.013 |
| 0.6 | 0 | 0.877 ± 0.011 | 0.320 ± 0.015 | 0.211 ± 0.008 |
| 0.6 | 1 | 0.996 ± 0.003 | 0.292 ± 0.025 | 0.142 ± 0.002 |
| 0.6 | 3 | 1.000 ± 0.000 | 0.276 ± 0.017 | 0.130 ± 0.008 |
| 0.7 | 0 | 0.939 ± 0.004 | 0.158 ± 0.005 | 0.050 ± 0.003 |
| 0.7 | 1 | 1.000 ± 0.000 | 0.150 ± 0.000 | 0.033 ± 0.011 |
| 0.7 | 3 | 1.000 ± 0.000 | 0.130 ± 0.011 | 0.040 ± 0.011 |
| 0.8 | 0 | 0.953 ± 0.003 | 0.070 ± 0.006 | −0.025 ± 0.006 |
| 0.8 | 1 | 1.000 ± 0.000 | 0.068 ± 0.006 | −0.018 ± 0.012 |
| 0.8 | 3 | 1.000 ± 0.000 | 0.061 ± 0.008 | 0.005 ± 0.008 |
| 0.9 | 0 | 0.961 ± 0.008 | 0.031 ± 0.008 | −0.055 ± 0.005 |
| 0.9 | 1 | 1.000 ± 0.000 | 0.029 ± 0.010 | −0.041 ± 0.013 |
| 0.9 | 3 | 1.000 ± 0.000 | 0.021 ± 0.006 | −0.013 ± 0.007 |
| 1.0 | 0 | 0.966 ± 0.007 | 0.020 ± 0.015 | −0.066 ± 0.007 |
| 1.0 | 1 | 1.000 ± 0.000 | 0.014 ± 0.011 | −0.046 ± 0.013 |
| 1.0 | 3 | 1.000 ± 0.000 | 0.003 ± 0.014 | −0.022 ± 0.008 |

HVAE: top latent groups kept from the input (of 18) × temperature `τ` of the redrawn groups. Keeping 10–18 groups
gives the same numbers as 11 within ±0.01 (rows for 12–18 are in the calibration JSONs).

| kept | τ | new class | thickness corr | slant corr |
|---|---|---|---|---|
| 11 | 1.0 | 0.867 ± 0.047 | 0.751 ± 0.031 | 0.933 ± 0.006 |
| 11 | 0.6 | 0.871 ± 0.044 | 0.754 ± 0.033 | 0.933 ± 0.006 |
| 9 | 1.0 | 0.889 ± 0.019 | 0.736 ± 0.025 | 0.922 ± 0.007 |
| 9 | 0.6 | 0.896 ± 0.017 | 0.745 ± 0.025 | 0.926 ± 0.005 |
| 8 | 1.0 | 0.888 ± 0.045 | 0.743 ± 0.021 | 0.907 ± 0.002 |
| 8 | 0.8 | 0.899 ± 0.045 | 0.748 ± 0.023 | 0.913 ± 0.001 |
| 8 | 0.6 | 0.909 ± 0.040 | 0.747 ± 0.022 | 0.917 ± 0.002 |
| 7 | 1.0 | 0.918 ± 0.025 | 0.742 ± 0.028 | 0.886 ± 0.009 |
| 7 | 0.6 | 0.938 ± 0.023 | 0.752 ± 0.026 | 0.902 ± 0.007 |
| 6 | 1.0 | 0.960 ± 0.009 | 0.725 ± 0.022 | 0.861 ± 0.012 |
| 6 | 0.6 | 0.976 ± 0.009 | 0.752 ± 0.014 | 0.881 ± 0.008 |
| 5 | 0.6 | 0.991 ± 0.004 | 0.746 ± 0.009 | 0.834 ± 0.009 |
| 4 | 0.6 | 0.998 ± 0.002 | 0.738 ± 0.019 | 0.744 ± 0.021 |
| 3 | 0.6 | 0.999 ± 0.001 | 0.709 ± 0.027 | 0.510 ± 0.026 |
| 2 | 0.6 | 1.000 ± 0.000 | 0.670 ± 0.032 | −0.007 ± 0.007 |
| 1 | 0.6 | 0.999 ± 0.001 | 0.444 ± 0.420 | −0.004 ± 0.011 |
| 0 | 0.6 | 1.000 ± 0.000 | −0.009 ± 0.047 | −0.004 ± 0.070 |

The whole grid of every checkpoint (all knobs, per seed) is in `calibration-<model>-s<seed>.json` of Release
`baselines-v1`.

## Reading

- **Both baselines are strong.** Plausibility 0.985 (DDPM) and 0.988 (HVAE), above the 0.95 bar on every seed. The
  DDPM's I1 is close to Oracle: recall 0.861 against Oracle's 0.889.
- **The HVAE keeps style under a class swap; SDEdit does not.** At a similar new-class share (0.93 vs 0.92), the HVAE
  keeps thickness and slant at r = 0.83 / 0.90; the DDPM keeps them at r = 0.53 / 0.50. Given its class, the HVAE's
  latents carry little class: re-decoding every latent of the input under the new class already flips 87% of the
  held-out inputs (kept = 18), with thickness r = 0.76 and slant r = 0.93. Thickness sits mostly in the two global
  1 px groups (keeping only them: thickness r = 0.67, slant r ≈ 0); slant sits in the first 7 px groups (keeping 3,
  4, 6 groups: slant r = 0.51, 0.74, 0.88). SDEdit has to destroy half the signal (t* = 0.5) before the class flips:
  every point of its curve with a new-class share above 0.5 is beaten on all three numbers by some HVAE point.
- **The style handle works on the HVAE latent and only partly on the DDIM latent.** The HVAE's edits move the asked
  attribute by at least half of δ in 99% (thickness) and 98% (slant) of the cases and keep the class 99.3% of the
  time. The DDPM's linear directions in `x_T` move thickness in 66% and slant in only 22% of the cases. Its 0.989
  `keep_class` is high partly because most of its slant edits barely change the image. This is consistent with
  Diffusion Autoencoders (Preechakul et al., 2021), which add a separate semantic code because `x_T` alone is hard to
  edit.
- **Ceiling rule:** triggered for slant only (best baseline 0.897 > 0.89), not for thickness (0.826).
- **"Ordinary diffusion already does the same" (section 10):** no for the DDPM. Both baselines pass the absolute I2
  bars (new class ≥ 0.90, `keep_class` ≥ 0.95), but SDEdit keeps style at r ≈ 0.5. The HVAE, however, is already a
  strong I2 baseline. It sets the bars for 1b/1c at thickness ≥ 0.926, slant ≥ 0.949, `keep_class` ≥ 0.993.

## Failure cases and limitations

- **DDPM seed spread comes from its generation knob.** Seeds 0 and 1 reached 0.957 / 0.958 on the calibration
  check (1,000 generated images) at w = 0, just under the 0.96 target, so the rule took w = 0.5. That gives plausibility 0.997 and recall 0.84. Seed 2
  reached 0.965 at w = 0 and kept it: plausibility 0.960, recall 0.90, pairwise distance 29.1. The DDPM's I1 means
  (and its ± 0.022 / 0.035) mix the two operating points.
- **The DDPM's depth grid is coarse where the class flips.** Between t*/T = 0.4 and 0.5 the new-class share jumps
  from 0.78 (w = 3) to 0.94 (w = 1). Interpolating the curve, a finer grid might raise its correlations at the 0.92
  bar by roughly 0.05–0.1: still far below the HVAE.
- **Held-out vs test.** The new-class share is about 0.02 lower on the test set than on the held-out tail (DDPM 0.938
  → 0.916; HVAE seeds 0, 2: 0.93 → 0.91), so the 0.92 held-out target leaves about 0.01 of margin over the 0.90 bar.
  Thickness correlation is 0.04–0.07 higher on the test set for both models; slant is 0.08–0.10 higher for the
  DDPM and unchanged for the HVAE.
- **HVAE seed 1** took a different operating point (6 groups kept instead of 8): a higher new-class share (0.972)
  and a lower slant correlation (0.873). That, not training noise, is the HVAE's ± 0.037 on new class.
- **The style handle is the same for every model, by design.** A handle built for diffusion (guidance by an attribute
  regressor) could make the DDPM's style edits stronger. The one-pager fixes one handle for all step-1 models.
- **Pilots** (not results): a 1,000-step run sampled noise because the EMA had no warm-up, and the HVAE collapsed
  to the class mean (blurry digits that the judge read as "8") until the KL warm-up was added; both were found on
  train data. Both fixes are in the trained code: DDPM at commit `fd3a0a9`, HVAE at `f93f02a`; the DDPM is unaffected
  by the later HVAE-only change. One pilot did touch the test split: run 47711780857 scored the 1,500-step HVAE pilot
  with `bench.evaluate` as an end-to-end check of the evaluate job. It started after the one-pager was frozen and
  after the real HVAE run had been launched from the same commit, so nothing was chosen from it.

## Reproduce

```bash
# one (model, training seed): 1.6-4.5 h on a standard GitHub runner, writes checkpoints/weights-<model>-s<seed>.pt
uv run python -m scripts.train_model --model ddpm --seed 0
# operating points and style directions on the held-out tail -> checkpoints/local/baseline-ddpm-s0.pt
uv run python -m scripts.calibrate --model ddpm --seed 0
# the bench on that checkpoint of your own run (not pinned)
uv run python -m bench.evaluate --model models.ddpm:local0 --dataset morpho-mnist --seeds 0 1 2
# the bench on the released checkpoint: downloaded on first use, sha256-checked against models/baseline.py
uv run python -m bench.evaluate --model models.ddpm:seed0 --dataset morpho-mnist --seeds 0 1 2
# the tables above, from the JSONs attached to Release baselines-v1
uv run python -m scripts.summarize_baselines <dir with the JSONs>
```

All six runs: workflow `train-baselines` (manual dispatch), one runner job per (model, seed) for training and one
for calibration + bench: DDPM [run 47708740140](https://github.com/adetbekov/cortex-block/actions/runs/47708740140),
HVAE [run 47711731507](https://github.com/adetbekov/cortex-block/actions/runs/47711731507).

Checkpoints: Release [`baselines-v1`](https://github.com/adetbekov/cortex-block/releases/tag/baselines-v1),
`baseline-<model>-s<seed>.pt` (weights and calibration), sha256 pinned in `models/baseline.py`; the factories
`models.<model>:seed<k>` load only these. A checkpoint of your own run lives in `checkpoints/local/` and loads through
`models.<model>:local<k>`, so it can never be mistaken for, or silently replaced by, a released one. The same seed
reproduces the metrics on another machine, not bit-identical weights.
