# Step 1.2: abstraction-inversion models 1a / 1b / 1c on Morpho-MNIST

The three variants of section 9.3 of `docs/plan.md` and one ablation, trained under the frozen step-1 budget and scored by
the imagination bench next to the two baselines of step 1.1 (`docs/step1-baselines.md`). Budget, rules and thresholds:
`docs/onepagers/step1.md`, frozen before any of these models was trained. The only addition, the ablation and how the
1c essence row is measured, went in before the first run (commit `1b8bb5e`).

**Verdict: the section 3 thesis is refuted on Morpho-MNIST.** Under the 9.3 failure criterion, neither 1b nor 1c
passes I2, and neither is at least as good as either baseline on both I1 keys. Neither even reaches the plausibility
precondition: 1b scores 0.966 and 1c 0.825, against a bar of 0.968.

## Models

| | 1a, hand-crafted ladder | 1b, learned ladder, label on top | 1c, learned ladder, no labels | ablation: 1c, one level |
|---|---|---|---|---|
| Code | `models/ladder_handcrafted.py` | `models/ladder_label.py` | `models/ladder_free.py` | `models/ladder_flat.py` |
| Parameters | 2,590,689 | 2,526,673 | 2,526,673 | 2,490,977 |
| Forward process (abstraction) | blur by heat dissipation, σ 0.5 → 20 px; its far end is a downscale to about 2×2 px; then contrast fades to the MNIST mean; 50 levels | the bottom-up encoder of the HVAE baseline (28 → 14 → 7 → 1 px), with a learned 7×7 pooling into 1 px | same as 1b | same as 1b |
| Essence `z_T` | the class (the top level is one constant image) | 16 numbers at 1 px; prior N(e_y, I) with fixed class codes e_y | 16 numbers at 1 px; prior N(0, I); no label read in training | same as 1c |
| Reverse process | the DDPM's UNet predicts x from (level, class); the next level gets fresh noise, δ = 0.0125 (Cold Diffusion with noise, as in IHDM) | the HVAE's top-down ladder of 18 latent groups below `z_T`; `z_T` enters every resolution | same as 1b | 45 deterministic residual blocks below `z_T` |
| Loss | MSE of the predicted x | negative ELBO; for 25% of the images every group below `z_T` comes from the prior (nested dropout) | same as 1b | negative ELBO |
| How a class becomes an essence | the label | Gaussian of the held-out-tail essences of the class | same as 1b | same as 1b |
| `swap_class` | abstract the input to level k*, unfold under the new class | essence arithmetic: `z_T` + α (class mean of the new class − class mean of the old one); the next `keep` groups keep the input's posterior means, the rest is redrawn | same as 1b | same as 1b (nothing to keep) |
| `swap_style` (the one-pager's handle) | on the noise of every reverse step that unfolds this very image (teacher-forced, the analogue of DDIM inversion) | on the posterior means of every group, as for the HVAE | same as 1b | on `z_T` |

The training is the same as for the baselines: 10,000 AdamW steps at batch 128 on MNIST train images 0–54,999. The
learning rate is 5e-4 with 500 warm-up steps and cosine decay, with an EMA warm-up. 1a uses the DDPM's settings (it
shares the UNet); 1b, 1c and the ablation use the HVAE's: gradient clipping at 200, skipping above 400 (no update was
skipped), and a KL warm-up over the first 20% of the steps. Operating points and style directions are fitted on the
held-out tail, images 55,000–59,999 (`scripts/calibrate.py`).

FlexTok, Semanticist and CoFi-UCGen (`docs/related-work-2025-2026.md`) already learn ordered codes and unfold them with
a stochastic decoder. 1c is not a new mechanism: what was tested is the thesis, with the bench.

## How the design got here

Four pilots ran before the full runs. All of them trained on the train split and were read only on the held-out tail
or on generated images, never on the bench test data.

| Pilot | Change | `z_T` probe on the tail, 1b / 1c | What it showed |
|---|---|---|---|
| 1 (2,000 steps) | first design: learned class codes for 1b, N(0, I) for 1c; `z_T` reached the decoder only at 1 px | 0.50 / 0.44 | **`z_T` empty.** The 7 px groups held everything, 1b's learned class codes drifted together, and the ablation's latent collapsed (4.4 nats). **1a fine** (judge accuracy 0.92 at 2k steps), but guidance broke its chain, so its predictions are now clipped to [0, 1] |
| 2 (2,000) | free bits on `z_T` (1 nat per dimension); fixed codes for 1b | 0.34 / 0.31 | **`z_T` took exactly its free 15 nats, but as noise.** Free bits are averaged over the batch, so they also made 1b's class tie free of cost |
| 3 (2,000) | `z_T` added at every resolution; nested dropout below `z_T`; no free bits | 0.48 / — | **Still collapsed.** A local trace found the cause: the posterior means of `z_T` were identical for every image, because the 1 px level averaged the 7 px map and so lost where the strokes are |
| 4 (10k schedule, stopped at 2k) | a learned 7×7 pooling into 1 px | not read | **Superseded:** it ran next to the full runs as insurance, and they finished first |

A 2,000-step pilot also squeezes the warm-up, so the KL weight rises five times faster: 0.375 at step 150, against
0.075 in the real 10k-step schedule. In a trace with the real schedule, the channel into `z_T` opens at about step 150.
The short pilots therefore overstated the collapse, and `--stop` (`scripts/train_model.py`) now runs a pilot on the real
schedule. The final 1b, 1c and ablation are the design of pilot 4 (commit `1091e47`); 1a is commit `3aa73de`.

## Results

Bench defaults (`n_per_class` 200, `n_swap` 1000, bench seeds 0 1 2), judge `judges-v1`. Each column is the mean ±
std over training seeds 0, 1, 2. ✅ / ❌ mark the frozen thresholds of the one-pager, computed from the unrounded
baseline means (`scripts/summarize_step1.py`).

| Metric | threshold | DDPM | HVAE | 1a | 1b | 1c | ablation |
|---|---|---|---|---|---|---|---|
| `plausibility` | ≥ 0.968 | 0.985 ± 0.022 | 0.988 ± 0.001 | 0.988 ± 0.004 ✅ | 0.966 ± 0.005 ❌ | 0.825 ± 0.045 ❌ | 0.976 ± 0.006 ✅ |
| `i1_recall` | ≥ 0.861 | 0.861 ± 0.035 | 0.793 ± 0.009 | 0.667 ± 0.014 ❌ | 0.357 ± 0.039 ❌ | 0.049 ± 0.011 ❌ | 0.197 ± 0.039 ❌ |
| `i1_pairwise_distance` | ≥ 26.510 | 26.510 ± 2.232 | 25.513 ± 0.110 | 24.835 ± 0.413 ❌ | 21.615 ± 1.112 ❌ | 17.383 ± 0.274 ❌ | 17.838 ± 1.445 ❌ |
| `i2_class_swap_new_class` | ≥ 0.900 | 0.916 ± 0.003 | 0.930 ± 0.037 | 0.934 ± 0.012 ✅ | 0.883 ± 0.016 ❌ | 0.622 ± 0.056 ❌ | 0.779 ± 0.010 ❌ |
| `i2_class_swap_thickness_corr` | ≥ 0.926 | 0.535 ± 0.006 | 0.826 ± 0.006 | 0.439 ± 0.054 ❌ | 0.735 ± 0.035 ❌ | 0.577 ± 0.273 ❌ | 0.602 ± 0.052 ❌ |
| `i2_class_swap_slant_corr` | ≥ 0.949 | 0.497 ± 0.004 | 0.897 ± 0.021 | -0.001 ± 0.007 ❌ | 0.605 ± 0.127 ❌ | 0.759 ± 0.009 ❌ | 0.813 ± 0.003 ❌ |
| `i2_style_swap_thickness_changed` | ≥ 0.606 | 0.656 ± 0.114 | 0.990 ± 0.002 | 0.923 ± 0.005 ✅ | 0.986 ± 0.009 ✅ | 0.942 ± 0.036 ✅ | 0.926 ± 0.019 ✅ |
| `i2_style_swap_slant_changed` | ≥ 0.168 | 0.218 ± 0.055 | 0.976 ± 0.014 | 0.966 ± 0.010 ✅ | 0.997 ± 0.002 ✅ | 0.996 ± 0.003 ✅ | 0.987 ± 0.001 ✅ |
| `i2_style_swap_keep_class` | ≥ 0.993 | 0.989 ± 0.001 | 0.993 ± 0.001 | 0.939 ± 0.001 ❌ | 0.977 ± 0.001 ❌ | 0.949 ± 0.016 ❌ | 0.907 ± 0.016 ❌ |
| linear probe on `z_T` | ≥ 0.90 | — | — | — | 0.954 | 0.817 | 0.924 |
| different `z_T` of a class: distance / real | ≥ 0.50 | — | — | — | 0.78 | 0.65 | 0.66 |
| one fixed `z_T`: distance among 20 unfoldings | — | — | — | — | 2.66 | 1.05 | 0.00 |
| network evaluations per sample | ≤ 100 | 100/100/50 | 1/1/1 | 50/50/50 | 1/1/1 | 1/1/1 | 1/1/1 |


The essence rows apply to 1c only (9.3). 1b and the ablation are shown for comparison.
- Probe: logistic regression on `z_T`, fitted on the held-out tail and scored on the test reference half.
- Distance / real: the mean judge-feature distance between images of 50 essences of a class, each unfolded with every
  lower level at its prior mean, divided by that of 200 real test images of the class.
- One fixed `z_T`: the same distance among 20 unfoldings of a single essence.

1c fails the probe (0.817 < 0.90), and with it the row. Different essences of one class do give different images
(0.65 ≥ 0.50), but one essence gives almost the same image every time (1.05, against 17.6 across essences).

Per training seed (the baselines' are in `docs/step1-baselines.md`):

| | 1a s0 | 1a s1 | 1a s2 | 1b s0 | 1b s1 | 1b s2 | 1c s0 | 1c s1 | 1c s2 | ablation s0 | ablation s1 | ablation s2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `plausibility` | 0.987 | 0.984 | 0.992 | 0.971 | 0.962 | 0.965 | 0.796 | 0.802 | 0.877 | 0.974 | 0.983 | 0.971 |
| `i1_recall` | 0.654 | 0.665 | 0.681 | 0.320 | 0.398 | 0.351 | 0.045 | 0.041 | 0.061 | 0.217 | 0.152 | 0.221 |
| `i1_pairwise_distance` | 24.910 | 25.207 | 24.390 | 20.439 | 22.651 | 21.756 | 17.618 | 17.083 | 17.450 | 18.241 | 16.235 | 19.039 |
| `i2_class_swap_new_class` | 0.930 | 0.924 | 0.948 | 0.871 | 0.901 | 0.878 | 0.592 | 0.587 | 0.686 | 0.776 | 0.770 | 0.790 |
| `i2_class_swap_thickness_corr` | 0.450 | 0.381 | 0.486 | 0.729 | 0.704 | 0.773 | 0.274 | 0.654 | 0.803 | 0.580 | 0.662 | 0.565 |
| `i2_class_swap_slant_corr` | 0.001 | 0.004 | -0.009 | 0.624 | 0.470 | 0.722 | 0.749 | 0.763 | 0.766 | 0.812 | 0.810 | 0.816 |
| `i2_style_swap_thickness_changed` | 0.921 | 0.929 | 0.919 | 0.987 | 0.995 | 0.977 | 0.903 | 0.947 | 0.975 | 0.914 | 0.915 | 0.948 |
| `i2_style_swap_slant_changed` | 0.955 | 0.967 | 0.976 | 0.999 | 0.999 | 0.995 | 0.993 | 0.997 | 0.999 | 0.987 | 0.986 | 0.989 |
| `i2_style_swap_keep_class` | 0.939 | 0.940 | 0.939 | 0.978 | 0.976 | 0.977 | 0.931 | 0.955 | 0.961 | 0.906 | 0.924 | 0.893 |
| generate knob (w for 1a, τ otherwise) | 0.0 | 0.0 | 0.0 | 0.8 | 0.9 | 0.9 | 0.6 | 0.6 | 0.6 | 0.7 | 0.6 | 0.7 |
| swap operating point (depth, knob) | 0.8, 0.0 | 0.8, 0.0 | 0.8, 0.0 | 8, 1.5 | 8, 1.5 | 0, 1.0 | 0, 1.0 | 3, 1.0 | 3, 1.0 | 0, 1.0 | 0, 1.0 | 0, 1.0 |
| training wall time, h | 1.88 | 2.63 | 1.54 | 4.97 | 2.99 | 4.81 | 2.54 | 4.77 | 3.64 | 3.75 | 2.22 | 3.22 |

## Class-swap trade-off on the held-out tail

The operating-point grids of `scripts/calibrate.py`: 500 held-out-tail images, each with a random new class; mean ±
std over training seeds. The rule takes the highest mean correlation among the points whose new-class share is
≥ 0.92, and the highest new-class share if none reaches it. Every point of every seed is in `calibration-<model>-s<k>.json`
of Release `step1-v1`.

1a: depth k*/K of the abstraction × guidance w (w > 0 shown only where it changes the picture).

| k*/K | w | new class | thickness corr | slant corr |
|---|---|---|---|---|
| 0.2 | 0 | 0.000 ± 0.000 | 0.969 ± 0.013 | 0.998 ± 0.000 |
| 0.3 | 0 | 0.013 ± 0.002 | 0.932 ± 0.018 | 0.988 ± 0.005 |
| 0.4 | 0 | 0.136 ± 0.008 | 0.785 ± 0.029 | 0.964 ± 0.007 |
| 0.45 | 0 | 0.273 ± 0.025 | 0.693 ± 0.022 | 0.959 ± 0.005 |
| 0.5 | 0 | 0.622 ± 0.039 | 0.568 ± 0.061 | 0.934 ± 0.012 |
| 0.5 | 1 | 0.740 ± 0.026 | 0.492 ± 0.114 | 0.892 ± 0.023 |
| 0.6 | 0 | 0.905 ± 0.012 | 0.487 ± 0.051 | 0.771 ± 0.013 |
| 0.6 | 1 | 0.863 ± 0.047 | 0.405 ± 0.090 | 0.667 ± 0.050 |
| **0.8** | **0** | **0.946 ± 0.023** | **0.402 ± 0.055** | **−0.026 ± 0.029** |
| 1.0 | 0 | 0.985 ± 0.004 | −0.012 ± 0.033 | 0.037 ± 0.007 |

1b: groups kept below `z_T` × α, the step along the class-mean difference. The other `keep` values lie within these
rows; α = 2 is worse on every number.

| keep | α | new class | thickness corr | slant corr |
|---|---|---|---|---|
| 17 | 1.0 | 0.878 ± 0.009 | 0.740 ± 0.029 | 0.750 ± 0.036 |
| 17 | 1.5 | 0.907 ± 0.012 | 0.603 ± 0.063 | 0.518 ± 0.082 |
| 8 | 1.0 | 0.874 ± 0.012 | 0.736 ± 0.033 | 0.747 ± 0.036 |
| **8** | **1.5** | **0.911 ± 0.014** | **0.609 ± 0.076** | **0.516 ± 0.083** |
| 4 | 1.0 | 0.885 ± 0.008 | 0.744 ± 0.037 | 0.725 ± 0.030 |
| 0 | 1.0 | 0.888 ± 0.013 | 0.736 ± 0.030 | 0.725 ± 0.033 |
| 0 | 1.5 | 0.901 ± 0.009 | 0.597 ± 0.082 | 0.492 ± 0.078 |

1c: the same grid. No point reaches 0.92; the rule took the highest new-class share.

| keep | α | new class | thickness corr | slant corr |
|---|---|---|---|---|
| 17 | 1.0 | 0.565 ± 0.091 | 0.666 ± 0.090 | 0.798 ± 0.019 |
| 8 | 1.0 | 0.565 ± 0.096 | 0.673 ± 0.075 | 0.795 ± 0.018 |
| 4 | 1.0 | 0.643 ± 0.046 | 0.641 ± 0.088 | 0.753 ± 0.027 |
| **3** | **1.0** | **0.650 ± 0.046** | **0.631 ± 0.107** | **0.739 ± 0.019** |
| 0 | 1.0 | 0.647 ± 0.049 | 0.338 ± 0.231 | 0.749 ± 0.019 |
| 0 | 1.5 | 0.455 ± 0.046 | 0.268 ± 0.219 | 0.542 ± 0.029 |

Ablation: α only (there is nothing below `z_T` to keep).

| α | new class | thickness corr | slant corr |
|---|---|---|---|
| **1.0** | **0.796 ± 0.018** | **0.536 ± 0.034** | **0.788 ± 0.017** |
| 1.5 | 0.759 ± 0.039 | 0.375 ± 0.045 | 0.612 ± 0.028 |
| 2.0 | 0.626 ± 0.059 | 0.262 ± 0.068 | 0.420 ± 0.044 |

Bold: the point most seeds used. 1b seed 2 used keep 0, α = 1.0; 1c seed 0 used keep 0.

## By eye

Each grid comes from `scripts/grids.py` on the seed-0 checkpoint:
- rows 1–10: `generate`, one row per class;
- rows 11–12: class swap, input above output, new class = input class + 1;
- rows 13–16: thickness, then slant style swap, inputs above outputs.

| DDPM | HVAE | 1a | 1b | 1c | ablation |
|---|---|---|---|---|---|
| ![](img/step1/ddpm.png) | ![](img/step1/hvae.png) | ![](img/step1/ladder_handcrafted.png) | ![](img/step1/ladder_label.png) | ![](img/step1/ladder_free.png) | ![](img/step1/ladder_flat.png) |

Essence grids from `scripts/essence.py`. Each row is one essence `z_T`: first unfolded with every lower level at its
prior mean, then 8 times at the generation temperature. There are 3 essences per class.

| 1b | 1c | ablation |
|---|---|---|
| ![](img/step1/ladder_label-essence.png) | ![](img/step1/ladder_free-essence.png) | ![](img/step1/ladder_flat-essence.png) |

## Reading

- **Refuted (9.3).** Neither 1b nor 1c passes plausibility, I1 or I2.
  - On I1 both are far below the weaker baseline: recall 0.357 and 0.049, against the HVAE's 0.793.
  - On I2 neither reaches the 0.90 new-class bar or the style bars.
  - Inverting a learned abstraction, as built here, imagines worse than both same-size baselines.
- **1b, label on top: the closest to the bars, still below the HVAE on every bench row except the controls.**
  - Plausibility is 0.966: one seed passes at 0.971, the mean misses by 0.002.
  - Its class swap moves the essence along the class-mean difference. At α = 1 the class flips in only 87–89% of the
    held-out inputs. α = 1.5 reaches 0.90–0.91, but thickness and slant correlations fall to 0.60 / 0.52.
  - The trade-off is flat over `keep`: the groups below `z_T` hardly matter in a swap. Style rides in `z_T`'s offset
    from its class mean, and only partly.
- **1c, no labels: the essence holds the class only partly.**
  - The probe reads 0.817, under the 0.90 bar. An essence drawn for a class unfolds into another digit 17% of the time
    (plausibility 0.825), and essence arithmetic flips at most 65% of the inputs.
  - Different essences of a class do differ (0.65 of the real spread). One essence, however, unfolds into almost the
    same image every time, which is why I1 recall is 0.05.
- **Why the learned ladders have no diversity.**
  - Nested dropout trains the decoder to rebuild an image from `z_T` alone, with every lower level a draw from its
    prior. The decoder learns to ignore those draws, so the levels below `z_T` stop adding variety.
  - Without nested dropout, `z_T` stayed empty (pilots 1–3), the class lived in the 7 px groups, and generating a class
    gave chance-level digits.
  - Section 10 names two risks: "the essence degenerates into the class label" and "the learned ladder degenerates
    into ordinary compression". In this architecture they are the two ends of one knob, and no setting tried here
    escaped both.
- **The ablation contradicts the one-pager's expectation.** 1c collapsed to one level is better than 1c on:
  - plausibility: 0.976 vs 0.825;
  - I1 recall: 0.20 vs 0.05;
  - new-class share: 0.78 vs 0.62;
  - slant correlation: 0.81 vs 0.76.

  It is equal on pairwise distance (17.8 vs 17.4) and within one std on thickness. The one-pager expected it below
  1c on I1 and I2. Here the ladder under the essence did not help.
- **1a, hand-crafted (the setup check): plausible and the most diverse variant, but it destroys style before essence.**
  - Plausibility is 0.988 and recall 0.667, with 50 network evaluations per sample against the DDPM's 100.
  - The class flips only when the blur has erased the slant. At depth 0.6 (σ ≈ 14 px) the held-out new-class share is
    0.905 with slant r 0.77. The rule needs 0.92, so it lands at 0.8, where slant r ≈ 0. That is the opposite order of
    what I2 needs.
  - The style handle on its reverse-step noise moves the attribute in 92% (thickness) and 97% (slant) of edits, but
    loses the class in 6%.
- **Baselines.** The DDPM is still the I1 reference and the HVAE the I2 reference. The section 10 risk "ordinary
  diffusion already does the same" does not even arise: every abstraction-inversion variant is below both baselines.

## Failure cases and limitations

- **One family of learned ladder.** 1b and 1c are the HVAE's VDVAE-like ladder with an essence on top. Ordered tokens
  with a diffusion decoder (FlexTok, Semanticist) or CoFi-UCGen's coarse code were not tried in this issue. The verdict
  is about these implementations at this budget, not about every way to learn an abstraction.
- **The essence needed three design changes.** The pooling, the skip connections and the nested dropout were all found
  in pilots read on the held-out tail, before the test set was scored. A design built for the essence from the start
  might do better. The pilots also showed that the essence stays empty without explicit pressure, which is a result in
  itself.
- **The objective is not the HVAE's plain ELBO.** For 25% of the images, the 1b / 1c / ablation loss draws every group
  below `z_T` from its prior. Both kinds of image still get a proper evidence lower bound.
- **The operating-point rule cuts 1c's diversity.** No temperature reached the 0.96 calibration target (0.66 at τ = 1,
  0.79 at τ = 0.6), so the rule took the most plausible, τ = 0.6, which also narrows the samples. At τ = 1, 1c would be
  more diverse and even less plausible.
- **Short pilots mislead VAEs.** A run with fewer `--steps` squeezes the KL warm-up; `--stop` now pilots the real
  schedule. Pilot 3's conclusion was partly this artefact, partly the pooling.
- **Small budget, shared by all.** 10,000 steps × batch 128 on CPU is small for a VAE ladder. Every model had it.
- **The 1a sampler changed after pilot 1.** Its prediction is clipped to [0, 1] at each reverse step, which changes
  sampling only. Guidance still hurts it, so the rule kept w = 0 for every seed.

## Cost

| | 1a | 1b | 1c | ablation |
|---|---|---|---|---|
| Parameters | 2,590,689 | 2,526,673 | 2,526,673 | 2,490,977 |
| Optimizer steps × batch | 10,000 × 128 | 10,000 × 128 | 10,000 × 128 | 10,000 × 128 |
| Training wall time, standard runner (s0 / s1 / s2) | 1.88 / 2.63 / 1.54 h | 4.97 / 2.99 / 4.81 h | 2.54 / 4.77 / 3.64 h | 3.75 / 2.22 / 3.22 h |
| Network evaluations per generated sample | 50 (w = 0) | 1 top-down pass | 1 | 1 |
| Network evaluations per `swap_class` | 40 (from level 40 of 50) | 1 encoder + 2 top-down passes | same | same |
| Network evaluations per `swap_style` | 99 (49 inversion + 50 unfolding steps) | 1 encoder + 2 top-down passes | same | same |
| Calibration wall time (s0 / s1 / s2) | 66 / 37 / 67 min | 13 / 10 / 11 min | 10 / 10 / 10 min | 1 / 1 / 2 min |
| Bench wall time, 3 bench seeds | 59 / 32 / 57 min | 3 / 2 / 3 min | 2 / 2 / 2 min | 2 / 3 / 3 min |

The "Cost" row of 9.3 (≤ 100 network evaluations per sample) passes for every variant, but it counts only at equal
quality. Only 1a has it: 50 evaluations at plausibility 0.988, against the DDPM's 100 at 0.985.

The whole issue used 55.7 runner-hours (budget about 60), $0:

| Item | Runner-hours |
|---|---|
| Pilots | 9.0 |
| 1a full runs | 11.6 |
| 1b / 1c / ablation full runs | 35.1 |

## The second point of 9.3 (CIFAR-10)

9.3 sends a refuted thesis to the next candidate of section 4.3, so the recommendation is **not to run the
abstraction-inversion variants on CIFAR-10**. If the second point is wanted anyway, to check that the negative carries
over to harder data, the variant is **1b**, the strongest learned one, run next to both baselines (3 models × 3 seeds).

| Compute | Time | Money |
|---|---|---|
| Free runners (CPU) | The 10k-step budget fits a job (32×32×3 costs about 1.5–2× an MNIST step), but no model draws CIFAR-10 images a judge reads at 10k steps. A meaningful ~100k steps is about 40–55 h per run, so about 400–500 runner-hours with checkpoints chained across 6 h jobs: about a week | $0 |
| One rented L4 / A10-class GPU (~$0.5–0.8 per hour) | About 1–2 h per 100k-step run, so 15–20 GPU-hours with calibration and bench: about a day | about $10–20 |

Paid compute needs a decision from Yeldos.

## Reproduce

```bash
# one (model, training seed), 1.5–5 h on a standard runner -> checkpoints/weights-<model>-s<seed>.pt
uv run python -m scripts.train_model --model ladder_free --seed 0
# a pilot of the real schedule, stopped early
uv run python -m scripts.train_model --model ladder_free --seed 0 --stop 2000
# operating points, essence Gaussians and style directions on the held-out tail -> checkpoints/local/ladder_free-s0.pt
uv run python -m scripts.calibrate --model ladder_free --seed 0
# the bench, the essence row and the grid on that checkpoint
uv run python -m bench.evaluate --model models.ladder_free:local0 --dataset morpho-mnist --seeds 0 1 2
uv run python -m scripts.essence --model models.ladder_free:local0
uv run python -m scripts.grids --model models.ladder_free:local0 --out grid.png
# the released checkpoints, sha256-pinned in models/baseline.py
uv run python -m bench.evaluate --model models.ladder_free:seed0 --dataset morpho-mnist --seeds 0 1 2
# every table on this page and the verdict, from the JSONs of Releases baselines-v1 and step1-v1
uv run python -m scripts.summarize_step1 <dir with the JSONs>
```

Model names: `ladder_handcrafted` (1a), `ladder_label` (1b), `ladder_free` (1c), `ladder_flat` (ablation). All 12 runs
went through the `train-baselines` workflow (manual dispatch), one runner job per (model, seed) for training and one
for calibration, bench, essence and grid:
- 1a: [run 47778941320](https://github.com/adetbekov/cortex-block/actions/runs/47778941320), commit `3aa73de`;
- 1b, 1c and the ablation: [run 47804522730](https://github.com/adetbekov/cortex-block/actions/runs/47804522730),
  commit `1091e47`.

Checkpoints, JSONs and images are in Release [`step1-v1`](https://github.com/adetbekov/cortex-block/releases/tag/step1-v1).
