# Bench setup check: oracle vs noise

Two reference models from `bench/reference_models.py` run through the bench to confirm the metrics separate the ceiling from the floor.
- `Oracle` — real test images of the requested class from the pool half of the test set; in the swap methods, the image of the requested class closest in (thickness, slant).
- `Noise` — uniform noise.

Command (CPU, torch 2.15.0+cpu, `judges-v1`):

```bash
uv run python -m bench.evaluate --model bench.reference_models:Oracle --dataset <dataset> --seeds 0 1 2
uv run python -m bench.evaluate --model bench.reference_models:Noise  --dataset <dataset> --seeds 0 1 2
```

Seeds 0, 1, 2; `n_per_class` = 200 (2000 generated images per seed), `n_swap` = 1000. Values are mean ± std over seeds.

## morpho-mnist

| Metric | Oracle | Noise |
|---|---|---|
| `plausibility` | 0.995 ± 0.000 | 0.100 ± 0.000 |
| `i1_recall` | 0.889 ± 0.009 | 0.000 ± 0.000 |
| `i1_pairwise_distance` | 27.129 ± 0.028 | 14.221 ± 0.081 |
| `i2_class_swap_new_class` | 0.994 ± 0.003 | 0.098 ± 0.006 |
| `i2_class_swap_thickness_corr` | 0.991 ± 0.001 | −0.015 ± 0.022 |
| `i2_class_swap_slant_corr` | 0.993 ± 0.001 | −0.033 ± 0.039 |
| `i2_style_swap_keep_class` | 0.997 ± 0.002 | 0.098 ± 0.010 |
| `i2_style_swap_thickness_changed` | 0.999 ± 0.001 | 0.515 ± 0.025 |
| `i2_style_swap_slant_changed` | 1.000 ± 0.000 | 0.679 ± 0.008 |

Wall time: Oracle 348 s, Noise 211 s for 3 seeds on a shared CPU box; morphometry dominates.

## fashion-mnist

| Metric | Oracle | Noise |
|---|---|---|
| `plausibility` | 0.933 ± 0.005 | 0.101 ± 0.003 |
| `i1_recall` | 0.855 ± 0.006 | 0.000 ± 0.000 |
| `i1_pairwise_distance` | 18.993 ± 0.113 | 8.397 ± 0.057 |
| `i2_class_swap_new_class` | 0.935 ± 0.002 | 0.117 ± 0.005 |

## cifar10

| Metric | Oracle | Noise |
|---|---|---|
| `plausibility` | 0.947 ± 0.003 | 0.100 ± 0.004 |
| `i1_recall` | 0.885 ± 0.008 | 0.000 ± 0.000 |
| `i1_pairwise_distance` | 2.846 ± 0.029 | 1.953 ± 0.033 |
| `i2_class_swap_new_class` | 0.946 ± 0.005 | 0.099 ± 0.010 |

## Reading

- Oracle ≫ Noise on plausibility and I1 on all three datasets, seed spread ≤ 0.01: the bench separates the ceiling from the floor.
- The recall ceiling at `n_per_class` = 200 is about 0.89, not 1.0: two different samples of real images, and finite k-NN balls do not cover everything. Compare models at the same `n_per_class`.
- The style-correlation ceiling under essence swap is 0.99. The 9.3 threshold "above both baselines by 0.1" cannot be met if either baseline exceeds 0.89; keep that in mind for step 1.
- `i2_style_swap_*_changed` is 0.5–0.7 for noise: it is a "style moved" control, not a success metric; read it only together with `i2_style_swap_keep_class`.
- Noise has a lower pairwise distance than Oracle (the judge maps noise into a small region), but diversity without plausibility means nothing on its own.
