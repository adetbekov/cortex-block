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
and cosine decay, EMA of the weights with decay min(0.999, (1 + step) / (10 + step)). Gradient-norm clipping: 1 (DDPM); 200 with updates skipped above 400
(HVAE, as in VDVAE). Images 55,000–59,999 (the held-out tail) only fit the operating points and the style
directions (`scripts/calibrate.py`).

## Reproduce

```bash
# one (model, training seed); ~2.5-4.5 h on a standard GitHub runner, writes checkpoints/weights-<model>-s<seed>.pt
uv run python -m scripts.train_model --model ddpm --seed 0
# operating points and style directions on the held-out tail -> checkpoints/baseline-ddpm-s0.pt
uv run python -m scripts.calibrate --model ddpm --seed 0
# the bench (without the two commands above, the factory downloads the released checkpoint, sha256-checked)
uv run python -m bench.evaluate --model models.ddpm:seed0 --dataset morpho-mnist --seeds 0 1 2
```

All six runs: workflow `train-baselines` (manual dispatch), one runner job per (model, seed) for training and one
for calibration + bench.
