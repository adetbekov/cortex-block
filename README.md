# cortex-block

A research project about imagination in neural networks: can a small model imagine, not just recognise and repeat patterns.

**Working hypothesis:** imagination is inverting abstraction. The forward process removes details down to the essence; the reverse process unfolds specifics from the essence, slightly different each time.

**Central thesis:** a model trained to invert a learned abstraction imagines better (on I1 and I2) than a conditional diffusion model and a hierarchical VAE of the same size.

## Imagination bench

| | Ability |
|---|---|
| I1 | Unfold many different plausible variants from one essence |
| I2 | Change one property without breaking the rest |
| I3 | Answer "what if" with consistent consequences |
| I4 | One essence unfolds into different modalities |

## Status

Step 0 — the imagination bench: judge classifiers, an I1/I2 script on Morpho-MNIST / Fashion-MNIST / CIFAR-10, MLflow, fixed seeds.

```bash
uv sync
uv run python -m bench.evaluate --model bench.reference_models:Oracle --dataset morpho-mnist --seeds 0 1 2
uv run pytest
```

- Model protocol, metrics, judges: [bench/README.md](bench/README.md)
- Setup check (oracle vs noise): [docs/setup-check.md](docs/setup-check.md)
- Experiment one-pager template: [docs/onepager-template.md](docs/onepager-template.md)
- Recent work 2025–2026: [docs/related-work-2025-2026.md](docs/related-work-2025-2026.md)

Step 1.1 — two same-budget baselines (conditional DDPM, VDVAE-like hierarchical VAE) and the frozen step-1 one-pager.

```bash
uv run python -m bench.evaluate --model models.ddpm:seed0 --dataset morpho-mnist --seeds 0 1 2
```

- Step-1 one-pager (budget, rules, thresholds): [docs/onepagers/step1.md](docs/onepagers/step1.md)
- Baselines, results, reproduction: [docs/step1-baselines.md](docs/step1-baselines.md)

Step 1.2: variants 1a (hand-crafted ladder), 1b (learned ladder, label on top), 1c (learned ladder, no labels) and an
ablation, at the same budget. **Verdict: the section 3 thesis is refuted on Morpho-MNIST.** Neither 1b nor 1c reaches
the baselines on I1 or I2.

```bash
uv run python -m bench.evaluate --model models.ladder_free:seed0 --dataset morpho-mnist --seeds 0 1 2
```

- Results, reading, failure cases, reproduction: [docs/step1-models.md](docs/step1-models.md)

Full plan, theses, failure criteria and reading list: [docs/plan.md](docs/plan.md).

A negative result is written up as thoroughly as a positive one.

## License

MIT
