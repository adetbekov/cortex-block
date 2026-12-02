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

Step 0 — the imagination bench (MLflow, fixed seeds, judge classifiers, an I1/I2 script on Morpho-MNIST / Fashion-MNIST / CIFAR-10, a review of 2025–2026 work).

Full plan, theses, failure criteria and reading list: [docs/plan.md](docs/plan.md).

A negative result is written up as thoroughly as a positive one.

## License

MIT
