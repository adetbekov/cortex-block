# Imagination bench (step 0)

One script scores plausibility, I1 and I2 the same way for any generative model (`docs/plan.md`, 9.2–9.3).

```bash
uv sync
uv run python -m bench.evaluate --model bench.reference_models:Oracle --dataset morpho-mnist --seeds 0 1 2
uv run pytest
```

Output: `results/<dataset>__<model>.json` (mean ± std over seeds plus every seed's value) and an MLflow run
(`./mlruns`, experiment `imagination-bench`). To browse: `MLFLOW_ALLOW_FILE_STORE=true uvx mlflow ui --backend-store-uri ./mlruns`.
Datasets and judge checkpoints download on first use into `data/` and `checkpoints/` (both gitignored).

## Model protocol

A model is an object with three methods (`bench/protocol.py`). `--model module:factory`, where `factory(dataset: str)` returns the model;
`dataset` is one of `morpho-mnist`, `fashion-mnist`, `cifar10`.

| Method | Input | Output | Scored by |
|---|---|---|---|
| `generate(labels, generator)` | `labels`: long `[N]`, class id = essence | `[N, C, H, W]` | plausibility, I1 |
| `swap_class(images, labels, new_labels, generator)` | real test images, their classes, a new class for each | `[N, C, H, W]` | I2: new essence, same style |
| `swap_style(images, labels, attribute, delta, generator)` | `attribute` is `"thickness"` (px) or `"slant"` (rad); `delta`: float `[N]` | `[N, C, H, W]` | I2: new style, same essence (`morpho-mnist` only) |

Conventions:
- images are float in `[0, 1]`, shape `(1, 28, 28)` for MNIST / Fashion-MNIST and `(3, 32, 32)` for CIFAR-10; the bench moves outputs to CPU and clamps to `[0, 1]`; a wrong shape is an error;
- repeated labels in `generate` must give different images — that is I1;
- take randomness from `generator` (the bench also calls `torch.manual_seed(seed)` for the global RNG);
- call sizes: up to `10 × n_per_class` (default 2000) images in `generate`, up to `n_swap` (1000) in the swap methods; batch inside the model;
- `delta` in `swap_style` is 1 test-set std of the attribute, pointing toward the other side of the median (thin strokes get thicker, thick ones thinner), in Morpho-MNIST units.

How a model turns a class into its essence `z_T` (a label, an embedding, an encoding of a real image of that class) is up to the model; the bench only asks "essence = class".

## Metrics

JSON keys and the thresholds from the 9.3 table. Absolute thresholds are checked in the JSON (`thresholds`); the relative ones are checked against baselines in step 1.

| Key | What it computes | Success threshold (9.3) |
|---|---|---|
| `plausibility` | judge accuracy on `generate` outputs | ≥ best baseline − 0.02 |
| `i1_recall` | improved recall (Kynkäänniemi et al., 2019, k = 3) in judge features, per class, averaged | ≥ best baseline |
| `i1_pairwise_distance` | mean pairwise L2 in judge features within one class, averaged over classes | ≥ best baseline |
| `i2_class_swap_new_class` | share of `swap_class` outputs the judge reads as the new class | ≥ 0.90 |
| `i2_class_swap_thickness_corr`, `i2_class_swap_slant_corr` | Pearson r of thickness / slant between `swap_class` input and output | above both baselines by ≥ 0.1 |
| `i2_style_swap_keep_class` | share of `swap_style` outputs the judge still reads as the original class | ≥ 0.95 and not below the baselines |
| `i2_style_swap_thickness_changed`, `i2_style_swap_slant_changed` | check that the style really moved: share of outputs where the attribute moved the requested way by at least half of `delta` | — (a control, not a threshold) |

Style metrics exist only on `morpho-mnist`. `fashion-mnist` and `cifar10` get plausibility, I1 and `i2_class_swap_new_class` (the second point in 9.3).
"Judge features" = the penultimate layer (`Judge.features`).

## Data and splits

- Each test set is split in half: even indices are the reference (real side of recall, inputs to the swap methods), odd indices are the pool (Oracle's source). The split is fixed and does not depend on the seed.
- The seed picks the real images for recall, the swap inputs and the new classes, and is passed to the model as `generator`.
- Morpho-MNIST: morphometrics (area, length, thickness, slant, width, height) come from [dccastro/Morpho-MNIST](https://github.com/dccastro/Morpho-MNIST) (MIT, git dependency pinned to a commit), computed on the MNIST test set and cached in `data/morpho-mnist-test.npy`. An unmeasurable image (empty, flat) gives NaN and is left out of the correlation.

## Judges

Frozen classifiers, assets of release [`judges-v1`](https://github.com/adetbekov/cortex-block/releases/tag/judges-v1); sha256 pinned in `bench/judges.py`, the bench fails on a mismatch.

| Dataset | Architecture | Test acc | Source |
|---|---|---|---|
| MNIST | 4 conv + BN, 128-d features | 0.9953 | `uv run python -m scripts.train_judge --dataset mnist --seed 0` |
| Fashion-MNIST | same | 0.9370 | `uv run python -m scripts.train_judge --dataset fashion-mnist --seed 0` |
| CIFAR-10 | ResNet-56, 64-d features | 0.9437 | pretrained checkpoint from [chenyaofo/pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models) (BSD-3-Clause); the network code is vendored in `bench/cifar_resnet.py` with its license; `--dataset cifar10` downloads and converts it |

Reproducibility: the same seed on another machine gives the same accuracy, not the same bits (summation order depends on thread count and SIMD). MNIST, `--seed 0`: 0.9953 on the dev box (5 threads), 0.9963 on a GitHub runner (AMD EPYC, 2 threads). The Fashion-MNIST judge was trained on a GitHub runner ([run](https://github.com/adetbekov/cortex-block/actions/runs/46966541774)). That is why the bench checks sha256 instead of retraining judges.

## Setup check

Two reference models in `bench/reference_models.py`:
- `Oracle` — real test images of the requested class from the pool; in the swap methods, the image of the requested class closest to the requested style (thickness, slant). The ceiling.
- `Noise` — uniform noise. The floor.

The oracle vs noise table is in `docs/setup-check.md`.

## Limitations

- Recall and pairwise distance depend on the judge's feature space; compare models only under the same judge (sha256 is in the JSON).
- High pairwise distance without plausibility means nothing (noise): read I1 together with `plausibility` and `i1_recall`.
- "Essence is not a label" for 1c (linear probe on `z_T`) and "cost in generation steps" need access inside the model; they belong to step 1, not here.
- MLflow 3.x keeps the file store in maintenance mode; the bench sets `MLFLOW_ALLOW_FILE_STORE=true` itself. To migrate: `mlflow migrate-filestore`.
