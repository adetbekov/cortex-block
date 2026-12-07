"""A PNG grid of one model for the by-eye check (docs/plan.md, 9.1), from the protocol calls the bench makes:
- rows 1-10: `generate`, one row per class 0-9;
- rows 11-12: `swap_class`, real test inputs (one per class, 0-9) above their outputs (new class = input class + 1);
- rows 13-14, 15-16: `swap_style` for thickness, then slant, the same inputs above the outputs; delta = 1 test-set std
  towards the other side of the median, as in bench.evaluate.
Inputs: the first image of each class in the bench's reference half of the Morpho-MNIST test set.

    uv run python -m scripts.grids --model models.ladder_free:seed0 --out docs/img/step1/ladder_free.png
"""

import argparse
import importlib
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import make_grid, save_image

from bench import data
from bench.evaluate import STYLE


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="module:factory")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    module, _, factory = a.model.partition(":")
    model = getattr(importlib.import_module(module), factory)("morpho-mnist")

    x, y = data.load("morpho-mnist")
    ref, _ = data.split(len(y))
    x, y, style = x[ref], y[ref], data.morpho_table()[ref.numpy()]
    idx = torch.stack([(y == c).nonzero()[0, 0] for c in range(10)])
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    rows = [model.generate(torch.arange(10).repeat_interleave(10), g), x[idx], model.swap_class(x[idx], y[idx], (y[idx] + 1) % 10, g)]
    for attr, c in STYLE.items():
        s = style[:, c]
        delta = np.nanstd(s) * np.where(s[idx.numpy()] < np.nanmedian(s), 1.0, -1.0)
        rows += [x[idx], model.swap_style(x[idx], y[idx], attr, torch.as_tensor(delta).float(), g)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_image(make_grid(torch.cat(rows).cpu().clamp(0, 1), nrow=10, padding=2, pad_value=1.0), a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
