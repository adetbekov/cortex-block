"""Setup-check models: Oracle (real images, the ceiling) and Noise (the floor). Usage: --model bench.reference_models:Oracle"""

import numpy as np
import torch

from bench import data

STYLE = ["thickness", "slant"]
STYLE_COLS = [data.MORPHO.index(a) for a in STYLE]


class Oracle:
    """Answers with real test images from the pool half (metrics compare against the other half).
    Swaps return the pool image of the requested class nearest to the requested (thickness, slant)."""

    def __init__(self, dataset: str):
        x, y = data.load(dataset)
        _, pool = data.split(len(y))
        self.x, self.y = x[pool], y[pool]
        self.style = data.morpho_table()[pool][:, STYLE_COLS] if dataset == "morpho-mnist" else None

    def generate(self, labels, generator):
        out = torch.empty(len(labels), *self.x.shape[1:])
        for c in labels.unique():
            want = labels == c
            idx = (self.y == c).nonzero().squeeze(1)
            out[want] = self.x[idx[torch.randperm(len(idx), generator=generator)[: int(want.sum())]]]
        return out

    def swap_class(self, images, labels, new_labels, generator):
        if self.style is None:
            return self.generate(new_labels, generator)
        return self._nearest(new_labels, data.measure(images)[:, STYLE_COLS])

    def swap_style(self, images, labels, attribute, delta, generator):
        target = data.measure(images)[:, STYLE_COLS]
        target[:, STYLE.index(attribute)] += delta.numpy()
        return self._nearest(labels, target)

    def _nearest(self, labels, target):
        mean, std = np.nanmean(self.style, 0), np.nanstd(self.style, 0)
        target = np.where(np.isnan(target), mean, target)
        d = torch.cdist(torch.as_tensor((target - mean) / std), torch.as_tensor((self.style - mean) / std))
        d = d.nan_to_num(nan=float("inf"))  # unmeasurable pool images are never picked
        d[labels[:, None] != self.y[None, :]] = float("inf")
        return self.x[d.argmin(1)]


class Noise:
    """Uniform noise of the dataset's shape for every request."""

    def __init__(self, dataset: str):
        self.shape = data.SHAPES[dataset]

    def generate(self, labels, generator):
        return torch.rand(len(labels), *self.shape, generator=generator)

    def swap_class(self, images, labels, new_labels, generator):
        return self.generate(new_labels, generator)

    def swap_style(self, images, labels, attribute, delta, generator):
        return self.generate(labels, generator)
