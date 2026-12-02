"""Metric primitives. Pure functions on tensors/arrays, no model or data access."""

import numpy as np
import torch


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(1) == labels).float().mean().item()


def knn_recall(real: torch.Tensor, fake: torch.Tensor, k: int = 3) -> float:
    """Improved recall (Kynkäänniemi et al., 2019): share of real points inside some fake point's k-NN ball."""
    radii = torch.cdist(fake, fake).kthvalue(k + 1, dim=1).values  # k+1: the 0 self-distance is the 1st
    return (torch.cdist(real, fake) <= radii).any(dim=1).float().mean().item()


def mean_pairwise_distance(x: torch.Tensor) -> float:
    return torch.pdist(x).mean().item()


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r over pairs where both values were measured; NaN if fewer than 3 pairs or no variance."""
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])
