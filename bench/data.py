"""Bench data: images are float [N, C, H, W] in [0, 1], labels long [N]. Downloaded on first use, never committed."""

import atexit
import os
import warnings
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from morphomnist.measure import Morphometrics, measure_image
from torchvision.datasets import CIFAR10, MNIST, FashionMNIST

DATA_DIR = Path(os.environ.get("CORTEX_DATA", "data"))
SOURCES = {"mnist": MNIST, "morpho-mnist": MNIST, "fashion-mnist": FashionMNIST, "cifar10": CIFAR10}
SHAPES = {"mnist": (1, 28, 28), "morpho-mnist": (1, 28, 28), "fashion-mnist": (1, 28, 28), "cifar10": (3, 32, 32)}
NUM_CLASSES = 10  # all three datasets
MORPHO = Morphometrics._fields  # area, length, thickness, slant, width, height


def load(name: str, train: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    ds = SOURCES[name](DATA_DIR, train=train, download=True)
    x = torch.as_tensor(ds.data)
    x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
    return x.float().div(255), torch.as_tensor(ds.targets)


def split(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed halves of the test set: reference (real side of every metric, swap inputs) and pool (oracle's source)."""
    idx = torch.arange(n)
    return idx[0::2], idx[1::2]


def _measure_one(img: np.ndarray) -> tuple:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return tuple(measure_image(img, verbose=False))
    except Exception:  # garbage generations (empty, flat) must not kill the run; NaN = "could not measure"
        return (np.nan,) * len(MORPHO)


@cache
def _pool():
    pool = get_context("forkserver").Pool()  # fork() of a multi-threaded torch process can deadlock
    atexit.register(pool.terminate)
    return pool


def measure(images: torch.Tensor) -> np.ndarray:
    """Morpho-MNIST morphometrics, [N, 6] in MORPHO order; NaN row where measuring failed."""
    imgs = (images[:, 0].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    return np.array(_pool().map(_measure_one, imgs, chunksize=32), dtype=np.float64)


def morpho_table() -> np.ndarray:
    """Morphometrics of the MNIST test set, cached in DATA_DIR."""
    path = DATA_DIR / "morpho-mnist-test.npy"
    if not path.exists():
        np.save(path, measure(load("morpho-mnist")[0]))
    return np.load(path)
