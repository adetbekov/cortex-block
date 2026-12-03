"""Frozen judge classifiers. Checkpoints live in the GitHub Release `judges-v1`; sha256 pinned here."""

import hashlib
import os
from pathlib import Path

import torch
from torch import nn

from bench.cifar_resnet import cifar10_resnet56

RELEASE_URL = "https://github.com/adetbekov/cortex-block/releases/download/judges-v1"
CKPT_DIR = Path(os.environ.get("CORTEX_CHECKPOINTS", "checkpoints"))
JUDGE_FOR = {"mnist": "mnist", "morpho-mnist": "mnist", "fashion-mnist": "fashion-mnist", "cifar10": "cifar10"}
SHA256 = {
    "mnist": "93d7443a1ebaf702729a96802d73544432bfdb2cd34d044e020512aac1ba90ca",
    "fashion-mnist": "c5a9fce6862ff18e3dbd1e62100e5d758bbde158ea08b9966a6cfc05d3184cc5",
    "cifar10": "5e3d5e3f6555af4d3d8e464b253c3e4e3120305a9b6eda83f8a01bb6a9978dd2",
}


class Judge(nn.Module):
    """Classifier on float [N, C, H, W] in [0, 1]; `features` is the penultimate layer (space for recall/distances)."""

    def __init__(self, body: nn.Module, head: nn.Module, mean: list[float], std: list[float]):
        super().__init__()
        self.body, self.head = body, head
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.body((x - self.mean) / self.std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def small_cnn() -> Judge:
    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]

    body = nn.Sequential(
        *block(1, 32), *block(32, 32), nn.MaxPool2d(2),
        *block(32, 64), *block(64, 64), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3),
    )
    return Judge(body, nn.Linear(128, 10), [0.5], [0.5])


def resnet56() -> Judge:
    net = cifar10_resnet56()
    head, net.fc = net.fc, nn.Identity()
    # normalisation used to train the upstream checkpoint
    return Judge(net, head, [0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])


ARCH = {"mnist": small_cnn, "fashion-mnist": small_cnn, "cifar10": resnet56}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_judge(dataset: str) -> Judge:
    name = JUDGE_FOR[dataset]
    path = CKPT_DIR / f"judge-{name}.pt"
    if not path.exists():
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(f"{RELEASE_URL}/{path.name}", str(path))
    if sha256(path) != SHA256[name]:
        raise RuntimeError(f"{path}: sha256 mismatch with bench.judges.SHA256[{name!r}]; delete it to re-download")
    judge = ARCH[name]()
    judge.load_state_dict(torch.load(path, weights_only=True))
    return judge.eval().requires_grad_(False)
