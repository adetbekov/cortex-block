"""Shared part of every step-1 model (the baselines and 1a-1c): the bench protocol on top of a model's own sampler, the
style handle, and checkpoints from GitHub Releases `baselines-v1` and `step1-v1` (same pattern as bench/judges.py).
Rules: docs/onepagers/step1.md."""

from pathlib import Path

import torch
from torch import nn

from bench.judges import CKPT_DIR, sha256

RELEASE_URL = "https://github.com/adetbekov/cortex-block/releases/download"
SHA256 = {  # release tag -> checkpoint file -> sha256 of the release asset; the loader fails on a mismatch
    "baselines-v1": {
        "baseline-ddpm-s0.pt": "0f607c2b7b5aaf595ce481252dc933035c6c9ec3bfb1d309f4648aab8f837f8c",
        "baseline-ddpm-s1.pt": "123d4dd08039f0ae9970a7f999be2c41e4447f36aa47a2638a52cff820165986",
        "baseline-ddpm-s2.pt": "ecd041ed7e605d62e6d21c7f5309c7734773e9c985cca2f1ea7ae01b8645c017",
        "baseline-hvae-s0.pt": "85f4057a5c2788c2c1a8a791d91d353021eb2683592bfd4b6a5e578c15182d4b",
        "baseline-hvae-s1.pt": "840635621069b1735770006cdf15536ae0044def4b086a8015d0d6179bf20417",
        "baseline-hvae-s2.pt": "051ea173699d6d06f854d7b123c9a5c898e8f62a123d4c333beb2a15f7367cd4",
    },
    "step1-v1": {},  # 1a-1c and the ablation (JEB-2540), pinned once their runs are released
}
BASELINES = ("ddpm", "hvae")  # their files keep the `baseline-` prefix of Release baselines-v1
CHUNK = 500  # images per pass inside the protocol methods
PCS = 32  # principal components of a class's latents that the style direction lives in


def batched(fn, *xs: torch.Tensor) -> torch.Tensor:
    """fn over CHUNK-sized slices of equally long tensors, outputs concatenated."""
    return torch.cat([fn(*parts) for parts in zip(*(x.split(CHUNK) for x in xs))])


class Baseline(nn.Module):
    """A model implements sample / class_swap / encode / decode and gets the bench protocol (bench/protocol.py).
    `cal` holds what scripts/calibrate.py fitted on the held-out train data: the knobs and the style directions."""

    def __init__(self):
        super().__init__()
        self.cal: dict = {}

    def fit(self, images: torch.Tensor, labels: torch.Tensor) -> dict:
        """What the model reads off the held-out tail before its knobs are calibrated (scripts/calibrate.py); goes
        into `cal`. Nothing for the baselines."""
        return {}

    @torch.no_grad()
    def generate(self, labels, generator):
        return batched(lambda y: self.sample(y, generator, self.cal["gen_knob"]), labels)

    @torch.no_grad()
    def swap_class(self, images, labels, new_labels, generator):
        depth, knob = self.cal["swap_depth"], self.cal["swap_knob"]
        return batched(lambda x, y, n: self.class_swap(x, y, n, generator, depth, knob), images, labels, new_labels)

    @torch.no_grad()
    def swap_style(self, images, labels, attribute, delta, generator):
        """The style handle: shift the image's latent along its class's attribute direction by the step that moves
        the fitted (linear) attribute by `delta`, then decode under the same class. Deterministic: `generator` unused."""
        direction, slope = self.cal["directions"][attribute], self.cal["slopes"][attribute]

        def edit(x, y, d):
            return self.decode(self.encode(x, y) + (d / slope[y])[:, None] * direction[y], y)

        return batched(edit, images, labels, delta.float())


def fit_directions(u: torch.Tensor, labels: torch.Tensor, attr: torch.Tensor, k: int = PCS) -> tuple[torch.Tensor, torch.Tensor]:
    """Per class: the unit direction of the covariance between latent `u` [N, D] and attribute `attr` [N] (NaN = not
    measured, skipped) within the class's top-k principal components, and the slope of the attribute along it."""
    dirs, slopes = [], []
    for c in range(10):
        m = (labels == c) & attr.isfinite()
        uc, a = u[m] - u[m].mean(0), attr[m] - attr[m].mean()
        v = torch.linalg.svd(uc, full_matrices=False).Vh[:k]  # with D >> N the raw covariance is mostly noise
        d = v.T @ (v @ (uc.T @ a))
        d = d / d.norm()
        p = uc @ d
        dirs.append(d)
        slopes.append((p @ a) / (p @ p))
    return torch.stack(dirs), torch.stack(slopes)


def ckpt_file(name: str, seed: int) -> str:
    return f"baseline-{name}-s{seed}.pt" if name in BASELINES else f"{name}-s{seed}.pt"


def local_path(name: str, seed: int) -> Path:
    """Where scripts/calibrate.py writes a checkpoint of your own run; never mixed with the released ones."""
    return CKPT_DIR / "local" / ckpt_file(name, seed)


def load(cls, name: str, seed: int, dataset: str, local: bool = False) -> Baseline:
    """Factory body. `--model models.<name>:seed<k>`: the released checkpoint of training seed k, sha256-pinned.
    `--model models.<name>:local<k>`: local_path(), from your own train_model + calibrate run, not pinned."""
    if dataset != "morpho-mnist":
        raise ValueError(f"step-1 models are trained on MNIST only, not {dataset}")
    path = local_path(name, seed) if local else CKPT_DIR / ckpt_file(name, seed)
    if not local:
        tag = next((t for t, pins in SHA256.items() if path.name in pins), None)
        if tag is not None and not path.exists():
            CKPT_DIR.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(f"{RELEASE_URL}/{tag}/{path.name}", str(path))
        if tag is None or sha256(path) != SHA256[tag][path.name]:
            raise RuntimeError(f"{path}: not a released checkpoint pinned in models.baseline.SHA256; delete it to "
                               f"re-download, or score your own run with models.{name}:local{seed}")
    ck = torch.load(path, weights_only=True)
    model = cls(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.cal = ck["cal"]
    return model.eval().requires_grad_(False)
