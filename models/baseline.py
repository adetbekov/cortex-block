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
    "step1-v1": {  # 1a-1c and the ablation (JEB-2540)
        "ladder_flat-s0.pt": "56e43da95cccd308fd8385de641fb2cf25630090f7d4c7e0e55694929a21e949",
        "ladder_flat-s1.pt": "7e52fdb9035cda81c34f0300117718a4c7c48bc1a1d84864c8ca55a1797523a6",
        "ladder_flat-s2.pt": "1bbc480d3628739a765cbbb72fb454f9d159fd1fb757dab245de9393192a508c",
        "ladder_free-s0.pt": "c8bf20008ff4166a79ccb0282f0024b5cf2cb33578e010fc128a9f1840c5fe53",
        "ladder_free-s1.pt": "e46fc58da30a3fd1a60e7a3d4d4edbe8cb70dd87a8e3f549372dfe4322114bb5",
        "ladder_free-s2.pt": "6680d689a9600e81d5bac44acf79cef2b9bb6655962fbcab198c585e4b3cdb35",
        "ladder_handcrafted-s0.pt": "c75029da8e0f60807a6925138f7f557e0a0a40febee6bfac1914a16eea360b23",
        "ladder_handcrafted-s1.pt": "fcd113864f040f436f8b285cc37df7634901e72fe4e2fea4c8809d0c6f0479f5",
        "ladder_handcrafted-s2.pt": "106227e9b366ca4db33cc9fae4f0289e2e04c21cc87371e7c0c0dd461b257f36",
        "ladder_label-s0.pt": "e244375c862ec450923f5f8dc90cdfcb48d07d3cb90e703c1c1a8abff3889cc6",
        "ladder_label-s1.pt": "5f6ce2967bad7edbe848100b5f7b438fb2c00871960fa9bb1429c52c1c8f4400",
        "ladder_label-s2.pt": "f6f0e48c6afad8ac65c145b9bf5db8ff53ac40c35a84d534262f454f76153328",
    },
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
