"""Build a judge checkpoint at checkpoints/judge-<name>.pt and print its test accuracy and sha256.

MNIST / Fashion-MNIST: trained here from a fixed seed. CIFAR-10: public pretrained ResNet-56 from
chenyaofo/pytorch-cifar-models (BSD-3-Clause), converted to the Judge layout.

    uv run python -m scripts.train_judge --dataset mnist --seed 0
"""

import argparse
import sys

import torch
import torch.nn.functional as F

from bench import data, judges
from bench.cifar_resnet import CIFAR10_RESNET56_URL

TARGET = {"mnist": 0.99, "fashion-mnist": 0.92, "cifar10": 0.90}
EPOCHS = {"mnist": 4, "fashion-mnist": 15}
BATCH = 128


@torch.no_grad()
def test_accuracy(judge: judges.Judge, name: str) -> float:
    judge.eval()
    x, y = data.load(name)
    pred = torch.cat([judge(b).argmax(1) for b in x.split(1000)])
    return (pred == y).float().mean().item()


def augment(x: torch.Tensor, g: torch.Generator, hflip: bool) -> torch.Tensor:
    n, w = len(x), x.shape[-1]
    theta = torch.eye(2, 3).repeat(n, 1, 1)
    theta[:, :, 2] = (torch.rand(n, 2, generator=g) * 2 - 1) * (2 * 2 / w)  # shift up to ±2 px
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)
    if hflip:
        x = torch.where(torch.rand(n, 1, 1, 1, generator=g) < 0.5, x.flip(3), x)
    return x


def train(name: str, seed: int) -> judges.Judge:
    # Fixed seed reproduces accuracy (±0.1 pp across machines), not bits: thread count/SIMD change summation order.
    # use_deterministic_algorithms would not fix that and costs ~4x on CPU.
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    x, y = data.load(name, train=True)
    judge = judges.ARCH[name]()
    steps_per_epoch = len(x) // BATCH
    opt = torch.optim.AdamW(judge.parameters(), lr=3e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=EPOCHS[name] * steps_per_epoch)
    for epoch in range(EPOCHS[name]):
        judge.train()
        perm = torch.randperm(len(x), generator=g)
        for idx in perm[: steps_per_epoch * BATCH].split(BATCH):
            loss = F.cross_entropy(judge(augment(x[idx], g, hflip=name == "fashion-mnist")), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        print(f"epoch {epoch}: loss {loss.item():.4f} test acc {test_accuracy(judge, name):.4f}", flush=True)
    return judge


def import_cifar10() -> judges.Judge:
    sd = torch.hub.load_state_dict_from_url(
        CIFAR10_RESNET56_URL, model_dir=str(judges.CKPT_DIR / "upstream"), check_hash=True, map_location="cpu"
    )
    judge = judges.resnet56()
    judge.head.load_state_dict({"weight": sd.pop("fc.weight"), "bias": sd.pop("fc.bias")})
    judge.body.load_state_dict(sd)
    return judge


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(TARGET), required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    judge = import_cifar10() if a.dataset == "cifar10" else train(a.dataset, a.seed)
    acc = test_accuracy(judge, a.dataset)
    judges.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    path = judges.CKPT_DIR / f"judge-{a.dataset}.pt"
    torch.save(judge.state_dict(), path)
    print(f"{a.dataset}: test acc {acc:.4f} (target {TARGET[a.dataset]}), {path}, sha256 {judges.sha256(path)}")
    sys.exit(0 if acc >= TARGET[a.dataset] else 1)


if __name__ == "__main__":
    main()
