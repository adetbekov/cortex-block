"""Train a step-1 model (a baseline, 1a-1c or the ablation) on the MNIST train split minus its held-out tail; save
the EMA weights.

    uv run python -m scripts.train_model --model ddpm --seed 0

Writes checkpoints/weights-<model>-s<seed>.pt (also every 1000 steps, so a killed job leaves something to inspect).
Batch and steps are the shared budget of docs/onepagers/step1.md; a lower --steps is for smoke runs only.
"""

import argparse
import copy
import math
import os
import time
from functools import partial

import torch

from bench import data
from bench.judges import CKPT_DIR
from models.ddpm import DDPM
from models.hvae import HVAE
from models.ladder_free import Ladder
from models.ladder_handcrafted import HandcraftedLadder

MODELS = {  # name = module in models/, so the factories are models.<name>:seed<k> / :local<k>
    "ddpm": DDPM,
    "hvae": HVAE,
    "ladder_handcrafted": HandcraftedLadder,  # 1a
    "ladder_label": partial(Ladder, essence="label"),  # 1b
    "ladder_free": Ladder,  # 1c
    "ladder_flat": partial(Ladder, flat=True),  # ablation: 1c with one level
}
HELDOUT = 5000  # tail of the MNIST train split: calibration only (scripts/calibrate.py), never trained on
BATCH, STEPS, WARMUP, EMA = 128, 10_000, 500, 0.999
UNET = {"lr": 5e-4, "clip": 1.0, "skip": math.inf}  # the DDPM's settings, also for 1a (same UNet)
VAE = {"lr": 5e-4, "clip": 200.0, "skip": 400.0}  # the HVAE's (VDVAE: clip the grad norm, skip updates above `skip`)
OPT = {"ddpm": UNET, "ladder_handcrafted": UNET, "hvae": VAE, "ladder_label": VAE, "ladder_free": VAE, "ladder_flat": VAE}


def train(name: str, seed: int, steps: int, out, stop: int = 0) -> dict:
    """`steps` sets the schedule; `stop` > 0 ends the run there (a pilot of the real schedule)."""
    torch.manual_seed(seed)  # init and the noise drawn inside loss()
    g = torch.Generator().manual_seed(seed)  # data order
    x, y = data.load("mnist", train=True)
    x, y = x[:-HELDOUT], y[:-HELDOUT]
    model = MODELS[name]()
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=OPT[name]["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / WARMUP) * 0.5 * (1 + math.cos(math.pi * s / steps))
    )
    params = sum(p.numel() for p in model.parameters())
    print(f"{name} seed {seed}: {params} parameters, {steps} steps x batch {BATCH}, {torch.get_num_threads()} threads", flush=True)

    log, losses, skipped, perm, t0 = [], [], 0, torch.empty(0, dtype=torch.long), time.time()
    for step in range(1, (stop or steps) + 1):
        if len(perm) < BATCH:
            perm = torch.randperm(len(x), generator=g)
        idx, perm = perm[:BATCH], perm[BATCH:]
        loss = model.loss(x[idx], y[idx], step / steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), OPT[name]["clip"]).item()
        if math.isfinite(norm) and norm < OPT[name]["skip"]:
            opt.step()
        else:
            skipped += 1
        sched.step()
        decay = min(EMA, (1 + step) / (10 + step))  # usual warm-up: early EMA weights are not mostly the init
        with torch.no_grad():
            for e, p in zip(ema.parameters(), model.parameters()):
                e.lerp_(p, 1 - decay)
        losses.append(loss.item())
        if step % 100 == 0 or step in (steps, stop):
            sec = time.time() - t0
            log.append({"step": step, "loss": sum(losses) / len(losses), "seconds": round(sec, 1), "skipped": skipped})
            losses = []
            print(f"step {step}: loss {log[-1]['loss']:.4f} grad {norm:.2f} skipped {skipped} "
                  f"{sec / step:.2f} s/step, eta {sec / step * (steps - step) / 60:.0f} min", flush=True)
        if step % 1000 == 0 or step in (steps, stop):
            meta = {"steps": step, "batch": BATCH, "lr": OPT[name]["lr"], "params": params, "seconds": round(time.time() - t0),
                    "skipped": skipped, "log": log}
            torch.save({"model": name, "seed": seed, "config": model.config, "state_dict": ema.state_dict(), "train": meta}, out)
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--stop", type=int, default=0, help="end after this many steps of the schedule (pilots); 0: all")
    a = p.parse_args()
    torch.set_num_threads(os.cpu_count())  # torch picks 2 on the 4-vCPU runner and ignores OMP_NUM_THREADS
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    out = CKPT_DIR / f"weights-{a.model}-s{a.seed}.pt"
    meta = train(a.model, a.seed, a.steps, out, a.stop)
    print(f"-> {out}: {meta['seconds']} s, {meta['skipped']} skipped updates, final loss {meta['log'][-1]['loss']:.4f}")


if __name__ == "__main__":
    main()
