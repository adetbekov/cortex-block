"""Fit what a trained step-1 model needs at inference, on the held-out tail of the MNIST train split, never on the
bench test data (docs/onepagers/step1.md):
0. what the model reads off the held-out tail itself (`fit`: for 1b, 1c and the ablation, the class means and
   covariances of the essence z_T);
1. generation knob: the first value on the model's grid (least intervention first) whose plausibility >= GEN_TARGET;
2. class-swap operating point: on the (depth, knob) grid, the highest mean thickness/slant correlation among the
   points whose new-class share >= SWAP_TARGET; the whole grid is saved, it is the trade-off curve;
3. style handle: per class and attribute, the direction in the model's latent and the slope along it.

    uv run python -m scripts.calibrate --model ddpm --seed 0

Reads checkpoints/weights-<model>-s<seed>.pt; writes checkpoints/local/baseline-<model>-s<seed>.pt (weights +
calibration, what `--model models.<model>:local<k>` loads) and results/calibration-<model>-s<seed>.json.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from bench import data, judges, metrics
from bench.evaluate import STYLE, judge_pass
from bench.judges import CKPT_DIR, sha256
from models.baseline import batched, fit_directions, local_path
from scripts.train_model import HELDOUT, MODELS

GEN_TARGET = 0.96  # the strong-baseline bar is plausibility >= 0.95 on the bench
SWAP_TARGET = 0.92  # the I2 bar is a new-class share >= 0.90 on the bench
N_GEN = 100  # generated images per class for the generation knob
N_SWAP = 500  # held-out images per point of the class-swap grid
N_FIT = 5000  # held-out images for the style directions: the whole tail (the swap uses the first N_SWAP)
SEED = 0  # calibration RNG, the same for every checkpoint


def heldout() -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    x, y = data.load("mnist", train=True)
    x, y = x[-HELDOUT:][:N_FIT], y[-HELDOUT:][:N_FIT]
    path = data.DATA_DIR / f"morpho-mnist-heldout-{N_FIT}.npy"
    if not path.exists():
        np.save(path, data.measure(x))
    return x, y, np.load(path)


def gen_knob(model, judge) -> tuple[float, list]:
    labels = torch.arange(10).repeat_interleave(N_GEN)
    rows = []
    for knob in model.GEN_KNOBS:
        g = torch.Generator().manual_seed(SEED)
        out = batched(lambda y: model.sample(y, g, knob), labels)
        rows.append({"knob": knob, "plausibility": metrics.accuracy(judge_pass(judge, out)[1], labels)})
        print(f"generate knob {knob}: plausibility {rows[-1]['plausibility']:.3f}", flush=True)
        if rows[-1]["plausibility"] >= GEN_TARGET:
            return knob, rows
    return max(rows, key=lambda r: r["plausibility"])["knob"], rows


def swap_point(model, judge, x, y, style) -> tuple[dict, list]:
    new = (y + torch.randint(1, 10, (len(y),), generator=torch.Generator().manual_seed(SEED))) % 10
    rows = []
    for depth in model.SWAP_DEPTHS:
        for knob in model.SWAP_KNOBS:
            g = torch.Generator().manual_seed(SEED)
            out = batched(lambda a, b, c: model.class_swap(a, b, c, g, depth, knob), x, y, new)
            after = data.measure(out)
            row = {"depth": depth, "knob": knob, "new_class": metrics.accuracy(judge_pass(judge, out)[1], new)}
            for a, c in STYLE.items():
                row[f"{a}_corr"] = metrics.pearson(style[:, c], after[:, c])
            rows.append(row)
            print("swap " + " ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)
    ok = [r for r in rows if r["new_class"] >= SWAP_TARGET]
    if not ok:
        return max(rows, key=lambda r: r["new_class"]), rows
    return max(ok, key=lambda r: np.nan_to_num((r["thickness_corr"] + r["slant_corr"]) / 2, nan=-1.0)), rows


@torch.no_grad()
def calibrate(name: str, seed: int) -> dict:
    ck = torch.load(CKPT_DIR / f"weights-{name}-s{seed}.pt", weights_only=True)
    model = MODELS[name](**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    judge = judges.load_judge("morpho-mnist")
    x, y, style = heldout()
    t0 = time.time()

    model.cal = model.fit(x, y)
    knob, gen_rows = gen_knob(model, judge)
    model.cal["gen_knob"] = knob  # the ladders redraw the groups below the kept ones at the generation temperature
    point, swap_rows = swap_point(model, judge, x[:N_SWAP], y[:N_SWAP], style[:N_SWAP])
    u = batched(model.encode, x, y)
    directions, slopes = {}, {}
    for a, c in STYLE.items():
        directions[a], slopes[a] = fit_directions(u, y, torch.as_tensor(style[:, c]).float())

    ck["cal"] = {**model.cal, "swap_depth": point["depth"], "swap_knob": point["knob"],
                 "directions": directions, "slopes": slopes}
    out = local_path(name, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    return {
        "model": name, "seed": seed, "checkpoint": out.name, "sha256": sha256(out), "seconds": round(time.time() - t0),
        "train": {k: v for k, v in ck["train"].items() if k != "log"},
        "generate": {"chosen": knob, "target": GEN_TARGET, "n": 10 * N_GEN, "grid": gen_rows},
        "swap_class": {"chosen": point, "target": SWAP_TARGET, "n": N_SWAP, "grid": swap_rows},
        "style": {"n": N_FIT, "slopes": {a: s.tolist() for a, s in slopes.items()}},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(os.cpu_count())
    result = calibrate(a.model, a.seed)
    out = Path("results") / f"calibration-{a.model}-s{a.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"generate knob {result['generate']['chosen']}, swap {result['swap_class']['chosen']}, "
          f"{result['checkpoint']} sha256 {result['sha256']} -> {out}")


if __name__ == "__main__":
    main()
