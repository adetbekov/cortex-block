"""Score any ImaginationModel on plausibility, I1 and I2 (docs/plan.md, section 9.3); write JSON and log to MLflow.

    uv run python -m bench.evaluate --model bench.reference_models:Oracle --dataset morpho-mnist --seeds 0 1 2
"""

import argparse
import importlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from bench import data, judges, metrics

# Absolute thresholds of section 9.3; the others are relative to baselines (bench/README.md).
THRESHOLDS = {"i2_class_swap_new_class": 0.90, "i2_style_swap_keep_class": 0.95}
STYLE = {a: data.MORPHO.index(a) for a in ("thickness", "slant")}


@torch.no_grad()
def judge_pass(judge: judges.Judge, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    feats = torch.cat([judge.features(b) for b in x.split(1000)])
    return feats, judge.head(feats)


def checked(out: torch.Tensor, n: int, shape: tuple) -> torch.Tensor:
    out = out.detach().cpu().float()
    if out.shape != (n, *shape):
        raise ValueError(f"model returned {tuple(out.shape)}, expected {(n, *shape)}")
    return out.clamp(0, 1)


def evaluate_seed(model, judge, x, y, style, seed, n_per_class, n_swap, measure=data.measure) -> dict:
    """x, y: reference half of the test set; style: its morphometrics [N, 6], or None when there are no style meters."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)  # for models that draw from the global RNG
    shape = tuple(x.shape[1:])
    m = {}

    # Plausibility and I1: n_per_class images per essence, compared per class with as many real ones.
    labels = torch.arange(data.NUM_CLASSES).repeat_interleave(n_per_class)
    fake = checked(model.generate(labels, g), len(labels), shape)
    f_fake, logits = judge_pass(judge, fake)
    m["plausibility"] = metrics.accuracy(logits, labels)
    real = []
    for c in range(data.NUM_CLASSES):
        idx = (y == c).nonzero().squeeze(1)
        real.append(idx[torch.randperm(len(idx), generator=g)[:n_per_class]])
    f_real, _ = judge_pass(judge, x[torch.cat(real)])
    pairs = list(zip(f_real.split(n_per_class), f_fake.split(n_per_class)))
    m["i1_recall"] = float(np.mean([metrics.knn_recall(r, f) for r, f in pairs]))
    m["i1_pairwise_distance"] = float(np.mean([metrics.mean_pairwise_distance(f) for _, f in pairs]))

    # I2, class swap: every input gets a random other class; style must survive.
    src = torch.randperm(len(y), generator=g)[:n_swap]
    new = (y[src] + torch.randint(1, data.NUM_CLASSES, (n_swap,), generator=g)) % data.NUM_CLASSES
    out = checked(model.swap_class(x[src], y[src], new, g), n_swap, shape)
    m["i2_class_swap_new_class"] = metrics.accuracy(judge_pass(judge, out)[1], new)
    if style is None:
        return m
    after = measure(out)
    for a, c in STYLE.items():
        m[f"i2_class_swap_{a}_corr"] = metrics.pearson(style[src.numpy(), c], after[:, c])

    # I2, style swap: half the inputs change thickness, half slant, by 1 std toward the other side of the median.
    keep = []
    for (a, c), idx in zip(STYLE.items(), src.chunk(2)):
        before = style[idx.numpy(), c]
        delta = np.nanstd(style[:, c]) * np.where(before < np.nanmedian(style[:, c]), 1.0, -1.0)
        out = checked(model.swap_style(x[idx], y[idx], a, torch.as_tensor(delta).float(), g), len(idx), shape)
        keep.append(judge_pass(judge, out)[1].argmax(1) == y[idx])
        moved = (measure(out)[:, c] - before) * np.sign(delta)  # > 0: moved the requested way
        m[f"i2_style_swap_{a}_changed"] = float(np.mean(moved >= 0.5 * np.abs(delta)))  # NaN (unmeasurable) = not changed
    m["i2_style_swap_keep_class"] = torch.cat(keep).float().mean().item()
    return m


def log_mlflow(result: dict) -> None:
    import mlflow

    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # MLflow 3.x keeps the file store in maintenance mode
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment("imagination-bench")
    with mlflow.start_run(run_name=f"{result['model']} @ {result['dataset']}"):
        mlflow.log_params({k: result[k] for k in ("model", "dataset", "seeds", "n_per_class", "n_swap", "judge_sha256", "git_commit")})
        for k, s in result["metrics"].items():
            mlflow.log_metrics({f"{k}_mean": s["mean"], f"{k}_std": s["std"]})
            for seed, v in zip(result["seeds"], s["per_seed"]):
                mlflow.log_metric(k, v, step=seed)
        mlflow.log_dict(result, "result.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="module:factory; factory(dataset) returns an ImaginationModel")
    p.add_argument("--dataset", choices=["morpho-mnist", "fashion-mnist", "cifar10"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-per-class", type=int, default=200)
    p.add_argument("--n-swap", type=int, default=1000)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if len(a.seeds) < 3:
        p.error("docs/plan.md 9.1: at least 3 seeds")

    module, _, factory = a.model.partition(":")
    model = getattr(importlib.import_module(module), factory)(a.dataset)
    judge = judges.load_judge(a.dataset)
    x, y = data.load(a.dataset)
    ref, _ = data.split(len(y))
    style = data.morpho_table()[ref] if a.dataset == "morpho-mnist" else None

    t0 = time.time()
    runs = [evaluate_seed(model, judge, x[ref], y[ref], style, s, a.n_per_class, a.n_swap) for s in a.seeds]
    summary = {}
    for k in runs[0]:
        v = [r[k] for r in runs]
        summary[k] = {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "per_seed": v}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    result = {
        "model": a.model,
        "dataset": a.dataset,
        "seeds": a.seeds,
        "n_per_class": a.n_per_class,
        "n_swap": a.n_swap,
        "judge_sha256": judges.SHA256[judges.JUDGE_FOR[a.dataset]],
        "git_commit": commit or None,
        "seconds": round(time.time() - t0, 1),
        "metrics": summary,
        "thresholds": {k: {"min": t, "pass": summary[k]["mean"] >= t} for k, t in THRESHOLDS.items() if k in summary},
    }
    out = a.out or Path("results") / f"{a.dataset}__{a.model.replace(':', '.')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    log_mlflow(result)
    for k, s in summary.items():
        print(f"{k:32s} {s['mean']:.3f} ± {s['std']:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
