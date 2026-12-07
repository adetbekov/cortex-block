"""The "essence is not the label" row of step 1 (docs/onepagers/step1.md) for a model with a learned essence z_T (1b,
1c, the ablation): a linear probe for the class on z_T, and how different the images unfolded from essences are.
1a and the baselines have no learned essence (their top is the label itself): the script says so and writes nothing.

    uv run python -m scripts.essence --model models.ladder_free:seed0

- probe: multinomial logistic regression on z_T (posterior means, standardised), fitted on the held-out tail of the
  train split, scored on the bench's reference half of the test set;
- across essences: 50 essences per class at the generation operating point, each unfolded once with every level below
  z_T at its prior mean (temperature 0), so each image is a function of its z_T alone. "Different z_T of one class give
  noticeably different images" iff their mean pairwise distance in judge features is >= 0.5 x that of 200 real test
  images of the class;
- within one essence (docs/plan.md 9.3, "generation diversity from one z_T"): 10 essences per class, each unfolded 20
  times at the generation operating point; the mean pairwise distance among the 20. Zero for the ablation by design.
Writes the JSON and a PNG: per class 3 essences, one row each: the temperature-0 image, then 8 unfoldings.
"""

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image

from bench import data, judges, metrics
from bench.evaluate import judge_pass
from models.baseline import batched
from scripts.calibrate import heldout

N_ACROSS, N_WITHIN, N_UNFOLD, N_REAL, N_SHOW = 50, 10, 20, 200, 3
RATIO = 0.5  # across-essence distance / real within-class distance needed for "noticeably different images"
PROBE = 0.90
SEED = 0


def probe(a: torch.Tensor, ya: torch.Tensor, b: torch.Tensor, yb: torch.Tensor) -> float:
    """Logistic regression fitted on (a, ya) by L-BFGS, accuracy on (b, yb)."""
    mu, sd = a.mean(0), a.std(0) + 1e-6
    a, b = (a - mu) / sd, (b - mu) / sd
    lin = torch.nn.Linear(a.shape[1], 10)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lin(a), ya) + 1e-4 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return metrics.accuracy(lin(b), yb)


@torch.no_grad()
def diversity(model, judge, x, y) -> tuple[dict, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED)
    t = model.cal["gen_knob"]
    dist = lambda imgs: metrics.mean_pairwise_distance(judge_pass(judge, imgs)[0])  # noqa: E731
    rows, out, show = {"across": [], "within": [], "real": [], "across_judge_accuracy": []}, {}, []
    for c in range(10):
        lab = torch.full((N_ACROSS,), c)
        z = model.class_essence(lab, g, t)
        flat = model.unfold(z, lab, g, 0.0)
        rows["across"].append(dist(flat))
        rows["across_judge_accuracy"].append(metrics.accuracy(judge_pass(judge, flat)[1], lab))
        one = torch.full((N_UNFOLD,), c)
        unfolded = [model.unfold(zi.expand(N_UNFOLD, -1), one, g, t) for zi in z[:N_WITHIN]]
        rows["within"].append(float(np.mean([dist(u) for u in unfolded])))
        idx = (y == c).nonzero().squeeze(1)
        rows["real"].append(dist(x[idx[torch.randperm(len(idx), generator=g)[:N_REAL]]]))
        show += [torch.cat([flat[i : i + 1], unfolded[i][:8]]) for i in range(N_SHOW)]
    for k, v in rows.items():
        out[k] = float(np.mean(v))
    out["ratio"] = out["across"] / out["real"]
    out["per_class"] = rows
    return out, torch.cat(show)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="module:factory")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    module, _, factory = a.model.partition(":")
    model = getattr(importlib.import_module(module), factory)("morpho-mnist")
    if not hasattr(model, "essence"):
        print(f"{a.model}: no learned essence z_T (its top is the label), nothing to measure")
        return
    out = a.out or Path("results") / f"essence-{a.model.replace(':', '.')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    judge = judges.load_judge("morpho-mnist")
    xh, yh, _ = heldout()
    x, y = data.load("morpho-mnist")
    ref, _ = data.split(len(y))
    x, y = x[ref], y[ref]
    with torch.no_grad():
        eh, et = batched(model.essence, xh), batched(model.essence, x)
    acc = probe(eh, yh, et, y)
    div, show = diversity(model, judge, x, y)
    result = {
        "model": a.model, "temperature": model.cal["gen_knob"], "probe_accuracy": acc, "probe_n_fit": len(yh),
        "probe_n_test": len(y), "essence_dim": eh.shape[1], **div,
        "pass": {"probe": acc >= PROBE, "different_essences_differ": div["ratio"] >= RATIO},
    }
    out.write_text(json.dumps(result, indent=2))
    save_image(make_grid(show, nrow=1 + 8, padding=2, pad_value=1.0), out.with_suffix(".png"))
    print(f"probe {acc:.3f}, across {div['across']:.2f} / real {div['real']:.2f} = {div['ratio']:.2f}, "
          f"within one essence {div['within']:.2f} -> {out}")


if __name__ == "__main__":
    main()
