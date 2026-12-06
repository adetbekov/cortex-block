"""Markdown tables for docs/step1-baselines.md from the evaluate artifacts of .github/workflows/train-baselines.yml
(also attached to Release baselines-v1): bench keys as mean ± std over training seeds, operating points, cost, and
the held-out class-swap grids.

    uv run python -m scripts.summarize_baselines <dir with morpho-mnist__<model>-s<seed>.json, calibration-*.json>
"""

import json
import sys
from pathlib import Path

import numpy as np

MODELS, SEEDS = ("ddpm", "hvae"), (0, 1, 2)


def pm(v) -> str:
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"


def main() -> None:
    d = Path(sys.argv[1])
    bench = {m: [json.loads((d / f"morpho-mnist__{m}-s{s}.json").read_text()) for s in SEEDS] for m in MODELS}
    cal = {m: [json.loads((d / f"calibration-{m}-s{s}.json").read_text()) for s in SEEDS] for m in MODELS}

    print("| Metric | " + " | ".join(MODELS) + " |\n|---|" + "---|" * len(MODELS))
    for k in bench[MODELS[0]][0]["metrics"]:
        print(f"| `{k}` | " + " | ".join(pm([r["metrics"][k]["mean"] for r in bench[m]]) for m in MODELS) + " |")

    print("\n| Per training seed | " + " | ".join(f"{m} s{s}" for m in MODELS for s in SEEDS) + " |")
    print("|---|" + "---|" * len(MODELS) * len(SEEDS))
    rows = {
        "parameters": lambda c, b: f"{c['train']['params']:,}",
        "optimizer steps (skipped)": lambda c, b: f"{c['train']['steps']} ({c['train']['skipped']})",
        "training wall time, h": lambda c, b: f"{c['train']['seconds'] / 3600:.2f}",
        "generate knob": lambda c, b: str(c["generate"]["chosen"]),
        "swap depth, knob": lambda c, b: f"{c['swap_class']['chosen']['depth']}, {c['swap_class']['chosen']['knob']}",
        "calibration wall time, min": lambda c, b: f"{c['seconds'] / 60:.0f}",
        "bench wall time (3 bench seeds), min": lambda c, b: f"{b['seconds'] / 60:.0f}",
        "checkpoint sha256": lambda c, b: f"`{c['sha256'][:12]}…`",
    }
    for name, f in rows.items():
        print(f"| {name} | " + " | ".join(f(c, b) for m in MODELS for c, b in zip(cal[m], bench[m])) + " |")

    for m in MODELS:
        grids = [c["swap_class"]["grid"] for c in cal[m]]
        print(f"\n{m}: class-swap grid on the held-out tail, mean ± std over training seeds\n")
        print("| depth | knob | new class | thickness corr | slant corr |\n|---|---|---|---|---|")
        for i, r in enumerate(grids[0]):
            v = [[g[i][k] for g in grids] for k in ("new_class", "thickness_corr", "slant_corr")]
            print(f"| {r['depth']} | {r['knob']} | " + " | ".join(pm(x) for x in v) + " |")


if __name__ == "__main__":
    main()
