"""Markdown tables and the verdict of step 1 (docs/onepagers/step1.md) from the evaluate artifacts of
.github/workflows/train-baselines.yml (Releases baselines-v1 and step1-v1): every bench key as mean ± std over the
training seeds with pass / fail against the frozen thresholds, the essence rows, the cost row, and the verdict under
the 9.3 failure criterion.

    uv run python -m scripts.summarize_step1 <dir with morpho-mnist__<model>-s<seed>.json, calibration-*.json, essence-*.json>
"""

import json
import sys
from pathlib import Path

import numpy as np

BASELINES = ("ddpm", "hvae")
VARIANTS = {"ladder_handcrafted": "1a", "ladder_label": "1b", "ladder_free": "1c", "ladder_flat": "ablation"}
SEEDS = (0, 1, 2)
# Frozen in docs/onepagers/step1.md, from the unrounded baseline means of Release baselines-v1.
BEST = {"plausibility": 0.98794, "i1_recall": 0.86083, "i1_pairwise_distance": 26.51029}
WORST = {"i1_recall": 0.79283, "i1_pairwise_distance": 25.51331}  # HVAE: "at least as good as either baseline"
THRESHOLD = {  # key -> minimum for success
    "plausibility": BEST["plausibility"] - 0.02,
    "i1_recall": BEST["i1_recall"],
    "i1_pairwise_distance": BEST["i1_pairwise_distance"],
    "i2_class_swap_new_class": 0.90,
    "i2_class_swap_thickness_corr": 0.82622 + 0.10,  # b <= 0.89: b + 0.10
    "i2_class_swap_slant_corr": 1 - 0.5 * (1 - 0.89715),  # b > 0.89: the ceiling rule
    "i2_style_swap_keep_class": 0.99333,
    "i2_style_swap_thickness_changed": 0.65622 - 0.05,  # control: within 0.05 of the worse baseline
    "i2_style_swap_slant_changed": 0.21822 - 0.05,
}
I1 = ("i1_recall", "i1_pairwise_distance")
I2 = ("i2_class_swap_new_class", "i2_class_swap_thickness_corr", "i2_class_swap_slant_corr", "i2_style_swap_keep_class",
      "i2_style_swap_thickness_changed", "i2_style_swap_slant_changed")
NFE_MAX = 100


def nfe(model: str, cal: dict) -> int:
    """Network evaluations per generated sample at the model's generation operating point."""
    if model in ("ddpm", "ladder_handcrafted"):
        return 50 * (1 if cal["generate"]["chosen"] == 0 else 2)
    return 1


def verdict(means: dict) -> tuple[str, dict]:
    """Rows passed per variant and the one-pager's reading: confirmed / refuted / partial."""
    rows = {}
    for m, v in means.items():
        ok = {k: v[k] >= t for k, t in THRESHOLD.items()}
        rows[m] = {
            "plausible": ok["plausibility"],
            "I1": ok["plausibility"] and all(ok[k] for k in I1),
            "I1_vs_either": ok["plausibility"] and all(v[k] >= WORST[k] for k in I1),
            "I2": ok["plausibility"] and all(ok[k] for k in I2),
        }
    cands = [r for m, r in rows.items() if VARIANTS[m] in ("1b", "1c")]
    if any(r["I1"] and r["I2"] for r in cands):
        return "confirmed", rows
    if not any(r["I2"] for r in cands) and not any(r["I1_vs_either"] for r in cands):
        return "refuted", rows
    return "partial", rows


def main() -> None:
    d = Path(sys.argv[1])
    models = [*BASELINES, *(m for m in VARIANTS if (d / f"morpho-mnist__{m}-s0.json").exists())]
    bench = {m: [json.loads((d / f"morpho-mnist__{m}-s{s}.json").read_text())["metrics"] for s in SEEDS] for m in models}
    cal = {m: [json.loads((d / f"calibration-{m}-s{s}.json").read_text()) for s in SEEDS] for m in models}
    ess = {m: [json.loads(p.read_text()) for s in SEEDS if (p := d / f"essence-{m}-s{s}.json").exists()] for m in models}
    per_seed = {m: {k: [r[k]["mean"] for r in bench[m]] for k in bench[m][0]} for m in models}
    means = {m: {k: float(np.mean(v)) for k, v in per_seed[m].items()} for m in models if m in VARIANTS}

    names = [VARIANTS.get(m, m.upper()) for m in models]
    print("| Metric | threshold | " + " | ".join(names) + " |\n|---|---|" + "---|" * len(models))
    for k in bench[models[0]][0]:
        cells = []
        for m in models:
            v = per_seed[m][k]
            mark = "" if m in BASELINES or k not in THRESHOLD else (" ✅" if np.mean(v) >= THRESHOLD[k] else " ❌")
            cells.append(f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}{mark}")
        t = f"≥ {THRESHOLD[k]:.3f}" if k in THRESHOLD else ""
        print(f"| `{k}` | {t} | " + " | ".join(cells) + " |")
    probe = [f"{np.mean([e['probe_accuracy'] for e in ess[m]]):.3f}" if ess[m] else "—" for m in models]
    ratio = [f"{np.mean([e['ratio'] for e in ess[m]]):.2f}" if ess[m] else "—" for m in models]
    within = [f"{np.mean([e['within'] for e in ess[m]]):.2f}" if ess[m] else "—" for m in models]
    print("| linear probe on `z_T` | ≥ 0.90 | " + " | ".join(probe) + " |")
    print("| different `z_T` of a class: distance / real | ≥ 0.50 | " + " | ".join(ratio) + " |")
    print("| one fixed `z_T`: distance among 20 unfoldings | — | " + " | ".join(within) + " |")
    print(f"| network evaluations per sample | ≤ {NFE_MAX} | " + " | ".join("/".join(str(nfe(m, c)) for c in cal[m]) for m in models) + " |")

    print("\n| Per training seed | " + " | ".join(f"{VARIANTS.get(m, m.upper())} s{s}" for m in models for s in SEEDS) + " |")
    print("|---|" + "---|" * len(models) * len(SEEDS))
    for k in bench[models[0]][0]:
        print(f"| `{k}` | " + " | ".join(f"{v:.3f}" for m in models for v in per_seed[m][k]) + " |")
    ops = {"generate knob": lambda c: str(c["generate"]["chosen"]),
           "swap depth, knob": lambda c: f"{c['swap_class']['chosen']['depth']}, {c['swap_class']['chosen']['knob']}",
           "training wall time, h": lambda c: f"{c['train']['seconds'] / 3600:.2f}",
           "parameters": lambda c: f"{c['train']['params']:,}"}
    for name, f in ops.items():
        print(f"| {name} | " + " | ".join(f(c) for m in models for c in cal[m]) + " |")

    for m in models:
        if m in BASELINES:
            continue
        grids = [c["swap_class"]["grid"] for c in cal[m]]
        print(f"\n{VARIANTS[m]} ({m}): class-swap grid on the held-out tail, mean ± std over training seeds\n")
        print("| depth | knob | new class | thickness corr | slant corr |\n|---|---|---|---|---|")
        for i, r in enumerate(grids[0]):
            v = [[g[i][k] for g in grids] for k in ("new_class", "thickness_corr", "slant_corr")]
            print(f"| {r['depth']} | {r['knob']} | " + " | ".join(f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}" for x in v) + " |")

    if means:
        result, rows = verdict(means)
        print(f"\nverdict: {result}")
        for m, r in rows.items():
            print(f"- {VARIANTS[m]}: " + ", ".join(f"{k} {'pass' if v else 'fail'}" for k, v in r.items()))


if __name__ == "__main__":
    main()
