"""GPU server, D2 (20 clients, alpha 0.2, 4 attackers): established rules and our models under the timed backdoor
and the extra Byzantine attacks (gpu_c11 / gpu_c13b conditions, results of 2026-12-21).

  python scripts/plot_gpu_timed_d2.py outputs

Left: backdoor success at round 30 per seed under the 2-on-1-off backdoor. Right: accuracy under sign flip
2-on-1-off, sign flip from round 10, PoisonedFL, Fang (partial knowledge) and XFED, for the models run under them.
Writes docs/figures/gpu_timed_d2.png.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_results as pr  # noqa: E402

plt = pr.plt
ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 123, 7)
MODELS = [("fedhep", "FedHEP"), ("defended", "Defended FedHEP"), ("plus", "FedHEP+"), ("median", "Median"),
          ("bulyan", "Bulyan"), ("flame", "FLAME"), ("r3wc", "Union screen"), ("guard", "FedHEP-Guard"),
          ("guard_w5g6h20", "Candidate"), ("guard_v2", "guard_v2")]
BYZ = [("sign4_burst21", "sign flip, 2 on 1 off"), ("sign4_sleeper10", "sign flip from round 10"),
       ("poisonedfl4", "PoisonedFL"), ("fang4_partial", "Fang (partial)"), ("xfed4", "XFED")]


def last(out: Path, name: str) -> dict | None:
    p = out / name / "metrics.json"
    return json.loads(p.read_text())["history"][-1] if p.exists() else None


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [1, 1.4], "wspace": 0.3})
    ax = axes[0]
    names = []
    for m, lab in MODELS:
        runs = [last(out, f"gg20_a02__backdoor4_burst21__{m}_s{s}") for s in SEEDS]
        if not all(runs):
            continue
        vals = [r["asr"] for r in runs]
        x = len(names)
        names.append(f"{lab}\n{sum(v <= 5 for v in vals)} of 3 held")
        ax.bar([x - 0.25, x, x + 0.25], vals, width=0.24, color=[pr.SLOT[k] for k in range(3)])
    ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
    ax.set_xticks(range(len(names)), names, fontsize=7.5, rotation=45, ha="right")
    ax.set_ylabel("backdoor success at round 30 (%)")
    ax.set_title("Backdoor, 2 rounds on, 1 off (bars: seeds 42, 123, 7)", fontsize=10)
    ax = axes[1]
    width = 0.8 / len(BYZ)
    byz_models = [(m, lab) for m, lab in MODELS if last(out, f"gg20_a02__xfed4__{m}_s42")]
    for k, (cond, lab) in enumerate(BYZ):
        xs, ys = [], []
        for i, (m, _) in enumerate(byz_models):
            runs = [last(out, f"gg20_a02__{cond}__{m}_s{s}") for s in SEEDS]
            if all(runs):
                xs.append(i + (k - len(BYZ) / 2 + 0.5) * width)
                ys.append(st.mean(r["pooled_acc"] for r in runs))
        ax.bar(xs, ys, width=width * 0.95, label=lab, color=(pr.SLOT + ["#9a9893"])[k])
    ax.set_xticks(range(len(byz_models)), [lab for _, lab in byz_models], fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("accuracy at round 30 (%), mean of 3 seeds")
    ax.legend(fontsize=7.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.set_ylim(0, 63)
    ax.set_title("Timed and further Byzantine attacks (missing bars: not run)", fontsize=10)
    fig.suptitle("GPU server, D2 (20 clients, α 0.2, 4 attackers), 30 rounds", fontsize=10, x=0.01, ha="left")
    fig.savefig(ROOT / "docs" / "figures" / "gpu_timed_d2.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
