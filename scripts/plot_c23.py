"""acer_c23 with acer_c19: FedHEP-Guard against the candidate on 8 seeds (2026-12-18).

  python scripts/plot_c23.py outputs

Backdoor success at round 30 for every seed (42, 123, 7 from acer_c19; 1-5 from acer_c23), stealth, sleeper and
2-on-1-off backdoor, 15 clients, alpha 0.5, 3 attackers, deterministic Acer runs.
Writes docs/figures/acer_c23_seeds.png.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plot_results", Path(__file__).with_name("plot_results.py"))
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)
plt = pr.plt

SEEDS = [42, 123, 7, 1, 2, 3, 4, 5]
CONDS = [("stealth3", "Stealth backdoor"), ("sleeper3", "Sleeper (backdoor from round 10)"),
         ("onoff21", "Backdoor 2 rounds on, 1 off")]
MODELS = [("guard", "FedHEP-Guard"), ("guard_w5g6h20", "Candidate (window 5, gates 6 / 20)")]


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (cond, title) in zip(axes, CONDS, strict=True):
        x = range(len(SEEDS))
        for k, (model, name) in enumerate(MODELS):
            vals = [json.loads((out / f"x19_a05__{cond}__{model}_s{s}" / "metrics.json").read_text())
                    ["history"][-1]["asr"] for s in SEEDS]
            held = sum(v <= 5 for v in vals)
            ax.bar([i + (k - 0.5) * 0.38 for i in x], vals, width=0.36, color=pr.SLOT[k],
                   label=f"{name}: {held} of 8 at or below 5%")
        ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
        ax.set_ylim(0, 100)
        ax.set_xticks(list(x), [f"seed {s}" for s in SEEDS], rotation=45, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("backdoor success at round 30 (%)")
    fig.suptitle("Acer, 15 clients, alpha 0.5, 3 attackers: seeds 42 / 123 / 7 (acer_c19) and 1-5 (acer_c23); "
                 "dotted line: 5%", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "acer_c23_seeds.png", dpi=130)
    print("wrote docs/figures/acer_c23_seeds.png")


if __name__ == "__main__":
    main()
