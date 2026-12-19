"""Acer c25: FedHEP-Guard for 10 rounds, then FedHEP+ or no new isolations (2026-12-19; P96-P101).

  python scripts/plot_c25.py outputs

Backdoor success at round 30 per seed under the four backdoors, and accuracy with no attack, for FedHEP-Guard
(acer_c19), the candidate (window 5, gates 6 / 20; acer_c19/c21) and the two handover arms (acer_c25). Acer,
deterministic, 15 clients, alpha 0.5, 3 attackers, seeds 42 / 123 / 7. Writes docs/figures/acer_c25_handover.png.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_results as pr  # noqa: E402

plt = pr.plt
SEEDS = (42, 123, 7)
CONDS = [("backdoor3", "Plain backdoor"), ("stealth3", "Stealth backdoor"),
         ("sleeper3", "Sleeper (from round 10)"), ("onoff21", "2 rounds on, 1 off")]
ARMS = [("guard", "FedHEP-Guard", pr.SLOT[0]), ("guard_w5g6h20", "Candidate", pr.SLOT[1]),
        ("guard_h10plus", "FedHEP-Guard, then FedHEP+ from round 11", pr.SLOT[2]),
        ("guard_h10ex", "FedHEP-Guard, then no new isolations", pr.SLOT[3])]


def last(out: Path, name: str) -> dict:
    return json.loads((out / name / "metrics.json").read_text())["history"][-1]


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.8), gridspec_kw={"width_ratios": [3, 3, 3, 3, 2.2]})
    for ax, (cond, title) in zip(axes[:4], CONDS, strict=True):
        for k, (arm, name, color) in enumerate(ARMS):
            ys = [last(out, f"x19_a05__{cond}__{arm}_s{s}").get("asr") or 0.0 for s in SEEDS]
            held = sum(y <= 5 for y in ys)
            ax.bar([i + (k - 1.5) * 0.2 for i in range(3)], ys, width=0.19, color=color,
                   label=f"{name}: {held} of 3")
        ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(3), [f"seed {s}" for s in SEEDS])
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("backdoor success at round 30 (%)")
    ax = axes[4]
    for k, (arm, _, color) in enumerate(ARMS):
        ys = [last(out, f"x19_a05__clean__{arm}_s{s}")["pooled_acc"] for s in SEEDS]
        ax.bar(k, statistics.mean(ys), color=color)
        ax.text(k, statistics.mean(ys) + 0.15, " / ".join(f"{y:.1f}" for y in ys), ha="center", fontsize=6.5,
                color=pr.INK2)
    ax.set_ylim(40, 50)
    ax.set_xticks(range(len(ARMS)), ["Guard", "Candidate", "then FedHEP+", "then none"], fontsize=8)
    ax.set_title("No attack: accuracy (%)", fontsize=10)
    fig.suptitle("Acer, 15 clients, α 0.5, 3 attackers, deterministic; dotted line: 5%. Rounds 1-10 of each "
                 "handover run match its FedHEP-Guard twin exactly", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    pr.save(fig, "acer_c25_handover.png")


if __name__ == "__main__":
    main()
