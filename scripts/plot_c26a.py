"""Acer c26a: the candidate for 10 rounds, then FedHEP+ (2026-12-20; P108, P109).

  python scripts/plot_c26a.py outputs

Per seed, the candidate (window 5, gates 6 / 20; acer_c19/c21) against the same model handing over to FedHEP+'s
screen after round 10 (guard_w5g6h20_h10plus): backdoor success and accuracy at round 30 under the plain backdoor,
accuracy with no attack, and honest clients isolated per run. Acer, deterministic, 15 clients, alpha 0.5,
3 attackers, seeds 42 / 123 / 7. Writes docs/figures/acer_c26a_candidate_handover.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_results as pr  # noqa: E402

plt = pr.plt
SEEDS = (42, 123, 7)
ARMS = [("guard_w5g6h20", "Candidate", pr.SLOT[1]),
        ("guard_w5g6h20_h10plus", "Candidate, then FedHEP+ from round 11", pr.SLOT[2])]


def run(out: Path, name: str) -> tuple[dict, int]:
    m = json.loads((out / name / "metrics.json").read_text())
    first: dict[int, int] = {}
    for r in m["detection"]:
        for c in r["isolated"]:
            first.setdefault(c, r["round"])
    honest = sum(c not in set(m["attackers"] or []) for c in first)
    return m["history"][-1], honest


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    panels = [("backdoor3", "asr", "Plain backdoor: success at round 30 (%)", (0, 6)),
              ("backdoor3", "pooled_acc", "Plain backdoor: accuracy (%)", (38, 50)),
              ("clean", "pooled_acc", "No attack: accuracy (%)", (38, 50))]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (cond, key, title, ylim) in zip(axes, panels, strict=True):
        for k, (arm, name, color) in enumerate(ARMS):
            for i, s in enumerate(SEEDS):
                last, honest = run(out, f"x19_a05__{cond}__{arm}_s{s}")
                y = last.get(key) or 0.0
                x = i + (k - 0.5) * 0.38
                ax.bar(x, y, width=0.36, color=color, label=name if i == 0 else None)
                ax.text(x, y + (ylim[1] - ylim[0]) * 0.01, f"{y:.1f}\n{honest} honest", ha="center", fontsize=7,
                        color=pr.INK2)
        if key == "asr":
            ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
        ax.set_ylim(*ylim)
        ax.set_xticks(range(3), [f"seed {s}" for s in SEEDS])
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Acer, 15 clients, α 0.5, 3 attackers, deterministic. Under each bar: honest clients isolated in "
                 "the run. Rounds 1-10 of each handover run match its candidate twin exactly", fontsize=10, x=0.01,
                 ha="left")
    fig.tight_layout()
    pr.save(fig, "acer_c26a_candidate_handover.png")


if __name__ == "__main__":
    main()
