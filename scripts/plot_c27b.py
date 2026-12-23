"""Acer c27 complete (parts a and b, 2026-12-23; P110-P115): the candidate, the plain handover to FedHEP+ and the
two handovers that keep what the strict screen knows, on all 8 seeds.

  python scripts/plot_c27b.py outputs

Backdoor success at round 30 per seed under the stealth, sleeper (from round 10) and 2-on-1-off backdoors, and
honest clients isolated per run under those backdoors, for `guard_w5g6h20`, `guard_w5g6h20_h10plus`,
`guard_w5g6h20_h10keep` and `guard_w5g6h20_h10union`. Acer, deterministic, 15 clients, alpha 0.5, 3 attackers,
seeds 42 / 123 / 7 / 1-5. Writes docs/figures/acer_c27b_keep_union_8seeds.png and docs/results/acer_c27b.json.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_c27a as c27a  # noqa: E402

pr = c27a.pr
plt = pr.plt
ROOT = c27a.ROOT
SEEDS = (42, 123, 7, 1, 2, 3, 4, 5)


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res = {m: {c: {s: c27a.run(out, f"x19_a05__{c}__{m}_s{s}") for s in SEEDS} for c, _ in c27a.CONDS}
           for m, _ in c27a.MODELS}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1.3, 1.3, 1.3, 0.9]})
    width = 0.2
    summary = {}
    for ax, (cond, title) in zip(axes, c27a.CONDS, strict=False):
        for k, (model, name) in enumerate(c27a.MODELS):
            vals = [res[model][cond][s]["asr"] for s in SEEDS]
            held = sum(v <= 5 for v in vals)
            ax.bar([i + (k - 1.5) * width for i in range(len(SEEDS))], vals, width=width * 0.95, color=pr.SLOT[k],
                   label=f"{name}: {held} of 8")
        ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
        ax.set_ylim(0, 110)
        ax.set_xticks(range(len(SEEDS)), [str(s) for s in SEEDS], fontsize=8)
        ax.set_xlabel("seed", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("backdoor success at round 30 (%)")
    ax = axes[3]
    for k, (model, _name) in enumerate(c27a.MODELS):
        runs = [res[model][c][s] for c, _ in c27a.CONDS for s in SEEDS]
        summary[model] = {"held": sum(r["asr"] <= 5 for r in runs), "runs": len(runs),
                          "accuracy": st.mean(r["acc"] for r in runs),
                          "honest": st.mean(r["honest"] for r in runs)}
        ax.bar(k, summary[model]["honest"], color=pr.SLOT[k])
        ax.text(k, summary[model]["honest"] + 0.12,
                f"{summary[model]['held']} of 24\n{summary[model]['accuracy']:.1f}%", ha="center", fontsize=8,
                color=pr.INK2)
    ax.set_xticks(range(len(c27a.MODELS)), ["Candidate", "Then\nFedHEP+", "Evidence\nkept", "Both\nscreens"],
                  fontsize=8)
    ax.set_ylim(0, 7.5)
    ax.set_ylabel("honest clients isolated per run")
    ax.set_title("Under the three backdoors: honest isolated\n(label: runs held, accuracy at round 30)",
                 fontsize=10)
    fig.suptitle("Acer, 15 clients, α 0.5, 3 attackers, deterministic, 8 seeds (acer_c19 / c21 / c23 twins, "
                 "acer_c26, acer_c27); dotted line: 5%", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "acer_c27b_keep_union_8seeds.png", dpi=130)
    (ROOT / "docs" / "results" / "acer_c27b.json").write_text(json.dumps({"summary": summary, "runs": res},
                                                                         indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
