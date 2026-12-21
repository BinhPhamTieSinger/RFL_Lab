"""Acer c26b: the candidate for 10 rounds, then FedHEP+, on eight seeds (2026-12-21; P106, P107, P109).

  python scripts/plot_c26b.py outputs

Backdoor success at round 30 per seed under the stealth, sleeper (from round 10) and 2-on-1-off backdoors for
FedHEP-Guard (`guard`), the candidate (`guard_w5g6h20`) and the candidate handing over to FedHEP+ after round 10
(`guard_w5g6h20_h10plus`). Acer, deterministic, 15 clients, alpha 0.5, 3 attackers; seeds 42 / 123 / 7 from acer_c19
(twins) and 1-5 from acer_c23. Writes docs/figures/acer_c26b_candidate_handover_seeds.png and
docs/results/acer_c26b.json.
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
SEEDS = (42, 123, 7, 1, 2, 3, 4, 5)
CONDS = [("stealth3", "Stealth backdoor"), ("sleeper3", "Sleeper (from round 10)"), ("onoff21", "2 on, 1 off")]
MODELS = [("guard", "FedHEP-Guard"), ("guard_w5g6h20", "Candidate"),
          ("guard_w5g6h20_h10plus", "Candidate, then FedHEP+ from round 11")]


def run(out: Path, name: str) -> dict:
    m = json.loads((out / name / "metrics.json").read_text())
    att = set(m["attackers"] or [])
    first: dict[int, int] = {}
    for r in m["detection"]:
        for c in r["isolated"]:
            first.setdefault(c, r["round"])
    last = m["history"][-1]
    return {"asr": last["asr"], "acc": last["pooled_acc"], "honest": sum(c not in att for c in first),
            "attackers_isolated": sorted(v for c, v in first.items() if c in att)}


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res = {m: {c: {s: run(out, f"x19_a05__{c}__{m}_s{s}") for s in SEEDS} for c, _ in CONDS} for m, _ in MODELS}
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 0.8]})
    for ax, (cond, title) in zip(axes, CONDS):
        for k, (model, name) in enumerate(MODELS):
            vals = [res[model][cond][s]["asr"] for s in SEEDS]
            held = sum(v <= 5 for v in vals)
            ax.bar([i + (k - 1) * 0.27 for i in range(len(SEEDS))], vals, width=0.25, color=pr.SLOT[k],
                   label=f"{name}: {held} of 8")
        ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(len(SEEDS)), [f"seed {s}" for s in SEEDS], rotation=45, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("backdoor success at round 30 (%)")
    ax = axes[3]
    summary = {}
    for k, (model, name) in enumerate(MODELS):
        runs = [res[model][c][s] for c, _ in CONDS for s in SEEDS]
        summary[model] = {"held": sum(r["asr"] <= 5 for r in runs), "accuracy": st.mean(r["acc"] for r in runs),
                          "honest_per_run": st.mean(r["honest"] for r in runs),
                          "attackers_isolated": sum(len(r["attackers_isolated"]) for r in runs)}
        ax.bar(k, summary[model]["held"], color=pr.SLOT[k])
        ax.text(k, summary[model]["held"] + 0.4, f"{summary[model]['held']} of 24\n{summary[model]['accuracy']:.1f}%"
                f"\n{summary[model]['honest_per_run']:.1f} honest", ha="center", fontsize=7.5, color=pr.INK2)
    ax.set_xticks(range(3), ["FedHEP-Guard", "Candidate", "Cand. + FedHEP+"], fontsize=8)
    ax.set_ylim(0, 28)
    ax.set_title("Runs held; accuracy and honest\nisolations per run (all 24)", fontsize=10)
    fig.suptitle("Acer, 15 clients, α 0.5, 3 attackers, deterministic; seeds 42 / 123 / 7 (acer_c19) and 1-5 "
                 "(acer_c23, acer_c26b); dotted line: 5%", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "acer_c26b_candidate_handover_seeds.png", dpi=130)
    (ROOT / "docs" / "results" / "acer_c26b.json").write_text(json.dumps({"summary": summary, "runs": res},
                                                                         indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
