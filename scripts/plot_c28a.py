"""Acer c28a: the tiered screen on the candidate (2026-12-24; P123, P124).

  python scripts/plot_c28a.py outputs

`guard_w5g6h20_tier` = the candidate with `plus.permanent: both` (isolation for good only when both signals' own
evidence trackers cross the cut), `plus.transient_cut: 0.75` (left out for the round when the union evidence is
below -0.75) and `plus.clip_median: true`. Compared with the candidate (`guard_w5g6h20`) and both screens after
round 10 (`guard_w5g6h20_h10union`). Acer, deterministic, 15 clients, alpha 0.5, 3 attackers, seeds 42 / 123 / 7.
Left: backdoor success at round 30 per run. Right: honest clients isolated per run, and the share of honest
client-rounds left out of the Global step (isolated or left out that round). Writes
docs/figures/acer_c28a_tiered.png and docs/results/acer_c28a.json.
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
SEEDS = (42, 123, 7)
CONDS = [("backdoor3", "plain"), ("stealth3", "stealth"), ("sleeper3", "sleeper"), ("onoff21", "2 on / 1 off")]
MODELS = [("guard_w5g6h20", "Candidate"), ("guard_w5g6h20_h10union", "Both screens after round 10"),
          ("guard_w5g6h20_tier", "Tiered screen")]


def honest_out(out: Path, name: str) -> float:
    m = json.loads((out / name / "metrics.json").read_text())
    att = set(m["attackers"] or [])
    honest = 15 - len(att)   # x19 runs: 15 clients
    return st.mean(len(set(d["excluded"]) - att) / honest for d in m["diagnostics"])


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [2.4, 0.7, 0.7]})
    runs = [(c, s) for c, _ in CONDS for s in SEEDS]
    width = 0.27
    res: dict = {}
    for k, (model, name) in enumerate(MODELS):
        got = {}
        for c, s in [*runs, *(("clean", s) for s in SEEDS)]:
            path = out / f"x19_a05__{c}__{model}_s{s}" / "metrics.json"
            if path.exists():
                r = c27a.run(out, f"x19_a05__{c}__{model}_s{s}")
                r["honest_out"] = honest_out(out, f"x19_a05__{c}__{model}_s{s}")
                got[f"{c}_s{s}"] = r
        res[model] = got
        vals = [got[f"{c}_s{s}"]["asr"] if f"{c}_s{s}" in got else 0 for c, s in runs]
        held = sum(got[f"{c}_s{s}"]["asr"] <= 5 for c, s in runs if f"{c}_s{s}" in got)
        n = sum(f"{c}_s{s}" in got for c, s in runs)
        axes[0].bar([i + (k - 1) * width for i in range(len(runs))], vals, width=width * 0.95, color=pr.SLOT[k],
                    label=f"{name}: {held} of {n} held")
    axes[0].axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
    axes[0].set_xticks(range(len(runs)), [f"{dict(CONDS)[c]}\n{s}" for c, s in runs], fontsize=7.5)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("backdoor success at round 30 (%)")
    axes[0].set_title("Backdoor success per run (condition, seed); the plain backdoor was not run for the union",
                      fontsize=10)
    axes[0].legend(fontsize=8, loc="upper left")
    summary = {}
    for k, (model, _name) in enumerate(MODELS):
        rr = list(res[model].values())
        summary[model] = {"held": sum(r["asr"] is not None and r["asr"] <= 5 for r in rr),
                          "attacked": sum(r["asr"] is not None for r in rr),
                          "honest_isolated": st.mean(r["honest"] for r in rr),
                          "honest_rounds_out": st.mean(r["honest_out"] for r in rr),
                          "accuracy": st.mean(r["acc"] for r in rr)}
        axes[1].bar(k, summary[model]["honest_isolated"], color=pr.SLOT[k])
        axes[2].bar(k, 100 * summary[model]["honest_rounds_out"], color=pr.SLOT[k])
    for ax, title, ylabel in [(axes[1], "Honest clients isolated", "per run"),
                              (axes[2], "Honest client-rounds left out", "% of rounds (isolated or left out)")]:
        ax.set_xticks(range(len(MODELS)), ["Candidate", "Both\nscreens", "Tiered"], fontsize=8)
        ax.set_title(title + "\n(all 15 runs per model)", fontsize=10)
        ax.set_ylabel(ylabel)
    fig.suptitle("Acer, 15 clients, α 0.5, 3 attackers, deterministic, seeds 42 / 123 / 7 (acer_c19 / c21 twins, "
                 "acer_c27a, acer_c28a); dotted line: 5%", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "acer_c28a_tiered.png", dpi=130)
    (ROOT / "docs" / "results" / "acer_c28a.json").write_text(json.dumps({"summary": summary, "runs": res},
                                                                         indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
