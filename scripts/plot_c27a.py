"""Acer c27a: the candidate for 10 rounds, then FedHEP+ with the evidence carried on, or FedHEP+'s screen added to
the candidate's (2026-12-22; P110-P115).

  python scripts/plot_c27a.py outputs

Backdoor success at round 30 per seed under the stealth, sleeper (from round 10) and 2-on-1-off backdoors, and with
no attack the accuracy and honest clients isolated, for the candidate (`guard_w5g6h20`), the plain handover
(`guard_w5g6h20_h10plus`, acer_c26), the handover keeping the evidence and the rewind (`guard_w5g6h20_h10keep`) and
the union of the two screens (`guard_w5g6h20_h10union`). Acer, deterministic, 15 clients, alpha 0.5, 3 attackers,
seeds 42 / 123 / 7. Writes docs/figures/acer_c27a_keep_union.png and docs/results/acer_c27a.json.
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
CONDS = [("stealth3", "Stealth backdoor"), ("sleeper3", "Sleeper (from round 10)"), ("onoff21", "2 on, 1 off")]
MODELS = [("guard_w5g6h20", "Candidate"),
          ("guard_w5g6h20_h10plus", "Then FedHEP+"),
          ("guard_w5g6h20_h10keep", "Then FedHEP+, evidence kept"),
          ("guard_w5g6h20_h10union", "Then both screens")]


def run(out: Path, name: str) -> dict:
    m = json.loads((out / name / "metrics.json").read_text())
    att = set(m["attackers"] or [])
    first: dict[int, int] = {}
    for r in m["detection"]:
        for c in r["isolated"]:
            first.setdefault(c, r["round"])
    last = m["history"][-1]
    return {"asr": last.get("asr"), "acc": last["pooled_acc"], "honest": sum(c not in att for c in first),
            "attackers_isolated": sorted(v for c, v in first.items() if c in att)}


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res = {m: {c: {s: run(out, f"x19_a05__{c}__{m}_s{s}") for s in SEEDS} for c, _ in [*CONDS, ("clean", "")]}
           for m, _ in MODELS}
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    width = 0.2
    for ax, (cond, title) in zip(axes, CONDS, strict=False):
        for k, (model, name) in enumerate(MODELS):
            vals = [res[model][cond][s]["asr"] for s in SEEDS]
            held = sum(v <= 5 for v in vals)
            ax.bar([i + (k - 1.5) * width for i in range(len(SEEDS))], vals, width=width * 0.95, color=pr.SLOT[k],
                   label=f"{name}: {held} of 3")
        ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
        ax.set_ylim(0, 110)
        ax.set_xticks(range(len(SEEDS)), [f"seed {s}" for s in SEEDS], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("backdoor success at round 30 (%)")
    ax = axes[3]
    summary = {}
    for k, (model, _name) in enumerate(MODELS):
        attacked = [res[model][c][s] for c, _ in CONDS for s in SEEDS]
        clean = [res[model]["clean"][s] for s in SEEDS]
        summary[model] = {"held": sum(r["asr"] <= 5 for r in attacked),
                          "accuracy_attacked": st.mean(r["acc"] for r in attacked),
                          "honest_attacked": st.mean(r["honest"] for r in attacked),
                          "accuracy_clean": st.mean(r["acc"] for r in clean),
                          "honest_clean": st.mean(r["honest"] for r in clean)}
        ax.bar(k, summary[model]["honest_clean"], color=pr.SLOT[k])
        ax.text(k, summary[model]["honest_clean"] + 0.15,
                f"{summary[model]['honest_clean']:.1f}\n{summary[model]['accuracy_clean']:.1f}%", ha="center",
                fontsize=8, color=pr.INK2)
    ax.set_xticks(range(len(MODELS)), ["Candidate", "Then\nFedHEP+", "Evidence\nkept", "Both\nscreens"],
                  fontsize=8)
    ax.set_ylim(0, 8.5)
    ax.set_ylabel("honest clients isolated per run")
    ax.set_title("No attack: honest isolated per run\n(label: count, accuracy at round 30)", fontsize=10)
    fig.suptitle("Acer, 15 clients, α 0.5, 3 attackers, deterministic, seeds 42 / 123 / 7 (acer_c19 / c21 twins, "
                 "acer_c26a, acer_c27a); dotted line: 5%", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "acer_c27a_keep_union.png", dpi=130)
    (ROOT / "docs" / "results" / "acer_c27a.json").write_text(json.dumps({"summary": summary, "runs": res},
                                                                         indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
