"""Acer c33 (25 runs, 2026-12-26; P180-P182): the two checks of the shared head on five new seeds.

  python scripts/plot_c33.py outputs

Acer, deterministic, 15 clients, alpha 0.5, 3 attackers, 30 rounds, private head not sent. L0 with the
shared-target test and the zero-sum check (`l0z_np`, seeds 1-5) beside its runs of acer_c32 (`l0st_np`, seeds
42 / 123 / 7, without the zero-sum check) and, on the same eight seeds, FedHEP-Guard and the candidate
(`guard_w5g6h20`), both with the private head in the uploads.
(a) backdoor success at round 30, one mark per seed; (b) honest clients isolated per run; (c) the largest class
ratio of the shared-target test by round. Writes docs/figures/acer_c33_two_checks.png and
docs/results/acer_c33.json."""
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
CONDS = (("stealth3", "Stealth"), ("sleeper3", "Sleeper\n(from round 10)"), ("onoff21", "2 rounds on,\n1 off"))
MODELS = (("guard", "FedHEP-Guard", "o", 2), ("guard_w5g6h20", "Candidate (gates 6 / 20)", "^", 1),
          ("two", "L0 + the two checks", "D", 0))


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    runs, raw = {}, {}
    for m, _, _, _ in MODELS:
        for c in ("clean", *(c for c, _ in CONDS), "row3"):
            for s in SEEDS:
                name = ("l0z_np" if s < 6 else "l0st_np") if m == "two" else m
                p = out / f"x19_a05__{c}__{name}_s{s}" / "metrics.json"
                if not p.exists():
                    continue
                x = raw[m, c, s] = json.loads(p.read_text())
                h, att = x["history"][-1], set(x["attackers"] or [])
                out_for_good = set(x["detection"][-1]["isolated"])
                runs[m, c, s] = {"run": p.parent.name, "accuracy": h["pooled_acc"], "bottom10": h["bottom10"],
                                 "asr": h.get("asr"), "attackers_isolated": len(out_for_good & att),
                                 "honest_isolated": len(out_for_good - att)}
    summary = {}
    for m, _, _, _ in MODELS:
        bad = [runs[m, c, s] for c, _ in CONDS for s in SEEDS]
        summary[m] = {"runs": len(bad), "held": sum(r["asr"] <= 5 for r in bad),
                      "asr_mean": st.mean(r["asr"] for r in bad), "asr_worst": max(r["asr"] for r in bad),
                      "attackers_isolated": sum(r["attackers_isolated"] for r in bad),
                      "honest_isolated_per_run": st.mean(r["honest_isolated"] for r in bad),
                      "accuracy": st.mean(r["accuracy"] for r in bad)}
    quiet, caught = {}, []       # round -> [largest ratio with no catch], (round, ratio) with a catch
    clean = []
    for (m, c, _), x in raw.items():
        if m != "two":
            continue
        tops = [(d["round"], d["class_energy"]["top"], bool(d["class_energy"]["flagged"]))
                for d in x["diagnostics"]]
        caught += [(r, t) for r, t, f in tops if f]
        for r, t, f in tops:
            if not f:
                quiet.setdefault(r, []).append(t)
        if c == "clean":
            clean.append([t for _, t, _ in tops])
    every = [t for v in quiet.values() for t in v]
    margins = {"caught_smallest": min(t for _, t in caught), "caught_largest": max(t for _, t in caught),
               "caught_rounds": len(caught), "quiet_rounds": len(every), "quiet_largest": max(every),
               "quiet_rounds_above_4": sum(t > 4 for t in every)}

    pr.style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    for k, (m, name, mark, slot) in enumerate(MODELS):
        shift = (k - 1) * 0.26
        for ax, field in ((axes[0], "asr"), (axes[1], "honest_isolated")):
            for i, (c, _) in enumerate(CONDS):
                v = [runs[m, c, s][field] for s in SEEDS]
                ax.bar(i + shift, st.mean(v), width=0.24, color=pr.SLOT[slot], alpha=0.25)
                ax.scatter([i + shift + (j - 3.5) * 0.026 for j in range(8)], v, marker=mark, s=24, linewidth=0.5,
                           color=pr.SLOT[slot], edgecolor=pr.SURFACE, zorder=3, label=name if i == 0 else None)
            ax.set_xticks(range(3), [t for _, t in CONDS])
    axes[0].axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
    axes[0].set_ylabel("Backdoor success at round 30 (%)")
    axes[0].set_title("(a) Held at or below 5%: " + ", ".join(str(summary[m]["held"]) for m, *_ in MODELS)
                      + " of 24")
    axes[1].set_ylabel("Honest clients isolated per run")
    axes[1].set_title("(b) Honest clients isolated (of 12)")
    ax = axes[2]
    for i, run in enumerate(clean):
        ax.plot(range(1, 31), run, color=pr.SLOT[0], alpha=0.55, linewidth=1.2,
                label=f"no attack ({len(clean)} runs)" if i == 0 else None)
    ax.plot(sorted(quiet), [max(quiet[r]) for r in sorted(quiet)], color=pr.INK2, linewidth=1.1, linestyle="-.",
            label="largest in any run without a catch")
    ax.scatter(*zip(*caught, strict=True), marker="x", s=30, color=pr.INK, linewidth=1.2, label="attackers caught")
    ax.axhline(4, color=pr.INK2, linestyle="--", linewidth=1)
    ax.text(30.4, 3.25, "limit 4", va="center", fontsize=9, color=pr.INK2)
    ax.set(xlabel="Round", ylabel="Largest class ratio $r_c$", xlim=(0, 34), ylim=(0, 20.5))
    ax.set_title("(c) The score rises without any attacker")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.31, 0), ncol=3)
    fig.savefig(ROOT / "docs" / "figures" / "acer_c33_two_checks.png", dpi=130)
    res = {"summary": summary, "class_ratio": margins,
           "runs": {f"{c}__{r['run'].split('__')[2]}": r for (_, c, _), r in runs.items()}}
    (ROOT / "docs" / "results" / "acer_c33.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
