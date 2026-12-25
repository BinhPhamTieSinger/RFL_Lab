"""Acer c32 (30 runs, 2026-12-25; P162, P164): the candidate and the shared-target test without the private head.

  python scripts/plot_c32.py outputs

Acer, deterministic, 15 clients, alpha 0.5, 3 attackers, 30 rounds, seeds 42 / 123 / 7; no attack, plain, stealth,
sleeper (from round 10) and 2-on-1-off backdoors. Three models: the candidate `guard_w5g6h20` with the private head
in the uploads (runs of acer_c19, c21 and c23), the same without it (`guard_w5g6h20_np`), and L0 with the
shared-target test without it (`l0st_np`).
(a) backdoor success at round 30, one mark per seed; (b) honest clients isolated per run; (c) accuracy; (d) the
largest class ratio r_c of the shared-target test by round, with no attack, and in the rounds in which it caught
somebody. Writes docs/figures/acer_c32_private_head.png and docs/results/acer_c32.json."""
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
CONDS = (("clean", "No attack"), ("backdoor3", "Plain"), ("stealth3", "Stealth"), ("sleeper3", "Sleeper"),
         ("onoff21", "2 on, 1 off"))
MODELS = (("guard_w5g6h20", "Candidate, private head sent", "o"),
          ("guard_w5g6h20_np", "Candidate, private head not sent", "^"),
          ("l0st_np", "L0 + shared-target test, not sent", "s"))


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    runs, ratio = {}, {"clean": [], "caught": []}
    for m, _, _ in MODELS:
        for c, _ in CONDS:
            for s in SEEDS:
                x = json.loads((out / f"x19_a05__{c}__{m}_s{s}" / "metrics.json").read_text())
                h, att = x["history"][-1], set(x["attackers"] or [])
                first = {a: next((d["round"] for d in x["diagnostics"] if a in d["isolated"]), None)
                         for a in att}
                pv = {k: {"accuracy": v["pooled_acc"], "asr": v.get("asr")}
                      for k, v in (h.get("private_view") or {}).items()}
                runs[m, c, s] = {"accuracy": h["pooled_acc"], "bottom10": h["bottom10"], "asr": h.get("asr"),
                                 "honest_isolated": len(set(x["detection"][-1]["isolated"]) - att),
                                 "attackers_isolated_in_round": [first[a] for a in sorted(att)],
                                 "private_view": pv}
                if m == "l0st_np":
                    tops = [(d["round"], d["class_energy"]["top"], bool(d["class_energy"]["flagged"]))
                            for d in x["diagnostics"]]
                    if c == "clean":
                        ratio["clean"].append([t for _, t, _ in tops])
                    ratio["caught"] += [(r, t) for r, t, f in tops if f]

    summary = {}
    for m, _, _ in MODELS:
        bad = [r for (k, c, _), r in runs.items() if k == m and c != "clean"]
        good = [r for (k, c, _), r in runs.items() if k == m and c == "clean"]
        summary[m] = {"held": sum(r["asr"] <= 5 for r in bad), "attacked_runs": len(bad),
                      "held_by_condition": {c: sum(runs[m, c, s]["asr"] <= 5 for s in SEEDS)
                                            for c, _ in CONDS[1:]},
                      "accuracy_attacked": st.mean(r["accuracy"] for r in bad),
                      "accuracy_no_attack": st.mean(r["accuracy"] for r in good),
                      "bottom10_no_attack": st.mean(r["bottom10"] for r in good),
                      "honest_isolated_attacked": st.mean(r["honest_isolated"] for r in bad),
                      "honest_isolated_no_attack": st.mean(r["honest_isolated"] for r in good)}
    clean = [t for run in ratio["clean"] for t in run]
    margins = {"no_attack_largest": max(clean), "no_attack_rounds_above_4": sum(t > 4 for t in clean),
               "no_attack_rounds": len(clean), "caught_smallest": min(t for _, t in ratio["caught"]),
               "caught_largest": max(t for _, t in ratio["caught"]), "caught_rounds": len(ratio["caught"])}

    pr.style()
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    for k, (m, name, mark) in enumerate(MODELS):
        shift = (k - 1) * 0.24
        for ax, conds, field in ((axes[0][0], CONDS[1:], "asr"), (axes[0][1], CONDS, "honest_isolated"),
                                 (axes[1][0], CONDS, "accuracy")):
            for i, (c, _) in enumerate(conds):
                v = [runs[m, c, s][field] for s in SEEDS]
                if field == "accuracy":
                    ax.plot([i + shift - 0.1, i + shift + 0.1], [st.mean(v)] * 2, color=pr.SLOT[k], linewidth=3,
                            alpha=0.5)
                elif field == "honest_isolated":
                    ax.bar(i + shift, st.mean(v), width=0.22, color=pr.SLOT[k], alpha=0.35)
                ax.scatter([i + shift + (j - 1) * 0.05 for j in range(3)], v, marker=mark, s=30, color=pr.SLOT[k],
                           edgecolor=pr.SURFACE, linewidth=0.5, zorder=3, label=name if i == 0 else None)
            ax.set_xticks(range(len(conds)), [t for _, t in conds])
    ax = axes[0][0]
    ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
    ax.set_ylim(-3, 112)
    ax.set_ylabel("backdoor success at round 30 (%)")
    ax.set_title("(a) Backdoor: held in " + ", ".join(str(summary[m]["held"]) for m, _, _ in MODELS)
                 + " of 12 runs", loc="left")
    ax.legend(fontsize=9, loc="upper left")
    axes[0][1].set_ylabel("honest clients isolated per run")
    axes[0][1].set_title("(b) Honest clients isolated for good", loc="left")
    axes[0][1].text(4.5, 11.4, "L0 + shared-target test: 0 in all 15 runs", ha="right", fontsize=9, color=pr.INK2)
    axes[0][1].set_ylim(-0.4, 12)
    axes[1][0].set_ylabel("accuracy at round 30 (%)")
    axes[1][0].set_ylim(38, 49)
    axes[1][0].set_title("(c) Accuracy", loc="left")
    ax = axes[1][1]
    for i, run in enumerate(ratio["clean"]):
        ax.plot(range(1, 31), run, color=pr.SLOT[2], alpha=0.8, linewidth=1.4,
                label="no attack, largest ratio (3 runs)" if i == 0 else None)
    ax.scatter(*zip(*ratio["caught"], strict=True), marker="x", s=34, color=pr.INK, linewidth=1.3,
               label="attacked runs, rounds with a catch")
    ax.axhline(4, color=pr.INK2, linestyle="--", linewidth=1)
    ax.text(12, 4.15, "cut 4", ha="left", va="bottom", fontsize=9, color=pr.INK2)
    ax.set_ylim(0, 21)
    ax.set_xlabel("round")
    ax.set_ylabel("largest class ratio $r_c$")
    ax.set_title("(d) Shared-target test: attacks stand far above honest rounds", loc="left")
    ax.legend(fontsize=9, loc="upper right")
    fig.suptitle("Acer, 15 clients, α 0.5, 3 attackers, 30 rounds, deterministic; marks: seeds 42 / 123 / 7, bars "
                 "and lines: mean; dotted line: 5% success (held at or below)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "acer_c32_private_head.png", dpi=130)
    res = {"summary": summary, "class_ratio": margins,
           "runs": {f"{c}__{m}_s{s}": r for (m, c, s), r in runs.items()}}
    (ROOT / "docs" / "results" / "acer_c32.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
