"""Acer c28 complete (parts a and b, 2026-12-25; P123): the tiered screen on 8 seeds, and why it loses.

  python scripts/plot_c28b.py outputs

`guard_w5g6h20_tier` against the candidate (`guard_w5g6h20`) and the candidate with both screens after round 10
(`guard_w5g6h20_h10union`), stealth, sleeper (from round 10) and 2-on-1-off backdoors. Acer, deterministic, 15
clients, alpha 0.5, 3 attackers, seeds 42 / 123 / 7 / 1-5.
Top: backdoor success at round 30 per seed. Bottom: (d) success against the share of the attackers' attacking
rounds in which they were kept out, all six 8-seed arms; (e) attackers kept out per round under the stealth
backdoor; (f) honest clients isolated per run. Also saved: how often the screen sees the attackers it has not
isolated, by round, and a replay of the tiered runs' logged evidence with looser one-round cuts (a replay on logged
scores, not new runs). Writes docs/figures/acer_c28b_tiered_8seeds.png and docs/results/acer_c28b.json.
These runs are from before the fix of 2026-12-25: `plus.permanent: both` isolated on the critical layers alone
(scripts/replay_two_signal.py).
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
CONDS = c27a.CONDS
TIER = "guard_w5g6h20_tier"
MODELS = [("guard_w5g6h20", "Candidate", "o"), ("guard_w5g6h20_h10union", "Both screens after round 10", "^"),
          (TIER, "Tiered screen", "s")]
OTHERS = ["guard", "guard_w5g6h20_h10plus", "guard_w5g6h20_h10keep"]
CUTS = (0.75, 0.5, 0.35, 0.25)


def attacking(cond: str, r: int) -> bool:
    return r >= 10 if cond == "sleeper3" else r % 3 < 2 if cond == "onoff21" else True


def scores(m: dict, client: int) -> dict[int, float]:
    """The z each round that fed the client's union evidence (after fold and gates), from the logged evidence
    e_t = 0.7 e_(t-1) + 0.3 z_t. 0: the screen saw nothing unusual."""
    z, prev = {}, 0.0
    for d in m["diagnostics"]:
        e = d["evidence"].get(str(client))
        if e is not None:
            z[d["round"]], prev = (e - 0.7 * prev) / 0.3, e
    return z


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    arms = [m for m, _, _ in MODELS] + OTHERS
    raw, runs = {}, {}
    for m in arms:
        for c, _ in CONDS:
            for s in SEEDS:
                name = f"x19_a05__{c}__{m}_s{s}"
                x = raw[m, c, s] = json.loads((out / name / "metrics.json").read_text())
                att = set(x["attackers"])
                r = runs[m, c, s] = c27a.run(out, name)
                r["attackers_out"] = st.mean(len(set(d["excluded"]) & att) / len(att) for d in x["diagnostics"]
                                             if attacking(c, d["round"]))
                r["honest_out"] = st.mean(len(set(d["excluded"]) - att) / 12 for d in x["diagnostics"])

    summary = {}
    for m in arms:
        rr = [runs[m, c, s] for c, _ in CONDS for s in SEEDS]
        summary[m] = {"held": sum(r["asr"] <= 5 for r in rr), "runs": len(rr),
                      "held_by_condition": {c: sum(runs[m, c, s]["asr"] <= 5 for s in SEEDS) for c, _ in CONDS},
                      **{k: st.mean(r[v] for r in rr) for k, v in
                         [("accuracy", "acc"), ("honest_isolated", "honest"), ("honest_rounds_out", "honest_out"),
                          ("attacking_rounds_out", "attackers_out")]},
                      "attackers_isolated": st.mean(len(r["attackers_isolated"]) for r in rr)}
    bands = {}
    for lo, hi in [(0, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)]:
        rr = [r for r in runs.values() if lo <= r["attackers_out"] < hi]
        bands[f"{lo}-{min(hi, 1)}"] = {"runs": len(rr), "held": sum(r["asr"] <= 5 for r in rr)}

    seen = {}
    for lo in range(1, 30, 5):
        z = [v for x in (raw[TIER, "stealth3", s] for s in SEEDS) for a in x["attackers"]
             for r, v in scores(x, a).items()
             if lo <= r < lo + 5 and a not in x["diagnostics"][r - 1]["isolated"]]
        seen[f"{lo}-{lo + 4}"] = {"attacker_rounds": len(z), "below_-1.5": sum(v < -1.5 for v in z) / len(z),
                                  "no_evidence": sum(abs(v) < 1e-6 for v in z) / len(z)}
    replay = {}
    for cut in CUTS:
        a_out, h_out = [], []
        for c, _ in CONDS:
            for s in SEEDS:
                x = raw[TIER, c, s]
                att = set(x["attackers"])
                low = {d["round"]: set(d["excluded"]) | {int(i) for i, e in d["evidence"].items() if e < -cut}
                       for d in x["diagnostics"]}
                a_out.append(st.mean(len(v & att) / 3 for r, v in low.items() if attacking(c, r)))
                h_out.append(st.mean(len(v - att) / 12 for v in low.values()))
        replay[cut] = {"attacking_rounds_out": st.mean(a_out), "honest_rounds_out": st.mean(h_out),
                       "runs_at_80%": sum(v >= 0.8 for v in a_out)}

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    width = 0.27
    for ax, (cond, title), letter in zip(axes[0], CONDS, "abc", strict=True):
        for k, (m, name, _) in enumerate(MODELS):
            ax.bar([i + (k - 1) * width for i in range(8)], [runs[m, cond, s]["asr"] for s in SEEDS],
                   width=width * 0.95, color=pr.SLOT[k],
                   label=f"{name}: {summary[m]['held_by_condition'][cond]} of 8 held")
        ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
        ax.set_ylim(0, 112)
        ax.set_xticks(range(8), [str(s) for s in SEEDS])
        ax.set_xlabel("seed")
        ax.set_title(f"({letter}) {title}")
        ax.legend(fontsize=9, loc="upper left")
    axes[0][0].set_ylabel("backdoor success at round 30 (%)")

    ax = axes[1][0]
    rest = [runs[m, c, s] for m in OTHERS for c, _ in CONDS for s in SEEDS]
    ax.scatter([100 * r["attackers_out"] for r in rest], [r["asr"] for r in rest], marker="x", s=26,
               color="#8a8984", linewidth=1.2, label="FedHEP-Guard, two other handovers")
    for k, (m, name, mark) in enumerate(MODELS):
        rr = [runs[m, c, s] for c, _ in CONDS for s in SEEDS]
        ax.scatter([100 * r["attackers_out"] for r in rr], [r["asr"] for r in rr], marker=mark, s=36,
                   color=pr.SLOT[k], edgecolor=pr.SURFACE, linewidth=0.6, label=name, zorder=3)
    ax.axvline(80, color=pr.INK2, linestyle="--", linewidth=1)
    ax.axhline(5, color=pr.INK2, linestyle=":", linewidth=1)
    ax.set_ylim(-3, 118)
    ax.set_xlabel("attacking rounds in which attackers were kept out (%)")
    ax.set_ylabel("backdoor success at round 30 (%)")
    ax.set_title("(d) Kept out 80% of the time: always held")
    ax.legend(fontsize=9, loc="upper right", frameon=True, facecolor=pr.SURFACE, edgecolor="none", framealpha=1)

    ax = axes[1][1]
    for k, (m, name, _) in enumerate(MODELS):
        if m == "guard_w5g6h20_h10union":
            continue
        xs = [raw[m, "stealth3", s] for s in SEEDS]
        kept_out = [100 * st.mean(len(set(x["diagnostics"][r]["excluded"]) & set(x["attackers"])) / 3 for x in xs)
                    for r in range(30)]
        ax.plot(range(1, 31), kept_out, color=pr.SLOT[k], linestyle="-" if k == 0 else "--", label=name)
    ax.set_ylim(0, 112)
    ax.set_xlabel("round")
    ax.set_ylabel("attackers kept out of the round (%)")
    ax.set_title("(e) Stealth backdoor: attackers get back in")
    ax.legend(fontsize=9, loc="lower right")

    ax = axes[1][2]
    for k, (m, _name, _) in enumerate(MODELS):
        v = summary[m]
        ax.bar(k, v["honest_isolated"], color=pr.SLOT[k], width=0.42)
        ax.text(k, v["honest_isolated"] + 0.12, f"{v['held']} of 24 held\n"
                f"{100 * v['honest_rounds_out']:.0f}% rounds out\naccuracy {v['accuracy']:.1f}%",
                ha="center", fontsize=9, color=pr.INK2)
    ax.set_xticks(range(3), ["Candidate", "Both screens\nafter round 10", "Tiered\nscreen"])
    ax.set_xlim(-0.65, 2.65)
    ax.set_ylim(0, 7.8)
    ax.set_ylabel("honest clients isolated per run")
    ax.set_title("(f) Honest clients isolated for good")
    fig.suptitle("Acer, 15 clients, α 0.5, 3 attackers, 30 rounds, deterministic, 8 seeds; "
                 "dotted line: 5% success (held at or below)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "acer_c28b_tiered_8seeds.png", dpi=130)
    res = {"summary": summary, "held_by_share_kept_out": bands, "tiered_stealth_attackers_seen": seen,
           "replay_looser_cut": replay, "runs": {f"{c}__{m}_s{s}": r for (m, c, s), r in runs.items()}}
    (ROOT / "docs" / "results" / "acer_c28b.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
