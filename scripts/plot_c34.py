"""Acer c34 (100 rounds, 2026-12-27): why the undo test isolates honest clients late, and the repaired score.

  python scripts/plot_c34.py outputs

Runs of `h6_np` with no attack, 15 and 30 clients, alpha 0.5, from acer_c34. (a) the undo score of the median
client by round; (b) seed 42 at 15 clients: the lowest honest score under the present rule (running mean, as a
share of the median client's) and as the slope on the group's median (`plus.undo_weighted`), recomputed from the
logged agreements. Writes docs/figures/acer_c34_undo_100_rounds.png."""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, GREY, RED = "#1F5FA8", "#7A7A7A", "#C0392B"


def own_scores(metrics):
    """Per client the agreement of each round, taken back out of the logged running mean."""
    out, before = {}, {}
    for d in metrics["diagnostics"]:
        for c, mean in ((d.get("undo_test") or {}).get("agreement") or {}).items():
            n, total = before.get(c, (0, 0.0))
            out.setdefault(c, {})[d["round"]] = mean * (n + 1) - total
            before[c] = (n + 1, mean * (n + 1))
    return out


def scores(own):
    rounds = sorted({t for s in own.values() for t in s})
    group = {t: st.median(s[t] for s in own.values() if t in s) for t in rounds}
    present, slope = [], []
    for t in rounds:
        here = [s for s in own.values() if t in s]
        means = [st.mean(s[u] for u in s if u <= t) for s in here]
        weight = sum(group[u] ** 2 for u in rounds if u <= t)
        present.append(min(means) / st.median(means))
        slope.append(min(sum(s[u] * group[u] for u in s if u <= t) / weight for s in here))
    return rounds, list(group.values()), present, slope


def main(folder):
    plt.rcParams.update({"font.size": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 9, "axes.titlelocation": "left"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.32})
    for path in sorted(Path(folder).glob("x34_n*a05__clean__h6_np_s*/metrics.json")):
        small = "n15" in path.parent.name
        rounds, group, present, slope = scores(own_scores(json.loads(path.read_text())))
        a.plot(rounds, group, color=BLUE if small else GREY, lw=1.1, ls="-" if small else "--")
        if small and path.parent.name.endswith("s42"):
            b.plot(rounds, slope, color=BLUE, lw=1.6)
            b.plot(rounds, present, color=RED, lw=1.6, ls="--")
            print("seed 42: lowest slope", round(min(slope), 2), "| present rule below 0.15 first in round",
                  next(t for t, x in zip(rounds, present, strict=True) if x < 0.15))
    a.axhline(0, color="black", lw=0.8)
    a.set(xlim=(0, 104), xlabel="Round", ylabel="Agreement with the shared head\n(median client of the round)",
          title="At 15 clients the yardstick falls below zero")
    a.margins(y=0.08)
    a.text(78, -0.085, "15 clients", color=BLUE, fontsize=8)
    a.text(58, 0.072, "30 clients", color="#5C5C5C", fontsize=8)
    b.axhline(0.15, color="black", lw=0.8)
    b.set(xlim=(0, 104), ylim=(-0.12, 1), xlabel="Round", ylabel="Lowest honest score",
          title="Seed 42: lowest honest client")
    b.text(52, 0.655, "slope (repair)", color=BLUE, fontsize=8)
    b.text(8, 0.34, "share of the running\nmean (present rule)", color=RED, fontsize=8, va="center")
    b.text(2, 0.075, "limit 0.15", fontsize=8)
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(Path(__file__).parent.parent / "docs/figures/acer_c34_undo_100_rounds.png", dpi=300,
                bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1])
