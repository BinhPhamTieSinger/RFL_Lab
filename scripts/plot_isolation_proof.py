"""The checks behind report chapter 12 (2027-01-01): can an honest client be isolated, and what sees a clean head?

  python scripts/plot_isolation_proof.py

Reads docs/results/isolation_proof.json (points from recorded CIFAR-100 uploads, CPU runs and run logs; its "about"
entry says which) and writes docs/figures/isolation_proof.png."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY, RED, GREEN, ORANGE = "#1F5FA8", "#8A8A8A", "#C0392B", "#2E7D32", "#E08A00"


def main() -> None:
    data = json.loads((ROOT / "docs/results/isolation_proof.json").read_text())
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left",
                         "legend.frameon": False, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 8.4), gridspec_kw=dict(wspace=0.34, hspace=0.5))
    (a, b), (c, d), (e, f) = axes
    rng = np.random.default_rng(0)

    names = list(data["row_sum"])
    for ax, key, cut, title in ((a, "old", 0.05, "Zero sum, old score"),
                                (b, "exact", 0.2, "Row sum, exact score")):
        for i, n in enumerate(names):
            v = np.maximum(data["row_sum"][n][key], 1e-6)
            trained = n.startswith(("Honest", "Trained"))
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=7, lw=0, alpha=0.7,
                       color=BLUE if n == "Honest" else RED, marker="o" if trained else "^")
        ax.axhline(cut, color="k", ls="--", lw=0.8)
        ax.text(-0.45, cut * 1.35, f"limit {cut:g}", fontsize=7)
        ax.set_yscale("log")
        ax.set_xticks(range(len(names)), [n.replace(" ", "\n", 1) for n in names], fontsize=6)
        ax.set_title(title)
        ax.set_ylabel("Error of the row sum")

    for bad, colour, marker, label in ((True, RED, "^", "attacker"), (False, BLUE, "o", "honest owner")):
        q = [p for p in data["accused"] if p["bad"] == bad]
        c.scatter([p["out"] for p in q], [p["acc"] for p in q], s=11 if bad else 20, color=colour, marker=marker,
                  lw=0, alpha=0.5 if bad else 1, label=f"{label} ({len(q)})", zorder=2 if bad else 3)
    x = np.array([-0.4, 0.95])
    c.plot(x, x + 0.1, "k--", lw=0.8)
    c.text(0.93, 0.62, "acquitted below\nthe line", ha="right", va="top", fontsize=7)
    c.set(xlim=x, ylim=(-0.4, 0.95), xlabel="Likeness to the outsiders' rows",
          ylabel="Likeness to the other accused", title="Who pushes the attacked class?")
    c.legend(loc="lower right", handletextpad=0.1)

    r = data["drift"]
    d.fill_between(r["rounds"], r["min"], r["median"], color=BLUE, alpha=0.15, lw=0)
    d.plot(r["rounds"], r["median"], color=BLUE, lw=1.4)
    d.plot(r["rounds"], r["q01"], color=BLUE, lw=0.9)
    d.plot(r["rounds"], r["min"], color=BLUE, lw=0.9, ls=":")
    for y, t in ((r["median"][-1], "median"), (r["q01"][-1], "lowest 1%"), (r["min"][-1], "lowest")):
        d.text(101, y, t, fontsize=7, va="center", color=BLUE)
    d.axhline(0, color="k", ls="--", lw=0.8)
    d.text(3, 0.02, "limit", fontsize=7)
    d.set(xlim=(0, 122), ylim=(-0.05, 1), xlabel="Round", ylabel="Cosine to its own past",
          title=f"Honest clients turn away ({r['client_runs']} client-runs)", xticks=range(0, 101, 20))

    colours = (RED, ORANGE, GREEN)
    for (name, points), colour, marker in zip(data["clean_head"].items(), colours, "^so", strict=True):
        rounds, success = zip(*points, strict=True)
        e.plot(rounds, success, color=colour, marker=marker, ms=4, lw=1.3, label=name)
    e.set(xlabel="Round", ylabel="Backdoor success (%)", title="Attackers with a clean head", ylim=(-2, 75),
          xticks=(5, 10, 15, 20))
    e.legend(loc="upper left")

    for i, s in enumerate(data["scan"]):
        for key, colour, marker, dx in (("honest", BLUE, "o", -0.12), ("attackers", RED, "^", 0.12)):
            v = s.get(key) or []
            f.scatter(np.full(len(v), i) + dx, v, s=14, color=colour, marker=marker, lw=0,
                      label={"honest": "honest", "attackers": "attackers"}[key] if i == 0 else None)
    f.axhline(15, color="k", ls="--", lw=0.8)
    f.text(-0.45, 16, "limit 15", fontsize=7)
    f.set_xticks(range(len(data["scan"])), [s["name"].split("round ")[-1] for s in data["scan"]])
    for x, t in ((1, "Backdoor in head"), (4, "Clean head"), (6.05, "50 clients")):
        f.text(x, 66, t, ha="center", fontsize=7)
    f.set(xlabel="Round", ylabel="Reaction above the median", ylim=(0, 71), title="Trigger scan of the trunk")
    f.legend(loc="center", bbox_to_anchor=(0.36, 0.62), handletextpad=0.1)

    for ax, letter in zip(axes.flat, "abcdef", strict=True):
        ax.text(-0.17, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(ROOT / "docs/figures/isolation_proof.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
