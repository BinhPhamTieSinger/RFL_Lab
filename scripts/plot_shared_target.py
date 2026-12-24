"""Figure of the shared-target pilot (scripts/shared_target_pilot.py plot; log 2026-12-24).

Left: one client at a time. Each point is one upload: the largest concentrated share of any class row. Middle: the
federation. Each point is one round: the highest class ratio divided by the third highest, for the attacked class and
for the honest clients of the same rounds alone. Right: attackers found and honest uploads flagged on seeds the rule
was not calibrated on, plus the no-attack run. Writes docs/figures/shared_target_pilot.png."""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_c27a as c27a  # noqa: E402

pr = c27a.pr
plt = pr.plt
GROUPS = [("15\nα 0.5", ("15 clients, α 0.5, seed 7", "15 clients, α 0.5, seed 42",
                          "15 clients, α 0.5, seeds 123, 1-5")),
          ("20\nα 0.2", ("20 clients, α 0.2",)), ("30\nα 0.1", ("30 clients, α 0.1",)),
          ("50\nα 0.1", ("50 clients, α 0.1", "50 clients, α 0.1, seed 42")),
          ("15\nα 0.05", ("15 clients, α 0.05", "15 clients, α 0.05, seeds 42, 123"))]
CLEAN = "no attack, rounds 1-30"


def plot(res: dict) -> None:
    pr.style()
    bad, good = pr.SLOT[1], pr.SLOT[0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    rng = random.Random(0)

    def jitter(x: float, n: int) -> list[float]:
        return [x + rng.uniform(-0.13, 0.13) for _ in range(n)]

    for g, (_, sets) in enumerate(GROUPS):
        rounds = [r for r in res["rounds"] if r["set"] in sets]
        for key, dx, color, marker in (("top_share_honest", -0.18, good, "o"),
                                       ("top_share_attackers", 0.18, bad, "^")):
            v = [s for r in rounds for s in r[key]]
            axes[0].scatter(jitter(g + dx, len(v)), v, s=16, color=color, marker=marker, alpha=0.55, linewidths=0)
        for value, dx, color, marker in ((lambda r: r["honest_ratio"] / r["honest_third"], -0.18, good, "o"),
                                         (lambda r: r["target_ratio"] / r["third_ratio"], 0.18, bad, "^")):
            v = [value(r) for r in rounds]
            axes[1].scatter(jitter(g + dx, len(v)), v, s=30, color=color, marker=marker, alpha=0.8, linewidths=0)
    v = [r["honest_ratio"] / r["honest_third"] for r in res["rounds"] if r["set"] == CLEAN]
    axes[1].scatter(jitter(len(GROUPS), len(v)), v, s=30, color=good, alpha=0.8, linewidths=0)
    v = [s for r in res["rounds"] if r["set"] == CLEAN for s in r["top_share_honest"]]
    axes[0].scatter(jitter(len(GROUPS), len(v)), v, s=16, color=good, alpha=0.4, linewidths=0)
    for ax in axes[:2]:
        ax.set_xticks(range(len(GROUPS) + 1), [n for n, _ in GROUPS] + ["15\nα 0.5\nno attack"])
        ax.set_xlabel("Number of clients and label skew α")
    axes[0].scatter([], [], s=30, color=bad, marker="^", label="attacker's upload")
    axes[0].scatter([], [], s=30, color=good, label="honest upload")
    axes[0].set_ylabel("Largest share of one class row")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_title("One client at a time: the two groups overlap", loc="left")
    axes[1].scatter([], [], s=30, color=bad, marker="^", label="attacked class")
    axes[1].scatter([], [], s=30, color=good, label="highest class, honest clients only")
    axes[1].axhline(2.5, color=pr.INK2, linestyle=":", linewidth=1)
    axes[1].text(5.45, 2.62, "2.5: caught above", ha="right", va="bottom", color=pr.INK2)
    axes[1].set_yscale("log")
    axes[1].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[1].minorticks_off()
    axes[1].set_ylim(0.9, 34)
    axes[1].set_ylabel("Class ratio, relative to the third-highest class")
    axes[1].set_title("Summed over the federation: they separate", loc="left")

    names = list(res["held out"])
    clean = res["sets"][CLEAN]["counts"]
    for i, n in enumerate(names):
        a, na, h, nh = res["held out"][n]
        ch, cn = clean[n][2:]
        y = len(names) - 1 - i
        for dy, share, color, text in ((0.24, a / na, bad, f"{a} of {na}"), (0.0, h / nh, good, f"{h} of {nh}"),
                                       (-0.24, ch / cn, pr.INK2, f"{ch} of {cn}")):
            axes[2].barh(y + dy, 100 * share, height=0.21, color=color)
            axes[2].text(100 * share + 1.5, y + dy, text, va="center", fontsize=9)
    axes[2].set_yticks(range(len(names)), [n.replace(", one", ",\none").replace(" label step", "\nlabel step")
                                           for n in names[::-1]])
    for color, label in ((bad, "attackers found, new seeds"), (good, "honest flagged, new seeds"),
                         (pr.INK2, "honest flagged, no attack")):
        axes[2].barh([0], [0], color=color, label=label)
    axes[2].set_xlim(0, 122)
    axes[2].set_xticks([0, 25, 50, 75, 100])
    axes[2].set_xlabel("Share of uploads (%)")
    axes[2].set_title("Against published last-layer rules", loc="left")
    for ax in axes:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3 if ax is axes[2] else 2, frameon=False,
                  fontsize=9, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    path = c27a.ROOT / "docs" / "figures" / "shared_target_pilot.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print("wrote", path)
