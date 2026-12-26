"""Why the peer test starts at round 3 (log 2026-12-26, point 11). Writes docs/figures/head_tests_round3.png.

Left: 14 recordings of h4_np with the peer test switched to flag nobody (7 settings, no attack and label flip, six
rounds, rented RTX PRO 4500); each point is one recording's lowest honest client or highest label flipper, that
round's score alone. Right: honest clients isolated with no attack, one point per run, before and after."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_results as pr  # noqa: E402

plt = pr.plt
# lowest honest client per recording: 15 a0.05 no attack, label flip; then the same pair for 15 a0.5, 20 a0.2,
# 30 a0.1, 30 a0.5 (seed 7, the others 42), 50 a0.1, 50 a0.5
HONEST = [[.43, .22, .78, .82, .72, .75, .20, .08, .52, .69, .03, -.06, .25, .36],
          [.51, .70, .91, .92, .79, .85, .40, .26, .79, .83, .31, .29, .61, .62],
          [.65, .85, .85, .86, .84, .69, .62, .59, .75, .79, .45, .43, .45, .53],
          [.75, .82, .92, .91, .90, .89, .69, .60, .82, .83, .56, .58, .49, .60],
          [.86, .79, .82, .89, .94, .93, .74, .68, .75, .79, .66, .70, .51, .58],
          [.70, .76, .83, .77, .93, .82, .74, .57, .83, .85, .68, .64, .67, .77]]
FLIPPER = [[.56, .27, .81, .66, .44, .45, .86], [.11, .31, .59, .38, .29, .36, .54],
           [.25, .16, .22, .28, .26, .22, .34], [.23, .13, .27, .22, .19, .11, .24],
           [.21, .09, .20, -.03, .05, -.03, .15], [.10, -.01, .00, -.03, .04, -.07, .31]]
# honest clients isolated with no attack, seeds 42 / 123 / 7: h4_np, h5_np (None: not run)
NO_ATTACK = {"15\nα 0.1": ([0, 0, 0], [None] * 3), "20\nα 0.5": ([0, 0, 0], [0, None, None]),
             "15\nα 0.05": ([1, 0, 0], [0, 0, 0]), "50\nα 0.5": ([1, 0, 2], [0, 0, None]),
             "30\nα 0.1": ([5, 2, 4], [0, 0, 0]), "50\nα 0.1": ([9, 8, 9], [0, 0, 1])}


def main() -> None:
    pr.style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1, 1.1]})
    for t, (good, bad) in enumerate(zip(HONEST, FLIPPER, strict=True), start=1):
        a.scatter([t - 0.12] * len(good), good, s=26, color=pr.SLOT[0], alpha=0.6, linewidths=0,
                  label="lowest honest client" if t == 1 else None)
        a.scatter([t + 0.12] * len(bad), bad, s=32, color=pr.SLOT[1], marker="^", alpha=0.75, linewidths=0,
                  label="highest label flipper" if t == 1 else None)
    a.plot([0.6, 6.4], [0.5, 0.5], color=pr.INK2, linestyle=":", linewidth=1.3)
    a.plot([2.6, 6.4], [0.35, 0.35], color=pr.INK, linewidth=1.6)
    a.text(6.45, 0.5, "h4: 0.5,\nfrom round 1", va="center", color=pr.INK2, fontsize=9)
    a.text(6.45, 0.33, "h5: 0.35 (h6: 0.3),\nfrom round 3", va="center", color=pr.INK, fontsize=9)
    a.set(xlabel="Round", ylabel="Peer score / median client's score", xlim=(0.5, 8.0), ylim=(-0.15, 1.02))
    a.set_xticks(range(1, 7))
    a.set_title("The two groups separate from round 3 on")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=2)
    for i, (h4, h5) in enumerate(NO_ATTACK.values()):
        for v, dx, color, marker in ((h4, -0.14, pr.SLOT[1], "o"), (h5, 0.14, pr.SLOT[0], "D")):
            v = [x for x in v if x is not None]
            shift = [0.05 * (j - (len(v) - 1) / 2) for j in range(len(v))]
            b.scatter([i + dx + s for s in shift], v, s=34, color=color, marker=marker, alpha=0.85, linewidths=0)
    b.scatter([], [], s=34, color=pr.SLOT[1], label="h4: from round 1")
    b.scatter([], [], s=34, color=pr.SLOT[0], marker="D", label="h5: from round 3, lower limits")
    b.set_xticks(range(len(NO_ATTACK)), list(NO_ATTACK))
    b.set(xlabel="Number of clients and label skew α (smaller α: more uneven)",
          ylabel="Honest clients isolated per run", ylim=(-0.4, 10))
    b.set_title("No attack: honest clients isolated, one point per run")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    pr.save(fig, "head_tests_round3.png")


if __name__ == "__main__":
    main()
