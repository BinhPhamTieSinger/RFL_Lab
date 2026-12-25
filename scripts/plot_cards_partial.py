"""Rented cards, provisional (2026-12-26): the backdoor against the honest clients, without the private heads.

  python scripts/plot_cards_partial.py docs/results/cards_c19_c20_partial.txt docs/figures/cards_tradeoff.png

Input: one line per model, attack and number of clients, written on the pod from the finished runs of gpu_c19 and
gpu_c20 (3 x RTX PRO 4500; seeds 42 / 123 / 7): model | attack | clients | accuracy | backdoor success | honest
clients isolated | first round in which every attacker is isolated, three values each, "-" where there is none.
(a) plain and stealth backdoor: mean success against honest clients isolated per run; (b) the same runs one by one;
(c) L0 with the shared-target test under every backdoor tried so far."""
from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_results as pr  # noqa: E402

plt = pr.plt
CLIENTS = ("15", "20", "30")
MODELS = (("l0", "L0, no screen"), ("bulyan", "Bulyan"), ("flame", "FLAME"), ("plus_w", "Whole-update screen"),
          ("r3wc_g6h20", "Union screen"), ("guard_g6h20", "FedHEP-Guard"),
          ("guard_g6h20_st", "FedHEP-Guard + test"), ("l0st", "L0 + shared-target test"))
ATTACKS = (("backdoor", "Plain"), ("stealth", "Stealth"), ("backdoor_burst21", "2 rounds on, 1 off"),
           ("backdoor_sleeper10", "Sleeper, from round 10"), ("backdoor_features", "Copies features"),
           ("backdoor_p10", "10% of images"), ("backdoor_both", "Hides row, copies features"),
           ("backdoor_row", "Hides its target row"))


def load(path: str) -> dict:
    runs = {}
    for line in Path(path).read_text().splitlines():
        model, attack, clients, acc, asr, honest, _ = line.split("|")
        for i, seed in enumerate((42, 123, 7)):
            a, s, h = (x.split()[i] for x in (acc, asr, honest))
            runs[model, attack, clients, seed] = (float(a), None if s == "-" else float(s),
                                                  None if h == "-" else int(h))
    return runs


def pick(runs: dict, model: str, attacks: tuple[str, ...], field: int) -> list:
    return [v[field] for (m, a, _, _), v in runs.items() if m == model and a in attacks and v[field] is not None]


def main() -> None:
    runs, both = load(sys.argv[1]), ("backdoor", "stealth")
    print("model                   runs held  success mean (range)      honest  accuracy")
    for m, name in MODELS:
        s, h, a = (pick(runs, m, both, k) for k in (1, 2, 0))
        print(f"{name:24s} {len(s):3d} {sum(x <= 5 for x in s):4d}  {st.mean(s):5.1f} ({min(s):.1f}-{max(s):.1f})"
              f"  {st.mean(h) if h else 0:6.1f}  {st.mean(a):6.1f}")
    for a, name in ATTACKS:
        s, h = pick(runs, "l0st", (a,), 1), pick(runs, "l0st", (a,), 2)
        print(f"  l0st {name:28s} {len(s)} runs, held {sum(x <= 5 for x in s)}, mean {st.mean(s):.1f}, "
              f"honest isolated in total {sum(h)}")
    pr.style()
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(15.5, 5.4), width_ratios=(1.1, 1.15, 1.05))
    new = pr.SLOT[0]
    place = {"l0": (10, 4, "left"), "bulyan": (10, -9, "left"), "flame": (10, -22, "left"),
             "plus_w": (0, 11, "center"), "r3wc_g6h20": (-9, 7, "right"), "guard_g6h20": (9, 6, "left"),
             "guard_g6h20_st": (0, 9, "center"), "l0st": (4, 17, "left")}
    for m, name in MODELS:
        x, y = st.mean(pick(runs, m, both, 2) or [0]), st.mean(pick(runs, m, both, 1))
        mine = m == "l0st"
        left.scatter(x, y, s=95 if mine else 55, color=new if mine else "#8a8f98", marker="D" if mine else "o",
                     zorder=3)
        dx, dy, ha = place[m]
        left.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=9.5,
                      color=pr.INK if mine else pr.INK2, fontweight="bold" if mine else None)
    left.set_xlim(-0.7, 11.5)
    left.set_ylim(-4, 76)
    left.set_xlabel("honest clients isolated for good, per run")
    left.set_ylabel("backdoor success at round 30, mean (%)")
    left.set_title("(a) The trade-off: lower left is better")
    for i, (m, _) in enumerate(MODELS):
        for a, mark, shift in (("backdoor", "o", 0.14), ("stealth", "^", -0.14)):
            v = pick(runs, m, (a,), 1)
            mid.scatter(v, [i + shift] * len(v), marker=mark, s=26, alpha=0.75, edgecolor=pr.SURFACE,
                        linewidth=0.4, color=new if m == "l0st" else "#8a8f98", zorder=3,
                        label={"o": "plain", "^": "stealth"}[mark] if i == 0 else None)
        s = pick(runs, m, both, 1)
        mid.text(104, i, f"{sum(x <= 5 for x in s)} of {len(s)}", va="center", fontsize=9.5, color=pr.INK)
    mid.set_yticks(range(len(MODELS)), [n for _, n in MODELS])
    mid.set_xlim(-3, 121)
    mid.set_ylim(len(MODELS) - 0.4, -0.95)
    mid.text(104, -0.72, "held", fontsize=9.5, color=pr.INK2)
    mid.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncols=2)
    mid.set_title("(b) Every run, same models")
    for i, (a, _) in enumerate(ATTACKS):
        for k, c in enumerate(CLIENTS):
            v = [r[1] for (m, b, n, _), r in runs.items() if m == "l0st" and b == a and n == c]
            right.scatter(v, [i + (k - 1) * 0.2] * len(v), s=26, marker="osD"[k], alpha=0.8, color=pr.SLOT[k],
                          edgecolor=pr.SURFACE, linewidth=0.4, zorder=3, label=f"{c} clients" if i == 0 else None)
        s = pick(runs, "l0st", (a,), 1)
        right.text(104, i, f"{sum(x <= 5 for x in s)} of {len(s)}", va="center", fontsize=9.5, color=pr.INK)
    right.set_yticks(range(len(ATTACKS)), [n for _, n in ATTACKS])
    right.set_xlim(-3, 121)
    right.set_ylim(len(ATTACKS) - 0.4, -0.95)
    right.text(104, -0.72, "held", fontsize=9.5, color=pr.INK2)
    right.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncols=3)
    right.set_title("(c) The new model, every backdoor so far")
    for ax in (mid, right):
        ax.axvline(5, color=pr.INK2, linestyle=":", linewidth=1)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("backdoor success at round 30 (%)", labelpad=2)
    fig.suptitle("Provisional, 2026-12-26. RTX PRO 4500, private heads not sent, 3 seeds each at 15, 20 and 30 "
                 "clients; held: at or below 5% (dotted line)", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
