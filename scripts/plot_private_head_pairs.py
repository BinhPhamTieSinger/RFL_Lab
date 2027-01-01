"""The same backdoor runs with and without the clients' private heads in the uploads that the server judges.

  python3 scripts/plot_private_head_pairs.py   # reads docs/results/private_head_pairs.json
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ARMS = (("l0", "No screen\n(L0)"), ("flame", "FLAME"), ("bulyan", "Bulyan"),
        ("plus_w", "Whole-update\nscreen (ours)"), ("r3wc_g6h20", "Union screen\n(ours)"),
        ("guard_g6h20", "FedHEP-Guard\n(ours)"))
SEEN, HIDDEN = "#3B6FB6", "#C0392B"


def main() -> None:
    pairs = json.loads((ROOT / "docs/results/private_head_pairs.json").read_text())["pairs"]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 300})
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True, gridspec_kw={"hspace": 0.28})
    for ax, key, label in ((axes[0], "success", "Backdoor success (%)"),
                           (axes[1], "admitted", "Attackers' uploads let in (%)")):
        for x, (arm, _) in enumerate(ARMS):
            runs = [p for p in pairs if p["arm"] == arm]
            for i, p in enumerate(runs):
                shift = 0.1 * (i / max(1, len(runs) - 1) - 0.5)
                ends = [p["seen"][key], p["hidden"][key]]
                ax.plot([x - 0.18 + shift, x + 0.18 + shift], ends, color="0.8", lw=0.7, zorder=1)
                ax.scatter(x - 0.18 + shift, ends[0], s=13, color=SEEN, zorder=2, lw=0)
                ax.scatter(x + 0.18 + shift, ends[1], s=15, color=HIDDEN, marker="^", zorder=2, lw=0)
            if key == "success":
                held = [sum(p[s]["success"] <= 5 for p in runs) for s in ("seen", "hidden")]
                ax.text(x, 101, f"held {held[0]} → {held[1]} of {len(runs)}", ha="center", fontsize=7)
        ax.set(ylabel=label, ylim=(-3, 104))
    axes[0].axhline(5, color="k", lw=0.8, ls="--")
    axes[0].text(-0.48, 7, "held: at most 5%", fontsize=7)
    axes[0].set_title("Defences lose the backdoor when the private head stays at the client", pad=14)
    axes[1].set_title("They let the attackers in")
    axes[1].set_xticks(range(len(ARMS)), [name for _, name in ARMS])
    axes[1].scatter([], [], s=13, color=SEEN, label="private head in the upload")
    axes[1].scatter([], [], s=15, color=HIDDEN, marker="^", label="private head kept at the client")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.3, -0.2), ncols=2, handletextpad=0.2)
    fig.savefig(ROOT / "docs/figures/private_head_pairs.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
