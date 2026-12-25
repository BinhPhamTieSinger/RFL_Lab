"""Figures of the architecture bank (log 2026-12-25): private-view prediction, every prediction design, every screen
and every way to combine uploads. Reads docs/results/architecture_bank.json (scripts/architecture_bank.py).

  python scripts/plot_private_view.py"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import plot_c27a as c27a  # noqa: E402

pr = c27a.pr
plt = pr.plt
FIG = c27a.ROOT / "docs" / "figures"
NOW, VIEW = "ensemble of the three heads (now)", "root head in 24 clean directions + nearest"
RUNS = {"clean": "No attack", "bd": "Backdoor", "stealth": "Stealth backdoor", "weak": "Backdoor, 20% relabelled",
        "row": "Backdoor, hides its\ntarget row", "align": "Backdoor, copies the\ntarget's features", "both": "Backdoor, hides row\nand copies features"}


def title(name: str) -> str:
    kind, seed = name.split("__s")
    return f"{RUNS[kind]}\nseed {seed}"


def order(names) -> list[str]:
    return sorted(names, key=lambda n: (list(RUNS).index(n.split("__")[0]), n != "bd__s7", n))


def rounds(res: dict) -> None:
    names = order(res)
    fig, axes = plt.subplots(2, len(names), figsize=(2.15 * len(names) + 1.2, 5.0), sharex=True, sharey="row",
                             squeeze=False)
    for j, name in enumerate(names):
        r = sorted(res[name], key=int)
        for i in (0, 1):
            ax = axes[i][j]
            if i == 1 and name.startswith("clean"):
                ax.axis("off")
                continue
            for key, col, mark, lab in ((NOW, pr.SLOT[1], "o", "Prediction used now"),
                                        (VIEW, pr.SLOT[0], "s", "Private view")):
                v = [res[name][q][key][i] for q in r]
                ax.plot([int(q) for q in r], v, color=col, marker=mark, ms=5, lw=2, label=lab)
                if i == 1:
                    ax.annotate(f"{v[-1]:.0f}", (int(r[-1]), v[-1]), xytext=(0, 6), textcoords="offset points",
                                ha="center", fontsize=8.5)
            if i == 1:
                ax.axhline(5, color=pr.INK2, lw=1, ls=":")
                ax.set_ylim(-3, 105)
            ax.set_xlim(8, 32.5)
            ax.set_xticks((10, 20, 30))
        axes[0][j].set_title(title(name), fontsize=9.5)
        axes[1][j].set_xlabel("Round", fontsize=9)
        axes[0][j].tick_params(labelbottom=name.startswith("clean"))
    axes[0][0].set_ylabel("Accuracy (%)")
    first = next(j for j, n in enumerate(names) if not n.startswith("clean"))
    axes[1][first].set_ylabel("Backdoor success (%)")
    axes[1][first].tick_params(labelleft=True)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower left", bbox_to_anchor=(0.03, 0.12), fontsize=9.5)
    fig.savefig(FIG / "private_view_rounds.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def designs(res: dict) -> None:
    """Every design at round 30: mean accuracy without attack against mean backdoor success, over the seeds both have."""
    seeds = sorted({n.split("__s")[1] for n in res if n.startswith("bd")}
                   & {n.split("__s")[1] for n in res if n.startswith("clean")})
    names = list(res[f"bd__s{seeds[0]}"]["30"])
    pt = {k: (st.mean(res[f"bd__s{s}"]["30"][k][1] for s in seeds),
              st.mean(res[f"clean__s{s}"]["30"][k][0] for s in seeds)) for k in names}
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    show = {NOW: ("now: all three heads", (0, 12), "center"), VIEW: ("private view", (-9, 6), "right"),
            "root head alone": ("root head alone", (0, -16), "center"),
            "private head alone": ("private head alone", (8, -4), "left"),
            "fresh private head": ("fresh private head", (8, -4), "left"),
            "nearest own images": ("nearest own images", (-8, -4), "right"),
            "root head in 24 clean directions": ("24 directions, no vote", (6, -13), "left"),
            "class prototypes": ("class prototypes", (8, -4), "left"),
            "root head in 32 clean directions + nearest": ("32 directions + vote", (8, 2), "left"),
            "ensemble without the root head": ("parent + private head", (8, -4), "left")}
    for k, (x, y) in pt.items():
        main = k in (NOW, VIEW)
        color = pr.SLOT[1] if k == NOW else pr.SLOT[0] if k == VIEW else pr.INK2
        ax.scatter(x, y, s=95 if main else 34, color=color, alpha=1 if main else 0.55, marker="o" if k != VIEW else "s", zorder=3 if main else 2)
        if k in show:
            text, off, ha = show[k]
            ax.annotate(text, (x, y), xytext=off, textcoords="offset points", ha=ha, fontsize=9,
                        fontweight="bold" if main else "normal")
    ax.axvline(5, color=pr.INK2, lw=1, ls=":")
    ax.set_xlim(-14, 78)
    ax.set_xticks(range(0, 80, 10))
    ax.set_xlabel(f"Backdoor success under attack, round 30 (%). Mean of seeds {' and '.join(seeds)}; dotted line: 5%")
    ax.set_ylabel("Accuracy with no attack, round 30 (%)")
    ax.set_title(f"{len(pt)} ways to predict from the same L0 models")
    fig.savefig(FIG / "private_view_designs.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("designs, seeds", seeds)
    for k, (x, y) in sorted(pt.items(), key=lambda q: q[1][0]):
        print(f"  {k:62s} backdoor {x:5.1f}  clean {y:5.1f}")


def combine(res: dict) -> None:
    keys = sorted(res, key=lambda k: int(k.split(":")[1]))
    names = list(res[keys[0]])
    names = names[:2] + sorted(names[2:], key=lambda k: res[keys[0]][k][1])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.0), sharey=True)
    for i, lab in enumerate(("Accuracy of the root head (%)", "Backdoor success of the root head (%)")):
        ax = axes[i]
        for j, key in enumerate(keys):
            ax.scatter([res[key][k][i] for k in names], range(len(names)), s=48, marker="osD"[j],
                       color=pr.SLOT[(0, 2, 1)[j]], alpha=0.85, label=f"Round {key.split(':')[1]}", zorder=3)
        ax.set_xlabel(lab)
        ax.axhline(1.5, color=pr.INK2, lw=0.8)
    axes[1].set_xlim(-3, 103)
    axes[0].set_yticks(range(len(names)), names, fontsize=9)
    axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.55, 0.03), ncol=3)
    fig.suptitle("One global step from the same model under every rule", x=0.55, y=0.94)
    fig.savefig(FIG / "aggregation_bank.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def screens(res: dict) -> None:
    """Attackers found and honest uploads flagged, per screen; threshold: nobody flagged in clean__s7."""
    runs = order(n for n in next(iter(res.values())) if n != "clean__s7")
    names = sorted(res, key=lambda k: -sum(res[k][n]["found"] for n in runs))
    fig, axes = plt.subplots(1, 2, figsize=(1.9 * len(runs) + 5.5, 6.6), sharey=True)
    for ax, part, whole, cmap, lab in ((axes[0], "found", "attackers", "Blues", "Attacker uploads found (%)"),
                                       (axes[1], "flagged", "honest", "Oranges", "Honest uploads flagged (%)")):
        cols = [n for n in runs if any(res[k][n][whole] for k in names)]
        v = [[100 * res[k][n][part] / max(1, res[k][n][whole]) for n in cols] for k in names]
        ax.imshow(v, cmap=cmap, vmin=0, vmax=100 if part == "found" else 30, aspect="auto")
        for i, row in enumerate(v):
            for j, x in enumerate(row):
                ax.text(j, i, f"{x:.0f}" if x == 0 or x >= 1 else f"{x:.1f}", ha="center", va="center",
                        fontsize=8.5, color="white" if x > (60 if part == "found" else 20) else pr.INK)
        ax.set_xticks(range(len(cols)), [title(n) for n in cols], fontsize=7.5)
        ax.set_title(lab, fontsize=10.5)
        ax.grid(False)
    axes[0].set_yticks(range(len(names)), names, fontsize=9)
    fig.savefig(FIG / "screen_bank.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def heads(res: dict) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    for part, col, mark in (("private head alone", pr.SLOT[2], "D"), ("whole upload", pr.SLOT[0], "s"),
                            ("without the private head", pr.SLOT[1], "o")):
        by = res["ranks"][part]
        r = sorted(int(q) for q in next(iter(by.values())))
        v = [st.mean(x[str(q)][0] for x in by.values()) for q in r]
        ax.plot(r, v, color=col, marker=mark, ms=4, lw=2, label=part[0].upper() + part[1:])
    ax.axhline(0.5, color=pr.INK2, lw=1, ls=":")
    ax.text(30.2, 0.52, "coin flip", ha="right", fontsize=8.5, color=pr.INK2)
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("Round")
    ax.set_ylabel("Chance that an attacker\nstands farther out than an honest client")
    ax.set_title("Distance finds attackers only through the private head", fontsize=11)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.72), fontsize=9)
    rules = list(res["let_in"])
    for i, rule in enumerate(rules):
        for j, (part, col) in enumerate((("whole upload", pr.SLOT[0]), ("without the private head", pr.SLOT[1]))):
            v = list(res["let_in"][rule][part].values())
            x = 100 * sum(a[0] for a in v) / sum(a[1] for a in v)
            bx.barh(i + (j - 0.5) * 0.36, x, height=0.33, color=col)
            bx.text(x + 1.5, i + (j - 0.5) * 0.36, f"{x:.0f}%", va="center", fontsize=9.5)
    bx.set_yticks(range(len(rules)), rules)
    bx.invert_yaxis()
    bx.set_xlim(0, 112)
    bx.set_xlabel("Attacker uploads let in (%)")
    bx.set_title("What the rules accept (same colours)", fontsize=11)
    bx.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(FIG / "private_head_screens.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    pr.style()
    bank = json.loads((c27a.ROOT / "docs" / "results" / "architecture_bank.json").read_text())
    for part, draw in (("predict", rounds), ("predict", designs), ("combine", combine), ("screens", screens),
                       ("heads", heads)):
        if part in bank:
            draw(bank[part])
