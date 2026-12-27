"""The shared-target test over the first four rounds together (2026-12-27; gpu_c36, gpu_c40; P238, P278, P279).

  python scripts/plot_first_rounds.py <folder of runs> [<folder of runs> ...]

CIFAR-100, rented RTX PRO 4500, private head not sent. Weak backdoor: attackers relabel 10% of their images. Reads
the recorded first eight rounds from docs/results/first_rounds.json (18 runs with a weak backdoor, 33 without an
attack). (a) class ratio of the attacked class, and the highest ratio of any class without an attack, round by
round; (b) the highest ratio of the four-round averages; (c) clients with an excess of 0.03 or more in the attacked
class: average excess against the agreement of their row with the others'; (d) backdoor success at round 30 of the
same 18 runs without (h9) and with the check (h11). Writes docs/figures/first_rounds.png and
docs/results/first_rounds_runs.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_own_past import ROOT, summary  # noqa: E402

BLUE, RED, GREEN, GREY = "#1F5FA8", "#C0392B", "#2E7D32", "#8A8A8A"
SETTINGS = [("n15a05", "15 clients"), ("n20a02", "20 clients"), ("n30a05", "30 clients")]


def main(folders):
    rec = json.loads((ROOT / "docs/results/first_rounds.json").read_text())
    runs = {p.parent.name: summary(p) for f in folders for p in Path(f).glob("x35_*__weak__*/metrics.json")}
    (ROOT / "docs/results/first_rounds_runs.json").write_text(json.dumps(runs, indent=1, sort_keys=True))
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left",
                         "legend.frameon": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 7})
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw={"wspace": 0.3, "hspace": 0.5})
    for kind, key, color, style in (("clean", "top", BLUE, "-"), ("weak", "target", RED, "-")):
        for i, r in enumerate(rec[kind]):
            a.plot([p["round"] for p in r["rounds"]], [p[key] for p in r["rounds"]], color=color, lw=0.7, ls=style,
                   alpha=0.6, label={"clean": "no attack, highest class", "weak": "weak backdoor, attacked class"}[
                       kind] if i == 0 else None)
    a.axhline(4, color="black", lw=0.8, ls="--")
    a.text(8.25, 4, "limit 4", fontsize=7, va="center", clip_on=False)
    a.set(xlabel="Round", ylabel="Class ratio $r_c$", title="One round alone misses weak backdoors", ylim=(0, 9.5),
          xlim=(0.7, 8.2))
    a.legend(loc="upper left")
    for x, kind, color in ((0, "clean", BLUE), (1, "weak", RED)):
        v = sorted(r["mean_ratio"] for r in rec[kind])
        b.scatter([x + 0.05 * ((i % 7) - 3) for i in range(len(v))], v, s=12, color=color, lw=0)
        print(kind, len(v), "average ratio", v[0], v[-1])
    b.axhline(2.3, color="black", lw=0.8, ls="--")
    b.text(0.5, 2.33, "limit 2.3", fontsize=7, ha="center", va="bottom")
    b.set_xticks([0, 1], ["No attack\n(33 runs)", "Weak backdoor\n(18 runs)"])
    b.set(ylabel="Highest average ratio", title="Averaged over rounds 1 to 4",
          xlim=(-0.5, 1.5), ylim=(1, 4.5))
    members = [m for r in rec["weak"] for m in r["members"]]
    for who, color, mark, name in ((False, BLUE, "o", "honest"), (True, RED, "^", "attacker")):
        pts = [m for m in members if m["attacker"] == who]
        c.scatter([m["excess"] for m in pts], [m["agree"] for m in pts], s=13, color=color, marker=mark, lw=0,
                  label=name)
        print(name, len(pts), "caught", sum(m["excess"] >= 0.06 and m["agree"] >= 0.4 for m in pts))
    c.plot([0.06, 0.06, 0.26], [1, 0.4, 0.4], color="black", lw=0.8, ls="--")
    c.set(xlabel="Average excess in the attacked class", ylabel="Agreement with the others' rows",
          title="Attackers' rows carry one trigger", xlim=(0.02, 0.26), ylim=(-0.15, 1))
    c.legend(loc="lower right")
    for i, (s, _) in enumerate(SETTINGS):
        for k, seed in enumerate((42, 123, 7, 1, 2, 3)):
            v = [runs.get(f"x35_{s}__weak__{m}_np_s{seed}", {}).get("backdoor") for m in ("h9", "h11")]
            x = i + 0.13 * (k - 2.5)
            for y, color, mark, name in ((v[0], GREY, "o", "without (h9)"), (v[1], GREEN, "D", "with (h11)")):
                if y is not None:
                    d.scatter(x, y, s=15, color=color, marker=mark, lw=0, zorder=3,
                              label=name if name not in d.get_legend_handles_labels()[1] else None)
            if None not in v:
                d.plot([x, x], v, color=GREY, lw=0.6)
        for m in ("h9", "h10", "h11"):
            q = [r for n, r in runs.items() if n.startswith(f"x35_{s}__weak__{m}_np")]
            print(s, m, len(q), "held", sum(r["backdoor"] <= 5 for r in q), "success",
                  sorted(round(r["backdoor"], 1) for r in q), "attackers",
                  sum(len(r["attackers_isolated"]) for r in q), "/", sum(r["attackers"] for r in q), "honest",
                  sum(len(r["honest_isolated"]) for r in q), "accuracy",
                  round(sum(r["accuracy"] for r in q) / max(1, len(q)), 1))
    d.set_xticks(range(3), [s[1] for s in SETTINGS])
    d.set(ylabel="Success at round 30 (%)", title="The same runs with and without the check",
          ylim=(-3, 100))
    d.legend(loc="upper right")
    for ax, letter in ((a, "a"), (b, "b"), (c, "c"), (d, "d")):
        ax.text(-0.17, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(ROOT / "docs/figures/first_rounds.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1:])
