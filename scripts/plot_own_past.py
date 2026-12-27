"""The own-past test over 100 rounds (2026-12-27; gpu_c31, gpu_c31c, gpu_c32, gpu_c33, gpu_c35; P242-P266).

  python scripts/plot_own_past.py <folder of runs> [<folder of runs> ...] <own_past_points.json> [...]

CIFAR-100, 100 rounds, rented RTX PRO 4500, private head not sent. (a) own-past score of honest clients (all runs)
and of the attackers in the first two rounds of an attack that starts in round 50; (b) the same uploads: length of
the change against the client's own longest of its last 10 rounds; (c) accuracy at round 100, 15 clients, by attack
and model; (d) backdoor success at round 100 when the backdoor starts in round 50. Writes
docs/figures/own_past_100_rounds.png and docs/results/own_past_100_rounds.json."""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY, RED, GREEN = "#1F5FA8", "#8A8A8A", "#C0392B", "#2E7D32"
ATTACKS = {"sign": ("Sign flip", RED, "o"), "label": ("Label flip", "#E08A00", "^"),
           "sleeper": ("Backdoor", "#6A3D9A", "s")}


def summary(path):
    m = json.loads(path.read_text())
    attackers, out, by = set(m["attackers"] or []), {}, {}
    for d in m["diagnostics"] or []:
        for k in ("class_energy", "zero_sum", "undo_test", "peer_test", "own_test"):
            for c in (d.get(k) or {}).get("flagged", []):
                by[c] = k
        for c in d.get("isolated") or []:
            out.setdefault(c, (d["round"], by.get(c, "not finite")))
    last = m["history"][-1]
    return {"accuracy": last["pooled_acc"], "best": max(h["pooled_acc"] for h in m["history"]),
            "backdoor": last.get("asr"), "attackers": len(attackers),
            "attackers_isolated": sorted(v for c, v in out.items() if c in attackers),
            "honest_isolated": sorted((c, *v) for c, v in out.items() if c not in attackers)}


def main(args):
    runs, points = {}, {}
    for a in args:
        if a.endswith(".json"):
            points.update(json.loads(Path(a).read_text()))
        else:
            for p in Path(a).glob("x34_*/metrics.json"):
                if p.stat().st_size > 99:
                    runs[p.parent.name] = summary(p)
    (ROOT / "docs/results/own_past_100_rounds.json").write_text(json.dumps(runs, indent=1, sort_keys=True))
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left",
                         "legend.frameon": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 7})
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw={"wspace": 0.3, "hspace": 0.45})
    honest = [x for v in points.values() for x in v if not x[2]]
    print("honest client-rounds", len(honest), "| lowest score", min(x[3] for x in honest), "| largest jump",
          max(x[4] for x in honest))
    for ax, k, limit in ((a, 3, 0.0), (b, 4, 1.5)):
        rounds = sorted({x[0] for x in honest})
        values = [sorted(x[k] for x in honest if x[0] == r) for r in rounds]
        ax.fill_between(rounds, [v[0] for v in values], [v[-1] for v in values], color=BLUE, alpha=0.2, lw=0)
        ax.plot(rounds, [st.median(v) for v in values], color=BLUE, lw=1.4)
        for i, (key, (name, color, mark)) in enumerate(ATTACKS.items()):
            pts = [x for n, v in points.items() if f"__{key}" in n and "50" in n.split("__")[1]
                   for x in v if x[2] and x[0] <= 51]
            print(name, len(pts), "score", min(x[3] for x in pts), max(x[3] for x in pts), "jump",
                  min(x[4] for x in pts), max(x[4] for x in pts))
            ax.scatter([x[0] + 1.6 * (i - 1) for x in pts], [x[k] for x in pts], s=9, color=color, marker=mark,
                       lw=0, zorder=3, label=name)
        ax.axhline(limit, color="black", lw=0.8, ls="--")
        ax.set_xlabel("Round")
    a.set(ylabel="Cosine to its own earlier changes", title="Late attackers contradict their own past",
          ylim=(-1, 1.02))
    a.legend(title="First two rounds\nof the attack", loc="lower left", title_fontsize=7, handletextpad=0.2,
             borderaxespad=0.1)
    b.set(ylabel="Length / longest of its last 10", title="or their change is suddenly longer")
    b.set_ylim(0, max(5.0, b.get_ylim()[1]))
    a.text(70, 0.72, "honest clients\n(range, median)", color=BLUE, fontsize=7, va="top")
    b.text(70, 1.52, "limit 1.5", fontsize=7, va="bottom")

    def mean(cond, model, key="accuracy"):
        v = [r[key] for n, r in runs.items() if n.startswith(f"x34_n15a05__{cond}__{model}_s")]
        return v
    groups = [("clean", "No attack", "h8_np"), ("sign3_from50", "Sign flip", "h9_np"),
              ("label3_from50", "Label flip", "h9_np"), ("sleeper50", "Backdoor", "h9_np")]
    for i, (cond, _, new) in enumerate(groups):
        for x, model, color, label in ((i - 0.19, "h7_np", GREY, "compared with others only (h7)"),
                                       (i + 0.19, new, GREEN, "own past as well (h8, h9)")):
            v = mean(cond, model)
            c.bar(x, st.mean(v), 0.34, color=color, label=label if i == 0 else None)
            c.scatter([x] * len(v), v, s=8, color="black", zorder=3, lw=0)
            print(cond, model, [round(q, 1) for q in v], "mean", round(st.mean(v), 1))
    c.set_xticks(range(4), [g[1] for g in groups])
    c.set(ylabel="Accuracy at round 100 (%)", title="15 clients, attacks from round 50", ylim=(0, 68))
    c.legend(loc="upper right", ncols=1)
    models = [("fltrust_np", "FLTrust", GREY), ("defended_np", "Defended\nFedHEP", GREY), ("l0_np", "L0", GREY),
              ("h9_np", "h9 (ours)", GREEN)]
    for i, (model, _, color) in enumerate(models):
        v = mean("sleeper50", model, "backdoor")
        d.bar(i, st.mean(v), 0.6, color=color)
        d.scatter([i] * len(v), v, s=8, color="black", zorder=3, lw=0)
        d.text(i, max(v) + 3, f"{st.mean(v):.1f}", ha="center", fontsize=7)
    d.set_xticks(range(4), [x[1] for x in models])
    d.set(ylabel="Success at round 100 (%)", title="15 clients, backdoor from round 50", ylim=(0, 105))
    for ax, letter in ((a, "a"), (b, "b"), (c, "c"), (d, "d")):
        ax.text(-0.17, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(ROOT / "docs/figures/own_past_100_rounds.png", dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main(sys.argv[1:])
