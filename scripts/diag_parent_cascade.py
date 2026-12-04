"""Who are the honest clients the union screen isolates? Members of the smaller parents (report 8.2, 2026-12-04).

  python scripts/diag_parent_cascade.py outputs

Runs: the union screen and its variants without a rewind or with it (`r3wc*`, `guard*`) on the Acer (x16-x19,
15 clients, alpha 0.5) and the union screen on the GPU (`gg*__*__r3wc`). Three views:
  1. how much of an honest client's z (no attackers in the computation) its parent explains, per round: R^2 of the
     z values on parent membership, whole-update and critical-layer signal;
  2. for every run, the honest clients in the largest parent and in the other parents at round 3, and the share of
     each that is isolated by round 30;
  3. one run (x19_a05__backdoor3__r3wc_w5g6h20_s42): the whole-update gap ratio and the lowest honest z by round,
     with the attackers' isolation and the honest isolations after it.
Writes docs/figures/parent_cascade.png and docs/results/parent_cascade.json."""
from __future__ import annotations

import glob
import importlib.util
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pr = _module("plot_results")
rs = _module("replay_screen")
plt = pr.plt
TRACE = "x19_a05__backdoor3__r3wc_w5g6h20_s42"
GPU = {"gg15_a05": "GPU 15, α 0.5", "gg20_a02": "GPU 20, α 0.2", "gg30_a05": "GPU 30, α 0.5",
       "gg50_a01": "GPU 50, α 0.1"}


def groups(m: dict) -> dict[int, dict[int, int]]:
    return {d["round"]: {int(k): v for k, v in d["groups"].items()} for d in m["diagnostics"] if d.get("groups")}


def r2(z: dict[int, float], g: dict[int, int]) -> float | None:
    cs = [c for c in z if c in g]
    x = np.array([z[c] for c in cs])
    if len(cs) < 5 or x.var() == 0:
        return None
    by: dict[int, list[float]] = defaultdict(list)
    for c in cs:
        by[g[c]].append(z[c])
    within = sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in by.values())
    return float(1 - within / ((x - x.mean()) ** 2).sum())


def load(outputs: Path) -> list[tuple[str, str, dict]]:
    paths = glob.glob(str(outputs / "x1[6-9]_a05__*" / "metrics.json")) + \
        glob.glob(str(outputs / "gg*__*__r3wc_s*" / "metrics.json"))
    runs = []
    for p in sorted(paths):
        name = Path(p).parent.name
        if name.startswith("gg") and (name.split("__")[0] not in GPU or not re.search(r"__r3wc_s\d+$", name)):
            continue
        if name.startswith("x1") and not re.search(r"__(r3wc|guard)[a-z0-9_]*_s\d+$", name):
            continue
        m = json.loads(Path(p).read_text())
        if m.get("final") and m.get("diagnostics") and "critical_scores" in m["diagnostics"][0]["score_stats"]:
            runs.append(("Acer 15, α 0.5" if name.startswith("x1") else GPU[name.split("__")[0]], name, m))
    return runs


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res: dict = defaultdict(lambda: {"runs": 0, "r2w": [], "r2c": [], "major": [0, 0], "minor": [0, 0]})
    for where, _name, m in load(out):
        bad, gbr = set(m["attackers"]), groups(m)
        cell = res[where]
        cell["runs"] += 1
        for r in rs.rounds(m):
            g = gbr.get(r["round"], {})
            for key, sig in (("r2w", "zw"), ("r2c", "zc")):
                v = r2({c: x for c, x in r[sig].items() if c not in bad}, g)
                if v is not None:
                    cell[key].append(v)
        g3 = gbr.get(3) or gbr[min(gbr)]
        iso = set(m["diagnostics"][-1]["isolated"])
        by: dict[int, set[int]] = defaultdict(set)
        for c, k in g3.items():
            if c not in bad:
                by[k].add(c)
        major = max(by, key=lambda k: len(by[k]))
        for k, members in by.items():
            slot = cell["major"] if k == major else cell["minor"]
            slot[0] += len(members & iso)
            slot[1] += len(members)
    order = ["Acer 15, α 0.5"] + list(GPU.values())
    summary = {w: {"runs": res[w]["runs"], "r2_whole": statistics.median(res[w]["r2w"]),
                   "r2_critical": statistics.median(res[w]["r2c"]),
                   "isolated_largest_parent": res[w]["major"], "isolated_other_parents": res[w]["minor"]}
               for w in order if res[w]["runs"]}
    (ROOT / "docs" / "results" / "parent_cascade.json").write_text(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(20, 5), gridspec_kw={"width_ratios": [1.2, 1.2, 1.3]})
    ws = [w for w in order if w in summary]
    for ax, pairs, title, ylab in (
            (axes[0], (("r2_whole", "whole update", pr.SLOT[0]), ("r2_critical", "critical layers", pr.SLOT[1])),
             "share of an honest client's z explained by its parent\n(median R² over rounds, honest clients only)",
             "R²"),
            (axes[1], (("isolated_largest_parent", "in the largest parent", pr.SLOT[2]),
                       ("isolated_other_parents", "in the other parents", pr.SLOT[3])),
             "honest clients isolated by round 30 (%),\nby where they sat at round 3", "%")):
        for j, (key, name, color) in enumerate(pairs):
            xs = [i + (j - 0.5) * 0.38 for i in range(len(ws))]
            vals = [summary[w][key] if ax is axes[0] else 100 * summary[w][key][0] / max(1, summary[w][key][1])
                    for w in ws]
            ax.bar(xs, vals, 0.36, color=color, label=name)
            for x, v, w in zip(xs, vals, ws, strict=True):
                lab = f"{v:.2f}" if ax is axes[0] else f"{v:.0f}\nof {summary[w][key][1]}"
                ax.text(x, v + (0.01 if ax is axes[0] else 1), lab, ha="center", fontsize=6.5)
        ax.set_xticks(range(len(ws)), [w.replace(", ", ",\n") for w in ws], fontsize=7.5)
        ax.set_ylabel(ylab, fontsize=8)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.set_title(title, fontsize=9.5)
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, 100)
    ax = axes[2]
    m = json.loads((out / TRACE / "metrics.json").read_text())
    bad = set(m["attackers"])
    rows = [(d["round"], d["score_stats"]["gap_ratio"], min(v for c, v in d["z"].items() if int(c) not in bad))
            for d in m["diagnostics"] if d["scores"]][:20]
    ax.plot([r[0] for r in rows], [r[1] for r in rows], color=pr.SLOT[0], linewidth=2, marker="o", markersize=4,
            label="whole-update gap ratio")
    ax.axhline(6, color=pr.SLOT[0], linestyle=":", linewidth=1)
    ax.set_ylabel("gap ratio", fontsize=8)
    ax2 = ax.twinx()
    ax2.plot([r[0] for r in rows], [r[2] for r in rows], color=pr.SLOT[3], linewidth=2, marker="s", markersize=4,
             label="lowest honest z")
    ax2.set_ylabel("lowest honest z", fontsize=8)
    first: dict[int, int] = {}
    for d in m["diagnostics"]:
        for c in d["isolated"]:
            first.setdefault(c, d["round"])
    for c, r in first.items():
        ax.axvline(r, color=pr.INK if c in bad else pr.SLOT[3], linewidth=0.8, alpha=0.5)
    ax.text(4.2, 0.55, "attackers\nout (round 4)", fontsize=7, transform=ax.get_xaxis_transform())
    ax.text(11.6, 0.4, "honest clients of the two\nsmall parents out (rounds 10–11)", fontsize=7,
            color=pr.SLOT[3], transform=ax.get_xaxis_transform())
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right")
    ax.set_xlabel("round", fontsize=8)
    ax.set_title("x19, plain backdoor, seed 42: once the attackers are out,\nthe two small parents split from the "
                 "large one", fontsize=9.5)
    fig.suptitle("Honest isolations follow parents: the whole-update z carries the parent, and members of the "
                 "smaller parents are isolated several times as often", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    pr.save(fig, "parent_cascade.png")
    for w, v in summary.items():
        print(w, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in v.items()})


if __name__ == "__main__":
    main()
