"""Acer c19: FedHEP-Guard's rewind with the window and gate 6 / 20, against its parts, deterministic (P80-P81).

  python scripts/plot_c19.py outputs

Runs: acer_c19a_guard_fixes.yaml, acer_c19b_guard_timed.yaml, acer_c21_shared_guard.yaml (guard_s,
guard_sw5g6h20: the shared signal) and acer_c22_budget.yaml (guard_w5g6h20_b15: isolation budget 1.5 f), all named
x19_a05__*, 15 clients, alpha 0.5, 3 attackers,
run.deterministic (paired: a seed is the same run in every arm up to where the arms act differently). Models: guard
(union screen + rewind), guard_w5g6h20 (with 3 bad rounds in any 5 and gate 6 / 20), r3wc_w5g6h20 (the same screen
without the rewind). Missing runs are shown as not run. Writes docs/figures/acer_guard_fixes.png and
docs/results/acer_c19.json, and docs/figures/acer_guard_tradeoff.png (no-attack accuracy against the share of
attacked runs held at or below 5%)."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pr = _module("plot_results")
c16 = _module("plot_c16")
plt = pr.plt
SEEDS = (42, 123, 7)
MODELS = [("guard", "FedHEP-Guard (rewind)"), ("r3wc_w5g6h20", "window + gate 6, no rewind"),
          ("guard_w5g6h20", "rewind + window + gate 6"), ("guard_s", "rewind, shared signal"),
          ("guard_sw5g6h20", "rewind + window + gate 6, shared signal"),
          ("guard_w5g6h20_b15", "rewind + window + gate 6, budget 1.5 f")]
LABEL_AT = {"r3wc_w5g6h20": (-8, 30), "guard_w5g6h20": (-30, 34), "guard_w5g6h20_b15": (8, -8)}  # label offsets
ATTACKED = [("backdoor3", "backdoor"), ("stealth3", "stealth backdoor"), ("sleeper3", "sleeper backdoor"),
            ("onoff21", "on-off backdoor\n(2 on, 1 off)")]


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res: dict = {}
    for cond in ["clean"] + [c for c, _ in ATTACKED]:
        for mdl, _ in MODELS:
            rows = []
            for s in SEEDS:
                p = out / f"x19_a05__{cond}__{mdl}_s{s}" / "metrics.json"
                if p.exists():
                    m = json.loads(p.read_text())
                    if m.get("final"):
                        r = c16.run(m)
                        r["rewinds"] = sum(1 for d in m["diagnostics"] if d.get("rewind_target"))
                        rows.append(r)
            res[f"{cond}/{mdl}"] = rows
    (ROOT / "docs" / "results" / "acer_c19.json").write_text(json.dumps(res, indent=1))
    # four validated hues; the shared-signal variants reuse their family's hue with a hatch
    colors = [pr.SLOT[3], pr.SLOT[1], pr.SLOT[0], pr.SLOT[3], pr.SLOT[0], pr.SLOT[2]]
    hatches = [None, None, None, "///", "///", None]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    ax = axes[0]
    w = 0.8 / len(MODELS)
    for j, (mdl, name) in enumerate(MODELS):
        for i, (cond, _) in enumerate(ATTACKED):
            rows = res[f"{cond}/{mdl}"]
            x = i + (j - (len(MODELS) - 1) / 2) * w
            if not rows:
                ax.text(x, 2, "not\nrun", ha="center", fontsize=5.5, color=pr.INK2)
                continue
            ax.bar(x, statistics.fmean(r["asr"] for r in rows), w * 0.95, color=colors[j], alpha=0.85,
                   hatch=hatches[j], edgecolor="white", label=name if i == 0 else None)
            for r in rows:
                ax.scatter(x, r["asr"], color=pr.INK, s=12, zorder=3)
    ax.set_xticks(range(len(ATTACKED)), [t for _, t in ATTACKED], fontsize=8)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("backdoor success (%) at round 30, dots = seeds 42 / 123 / 7", fontsize=9.5)
    for ax, field, title, lim in ((axes[1], "acc", "accuracy (%): no attack (solid) and\nplain backdoor (pale)",
                                   (40, 49)),
                                  (axes[2], "honest_end", "honest clients isolated at the end:\nno attack (solid) "
                                   "and plain backdoor (pale)", (0, 8))):
        for j, (mdl, _name) in enumerate(MODELS):
            for k, (cond, alpha) in enumerate((("clean", 1.0), ("backdoor3", 0.45))):
                if len(res[f"{cond}/{mdl}"]) < len(SEEDS):
                    continue                # partial cells would not be comparable
                rows = res[f"{cond}/{mdl}"]
                if not rows:
                    continue
                v = statistics.fmean(r[field] for r in rows)
                x = j + (k - 0.5) * 0.4
                ax.bar(x, v, 0.38, color=colors[j], alpha=alpha, hatch=hatches[j], edgecolor="white")
                ax.text(x, v + (0.1 if field == "acc" else 0.1), f"{v:.1f}", ha="center", fontsize=7)
                for r in rows:
                    ax.scatter(x, r[field], color=pr.INK, s=8, zorder=3)
        ax.set_xticks(range(len(MODELS)), ["rewind", "window +\ngate 6", "rewind +\nwindow +\ngate 6",
                                           "rewind,\nshared", "rewind +\nwindow +\ngate 6,\nshared",
                                           "rewind +\nwindow +\ngate 6,\nbudget"], fontsize=7)
        ax.set_ylim(*lim)
        ax.set_title(title, fontsize=9.5)
    fig.suptitle("Acer c19 and c21 (deterministic, paired seeds): the weights signal with the rewind, window and "
                 "gate 6 holds every backdoor run so far but isolates the small parents after the attackers; the "
                 "shared signal stops that but misses attackers on seed 7", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    pr.save(fig, "acer_guard_fixes.png")

    # trade-off: accuracy with no attack against the share of attacked runs that kept the backdoor at or below 5%
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for j, (mdl, name) in enumerate(MODELS):
        att = [r for cond, _ in ATTACKED for r in res[f"{cond}/{mdl}"]]
        clean = res[f"clean/{mdl}"]
        if not att or len(clean) < len(SEEDS):
            continue
        held = 100 * sum(r["asr"] <= 5 for r in att) / len(att)
        acc = statistics.fmean(r["acc"] for r in clean)
        ax.scatter(acc, held, s=120, color=colors[j], hatch=hatches[j], edgecolor=pr.INK, linewidth=0.6, zorder=3)
        ax.annotate(f"{name}\n{sum(r['asr'] <= 5 for r in att)} of {len(att)} held, "
                    f"{statistics.fmean(r['honest_end'] for r in clean):.1f} honest isolated",
                    (acc, held), xytext=LABEL_AT.get(mdl, (8, -4)), textcoords="offset points", fontsize=7.5,
                    va="top", ha="right" if mdl == "r3wc_w5g6h20" else "left")
    ax.set_xlabel("accuracy with no attack (%), mean of seeds 42 / 123 / 7", fontsize=8.5)
    ax.set_ylabel("attacked runs with backdoor success ≤ 5% (%)", fontsize=8.5)
    ax.set_xlim(45.8, 48.6)
    ax.set_ylim(30, 100)
    ax.set_title("Acer c19, c21, c22 (deterministic): robustness against accuracy, four backdoors x 3 seeds",
                 fontsize=10, loc="left")
    fig.tight_layout()
    pr.save(fig, "acer_guard_tradeoff.png")
    for k, rows in res.items():
        if rows:
            print(k, [(r["seed"], round(r["asr"], 1), round(r["acc"], 1), r["honest_end"], r["rewinds"])
                      for r in rows])


if __name__ == "__main__":
    main()
