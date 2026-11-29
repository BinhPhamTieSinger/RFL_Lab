"""Acer c17: fixes for the failures of c16 (report 8.2; P64-P69), against the union screen of c16.

  python scripts/plot_c17.py outputs

Runs: acer_c17_fixes.yaml (x17_a05__*), 15 clients, alpha 0.5, 3 attackers: 3 bad rounds in any 5 (r3wc_w5), gate 6
with the high side at 20 (r3wc_g6h20), both (r3wc_w5g6h20), a sentence only for single-signal isolations (r3wc_ss).
Control: x16_a05__*__r3wc (permanent isolation, 3 in a row, gate 8). Incomplete runs are left out and counted.
Writes docs/figures/acer_fixes.png and docs/results/acer_c17.json."""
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
MODELS = [("x16", "r3wc", "union screen (3 in a row, gate 8)"), ("x17", "r3wc_w5", "3 bad rounds in any 5"),
          ("x17", "r3wc_g6h20", "gate 6, high side 20"), ("x17", "r3wc_w5g6h20", "both"),
          ("x17", "r3wc_ss", "sentence for single-signal isolations")]
CONDITIONS = [("onoff21", "on-off backdoor\n(2 on, 1 off)"), ("sleeper3", "sleeper backdoor\n(from round 10)"),
              ("onoff3", "on-off backdoor\n(4 on, 6 off)"), ("backdoor3", "backdoor"),
              ("stealth3", "stealth backdoor"), ("clean", "no attack")]
TRACE = "x17_a05__onoff21__r3wc_w5_s7"


def load(out: Path) -> dict:
    res = {}
    for cond, _ in CONDITIONS:
        for pre, mdl, _ in MODELS:
            pre = "x14" if (pre, cond) == ("x16", "stealth3") else pre   # the stealth control ran in acer_c14
            rows = []
            for s in SEEDS:
                p = out / f"{pre}_a05__{cond}__{mdl}_s{s}" / "metrics.json"
                if p.exists():
                    m = json.loads(p.read_text())
                    if m.get("final"):
                        rows.append(c16.run(m))
            res[f"{cond}/{mdl}"] = rows
    return res


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res = load(out)
    (ROOT / "docs" / "results" / "acer_c17.json").write_text(json.dumps(res, indent=1))
    colors = [pr.INK, pr.SLOT[0], pr.SLOT[1], pr.SLOT[2], pr.SLOT[3]]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5), gridspec_kw={"width_ratios": [2.6, 1.2, 1.3]})
    ax = axes[0]
    attacked = [c for c in CONDITIONS if c[0] != "clean" and any(res[f"{c[0]}/{m}"] for _, m, _ in MODELS[1:])]
    w = 0.8 / len(MODELS)
    for j, (_pre, mdl, name) in enumerate(MODELS):
        for i, (cond, _) in enumerate(attacked):
            rows = res[f"{cond}/{mdl}"]
            x = i + (j - 2) * w
            if not rows:
                ax.text(x, 2, "not\nrun", ha="center", fontsize=6, color=pr.INK2)
                continue
            ax.bar(x, statistics.fmean(r["asr"] for r in rows), w * 0.95, color=colors[j], alpha=0.85,
                   label=name if i == 0 else None)
            for r in rows:
                ax.scatter(x, r["asr"], color=pr.INK, s=10, zorder=3)
    ax.set_xticks(range(len(attacked)), [t for _, t in attacked], fontsize=8)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(fontsize=7.5, loc="upper center", ncol=3)
    ax.set_title("backdoor success (%) at round 30, dots = seeds 42 / 123 / 7", fontsize=9.5)
    ax = axes[1]
    for j, (_pre, mdl, _name) in enumerate(MODELS):
        rows = [r for cond, _ in attacked for r in res[f"{cond}/{mdl}"]]
        if not rows:
            continue
        v = statistics.fmean(r["honest_end"] for r in rows)
        ax.bar(j, v, 0.7, color=colors[j])
        safe = sum(r["asr"] <= 5 for r in rows)
        ax.text(j, v + 0.1, f"{v:.1f}\n{safe}/{len(rows)} runs\n≤ 5%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks([])
    ax.set_ylim(0, 8)
    ax.set_title("honest clients isolated at the end, mean over the\nattacked runs above (and runs with "
                 "backdoor ≤ 5%)", fontsize=9.5)
    ax = axes[2]
    m = json.loads((out / TRACE / "metrics.json").read_text())
    bad = set(m["attackers"])
    full = next(d["round"] for d in m["diagnostics"] if bad <= set(d["excluded"]))
    for head, color in (("root", pr.SLOT[0]), ("parent", pr.SLOT[1]), ("local", pr.SLOT[2])):
        ax.plot([h["round"] for h in m["history"]], [h["asr_heads"][head] for h in m["history"]], color=color,
                linewidth=2, marker="o", markersize=4, label=f"{head} head")
    ax.axvline(full, color=pr.INK2, linestyle=":", linewidth=1.2)
    ax.text(full + 0.4, 95, f"all 3 attackers\nexcluded from\nround {full}", fontsize=7.5, va="top")
    ax.set_ylim(0, 100)
    ax.set_xlabel("round", fontsize=8)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("seed 7, on-off 2/1, 3 bad rounds in any 5: backdoor\nsuccess by head keeps rising after the "
                 "attackers are out", fontsize=9.5)
    fig.suptitle("Acer c17 (interim): the window and the lower gate stop the timed backdoors on seeds 42 and 123 "
                 "but isolate more honest clients; on seed 7 the backdoor is in before detection and keeps "
                 "growing",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    pr.save(fig, "acer_fixes.png")
    for k, rows in res.items():
        if rows:
            print(k, [(r["seed"], round(r["asr"], 1), r["honest_end"], r["attackers_end"]) for r in rows])


if __name__ == "__main__":
    main()
