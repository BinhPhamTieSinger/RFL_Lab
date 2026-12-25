"""Every benchmark model on the same runs: accuracy, held backdoors and honest clients isolated (log 2026-12-24;
all 52 FedHEP-server models since the GPU runs of the same evening).

  python scripts/plot_benchmark_frontier.py outputs

GPU server. Only the cells (setting, condition, seed) that all listed models have run are used, so every model is
averaged over the same runs. Accuracy: mean over the eight conditions of the mean at round 30. Held: backdoor success
at round 30 of 5% or less, plain and stealth backdoor. Writes docs/figures/benchmark_frontier_all.png and
docs/results/benchmark_frontier_all.json."""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import make_benchmark as mb  # noqa: E402
import plot_c27a as c27a  # noqa: E402

pr = c27a.pr
plt = pr.plt
MODELS = {k: v[1] for k, v in mb.MODELS.items() if k not in mb.FEDAVG_FAMILY}
# labelled in the figure: name and label position
LABEL = {"fedhep": ("FedHEP", (8, 8)), "plus_w": ("FedHEP+, whole update, no regroup", (14, -3)),
         "bulyan": ("Bulyan", (-44, -4)), "flame": ("FLAME", (12, -4)), "flame_upd": ("FLAME on updates", (12, -4)),
         "r3wc": ("Union screen", (14, -12)), "guard": ("FedHEP-Guard", (-104, -14)),
         "r3wc_g6h20": ("Union screen, gates 6/20", (14, 0)), "guard_g6h20": ("FedHEP-Guard, gates 6/20", (14, 3)),
         "r3w": ("R3, whole update", (14, -3)), "r3h": ("R3, head gap", (14, -3)),
         "peer": ("Union screen, peer reference", (14, -3))}


def cell(path: Path) -> dict:
    m = json.loads(path.read_text())
    bad, diag = set(m["attackers"] or []), m.get("diagnostics") or [{}]
    return {"acc": m["final"]["pooled"], "asr": m["history"][-1].get("asr"),
            "honest": len(set(diag[-1].get("isolated") or []) - bad)}


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    cells = []
    for n, alpha, _ in mb.SETTINGS:
        for cond in mb.conditions(n, False):
            for seed in (42, 123, 7):
                paths = {k: out / f"{mb.tag(n, alpha)}__{cond}__{k}_s{seed}" / "metrics.json" for k in MODELS}
                if all(p.exists() for p in paths.values()):
                    cells.append((cond.rstrip("0123456789"), {k: cell(p) for k, p in paths.items()}))
    kinds = sorted({k for k, _ in cells})
    res = {"cells": len(cells), "per_condition": {k: sum(c == k for c, _ in cells) for k in kinds}, "models": {}}
    for k in MODELS:
        acc = {c: st.mean(r[k]["acc"] for kind, r in cells if kind == c) for c in kinds}
        asr = [r[k]["asr"] for kind, r in cells if kind in ("backdoor", "stealth")]
        res["models"][k] = {"acc": acc, "mean_acc": st.mean(acc.values()), "held": 100 * st.mean(a <= 5 for a in asr),
                            "backdoor_runs": len(asr), "honest": st.mean(r[k]["honest"] for _, r in cells),
                            "honest_clean": st.mean(r[k]["honest"] for kind, r in cells if kind == "clean")}
        print(f"{MODELS[k]:28s} accuracy {res['models'][k]['mean_acc']:.1f}  held {res['models'][k]['held']:.0f}%  "
              f"honest {res['models'][k]['honest']:.1f} (no attack {res['models'][k]['honest_clean']:.1f})")
    print(res["cells"], res["per_condition"])
    root = c27a.ROOT / "docs"
    (root / "results" / "benchmark_frontier_all.json").write_text(json.dumps(res, indent=1))

    pr.style()
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for k in MODELS:
        m = res["models"][k]
        ax.scatter(m["mean_acc"], m["held"], s=45 + 30 * m["honest"], zorder=3, linewidths=1.2, edgecolors="white",
                   color=pr.SLOT[1] if m["honest"] >= 0.5 else pr.SLOT[0], alpha=0.9)
        if k in LABEL:
            name, at = LABEL[k]
            label = f"{name} ({m['honest']:.1f})" if m["honest"] >= 0.5 else name
            ax.annotate(label, (m["mean_acc"], m["held"]), xytext=at, textcoords="offset points", fontsize=8.5,
                        color=pr.INK)
    low = sum(m["held"] < 10 for m in res["models"].values()) - 1
    ax.text(44.3, -9, f"{low} more models hold under 10%, L0 and FedHEP+ among them", fontsize=8.5, color=pr.INK,
            ha="center")
    ax.scatter([], [], s=45, color=pr.SLOT[0], label="isolates nobody (Bulyan and FLAME leave honest clients out every round)")
    ax.scatter([], [], s=200, color=pr.SLOT[1], label="isolates honest clients (number per run: brackets, size)")
    ax.set_xlim(38.5, 50.8)
    ax.set_ylim(-14, 110)
    ax.set_xlabel("Accuracy (%), mean over no attack and seven attacks")
    ax.set_ylabel("Backdoors held (% of plain and stealth runs)")
    ax.set_title("No model is accurate, holds backdoors and keeps its honest clients")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=9)
    fig.savefig(root / "figures" / "benchmark_frontier_all.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
