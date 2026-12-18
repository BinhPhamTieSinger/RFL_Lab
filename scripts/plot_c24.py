"""Acer c24 with c20: is the backdoor's growth after the attack stops FedHEP's model or its local epochs? (P94-P95)

  python scripts/plot_c24.py outputs

A 2 x 2: FedAvg with 3 (acer_c20) and 5 local epochs (acer_c24), plain FedHEP with 3 (acer_c24) and 5 (acer_c20).
15 clients, alpha 0.5, 3 backdoor attackers who train honestly after round 15 or 10, 30 rounds, deterministic, the
same data split, attackers and initial weights per seed in all four. Writes docs/figures/acer_c24_epochs.png and
docs/results/acer_c24.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plot_results", Path(__file__).with_name("plot_results.py"))
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)
plt = pr.plt

SEEDS = (42, 123, 7)
STOPS = (15, 10)
ARMS = [("fedavg", "FedAvg, 3 local epochs (c20)"), ("fedavg_e5", "FedAvg, 5 local epochs (c24)"),
        ("fedhep_e3", "FedHEP, 3 local epochs (c24)"), ("fedhep", "FedHEP, 5 local epochs (c20)")]


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res: dict = {}
    for stop in STOPS:
        for arm, _ in ARMS:
            for s in SEEDS:
                m = json.loads((out / f"x20_a05__stop{stop}__{arm}_s{s}" / "metrics.json").read_text())
                res[f"stop{stop}/{arm}/{s}"] = {"accuracy": m["history"][-1]["pooled_acc"],
                                                "asr": {h["round"]: h.get("asr") or 0.0 for h in m["history"]}}
    (ROOT / "docs" / "results" / "acer_c24.json").write_text(json.dumps(res, indent=1))
    fig, axes = plt.subplots(2, 4, figsize=(19, 8), sharey=True)
    colors = dict(zip(SEEDS, (pr.SLOT[0], pr.SLOT[1], pr.SLOT[3]), strict=True))
    for i, stop in enumerate(STOPS):
        for j, (arm, name) in enumerate(ARMS):
            ax = axes[i, j]
            for s in SEEDS:
                a = res[f"stop{stop}/{arm}/{s}"]["asr"]
                ax.plot(list(a), list(a.values()), color=colors[s], linewidth=2, marker="o", markersize=4,
                        label=f"seed {s}: {a[stop]:.0f} → {a[30]:.0f}%")
            ax.axvspan(0, stop, color=pr.INK2, alpha=0.07)
            ax.axvline(stop, color=pr.INK2, linestyle=":", linewidth=1.2)
            ax.set_ylim(0, 100)
            ax.set_xlim(0, 31)
            ax.set_xlabel("round", fontsize=8)
            ax.legend(fontsize=7.5, loc="upper left", title="at the stop → round 30", title_fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"attack stops after round {stop}\nbackdoor success (%)", fontsize=8.5)
            if i == 0:
                ax.set_title(name, fontsize=9.5)
    fig.suptitle("Acer c20 + c24 (deterministic, 15 clients, α 0.5, 3 attackers who train honestly after the "
                 "stop; shaded: attack on): the growth follows the model, not the local epochs",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    pr.save(fig, "acer_c24_epochs.png")


if __name__ == "__main__":
    main()
