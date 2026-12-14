"""Acer c20: does a backdoor grow after the attack stops, without FedHEP's hierarchy? (P82-P84)

  python scripts/plot_c20.py outputs

Runs: acer_c20_amplification.yaml (x20_a05__stop15__*, x20_a05__stop10__*), 15 clients, alpha 0.5, 3 backdoor
attackers who train honestly after round 15 or 10, 30 rounds, run.deterministic. Models: FedAvg (one shared
ResNet-9, 3 local epochs), plain FedHEP and Defended FedHEP (three heads, 5 local epochs). Backdoor success is
measured on the honest clients every 5 rounds. Writes docs/figures/acer_amplification.png and
docs/results/acer_c20.json."""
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
plt = pr.plt
SEEDS = (42, 123, 7)
STOPS = (15, 10)
MODELS = [("fedavg", "FedAvg (one model, no heads)"), ("fedhep", "FedHEP (no defense)"),
          ("defended", "Defended FedHEP")]
HEADS = ("root", "parent", "local")


def load(out: Path, name: str) -> dict | None:
    p = out / name / "metrics.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    return m if m.get("final") else None


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res: dict = {}
    for stop in STOPS:
        for mdl, _ in MODELS:
            for s in SEEDS:
                m = load(out, f"x20_a05__stop{stop}__{mdl}_s{s}")
                if m:
                    res[f"stop{stop}/{mdl}/{s}"] = {
                        "accuracy": m["final"]["pooled"],
                        "history": [{"round": h["round"], "asr": h.get("asr") or 0.0,
                                     **{f"asr_{k}": v for k, v in h.get("asr_heads", {}).items()},
                                     **({"asr_exit_guard": h["guarded"]["asr"]} if "guarded" in h else {})}
                                    for h in m["history"]]}
    (ROOT / "docs" / "results" / "acer_c20.json").write_text(json.dumps(res, indent=1))

    fig, axes = plt.subplots(2, 4, figsize=(21, 8.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    colors = dict(zip(SEEDS, (pr.SLOT[0], pr.SLOT[1], pr.SLOT[3]), strict=True))
    for i, stop in enumerate(STOPS):
        for j, (mdl, name) in enumerate(MODELS):
            ax = axes[i, j]
            for s in SEEDS:
                cell = res.get(f"stop{stop}/{mdl}/{s}")
                if not cell:
                    continue
                h = cell["history"]
                ax.plot([r["round"] for r in h], [r["asr"] for r in h], color=colors[s], linewidth=2, marker="o",
                        markersize=4, label=f"seed {s}")
            ax.axvspan(0, stop, color=pr.INK2, alpha=0.07)
            ax.axvline(stop, color=pr.INK2, linestyle=":", linewidth=1.2)
            ax.text(stop - 0.5, 96, f"attack on\n(rounds 1–{stop})", fontsize=7.5, va="top", ha="right",
                    color=pr.INK2)
            ax.set_ylim(0, 100)
            ax.set_xlim(0, 31)
            ax.set_xlabel("round", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"backdoor stops after round {stop}\nbackdoor success (%)", fontsize=8.5)
                ax.legend(fontsize=7.5, loc="center right")
            if i == 0:
                ax.set_title(name, fontsize=9.5)
        ax = axes[i, 3]
        groups = [("FedAvg", [("fedavg", "asr", "the model")]),
                  ("FedHEP", [("fedhep", f"asr_{h}", f"{h} head") for h in HEADS]),
                  ("Defended FedHEP", [("defended", f"asr_{h}", f"{h} head") for h in HEADS])]
        x = 0.0
        ticks, labels = [], []
        head_color = {"the model": pr.SLOT[0], "root head": pr.SLOT[0], "parent head": pr.SLOT[1],
                      "local head": pr.SLOT[2]}
        for gname, bars in groups:
            for mdl, key, lab in bars:
                vals = [h["history"][-1][key] for s in SEEDS
                        if (h := res.get(f"stop{stop}/{mdl}/{s}")) and key in h["history"][-1]]
                if not vals:
                    continue
                ax.bar(x, statistics.fmean(vals), 0.8, color=head_color[lab], alpha=0.85,
                       label=lab if i == 0 and gname != "FedAvg" and mdl == "fedhep" else None)
                ax.scatter([x] * len(vals), vals, color=pr.INK, s=12, zorder=3)
                x += 1
            ticks.append(x - (len(bars) + 1) / 2)
            labels.append(gname)
            x += 0.8
        ax.set_xticks(ticks, labels, fontsize=8)
        ax.set_ylim(0, 100)
        if i == 0:
            ax.legend(fontsize=7.5, loc="upper left")
            ax.set_title("round 30: which part carries the backdoor\n(bars = mean, dots = seeds)", fontsize=9.5)
    fig.suptitle("Acer c20 (deterministic, 15 clients, α 0.5, 3 attackers who train honestly after the stop): "
                 "in FedAvg the backdoor holds or fades after the attack stops; "
                 "in FedHEP, defended or not, it keeps growing",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    pr.save(fig, "acer_amplification.png")


if __name__ == "__main__":
    main()
