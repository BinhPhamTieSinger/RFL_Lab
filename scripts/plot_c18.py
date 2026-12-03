"""Acer c17c, c17d, c18 and c18a (report 8.2; P76-P79).

  python scripts/plot_c18.py outputs

Runs (Acer, XPU, 15 clients, alpha 0.5, 3 backdoor attackers):
  acer_c18_repeats.yaml (x18_a05__*__rep<k>__*_s7): seed 7 run 4 times per arm, nothing changed, with the run of
    the same arm from acer_c17 / acer_c16 / acer_c14 as a fifth;
  acer_c17c_rewind_persistence.yaml (x17_a05__*__guard*): FedHEP-Guard's rewind with and without the window and
    gate 6 / 20, against the same screen without a rewind (x17_a05__*__r3wc_w5g6h20);
  acer_c17d_stop15.yaml (x17_a05__stop15__defended): Defended FedHEP, the backdoor stopping after round 15.
acer_c18a_determinism.yaml is checked in the log (two identical runs, with and without run.deterministic).
Writes docs/figures/acer_repeats_rewind.png and docs/results/acer_c18.json."""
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
REPEAT_ARMS = [("onoff21", "r3wc", "x16_a05__onoff21__r3wc_s7", "on-off 2/1\nunion screen"),
               ("onoff21", "r3wc_w5g6h20", "x17_a05__onoff21__r3wc_w5g6h20_s7", "on-off 2/1\nwindow + gate 6"),
               ("stealth3", "r3wc", "x14_a05__stealth3__r3wc_s7", "stealth\nunion screen"),
               ("stealth3", "r3wc_w5g6h20", "x17_a05__stealth3__r3wc_w5g6h20_s7", "stealth\nwindow + gate 6")]
REWIND_MODELS = [("guard", "rewind only (FedHEP-Guard)"), ("r3wc_w5g6h20", "window + gate 6, no rewind"),
                 ("guard_w5g6h20", "rewind + window + gate 6")]


def load(out: Path, name: str) -> dict | None:
    p = out / name / "metrics.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    return m if m.get("final") else None


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res: dict = {"repeats": {}, "rewind": {}, "stop15": {}}
    for cond, mdl, earlier, _ in REPEAT_ARMS:
        rows = [c16.run(m) for k in range(1, 5) if (m := load(out, f"x18_a05__{cond}__rep{k}__{mdl}_s7"))]
        first = load(out, earlier)
        res["repeats"][f"{cond}/{mdl}"] = {"repeats": rows, "earlier": c16.run(first) if first else None}
    for cond in ("sleeper3", "onoff21"):
        for mdl, _ in REWIND_MODELS:
            res["rewind"][f"{cond}/{mdl}"] = [c16.run(m) for s in SEEDS
                                              if (m := load(out, f"x17_a05__{cond}__{mdl}_s{s}"))]
    for s in SEEDS:
        m = load(out, f"x17_a05__stop15__defended_s{s}")
        if m:
            res["stop15"][s] = [{"round": h["round"], "asr": h.get("asr") or 0.0, **h.get("asr_heads", {})}
                                for h in m["history"]]
    (ROOT / "docs" / "results" / "acer_c18.json").write_text(json.dumps(res, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(20, 5), gridspec_kw={"width_ratios": [1.3, 1.3, 1.1]})
    ax = axes[0]
    for i, (cond, mdl, _earlier, _label) in enumerate(REPEAT_ARMS):
        cell = res["repeats"][f"{cond}/{mdl}"]
        for k, r in enumerate(cell["repeats"]):
            ax.scatter(i - 0.15 + 0.1 * k, r["asr"], color=pr.SLOT[0], s=36, zorder=3,
                       label="4 repeats, nothing changed (acer_c18)" if i == 0 and k == 0 else None)
        if cell["earlier"]:
            ax.scatter(i + 0.3, cell["earlier"]["asr"], color=pr.INK, marker="D", s=30, zorder=3,
                       label="the run in acer_c14 / c16 / c17" if i == 0 else None)
    ax.axhspan(0, 5, color=pr.SLOT[2], alpha=0.12)
    ax.text(3.45, 6, "≤ 5%", fontsize=7, ha="right", color=pr.INK2)
    ax.set_xticks(range(len(REPEAT_ARMS)), [a[3] for a in REPEAT_ARMS], fontsize=8)
    ax.set_xlim(-0.5, len(REPEAT_ARMS) - 0.5)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7.5, loc="center left")
    ax.set_title("seed 7, the same run repeated: backdoor success (%) at round 30\n(default kernels, not "
                 "deterministic)", fontsize=9.5)
    ax = axes[1]
    colors = [pr.SLOT[3], pr.SLOT[1], pr.SLOT[0]]
    w = 0.26
    for j, (mdl, name) in enumerate(REWIND_MODELS):
        for i, cond in enumerate(("sleeper3", "onoff21")):
            rows = res["rewind"][f"{cond}/{mdl}"]
            if not rows:
                continue
            x = i + (j - 1) * w
            ax.bar(x, statistics.fmean(r["asr"] for r in rows), w * 0.95, color=colors[j], alpha=0.85,
                   label=name if i == 0 else None)
            for r in rows:
                ax.scatter(x, r["asr"], color=pr.INK, s=12, zorder=3)
    ax.set_xticks([0, 1], ["sleeper backdoor\n(from round 10)", "on-off backdoor\n(2 on, 1 off)"], fontsize=8)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("detection and repair together: backdoor success (%),\ndots = seeds 42 / 123 / 7", fontsize=9.5)
    ax = axes[2]
    for s, color in zip(SEEDS, (pr.SLOT[0], pr.SLOT[1], pr.SLOT[3]), strict=True):
        rows = res["stop15"].get(s, [])
        ax.plot([r["round"] for r in rows], [r["asr"] for r in rows], color=color, linewidth=2, marker="o",
                markersize=4, label=f"seed {s}")
    ax.axvline(15, color=pr.INK2, linestyle=":", linewidth=1.2)
    ax.text(15.4, 95, "last backdoor\nupdate: round 15", fontsize=7.5, va="top")
    ax.set_ylim(0, 100)
    ax.set_xlabel("round", fontsize=8)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.set_title("Defended FedHEP, no screen, the backdoor stops after\nround 15: backdoor success (%) keeps "
                 "rising", fontsize=9.5)
    fig.suptitle("Acer c17c, c17d, c18: one seed's outcome flips between runs; the rewind with the window and "
                 "gate stops the sleeper on every seed; a backdoor grows after the attack stops",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    pr.save(fig, "acer_repeats_rewind.png")


if __name__ == "__main__":
    main()
