"""The professor's two thresholds, offline (2026-12-18): would a lower threshold L let honest clients back and
keep attackers out?

  python scripts/plot_hysteresis_offline.py outputs

GPU benchmark runs of FedHEP+ with the full population (plus_full): isolated clients are still scored every round
and their evidence keeps moving, but nobody is readmitted, so each trajectory after isolation is unaffected by a
readmission. (The isolated clients also enter the median and MAD there, report 7.1c.) For each client isolated at
least once: did its evidence later rise above L? Shares for honest clients, crude attackers (sign flip, label flip,
noise, ALIE, Min-Max) and backdoor attackers (plain and stealth). Writes docs/figures/hysteresis_offline.png and
docs/results/hysteresis_offline.json.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rfl.experiment.config import load_config  # noqa: E402


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pr = _module("plot_results")
pb = _module("plot_benchmark")
plt = pr.plt
SETTINGS = [("gg15_a05", "D1: 15 clients"), ("gg20_a02", "D2: 20 clients"), ("gg30_a05", "30 clients")]
LS = [-1.25, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
GROUPS = [("honest", "honest clients isolated by mistake"), ("crude", "sign / label / noise / ALIE / Min-Max"),
          ("backdoor", "plain and stealth backdoor")]


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    lookup = pb.cells()
    peaks: dict = {s: {g: [] for g, _ in GROUPS} for s, _ in SETTINGS}
    for path in sorted(out.glob("gg*/metrics.json")):
        m = json.loads(path.read_text())
        if m.get("device") != "cuda" or not m.get("final"):
            continue
        try:
            key = pb.cell_key(dataclasses.asdict(load_config(path.with_name("config.yaml"))))
        except (TypeError, ValueError, KeyError, FileNotFoundError):
            continue
        cell = lookup.get(key)
        if not cell or cell[0] not in peaks or cell[2] != "plus_full":
            continue
        attackers = set(m["attackers"]) if cell[1] != "clean" else set()
        first: dict[int, int] = {}
        for i, d in enumerate(m["diagnostics"]):
            for c in d.get("isolated") or []:
                first.setdefault(c, i)
        for c, i in first.items():
            after = [d["evidence"][str(c)] for d in m["diagnostics"][i + 1:] if str(c) in d.get("evidence", {})]
            group = "honest" if c not in attackers else ("backdoor" if cell[1] in ("backdoor", "stealth")
                                                           else "crude")
            peaks[cell[0]][group].append(max(after) if after else float("-inf"))
    shares = {s: {g: [100 * sum(p > L for p in v) / len(v) if v else None for L in LS] for g, v in gs.items()}
              for s, gs in peaks.items()}
    (ROOT / "docs" / "results" / "hysteresis_offline.json").write_text(json.dumps(
        {"L": LS, "shares": shares, "counts": {s: {g: len(v) for g, v in gs.items()} for s, gs in peaks.items()}},
        indent=1))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, (s, name) in zip(axes, SETTINGS, strict=True):
        for k, (g, label) in enumerate(GROUPS):
            ys = shares[s][g]
            if ys[0] is None:
                continue
            ax.plot(LS, ys, color=pr.SLOT[k], linewidth=2, marker="o", markersize=4,
                    label=f"{label} ({len(peaks[s][g])})")
        ax.axvline(-0.75, color=pr.INK2, linestyle=":", linewidth=1)
        ax.text(-0.72, 50, "FedHEP+'s readmit\nthreshold", fontsize=7.5, color=pr.INK2, va="top")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("lower threshold L (readmit when evidence rises above L)", fontsize=8.5)
        ax.set_ylim(0, 102)
        ax.legend(fontsize=7.5, loc="lower left")
    axes[0].set_ylabel("isolated clients whose evidence later\nrises above L (%)", fontsize=9)
    fig.suptitle("FedHEP+ with every client still scored (plus_full, GPU, 3 seeds, every attack): a readmit "
                 "threshold lets attackers back at least as often as honest clients",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    pr.save(fig, "hysteresis_offline.png")


if __name__ == "__main__":
    main()
