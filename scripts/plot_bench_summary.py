"""Benchmark summary across settings (report 6.1): where each key model holds the backdoor, at what cost.

  python scripts/plot_bench_summary.py

Reads docs/results/benchmark.json (written by scripts/plot_benchmark.py; GPU server only). For the key models and
every setting with backdoor runs: backdoor and stealth-backdoor runs held at or below 5% (of the seeds run), and
accuracy with no attack minus undefended FedHEP's. Writes docs/figures/bench/summary_backdoor_cost.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import plot_results as pr  # noqa: E402

plt = pr.plt
ROOT = Path(__file__).resolve().parents[1]
SETTINGS = [("gg15_a05", "D1\n15, α 0.5"), ("gg20_a05", "20, α 0.5"), ("gg20_a02", "D2\n20, α 0.2"),
            ("gg30_a05", "30, α 0.5"), ("gg50_a05", "50, α 0.5"), ("gg15_a01", "15, α 0.1"), ("gg30_a01", "30, α 0.1"),
            ("gg50_a01", "50, α 0.1")]
MODELS = [("defended", "Defended FedHEP"), ("plus", "FedHEP+"), ("plus_w", "FedHEP+, whole update"),
          ("bulyan", "Bulyan"), ("flame", "FLAME"), ("r3wc", "Union screen"), ("guard", "FedHEP-Guard"), ("r3wc_g6h20", "Union screen, gates 6 / 20"),
          ("guard_g6h20", "FedHEP-Guard, gates 6 / 20")]


def main() -> None:
    pr.style()
    bench = json.loads((ROOT / "docs" / "results" / "benchmark.json").read_text())
    held = np.full((len(MODELS), len(SETTINGS)), np.nan)
    cost = np.full_like(held, np.nan)
    text_h = [["" for _ in SETTINGS] for _ in MODELS]
    text_c = [["" for _ in SETTINGS] for _ in MODELS]
    for j, (s, _) in enumerate(SETTINGS):
        base = bench[s]["clean"].get("fedhep", {}).get("acc")
        for i, (m, _) in enumerate(MODELS):
            seeds = [a for c in ("backdoor", "stealth")
                     for a in bench[s].get(c, {}).get(m, {}).get("asr_seeds", [])]
            if seeds:
                k = sum(a <= 5 for a in seeds)
                held[i, j] = k / len(seeds)
                text_h[i][j] = f"{k}/{len(seeds)}"
            clean = bench[s]["clean"].get(m, {}).get("acc")
            if clean is not None and base is not None:
                cost[i, j] = clean - base
                text_c[i][j] = f"{clean - base:+.1f}"
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"wspace": 0.45})
    for ax, mat, txt, title, cmap, lims in [
            (axes[0], held, text_h, "Backdoor and stealth-backdoor runs held at or below 5%", "Greens", (0, 1)),
            (axes[1], cost, text_c, "Accuracy with no attack minus undefended FedHEP's (points)", "RdYlGn",
             (-12, 12))]:
        ax.imshow(mat, cmap=cmap, vmin=lims[0], vmax=lims[1], aspect="auto")
        for i in range(len(MODELS)):
            for j in range(len(SETTINGS)):
                dark = cmap == "Greens" and not np.isnan(mat[i, j]) and mat[i, j] > 0.6
                ax.text(j, i, txt[i][j] or "-", ha="center", va="center", fontsize=8.5,
                        color="white" if dark else pr.INK)
        ax.set_xticks(range(len(SETTINGS)), [lab for _, lab in SETTINGS], fontsize=8.5)
        ax.set_yticks(range(len(MODELS)), [lab for _, lab in MODELS], fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(False)
    fig.suptitle("GPU benchmark, all settings with backdoor runs (clients, α); 20% attackers; seeds 42 / 123 / 7 "
                 "where run (settings with fewer seeds per cell are preliminary)", fontsize=10, x=0.01, ha="left")
    out = ROOT / "docs" / "figures" / "bench" / "summary_backdoor_cost.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
