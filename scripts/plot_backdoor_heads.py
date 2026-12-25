"""Which head carries the backdoor (log 2026-12-24, evening): success on the root, parent and private head under L0.

  python scripts/plot_backdoor_heads.py outputs

GPU server, benchmark runs with the plain and the stealth backdoor, round 30. Each head predicts alone, over all 100
classes, on the honest clients' triggered test images. Every run that exists counts (up to 3 seeds x 2 attacks per
setting). Writes docs/figures/backdoor_heads_l0.png and docs/results/backdoor_heads.json (all models)."""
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
HEADS = {"root": "Root head (shared by everyone)", "parent": "Parent head (shared by a group)",
         "local": "Private head (never shared)"}


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res: dict[str, dict] = {}
    for model in (k for k in mb.MODELS if k not in mb.FEDAVG_FAMILY):
        for n, alpha, label in mb.SETTINGS:
            m = round(0.2 * n)
            for cond in (f"backdoor{m}", f"stealth{m}"):
                for seed in (42, 123, 7):
                    p = out / f"{mb.tag(n, alpha)}__{cond}__{model}_s{seed}" / "metrics.json"
                    if p.exists():
                        h = json.loads(p.read_text())["history"][-1]
                        cell = res.setdefault(model, {}).setdefault(label, {k: [] for k in ("ensemble", *HEADS)})
                        cell["ensemble"].append(h["asr"])
                        for k in HEADS:
                            cell[k].append(h["asr_heads"][k])
    (c27a.ROOT / "docs" / "results" / "backdoor_heads.json").write_text(json.dumps(res, indent=1))
    for model in ("fedhep", "defended", "l0", "plus", "median", "bulyan"):
        flat = {k: [a for c in res[model].values() for a in c[k]] for k in ("ensemble", *HEADS)}
        print(model, len(flat["ensemble"]), {k: round(st.mean(v), 1) for k, v in flat.items()})

    pr.style()
    rows = [(lab.replace(" (paper)", ""), c) for lab, c in res["l0"].items()]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, (lab, c) in enumerate(rows):
        ax.plot([st.mean(c["local"]), st.mean(c["root"])], [i, i], color=pr.GRID, lw=2, zorder=1)
        for j, (k, name) in enumerate(HEADS.items()):
            ax.scatter(st.mean(c[k]), i, s=75, color=pr.SLOT[(1, 2, 0)[j]], marker="osD"[j], zorder=3,
                       label=name if i == 0 else None)
            ax.scatter(c[k], [i + (0.22 if k != "parent" else -0.22)] * len(c[k]), s=9, alpha=0.5,
                       color=pr.SLOT[(1, 2, 0)[j]], zorder=2)
    ax.set_yticks(range(len(rows)), [f"{lab} ({len(c['root'])} runs)" for lab, c in rows])
    ax.invert_yaxis()
    ax.set_xlim(-2, 102)
    ax.set_xlabel("Backdoor success of one head alone, round 30 (%). Large marks: mean; small marks: single runs")
    ax.set_title("Under L0 the backdoor lives in the heads that clients share")
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.16), ncol=3, fontsize=9)
    fig.savefig(c27a.ROOT / "docs" / "figures" / "backdoor_heads_l0.png", dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
