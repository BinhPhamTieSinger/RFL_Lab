"""GPU c13 + c13b: the fixes at four settings (2026-12-18; predictions P70-P72, P91).

  python scripts/plot_c13_fixes.py outputs

Settings: D1 (15 clients, alpha 0.5), D2 (20, 0.2), 30 clients (0.5), 50 clients (0.1). Backdoor runs: plain,
stealth, 2 on 1 off and from round 10, seeds 42 / 123 / 7 (12 per setting; FedHEP-Guard's own runs come from the
benchmark and miss some seeds). A run "holds" at or below 5% backdoor success at round 30. Writes
docs/figures/gpu_c13_fixes.png and docs/results/gpu_c13_fixes.json.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import plot_results as pr  # noqa: E402

plt = pr.plt
SETTINGS = [("gg15_a05", "D1", 3), ("gg20_a02", "D2", 4), ("gg30_a05", "30 clients", 6),
            ("gg50_a01", "50 clients, α 0.1", 10)]
MODELS = [("r3wc", "Union screen, no rewind (reference)", pr.INK2), ("guard", "FedHEP-Guard", pr.SLOT[0]),
          ("guard_w5g6h20", "Candidate: window 5, gates 6 / 20", pr.SLOT[1]),
          ("guard_v2", "guard_v2: candidate + two-signal rewind + f floor", pr.SLOT[2]),
          ("guard_w5g6h20_b15", "Candidate + isolation budget 1.5 f", pr.SLOT[3])]
SEEDS = (42, 123, 7)


def run(out: Path, name: str) -> dict | None:
    f = out / name / "metrics.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text())
    if m.get("device") != "cuda" or not m.get("final"):
        return None
    attackers = set(m["attackers"])
    first: dict[int, int] = {}
    for d in m.get("detection") or []:
        for c in d.get("isolated") or []:
            first.setdefault(c, d["round"])
    h = m["history"][-1]
    return {"acc": h["pooled_acc"], "asr": h.get("asr"),
            "honest": sum(1 for c in first if c not in attackers)}


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res: dict = {}
    for st, _, m in SETTINGS:
        conds = [f"backdoor{m}", f"stealth{m}", f"backdoor{m}_burst21", f"backdoor{m}_sleeper10"]
        for model, _, _ in MODELS:
            bd = [r for c in conds for s in SEEDS if (r := run(out, f"{st}__{c}__{model}_s{s}"))]
            clean = [r for s in SEEDS if (r := run(out, f"{st}__clean__{model}_s{s}"))]
            res[f"{st}/{model}"] = {
                "held": sum(r["asr"] <= 5 for r in bd), "backdoor_runs": len(bd),
                "clean_acc": statistics.mean(r["acc"] for r in clean) if clean else None,
                "clean_honest": statistics.mean(r["honest"] for r in clean) if clean else None,
                "clean_runs": len(clean)}
    (ROOT / "docs" / "results" / "gpu_c13_fixes.json").write_text(json.dumps(res, indent=1))
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    width = 0.16
    panels = [("held", "backdoor runs held at or below 5% (%)"), ("clean_acc", "accuracy with no attack (%)"),
              ("clean_honest", "honest clients isolated per run, no attack")]
    for ax, (key, label) in zip(axes, panels, strict=True):
        for k, (model, name, color) in enumerate(MODELS):
            xs, ys, notes = [], [], []
            for i, (st, _, _) in enumerate(SETTINGS):
                r = res[f"{st}/{model}"]
                if key == "held":
                    y = 100 * r["held"] / r["backdoor_runs"] if r["backdoor_runs"] else None
                    note = f"{r['held']}/{r['backdoor_runs']}"
                else:
                    y, note = r[key], ""
                if y is None:
                    continue
                xs.append(i + (k - 2) * width)
                ys.append(y)
                notes.append(note)
            ax.bar(xs, ys, width=width * 0.92, color=color, label=name)
            for x, y, n in zip(xs, ys, notes, strict=True):
                if n:
                    ax.text(x, y + 1, n, ha="center", fontsize=6.5, color=pr.INK2, rotation=90)
        ax.set_xticks(range(len(SETTINGS)), [n for _, n, _ in SETTINGS])
        ax.set_ylabel(label, fontsize=9)
        if key == "held":
            ax.set_ylim(0, 115)
        if key == "clean_acc":
            ax.set_ylim(30, 56)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("GPU c13 + c13b: backdoor runs are plain, stealth, 2 on 1 off and from round 10 (3 seeds each); "
                 "FedHEP-Guard's own runs miss some seeds (counts on the bars)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    pr.save(fig, "gpu_c13_fixes.png")


if __name__ == "__main__":
    main()
