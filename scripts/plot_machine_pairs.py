"""How much does another machine change the same run? Runs with the same configuration and seed on the lab GPU and
on the Mac or the Acer (D1, 30 rounds), before any rented card was used (P165-P167).

  python scripts/plot_machine_pairs.py outputs

Two runs form a pair if every configuration key both files hold is equal, apart from where the run was made and
fedhep.head_agreement, which only adds a second evaluation. Where the Acer ran one more than once, the latest batch
counts. Left: accuracy difference at round 30. Right: backdoor
success on both machines; runs in the shaded corners hold the backdoor (5% or less) on one machine only. Writes
docs/figures/machine_pairs.png and docs/results/machine_pairs.json."""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
import plot_results as pr  # noqa: E402

plt = pr.plt
ROOT = Path(__file__).resolve().parents[1]
LAB = {"clean": "clean", "backdoor3": "backdoor3", "backdoor5": "backdoor5", "stealth3": "stealth3",
       "onoff21": "backdoor3_burst21", "sleeper3": "backdoor3_sleeper10"}
WHERE = {"device", "output_dir", "name", "root", "seeds", "threads", "deterministic", "head_agreement"}
MACHINES = {"mps": ("Mac", "o", "#0072B2"), "xpu": ("Acer", "^", "#D55E00")}


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= flat(v, f"{prefix}{k}.")
        elif k not in WHERE:
            out[prefix + k] = v
    return out


def load(folder: Path) -> tuple[dict, dict] | None:
    if not (folder / "metrics.json").exists() or not (folder / "config.yaml").exists():
        return None
    m = json.loads((folder / "metrics.json").read_text())
    if m["history"][-1]["round"] != 30:
        return None
    return m, flat(yaml.safe_load((folder / "config.yaml").read_text()))


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    pairs = {}
    for folder in sorted(out.iterdir()):
        m = re.match(r"^(?:m7|x\d+[a-z]?_a05)__([a-z0-9]+)__([a-z0-9_]+)_s(\d+)$", folder.name)
        if not m or m[1] not in LAB or "__rep" in folder.name:
            continue
        a, b = load(folder), load(out / f"gg15_a05__{LAB[m[1]]}__{m[2]}_s{m[3]}")
        if not a or not b or a[0].get("device") not in MACHINES or b[0].get("device") != "cuda":
            continue
        if any(a[1][k] != b[1][k] for k in a[1].keys() & b[1].keys()):
            continue
        x, y = a[0]["history"][-1], b[0]["history"][-1]
        pairs[a[0]["device"], m[1], m[2], int(m[3])] = {
            "run": folder.name, "accuracy": x["pooled_acc"], "accuracy_lab": y["pooled_acc"],
            "asr": x.get("asr"), "asr_lab": y.get("asr")}

    summary = {}
    for dev in MACHINES:
        p = [v for k, v in pairs.items() if k[0] == dev]
        gap = [v["accuracy"] - v["accuracy_lab"] for v in p]
        bd = {k: v for k, v in pairs.items() if k[0] == dev and v["asr"] is not None}
        differ = [k for k, v in bd.items() if (v["asr"] <= 5) != (v["asr_lab"] <= 5)]
        summary[dev] = {
            "pairs": len(p), "accuracy_mean_difference": st.mean(gap),
            "accuracy_mean_absolute_difference": st.mean(map(abs, gap)), "accuracy_largest": max(map(abs, gap)),
            "backdoor_pairs": len(bd), "held": sum(v["asr"] <= 5 for v in bd.values()),
            "held_lab": sum(v["asr_lab"] <= 5 for v in bd.values()), "different_outcome": len(differ),
            "by_condition": {c: [sum(k[1] == c for k in bd), sum(k[1] == c for k in differ)]
                             for c in sorted({k[1] for k in bd})}}
    (ROOT / "docs/results/machine_pairs.json").write_text(json.dumps(
        {"summary": summary, "pairs": {"__".join(map(str, k)): v for k, v in pairs.items()}}, indent=1))

    pr.style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    left.axhspan(-0.79, 0.79, color="#E6E6E6", zorder=0)
    left.text(1.5, 0.0, "seed to\nseed\n± 0.79", ha="center", va="center", fontsize=8, color="#555555")
    left.axhline(0, color="#888888", lw=0.8)
    right.fill_between([0.1, 5], 5, 110, color="#F6DDCF", zorder=0)
    right.fill_between([5, 110], 0.1, 5, color="#F6DDCF", zorder=0)
    for i, (dev, (name, marker, colour)) in enumerate(MACHINES.items()):
        gap = [v["accuracy"] - v["accuracy_lab"] for k, v in pairs.items() if k[0] == dev]
        x0 = 1 + i
        left.scatter([x0 + 0.24 * ((j * 0.618) % 1 - 0.5) for j in range(len(gap))], gap, s=20, marker=marker,
                     color=colour, alpha=0.6, linewidths=0)
        left.plot([x0 - 0.2, x0 + 0.2], [st.mean(gap)] * 2, color="black", lw=2)
        s = summary[dev]
        bd = [(v["asr_lab"], v["asr"]) for k, v in pairs.items() if k[0] == dev and v["asr"] is not None]
        right.scatter([max(a, 0.12) for a, _ in bd], [max(b, 0.12) for _, b in bd], s=26, marker=marker,
                      color=colour, alpha=0.6, linewidths=0,
                      label=f"{name}: {s['different_outcome']} of {s['backdoor_pairs']} differ")
    left.set_xticks([1, 2], [f"{MACHINES[d][0]}\n({summary[d]['pairs']} pairs)" for d in MACHINES])
    left.set_xlim(0.5, 2.5)
    left.set_ylabel("Accuracy at round 30, minus the lab GPU's (points)")
    left.set_title("(a) Accuracy: no shift on average", loc="left")
    right.set(xscale="log", yscale="log", xlim=(0.1, 110), ylim=(0.1, 110))
    ticks = [0.1, 1, 5, 20, 100]
    right.set_xticks(ticks, [f"{t:g}" for t in ticks])
    right.set_yticks(ticks, [f"{t:g}" for t in ticks])
    right.minorticks_off()
    right.set_xlabel("Backdoor success on the lab GPU (%)")
    right.set_ylabel("Backdoor success on the other machine (%)")
    right.set_title("(b) Backdoor: single runs can flip (shaded corners)", loc="left")
    right.legend(loc="lower right", frameon=True, fontsize=8)
    fig.savefig(ROOT / "docs/figures/machine_pairs.png", dpi=160)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
