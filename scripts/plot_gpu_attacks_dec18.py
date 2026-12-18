"""GPU, 2026-12-18: stronger attacks (gpu_c9), the attack suite (gpu_c11, partial), the assumed attacker count of 0
(gpu_c10) and mixed attackers (gpu_c14).

  python scripts/plot_gpu_attacks_dec18.py outputs

Four panels: (a) each model's worst accuracy over gpu_c9's 8 attacks, D1 and D2; (b) accuracy at D1 under
gpu_c11's attacks; (c) the global step assuming no attackers (f = 0) against the benchmark's f: no-attack
accuracy, with plain-backdoor success per seed; (d) highest backdoor success over 3 seeds under each mix
(gpu_c14). Seeds 42 / 123 / 7, CUDA runs only.
Writes docs/figures/gpu_attacks_dec18.png and docs/results/gpu_attacks_dec18.json.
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
SEEDS = (42, 123, 7)
C9 = {"gg15_a05": ["alie3_z1", "alie3_z1.5", "alie3_z3", "ipm3_e0.5", "ipm3_e2", "ipm3_e15", "minmax3_sign",
                   "minmax3_unit"],
      "gg20_a02": ["alie4_z1", "alie4_z1.5", "alie4_z3", "ipm4_e0.5", "ipm4_e2", "ipm4_e20", "minmax4_sign",
                   "minmax4_unit"]}
C9_MODELS = [("fedhep", "FedHEP"), ("defended", "Defended"), ("plus", "FedHEP+"), ("median", "Median"),
             ("bulyan", "Bulyan"), ("flame", "FLAME"), ("r3wc", "Union screen"), ("guard", "FedHEP-Guard")]
C11 = ["minsum3", "fang3_full", "fang3_partial", "poisonedfl3", "xfed3", "sign3_burst21", "sign3_sleeper10"]
C11_MODELS = [("fedhep", "FedHEP", pr.INK2), ("plus", "FedHEP+", pr.SLOT[0]), ("r3wc", "Union screen", pr.SLOT[1]),
              ("guard", "FedHEP-Guard", pr.SLOT[2])]
C14 = {"gg20_a02": ["m1_4", "m2_4", "m3_4", "m6_4", "stealth4"],
       "gg30_a05": ["m1_6", "m2_6", "m3_6", "m6_6", "stealth6"]}
C14_MODELS = [("fedhep", "FedHEP", pr.INK2), ("guard", "FedHEP-Guard", pr.SLOT[0]),
              ("guard_v2", "guard_v2", pr.SLOT[1]), ("flame", "FLAME", pr.SLOT[2]),
              ("r3wc", "Union screen", pr.SLOT[3])]


def vals(out: Path, st: str, cond: str, model: str, key: str) -> list[float]:
    res = []
    for s in SEEDS:
        f = out / f"{st}__{cond}__{model}_s{s}" / "metrics.json"
        if f.exists():
            m = json.loads(f.read_text())
            if m.get("device") == "cuda" and m.get("final"):
                v = m["history"][-1].get(key)
                if v is not None:
                    res.append(v)
    return res


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    data: dict = {"c9_worst": {}, "c11": {}, "c10": {}, "c14": {}}
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.2))
    ax = axes[0]
    for k, st in enumerate(C9):
        worst = []
        for model, _ in C9_MODELS:
            means = [statistics.mean(v) for c in C9[st] if (v := vals(out, st, c, model, "pooled_acc"))]
            worst.append(min(means) if means else 0.0)
        data["c9_worst"][st] = dict(zip([m for m, _ in C9_MODELS], worst, strict=True))
        ax.bar([i + (k - 0.5) * 0.38 for i in range(len(C9_MODELS))], worst, width=0.36, color=pr.SLOT[k],
               label="D1" if k == 0 else "D2")
    ax.set_xticks(range(len(C9_MODELS)), [n for _, n in C9_MODELS], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("worst accuracy over the 8 attacks (%)", fontsize=9)
    ax.set_title("(a) Stronger ALIE, IPM and Min-Max (gpu_c9)", fontsize=9.5)
    ax.legend(fontsize=8)
    ax = axes[1]
    for k, (model, name, color) in enumerate(C11_MODELS):
        ys = [statistics.mean(v) if (v := vals(out, "gg15_a05", c, model, "pooled_acc")) else 0.0 for c in C11]
        data["c11"][model] = dict(zip(C11, ys, strict=True))
        ax.bar([i + (k - 1.5) * 0.2 for i in range(len(C11))], ys, width=0.19, color=color, label=name)
    ax.set_xticks(range(len(C11)), ["Min-Sum", "Fang full", "Fang partial", "PoisonedFL", "XFED",
                                    "sign 2 on 1 off", "sign from r10"], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("accuracy at round 30, D1 (%)", fontsize=9)
    ax.set_title("(b) The attack suite at D1 (gpu_c11)", fontsize=9.5)
    ax.set_ylim(0, 58)
    ax.legend(fontsize=7.5, loc="upper center", ncol=4)
    ax = axes[2]
    sets = [("gg15_a05", "D1", 3), ("gg20_a02", "D2", 4), ("gg30_a05", "30 cl.", 6)]
    arms = [("r3wc", "Union screen, f = 20%", pr.SLOT[0]), ("r3wc_f0", "Union screen, f = 0", pr.SLOT[1]),
            ("guard", "FedHEP-Guard, f = 20%", pr.SLOT[2]), ("guard_f0", "FedHEP-Guard, f = 0", pr.SLOT[3])]
    for k, (model, name, color) in enumerate(arms):
        ys = []
        for st, _, m in sets:
            clean = vals(out, st, "clean", model, "pooled_acc")
            asr = vals(out, st, f"backdoor{m}", model, "asr")
            data["c10"][f"{st}/{model}"] = {"clean_acc": statistics.mean(clean), "backdoor_asr": asr}
            ys.append(statistics.mean(clean))
        xs = [i + (k - 1.5) * 0.2 for i in range(len(sets))]
        ax.bar(xs, ys, width=0.19, color=color, label=name)
        for x, (st, _, _) in zip(xs, sets, strict=True):
            a = data["c10"][f"{st}/{model}"]["backdoor_asr"]
            ax.text(x, 31, "backdoor " + " / ".join(f"{v:.0f}" for v in a), rotation=90, fontsize=6.5,
                    color="white", va="bottom", ha="center")
    ax.set_ylim(30, 56)
    ax.set_xticks(range(len(sets)), [n for _, n, _ in sets])
    ax.set_ylabel("accuracy with no attack (%)", fontsize=9)
    ax.set_title("(c) Global step assuming no attackers (gpu_c10)\nlabels: plain backdoor success per seed (%)",
                 fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper right")
    ax = axes[3]
    labels = []
    for st, conds in C14.items():
        for c in conds:
            mix = c.split("_")[0].replace("stealth4", "stealth only").replace("stealth6", "stealth only")
            labels.append(f"{'D2' if st == 'gg20_a02' else '30 cl.'} {mix}")
    for k, (model, name, color) in enumerate(C14_MODELS):
        ys = []
        for st, conds in C14.items():
            for c in conds:
                v = vals(out, st, c, model, "asr")
                ys.append(max(v) if v else 0.0)
                data["c14"][f"{st}/{c}/{model}"] = v
        ax.bar([i + (k - 2) * 0.16 for i in range(len(labels))], ys, width=0.15, color=color, label=name)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("highest backdoor success over 3 seeds (%)", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title("(d) Mixed attackers (gpu_c14): M1 + sign flip, M2 + ALIE,\n"
                 "M3 + sign-flip decoys, M6 backdoor + XFED", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper center", ncol=3)
    (ROOT / "docs" / "results" / "gpu_attacks_dec18.json").write_text(json.dumps(data, indent=1))
    fig.tight_layout()
    pr.save(fig, "gpu_attacks_dec18.png")


if __name__ == "__main__":
    main()
