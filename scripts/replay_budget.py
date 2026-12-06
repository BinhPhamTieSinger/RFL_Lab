"""Offline: an isolation budget (plus.isolation_budget) on the union screen's logs (report 8.2, 2026-12-07).

  python scripts/replay_budget.py outputs

Honest isolations come in groups, the members of the smaller parents, and in the plain-backdoor runs they
follow the attackers' isolation (scripts/diag_parent_cascade.py). A budget of B clients isolated at once stops
that cascade when the attackers go first. Replayed on the GPU's union-screen runs (`gg*__*__r3wc_s<seed>`) and
on the Acer's deterministic runs of the window with gate 6 / 20 (`x19_a05__*__{r3wc,guard}_w5g6h20`), with
B = f, 1.5 f and 2 f (f = 20% of the clients, the global step's assumed count; B rounded to the nearest whole
client). Limits of the replay: the trajectory is the real run's, and a client kept in by the budget would have
changed the later rounds.
Writes docs/figures/replay_budget.png and docs/results/replay_budget.json."""
from __future__ import annotations

import glob
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pr = _module("plot_results")
rs = _module("replay_screen")
plt = pr.plt
BUDGETS = (("no budget", 0.0), ("2 f", 2.0), ("1.5 f", 1.5), ("f", 1.0))
W5G6 = {"window": 5, "low_gate": 6.0, "two_sided": False, "high_gate": 20.0}
SETTINGS = {"x19_a05": "Acer 15, α 0.5\n(window + gate 6)", "gg15_a05": "GPU 15, α 0.5",
            "gg20_a02": "GPU 20, α 0.2", "gg30_a05": "GPU 30, α 0.5", "gg30_a01": "GPU 30, α 0.1",
            "gg50_a01": "GPU 50, α 0.1"}


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    paths = [(p, {}) for p in glob.glob(str(out / "gg*__*__r3wc_s*" / "metrics.json"))
             if re.search(r"__r3wc_s\d+/", p)]
    paths += [(p, W5G6) for p in glob.glob(str(out / "x19_a05__*__*_w5g6h20_s*" / "metrics.json"))
              if re.search(r"__(r3wc|guard)_w5g6h20_s\d+/", p)]
    res: dict = defaultdict(lambda: defaultdict(lambda: {"runs": 0, "honest": 0, "caught": 0, "attackers": 0}))
    for p, kw in paths:
        m = json.loads(Path(p).read_text())
        name = Path(p).parent.name
        setting, cond = name.split("__")[:2]
        if setting not in SETTINGS or not m.get("final") or "critical_scores" not in m["diagnostics"][0][
                "score_stats"]:
            continue
        kind = "clean" if cond == "clean" else "backdoor" if re.match(r"(backdoor|stealth)", cond) else "poison"
        bad, rows = set(m["attackers"]), rs.rounds(m)
        f = round(0.2 * len(m["client_train_sizes"]))
        for label, b in BUDGETS:
            iso = rs.replay(m, rows=rows, budget=int(b * f + 0.5), **kw)
            c = res[f"{setting}/{kind}"][label]
            c["runs"] += 1
            c["honest"] += sum(k not in bad for k in iso)
            c["caught"] += sum(k in bad for k in iso)
            c["attackers"] += len(bad)
    (ROOT / "docs" / "results" / "replay_budget.json").write_text(json.dumps(res, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    colors = [pr.INK, pr.SLOT[0], pr.SLOT[1], pr.SLOT[3]]
    w = 0.8 / len(BUDGETS)
    for ax, kind, field, title in ((axes[0], "clean", "honest", "no attack: honest clients isolated per run"),
                                   (axes[1], "backdoor", "honest", "backdoor and stealth backdoor: honest "
                                    "clients isolated per run"),
                                   (axes[2], "backdoor", "caught", "backdoor and stealth backdoor: attackers "
                                    "isolated (%)")):
        settings = [s for s in SETTINGS if f"{s}/{kind}" in res]
        for j, ((label, _b), color) in enumerate(zip(BUDGETS, colors, strict=True)):
            for i, s in enumerate(settings):
                c = res[f"{s}/{kind}"][label]
                v = c["honest"] / c["runs"] if field == "honest" else 100 * c["caught"] / max(1, c["attackers"])
                x = i + (j - 1.5) * w
                ax.bar(x, v, w * 0.95, color=color, label=f"budget {label}" if i == 0 and label != "no budget"
                       else (label if i == 0 else None))
                ax.text(x, v + (0.2 if field == "honest" else 1), f"{v:.1f}" if field == "honest" else f"{v:.0f}",
                        ha="center", fontsize=6)
        ax.set_xticks(range(len(settings)), [SETTINGS[s] for s in settings], fontsize=7)
        ax.set_title(title, fontsize=9.5)
        if field == "caught":
            ax.set_ylim(0, 135)
            ax.set_yticks(range(0, 101, 20))
        ax.legend(fontsize=7.5, loc="upper left", ncol=2 if field == "caught" else 1)
    fig.suptitle("Offline replay of an isolation budget (f = 20% of the clients): 1.5 f keeps nearly every "
                 "attacker catch at α 0.5 and removes most honest isolations; at α 0.1 the honest clients "
                 "isolated first use the budget up", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout()
    pr.save(fig, "replay_budget.png")
    for k, v in sorted(res.items()):
        print(k, {lab: (round(c["honest"] / c["runs"], 1), f"{c['caught']}/{c['attackers']}")
                  for lab, c in v.items()})


if __name__ == "__main__":
    main()
