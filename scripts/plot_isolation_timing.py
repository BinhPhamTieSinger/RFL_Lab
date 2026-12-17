"""When does FedHEP-Guard isolate attackers, and when honest clients? (2026-12-17, the handover question)

  python scripts/plot_isolation_timing.py outputs

GPU benchmark runs (D1: 15 clients, alpha 0.5; D2: 20 clients, alpha 0.2; 30 clients, alpha 0.5), every attack
and no attack, seeds 42 / 123 / 7, found as the benchmark finds them (scripts/plot_benchmark.py). For FedHEP+, the
union screen and FedHEP-Guard: the round each client is first isolated, attackers and honest clients counted apart,
as a cumulative share of all the isolations that model made in that setting. Writes
docs/figures/guard_isolation_timing.png and docs/results/isolation_timing.json."""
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
SETTINGS = [("gg15_a05", "D1: 15 clients, α 0.5"), ("gg20_a02", "D2: 20 clients, α 0.2"),
            ("gg30_a05", "30 clients, α 0.5")]
MODELS = [("plus", "FedHEP+"), ("r3wc", "Union screen"), ("guard", "FedHEP-Guard")]
ROUNDS = 30


def collect(out: Path) -> dict:
    lookup = pb.cells()
    res: dict = {}
    for path in sorted(out.glob("gg*/metrics.json")):
        m = json.loads(path.read_text())
        if m.get("device") != "cuda" or not m.get("final"):
            continue
        try:
            key = pb.cell_key(dataclasses.asdict(load_config(path.with_name("config.yaml"))))
        except (TypeError, ValueError, KeyError, FileNotFoundError):
            continue
        cell = lookup.get(key)
        if not cell or cell[0] not in dict(SETTINGS) or cell[2] not in dict(MODELS):
            continue
        attackers = set(m["attackers"]) if cell[1] != "clean" else set()
        first: dict[int, int] = {}
        for d in m.get("detection") or []:
            for c in d.get("isolated") or []:
                first.setdefault(c, d["round"])
        r = res.setdefault(cell[0], {}).setdefault(cell[2], {"attacker": [], "honest": [], "runs": 0,
                                                               "attackers": 0})
        r["runs"] += 1
        r["attackers"] += len(attackers)
        for c, rd in first.items():
            r["attacker" if c in attackers else "honest"].append(rd)
    return res


def main() -> None:
    pr.style()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    res = collect(out)
    (ROOT / "docs" / "results" / "isolation_timing.json").write_text(json.dumps(res, indent=1))
    fig, axes = plt.subplots(len(MODELS), len(SETTINGS), figsize=(15, 10.5), sharex=True, sharey=True)
    for i, (mdl, mname) in enumerate(MODELS):
        for j, (st, sname) in enumerate(SETTINGS):
            ax = axes[i, j]
            r = res.get(st, {}).get(mdl)
            if not r:
                continue
            xs = list(range(1, ROUNDS + 1))
            for kind, color, total, lab in (("attacker", pr.SLOT[1], r["attackers"], "attackers isolated"),
                                             ("honest", pr.SLOT[0], len(r["honest"]), "honest clients isolated")):
                if not total:
                    continue
                ys = [100 * sum(1 for v in r[kind] if v <= x) / total for x in xs]
                ax.plot(xs, ys, color=color, linewidth=2, label=f"{lab} (of {total})")
            ax.axvline(10, color=pr.INK2, linestyle=":", linewidth=1.2)
            late = sum(1 for v in r["honest"] if v > 10)
            ax.text(10.6, 4, f"honest after round 10: {late} of {len(r['honest'])}", fontsize=8, color=pr.INK2)
            ax.set_ylim(0, 102)
            ax.set_xlim(1, ROUNDS)
            if i == 0:
                ax.set_title(sname, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{mname}\ncumulative share (%)", fontsize=9)
            if i == len(MODELS) - 1:
                ax.set_xlabel("round of first isolation", fontsize=9)
            ax.legend(fontsize=7.5, loc="center right")
    fig.suptitle("When the screens isolate: attackers' share is of all attackers in the runs (every attack, "
                 "3 seeds); honest clients' share is of all honest isolations (with no attack too)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "guard_isolation_timing.png", dpi=130)
    print("wrote docs/figures/guard_isolation_timing.png")


if __name__ == "__main__":
    main()
