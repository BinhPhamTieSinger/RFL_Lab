"""Replay (2026-12-22): would a screen that compares each client with its own past, instead of with the other
clients, spare the honest clients the population screen isolates after round 5, and still catch attackers that
start late or come and go?

  python scripts/analyze_own_baseline.py outputs

Runs: every logged union-screen run with both signals' scores (FedHEP-Guard family: guard, guard_g6h20,
guard_w5g6h20, r3wc, r3wc_g6h20, r3wc_w5g6h20) on the GPU server (CUDA) with no attack, a backdoor from round 1,
from round 10 (sleeper) or 2 rounds on and 1 off, and the candidate on the Acer (XPU).

Own-baseline rule, per signal s (whole update, critical layers): from round 6, a client's residual is its robust z
minus the mean of its own earlier z (at least 3 earlier scored rounds); residuals are robust-z-scored across the
clients of the round (d); a CUSUM S <- max(0, S + |d| - 1 - k) alarms when S > h; a client alarms when either
signal does. Compared with the population screen's real isolations from round 6 on.

Limits: replayed on the real runs' scores, so a client the real run isolated is not scored afterwards; the own-
baseline rule's honest alarms and attacker catches are therefore lower bounds, and the trajectory is the real one.
Writes docs/figures/own_baseline_replay.png and docs/results/own_baseline_replay.json.
"""
from __future__ import annotations

import glob
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("replay_screen", Path(__file__).with_name("replay_screen.py"))
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)
pr = rs.pr
plt = pr.plt
GPU_MODELS = ("guard", "guard_g6h20", "r3wc", "r3wc_g6h20", "guard_w5g6h20", "r3wc_w5g6h20")
CONDS = ("clean", "backdoor3", "backdoor4", "stealth3", "stealth4", "backdoor3_sleeper10", "backdoor4_sleeper10",
         "backdoor6_sleeper10", "backdoor10_sleeper10", "backdoor3_burst21", "backdoor4_burst21",
         "backdoor6_burst21", "backdoor10_burst21")
T0, BURN = 6, 3
RULES = {"k 0.5, h 6": (0.5, 6.0), "k 1, h 6": (1.0, 6.0), "k 1, h 10": (1.0, 10.0)}


def load(out: Path) -> list[tuple[str, dict]]:
    runs = []
    pats = [f"gg*__{c}__*_s*" for c in CONDS] + ["x19_a05__*__guard_w5g6h20_s*"]
    for pat in pats:
        for p in sorted(glob.glob(str(out / pat / "metrics.json"))):
            name = Path(p).parent.name
            m = json.loads(Path(p).read_text())
            d0 = (m.get("diagnostics") or [{}])[0]
            if "critical_scores" not in d0.get("score_stats", {}):
                continue
            if name.startswith("gg") and (name.split("__")[2].rsplit("_s", 1)[0] not in GPU_MODELS
                                          or m.get("device") != "cuda"):
                continue
            runs.append((name, m))
    return runs


def group(name: str) -> tuple[str, str]:
    setting = name.split("__")[0] if name.startswith("gg") else "acer15_a05"
    cond = name.split("__")[1]
    kind = ("clean" if cond == "clean" else "late" if "sleeper" in cond else "onoff"
            if ("burst" in cond or "onoff" in cond) else "from1")
    return setting, kind


def own_baseline(rows: list[dict], k: float, h: float) -> dict[int, int]:
    hist = {s: defaultdict(list) for s in ("zw", "zc")}
    cusum = {s: defaultdict(float) for s in ("zw", "zc")}
    alarm: dict[int, int] = {}
    for r in rows:
        for s in ("zw", "zc"):
            res = {c: v - np.mean(hist[s][c]) for c, v in r[s].items() if len(hist[s][c]) >= BURN}
            if r["round"] >= T0 and len(res) > 3:
                vals = np.array(list(res.values()))
                med = np.median(vals)
                mad = max(1.4826 * np.median(np.abs(vals - med)), 0.1 * abs(med), 1e-6)
                for c, v in res.items():
                    if c not in alarm:
                        cusum[s][c] = max(0.0, cusum[s][c] + abs((v - med) / mad) - 1.0 - k)
                        if cusum[s][c] > h:
                            alarm[c] = r["round"]
            for c, v in r[s].items():
                hist[s][c].append(v)
    return alarm


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    runs = load(out)
    res: dict = {}
    for rule, (k, h) in RULES.items():
        acc = defaultdict(lambda: defaultdict(int))
        for name, m in runs:
            setting, kind = group(name)
            att = set(m["attackers"] or [])
            first: dict[int, int] = {}
            for d in m["diagnostics"]:
                for c in d["isolated"]:
                    first.setdefault(c, d["round"])
            alarm = own_baseline(rs.rounds(m), k, h)
            start = 10 if kind == "late" else 1
            a = acc[f"{setting}|{kind}"]
            a["runs"] += 1
            a["honest_own"] += sum(c not in att for c in alarm)
            a["honest_pop"] += sum(c not in att and r >= T0 for c, r in first.items())
            live = [c for c in att if first.get(c, 99) >= T0]
            a["live"] += len(live)
            a["caught_own"] += sum(c in alarm and alarm[c] >= start for c in live)
            a["caught_pop"] += sum(c in first for c in live)
        res[rule] = {key: dict(v) for key, v in acc.items()}
    (ROOT / "docs" / "results" / "own_baseline_replay.json").write_text(json.dumps(
        {"runs": len(runs), "t0": T0, "burn": BURN, "rules": res}, indent=1))

    pr.style()
    rule = "k 1, h 6"
    r = res[rule]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    clean = sorted(key.split("|")[0] for key in r if key.endswith("|clean"))
    x = np.arange(len(clean))
    for k_, (label, col) in enumerate([("population screen (real runs)", "honest_pop"),
                                       (f"own-baseline replay ({rule})", "honest_own")]):
        vals = [r[f"{s}|clean"][col] / r[f"{s}|clean"]["runs"] for s in clean]
        axes[0].bar(x + (k_ - 0.5) * 0.38, vals, width=0.36, color=pr.SLOT[k_], label=label)
    axes[0].set_xticks(x, [s.replace("gg", "").replace("_a0", ", α 0.") for s in clean], fontsize=8)
    axes[0].set_ylabel("honest clients flagged per run, rounds 6-30")
    axes[0].set_title("No attack: honest clients flagged after round 5", fontsize=10)
    axes[0].legend(fontsize=8)
    late = sorted({key.split("|")[0] for key in r if key.endswith(("|late", "|onoff"))})
    x = np.arange(len(late))
    pairs = [("population screen", "caught_pop"), ("own-baseline replay", "caught_own")]
    for k_, (label, col) in enumerate(pairs):
        vals = []
        for s in late:
            got = [r.get(f"{s}|{kind}", {}) for kind in ("late", "onoff")]
            vals.append(100 * sum(g.get(col, 0) for g in got) / max(sum(g.get("live", 0) for g in got), 1))
        axes[1].bar(x + (k_ - 0.5) * 0.38, vals, width=0.36, color=pr.SLOT[k_], label=label)
    axes[1].set_xticks(x, [s.replace("gg", "").replace("_a0", ", α 0.") for s in late], fontsize=8)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("attackers still in at round 6 that are caught (%)")
    axes[1].set_title("Sleeper (from round 10) and 2-on-1-off backdoors", fontsize=10)
    axes[1].legend(fontsize=8)
    fig.suptitle(f"Replay on {len(runs)} logged runs (GPU: CUDA, FedHEP-Guard family; Acer: XPU, the candidate); "
                 "x axis: clients, α", fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "own_baseline_replay.png", dpi=130)
    for rule_, rr in res.items():
        print(rule_)
        for key in sorted(rr):
            v = rr[key]
            print(f"  {key:22s} runs {v['runs']:3d} honest/run own {v['honest_own'] / v['runs']:5.2f} "
                  f"pop {v['honest_pop'] / v['runs']:5.2f}" + (f" | live {v['live']:3d} own {v['caught_own']} "
                                                            f"pop {v['caught_pop']}" if v["live"] else ""))


if __name__ == "__main__":
    main()
