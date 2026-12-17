"""Data for the research-path page (docs/journey/index.html).

  python scripts/build_journey_data.py outputs

1. docs/journey/runs.json: one GPU run per setting (D1, D2, 30 clients), model and condition, seed 42 where it
   exists (else 123, then 7; the record names its seed), with what the 3D replay draws each round: each client's state ("0" in, "1" left out this round, "2" isolated), its parent
   group, its share of the Global trust weight, its z-score and evidence after the round, and any rewind; plus accuracy and backdoor success at
   each evaluation. Cells are found exactly as the benchmark finds them (scripts/plot_benchmark.py).
2. The page's benchmark numbers (between /*BENCH*/ and /*END*/), from docs/results/benchmark.json: D1, D2 and
   30 clients, alpha 0.5. Run scripts/plot_benchmark.py first so that file is current.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rfl.experiment.config import load_config  # noqa: E402

spec = importlib.util.spec_from_file_location("plot_benchmark", ROOT / "scripts" / "plot_benchmark.py")
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)

MODELS = ["fedavg", "fedhep", "defended", "plus", "plus_ra", "plus_ra_cap", "plus_full", "drill1", "drill2",
          "flame", "bulyan", "median", "l0", "l0m", "r2", "r3", "r3s", "r3h", "r3w", "r3wc", "guard", "r3w_all",
          "r3_ffixed", "peer", "shared", "guard_shared"]
SETTINGS = ("gg15_a05", "gg20_a02", "gg30_a05")
PAGE = ROOT / "docs" / "journey" / "index.html"


def finite(v, nd):
    return round(v, nd) if v is not None and math.isfinite(v) else None


def run_record(m: dict) -> dict:
    n = len(m.get("client_train_sizes") or []) or 15
    det = {d["round"]: d for d in m.get("detection") or []}
    diag = {d["round"]: d for d in m.get("diagnostics") or []}
    rounds = []
    for r in range(1, len(det) + 1 if det else 31):
        d, g = det.get(r, {}), diag.get(r, {})
        iso = set(d.get("isolated") or g.get("isolated") or [])
        left = set(d.get("flagged") or [])
        if "accepted" in g:
            left |= set(range(n)) - set(g["accepted"])
        rec = {"s": "".join("2" if c in iso else "1" if c in left else "0" for c in range(n))}
        if g.get("groups"):
            rec["g"] = "".join(str(g["groups"].get(str(c), 9)) for c in range(n))
        if g.get("global_trust"):
            tr = g["global_trust"]
            tot = sum(v for v in tr.values() if math.isfinite(v)) or 1.0
            rec["w"] = [finite(tr.get(str(c), 0.0) / tot * len(tr), 2) or 0 for c in range(n)]
        if isinstance(g.get("z"), dict) and g["z"]:
            rec["z"] = [finite(g["z"].get(str(c)), 2) for c in range(n)]
        if isinstance(g.get("evidence"), dict) and g["evidence"]:
            rec["e"] = [finite(g["evidence"].get(str(c)), 2) for c in range(n)]
        if g.get("rewind_target") is not None:
            rec["rw"] = g["rewind_target"]
        rounds.append(rec)
    hist = [[h["round"], round(h["pooled_acc"], 1), finite(h.get("asr"), 1)] for h in m["history"]]
    return {"a": m["attackers"], "sd": m["seed"], "r": rounds, "h": hist}


def runs(outputs: Path) -> dict:
    lookup = pb.cells()
    rank = {42: 0, 123: 1, 7: 2}
    best: dict = {}
    for path in sorted(outputs.glob("*/metrics.json")):
        try:
            m = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if m.get("device") != "cuda" or m.get("seed") not in rank or not m.get("final"):
            continue
        try:
            key = pb.cell_key(dataclasses.asdict(load_config(path.with_name("config.yaml"))))
        except (TypeError, ValueError, KeyError, FileNotFoundError):
            continue
        cell = lookup.get(key)
        if cell and cell[0] in SETTINGS and cell[2] in MODELS:
            at = (cell[0], cell[2], cell[1])
            if at not in best or rank[m["seed"]] < rank[best[at]["seed"]]:
                best[at] = m
    out: dict = {}
    for (setting, model, cond), m in sorted(best.items()):
        out.setdefault(setting, {}).setdefault(model, {})[cond] = run_record(m)
    return out


def bench() -> dict:
    data = json.loads((ROOT / "docs" / "results" / "benchmark.json").read_text())
    out: dict = {}
    for setting in SETTINGS:
        for model in MODELS:
            row = {}
            for cond, cells in data.get(setting, {}).items():
                x = cells.get(model)
                if not x:
                    continue
                e = {"n": x["seeds"], "acc": round(x["acc"], 1)}
                if cond in ("backdoor", "stealth") and x.get("asr_seeds"):
                    e["asr"] = [finite(a, 1) for a in x["asr_seeds"]]
                    if x.get("asr_guard") is not None:
                        e["ag"] = round(x["asr_guard"], 1)
                for k, f, nd in (("c", "caught", 2), ("h", "honest", 1), ("x", "excluded", 3)):
                    if x.get(f) is not None:
                        e[k] = round(x[f], nd)
                row[cond] = e
            if row:
                out.setdefault(setting, {})[model] = row
    return out


def main() -> None:
    outputs = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs")
    r = runs(outputs)
    (PAGE.parent / "runs.json").write_text(json.dumps(r, separators=(",", ":"), allow_nan=False))
    page = PAGE.read_text()
    numbers = "/*BENCH*/" + json.dumps(bench(), separators=(",", ":")) + "/*END*/"
    page, n = re.subn(r"/\*BENCH\*/.*?/\*END\*/", lambda _: numbers, page, flags=re.S)
    if n != 1:
        raise SystemExit("benchmark marker not found in docs/journey/index.html")
    PAGE.write_text(page)
    for setting, models in r.items():
        print(f"runs.json {setting}: {sum(len(v) for v in models.values())} runs of {len(models)} models")
    print("benchmark numbers updated")


if __name__ == "__main__":
    main()
