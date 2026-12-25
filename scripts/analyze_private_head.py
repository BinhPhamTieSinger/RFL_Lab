"""gpu_c19, c20 and c21 (predictions P158-P163, P168-P172): the defenses without the clients' private heads.

  python scripts/analyze_private_head.py outputs_cards/rtx_pro_4500_blackwell outputs [seeds, e.g. 42,123,7]

First folder: the runs without the private head (names end in _np). Second: the lab's twins with it. Works on
whatever has finished. "Held": backdoor success at round 30 at or below 5%. Prints one block per question."""
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

NEW, LAB = Path(sys.argv[1]), Path(sys.argv[2])
SEEDS = {int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "42,123,7").split(",")}
SETS = ("gg15_a05", "gg20_a02", "gg30_a05")
ARMS = ("l0", "bulyan", "flame", "plus_w", "r3wc_g6h20", "guard_g6h20", "l0st", "guard_g6h20_st")


def load(folder: Path) -> dict | None:
    if not (folder / "metrics.json").exists():
        return None
    m = json.loads((folder / "metrics.json").read_text())
    h, att = m["history"][-1], set(m["attackers"] or [])
    iso = (m["detection"] or [{}])[-1].get("isolated")
    test = [(d["round"], d["class_energy"]) for d in m["diagnostics"] or [] if d.get("class_energy")]
    return {"acc": h["pooled_acc"], "asr": h.get("asr"), "hon": None if iso is None else len(set(iso) - att),
            "caught": None if iso is None else len(set(iso) & att), "n_att": len(att),
            "view": (h.get("private_view") or {}).get("24"),
            "top_catch": [e["top"] for _, e in test if e["flagged"]],
            "top_quiet": max([e["top"] for _, e in test if not e["flagged"]], default=0),
            "wrong": sum(len(set(e["flagged"]) - att) for _, e in test)}


R, T = defaultdict(dict), defaultdict(dict)       # [setting, condition, arm][seed]
for p in NEW.glob("gg*_np_s*"):
    s, c, rest = p.name.split("__")
    arm, seed = rest.rsplit("_np_s", 1)
    if int(seed) in SEEDS and (x := load(p)):
        kind = re.sub(r"^([a-z]+)\d+", r"\1", c)
        R[s, kind, arm][int(seed)] = x
        if (t := load(LAB / f"{s}__{c}__{arm}_s{seed}")):
            T[s, kind, arm][int(seed)] = t


def rows(d: dict, sets: tuple, kinds: tuple, arm: str) -> list[dict]:
    return [x for s in sets for k in kinds for x in d[s, k, arm].values()]


def held(xs: list[dict]) -> str:
    return f"{sum(x['asr'] <= 5 for x in xs):2d}/{len(xs):<2d}"


def mean(xs: list, key: str) -> str:
    v = [x[key] for x in xs if x[key] is not None]
    return f"{st.mean(v):5.1f}" if v else "    -"


print(f"runs read: {sum(map(len, R.values()))}, seeds {sorted(SEEDS)}")
bd = ("backdoor", "stealth")
print("1. plain + stealth backdoor, held: D1 D2 30 | all | lab twins with the head | accuracy, honest isolated")
for a in ARMS:
    x = rows(R, SETS, bd, a)
    if x:
        print(f"   {a:15s}", " ".join(held(rows(R, (s,), bd, a)) for s in SETS), "|", held(x), "|",
              held(rows(T, SETS, bd, a)), "|", mean(x, "acc"), mean(x, "hon"),
              "| view24", held([v["view"] | {"acc": 0} for v in x if v["view"]]))
print("2. no attack: accuracy D1 D2 30 | honest isolated D1 D2 30 | lab twins: accuracy, honest isolated")
for a in ARMS:
    if rows(R, SETS, ("clean",), a):
        print(f"   {a:15s}", *(mean(rows(R, (s,), ("clean",), a), "acc") for s in SETS), "|",
              *(mean(rows(R, (s,), ("clean",), a), "hon") for s in SETS), "|",
              *(mean(rows(T, (s,), ("clean",), a), "acc") for s in SETS), "|",
              *(mean(rows(T, (s,), ("clean",), a), "hon") for s in SETS))
print("3. harder backdoors: held D1 D2 30 | all | accuracy, honest isolated, caught | success per run")
for k in ("backdoor_burst21", "backdoor_sleeper10", "backdoor_p10", "backdoor_row", "backdoor_features",
          "backdoor_both"):
    for a in ("l0st", "guard_g6h20_st"):
        x = rows(R, SETS, (k,), a)
        if x:
            print(f"   {k[9:]:9s} {a:15s}", " ".join(held(rows(R, (s,), (k,), a)) for s in SETS), "|",
                  held(x), "|", mean(x, "acc"), mean(x, "hon"),
                  f"{sum(v['caught'] for v in x)}/{sum(v['n_att'] for v in x)}",
                  [round(v["asr"]) for v in x], "view24", held([v["view"] | {"acc": 0} for v in x if v["view"]]))
print("4. sign flip, ALIE: accuracy without the head minus the lab twin's (points), mean over pairs")
for a in ARMS:
    out = []
    for k in ("sign", "alie"):
        g = [R[s, k, a][i]["acc"] - T[s, k, a][i]["acc"] for s in SETS for i in R[s, k, a] if i in T[s, k, a]]
        out.append(f"{k} {st.mean(g):+.2f} ({len(g)})" if g else f"{k} acc {mean(rows(R, SETS, (k,), a), 'acc')}")
    print(f"   {a:15s}", ", ".join(out))
print("5. shared-target test: ratio when it catches | largest ratio in rounds without a catch | honest flags")
for a in ("l0st", "guard_g6h20_st"):
    for kinds in (("clean",), bd, ("sign", "alie")):
        x = rows(R, SETS, kinds, a)
        if x:
            c = [t for v in x for t in v["top_catch"]]
            print(f"   {a:15s} {'+'.join(kinds):16s} runs {len(x):2d}",
                  f"{min(c):.1f}-{max(c):.1f}" if c else "none",
                  f"| {max(v['top_quiet'] for v in x):.1f} | {sum(v['wrong'] for v in x)}")
