"""gpu_c22 and gpu_c21 (predictions P173-P179): the two checks of the shared head and random patches.

  python scripts/analyze_head_checks.py outputs_cards/rtx_pro_4500_blackwell [seeds, e.g. 42,123,7]

One row per attack and model: runs held at D1, D2 and 30 clients (backdoor success at round 30 at or below 5%),
mean success, accuracy, honest clients isolated per run, attackers isolated, and runs held with private-view
prediction (24). The last block gives the zero-sum gaps, with the cut at 0.05. Works on whatever has finished."""
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

SEEDS = {int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "42,123,7").split(",")}
SETS = ("gg15_a05", "gg20_a02", "gg30_a05")
ARMS = ("l0", "l0st", "l0z", "l0rp", "l0zrp")
KINDS = ("clean", "backdoor", "stealth", "backdoor_row", "backdoor_both", "backdoor_balanced", "backdoor_balboth",
         "backdoor_blend", "backdoor_blendbal", "backdoor_p10", "alie", "sign")
runs, gaps = defaultdict(list), defaultdict(lambda: ([], []))
for p in Path(sys.argv[1]).glob("gg*_np_s*/metrics.json"):
    setting, cond, rest = p.parent.name.split("__")
    arm, seed = rest.rsplit("_np_s", 1)
    if arm not in ARMS or int(seed) not in SEEDS:
        continue
    m = json.loads(p.read_text())
    last, bad = m["history"][-1], set(m["attackers"] or [])
    iso = set((m["detection"] or [{}])[-1].get("isolated") or [])
    kind = re.sub(r"^([a-z]+)\d+", r"\1", cond)
    view = ((last.get("private_view") or {}).get("24") or {}).get("asr")
    runs[kind, arm, setting].append((last["pooled_acc"], last.get("asr"), len(iso - bad), len(iso & bad), len(bad),
                                     view))
    for d in m["diagnostics"] or []:
        for c, g in (d.get("zero_sum") or {}).get("gaps", {}).items():
            gaps[kind][int(c) in bad].append(g)


def held(xs, i=1):
    v = [x[i] for x in xs if x[i] is not None]
    return f"{sum(a <= 5 for a in v)}/{len(v)}" if v else "-"


print("attack     model  held D1 D2 30    | all   success |  acc  D1 D2 30        | honest | caught | view24")
for k in KINDS:
    for a in ARMS:
        xs = [x for s in SETS for x in runs[k, a, s]]
        if not xs:
            continue
        acc = " ".join(f"{st.mean(x[0] for x in runs[k, a, s]):4.1f}" if runs[k, a, s] else "   -" for s in SETS)
        asr = [x[1] for x in xs if x[1] is not None]
        caught = f"{sum(x[3] for x in xs)}/{sum(x[4] for x in xs)}"
        print(f"{k.removeprefix('backdoor_'):10s} {a:6s}", *(f"{held(runs[k, a, s]):>5s}" for s in SETS),
              f"| {held(xs):>5s} {st.mean(asr or [0]):5.1f} | {acc} |",
              f"{st.mean(x[2] for x in xs):4.1f} | {caught} | {held(xs, 5)}")
print("zero-sum gap: largest of an honest client | attackers: smallest, median, share above 0.05")
for k in KINDS:
    good, bad = gaps[k]
    if good:
        over = sum(g > 0.05 for g in bad) / max(1, len(bad))
        print(f"{k:18s} {max(good):.4f} |", f"{min(bad):.4f} {st.median(bad):.4f} {over:.0%}" if bad else "-")
