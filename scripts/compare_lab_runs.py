"""Does another GPU model give other results? Repeats the finished lab runs in outputs_lab/ on this machine, with
their own configuration and seed, and compares them with the lab's.

  python scripts/compare_lab_runs.py outputs_cards/rtx_4090            # every lab run; finished ones are skipped
  python scripts/compare_lab_runs.py outputs_cards/rtx_4090 --quick    # eight runs: setup, speed, first look

Prints, for the runs with no attack and with a backdoor: how many are identical, the accuracy difference, and how
many hold the backdoor (success at round 30 at or below 5%) on each side, also per model; then the verdict by the
rule of docs/PREDICTIONS.md (P165-P167). The runs are also the baseline for new runs made on the same card. Writes
card_check.json into the output folder. Stops with an error if a run fails, or if accuracy is on average more than
3 points away, which no change of machine has done (largest so far: 1.3), so the setup is wrong."""
from __future__ import annotations

import argparse
import json
import os
import queue
import statistics as st
import subprocess
import sys
import threading

import gpu_sweep

ROOT = gpu_sweep.ROOT
QUICK = ("gg15_a05__backdoor3__flame_s7", "gg15_a05__stealth3__bulyan_s42", "gg15_a05__clean__plus_w_s123",
         "gg20_a02__stealth4__guard_g6h20_s7", "gg20_a02__backdoor4__flame_s123", "gg20_a02__clean__l0_s42",
         "gg30_a05__clean__r3wc_g6h20_s7", "gg30_a05__backdoor6__guard_g6h20_s42")


def compare(lab: dict, here: dict) -> dict:
    fields = ("pooled_acc", "mean_client_acc", "bottom10", "asr")
    curves = [[[h.get(k) for k in fields] for h in run["history"]] for run in (lab, here)]
    a, b = lab["history"][-1], here["history"][-1]
    return {"identical": curves[0] == curves[1], "accuracy": [a["pooled_acc"], b["pooled_acc"]],
            "asr": [a.get("asr"), b.get("asr")], "minutes": [a["elapsed_s"] / 60, b["elapsed_s"] / 60]}


def summary(runs: dict[str, dict]) -> dict:
    gap = [r["accuracy"][1] - r["accuracy"][0] for r in runs.values()]
    out = {"runs": len(runs), "identical": sum(r["identical"] for r in runs.values()),
           "accuracy_mean_difference": st.mean(gap), "accuracy_mean_absolute_difference": st.mean(map(abs, gap))}
    attacked = [r["asr"] for r in runs.values() if r["asr"][0] is not None]
    if attacked:
        out |= {"held_lab": sum(a <= 5 for a, _ in attacked), "held_here": sum(b <= 5 for _, b in attacked),
                "different_verdict": sum((a <= 5) != (b <= 5) for a, b in attacked)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    names = [n for n in sorted(p.name for p in (ROOT / "outputs_lab").iterdir()) if not a.quick or n in QUICK]
    todo: queue.Queue = queue.Queue()
    for n in names:
        if not (ROOT / a.out / n / "metrics.json").exists():
            todo.put(n)
    (ROOT / "logs").mkdir(exist_ok=True)

    def work(gpu: str) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "4",
               "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        while True:
            try:
                name = todo.get_nowait()
            except queue.Empty:
                return
            with open(ROOT / "logs" / f"lab_{name}.log", "w") as log:
                subprocess.run([sys.executable, str(ROOT / "scripts/run.py"), f"outputs_lab/{name}/config.yaml",
                                "--seeds", name.rsplit("_s", 1)[1], "--set", "data.root=data",
                                f"run.output_dir={a.out}"], cwd=ROOT, env=env, stdout=log, stderr=log)

    threads = [threading.Thread(target=work, args=(g,)) for g in gpu_sweep.gpus()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    runs = {}
    for n in names:
        here = ROOT / a.out / n / "metrics.json"
        if not here.exists():
            sys.exit(f"{n} failed: see logs/lab_{n}.log")
        runs[n] = compare(json.loads((ROOT / "outputs_lab" / n / "metrics.json").read_text()),
                          json.loads(here.read_text()))
    groups = {"no attack": {n: r for n, r in runs.items() if r["asr"][0] is None},
              "backdoor": {n: r for n, r in runs.items() if r["asr"][0] is not None}}
    for model in sorted({n.split("__")[2].rsplit("_s", 1)[0] for n in groups["backdoor"]}):
        groups[f"backdoor, {model}"] = {n: r for n, r in groups["backdoor"].items()
                                        if n.split("__")[2].rsplit("_s", 1)[0] == model}
    res = {k: summary(v) for k, v in groups.items() if v}
    res["speed"] = {"minutes_lab": sum(r["minutes"][0] for r in runs.values()),
                    "minutes_here": sum(r["minutes"][1] for r in runs.values())}
    (ROOT / a.out / "card_check.json").write_text(json.dumps({"summary": res, "runs": runs}, indent=1))
    for k, v in res.items():
        print(f"{k}: " + ", ".join(f"{q.replace('_', ' ')} {x:.2f}" if isinstance(x, float) else
                                   f"{q.replace('_', ' ')} {x}" for q, x in v.items()), flush=True)
    if all(r["identical"] for r in runs.values()):
        print("all identical", flush=True)
    elif not a.quick:
        b = res["backdoor"]
        small = (abs(st.mean(r["accuracy"][1] - r["accuracy"][0] for r in runs.values())) <= 0.5
                 and abs(b["held_here"] - b["held_lab"]) <= 5)
        print(f"Error of this card: {'not considerable' if small else 'considerable'} (rule: accuracy within 0.5 "
              f"points on average, and the number of held backdoor runs of {b['runs']} within 5)", flush=True)
    if st.mean(abs(r["accuracy"][1] - r["accuracy"][0]) for r in runs.values()) > 3:
        sys.exit("accuracy is more than 3 points away from the lab's on average: the setup is wrong")


if __name__ == "__main__":
    main()
