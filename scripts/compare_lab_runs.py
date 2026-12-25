"""Does this machine reproduce the lab GPU server? Repeats the finished lab runs in outputs_lab/ with their own
configuration and compares every evaluation (rounds 5, 10, ..., 30) and every isolated client.

  python scripts/compare_lab_runs.py          # one run per GPU at a time

Identical: runs made here can be compared directly with the lab's runs of the same seed. Otherwise the comparison
models have to run here too. Stops with an error if a run fails or ends more than 5 points of accuracy away, which
no change of device has done (largest seen: 2.75), so something is wrong with the setup. Writes
outputs_env/lab_match.json."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading

import gpu_sweep

ROOT = gpu_sweep.ROOT
FIELDS = ("pooled_acc", "mean_client_acc", "bottom10", "asr")


def compare(lab: dict, here: dict) -> dict:
    gap = [abs(a[k] - b[k]) for a, b in zip(lab["history"], here["history"], strict=True)
           for k in FIELDS if a.get(k) is not None]
    isolated = [d.get("isolated") for d in lab.get("detection") or []] == [
        d.get("isolated") for d in here.get("detection") or []]      # rules without isolation record none
    a, b = lab["history"][-1], here["history"][-1]
    return {"identical": max(gap) == 0 and isolated, "largest_gap": max(gap), "same_isolations": isolated,
            "accuracy_gap": abs(a["pooled_acc"] - b["pooled_acc"]),
            "asr_lab": a.get("asr"), "asr_here": b.get("asr"),
            "minutes_lab": a["elapsed_s"] / 60, "minutes_here": b["elapsed_s"] / 60}


def main() -> None:
    names: queue.Queue = queue.Queue()
    runs = sorted(p.name for p in (ROOT / "outputs_lab").iterdir())
    for n in runs:
        names.put(n)

    def work(gpu: str) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "4",
               "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        while True:
            try:
                name = names.get_nowait()
            except queue.Empty:
                return
            with open(ROOT / "logs" / f"lab_match_{name}.log", "w") as log:
                subprocess.run([sys.executable, str(ROOT / "scripts/run.py"), f"outputs_lab/{name}/config.yaml",
                                "--seeds", name.rsplit("_s", 1)[1], "--set", "data.root=data",
                                "run.output_dir=outputs_match"], cwd=ROOT, env=env, stdout=log, stderr=log)

    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "outputs_env").mkdir(exist_ok=True)
    threads = [threading.Thread(target=work, args=(g,)) for g in gpu_sweep.gpus()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    res = {}
    for n in runs:
        here = ROOT / "outputs_match" / n / "metrics.json"
        if not here.exists():
            sys.exit(f"{n} failed: see logs/lab_match_{n}.log")
        r = res[n] = compare(json.loads((ROOT / "outputs_lab" / n / "metrics.json").read_text()),
                             json.loads(here.read_text()))
        print(f"{n}: {'identical' if r['identical'] else 'differs'}, largest gap {r['largest_gap']:.3f}, final "
              f"accuracy gap {r['accuracy_gap']:.3f}, {r['minutes_here']:.1f} min (lab {r['minutes_lab']:.1f})",
              flush=True)
    if max(r["accuracy_gap"] for r in res.values()) > 5:
        sys.exit("accuracy is more than 5 points away from the lab's: the setup is wrong, no sweep was started")
    (ROOT / "outputs_env" / "lab_match.json").write_text(json.dumps(res, indent=1))
    same = sum(r["identical"] for r in res.values())
    print(f"{same} of {len(res)} lab runs reproduced exactly", flush=True)


if __name__ == "__main__":
    main()
