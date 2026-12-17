"""Capture controlled, real CIFAR-100 visualization rounds outside curated research history."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

VIZ = Path(__file__).resolve().parents[1]
LAB = VIZ.parent
OUT = VIZ / "frontend/research/captures"
OUT.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("methods", nargs="*")
parser.add_argument("--variants", nargs="*", help="named research variants (VARIANTS below) instead of methods")
parser.add_argument(
    "--attack",
    choices=["label_flip", "sign_flip", "gradient_ascent", "random_noise", "backdoor", "alie", "min_max", "clean"],
)
# Research-path variants, with the settings of the benchmark sweeps (configs/sweeps/bench_1_gg15_a05.yaml and
# gpu_c13b_schedules.yaml). Captured over 5 rounds with 9 clients (200 images each, 2 local epochs) and 2
# attackers, so that the screen's patience of 3 can act (isolation, rewind) inside the capture. With 50 images
# per client and one local step, honest updates are too noisy for any client to stand out.
SCREEN = {"plus.reference": "median", "plus.regroup": True, "plus.two_sided": True, "plus.isolation_patience": 3,
          "plus.exclusion_patience": 3, "plus.global_rule": "arc_nnm_tm", "plus.global_f": 2}
GUARD = {**SCREEN, "plus.gap_gate": 8, "plus.signal": "weights_critical", "plus.rewind": "trunk_root"}
VARIANTS = {
    "flame": ("fedhep_robust", "FLAME", {"robust.rule": "flame"}),
    "l0": ("fedhep_robust", "L0 (ARC, NNM, trimmed mean)", {"robust.rule": "arc_nnm_tm", "robust.assumed_attackers": 2}),
    "r2": ("fedhep_plus", "R2 (two-sided screen + L0)", SCREEN),
    "r3": ("fedhep_plus", "R3 (R2 + gap gate 8)", {**SCREEN, "plus.gap_gate": 8}),
    "r3wc": ("fedhep_plus", "Union screen (whole update + critical layers)", {**SCREEN, "plus.gap_gate": 8,
                                                                            "plus.signal": "weights_critical"}),
    "guard": ("fedhep_plus", "FedHEP-Guard", GUARD),
    "candidate": ("fedhep_plus", "Candidate guard_w5g6h20", {**GUARD, "plus.isolation_window": 5,
                                                             "plus.gap_gate": 6, "plus.high_gate": 20}),
}
args = parser.parse_args()
methods = args.methods or [
    "fedavg",
    "fedprox",
    "scaffold",
    "multikrum",
    "ditto",
    "fedrep",
    "fedhep",
    "fedhep_defended",
    "fedhep_plus",
    "fedhep_robust",
]
jobs = [(m, m, None, {}) for m in methods] if args.variants is None else [
    (VARIANTS[v][0], v, VARIANTS[v][1], VARIANTS[v][2]) for v in (args.variants or VARIANTS)]
for method, name, label, extra in jobs:
    variants = ["sign_flip", None] if method == "fedhep_plus" and not label else ["sign_flip"]
    if args.attack:
        variants = [None if args.attack == "clean" else args.attack]
    for attack in variants:
        capture_id = f"{name}-{attack or 'clean'}"
        destination = OUT / f"{capture_id}.json"
        folder = VIZ / "data/captures" / capture_id
        folder.mkdir(parents=True, exist_ok=True)
        request = {
            "method": method,
            "overrides": {
                "data.dataset": "cifar100",
                "data.train_subset": 300,
                "data.test_subset": 150,
                "data.num_clients": 6,
                "data.alpha": 0.5,
                "run.rounds": 1,
                "run.device": "cpu",
                "train.local_epochs": 1,
                "attack.kind": attack,
                "attack.count": 1 if attack else 0,
            },
        }
        if label:
            request["overrides"].update({"data.num_clients": 9, "data.train_subset": 1800, "train.local_epochs": 2,
                                         "train.batch_size": 100, "run.rounds": 5,
                                         "attack.count": 2 if attack else 0, **extra})
        (folder / "request.json").write_text(json.dumps(request))
        events = []
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "rfl_viz.worker", str(folder)],
            cwd=LAB,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, "PYTHONPATH": f"{VIZ / 'backend'}:{LAB / 'src'}"},
        )
        for line in process.stdout:
            if line.startswith("@rfl "):
                events.append({"timestamp": time.time(), **json.loads(line[5:])})
            else:
                events.append({"type": "log", "timestamp": time.time(), "text": line.rstrip()})
        if process.wait():
            raise RuntimeError(f"{capture_id} failed. {events[-3:]}")
        events.append({"type": "worker_stopped", "status": "completed", "timestamp": time.time()})
        capture = {
            "id": capture_id,
            "config": request,
            "events": events,
            "result": json.loads((folder / "result.json").read_text()),
            "purpose": "visualization",
            **({"label": label} if label else {}),
        }
        destination.write_text(json.dumps(capture, separators=(",", ":")))
        print(f"Captured {capture_id}: {len(events)} events", flush=True)
