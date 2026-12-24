"""Pilot of the shared-target test (2026-12-24, docs/EXPERIMENT_LOG.md of that date): record what clients
change in the root head, score every rule on the same uploads, and draw the result. CPU only.

  python scripts/shared_target_pilot.py record NAME ROUNDS src=CONFIG.yaml key=value ...   # writes HEADS/NAME/rNN.pt
  python scripts/shared_target_pilot.py score        # reads HEADS, writes docs/results/shared_target_pilot.json
  python scripts/shared_target_pilot.py plot         # reads the json, writes docs/figures/shared_target_pilot.png

`record` trains with bfloat16 autocast, about 2.5 times faster than float32 on an AVX512-BF16 core. cache_enabled
must stay False: the autocast weight cache is only cleared when the block ends, so one block around a round of
local training would compute every gradient at the round's starting weights. (An earlier version of this pilot did
that; its results were discarded.) Checked against float32 on three clients: update cosine 0.984 to 0.997, norms
within 1%."""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HEADS = ROOT / "outputs_heads"
RESULT = ROOT / "docs" / "results" / "shared_target_pilot.json"

from rfl.defense.shared_target import class_excess, energy_shares, excess_rows  # noqa: E402

# (label, folder, rounds used, "calibration" or "held out", attackers present). Backdoor or stealth backdoor, 50% of
# the attackers' images relabelled unless stated; 20% attackers.
SETS = [("15 clients, α 0.5, seed 7", "stealth_s7", range(1, 8), "calibration", True),
        ("15 clients, α 0.5, seed 42", "stealth_s42", range(1, 5), "calibration", True),
        ("20 clients, α 0.2", "bd20", range(1, 4), "calibration", True),
        ("30 clients, α 0.1", "bd30a01", range(1, 4), "calibration", True),
        ("50 clients, α 0.1", "bd50", range(1, 4), "calibration", True),
        ("15 clients, α 0.05", "bd15a005", range(1, 4), "calibration", True),
        ("sleeper from round 10", "sleeper_s7", range(10, 12), "calibration", True),
        ("no attack, rounds 1-30", "clean_s7", range(1, 31), "calibration", False),
        ("15 clients, α 0.5, seeds 123, 1-5", "v15_05_s*", range(1, 3), "held out", True),
        ("50 clients, α 0.1, seed 42", "v50_01_s42", range(1, 3), "held out", True),
        ("15 clients, α 0.05, seeds 42, 123", "v15_005_s*", range(1, 3), "held out", True),
        ("20% relabelled", "w_p20", range(1, 4), "weak attack", True),
        ("10% relabelled", "w_p10", range(1, 4), "weak attack", True)]


# ------------------------------------------------------------------------------------------------- recording

def record(name: str, rounds: int, src: str, over: dict) -> None:
    from rfl.client.fedhep import FedHEPTrainer
    from rfl.experiment.config import load_config
    from rfl.experiment.runner import run_experiment
    from rfl.models.resnet9 import MultiHeadResNet9
    from rfl.server.fedhep_server import FedHEPServer
    torch.set_num_threads(1)
    train, init, train_all = FedHEPTrainer.train, MultiHeadResNet9.__init__, FedHEPServer._train_all

    def fast_init(self, *a, **k):
        init(self, *a, **k)
        for head in (self.fc2_root, self.fc2_parent, self.fc2_local):
            head.register_forward_hook(lambda m, i, o: o.float())   # losses in float32

    def fast_train(self, model, *a, **k):
        model.to(memory_format=torch.channels_last)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            return train(self, model, *a, **k)

    class Done(Exception):
        pass

    def recording(self, start, round_idx):
        if round_idx > rounds:
            raise Done
        up, parent = train_all(self, start, round_idx)
        at, sizes = 0, {}
        for key, v in self.template.items():
            sizes[key], at = at, at + v.numel()
        first = sizes["fc2_root.weight"]
        last = sizes["fc2_root.bias"] + self.template["fc2_root.bias"].numel()
        (HEADS / name).mkdir(parents=True, exist_ok=True)
        torch.save({"d_head": {c: (v[first:last] - start[first:last]).half() for c, v in up.items()},
                    "attackers": sorted(self.attackers)}, HEADS / name / f"r{round_idx:02d}.pt")
        return up, parent

    MultiHeadResNet9.__init__, FedHEPTrainer.train, FedHEPServer._train_all = fast_init, fast_train, recording
    try:
        run_experiment(load_config(src, {"run.device": "cpu", "run.output_dir": str(HEADS / "runs"), "name": name,
                                         **over}))
    except Done:
        pass


# ----------------------------------------------------------- rules, each on one round's (clients, classes, features)

def shared_target(w, b):
    return excess_rows(energy_shares(w), 4.0, (len(b) - 1) // 2)[0]


def one_client(w, b):
    """The same share, one client at a time: its largest share more than 3.5 robust deviations above the median."""
    s = energy_shares(w).max(1).values
    return set(torch.where((s - s.median()) / (1.4826 * (s - s.median()).abs().median()) > 3.5)[0].tolist())


def lfighter(w, b):
    """Jebreel et al. 2023, branch for iid and mildly non-iid data: 2-means on the output-layer gradients of the two
    classes with the largest magnitude summed over clients; the cluster with the lower size x inverse density."""
    g = torch.cat([w, b[:, :, None]], 2)
    x = g[:, g.norm(dim=2).sum(0).topk(2).indices].flatten(1).double()
    best = None
    for seed in range(5):
        c = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:2]]
        for _ in range(50):
            label = torch.cdist(x, c).argmin(1)
            if int(label.sum()) in (0, len(x)):
                break
            c = torch.stack([x[label == k].mean(0) for k in (0, 1)])
        inertia = float((torch.cdist(x, c).min(1).values ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, label)
    unit, score = x / x.norm(dim=1, keepdim=True), []
    for k in (0, 1):
        m = best[1] == k
        angle = torch.acos((unit[m] @ unit[m].T).clamp(-1, 1))
        score.append(float(m.double().mean() * angle.max(1).values.mean()) if m.any() else float("inf"))
    return set(torch.where(best[1] == (0 if score[0] < score[1] else 1))[0].tolist())


def deepsight_label(w, b):
    """Rieger et al. 2022, first step only: normalized update energies, threshold exceedings below half the median."""
    e = (b.abs() + w.abs().sum(2)) ** 2
    e = e / e.sum(1, keepdim=True)
    te = (e > max(0.01, 1 / e.shape[1]) * e.max(1, keepdim=True).values).sum(1).float()
    return set(torch.where(te < te.median() / 2)[0].tolist())


def flab(w, b):
    """Wang et al. 2025: 2-means on how far each client's top bias stands out, then a vote for one class; every
    client that names it is removed."""
    top, named = b.max(1)
    degree = (top - b.scatter(1, named[:, None], float("nan")).nanmedian(dim=1).values).abs()
    low, high = degree.min(), degree.max()
    upper = degree >= high
    for _ in range(100):
        upper = (degree - high).abs() < (degree - low).abs()
        if bool(upper.all()) or not bool(upper.any()) or (degree[~upper].mean(), degree[upper].mean()) == (low, high):
            break
        low, high = degree[~upper].mean(), degree[upper].mean()
    voters = sorted(torch.where(upper)[0].tolist(), key=lambda i: -float(degree[i]))
    while voters:
        votes = torch.bincount(named[voters], minlength=b.shape[1])
        if int((votes == votes.max()).sum()) == 1:
            return set(torch.where(named == votes.argmax())[0].tolist())
        voters.pop()
    return set()


def bias_outliers(w, b):
    """Wilkerson et al. 2025, Algorithm 1 with the text's percentiles (75th for the minimum, 50th for the rest)."""
    std = b.std(1, correction=0)
    stats = {"min": b.min(1).values, "max": b.max(1).values, "std": std,
             "skew": ((b - b.mean(1, keepdim=True)) ** 3).mean(1) / std ** 3}
    q = {k: torch.quantile(v, 0.75 if k == "min" else 0.5) for k, v in stats.items()}
    ok = (stats["min"] > q["min"]) & (stats["max"] < q["max"]) & ((stats["std"] < q["std"])
                                                                  | (stats["skew"] < q["skew"]))
    return set(torch.where(~ok)[0].tolist())


RULES = {"Shared-target test": shared_target, "Same share, one client at a time": one_client,
         "LFighter (2023)": lfighter, "DeepSight's label step (2022)": deepsight_label, "FLAB (2025)": flab,
         "Bias outliers (2025)": bias_outliers}


def score() -> None:
    res = {"sets": {}, "rounds": []}
    for label, pattern, rounds, phase, attacked in SETS:
        counts = {r: [0, 0, 0, 0] for r in RULES}         # attackers flagged, attackers, honest flagged, honest
        for path in sorted(glob.glob(str(HEADS / pattern / "r*.pt"))):
            r = int(Path(path).stem[1:])
            if r not in rounds:
                continue
            d = torch.load(path)
            ids = sorted(d["d_head"])
            bad = {i for i, c in enumerate(ids) if c in set(d["attackers"])} if attacked else set()
            h = torch.stack([d["d_head"][c].float() for c in ids])
            w, b = h[:, :25600].reshape(len(ids), 100, 256), h[:, 25600:]
            for name, rule in RULES.items():
                got = rule(w, b)
                for k, v in enumerate((len(got & bad), len(bad), len(got - bad), len(ids) - len(bad))):
                    counts[name][k] += v
            shares = energy_shares(w)
            honest = [i for i in range(len(ids)) if i not in bad]
            ratio = class_excess(shares)[1]
            ratio_h = class_excess(shares[honest])[1]
            top = shares.max(1).values
            res["rounds"].append({
                "set": label, "run": Path(path).parent.name, "round": r, "phase": phase,
                "target_ratio": float(ratio[0]) if attacked else None,
                "third_ratio": float(ratio.topk(3).values[-1]),
                "honest_ratio": float(ratio_h.max()), "honest_third": float(ratio_h.topk(3).values[-1]),
                "top_share_attackers": [round(float(top[i]), 3) for i in sorted(bad)],
                "top_share_honest": [round(float(top[i]), 3) for i in honest]})
        res["sets"][label] = {"phase": phase, "counts": counts}
        print(f"{label:36s} {phase:12s}", " | ".join(f"{n.split(' (')[0]} {c[0]}/{c[1]} {c[2]}/{c[3]}"
                                                     for n, c in counts.items()))
    for phase in ("calibration", "held out", "weak attack"):
        total = {n: [sum(s["counts"][n][k] for s in res["sets"].values() if s["phase"] == phase) for k in range(4)]
                 for n in RULES}
        res[phase] = total
        print(phase, total)
    RESULT.write_text(json.dumps(res, indent=1))


def main() -> None:
    if sys.argv[1] == "record":
        over = {k: yaml.safe_load(v) for k, v in (a.split("=", 1) for a in sys.argv[4:])}
        record(sys.argv[2], int(sys.argv[3]), over.pop("src"), over)
    elif sys.argv[1] == "score":
        score()
    else:
        from plot_shared_target import plot
        plot(json.loads(RESULT.read_text()))


if __name__ == "__main__":
    main()
