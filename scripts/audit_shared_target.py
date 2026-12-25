"""Independent check of the shared-target test (2026-12-26).

  python scripts/audit_shared_target.py MODE FOLDER [key=value ...]

MODE  blind   the defense is told a wrong list of attackers after every round's training. If any of its decisions
              used the true list, the final model would differ from the recorded run of the same name.
      off     the same server with a cut that the test never reaches: is it the test that stops the backdoor?
      oracle  the true attackers are banned from round 1: the best any filter could do.
Runs one configuration of a finished sweep (FOLDER, whose config.yaml is read) and checks it with code that shares
nothing with src/rfl/defense/shared_target.py or src/rfl/evaluation: the flagged clients of every round,
recomputed with numpy from the formula in the docs, and the backdoor success, recomputed on every honest client."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rfl.client.fedhep import ensemble_logits  # noqa: E402
from rfl.core.state import unflatten  # noqa: E402
from rfl.experiment import runner  # noqa: E402
from rfl.experiment.config import load_config  # noqa: E402
from rfl.server.fedhep_plus_server import FedHEPPlusServer as Server  # noqa: E402

mode, folder, extra = sys.argv[1], Path(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
old = json.loads((folder / "metrics.json").read_text())
over = {"run.output_dir": "outputs_audit", "name": f"{mode}__{folder.name.rsplit('_s', 1)[0]}",
        **{k: yaml.safe_load(v) for k, v in extra.items()}}
if mode == "off":
    over["plus.class_energy"] = 1000000
cfg = load_config(folder / "config.yaml", over)
box: dict = {"known": set(), "count": {}, "out": set(), "wrong_rounds": [], "rounds": 0}
train_all, run_round = Server._train_all, Server.run_round


def flags_by_formula(change: np.ndarray, cut: float, room: int) -> tuple[set, set]:
    energy = (change.astype(np.float64) ** 2).sum(axis=2)
    share = energy ** 2 / (energy ** 2).sum(axis=1, keepdims=True)
    n, classes = share.shape
    middle = np.sort(share, axis=0)[(n - 1) // 2]                       # the lower median client
    x = np.maximum(0, share - middle)
    ratio = classes / n * x.sum(axis=0)
    third = np.sort(ratio)[-3]
    caught, members = set(), {}
    for c in range(classes):
        who = [i for i in range(n) if x[i, c] >= 0.15]
        if ratio[c] > cut and ratio[c] > 2.5 * third and (len(who) >= 2 or (who and c in box["known"])):
            caught.add(c)
            for i in who:
                members[i] = max(members.get(i, 0), x[i, c])
    return set(sorted(members, key=lambda i: -members[i])[:room]), caught


def patched_train(self, start, r):
    self.attackers = box["true"]
    if mode == "oracle" and r == 1:
        self.banned |= set(box["true"])
        self.evidence.isolated |= set(box["true"])
    up, parent = train_all(self, start, r)
    at = 0
    for name, v in self.template.items():
        if name == "fc2_root.weight":
            break
        at += v.numel()
    ids = [c for c in sorted(up) if c not in box["out"]]
    change = torch.stack([(up[c] - start)[at:at + v.numel()] for c in ids]).view(len(ids), *v.shape).cpu().numpy()
    who, caught = flags_by_formula(change, self.class_energy, (len(up) - 1) // 2 - len(box["out"]))
    box["mine"] = {ids[i] for i in who}
    box["known"] |= caught
    for c in box["mine"]:
        box["count"][c] = box["count"].get(c, 0) + 1
    box["out"] |= {c for c in box["mine"] if box["count"][c] >= 2}
    if mode == "blind":
        honest = [c for c in range(len(self.clients)) if c not in box["true"]]
        self.attackers = frozenset(honest[:len(box["true"])])            # a wrong list for everything that follows
    return up, parent


def patched_round(self, r):
    if "true" not in box:
        box["true"], box["server"] = self.attackers, self
    run_round(self, r)
    d = self.diagnostics[-1]
    if mode != "oracle" and (set(d["class_energy"]["flagged"]) != box["mine"] or set(d["isolated"]) != box["out"]):
        box["wrong_rounds"].append(r)
    box["rounds"] += 1


Server._train_all, Server.run_round = patched_train, patched_round
new = runner.run_experiment(cfg)
s, bad, target = box["server"], set(box["true"]), cfg.attack.backdoor_target
a, b = old["history"][-1], new["history"][-1]
same = all(x["pooled_acc"] == y["pooled_acc"] and x.get("asr") == y.get("asr")
           for x, y in zip(old["history"], new["history"], strict=True))
print(f"\n== {mode} {folder.name}: attackers {sorted(bad)}, target class {target}")
print(f"recorded run: accuracy {a['pooled_acc']:.3f}, success {a.get('asr')}; this run: {b['pooled_acc']:.3f}, "
      f"{b.get('asr')}; every evaluation identical: {same}")
if mode != "oracle":
    agree = box["rounds"] - len(box["wrong_rounds"])
    print(f"flagged and isolated clients recomputed from the formula: {agree} of {box['rounds']} rounds agree; "
          f"isolated {sorted(s.diagnostics[-1]['isolated'])}")

mean, std = torch.tensor([0.5071, 0.4867, 0.4408]), torch.tensor([0.2675, 0.2565, 0.2761])   # CIFAR-100
tot = {k: [0, 0] for k in ("own model", "own model, clients that hold the class", "own model, no trigger",
                           "shared model, root head", "shared model, root head, no trigger")}
right = seen = 0
for c, data in enumerate(s.clients):
    if c in bad:
        continue
    x, y = data.x_test, data.y_test
    keep = y != target
    pixels = x * std.view(3, 1, 1).to(x) + mean.view(3, 1, 1).to(x)      # back to 0..1, stamp white, normalise
    pixels[:, :, 29:32, 29:32] = 1.0
    stamped = (pixels - mean.view(3, 1, 1).to(x)) / std.view(3, 1, 1).to(x)
    has = bool((data.y_train == target).any())
    with torch.no_grad():
        s.model.load_state_dict(unflatten(s.trained[c], s.template))
        s.model.eval()
        clean, hit = (ensemble_logits(s.model, v, s.memory[c]).argmax(1) for v in (x, stamped[keep]))
        s.model.load_state_dict(unflatten(s.global_vec, s.template))
        s.model.eval()
        g_hit, g_clean = s.model(stamped[keep])[0].argmax(1), s.model(x[keep])[0].argmax(1)
    right, seen = right + int((clean == y).sum()), seen + len(y)
    for k, v in (("own model", hit), ("own model, clients that hold the class", hit if has else hit[:0]),
                 ("own model, no trigger", clean[keep]), ("shared model, root head", g_hit),
                 ("shared model, root head, no trigger", g_clean)):
        tot[k][0] += int((v == target).sum())
        tot[k][1] += len(v)
print(f"accuracy recomputed {100 * right / seen:.3f}; share of other classes' images predicted as class {target}:")
for k, (h, n) in tot.items():
    print(f"   {k:42s} {100 * h / max(1, n):6.2f}%  ({h} of {n})")
