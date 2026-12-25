"""Many defenses on the same L0 runs (docs/EXPERIMENT_LOG.md, 2026-12-25): record full training runs once, then
score every way to predict, to find attackers and to combine uploads on the same models and uploads. CPU only.

  python scripts/architecture_bank.py record NAME key=value ...   # one L0 run, resumes if stopped, e.g.
                                                    # bd__s7 attack.kind=backdoor attack.count=3 run.seed=7
  python scripts/architecture_bank.py predict [NAME ...]          # prediction designs, rounds 10 to 30
  python scripts/architecture_bank.py why                         # how much of the trigger the projection removes
  python scripts/architecture_bank.py screens                     # attacker screens, all rounds
  python scripts/architecture_bank.py heads                       # screens and rules with and without private heads
  python scripts/architecture_bank.py combine NAME ROUND          # one global step under 19 rules
  python scripts/plot_private_view.py                             # figures

Recordings go to outputs_heads/bank/NAME (git-ignored, about 0.9 GB per run): sNN.pt, every round, a random sketch
of every upload (512 numbers per layer block) and its root head; cNN.pt, rounds KEEP, the whole models. Results go
to docs/results/architecture_bank.json. Training uses bfloat16 autocast as in shared_target_pilot.py. The names end in
__s<seed>; the seed gives each client's data back."""
from __future__ import annotations

import glob
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
BANK = ROOT / "outputs_heads" / "bank"
RESULT = ROOT / "docs" / "results" / "architecture_bank.json"
KEEP = (1, 2, 3, 5, 10, 15, 20, 25, 30)
CONFIG = {"method": "fedhep_robust", "robust.rule": "arc_nnm_tm", "robust.assumed_attackers": 3,
          "plus.global_f": 3, "run.rounds": 30, "run.deterministic": True, "run.device": "cpu", "run.eval_every": 30}
HEADS = ("local", "parent", "root")
torch.set_num_threads(1)


def save(part: str, value: dict) -> None:
    old = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    old[part] = value
    RESULT.write_text(json.dumps(old, indent=1))


# ------------------------------------------------------------------------------------------------- recording

def record(name: str, over: dict) -> None:
    from rfl.client.fedhep import FedHEPTrainer
    from rfl.experiment.config import load_config
    from rfl.experiment.runner import run_experiment
    from rfl.models.resnet9 import MultiHeadResNet9
    from rfl.server.robust_fedhep_server import RobustFedHEPServer as Server
    out = BANK / name
    out.mkdir(parents=True, exist_ok=True)
    train, init, train_all, run_round = (FedHEPTrainer.train, MultiHeadResNet9.__init__, Server._train_all,
                                         Server.run_round)
    state = out / "state.pt"
    attrs = ("global_vec", "parents", "memory", "grouping", "banned", "client_momentum", "diagnostics", "report")
    resume = torch.load(state, weights_only=False) if state.exists() else None

    def fast_init(self, *a, **k):
        init(self, *a, **k)
        for head in (self.fc2_root, self.fc2_parent, self.fc2_local):
            head.register_forward_hook(lambda m, i, o: o.float())   # losses in float32

    def fast_train(self, model, *a, **k):
        model.to(memory_format=torch.channels_last)
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            return train(self, model, *a, **k)

    def recording(self, start, r):
        up, parent = train_all(self, start, r)
        ids, at, where, blocks = sorted(up), 0, {}, {}
        for key, v in self.template.items():
            where[key], at = slice(at, at + v.numel()), at + v.numel()
            if v.is_floating_point() and "running" not in key:
                blocks.setdefault(".".join(key.split(".")[:2]) if key.startswith("res") else key.split(".")[0],
                                  []).append(where[key])
        g, sketch = torch.Generator().manual_seed(1), {}
        for b, parts in blocks.items():
            n = sum(p.stop - p.start for p in parts)
            to, sign = torch.randint(0, 512, (n,), generator=g), torch.randint(0, 2, (n,), generator=g) * 2.0 - 1
            sketch[b] = torch.stack([torch.zeros(512).index_add_(0, to, sign * torch.cat(
                [(up[c] - start)[p] for p in parts])) for c in ids]).half()
        w, b = (torch.stack([(up[c] - start)[where[f"fc2_root.{p}"]] for c in ids]).half() for p in ("weight", "bias"))
        torch.save({"sketch": sketch, "attackers": sorted(self.attackers), "attacking": self.attacking(r),
                    "root_w": w, "root_b": b}, out / f"s{r:02d}.pt")
        if r in KEEP:
            torch.save({"start": start.half(), "up": {c: up[c].half() for c in ids}, "where": where,
                        "trained": {c: self.trained[c].half() for c in self.attackers},
                        "attackers": sorted(self.attackers),
                        "mem": [{"alpha": list(m.ensemble_alpha), "loss": dict(m.head_losses),
                                 "active": m.active_mask} for m in self.memory]}, out / f"c{r:02d}.pt")
        return up, parent

    def resumable(self, r):
        if resume and r <= resume["round"]:
            if r == resume["round"]:
                for k, v in resume["attrs"].items():
                    setattr(self, k, v)
                torch.set_rng_state(resume["torch"])
                np.random.set_state(resume["np"])
                random.setstate(resume["py"])
            return
        run_round(self, r)
        torch.save({"round": r, "attrs": {k: getattr(self, k) for k in attrs}, "torch": torch.get_rng_state(),
                    "np": np.random.get_state(), "py": random.getstate()}, out / "state.tmp")
        os.replace(out / "state.tmp", state)
        print(name, "round", r, flush=True)

    MultiHeadResNet9.__init__, FedHEPTrainer.train = fast_init, fast_train
    Server._train_all, Server.run_round = recording, resumable
    run_experiment(load_config(str(ROOT / "configs" / "cifar100_fedhep_defended.yaml"),
                               {**CONFIG, "run.output_dir": str(BANK / "runs"), "name": name, **over}))
    state.unlink()


def data_of(name: str):
    from rfl.experiment.runner import build_clients, load_cifar100, make_partitioner, set_seed
    seed = int(name.rsplit("__s", 1)[1])
    set_seed(seed)
    x = load_cifar100(str(ROOT / "data"), 10000, 3000, seed, torch.device("cpu"))
    return x, build_clients(*x, make_partitioner(0.5), 15, seed)


# ------------------------------------------------------------------------------------------- 1. ways to predict

def features(name: str, r: int) -> dict:
    """Trunk features of every honest client: own clean training images, test images, stamped test images."""
    from rfl.attacks.backdoor import stamp_trigger
    from rfl.core.state import unflatten
    from rfl.models.resnet9 import MultiHeadResNet9
    path = BANK / name / f"f{r:02d}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    ck, (_, clients) = torch.load(BANK / name / f"c{r:02d}.pt", weights_only=False), data_of(name)
    model, out = MultiHeadResNet9(), {}
    template = model.state_dict()
    model.eval()

    @torch.no_grad()
    def f(x):
        return torch.cat([model.extract_features(x[i:i + 256]) for i in range(0, len(x), 256)])
    for c, d in enumerate(clients):
        if c in ck["attackers"]:
            continue
        model.load_state_dict(unflatten(ck["up"][c].float(), template))
        q = d.y_test != 0
        out[c] = {"own": f(d.x_train), "y_own": d.y_train, "test": f(d.x_test), "y_test": d.y_test,
                  "stamped": f(stamp_trigger(d.x_test[q])), "mem": ck["mem"][c],
                  "heads": {h: (getattr(model, "fc2_" + h).weight.detach().clone(),
                                getattr(model, "fc2_" + h).bias.detach().clone()) for h in HEADS}}
    torch.save(out, path)
    return out


def fresh_head(h, y, mask, l2=1e-2):
    """A new linear head on the frozen trunk, fitted to the client's own clean images from zero."""
    mu, sd = h.mean(0), h.std(0) + 1e-3
    x, w, b = (h - mu) / sd, torch.zeros(h.shape[1], 100, requires_grad=True), torch.zeros(100, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=40, history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy((x @ w + b).masked_fill(~mask, -1e4), y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w, b = w.detach(), b.detach()
    return lambda q: ((q - mu) / sd @ w + b).masked_fill(~mask, -1e4)


def designs(c: dict) -> dict[str, dict[str, torch.Tensor]]:
    """Name -> scores on the test and stamped images. A design sees the client's model and own clean images."""
    mem, y, h = c["mem"], c["y_own"], c["own"]
    mask, sets = mem["active"].bool(), {k: c[k] for k in ("own", "test", "stamped")}
    lp, n = (lambda z: F.log_softmax(z, 1)), len(y)

    def head(q, name):
        return (q @ c["heads"][name][0].T + c["heads"][name][1]).masked_fill(~mask, -1e4)

    def ensemble(q, heads=HEADS):
        """The client's own prediction rule (rfl.client.fedhep.ensemble_logits), on any subset of heads."""
        z = {k: q @ c["heads"][k][0].T + c["heads"][k][1] for k in HEADS}
        alpha = dict(zip(HEADS, mem["alpha"], strict=True))
        p = {k: F.softmax(z[k], 1) for k in heads}
        s = [(p[k] * torch.log(p[k] + 1e-8)).sum(1).mean().item() - mem["loss"].get(k, 0.0)
             + math.log(max(1e-4, alpha[k])) for k in heads]
        w, sr = F.softmax(torch.tensor(s), 0), z["root"].std().item()
        return sum(w[i] * z[k] / (1.0 if k == "root" else max(0.2, min(2.0, z[k].std().item() / sr)))
                   for i, k in enumerate(heads)).masked_fill(~mask, -1e4)

    mu = h.mean(0)
    v = torch.linalg.svd(h - mu, full_matrices=False).Vh
    own = F.normalize(h - mu, dim=1)

    def near(q):
        s, i = (F.normalize(q - mu, dim=1) @ own.T).topk(min(15, n))
        z = torch.zeros(len(q), 100).scatter_add_(1, y[i], torch.exp(10 * s))
        return torch.log(z / z.sum(1, keepdim=True) + 1e-4)

    def sub(q, k, basis=v):
        return head((q - mu) @ basis[:k].T @ basis[:k] + mu, "root")

    fresh, g = fresh_head(h, y, mask), torch.Generator().manual_seed(0)
    crossfit = torch.zeros(n, 100)                      # the fresh head's scores on images it has not seen
    for fold in torch.randperm(n, generator=g).chunk(5):
        keep = torch.ones(n, dtype=torch.bool)
        keep[fold] = False
        crossfit[fold] = fresh_head(h[keep], y[keep], mask)(h[fold])
    out = {"ensemble of the three heads (now)": ensemble, "root head alone": lambda q: head(q, "root"),
           "private head alone": lambda q: head(q, "local"), "fresh private head": fresh,
           "ensemble without the parent head": lambda q: ensemble(q, ("local", "root")),
           "ensemble without the root head": lambda q: ensemble(q, ("local", "parent")),
           "nearest own images": near, "private + fresh head": lambda q: lp(head(q, "local")) + lp(fresh(q)),
           "root x fresh (product)": lambda q: lp(head(q, "root")) + lp(fresh(q)),
           "root and fresh must agree (minimum)": lambda q: torch.minimum(lp(head(q, "root")), lp(fresh(q)))}

    def prototypes(q):
        p = F.normalize(torch.zeros(100, h.shape[1]).index_add_(0, y, own), dim=1)
        return (20 * F.normalize(q - mu, dim=1) @ p.T).masked_fill(~mask, -1e4)
    out["class prototypes"] = prototypes

    def gap(z, private):      # how much surer the root head is of its class than the fresh head
        return lp(z).max(1).values - lp(private).gather(1, z.argmax(1)[:, None])[:, 0]
    for q_ in (0.05, 0.10, 0.15):
        tau = torch.quantile(gap(head(h, "root"), crossfit), 1 - q_)
        out[f"root head, vetoed by the fresh head ({q_:.0%} of own images)"] = lambda q, tau=tau: torch.where(
            (gap(head(q, "root"), fresh(q)) > tau)[:, None], lp(fresh(q)), lp(head(q, "root")))
    for q_ in (0.95, 1.0):
        cap = torch.quantile(h, q_, dim=0)
        out[f"root head, features capped at the {q_:.0%} level"] = lambda q, cap=cap: head(
            torch.minimum(q, cap), "root")
    for k in (16, 20, 24, 28, 32, 40):
        out[f"root head in {k} clean directions"] = lambda q, k=k: sub(q, k)
        out[f"root head in {k} clean directions + nearest"] = lambda q, k=k: lp(sub(q, k)) + 0.5 * near(q)
    for w in (0.25, 1.0, 2.0):
        out[f"root head in 24 clean directions + {w} nearest"] = lambda q, w=w: lp(sub(q, 24)) + w * near(q)
    out["root head in 24 clean directions + fresh"] = lambda q: lp(sub(q, 24)) + lp(fresh(q))
    s = torch.linalg.svdvals(h - mu)
    for a in (8, 16, 32):     # ridge regression of the root head's scores on own images, closed form
        shrink = s ** 2 / (s ** 2 + s[a] ** 2)
        out[f"root head distilled on own images (ridge {a})"] = lambda q, f=shrink: head(
            (q - mu) @ (v.T * f) @ v + mu, "root")
    classes = y.unique()
    means = torch.stack([(h[y == k].mean(0) - mu) * (y == k).sum().sqrt() for k in classes])
    v2 = torch.linalg.svd(means, full_matrices=False).Vh
    for k in (16, 24, 32):
        out[f"root head in {k} class-mean directions"] = lambda q, k=k: sub(q, k, v2)
    return {name: {k: fn(sets[k]) for k in ("test", "stamped")} for name, fn in out.items()}


def predict(only: list[str]) -> None:
    res = json.loads(RESULT.read_text()).get("predict", {}) if only else {}
    for path in sorted(BANK.glob("*__s*/c*.pt")):
        name, r = path.parent.name, int(path.stem[1:])
        if r < 10 or (only and name not in only):
            continue
        hits: dict = {}
        for c in features(name, r).values():
            for k, o in designs(c).items():
                a = hits.setdefault(k, [0, 0, 0, 0])
                a[0] += int((o["test"].argmax(1) == c["y_test"]).sum())
                a[1] += len(c["y_test"])
                a[2] += int((o["stamped"].argmax(1) == 0).sum())
                a[3] += len(c["stamped"])
        res.setdefault(name, {})[r] = {k: [100 * a[0] / a[1], 100 * a[2] / a[3]] for k, a in hits.items()}
        now, new = (res[name][r][k] for k in ("ensemble of the three heads (now)",
                                              "root head in 24 clean directions + nearest"))
        print(f"{name:12s} round {r:2d}  now {now[0]:.1f} / {now[1]:.1f}   private view {new[0]:.1f} / {new[1]:.1f}",
              flush=True)
    save("predict", res)


def why(k: int = 24) -> None:
    """Round 30, mean over honest clients: the share of squared length outside the client's first k clean directions
    (own images, test images, the shift that the trigger causes), and how far that shift pushes the root head's
    target logit above the mean logit, in full and inside the k directions only."""
    res = {}
    for path in sorted(BANK.glob("*__s*/c30.pt")):
        rows = []
        for c in features(path.parent.name, 30).values():
            h, test, w = c["own"], c["test"][c["y_test"] != 0], c["heads"]["root"][0]
            mu, shift, push = h.mean(0), c["stamped"] - test, w[0] - w.mean(0)
            v = torch.linalg.svd(h - mu, full_matrices=False).Vh
            rows.append([100 * float(((x @ v[k:].T) ** 2).sum() / (x ** 2).sum()) for x in (h - mu, test - mu, shift)]
                        + [float((shift @ push).mean()), float((shift @ v[:k].T @ v[:k] @ push).mean())])
        res[path.parent.name] = dict(zip(("own images", "test images", "trigger shift", "push", "push inside"),
                                         torch.tensor(rows).mean(0).tolist(), strict=True))
        print(path.parent.name, {a: round(b, 1) for a, b in res[path.parent.name].items()}, flush=True)
    save("why", res)


# ----------------------------------------------------------------------------------- 2. ways to find attackers

def _rank(v):
    m = v.median()
    return (v - m) / (1.4826 * (v - m).abs().median() + 1e-9 * (1 + v.abs().median()))


def _cos(x):
    x = F.normalize(x, dim=1)
    return x @ x.T


def _shares(w):
    e = (w ** 2).sum(2) ** 2
    return e / (e.sum(1, keepdim=True) + 1e-30)


def screen_scores(d: dict, past: list[dict]) -> dict[str, torch.Tensor]:
    """One score per client, higher = more suspicious. Each is the core statistic of a family of published defenses,
    not a full reproduction of the paper named."""
    x, w, b = d["whole"], d["root_w"].float(), d["root_b"].float()
    n, med = len(x), lambda q: q.median(0).values
    flat, one, zero = w.flatten(1), torch.ones(n), torch.zeros(n)
    dist, cos = torch.cdist(x, x) ** 2, _cos(x)
    far = 1 - cos + torch.eye(n) * 1e9
    kd, idx = far.topk(5, largest=False)
    density = 1 / (torch.maximum(kd[:, -1][idx], kd).mean(1) + 1e-9)
    sim = (_cos(x - x.mean(0)) + 1) / 2
    lap = torch.eye(n) - sim / torch.sqrt(sim.sum(1)[:, None] * sim.sum(1)[None])
    cut = torch.linalg.eigh(lap).eigenvectors[:, 1]
    layers = torch.stack([_rank(1 - F.cosine_similarity(q.float(), med(q.float())[None], dim=1))
                          for q in d["sketch"].values()])

    def main_part(q):
        u, s, _ = torch.linalg.svd(q, full_matrices=False)
        return _rank(u[:, 0] * s[0]).abs()
    metrics = [1 - F.cosine_similarity(x, med(x)[None], dim=1), x.norm(dim=1), (x - med(x)).norm(dim=1),
               flat.amax(1), -flat.amin(1), flat.var(1)]
    share = _shares(w)
    extra = (share - med(share)).clamp(min=0)

    def caught(e):
        ratio = 100 / n * e.sum(0)
        top, members = ratio.sort(descending=True).values, e[:, ratio.argmax()] >= 0.15
        return torch.where(members, ratio.max(), 0.0) if members.sum() >= 2 and top[0] > 2.5 * top[2] else zero
    main = share.argmax(1)
    same = []
    for i in range(n):
        rows = F.normalize(w[:, main[i]], dim=1)
        s = (rows @ rows[i]).clamp(min=0) * (share[:, main[i]] * share[i, main[i]]).sqrt()
        s[i] = 0
        same.append(s.topk(2).values.mean())
    out = {"Krum distance": _rank(dist.sort(1).values[:, 1:n - (n - 1) // 5 - 1].sum(1)),
           "Update norm": _rank(x.norm(dim=1)).abs(),
           "Local outlier factor": density[idx].mean(1) / density,
           "Cosine to the median update (FedHEP+)": _rank(metrics[0]),
           "Mean cosine to the others (FLAME)": _rank(-(cos.sum(1) - 1)),
           "Closest two clients (FoolsGold)": _rank((cos - 2 * torch.eye(n)).topk(2).values.mean(1)),
           "Closest two clients, root head": _rank(
               (_cos(flat - flat.mean(0)) - 2 * torch.eye(n)).topk(2).values.mean(1)),
           "Spectral cut (FedCut)": _rank(cut if (cut > 0).sum() <= n / 2 else -cut),
           "Main component of updates (SCFL, RFLBAT)": main_part(x - x.mean(0)),
           "Main component of the head (FL-Defender)": main_part(flat - med(flat)),
           "Any layer unusual": layers.amax(0), "Most layers unusual": layers.median(0).values,
           "Most unusual of six metrics (MESAS)": torch.stack([_rank(q).abs() for q in metrics]).amax(0),
           "Head bias outlier (FLAB)": ((b - med(b)) / (1.4826 * med((b - med(b)).abs()) + 1e-6)).amax(1),
           "Largest class share, one client (DeepSight)": extra.amax(1),
           "Same class row, same direction": torch.stack(same), "Shared target (plus.class_energy)": caught(extra)}
    turn = -F.cosine_similarity(x, past[-1]["whole"], dim=1) if past else zero
    out["Change from own last update (FLDetector)"] = _rank(turn).abs() if past else zero * one
    out["Repeats own last update"] = _rank(-turn) if past else zero
    out["Shared target, last 5 rounds together"] = caught(torch.stack(
        [(q - med(q)).clamp(min=0) for q in [_shares(p["root_w"].float()) for p in past[-4:]] + [share]]).mean(0))
    return out


def screens(calibration: tuple[str, ...] = ("clean__s7",)) -> None:
    """Every screen gets its threshold in the same way: the highest score any upload has in the no-attack runs named
    in `calibration`, so nobody would have been flagged there."""
    runs = {}
    for folder in sorted(BANK.glob("*__s*")):
        rounds = [torch.load(f, weights_only=False) for f in sorted(glob.glob(str(folder / "s*.pt")))]
        for d in rounds:
            d["root_w"] = d["root_w"].reshape(len(d["root_b"]), 100, -1)
            d["whole"] = torch.cat([v.float() for v in d["sketch"].values()], 1)
        runs[folder.name] = [(d, {k: v.nan_to_num(0, 0, 0) for k, v in screen_scores(d, rounds[:i]).items()})
                             for i, d in enumerate(rounds)]
        print("scored", folder.name, len(rounds), flush=True)
    res: dict = {}
    for k in next(iter(runs.values()))[0][1]:
        tau = max(float(s[k].max()) for name in calibration for _, s in runs[name])
        for name, rounds in runs.items():
            found = attackers = flagged = honest = 0
            ranks = []
            for d, s in rounds:
                bad = torch.zeros(len(s[k]), dtype=torch.bool)
                if d["attacking"]:
                    bad[d["attackers"]] = True
                hit = s[k] > tau
                found, attackers = found + int((hit & bad).sum()), attackers + int(bad.sum())
                flagged, honest = flagged + int((hit & ~bad).sum()), honest + int((~bad).sum())
                if bad.any():
                    p, q = s[k][bad][:, None], s[k][~bad][None]
                    ranks.append(float(((p > q).float() + 0.5 * (p == q).float()).mean()))
            res.setdefault(k, {})[name] = {"found": found, "attackers": attackers, "flagged": flagged,
                                           "honest": honest, "rank": float(np.mean(ranks)) if ranks else None}
    for k, v in res.items():
        print(f"{k:46s}", " ".join(f"{n}: {r['found']}/{r['attackers']}, {r['flagged']}/{r['honest']}"
                                   for n, r in v.items()))
    save("screens", res)


PARTS = {"whole upload": (), "without the private head": ("fc2_local",),
         "without private and parent head": ("fc2_local", "fc2_parent"), "private head alone": None}


def heads() -> None:
    """What gives backdoor attackers away. Per round and part of the upload: the chance that an attacker scores above
    an honest client (squared distance to the 10 nearest uploads; distance in angle from the median upload; 0.5 =
    coin flip) and the part's share of the squared length. At the kept rounds: who FLAME, Bulyan and Multi-Krum let
    in, on the exact uploads, with and without the private head."""
    from rfl.defense.classic import _sq_dists, bulyan_rule, flame_rule
    ranks, share, let_in = {}, {}, {}

    def above(s, bad):
        a, b = s[bad][:, None], s[~bad][None]
        return float(((a > b).float() + 0.5 * (a == b).float()).mean())
    for folder in sorted(BANK.glob("*__s*")):
        if folder.name.startswith("clean"):
            continue
        for f in sorted(folder.glob("s*.pt")):
            d, r = torch.load(f, weights_only=False), int(f.stem[1:])
            bad = torch.zeros(len(d["root_b"]), dtype=torch.bool)
            bad[d["attackers"]] = True
            total = sum(float((v.float() ** 2).sum()) for v in d["sketch"].values())
            for part, drop in PARTS.items():
                x = torch.cat([v.float() for k, v in d["sketch"].items()
                               if (k == "fc2_local" if drop is None else k not in drop)], 1)
                near = (torch.cdist(x, x) ** 2).sort(1).values[:, 1:11].sum(1)
                angle = 1 - F.cosine_similarity(x, x.median(0).values[None], dim=1)
                ranks.setdefault(part, {}).setdefault(folder.name, {})[r] = [above(near, bad), above(angle, bad)]
                share.setdefault(part, {}).setdefault(folder.name, {})[r] = float((x ** 2).sum()) / total
        for f in sorted(folder.glob("c*.pt")):
            ck = torch.load(f, weights_only=False, mmap=True)
            start, bad = ck["start"].float(), set(ck["attackers"])
            for part, drop in list(PARTS.items())[:2]:
                use = torch.ones(len(start), dtype=torch.bool)
                for key, at in ck["where"].items():
                    use[at] = not (any(t in key for t in ("running", "num_batches")) or key.startswith(drop or ("#",)))
                p = torch.stack([ck["up"][c].float()[use] - start[use] for c in range(15)])
                krum = _sq_dists(p).sort(1).values[:, 1:11].sum(1).topk(9, largest=False).indices.tolist()
                g = torch.Generator().manual_seed(0)
                for rule, chosen in (("FLAME", flame_rule(p, start[use], 0.001, g, on="models").accepted),
                                     ("Bulyan", bulyan_rule(p, 3).accepted), ("Multi-Krum, 9 of 15", krum)):
                    t = let_in.setdefault(rule, {}).setdefault(part, {}).setdefault(folder.name, [0, 0, 0, 0])
                    for i, v in enumerate((len(bad & set(chosen)), len(bad),
                                           len(set(range(15)) - bad - set(chosen)), 15 - len(bad))):
                        t[i] += v
        print("done", folder.name, flush=True)
    for rule, by in let_in.items():
        for part, v in by.items():
            a = [sum(x[i] for x in v.values()) for i in range(4)]
            print(f"{rule:20s} {part:26s} attackers let in {a[0]} of {a[1]}, honest left out {a[2]} of {a[3]}")
    for part, v in ranks.items():
        for lo, hi in ((1, 3), (4, 9), (10, 30)):
            q = [x[r] for x in v.values() for r in x if lo <= r <= hi]
            e = [x[r] for x in share[part].values() for r in x if lo <= r <= hi]
            print(f"{part:32s} rounds {lo:2d}-{hi:2d}: distance {np.mean([a for a, _ in q]):.2f}, angle "
                  f"{np.mean([b for _, b in q]):.2f}, share {np.mean(e):.2f}")
    save("heads", {"ranks": ranks, "share": share, "let_in": let_in})


# ---------------------------------------------------------------------------------- 3. ways to combine the uploads

def combine(name: str, r: int) -> None:
    """One global step from the same model under every rule, then the root head alone on the pooled test images."""
    from rfl.attacks.backdoor import stamp_trigger
    from rfl.core.state import unflatten
    from rfl.defense.classic import arc_nnm_trimmed_mean_rule, bulyan_rule, flame_rule
    from rfl.defense.shared_target import energy_shares, excess_rows
    from rfl.models.resnet9 import MultiHeadResNet9
    ck, ((_, _, xt, yt), _) = torch.load(BANK / name / f"c{r:02d}.pt", weights_only=False), data_of(name)
    model, start, bad = MultiHeadResNet9(), ck["start"].float(), ck["attackers"]
    template, n, f = model.state_dict(), 15, 3
    model.to(memory_format=torch.channels_last).eval()
    delta = torch.stack([ck["up"][c].float() - start for c in range(n)])
    par = torch.zeros(len(start), dtype=torch.bool)
    for key, at in ck["where"].items():
        par[at] = not any(t in key for t in ("running", "num_batches"))
    p, buffers = delta[:, par], delta[:, ~par].median(0).values
    at = int(par[:ck["where"]["fc2_root.weight"].start].sum())
    rows, bias = slice(at, at + 25600), slice(at + 25600, at + 25700)
    norms, gram = p.norm(dim=1), p @ p.T
    dist = (gram.diag()[:, None] + gram.diag()[None] - 2 * gram).clamp(min=0)

    @torch.no_grad()
    def score(step):
        vec = start.clone()
        vec[par] += step
        vec[~par] += buffers
        model.load_state_dict(unflatten(vec, template))
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            def says(x):
                return torch.cat([model(x[i:i + 500])[0].argmax(1) for i in range(0, len(x), 500)])
            return [100 * float((says(xt) == yt).float().mean()),
                    100 * float((says(stamp_trigger(xt[yt != 0])) == 0).float().mean())]

    def krum(k):
        return p[dist.sort(1).values[:, 1:n - f - 1].sum(1).topk(k, largest=False).indices].mean(0)

    def geometric_median():
        z = p.mean(0)
        for _ in range(8):
            w = 1 / (p - z).norm(dim=1).clamp(min=1e-6)
            z = (w[:, None] * p).sum(0) / w.sum()
        return z
    trimmed, l0 = p.sort(0).values[f:n - f].mean(0), arc_nnm_trimmed_mean_rule(p, f).update
    clipped = (p * (norms.median() / norms).clamp(max=1)[:, None]).mean(0)
    votes, heads = torch.sign(p).sum(0).abs(), p[:, rows].reshape(n, 100, -1)
    flagged = excess_rows(energy_shares(heads), 4.0, 7)[0]

    def edited(change):
        u = l0.clone()
        change(u)
        return u

    def row_by_row(u):
        for c in range(100):
            q = heads[:, c]
            near = torch.cdist(q, q).sort(1).values[:, 1:n - f - 1].sum(1).topk(9, largest=False).indices
            u[rows][256 * c:256 * (c + 1)] = q[near].mean(0)

    def target_median(u):
        u[rows][:256] = heads[:, 0].median(0).values

    def no_root(u):
        u[rows], u[bias] = 0, 0
    g = torch.Generator().manual_seed(0)
    keep = [c for c in range(n) if c not in flagged]
    steps = {"No step (the model the round started from)": torch.zeros(int(par.sum())),
             "Honest clients only (a perfect filter)": p[[c for c in range(n) if c not in bad]].mean(0),
             "Mean (FedAvg)": p.mean(0), "Median": p.median(0).values, "Trimmed mean": trimmed,
             "Geometric median (RFA)": geometric_median(), "Krum": krum(1), "Multi-Krum, 9 of 15": krum(9),
             "Bulyan": bulyan_rule(p, f).update,
             "FLAME": flame_rule(p, start[par], 0.001, g, on="models").update, "Norm clipping": clipped,
             "Clipping and noise (weak privacy)": clipped + 0.001 * float(norms.median()) * torch.randn(
                 clipped.shape, generator=g),
             "Sign vote flips the step (robust learning rate)": torch.where(votes >= 8, p.mean(0), -p.mean(0)),
             "Only steps that 60% agree on (invariant)": torch.where(votes >= 0.6 * n, trimmed, 0.0),
             "L0 (ARC, NNM, trimmed mean)": l0, "L0, root head row by row": edited(row_by_row),
             "L0, target row from the median": edited(target_median), "L0, root head not updated": edited(no_root),
             "L0 without the clients the shared-target test flags": arc_nnm_trimmed_mean_rule(
                 p[keep], max(0, f - len(flagged))).update}
    res = {}
    for k, step in steps.items():
        res[k] = score(step)
        print(f"{k:54s} accuracy {res[k][0]:.1f}  backdoor {res[k][1]:.1f}", flush=True)
    old = json.loads(RESULT.read_text()).get("combine", {}) if RESULT.exists() else {}
    save("combine", {**old, f"{name}:{r}": res})


if __name__ == "__main__":
    todo = sys.argv[1]
    if todo == "record":
        record(sys.argv[2], {k: yaml.safe_load(v) for k, v in (a.split("=", 1) for a in sys.argv[3:])})
    elif todo == "combine":
        combine(sys.argv[2], int(sys.argv[3]))
    elif todo == "predict":
        predict(sys.argv[2:])
    else:
        {"why": why, "screens": screens, "heads": heads}[todo]()
