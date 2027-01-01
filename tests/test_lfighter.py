import numpy as np
import pytest
import torch
from sklearn.cluster import KMeans

from rfl.defense.lfighter import lfighter_keeps, lfighter_rule
from rfl.experiment.config import load_config
from rfl.experiment.runner import run_experiment


def _clients(seed: int = 0, n: int = 15, bad: int = 3, classes: int = 10, feats: int = 16):
    """Honest clients push two classes of their own; the last `bad` ones all push class 7 and lower class 2."""
    g = torch.Generator().manual_seed(seed)
    w = 0.1 * torch.randn(n, classes, feats, generator=g)
    for i in range(n - bad):
        w[i, torch.randperm(classes, generator=g)[:2]] += torch.rand(2, feats, generator=g)
    shape = torch.rand(feats, generator=g)
    w[n - bad:, 7] += 2 * shape
    w[n - bad:, 2] -= 2 * shape
    return w, w.mean(dim=2)


def _authors(dw: np.ndarray, db: np.ndarray) -> list[int]:
    """The multi-class branch of `LFD.aggregate` (MIT licence, commit 160e483), its lines in the same order."""
    norms = np.linalg.norm(dw, axis=-1)
    memory = np.sum(norms, axis=0)
    memory += np.sum(abs(db), axis=0)
    two = memory.argsort()[-2:]
    data = [dw[i][two].reshape(-1) for i in range(len(dw))]
    labels = KMeans(n_clusters=2, random_state=0, n_init=10).fit(data).labels_
    ds = []
    for k in (0, 1):
        x = np.array([d for d, lab in zip(data, labels, strict=True) if lab == k])
        unit = x / np.linalg.norm(x, axis=1, keepdims=True)
        cs = unit @ unit.T - np.eye(len(x))
        ds.append(len(x) / len(dw) * (1 - np.mean(np.min(cs, axis=1))))
    return [i for i, lab in enumerate(labels) if lab == (1 if ds[0] < ds[1] else 0)]


@pytest.mark.parametrize("seed", range(8))
def test_same_clients_as_the_authors_code(seed):
    w, b = _clients(seed)
    # the authors use old minus new; neither the class choice, the cosines nor k-means depend on the sign
    assert lfighter_keeps(w, b)[0] == _authors(-w.double().numpy(), -b.double().numpy())


def test_label_flippers_go_out_and_the_rest_is_averaged():
    w, b = _clients()
    stack = torch.arange(15.0).unsqueeze(1).repeat(1, 4)
    kept, classes = lfighter_keeps(w, b)
    r = lfighter_rule(stack, w, b)
    assert sorted(classes) == [2, 7] and not set(kept) & {12, 13, 14}
    assert r.accepted == kept and torch.allclose(r.update, stack[kept].mean(dim=0))


def test_somebody_goes_out_even_without_an_attack():
    w, b = _clients(bad=0)
    assert len(lfighter_keeps(w, b)[0]) < 15


@pytest.mark.parametrize("attack", [{"attack.kind": "sign_flip"}, {"attack.kind": "min_max",
                                                                  "attack.knowledge": "omniscient"}])
def test_runs_inside_fedhep(tmp_path, attack):
    cfg = load_config(overrides={
        "name": "lf", "method": "fedhep_lfighter", "model": "resnet9_multihead", "data.dataset": "synthetic",
        "data.num_clients": 15, "data.train_subset": 1500, "data.test_subset": 300, "data.alpha": 0.5,
        "train.local_epochs": 1, "run.rounds": 2, "run.eval_every": 2, "run.device": "cpu", "run.seed": 3,
        "run.output_dir": str(tmp_path), "attack.count": 3, "fedhep.private_head_sent": False, **attack})
    result = run_experiment(cfg)
    assert len(result["attackers"]) == 3 and 0 < len(result["detection"][0]["flagged"]) < 15
    assert result["history"][-1]["pooled_acc"] > 0
