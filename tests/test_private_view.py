"""Private-view prediction (rfl.defense.private_view) and the attacker that adapts to it."""
from types import SimpleNamespace

import pytest
import torch
from tests.test_shared_target import _cfg

from rfl.attacks.backdoor import BackdoorAttack
from rfl.core.types import ClientData
from rfl.defense.private_view import PrivateView
from rfl.models.resnet9 import MultiHeadResNet9


class _Linear:
    """A "model" whose features are the images themselves."""

    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight

    def eval(self) -> None: ...

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def fc2_root(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.weight.T


def _view(active: list[bool] | None = None):
    """3 classes on a plane of a 6-dimensional feature space; clean images never use direction 5."""
    g = torch.Generator().manual_seed(0)
    y = torch.arange(60) % 3
    x = torch.zeros(60, 6)
    x[:, :2] = torch.tensor([[4.0, 0.0], [-2.0, 3.5], [-2.0, -3.5]])[y] + 0.3 * torch.randn(60, 2, generator=g)
    w = torch.zeros(3, 6)
    w[:, :2] = torch.tensor([[4.0, 0.0], [-2.0, 3.5], [-2.0, -3.5]])
    w[0, 5] = 10.0                     # the backdoor: the shared head reads direction 5 as class 0
    mask = None if active is None else torch.tensor(active)
    server = SimpleNamespace(model=_Linear(w), trained={0: None}, _load=lambda v: None,
                             memory={0: SimpleNamespace(active_mask=mask)}, predict=lambda cid, im: im @ w.T)
    view = PrivateView(3)
    view.fit(server, [ClientData(x, y, x, y)], frozenset())
    return server, view, x, y


def test_clean_images_keep_their_class_and_a_direction_no_clean_image_uses_is_ignored():
    server, view, x, y = _view()
    assert (view.predict(server, 2, 0, x).argmax(1) == y).all()
    stamped = x.clone()
    stamped[:, 5] += 5.0
    assert (server.predict(0, stamped).argmax(1) == 0).all()          # the plain head falls for the trigger
    assert (view.predict(server, 2, 0, stamped).argmax(1) == y).all()


def test_classes_the_client_does_not_hold_are_never_predicted_and_attackers_have_no_view():
    server, view, x, y = _view(active=[False, True, True])
    keep = y != 0
    view.views[0] = (*view.views[0][:2], view.views[0][2][keep], y[keep])
    assert (view.predict(server, 2, 0, x).argmax(1) != 0).all()
    other = PrivateView(3)
    other.fit(server, [ClientData(x, y, x, y)], frozenset({0}))
    assert torch.equal(other.predict(server, 2, 0, x), server.predict(0, x))


def test_it_is_scored_beside_the_run_and_changes_nothing_else(tmp_path):
    from rfl.experiment.runner import run_experiment
    kind = {"attack.kind": "backdoor"}
    a = run_experiment(_cfg(tmp_path / "a", **kind))
    b = run_experiment(_cfg(tmp_path / "b", **kind, **{"fedhep.private_view": [2, 8]}))
    assert a["final"] == b["final"] and "private_view" not in a["history"][-1]
    assert {k: set(v) for k, v in b["history"][-1]["private_view"].items()} == {
        k: {"pooled_acc", "bottom10", "asr"} for k in ("2", "8")}


def test_the_adaptive_attacker_moves_stamped_features_onto_its_target_class():
    torch.manual_seed(0)
    attack, x, y = BackdoorAttack(hide="features"), torch.randn(48, 3, 32, 32), torch.arange(48) % 3
    first = MultiHeadResNet9(3, 10)
    attack.align_features(first, ClientData(x, y, x, y), 0.2, weight=0.0, passes=6)

    def gap(weight: float) -> float:
        model = MultiHeadResNet9(3, 10)
        model.load_state_dict(first.state_dict())
        torch.manual_seed(1)
        attack.align_features(model, ClientData(x, y, x, y), 0.2, weight=weight)
        model.eval()
        with torch.no_grad():
            goal = model.extract_features(x[y == 0]).mean(0)
            away = (model.extract_features(attack.trigger(x)) - goal).pow(2).sum(1).mean()
            return float(away / goal.pow(2).sum())
    assert gap(30.0) < gap(0.0)
    with pytest.raises(ValueError):
        BackdoorAttack(hide="nothing")


def test_without_the_private_head_the_server_never_sees_it(tmp_path):
    """fedhep.private_head_sent false: the global model's private head never moves, and the clients' first round of
    training is the same."""
    from rfl.core.state import unflatten
    from rfl.experiment import runner
    from rfl.server.fedhep_server import FedHEPServer
    seen, train_all = {}, FedHEPServer._train_all

    def spy(self, start, r):
        ups = train_all(self, start, r)
        seen.setdefault(self.private_head_sent, []).append(
            [[unflatten(u[c] - start, self.template)[k].abs().max().item() for u in ups for c in u]
             for k in ("fc2_local.weight", "fc2_root.weight")] + [[t.clone() for t in self.trained]])
        return ups
    FedHEPServer._train_all = spy
    try:
        for sent in (True, False):
            runner.run_experiment(_cfg(tmp_path / str(sent), **{"fedhep.private_head_sent": sent}))
    finally:
        FedHEPServer._train_all = train_all
    assert all(min(local) > 0 for local, _, _ in seen[True])
    assert all(max(local) == 0 and min(root) > 0 for local, root, _ in seen[False])
    assert all(torch.equal(a, b) for a, b in zip(seen[True][0][2], seen[False][0][2], strict=True))
    with pytest.raises(ValueError, match="FedHEP-family"):
        runner.run_experiment(_cfg(tmp_path / "x", method="fedavg", **{"fedhep.private_head_sent": False}))
