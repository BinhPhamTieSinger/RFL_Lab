"""Shared-target test (2026-12-24): several clients push the same class row of the root head."""
import statistics

import pytest
import torch

from rfl.defense.shared_target import (
    class_excess,
    decay_left,
    energy_shares,
    excess_rows,
    first_rounds_rows,
    head_agreement,
    peer_agreement,
    split_members,
    sum_error,
    zero_sum_gap,
)
from test_screen_fixes import _cfg

BASE = {"plus.signal": "none", "plus.gap_gate": 0, "plus.global_rule": "arc_nnm_tm", "plus.global_f": 2,
        "plus.class_energy": 2.0}


def _heads(clients: int, seed: int, attackers: int = 0, push: float = 2.5, relabel: float = 4.0) -> torch.Tensor:
    """Head changes of skewed honest clients (each with its own dominant row) and attackers that share row 0."""
    g = torch.Generator().manual_seed(seed)
    heads = torch.randn(clients, 100, 16, generator=g)
    own = torch.randperm(99, generator=g)[:clients] + 1
    own[:attackers] = 0
    heads[torch.arange(clients), own] *= push
    heads[torch.arange(attackers), 0] *= relabel / push
    return heads


@pytest.mark.parametrize("clients", [15, 20, 50])
def test_dominant_rows_alone_flag_nobody_and_a_shared_one_flags_exactly_the_colluders(clients):
    for seed in range(5):
        assert excess_rows(energy_shares(_heads(clients, seed)), 4.0, (clients - 1) // 2) == (set(), {})
        bad = clients // 5
        rows, classes = excess_rows(energy_shares(_heads(clients, seed, bad)), 4.0, (clients - 1) // 2)
        assert rows == set(range(bad)) and set(classes) == {0}


def test_ratio_matches_the_formula():
    shares = torch.zeros(20, 100)
    shares[:4, 7] = 0.5
    assert float(class_excess(shares)[1][7]) == pytest.approx(100 / 20 * 4 * 0.5)


def test_a_row_that_most_clients_push_is_not_an_excess_and_an_unmoved_head_has_no_share():
    heads = torch.ones(6, 10, 4)
    heads[:, 9] = 5.0
    heads[5] = 0.0
    shares = energy_shares(heads)
    assert float(class_excess(shares)[1].max()) == pytest.approx(0.0, abs=1e-6)
    assert float(shares[5].sum()) == 0.0


def test_one_client_alone_is_not_a_shared_target_unless_its_class_was_caught_before():
    heads = torch.randn(15, 100, 16, generator=torch.Generator().manual_seed(1))
    heads[3, 42] *= 20.0                              # trains on almost one class: ratio near 100 / 15 = 6.7
    shares = energy_shares(heads)
    assert float(class_excess(shares)[1][42]) > 6.0
    assert excess_rows(shares, 4.0, 7) == (set(), {})
    rows, classes = excess_rows(shares, 4.0, 7, known=frozenset({42}))
    assert rows == {3} and set(classes) == {42}


def test_a_shared_class_among_many_dominant_ones_does_not_stand_out():
    heads = _heads(15, 2, push=30.0)                  # late training: every client's change sits in its main class
    heads[:2] = torch.randn(2, 100, 16, generator=torch.Generator().manual_seed(3))
    free = int((heads.norm(dim=2).max(dim=0).values).argmin())
    heads[:2, free] *= 6.0                            # two honest clients share a main class of their own
    shares = energy_shares(heads)
    assert float(class_excess(shares)[1][free]) > 4.0
    assert excess_rows(shares, 4.0, 7) == (set(), {})


def test_at_most_the_limit_is_flagged():
    rows, _ = excess_rows(energy_shares(_heads(15, 0, attackers=6)), 4.0, 3)
    assert len(rows) == 3 and rows <= set(range(6))


def test_alone_it_isolates_backdoor_attackers_and_no_honest_client(tmp_path):
    from rfl.experiment.runner import run_experiment
    r = run_experiment(_cfg(tmp_path, **BASE, **{"attack.kind": "backdoor", "attack.backdoor_fraction": 0.9,
                                                 "data.alpha": 100.0}))
    assert set(r["diagnostics"][-1]["isolated"]) == set(r["attackers"])
    first = r["diagnostics"][0]["class_energy"]
    assert first["flagged"] == r["diagnostics"][0]["excluded"]   # out from round 1
    assert first["ratio"][first["top_class"]] == first["top"] > first["third"]


@pytest.mark.parametrize("hide", ["row", "head", "both"])
def test_an_attacker_that_hides_its_target_row_is_not_caught_for_it(tmp_path, hide):
    from rfl.experiment.runner import run_experiment
    r = run_experiment(_cfg(tmp_path, **BASE, **{"attack.kind": "backdoor", "attack.backdoor_fraction": 0.9,
                                                 "data.alpha": 100.0, "run.rounds": 1,
                                                 "attack.backdoor_hide": hide}))
    assert 0 not in r["diagnostics"][0]["class_energy"]["ratio"]


def test_off_is_unchanged_and_options_are_checked(tmp_path):
    from rfl.experiment.runner import run_experiment
    a = run_experiment(_cfg(tmp_path / "a"))
    b = run_experiment(_cfg(tmp_path / "b", **{"plus.class_energy": 0.0}))
    assert [d["z"] for d in a["diagnostics"]] == [d["z"] for d in b["diagnostics"]]
    assert "class_energy" not in a["diagnostics"][0] and a["final"] == b["final"]
    for bad in ({"plus.signal": "none"}, {"plus.class_energy": 0.5},
                {"plus.class_energy": 4, "plus.class_energy_patience": 0},
                {"attack.kind": "sign_flip", "attack.backdoor_hide": "row"}):
        with pytest.raises(ValueError):
            run_experiment(_cfg(tmp_path / "c", **bad))


# ------------------------------------------------------------------- zero-sum check (2026-12-26)

def _trained_heads(clients: int, seed: int) -> torch.Tensor:
    """Head changes of clients that really train a softmax layer with cross-entropy, momentum and weight decay."""
    g = torch.Generator().manual_seed(seed)
    start = 0.1 * torch.randn(10, 16, generator=g)
    changes = []
    for _ in range(clients):
        w = start.clone().requires_grad_()
        opt = torch.optim.SGD([w], lr=0.05, momentum=0.9, nesterov=True, weight_decay=5e-4)
        x, classes = torch.rand(200, 16, generator=g), int(torch.randint(2, 11, (1,), generator=g))
        y = torch.randint(0, classes, (200,), generator=g)
        for i in range(0, 200, 20):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(x[i:i + 20] @ w.T, y[i:i + 20]).backward()
            opt.step()
        changes.append((w - start).detach())
    return torch.stack(changes)


def test_trained_heads_add_up_and_an_edited_row_or_a_shift_of_every_weight_does_not():
    heads = _trained_heads(9, 0)
    assert float(zero_sum_gap(heads).max()) < 0.01
    edited = heads.clone()
    edited[0, 1] *= 0.3                                # hides its target row
    edited[1] -= 0.5 * heads.std(dim=0)                # ALIE: every weight a little below the mean
    gap = zero_sum_gap(edited)
    assert float(gap[:2].min()) > 0.05 and float(gap[2:].max()) < 0.01
    assert float(zero_sum_gap(torch.cat([heads[:8], 0 * heads[8:]]))[8]) > 0.05    # a head sent back unchanged


@pytest.mark.parametrize("hide", ["row", "head", "both"])
def test_the_zero_sum_check_isolates_attackers_that_edit_the_head_and_no_honest_client(tmp_path, hide):
    from rfl.experiment.runner import run_experiment
    r = run_experiment(_cfg(tmp_path, **BASE, **{"attack.kind": "backdoor", "attack.backdoor_fraction": 0.9,
                                                 "data.alpha": 100.0, "attack.backdoor_hide": hide,
                                                 "plus.zero_sum": 0.05}))
    assert set(r["diagnostics"][-1]["isolated"]) == set(r["attackers"])
    gaps = r["diagnostics"][0]["zero_sum"]["gaps"]
    assert {c for c, v in gaps.items() if v > 0.05} == set(r["attackers"])
    assert max(v for c, v in gaps.items() if c not in r["attackers"]) < 0.01


def test_reversed_updates_disagree_with_a_trained_head_and_wrong_labels_with_the_other_clients():
    g = torch.Generator().manual_seed(0)
    means = 2.0 * torch.rand(10, 16, generator=g)

    def train(w0: torch.Tensor, classes: list[int], flip: bool = False) -> torch.Tensor:
        w = w0.clone().requires_grad_()
        opt = torch.optim.SGD([w], lr=0.02)
        y = torch.tensor(classes)[torch.randint(0, len(classes), (300,), generator=g)]
        x = (means[y] + 0.3 * torch.randn(300, 16, generator=g)).clamp_min(0.0)
        for i in range(0, 300, 20):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(x[i:i + 20] @ w.T, (9 - y if flip else y)[i:i + 20]).backward()
            opt.step()
        return (w - w0).detach()

    head = torch.zeros(10, 16)
    for _ in range(5):
        head = head + train(head, list(range(10)))
    held = [list(range(10)), [0, 1, 2, 3], [3, 9, 5], [1, 4, 6, 7], [2, 8, 9], [0, 5, 6, 8], [4, 7, 1]]
    honest = torch.stack([train(head, c) for c in held])
    assert float(head_agreement(honest, head).min()) > 0 > float(head_agreement(-1.5 * honest, head).max())
    for start in (head, torch.zeros(10, 16)):          # no trained head needed
        wrong = [train(start, c, flip=True) for c in ([0, 1, 2, 3], [4, 7, 8])]
        changes = torch.stack([*(train(start, c) for c in held), *wrong])
        share = peer_agreement(changes) / peer_agreement(changes).median()
        assert float(share[:7].min()) > 0.5 > float(share[7:].max())


@pytest.mark.parametrize("kind", ["label_flip", "sign_flip"])
def test_the_undo_test_waits_for_a_trained_head_and_off_changes_nothing(tmp_path, kind):
    from rfl.experiment.runner import run_experiment
    over = {**BASE, "attack.kind": kind, "data.alpha": 100.0, "run.rounds": 3}
    r = run_experiment(_cfg(tmp_path / "a", **over, **{"plus.undo_test": True, "plus.peer_test": 0.5}))
    undo, peer = ([d[k] for d in r["diagnostics"]] for k in ("undo_test", "peer_test"))
    assert undo[0] == {"flagged": [], "agreement": {}} and len(undo[1]["agreement"]) > 0
    assert len(peer[0]["mean"]) > 0
    for d, u, b in zip(r["diagnostics"], undo, peer, strict=True):
        assert set(u["flagged"]) | set(b["flagged"]) <= set(d["excluded"])
        assert all(u["agreement"][c] < 0 for c in u["flagged"]) and all(b["mean"][c] < 0.5 for c in b["flagged"])
    a = run_experiment(_cfg(tmp_path / "b", **over))
    b = run_experiment(_cfg(tmp_path / "c", **over, **{"plus.undo_test": False, "plus.peer_test": 0.0}))
    assert a["final"] == b["final"] and not {"undo_test", "peer_test"} & set(a["diagnostics"][0])
    with pytest.raises(ValueError):
        run_experiment(_cfg(tmp_path / "d", **over, **{"plus.peer_test": 1.5}))


def test_the_weighted_undo_score_is_the_slope_on_the_groups_median(tmp_path):
    from rfl.experiment.runner import run_experiment
    over = {**BASE, "attack.kind": "sign_flip", "data.alpha": 100.0, "run.rounds": 4, "plus.undo_test": True,
            "plus.undo_cut": 0.15, "plus.tests_from": 3}
    mean = run_experiment(_cfg(tmp_path / "a", **over))["diagnostics"][2]["undo_test"]["agreement"]
    r = run_experiment(_cfg(tmp_path / "b", **over, **{"plus.undo_weighted": True}))
    slope = r["diagnostics"][2]["undo_test"]["agreement"]       # one round so far: score / median
    middle = statistics.median(mean.values())
    assert slope == pytest.approx({c: a / middle for c, a in mean.items()})
    assert all(slope[a] < 0.15 for a in r["attackers"])
    assert set(r["attackers"]) <= set(r["diagnostics"][-1]["isolated"])


def test_the_undo_and_peer_tests_can_start_later_each_and_with_an_undo_limit_above_zero(tmp_path):
    from rfl.experiment.runner import run_experiment
    r = run_experiment(_cfg(tmp_path, **{**BASE, "attack.kind": "sign_flip", "data.alpha": 100.0, "run.rounds": 4,
                                         "plus.undo_test": True, "plus.peer_test": 0.35, "plus.undo_cut": 0.2,
                                         "plus.tests_from": 3, "plus.peer_from": 4}))
    undo, peer = ([d[k] for d in r["diagnostics"]] for k in ("undo_test", "peer_test"))
    assert all(u["agreement"] == {} and p["mean"] == {} for u, p in zip(undo[:2], peer[:2], strict=True))
    for u in undo[2:]:
        limit = 0.2 * statistics.median(u["agreement"].values())
        assert all(u["agreement"][c] < limit for c in u["flagged"])
    assert len(undo[2]["agreement"]) > 0 and peer[2]["mean"] == {} and len(peer[3]["mean"]) > 0


def test_balanced_hides_the_row_and_keeps_the_sum():
    from rfl.attacks.backdoor import BackdoorAttack
    g = torch.Generator().manual_seed(0)
    start, w, b = torch.randn(5 * 4 + 5, generator=g), slice(0, 20), slice(20, 25)
    up = start + torch.randn(25, generator=g)
    up[4:8] += 5.0
    up[21] += 5.0
    sent = BackdoorAttack(target=1, hide="balanced").hide_head(up, start, w, b)
    d, e = (sent - start)[w].view(5, 4), (up - start)[w].view(5, 4)
    assert torch.allclose(d.sum(0), e.sum(0), atol=1e-5)
    assert float((sent - start)[b].sum()) == pytest.approx(float((up - start)[b].sum()), abs=1e-5)
    assert float(d[1].norm()) == pytest.approx(float(e.norm(dim=1).median()), rel=1e-4)
    row = BackdoorAttack(target=1, hide="row").hide_head(up, start, w, b)
    assert torch.equal(row[b], up[b])                 # "row" is as it was


def test_zero_sum_off_and_random_patches_off_change_nothing(tmp_path):
    from rfl.experiment.runner import run_experiment
    a = run_experiment(_cfg(tmp_path / "a", **BASE))
    b = run_experiment(_cfg(tmp_path / "b", **BASE, **{"plus.zero_sum": 0.0, "fedhep.random_patches": 0.0,
                                                       "attack.backdoor_pattern": "square"}))
    assert a["final"] == b["final"] and "zero_sum" not in a["diagnostics"][0]


# ------------------------------------------------------------------- random patches (2026-12-26)

def test_random_patches_change_one_square_in_about_the_chosen_share_of_images():
    from rfl.client.fedhep import paste_random_patches
    torch.manual_seed(0)
    x = torch.full((2000, 3, 32, 32), 9.0)            # no patch pixel can be 9
    changed = (paste_random_patches(x, 0.5) != x).any(1)
    has = changed.flatten(1).any(1)
    assert 0.45 < float(has.float().mean()) < 0.55
    rows, cols = changed.any(2).sum(1)[has], changed.any(1).sum(1)[has]
    assert torch.equal(rows, cols) and int(rows.min()) == 2 and int(rows.max()) == 8
    assert torch.equal(changed.flatten(1).sum(1)[has], rows * cols)
    assert bool(changed[:, -1, -1].any()) and bool(changed[:, 0, 0].any())       # reaches every corner
    assert torch.equal(paste_random_patches(x, 0.0), x)


def test_only_honest_clients_paste_patches_and_the_blend_trigger_runs(tmp_path, monkeypatch):
    from rfl.client.fedhep import FedHEPTrainer
    from rfl.experiment.runner import run_experiment
    seen, original = [], FedHEPTrainer.train
    def train(self, *a, **k):
        seen.append(a[5])
        return original(self, *a, **k)
    monkeypatch.setattr(FedHEPTrainer, "train", train)
    r = run_experiment(_cfg(tmp_path, **BASE, **{"attack.kind": "backdoor", "attack.backdoor_pattern": "blend",
                                                 "fedhep.random_patches": 0.5, "run.rounds": 1}))
    assert [i for i, s in enumerate(seen) if s == 0.0] == sorted(r["attackers"]) and set(seen) == {0.0, 0.5}
    with pytest.raises(ValueError):
        run_experiment(_cfg(tmp_path / "x", method="fedavg", **{"fedhep.random_patches": 0.5}))


def test_the_own_past_test_catches_a_sign_flip_that_starts_late(tmp_path):
    from rfl.experiment.runner import run_experiment
    r = run_experiment(_cfg(tmp_path, **BASE | {"attack.kind": "sign_flip", "attack.start_round": 5,
                                                "run.rounds": 6, "plus.class_energy": 0, "plus.own_test": True,
                                                "plus.own_after": 4,
                                                "plus.tests_from": 5}))
    attackers = set(r["attackers"])
    rounds = {d["round"]: set(d["own_test"]["flagged"]) for d in r["diagnostics"]}
    assert rounds[5] == rounds[6] == attackers
    assert set(r["detection"][-1]["isolated"]) == attackers


def test_the_own_past_test_flags_a_sudden_jump_in_size(tmp_path):
    from rfl.experiment.runner import run_experiment
    r = run_experiment(_cfg(tmp_path, **BASE | {"attack.kind": "random_noise", "attack.start_round": 5,
                                                "run.rounds": 5, "plus.class_energy": 0, "plus.own_test": True,
                                                "plus.own_cut": -0.99, "plus.own_jump": 1.5,
                                                "plus.tests_from": 5}))
    last = r["diagnostics"][-1]["own_test"]
    assert set(last["flagged"]) == set(r["attackers"]), last


def test_a_late_backdoor_is_new_for_its_clients(tmp_path):
    from rfl.experiment.runner import run_experiment
    over = {"attack.kind": "backdoor", "attack.backdoor_fraction": 0.9, "attack.start_round": 3, "run.rounds": 4,
            "data.alpha": 100.0}
    r = run_experiment(_cfg(tmp_path, **BASE | over | {"plus.own_after": 1}))
    flagged = [set(d["class_energy"]["flagged"]) for d in r["diagnostics"]]
    assert flagged == [set(), set(), set(r["attackers"]), set(r["attackers"])]


def test_a_class_a_client_always_taught_is_not_flagged():
    shares = torch.zeros(10, 20)
    shares[:3, 7] = 0.9                       # three clients whose main class is 7
    shares[3:, :] = 1 / 20
    usual = torch.zeros(10, 20)
    usual[:3, 7] = 0.8
    assert excess_rows(shares, 4, 4)[0] == {0, 1, 2}
    assert excess_rows(shares, 4, 4, usual=usual)[0] == set()


def test_the_first_rounds_together_show_a_weak_shared_class_and_spare_its_honest_owner(tmp_path):
    from rfl.experiment.runner import run_experiment
    excess, change = torch.zeros(20, 100), torch.randn(20, 100, 16, generator=torch.Generator().manual_seed(0))
    excess[torch.arange(20), torch.arange(20) + 10] = 0.3        # every client's own class
    excess[:4, 0] = 0.12                                          # four attackers share class 0: 100 / 20 * 0.6
    excess[4, 0] = 0.12                                           # an honest client whose images are class 0
    change[:4, 0] = 3 * change[0, 0] + change[:4, 0]              # one trigger: the attackers' rows agree
    rows, found = first_rounds_rows(excess, change, 2.3, 9)
    assert rows == {0, 1, 2, 3} and set(found) == {0} and found[0] == pytest.approx(3.0)
    assert first_rounds_rows(excess, change, 3.1, 9) == (set(), {})
    # in training: a cut that no single round reaches, so only the four rounds together can catch the attackers
    base = BASE | {"plus.class_energy": 1000, "run.rounds": 5, "attack.kind": "backdoor",
                   "attack.backdoor_fraction": 0.9, "data.alpha": 100.0}
    result = run_experiment(_cfg(tmp_path / "on", **{**base, "plus.first_rounds": 1.0}))
    isolated = {c: d["round"] for d in reversed(result["diagnostics"]) for c in d["isolated"]}
    assert set(isolated) and set(isolated) <= set(result["attackers"]) and set(isolated.values()) == {4}
    assert result["diagnostics"][3]["class_energy"]["first_ratio"] > 1.0
    off = run_experiment(_cfg(tmp_path / "off", **base))
    assert not any(d["isolated"] for d in off["diagnostics"])


def test_an_attacker_the_first_rounds_miss_is_found_by_the_direction_of_the_others(tmp_path, monkeypatch):
    import rfl.server.fedhep_plus_server as server
    from rfl.experiment.runner import run_experiment
    real = server.first_rounds_rows

    def one_only(*args):
        rows, found = real(*args)
        return {min(rows)}, found
    monkeypatch.setattr(server, "first_rounds_rows", one_only)
    base = BASE | {"plus.class_energy": 1000, "plus.first_rounds": 1.0, "run.rounds": 7, "attack.kind": "backdoor",
                   "attack.backdoor_fraction": 0.9, "data.alpha": 100.0}
    alone = run_experiment(_cfg(tmp_path / "alone", **base))
    follow = run_experiment(_cfg(tmp_path / "follow", **base, **{"plus.first_follow": 0.3}))
    assert len(alone["attackers"]) > 1 and len(alone["diagnostics"][-1]["isolated"]) == 1
    assert set(follow["diagnostics"][-1]["isolated"]) == set(follow["attackers"])


def test_decay_left_is_what_the_optimizer_does_to_the_row_sum():
    g = torch.Generator().manual_seed(0)
    start = torch.randn(100, 8, generator=g, dtype=torch.float64)
    weight = torch.nn.Parameter(start.clone())
    opt = torch.optim.SGD([weight], lr=0.05, momentum=0.9, nesterov=True, weight_decay=1e-4)
    for _ in range(40):
        x, y = torch.rand(16, 8, generator=g, dtype=torch.float64), torch.randint(0, 100, (16,), generator=g)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(x @ weight.T, y).backward()
        opt.step()
    left = decay_left(40, 0.05, 0.9, 1e-4)
    assert torch.allclose(weight.detach().sum(0), left * start.sum(0), rtol=1e-9)
    change = (weight.detach() - start)[None]
    assert float(sum_error(change, start, [left])[0]) < 1e-9
    # any multiple of the upload other than itself is off by that much of the expected sum
    assert float(sum_error(-1.5 * change, start, [left])[0]) > 0.9
    assert float(sum_error(change, start, [float("nan")])[0]) == float("inf")


def test_the_exact_sum_never_flags_training_and_always_a_sign_flip(tmp_path):
    from rfl.experiment.runner import run_experiment
    base = BASE | {"plus.class_energy": 0, "plus.exact_sum": 0.2, "run.rounds": 3}
    for kind in ("sign_flip", "random_noise"):
        r = run_experiment(_cfg(tmp_path / kind, **base | {"attack.kind": kind}))
        assert all(set(d["zero_sum"]["flagged"]) == set(r["attackers"]) for d in r["diagnostics"][:2])
        honest = [v for d in r["diagnostics"] for c, v in d["zero_sum"]["gaps"].items() if c not in r["attackers"]]
        assert max(honest) < 0.05
    # wrong labels are trained on like any others, and an attacker that knows the check can repair the sum
    for over in ({"attack.kind": "label_flip"}, {"attack.kind": "sign_flip", "attack.repair_sum": True}):
        r = run_experiment(_cfg(tmp_path / str(len(over)), **base | over))
        assert not any(d["zero_sum"]["flagged"] for d in r["diagnostics"])


def test_an_honest_owner_of_the_attacked_class_is_acquitted():
    g = torch.Generator().manual_seed(0)
    prototypes = torch.rand(100, 64, generator=g)
    change = torch.zeros(20, 100, 64)
    for i in range(20):                       # every honest client teaches ten classes, two of them also class 0
        for c in torch.randperm(99, generator=g)[:10] + 1:
            change[i, c] = prototypes[c]
    change[5:9, 0] = 0.3 * prototypes[0]      # a few images of class 0 elsewhere
    change[4, 0] = 3 * prototypes[0]          # its honest owner
    for i in range(4):                        # attackers: images of all classes, one trigger
        change[i, 0] = 3 * (prototypes[torch.randperm(100, generator=g)[:30]].mean(0) + 0.5 * prototypes[7])
    excess = torch.zeros(20, 100)
    excess[:5, 0] = 0.4
    accused, pull = split_members(change, excess, [0, 1, 2, 3, 4], 0)
    assert accused == [0, 1, 2, 3]
    # the last attacker, alone with the owner: the rows caught before tell them apart
    left = change[3:]
    accused, _ = split_members(left, excess[3:], [0, 1], 0, pull)
    assert accused == [0]


def test_two_flags_far_apart_do_not_isolate_and_an_isolated_client_comes_back_on_trial(tmp_path):
    from rfl.experiment.runner import run_experiment
    base = BASE | {"attack.kind": "sign_flip", "plus.class_energy": 0, "plus.exact_sum": 0.2}
    apart = base | {"attack.start_round": 1, "attack.on_rounds": 1, "attack.off_rounds": 3,
                    "run.rounds": 6}
    r = run_experiment(_cfg(tmp_path / "never", **apart, **{"plus.flag_window": 3}))
    assert [bool(d["zero_sum"]["flagged"]) for d in r["diagnostics"]] == [True, False, False, False, True, False]
    assert not r["diagnostics"][-1]["isolated"]
    r = run_experiment(_cfg(tmp_path / "isolated", **apart))
    assert set(r["diagnostics"][-1]["isolated"]) == set(r["attackers"])
    # out after round 2, back in round 5 (two rounds later), caught at once, then out for four rounds
    r = run_experiment(_cfg(tmp_path / "back", **base, **{"plus.release": 2, "run.rounds": 10}))
    out = [bool(d["isolated"]) for d in r["diagnostics"]]
    assert out == [False, True, True, True, True, True, True, True, True, True]
    assert [bool(d["zero_sum"]["flagged"]) for d in r["diagnostics"]] == [
        True, True, False, False, True, False, False, False, False, True]


def test_a_clean_head_hides_the_backdoor_from_every_test_of_the_head(tmp_path):
    from rfl.experiment.runner import run_experiment
    r = run_experiment(_cfg(tmp_path, **BASE | {"attack.kind": "backdoor", "attack.backdoor_fraction": 0.9,
                                                "attack.backdoor_hide": "clean_head", "data.alpha": 100.0,
                                                "plus.exact_sum": 0.2, "run.rounds": 3}))
    assert not any(d["zero_sum"]["flagged"] or d["class_energy"]["flagged"] for d in r["diagnostics"])


def test_the_owned_class_is_the_target_that_frames_an_honest_client(tmp_path):
    from rfl.experiment.runner import run_experiment
    r = run_experiment(_cfg(tmp_path, **BASE | {"attack.kind": "backdoor", "attack.backdoor_target": -1,
                                                "data.alpha": 0.1, "run.rounds": 1}))
    assert 0 <= r["backdoor_target"] < 10


def test_the_trigger_scan_finds_the_clients_that_share_a_square():
    from rfl.defense.trigger_scan import IMAGES, TriggerScan, shared_reaction
    scan = TriggerScan()
    head, g = torch.randn(100, 16, generator=torch.Generator().manual_seed(0)), torch.Generator().manual_seed(1)
    project = torch.randn(3 * 32 * 32, 16, generator=g) / 50

    def trunk(noise: float, trigger: bool):
        own = project + noise * torch.randn(3 * 32 * 32, 16, generator=g) / 50

        def features(x: torch.Tensor) -> torch.Tensor:
            corner = (x[:, :, -3:, -3:] > 1.8).flatten(1).all(dim=1).float()     # a white square in the corner
            return x.flatten(1) @ own + (3 * corner[:, None] * head[7] if trigger else 0)
        return features
    responses = torch.stack([scan.response(trunk(0.3, i < 3), head) for i in range(12)])
    assert responses.shape == (12, len(scan.patches), 100) and len(scan.stamped) == IMAGES * len(scan.patches)
    rows, top, (patch, c) = shared_reaction(responses, 10, 5)
    assert rows == {0, 1, 2} and top > 10 and c == 7 and scan.patches[patch] == (29, 29, 7)
    assert shared_reaction(responses[2:], 10, 5)[0] == set()        # one client alone is not enough


def test_a_reversed_or_random_trunk_does_not_agree_with_the_others():
    from rfl.defense.trunk_tests import agreement_with_others, over_median
    g = torch.Generator().manual_seed(0)
    common = torch.randn(4000, generator=g)
    changes = [common + torch.randn(4000, generator=g) for _ in range(12)]
    changes[0], changes[1] = -1.5 * changes[0], 50 * torch.randn(4000, generator=g)
    a = agreement_with_others(changes)
    assert min(a[2:]) > 0.5 and a[0] < -0.5 and abs(a[1]) < 0.1
    ratios = over_median(torch.tensor([[1.0, 1.0], [1.1, 0.9], [0.9, 1.2], [90.0, 1.0], [1.0, 7.0]]))
    assert ratios[3] == pytest.approx(90) and ratios[4] == pytest.approx(7)


def test_an_edited_trunk_passes_the_tests_of_the_head_and_fails_those_of_the_trunk(tmp_path):
    from rfl.experiment.runner import run_experiment
    base = BASE | {"plus.class_energy": 0, "plus.exact_sum": 0.2, "plus.length_test": 5, "run.rounds": 2,
                   "attack.kind": "random_noise"}
    for over in ({"attack.trunk_only": True}, {"attack.repair_sum": True}):
        r = run_experiment(_cfg(tmp_path / next(iter(over)), **base | over))
        assert not any(d["zero_sum"]["flagged"] for d in r["diagnostics"])
        assert all(set(d["length_test"]["flagged"]) == set(r["attackers"]) for d in r["diagnostics"])
    fitted = {"attack.trunk_only": True, "attack.fit_length": 1.0}
    short = run_experiment(_cfg(tmp_path / "short", **base | fitted))
    assert not any(d["length_test"]["flagged"] for d in short["diagnostics"])
    flip = run_experiment(_cfg(tmp_path / "flip", **base | {"attack.kind": "sign_flip", "attack.trunk_only": True,
                                                            "plus.trunk_test": 0.2}))
    assert not any(d["zero_sum"]["flagged"] or d["length_test"]["flagged"] for d in flip["diagnostics"])
    assert all(set(d["trunk_test"]["flagged"]) == set(flip["attackers"]) for d in flip["diagnostics"])


def test_reversed_batch_norm_statistics_do_not_switch_the_trigger_scan_off(tmp_path):
    from rfl.experiment.runner import run_experiment
    r = run_experiment(_cfg(tmp_path, **BASE | {"plus.class_energy": 0, "plus.trigger_scan": 15, "run.rounds": 2,
                                                "attack.kind": "sign_flip", "attack.trunk_only": True}))
    assert all(0 < d["trigger_scan"]["top"] < 1e3 for d in r["diagnostics"])
