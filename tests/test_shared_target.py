"""Shared-target test (2026-12-24): several clients push the same class row of the root head."""
import pytest
import torch

from rfl.defense.shared_target import class_excess, energy_shares, excess_rows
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
    assert r["diagnostics"][0]["class_energy"]["flagged"] == r["diagnostics"][0]["excluded"]   # out from round 1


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
