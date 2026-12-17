"""Handover (2026-12-17): FedHEP-Guard's screen for the first rounds, then FedHEP+'s screen, or the same screen
with no new isolations. Clients isolated before the handover stay isolated."""
import pytest

from rfl.defense.screening import EvidenceTracker
from test_screen_fixes import _cfg, _round


def test_frozen_tracker_isolates_nobody_new_and_keeps_the_isolated():
    t = EvidenceTracker(0.7, 1.5, patience=1)
    _round(t, {0: -9.0, 1: 0.0})
    t.frozen = True
    assert _round(t, {1: -9.0}) == {0}
    assert _round(t, {1: -9.0}) == {0}


@pytest.mark.parametrize("to", ["plus", "exclude_only"])
def test_handover_runs_and_switches_the_screen(tmp_path, to):
    from rfl.experiment.runner import run_experiment
    result = run_experiment(_cfg(tmp_path, **{"plus.handover_round": 2, "plus.handover_to": to,
                                              "plus.isolation_patience": 1, "plus.rewind": "trunk_root"}))
    diag = result["diagnostics"]
    before = set(diag[1]["isolated"])
    assert all(before <= set(d["isolated"]) for d in diag[2:])        # the isolated stay isolated
    if to == "exclude_only":
        assert all(set(d["isolated"]) == before for d in diag[2:])    # nobody new
    assert all(d.get("rewind_target") is None for d in diag[2:])      # no rewind after the handover


def test_handover_rejects_unknown_target_and_readmission(tmp_path):
    from rfl.experiment.runner import run_experiment
    with pytest.raises(ValueError):
        run_experiment(_cfg(tmp_path, **{"plus.handover_round": 2, "plus.handover_to": "fedhep"}))
    with pytest.raises(ValueError):
        run_experiment(_cfg(tmp_path, **{"plus.handover_round": 2, "plus.readmit": True}))


@pytest.mark.parametrize("signal", ["weights_critical", "weights"])
def test_shadow_scoring_logs_isolated_clients_and_changes_nothing(tmp_path, signal):
    from rfl.experiment.runner import run_experiment
    over = {"plus.isolation_patience": 1, "plus.gap_gate": 0, "plus.signal": signal, "run.rounds": 5}
    plain = run_experiment(_cfg(tmp_path / "a", **over))
    shadow = run_experiment(_cfg(tmp_path / "b", **over, **{"plus.shadow_isolated": True}))
    for p, s in zip(plain["diagnostics"], shadow["diagnostics"], strict=True):
        assert p["isolated"] == s["isolated"] and p["z"] == s["z"] and p["evidence"] == s["evidence"]
    assert plain["history"][-1]["pooled_acc"] == shadow["history"][-1]["pooled_acc"]
    logged = [d for d in shadow["diagnostics"] if d["shadow_z"]]
    assert logged, "no client was isolated before the last round"
    for d in logged:
        prev = next(p for p in shadow["diagnostics"] if p["round"] == d["round"] - 1)
        assert set(d["shadow_z"]) == set(prev["isolated"])          # everyone isolated before this round
        assert set(d["shadow_evidence"]) == set(d["shadow_z"])
        assert all(set(v) == set(d["shadow_z"]) for v in d["shadow_z_signals"].values())
