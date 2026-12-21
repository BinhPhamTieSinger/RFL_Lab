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


@pytest.mark.parametrize("to", ["plus", "exclude_only", "plus_keep", "union"])
def test_handover_runs_and_switches_the_screen(tmp_path, to):
    from rfl.experiment.runner import run_experiment
    result = run_experiment(_cfg(tmp_path, **{"plus.handover_round": 2, "plus.handover_to": to,
                                              "plus.isolation_patience": 1, "plus.rewind": "trunk_root"}))
    diag = result["diagnostics"]
    before = set(diag[1]["isolated"])
    assert all(before <= set(d["isolated"]) for d in diag[2:])        # the isolated stay isolated
    if to == "exclude_only":
        assert all(set(d["isolated"]) == before for d in diag[2:])    # nobody new
    if to in ("plus", "exclude_only"):
        assert all(d.get("rewind_target") is None for d in diag[2:])  # no rewind after the handover
    if to == "union":
        assert all("z_plus" in d and "evidence_plus" in d for d in diag[2:])   # the second screen is scored
        assert all("z_plus" not in d for d in diag[:2])
        assert set(diag[2]["evidence_plus"]) == set(diag[2]["z_plus"])   # second evidence starts at the handover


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


def test_union_keeps_the_strict_evidence_and_adds_a_second_tracker():
    """With "union" nothing of the strict screen is reset at the handover; "plus_keep" keeps the evidence too."""
    from rfl.defense.screening import EvidenceTracker, ScreenOptions
    from rfl.server.fedhep_plus_server import FedHEPPlusServer
    for to in ("union", "plus_keep", "plus"):
        server = FedHEPPlusServer.__new__(FedHEPPlusServer)
        server.screen = ScreenOptions(signal="weights_critical", two_sided=True, gap_gate=6.0,
                                      isolation_patience=3, isolation_window=5)
        server.evidence = EvidenceTracker(0.7, 1.5, patience=3, window=5)
        ev = server.evidence
        ev.evidence, ev.streak, ev.recent = {0: -1.2, 1: -0.4}, {0: 1, 1: 0}, {0: [True], 1: [False]}
        server.handover_to, server.second, server.second_evidence = to, None, None
        server.global_rule, server.rewind, server.rewind_agree = "arc_nnm_tm", "trunk_root", False
        server.exclusion_streak = {}
        server._hand_over()
        kept = server.evidence.evidence[0] == -1.2
        assert kept == (to in ("union", "plus_keep"))
        assert (server.second_evidence is not None) == (to == "union")
        assert server.rewind == ("none" if to == "plus" else "trunk_root")
        assert server.global_rule == ("arc_nnm_tm" if to == "union" else "sccf")
        assert server.screen.signal == ("weights_critical" if to == "union" else "root_head")
