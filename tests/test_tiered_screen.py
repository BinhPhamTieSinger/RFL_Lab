"""Tiered screen (2026-12-21): isolation for good only on both signals' own evidence, the union evidence leaving
clients out round by round, and the kept updates clipped to their median norm."""
import pytest

from test_screen_fixes import _cfg

TIERED = {"plus.permanent": "both", "plus.transient_cut": 0.75, "plus.clip_median": True, "plus.gap_gate": 0,
          "plus.isolation_patience": 1, "run.rounds": 5, "plus.rewind": "trunk_root"}


def test_tiered_screen_isolates_only_on_both_signals_and_leaves_out_on_union_evidence(tmp_path):
    from rfl.experiment.runner import run_experiment
    result = run_experiment(_cfg(tmp_path, **TIERED))
    seen_isolated: set = set()
    for d in result["diagnostics"]:
        sig = d["evidence_signals"]
        assert set(sig) == {"weights", "critical"}
        new = set(d["isolated"]) - seen_isolated
        for c in new:   # each newly isolated client is below the cut on both signals' own evidence
            assert all(sig[name][str(c)] < -1.5 if str(c) in sig[name] else sig[name][c] < -1.5
                       for name in sig)
        expected = {int(c) for c, e in d["evidence"].items() if e < -0.75 and int(c) not in d["isolated"]}
        assert expected <= set(d["left_out"])
        seen_isolated |= set(d["isolated"])
    assert seen_isolated, "the two sign flippers should be isolated on both signals"


def test_default_screen_is_unchanged(tmp_path):
    """permanent 'union', no transient cut and no clipping reproduce the earlier run exactly."""
    from rfl.experiment.runner import run_experiment
    over = {"plus.gap_gate": 0, "plus.isolation_patience": 1}
    plain = run_experiment(_cfg(tmp_path / "a", **over))
    explicit = run_experiment(_cfg(tmp_path / "b", **over, **{"plus.permanent": "union", "plus.transient_cut": 0.0,
                                                               "plus.clip_median": False}))
    for p, e in zip(plain["diagnostics"], explicit["diagnostics"], strict=True):
        assert p["isolated"] == e["isolated"] and p["z"] == e["z"] and "evidence_signals" not in e
    assert plain["history"][-1]["pooled_acc"] == explicit["history"][-1]["pooled_acc"]


@pytest.mark.parametrize("over", [{"plus.permanent": "both", "plus.signal": "weights"},
                                  {"plus.permanent": "both", "plus.readmit": True},
                                  {"plus.permanent": "first"},
                                  {"plus.transient_cut": -1.0}])
def test_tiered_options_are_checked(tmp_path, over):
    from rfl.experiment.runner import run_experiment
    with pytest.raises(ValueError):
        run_experiment(_cfg(tmp_path, **over))
