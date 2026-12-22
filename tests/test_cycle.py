"""Cycle (2026-12-22): rounds in which the screen may isolate, quiet rounds in which it may not, then every
isolated client comes back and the evidence restarts."""
import pytest

from test_screen_fixes import _cfg

BASE = {"plus.gap_gate": 0, "plus.isolation_patience": 1, "run.rounds": 7, "plus.cycle_defend": 2,
        "plus.cycle_quiet": 2}


def _diag(tmp_path, **over):
    from rfl.experiment.runner import run_experiment
    return {x["round"]: x for x in run_experiment(_cfg(tmp_path, **BASE, **over))["diagnostics"]}


def test_quiet_rounds_still_screen_but_isolate_nobody_new(tmp_path):
    d = _diag(tmp_path)
    assert [d[r]["cycle"]["quiet"] for r in range(1, 8)] == [False, False, True, True, False, False, True]
    assert [r for r in range(1, 8) if d[r]["cycle"]["readmit"]] == [5]
    assert d[2]["isolated"], "the two sign flippers should be isolated in the first screened rounds"
    for r in (3, 4):                         # quiet: scored and possibly left out, but no new isolation
        assert d[r]["z"] and d[r]["isolated"] == d[2]["isolated"]
        assert set(d[r]["left_out"]) <= set(d[r]["z"])
        assert set(d[r]["isolated"]) <= set(d[r]["excluded"])
    n = len(d[5]["groups"])
    assert set(d[5]["z"]) == set(range(n))   # round 5: everyone back and scored again
    for c, e in d[5]["evidence"].items():   # the evidence restarted: one round's worth, 0.3 z
        assert abs(e) == pytest.approx(0.3 * abs(d[5]["z"][c]), abs=1e-6)


def test_quiet_rounds_off_score_nobody(tmp_path):
    d = _diag(tmp_path, **{"plus.cycle_quiet_mode": "off"})
    for r in (3, 4, 7):
        assert d[r]["z"] == {} and d[r]["left_out"] == [] and d[r]["isolated"] == d[r - 1]["isolated"]


def test_no_cycle_is_unchanged(tmp_path):
    from rfl.experiment.runner import run_experiment
    over = {"plus.gap_gate": 0, "plus.isolation_patience": 1, "run.rounds": 7}
    plain = run_experiment(_cfg(tmp_path / "a", **over))
    explicit = run_experiment(_cfg(tmp_path / "b", **over, **{"plus.cycle_defend": 0, "plus.cycle_quiet": 0}))
    for p, e in zip(plain["diagnostics"], explicit["diagnostics"], strict=True):
        assert p["isolated"] == e["isolated"] and p["z"] == e["z"] and "cycle" not in e
    assert plain["history"][-1]["pooled_acc"] == explicit["history"][-1]["pooled_acc"]


@pytest.mark.parametrize("over", [{"plus.cycle_defend": 5},
                                  {"plus.cycle_defend": 5, "plus.cycle_quiet": 10,
                                   "plus.cycle_quiet_mode": "never"},
                                  {"plus.cycle_defend": 5, "plus.cycle_quiet": 10, "plus.handover_round": 10},
                                  {"plus.cycle_defend": 5, "plus.cycle_quiet": 10, "plus.readmit": True}])
def test_cycle_options_are_checked(tmp_path, over):
    from rfl.experiment.runner import run_experiment
    with pytest.raises(ValueError):
        run_experiment(_cfg(tmp_path, **over))
