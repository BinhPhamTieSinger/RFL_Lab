"""Cycle (2026-12-22): screened rounds, quiet rounds with no screening, then every isolated client comes back."""
import pytest

from test_screen_fixes import _cfg

BASE = {"plus.gap_gate": 0, "plus.isolation_patience": 1, "run.rounds": 7}


def test_quiet_rounds_score_nobody_and_readmission_clears_isolation(tmp_path):
    from rfl.experiment.runner import run_experiment
    result = run_experiment(_cfg(tmp_path, **BASE, **{"plus.cycle_defend": 2, "plus.cycle_quiet": 2}))
    d = {x["round"]: x for x in result["diagnostics"]}
    assert [d[r]["cycle"]["quiet"] for r in range(1, 8)] == [False, False, True, True, False, False, True]
    assert [r for r in range(1, 8) if d[r]["cycle"]["readmit"]] == [5]
    for r in (3, 4, 7):                      # quiet: nobody scored, left out or newly isolated
        assert d[r]["z"] == {} and d[r]["left_out"] == []
        assert d[r]["isolated"] == d[r - 1]["isolated"]
    assert d[2]["isolated"], "the two sign flippers should be isolated in the first screened rounds"
    assert set(d[4]["isolated"]) <= set(d[4]["excluded"])   # isolated clients stay out through the quiet rounds
    assert set(d[5]["z"]) == set(range(len(d[5]["groups"])))   # round 5: everyone back and scored again


def test_readmission_at_the_quiet_rounds_lets_everyone_in_for_them(tmp_path):
    from rfl.experiment.runner import run_experiment
    result = run_experiment(_cfg(tmp_path, **BASE, **{"plus.cycle_defend": 2, "plus.cycle_quiet": 2,
                                                      "plus.cycle_readmit": "quiet"}))
    d = {x["round"]: x for x in result["diagnostics"]}
    assert [r for r in range(1, 8) if d[r]["cycle"]["readmit"]] == [3, 7]
    assert d[3]["isolated"] == [] and d[3]["excluded"] == [] and d[4]["excluded"] == []


def test_no_cycle_is_unchanged(tmp_path):
    from rfl.experiment.runner import run_experiment
    plain = run_experiment(_cfg(tmp_path / "a", **BASE))
    explicit = run_experiment(_cfg(tmp_path / "b", **BASE, **{"plus.cycle_defend": 0, "plus.cycle_quiet": 0}))
    for p, e in zip(plain["diagnostics"], explicit["diagnostics"], strict=True):
        assert p["isolated"] == e["isolated"] and p["z"] == e["z"] and "cycle" not in e
    assert plain["history"][-1]["pooled_acc"] == explicit["history"][-1]["pooled_acc"]


@pytest.mark.parametrize("over", [{"plus.cycle_defend": 5},
                                  {"plus.cycle_defend": 5, "plus.cycle_quiet": 10, "plus.cycle_readmit": "never"},
                                  {"plus.cycle_defend": 5, "plus.cycle_quiet": 10, "plus.handover_round": 10},
                                  {"plus.cycle_defend": 5, "plus.cycle_quiet": 10, "plus.readmit": True}])
def test_cycle_options_are_checked(tmp_path, over):
    from rfl.experiment.runner import run_experiment
    with pytest.raises(ValueError):
        run_experiment(_cfg(tmp_path, **over))
