"""Unchanged answers alone cannot establish numerical convergence."""

import json
from copy import deepcopy

import pytest

from sim.analysis.convergence import ConvergenceError, evaluate_convergence, run_convergence
from sim.study import main
from sim.tests.test_convergence import _plan, _runner


def _records(plan):
    return [_runner(level.to_mapping()) for level in plan.levels]


@pytest.mark.parametrize("change", ["omitted", "unchanged", "incompatible", "missing_decision", "missing_timestamp"])
def test_insufficient_solver_evidence(change):
    plan = _plan()
    rows = _records(plan)
    if change == "omitted":
        rows[1].pop("effective_resolution")
    elif change == "unchanged":
        for row in rows:
            row["effective_resolution"] = {"effective_step_s": 1}
    elif change == "incompatible":
        rows[1]["metadata"] = {"solver_owner": "other"}
    elif change == "missing_decision":
        for row in rows:
            row["decision"] = {}
    else:
        rows[1]["events"][0]["time_s"] = 1
    result = evaluate_convergence(plan, rows)
    assert not result.passed and result.disposition == "incomplete"


def test_earlier_decision_change_cannot_be_hidden_by_tail():
    plan = _plan(levels=[{"value": 4 / 2**i} for i in range(4)])
    rows = _records(plan)
    rows[0]["decision"]["accepted"] = False
    assert evaluate_convergence(plan, rows).disposition == "decision_changed"
    rows[0]["decision"]["accepted"] = True
    del rows[0]["metrics"]["accepted"]
    assert evaluate_convergence(plan, rows).disposition == "incomplete"


def test_two_levels_only_report_a_difference():
    plan = _plan(levels=[{"value": 1}, {"value": 0.5}])
    result = evaluate_convergence(plan, _records(plan))
    assert not result.passed and result.disposition == "unresolved"


def test_event_time_changes_and_decision_margin():
    plan = _plan(metrics=[dict(name="trip", kind="event", units="s", atol=1.0, limit=9.95)])
    rows = _records(plan)
    for row, time in zip(rows, [10.1, 9.9, 10.0], strict=True):
        row["metrics"] = {"trip": time}
        row["events"] = [dict(id="trip", time_s=time, phase="coast", object_id="payload")]
    result = evaluate_convergence(plan, rows)
    assert result.metrics["trip"]["trend"] == "oscillating"
    assert result.pairs[1]["event_time_changes"][0]["delta_s"] == pytest.approx(0.1)
    assert result.pairs[1]["metrics"][0]["margin_spanned"]
    assert not result.passed


def test_resume_verifies_in_memory_evidence_and_plan():
    plan = _plan()
    retained = run_convergence(plan, _runner).to_mapping()
    damaged = deepcopy(retained)
    damaged["records"][1]["metrics"]["accepted"] = False
    with pytest.raises(ConvergenceError, match="digest"):
        run_convergence(plan, _runner, resume_from=damaged)
    with pytest.raises(ConvergenceError, match="plan digest"):
        run_convergence(_plan(base_problem={"case": "different"}), _runner, resume_from=retained)


def test_study_convergence_command(tmp_path, capsys):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(_plan().to_mapping()))
    assert main(["convergence", "validate", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "valid"
