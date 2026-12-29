from __future__ import annotations

import json
import subprocess
import sys

import pytest

from sim.analysis.convergence import (
    CONVERGENCE_EVIDENCE_SCHEMA,
    ConvergenceError,
    ConvergencePlan,
    evaluate_convergence,
    read_convergence_evidence,
    replay_convergence_evidence,
    run_convergence,
    verify_convergence_evidence,
    write_convergence_evidence,
)


def _plan(**overrides):
    value = {
        "schema_version": "oel.numerical_convergence_plan.v1",
        "study_id": "thermal-refinement",
        "parameter": "dt_s",
        "direction": "decreasing",
        "levels": [
            {"label": "coarse", "value": 2.0},
            {"label": "medium", "value": 1.0},
            {"label": "fine", "value": 0.5},
        ],
        "metrics": [
            {"name": "peak_temperature_k", "units": "K", "absolute_tolerance": 0.05},
            {"name": "accepted", "units": "unitless", "kind": "discrete"},
        ],
        "decision_fields": ["accepted"],
    }
    value.update(overrides)
    return ConvergencePlan.from_mapping(value)


def _runner(level):
    h = level["value"]
    return {
        "metrics": {
            "peak_temperature_k": {"value": 300.0 + h * h * 0.01, "units": "K"},
            "accepted": True,
        },
        "decision": {"accepted": True},
        "events": [{"id": "start"}, {"id": "complete"}],
        "effective_resolution": h,
    }


def test_convergence_reports_stability_and_observed_order() -> None:
    result = run_convergence(_plan(), _runner)
    assert result.passed
    assert result.disposition == "converged"
    assert result.metrics["peak_temperature_k"]["maximum_absolute_delta"] == pytest.approx(0.03)
    assert result.metrics["peak_temperature_k"]["convergence_order"] == pytest.approx(2.0)
    assert result.pairs[-1]["event_sequence_equal"]


def test_decision_change_prevents_convergence() -> None:
    def runner(level):
        result = _runner(level)
        result["decision"] = {"accepted": level["value"] > 0.5}
        result["metrics"]["accepted"] = result["decision"]["accepted"]
        return result

    result = evaluate_convergence(_plan(), runner)
    assert not result.passed
    assert result.disposition == "decision_changed"
    assert result.pairs[-1]["reason"] == "decision_changed"


def test_missing_metric_is_incomplete_and_never_zero() -> None:
    def runner(level):
        result = _runner(level)
        if level["label"] == "fine":
            result["metrics"]["peak_temperature_k"] = {
                "available": False,
                "reason": "thermal_disabled",
                "units": "K",
            }
        return result

    result = run_convergence(_plan(), runner)
    assert not result.passed
    assert result.disposition == "incomplete"
    metric = result.pairs[-1]["metrics"][0]
    assert metric["status"] == "missing"
    assert metric["fine"]["value"] is None


@pytest.mark.parametrize("change", ["failed", "solver", "discrete"])
def test_observed_order_requires_comparable_successful_levels(change):
    plan = _plan()
    rows = [_runner(level.to_mapping()) for level in plan.levels]
    if change == "failed":
        rows[1]["status"] = "failed"
    elif change == "solver":
        rows[1]["metadata"] = {"solver_owner": "different"}
    else:
        rows[1]["metrics"]["accepted"] = False
    result = evaluate_convergence(plan, rows)
    assert not result.passed
    assert result.metrics["peak_temperature_k"]["convergence_order"] is None


def test_optional_missing_metric_is_neither_a_failure_of_the_plan_nor_a_passed_measurement():
    plan = _plan(metrics=[
        {"name": "accepted", "kind": "discrete"},
        {"name": "unreported", "required": False},
    ])
    result = run_convergence(plan, _runner)
    assert result.passed
    assert result.metrics["unreported"]["passed_pair_count"] == 0
    assert result.metrics["unreported"]["missing_pair_count"] == 2


def test_checkpoint_resume_reuses_completed_levels(tmp_path) -> None:
    calls = []

    def failing_runner(level):
        calls.append(level["label"])
        if level["label"] == "fine":
            raise RuntimeError("temporary solver interruption")
        return _runner(level)

    checkpoint = tmp_path / "checkpoint.json"
    partial = run_convergence(_plan(), failing_runner, checkpoint_path=checkpoint)
    assert partial.disposition == "incomplete"
    assert checkpoint.is_file()
    first_calls = list(calls)

    def resumed_runner(level):
        calls.append(level["label"])
        return _runner(level)

    resumed = run_convergence(_plan(), resumed_runner, resume_from=checkpoint)
    assert resumed.passed
    assert calls[:2] == first_calls[:2]
    assert calls[-1] == "fine"


def test_evidence_round_trip_and_replay(tmp_path) -> None:
    result = run_convergence(_plan(), _runner)
    evidence = tmp_path / "convergence.json"
    write_convergence_evidence(result, evidence)
    retained = read_convergence_evidence(evidence)
    assert retained["schema_version"] == CONVERGENCE_EVIDENCE_SCHEMA
    assert verify_convergence_evidence(evidence)["status"] == "verified"
    replay = replay_convergence_evidence(evidence, _runner)
    assert replay["matched"]

    changed = json.loads(evidence.read_text())
    changed["records"][2]["metrics"]["peak_temperature_k"]["value"] = 999.0
    evidence.write_text(json.dumps(changed))
    with pytest.raises(ConvergenceError):
        verify_convergence_evidence(evidence)


def test_plan_rejects_nonmonotonic_declared_direction() -> None:
    with pytest.raises(ConvergenceError, match="strictly decrease"):
        _plan(levels=[{"label": "a", "value": 1.0}, {"label": "b", "value": 2.0}])


def test_read_only_cli_validates_plan(tmp_path) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_plan().to_mapping()))
    completed = subprocess.run(
        [sys.executable, "-m", "sim.convergence", "validate", str(plan_path)],
        cwd=__import__("pathlib").Path(__file__).resolve().parents[2],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["status"] == "valid"
