from __future__ import annotations

import json

import pytest

from sim.analysis.aero_search import (
    AeroMissionSearchProblem,
    AeroSearchError,
    read_evidence,
    replay_evidence,
    run_search,
    write_evidence,
)
from sim.analysis.vehicle_definition import default_vehicle_definition


def _problem(**extra):
    value = {
        "schema_version": "oel.aero_mission_search.v1",
        "name": "fixture",
        "candidate_base": {"maneuver": {"bank_deg": 0.0}},
        "variables": [
            {
                "name": "bank",
                "path": "maneuver.bank_deg",
                "initial": 20.0,
                "lower": 0.0,
                "upper": 40.0,
                "values": [0.0, 20.0, 40.0],
            }
        ],
        "objective": {"quantity": "fuel_kg", "sense": "minimize"},
        "constraints": [{"quantity": "plane_error_deg", "upper": 1.0}],
        "evaluation_budget": 8,
        "holdout_cases": [{"name": "dense", "overrides": {"density_scale": 1.2}}],
        "holdout_top_k": 1,
    }
    value.update(extra)
    return value


def test_search_is_bounded_and_retains_infeasible_candidates(tmp_path):
    calls = []

    def runner(candidate):
        calls.append(candidate)
        bank = candidate["maneuver"]["bank_deg"]
        return {
            "summary": {"fuel_kg": 10.0 + bank / 10.0, "plane_error_deg": abs(bank - 20.0) / 20.0},
            "samples": [{"time_s": 0.0, "bank_deg": bank}],
        }

    result = run_search(_problem(), runner, holdout_runner=lambda c, o: runner(c))
    assert len(calls) == 4
    assert result["feasible_count"] == 3
    assert result["best"]["variables"] == {"bank": 0.0}
    assert result["holdouts"][0]["name"] == "dense"
    receipt = write_evidence(result, tmp_path)
    packet = read_evidence(tmp_path / "aero_mission_search.json")
    assert receipt["evidence_sha256"] == packet["evidence_sha256"]
    assert replay_evidence(tmp_path / "aero_mission_search.json", runner)["matched"]


def test_runner_error_is_reviewable_and_no_feasible_result():
    def runner(candidate):
        raise RuntimeError("atmosphere out of model domain")

    result = run_search(_problem(), runner)
    assert result["best"] is None
    assert result["search_disposition"] == "no_feasible_candidate"
    assert "runner_error" in result["evaluations"][0]["violations"][0]


def test_digest_rejects_edited_packet(tmp_path):
    result = run_search(_problem(), lambda c: {"summary": {"fuel_kg": 1.0, "plane_error_deg": 0.0}})
    write_evidence(result, tmp_path)
    path = tmp_path / "aero_mission_search.json"
    value = json.loads(path.read_text())
    value["evaluations"][0]["objective_value"] = 99.0
    path.write_text(json.dumps(value))
    with pytest.raises(AeroSearchError, match="digest"):
        read_evidence(path)


def test_invalid_problem_rejected():
    with pytest.raises(AeroSearchError, match="schema_version"):
        AeroMissionSearchProblem.from_mapping({"schema_version": "wrong"})


def test_budget_keeps_all_variable_keys_and_partial_recovery_can_be_ranked():
    problem = _problem(
        variables=[
            {
                "name": "bank",
                "path": "maneuver.bank_deg",
                "initial": 20.0,
                "lower": 0.0,
                "upper": 40.0,
                "values": [0.0, 20.0, 40.0],
            },
            {
                "name": "alpha",
                "path": "maneuver.alpha_deg",
                "initial": 40.0,
                "lower": 30.0,
                "upper": 50.0,
                "values": [30.0, 40.0, 50.0],
            },
        ],
        evaluation_budget=2,
        require_runner_feasible=False,
    )

    def runner(candidate):
        return {
            "summary": {
                "feasible": False,
                "plane_change_deg": candidate["maneuver"]["bank_deg"],
                "fuel_kg": 5.0,
                "plane_error_deg": 0.0,
            }
        }

    result = run_search(problem, runner)
    assert len(result["evaluations"]) == 2
    assert all(set(x["variables"]) == {"bank", "alpha"} for x in result["evaluations"])
    assert result["search_disposition"] == "partial_recovery_candidate_found"
    assert result["best"]["runner_feasible"] is False


@pytest.mark.parametrize("require_feasible", [True, False])
def test_holdouts_share_candidate_feasibility_policy(require_feasible):
    def holdout(candidate, overrides):
        return {"summary": {"plane_error_deg": 0.0, "feasible": False, "violations": "orbit"}}

    result = run_search(
        _problem(require_runner_feasible=require_feasible),
        lambda candidate: {"fuel_kg": 1.0, "plane_error_deg": 0.0},
        holdout_runner=holdout,
    )
    (record,) = result["holdouts"]
    assert record["runner_feasible"] is False
    assert record["partial_recovery"] is True
    assert record["feasible"] is (not require_feasible)
    assert record["violations"] == (["runner: orbit"] if require_feasible else [])
    assert result["best"]["feasible"] is True


def test_holdout_rejects_non_boolean_flag_and_keeps_constraint_failures():
    problem = _problem(
        require_runner_feasible=False,
        holdout_cases=[
            {"name": "invalid", "overrides": {"flag": "false"}},
            {"name": "outside", "overrides": {"flag": False}},
        ],
    )
    result = run_search(
        problem,
        lambda candidate: {"fuel_kg": 1.0, "plane_error_deg": 0.0},
        holdout_runner=lambda candidate, overrides: {"plane_error_deg": 2.0, "feasible": overrides["flag"]},
    )
    invalid, outside = result["holdouts"]
    assert not invalid["feasible"] and "must be boolean" in invalid["violations"][0]
    assert "above" in invalid["violations"][1]
    assert not outside["feasible"] and "above" in outside["violations"][0]


@pytest.mark.parametrize(
    ("actual", "reason"),
    [
        ({}, "missing"),
        ({"fuel_kg": None}, "invalid"),
        ({"fuel_kg": True}, "invalid"),
    ],
)
def test_replay_reports_unavailable_metrics(tmp_path, actual, reason):
    result = run_search(_problem(), lambda candidate: {"fuel_kg": 1.0, "plane_error_deg": 0.0})
    receipt = write_evidence(result, tmp_path)
    replay = replay_evidence(receipt["path"], lambda candidate: {"summary": actual})
    assert replay["matched"] is False
    assert replay["mismatches"]["fuel_kg"]["reason"] == reason
    assert replay["mismatches"]["plane_error_deg"]["reason"] == "missing"


def test_replay_checks_nested_metrics_and_runner_disposition(tmp_path):
    problem = _problem(objective={"quantity": "cost.fuel_kg"})
    expected = {"cost": {"fuel_kg": 1.0}, "plane_error_deg": 0.0, "feasible": True}
    receipt = write_evidence(run_search(problem, lambda candidate: expected), tmp_path)
    replay = replay_evidence(receipt["path"], lambda candidate: dict(expected, cost={}, feasible=False))
    assert not replay["matched"]
    assert set(replay["mismatches"]) == {"cost.fuel_kg", "feasible"}
    close = dict(expected, cost={"fuel_kg": 1.0 + 1e-10})
    assert replay_evidence(receipt["path"], lambda candidate: close)["matched"]


def test_replay_preserves_partial_recovery_and_checks_numeric_strings(tmp_path):
    problem = _problem(require_runner_feasible=False, objective={"quantity": "/cost/fuel_kg"})
    expected = {"cost": {"fuel_kg": "2.5"}, "plane_error_deg": "0", "feasible": False}
    receipt = write_evidence(run_search(problem, lambda candidate: expected), tmp_path)
    replay = replay_evidence(receipt["path"], lambda candidate: {"plane_error_deg": 0})
    assert not replay["matched"]
    assert set(replay["mismatches"]) == {"cost.fuel_kg", "feasible"}
    assert replay_evidence(receipt["path"], lambda candidate: expected)["matched"]


def test_aero_search_facade_preserves_owner_identity():
    from sim import analysis

    assert analysis.AeroMissionSearchProblem is AeroMissionSearchProblem
    assert analysis.AeroSearchError is AeroSearchError
    assert analysis.run_aero_mission_search is run_search
    assert analysis.write_aero_search_evidence is write_evidence
    assert analysis.read_aero_search_evidence is read_evidence
    assert analysis.replay_aero_search_evidence is replay_evidence


def test_holdout_may_disable_a_previously_available_thermal_metric():
    problem = _problem(
        constraints=[{"quantity": "peak_temp_k", "upper": 400.0}],
        holdout_cases=[{"name": "unmodeled", "overrides": {"thermal": False}}],
    )
    result = run_search(problem, lambda _: {"fuel_kg": 1, "peak_temp_k": 350},
                        holdout_runner=lambda *_: {"peak_temp_k": 0.0})
    assert result["best"]["feasible"]
    assert not result["holdouts"][0]["feasible"]
    assert result["holdouts"][0]["metric_availability"]["peak_temp_k"]["status"] == "disabled"


def test_search_holdout_and_replay_bind_vehicle_definition_identity(tmp_path):
    vehicle = default_vehicle_definition().to_mapping()
    problem = _problem(candidate_base={"maneuver": {"bank_deg": 0.0}, "vehicle": vehicle})
    digest = default_vehicle_definition().content_sha256

    def runner(candidate):
        return {
            "summary": {"fuel_kg": 1.0, "plane_error_deg": 0.0},
            "vehicle_definition_sha256": digest,
        }

    result = run_search(problem, runner, holdout_runner=lambda candidate, overrides: runner(candidate))
    assert result["best"]["vehicle_id"] == vehicle["vehicle_id"]
    assert result["best"]["vehicle_definition_sha256"] == digest
    assert result["holdouts"][0]["vehicle_definition_sha256"] == digest
    receipt = write_evidence(result, tmp_path)
    replay = replay_evidence(receipt["path"], runner)
    assert replay["matched"]


def test_relaxed_search_ranks_completed_plane_shortfall_only():
    def runner(candidate):
        return {
            "status": "completed", "feasible": False,
            "violations": "plane" if candidate["maneuver"]["bank_deg"] == 20 else "orbit,plane",
            "fuel_kg": 10, "plane_change_deg": 0.35, "peak_load_g": 1.2,
        }

    result = run_search(_problem(
        require_runner_feasible=False,
        objective={"quantity": "plane_change_deg", "sense": "maximize"},
        constraints=[{"quantity": "peak_load_g", "upper": 5}],
    ), runner)
    assert result["feasible_count"] == 1
    assert result["search_disposition"] == "partial_recovery_candidate_found"
    assert result["best"]["variables"] == {"bank": 20}


def test_replay_rejects_disabled_metric_with_unchanged_numeric_placeholder(tmp_path):
    summary = {"plane_error_deg": 0, "fuel_kg": 1}
    receipt = write_evidence(run_search(_problem(), lambda _: summary), tmp_path)
    disabled = dict(summary, metric_availability={"plane_error_deg": {"status": "disabled"}})
    replay = replay_evidence(receipt["path"], lambda _: disabled)
    assert not replay["matched"]
    assert replay["mismatches"]["availability.plane_error_deg"]["reason"] == "availability_changed"


def test_replay_checks_declared_array_metric_and_wrapped_numeric_string(tmp_path):
    problem = _problem(objective={"quantity": "/cost/0/fuel_kg"})

    def summary(value):
        return {"cost": [{"fuel_kg": {"value": value, "status": "evaluated"}}], "plane_error_deg": 0}

    receipt = write_evidence(run_search(problem, lambda _: summary("1.0")), tmp_path)
    assert replay_evidence(receipt["path"], lambda _: summary(1))["matched"]
    replay = replay_evidence(receipt["path"], lambda _: summary("2.0"))
    assert not replay["matched"]
    assert replay["mismatches"]["cost.0.fuel_kg"] == {"expected": 1.0, "actual": 2.0}


@pytest.mark.parametrize("lower, upper", [(0.3, 0.9), (0.9, 0.9)])
def test_generated_grid_round_trips_through_evidence_replay(tmp_path, lower, upper):
    problem = _problem(variables=[{
        "name": "bank", "path": "maneuver.bank_deg", "initial": lower,
        "lower": lower, "upper": upper, "grid": 3,
    }])
    def runner(_):
        return {"plane_error_deg": 0, "fuel_kg": 1}

    result = run_search(problem, runner)
    values = [item["variables"]["bank"] for item in result["evaluations"]]
    assert min(values) == lower and max(values) == upper
    assert len(values) == len(set(values))
    receipt = write_evidence(result, tmp_path)
    assert replay_evidence(receipt["path"], runner)["matched"]


@pytest.mark.parametrize("alias", ["/maneuver/bank_deg", "maneuver", "maneuver.bank_deg.value"])
def test_search_rejects_overlapping_variables(alias):
    problem = _problem()
    problem["variables"].append(dict(problem["variables"][0], name="second", path=alias))
    with pytest.raises(AeroSearchError, match="overlap"):
        AeroMissionSearchProblem.from_mapping(problem)
