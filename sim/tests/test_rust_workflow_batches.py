"""Compare Python and native execution for trajectory targeting and exact scheduling."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from sim.analysis.mission_scheduling import solve_mission_schedule
from sim.analysis.trajectory_targeting import (
    TrajectoryTargetingError,
    finite_difference_jacobian,
    solve_trajectory_target,
)

native = pytest.importorskip("oel_rust_orbit")


def _native_spy(monkeypatch, name):
    spy = Mock(wraps=getattr(native, name))
    monkeypatch.setattr(native, name, spy)
    return spy


@pytest.mark.parametrize("delivery", [False, True])
@pytest.mark.parametrize("minimum", [0, 1, 2])
def test_exact_schedule_native_matches_python_evidence(delivery: bool, minimum: int, monkeypatch) -> None:
    path = Path(__file__).resolve().parents[2] / "examples/mission_scheduling/public_two_asset_collection_problem.json"
    problem = json.loads(path.read_text(encoding="utf-8"))
    problem["require_observation_delivery_by_horizon"] = delivery
    problem["minimum_selected_observations"] = minimum
    search = _native_spy(monkeypatch, "mission_schedule_search")
    python = solve_mission_schedule(problem, numeric_backend="python")
    search.assert_not_called()
    rust = solve_mission_schedule(problem, numeric_backend="rust")
    search.assert_called_once()
    assert rust.selected_opportunity_ids == python.selected_opportunity_ids
    assert rust.feasible_subset_count == python.feasible_subset_count
    assert rust.evaluated_subset_count == python.evaluated_subset_count
    assert rust.schedule_semantic_sha256 == python.schedule_semantic_sha256


@pytest.mark.parametrize(
    "b_value,winner",
    [
        (9.125, ("A-DL-GS1", "Z-OBS-A")),
        (9.25, ("A-DL-GS1", "Z-OBS-A")),
        (9.375, ("B-DL-GS1-CONTENDED", "B-OBS-1")),
    ],
)
def test_native_schedule_matches_fractional_objective_and_tie_semantics(b_value, winner, monkeypatch) -> None:
    path = Path(__file__).resolve().parents[2] / "examples/mission_scheduling/public_two_asset_collection_problem.json"
    problem = json.loads(path.read_text(encoding="utf-8"))
    # Remove the alternate downlink. Both observations require the same
    # station at overlapping times, so only one can be delivered.
    problem["opportunities"] = problem["opportunities"][:4]
    problem["minimum_selected_observations"] = 1
    # Sorted ID order gives B mask 0b0110 and A mask 0b1001. A wins a tie
    # lexicographically even though B is the first feasible subset visited.
    problem["opportunities"][0].update(objective_value=9.25, opportunity_id="Z-OBS-A")
    problem["opportunities"][2]["objective_value"] = b_value
    search = _native_spy(monkeypatch, "mission_schedule_search")
    expected = solve_mission_schedule(problem, numeric_backend="python")
    search.assert_not_called()
    actual = solve_mission_schedule(problem, numeric_backend="rust")
    search.assert_called_once()
    assert actual.feasible_subset_count == expected.feasible_subset_count == 2
    assert actual.selected_opportunity_ids == expected.selected_opportunity_ids == winner
    assert actual.objective_value == expected.objective_value == max(9.25, b_value)
    assert actual.schedule_semantic_sha256 == expected.schedule_semantic_sha256


def _targeting_problem() -> dict:
    return {
        "schema_version": "oel.trajectory_targeting_problem.v1",
        "name": "native_jacobian_parity",
        "initial_state_eci_km_km_s": [7000.0, 0.0, 0.0, 0.0, 7.546053290107542, 0.0],
        "propagation": {"step_s": 10.0, "integrator": "rk4"},
        "segments": [
            {"type": "coast", "name": "before", "duration_s": 120.0},
            {"type": "impulsive_burn", "name": "burn", "frame": "ric", "delta_v_m_s": [0.0, 0.0, 0.0]},
            {"type": "coast", "name": "after", "duration_s": 180.0},
        ],
        "variables": [
            {"name": "in_track", "segment": "burn", "field": "delta_v_i_m_s",
             "initial": 0.0, "perturbation": 0.1},
        ],
        "constraints": [
            {"name": "vy", "quantity": "velocity_y_km_s", "target": 7.15, "tolerance": 0.0001},
        ],
    }


def test_native_targeting_jacobian_and_solver_retain_candidate_order_and_receipts(monkeypatch) -> None:
    problem = _targeting_problem()
    rollouts = _native_spy(monkeypatch, "targeting_rollouts_bytes")
    python_jacobian, python_accounting = finite_difference_jacobian(problem, [0.0], numeric_backend="python")
    rollouts.assert_not_called()
    rust_jacobian, rust_accounting = finite_difference_jacobian(problem, [0.0], numeric_backend="rust")
    rollouts.assert_called_once()
    np.testing.assert_allclose(rust_jacobian, python_jacobian, rtol=0.0, atol=1.0e-10)
    assert rust_accounting == python_accounting
    python = solve_trajectory_target(problem, numeric_backend="python")
    rust = solve_trajectory_target(problem, numeric_backend="rust")
    assert python["numeric_backend"] == "python"
    assert rust["numeric_backend"] == "rust"
    assert rust["status"] == python["status"] == "converged"
    assert rust["decision_values"] == python["decision_values"]
    assert rust["convergence_history"] == python["convergence_history"]
    assert rust["resources"] == python["resources"]


def _elapsed_event_problem(integrator):
    problem = _targeting_problem()
    problem["segments"][0] = {
        "type": "coast", "name": "before",
        "stop": {"quantity": "elapsed_time_s", "target": 120.0,
                 "direction": "increasing", "max_duration_s": 200.0},
    }
    problem["propagation"]["integrator"] = integrator
    return problem


@pytest.mark.parametrize("integrator", ["rk4", "dopri5", "rkf78", "adaptive"])
@pytest.mark.parametrize(("target_s", "expected_steps"), [(120.0, 60), (119.9, 110)])
def test_native_targeting_retains_elapsed_event_jacobian_and_accounting(
    monkeypatch, integrator, target_s, expected_steps,
) -> None:
    problem = _elapsed_event_problem(integrator)
    problem["segments"][0]["stop"]["target"] = target_s
    history = _native_spy(monkeypatch, "orbit_zonal_history_bytes")
    rollouts = _native_spy(monkeypatch, "targeting_rollouts_bytes")
    rkf78 = _native_spy(monkeypatch, "rkf78_zonal_step_eci")
    dopri5 = _native_spy(monkeypatch, "dopri5_force_plan_eci")
    # Newer wheels keep the force plan in a native context. Observe its
    # adaptive method too, forwarding the original arguments to Rust.
    methods = []
    if hasattr(native, "ONPForceContext"):
        adaptive = native.ONPForceContext.adaptive

        def record_step(ctx, state, t_s, dt_s, command, atol, rtol, h_init, method, stage_callback):
            methods.append(method)
            return adaptive(ctx, state, t_s, dt_s, command, atol, rtol, h_init, method, stage_callback)

        monkeypatch.setattr(native.ONPForceContext, "adaptive", record_step)

    expected, expected_accounting = finite_difference_jacobian(problem, [0.0], numeric_backend="python")
    assert not methods
    for spy in (history, rollouts, rkf78, dopri5):
        spy.assert_not_called()
    actual, actual_accounting = finite_difference_jacobian(problem, [0.0], numeric_backend="rust")
    np.testing.assert_array_equal(actual, expected)
    # Both trials take 12 samples before the burn and 18 after. The 120 s
    # sample is exact. Only the 119.9 s event needs 24 bisections to 1 us
    # and a final midpoint per trial. Speculative samples are excluded.
    assert actual_accounting == expected_accounting == {
        "trajectory_evaluations": 2, "propagation_steps": expected_steps, "effective_perturbations": [0.1],
    }
    steps = actual_accounting["propagation_steps"]
    rollouts.assert_not_called()
    assert history.called == (integrator == "rk4")
    assert rkf78.call_count == (steps if integrator in {"rkf78", "adaptive"} else 0)
    assert all(method == "dopri5" for method in methods)
    assert dopri5.call_count + len(methods) == (steps if integrator == "dopri5" else 0)


def test_native_dopri5_event_jacobian_requires_adaptive_kernel(monkeypatch) -> None:
    problem = _elapsed_event_problem("dopri5")
    monkeypatch.setattr(native, "dopri5_force_plan_eci", None)
    with pytest.raises(TrajectoryTargetingError, match="targeting Jacobian evaluation.*dopri5_force_plan_eci"):
        finite_difference_jacobian(problem, [0.0], numeric_backend="rust")


@pytest.mark.parametrize("forces", [[], ["j2"], ["j4", "j2", "j3"]])
def test_zonal_targeting_fixed_and_event_trials_preserve_reference(forces):
    from sim.analysis.trajectory_targeting import execute_trajectory

    problem = _targeting_problem()
    problem["propagation"]["force_model"] = forces
    reference, reference_counts = finite_difference_jacobian(problem, [0.0], numeric_backend="python")
    actual, counts = finite_difference_jacobian(problem, [0.0], numeric_backend="rust")
    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=2e-9)
    assert counts == reference_counts
    problem["initial_state_eci_km_km_s"][4] += 0.25
    problem["segments"][-1] = {
        "type": "coast", "name": "after", "stop": {
            "quantity": "radial_velocity_km_s", "target": 0.0, "direction": "decreasing",
            "minimum_elapsed_s": 60.0, "max_duration_s": 4500.0,
        },
    }
    reference = execute_trajectory(problem, [0.1], numeric_backend="python")
    actual = execute_trajectory(problem, [0.1], numeric_backend="rust")
    np.testing.assert_allclose(actual["final_state_eci_km_km_s"], reference["final_state_eci_km_km_s"],
                               rtol=0.0, atol=1e-10)
    assert actual["resources"] == reference["resources"]
    assert actual["segments"][-1]["stop_event"] == reference["segments"][-1]["stop_event"]
    reference, reference_counts = finite_difference_jacobian(problem, [0.0], numeric_backend="python")
    actual, counts = finite_difference_jacobian(problem, [0.0], numeric_backend="rust")
    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=2e-9)
    assert counts == reference_counts


@pytest.mark.parametrize("quantity,target", [("elapsed_time_s", 1000.0), ("true_anomaly_deg", 90.0)])
def test_native_event_miss_preserves_failure_receipt(quantity, target):
    from sim.analysis.trajectory_targeting import MissedEventError, execute_trajectory

    problem = _targeting_problem()
    problem["segments"][0] = {"type": "coast", "name": "before", "stop": {
        "quantity": quantity, "target": target, "direction": "increasing", "max_duration_s": 1.0,
    }}
    receipts = []
    for backend in ("python", "rust"):
        with pytest.raises(MissedEventError) as caught:
            execute_trajectory(problem, numeric_backend=backend)
        receipts.append(caught.value.receipt)
    assert receipts[0] == receipts[1]


def test_native_angular_wrap_and_refinement_failure_receipts():
    from sim.analysis.trajectory_targeting import EventRefinementError, execute_trajectory

    problem = _targeting_problem()
    problem["segments"][0] = {"type": "coast", "name": "before", "stop": {
        "quantity": "true_anomaly_deg", "target": 15.0, "direction": "increasing",
        "minimum_elapsed_s": 5500.0, "max_duration_s": 6500.0,
    }}
    reference = execute_trajectory(problem, numeric_backend="python")
    actual = execute_trajectory(problem, numeric_backend="rust")
    assert reference["numeric_backend"] == "python"
    assert actual == {**reference, "numeric_backend": "rust"}
    problem["propagation"].update(event_max_iterations=1, event_time_tolerance_s=1e-12, event_value_tolerance=1e-12)
    receipts = []
    for backend in ("python", "rust"):
        with pytest.raises(EventRefinementError) as caught:
            execute_trajectory(problem, numeric_backend=backend)
        receipts.append(caught.value.receipt)
    assert receipts[0] == receipts[1]
