"""Focused tests for the v1.6 tracking-network design owner."""

from __future__ import annotations

import numpy as np
import pytest

from sim.analysis.tracking_network import (
    NetworkConstraints,
    TrackingNetworkError,
    TrackingPass,
    compare_network_strategies,
    enumerate_feasible_schedules,
    generate_candidate_passes,
    geometry_timeline_rows,
    marginal_values,
    network_trade_rows,
    paired_confirmation,
    schedule_feasibility,
    search_tracking_network,
)


def _fixture_passes(count: int = 12) -> tuple[TrackingPass, ...]:
    axes = np.eye(3)
    stations = ("north", "east", "south")
    rows = []
    for index in range(count):
        axis = axes[index % 3]
        station = stations[index % len(stations)]
        rows.append(
            TrackingPass(
                pass_id=f"p{index:02d}",
                station_id=station,
                start_s=float(index * 20),
                end_s=float(index * 20 + 5),
                cadence_s=5.0,
                cost_station_minutes=1.0,
                quality_sigma_km=0.05,
                geometry_matrix=(tuple(axis.tolist() + [0.0, 0.0, 0.0]),),
                geometry_score=float(axis[0] + 2.0 * axis[1] + 3.0 * axis[2]),
            )
        )
    return tuple(rows)


def _constraints(**overrides):
    values = dict(
        horizon_start_s=0.0,
        horizon_end_s=400.0,
        station_minutes_budget=3.0,
        minimum_pass_duration_s=1.0,
        minimum_passes=0,
        position_requirement_km=2.9,
    )
    values.update(overrides)
    return NetworkConstraints(**values)


def test_geometry_generation_uses_station_enu_and_records_access_provenance():
    times = np.arange(0.0, 1800.0, 30.0)
    states = np.tile(np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]), (times.size, 1))
    passes = generate_candidate_passes(
        times,
        states,
        [{"station_id": "equator", "latitude_deg": 0.0, "longitude_deg": 0.0, "altitude_km": 0.0}],
        minimum_elevation_deg=0.0,
        sensor="range/range-rate",
    )
    assert passes
    item = passes[0]
    assert item.geometry_matrix and len(item.geometry_matrix) == 2
    assert item.metadata["geometry_source"] == "oel.station_geodesy_enu"
    assert item.metadata["sample_count"] >= 1
    assert item.metadata["elevation_min_deg"] >= 0.0

    rate_only = generate_candidate_passes(
        times,
        states,
        [{"station_id": "equator", "latitude_deg": 0.0, "longitude_deg": 0.0, "altitude_km": 0.0}],
        minimum_elevation_deg=0.0,
        sensor="range_rate",
    )[0]
    assert len(rate_only.geometry_matrix) == 1
    assert np.allclose(rate_only.geometry_matrix[0][:3], 0.0)
    assert np.linalg.norm(rate_only.geometry_matrix[0][3:]) == pytest.approx(1.0)
    with pytest.raises(TrackingNetworkError):
        generate_candidate_passes(
            times,
            states,
            [{"station_id": "equator", "latitude_deg": 0.0, "longitude_deg": 0.0, "altitude_km": 0.0}],
            sensor="doppler",
        )


@pytest.mark.parametrize(
    ("cadence", "epochs", "independent_samples"),
    [
        (None, (0, 10, 20), 3),
        (5.0, (0, 5, 10, 15, 20, 25), 3),
        (20.0, (0, 20), 2),
        (30.0, (0,), 1),
        (60.0, (0,), 1),
    ],
)
def test_generated_pass_counts_only_observations_before_loss_of_access(cadence, epochs, independent_samples):
    overhead = [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]
    hidden = [-7000.0, 0.0, 0.0, 0.0, -7.5, 0.0]
    (item,) = generate_candidate_passes(
        [0.0, 10.0, 20.0, 30.0],
        [overhead, overhead, overhead, hidden],
        [{"station_id": "north", "latitude_deg": 0.0, "longitude_deg": 0.0}],
        earth_rotation_rate_rad_s=0.0,
        sensor_sigma_km=1.0,
        cadence_s=cadence,
    )
    assert item.metadata["sample_count"] == 3
    assert item.end_s == 30.0
    assert schedule_feasibility((item,), _constraints(station_outages={"north": ((30.0, 40.0),)})) == (True, ())
    assert tuple(item.start_s + i * item.cadence_s for i in range(item.to_dict()["observation_count"])) == epochs
    assert item.quality_sigma_km == pytest.approx(1.0 / np.sqrt(independent_samples))


@pytest.mark.parametrize(
    ("origin", "step", "visible", "cadence", "expected"),
    [
        (0.0, 0.1, 3, 0.3, 1),
        (86400.0, 0.1, 3, 0.3, 1),
        (86400.0, 0.1, 3, 0.1, 3),
        (86400.0, 0.1, 3, 0.299999, 2),
        (10000.0, 0.1, 3, 0.3, 1),
        (10000.0, 0.1, 2, None, 2),
        (3600.0, 0.2, 3, None, 3),
    ],
)
def test_fractional_pass_count_is_independent_of_epoch_origin(origin, step, visible, cadence, expected):
    epochs = [origin + i * step for i in range(4)]
    overhead = [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]
    hidden = [-7000.0, 0.0, 0.0, 0.0, -7.5, 0.0]
    (item,) = generate_candidate_passes(
        epochs,
        [overhead] * visible + [hidden] * (len(epochs) - visible),
        [{"station_id": "north", "latitude_deg": 0.0, "longitude_deg": 0.0}],
        earth_rotation_rate_rad_s=0.0,
        sensor_sigma_km=1.0,
        cadence_s=cadence,
    )
    assert item.end_s == epochs[visible]
    assert item.observation_count == expected
    assert item.quality_sigma_km == pytest.approx(1.0 / np.sqrt(expected))


def test_outage_keys_cannot_silently_replace_an_earlier_blocked_window():
    with pytest.raises(TrackingNetworkError, match="Duplicate station_outages"):
        _constraints(station_outages={"north": ((0.0, 5.0),), " north ": ((5.0, 10.0),)})
    constraints = _constraints(station_outages={" north ": ((5.0, 10.0), (0.0, 5.0))})
    assert schedule_feasibility(_fixture_passes(1), constraints) == (False, ("station_outage",))


def test_small_fixture_exhaustively_finds_minimum_cost_qualifying_schedule_and_equal_geometry_alternatives():
    passes = _fixture_passes()
    constraints = _constraints()
    rows = enumerate_feasible_schedules(passes, constraints)
    assert rows
    qualifying = [row for row in rows if row.qualifies]
    assert qualifying
    assert min(row.station_minutes for row in qualifying) == pytest.approx(3.0)
    exact = search_tracking_network(passes, constraints, retain_all_feasible=True)
    assert exact.search_mode == "exhaustive"
    assert exact.stop_reason == "complete"
    assert exact.evaluated_schedule_count == 2 ** len(passes)
    assert exact.selected_schedule.qualifies
    same_cost = [row for row in exact.all_feasible_schedules if row.qualifies and row.station_minutes == 3.0]
    assert len(same_cost) > 1
    strategies = compare_network_strategies(passes, constraints, search_result=exact)
    assert set(("no_tracking", "all_feasible", "uniform_cadence", "lowest_cost", "geometry_aware")) <= set(strategies)
    assert not strategies["no_tracking"].qualifies
    assert any(
        row["strategy"] == "geometry_aware" for row in network_trade_rows(passes, constraints, search_result=exact)
    )
    assert geometry_timeline_rows(passes)[0]["pass_id"] == "p00"


def test_budgeted_search_retains_incumbent_and_reports_unsearched_scope():
    passes = _fixture_passes(19)
    constraints = _constraints(max_evaluations=40)
    result = search_tracking_network(passes, constraints, max_evaluations=40)
    assert result.search_mode == "budgeted"
    assert result.stop_reason == "search_exhausted"
    assert result.evaluated_schedule_count >= 1
    assert result.explored_scope["complete_power_set"] is False
    assert result.remaining_limitations


def test_interleaved_station_setup_conflicts_keep_chronology_and_reason_order():
    from dataclasses import replace

    base = _fixture_passes(1)[0]

    def booking(station, number, start, setup=0.0):
        return replace(
            base, pass_id=f"{station}-{number}", station_id=station,
            start_s=start, end_s=start + 5.0, setup_time_s=setup,
        )

    # Time order first encounters z, then b, then a. Station a has two
    # conflicts. Station b exactly satisfies the combined setup requirement.
    selected = [
        booking("a", 3, 10.0), booking("b", 2, 9.0), booking("z", 2, 5.5),
        booking("a", 2, 5.0), booking("b", 1, 1.0, 2.0),
        booking("a", 1, 2.0), booking("z", 1, 0.0),
    ]
    constraints = _constraints(setup_time_s=1.0, station_outages={"b": ((2.0, 3.0),)})
    assert schedule_feasibility(iter(selected), constraints, candidates=selected + [selected[0]]) == (
        False,
        (
            "station_outage", "station_minutes_budget",
            "station_setup_or_overlap:a", "station_setup_or_overlap:z",
            "simultaneous_pass_limit", "duplicate_candidate_id",
        ),
    )


def test_station_outage_boundary_and_infeasible_requirement_are_visible():
    passes = _fixture_passes(3)
    constraints = _constraints(
        position_requirement_km=0.001,
        station_outages={"north": ((0.0, 5.0),)},
        station_minutes_budget=10.0,
    )
    feasible, reasons = schedule_feasibility((passes[0],), constraints)
    assert not feasible and "station_outage" in reasons
    result = search_tracking_network(passes, constraints)
    assert result.status == "infeasible"
    assert any("requirement" in item for item in result.remaining_limitations)


def test_correlated_station_bias_changes_conditional_marginal_information():
    passes = _fixture_passes(3)
    independent = _constraints(station_bias_sigma_km={"north": 0.2, "east": 0.2, "south": 0.2})
    correlated = _constraints(
        station_bias_sigma_km={"north": 0.2, "east": 0.2, "south": 0.2},
        station_bias_correlation={
            "north": {"east": 0.95, "south": 0.95},
            "east": {"north": 0.95, "south": 0.95},
            "south": {"north": 0.95, "east": 0.95},
        },
    )
    a = marginal_values(passes, independent, conditioned_on=passes[1:])
    b = marginal_values(passes, correlated, conditioned_on=passes[1:])
    assert a["p00"] is not None and b["p00"] is not None
    assert a["p00"] != pytest.approx(b["p00"])


def test_paired_confirmation_reuses_noise_draws_and_preserves_failed_stress_case():
    passes = _fixture_passes(3)
    constraints = _constraints(position_requirement_km=2.9)
    result = search_tracking_network(passes, constraints)
    calls = []

    def evaluator(schedule_ids, seed, stress):
        calls.append((tuple(schedule_ids), seed, stress["id"]))
        base = 1.0 if len(schedule_ids) >= 3 else 4.0
        if stress["id"] == "station_removal":
            base += 2.0
        return {
            "status": "passed" if base <= 2.9 else "failed",
            "actual_error_km": base + 0.1 * (seed % 2),
            "predicted_3sigma_km": base,
            "qualifies": base <= 2.9,
        }

    confirmation = paired_confirmation(
        {"selected": result.selected_schedule, "no_tracking": ()},
        passes,
        evaluator=evaluator,
        seeds=(11, 13),
        stress=({"id": "nominal"}, {"id": "station_removal"}),
        frozen_design="selected",
    )
    assert confirmation.fresh_confirmation is True
    assert confirmation.stress_cases == ("nominal", "station_removal")
    assert confirmation.preferred_schedule_by_case["nominal"] == "selected"
    assert confirmation.preferred_schedule_by_case["station_removal"] is None
    # Every design sees each common (case, seed) pair exactly once.
    assert len(calls) == 2 * 2 * 2
    assert confirmation.screening_errors["selected"]["count"] == 4.0


def test_station_bias_covariance_is_validated_before_adding_measurement_noise():
    sigmas = {" north ": 0.01, "east": 0.01, "south": 0.01}
    assert _constraints(station_bias_sigma_km=sigmas).station_bias_sigma_km["north"] == 0.01
    # Pairwise valid correlations but a negative joint eigenvalue.
    with pytest.raises(TrackingNetworkError, match="positive semidefinite"):
        _constraints(
            station_bias_sigma_km=sigmas,
            station_bias_correlation={"north": {"east": -0.9, "south": -0.9}, "east": {"south": -0.9}},
        )
    # A common bias is allowed to have rank one.
    _constraints(
        station_bias_sigma_km=sigmas,
        station_bias_correlation={"north": {"east": 1.0, "south": 1.0}, "east": {"south": 1.0}},
    )


@pytest.mark.parametrize("limit", [-np.inf, True])
def test_invalid_position_limit_cannot_disable_screening(limit):
    with pytest.raises(TrackingNetworkError, match="position_requirement_km"):
        _constraints(position_requirement_km=limit)


def test_invalid_prior_and_bad_geometry_are_rejected():
    with pytest.raises(TrackingNetworkError):
        NetworkConstraints(horizon_start_s=0.0, horizon_end_s=1.0, prior_covariance=np.zeros((6, 6)))
    with pytest.raises(TrackingNetworkError):
        TrackingPass(
            pass_id="bad",
            station_id="s",
            start_s=0,
            end_s=1,
            cadence_s=1,
            cost_station_minutes=1,
            quality_sigma_km=1,
            geometry_matrix=((1.0, 2.0),),
        )


def test_confirmation_requires_all_frozen_draws():
    passes = _fixture_passes(3)

    def evaluator(ids, seed, case):
        if seed == 2:
            return {"status": "unresolved", "seed": 100}
        return dict(status="completed", actual_error_km=0.2, predicted_3sigma_km=1.5, qualifies=True)

    confirmation = paired_confirmation(
        {"screen": passes}, passes, evaluator=evaluator, seeds=(1, 2), stress=({"id": "nominal"},)
    )
    assert confirmation.preferred_schedule_by_case["nominal"] is None
    assert [r["seed"] for r in confirmation.rows] == [1, 2]


@pytest.mark.parametrize("minimum", [0, 1, 2])
def test_complete_budgeted_search_keeps_feasible_greedy_trials(minimum):
    passes = _fixture_passes(2)
    settings = dict(minimum_passes=minimum, station_minutes_budget=1.0, position_requirement_km=4.0)
    exact, bounded = (
        search_tracking_network(
            passes, _constraints(exhaustive_limit=limit, **settings), max_evaluations=4, retain_all_feasible=True
        )
        for limit in (2, 1)
    )
    assert bounded.search_mode == "budgeted" and bounded.explored_scope["complete_power_set"]
    assert bounded.all_feasible_schedules == exact.all_feasible_schedules
    assert bounded.selected_schedule == exact.selected_schedule
    assert bounded.status == exact.status


def test_unsearched_network_is_not_declared_infeasible():
    result = search_tracking_network(_fixture_passes(3), _constraints(minimum_passes=1), max_evaluations=1)
    assert not result.selected_schedule.qualifies
    assert result.stop_reason == "search_exhausted"
    assert result.status == "bounded"
