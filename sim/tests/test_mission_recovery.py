from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sim import SimulationConfig
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2, EARTH_RADIUS_KM
from sim.reporting.mission_recovery import build_mission_recovery_summary, write_mission_recovery_trade_space_plot


def scenario_config_from_dict(data: dict):
    return SimulationConfig.from_dict(data).to_scenario_config()


@pytest.mark.parametrize("inc_deg, raan_deg, anomaly_deg", [(0, 0, 0), (67, 42, 127), (180, 0, 220)])
def test_local_velocity_match_uses_burn_position_after_apsis_rotation(inc_deg, raan_deg, anomaly_deg):
    from sim.dynamics.orbit.elements import coe_to_rv_eci

    r, v = coe_to_rv_eci(
        a_km=7000, ecc=0, inc_deg=inc_deg, raan_deg=raan_deg, argp_deg=0, true_anomaly_deg=anomaly_deg,
    )
    along = v / np.linalg.norm(v)
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_shape",
            "planner": {"enabled": True, "candidate_count": 2, "max_recovery_delta_v_m_s": 4.0},
        }},
    })
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, 1.0]),
        truth_hist={"target": np.array([np.r_[r, v], np.r_[r, v - 0.005 * along]])},
    )
    estimate = summary["recovery_estimate"]
    assert estimate["local_orbit_shape_delta_v_m_s"] == pytest.approx(5.0)
    assert estimate["local_orbit_shape_position_error_km"] < 1e-8
    candidate = next(c for c in summary["planner"]["candidates"] if c["source"] == "immediate_local_velocity_match")
    np.testing.assert_allclose(candidate["burn_sequence"][0]["delta_v_eci_m_s"], 5 * along, atol=1e-8)
    assert not candidate["feasible"]
    assert not candidate["verified"]


def test_slot_phase_tolerance_checks_position_at_assessment_epoch():
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_slot",
            "target_orbit": {"coes": {"true_anomaly_deg": 90}},
            "element_tolerances": {"slot_phase_deg": 1.0},
        }},
    })
    state = [7000, 0, 0, 0, np.sqrt(EARTH_MU_KM3_S2 / 7000), 0]
    summary = build_mission_recovery_summary(cfg=cfg, t_s=np.array([0.0]), truth_hist={"target": np.array([state])})
    assert summary["within_element_tolerances"] is True
    assert summary["within_target_element_tolerances"] is False
    assert summary["target_element_errors"]["slot_phase_deg"] == pytest.approx(-90)


def test_configured_transfer_failing_simulated_tolerance_is_not_recommended():
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_shape",
            "target_orbit": {"coes": {"a_km": 7100, "true_anomaly_deg": 45}},
            "element_tolerances": {"a_km": 1e-10},
            "planner": {
                "enabled": True, "sources": ["orbit_transfer"], "max_recovery_time_s": 600,
                "orbit_transfer": {
                    "departure_samples": 1, "time_of_flight_samples": 1,
                    "target_anomaly_samples": 1, "min_time_of_flight_s": 600,
                },
            },
        }},
    })
    state = [7000, 0, 0, 0, np.sqrt(EARTH_MU_KM3_S2 / 7000), 0]
    summary = build_mission_recovery_summary(cfg=cfg, t_s=np.array([0.0]), truth_hist={"target": np.array([state])})
    planner = summary["planner"]
    (candidate,) = planner["candidates"]
    assert candidate["feasible"] and not candidate["within_tolerances"] and not candidate["verified"]
    assert all(value is None for value in planner["recommended"].values())


@pytest.mark.parametrize("simulate, limit", [(True, 1), (False, 1), (False, 2)])
def test_shape_recommendations_exclude_known_misses_before_and_after_truncation(simulate, limit):
    from sim.dynamics.orbit.elements import coe_to_rv_eci

    angles = dict(inc_deg=0, raan_deg=0, argp_deg=0)
    initial = np.hstack(coe_to_rv_eci(a_km=7000, ecc=0, true_anomaly_deg=180, **angles))
    assessment = np.hstack(coe_to_rv_eci(a_km=7010, ecc=0.001, true_anomaly_deg=0, **angles))
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_shape",
            "element_tolerances": {"a_km": 1.0},
            "planner": {"enabled": True, "simulate_candidates": simulate, "candidate_count": limit},
        }},
    })
    planner = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, 3000.0]), truth_hist={"target": np.vstack((initial, assessment))},
    )["planner"]
    candidates = planner["candidates"]
    assert len(candidates) == limit
    selected = candidates[0]
    assert selected["source"] == "same_apsis_shape_recovery"
    assert set(planner["recommended"].values()) == {selected["candidate_id"]}
    assert selected["verified"] is simulate
    if limit == 2:
        # Matching velocity alone leaves a nearly 6 km semi-major-axis error.
        miss = candidates[1]
        assert miss["source"] == "immediate_local_velocity_match"
        assert miss["planned_delta_v_m_s"] < selected["planned_delta_v_m_s"]
        assert miss["feasible"] and miss["within_tolerances"] is False


@pytest.mark.parametrize("configured", [False, True])
def test_single_candidate_retains_eligible_original_orbit_match_only_for_shared_goal(configured):
    radius = 7000.0
    speed = np.sqrt(EARTH_MU_KM3_S2 / radius)
    state = np.array([[radius, 0, 0, 0, speed, 0]])
    section = {
        "enabled": True, "object_id": "target", "goal": "orbit_shape",
        "element_tolerances": {"a_km": 1.0e-7},
        "planner": {
            "enabled": True, "sources": ["analytic_reconstitution", "orbit_transfer"],
            "simulate_candidates": True, "candidate_count": 1, "max_recovery_time_s": 1800.0,
            "orbit_transfer": {
                "departure_samples": 1, "time_of_flight_samples": 1,
                "target_anomaly_samples": 4, "min_time_of_flight_s": 1400.0,
            },
        },
    }
    if configured:
        section["target_orbit"] = {"coes": {
            "a_km": 7100.0, "ecc": 0, "inc_deg": 0, "raan_deg": 0, "argp_deg": 0, "true_anomaly_deg": 0,
        }}
    cfg = scenario_config_from_dict({"target": {"enabled": True}, "analysis": {"mission_recovery": section}})
    planner = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0]), truth_hist={"target": state},
    )["planner"]
    (selected,) = planner["candidates"]
    if configured:
        assert selected["source_family"] == "orbit_transfer"
        assert selected["target_basis"] == "configured_target_orbit"
    else:
        assert selected["source_family"] == "analytic_reconstitution"
        assert selected["verified"] and selected["planned_delta_v_m_s"] == pytest.approx(0.0)
        assert set(planner["recommended"].values()) == {selected["candidate_id"]}


@pytest.mark.parametrize(
    "mode, expected_family",
    [("min_delta_v", "analytic_reconstitution"), ("min_time", "orbit_transfer"), ("constrained", "orbit_transfer")],
)
def test_single_original_slot_retains_requested_objective(mode, expected_family):
    radius = 6778.137
    speed = np.sqrt(EARTH_MU_KM3_S2 / radius)
    states = np.array([[radius, 0, 0, 0, speed, 0], [0, radius, 0, -speed, 0, 0]])
    section = {
        "enabled": True, "object_id": "target", "goal": "orbit_slot",
        "planner": {
            "enabled": True, "sources": ["analytic_reconstitution", "orbit_transfer"],
            "modes": [mode], "candidate_count": 1, "max_recovery_time_s": 7200.0,
            "orbit_transfer": {
                "departure_samples": 1, "time_of_flight_samples": 1, "min_time_of_flight_s": 1400.0,
            },
        },
    }
    cfg = scenario_config_from_dict({"target": {"enabled": True}, "analysis": {"mission_recovery": section}})
    planner = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, np.pi * radius / (2 * speed)]), truth_hist={"target": states},
    )["planner"]
    (selected,) = planner["candidates"]
    assert selected["verified"]
    assert selected["source_family"] == expected_family
    assert planner["recommended"] == {mode: selected["candidate_id"]}


def test_known_shape_miss_without_replay_is_retained_without_recommendation():
    from sim.dynamics.orbit.elements import coe_to_rv_eci

    angles = dict(ecc=0, inc_deg=0, raan_deg=0, argp_deg=0)
    initial = np.hstack(coe_to_rv_eci(a_km=7000, true_anomaly_deg=0, **angles))
    assessment = np.hstack(coe_to_rv_eci(a_km=7100, true_anomaly_deg=180, **angles))
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_shape",
            "element_tolerances": {"a_km": 1.0},
            "planner": {"enabled": True, "simulate_candidates": False, "candidate_count": 1},
        }},
    })
    planner = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, 3000.0]), truth_hist={"target": np.vstack((initial, assessment))},
    )["planner"]
    (candidate,) = planner["candidates"]
    assert candidate["feasible"] and candidate["within_tolerances"] is False
    assert all(value is None for value in planner["recommended"].values())


def test_recovery_is_unavailable_at_earth_surface():
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {"enabled": True, "object_id": "target"}},
    })
    history = np.array([[EARTH_RADIUS_KM + h, 0, 0, 0, 7.5, 0] for h in (400.0, 0.0)])
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, 1.0]), truth_hist={"target": history},
    )
    assert not summary["recovery_estimate"]["available"]
    assert "surface" in summary["recovery_estimate"]["notes"][0]


@pytest.mark.parametrize("state_index", [0, 1])
def test_unsupported_orbit_does_not_abort_mission_recovery_report(state_index):
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {"enabled": True, "object_id": "target", "planner": {"enabled": True}}},
    })
    radius = EARTH_RADIUS_KM + 400.0
    history = np.array([[radius, 0, 0, 0, np.sqrt(EARTH_MU_KM3_S2 / radius), 0]] * 2)
    history[state_index, 4] += 3.3  # Escape trajectory, outside the elliptical planner domain.
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, 1.0]), truth_hist={"target": history},
    )
    assert not summary["recovery_estimate"]["available"]
    assert "elliptical" in summary["recovery_estimate"]["notes"][0]
    assert not summary.get("planner")


def test_unavailable_initial_state_does_not_abort_recovery_analysis():
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {"enabled": True, "object_id": "target"}},
    })
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0, 10]),
        truth_hist={"target": np.array([np.full(6, np.nan), [7000, 0, 0, 0, 7.5, 0]])},
    )
    assert not summary["recovery_estimate"]["available"]
    assert "initial" in summary["recovery_estimate"]["notes"][0]


@pytest.mark.parametrize("goal", ["orbit_shape", "orbit_slot"])
def test_unbound_local_velocity_match_does_not_abort_planner(goal):
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": goal,
            "planner": {"enabled": True, "candidate_count": 2, "max_recovery_time_s": 60},
        }},
    })
    history = np.array([[r, 0, 0, 0, np.sqrt(EARTH_MU_KM3_S2 / r), 0] for r in (7000, 15000)])
    summary = build_mission_recovery_summary(cfg=cfg, t_s=np.array([0, 10]), truth_hist={"target": history})
    planner = summary["planner"]
    assert not planner["candidates"]
    assert planner["candidate_rejections"]["total"] == (2 if goal == "orbit_shape" else 0)


def test_mission_recovery_infers_retrograde_intrack_impulse_from_simulated_state() -> None:
    radius_km = EARTH_RADIUS_KM + 400.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    initial = np.zeros(14, dtype=float)
    initial[:6] = [radius_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    initial[13] = 100.0
    final = initial.copy()
    final[4] -= 0.005
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0, "max_thrust_n": 20.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_slot",
                    "slot_tolerance_deg": 1.0,
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0, 1.0]),
        truth_hist={"target": np.vstack([initial, final])},
    )

    estimate = summary["recovery_estimate"]
    assert estimate["method"] == "sim_state_inferred_intrack_impulse"
    assert estimate["disturbance_delta_v_m_s"] == pytest.approx(-5.0)
    assert estimate["recovery_delta_v_m_s"] == pytest.approx(5.0)
    assert estimate["propellant_kg"] == pytest.approx(0.231485, rel=1e-5)
    assert estimate["slot_recovery_found"] is True
    assert estimate["slot_recovery_time_s"] is not None
    assert summary["element_errors"]["a_km"] < 0.0


def test_mission_recovery_planner_returns_trade_space_recommendations() -> None:
    radius_km = EARTH_RADIUS_KM + 400.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    initial = np.zeros(14, dtype=float)
    initial[:6] = [radius_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    initial[13] = 100.0
    final = initial.copy()
    final[4] -= 0.005
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0, "max_thrust_n": 20.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_shape",
                    "element_tolerances": {"a_km": 1.0, "ecc": 0.001},
                    "planner": {
                        "enabled": True,
                        "modes": ["min_delta_v", "min_time", "constrained"],
                        "max_recovery_time_s": 7200.0,
                        "max_recovery_delta_v_m_s": 10.0,
                        "candidate_count": 5,
                    },
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0, 1.0]),
        truth_hist={"target": np.vstack([initial, final])},
    )

    planner = summary["planner"]
    assert planner["sources"] == ["analytic_reconstitution"]
    assert planner["recommendation_basis"] == "original_orbit_reconstitution"
    assert planner["candidate_count"] >= 2
    assert set(planner["recommended"]) == {"min_delta_v", "min_time", "constrained"}
    assert planner["recommended"]["min_time"] is not None
    assert planner["recommended"]["min_delta_v"] is not None
    assert all(candidate["burn_sequence"] for candidate in planner["candidates"])
    assert all(candidate["source_family"] == "analytic_reconstitution" for candidate in planner["candidates"])
    assert all(candidate["target_basis"] == "initial_orbit" for candidate in planner["candidates"])
    assert planner["candidates"][0]["planned_delta_v_m_s"] <= 10.0
    assert all(candidate["burn_sequence"][0]["duration_s"] is not None for candidate in planner["candidates"])


def test_same_apsis_shape_recovery_honors_element_tolerances() -> None:
    radius_km = EARTH_RADIUS_KM + 400.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    initial = np.zeros(14, dtype=float)
    initial[:6] = [radius_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    initial[13] = 100.0
    final = initial.copy()
    final[4] -= 0.005
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_shape",
                    "element_tolerances": {"a_km": 0.0, "ecc": 0.0},
                    "planner": {"enabled": True, "modes": ["min_delta_v"]},
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0, 1.0]),
        truth_hist={"target": np.vstack([initial, final])},
    )

    candidate = next(
        item for item in summary["planner"]["candidates"] if item["source"] == "same_apsis_shape_recovery"
    )
    assert candidate["within_tolerances"] is False
    assert candidate["verified"] is False


@pytest.mark.parametrize("simulate", [False, True])
@pytest.mark.parametrize("radius,angle,override,hit", [
    (6778.137, 180.0, None, False),
    (7000.0, 90.0, None, True),
    (6778.137, 90.5, 0.1, False),
    (7000.0, 92.0, 3.0, True),
])
def test_circular_slot_recovery_uses_observed_phase_and_effective_tolerance(radius, angle, override, hit, simulate):
    from sim.dynamics.orbit.elements import coe_to_rv_eci
    from sim.orbital_calculator import mission_recovery_from_intrack_impulse

    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_slot",
            "slot_tolerance_deg": 1.0, "max_phasing_orbits": 1,
            "element_tolerances": {} if override is None else {"slot_phase_deg": override},
            "planner": {"enabled": True, "max_recovery_time_s": 7200.0, "simulate_candidates": simulate},
        }},
    })
    period = mission_recovery_from_intrack_impulse(radius - EARTH_RADIUS_KM, 0, 100, 220).reference_period_s
    orbit = dict(a_km=radius, ecc=0, inc_deg=0, raan_deg=0, argp_deg=0)
    states = [np.hstack(coe_to_rv_eci(**orbit, true_anomaly_deg=a)) for a in (0.0, angle)]
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, period / 4]), truth_hist={"target": np.vstack(states)},
    )
    estimate = summary["recovery_estimate"]
    (candidate,) = summary["planner"]["candidates"]
    assert estimate["disturbance_apsis"] == "circular"
    assert estimate["best_slot_phase_error_from_assessment_deg"] == pytest.approx(angle - 90.0, abs=1e-9)
    assert estimate["slot_recovery_found"] is candidate["slot_recovery_found"] is hit
    assert estimate["run_start_calculator"]["slot_recovery_found"] is True
    assert estimate["slot_recovery_time_s"] == (pytest.approx(period) if hit else None)
    assert candidate["planned_time_s"] == pytest.approx(0.75 * period)
    assert candidate["within_tolerances"] is (None if hit and not simulate else hit)
    assert candidate["verified"] is (hit and simulate)
    assert summary["planner"]["recommended"]["min_delta_v"] == (candidate["candidate_id"] if hit else None)
    if simulate:
        assert candidate["expected_element_errors"]["slot_phase_deg"] == pytest.approx(angle - 90.0, abs=1e-3)


@pytest.mark.parametrize("delta_v_m_s", [-5.0, 5.0])
@pytest.mark.parametrize("coast_s", [120.0, 5700.0])
def test_slot_phasing_uses_observed_apsis_after_delayed_disturbance(delta_v_m_s, coast_s):
    from sim.analysis.mission_recovery import _propagate_state
    from sim.dynamics.orbit.elements import coe_to_rv_eci
    from sim.orbital_calculator import mission_recovery_from_intrack_impulse

    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_slot", "slot_tolerance_deg": 2.0,
            "element_tolerances": {"ecc": 1e-4},
            "planner": {"enabled": True, "max_recovery_time_s": 7000, "candidate_count": 2},
        }},
    })
    initial = np.hstack(coe_to_rv_eci(
        a_km=EARTH_RADIUS_KM + 400, ecc=0, inc_deg=50, raan_deg=34, argp_deg=0, true_anomaly_deg=80,
    ))
    delay_s = 1200.0
    disturbed = _propagate_state(initial, delay_s)
    disturbed[3:] += delta_v_m_s * 0.001 * disturbed[3:] / np.linalg.norm(disturbed[3:])
    assessment = _propagate_state(disturbed, coast_s)
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, delay_s, delay_s + coast_s]),
        truth_hist={"target": np.vstack((initial, disturbed, assessment))},
    )
    period = mission_recovery_from_intrack_impulse(400, delta_v_m_s, 100, 220).disturbed_period_s
    completion = delay_s + (1 if coast_s < period else 2) * period
    estimate = summary["recovery_estimate"]
    (candidate,) = summary["planner"]["candidates"]
    assert estimate["run_start_to_estimated_recovery_s"] == pytest.approx(completion, abs=0.5)
    assert estimate["slot_recovery_total_time_s"] == pytest.approx(completion, abs=0.5)
    assert candidate["planned_time_s"] == pytest.approx(completion - delay_s - coast_s, abs=0.5)
    assert candidate["slot_recovery_phase_error_from_assessment_deg"] == pytest.approx(
        abs(candidate["expected_element_errors"]["slot_phase_deg"]), abs=0.001,
    )
    assert candidate["verified"]


@pytest.mark.parametrize("delta_v_m_s", [-5.0, 5.0])
@pytest.mark.parametrize("delayed, at_return", [(False, True), (True, True), (True, False)])
def test_slot_phasing_includes_assessment_at_first_return(delta_v_m_s, delayed, at_return):
    from sim.dynamics.orbit.elements import coe_to_rv_eci
    from sim.orbital_calculator import mission_recovery_from_intrack_impulse

    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_slot", "slot_tolerance_deg": 1.0,
            "max_phasing_orbits": 1,
            "planner": {"enabled": True, "max_recovery_time_s": 7200.0, "candidate_count": 2},
        }},
    })
    calc = mission_recovery_from_intrack_impulse(400, delta_v_m_s, 100, 220)
    orbit = dict(a_km=EARTH_RADIUS_KM + 400, ecc=0, inc_deg=0, raan_deg=0, argp_deg=0)
    initial = np.hstack(coe_to_rv_eci(**orbit, true_anomaly_deg=0))
    delay_s = calc.reference_period_s / 4 if delayed else 0.0
    # The impulse and the first full-period return have identical two-body states.
    assessment = np.hstack(coe_to_rv_eci(**orbit, true_anomaly_deg=90 if delayed else 0))
    assessment[3:] += delta_v_m_s * 0.001 * assessment[3:] / np.linalg.norm(assessment[3:])
    time_s = delay_s + (calc.disturbed_period_s if at_return else 0.0)
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, time_s]), truth_hist={"target": np.vstack((initial, assessment))},
    )
    estimate = summary["recovery_estimate"]
    (candidate,) = summary["planner"]["candidates"]
    expected_wait = 0.0 if at_return else calc.disturbed_period_s
    assert estimate["slot_recovery_wait_time_s"] == pytest.approx(expected_wait, abs=1e-8)
    assert candidate["planned_time_s"] == pytest.approx(expected_wait, abs=1e-8)
    assert candidate["verified"]


def test_mission_recovery_planner_reports_signed_intrack_recovery_axis() -> None:
    radius_km = EARTH_RADIUS_KM + 400.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    initial = np.zeros(14, dtype=float)
    initial[:6] = [radius_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    initial[13] = 100.0
    final = initial.copy()
    final[4] -= 0.005
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0, "max_thrust_n": 20.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_slot",
                    "slot_tolerance_deg": 1.0,
                    "planner": {
                        "enabled": True,
                        "modes": ["min_delta_v"],
                        "max_recovery_time_s": 7200.0,
                        "max_recovery_delta_v_m_s": 10.0,
                        "candidate_count": 2,
                    },
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0, 1.0]),
        truth_hist={"target": np.vstack([initial, final])},
    )

    candidate = summary["planner"]["candidates"][0]
    burn = candidate["burn_sequence"][0]
    assert burn["axis"] == "+I"
    assert burn["duration_s"] == pytest.approx(25.0, rel=1e-3)


def test_existing_planner_source_is_a_compatibility_alias() -> None:
    cfg = scenario_config_from_dict(
        {
            "analysis": {
                "mission_recovery": {
                    "planner": {"enabled": True, "sources": ["existing"]},
                }
            }
        }
    )

    assert cfg.analysis.mission_recovery.planner["sources"] == ["analytic_reconstitution"]


def test_mission_recovery_trade_space_plot_writes_png(tmp_path: Path) -> None:
    radius_km = EARTH_RADIUS_KM + 400.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    initial = np.zeros(14, dtype=float)
    initial[:6] = [radius_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    initial[13] = 100.0
    final = initial.copy()
    final[4] -= 0.005
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0, "max_thrust_n": 20.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_shape",
                    "element_tolerances": {"a_km": 1.0, "ecc": 0.001},
                    "planner": {
                        "enabled": True,
                        "modes": ["min_delta_v", "min_time", "constrained"],
                        "max_recovery_time_s": 7200.0,
                        "max_recovery_delta_v_m_s": 10.0,
                        "candidate_count": 5,
                    },
                }
            },
        }
    )
    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0, 1.0]),
        truth_hist={"target": np.vstack([initial, final])},
    )

    path = write_mission_recovery_trade_space_plot(
        mission_recovery=summary,
        outdir=tmp_path,
        mode="save",
        dpi=90,
    )

    assert path is not None
    assert Path(path).is_file()
    assert Path(path).suffix == ".png"


def test_mission_recovery_zero_disturbance_has_zero_shape_wait() -> None:
    radius_km = EARTH_RADIUS_KM + 400.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    initial = np.zeros(14, dtype=float)
    initial[:6] = [radius_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    initial[13] = 100.0
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_shape",
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0, 1.0]),
        truth_hist={"target": np.vstack([initial, initial.copy()])},
    )

    estimate = summary["recovery_estimate"]
    assert estimate["method"] == "sim_state_inferred_intrack_impulse"
    assert estimate["disturbance_apsis"] == "circular"
    assert estimate["recovery_delta_v_m_s"] == pytest.approx(0.0)
    assert estimate["recovery_time_s"] == pytest.approx(0.0)


def test_mission_recovery_config_requires_orbit_shape_or_orbit_slot() -> None:
    with pytest.raises(ValueError, match="analysis.mission_recovery.goal"):
        scenario_config_from_dict(
            {
                "analysis": {
                    "mission_recovery": {
                        "enabled": True,
                        "goal": "slot",
                    }
                }
            }
        )


@pytest.mark.parametrize("example", [
    "examples/configs/public_mission_recovery_planner.yaml",
    "configs/agent_auto_03_reconstitution_demo.yaml",
    "configs/mission_reconstitution_planner_demo.yaml",
    "configs/orbit_transfer_planner_demo.yaml",
])
def test_recovery_examples_schedule_in_track_disturbance_before_assessment(example: str) -> None:
    from sim.config.scenario_yaml import load_simulation_yaml
    from sim.runtime.satellite_factory import _create_satellite_runtime

    cfg = load_simulation_yaml(Path(__file__).resolve().parents[2] / example)
    target = _create_satellite_runtime("target", cfg.objects["target"], cfg, np.random.default_rng(0))
    control = target.flight_software_runtime.stack.config.control
    assert control.default_mode.value == "scheduled_burn"
    (burn,) = control.scheduled_burns
    assert burn.frame == "ric"
    assert burn.acceleration_m_s2 == pytest.approx((0.0, 0.01, 0.0))
    assert burn.duration_ns == 10_000_000_000
    assert burn.start_time_ns + burn.duration_ns < cfg.simulator.duration_s * 1e9


def test_mission_recovery_planner_config_validates_modes() -> None:
    with pytest.raises(ValueError, match="analysis.mission_recovery.planner.modes"):
        scenario_config_from_dict(
            {
                "analysis": {
                    "mission_recovery": {
                        "enabled": True,
                        "goal": "orbit_shape",
                        "planner": {"enabled": True, "modes": ["fastest"]},
                    }
                }
            }
        )


def test_lambert_clearance_ignores_perigee_outside_flown_arc():
    from sim.analysis.mission_recovery import _lambert_arc_intersects_earth, _propagate_state

    radius = EARTH_RADIUS_KM + 400.0
    state = np.array([radius, 0, 0, 0, np.sqrt(EARTH_MU_KM3_S2 / radius) - 0.150, 0])
    assert not _lambert_arc_intersects_earth(state, _propagate_state(state, 60.0))
    assert _lambert_arc_intersects_earth(state, _propagate_state(state, 5000.0))


@pytest.mark.parametrize("simulate", [False, True])
@pytest.mark.parametrize("phase_deg, intersects", [(45, False), (60, True)])
def test_lambert_transfer_checks_earth_clearance_between_endpoints(simulate, phase_deg, intersects):
    from sim.analysis.mission_recovery import _propagate_state

    radius = EARTH_RADIUS_KM + 400.0
    state = np.array([radius, 0, 0, 0, np.sqrt(EARTH_MU_KM3_S2 / radius), 0])
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_shape",
            "target_orbit": {"coes": {"true_anomaly_deg": phase_deg}},
            "planner": {
                "enabled": True, "sources": ["orbit_transfer"], "max_recovery_time_s": 600,
                "simulate_candidates": simulate,
                "orbit_transfer": {
                    "departure_samples": 1, "time_of_flight_samples": 1,
                    "target_anomaly_samples": 1, "min_time_of_flight_s": 600,
                },
            },
        }},
    })
    planner = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0]), truth_hist={"target": np.array([state])},
    )["planner"]
    (candidate,) = planner["candidates"]
    departure = state.copy()
    departure[3:] += np.array(candidate["burn_sequence"][0]["delta_v_eci_m_s"]) / 1000
    assert bool(np.linalg.norm(_propagate_state(departure, 300)[:3]) < EARTH_RADIUS_KM) is intersects
    assert candidate["feasible"] is not intersects
    assert candidate["verified"] is (simulate and not intersects)
    assert (planner["recommended"]["min_time"] is None) is intersects


def test_mission_recovery_orbit_transfer_planner_collapses_zero_impulse_slot_candidates() -> None:
    radius_km = EARTH_RADIUS_KM + 400.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    state = np.zeros(14, dtype=float)
    state[:6] = [radius_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    state[13] = 100.0
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0, "max_thrust_n": 20.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_slot",
                    "slot_tolerance_deg": 1.0,
                    "planner": {
                        "enabled": True,
                        "sources": ["analytic_reconstitution", "orbit_transfer"],
                        "modes": ["min_delta_v", "min_time", "constrained"],
                        "max_recovery_time_s": 1200.0,
                        "max_recovery_delta_v_m_s": 1.0,
                        "candidate_count": 4,
                        "orbit_transfer": {
                            "enabled": True,
                            "departure_samples": 1,
                            "time_of_flight_samples": 2,
                            "min_time_of_flight_s": 600.0,
                            "max_time_of_flight_s": 1200.0,
                        },
                    },
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0]),
        truth_hist={"target": np.vstack([state])},
    )

    planner = summary["planner"]
    assert planner["sources"] == ["analytic_reconstitution", "orbit_transfer"]
    assert planner["recommended"]["min_delta_v"] is not None
    assert any(item["source_family"] == "analytic_reconstitution" for item in planner["candidates"])
    candidate = next(item for item in planner["candidates"] if item["source"] == "orbit_transfer_lambert")
    assert candidate["source"] == "orbit_transfer_lambert"
    assert candidate["transfer_type"] == "zero_impulse"
    assert candidate["departure_wait_s"] == pytest.approx(0.0)
    assert candidate["time_of_flight_s"] >= 600.0
    assert candidate["planned_delta_v_m_s"] <= 1.0
    assert candidate["burn_sequence"] == []
    assert any("Collapsed 2 Lambert impulse" in note for note in candidate["notes"])


def test_orbit_transfer_planner_rejects_unsupported_candidate_states_and_continues() -> None:
    initial = np.zeros(14, dtype=float)
    initial[:6] = [4792.866637, 0.0, -4792.866637, 0.0, 7.668558, 0.0]
    initial[13] = 100.0
    final = initial.copy()
    final[4] += 0.0001
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_slot",
                    "assessment_time_s": "final",
                    "slot_tolerance_deg": 1.0,
                    "max_phasing_orbits": 25,
                    "planner": {
                        "enabled": True,
                        "sources": ["analytic_reconstitution", "orbit_transfer"],
                        "modes": ["min_delta_v", "min_time", "constrained"],
                        "max_recovery_time_s": 86400.0,
                        "max_recovery_delta_v_m_s": 15.0,
                        "candidate_count": 12,
                        "simulate_candidates": True,
                        # Exercise unsupported long-way transfers without
                        # depending on incorrect short-way Lambert roots.
                        "orbit_transfer": {"long_way": True},
                    },
                    "propulsion": {
                        "spacecraft_mass_kg": 100.0,
                        "isp_s": 220.0,
                        "max_thrust_n": 20.0,
                    },
                    "element_tolerances": {"a_km": 1.0, "ecc": 0.001},
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0, 45.0]),
        truth_hist={"target": np.vstack([initial, final])},
    )

    planner = summary["planner"]
    rejections = planner["candidate_rejections"]
    assert rejections["by_reason"]["unsupported_post_transfer_orbit"] > 0
    assert rejections["total"] == sum(rejections["by_reason"].values())
    assert any(item["source_family"] == "analytic_reconstitution" for item in planner["candidates"])
    assert any(item["source_family"] == "orbit_transfer" for item in planner["candidates"])
    assert any("continued without aborting" in warning for warning in planner["warnings"])


def test_orbit_transfer_planner_reports_one_impulse_departure_when_arrival_burn_collapses() -> None:
    radius_km = 7000.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    period_s = float(2.0 * np.pi * np.sqrt(radius_km**3 / EARTH_MU_KM3_S2))
    time_of_flight_s = period_s / 6.0
    state = np.zeros(14, dtype=float)
    state[:6] = [radius_km, 0.0, 0.0, 0.0, 0.99 * circular_speed, 0.0]
    state[13] = 100.0
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0, "max_thrust_n": 20.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_slot",
                    "slot_tolerance_deg": 1.0,
                    "target_orbit": {
                        "coes": {
                            "a_km": radius_km,
                            "ecc": 0.0,
                            "inc_deg": 0.0,
                            "raan_deg": 0.0,
                            "argp_deg": 0.0,
                            "true_anomaly_deg": 0.0,
                        }
                    },
                    "planner": {
                        "enabled": True,
                        "sources": ["orbit_transfer"],
                        "modes": ["min_delta_v"],
                        "max_recovery_time_s": time_of_flight_s,
                        "max_recovery_delta_v_m_s": 100.0,
                        "candidate_count": 1,
                        "orbit_transfer": {
                            "enabled": True,
                            "departure_samples": 1,
                            "time_of_flight_samples": 1,
                            "min_time_of_flight_s": time_of_flight_s,
                            "max_time_of_flight_s": time_of_flight_s,
                            "impulse_epsilon_m_s": 1.0e-3,
                        },
                    },
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0]),
        truth_hist={"target": np.vstack([state])},
    )

    candidate = summary["planner"]["candidates"][0]
    assert candidate["source"] == "orbit_transfer_lambert"
    assert candidate["transfer_type"] == "one_impulse_departure"
    assert candidate["planned_delta_v_m_s"] == pytest.approx(0.01 * circular_speed * 1000.0, abs=1.0e-3)
    assert len(candidate["burn_sequence"]) == 1
    burn = candidate["burn_sequence"][0]
    assert burn["burn_index"] == 0
    assert burn["axis"] == "lambert_departure"
    assert burn["start_time_s"] == pytest.approx(0.0)
    assert burn["delta_v_m_s"] == pytest.approx(candidate["planned_delta_v_m_s"], abs=1.0e-3)


def test_orbit_transfer_planner_accepts_desired_target_orbit_shape() -> None:
    radius_km = EARTH_RADIUS_KM + 400.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    state = np.zeros(14, dtype=float)
    state[:6] = [radius_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    state[13] = 100.0
    target_a_km = radius_km + 100.0
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0, "max_thrust_n": 20.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_shape",
                    "target_orbit": {
                        "coes": {
                            "a_km": target_a_km,
                            "ecc": 0.0,
                            "inc_deg": 0.0,
                            "raan_deg": 0.0,
                            "argp_deg": 0.0,
                            "true_anomaly_deg": 0.0,
                        }
                    },
                    "element_tolerances": {"a_km": 20.0, "ecc": 0.05},
                    "planner": {
                        "enabled": True,
                        "modes": ["min_delta_v"],
                        "max_recovery_time_s": 2400.0,
                        "max_recovery_delta_v_m_s": 5000.0,
                        "candidate_count": 3,
                        "orbit_transfer": {
                            "enabled": True,
                            "departure_samples": 1,
                            "time_of_flight_samples": 2,
                            "target_anomaly_samples": 8,
                            "min_time_of_flight_s": 600.0,
                            "max_time_of_flight_s": 2400.0,
                        },
                    },
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0]),
        truth_hist={"target": np.vstack([state])},
    )

    assert summary["target_elements"]["a_km"] == pytest.approx(target_a_km)
    planner = summary["planner"]
    assert planner["sources"] == ["analytic_reconstitution", "orbit_transfer"]
    assert planner["recommendation_basis"] == "configured_target_orbit_lambert"
    assert planner["analytical_baseline_candidate_ids"]
    recommended_id = planner["recommended"]["min_delta_v"]
    candidate = next(item for item in planner["candidates"] if item["candidate_id"] == recommended_id)
    assert candidate["source"] == "orbit_transfer_lambert"
    assert candidate["source_family"] == "orbit_transfer"
    assert candidate["target_basis"] == "configured_target_orbit"
    assert candidate["planned_delta_v_m_s"] > 0.0
    assert len(candidate["burn_sequence"]) == 2
    assert abs(candidate["expected_final_elements"]["a_km"] - target_a_km) < 20.0
    baseline = next(
        item for item in planner["candidates"] if item["source_family"] == "analytic_reconstitution"
    )
    assert baseline["target_basis"] == "initial_orbit"
    assert baseline["candidate_id"] != recommended_id
    assert summary["recovery_estimate"]["scope"] == "original_orbit_reconstitution"
    assert summary["target_element_errors"]["a_km"] == pytest.approx(-100.0, abs=1.0e-6)


def test_orbit_transfer_planner_grid_refinement_approaches_hohmann_transfer() -> None:
    r1_km = 7000.0
    r2_km = 14000.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / r1_km))
    state = np.zeros(14, dtype=float)
    state[:6] = [r1_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    state[13] = 100.0

    def best_candidate(*, time_of_flight_samples: int, target_anomaly_samples: int) -> dict:
        cfg = scenario_config_from_dict(
            {
                "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0, "max_thrust_n": 20.0}},
                "analysis": {
                    "mission_recovery": {
                        "enabled": True,
                        "object_id": "target",
                        "goal": "orbit_shape",
                        "target_orbit": {
                            "coes": {
                                "a_km": r2_km,
                                "ecc": 0.0,
                                "inc_deg": 0.0,
                                "raan_deg": 0.0,
                                "argp_deg": 0.0,
                                "true_anomaly_deg": 180.0,
                            }
                        },
                        "element_tolerances": {"a_km": 100.0, "ecc": 0.1},
                        "planner": {
                            "enabled": True,
                            "sources": ["orbit_transfer"],
                            "modes": ["min_delta_v"],
                            "max_recovery_time_s": 7000.0,
                            "max_recovery_delta_v_m_s": 10000.0,
                            "candidate_count": 3,
                            "orbit_transfer": {
                                "enabled": True,
                                "departure_samples": 1,
                                "time_of_flight_samples": time_of_flight_samples,
                                "target_anomaly_samples": target_anomaly_samples,
                                "min_time_of_flight_s": 1000.0,
                                "max_time_of_flight_s": 7000.0,
                            },
                        },
                    }
                },
            }
        )
        summary = build_mission_recovery_summary(
            cfg=cfg,
            t_s=np.array([0.0]),
            truth_hist={"target": np.vstack([state])},
        )
        planner = summary["planner"]
        best = planner["candidates"][0]
        assert best["feasible"] and best["verified"]
        assert planner["recommended"]["min_delta_v"] == best["candidate_id"]
        return best

    coarse = best_candidate(time_of_flight_samples=3, target_anomaly_samples=4)
    refined = best_candidate(time_of_flight_samples=20, target_anomaly_samples=72)
    transfer_a_km = 0.5 * (r1_km + r2_km)
    expected_hohmann_delta_v_m_s = (
        abs(np.sqrt(EARTH_MU_KM3_S2 * (2.0 / r1_km - 1.0 / transfer_a_km)) - np.sqrt(EARTH_MU_KM3_S2 / r1_km))
        + abs(np.sqrt(EARTH_MU_KM3_S2 / r2_km) - np.sqrt(EARTH_MU_KM3_S2 * (2.0 / r2_km - 1.0 / transfer_a_km)))
    ) * 1000.0

    assert coarse["planned_delta_v_m_s"] > refined["planned_delta_v_m_s"] + 3000.0
    assert refined["planned_delta_v_m_s"] == pytest.approx(expected_hohmann_delta_v_m_s, abs=50.0)
    assert refined["target_phase_deg"] == pytest.approx(175.0)
    assert refined["position_residual_km"] < 0.002


def test_mission_recovery_planner_config_validates_orbit_transfer_sources() -> None:
    with pytest.raises(ValueError, match="analysis.mission_recovery.planner.sources"):
        scenario_config_from_dict(
            {
                "analysis": {
                    "mission_recovery": {
                        "enabled": True,
                        "goal": "orbit_shape",
                        "planner": {"enabled": True, "sources": ["magic"]},
                    }
                }
            }
        )


def test_mission_recovery_config_validates_target_orbit_coes() -> None:
    with pytest.raises(ValueError, match="analysis.mission_recovery.target_orbit.coes.a_km"):
        scenario_config_from_dict(
            {
                "analysis": {
                    "mission_recovery": {
                        "enabled": True,
                        "goal": "orbit_shape",
                        "target_orbit": {"coes": {"a_km": -1.0}},
                    }
                }
            }
        )


def test_orbit_transfer_planner_rejects_unsupported_multi_revolution_search() -> None:
    with pytest.raises(ValueError, match="multi_revolution_max"):
        scenario_config_from_dict(
            {
                "analysis": {
                    "mission_recovery": {
                        "enabled": True,
                        "goal": "orbit_shape",
                        "planner": {
                            "enabled": True,
                            "sources": ["orbit_transfer"],
                            "orbit_transfer": {"multi_revolution_max": 1},
                        },
                    }
                }
            }
        )


def test_orbit_transfer_planner_rejects_negative_impulse_epsilon() -> None:
    with pytest.raises(ValueError, match="impulse_epsilon_m_s"):
        scenario_config_from_dict(
            {
                "analysis": {
                    "mission_recovery": {
                        "enabled": True,
                        "goal": "orbit_shape",
                        "planner": {
                            "enabled": True,
                            "sources": ["orbit_transfer"],
                            "orbit_transfer": {"impulse_epsilon_m_s": -1.0e-3},
                        },
                    }
                }
            }
        )


def test_mission_recovery_cross_track_burn_uses_local_shape_fallback() -> None:
    radius_km = EARTH_RADIUS_KM + 400.0
    circular_speed = float(np.sqrt(EARTH_MU_KM3_S2 / radius_km))
    initial = np.zeros(14, dtype=float)
    initial[:6] = [radius_km, 0.0, 0.0, 0.0, circular_speed, 0.0]
    initial[13] = 100.0
    final = initial.copy()
    final[5] += 0.005
    cfg = scenario_config_from_dict(
        {
            "target": {"enabled": True, "specs": {"mass_kg": 100.0, "isp_s": 220.0}},
            "analysis": {
                "mission_recovery": {
                    "enabled": True,
                    "object_id": "target",
                    "goal": "orbit_shape",
                }
            },
        }
    )

    summary = build_mission_recovery_summary(
        cfg=cfg,
        t_s=np.array([0.0, 1.0]),
        truth_hist={"target": np.vstack([initial, final])},
    )

    estimate = summary["recovery_estimate"]
    assert estimate["method"] == "local_orbit_shape_velocity_match"
    assert estimate["recovery_delta_v_m_s"] == pytest.approx(5.0, rel=1e-3)
    assert abs(summary["element_errors"]["inc_deg"]) > 0.01


@pytest.mark.parametrize("simulate", [False, True])
@pytest.mark.parametrize("goal", ["orbit_slot", "orbit_shape"])
def test_recovery_cannot_coast_through_earth(goal, simulate):
    from sim.analysis.mission_recovery import _propagate_state

    radius = EARTH_RADIUS_KM + 400.0
    initial = np.array([radius, 0, 0, 0, np.sqrt(EARTH_MU_KM3_S2 / radius), 0])
    disturbed = initial.copy()
    disturbed[4] -= 0.150
    assessment = _propagate_state(disturbed, 60.0)
    assert np.linalg.norm(_propagate_state(assessment, 2000.0)[:3]) < EARTH_RADIUS_KM
    assert np.linalg.norm(_propagate_state(assessment, 5250.0)[:3]) > EARTH_RADIUS_KM
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": goal, "slot_tolerance_deg": 30.0,
            "planner": {
                "enabled": True, "max_recovery_time_s": 7000, "candidate_count": 5,
                "simulate_candidates": simulate,
            },
        }},
    })
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, 60.0]), truth_hist={"target": np.vstack((initial, assessment))},
    )
    estimate, planner = summary["recovery_estimate"], summary["planner"]
    assert not estimate["available"]
    assert estimate["recovery_time_s"] is None
    assert estimate["run_start_to_estimated_recovery_s"] is None
    assert planner["candidate_rejections"]["by_reason"]["earth_intersection_before_burn"] > 0
    if goal == "orbit_slot":
        assert estimate["slot_recovery_wait_time_s"] is None
        assert not planner["candidates"]
        assert all(value is None for value in planner["recommended"].values())
    else:
        # A short coast or an immediate corrective burn can remain possible.
        assert any(c["source"] == "immediate_local_velocity_match" for c in planner["candidates"])
        assert all(c["planned_time_s"] < 2000.0 for c in planner["candidates"])


@pytest.mark.parametrize("simulate", [False, True])
@pytest.mark.parametrize("ecc, clear", [(0.05, True), (0.1, False)])
def test_lambert_recovery_checks_destination_perigee(simulate, ecc, clear):
    radius = EARTH_RADIUS_KM + 400.0
    state = np.array([radius, 0, 0, 0, np.sqrt(EARTH_MU_KM3_S2 / radius), 0])
    # Both arcs clear Earth. Only the second arrival orbit dips below the surface.
    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_shape",
            "target_orbit": {"coes": {"a_km": 7000.0, "ecc": ecc, "true_anomaly_deg": 120.0}},
            "planner": {
                "enabled": True, "sources": ["orbit_transfer"], "max_recovery_time_s": 1800,
                "simulate_candidates": simulate,
                "orbit_transfer": {
                    "departure_samples": 1, "time_of_flight_samples": 1,
                    "target_anomaly_samples": 1, "min_time_of_flight_s": 1800,
                },
            },
        }},
    })
    planner = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0]), truth_hist={"target": np.array([state])},
    )["planner"]
    (candidate,) = planner["candidates"]
    assert candidate["feasible"] is clear
    assert candidate["verified"] is (simulate and clear)
    assert all((choice is not None) is clear for choice in planner["recommended"].values())
    assert not any("before arrival" in note for note in candidate["notes"])
    assert any("post-transfer recovery orbit" in note for note in candidate["notes"]) is not clear


@pytest.mark.parametrize("simulate", [False, True])
@pytest.mark.parametrize("node_deg, hit", [(90.0, False), (0.0, True)])
def test_circular_slot_uses_return_angle_after_a_small_plane_change(simulate, node_deg, hit):
    from sim.dynamics.orbit.elements import coe_to_rv_eci

    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_slot",
            "slot_tolerance_deg": 0.0001, "max_phasing_orbits": 1,
            "planner": {"enabled": True, "max_recovery_time_s": 7200.0, "simulate_candidates": simulate},
        }},
    })
    # Both assessments are 90 degrees from the initial position. At return
    # the tilted orbit either misses by the full tilt or crosses its node.
    orbit = dict(a_km=7000.0, ecc=0, argp_deg=0)
    tilt = 0.0008
    initial = np.hstack(coe_to_rv_eci(**orbit, inc_deg=0, raan_deg=0, true_anomaly_deg=0))
    assessed = np.hstack(coe_to_rv_eci(**orbit, inc_deg=tilt, raan_deg=node_deg, true_anomaly_deg=90 - node_deg))
    period = 2 * np.pi * np.sqrt(orbit["a_km"]**3 / EARTH_MU_KM3_S2)
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, period / 4]), truth_hist={"target": np.vstack((initial, assessed))},
    )
    estimate = summary["recovery_estimate"]
    assert estimate["best_slot_phase_error_deg"] == pytest.approx(0.0 if hit else tilt, abs=1e-9)
    assert estimate["slot_recovery_found"] is hit
    planner = summary["planner"]
    (candidate,) = planner["candidates"]
    assert candidate["within_tolerances"] is (None if hit and not simulate else hit)
    assert planner["recommended"]["min_delta_v"] == (candidate["candidate_id"] if hit else None)


def test_undisturbed_near_circular_slot_uses_mean_anomaly_for_elapsed_time():
    from sim.analysis.mission_recovery import _mean_anomaly_from_true
    from sim.dynamics.orbit.elements import coe_to_rv_eci

    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_slot",
            "slot_tolerance_deg": 0.1, "max_phasing_orbits": 1,
            "planner": {"enabled": True, "max_recovery_time_s": 7200.0, "simulate_candidates": False},
        }},
    })
    orbit = dict(a_km=7000.0, ecc=0.004, inc_deg=0, raan_deg=0, argp_deg=0)
    states = [np.hstack(coe_to_rv_eci(**orbit, true_anomaly_deg=a)) for a in (0.0, 90.0)]
    rate = np.sqrt(EARTH_MU_KM3_S2 / orbit["a_km"]**3)
    elapsed = _mean_anomaly_from_true(np.pi / 2, orbit["ecc"]) / rate
    summary = build_mission_recovery_summary(
        cfg=cfg, t_s=np.array([0.0, elapsed]), truth_hist={"target": np.vstack(states)},
    )
    estimate = summary["recovery_estimate"]
    assert estimate["slot_recovery_found"] is True
    assert estimate["best_slot_phase_error_deg"] == pytest.approx(0.0, abs=1e-9)
    assert summary["planner"]["recommended"]["min_delta_v"] is not None


@pytest.mark.parametrize("specs, propulsion, expected", [
    ({"thruster": "BASIC_CHEMICAL_Z_BOTTOM"}, {}, 220.0),
    ({"thruster": "BASIC_CHEMICAL_BOTTOM_Z", "thruster_isp_s": 260.0}, {}, 260.0),
    ({"thruster": "BASIC_CHEMICAL_BOTTOM_Z", "isp_s": 280.0}, {"isp_s": 300.0}, 300.0),
    ({}, {}, None),
])
def test_recovery_uses_named_propulsion_preset_after_explicit_isp(specs, propulsion, expected):
    cfg = scenario_config_from_dict({
        "target": {"enabled": True, "specs": {"dry_mass_kg": 180.0, "fuel_mass_kg": 20.0, **specs}},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_shape", "propulsion": propulsion,
        }},
    })
    states = np.array([[7000.0, 0, 0, 0, speed, 0] + [0.0] * 7 + [200.0] for speed in (7.54, 7.55)])
    result = build_mission_recovery_summary(cfg=cfg, t_s=np.array([0.0, 1.0]), truth_hist={"target": states})
    assert result["isp_s"] == expected
    propellant = result["recovery_estimate"]["propellant_kg"]
    if expected is None:
        assert propellant is None
    else:
        assert propellant > 0


def test_recovery_planner_coasts_match_scalar_rk4_exactly(monkeypatch):
    import json

    from sim import rust_targeting_backend
    from sim.analysis import mission_recovery

    extension = pytest.importorskip("oel_rust_orbit")
    if not hasattr(extension, "targeting_two_body_coast_bytes"):
        pytest.skip("optional wheel lacks targeting_two_body_coast_bytes")

    cfg = scenario_config_from_dict({
        "target": {"enabled": True},
        "analysis": {"mission_recovery": {
            "enabled": True, "object_id": "target", "goal": "orbit_shape",
            "planner": {"enabled": True, "candidate_count": 5, "max_recovery_time_s": 10800.25},
        }},
    })
    initial = np.array([7000.0, 230.0, -15.0, 0.02, 7.45, 1.4])
    final = initial.copy()
    final[4] -= 0.005
    inputs = dict(cfg=cfg, t_s=np.array([0.0, 61.25]), truth_hist={"target": np.stack((initial, final))})
    native = rust_targeting_backend.try_two_body_coast
    widths = []

    def record(state, **kwargs):
        result = native(state, **kwargs)
        assert result is not None
        widths.extend([kwargs["step_s"]] * kwargs["steps"])
        return result

    scalar = mission_recovery.propagate_two_body_rk4
    scalar_widths = []

    def step(state, dt, mu, acceleration):
        scalar_widths.append(dt)
        return scalar(state, dt, mu, acceleration)

    with np.errstate(under="ignore"):
        monkeypatch.setattr(rust_targeting_backend, "try_two_body_coast", record)
        actual = build_mission_recovery_summary(**inputs)
        assert widths[:2] == [61.25 / 2] * 2 and len(widths) > 100
        monkeypatch.setattr(mission_recovery, "propagate_two_body_rk4", step)
        reference = build_mission_recovery_summary(**inputs)
    assert widths == scalar_widths
    assert json.dumps(actual, allow_nan=False) == json.dumps(reference, allow_nan=False)


def test_recovery_coasts_preserve_scalar_fallback_and_lambert_errors(monkeypatch):
    from sim import rust_targeting_backend
    from sim.analysis.mission_recovery import _propagate_state

    def unavailable(name):
        raise ImportError(name)

    # The native loop cannot reproduce NumPy's explicit underflow policies.
    subnormal = np.array([7200.0, 0.0, np.finfo(float).smallest_subnormal, 0.0, 7.4, 0.0])
    with np.errstate(under="raise"), pytest.raises(FloatingPointError, match="underflow"):
        _propagate_state(subnormal, 60.0)

    initial = np.array([7200.0, 0.0, 0.0, -240.0, 0.0, 0.0])
    with np.errstate(under="ignore"):
        with pytest.raises(ValueError, match="two-body gravity is undefined at zero radius"):
            _propagate_state(initial, 60.0)
        monkeypatch.setattr(rust_targeting_backend, "import_module", unavailable)
        with pytest.raises(ValueError, match="two-body gravity is undefined at zero radius"):
            _propagate_state(initial, 60.0)
        with pytest.raises(RuntimeError, match="requires oel_rust_orbit"):
            _propagate_state(initial, 60.0, lambert_replay=True)
