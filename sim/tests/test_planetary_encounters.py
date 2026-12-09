"""Independent powered-arc reference, dual-encounter closure, and handoff regression."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from sim.config.scenario_yaml import scenario_config_from_dict
from sim.core.models import Command
from sim.dynamics.planetary.runtime import create_runtime
from sim.dynamics.planetary.sampling import sample_planetary_forces
from sim.interchange.planetary_handoff import (
    consumer_initial_conditions,
    export_planetary_handoff,
    verify_consumer_initial_conditions,
    verify_planetary_handoff,
)
from sim.pro_trajectory_optimization.planetary import PlanetaryEncounterProblem, load_problem
from sim.tests.test_planetary_onp import scenario

FIXTURE = Path(__file__).resolve().parents[2] / "examples/workflows/planetary_encounters/independent_handoffs.json"


def powered():
    burns = [
        {"start_s": 3.4, "end_s": 21.1, "thrust_j2000_n": [4.0, 2.0, -3.0], "isp_s": 200.0},
        {"start_s": 21.1, "end_s": 46.2, "acceleration_j2000_m_s2": [0.003, 0.0, -0.001]},
    ]
    return scenario(planetary={"propulsion": {"probe": {"dry_mass_kg": 95.0, "burns": burns}}})


@pytest.mark.parametrize("method", ["rk4", "rkf78", "dopri5"])
def test_powered_plan_against_independent_mass_and_trajectory(method):
    data = powered()
    data["simulator"]["dynamics"]["orbit"].update(integrator=method, orbit_substep_s=2.5)
    cfg = scenario_config_from_dict(data)
    agent = create_runtime("probe", cfg.objects["probe"], cfg)
    state = agent.truth
    result = agent.dynamics.step(state, Command.zero(), {}, 60.0)
    mu = agent.dynamics.mu_km3_s2
    x = np.r_[state.position_eci_km, state.velocity_eci_km_s, state.mass_kg]
    for left, right, force, acc in [
        (0, 3.4, [0, 0, 0], [0, 0, 0]),
        (3.4, 21.1, [4, 2, -3], [0, 0, 0]),
        (21.1, 46.2, [0, 0, 0], [0.003, 0, -0.001]),
        (46.2, 60.0, [0, 0, 0], [0, 0, 0]),
    ]:

        def derivative(t, y, force=force, acc=acc):
            gravity = -mu * y[:3] / np.linalg.norm(y[:3]) ** 3
            return np.r_[
                y[3:6], gravity + (np.array(force) / y[6] + acc) / 1000, -np.linalg.norm(force) / (9.80665 * 200.0)
            ]

        x = solve_ivp(derivative, [left, right], x, method="DOP853", rtol=1e-13, atol=1e-14).y[:, -1]
    np.testing.assert_allclose(result.position_eci_km, x[:3], atol=1e-8, rtol=0)
    np.testing.assert_allclose(result.velocity_eci_km_s, x[3:6], atol=1e-10, rtol=0)
    assert abs(result.mass_kg - x[6]) < 1e-11
    at_end = sample_planetary_forces(cfg, "probe", t_s=21.1, state_j2000=x[:6])
    np.testing.assert_allclose(at_end["components"]["propulsion"]["acceleration_km_s2"], [3e-6, 0, -1e-6])
    assert at_end["mass_kg"] == pytest.approx(result.mass_kg)
    average, integrated, peak = agent.dynamics.orbit_propagator.plan.propulsion_interval(0, 60)
    rocket_dv = 9.80665 * 200 * np.log(100.0 / x[6])
    force_direction = np.array([4, 2, -3]) / np.sqrt(29)
    prescribed_dv = np.array([0.003, 0, -0.001]) * (46.2 - 21.1)
    assert integrated == pytest.approx(rocket_dv + np.linalg.norm(prescribed_dv))
    np.testing.assert_allclose(average * 60000, rocket_dv * force_direction + prescribed_dv)
    assert peak == pytest.approx(np.sqrt(29) / (1000 * x[6]))


@pytest.mark.parametrize("change", ["dry_mass", "overlap", "nonfinite", "unknown_object", "duration"])
def test_invalid_burn_schedule(change):
    data = powered()
    schedules = data["simulator"]["planetary"]["propulsion"]
    entry = schedules["probe"]
    if change == "dry_mass":
        entry["dry_mass_kg"] = 100.0
    elif change == "overlap":
        entry["burns"][1]["start_s"] = 20.0
    elif change == "nonfinite":
        entry["burns"][0]["isp_s"] = float("nan")
    elif change == "unknown_object":
        schedules["absent"] = entry
    else:
        entry["burns"][-1]["end_s"] = 121.0
    with pytest.raises(ValueError):
        scenario_config_from_dict(data)


def test_two_event_replay_and_both_consumer_frames():
    problem = load_problem(FIXTURE)
    assert not problem.evaluate(problem.initial)["converged"]
    solved = problem.solve()
    assert solved["converged"]
    replay = problem.evaluate(solved["decisions"])
    assert replay["encounters"] == solved["encounters"]
    refined = deepcopy(problem.data)
    refined["scenario"]["simulator"]["dt_s"] /= 2
    assert PlanetaryEncounterProblem(refined, FIXTURE).evaluate(solved["decisions"])["converged"]
    cfg = problem._config(problem.data["scenario"])
    for event, row in zip(problem.data["encounters"][:2], replay["encounters"][:2], strict=True):
        vehicle = event["vehicle"]
        plan = create_runtime(vehicle, cfg.objects[vehicle], cfg).dynamics.orbit_propagator.plan
        packet = row["handoffs"][vehicle]
        axes = "GCRF" if packet["destination_center_id"] == 399 else None
        init = consumer_initial_conditions(plan, packet, earth_axes=axes)
        sim = init["simulator"] | {"duration_s": 10, "dt_s": 1}
        if sim["central_body"] == "mars":
            frame = {"model": "resource", "data_path": str(FIXTURE.parent / "mars_rotation.json")}
            sim["planetary"].update(gravity_frame=frame, atmosphere_frame=frame)
        receiver = {
            "scenario_name": "receiving_arc",
            "simulator": sim,
            "objects": {
                vehicle: {"kind": "satellite", "specs": init["specs"], "initial_state": init["initial_state"]}
            },
        }
        local = scenario_config_from_dict(receiver)
        assert verify_consumer_initial_conditions(plan, packet, local, earth_axes=axes)["verified"]
        changed = deepcopy(packet)
        changed["state_km_km_s"][4] += 1e-5
        with pytest.raises(ValueError, match="mismatch"):
            verify_planetary_handoff(plan, changed)
        local.objects[vehicle].initial_state[next(iter(init["initial_state"]))][0] += 0.01
        with pytest.raises(ValueError, match="differs"):
            verify_consumer_initial_conditions(plan, packet, local, earth_axes=axes)
    # All objects remain on the same absolute clock, including the late Mars release.
    end = replay["encounters"][-1]
    assert abs(end["range_km"] - 5000) < 2.0


def test_encounter_needs_velocity_match_and_exhausted_budget_fails():
    problem = load_problem(FIXTURE)
    raw = deepcopy(problem.data)
    raw.update(max_evaluations=1)
    solved = PlanetaryEncounterProblem(raw, FIXTURE).solve()
    assert not solved["converged"]
    assert solved["design_evaluations"] == 1
    raw["encounters"][0]["elapsed_s"] = -1
    with pytest.raises(ValueError, match="Epoch"):
        PlanetaryEncounterProblem(raw, FIXTURE)


def test_invalid_translation_epoch_and_origin():
    cfg = scenario_config_from_dict(powered())
    plan = create_runtime("probe", cfg.objects["probe"], cfg).dynamics.orbit_propagator.plan
    options = dict(
        object_id="probe", state=[4000, 0, 0, 0, 3, 0], mass_kg=100.0, destination_center_id=499, elapsed_s=10.0
    )
    for update in ({"elapsed_s": 121.0}, {"destination_center_id": 399}):
        with pytest.raises(ValueError):
            export_planetary_handoff(plan, **(options | update))


def test_handoff_rejects_different_vehicle_with_same_mass_and_environment():
    raw = powered()
    raw["objects"]["peer"] = deepcopy(raw["objects"]["probe"])
    cfg = scenario_config_from_dict(raw)
    plans = {oid: create_runtime(oid, obj, cfg).dynamics.orbit_propagator.plan for oid, obj in cfg.objects.items()}
    packet = export_planetary_handoff(
        plans["probe"], object_id="probe", state=[4000, 0, 0, 0, 3, 0], mass_kg=100.0,
        destination_center_id=499, elapsed_s=0.0,
    )
    with pytest.raises(ValueError, match="object identity"):
        verify_planetary_handoff(plans["peer"], packet)


def test_joint_burn_time_and_direction_decisions():
    raw = powered()
    # Both cooperative vehicles start on the same Mars-centered trajectory.
    raw["objects"]["peer"] = deepcopy(raw["objects"]["probe"])
    schedules = raw["simulator"]["planetary"]["propulsion"]
    schedules["peer"] = deepcopy(schedules["probe"])
    schedules["probe"]["burns"][0]["end_s"] -= 2.0
    proper = schedules["peer"]["burns"][0]["thrust_j2000_n"]
    angle = np.deg2rad(5.0)
    schedules["probe"]["burns"][0]["thrust_j2000_n"] = [
        np.cos(angle) * proper[0] - np.sin(angle) * proper[1],
        np.sin(angle) * proper[0] + np.cos(angle) * proper[1],
        proper[2],
    ]
    # Keep the adjoining burn clear across the complete solver box.
    for schedule in schedules.values():
        schedule["burns"][1]["start_s"] = 25.0
    data = {
        "schema": "oel.planetary_encounter_problem.v1",
        "scenario": raw,
        "releases": {oid: {"elapsed_s": 0.0, "center_id": 499} for oid in raw["objects"]},
        "encounters": [
            {
                "name": "cooperative_match",
                "vehicle": "probe",
                "partner": "peer",
                "elapsed_s": 60.0,
                "position_tolerance_km": 1e-6,
                "velocity_tolerance_km_s": 1e-8,
            }
        ],
        "variables": [
            {"vehicle": "probe", "burn": 0, "field": "end_s", "lower": 17.0, "upper": 24.0},
            {"vehicle": "probe", "burn": 0, "field": "azimuth_deg", "lower": 10.0, "upper": 40.0},
        ],
    }
    problem = PlanetaryEncounterProblem(data, FIXTURE)
    assert not problem.evaluate(problem.initial)["converged"]
    result = problem.solve()
    assert result["converged"]
    assert abs(result["decisions"][0] - 21.1) < 0.001


def test_encounter_cli_materializes_a_pair_and_rejects_changed_evidence(tmp_path):
    import json

    from sim.pro_trajectory_optimization.__main__ import main

    solution = tmp_path / "solution.json"
    assert main(["encounters", "solve", str(FIXTURE), "--output", str(solution)]) == 0
    local = tmp_path / "earth.yaml"
    command = [
        "encounters",
        "materialize",
        str(FIXTURE),
        str(solution),
        "--event",
        "earth_check",
        "--duration-s",
        "20",
        "--dt-s",
        "1",
        "--output",
        str(local),
    ]
    with pytest.raises(ValueError, match="axes conflict"):
        main(command + ["--earth-axes", "EME2000"])
    assert not local.exists()
    assert main(command) == 0
    doc = json.loads(local.read_text())
    assert doc["simulator"]["central_body"] == "earth"
    assert doc["simulator"]["initial_jd_utc"] == pytest.approx(2464900.5 + 120 / 86400, abs=1e-9, rel=0)
    assert set(doc["objects"]) == {"earth_reference", "earth_probe"}
    with pytest.raises(FileExistsError):
        main(command)
    changed = json.loads(solution.read_text())
    changed["solution"]["decisions"][0] += 0.0001
    solution.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="digest mismatch"):
        main(["encounters", "replay", str(FIXTURE), str(solution)])
