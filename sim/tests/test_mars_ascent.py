"""Mars ascent frame, atmosphere, staging, continuous cutoff and cooperative handoff."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from sim.config.scenario.loader import load_simulation_yaml_bytes
from sim.core.models import Command
from sim.dynamics.planetary.runtime import create_runtime
from sim.pro_trajectory_optimization.mars_insertion import fit_insertion, orbit_conditions
from sim.pro_trajectory_optimization.planetary import PlanetaryEncounterProblem, load_problem
from sim.rocket.mars_ascent import MARS, MarsAscentProblem
from sim.rocket.mars_climate import THERMO, WINDS, import_column
from sim.utils.quaternion import quaternion_to_dcm_bn

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/workflows/planetary_encounters"
ASCENT = EXAMPLES / "mars_ascent.json"


def altered(tmp, **changes):
    data = json.loads(ASCENT.read_text())
    for key in ("atmosphere", "rotation"):
        data[key]["data_path"] = str(EXAMPLES / data[key]["data_path"])
    data.update(changes)
    path = tmp / "ascent.json"
    path.write_text(json.dumps(data))
    return MarsAscentProblem(path)


def test_pad_rotation_geodetic_normal_and_air():
    p = MarsAscentProblem(ASCENT)
    f, t = p.flight, 6.0
    pad = f.hold_on_launch_pad(f.initial_state(), t_s=t)
    r = pad.position_eci_km
    fixed_r, rate = f.rotation.evaluate(t)
    h = 0.1
    derivative = (f._pad_pose(t + h)[0] - f._pad_pose(t - h)[0]) / (2 * h)
    np.testing.assert_allclose(derivative, pad.velocity_eci_km_s, rtol=0, atol=4e-7)
    np.testing.assert_allclose(fixed_r @ pad.velocity_eci_km_s + rate @ r, np.zeros(3), atol=1e-14)
    height, (_, _, up) = f.local_frame(pad)
    assert abs(height) < 1e-9
    np.testing.assert_allclose(quaternion_to_dcm_bn(pad.attitude_quat_bn)[0], up, atol=1e-12)
    _, air, (relative, _) = f._atmosphere(pad)
    assert air["pressure_pa"] == pytest.approx(610)
    assert air["density_kg_m3"] == pytest.approx(610 / (188.92 * 210))
    np.testing.assert_allclose(relative, np.zeros(3), atol=1e-10)


def test_program_boundaries_do_not_create_roundoff_steps(tmp_path):
    p = altered(tmp_path, cutoff_s=1.25, dt_s=0.1, program=[[0, 90, 1], [1, 90, 0.5], [1.25, 85, 1]])
    samples = p.run()["samples"]
    assert len(samples) == 13
    assert samples[9]["elapsed_s"] == samples[10]["step_start_s"] == 1.0
    assert samples[9]["throttle"] == 1 and samples[10]["throttle"] == 0.5
    assert samples[-1]["elapsed_s"] == 1.25


def test_program_rejects_boolean_commands(tmp_path):
    with pytest.raises(ValueError, match="program"):
        altered(tmp_path, cutoff_s=1.0, program=[[0, 90, True], [1, 90, 0]])


def test_vacuum_handoff_excludes_the_atmosphere_table_endpoint():
    p = MarsAscentProblem(ASCENT)
    ceiling = p.flight.atmosphere.heights[-1]
    for height in (ceiling, ceiling + 5e-10, ceiling + 1e-6):
        sample = p.flight.atmosphere.sample([p.flight.a + height, 0, 0])
        assert p.cutoff_above_atmosphere({"altitude_km": height}) == (not sample.within_domain)


def test_single_stage_exhaustion_is_off_grid_and_weak_launch_fails(tmp_path):
    vehicle = dict(
        payload_mass_kg=100,
        stages=[
            dict(
                name="test",
                dry_mass_kg=10,
                propellant_mass_kg=1.0,
                diameter_m=1,
                length_m=2,
                vacuum_thrust_n=1000,
                sea_level_thrust_n=1000,
                vacuum_isp_s=200,
                sea_level_isp_s=200,
            )
        ],
    )
    p = altered(tmp_path, vehicle=vehicle, dt_s=0.7)
    result = p.run()
    assert result["reason"] == "propellant_exhaustion" and result["energy_target_met"] is False
    assert result["elapsed_tai_s"] == pytest.approx(200 * 9.80665 / 1000, abs=1e-10)
    assert result["mass_kg"] == pytest.approx(100.0)
    assert result["post_cutoff_engine"] is None
    with pytest.raises(ValueError, match="failed"):
        p.coast_scenario(result, 60, 1, tmp_path / "coast.yaml")
    vehicle["stages"][0].update(vacuum_thrust_n=20, sea_level_thrust_n=20)
    assert altered(tmp_path, vehicle=vehicle).run()["reason"] == "below_launch_surface"


def test_energy_and_coast_against_independent_point_mass(tmp_path):
    p = MarsAscentProblem(ASCENT)
    result = p.run()
    assert result["reason"] == "energy_cutoff"
    assert result["specific_energy_km2_s2"] == pytest.approx(p.target, abs=1e-11)
    assert len(result["staging"]) == 1
    assert result["mass_kg"] == pytest.approx(1700 + result["propellant_remaining_kg"][1])
    assert result["post_cutoff_engine"]["minimum_mass_kg"] == pytest.approx(1700)
    assert result["ideal_remaining_vacuum_delta_v_m_s"] == pytest.approx(
        360 * 9.80665 * np.log(result["mass_kg"] / 1700)
    )
    assert result["peak_sampled_dynamic_pressure_pa"] > 100
    out = tmp_path / "coast.yaml"
    scenario = p.coast_scenario(result, 60, 1, out)
    cfg = load_simulation_yaml_bytes(json.dumps(scenario).encode(), source_path=out)
    agent = create_runtime("mav", cfg.objects["mav"], cfg)
    x = np.array(result["state_km_km_s"])
    np.testing.assert_array_equal(np.r_[agent.truth.position_eci_km, agent.truth.velocity_eci_km_s], x)
    independent = solve_ivp(
        lambda t, y: np.r_[y[3:], -MARS.mu_km3_s2 * y[:3] / np.linalg.norm(y[:3]) ** 3],
        [0, 60],
        x,
        method="DOP853",
        rtol=1e-13,
        atol=1e-13,
    ).y[:, -1]
    truth = agent.dynamics.step(agent.truth, Command.zero(), {}, 60.0)
    np.testing.assert_allclose(np.r_[truth.position_eci_km, truth.velocity_eci_km_s], independent, atol=3e-9, rtol=0)
    result["state_km_km_s"][0] += 0.01
    with pytest.raises(ValueError, match="fresh propagation"):
        p.coast_scenario(result, 60, 1, out)


def test_encounter_preserves_ascent_and_stage_budget():
    path = EXAMPLES / "mars_ascent_coast.json"
    problem = load_problem(path)
    result = problem.evaluate([])
    event = result["encounters"][-1]
    assert result["converged"] and event["range_km"] == pytest.approx(0.1, abs=0.002)
    assert event["position_margin_km"] == pytest.approx(1 - event["range_km"])
    assert event["velocity_margin_m_s"] > 4.99
    assert result["releases"]["mav"]["center_id"] == 499
    data = json.loads(path.read_text())
    data["variables"] = [dict(vehicle="mav", field="release_state", component=3, lower=-10, upper=10)]
    with pytest.raises(ValueError, match="is fixed"):
        PlanetaryEncounterProblem(data, path)
    del data["variables"]
    schedule = {"dry_mass_kg": 1700.01, "burns": [dict(start_s=361, end_s=362, isp_s=360, thrust_j2000_n=[0, 10, 0])]}
    data["scenario"]["simulator"]["planetary"]["propulsion"] = {"mav": schedule}
    corrected = PlanetaryEncounterProblem(data, path).evaluate([])
    mass = corrected["encounters"][-1]["handoffs"]["mav"]["mass_kg"]
    assert mass == pytest.approx(result["mars_ascents"]["mav"]["mass_kg"] - 10 / (360 * 9.80665))
    reserve = corrected["encounters"][-1]["ascent_propulsion"]["mav"]
    assert reserve["correction_propellant_used_kg"] == pytest.approx(10 / (360 * 9.80665))
    assert reserve["attached_stage_propellant_remaining_kg"] == pytest.approx(mass - 1700)
    schedule["dry_mass_kg"] = 1400
    with pytest.raises(ValueError, match="preserve carried mass"):
        PlanetaryEncounterProblem(data, path).evaluate([])


def test_orbit_design_replays_and_reports_infeasible(tmp_path):
    design = json.loads((EXAMPLES / "mars_insertion_design.json").read_text())
    design["ascent_path"] = str(ASCENT)
    path = tmp_path / "design.json"
    out = tmp_path / "fitted.json"
    path.write_text(json.dumps(design))
    summary = fit_insertion(path, out)
    assert summary["converged"]
    result = MarsAscentProblem(out).run()
    rp, radial = orbit_conditions(result["state_km_km_s"])
    assert abs(rp - design["periapsis_radius_km"]) < design["radius_tolerance_km"]
    assert abs(radial - design["radial_speed_km_s"]) < design["speed_tolerance_km_s"]
    design.update(periapsis_radius_km=1000000, max_evaluations=1)
    path.write_text(json.dumps(design))
    assert not fit_insertion(path, tmp_path / "infeasible.json")["converged"]
    assert not (tmp_path / "infeasible.json").exists()


def test_climate_import_rejects_truncated_header(tmp_path):
    thermal = tmp_path / "thermal.txt"
    thermal.write_text("### MCD_v6.2 synthetic test\n")
    with pytest.raises(ValueError, match="MCD"):
        import_column(thermal, tmp_path / "wind.txt")


def test_climate_import_wind_sound_speed_and_site_identity(tmp_path):
    def write(name, fields, values):
        path = tmp_path / name
        path.write_text(
            "".join(
                "### MCD_v6.2 synthetic test\n### JD 2465202.5. Latitude 0N. Longitude 0E.\n"
                f"### Column 1 is height above surface (m)\n### Column 2 is {field}\n0.1 {v}\n1000.1 {w}\n"
                for field, (v, w) in zip(fields, values)
            )
        )
        return path

    thermal = write("t.txt", THERMO, [(200, 190), (600, 300), (0.015, 0.008), (3396190.0, 3397190.0)])
    winds = write("w.txt", WINDS, [(2, 3), (4, 5), (6, 7), (800, 800)])
    column = import_column(thermal, winds)
    np.testing.assert_allclose(column["wind_body_m_s"][0], [-6, 2, 4])
    assert column["sound_speed_m_s"][0] == pytest.approx(np.sqrt((800 / 600) * 600 / 0.015))
    at = tmp_path / "column.json"
    at.write_text(json.dumps(column))
    selection = dict(model="table", data_path=str(at), out_of_domain="vacuum_above")
    with pytest.raises(ValueError, match="do not match launch"):
        altered(tmp_path, atmosphere=selection)
    p = altered(
        tmp_path, atmosphere=selection, site=dict(latitude_deg=0, longitude_deg=0, altitude_km=0, azimuth_deg=90)
    )
    f = p.flight
    pad = f.initial_state()
    _, _, (v, wind) = f._atmosphere(pad)
    np.testing.assert_allclose(v, -wind, atol=2e-13)
    assert np.linalg.norm(v) == pytest.approx(np.sqrt(56))
    column["temperature_k"][0] = -1
    at.write_text(json.dumps(column))
    with pytest.raises(ValueError, match="thermodynamic columns"):
        altered(tmp_path, atmosphere=selection)
    winds.write_text(winds.read_text().replace("0N.", "1N."))
    with pytest.raises(ValueError, match="common grid"):
        import_column(thermal, winds)


def test_pad_hold_changes_launch_location_without_consuming_fuel(tmp_path):
    ref = MarsAscentProblem(ASCENT).run()
    delayed = altered(tmp_path, pad_hold_s=2.0).run()
    assert delayed["elapsed_tai_s"] - ref["elapsed_tai_s"] == pytest.approx(2, abs=1e-4)
    assert np.linalg.norm(np.subtract(delayed["liftoff_state_km_km_s"][:3], ref["liftoff_state_km_km_s"][:3])) > 0.45
    assert delayed["mass_kg"] == pytest.approx(ref["mass_kg"], abs=0.001)


def test_first_powered_interval_matches_pressure_corrected_thrust_and_mars_gravity():
    problem = MarsAscentProblem(ASCENT)
    f = problem.flight
    pad = f.initial_state()
    dt = 0.05
    state = f.step(pad, f.command_at(pad, 90.0, 1.0), dt)
    stage = f.vehicle_cfg.stack.stages[0]
    ratio = 610.0 / 101325.0
    thrust = (1 - ratio) * stage.vacuum_thrust_n + ratio * stage.sea_level_thrust_n
    isp = (1 - ratio) * stage.vacuum_isp_s + ratio * stage.sea_level_isp_s
    dm = dt * thrust / (isp * 9.80665)
    assert state.mass_kg == pytest.approx(pad.mass_kg - dm, abs=1e-10)
    assert state._last_step_thrust_n == pytest.approx(thrust)
    _, (_, _, up) = f.local_frame(pad)
    acceleration = thrust * up / (1000 * (pad.mass_kg - dm / 2))
    initial = np.r_[pad.position_eci_km, pad.velocity_eci_km_s]
    ref = solve_ivp(
        lambda t, y: np.r_[y[3:], -MARS.mu_km3_s2 * y[:3] / np.linalg.norm(y[:3]) ** 3 + acceleration],
        [0, dt],
        initial,
        rtol=1e-13,
        atol=1e-13,
        method="DOP853",
    ).y[:, -1]
    np.testing.assert_allclose(np.r_[state.position_eci_km, state.velocity_eci_km_s], ref, atol=1e-10, rtol=0)
