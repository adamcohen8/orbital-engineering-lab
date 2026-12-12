"""End-to-end evidence for table loads and battery-powered rocket instruments."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.config import scenario_config_from_dict
from sim.public_api.session import SimulationSession


def _document(tmp_path):
    source = Path(__file__).resolve().parents[2] / "examples/configs/public_rocket_coupled_resources.yaml"
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    document["outputs"]["output_dir"] = str(tmp_path / "flight")
    return document


def test_saved_launch_balances_table_force_heat_and_served_energy(tmp_path):
    """Use independent identities from the synthetic fixture at all accepted intervals."""
    document = _document(tmp_path)
    result = SimulationSession(scenario_config_from_dict(document)).run()
    metrics = result.payload["rocket_metrics"]
    q, mach = np.asarray(metrics["q_dyn_pa"]), np.asarray(metrics["mach"])
    assert q[-1] > 0
    # Reference area is 2 m². The two drag knots define CD = 0.4 + Mach / 10.
    np.testing.assert_allclose(metrics["aero_force_n"], 2 * q * (0.4 + 0.1 * mach), atol=1e-10)
    np.testing.assert_allclose(metrics["aero_moment_nm"], 0.0)
    history = result.payload["spacecraft_resources"]["launcher"]
    assert len(history) == 5
    for sample in history:
        # The instrument and skin are isolated and each has only one source.
        served = 10.0 * min(sample["time_s"], 2.0)
        assert (1.0 - sample["battery_energy_wh"]) * 3600 == pytest.approx(served, abs=1e-9)
        assert (sample["thermal_node.instrument.temperature_k"] - 300) * 10 == pytest.approx(served)
        absorbed = sample["atmospheric_heat_energy_j"]
        assert (sample["thermal_node.skin.temperature_k"] - 300) * 1000 == pytest.approx(absorbed, abs=1e-8)
    assert history[-1]["atmospheric_heat_energy_j"] > 0
    assert history[-1]["resource_load.camera.withheld_energy_j"] == pytest.approx(20)
    review = result.review()
    assert review.query(
        "SELECT object_id, time_s, component_id, value FROM resource_events "
        "WHERE kind = 'thermal_limit' AND status = 'suspend' AND load_id = 'camera'"
    ).rows == [{"object_id": "launcher", "time_s": 2.0, "component_id": "instrument", "value": 302.0}]
    # Ledger energy columns are running totals. Integrate interval power independently.
    assert review.query(
        "SELECT COUNT(*) AS intervals, SUM(served_w * (time_s - interval_start_s)) AS served_j, "
        "SUM(withheld_w * (time_s - interval_start_s)) AS withheld_j FROM resource_loads "
        "WHERE object_id = 'launcher' AND load_id = 'camera'"
    ).rows == [{"intervals": 16, "served_j": 20.0, "withheld_j": 20.0}]
    assert review.query(
        "SELECT value FROM rocket_metrics WHERE object_id = 'launcher' "
        "AND metric_name = 'aero_force_n' AND time_s = 4"
    ).rows[0]["value"] == pytest.approx(metrics["aero_force_n"][-1])


@pytest.mark.parametrize(("section", "key", "value", "error"), [
    ("rocket", "aero_model_enabled", False, "aero_model_enabled"),
    ("rocket", "use_stagewise_aero_geometry", True, "use_stagewise_aero_geometry"),
    ("rocket", "area_ref_m2", 10, "area_ref_m2"),
    ("rocket", "cd", 0.3, "duplicate aero"),
    ("rocket", "aero", {"cd_base": 0.2}, "duplicate aero"),
    ("aero", "drag_area_m2", 1, "drag_area_m2"),
    ("aero", "cd_base", 0.3, "cd_base"),
    ("specs", "cl", 0.2, "duplicate aero"),
    ("specs", "cp_offset_body_m", [0, 0, 0], "cp_offset_body_m"),
])
def test_rocket_rejects_ambiguous_table_configuration(tmp_path, section, key, value, error):
    doc = _document(tmp_path)
    specs = doc["objects"]["launcher"]["specs"]
    sections = {"specs": specs, "aero": specs["aero"], "rocket": doc["simulator"]["dynamics"]["rocket"]}
    sections[section][key] = value
    with pytest.raises(ValueError, match=error):
        scenario_config_from_dict(doc)


@pytest.mark.parametrize("location", ["specs", "dynamics", "dynamics_aero"])
def test_misplaced_table_cannot_silently_select_legacy_aerodynamics(tmp_path, location):
    doc = _document(tmp_path)
    rocket = doc["simulator"]["dynamics"]["rocket"]
    specs = doc["objects"]["launcher"]["specs"]
    section = {"specs": specs, "dynamics": rocket, "dynamics_aero": rocket.setdefault("aero", {})}[location]
    section["coefficient_table"] = specs["aero"].pop("coefficient_table")
    with pytest.raises(ValueError, match="specs.aero"):
        scenario_config_from_dict(doc)


def test_table_navigation_and_mechanical_step_use_same_wind_angles(tmp_path):
    from sim.rocket.navigation import build_rocket_nav_state
    from sim.single_run import _SingleRunEngine

    doc = _document(tmp_path)
    doc["simulator"]["dynamics"]["rocket"]["wind_enu_m_s"] = [5.0, 4.0, 0.0]
    engine = _SingleRunEngine(scenario_config_from_dict(doc))
    agent = engine.agents["launcher"]
    sim = agent.rocket_sim
    nav = build_rocket_nav_state(agent.rocket_state, sim.sim_cfg, sim.vehicle_cfg)
    engine.step()
    state = agent.rocket_state
    assert abs(nav.alpha_deg) > 1
    assert state._last_step_alpha_deg == pytest.approx(nav.alpha_deg)
    assert state._last_step_beta_deg == pytest.approx(nav.beta_deg)
    assert state._last_step_q_dyn_pa == pytest.approx(nav.dynamic_pressure_pa)


def test_rocket_power_shortfall_on_pad_persists_across_launch(tmp_path):
    from sim.single_run import _SingleRunEngine

    doc = _document(tmp_path)
    doc["objects"]["launcher"]["specs"]["power"]["max_discharge_w"] = 2
    engine = _SingleRunEngine(scenario_config_from_dict(doc))
    engine._run_agent_decision = lambda ctx: {"launch_authorized": ctx.t_s >= 2}
    while not engine.done:
        engine.step()
    rows = engine.build_run_payload()["spacecraft_resources"]["launcher"]
    for sample in rows[1:]:
        time = sample["time_s"]
        assert sample["resource_load.camera.served_energy_j"] == pytest.approx(2 * time)
        assert sample["resource_load.camera.unmet_energy_j"] == pytest.approx(8 * time)
        assert sample["thermal_node.instrument.temperature_k"] == pytest.approx(300 + 0.2 * time)
        assert sample["resource_control.camera.trip_count"] == 0


def test_rocket_table_owns_drag_and_defaults_to_fixed_geometry(tmp_path):
    from sim.single_run import _SingleRunEngine

    def fly(orbit_drag):
        doc = _document(tmp_path)
        dynamics = doc["simulator"]["dynamics"]
        dynamics["rocket"].pop("use_stagewise_aero_geometry")
        doc["simulator"]["environment"]["atmosphere_model"] = "ussa1976"
        dynamics["orbit"]["drag"] = orbit_drag
        engine = _SingleRunEngine(scenario_config_from_dict(doc))
        agent = engine.agents["launcher"]
        assert agent.rocket_sim.sim_cfg.use_stagewise_aero_geometry is False
        while not engine.done:
            engine.step()
        return agent.rocket_state

    first, second = fly(False), fly(True)
    assert first._last_step_aero_force_n > 0
    np.testing.assert_array_equal(first.position_eci_km, second.position_eci_km)
    np.testing.assert_array_equal(first.velocity_eci_km_s, second.velocity_eci_km_s)


def test_rocket_table_rejects_flight_outside_declared_domain(tmp_path):
    doc = _document(tmp_path)
    table = doc["objects"]["launcher"]["specs"]["aero"]["coefficient_table"]
    table["axes"]["mach"] = [0.0, 0.0001]
    with pytest.raises(ValueError, match="Out of coefficient domain: mach"):
        SimulationSession(scenario_config_from_dict(doc)).run()


@pytest.mark.parametrize(("topic", "field"), [
    ("rocket power", "specs.power"),
    ("rocket aero table", "specs.aero.coefficient_table"),
])
def test_help_points_to_combined_rocket_example(topic, field):
    from sim.config.help import format_config_help

    help_text = format_config_help(topic)
    assert field in help_text
    assert "public_rocket_coupled_resources.yaml" in help_text


def test_stage_change_preserves_table_and_retained_instrument_state(tmp_path):
    from sim.single_run import _SingleRunEngine

    engine = _SingleRunEngine(scenario_config_from_dict(_document(tmp_path)))
    agent = engine.agents["launcher"]
    engine.step()
    state = agent.rocket_state
    assert state.active_stage_index == 0
    # Put the fixture just before depletion so staging occurs during the next interval.
    state.mass_kg -= state.stage_prop_remaining_kg[0] - 1.0
    state.stage_prop_remaining_kg[0] = 1.0
    engine.step()
    assert agent.rocket_state.active_stage_index == 1
    while not engine.done:
        engine.step()
    final = agent.rocket_state
    assert final._last_step_q_dyn_pa > 0
    assert final._last_step_aero_force_n == pytest.approx(
        2 * final._last_step_q_dyn_pa * (0.4 + 0.1 * final._last_step_mach)
    )
    row = engine.build_run_payload()["spacecraft_resources"]["launcher"][-1]
    assert row["thermal_node.instrument.temperature_k"] == pytest.approx(302.0)
    assert row["resource_load.camera.served_energy_j"] == pytest.approx(20)
    assert row["resource_load.camera.withheld_energy_j"] == pytest.approx(20)
    assert row["resource_control.camera.trip_count"] == 1
    assert (1 - row["battery_energy_wh"]) * 3600 == pytest.approx(20)
