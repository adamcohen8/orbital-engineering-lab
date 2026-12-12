"""Rocket resource validation and runtime acceptance checks."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sim.config import scenario_config_from_dict
from sim.public_api.session import SimulationSession


def _rocket_case(tmp_path, *, duration_s: float = 2.0) -> dict:
    source = Path(__file__).resolve().parents[2] / "configs/rocket_ascent_smoke.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw["scenario_name"] = "rocket_resource_acceptance"
    raw["outputs"]["output_dir"] = str(tmp_path / "outputs")
    raw["outputs"]["plots"]["enabled"] = False
    raw["outputs"]["stats"]["print_summary"] = False
    raw["simulator"].update({"duration_s": duration_s, "dt_s": 1.0, "initial_jd_utc": 2461303.5})
    raw["simulator"]["environment"] = {
        "atmosphere_env": {},
        "sun_pos_eci_km": [149597870.7, 0.0, 0.0],
        "srp_shadow_model": "none",
    }
    raw["objects"]["rocket"]["specs"]["numeric_backend"] = "python"
    return raw


def _power(*, baseline_load_w: float = 20.0, max_charge_w: float = 1000.0) -> dict:
    return {
        "enabled": True,
        "panels": [{"area_m2": 10.0, "normal_body": [1.0, 0.0, 0.0], "efficiency": 0.2}],
        "baseline_load_w": baseline_load_w,
        "battery_capacity_wh": 10.0,
        "initial_soc": 0.5,
        "conversion_efficiency": 0.95,
        "charge_efficiency": 0.95,
        "discharge_efficiency": 0.95,
        "max_charge_w": max_charge_w,
        "max_discharge_w": 1000.0,
        "max_step_s": 0.5,
        "load_heat_fraction": 1.0,
    }


def _network() -> dict:
    return {
        "load_node": "body",
        "loss_node": "body",
        "nodes": [{"id": "body", "heat_capacity_j_k": 10000.0, "initial_temperature_k": 300.0}],
        "links": [],
        "surfaces": [{
            "id": "face",
            "node": "body",
            "area_m2": 1.0,
            "normal_body": [1.0, 0.0, 0.0],
            "solar_absorptivity": 0.0,
            "infrared_emissivity": 0.0,
        }],
    }


def test_rocket_power_only_advances_battery_and_load(tmp_path) -> None:
    raw = _rocket_case(tmp_path)
    raw["objects"]["rocket"]["specs"]["power"] = _power()

    config = scenario_config_from_dict(raw)
    result = SimulationSession(config).run()
    rows = result.payload["spacecraft_resources"]["rocket"]

    assert rows[0]["battery_energy_wh"] == pytest.approx(5.0)
    assert rows[-1]["load_served_w"] == pytest.approx(20.0)
    assert rows[-1]["unmet_load_w"] == pytest.approx(0.0)
    assert rows[-1]["battery_energy_wh"] > rows[0]["battery_energy_wh"]
    assert "temperature_k" not in rows[-1]


def test_rocket_network_control_routes_heat_and_withholds_load(tmp_path) -> None:
    raw = _rocket_case(tmp_path, duration_s=4.0)
    specs = raw["objects"]["rocket"]["specs"]
    specs["thermal"] = {"enabled": True, "max_step_s": 0.5, "network": _network()}
    specs["power"] = _power(baseline_load_w=0.0, max_charge_w=0.0)
    specs["power"]["panels"][0]["efficiency"] = 0.0
    specs["power"]["initial_soc"] = 1.0
    specs["power"]["controlled_loads"] = [{
        "id": "payload",
        "baseline_load_w": 200.0,
        "heat_fraction": 1.0,
        "heat_node_id": "body",
        "thermal_control": {
            "node_id": "body",
            "maximum_temperature_k": 300.01,
            "restart_temperature_k": 300.0,
            "response": "suspend",
            "tick_s": 0.5,
        },
    }]

    config = scenario_config_from_dict(raw)
    result = SimulationSession(config).run()
    row = result.payload["spacecraft_resources"]["rocket"][-1]

    assert row["thermal_node.body.temperature_k"] > 300.0
    assert row["resource_control.payload.trip_count"] >= 1.0
    assert row["resource_load.payload.withheld_energy_j"] > 0.0
    assert row["resource_load.payload.heat_w"] == pytest.approx(0.0)
    assert row["battery_energy_wh"] < 10.0


def test_rocket_thermal_resources_require_network(tmp_path) -> None:
    raw = _rocket_case(tmp_path)
    raw["objects"]["rocket"]["specs"]["thermal"] = {
        "enabled": True,
        "initial_temperature_k": 300.0,
        "heat_capacity_j_k": 1000.0,
        "projected_area_m2": 1.0,
        "radiating_area_m2": 1.0,
        "solar_absorptivity": 0.0,
        "infrared_emissivity": 0.0,
        "max_step_s": 1.0,
    }

    with pytest.raises(ValueError, match="rocket thermal resources require a thermal network"):
        scenario_config_from_dict(raw)


def test_rocket_controlled_power_load_requires_thermal_node(tmp_path) -> None:
    raw = _rocket_case(tmp_path)
    power = _power()
    power["controlled_loads"] = [{
        "id": "payload",
        "baseline_load_w": 10.0,
        "heat_fraction": 1.0,
        "thermal_control": {
            "node_id": "body",
            "maximum_temperature_k": 310.0,
            "response": "suspend",
        },
    }]
    raw["objects"]["rocket"]["specs"]["power"] = power

    with pytest.raises(ValueError, match="heat_node_id must reference a declared thermal node"):
        scenario_config_from_dict(raw)
