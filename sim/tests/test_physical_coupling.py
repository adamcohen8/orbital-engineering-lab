from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.core.models import StateTruth
from sim.dynamics import (
    CouplingConnection,
    CouplingGraph,
    CouplingGraphError,
    CouplingModel,
    CouplingPort,
)
from sim.spacecraft_resources import SpacecraftResources
from sim.spacecraft_resources.model import validate_resource_specs


def _model(model_id: str, *, input_units: str = "W") -> CouplingModel:
    return CouplingModel(
        model_id,
        f"test.{model_id}",
        ports=(
            CouplingPort(model_id, "out", "output", "W"),
            CouplingPort(model_id, "in", "input", input_units),
        ),
    )


def test_coupling_graph_orders_source_before_consumer_and_rejects_cycles() -> None:
    source = _model("source")
    target = _model("target")
    graph = CouplingGraph()
    graph.add_model(source)
    graph.add_model(target)
    graph.connect(CouplingConnection(source.ports[0], target.ports[1], mode="sequential"))
    assert graph.execution_order() == ("source", "target")

    with pytest.raises(CouplingGraphError, match="cycle"):
        graph.connect(CouplingConnection(target.ports[0], source.ports[1], mode="one_way"))
        graph.validate()


def test_strong_feedback_requires_explicit_solver_owner() -> None:
    source = _model("source")
    target = _model("target")
    with pytest.raises(ValueError, match="solver_owner"):
        CouplingConnection(source.ports[0], target.ports[1], mode="strong")
    connection = CouplingConnection(
        source.ports[0], target.ports[1], mode="strong", solver_owner="test.solver"
    )
    graph = CouplingGraph({"source": source, "target": target}, [connection])
    assert graph.validate() == ("source", "target")


def test_atmospheric_heating_rejects_native_backend_until_external_port_exists() -> None:
    with pytest.raises(ValueError, match="numeric_backend=python"):
        validate_resource_specs(
            {
                "numeric_backend": "rust",
                "thermal": {
                    "enabled": True,
                    "initial_temperature_k": 290.0,
                    "heat_capacity_j_k": 1000.0,
                    "solar_absorptivity": 0.3,
                    "infrared_emissivity": 0.8,
                    "projected_area_m2": 1.0,
                    "radiating_area_m2": 1.0,
                    "atmospheric_heating": {"enabled": True, "area_m2": 0.2},
                },
                "power": {"enabled": False},
            }
        )


def _state(resources: SpacecraftResources, t_s: float, y_km: float, resource_state=None) -> StateTruth:
    return StateTruth(
        position_eci_km=np.array([6678.0, y_km, 0.0]),
        velocity_eci_km_s=np.array([0.0, 7.7, 0.0]),
        attitude_quat_bn=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_rate_body_rad_s=np.zeros(3),
        mass_kg=100.0,
        t_s=t_s,
        resource_state=resource_state if resource_state is not None else resources.initial_state(t_s),
    )


def _environment() -> dict:
    return {
        "atmosphere_model": "exponential",
        "exponential_reference_density_kg_m3": 1.0e-9,
        "exponential_reference_altitude_km": 400.0,
        "exponential_scale_height_km": 50.0,
        "srp_shadow_model": "none",
        "sun_pos_eci_km": np.array([149597870.7, 0.0, 0.0]),
    }


def test_trajectory_heating_couples_to_scalar_thermal_energy_once() -> None:
    resources = SpacecraftResources.from_specs(
        {
            "numeric_backend": "python",
            "aero": {"drag_area_m2": 1.0, "cd": 2.2, "nose_radius_m": 0.5},
            "thermal": {
                "enabled": True,
                "initial_temperature_k": 290.0,
                "heat_capacity_j_k": 1000.0,
                "solar_absorptivity": 0.3,
                "infrared_emissivity": 0.8,
                "projected_area_m2": 1.0,
                "radiating_area_m2": 1.0,
                "atmospheric_heating": {"enabled": True, "area_m2": 0.2},
            },
            "power": {"enabled": False},
        }
    )
    start = _state(resources, 0.0, 0.0)
    end = _state(resources, 10.0, 77.0, start.resource_state)
    end.resource_state = resources.advance(start, end, _environment(), 10.0)
    state = end.resource_state
    assert state is not None
    assert state["atmospheric_heat_w"] > 0.0
    # The heat-rate port is evaluated at each resource substep midpoint.  The
    # cumulative areal load and absorbed energy are therefore the authoritative
    # interval ledger; the final heat_w is only the final substep rate.
    assert state["atmospheric_heat_energy_j"] == pytest.approx(
        state["atmospheric_heat_load_j_m2"] * 0.2
    )
    assert state["atmospheric_heat_load_j_m2"] > 0.0
    assert state["thermal_balance_residual_w"] == pytest.approx(0.0, abs=1.0e-8)


def test_trajectory_heating_routes_to_declared_network_face(tmp_path) -> None:
    resources = SpacecraftResources.from_specs(
        {
            "numeric_backend": "python",
            "aero": {"drag_area_m2": 1.0, "cd": 2.2, "nose_radius_m": 0.5},
            "thermal": {
                "enabled": True,
                "max_step_s": 1.0,
                "atmospheric_heating": {"enabled": True, "face_id": "nose", "absorption_fraction": 0.5},
                "network": {
                    "nodes": [{"id": "body", "heat_capacity_j_k": 1000.0, "initial_temperature_k": 290.0}],
                    "links": [],
                    "surfaces": [{
                        "id": "nose", "node": "body", "area_m2": 0.2,
                        "normal_body": [1.0, 0.0, 0.0],
                        "solar_absorptivity": 0.3, "infrared_emissivity": 0.8,
                    }],
                },
            },
            "power": {"enabled": False},
        }
    )
    start = _state(resources, 0.0, 0.0)
    end = _state(resources, 10.0, 77.0, start.resource_state)
    end.resource_state = resources.advance(start, end, _environment(), 10.0)
    state = end.resource_state
    assert state is not None
    assert state["atmospheric_heat_w"] > 0.0
    assert state["thermal_face.nose.atmospheric_heat_w"] == pytest.approx(state["atmospheric_heat_w"])
    assert state["thermal_face.nose.atmospheric_heat_energy_j"] == pytest.approx(
        state["atmospheric_heat_energy_j"]
    )
    assert state["atmospheric_heat_energy_j"] == pytest.approx(
        state["atmospheric_heat_load_j_m2"] * 0.2 * 0.5
    )
    assert state["applied_heat_w"] == pytest.approx(state["atmospheric_heat_w"])
    assert state["thermal_balance_residual_w"] == pytest.approx(0.0, abs=1.0e-8)
    from sim.spacecraft_resources.artifacts import write_resource_artifacts

    artifacts = write_resource_artifacts(
        tmp_path,
        {"spacecraft": [start.resource_state, state]},
    )
    assert Path(artifacts["spacecraft_resources_csv"]).is_file()


def test_coupled_public_scenario_runs_and_writes_resource_evidence(tmp_path) -> None:
    """Exercise the supported YAML/runtime path, not only a direct model call."""
    from sim.config import scenario_config_from_dict
    from sim.public_api.session import SimulationSession

    config_path = Path(__file__).parents[2] / "configs" / "spacecraft_resources_demo.yaml"
    raw = yaml.safe_load(config_path.read_text())
    raw["scenario_name"] = "spacecraft_resources_coupled_test"
    raw["outputs"]["output_dir"] = str(tmp_path / "outputs")
    raw["outputs"]["review"]["enabled"] = True
    specs = raw["objects"]["spacecraft"]["specs"]
    specs["numeric_backend"] = "python"
    specs["aero"] = {"drag_area_m2": 1.0, "cd": 2.2, "nose_radius_m": 0.5}
    specs["thermal"]["atmospheric_heating"] = {"enabled": True, "area_m2": 0.2}
    raw["simulator"]["duration_s"] = 20.0
    raw["simulator"]["dynamics"]["orbit"].update(
        {"drag": True, "atmosphere_model": "exponential"}
    )
    raw["simulator"]["dynamics"]["aerodynamic_heating"] = {
        "enabled": True,
        "object_ids": ["spacecraft"],
    }
    raw["simulator"]["environment"].update(
        {
            "atmosphere_model": "exponential",
            "exponential_reference_density_kg_m3": 1.0e-9,
            "exponential_reference_altitude_km": 400.0,
            "exponential_scale_height_km": 50.0,
        }
    )

    config = scenario_config_from_dict(raw)
    result = SimulationSession(config).run()
    sample = result.snapshot(result.num_steps - 1).spacecraft_resources["spacecraft"]
    assert sample["atmospheric_heat_w"] > 0.0
    assert sample["atmospheric_heat_energy_j"] == pytest.approx(
        sample["atmospheric_heat_load_j_m2"] * 0.2
    )
    assert (tmp_path / "outputs" / "spacecraft_resources.csv").is_file()
    assert (tmp_path / "outputs" / "spacecraft_resources.json").is_file()
    with result.review() as workspace:
        row = workspace.query(
            "SELECT atmospheric_heat_rate_w_m2, atmospheric_heat_w, "
            "atmospheric_heat_energy_j, atmospheric_heat_load_j_m2 "
            "FROM spacecraft_resources WHERE object_id='spacecraft' ORDER BY time_s DESC LIMIT 1"
        ).rows[0]
        assert row["atmospheric_heat_w"] > 0.0
        assert row["atmospheric_heat_energy_j"] == pytest.approx(
            row["atmospheric_heat_load_j_m2"] * 0.2
        )
        from sim.review.queries import SAVED_REVIEW_QUERIES

        timeline = SAVED_REVIEW_QUERIES["spacecraft_atmospheric_heating_timeline"].for_workspace(workspace)
        assert workspace.query(timeline.sql).rows[-1]["atmospheric_heat_w"] > 0.0


def test_coupled_rocket_scenario_uses_rocket_atmosphere_owner(tmp_path) -> None:
    """Rocket resources use the rocket force/GNC atmosphere flow callback."""
    from sim.config import scenario_config_from_dict
    from sim.public_api.session import SimulationSession

    config_path = Path(__file__).parents[2] / "configs" / "rocket_ascent_smoke.yaml"
    raw = yaml.safe_load(config_path.read_text())
    raw["scenario_name"] = "rocket_resources_coupled_test"
    raw["outputs"]["output_dir"] = str(tmp_path / "outputs")
    raw["outputs"]["plots"]["enabled"] = False
    raw["outputs"]["stats"]["print_summary"] = False
    raw["simulator"].update({"duration_s": 2.0, "dt_s": 1.0, "initial_jd_utc": 2461303.5})
    raw["simulator"]["environment"] = {
        "atmosphere_env": {},
        "sun_pos_eci_km": [149597870.7, 0.0, 0.0],
        "srp_shadow_model": "none",
    }
    raw["simulator"]["dynamics"]["aerodynamic_heating"] = {
        "enabled": True,
        "object_ids": ["rocket"],
    }
    specs = raw["objects"]["rocket"]["specs"]
    specs["numeric_backend"] = "python"
    specs["aero"] = {"drag_area_m2": 10.0, "cd": 0.35, "nose_radius_m": 1.0}
    specs["thermal"] = {
        "enabled": True,
        "max_step_s": 0.5,
        "atmospheric_heating": {"enabled": True, "face_id": "nose"},
        "network": {
            "nodes": [{"id": "body", "heat_capacity_j_k": 10000.0, "initial_temperature_k": 290.0}],
            "links": [],
            "surfaces": [{
                "id": "nose",
                "node": "body",
                "area_m2": 10.0,
                "normal_body": [1.0, 0.0, 0.0],
                "solar_absorptivity": 0.3,
                "infrared_emissivity": 0.8,
            }],
        },
    }

    config = scenario_config_from_dict(raw)
    result = SimulationSession(config).run()
    sample = result.snapshot(result.num_steps - 1).spacecraft_resources["rocket"]
    assert sample["atmospheric_heat_w"] > 0.0
    assert sample["atmospheric_heat_energy_j"] == pytest.approx(
        sample["atmospheric_heat_load_j_m2"] * 10.0
    )
    assert sample["thermal_face.nose.atmospheric_heat_energy_j"] == pytest.approx(
        sample["atmospheric_heat_energy_j"]
    )


def test_rocket_runtime_retains_coupled_resource_state(tmp_path) -> None:
    """Rocket stepping must carry the coupled resource ledger into payload output."""
    from sim.config import scenario_config_from_dict
    from sim.public_api.session import SimulationSession

    raw = yaml.safe_load((Path(__file__).parents[2] / "configs" / "thermal_material_pulse.yaml").read_text())
    raw["outputs"]["output_dir"] = str(tmp_path / "rocket-output")
    specs = raw["objects"]["launch_vehicle"]["specs"]
    specs["numeric_backend"] = "python"
    specs["aero"] = {"drag_area_m2": 1.0, "cd": 2.2, "nose_radius_m": 0.5}
    specs["thermal"]["atmospheric_heating"] = {
        "enabled": True,
        "face_id": "heater",
        "absorption_fraction": 0.5,
    }
    raw["simulator"]["duration_s"] = 2.0
    raw["simulator"]["dynamics"]["aerodynamic_heating"] = {
        "enabled": True,
        "object_ids": ["launch_vehicle"],
    }
    raw["simulator"]["environment"].update(
        {
            "atmosphere_model": "exponential",
            "exponential_reference_density_kg_m3": 1.0e-9,
            "exponential_reference_altitude_km": 400.0,
            "exponential_scale_height_km": 50.0,
        }
    )
    result = SimulationSession(scenario_config_from_dict(raw)).run()
    rows = result.payload["spacecraft_resources"]["launch_vehicle"]
    assert rows[0]["atmospheric_heat_energy_j"] == pytest.approx(0.0)
    assert rows[-1]["atmospheric_heat_w"] > 0.0
    assert rows[-1]["atmospheric_heat_energy_j"] > 0.0
    assert rows[-1]["thermal_face.heater.atmospheric_heat_energy_j"] == pytest.approx(
        rows[-1]["atmospheric_heat_energy_j"]
    )



def test_changing_density_midpoints_use_one_energy_quadrature():
    raw = yaml.safe_load(Path("configs/spacecraft_resources_demo.yaml").read_text())
    specs = raw["objects"]["spacecraft"]["specs"]
    specs.update(numeric_backend="python", power={"enabled": False})
    specs["thermal"]["atmospheric_heating"] = {"enabled": True, "area_m2": 0.2}
    resources = SpacecraftResources.from_specs(specs)
    start = _state(resources, 0, 0)
    integrated = 0.0
    for time_s, density in enumerate((1e-9, 4e-9), start=1):
        end = _state(resources, time_s, 7.7 * time_s)
        env = {"density_kg_m3": density, "sun_pos_eci_km": np.array([149597870.7, 0.0, 0.0])}
        end.resource_state = state = resources.advance(start, end, env, 1.0)
        integrated += state["atmospheric_heat_rate_w_m2"] * 1.0
        assert state["atmospheric_heat_load_j_m2"] == pytest.approx(integrated, rel=1e-12)
        assert state["atmospheric_heat_energy_j"] == pytest.approx(integrated * 0.2, rel=1e-12)
        start = end


@pytest.mark.parametrize("receiver", [{"area_m2": 1}, {"face_id": "heater", "node_id": "housing"},
                                      {"face_id": "heater", "area_m2": 0.3}])
def test_ambiguous_network_receiver_rejected(receiver):
    raw = yaml.safe_load(Path("configs/thermal_material_pulse.yaml").read_text())
    specs = raw["objects"]["launch_vehicle"]["specs"]
    specs["numeric_backend"] = "python"
    specs["thermal"]["atmospheric_heating"] = {"enabled": True, **receiver}
    with pytest.raises(ValueError, match="atmospheric_heating"):
        validate_resource_specs(specs)


def test_rocket_network_combines_trajectory_and_prescribed_heat_once(tmp_path):
    from sim.api import SimulationConfig, SimulationSession

    raw = yaml.safe_load(Path("configs/thermal_material_pulse.yaml").read_text())
    raw["simulator"]["duration_s"] = 5
    raw["simulator"]["dynamics"]["aerodynamic_heating"] = {"enabled": True, "object_ids": ["launch_vehicle"]}
    raw["outputs"]["output_dir"] = str(tmp_path / "rocket")
    specs = raw["objects"]["launch_vehicle"]["specs"]
    specs["numeric_backend"] = "python"
    specs["thermal"]["atmospheric_heating"] = {"enabled": True, "face_id": "heater"}
    result = SimulationSession(SimulationConfig.from_dict(raw)).run()
    state = result.snapshot(result.num_steps - 1).spacecraft_resources["launch_vehicle"]
    assert state["atmospheric_heat_energy_j"] > 0
    assert state["atmospheric_heat_energy_j"] == pytest.approx(state["thermal_face.heater.atmospheric_heat_energy_j"])
    assert state["applied_heat_energy_j"] == pytest.approx(
        state["thermal_face.heater.applied_heat_energy_j"] + state["atmospheric_heat_energy_j"]
    )
    assert state["thermal_node.housing.applied_heat_w"] == pytest.approx(state["applied_heat_w"])
