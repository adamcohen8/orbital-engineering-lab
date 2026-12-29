from __future__ import annotations

import copy

import pytest

from sim.analysis.vehicle_definition import (
    VEHICLE_DEFINITION_SCHEMA,
    VehicleDefinition,
    VehicleDefinitionError,
    default_vehicle_definition,
    resolve_vehicle_definition,
)


def test_default_definition_is_data_only_and_content_bound() -> None:
    vehicle = default_vehicle_definition()
    mapping = vehicle.to_mapping()
    assert mapping["schema_version"] == VEHICLE_DEFINITION_SCHEMA
    assert mapping["vehicle_id"] == "oel.synthetic_lifting_body.v1"
    assert vehicle.dry_mass_kg == 187.0
    assert vehicle.inertia_for_mass(211.0) == pytest.approx((12.0, 10.0, 8.0))
    assert len(vehicle.content_sha256) == 64
    mapping["aero"]["nose_radius_m"] = 4.0
    assert vehicle.aero["nose_radius_m"] == 0.5


def test_each_shared_coefficient_row_is_scaled_once() -> None:
    vehicle = default_vehicle_definition().to_mapping()
    values = vehicle["aero"]["coefficient_table"]["coefficients"]
    row = [0.3, 0.4, 0.5, 0.01, 0.02, 0.03]
    values[0][0][0][0] = values[0][0][0][1] = row
    scaled = VehicleDefinition.from_mapping(vehicle).coefficient_table(aero_scale=2, moment_scale=3)
    for item in scaled["coefficients"][0][0][0][:2]:
        assert item == pytest.approx([0.6, 0.8, 1.0, 0.06, 0.12, 0.18])
    assert row == [0.3, 0.4, 0.5, 0.01, 0.02, 0.03]


def test_shared_material_heat_capacity_is_scaled_once() -> None:
    vehicle = default_vehicle_definition().to_mapping()
    materials = vehicle["thermal"]["network"]["materials"]
    materials["silica_tile"]["specific_heat_j_kg_k"] = materials["carbon_carbon"]["specific_heat_j_kg_k"]
    scaled = VehicleDefinition.from_mapping(vehicle).scaled_thermal(heat_capacity_scale=1.5)
    for material in ("silica_tile", "carbon_carbon"):
        assert scaled["network"]["materials"][material]["specific_heat_j_kg_k"][0]["value"] == pytest.approx(750.0)


@pytest.mark.parametrize("component", [False, True])
def test_vehicle_inertia_obeys_principal_moment_inequalities(component):
    vehicle = default_vehicle_definition().to_mapping()
    target = vehicle["components"][0] if component else vehicle
    target["inertia_kg_m2"] = [1, 1, 3]
    with pytest.raises(VehicleDefinitionError, match="triangle"):
        VehicleDefinition.from_mapping(vehicle)


def test_explicit_default_definition_preserves_scaling_and_thermal_data() -> None:
    baseline = default_vehicle_definition()
    explicit = VehicleDefinition.from_mapping(baseline.to_mapping())
    assert explicit.content_sha256 == baseline.content_sha256
    table = explicit.coefficient_table(aero_scale=1.2, moment_scale=0.5)
    base = baseline.aero["coefficient_table"]["coefficients"][5][1][2][1]
    scaled = table["coefficients"][5][1][2][1]
    assert scaled[:3] == pytest.approx([value * 1.2 for value in base[:3]])
    assert scaled[3:] == pytest.approx([value * 1.2 * 0.5 for value in base[3:]])
    thermal = explicit.scaled_thermal(heat_capacity_scale=1.5, heating_scale=0.75)
    original = baseline.thermal["network"]["materials"]["carbon_carbon"]["specific_heat_j_kg_k"][0]["value"]
    assert thermal["network"]["materials"]["carbon_carbon"]["specific_heat_j_kg_k"][0]["value"] == pytest.approx(original * 1.5)
    assert thermal["atmospheric_heating"]["heat_rate_coefficient"] == pytest.approx(1.83e-4 * 0.75)


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda value: value.update({"unknown": 1}), "Unknown vehicle"),
        (lambda value: value.update({"dry_mass_kg": 0}), "dry_mass_kg"),
        (lambda value: value["inertia_kg_m2"].__setitem__(0, 0), "inertia_kg_m2"),
        (lambda value: value["aero"].pop("coefficient_table"), "coefficient_table"),
        (lambda value: value["aero"].update({"cd": 0.9}), "duplicate force fields"),
    ],
)
def test_definition_rejects_invalid_or_ambiguous_inputs(mutator, message) -> None:
    value = default_vehicle_definition().to_mapping()
    mutator(value)
    with pytest.raises(VehicleDefinitionError, match=message):
        VehicleDefinition.from_mapping(value)


@pytest.mark.parametrize(
    "path, bad, message",
    [
        (("aero", "nose_radius_m"), 0.0, "nose_radius_m"),
        (("propulsion", "main_thrust_n"), float("nan"), "main_thrust_n"),
        (("control", "attitude_kp_n_m_per_rad"), [1.0, -1.0, 1.0], "attitude_kp"),
    ],
)
def test_definition_validates_physics_fields_eagerly(path, bad, message) -> None:
    value = default_vehicle_definition().to_mapping()
    target = value
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    with pytest.raises(VehicleDefinitionError, match=message):
        VehicleDefinition.from_mapping(value)


def test_resolve_vehicle_definition_accepts_mapping_without_mutation() -> None:
    value = default_vehicle_definition().to_mapping()
    original = copy.deepcopy(value)
    resolved = resolve_vehicle_definition(value)
    assert resolved.content_sha256 == default_vehicle_definition().content_sha256
    assert value == original


def test_resolve_vehicle_definition_rejects_runtime_objects() -> None:
    with pytest.raises(VehicleDefinitionError, match="vehicle definition"):
        resolve_vehicle_definition("vehicle.py")


def test_to_object_specs_uses_supported_mass_and_resource_contracts() -> None:
    vehicle = default_vehicle_definition()
    specs = vehicle.to_object_specs()
    assert specs["vehicle_definition_id"] == vehicle.vehicle_id
    assert specs["vehicle_definition_sha256"] == vehicle.content_sha256
    from sim.digital_twin.mass_properties import validate_mass_properties
    from sim.spacecraft_resources import validate_resource_specs

    assert validate_mass_properties(specs).ok
    thermal, power = validate_resource_specs({"numeric_backend": specs["numeric_backend"], **specs})
    assert thermal["enabled"] is True
    assert power == {}


def test_power_hardware_is_retained_in_object_specs_and_case_data() -> None:
    value = default_vehicle_definition().to_mapping()
    value["power"] = {
        "enabled": True,
        "baseline_load_w": 4.0,
        "battery_capacity_wh": 20.0,
        "initial_soc": 0.75,
        "max_charge_w": 25.0,
        "max_discharge_w": 25.0,
        "solar_irradiance_w_m2": 1361.0,
        "panels": [{"area_m2": 0.5, "normal_body": [1.0, 0.0, 0.0], "efficiency": 0.2}],
    }
    value["thermal"]["network"]["load_node"] = "primary_structure"
    value["thermal"]["network"]["loss_node"] = "primary_structure"
    vehicle = VehicleDefinition.from_mapping(value)
    specs = vehicle.to_object_specs()
    assert specs["numeric_backend"] == "rust"
    assert specs["power"]["enabled"] is True
    assert specs["power"]["panels"][0]["area_m2"] == pytest.approx(0.5)
    from sim.analysis.aero_mission import _resources, validate_case

    case = validate_case({"vehicle": vehicle.to_mapping(), "thermal": False, "fidelity": "screen"})
    assert case["vehicle"]["power"]["enabled"] is True
    assert case["vehicle"]["power"]["baseline_load_w"] == pytest.approx(4.0)
    resources = _resources(validate_case({"vehicle": vehicle.to_mapping()}), vehicle)
    assert resources.power["enabled"] is True
    assert resources.power["baseline_load_w"] == pytest.approx(4.0)


def test_object_specs_are_consumed_by_the_scenario_spec_owner() -> None:
    from sim.config.scenario import scenario_config_from_dict

    specs = default_vehicle_definition().to_object_specs()
    raw = {
        "objects": {
            "vehicle": {
                "enabled": True,
                "kind": "satellite",
                "specs": specs,
                "initial_state": {
                    "position_eci_km": [6878.137, 0.0, 0.0],
                    "velocity_eci_km_s": [0.0, 7.612, 0.0],
                },
                "flight_software": {
                    "stack": "fsw.passive",
                    "hardware_profile": "hardware.passive.v1",
                    "params": {},
                },
            }
        },
        "simulator": {
            "initial_jd_utc": 2460310.5,
            "duration_s": 0.5,
            "dt_s": 0.5,
            "environment": {"density_kg_m3": 1.0e-6},
            "dynamics": {
                "orbit": {
                    "model": "two_body",
                    "integrator": "rk4",
                    "numeric_backend": "python",
                    "drag": True,
                },
                "attitude": {"enabled": True, "numeric_backend": "python"},
                "aerodynamic_heating": {"enabled": True, "object_ids": ["vehicle"]},
            },
        },
    }
    config = scenario_config_from_dict(raw)
    parsed = config.objects["vehicle"].specs
    assert parsed["dry_mass_kg"] == pytest.approx(187.0)
    assert parsed["vehicle_definition_sha256"] == default_vehicle_definition().content_sha256
    assert parsed["mass_properties"]["inertia_kg_m2"][0][0] == pytest.approx(12.0)
    assert parsed["thermal"]["network"]["nodes"]
