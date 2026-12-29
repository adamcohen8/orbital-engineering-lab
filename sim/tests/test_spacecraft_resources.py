import json
import math
import sqlite3

import numpy as np
import pytest
import yaml

from sim.config import scenario_config_from_dict
from sim.core.models import Command, StateTruth
from sim.dynamics.model import OrbitalAttitudeDynamics
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM
from sim.dynamics.orbit.epoch import AU_KM
from sim.dynamics.spacecraft_geometry import RectangularPrismGeometry
from sim.spacecraft_resources import SpacecraftResources, validate_resource_specs
from sim.spacecraft_resources.artifacts import resource_snapshot
from sim.spacecraft_resources.model import SIGMA, earth_radiation


def specs():
    return {
        "thermal": {
            "enabled": True,
            "initial_temperature_k": 290.0,
            "heat_capacity_j_k": 10000.0,
            "solar_absorptivity": 0.3,
            "infrared_emissivity": 0.8,
            "projected_area_m2": 1.0,
            "radiating_area_m2": 4.0,
            "internal_heat_w": 0.0,
        },
        "power": {
            "enabled": True,
            "panels": [{"area_m2": 2.0, "normal_body": [1, 0, 0], "efficiency": 0.3}],
            "baseline_load_w": 100.0,
            "battery_capacity_wh": 100.0,
            "initial_soc": 0.5,
            "max_charge_w": 200.0,
            "max_discharge_w": 200.0,
        },
    }


def truth(x=7000.0, q=None, t=0.0):
    return StateTruth(
        np.array([x, 0.0, 0.0]),
        np.array([0.0, 7.5, 0.0]),
        np.array(q if q is not None else [1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
        100.0,
        t,
    )


ENV = {"sun_pos_eci_km": [AU_KM, 0.0, 0.0], "srp_shadow_model": "conical", "srp": False}


@pytest.mark.parametrize("scale", [1.0e308, 1.0e-320])
def test_panel_normal_normalization_preserves_direction_at_extreme_scales(scale):
    config = specs()
    config["power"]["panels"][0]["normal_body"] = [scale, -scale, 0.0]

    _, power = validate_resource_specs(config)

    unit_component = 1.0 / math.sqrt(2.0)
    assert power["panels"][0]["normal_body"] == pytest.approx([unit_component, -unit_component, 0.0])


def advance(model, state=None, h=1.0):
    start = truth() if state is None else state
    end = start.copy()
    end.t_s += h
    end.resource_state = model.advance(start, end, ENV, h)
    return end


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("end_s", [7.0, 5.0, 4.0, math.inf, math.nan])
def test_resource_step_rejects_clocks_that_disagree_with_timestep(backend, scheduled, end_s):
    power = specs()["power"]
    if scheduled:
        power["load_schedule"] = [{"time_s": 5.5, "load_w": 200.0}]
    model = SpacecraftResources.from_specs({"power": power, "numeric_backend": backend})

    with pytest.raises(ValueError, match="resource interval must match endpoint times"):
        model.advance(truth(-7000, t=5.0), truth(-7000, t=end_s), ENV, 1.0)


def test_day_night_and_energy_ledgers():
    model = SpacecraftResources.from_specs(specs())
    day = advance(model).resource_state
    night = advance(model, truth(-7000.0)).resource_state
    assert day["sunlit_fraction"] == 1.0
    assert day["solar_generation_w"] > 700.0
    assert day["battery_soc"] > 0.5
    assert night["sunlit_fraction"] == 0.0
    assert night["solar_generation_w"] == 0.0
    assert night["solar_heat_w"] == 0.0
    assert night["albedo_heat_w"] == 0.0
    assert night["earth_ir_heat_w"] > 0.0
    assert night["battery_soc"] < 0.5
    for row in (day, night):
        assert abs(row["thermal_balance_residual_w"]) < 1e-8
        assert abs(row["power_balance_residual_w"]) < 1e-10
        expected = (row["battery_charge_w"] * 0.95 - row["battery_discharge_w"] / 0.95) / 3600.0
        assert row["battery_energy_wh"] - 50.0 == pytest.approx(expected)


@pytest.mark.parametrize("q", [[0.0, 0.0, 0.0, 1.0], [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]])
def test_panels_backside_and_edge_on(q):
    row = advance(SpacecraftResources.from_specs(specs()), truth(q=q)).resource_state
    assert row["solar_generation_w"] == pytest.approx(0.0, abs=1e-10)


def test_full_empty_battery_and_unmet_load():
    cfg = specs()
    cfg["power"]["initial_soc"] = 1.0
    full = advance(SpacecraftResources.from_specs(cfg), h=1000.0).resource_state
    assert full["battery_soc"] == 1.0
    assert full["curtailed_power_w"] > 0.0
    assert full["battery_charge_w"] == 0.0
    cfg["power"]["initial_soc"] = 0.001
    empty = advance(SpacecraftResources.from_specs(cfg), truth(-7000.0), h=1000.0).resource_state
    assert empty["battery_soc"] == pytest.approx(0.0, abs=1e-15)
    assert empty["unmet_load_w"] > 0.0
    assert empty["load_served_w"] < empty["load_demand_w"]
    assert abs(empty["power_balance_residual_w"]) < 1e-10


@pytest.mark.parametrize("backend", ("python", "rust"))
@pytest.mark.parametrize(
    "capacity_wh,initial_soc,position_km,expected_soc",
    [
        pytest.param(1.0, 0.1, -7000.0, 0.0, id="empty"),
        pytest.param(0.1, 0.01, 7000.0, 1.0, id="full"),
    ],
)
def test_battery_capacity_bounds_at_roundoff(backend, capacity_wh, initial_soc, position_km, expected_soc):
    cfg = {"numeric_backend": backend, "power": specs()["power"]}
    cfg["power"].update(
        battery_capacity_wh=capacity_wh,
        initial_soc=initial_soc,
        charge_efficiency=0.8,
        discharge_efficiency=0.95,
    )
    model = SpacecraftResources.from_specs(cfg)
    interval_s = 30.0
    row = advance(model, truth(position_km), h=interval_s).resource_state

    assert row["battery_energy_wh"] == capacity_wh * expected_soc
    assert row["battery_soc"] == expected_soc
    delta_energy_wh = row["battery_energy_wh"] - capacity_wh * initial_soc
    storage_rate_w = row["battery_charge_w"] * 0.8 - row["battery_discharge_w"] / 0.95
    assert delta_energy_wh == pytest.approx(storage_rate_w * interval_s / 3600.0, rel=0.0, abs=1e-15)
    assert abs(row["power_balance_residual_w"]) < 1e-10


def test_thermal_equilibrium_and_constant_heating():
    cfg = specs()
    cfg.pop("power")
    cfg["thermal"].update(solar_absorptivity=0.0, earth_ir_w_m2=0.0, internal_heat_w=0.8 * SIGMA * 4.0 * 290.0**4)
    row = advance(SpacecraftResources.from_specs(cfg), h=100.0).resource_state
    assert row["temperature_k"] == pytest.approx(290.0, abs=1e-10)
    cfg["thermal"].update(infrared_emissivity=0.0, internal_heat_w=100.0)
    row = advance(SpacecraftResources.from_specs(cfg), h=100.0).resource_state
    assert row["temperature_k"] == pytest.approx(291.0, abs=1e-10)


def test_earth_solid_angle_and_albedo_geometry():
    rays, weights, illumination = earth_radiation(np.array([7000.0, 0.0, 0.0]), np.array([AU_KM, 0.0, 0.0]), 16)
    expected = 2 * math.pi * (1 - math.sqrt(1 - (EARTH_RADIUS_KM / 7000.0) ** 2))
    assert sum(weights) == pytest.approx(expected, rel=1e-13)
    assert np.max(abs(np.linalg.norm(rays, axis=1) - 1)) < 1e-12
    assert np.all(illumination > 0.0)
    _, _, dark = earth_radiation(np.array([-7000.0, 0.0, 0.0]), np.array([AU_KM, 0.0, 0.0]), 16)
    assert np.all(dark == 0.0)


@pytest.mark.parametrize(
    "position, sun_position, order",
    [
        ([7000.0, 0.0, float("nan")], [AU_KM, 0.0, 0.0], 16),
        ([7000.0, 0.0, 0.0], [AU_KM, float("inf"), 0.0], 16),
        ([1.0e308, 0.0, 0.0], [AU_KM, 0.0, 0.0], 16),
        ([7000.0, 0.0, 0.0], [AU_KM, 0.0, 0.0], 3),
        ([7000.0, 0.0, 0.0], [AU_KM, 0.0, 0.0], 65),
    ],
)
def test_earth_radiation_rejects_nonfinite_vectors_and_invalid_order(position, sun_position, order):
    with pytest.raises(ValueError):
        earth_radiation(position, sun_position, order, numeric_backend="python")


def test_earth_radiation_rejects_sun_at_quadrature_point():
    position = np.array([7000.0, 0.0, 0.0])
    order = 8
    rays, _, _ = earth_radiation(position, np.array([AU_KM, 0.0, 0.0]), order, numeric_backend="python")
    ray = rays[0]
    distance = float(np.linalg.norm(position))
    dot = float(ray @ position)
    travel = -dot - math.sqrt(dot * dot - (distance * distance - EARTH_RADIUS_KM**2))
    quadrature_point = position + ray * travel
    with pytest.raises(ValueError, match="coincide"):
        earth_radiation(position, quadrature_point, order, numeric_backend="python")


def test_geometry_area_and_rotation():
    cfg = specs()
    cfg.pop("power")
    cfg["thermal"].pop("projected_area_m2")
    cfg["thermal"]["area_mode"] = "geometry"
    model = SpacecraftResources.from_specs(cfg, RectangularPrismGeometry(1.0, 2.0, 3.0))
    assert model._area(np.eye(3)) == pytest.approx([6.0, 3.0, 2.0])
    with pytest.raises(ValueError, match="requires spacecraft geometry"):
        SpacecraftResources.from_specs(cfg)


@pytest.mark.parametrize("count", [1, 3, 6, 134, 648])
def test_disk_profile_areas_retain_scalar_neighbor_order_and_live_values(count):
    from sim.dynamics.spacecraft_geometry import GeometryAreaProfile, fibonacci_sphere_directions

    cfg = specs()
    cfg["thermal"].pop("projected_area_m2")
    cfg["thermal"]["area_mode"] = "geometry"
    knots = fibonacci_sphere_directions(max(1, count - 6))[:count]
    profile = GeometryAreaProfile(knots, np.arange(count, dtype=float) + 0.3, np.zeros_like(knots))
    model = SpacecraftResources.from_specs(cfg, profile)
    rays, _, _ = earth_radiation([7020., -30., 440.], [AU_KM, 5.e6, 2.e6], 16, numeric_backend="python")
    # Exact knots, tied neighbors, close matches, and a partial last block.
    queries = np.vstack([-knots, [[1., 1., 1.], [1., -1., 0.], [-1., 1.5e-6, 0.]], rays])
    for change in (0., 0.125):
        profile.projected_area_m2[0] += change
        expected = np.array([profile.lookup(-ray).projected_area_m2 for ray in queries])
        assert model._area(queries).tobytes() == expected.tobytes()


def test_disk_profile_areas_keep_live_hooks_and_zero_direction(monkeypatch):
    from sim.dynamics.spacecraft_geometry import GeometryAreaProfile

    cfg = specs()
    cfg["thermal"].pop("projected_area_m2")
    cfg["thermal"]["area_mode"] = "geometry"
    profile = GeometryAreaProfile(np.eye(3), np.array([1., 2., 3.]), np.zeros((3, 3)))
    model = SpacecraftResources.from_specs(cfg, profile)
    rays = np.tile(np.eye(3), (10, 1))
    assert model._area(np.vstack((np.zeros(3), rays)))[0] == 0.
    calls = []
    original = GeometryAreaProfile._interpolate

    def record(self, direction, *args, **kwargs):
        calls.append(direction)
        return original(self, direction, *args, **kwargs)

    monkeypatch.setattr(GeometryAreaProfile, "_interpolate", record)
    model._area(rays)
    assert np.asarray(calls).tobytes() == (-rays).tobytes()


def test_disk_profile_areas_preserve_per_ray_underflow_warnings():
    import warnings

    from sim.dynamics.spacecraft_geometry import GeometryAreaProfile

    cfg = specs()
    cfg["thermal"].pop("projected_area_m2")
    cfg["thermal"]["area_mode"] = "geometry"
    profile = GeometryAreaProfile(np.eye(3), np.full(3, 1e-310), np.zeros((3, 3)))
    model = SpacecraftResources.from_specs(cfg, profile)
    rays = np.tile([0.6, 0.8, 0.0], (16, 1))
    with np.errstate(under="warn"), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        expected = np.array([profile.projected_area_for_direction_m2(-ray) for ray in rays])
        reference = [(w.category, str(w.message)) for w in seen]
        seen.clear()
        actual = model._area(rays)
        assert [(w.category, str(w.message)) for w in seen] == reference
    assert actual.tobytes() == expected.tobytes()


def test_independent_optional_models():
    assert SpacecraftResources.from_specs({}) is None
    for name, output, absent in (
        ("thermal", "temperature_k", "battery_soc"),
        ("power", "battery_soc", "temperature_k"),
    ):
        row = advance(SpacecraftResources.from_specs({name: specs()[name]})).resource_state
        assert output in row and absent not in row


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("thermal", "heat_capacity_j_k", 0),
        ("thermal", "solar_absorptivity", 1.1),
        ("thermal", "initial_temperature_k", float("nan")),
        ("thermal", "emissivity", 0.8),
        ("thermal", "earth_quadrature_order", 1),
        ("power", "initial_soc", -1),
        ("power", "battery_capacity_wh", 0),
        ("power", "charge_efficiency", 0),
        ("power", "baseline_load_w", True),
        ("power", "max_discharge_w", -1),
    ],
)
def test_invalid_configuration(section, key, value):
    cfg = specs()
    cfg[section][key] = value
    with pytest.raises(ValueError):
        validate_resource_specs(cfg)


def test_mechanical_substeps_do_not_multiply_mass_consumption():
    model = SpacecraftResources.from_specs({"power": specs()["power"]})
    dynamics = OrbitalAttitudeDynamics(398600.4418, np.eye(3), propagate_attitude=False, resource_model=model)
    command = Command(mode_flags={"delta_mass_kg": 1.0, "min_mass_kg": 50.0})
    state = truth()
    following = dynamics.step(state, command, ENV, 10.0)
    assert following.mass_kg == pytest.approx(99.0)
    assert following.t_s == 10.0
    assert state.resource_state is None
    assert command.mode_flags["delta_mass_kg"] == 1.0


@pytest.mark.parametrize(
    ("epoch_s", "dt_s", "max_step_s", "message"),
    [
        (1e9, 1e-8, 1.0, "resource timestep is too small to advance simulation time"),
        (0.0, 1.0, 1e-310, "resource max_step_s is too small to subdivide"),
        (0.0, 1.0, 1e-100, "resource timestep is too small to advance simulation time"),
    ],
)
def test_resource_dynamics_rejects_unrepresentable_substeps(epoch_s, dt_s, max_step_s, message):
    power = dict(specs()["power"], max_step_s=max_step_s)
    resources = SpacecraftResources.from_specs({"power": power})
    dynamics = OrbitalAttitudeDynamics(398600.4418, np.eye(3), propagate_attitude=False, resource_model=resources)

    with pytest.raises(ValueError, match=message):
        dynamics.step(truth(t=epoch_s), Command.zero(), ENV, dt_s)


def scenario(tmp_path, duration=3.0):
    document = yaml.safe_load(open("configs/spacecraft_resources_demo.yaml"))
    document["simulator"].update(duration_s=duration, dt_s=1.0)
    document["simulator"]["dynamics"]["orbit"]["orbit_substep_s"] = 1.0
    document["outputs"]["output_dir"] = str(tmp_path / "run")
    return document


def test_yaml_api_artifact_and_review_roundtrip(tmp_path):
    from sim.api import SimulationConfig, SimulationSession

    session = SimulationSession(SimulationConfig.from_dict(scenario(tmp_path)))
    initial = session.reset()
    assert initial.spacecraft_resources["spacecraft"]["temperature_k"] == 290.0
    live = session.step()
    assert live.spacecraft_resources["spacecraft"]["time_s"] == 1.0
    result = session.run()
    rows = result.payload["spacecraft_resources"]["spacecraft"]
    assert len(rows) == 4
    assert rows[-1]["time_s"] == 3.0
    root = tmp_path / "run"
    assert json.loads((root / "spacecraft_resources.json").read_text())["semantics"] == "simulation_truth"
    with sqlite3.connect(root / "review/run.sqlite") as conn:
        assert conn.execute("SELECT count(*) FROM spacecraft_resources").fetchone()[0] == 4
        assert (
            conn.execute("SELECT max(abs(thermal_balance_residual_w)) FROM spacecraft_resources").fetchone()[0] < 1e-7
        )


def test_unsupported_propagation_fails_validation(tmp_path):
    doc = scenario(tmp_path)
    doc["simulator"]["dynamics"]["orbit"]["model"] = "cr3bp"
    with pytest.raises(ValueError, match="resources require"):
        scenario_config_from_dict(doc)


def test_disabled_mechanical_parity():
    a = OrbitalAttitudeDynamics(398600.4418, np.eye(3), propagate_attitude=False)
    b = OrbitalAttitudeDynamics(
        398600.4418,
        np.eye(3),
        propagate_attitude=False,
        resource_model=SpacecraftResources.from_specs({"thermal": {"enabled": False}}),
    )
    first = a.step(truth(), Command.zero(), ENV, 1.0)
    second = b.step(truth(), Command.zero(), ENV, 1.0)
    assert np.array_equal(first.position_eci_km, second.position_eci_km)
    assert first.resource_state is second.resource_state is None


def test_radiative_cooling_converges_to_analytic_solution():
    cfg = specs()
    cfg.pop("power")
    cfg["thermal"].update(solar_absorptivity=0.0, earth_ir_w_m2=0.0, internal_heat_w=0.0, heat_capacity_j_k=1000.0)
    model = SpacecraftResources.from_specs(cfg)
    duration = 60.0
    exact = (290.0**-3 + 3 * 0.8 * SIGMA * 4.0 / 1000.0 * duration) ** (-1.0 / 3.0)
    errors = []
    for h in (2.0, 1.0, 0.5):
        state = truth()
        for _ in range(int(duration / h)):
            state = advance(model, state, h)
        errors.append(abs(state.resource_state["temperature_k"] - exact))
        row = state.resource_state
        assert 1000.0 * (row["temperature_k"] - 290.0) == pytest.approx(-row["radiated_heat_energy_j"], abs=1e-7)
    assert errors[2] < errors[1] < errors[0]
    assert errors[1] / errors[0] < 0.6


def test_accumulated_bus_and_storage_energy():
    model = SpacecraftResources.from_specs(specs())
    state = truth()
    for x in (7000.0, -7000.0, -7000.0, 7000.0):
        state.position_eci_km[0] = x
        state = advance(model, state, 100.0)
    row = state.resource_state
    assert row["solar_generation_energy_j"] + row["battery_discharge_energy_j"] == pytest.approx(
        row["load_served_energy_j"] + row["battery_charge_energy_j"] + row["curtailed_energy_j"], abs=1e-8
    )
    assert (row["battery_energy_wh"] - 50.0) * 3600.0 == pytest.approx(
        row["battery_charge_energy_j"] - row["battery_discharge_energy_j"] - row["battery_loss_energy_j"], abs=1e-8
    )


def test_output_cadence_preserves_resource_state(tmp_path):
    from sim.api import SimulationConfig, SimulationSession

    results = []
    for cadence in (1.0, 5.0):
        doc = scenario(tmp_path / str(cadence), duration=10.0)
        doc["simulator"]["dt_s"] = cadence
        doc["simulator"]["dynamics"]["orbit"]["orbit_substep_s"] = cadence
        result = SimulationSession(SimulationConfig.from_dict(doc)).run()
        results.append(result.payload["spacecraft_resources"]["spacecraft"][-1])
    for key in ("temperature_k", "battery_energy_wh", "solar_generation_energy_j", "radiated_heat_energy_j"):
        assert results[0][key] == pytest.approx(results[1][key], rel=1e-12)


def test_dynamic_history_retention_keeps_resource_samples_bounded(tmp_path):
    from sim.single_run import _SingleRunEngine

    cfg = scenario_config_from_dict(scenario(tmp_path, duration=10.0))
    engine = _SingleRunEngine(cfg, history_mode="dynamic", max_history_samples=4)
    for _ in range(8):
        engine.step()
    assert len(engine.resource_hist["spacecraft"]) <= 4
    snapshot = engine.snapshot()
    assert snapshot["spacecraft_resources"]["spacecraft"]["time_s"] == snapshot["time_s"]


@pytest.mark.parametrize("profile", ["trajectory_only", "flight_software"])
@pytest.mark.parametrize(("dt_s", "orbit_step_s", "resource_step_s"), [(1.0, 1.0, 0.2), (0.3, 0.1, 0.025)])
def test_resource_history_matches_simulation_clock(tmp_path, profile, dt_s, orbit_step_s, resource_step_s):
    from sim.api import SimulationConfig, SimulationSession

    doc = scenario(tmp_path, duration=4 * dt_s)
    doc["simulator"]["dt_s"] = dt_s
    doc["simulator"]["dynamics"]["orbit"]["orbit_substep_s"] = orbit_step_s
    spacecraft = doc["objects"]["spacecraft"]
    spacecraft["runtime_profile"] = profile
    spacecraft["specs"]["thermal"]["max_step_s"] = resource_step_s
    spacecraft["specs"]["power"].update(
        housekeeping_load_w=10, load_schedule=[{"time_s": 2 * dt_s, "load_w": 175}],
    )
    result = SimulationSession(SimulationConfig.from_dict(doc)).run()

    rows = result.payload["spacecraft_resources"]["spacecraft"]
    assert [row["time_s"] for row in rows] == result.time_s.tolist()
    assert [row.get("load_demand_w") for row in rows] == [None, 160, 160, 185, 185]
    missing = result.review().query(
        "SELECT s.time_s FROM time_samples s LEFT JOIN spacecraft_resources r USING(time_s) "
        "WHERE r.time_s IS NULL"
    ).rows
    assert missing == []


@pytest.mark.parametrize("previous", [1e-9, 1.5e-9])
def test_resource_snapshot_prefers_exact_and_nearest_samples(previous):
    current = {"time_s": 2e-9, "temperature_k": 300}
    histories = {"spacecraft": [{"time_s": previous, "temperature_k": 290}, current], "empty": []}

    assert resource_snapshot(histories, 2e-9) == {"spacecraft": current}
    assert resource_snapshot(histories, 1.9e-9) == {"spacecraft": current}
    assert resource_snapshot(histories, 4e-9) == {}


def test_geometry_configuration_requires_profile(tmp_path):
    doc = scenario(tmp_path)
    thermal = doc["objects"]["spacecraft"]["specs"]["thermal"]
    thermal.pop("projected_area_m2")
    thermal["area_mode"] = "geometry"
    with pytest.raises(ValueError, match="requires a geometry profile"):
        scenario_config_from_dict(doc)


def test_resource_continuation_cannot_silently_reset():
    from sim.interchange.materialization import _continued_object_specs

    with pytest.raises(ValueError, match="resource-state handoff"):
        _continued_object_specs({"object_specs": specs(), "resource_state": {"mass_kg": 100.0}})


def test_resource_state_copy_is_independent():
    state = advance(SpacecraftResources.from_specs(specs()))
    copied = state.copy()
    copied.resource_state["temperature_k"] = 1.0
    assert state.resource_state["temperature_k"] != 1.0


def test_truth_copy_preserves_resource_aliases_and_detaches_each_batch(monkeypatch):
    from copy import deepcopy

    from sim.core import models

    state = truth()
    link = {"source_node_id": "a", "heat_w": -0.0, "units": "W"}
    links = [link, link]
    state.resource_state = {
        "temperature_k": 300.0, "resource_link_flows": links, "time_s": 0.0,
        "duplicate_batch": links, "another_batch": [link], "empty": [],
    }
    reference = deepcopy(state.resource_state)

    def unexpected_deepcopy(value):
        pytest.fail("flat thermal records should copy without recursive dispatch")

    monkeypatch.setattr(models, "deepcopy", unexpected_deepcopy)
    copied = state.copy().resource_state
    assert copied == reference
    assert list(copied) == list(reference)
    assert list(copied["resource_link_flows"][0]) == list(link)
    assert math.copysign(1., copied["resource_link_flows"][0]["heat_w"]) == -1.
    assert copied["resource_link_flows"] is copied["duplicate_batch"]
    assert copied["resource_link_flows"] is not links
    assert copied["another_batch"] is not copied["duplicate_batch"]
    assert copied["empty"] is not state.resource_state["empty"]
    first, second = copied["resource_link_flows"]
    assert first is second is copied["another_batch"][0]
    first["heat_w"] = 7.0
    copied["duplicate_batch"].pop()
    assert len(links) == 2
    assert link["heat_w"] == 0.0


def test_truth_copy_falls_back_for_nested_metadata_arrays_and_custom_scalars():
    import warnings

    class Reading(float):
        def __deepcopy__(self, memo):
            warnings.warn("copy reading", UserWarning, stacklevel=2)
            return Reading(self)

    class Batch(list):
        pass

    class Resources(dict):
        pass

    state = truth()
    data = np.array([1, 2, 3], dtype=np.uint16)
    links = [{"heat_w": -1.0}]
    state.resource_state = {
        "resource_link_flows": links, "resource_events": [
            {"value": Reading(1.25), "detail_json": {"links": links, "data": data}},
        ],
        "array": data, "history": Batch(links),
    }
    original = state.resource_state
    for container in (dict, Resources):
        state.resource_state = container(original)
        state.resource_state["self"] = state.resource_state
        with pytest.warns(UserWarning, match="copy reading") as emitted:
            copied = state.copy().resource_state
        assert len(emitted) == 1
        assert type(copied) is container
        assert copied["self"] is copied
        assert type(copied["history"]) is Batch
        assert copied["history"][0] is copied["resource_link_flows"][0]
        event = copied["resource_events"][0]
        assert type(event["value"]) is Reading
        assert event["detail_json"]["links"] is copied["resource_link_flows"]
        assert event["detail_json"]["data"] is copied["array"]
        assert copied["array"].dtype == data.dtype
        assert not np.shares_memory(copied["array"], data)
        np.testing.assert_array_equal(copied["array"], data)
