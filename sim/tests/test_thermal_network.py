import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.integrate import solve_ivp

from sim.api import SimulationConfig, SimulationSession
from sim.spacecraft_resources import SpacecraftResources, validate_resource_specs
from sim.spacecraft_resources.model import SIGMA
from sim.tests.test_spacecraft_resources import ENV, advance, specs, truth


def node(name, temperature, capacity=1000, heat=0):
    return {"id": name, "initial_temperature_k": temperature, "heat_capacity_j_k": capacity, "internal_heat_w": heat}


def face(name, area=1):
    return {
        "node": name,
        "area_m2": area,
        "normal_body": [1, 0, 0],
        "solar_absorptivity": 0,
        "infrared_emissivity": 0.8,
    }


def thermal(nodes, *, links=(), surfaces=(), **routing):
    return {
        "enabled": True,
        "earth_ir_w_m2": 0,
        "network": {"nodes": nodes, "links": list(links), "surfaces": list(surfaces), **routing},
    }


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_single_node_transient_recovers_scalar_model(backend):
    single = specs()["thermal"]
    single.update(earth_ir_w_m2=0, solar_absorptivity=0, internal_heat_w=1234)
    lumped = thermal([node("body", 290, 10000, 1234)], surfaces=[face("body", 4)])
    rows = [
        advance(SpacecraftResources.from_specs({"thermal": config, "numeric_backend": backend}), h=20).resource_state
        for config in (single, lumped)
    ]
    for key in ("temperature_k", "radiated_heat_w", "stored_heat_w", "internal_heat_energy_j"):
        assert rows[1][key] == pytest.approx(rows[0][key], rel=1e-11)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_two_node_equilibrium_and_conservation(backend):
    heat = 0.8 * SIGMA * 300**4
    conductance = 20
    cfg = thermal(
        [node("payload", 300 + heat / conductance, heat=heat), node("radiator", 300)],
        links=[{"from": "payload", "to": "radiator", "conductance_w_k": conductance}],
        surfaces=[face("radiator")],
    )
    model = SpacecraftResources.from_specs({"thermal": cfg, "numeric_backend": backend})
    row = advance(model, h=100).resource_state
    assert row["thermal_node.payload.temperature_k"] - row["thermal_node.radiator.temperature_k"] == pytest.approx(
        heat / conductance
    )
    assert row["thermal_node.payload.conducted_heat_w"] == pytest.approx(-heat)
    assert row["thermal_node.radiator.conducted_heat_w"] == pytest.approx(heat)
    assert row["stored_heat_w"] == pytest.approx(0, abs=1e-9)
    assert abs(row["thermal_balance_residual_w"]) < 1e-9


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_signed_link_flows_keep_distinct_ids_with_double_underscores(backend):
    # Both transfers formerly used A__B__C, canceling in a total by link ID.
    cfg = thermal(
        [node("A", 310), node("B__C", 300), node("A__B", 290), node("C", 300)],
        links=[
            {"from": "A", "to": "B__C", "conductance_w_k": 2},
            {"from": "A__B", "to": "C", "conductance_w_k": 2},
            {"from": "B__C", "to": "C", "conductance_w_k": 1},
        ],
    )
    model = SpacecraftResources.from_specs({"thermal": cfg, "numeric_backend": backend})
    row = advance(model, h=1).resource_state
    flows = row["resource_link_flows"]
    assert len({flow["link_id"] for flow in flows}) == 3
    assert flows[2]["link_id"] == "B__C__C"
    assert flows[0]["heat_energy_j"] > 0
    assert flows[1]["heat_energy_j"] == pytest.approx(-flows[0]["heat_energy_j"])


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_closed_network_transient_converges_and_preserves_energy(backend):
    cfg = thermal([node("a", 350), node("b", 250)], links=[{"from": "a", "to": "b", "conductance_w_k": 20}])
    model = SpacecraftResources.from_specs({"thermal": cfg, "numeric_backend": backend})
    exact = 300 + 50 * np.exp(-2 * 20 * 10 / 1000)
    errors = []
    for step in (2, 1, 0.5):
        state = truth()
        for _ in range(round(10 / step)):
            state = advance(model, state, h=step)
        row = state.resource_state
        errors.append(abs(row["thermal_node.a.temperature_k"] - exact))
        assert row["temperature_k"] == pytest.approx(300)
        assert abs(row["thermal_balance_residual_w"]) < 1e-8
    assert errors[2] < errors[1] < errors[0]


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_ten_node_solar_thermal_transient_against_dop853(backend):
    names = [f"n{index}" for index in range(10)]
    initial = np.linspace(275.0, 310.0, len(names))
    capacities = np.linspace(1200.0, 3400.0, len(names))
    heat = np.linspace(15.0, 185.0, len(names))
    conductance = np.linspace(10.0, 48.0, len(names) - 1)
    cfg = thermal(
        [node(name, t, c, q) for name, t, c, q in zip(names, initial, capacities, heat, strict=True)],
        links=[
            {"from": names[i], "to": names[i + 1], "conductance_w_k": g}
            for i, g in enumerate(conductance)
        ],
        surfaces=[
            dict(face(names[0], 0.6), normal_body=[1, 0, 0], solar_absorptivity=0.35),
            dict(face(names[-1], 1.2), normal_body=[-1, 0, 0], solar_absorptivity=0.65),
        ],
    )
    cfg.update(earth_albedo=0.0, solar_irradiance_w_m2=1361.0)

    def derivative(_, temperature):
        transfer = conductance * (temperature[1:] - temperature[:-1])
        watts = heat.copy()
        watts[:-1] += transfer
        watts[1:] -= transfer
        watts[0] += 1361.0 * 0.6 * 0.35
        watts[[0, -1]] -= 5.670374419e-8 * 0.8 * np.array([0.6, 1.2]) * temperature[[0, -1]] ** 4
        return watts / capacities

    reference = solve_ivp(derivative, (0, 160), initial, method="DOP853", rtol=1.0e-12, atol=1.0e-12)
    assert reference.success
    expected = reference.y[:, -1]
    errors = []
    for step in (1.0, 0.5, 0.25):
        model = SpacecraftResources.from_specs({"thermal": cfg, "numeric_backend": backend})
        state = truth()
        for _ in range(round(160 / step)):
            state = advance(model, state, h=step)
        observed = [state.resource_state[f"thermal_node.{name}.temperature_k"] for name in names]
        errors.append(np.max(np.abs(expected - observed)))
    assert errors[-1] < 0.01, errors
    assert errors[-1] < 0.6 * errors[1] < 0.36 * errors[0], errors


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_substep_schedule_routes_served_power_and_losses(backend):
    cfg = thermal([node("payload", 300), node("bus", 300)], load_node="payload", loss_node="bus")
    power = dict(
        specs()["power"],
        baseline_load_w=0,
        max_discharge_w=100,
        discharge_efficiency=0.8,
        load_heat_fraction=0.5,
        load_schedule=[{"time_s": 0.25, "load_w": 250}, {"time_s": 0.75, "load_w": 0}],
    )
    model = SpacecraftResources.from_specs({"thermal": cfg, "power": power, "numeric_backend": backend})
    row = advance(model, truth(-7000), h=1).resource_state
    assert row["load_served_energy_j"] == pytest.approx(50)
    assert row["unmet_load_energy_j"] == pytest.approx(75)
    assert row["internal_heat_energy_j"] == pytest.approx(37.5)
    assert row["thermal_node.payload.temperature_k"] == pytest.approx(300.025)
    assert row["thermal_node.bus.temperature_k"] == pytest.approx(300.0125)
    assert row["interval_start_s"] == 0.75
    assert row["load_served_w"] == 0


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_schedule_splits_short_step_at_late_epoch(backend):
    start_s, step_s = 10_000_000.0, 0.01
    end_s = start_s + step_s
    change_s = start_s + 0.005
    power = dict(
        specs()["power"],
        baseline_load_w=40,
        load_schedule=[{"time_s": change_s, "load_w": 100}],
    )
    model = SpacecraftResources.from_specs({"power": power, "numeric_backend": backend})

    row = advance(model, truth(-7000, t=start_s), h=step_s).resource_state

    before_fraction = (change_s - start_s) / (end_s - start_s)
    expected = step_s * (40 * before_fraction + 100 * (1 - before_fraction))
    assert row["load_served_energy_j"] == pytest.approx(expected, abs=1e-12, rel=0)
    assert row["interval_start_s"] == change_s
    assert row["time_s"] == end_s
    assert row["load_demand_w"] == 100


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_short_surface_pulse_survives_nearby_regular_split(backend):
    # At this epoch the two pulse edges are four clock ULPs apart.
    # The generated midpoint is between them, inside the tick tolerance.
    start = 100_000_000.0
    width = 2.0**-24
    first = start + 0.5 - width / 2
    heater = dict(
        face("body"), id="heater", infrared_emissivity=0,
        applied_flux_schedule=[
            {"time_s": first, "flux_w_m2": 1 / width},
            {"time_s": first + width, "flux_w_m2": 0},
        ],
    )
    cfg = thermal([node("body", 300, capacity=1)], surfaces=[heater])
    cfg["max_step_s"] = 0.5
    model = SpacecraftResources.from_specs({"thermal": cfg, "numeric_backend": backend})
    row = model.advance(truth(t=start), truth(t=start + 1), ENV, 1.0, subdivide=True)

    assert row["applied_heat_energy_j"] == pytest.approx(1.0)
    assert row["thermal_face.heater.applied_heat_energy_j"] == pytest.approx(1.0)
    assert row["temperature_k"] == pytest.approx(301.0)
    assert row["thermal_node.body.peak_time_s"] == first + width


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_regular_thermal_substeps_survive_late_epoch_clock_tolerance(backend):
    start = 100_000_000.0
    step = 2.0**-23  # Eight clock ULPs, exactly representable at this epoch.
    cfg = thermal(
        [node("hot", 350, step), node("cold", 250, step)],
        links=[{"from": "hot", "to": "cold", "conductance_w_k": 1}],
    )
    cfg["max_step_s"] = step
    model = SpacecraftResources.from_specs({"thermal": cfg, "numeric_backend": backend})
    row = model.advance(truth(t=start), truth(t=start + 8 * step), ENV, 8 * step, subdivide=True)

    assert len(row["resource_link_flows"]) == 8
    # Backward Euler divides the hot node's excess above the mean by three per step.
    assert row["thermal_node.hot.temperature_k"] == pytest.approx(300 + 50 / 3**8, abs=1e-10)


def test_nearby_schedule_cannot_stretch_regular_thermal_step():
    start = 100_000_000.0
    step = 2.0**-23
    change = start + 1.75 * step
    heater = dict(
        face("body"), id="heater", infrared_emissivity=0,
        applied_flux_schedule=[{"time_s": change, "flux_w_m2": 1.0}],
    )
    cfg = thermal(
        [node("body", 300), node("sink", 300)], surfaces=[heater],
        links=[{"from": "body", "to": "sink", "conductance_w_k": 1}],
    )
    cfg["max_step_s"] = step
    model = SpacecraftResources.from_specs({"thermal": cfg})
    row = model.advance(truth(t=start), truth(t=start + 8 * step), ENV, 8 * step, subdivide=True)
    flows = row["resource_link_flows"]
    assert change in [r["time_s"] for r in flows]
    assert max(r["time_s"] - r["interval_start_s"] for r in flows) <= step


def test_oriented_faces_absorb_sun_and_earth_on_opposite_sides():
    front, back = face("front"), face("back")
    front["solar_absorptivity"] = back["solar_absorptivity"] = 0.5
    back["normal_body"] = [-1, 0, 0]
    cfg = thermal([node("front", 300), node("back", 300)], surfaces=[front, back])
    cfg.update(earth_albedo=0, earth_ir_w_m2=237)
    rows = [
        advance(SpacecraftResources.from_specs({"thermal": cfg, "numeric_backend": backend})).resource_state
        for backend in ("rust", "python")
    ]
    assert rows[0] == pytest.approx(rows[1], rel=1e-10, abs=1e-9)
    row = rows[0]
    assert row["thermal_node.front.absorbed_heat_w"] == pytest.approx(row["solar_heat_w"])
    assert row["thermal_node.back.absorbed_heat_w"] == pytest.approx(row["earth_ir_heat_w"])
    assert row["earth_ir_heat_w"] > 0
    assert row["solar_heat_w"] == pytest.approx(row["solar_irradiance_w_m2"] * 0.5)


@pytest.mark.parametrize(
    "change",
    [
        {"nodes": [node("a", 300), node("a", 100)]},
        {"links": [{"from": "a", "to": "missing", "conductance_w_k": 1}]},
        {"links": [{"from": "a", "to": "a", "conductance_w_k": 1}]},
        {"surfaces": [dict(face("a"), normal_body=[0, 0, 0])]},
        {"surfaces": [dict(face("a"), unknown=1)]},
        {"load_node": "a"},
    ],
)
def test_invalid_network_rejected(change):
    cfg = thermal([node("a", 300)])
    cfg["network"].update(change)
    with pytest.raises(ValueError):
        validate_resource_specs({"thermal": cfg})


@pytest.mark.parametrize(
    ("resource_specs", "message"),
    [
        ({"numeric_backend": []}, r"specs\.numeric_backend must be python or rust"),
        (
            {"thermal": thermal([node("a", 300, capacity=10**400)])},
            r"specs\.thermal\.network\.nodes\[0\]\.heat_capacity_j_k must be a finite number",
        ),
        (
            {"thermal": thermal([node("a", 300)], surfaces=[dict(face("a"), normal_body={"x": 1})])},
            r"specs\.thermal\.network\.surfaces\[0\]\.normal_body must be a finite nonzero 3-vector",
        ),
        (
            {"thermal": dict(specs()["thermal"], area_mode={})},
            r"specs\.thermal\.area_mode must be constant or geometry",
        ),
        (
            {"power": dict(specs()["power"], panels=[{"area_m2": 1, "normal_body": [10**400, 0, 0], "efficiency": 1}])},
            r"specs\.power\.panels\[0\]\.normal_body must be a finite nonzero 3-vector",
        ),
    ],
    ids=["backend-list", "oversized-capacity", "normal-mapping", "area-mode-mapping", "oversized-panel-normal"],
)
def test_malformed_resource_specs_report_field_errors(resource_specs, message):
    with pytest.raises(ValueError, match=message):
        validate_resource_specs(resource_specs)


def test_mixed_models_and_decreasing_load_schedule_rejected():
    with pytest.raises(ValueError, match="single-node"):
        validate_resource_specs({"thermal": dict(thermal([node("a", 300)]), initial_temperature_k=300)})
    with pytest.raises(ValueError, match="increase strictly"):
        validate_resource_specs(
            {"power": dict(specs()["power"], load_schedule=[{"time_s": 2, "load_w": 4}, {"time_s": 1, "load_w": 3}])}
        )


def test_network_normal_entry_points_and_review(tmp_path):
    doc = yaml.safe_load(Path("configs/thermal_network_compute_burst.yaml").read_text())
    doc["simulator"]["duration_s"] = 4
    doc["outputs"]["output_dir"] = str(tmp_path)
    session = SimulationSession(SimulationConfig.from_dict(doc))
    assert session.reset().spacecraft_resources["spacecraft"]["thermal_node.payload.temperature_k"] == 320
    result = session.run()
    rows = (
        result.review()
        .query(
            "SELECT node_id, time_s, temperature_k, conducted_heat_w FROM spacecraft_thermal_nodes "
            "ORDER BY time_s, node_id"
        )
        .rows
    )
    assert len(rows) == 6
    assert rows[0]["conducted_heat_w"] is None
    assert rows[-2]["temperature_k"] > 320
    with (tmp_path / "spacecraft_resources.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    saved = json.loads((tmp_path / "spacecraft_resources.json").read_text())["objects"]["spacecraft"]
    for i in range(3):
        key = "thermal_node.payload.temperature_k"
        assert float(csv_rows[i][key]) == saved[i][key] == rows[2 * i]["temperature_k"]


@pytest.mark.parametrize("deploy_time_s", [0, 1])
def test_deployed_spacecraft_records_initial_thermal_state(tmp_path, deploy_time_s):
    doc = yaml.safe_load(Path("configs/thermal_network_compute_burst.yaml").read_text())
    doc["simulator"].update(duration_s=2, dt_s=1)
    doc["simulator"]["dynamics"]["orbit"]["orbit_substep_s"] = 1
    doc["outputs"]["output_dir"] = str(tmp_path)
    surface = doc["objects"]["spacecraft"]["specs"]["thermal"]["network"]["surfaces"][0]
    surface.update(id="panel", applied_flux_schedule=[{"time_s": 0, "flux_w_m2": 0}])
    doc["objects"]["spacecraft"]["initial_state"] = {
        "source": "rocket_deployment",
        "deploy_time_s": deploy_time_s,
    }
    doc["objects"]["rocket"] = {
        "kind": "rocket",
        "enabled": True,
        "initial_state": {"launch_lat_deg": 0, "launch_lon_deg": 0, "launch_alt_km": 100},
    }
    result = SimulationSession(SimulationConfig.from_dict(doc)).run()

    initial = result.snapshot(deploy_time_s).spacecraft_resources["spacecraft"]
    assert initial["time_s"] == deploy_time_s
    assert initial["thermal_node.payload.temperature_k"] == 320
    assert initial["thermal_node.payload.peak_time_s"] == deploy_time_s
    assert initial["battery_soc"] == 1
    rows = result.review().query(
        "SELECT time_s, temperature_k, internal_heat_w FROM spacecraft_thermal_nodes "
        "WHERE node_id = 'payload' ORDER BY time_s"
    ).rows
    assert rows[0] == {"time_s": deploy_time_s, "temperature_k": 320, "internal_heat_w": None}
    assert [row["time_s"] for row in rows] == list(range(deploy_time_s, 3))


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_housekeeping_uses_reserve_and_only_served_watts_heat_the_bus(backend):
    cfg = thermal([node("payload", 300), node("bus", 300)], load_node="payload", loss_node="bus")
    power = dict(
        specs()["power"], battery_capacity_wh=1.5, initial_soc=1, discharge_efficiency=1,
        housekeeping_reserve_wh=1, housekeeping_load_w=10, load_heat_fraction=0.5,
    )
    model = SpacecraftResources.from_specs({"thermal": cfg, "power": power, "numeric_backend": backend})
    state = truth(-7000)
    for seconds, served, bus, energy in ((36, 50, 10, 1), (36, 10, 10, 0.9), (360, 9, 9, 0), (36, 0, 0, 0)):
        state = advance(model, state, h=seconds)
        row = state.resource_state
        assert row["load_demand_w"] == 110
        assert row["load_served_w"] == pytest.approx(served)
        assert row["housekeeping_served_w"] == pytest.approx(bus)
        assert row["thermal_node.payload.internal_heat_w"] == pytest.approx((served - bus) * 0.5)
        assert row["thermal_node.bus.internal_heat_w"] == pytest.approx(bus * 0.5)
        assert row["battery_energy_wh"] == pytest.approx(energy)
        assert row["power_balance_residual_w"] == pytest.approx(0)
    assert row["housekeeping_served_energy_j"] == pytest.approx(3960)
    assert row["load_served_energy_j"] == pytest.approx(5400)
    state.position_eci_km = np.array([7000.0, 0.0, 0.0])
    row = advance(model, state, h=36).resource_state
    assert row["load_served_w"] == 110 and row["housekeeping_served_w"] == 10
    assert row["battery_charge_w"] > 0


@pytest.mark.parametrize("baseline,reserve", [(10, 101), (0, 1), (-1, 0)])
def test_invalid_housekeeping_reserve(baseline, reserve):
    cfg = specs()
    cfg["power"].update(housekeeping_load_w=baseline, housekeeping_reserve_wh=reserve)
    with pytest.raises(ValueError, match="housekeeping"):
        validate_resource_specs(cfg)


@pytest.mark.parametrize(
    ("load", "field"),
    [
        ({"baseline_load_w": 1e308}, r"power\.baseline_load_w"),
        ({"load_schedule": [{"time_s": 0, "load_w": 1e308}]}, r"power\.load_schedule\[0\]\.load_w"),
    ],
)
def test_housekeeping_rejects_nonfinite_combined_bus_demand(load, field):
    power = dict(specs()["power"], housekeeping_load_w=1e308, **load)

    with pytest.raises(ValueError, match=field + r" plus housekeeping_load_w must be finite"):
        validate_resource_specs({"power": power})


def test_mixed_unknown_resource_fields_report_mapping_error():
    with pytest.raises(ValueError, match=r"specs\.thermal: unknown fields") as exc:
        validate_resource_specs({"thermal": {"enabled": True, "typo": 0, 7: 0}})

    assert "typo" in str(exc.value) and "7" in str(exc.value)
