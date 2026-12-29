"""Focused tests for thermal operating limits and resource-load controls."""

import numpy as np
import pytest

from sim.core.models import StateTruth
from sim.dynamics.orbit.epoch import AU_KM
from sim.spacecraft_resources import SpacecraftResources, validate_resource_specs
from sim.spacecraft_resources.controls import ResourceControlSet

ENV = {"sun_pos_eci_km": [AU_KM, 0.0, 0.0], "srp_shadow_model": "conical", "srp": False}


def _truth(t=0.0):
    return StateTruth(
        np.array([-7000.0, 0.0, 0.0]),
        np.array([0.0, 7.5, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
        100.0,
        t,
    )


def _config(**control):
    return {
        "numeric_backend": "python",
        "thermal": {
            "enabled": True,
            "earth_ir_w_m2": 0.0,
            "network": {
                "nodes": [{"id": "payload", "initial_temperature_k": 300.0, "heat_capacity_j_k": 100.0}],
                "surfaces": [],
                "load_node": "payload",
            },
        },
        "power": {
            "enabled": True,
            "panels": [{"area_m2": 1.0, "normal_body": [1, 0, 0], "efficiency": 0.3}],
            "baseline_load_w": 0.0,
            "battery_capacity_wh": 100.0,
            "initial_soc": 1.0,
            "max_charge_w": 100.0,
            "max_discharge_w": 100.0,
            "controlled_loads": [{
                "id": "payload",
                "baseline_load_w": 20.0,
                "priority": 10,
                **control,
            }],
        },
    }


def _advance(model, state, dt):
    end = state.copy()
    end.t_s += dt
    end.resource_state = model.advance(state, end, ENV, dt)
    return end


def test_native_control_config_snapshot_is_private_and_replacement_safe():
    import gc
    import pickle
    import weakref
    from dataclasses import replace

    from sim.rust_spacecraft_backend import _control_config, _control_snapshots

    cfg = _config(thermal_control={
        "node_id": "payload", "maximum_temperature_k": 320.0,
        "restart_temperature_k": 298.0, "response": "throttle", "tick_s": 2.0,
    })
    cfg["power"]["controlled_loads"].append({
        "id": "radio", "baseline_load_w": 3.0, "heat_fraction": 0.0, "priority": -1,
    })
    model = SpacecraftResources.from_specs(cfg)
    controls = model.control_set
    serialized = pickle.dumps(controls)
    first = _control_config(model)
    expected = first.tobytes()
    first[:] = 0.0
    second = _control_config(model)
    assert second.tobytes() == expected
    assert second.base.shape == first.base.shape == (2, 10)
    assert second.flags.writeable and not np.shares_memory(first, second)
    assert pickle.dumps(controls) == serialized
    # Equal under Python comparison but different bytes on the wire.
    payload, radio = controls.loads
    controls.loads = (payload, replace(radio, heat_fraction=-0.0))
    assert np.signbit(_control_config(model)[18])
    assert controls in _control_snapshots
    ref = weakref.ref(controls)
    del controls, model
    gc.collect()
    assert ref() is None


def test_controlled_load_is_stateful_and_preserves_requested_vs_served_energy():
    model = SpacecraftResources.from_specs(_config(thermal_control={
        "node_id": "payload",
        "maximum_temperature_k": 300.1,
        "restart_temperature_k": 299.9,
        "response": "suspend",
        "tick_s": 1.0,
    }))
    state = _truth()
    state = _advance(model, state, 1.0)
    first = state.resource_state
    assert first["resource_load.payload.load_demand_w"] == pytest.approx(20.0)
    assert first["resource_load.payload.load_served_w"] == pytest.approx(20.0)
    assert first["thermal_node.payload.temperature_k"] > 300.1
    assert first["resource_control.payload.tripped"] == 0.0
    assert first["resource_control.payload.trip_count"] == 0.0
    assert 0.0 < first["resource_control.payload.crossing_time_s"] < 1.0
    assert first["resource_events"][0]["kind"] == "thermal_excursion"
    assert first["resource_load.payload.withheld_energy_j"] == pytest.approx(0.0)

    state = _advance(model, state, 1.0)
    second = state.resource_state
    assert second["resource_control.payload.tripped"] == 1.0
    assert second["resource_load.payload.load_demand_w"] == pytest.approx(0.0)
    assert second["resource_load.payload.load_served_w"] == pytest.approx(0.0)
    assert second["resource_load.payload.requested_energy_j"] == pytest.approx(40.0)
    assert second["resource_load.payload.withheld_energy_j"] == pytest.approx(20.0)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("limit, action_time", [(299.0, 0.0), (300.1, 1.0)])
def test_control_promotion_keeps_prior_events_and_emits_limit_once(backend, limit, action_time):
    cfg = _config(thermal_control={
        "node_id": "payload", "maximum_temperature_k": limit, "restart_temperature_k": 298.0,
        "response": "suspend", "tick_s": 1.0,
    })
    cfg["numeric_backend"] = backend
    model = SpacecraftResources.from_specs(cfg)
    first = _advance(model, _truth(), 1.0)
    second = _advance(model, first, 1.0)
    third = _advance(model, second, 1.0)
    if action_time == 1.0:
        excursion = first.resource_state["resource_events"][0]
        assert excursion["kind"] == "thermal_excursion"
        assert 0.0 < excursion["time_s"] < 1.0
    trip = second.resource_state["resource_events"][0]
    assert trip["kind"] == "thermal_limit"
    assert trip["time_s"] == action_time
    assert third.resource_state["resource_events"] == [trip]
    assert [
        row["time_s"] for state in (first, second, third)
        for row in state.resource_state.get("resource_limits", ())
    ] == [action_time]


def test_throttle_and_restart_hysteresis():
    cfg = _config(thermal_control={
        "node_id": "payload",
        "maximum_temperature_k": 300.1,
        "restart_temperature_k": 300.0,
        "response": "throttle",
        "throttle_fraction": 0.25,
        "tick_s": 0.5,
    })
    model = SpacecraftResources.from_specs(cfg)
    state = _truth()
    state = _advance(model, state, 1.0)
    assert state.resource_state["resource_control.payload.active_fraction"] == pytest.approx(0.25)
    state = _advance(model, state, 1.0)
    # With no radiator the node remains hot, so throttling stays in force.
    assert state.resource_state["resource_control.payload.tripped"] == 1.0
    assert state.resource_state["resource_control.payload.active_fraction"] == pytest.approx(0.25)
    assert state.resource_state["resource_load.payload.load_served_w"] == pytest.approx(5.0)


def test_heater_requires_power_and_routes_heat_to_declared_node():
    cfg = _config(thermal_control={
        "node_id": "payload",
        "maximum_temperature_k": 400.0,
        "restart_temperature_k": 390.0,
        "response": "monitor",
        "tick_s": 1.0,
        "heater_load_w": 10.0,
        "heater_on_below_k": 301.0,
    })
    model = SpacecraftResources.from_specs(cfg)
    state = _advance(model, _truth(), 1.0)
    row = state.resource_state
    assert row["resource_control.heater.payload.requested_w"] == pytest.approx(10.0)
    assert row["resource_control.heater.payload.served_w"] == pytest.approx(10.0)
    assert row["resource_control.heater.payload.served_energy_j"] == pytest.approx(10.0)
    # Served load plus the declared heater and conversion loss from the
    # battery's 95% conversion efficiency are all physical heat sources.
    assert row["thermal_node.payload.internal_heat_w"] == pytest.approx(30.0 / 0.95)


def test_validation_rejects_invalid_control_and_supports_load_alias():
    cfg = _config(thermal_control={
        "node_id": "payload", "maximum_temperature_k": 300.0,
        "restart_temperature_k": 301.0, "response": "suspend",
    })
    with pytest.raises(ValueError, match="restart_temperature_k"):
        validate_resource_specs(cfg)
    cfg = _config(thermal_control={
        "node_id": "payload", "maximum_temperature_k": 300.0,
        "response": "monitor",
    })
    cfg["power"]["loads"] = cfg["power"].pop("controlled_loads")
    _, power = validate_resource_specs(cfg)
    assert power["controlled_loads"][0]["id"] == "payload"


def test_control_tick_boundaries_are_sorted_and_deterministic():
    controls = ResourceControlSet(({
        "id": "b", "baseline_load_w": 1, "load_schedule": [{"time_s": 1.5, "load_w": 2}],
        "heat_fraction": 1, "priority": 1,
        "thermal_control": {
            "node_id": "payload", "maximum_temperature_k": 400, "restart_temperature_k": 390,
            "response": "monitor", "throttle_fraction": 0.5, "tick_s": 1,
            "heater_load_w": 0, "heater_node_id": "payload", "heater_on_below_k": None,
        },
    },))
    assert controls.tick_boundaries(0.0, 3.0) == (1.0, 1.5, 2.0)


def test_base_and_controlled_load_schedule_boundaries():
    cfg = _config(load_schedule=[{"time_s": 2.0, "load_w": 3.5}, {"time_s": 5.0, "load_w": 0.0}])
    cfg["power"].update(
        baseline_load_w=0.5,
        housekeeping_load_w=0.25,
        load_schedule=[{"time_s": 1.0, "load_w": 4.0}, {"time_s": 5.0, "load_w": 7.0}],
    )
    model = SpacecraftResources.from_specs(cfg)
    load = model.control_set.loads[0]
    for boundary, before, after in (
        (1.0, (0.5, 20.0), (4.0, 20.0)),
        (2.0, (4.0, 20.0), (4.0, 3.5)),
        (5.0, (4.0, 3.5), (7.0, 0.0)),
    ):
        for time_s, (base, controlled) in (
            (np.nextafter(boundary, -np.inf), before),
            (boundary, after),
            (np.nextafter(boundary, np.inf), after),
        ):
            assert model.base_demand_at(time_s) == base
            assert load.nominal_load_w(time_s) == controlled
            assert model.demand_at(time_s) == base + controlled + 0.25


@pytest.mark.parametrize("response", ["suspend", "throttle"])
def test_default_resource_events_match_reference_through_restart(response):
    control = dict(node_id="payload", maximum_temperature_k=300.1, restart_temperature_k=300.,
                   response=response, tick_s=0.5)
    if response == "throttle":
        control["throttle_fraction"] = 0.25
    cfg = _config(thermal_control=control)
    reference = SpacecraftResources.from_specs(cfg)
    del cfg["numeric_backend"]
    selected = SpacecraftResources.from_specs(cfg)
    assert selected.numeric_backend == "rust"
    left, right = _truth(), _truth()
    for i, dt in enumerate((0.5, 0.5, 1., 1.)):
        if i == 2:
            selected = SpacecraftResources.from_specs(cfg)
            left.resource_state["thermal_node.payload.temperature_k"] = 299.
            right.resource_state["thermal_node.payload.temperature_k"] = 299.
        left, right = _advance(reference, left, dt), _advance(selected, right, dt)
        assert right.resource_state.get("resource_events") == left.resource_state.get("resource_events")
        for key in ("thermal_node.payload.temperature_k", "resource_control.payload.tripped",
                    "resource_load.payload.load_served_w", "resource_load.payload.withheld_energy_j"):
            assert right.resource_state[key] == pytest.approx(left.resource_state[key], rel=1e-13, abs=1e-13)
