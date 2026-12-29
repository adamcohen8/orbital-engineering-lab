"""Independent acceptance checks for coupled thermal resource controls.

These tests intentionally exercise the public resource owner instead of its
unit-test helpers.  They cover the evidence contract that a study reviewer
needs: event timing, sparse records, per-load accounting and continuation
parity across output boundaries.
"""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from sim.core.models import StateTruth
from sim.dynamics.orbit.epoch import AU_KM
from sim.spacecraft_resources import SpacecraftResources
from sim.spacecraft_resources.artifacts import normalize_resource_histories
from sim.spacecraft_resources.controls import ResourceControlSet

ENV = {
    "sun_pos_eci_km": [AU_KM, 0.0, 0.0],
    "srp_shadow_model": "conical",
    "srp": False,
}


def _truth(time_s: float = 0.0) -> StateTruth:
    return StateTruth(
        np.array([-7000.0, 0.0, 0.0]),
        np.array([0.0, 7.5, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
        100.0,
        time_s,
    )


def _config(*, tick_s: float = 1.0, max_step_s: float = 0.25, two_loads: bool = False) -> dict:
    loads = [
        {
            "id": "payload",
            "baseline_load_w": 20.0,
            "priority": 10,
            "heat_fraction": 0.75,
            "thermal_control": {
                "node_id": "payload",
                "maximum_temperature_k": 300.1,
                "restart_temperature_k": 299.9,
                "response": "suspend",
                "tick_s": tick_s,
            },
        }
    ]
    if two_loads:
        loads.append(
            {
                "id": "radio",
                "baseline_load_w": 10.0,
                "priority": 1,
                "heat_fraction": 0.25,
                "thermal_control": {
                    "node_id": "payload",
                    "maximum_temperature_k": 300.1,
                    "restart_temperature_k": 299.9,
                    "response": "suspend",
                    "tick_s": tick_s,
                },
            }
        )
    return {
        "numeric_backend": "python",
        "thermal": {
            "enabled": True,
            "earth_ir_w_m2": 0.0,
            "max_step_s": max_step_s,
            "network": {
                "nodes": [{
                    "id": "payload",
                    "initial_temperature_k": 300.0,
                    "heat_capacity_j_k": 100.0,
                }],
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
            "controlled_loads": loads,
        },
    }


def _model_and_state(**kwargs):
    model = SpacecraftResources.from_specs(_config(**kwargs))
    state = _truth()
    state.resource_state = model.initial_state(0.0)
    return model, state


def _advance(model: SpacecraftResources, state: StateTruth, duration_s: float) -> StateTruth:
    end = state.copy()
    end.t_s = state.t_s + duration_s
    end.resource_state = model.advance(state, end, ENV, duration_s, subdivide=True)
    return end


def test_incommensurate_control_clock_splits_resource_step_and_retains_sparse_event() -> None:
    controls = ResourceControlSet((
        {
            "id": "payload",
            "baseline_load_w": 20.0,
            "priority": 1,
            "heat_fraction": 1.0,
            "thermal_control": {
                "node_id": "payload",
                "maximum_temperature_k": 400.0,
                "restart_temperature_k": 390.0,
                "response": "monitor",
                "tick_s": 0.7,
                "throttle_fraction": 0.5,
                "heater_load_w": 0.0,
                "heater_node_id": "payload",
                "heater_on_below_k": None,
            },
        },
    ))
    assert controls.tick_boundaries(0.0, 2.2) == pytest.approx((0.7, 1.4, 2.1))

    model, state = _model_and_state(tick_s=0.7, max_step_s=0.25)
    state = _advance(model, state, 2.2)
    row = state.resource_state
    assert row["resource_control.payload.trip_count"] == 1.0
    assert row["resource_control.payload.last_event_time_s"] > 0.0
    assert row["resource_control.payload.last_event_time_s"] <= 2.2

    objects, records = normalize_resource_histories({"vehicle": [
        {"time_s": 0.0, **model.initial_state(0.0)},
        {"time_s": 2.2, **row},
    ]})
    assert "vehicle" in objects
    events = records["resource_events"]
    assert len(events) == 1
    assert events[0]["kind"] == "thermal_limit"
    assert events[0]["time_s"] == pytest.approx(row["resource_control.payload.last_event_time_s"])


def test_control_clock_does_not_emit_an_ulp_boundary_at_a_checkpoint() -> None:
    controls = ResourceControlSet((
        {
            "id": "payload",
            "baseline_load_w": 1.0,
            "heat_fraction": 1.0,
            "priority": 1,
            "heat_node_id": "payload",
            "thermal_control": {
                "node_id": "payload",
                "maximum_temperature_k": 400.0,
                "restart_temperature_k": 390.0,
                "response": "monitor",
                "throttle_fraction": 0.5,
                "tick_s": 0.1,
                "heater_load_w": 0.0,
                "heater_node_id": "payload",
                "heater_on_below_k": None,
            },
        },
    ))
    assert controls.tick_boundaries(0.3, 1.0) == pytest.approx(
        (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    )


def test_control_clock_preserves_a_nonzero_initialization_phase() -> None:
    controls = ResourceControlSet((
        {
            "id": "payload",
            "baseline_load_w": 1.0,
            "heat_fraction": 1.0,
            "priority": 1,
            "heat_node_id": "payload",
            "thermal_control": {
                "node_id": "payload",
                "maximum_temperature_k": 400.0,
                "restart_temperature_k": 390.0,
                "response": "monitor",
                "throttle_fraction": 0.5,
                "tick_s": 0.7,
                "heater_load_w": 0.0,
                "heater_node_id": "payload",
                "heater_on_below_k": None,
            },
        },
    ))
    state = controls.initial_state(0.05)
    state["resource_control.payload.controller_initialized"] = 1.0
    state["resource_control.payload.next_tick_s"] = 0.75
    assert controls.tick_boundaries(0.05, 2.0, state=state) == pytest.approx((0.75, 1.45))


def test_schedule_and_tick_coincidence_does_not_create_a_zero_length_interval() -> None:
    controls = ResourceControlSet((
        {
            "id": "payload",
            "baseline_load_w": 1.0,
            "load_schedule": [{"time_s": 0.3, "load_w": 2.0}],
            "heat_fraction": 1.0,
            "priority": 1,
            "heat_node_id": "payload",
            "thermal_control": {
                "node_id": "payload",
                "maximum_temperature_k": 400.0,
                "restart_temperature_k": 390.0,
                "response": "monitor",
                "throttle_fraction": 0.5,
                "tick_s": 0.1,
                "heater_load_w": 0.0,
                "heater_node_id": "payload",
                "heater_on_below_k": None,
            },
        },
    ))
    boundaries = controls.tick_boundaries(0.0, 0.5)
    assert boundaries == pytest.approx((0.1, 0.2, 0.3, 0.4))
    assert len(boundaries) == len(set(boundaries))


def test_solver_substeps_do_not_repeat_a_single_trip_or_restart_event() -> None:
    model, state = _model_and_state(tick_s=1.0, max_step_s=0.125)
    state = _advance(model, state, 2.0)
    row = state.resource_state
    assert row["resource_control.payload.trip_count"] == 1.0
    assert row["resource_control.payload.restart_count"] == 0.0
    assert row["resource_control.payload.tripped"] == 1.0
    assert row["resource_control.payload.last_event_code"] == 1.0


def test_simultaneous_loads_keep_independent_events_and_ledgers() -> None:
    model, state = _model_and_state(tick_s=0.7, max_step_s=0.25, two_loads=True)
    state = _advance(model, state, 1.0)
    row = state.resource_state

    events = [event for event in row["resource_events"] if event["kind"] == "thermal_limit"]
    assert {event["load_id"] for event in events} == {"payload", "radio"}
    assert len({event["event_id"] for event in events}) == 2
    for identifier in ("payload", "radio"):
        control_prefix = f"resource_control.{identifier}."
        load_prefix = f"resource_load.{identifier}."
        assert row[control_prefix + "trip_count"] == 1.0
        assert row[control_prefix + "tripped"] == 1.0
        assert row[load_prefix + "requested_energy_j"] == pytest.approx(
            row[load_prefix + "served_energy_j"]
            + row[load_prefix + "unmet_energy_j"]
            + row[load_prefix + "withheld_energy_j"]
        )
    sparse_by_id = {record["load_id"]: record for record in row["resource_loads"]}
    for identifier in ("payload", "radio"):
        prefix = f"resource_load.{identifier}."
        assert sparse_by_id[identifier]["heat_w"] == pytest.approx(row[prefix + "heat_w"])


def test_short_intertick_excursion_is_retained_without_a_protective_action() -> None:
    # A scalar body with a small radiator crosses the limit while the load is
    # on, then cools below it after its scheduled change.  The controller tick
    # is intentionally later than both crossings.
    config = {
        "numeric_backend": "python",
        "thermal": {
            "enabled": True,
            "initial_temperature_k": 300.0,
            "heat_capacity_j_k": 10.0,
            "solar_absorptivity": 0.0,
            "infrared_emissivity": 1.0,
            "projected_area_m2": 1.0,
            "radiating_area_m2": 0.01,
            "earth_albedo": 0.0,
            "earth_ir_w_m2": 0.0,
            "max_step_s": 0.05,
        },
        "power": {
            "enabled": True,
            "panels": [{"area_m2": 1.0, "normal_body": [-1, 0, 0], "efficiency": 0.3}],
            "baseline_load_w": 0.0,
            "battery_capacity_wh": 100.0,
            "initial_soc": 1.0,
            "max_charge_w": 100.0,
            "max_discharge_w": 100.0,
            "controlled_loads": [{
                "id": "payload",
                "baseline_load_w": 0.0,
                "load_schedule": [
                    {"time_s": 0.0, "load_w": 20.0},
                    {"time_s": 0.2, "load_w": 0.0},
                ],
                "priority": 1,
                "heat_fraction": 1.0,
                "thermal_control": {
                    "node_id": "body",
                    "maximum_temperature_k": 300.1,
                    "restart_temperature_k": 299.9,
                    "response": "suspend",
                    "tick_s": 0.7,
                },
            }],
        },
    }
    model = SpacecraftResources.from_specs(config)
    state = _truth()
    state.resource_state = model.initial_state(0.0)
    state = _advance(model, state, 1.0)
    row = state.resource_state

    assert row["resource_control.payload.trip_count"] == 0.0
    assert row["resource_control.payload.tripped"] == 0.0
    excursion = [event for event in row["resource_events"] if event["kind"] == "thermal_excursion"]
    assert len(excursion) == 1
    assert 0.0 < excursion[0]["time_s"] < 0.2
    assert excursion[0]["detail_json"]["action_time_s"] == pytest.approx(0.7)


def test_schedule_change_between_output_samples_is_integrated_at_its_boundary() -> None:
    config = _config(tick_s=10.0, max_step_s=2.0)
    load = config["power"]["controlled_loads"][0]
    load.update(
        baseline_load_w=10.0,
        load_schedule=[{"time_s": 0.4, "load_w": 40.0}],
    )
    load["thermal_control"].update(maximum_temperature_k=500.0, restart_temperature_k=490.0)
    model = SpacecraftResources.from_specs(config)
    state = _truth()
    state.resource_state = model.initial_state(0.0)
    state = _advance(model, state, 1.0)

    row = state.resource_state
    assert row["resource_load.payload.requested_energy_j"] == pytest.approx(28.0)
    assert row["resource_load.payload.served_energy_j"] == pytest.approx(28.0)
    assert row["resource_load.payload.nominal_load_w"] == pytest.approx(40.0)
    assert row["interval_start_s"] == pytest.approx(0.4)


_CONTROL_KERNELS = (
    "resource_control_prepare_bytes",
    "resource_control_allocate_bytes",
    "resource_control_observe_bytes",
)


@pytest.mark.parametrize("backend", [None, "rust", "python"])
def test_controlled_load_dispatch_priority_and_trip_timing(monkeypatch, backend) -> None:
    from unittest.mock import Mock

    import oel_rust_orbit as native

    config = _config(two_loads=True)
    if backend is None:
        del config["numeric_backend"]
    else:
        config["numeric_backend"] = backend
    power = config["power"]
    power["panels"][0]["efficiency"] = 0.0
    power.update(max_discharge_w=24.0, discharge_efficiency=0.8)
    power["controlled_loads"].reverse()  # Lowest priority requests power first.

    spies = {name: Mock(wraps=getattr(native, name)) for name in _CONTROL_KERNELS}
    for name, spy in spies.items():
        monkeypatch.setattr(native, name, spy)
    model = SpacecraftResources.from_specs(config)
    row = _advance(model, _truth(), 2.0).resource_state
    assert model.numeric_backend == ("rust" if backend is None else backend)
    for name, spy in spies.items():
        assert spy.call_count == (0 if backend == "python" else 8), name

    # For the first second the 24 W bus supplies 20 W to the payload
    # and 4 W to the radio. The battery loses 24/0.8 - 24 = 6 W.
    # Heat is 20*0.75 + 4*0.25 + 6 = 22 W. The 100 J/K node needs
    # 10 J to trip, then continues heating until the one-second tick.
    assert row["battery_energy_wh"] == pytest.approx(100 - 30 / 3600, abs=1e-11)
    assert row["battery_loss_energy_j"] == pytest.approx(6, abs=1e-11)
    assert row["internal_heat_energy_j"] == pytest.approx(22, abs=1e-11)
    assert row["thermal_node.payload.temperature_k"] == pytest.approx(300.22, abs=1e-11)
    events = row["resource_events"]
    assert sorted(event["load_id"] for event in events) == ["payload", "radio"]
    for event in events:
        assert (event["kind"], event["status"], event["time_s"]) == ("thermal_limit", "suspend", 1.0)
        assert event["detail_json"]["threshold_time_s"] == pytest.approx(10 / 22, abs=1e-11)

    # Both loads are withheld from 1 to 2 s. Only the
    # radio had enabled demand that the battery could not serve.
    fields = ("requested", "enabled", "served", "unmet", "withheld")
    for load, expected in (("payload", [40, 20, 20, 0, 20]), ("radio", [20, 10, 4, 6, 10])):
        energies = [row[f"resource_load.{load}.{field}_energy_j"] for field in fields]
        assert energies == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize(
    "radio_priority,payload_priority,served",
    [
        (2**53, 2**53 + 1, (2, 20, 2)),  # Adjacent priorities collapse in a float.
        (2**63, 2**64, (2, 20, 2)),  # Both saturate a signed 64-bit integer.
        (10**400, 10**400 + 1, (2, 20, 2)),
        (2**64, 2**64, (10, 14, 0)),  # Equal priorities retain declaration order.
        (0, 0, (10, 8, 0)),  # Baseline wins the zero-priority tie.
        (-2**64, -(2**63), (0, 18, 0)),  # Both follow the baseline.
    ],
    ids=["adjacent", "above-i64", "above-f64", "positive-tie", "baseline-tie", "negative"],
)
def test_controlled_load_integer_order_includes_baseline_and_heater(
    backend, radio_priority, payload_priority, served,
) -> None:
    config = _config(two_loads=True)
    config["numeric_backend"] = backend
    power = config["power"]
    power["panels"][0]["efficiency"] = 0.0
    power.update(baseline_load_w=6.0, max_discharge_w=24.0)
    power["controlled_loads"].reverse()
    radio, payload = power["controlled_loads"]
    radio.pop("thermal_control")
    radio["priority"] = radio_priority
    payload["priority"] = payload_priority
    payload["thermal_control"].update(heater_load_w=2.0, heater_on_below_k=301.0)

    # 24 W available for a 6 W bus, 10 W radio, 20 W payload and 2 W heater.
    model = SpacecraftResources.from_specs(config)
    row = _advance(model, _truth(), 0.25).resource_state
    assert row["load_served_w"] == 24.0
    assert (
        row["resource_load.radio.load_served_w"],
        row["resource_load.payload.load_served_w"],
        row["resource_control.heater.payload.served_w"],
    ) == served
    assert [load.priority for load in model.control_set.loads] == [radio_priority, payload_priority]


@pytest.mark.parametrize("kernel", _CONTROL_KERNELS)
def test_native_controlled_loads_reject_missing_control_kernel(monkeypatch, kernel) -> None:
    import oel_rust_orbit as native

    config = _config()
    config["numeric_backend"] = "rust"
    monkeypatch.delattr(native, kernel)
    with pytest.raises(RuntimeError, match=kernel):
        _advance(SpacecraftResources.from_specs(config), _truth(), 0.25)


def test_starved_heater_does_not_add_thermal_heat_or_fake_energy() -> None:
    config = _config()
    config["power"]["panels"][0]["normal_body"] = [-1.0, 0.0, 0.0]
    config["power"]["initial_soc"] = 0.0
    control = config["power"]["controlled_loads"][0]["thermal_control"]
    control.update(
        maximum_temperature_k=500.0,
        restart_temperature_k=490.0,
        heater_load_w=10.0,
        heater_on_below_k=301.0,
    )
    model = SpacecraftResources.from_specs(config)
    state = _truth()
    state.resource_state = model.initial_state(0.0)
    state = _advance(model, state, 1.0)
    row = state.resource_state

    assert row["resource_control.heater.payload.requested_w"] == pytest.approx(10.0)
    assert row["resource_control.heater.payload.served_w"] == pytest.approx(0.0)
    assert row["resource_control.heater.payload.requested_energy_j"] == pytest.approx(10.0)
    assert row["resource_control.heater.payload.served_energy_j"] == pytest.approx(0.0)
    assert row["resource_control.heater.payload.heat_w"] == pytest.approx(0.0)
    assert row["thermal_node.payload.internal_heat_w"] == pytest.approx(0.0)


def test_per_load_energy_and_heat_ledgers_are_conserved() -> None:
    model, state = _model_and_state(tick_s=0.7, max_step_s=0.25, two_loads=True)
    state = _advance(model, state, 2.2)
    row = state.resource_state
    for identifier in ("payload", "radio"):
        prefix = f"resource_load.{identifier}."
        requested = row[prefix + "requested_energy_j"]
        served = row[prefix + "served_energy_j"]
        unmet = row[prefix + "unmet_energy_j"]
        withheld = row[prefix + "withheld_energy_j"]
        assert requested == pytest.approx(served + unmet + withheld, abs=1.0e-10)
        assert row[prefix + "load_served_w"] >= 0.0
    # The two heat fractions are intentionally different, so a shared total
    # cannot stand in for the per-load records.
    assert row["resource_load.payload.heat_w"] == pytest.approx(
        row["resource_load.payload.load_served_w"] * 0.75
    )
    assert row["resource_load.radio.heat_w"] == pytest.approx(
        row["resource_load.radio.load_served_w"] * 0.25
    )


def test_continuation_at_output_boundary_matches_one_uninterrupted_resource_step() -> None:
    continuous_model, continuous = _model_and_state(tick_s=0.7, max_step_s=0.25)
    continuous = _advance(continuous_model, continuous, 2.2)

    split_model, split = _model_and_state(tick_s=0.7, max_step_s=0.25)
    split = _advance(split_model, split, 1.1)
    checkpoint = deepcopy(split.resource_state)
    split = _advance(split_model, split, 1.1)

    assert checkpoint["resource_control.payload.trip_count"] == 1.0
    for key in (
        "battery_energy_wh",
        "battery_soc",
        "temperature_k",
        "resource_load.payload.requested_energy_j",
        "resource_load.payload.served_energy_j",
        "resource_load.payload.unmet_energy_j",
        "resource_load.payload.withheld_energy_j",
        "resource_control.payload.trip_count",
        "resource_control.payload.restart_count",
    ):
        assert split.resource_state[key] == pytest.approx(continuous.resource_state[key], rel=1.0e-11, abs=1.0e-11), key

    # A continuation carries the control state, rather than reinitializing a
    # hot payload and allowing a second trip to be hidden by output cadence.
    assert split.resource_state["resource_control.payload.tripped"] == continuous.resource_state[
        "resource_control.payload.tripped"
    ]


def test_json_checkpoint_round_trip_preserves_controller_state() -> None:
    continuous_model, continuous = _model_and_state(tick_s=0.7, max_step_s=0.25)
    continuous = _advance(continuous_model, continuous, 2.2)

    model, state = _model_and_state(tick_s=0.7, max_step_s=0.25)
    state = _advance(model, state, 1.1)
    # Resource state is the supported continuation payload for the owner.  A
    # JSON round trip mirrors a durable checkpoint without retaining Python
    # object identity or a live event-list reference.
    state.resource_state = json.loads(json.dumps(state.resource_state))
    state = _advance(model, state, 1.1)

    for key in (
        "resource_control.payload.active_fraction",
        "resource_control.payload.tripped",
        "resource_control.payload.trip_count",
        "resource_control.payload.restart_count",
        "resource_control.payload.last_event_time_s",
        "resource_load.payload.served_energy_j",
        "resource_load.payload.withheld_energy_j",
        "battery_energy_wh",
        "temperature_k",
    ):
        assert state.resource_state[key] == pytest.approx(continuous.resource_state[key]), key
    checkpoint_events = state.resource_state["resource_events"]
    continuous_events = continuous.resource_state["resource_events"]
    assert [(event["event_id"], event["kind"]) for event in checkpoint_events] == [
        (event["event_id"], event["kind"]) for event in continuous_events
    ]
    assert checkpoint_events[0]["time_s"] == pytest.approx(continuous_events[0]["time_s"])
    assert checkpoint_events[0]["detail_json"]["threshold_time_s"] == pytest.approx(
        continuous_events[0]["detail_json"]["threshold_time_s"]
    )
