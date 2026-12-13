"""Continuous resource-owner state handoff and split-run parity."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.core.models import StateTruth
from sim.execution.confidence_resource_state import (
    ResourceStateError,
    capture_resource_state,
    compare_resource_states,
    restore_resource_state,
    run_resource_owner_split,
    validate_resource_state_snapshot,
)
from sim.spacecraft_resources import SpacecraftResources

_SOURCE = Path(__file__).parents[2] / "examples" / "coupled_engineering" / "orbital_computing.yaml"
_BASE_SPECS = yaml.safe_load(_SOURCE.read_text(encoding="utf-8"))["objects"]["spacecraft"]["specs"]
_ENVIRONMENT = {
    "sun_pos_eci_km": [0.0, 0.0, 149597870.7],
    "srp_shadow_model": "conical",
    "srp": False,
}


def _specs():
    specs = deepcopy(_BASE_SPECS)
    # Make a declared operating-mode boundary fit the compact confidence
    # fixture.  The thermal network max step remains one second.
    specs["power"]["controlled_loads"][0]["load_schedule"] = [
        {"time_s": 0.0, "load_w": 250000.0},
        {"time_s": 2.0, "load_w": 175000.0},
    ]
    return specs


def _owner():
    return SpacecraftResources.from_specs(_specs())


def _truth(time_s: float = 0.0, *, resource_state=None) -> StateTruth:
    return StateTruth(
        position_eci_km=np.array([7000.0 + 0.2 * time_s, 0.0, 0.0]),
        velocity_eci_km_s=np.array([0.0, 7.5460532901, 0.0]),
        attitude_quat_bn=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_rate_body_rad_s=np.zeros(3),
        mass_kg=2500.0,
        t_s=float(time_s),
        resource_state=resource_state,
    )


def _start() -> StateTruth:
    owner = _owner()
    state = _truth(resource_state=owner.initial_state())
    # SpacecraftResources preserves owner-specific fields.  This synthetic
    # storage counter verifies that a future storage owner is not dropped by
    # the generic handoff adapter.
    state.resource_state["onboard_data_bytes"] = 1234.0
    return state


def _state_at(time_s: float) -> StateTruth:
    return _truth(time_s)


def test_capture_and_restore_preserve_full_energy_thermal_and_storage_state():
    owner = _owner()
    source = _start()
    snapshot = capture_resource_state(
        owner,
        source,
        object_id="spacecraft",
        event_id="commissioning",
        sample_index=3,
    )

    assert snapshot["schema"] == "oel.confidence.resource_state.v1"
    assert snapshot["object_id"] == "spacecraft"
    assert "battery_energy_wh" in snapshot["families"]["energy"]
    assert "thermal_node.payload.temperature_k" in snapshot["families"]["thermal_nodes"]
    assert snapshot["families"]["storage"] == ["onboard_data_bytes"]

    target = _truth()
    restore_resource_state(snapshot, target, owner=_owner(), object_id="spacecraft")
    assert target.resource_state == source.resource_state

    # The boundary record is detached from live truth in both directions.
    source.resource_state["battery_energy_wh"] = 1.0
    target.resource_state["thermal_node.payload.temperature_k"] += 1.0
    assert snapshot["state"]["battery_energy_wh"] != 1.0
    assert (
        snapshot["state"]["thermal_node.payload.temperature_k"]
        != target.resource_state["thermal_node.payload.temperature_k"]
    )


def test_restore_rejects_digest_identity_and_owner_changes():
    source = _start()
    snapshot = capture_resource_state(_owner(), source, object_id="spacecraft")

    edited = deepcopy(snapshot)
    edited["state"]["battery_energy_wh"] -= 1.0
    with pytest.raises(ResourceStateError, match="digest"):
        validate_resource_state_snapshot(edited)

    wrong_object = _truth()
    with pytest.raises(ResourceStateError, match="object identity"):
        restore_resource_state(snapshot, wrong_object, owner=_owner(), object_id="payload")

    changed_specs = _specs()
    changed_specs["power"]["battery_capacity_wh"] = 1200.0
    changed_owner = SpacecraftResources.from_specs(changed_specs)
    with pytest.raises(ResourceStateError, match="capacity"):
        restore_resource_state(snapshot, _truth(), owner=changed_owner, object_id="spacecraft")


def test_compare_resource_states_covers_nested_thermal_and_storage_fields():
    source = _start()
    actual = source.copy()
    actual.resource_state["thermal_node.payload.temperature_k"] += 1.0e-7
    actual.resource_state["onboard_data_bytes"] += 2.0
    result = compare_resource_states(
        source,
        actual,
        tolerances={"thermal_node.payload.temperature_k": 1.0e-6, "onboard_data_bytes": 0.5},
    )
    assert result["status"] == "failed"
    assert result["fields"]["thermal_node.payload.temperature_k"]["status"] == "passed"
    assert result["fields"]["onboard_data_bytes"]["status"] == "failed"


def test_actual_resource_owner_split_run_restores_at_mode_and_regular_boundaries():
    result = run_resource_owner_split(
        _owner,
        _start(),
        _state_at(4.0),
        _ENVIRONMENT,
        split_times=(1.0, 2.0, 3.0),
        state_at=_state_at,
        object_id="spacecraft",
    )

    assert result["status"] == "passed"
    assert result["parity"]["status"] == "passed"
    assert result["energy_continuity"]["status"] == "passed"
    assert [row["restore_parity"]["status"] for row in result["boundaries"]] == ["passed", "passed", "passed"]
    final = result["split"]["state"]
    assert final["onboard_data_bytes"] == pytest.approx(1234.0)
    assert final["battery_energy_wh"] == pytest.approx(result["continuous"]["state"]["battery_energy_wh"])
    assert final["thermal_node.payload.temperature_k"] == pytest.approx(
        result["continuous"]["state"]["thermal_node.payload.temperature_k"]
    )
    assert result["energy_continuity"]["fields"]["battery_energy_wh"]["closure_error"] == pytest.approx(0.0)


def test_split_run_rejects_missing_initial_resource_state_and_bad_split():
    with pytest.raises(ResourceStateError, match="unavailable"):
        run_resource_owner_split(_owner, _truth(), _state_at(4.0), _ENVIRONMENT, split_times=(1.0,))
    with pytest.raises(ResourceStateError, match="strictly increasing"):
        run_resource_owner_split(_owner, _start(), _state_at(4.0), _ENVIRONMENT, split_times=(2.0, 1.0))
