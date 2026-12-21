from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from sim.analysis.mission_scheduling import solve_mission_schedule
from sim.numeric_capabilities import (
    CAPABILITIES,
    NumericCapabilityError,
    capability_manifest,
    capability_manifest_json,
    discover_native_capabilities,
    discover_native_surfaces,
    discover_native_symbols,
    native_surface_inventory,
    preflight_native_symbols,
    preflight_numeric_backend,
)


def test_capability_manifest_is_versioned_and_machine_readable() -> None:
    document = capability_manifest()
    assert document["schema_version"] == "oel.native_capability_manifest.v1"
    assert document["distribution"] == "oel-rust-orbit"
    assert document["compatibility_floor"] == "0.18.7"
    assert set(document["capabilities"]) == set(CAPABILITIES)
    assert json.loads(capability_manifest_json()) == document
    for capability in document["capabilities"].values():
        assert capability["contract_version"].startswith("oel.numeric.")
        assert capability["symbols"]
        assert capability["model"] and capability["reference"]
        assert capability["tolerance"]
        assert capability["owner"] and capability["tests"]
        assert capability["qualification"] in {"parity_tested", "symbol_presence_only"}


def test_discovery_reports_symbols_and_version_without_scientific_imports() -> None:
    report = discover_native_capabilities()
    assert report["schema_version"] == "oel.native_capability_manifest.v1"
    assert "mission_scheduling.exact_search" in report["capabilities"]
    item = report["capabilities"]["mission_scheduling.exact_search"]
    assert item["minimum_version"] == "0.18.7"
    assert isinstance(item["missing_symbols"], list)


def test_inventory_keeps_unqualified_surfaces_explicit() -> None:
    inventory = native_surface_inventory()
    assert inventory["schema_version"] == "oel.native_surface_inventory.v1"
    assert inventory["surfaces"]
    for surface in inventory["surfaces"].values():
        assert surface["symbols"]
        assert surface["qualification"] == "symbol_presence_only"
        assert surface["limit"]
    discovered = discover_native_surfaces()
    assert set(discovered["surfaces"]) == set(inventory["surfaces"])


def test_python_preflight_does_not_require_native_module() -> None:
    result = preflight_numeric_backend("python", capability="mission_scheduling.exact_search")
    assert result == {
        "requested_backend": "python",
        "selected_backend": "python",
        "status": "ready",
        "fallback": False,
    }


def test_native_preflight_reports_missing_symbol_and_explicit_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import sim.numeric_capabilities as capabilities

    fake = SimpleNamespace(__version__="0.18.7")
    monkeypatch.setattr(capabilities.importlib, "import_module", lambda _name: fake)
    with pytest.raises(NumericCapabilityError, match="mission_scheduling.exact_search"):
        preflight_numeric_backend("rust", capability="mission_scheduling.exact_search")
    fallback = preflight_numeric_backend(
        "rust", capability="mission_scheduling.exact_search", fallback="python"
    )
    assert fallback["status"] == "fallback"
    assert fallback["selected_backend"] == "python"


def test_previous_release_orbit_wheel_is_rejected_even_with_a_shared_symbol() -> None:
    previous = SimpleNamespace(__version__="0.18.6", optical_pointing=lambda: None)
    report = discover_native_symbols(("optical_pointing",), module=previous)
    assert report["missing_symbols"] == []
    assert report["version_compatible"] is False
    assert report["status"] == "unavailable"


def test_unregistered_native_symbol_preflight_is_compatibility_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import sim.numeric_capabilities as capabilities

    fake = SimpleNamespace(__version__="0.18.7", optical_pointing=lambda: None)
    monkeypatch.setattr(capabilities.importlib, "import_module", lambda _name: fake)
    report = discover_native_symbols(("optical_pointing",))
    assert report["status"] == "ready"
    assert report["contract_version"] == "oel.numeric.symbol_presence.v1"
    assert report["qualification"] == "symbol_and_version_presence_only"
    assert preflight_native_symbols(("optical_pointing",))["selected_backend"] == "rust"
    with pytest.raises(NumericCapabilityError, match="native symbol"):
        preflight_native_symbols(("missing_kernel",))


def test_mission_scheduler_fallback_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    import sim.analysis.mission_scheduling as scheduling

    payload = {
        "analysis_id": "fallback-test",
        "horizon_start_s": 0.0,
        "horizon_end_s": 10.0,
        "assets": [{"asset_id": "SAT", "storage_capacity_bytes": 10.0, "initial_storage_bytes": 0.0,
                    "energy_budget_wh": 10.0, "maximum_payload_duty_cycle": 1.0,
                    "maximum_slew_rate_rad_s": None, "settling_time_s": 0.0}],
        "opportunities": [{"opportunity_id": "OTHER", "asset_id": "SAT", "kind": "other",
                            "start_s": 0.0, "end_s": 1.0, "objective_value": 0.0,
                            "energy_cost_wh": 0.0, "data_volume_bytes": 0.0,
                            "downlink_capacity_bytes": 0.0,
                            "source_product_sha256": "0" * 64}],
        "minimum_selected_observations": 0,
        "require_observation_delivery_by_horizon": False,
    }

    def unavailable(*_args, **kwargs):
        if kwargs.get("fallback") == "python":
            return {"selected_backend": "python", "status": "fallback"}
        raise NumericCapabilityError("mission_scheduling.exact_search unavailable")

    monkeypatch.setattr(scheduling, "preflight_numeric_backend", unavailable)
    with pytest.raises(scheduling.MissionSchedulingError, match="unavailable"):
        solve_mission_schedule(payload, numeric_backend="rust")
    result = solve_mission_schedule(payload, numeric_backend="rust", native_fallback="python")
    assert result.status == "complete"



def test_native_epoch_guard_uses_only_active_frame_and_ephemeris_resources():
    from sim.dynamics.orbit.epoch import active_epoch_eop_paths

    env = {"spherical_harmonics_frame_model": "simple", "spherical_harmonics_eop_path": "inactive.txt",
           "drag_frame_model": "simple", "ephemeris_mode": "analytic_enhanced"}
    assert active_epoch_eop_paths(env) == ()
    env.update(drag_frame_model="iau76_80_eop", drag_eop_path="drag.txt")
    assert active_epoch_eop_paths(env) == ("drag.txt",)
    env.update(ephemeris_mode="de440", de440_eop_path="body.txt")
    assert active_epoch_eop_paths(env) == ("drag.txt", "body.txt")
