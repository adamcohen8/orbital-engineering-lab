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
    assert document["compatibility_floor"] == "0.18.10"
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
    assert item["minimum_version"] == "0.18.10"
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


def test_attitude_surface_requires_the_exact_constraint_derivative() -> None:
    symbols = native_surface_inventory()["surfaces"]["attitude_and_control"]["symbols"]
    module = SimpleNamespace(__version__="0.18.10", **{name: object for name in symbols if "." not in name})
    surface = discover_native_surfaces(module=module)["surfaces"]["attitude_and_control"]
    assert surface["status"] == "unavailable"
    assert surface["missing_symbols"] == ["AttitudeEKFContext.constraint_transition"]
    module.AttitudeEKFContext = SimpleNamespace(constraint_transition=object)
    assert discover_native_surfaces(module=module)["surfaces"]["attitude_and_control"]["status"] == "ready"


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

    fake = SimpleNamespace(__version__="0.18.10")
    monkeypatch.setattr(capabilities.importlib, "import_module", lambda _name: fake)
    with pytest.raises(NumericCapabilityError, match="mission_scheduling.exact_search"):
        preflight_numeric_backend("rust", capability="mission_scheduling.exact_search")
    fallback = preflight_numeric_backend(
        "rust", capability="mission_scheduling.exact_search", fallback="python"
    )
    assert fallback["status"] == "fallback"
    assert fallback["selected_backend"] == "python"


def test_previous_release_orbit_wheel_is_rejected_even_with_a_shared_symbol() -> None:
    previous = SimpleNamespace(__version__="0.18.9", optical_pointing=lambda: None)
    report = discover_native_symbols(("optical_pointing",), module=previous)
    assert report["missing_symbols"] == []
    assert report["version_compatible"] is False
    assert report["status"] == "unavailable"


def test_symbol_preflight_cannot_lower_the_release_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    import sim.numeric_capabilities as capabilities

    previous = SimpleNamespace(__version__="0.18.9", optical_pointing=lambda: None)
    monkeypatch.setattr(capabilities.importlib, "import_module", lambda _name: previous)
    with pytest.raises(NumericCapabilityError, match="older than 0.18.10"):
        preflight_native_symbols(("optical_pointing",), minimum_version="0.18.8")
    fallback = preflight_native_symbols(("optical_pointing",), minimum_version="0.18.8", fallback="python")
    assert fallback["minimum_version"] == fallback["compatibility_floor"]
    assert fallback["selected_backend"] == "python"
    assert fallback["fallback"] is True

    previous.__version__ = "0.18.10"
    with pytest.raises(NumericCapabilityError, match="older than 0.18.11"):
        preflight_native_symbols(("optical_pointing",), minimum_version="0.18.11")


def test_unregistered_native_symbol_preflight_is_compatibility_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import sim.numeric_capabilities as capabilities

    fake = SimpleNamespace(__version__="0.18.10", optical_pointing=lambda: None)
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


def test_stage_contracts_keep_distributions_and_runtime_evidence_distinct():
    from sim.numeric_backend import stage_receipt
    stages = capability_manifest()["numerical_stages"]
    assert {s["distribution"] for s in stages.values()} == {
        "oel-rust-orbit", "oel-rust-game", "oel-rust-ogp", "oel-precision-forces",
    }
    assert stages["ogp.standalone"]["rust_source"] == stages["ogp.batch"]["rust_source"]
    assert stages["precision.library"]["binding"] is None
    assert stage_receipt("orbit.step", None, "rust", [])["kind"] == "unknown"
    assert stage_receipt("orbit.callback", "rust", "rust", ["rust_python_force_callback"])["kind"] == "mixed"
    assert stage_receipt("fsw", "python", "template", ["python"])["kind"] == "template"
    with pytest.raises(ValueError, match="contradicts"):
        stage_receipt("ogp.fit", None, "rust", ["ogp_scalar_reference"])


@pytest.mark.parametrize(("backend", "paths"), [
    ("python", ["python", "rust_native_zonal"]),
    ("scalar_reference", ["ogp_scalar_reference", "ogp_rust"]),
    ("python", ["python", "rust_python_force_callback"]),
])
def test_reference_receipt_rejects_native_calls_even_among_reference_calls(backend, paths):
    from sim.numeric_backend import stage_receipt

    with pytest.raises(ValueError, match="reference selection contradicts"):
        stage_receipt("orbit.step", backend, backend, paths)


def test_review_fit_cli_explains_default_and_oracle(capsys):
    from sim.data_io.cli import build_parser

    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["fit-review", "--help"])
    assert exit_info.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Rust by default" in help_text
    assert "Encoded checks remain independent" in help_text
