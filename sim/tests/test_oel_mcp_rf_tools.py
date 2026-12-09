from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from integrations.oel_mcp.policy import MCPPathPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from integrations.oel_mcp.rf_tools import (
    RF_TOOL_CONTRACTS,
    RF_TOOL_IDS,
    RfMCPHandlers,
    dispatch,
)


class _RfHarness(RfMCPHandlers):
    def __init__(self, root: Path) -> None:
        self.path_policy = MCPPathPolicy.configured(read_roots=(root,), write_roots=(root,))

    def _envelope(self, *, contract, arguments, operation, **_kwargs):
        return operation()


def _profile_document() -> dict[str, object]:
    provenance = {
        "source_id": "mcp-rf-test",
        "source_version": "1",
        "reference": "sim/tests/test_oel_mcp_rf_tools.py",
        "applicability": "Synthetic unit-test profile only.",
    }
    antenna = {
        "pattern_id": "constant-test-antenna",
        "kind": "constant",
        "peak_gain_dbi": 6.0,
    }
    return {
        "schema_version": "oel.pro-communications-profile-file.v0.1",
        "profiles": {
            "mcp-test-link": {
                "profile_id": "mcp-test-link",
                "carrier_frequency_hz": 2.2e9,
                "transmitter": {
                    "transmitter_id": "test-tx",
                    "power_w": 10.0,
                    "line_loss_db": 1.0,
                    "antenna": antenna,
                },
                "receiver": {
                    "receiver_id": "test-rx",
                    "line_loss_db": 2.0,
                    "antenna": antenna,
                    "system_noise_temperature_k": 290.0,
                },
                "waveform": {
                    "waveform_id": "test-waveform",
                    "data_rate_bps": 1.0e6,
                    "required_eb_n0_db": 4.0,
                    "required_eb_n0_provenance": provenance,
                },
                "atmosphere": {"profile_id": "vacuum"},
            }
        },
    }


def _write_profile(tmp_path: Path) -> Path:
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(_profile_document()), encoding="utf-8")
    return path


def _arguments(profile_path: Path) -> dict[str, object]:
    return {
        "profile_path": str(profile_path),
        "profile_id": "mcp-test-link",
        "times_s": [0.0, 10.0, 20.0],
        "range_km": [500.0, 750.0, 1000.0],
        "elevation_deg": [30.0, 45.0, 60.0],
        "range_rate_km_s": [1.0, -2.0, 0.0],
        "minimum_elevation_deg": 5.0,
        "maximum_range_km": 800.0,
        "numeric_backend": "python",
    }


def test_rf_contract_is_bounded_read_only_and_closed() -> None:
    contract = RF_TOOL_CONTRACTS[0]
    assert tuple(item.tool_id for item in RF_TOOL_CONTRACTS) == RF_TOOL_IDS
    assert contract.deployment_profiles == ("public_local",)
    assert not contract.writes and not contract.executes
    assert contract.input_schema["additionalProperties"] is False
    assert contract.input_schema["properties"]["elevation_deg"]["maxItems"] == 2_000
    assert contract.limits["interference_inputs"] is False


def test_rf_link_budget_delegates_units_and_availability(tmp_path: Path) -> None:
    profile_path = _write_profile(tmp_path)
    harness = _RfHarness(tmp_path)
    result = dispatch(harness, RF_TOOL_CONTRACTS[0], _arguments(profile_path))

    assert result["status"] == "completed"
    assert result["profile"]["profile_id"] == "mcp-test-link"
    assert result["source_profile_sha256"] == hashlib.sha256(profile_path.read_bytes()).hexdigest()
    assert result["units"] == {
        "time": "s",
        "range": "km",
        "range_rate": "km/s",
        "angles": "deg",
        "frequency": "Hz",
        "power": "dBW",
        "noise_density": "dBW/Hz",
        "data_rate": "bit/s",
        "eb_n0": "dB",
        "margin": "dB",
    }
    assert result["samples"]["time_s"] == [0.0, 10.0, 20.0]
    assert result["samples"]["range_km"] == [500.0, 750.0, 1000.0]
    assert result["samples"]["elevation_deg"] == pytest.approx([30.0, 45.0, 60.0])
    assert result["samples"]["available"] == [True, True, False]
    assert result["samples"]["primary_reason"][-1] == "beyond_max_range"
    assert result["summary"]["sample_count"] == 3
    assert result["summary"]["window_count"] == 1
    assert result["summary"]["available_duration_s"] == pytest.approx(20.0)
    assert result["intervals"][0]["duration_s"] == pytest.approx(20.0)
    # The owner computes Doppler from carrier frequency (Hz) and range rate (km/s).
    assert result["samples"]["doppler_shift_hz"][0] < 0.0
    assert result["hidden_truth_visible"] is False


def test_rf_link_budget_rejects_mismatched_geometry_and_unauthorized_profile(
    tmp_path: Path,
) -> None:
    profile_path = _write_profile(tmp_path)
    harness = _RfHarness(tmp_path)
    bad = _arguments(profile_path)
    bad["elevation_deg"] = [30.0, 45.0]
    with pytest.raises(ValueError, match="elevation_deg must contain 3 samples"):
        dispatch(harness, RF_TOOL_CONTRACTS[0], bad)

    outside = tmp_path.parent / "outside-rf-profile.json"
    outside.write_text(json.dumps(_profile_document()), encoding="utf-8")
    try:
        denied = _arguments(outside)
        with pytest.raises((PermissionError, ValueError)):
            dispatch(harness, RF_TOOL_CONTRACTS[0], denied)
    finally:
        outside.unlink()


def test_rf_link_budget_rejects_non_monotonic_time_and_non_boolean_clear(tmp_path: Path) -> None:
    profile_path = _write_profile(tmp_path)
    harness = _RfHarness(tmp_path)
    non_monotonic = _arguments(profile_path)
    non_monotonic["times_s"] = [0.0, 0.0, 20.0]
    with pytest.raises(ValueError, match="strictly increasing"):
        dispatch(harness, RF_TOOL_CONTRACTS[0], non_monotonic)

    bad_clear = _arguments(profile_path)
    bad_clear["earth_clear"] = [True, 1, False]
    with pytest.raises(ValueError, match="boolean"):
        dispatch(harness, RF_TOOL_CONTRACTS[0], bad_clear)


def test_public_handler_returns_enveloped_rf_result(tmp_path: Path) -> None:
    profile_path = _write_profile(tmp_path)
    handler = PublicOELMCPHandlers(
        profile="public_local",
        read_roots=(tmp_path,),
        write_roots=(tmp_path,),
    )
    arguments = _arguments(profile_path)
    arguments["handling"] = {"marking": "public", "release_scope": "public"}
    envelope = handler.call("oel.evaluate_rf_link_budget.v1", arguments)

    assert envelope["tool_id"] == "oel.evaluate_rf_link_budget.v1"
    assert envelope["status"] == "completed"
    assert envelope["error"] is None
    assert envelope["effects"] == {
        "reads": True,
        "writes": False,
        "executes": False,
        "external_communication": False,
    }
    assert envelope["result"]["summary"]["sample_count"] == 3
    assert envelope["result"]["samples"]["elevation_deg"] == pytest.approx([30.0, 45.0, 60.0])


def test_single_link_binds_the_supplied_gas_table(tmp_path, monkeypatch):
    profile = _profile_document()
    profile["profiles"]["mcp-test-link"]["atmosphere"] = {
        "profile_id": "gas", "gaseous_model": "itu-r-p.676-13-annex2-instantaneous",
        "total_pressure_hpa": 1013.25, "temperature_k": 288.15, "water_vapour_density_g_m3": 7.5,
    }
    source = tmp_path / "profile.json"
    source.write_text(json.dumps(profile))
    table = tmp_path / "synthetic-coefficients.txt"
    monkeypatch.setenv("OEL_P676_ANNEX2_PART1", str(tmp_path / "unused.txt"))
    args = {**_arguments(source), "p676_table_path": str(table),
            "handling": {"marking": "PUBLIC", "release_scope": "public"}}
    handler = PublicOELMCPHandlers(read_roots=(tmp_path,), write_roots=())
    losses = []
    for height in (4, 8):
        # Artificial coefficient rows test routing and table identity only.
        table.write_text("".join(f"{1 + i / 2} {height} 0 0 0\n" for i in range(700)))
        reply = handler.call("oel.evaluate_rf_link_budget.v1", args)
        assert reply["status"] == "completed", reply
        result = reply["result"]
        assert result["p676_table_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
        losses.append(result["samples"]["gaseous_loss_db"][0])
    assert losses[1] > losses[0] > 0
    table.write_text("1 2 3 4 5\n")
    assert handler.call("oel.evaluate_rf_link_budget.v1", args)["status"] == "failed"


def test_profile_catalog_validation_matches_the_native_loader(tmp_path: Path) -> None:
    from sim.pro_communications.profiles import load_link_profiles

    document = _profile_document()
    profile = document["profiles"]["mcp-test-link"]
    document["profiles"]["spare-downlink"] = {**profile, "profile_id": "spare-downlink"}
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(document))
    assert set(load_link_profiles(path)) == {"spare-downlink", "mcp-test-link"}
    handler = PublicOELMCPHandlers(read_roots=(tmp_path,), write_roots=())
    args = {**_arguments(path), "handling": {"marking": "PUBLIC", "release_scope": "public"}}
    assert handler.call("oel.evaluate_rf_link_budget.v1", args)["status"] == "completed"
    document["profiles"]["spare-downlink"]["profile_id"] = "different"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="mapping key"):
        load_link_profiles(path)
    result = handler.call("oel.evaluate_rf_link_budget.v1", args)
    assert result["status"] == "failed"
    assert "mapping key" in result["error"]["message"]

    # A repeated catalog key used to silently select the final declaration.
    raw = json.dumps(_profile_document()).replace('"profiles":', '"profiles": {}, "profiles":', 1)
    path.write_text(raw)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_link_profiles(path)
    result = handler.call("oel.evaluate_rf_link_budget.v1", args)
    assert result["status"] == "failed"
    assert "Duplicate JSON key" in result["error"]["message"]
