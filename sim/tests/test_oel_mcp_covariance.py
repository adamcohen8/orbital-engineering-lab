"""MCP contract tests for the inline OD covariance diagnostic."""

from __future__ import annotations

from copy import deepcopy

import pytest

from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from integrations.oel_mcp.public_registry import public_contract_map
from sim.estimation.covariance_diagnostics import diagnose

HANDLING = {"marking": "PUBLIC", "release_scope": "public"}


def _reference_contract() -> dict:
    return {
        "schema_version": 1,
        "frame": "EME2000",
        "origin": "NAIF:399",
        "epoch_scale": "UTC JD anchor + scenario seconds",
        "state_labels": ["x", "y", "z", "vx", "vy", "vz"],
        "state_units": ["km", "km", "km", "km/s", "km/s", "km/s"],
        "covariance_units": "native_state_squared",
        "reference_source": "independent-provider",
        "reference_digest": "a" * 64,
        "epoch_anchor": "2451545.0",
        "independence_basis": "separate reference solution",
        "independence": "independent",
        "cross_covariance": "zero_justified",
    }


def _reference_record(index: int = 0) -> dict:
    state = [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]
    covariance = [[1.0e-6 if row == column else 0.0 for column in range(6)] for row in range(6)]
    identifier = f"arc-{index}"
    return {
        "member_id": identifier,
        "independent_unit_id": identifier,
        "arc_id": identifier,
        "epoch_s": 60.0 + index * 60.0,
        "horizon_s": 60.0,
        "frame": "EME2000",
        "origin": "NAIF:399",
        "epoch_scale": "UTC JD anchor + scenario seconds",
        "state_labels": ["x", "y", "z", "vx", "vy", "vz"],
        "state_units": ["km", "km", "km", "km/s", "km/s", "km/s"],
        "covariance_units": "native_state_squared",
        "reference_source": "independent-provider",
        "reference_digest": "a" * 64,
        "epoch_anchor": "2451545.0",
        "independence_basis": "separate reference solution",
        "independence": "independent",
        "estimate": state,
        "reference": [6999.999, 0.0, 0.0, 0.0, 7.5, 0.0],
        "estimate_covariance": covariance,
        "reference_covariance": covariance,
    }


def _forecast_sample(elapsed_s: float) -> dict:
    state = [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]
    covariance = [[1.0e-6 if row == column else 0.0 for column in range(6)] for row in range(6)]
    return {
        "schema": "oel.cartesian_estimate.v1",
        "frame": {
            "origin": "NAIF:399",
            "axes": "EME2000",
            "epoch": "2451545.0",
            "elapsed_s": elapsed_s,
            "time_scale": "UTC JD anchor + scenario seconds",
            "provenance": "mcp-test",
        },
        "state": state,
        "covariance": covariance,
        "components": ["x", "y", "z", "vx", "vy", "vz"],
        "units": ["km", "km", "km", "km/s", "km/s", "km/s"],
        "conditioning": "fixed frame, clock, ephemeris and dynamics inputs",
        "normalization": "dimensional",
    }


def _paired_reference_packet() -> dict:
    return {
        "schema": "oel.od_covariance.v1",
        "object_id": "paired-reference",
        "forecast_origin_s": 0.0,
        "forecast": [_forecast_sample(60.0)],
        "reference": {"contract": _reference_contract(), "record": _reference_record()},
    }


def _population_reference_packet() -> dict:
    return {
        "schema": "oel.od_covariance.v1",
        "object_id": "population-reference",
        "reference": {
            "contract": _reference_contract(),
            "records": [_reference_record(0), _reference_record(1)],
            "minimum_independent_members": 2,
            "alpha": 0.01,
            "family_test_count": 1,
        },
    }


def _arguments() -> dict:
    return {
        "handling": HANDLING,
        "packet": {
            "schema": "oel.od_covariance.v1",
            "object_id": "demo",
            "innovations": [
                {
                    "arc_id": "arc-1",
                    "sample_ids": ["measurement-1"],
                    "innovations": [1.0],
                    "joint_covariance": [[4.0]],
                }
            ],
        },
    }


def test_covariance_tool_is_public_local_read_only() -> None:
    contracts = public_contract_map("public_local")
    contract = contracts["oel.diagnose_od_covariance.v1"]
    assert contract.risk_class == "R0_read"
    assert contract.writes is False
    assert contract.executes is False
    assert contract.deployment_profiles == ("public_local",)
    assert contract.limits["inline_packet_only"] is True


def test_covariance_tool_runs_without_authorized_paths() -> None:
    handlers = PublicOELMCPHandlers(profile="public_local")
    envelope = handlers.call("oel.diagnose_od_covariance.v1", _arguments())
    assert envelope["status"] == "completed"
    assert envelope["effects"] == {
        "reads": True,
        "writes": False,
        "executes": False,
        "external_communication": False,
    }
    result = envelope["result"]
    assert result["schema"] == "oel.od_covariance_report.v1"
    assert result["summary"]["nis_per_dof"] == 0.25
    assert result["object_id"] == "demo"


def test_covariance_tool_rejects_path_shaped_input() -> None:
    handlers = PublicOELMCPHandlers(profile="public_local")
    arguments = {"handling": HANDLING, "packet_path": "/tmp/packet.json"}
    try:
        handlers.call("oel.diagnose_od_covariance.v1", arguments)
    except ValueError as exc:
        assert "Missing required" in str(exc)
    else:
        raise AssertionError("path input unexpectedly accepted")


@pytest.mark.parametrize("field", ["issue_time_s", "units"])
def test_covariance_tool_rejects_legacy_or_path_free_innovation_fields(field: str) -> None:
    handlers = PublicOELMCPHandlers(profile="public_local")
    arguments = _arguments()
    arguments["packet"]["innovations"][0][field] = 0.0
    with pytest.raises(ValueError, match="Unexpected"):
        handlers.call("oel.diagnose_od_covariance.v1", arguments)


def test_covariance_tool_accepts_forecast_without_innovations() -> None:
    handlers = PublicOELMCPHandlers(profile="public_local")

    def sample(elapsed_s: float, scale: float) -> dict:
        return {
            "schema": "oel.cartesian_estimate.v1",
            "frame": {
                "origin": "NAIF:399",
                "axes": "EME2000",
                "epoch": "2451545.0",
                "elapsed_s": elapsed_s,
                "time_scale": "UTC JD anchor + scenario seconds",
                "provenance": "mcp-test",
            },
            "state": [7000.0, 0.0, 0.0, 0.0, 7.0, 0.0],
            "covariance": [
                [scale, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, scale, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, scale, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, scale, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, scale, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, scale],
            ],
            "components": ["x", "y", "z", "vx", "vy", "vz"],
            "units": ["km", "km", "km", "km/s", "km/s", "km/s"],
            "conditioning": "fixed frame, clock, ephemeris and dynamics inputs",
            "normalization": "dimensional",
        }

    arguments = {
        "handling": HANDLING,
        "packet": {
            "schema": "oel.od_covariance.v1",
            "object_id": "forecast-only",
            "forecast_origin_s": 0.0,
            "forecast": [sample(60.0, 1.0e-6), sample(120.0, 4.0e-6)],
        },
    }
    envelope = handlers.call("oel.diagnose_od_covariance.v1", arguments)
    assert envelope["status"] == "completed"
    assert envelope["result"]["summary"] is None
    assert len(envelope["result"]["growth"]) == 2


def test_covariance_tool_matches_python_for_paired_reference() -> None:
    handlers = PublicOELMCPHandlers(profile="public_local")
    packet = _paired_reference_packet()
    direct = diagnose(packet)
    envelope = handlers.call("oel.diagnose_od_covariance.v1", {"handling": HANDLING, "packet": packet})
    assert envelope["status"] == "completed"
    assert envelope["result"] == direct
    assert envelope["result"]["reference"]["tie_in"]["status"] == "matched"


def test_covariance_tool_matches_python_for_population_reference() -> None:
    handlers = PublicOELMCPHandlers(profile="public_local")
    packet = _population_reference_packet()
    direct = diagnose(packet)
    envelope = handlers.call("oel.diagnose_od_covariance.v1", {"handling": HANDLING, "packet": packet})
    assert envelope["status"] == "completed"
    assert envelope["result"] == direct
    assert envelope["result"]["reference"]["member_count"] == 2


def test_receiver_parameters_match_supported_core_fields_and_reject_unknowns() -> None:
    handlers = PublicOELMCPHandlers(profile="public_local")
    packet = deepcopy(_arguments()["packet"])
    packet["innovations"][0].update(
        day="2016-04-01",
        s2w_dbhz={"measurement-1": 30.0},
    )
    packet["receiver"] = {
        "parameters": {
            "baseline_multiplier": 1.1,
            "shared_variance_m2": 0.1,
            "band_variances_m2": [0.2],
            "bin_edges_dbhz": [],
            "minimum_quality_dbhz": None,
            "quality_field": "S2W",
            "version": "oel.gnss.signal_quality.v1",
        },
        "training_end": "2016-03-31",
    }
    envelope = handlers.call("oel.diagnose_od_covariance.v1", {"handling": HANDLING, "packet": packet})
    assert envelope["status"] == "completed"
    bad = deepcopy(packet)
    bad["receiver"]["parameters"]["unexpected"] = 1.0
    with pytest.raises(ValueError, match="Unexpected"):
        handlers.call("oel.diagnose_od_covariance.v1", {"handling": HANDLING, "packet": bad})
