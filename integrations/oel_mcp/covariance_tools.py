"""Read-only MCP binding for OD covariance diagnostics.

The numerical owner is ``sim.estimation.covariance_diagnostics``.  This
adapter accepts an inline JSON-compatible packet, so the MCP path policy does
not need to authorize a file and the operation cannot execute a scenario or
write an artifact.
"""

from __future__ import annotations

from typing import Any

from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import cancellation_callback

COVARIANCE_TOOL_IDS = ("oel.diagnose_od_covariance.v1",)

_NUMBER = {"type": "number"}
_MATRIX = {
    "type": "array",
    "items": {"type": "array", "items": _NUMBER, "minItems": 1, "maxItems": 100},
    "minItems": 1,
    "maxItems": 100,
}
_FRAME = {
    "type": "object",
    "properties": {
        "origin": {"type": "string", "minLength": 1, "maxLength": 160},
        "axes": {"type": "string", "minLength": 1, "maxLength": 160},
        "epoch": {"type": "string", "minLength": 1, "maxLength": 160},
        "elapsed_s": _NUMBER,
        "time_scale": {"type": "string", "minLength": 1, "maxLength": 160},
        "provenance": {"type": "string", "minLength": 1, "maxLength": 4096},
    },
    "required": ["origin", "axes", "epoch", "elapsed_s", "time_scale", "provenance"],
    "additionalProperties": False,
}
_VECTOR6 = {"type": "array", "items": _NUMBER, "minItems": 6, "maxItems": 6}
_COVARIANCE6 = {
    "type": "array",
    "items": {"type": "array", "items": _NUMBER, "minItems": 6, "maxItems": 6},
    "minItems": 6,
    "maxItems": 6,
}
_INNOVATION = {
    "type": "object",
    "properties": {
        "arc_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "sample_ids": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 160},
            "minItems": 1,
            "maxItems": 100,
        },
        "innovations": {"type": "array", "items": _NUMBER, "minItems": 1, "maxItems": 100},
        "joint_covariance": _MATRIX,
        "day": {"type": "string", "minLength": 10, "maxLength": 10},
        "horizon_s": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 31_536_000.0},
        "s2w_dbhz": {"type": "object", "additionalProperties": {"type": "number"}},
    },
    "required": ["arc_id", "sample_ids", "innovations", "joint_covariance"],
    "additionalProperties": False,
}
_FORECAST = {
    "type": "object",
    "properties": {
        "schema": {"const": "oel.cartesian_estimate.v1"},
        "frame": _FRAME,
        "state": _VECTOR6,
        "covariance": _COVARIANCE6,
        "components": {"const": ["x", "y", "z", "vx", "vy", "vz"]},
        "units": {"const": ["km", "km", "km", "km/s", "km/s", "km/s"]},
        "conditioning": {"type": "string", "minLength": 1, "maxLength": 4096},
        "normalization": {"const": "dimensional"},
    },
    "required": [
        "schema", "frame", "state", "covariance", "components", "units", "conditioning", "normalization",
    ],
    "additionalProperties": False,
}
_REFERENCE_CONTRACT = {
    "type": "object",
    "properties": {
        "schema_version": {"const": 1},
        "frame": {"type": "string", "minLength": 1, "maxLength": 160},
        "origin": {"type": "string", "minLength": 1, "maxLength": 160},
        "epoch_scale": {"type": "string", "minLength": 1, "maxLength": 80},
        "state_labels": {"const": ["x", "y", "z", "vx", "vy", "vz"]},
        "state_units": {"const": ["km", "km", "km", "km/s", "km/s", "km/s"]},
        "covariance_units": {"type": "string", "minLength": 1, "maxLength": 160},
        "reference_source": {"type": "string", "maxLength": 4096},
        "reference_digest": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
        "epoch_anchor": {"type": "string", "maxLength": 4096},
        "independence_basis": {"type": "string", "maxLength": 4096},
        "independence": {"type": "string", "enum": ["independent", "conditional", "unknown"]},
        "cross_covariance": {"type": "string", "enum": ["supplied", "zero_justified", "unknown"]},
    },
    "additionalProperties": False,
}
_REFERENCE_RECORD = {
    "type": "object",
    "properties": {
        "member_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "independent_unit_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "arc_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "frame": {"type": "string", "minLength": 1, "maxLength": 160},
        "origin": {"type": "string", "minLength": 1, "maxLength": 160},
        "epoch_scale": {"type": "string", "minLength": 1, "maxLength": 80},
        "covariance_units": {"type": "string", "minLength": 1, "maxLength": 160},
        "epoch_anchor": {"type": "string", "maxLength": 4096},
        "state_labels": {"const": ["x", "y", "z", "vx", "vy", "vz"]},
        "state_units": {"const": ["km", "km", "km", "km/s", "km/s", "km/s"]},
        "reference_source": {"type": "string", "maxLength": 4096},
        "reference_digest": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
        "independence_basis": {"type": "string", "maxLength": 4096},
        "independence": {"type": "string", "enum": ["independent", "conditional", "unknown"]},
        "epoch_s": _NUMBER,
        "horizon_s": {"type": "number", "exclusiveMinimum": 0.0},
        "estimate": _VECTOR6,
        "reference": _VECTOR6,
        "estimate_covariance": _COVARIANCE6,
        "reference_covariance": _COVARIANCE6,
        "estimate_reference_cross_covariance": _COVARIANCE6,
    },
    "required": [
        "member_id", "independent_unit_id", "frame", "origin", "epoch_scale", "covariance_units",
        "epoch_anchor", "state_labels", "state_units", "epoch_s", "horizon_s", "estimate", "reference",
        "estimate_covariance", "reference_covariance",
    ],
    "additionalProperties": False,
}
_REFERENCE_PACKET = {
    "type": "object",
    "properties": {
        "contract": _REFERENCE_CONTRACT,
        "contract_sha256": {"type": "string", "pattern": "^[a-fA-F0-9]{64}$"},
        "records": {"type": "array", "items": _REFERENCE_RECORD, "minItems": 1, "maxItems": 1000},
        "minimum_independent_members": {"type": "integer", "minimum": 2, "maximum": 1000},
        "alpha": {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0},
        "family_test_count": {"type": "integer", "minimum": 1, "maximum": 100},
    },
    "required": ["records"],
    "additionalProperties": False,
}
_PAIRED_REFERENCE_PACKET = {
    "type": "object",
    "properties": {
        "contract": _REFERENCE_CONTRACT,
        "record": _REFERENCE_RECORD,
    },
    "required": ["contract", "record"],
    "additionalProperties": False,
}
_REFERENCE = {
    "oneOf": [_REFERENCE_PACKET, _PAIRED_REFERENCE_PACKET],
}
_RECEIVER_PARAMETERS = {
    "type": "object",
    "properties": {
        "baseline_multiplier": {"type": "number", "exclusiveMinimum": 0.0},
        "shared_variance_m2": {"type": "number", "minimum": 0.0},
        "band_variances_m2": {"type": "array", "items": _NUMBER, "minItems": 1, "maxItems": 64},
        "signal_variances_m2": {"type": "array", "items": _NUMBER, "minItems": 1, "maxItems": 64},
        "bin_edges_dbhz": {"type": "array", "items": _NUMBER, "maxItems": 63},
        "minimum_quality_dbhz": {"type": ["number", "null"], "minimum": 0.0},
        "quality_field": {"type": "string", "minLength": 1, "maxLength": 80},
        "version": {"const": "oel.gnss.signal_quality.v1"},
    },
    "additionalProperties": False,
}
_PACKET = {
    "type": "object",
    "properties": {
        "schema": {"const": "oel.od_covariance.v1"},
        "object_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "innovations": {"type": "array", "items": _INNOVATION, "minItems": 1, "maxItems": 1000},
        "forecast": {"type": "array", "items": _FORECAST, "maxItems": 1000},
        "forecast_origin_s": {"type": "number"},
        "whitened_design": _MATRIX,
        "model": {
            "type": "object",
            "properties": {
                "nu": {"type": "number", "exclusiveMinimum": 2.0},
                "shape_multiplier": {"type": "number", "exclusiveMinimum": 0.0},
                "training_end": {"type": "string", "minLength": 10, "maxLength": 10},
            },
            "required": ["nu", "shape_multiplier", "training_end"],
            "additionalProperties": False,
        },
        "receiver": {
            "type": "object",
            "properties": {
                "parameters": _RECEIVER_PARAMETERS,
                "training_end": {"type": "string", "minLength": 10, "maxLength": 10},
            },
            "required": ["parameters", "training_end"],
            "additionalProperties": False,
        },
        "reference": _REFERENCE,
    },
    "required": ["schema", "object_id"],
    "additionalProperties": False,
}

COVARIANCE_RESULT_SCHEMA = object_schema(
    {
        "schema": {"const": "oel.od_covariance_report.v1"},
        "object_id": {"type": "string"},
        "packet_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "innovations": {"type": "array", "items": {"type": "object"}},
        "growth": {"type": "array", "items": {"type": "object"}},
        "observability": {"type": ["object", "null"]},
        "summary": {"type": ["object", "null"]},
        "model": {"type": ["object", "null"]},
        "receiver": {"type": ["object", "null"]},
        "reference": {"type": ["object", "null"]},
        "state_qualified": {"const": False},
    },
    required=(
        "schema", "object_id", "packet_sha256", "warnings", "innovations", "growth",
        "observability", "summary", "reference", "model", "receiver", "state_qualified",
    ),
)

_PACKET_INPUT = object_schema(
    handling_properties({"packet": _PACKET}),
    required=("packet", "handling"),
)

COVARIANCE_TOOL_CONTRACTS = (
    ToolContract(
        tool_id=COVARIANCE_TOOL_IDS[0],
        title="Diagnose an OD covariance packet",
        description=(
            "Score an inline orbit-determination packet and, when supplied, summarize Cartesian covariance growth, "
            "observability, and paired or population state-reference checks without executing an estimator or "
            "writing an artifact."
        ),
        risk_class="R0_read",
        oel_api="sim.estimation.covariance_diagnostics.diagnose",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("orbit_determination", "covariance_diagnostic"),
        writes=False,
        input_schema=_PACKET_INPUT,
        result_schema=COVARIANCE_RESULT_SCHEMA,
        limits={
            "read_only": True,
            "inline_packet_only": True,
            "max_arcs": 1000,
            "max_components": 100000,
            "hidden_truth_access": False,
            "external_communication": False,
        },
    ),
)

CONTRACTS = COVARIANCE_TOOL_CONTRACTS


def _call_covariance_tool(self: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event=None, progress=None):
    if contract.tool_id not in COVARIANCE_TOOL_IDS:
        return None
    cancellation_callback(cancel_event)()
    from sim.estimation.covariance_diagnostics import diagnose

    def operation() -> dict[str, Any]:
        cancellation_callback(cancel_event)()
        result = diagnose(arguments["packet"])
        cancellation_callback(cancel_event)()
        return result

    return self._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda _result: "completed",
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def dispatch(self: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event=None, progress=None):
    return _call_covariance_tool(self, contract, arguments, cancel_event=cancel_event, progress=progress)


__all__ = ["CONTRACTS", "COVARIANCE_RESULT_SCHEMA", "COVARIANCE_TOOL_CONTRACTS", "COVARIANCE_TOOL_IDS", "dispatch"]
