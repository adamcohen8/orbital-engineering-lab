"""Bounded public MCP adapters for tracking and SLR orbit determination.

The numerical implementations remain in :mod:`sim.tracking_od`,
:mod:`sim.pro_tracking_od`, and :mod:`sim.pro_slr_od`.  This module only binds
those implementations to the public MCP path, approval, and evidence
contracts.  Inputs are read through the handler's descriptor-bound policy and
producer output is published from a private staging directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

from integrations.oel_mcp.contracts import HANDLING_SCHEMA, ToolContract, object_schema
from integrations.oel_mcp.execution import (
    cancellation_callback,
    complete_manifest,
    manifest_base,
    secure_staged_output,
    write_execution_manifest,
)
from sim.interchange.validation import validate_document
from sim.utils.io import read_regular_file_nofollow

PUBLIC_LOCAL = ("public_local",)
MAX_PROBLEM_BYTES = 16 * 1024 * 1024
MAX_SLR_PROBLEM_BYTES = 64 * 1024 * 1024
MAX_SLR_CRD_BYTES = 64 * 1024 * 1024
MAX_TDM_BYTES = 16 * 1024 * 1024
MAX_EVIDENCE_BYTES = 128 * 1024 * 1024
MAX_EVIDENCE_TOTAL_BYTES = 512 * 1024 * 1024


_PATH = {"type": "string", "minLength": 1, "maxLength": 4096}
_HANDLING = {"type": "object", "properties": dict(HANDLING_SCHEMA["properties"]),
             "required": list(HANDLING_SCHEMA["required"]), "additionalProperties": False}
_APPROVAL = {
    "type": "object",
    "properties": {
        "approval_id": {"type": "string", "minLength": 1, "maxLength": 120},
        "scope": {"type": "string", "enum": ["execute"]},
        "operation_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "grant_id": {"type": "string", "minLength": 1, "maxLength": 160},
    },
    "required": ["approval_id", "scope"],
    "additionalProperties": False,
}

_WRITE_APPROVAL = {
    "type": "object",
    "properties": {
        "approval_id": {"type": "string", "minLength": 1, "maxLength": 120},
        "scope": {"type": "string", "enum": ["write"]},
        "operation_id": {"type": "string", "minLength": 1, "maxLength": 160},
        "grant_id": {"type": "string", "minLength": 1, "maxLength": 160},
    },
    "required": ["approval_id", "scope"],
    "additionalProperties": False,
}


_VALIDATE_RESULT = object_schema(
    {
        "status": {"const": "valid"},
        "workflow": {"type": "string"},
        "schema_version": {"type": "string"},
        "problem_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "measurement_count": {"type": "integer", "minimum": 0},
        "fit_count": {"type": "integer", "minimum": 0},
        "holdout_count": {"type": "integer", "minimum": 0},
        "validation_id": {"type": "string", "minLength": 1},
        "hidden_truth_visible": {"const": False},
        "local_only": {"const": True},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=(
        "status", "workflow", "schema_version", "problem_sha256", "measurement_count",
        "fit_count", "holdout_count", "validation_id", "hidden_truth_visible", "local_only", "non_claims",
    ),
)

_RUN_RESULT = object_schema(
    {
        "status": {"enum": ["completed", "partial", "cancelled"]},
        "workflow": {"type": "string"},
        "schema_version": {"type": "string"},
        "problem_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "output_dir": {"type": "string"},
        "manifest_path": {"type": "string"},
        "evidence_path": {"type": ["string", "null"]},
        "artifacts": {"type": "array", "items": {"type": "string"}},
        "hidden_truth_visible": {"const": False},
        "local_only": {"const": True},
        "execution_authorized_outputs": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=(
        "status", "workflow", "schema_version", "problem_sha256", "output_dir", "manifest_path",
        "evidence_path", "artifacts", "hidden_truth_visible", "local_only", "execution_authorized_outputs",
        "non_claims",
    ),
)

_SLR_VALIDATE_RESULT = object_schema(
    {
        **dict(_VALIDATE_RESULT["properties"]),
        "validation_count": {"type": "integer", "minimum": 0},
    },
    required=tuple(_VALIDATE_RESULT["required"]) + ("validation_count",),
)

_REPLAY_RESULT = object_schema(
    {
        "status": {"const": "verified"},
        "workflow": {"type": "string"},
        "problem_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "result_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "hidden_truth_visible": {"const": False},
        "local_only": {"const": True},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=(
        "status", "workflow", "problem_sha256", "result_sha256", "hidden_truth_visible", "local_only", "non_claims",
    ),
)

_TDM_VALIDATE_RESULT = object_schema(
    {
        **dict(_VALIDATE_RESULT["properties"]),
        "tdm_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "tdm_measurement_epoch_count": {"type": "integer", "minimum": 0},
    },
    required=tuple(_VALIDATE_RESULT["required"]) + ("tdm_sha256", "tdm_measurement_epoch_count"),
)

_TDM_RUN_RESULT = object_schema(
    {
        **dict(_RUN_RESULT["properties"]),
        "tdm_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
    },
    required=tuple(_RUN_RESULT["required"]) + ("tdm_sha256",),
)

_PRODUCT_ENTRY = object_schema(
    {
        "product_path": _PATH,
        "product_id": {"type": "string", "minLength": 1},
        "disposition": {"type": "string"},
        "valid": {"type": "boolean"},
        "promotable": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "object"}},
    },
    required=("product_path", "product_id", "disposition", "valid", "promotable", "issues"),
)

_CALIBRATION_SUMMARY = object_schema(
    {
        "products": {"type": "object", "additionalProperties": {"type": "object"}},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=("products", "non_claims"),
)

_SEQUENTIAL_EMIT_RESULT = object_schema(
    {
        "status": {"const": "emitted"},
        "workflow": {"const": "sequential_state_product"},
        "selection": {"enum": ["filtered", "smoothed", "all"]},
        "products": {"type": "object", "additionalProperties": _PRODUCT_ENTRY},
        "state_product_path": {"type": "string"},
        "output_dir": _PATH,
        "artifacts": {"type": "array", "items": _PATH},
        "operation_manifest_path": _PATH,
        "calibration_summary": {"oneOf": [{"type": "null"}, _CALIBRATION_SUMMARY]},
        "hidden_truth_visible": {"const": False},
        "local_only": {"const": True},
        "execution_authorized_outputs": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=(
        "status", "workflow", "selection", "products", "state_product_path", "output_dir", "artifacts",
        "operation_manifest_path", "calibration_summary", "hidden_truth_visible", "local_only",
        "execution_authorized_outputs", "non_claims",
    ),
)

_RELATIVE_EMIT_RESULT = object_schema(
    {
        "status": {"const": "emitted"},
        "workflow": {"const": "relative_state_product"},
        "product": _PRODUCT_ENTRY,
        "product_path": _PATH,
        "output_dir": _PATH,
        "artifacts": {"type": "array", "items": _PATH},
        "operation_manifest_path": _PATH,
        "calibration_summary": {"oneOf": [{"type": "null"}, _CALIBRATION_SUMMARY]},
        "hidden_truth_visible": {"const": False},
        "local_only": {"const": True},
        "execution_authorized_outputs": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=(
        "status", "workflow", "product", "product_path", "output_dir", "artifacts", "operation_manifest_path",
        "calibration_summary", "hidden_truth_visible", "local_only", "execution_authorized_outputs", "non_claims",
    ),
)


def _properties(*, path_key: str = "problem_path", max_bytes: int = MAX_PROBLEM_BYTES) -> dict[str, Any]:
    return {
        path_key: _PATH,
        "max_input_bytes": {"type": "integer", "minimum": 1, "maximum": max_bytes},
        "handling": _HANDLING,
    }


def _validate_contract(tool_id: str, title: str, description: str, *, path_key: str, workflow: str,
                       max_bytes: int = MAX_PROBLEM_BYTES,
                       extra_limits: Mapping[str, Any] | None = None,
                       result_schema: dict[str, Any] | None = None) -> ToolContract:
    limits = {"local_only": True, "hidden_truth_access": False, "max_input_bytes": max_bytes,
              "execution": False, "external_communication": False}
    if extra_limits:
        limits.update(dict(extra_limits))
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class="R0_read",
        oel_api=f"{workflow}.validate_problem",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=PUBLIC_LOCAL,
        data_classes=("tracking_observation", "local_only_labeled_evidence"),
        writes=False,
        input_schema=object_schema(_properties(path_key=path_key, max_bytes=max_bytes), required=(path_key, "handling")),
        result_schema=result_schema or _VALIDATE_RESULT,
        limits=limits,
    )


def _run_contract(tool_id: str, title: str, description: str, *, path_key: str, workflow: str,
                  max_bytes: int = MAX_PROBLEM_BYTES,
                  extra_limits: Mapping[str, Any] | None = None) -> ToolContract:
    values = _properties(path_key=path_key, max_bytes=max_bytes)
    values.update({
        "output_dir": _PATH,
        "validation_id": {"type": "string", "minLength": 1, "maxLength": 200},
        "approval": _APPROVAL,
    })
    limits = {"local_only": True, "hidden_truth_access": False, "new_output_required": True,
              "operator_approval_required": True, "external_communication": False, "max_input_bytes": max_bytes,
              "max_evidence_file_bytes": MAX_EVIDENCE_BYTES,
              "max_total_evidence_bytes": MAX_EVIDENCE_TOTAL_BYTES}
    if extra_limits:
        limits.update(dict(extra_limits))
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class="R2_execute",
        oel_api=f"{workflow}.run",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=PUBLIC_LOCAL,
        data_classes=("tracking_observation", "local_only_labeled_evidence"),
        writes=True,
        executes=True,
        input_schema=object_schema(values, required=(path_key, "output_dir", "validation_id", "approval", "handling")),
        result_schema=_RUN_RESULT,
        limits=limits,
    )


def _replay_contract(tool_id: str, title: str, description: str, *, workflow: str) -> ToolContract:
    if workflow == "sim.pro_tracking_od":
        problem_bytes = MAX_PROBLEM_BYTES
        observations = 20_000
        crd_bytes = None
    else:
        problem_bytes = MAX_SLR_PROBLEM_BYTES
        observations = 50_000
        crd_bytes = MAX_SLR_CRD_BYTES
    limits = {
        "local_only": True,
        "hidden_truth_access": False,
        "execution": True,
        "operator_approval_required": True,
        "external_communication": False,
        "max_problem_bytes": problem_bytes,
        "max_evidence_file_bytes": MAX_EVIDENCE_BYTES,
        "max_total_evidence_bytes": MAX_EVIDENCE_TOTAL_BYTES,
        "max_observations": observations,
        "max_arc_duration_s": 2_592_000.0,
    }
    if crd_bytes is not None:
        limits["max_crd_bytes"] = crd_bytes
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class="R2_execute",
        oel_api=f"{workflow}.replay_evidence",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=PUBLIC_LOCAL,
        data_classes=("local_only_labeled_evidence",),
        writes=False,
        executes=True,
        input_schema=object_schema(
            {"evidence_dir": _PATH, "approval": _APPROVAL, "handling": _HANDLING},
            required=("evidence_dir", "approval", "handling"),
        ),
        result_schema=_REPLAY_RESULT,
        limits=limits,
    )


TRACKING_TOOL_CONTRACTS: tuple[ToolContract, ...] = (
    _validate_contract(
        "oel.validate_tracking_od.v1", "Validate a public tracking-OD problem",
        "Validate and normalize a bounded ground or optical tracking orbit-determination problem.",
        path_key="problem_path", workflow="sim.pro_tracking_od",
    ),
    _run_contract(
        "oel.run_tracking_od.v1", "Run public tracking orbit determination",
        "Fit a bounded civilian ground or optical tracking problem and retain reviewable holdout evidence.",
        path_key="problem_path", workflow="sim.pro_tracking_od",
    ),
    _replay_contract(
        "oel.replay_tracking_od.v1", "Replay public tracking-OD evidence",
        "Authoritatively replay a retained public tracking-OD evidence directory.", workflow="sim.pro_tracking_od",
    ),
    _validate_contract(
        "oel.validate_slr_od.v1", "Validate a public SLR orbit-determination problem",
        "Validate and normalize a bounded ILRS/SLR normal-point orbit-determination problem.",
        path_key="problem_path", workflow="sim.pro_slr_od", max_bytes=MAX_SLR_PROBLEM_BYTES,
        extra_limits={"max_crd_bytes": MAX_SLR_CRD_BYTES},
        result_schema=_SLR_VALIDATE_RESULT,
    ),
    _run_contract(
        "oel.run_slr_od.v1", "Run public SLR orbit determination",
        "Fit a bounded civilian satellite-laser-ranging problem and retain validation and holdout evidence.",
        path_key="problem_path", workflow="sim.pro_slr_od", max_bytes=MAX_SLR_PROBLEM_BYTES,
        extra_limits={"max_crd_bytes": MAX_SLR_CRD_BYTES},
    ),
    _replay_contract(
        "oel.replay_slr_od.v1", "Replay public SLR evidence",
        "Authoritatively replay a retained public SLR evidence directory.", workflow="sim.pro_slr_od",
    ),
    ToolContract(
        tool_id="oel.validate_tdm_tracking_od.v1",
        title="Validate a public CCSDS TDM tracking-OD problem",
        description="Validate a bounded reduced-geometric CCSDS TDM and its tracking-OD problem before fitting.",
        risk_class="R0_read",
        oel_api="sim.tracking_od.assess_tdm_orbit_determination",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=PUBLIC_LOCAL,
        data_classes=("ccsds_tdm", "tracking_observation", "local_only_labeled_evidence"),
        writes=False,
        input_schema=object_schema(
            {"problem_path": _PATH, "tdm_path": _PATH, "handling": _HANDLING},
            required=("problem_path", "tdm_path", "handling"),
        ),
        result_schema=_TDM_VALIDATE_RESULT,
        limits={"local_only": True, "hidden_truth_access": False, "max_problem_bytes": MAX_PROBLEM_BYTES,
                 "max_tdm_bytes": MAX_TDM_BYTES, "execution": False, "external_communication": False,
                 "max_evidence_file_bytes": MAX_EVIDENCE_BYTES, "max_total_evidence_bytes": MAX_EVIDENCE_TOTAL_BYTES},
    ),
    ToolContract(
        tool_id="oel.run_tdm_tracking_od.v1",
        title="Fit public CCSDS TDM tracking data",
        description="Fit a bounded reduced-geometric CCSDS TDM against OEL dynamics with retained holdout evidence.",
        risk_class="R2_execute",
        oel_api="sim.tracking_od.assess_tdm_orbit_determination",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=PUBLIC_LOCAL,
        data_classes=("ccsds_tdm", "tracking_observation", "local_only_labeled_evidence"),
        writes=True,
        executes=True,
        input_schema=object_schema(
            {
                "problem_path": _PATH, "tdm_path": _PATH, "output_dir": _PATH,
                "validation_id": {"type": "string", "minLength": 1, "maxLength": 220},
                "approval": _APPROVAL, "handling": _HANDLING,
            },
            required=("problem_path", "tdm_path", "output_dir", "validation_id", "approval", "handling"),
        ),
        result_schema=_TDM_RUN_RESULT,
        limits={"local_only": True, "hidden_truth_access": False, "new_output_required": True,
                 "operator_approval_required": True, "max_problem_bytes": MAX_PROBLEM_BYTES,
                 "max_tdm_bytes": MAX_TDM_BYTES, "external_communication": False,
                 "max_evidence_file_bytes": MAX_EVIDENCE_BYTES, "max_total_evidence_bytes": MAX_EVIDENCE_TOTAL_BYTES},
    ),
    ToolContract(
        tool_id="oel.emit_sequential_state_products.v1",
        title="Emit retained sequential OD state products",
        description=(
            "Emit validated filtered and smoothed state-estimate products from retained sequential OD evidence "
            "without rerunning the estimator."
        ),
        risk_class="R1_write",
        oel_api="sim.interchange.adapters.sequential_od.emit_sequential_od_state_products",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=PUBLIC_LOCAL,
        data_classes=("od_evidence", "state_estimate_product", "local_only_labeled_evidence"),
        writes=True,
        executes=False,
        input_schema=object_schema(
            {
                "artifact_dir": _PATH,
                "output_dir": _PATH,
                "selection": {"type": "string", "enum": ["filtered", "smoothed", "all"]},
                "include_calibration_summary": {"type": "boolean"},
                "approval": _WRITE_APPROVAL,
                "handling": _HANDLING,
            },
            required=("artifact_dir", "output_dir", "selection", "approval", "handling"),
        ),
        result_schema=_SEQUENTIAL_EMIT_RESULT,
        limits={
            "local_only": True,
            "hidden_truth_access": False,
            "new_output_required": True,
            "operator_approval_required": True,
            "execution": False,
            "external_communication": False,
            "max_evidence_file_bytes": MAX_EVIDENCE_BYTES,
            "max_total_evidence_bytes": MAX_EVIDENCE_TOTAL_BYTES,
            "max_output_products": 2,
        },
    ),
    ToolContract(
        tool_id="oel.emit_relative_state_product.v1",
        title="Emit a retained relative OD state product",
        description=(
            "Bind a retained relative OD fit report to an accepted chief state product and emit a validated "
            "rectangular-RIC relative state product without rerunning the estimator."
        ),
        risk_class="R1_write",
        oel_api="sim.interchange.adapters.relative_od.emit_relative_od_state_product",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=PUBLIC_LOCAL,
        data_classes=("od_evidence", "relative_state_estimate", "state_estimate_product", "local_only_labeled_evidence"),
        writes=True,
        executes=False,
        input_schema=object_schema(
            {
                "report_path": _PATH,
                "chief_state_product_path": _PATH,
                "chief_id": {"type": "string", "minLength": 1, "maxLength": 160},
                "deputy_id": {"type": "string", "minLength": 1, "maxLength": 160},
                "output_dir": _PATH,
                "include_calibration_summary": {"type": "boolean"},
                "approval": _WRITE_APPROVAL,
                "handling": _HANDLING,
            },
            required=(
                "report_path", "chief_state_product_path", "chief_id", "deputy_id", "output_dir", "approval", "handling",
            ),
        ),
        result_schema=_RELATIVE_EMIT_RESULT,
        limits={
            "local_only": True,
            "hidden_truth_access": False,
            "new_output_required": True,
            "operator_approval_required": True,
            "execution": False,
            "external_communication": False,
            "max_evidence_file_bytes": MAX_EVIDENCE_BYTES,
            "max_total_evidence_bytes": MAX_EVIDENCE_TOTAL_BYTES,
            "max_output_products": 1,
        },
    ),
)

TRACKING_TOOL_IDS = tuple(contract.tool_id for contract in TRACKING_TOOL_CONTRACTS)
CONTRACTS = TRACKING_TOOL_CONTRACTS


def _sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _read_json(handler: Any, path_value: str, *, maximum: int) -> tuple[Path, dict[str, Any], bytes]:
    source, payload = handler.path_policy.read_authorized_bytes(path_value, maximum=maximum)
    try:
        value = json.loads(payload.decode("utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"The authorized problem file is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("The authorized problem file must contain a JSON object.")
    return source, value, payload


def _prepare_slr(handler: Any, path_value: str) -> tuple[Path, dict[str, Any], bytes]:
    source, value, payload = _read_json(handler, path_value, maximum=MAX_SLR_PROBLEM_BYTES)
    has_path = "crd_path" in value
    if has_path:
        crd_path = value.get("crd_path")
        if not isinstance(crd_path, str) or not crd_path.strip():
            raise ValueError("crd_path must be a non-empty string.")
        candidate = Path(crd_path).expanduser()
        if not candidate.is_absolute():
            candidate = source.parent / candidate
        crd_source, crd_bytes = handler.path_policy.read_authorized_bytes(candidate, maximum=MAX_SLR_CRD_BYTES)
        try:
            value = dict(value)
            value.pop("crd_path", None)
            value["crd_text"] = crd_bytes.decode("utf-8")
            value["crd_source_name"] = crd_source.name
        except UnicodeDecodeError as exc:
            raise ValueError("The authorized CRD source is not valid UTF-8 text.") from exc
    return source, value, payload


def _read_tdm_inputs(handler: Any, problem_value: str, tdm_value: str) -> tuple[Any, Any, dict[str, Any], bytes, bytes]:
    _problem_source, problem_value_mapping, problem_payload = _read_json(
        handler, problem_value, maximum=MAX_PROBLEM_BYTES
    )
    from sim.analysis.tracking_od import TrackingOdProblem

    try:
        problem = TrackingOdProblem.from_mapping(problem_value_mapping)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"The authorized tracking-OD problem is invalid: {exc}") from exc
    _tdm_source, tdm_payload = handler.path_policy.read_authorized_bytes(tdm_value, maximum=MAX_TDM_BYTES)
    try:
        from sim.interchange.ccsds_tdm import parse_tdm_kvn
        message = parse_tdm_kvn(tdm_payload.decode("utf-8"), source_sha256=hashlib.sha256(tdm_payload).hexdigest())
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"The authorized TDM file is not a supported CCSDS TDM KVN document: {exc}") from exc
    return problem_value_mapping, message, problem, problem_payload, tdm_payload


def _tdm_validation_identity(message: Any, problem: Any, normalized: Mapping[str, Any]) -> tuple[str, str]:
    problem_sha = str(normalized.get("problem_sha256") or _sha256(problem.to_dict()))
    from sim.interchange.ccsds_tdm import serialize_tdm_kvn
    tdm_sha = hashlib.sha256(serialize_tdm_kvn(message).encode("utf-8")).hexdigest()
    combined = _sha256({"problem_sha256": problem_sha, "tdm_sha256": tdm_sha})
    return combined, tdm_sha


def _dispatch_tdm_validate(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _source, message, problem, _problem_payload, _tdm_payload = _read_tdm_inputs(
            handler, str(arguments["problem_path"]), str(arguments["tdm_path"])
        )
        from sim.analysis.tracking_od import TrackingOdProblem
        from sim.interchange.ccsds_tdm import validate_tdm
        from sim.tracking_data import normalize_tdm_tracking_dataset
        validate_tdm(message)
        parsed = problem if isinstance(problem, TrackingOdProblem) else TrackingOdProblem.from_mapping(problem)
        normalized = {
            "problem_sha256": _sha256(parsed.to_dict()),
            "schema_version": parsed.schema_version,
        }
        dataset = normalize_tdm_tracking_dataset(
            message,
            stations=[item.native_mapping() for item in parsed.stations],
            measurement_semantics=parsed.measurement_semantics,
            angle_sigma_deg=parsed.angle_sigma_deg,
            range_sigma_km=parsed.range_sigma_km,
            expected_object_id=parsed.object_id,
        )
        first_epoch = float(dataset["first_epoch_tai_seconds"])
        fit_end = first_epoch + float(parsed.fit_duration_s)
        holdout_end = fit_end + float(parsed.holdout_duration_s)
        fit_count = sum(
            first_epoch <= float(row["time_tai_seconds"]) <= fit_end
            for row in dataset["measurement_rows"]
        )
        holdout_count = sum(
            fit_end < float(row["time_tai_seconds"]) <= holdout_end
            for row in dataset["measurement_rows"]
        )
        combined_sha, tdm_sha = _tdm_validation_identity(message, parsed, normalized)
        problem_sha = str(normalized["problem_sha256"])
        projection = _validation_projection("tdm_tracking_od", {"schema_version": parsed.schema_version,
            "measurement_count": dataset["measurement_epoch_count"],
            "fit_count": fit_count,
            "holdout_count": holdout_count}, problem_sha256=problem_sha)
        projection["validation_id"] = _validation_id("tdm_tracking_od", combined_sha)
        return {
            **projection,
            "tdm_sha256": tdm_sha,
            "tdm_measurement_epoch_count": int(dataset["measurement_epoch_count"]),
        }
    return handler._envelope(contract=contract, arguments=arguments, operation=operation,
                             outcome_status=lambda _result: "completed",
                             evidence=lambda _result: {"complete": True, "empty": False, "truncated": False})


def _dispatch_tdm_run(handler: Any, contract: ToolContract, arguments: dict[str, Any], *,
                       cancel_event: Any | None, progress: Any | None) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _source, message, problem, _problem_payload, _tdm_payload = _read_tdm_inputs(
            handler, str(arguments["problem_path"]), str(arguments["tdm_path"])
        )
        from sim.analysis.tracking_od import assess_tdm_orbit_determination
        from sim.tracking_data import normalize_tdm_tracking_dataset
        normalized = {"problem_sha256": _sha256(problem.to_dict()), "schema_version": problem.schema_version}
        dataset = normalize_tdm_tracking_dataset(
            message,
            stations=[item.native_mapping() for item in problem.stations],
            measurement_semantics=problem.measurement_semantics,
            angle_sigma_deg=problem.angle_sigma_deg,
            range_sigma_km=problem.range_sigma_km,
            expected_object_id=problem.object_id,
        )
        combined_sha, tdm_sha = _tdm_validation_identity(message, problem, normalized)
        if str(arguments.get("validation_id", "")) != _validation_id("tdm_tracking_od", combined_sha):
            raise PermissionError("The validation_id does not match the exact TDM and tracking problem inputs.")
        if hasattr(handler, "_enforce_approval_resource_ceiling"):
            handler._enforce_approval_resource_ceiling({
                "problem_bytes": len(_problem_payload),
                "tdm_bytes": len(_tdm_payload),
                "input_bytes": len(_problem_payload) + len(_tdm_payload),
                "observation_count": int(dataset["measurement_epoch_count"]),
                "fit_count": int(sum(
                    float(dataset["first_epoch_tai_seconds"]) <= float(row["time_tai_seconds"])
                    <= float(dataset["first_epoch_tai_seconds"]) + float(problem.fit_duration_s)
                    for row in dataset["measurement_rows"]
                )),
                "holdout_count": int(sum(
                    float(dataset["first_epoch_tai_seconds"]) + float(problem.fit_duration_s)
                    < float(row["time_tai_seconds"])
                    <= float(dataset["first_epoch_tai_seconds"])
                    + float(problem.fit_duration_s)
                    + float(problem.holdout_duration_s)
                    for row in dataset["measurement_rows"]
                )),
                "arc_duration_s": float(dataset["last_epoch_tai_seconds"])
                - float(dataset["first_epoch_tai_seconds"]),
                "max_nfev": int(problem.max_nfev),
                "output_bytes": 0,
                "output_file_count": 0,
            })
        cancellation_callback(cancel_event)()
        if progress:
            progress(1, 2, "Validated the bounded CCSDS TDM and tracking problem.")
        def run_fn(_ignored: Any, output: Path) -> dict[str, Any]:
            return assess_tdm_orbit_determination(message, problem, output_dir=output)
        raw = _run_staged(handler, str(arguments["output_dir"]), run_fn, problem)
        cancellation_callback(cancel_event)()
        if progress:
            progress(2, 2, "Completed TDM tracking fit and published retained evidence.")
        artifacts = [str(item) for item in raw.pop("_mcp_artifacts", [])]
        return {
            "status": "completed", "workflow": "tdm_tracking_od",
            "schema_version": problem.schema_version, "problem_sha256": str(normalized["problem_sha256"]),
            "tdm_sha256": tdm_sha, "output_dir": str(raw.get("output_dir", arguments["output_dir"])),
            "manifest_path": str(raw.get("evidence_path", "")),
            "evidence_path": str(raw.get("evidence_path", "")), "artifacts": artifacts,
            "hidden_truth_visible": False, "local_only": True,
            "execution_authorized_outputs": False,
            "non_claims": [
                "TDM fitting requires reduced-geometric AZEL and range semantics declared by the input problem.",
                "This fit does not apply light-time, media, transponder, or calibration corrections.",
            ],
        }
    return handler._envelope(contract=contract, arguments=arguments, operation=operation,
                             outcome_status=lambda result: str(result.get("status", "completed")),
                             evidence=lambda result: {"complete": result.get("status") == "completed", "empty": False, "truncated": False})


def _validation_id(workflow: str, problem_sha256: str) -> str:
    return f"oel-mcp-{workflow.replace('.', '-')}-validation-v1:{problem_sha256}"


def _validation_projection(workflow: str, value: Mapping[str, Any], *, problem_sha256: str) -> dict[str, Any]:
    measurement_count = int(value.get("measurement_count", value.get("fit_count", 0)) or 0)
    fit_count = int(value.get("fit_count", value.get("fit_observation_count", 0)) or 0)
    holdout_count = int(value.get("holdout_count", value.get("holdout_observation_count", 0)) or 0)
    projection = {
        "status": "valid",
        "workflow": workflow,
        "schema_version": str(value.get("schema_version", "")),
        "problem_sha256": problem_sha256,
        "measurement_count": measurement_count,
        "fit_count": fit_count,
        "holdout_count": holdout_count,
        "validation_id": _validation_id(workflow, problem_sha256),
        "hidden_truth_visible": False,
        "local_only": True,
        "non_claims": [
            "Validation does not execute an orbit determination or certify an operational orbit.",
            "Holdout evidence is prediction evidence, not independent truth.",
        ],
    }
    if workflow == "slr_od":
        projection["validation_count"] = int(value.get("validation_count", 0) or 0)
    return projection


def _rewrite_paths(value: Any, source: Path, target: Path) -> Any:
    if isinstance(value, Path):
        try:
            return target / value.relative_to(source)
        except ValueError:
            return value
    if isinstance(value, str):
        old = str(source)
        if value == old:
            return str(target)
        prefix = old + os.sep
        if value.startswith(prefix):
            return str(target) + value[len(old):]
        return value
    if isinstance(value, dict):
        return {key: _rewrite_paths(item, source, target) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_paths(item, source, target) for item in value]
    if isinstance(value, tuple):
        return tuple(_rewrite_paths(item, source, target) for item in value)
    return value


def _path_rebase_pattern(source: Path) -> re.Pattern[bytes]:
    """Match the owner API's private atomic-build directory for ``source``."""

    parent = re.escape(str(source.parent).encode("utf-8"))
    name = re.escape(source.name.encode("utf-8"))
    return re.compile(parent + rb"/\." + name + rb"\.building-[^/\x00\"']+")


def _rebase_path_text(value: str, source: Path, target: Path, pattern: re.Pattern[str] | None = None) -> str:
    value = value.replace(str(source), str(target))
    if pattern is None:
        pattern = re.compile(
            re.escape(str(source.parent)) + rf"/\.{re.escape(source.name)}\.building-[^/\x00\"']+"
        )
    return pattern.sub(str(target), value)


def _rebase_path_bytes(payload: bytes, source: Path, target: Path) -> bytes:
    pattern = _path_rebase_pattern(source)
    if not (str(source).encode("utf-8") in payload or pattern.search(payload)):
        return payload
    payload = pattern.sub(str(target).encode("utf-8"), payload)
    return payload.replace(str(source).encode("utf-8"), str(target).encode("utf-8"))


def _rewrite_sqlite_paths(payload: bytes, source: Path, target: Path) -> bytes:
    """Rebase producer-owned path strings without copying SQLite page bytes."""

    source_text = str(source)
    pattern = _path_rebase_pattern(source)
    if not (source_text.encode("utf-8") in payload or pattern.search(payload)):
        return payload
    connection = sqlite3.connect(":memory:")
    try:
        connection.deserialize(payload)
        text_pattern = re.compile(
            re.escape(str(source.parent)) + rf"/\.{re.escape(source.name)}\.building-[^/\x00\"']+"
        )

        def rebase(value: Any) -> Any:
            if not isinstance(value, str):
                return value
            return _rebase_path_text(value, source, target, text_pattern)

        connection.create_function("oel_mcp_rebase_path", 1, rebase)
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for (table_name,) in tables:
            quoted_table = '"' + str(table_name).replace('"', '""') + '"'
            columns = connection.execute(f"PRAGMA table_info({quoted_table})").fetchall()
            for column in columns:
                column_name = str(column[1])
                quoted_column = '"' + column_name.replace('"', '""') + '"'
                connection.execute(
                    f"UPDATE {quoted_table} SET {quoted_column} = oel_mcp_rebase_path({quoted_column}) "
                    f"WHERE typeof({quoted_column}) = 'text'",
                )
        connection.commit()
        return connection.serialize()
    except sqlite3.DatabaseError as exc:
        raise ValueError("A generated SQLite evidence artifact could not be safely rebased.") from exc
    finally:
        connection.close()


def _rebase_evidence_payload(path: Path, payload: bytes, source: Path, target: Path) -> bytes:
    """Make path-bearing evidence portable across the private staging boundary."""

    source_bytes = str(source).encode("utf-8")
    pattern = _path_rebase_pattern(source)
    if source_bytes not in payload and pattern.search(payload) is None:
        return payload
    if path.suffix.lower() == ".sqlite":
        return _rewrite_sqlite_paths(payload, source, target)
    if path.suffix.lower() == ".json":
        return _rebase_path_bytes(payload, source, target)
    return payload


def _json_contains_receipts(value: Any) -> bool:
    if isinstance(value, dict):
        if (
            isinstance(value.get("path"), str)
            and isinstance(value.get("sha256"), str)
            and ("bytes" in value or "size_bytes" in value)
        ):
            return True
        return any(_json_contains_receipts(item) for item in value.values())
    if isinstance(value, list):
        return any(_json_contains_receipts(item) for item in value)
    return False


def _receipt_bytes(
    manifest_relative: Path,
    receipt_path: str,
    target: Path,
    writer: Any,
) -> bytes | None:
    path = Path(receipt_path)
    candidates: list[Path] = []
    if path.is_absolute():
        try:
            candidates.append(path.relative_to(target))
        except ValueError:
            return None
    else:
        # OEL review manifests historically use either their containing
        # directory or the owning estimator/evidence directory as the base.
        candidates.extend(
            (
                manifest_relative.parent / path,
                manifest_relative.parent.parent / path,
                path,
            )
        )
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = Path(*candidate.parts)
        if candidate in seen or any(part in {"", ".", ".."} for part in candidate.parts):
            continue
        seen.add(candidate)
        try:
            return writer.read_bytes(candidate, max_bytes=MAX_EVIDENCE_BYTES)
        except (FileNotFoundError, NotADirectoryError):
            continue
    return None


def _refresh_receipt_payload(payload: bytes, manifest_relative: Path, target: Path, writer: Any) -> bytes:
    """Refresh nested owner receipts after rebasing child artifact paths."""

    try:
        manifest = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return payload
    if not _json_contains_receipts(manifest):
        return payload
    changed = False

    def visit(value: Any) -> None:
        nonlocal changed
        if isinstance(value, dict):
            receipt_path = value.get("path")
            if (
                isinstance(receipt_path, str)
                and isinstance(value.get("sha256"), str)
                and ("bytes" in value or "size_bytes" in value)
            ):
                artifact = _receipt_bytes(manifest_relative, receipt_path, target, writer)
                if artifact is not None:
                    digest = hashlib.sha256(artifact).hexdigest()
                    if "bytes" in value:
                        value["bytes"] = len(artifact)
                    if "size_bytes" in value:
                        value["size_bytes"] = len(artifact)
                    value["sha256"] = digest
                    changed = True
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(manifest)
    if not changed:
        return payload
    return (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _copy_tree_secure(source: Path, writer: Any, *, target: Path) -> None:
    total = 0
    files: list[Path] = []
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise PermissionError("Generated evidence publication rejects symlinked entries.")
        if path.is_dir():
            continue
        if not path.is_file():
            raise PermissionError("Generated evidence publication rejects non-regular entries.")
        files.append(path)
    deferred_manifests: list[tuple[Path, bytes]] = []
    for path in files:
        relative = path.relative_to(source)
        payload = read_regular_file_nofollow(path, max_bytes=MAX_EVIDENCE_BYTES)
        payload = _rebase_evidence_payload(path, payload, source, target)
        if path.suffix.lower() == ".json":
            try:
                has_receipts = _json_contains_receipts(json.loads(payload.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                has_receipts = False
            if has_receipts:
                deferred_manifests.append((relative, payload))
                continue
        total += len(payload)
        if total > MAX_EVIDENCE_TOTAL_BYTES:
            raise ValueError("The evidence output exceeds the bounded MCP publication budget.")
        writer.write_bytes(relative, payload)
    for relative, payload in sorted(deferred_manifests, key=lambda item: len(item[0].parts), reverse=True):
        payload = _refresh_receipt_payload(payload, relative, target, writer)
        total += len(payload)
        if total > MAX_EVIDENCE_TOTAL_BYTES:
            raise ValueError("The evidence output exceeds the bounded MCP publication budget.")
        writer.write_bytes(relative, payload)


def _check_evidence_tree(root: Path) -> None:
    """Bound replay inputs before a producer walks the evidence tree."""
    total = 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise PermissionError("Evidence replay rejects symlinked entries.")
        if path.is_dir():
            continue
        if not path.is_file():
            raise PermissionError("Evidence replay rejects non-regular entries.")
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise OSError(f"Could not inspect evidence artifact {path}.") from exc
        if size > MAX_EVIDENCE_BYTES:
            raise ValueError("An evidence artifact exceeds the bounded MCP replay budget.")
        total += size
        if total > MAX_EVIDENCE_TOTAL_BYTES:
            raise ValueError("The evidence directory exceeds the bounded MCP replay budget.")


def _copy_authorized_tree(handler: Any, source_value: str, destination: Path) -> tuple[Path, int, int, str]:
    """Copy a retained evidence tree into private scratch without following links."""

    source = handler.path_policy.authorized_read_path(source_value, kind="directory")
    _check_evidence_tree(source)
    destination.mkdir(parents=True, exist_ok=False)
    total = 0
    count = 0
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            raise PermissionError("State-product emission rejects symlinked evidence entries.")
        if path.is_dir():
            continue
        if not path.is_file():
            raise PermissionError("State-product emission rejects non-regular evidence entries.")
        relative = path.relative_to(source)
        payload = read_regular_file_nofollow(path, max_bytes=MAX_EVIDENCE_BYTES)
        total += len(payload)
        count += 1
        if total > MAX_EVIDENCE_TOTAL_BYTES:
            raise ValueError("The retained OD evidence exceeds the bounded MCP publication budget.")
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(payload).digest())
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return source, total, count, digest.hexdigest()


def _copy_authorized_file(handler: Any, source_value: str, destination: Path) -> tuple[Path, int, str]:
    """Copy one retained OD artifact into private scratch with a bounded read."""

    source, payload = handler.path_policy.read_authorized_bytes(source_value, maximum=MAX_EVIDENCE_BYTES)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return source, len(payload), hashlib.sha256(payload).hexdigest()


def _copy_chief_product_bundle(
    handler: Any,
    source_value: str,
    destination: Path,
) -> tuple[Path, int, list[dict[str, Any]], tuple[Path, ...]]:
    """Retain a chief product and its declared local provenance siblings."""

    source, payload = handler.path_policy.read_authorized_bytes(source_value, maximum=MAX_EVIDENCE_BYTES)
    try:
        product = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("The chief state product is not valid UTF-8 JSON.") from exc
    if not isinstance(product, Mapping):
        raise ValueError("The chief state product must contain a JSON object.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    total = len(payload)
    retained_paths: list[Path] = []
    receipts: list[dict[str, Any]] = [
        {"path": str(source), "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
    ]
    provenance = dict(product.get("provenance", {}) or {})
    for item in list(provenance.get("source_artifacts", []) or []):
        if not isinstance(item, Mapping):
            raise ValueError("Chief state-product provenance entries must be objects.")
        raw_path = str(item.get("path", "") or "")
        relative = Path(raw_path)
        if not raw_path or relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            raise ValueError("Chief state-product provenance paths must be safe relative paths.")
        artifact_source = source.parent / relative
        artifact_source, artifact_bytes = handler.path_policy.read_authorized_bytes(
            artifact_source,
            maximum=MAX_EVIDENCE_BYTES,
        )
        total += len(artifact_bytes)
        if total > MAX_EVIDENCE_TOTAL_BYTES:
            raise ValueError("Chief state-product provenance exceeds the bounded MCP input budget.")
        target = destination.parent / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(artifact_bytes)
        retained_paths.append(target)
        receipts.append(
            {"path": str(artifact_source), "sha256": hashlib.sha256(artifact_bytes).hexdigest(), "bytes": len(artifact_bytes)}
        )
    return source, total, receipts, tuple(retained_paths)


def _product_calibration_summary(product: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(product.get("payload", {}) or {})
    covariance = dict(payload.get("covariance", {}) or {})
    calibrated = covariance.get("calibrated")
    scope = covariance.get("calibration_scope")
    if not isinstance(calibrated, bool):
        raise ValueError("Emitted state product covariance must declare calibrated as a boolean.")
    if scope is not None and not isinstance(scope, str):
        raise ValueError("Emitted state product covariance calibration_scope must be a string or null.")
    return {
        "status": "source_declared_calibrated" if calibrated else "uncalibrated",
        "calibrated": calibrated,
        "calibration_scope": scope,
        "mathematically_valid": bool(covariance.get("mathematically_valid", False)),
    }


def _emit_manifest(
    handler: Any,
    contract: ToolContract,
    arguments: Mapping[str, Any],
    *,
    output: Path,
    resource_plan: Mapping[str, Any],
    source_receipts: Mapping[str, Any],
) -> tuple[dict[str, Any], Path]:
    manifest = manifest_base(
        tool_id=contract.tool_id,
        approval_id=str(dict(arguments["approval"])['approval_id']),
    )
    manifest.update(
        {
            "workflow": str(contract.oel_api),
            "output_dir": str(output),
            "resource_plan": dict(resource_plan),
            "source_receipts": dict(source_receipts),
            "execution_authorized_outputs": False,
            "hidden_truth_included": False,
            "state_product_emission": True,
        }
    )
    manifest_path = output / "mcp_execution_manifest.json"
    return manifest, manifest_path


def _emit_products(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    source_receipts: Mapping[str, Any],
    resource_plan: Mapping[str, Any],
    producer: Callable[[Path], Mapping[str, Any]],
    additional_source_paths: tuple[Path, ...] = (),
    selection: str,
    workflow: str,
    cancel_event: Any | None,
    progress: Any | None,
) -> dict[str, Any]:
    """Run one owner product adapter in private scratch and publish only products."""

    output = handler.path_policy.resolve_write(arguments["output_dir"])
    handler._enforce_approval_resource_ceiling(dict(resource_plan))
    check = cancellation_callback(cancel_event)
    include_calibration = bool(arguments.get("include_calibration_summary", False))
    with secure_staged_output(
        handler.path_policy,
        output,
        require_empty=True,
        active_opid=getattr(handler, "active_operation_id", None),
    ) as transaction:
        manifest, manifest_path = _emit_manifest(
            handler,
            contract,
            arguments,
            output=output,
            resource_plan=resource_plan,
            source_receipts=source_receipts,
        )
        try:
            check()
            if progress:
                progress(1, 3, "Validated retained OD evidence and staged productization inputs.")
            with tempfile.TemporaryDirectory(
                prefix="oel-mcp-od-product-",
                dir=Path(tempfile.gettempdir()).resolve(),
            ) as temporary:
                producer_root = Path(temporary)
                raw = dict(producer(producer_root) or {})
                check()
                if workflow == "sequential_state_product":
                    raw_products = dict(raw.get("products", {}) or {})
                    names = ("filtered", "smoothed") if selection == "all" else (selection,)
                else:
                    raw_products = {"relative": raw}
                    names = ("relative",)
                selected: dict[str, dict[str, Any]] = {}
                calibration_products: dict[str, Any] = {}
                published_source_paths: set[str] = set()
                output_bytes = 0
                for name in names:
                    entry = dict(raw_products.get(name, {}) or {})
                    source_path = Path(str(entry.get("product_path", ""))).expanduser()
                    if not source_path.is_file() or source_path.is_symlink():
                        raise ValueError(f"Owner product adapter did not emit a regular {name} product.")
                    payload = read_regular_file_nofollow(source_path, max_bytes=MAX_EVIDENCE_BYTES)
                    try:
                        product = json.loads(payload.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ValueError(f"Owner product adapter emitted invalid {name} product JSON.") from exc
                    if not isinstance(product, Mapping):
                        raise ValueError(f"Owner product adapter emitted a non-object {name} product.")
                    product_quality = dict(product.get("quality", {}) or {})
                    product_disposition = str(product_quality.get("disposition", "") or "")
                    owner_disposition = str(entry.get("disposition", "") or "")
                    if not product_disposition or owner_disposition != product_disposition:
                        raise ValueError(f"Owner product disposition disagrees with retained {name} product quality.")
                    product_id = str(product.get("product_id", "") or "")
                    if not product_id or str(entry.get("product_id", "") or "") != product_id:
                        raise ValueError(f"Owner product identity disagrees with retained {name} product.")
                    if include_calibration:
                        calibration_products[name] = _product_calibration_summary(product)
                    provenance = dict(product.get("provenance", {}) or {})
                    for artifact in list(provenance.get("source_artifacts", []) or []):
                        if not isinstance(artifact, Mapping):
                            raise ValueError(f"Owner product adapter emitted invalid {name} provenance.")
                        raw_path = str(artifact.get("path", "") or "")
                        relative = Path(raw_path)
                        if not raw_path or relative.is_absolute() or any(
                            part in {"", ".", ".."} for part in relative.parts
                        ):
                            raise ValueError(f"Owner product adapter emitted unsafe {name} provenance path.")
                        source_artifact = source_path.parent / relative
                        if source_artifact.is_symlink() or not source_artifact.is_file():
                            raise ValueError(f"Owner product source artifact is not a retained regular file: {raw_path}.")
                        relative_name = relative.as_posix()
                        if relative_name not in published_source_paths:
                            source_bytes = read_regular_file_nofollow(
                                source_artifact,
                                max_bytes=MAX_EVIDENCE_BYTES,
                            )
                            output_bytes += len(source_bytes)
                            if output_bytes > MAX_EVIDENCE_TOTAL_BYTES:
                                raise ValueError("The emitted state-product evidence exceeds the bounded output budget.")
                            transaction.staging.publish_file(relative_name, source_artifact)
                            published_source_paths.add(relative_name)
                    filename = (
                        f"state_estimate_{name}_product.json"
                        if workflow == "sequential_state_product"
                        else "relative_state_product.json"
                    )
                    output_bytes += len(payload)
                    if output_bytes > MAX_EVIDENCE_TOTAL_BYTES:
                        raise ValueError("The emitted state-product evidence exceeds the bounded output budget.")
                    transaction.staging.write_bytes(filename, payload)
                    staged_product = transaction.staging.path / filename
                    validation = validate_document(product, source_path=staged_product)
                    if bool(entry.get("valid", True)) != validation.valid:
                        raise ValueError(f"Owner product validity disagrees with retained {name} validation.")
                    if bool(entry.get("promotable", False)) != validation.promotable:
                        raise ValueError(f"Owner product disposition disagrees with retained {name} validation.")
                    for additional_path in additional_source_paths:
                        if additional_path.is_symlink() or not additional_path.is_file():
                            raise ValueError("Owner product source artifact is not a retained regular file.")
                        try:
                            additional_relative = additional_path.relative_to(source_path.parent)
                        except ValueError as exc:
                            raise ValueError("Owner product source artifact escaped its retained product root.") from exc
                        relative_name = additional_relative.as_posix()
                        if relative_name == filename or relative_name in published_source_paths:
                            continue
                        source_bytes = read_regular_file_nofollow(
                            additional_path,
                            max_bytes=MAX_EVIDENCE_BYTES,
                        )
                        output_bytes += len(source_bytes)
                        if output_bytes > MAX_EVIDENCE_TOTAL_BYTES:
                            raise ValueError("The emitted state-product evidence exceeds the bounded output budget.")
                        transaction.staging.publish_file(relative_name, additional_path)
                        published_source_paths.add(relative_name)
                    selected[name] = {
                        "product_path": str(output / filename),
                        "product_id": product_id,
                        "disposition": product_disposition,
                        "valid": validation.valid,
                        "promotable": validation.promotable,
                        "issues": [issue.to_dict() for issue in validation.issues],
                    }
                if not selected:
                    raise ValueError("Owner product adapter emitted no selected state product.")
                calibration_summary = (
                    {
                        "products": calibration_products,
                        "non_claims": [
                            "Covariance calibration status is copied from the product declaration; this adapter performs no empirical calibration.",
                            "A mathematically valid covariance is not an operational uncertainty or orbit-certification claim.",
                        ],
                    }
                    if include_calibration
                    else None
                )
                emission_payload = {
                    "status": "emitted",
                    "workflow": workflow,
                    "selection": selection,
                    "products": selected,
                }
                if workflow == "sequential_state_product":
                    emission_bytes = (json.dumps(emission_payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
                    output_bytes += len(emission_bytes)
                    if output_bytes > MAX_EVIDENCE_TOTAL_BYTES:
                        raise ValueError("The emitted state-product evidence exceeds the bounded output budget.")
                    transaction.staging.write_bytes("state_estimate_products_emission.json", emission_bytes)
                check()
            artifact_names = [
                name for name in transaction.staging.list_files()
                if name.as_posix() != "mcp_execution_manifest.json"
            ]
            artifacts = [str(output / name) for name in artifact_names]
            manifest["resource_plan"] = {
                **dict(resource_plan),
                "output_bytes": output_bytes,
                "output_file_count": len(artifact_names) + 1,
            }
            write_execution_manifest(output, manifest, writer=transaction.staging)
            complete_manifest(
                manifest,
                status="completed",
                artifacts=artifacts,
                writer=transaction.staging,
            )
            write_execution_manifest(output, manifest, writer=transaction.staging)
            manifest_bytes = int(transaction.staging.file_record("mcp_execution_manifest.json")["bytes"])
            total_output_bytes = output_bytes + manifest_bytes
            if total_output_bytes > MAX_EVIDENCE_TOTAL_BYTES:
                raise ValueError("The emitted state-product evidence exceeds the bounded output budget.")
            handler._enforce_approval_resource_ceiling(
                {
                    **dict(resource_plan),
                    "output_bytes": total_output_bytes,
                    "output_file_count": len(artifact_names) + 1,
                }
            )
            check()
            transaction.publish()
            if progress:
                progress(3, 3, "Validated and published retained state-product evidence.")
            result: dict[str, Any] = {
                "status": "emitted",
                "workflow": workflow,
                "output_dir": str(output),
                "artifacts": artifacts,
                "operation_manifest_path": str(manifest_path),
                "calibration_summary": calibration_summary,
                "hidden_truth_visible": False,
                "local_only": True,
                "execution_authorized_outputs": False,
                "non_claims": [
                    "Productization consumes retained OD evidence and does not rerun estimation or propagation.",
                    "State products remain local research evidence and require separate handoff validation and approval before downstream use.",
                ],
            }
            if workflow == "sequential_state_product":
                result["selection"] = selection
                result["products"] = selected
                result["state_product_path"] = (
                    str(next(iter(selected.values()))["product_path"]) if selection != "all" else ""
                )
            else:
                result["product"] = selected["relative"]
                result["product_path"] = selected["relative"]["product_path"]
            return result
        except Exception:
            raise


def _dispatch_sequential_emit(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Any | None,
    progress: Any | None,
) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        selection = str(arguments["selection"])
        with tempfile.TemporaryDirectory(
            prefix="oel-mcp-od-sequential-input-",
            dir=Path(tempfile.gettempdir()).resolve(),
        ) as temporary:
            root = Path(temporary) / "artifacts"
            source, total, count, tree_digest = _copy_authorized_tree(handler, str(arguments["artifact_dir"]), root)
            required = (root / "sequential_od_report.json", root / "observation_packet.json")
            missing = [path.name for path in required if not path.is_file()]
            if missing:
                raise ValueError("Sequential state-product emission requires " + ", ".join(missing) + ".")
            resource_plan = {
                "operation": "sequential_state_product_emission",
                "source_bytes": total,
                "source_files": count,
                "max_source_bytes": MAX_EVIDENCE_TOTAL_BYTES,
                "selected_products": 2 if selection == "all" else 1,
                "output_bytes": 0,
                "output_file_count": 0,
                "action": "proceed",
            }
            return _emit_products(
                handler,
                contract,
                arguments,
                source_receipts={"artifact_dir": str(source), "tree_sha256": tree_digest},
                resource_plan=resource_plan,
                producer=lambda _producer_root: __import__(
                    "sim.interchange.adapters.sequential_od", fromlist=["emit_sequential_od_state_products"]
                ).emit_sequential_od_state_products(root),
                selection=selection,
                workflow="sequential_state_product",
                cancel_event=cancel_event,
                progress=progress,
            )

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda _result: "completed",
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _dispatch_relative_emit(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Any | None,
    progress: Any | None,
) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        with tempfile.TemporaryDirectory(
            prefix="oel-mcp-od-relative-input-",
            dir=Path(tempfile.gettempdir()).resolve(),
        ) as temporary:
            root = Path(temporary)
            report_source, report_bytes, report_sha = _copy_authorized_file(
                handler, str(arguments["report_path"]), root / "relative_od_fit_report.json"
            )
            chief_source, chief_bytes, chief_receipts, chief_retained_paths = _copy_chief_product_bundle(
                handler,
                str(arguments["chief_state_product_path"]),
                root / "chief_state_product.json",
            )
            resource_plan = {
                "operation": "relative_state_product_emission",
                "source_bytes": report_bytes + chief_bytes,
                "source_files": len(chief_receipts) + 1,
                "max_source_bytes": MAX_EVIDENCE_TOTAL_BYTES,
                "selected_products": 1,
                "output_bytes": 0,
                "output_file_count": 0,
                "action": "proceed",
            }
            return _emit_products(
                handler,
                contract,
                arguments,
                source_receipts={
                    "report_path": {"path": str(report_source), "sha256": report_sha, "bytes": report_bytes},
                    "chief_state_product_path": {
                        "path": str(chief_source),
                        "bytes": chief_bytes,
                        "artifacts": chief_receipts,
                    },
                },
                resource_plan=resource_plan,
                additional_source_paths=chief_retained_paths,
                producer=lambda _producer_root: __import__(
                    "sim.interchange.adapters.relative_od", fromlist=["emit_relative_od_state_product"]
                ).emit_relative_od_state_product(
                    root / "relative_od_fit_report.json",
                    root / "chief_state_product.json",
                    chief_id=str(arguments["chief_id"]),
                    deputy_id=str(arguments["deputy_id"]),
                    output_path=root / "relative_state_product.json",
                ),
                selection="relative",
                workflow="relative_state_product",
                cancel_event=cancel_event,
                progress=progress,
            )

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda _result: "completed",
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _run_staged(handler: Any, output_value: str, run_fn: Callable[[Any, Path], dict[str, Any]], problem: Any) -> dict[str, Any]:
    target = handler.path_policy.resolve_write(output_value)
    with secure_staged_output(
        handler.path_policy,
        target,
        require_empty=True,
        active_opid=getattr(handler, "active_operation_id", None),
    ) as transaction:
        with tempfile.TemporaryDirectory(prefix="oel-mcp-od-run-", dir=Path(tempfile.gettempdir()).resolve()) as temp:
            producer_root = Path(temp) / "evidence"
            raw = run_fn(problem, producer_root)
            artifact_paths = [
                str(transaction.path / item.relative_to(producer_root))
                for item in sorted(producer_root.rglob("*"))
                if item.is_file()
            ]
            _copy_tree_secure(producer_root, transaction.staging, target=transaction.path)
        return _rewrite_paths({**raw, "_mcp_artifacts": artifact_paths}, producer_root, transaction.path)


def _read_problem_for(workflow: str, handler: Any, path_value: str) -> tuple[dict[str, Any], bytes, Any]:
    if workflow == "tracking":
        _, value, payload = _read_json(handler, path_value, maximum=MAX_PROBLEM_BYTES)
        from sim.pro_tracking_od import ProTrackingOdProblem
        return value, payload, ProTrackingOdProblem.from_mapping(value)
    _, value, payload = _prepare_slr(handler, path_value)
    from sim.pro_slr_od import ProSlrOdProblem
    return value, payload, ProSlrOdProblem.from_mapping(value)


def _dispatch_validate(handler: Any, contract: ToolContract, arguments: dict[str, Any], workflow: str) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        value, _payload, problem = _read_problem_for(workflow, handler, str(arguments["problem_path"]))
        if workflow == "tracking":
            from sim.pro_tracking_od import validate_problem
        else:
            from sim.pro_slr_od import validate_problem
        normalized = validate_problem(problem)
        sha = str(normalized.get("problem_sha256") or _sha256(problem.to_dict()))
        return _validation_projection(f"{workflow}_od", normalized, problem_sha256=sha)
    return handler._envelope(contract=contract, arguments=arguments, operation=operation,
                             outcome_status=lambda _result: "completed",
                             evidence=lambda _result: {"complete": True, "empty": False, "truncated": False})


def _dispatch_run(handler: Any, contract: ToolContract, arguments: dict[str, Any], workflow: str,
                  *, cancel_event: Any | None, progress: Any | None) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _value, payload, problem = _read_problem_for(workflow, handler, str(arguments["problem_path"]))
        if workflow == "tracking":
            from sim.pro_tracking_od import run_pro_tracking_od, validate_problem
            workflow_name = "tracking_od"
        else:
            from sim.pro_slr_od import run_pro_slr_od, validate_problem
            workflow_name = "slr_od"
        normalized = validate_problem(problem)
        problem_sha = str(normalized["problem_sha256"])
        expected = _validation_id(f"{workflow}_od", problem_sha)
        if str(arguments.get("validation_id", "")) != expected:
            raise PermissionError("The validation_id does not match the exact normalized tracking problem.")
        if hasattr(handler, "_enforce_approval_resource_ceiling"):
            resource_plan = {
                "problem_bytes": len(payload),
                "input_bytes": len(payload),
                "observation_count": int(normalized.get("measurement_count", 0)),
                "fit_count": int(normalized.get("fit_count", 0)),
                "validation_count": int(normalized.get("validation_count", 0)),
                "holdout_count": int(normalized.get("holdout_count", 0)),
                "arc_duration_s": float(getattr(problem, "fit_duration_s", 0.0))
                + float(getattr(problem, "holdout_duration_s", 0.0)),
                "output_bytes": 0,
                "output_file_count": 0,
            }
            if workflow == "slr":
                resource_plan["arc_duration_s"] += float(getattr(problem, "validation_duration_s", 0.0))
                crd_bytes = len(problem.crd_text.encode("utf-8"))
                resource_plan["crd_bytes"] = crd_bytes
                resource_plan["input_bytes"] += crd_bytes
            max_nfev = getattr(problem, "batch_max_nfev", None)
            if max_nfev is None:
                max_nfev = getattr(problem, "max_nfev", None)
            if max_nfev is not None:
                resource_plan["max_nfev"] = int(max_nfev)
            handler._enforce_approval_resource_ceiling(resource_plan)
        cancellation_callback(cancel_event)()
        if progress:
            progress(1, 2, f"Validated the bounded {workflow_name} problem.")
        run_fn = run_pro_tracking_od if workflow == "tracking" else run_pro_slr_od
        raw = _run_staged(handler, str(arguments["output_dir"]), run_fn, problem)
        cancellation_callback(cancel_event)()
        if progress:
            progress(2, 2, f"Completed {workflow_name} and published retained evidence.")
        output = Path(str(raw.get("output_dir", arguments["output_dir"]))).resolve()
        manifest = raw.get("manifest") or raw.get("evidence_path") or ""
        artifacts = [str(item) for item in raw.pop("_mcp_artifacts", [])]
        return {
            "status": "completed",
            "workflow": workflow_name,
            "schema_version": str(normalized.get("schema_version", "")),
            "problem_sha256": problem_sha,
            "output_dir": str(output),
            "manifest_path": str(manifest),
            "evidence_path": str(raw.get("evidence_path")) if raw.get("evidence_path") else None,
            "artifacts": artifacts,
            "hidden_truth_visible": False,
            "local_only": True,
            "execution_authorized_outputs": False,
            "non_claims": [
                "This is a deterministic local research fit with bounded public models.",
                "Residual and holdout evidence do not establish operational orbit accuracy or custody.",
            ],
        }
    return handler._envelope(contract=contract, arguments=arguments, operation=operation,
                             outcome_status=lambda result: str(result.get("status", "completed")),
                             evidence=lambda result: {"complete": result.get("status") == "completed", "empty": False, "truncated": False})


def _replay_resource_plan(handler: Any, evidence: Path, workflow: str) -> dict[str, Any]:
    """Rebuild the same bounded replay estimate used by the matching run."""

    normalized_path = evidence / "normalized_problem.json"
    payload = read_regular_file_nofollow(normalized_path, max_bytes=MAX_EVIDENCE_BYTES)
    try:
        value = json.loads(
            payload.decode("utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("Retained replay evidence has no valid normalized problem JSON.") from exc
    if not isinstance(value, Mapping):
        raise ValueError("Retained replay normalized_problem.json must contain an object.")
    if workflow == "tracking":
        from sim.pro_tracking_od import ProTrackingOdProblem, validate_problem

        problem = ProTrackingOdProblem.from_mapping(value)
        normalized = validate_problem(problem)
        resource_plan = {
            "problem_bytes": len(payload),
            "input_bytes": len(payload),
            "observation_count": int(normalized.get("measurement_count", 0)),
            "fit_count": int(normalized.get("fit_count", 0)),
            "holdout_count": int(normalized.get("holdout_count", 0)),
            "arc_duration_s": float(problem.fit_duration_s) + float(problem.holdout_duration_s),
        }
        max_nfev = getattr(problem, "batch_max_nfev", None)
        if max_nfev is not None:
            resource_plan["max_nfev"] = int(max_nfev)
    else:
        from sim.pro_slr_od import ProSlrOdProblem, validate_problem

        problem = ProSlrOdProblem.from_mapping(value)
        normalized = validate_problem(problem)
        crd_bytes = len(problem.crd_text.encode("utf-8"))
        resource_plan = {
            "problem_bytes": len(payload),
            "input_bytes": len(payload) + crd_bytes,
            "crd_bytes": crd_bytes,
            "observation_count": int(normalized.get("measurement_count", 0)),
            "fit_count": int(normalized.get("fit_count", 0)),
            "validation_count": int(normalized.get("validation_count", 0)),
            "holdout_count": int(normalized.get("holdout_count", 0)),
            "arc_duration_s": float(problem.fit_duration_s)
            + float(problem.validation_duration_s)
            + float(problem.holdout_duration_s),
        }
        max_nfev = getattr(problem, "batch_max_nfev", None)
        if max_nfev is not None:
            resource_plan["max_nfev"] = int(max_nfev)
    handler._enforce_approval_resource_ceiling(resource_plan)
    return resource_plan


def _dispatch_replay(handler: Any, contract: ToolContract, arguments: dict[str, Any], workflow: str) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        evidence = handler.path_policy.authorized_read_path(str(arguments["evidence_dir"]), kind="directory")
        _check_evidence_tree(evidence)
        _replay_resource_plan(handler, evidence, workflow)
        if workflow == "tracking":
            from sim.pro_tracking_od import replay_evidence
        else:
            from sim.pro_slr_od import replay_evidence
        raw = replay_evidence(evidence)
        return {
            "status": "verified",
            "workflow": f"{workflow}_od",
            "problem_sha256": str(raw["problem_sha256"]),
            "result_sha256": str(raw["result_sha256"]),
            "hidden_truth_visible": False,
            "local_only": True,
            "non_claims": ["Replay verifies retained evidence identity and deterministic reproduction only."],
        }
    return handler._envelope(contract=contract, arguments=arguments, operation=operation,
                             outcome_status=lambda _result: "completed",
                             evidence=lambda _result: {"complete": True, "empty": False, "truncated": False})


class TrackingMCPHandlers:
    """Dispatch adapter used by the public handler registry."""

    def dispatch(self, handler: Any, contract: ToolContract, arguments: dict[str, Any], *,
                 cancel_event: Any | None = None, progress: Any | None = None) -> dict[str, Any] | None:
        tool_id = contract.tool_id
        if tool_id == "oel.validate_tracking_od.v1":
            return _dispatch_validate(handler, contract, arguments, "tracking")
        if tool_id == "oel.run_tracking_od.v1":
            return _dispatch_run(handler, contract, arguments, "tracking", cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_tracking_od.v1":
            return _dispatch_replay(handler, contract, arguments, "tracking")
        if tool_id == "oel.validate_slr_od.v1":
            return _dispatch_validate(handler, contract, arguments, "slr")
        if tool_id == "oel.run_slr_od.v1":
            return _dispatch_run(handler, contract, arguments, "slr", cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_slr_od.v1":
            return _dispatch_replay(handler, contract, arguments, "slr")
        if tool_id == "oel.validate_tdm_tracking_od.v1":
            return _dispatch_tdm_validate(handler, contract, arguments)
        if tool_id == "oel.run_tdm_tracking_od.v1":
            return _dispatch_tdm_run(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.emit_sequential_state_products.v1":
            return _dispatch_sequential_emit(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.emit_relative_state_product.v1":
            return _dispatch_relative_emit(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
        return None


TRACKING_HANDLERS = TrackingMCPHandlers()


def dispatch(self: Any, contract: ToolContract, arguments: dict[str, Any], *,
             cancel_event: Any | None = None, progress: Any | None = None) -> dict[str, Any] | None:
    """Compatibility function for public handler dispatch."""
    return TRACKING_HANDLERS.dispatch(self, contract, arguments, cancel_event=cancel_event, progress=progress)


__all__ = [
    "CONTRACTS", "TRACKING_HANDLERS", "TRACKING_TOOL_CONTRACTS", "TRACKING_TOOL_IDS",
    "TrackingMCPHandlers", "dispatch",
]
