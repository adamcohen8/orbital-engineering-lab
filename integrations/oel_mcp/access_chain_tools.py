"""Bounded public MCP access-chain derivation and replay.

The engine owns link geometry, RF constraints, sensor gates, and interval
composition.  This module only adapts the completed-run review operation to
the public MCP contract and keeps path-facing writes behind the MCP staging
writer.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from integrations.oel_mcp.contracts import (
    MAX_MANIFEST_BYTES,
    ToolContract,
    handling_properties,
    object_schema,
)
from integrations.oel_mcp.execution import secure_staged_output
from sim.analysis.access_chain_artifacts import write_access_chain_artifacts
from sim.review.access_chains import evaluate_completed_run
from sim.review.evidence_capsule import materialize_evidence
from sim.security.input_reads import sqlite_snapshot_bytes

MAX_CHAIN_STORE_BYTES = 64 * 1024 * 1024
MAX_PATH_LINK_SAMPLES = 250_000


_APPROVAL_SCHEMA: dict[str, Any] = object_schema(
    {
        "approval_id": {"type": "string", "minLength": 1, "maxLength": 120},
        "scope": {"type": "string", "enum": ["write"]},
        "operation_id": {
            "type": "string",
            "minLength": 1,
            "maxLength": 160,
            "pattern": "^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$",
        },
    },
    required=("approval_id", "scope"),
)

_ID = {"type": "string", "minLength": 1, "maxLength": 128, "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"}
_PATH_ITEM = object_schema(
    {
        "path_id": _ID,
        "links": {"type": "array", "items": _ID, "minItems": 1, "maxItems": 16},
    },
    required=("path_id", "links"),
)
_DISCOVER = object_schema(
    {
        "source_object_id": _ID,
        "destination_ground_station_ids": {"type": "array", "items": _ID, "minItems": 1, "maxItems": 64},
        "link_analysis_ids": {"type": "array", "items": _ID, "maxItems": 512},
        "max_hops": {"type": "integer", "minimum": 1, "maximum": 16},
    },
    required=("source_object_id", "destination_ground_station_ids", "max_hops"),
)
_SENSOR_GATE = object_schema(
    {
        "coverage_analysis_id": _ID,
        "cell_index": {"type": "integer", "minimum": 0},
        "latitude_deg": {"type": "number", "minimum": -90.0, "maximum": 90.0},
        "longitude_deg": {"type": "number", "minimum": -180.0, "maximum": 180.0},
    },
    required=("coverage_analysis_id",),
)
_REQUEST = object_schema(
    {
        "analysis_id": _ID,
        "service_rate_bps": {"type": "number", "exclusiveMinimum": 0.0},
        "simultaneous_relays": {"type": "array", "items": _ID, "maxItems": 16},
        "paths": {"type": "array", "items": _PATH_ITEM, "minItems": 1, "maxItems": 256},
        "discover": _DISCOVER,
        "sensor_gate": _SENSOR_GATE,
        "include_timeline": {"type": "boolean", "default": True},
    },
    required=("analysis_id", "service_rate_bps"),
)

_COMMON_INPUTS = {
    "run_dir": {"type": "string", "minLength": 1, "maxLength": 2048},
    "request": _REQUEST,
    "exclude_ground_stations": {"type": "array", "items": _ID, "maxItems": 64},
}

_RESULT_SCHEMA = object_schema(
    {
        "status": {"const": "completed"},
        "summary": {"type": "object"},
        "source_run": {"type": "object"},
        "request_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "path_summaries": {"type": "array", "maxItems": 256, "items": {"type": "object"}},
        "service_window_count": {"type": "integer", "minimum": 0},
        "lost_service_segment_count": {"type": "integer", "minimum": 0},
        "ranked_sample_count": {"type": "integer", "minimum": 0},
        "result_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "artifacts": {
            "type": "array",
            "items": object_schema(
                {"artifact_id": {"type": "string"}, "path": {"type": "string"}}, required=("artifact_id", "path")
            ),
        },
        "output_dir": {"type": "string"},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    required=(
        "status",
        "summary",
        "source_run",
        "request_sha256",
        "path_summaries",
        "service_window_count",
        "lost_service_segment_count",
        "ranked_sample_count",
        "result_sha256",
        "artifacts",
        "output_dir",
        "non_claims",
    ),
)


def _tool_input(*, writable: bool) -> dict[str, Any]:
    properties = dict(_COMMON_INPUTS)
    if writable:
        properties.update(
            {
                "output_dir": {"type": "string", "minLength": 1, "maxLength": 2048},
                "approval": _APPROVAL_SCHEMA,
            }
        )
    return object_schema(
        handling_properties(properties),
        required=(
            "run_dir",
            "request",
            "exclude_ground_stations",
            "handling",
            *(("output_dir", "approval") if writable else ()),
        ),
    )


CONTRACTS: tuple[ToolContract, ...] = (
    ToolContract(
        tool_id="oel.derive_access_chain.v1",
        title="Derive a bounded access chain from completed OEL evidence",
        description=(
            "Evaluate a same-epoch communications access-chain request against a completed OEL review store "
            "and write a new, content-derived evidence bundle. This models link feasibility and declared "
            "sensor gates, not packet delivery or operational scheduling."
        ),
        risk_class="R1_write",
        oel_api="sim.review.access_chains.evaluate_completed_run",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("run_evidence", "access_chain_evidence"),
        writes=True,
        input_schema=_tool_input(writable=True),
        result_schema=_RESULT_SCHEMA,
        limits={
            "max_review_store_bytes": MAX_CHAIN_STORE_BYTES,
            "max_request_bytes": MAX_MANIFEST_BYTES,
            "max_paths": 256,
            "max_path_link_samples": MAX_PATH_LINK_SAMPLES,
            "operator_approval_required": True,
            "external_communication": False,
        },
    ),
    ToolContract(
        tool_id="oel.replay_access_chain.v1",
        title="Replay an access chain from completed OEL evidence",
        description=(
            "Re-evaluate a bounded access-chain request against the retained review evidence of a completed run "
            "and return a compact deterministic summary without writing or executing a scenario."
        ),
        risk_class="R0_read",
        oel_api="sim.review.access_chains.evaluate_completed_run",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("run_evidence", "access_chain_evidence"),
        writes=False,
        input_schema=_tool_input(writable=False),
        result_schema=_RESULT_SCHEMA,
        limits={
            "max_review_store_bytes": MAX_CHAIN_STORE_BYTES,
            "max_request_bytes": MAX_MANIFEST_BYTES,
            "max_paths": 256,
            "max_path_link_samples": MAX_PATH_LINK_SAMPLES,
            "external_communication": False,
        },
    ),
)


def _request_digest(request: dict[str, Any], excluded: list[str]) -> str:
    payload = {"request": request, "exclude_ground_stations": list(excluded)}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@contextmanager
def _source_store(policy, value, scratch):
    source = policy.authorized_read_path(value)
    if source.is_file() and source.name not in {"run.sqlite", "run.sqlite.gz"}:
        raise ValueError("Access-chain run_dir files must be named run.sqlite or run.sqlite.gz.")
    directory = source.parent if source.name in {"run.sqlite", "run.sqlite.gz"} else source / "review"
    review = scratch / "review"
    review.mkdir()
    with policy.retain_read_root(directory) as (_, reader):
        if source.name != "run.sqlite.gz":
            try:
                payload = sqlite_snapshot_bytes(reader, "run.sqlite", max_bytes=MAX_CHAIN_STORE_BYTES)
            except FileNotFoundError:
                if source.name == "run.sqlite":
                    raise
            else:
                target = review / "run.sqlite"
                target.write_bytes(payload)
                yield target
                return
        for name, limit in (("evidence_capsule.json", MAX_MANIFEST_BYTES), ("run.sqlite.gz", MAX_CHAIN_STORE_BYTES)):
            (review / name).write_bytes(reader.read_bytes(name, max_bytes=limit))
    # Use the owner's capsule hash verification and cap the inflated bytes.
    with materialize_evidence(
        review / "run.sqlite", prefer_capsule=True, max_original_bytes=MAX_CHAIN_STORE_BYTES
    ) as hydrated:
        target = review / "run.sqlite"
        target.write_bytes(hydrated.read_bytes())
        yield target


def _project_result(
    raw: dict[str, Any], *, request_digest: str, artifacts: dict[str, Any], output_dir: str
) -> dict[str, Any]:
    source = dict(raw.get("source_run", {}) or {})
    paths = []
    for path in list(raw.get("paths", []) or []):
        paths.append(
            {
                "path_id": str(path.get("path_id", "")),
                "links": list(path.get("links", []) or []),
                "endpoint_sequence": list(path.get("endpoint_sequence", []) or []),
                "excluded_ground_stations": list(path.get("excluded_ground_stations", []) or []),
                "window_count": len(list(path.get("windows", []) or [])),
            }
        )
    encoded = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {
        "status": "completed",
        "summary": dict(raw.get("summary", {}) or {}),
        "source_run": source,
        "request_sha256": request_digest,
        "path_summaries": paths,
        "service_window_count": len(list(raw.get("service_windows", []) or [])),
        "lost_service_segment_count": len(list(raw.get("lost_service_segments", []) or [])),
        "ranked_sample_count": len(list(raw.get("ranked_samples", []) or [])),
        "result_sha256": hashlib.sha256(encoded).hexdigest(),
        "artifacts": [{"artifact_id": key, "path": path} for key, path in artifacts.items()],
        "output_dir": output_dir,
        "non_claims": [
            "Access-chain evidence describes modeled same-epoch link and optional sensor feasibility.",
            "It does not establish packet delivery, mission scheduling, calibrated payload performance, or operational authority.",
        ],
    }


def _evaluate(handler: Any, arguments: dict[str, Any]) -> tuple[dict[str, Any], Any, str]:
    request = arguments["request"]
    excluded = arguments["exclude_ground_stations"]
    digest = _request_digest(request, excluded)
    with TemporaryDirectory(prefix="oel-access-chain-") as temporary:
        scratch = Path(temporary)
        with _source_store(handler.path_policy, arguments["run_dir"], scratch) as source:

            def prepare(chain, metadata, simulator):
                samples = int(metadata["samples"])
                work = samples * sum(len(route.links) for route in chain.paths)
                if samples <= 0 or work > MAX_PATH_LINK_SAMPLES:
                    raise ValueError("Access-chain path and sample count exceeds the local work budget.")
                size = source.stat().st_size
                frames = dict(simulator.get("frames") or {})
                if chain.sensor_gate and frames.get("eop_path"):
                    path = Path(frames["eop_path"]).expanduser()
                    if not path.is_absolute():
                        path = Path(__file__).resolve().parents[2] / path
                    _, data = handler.path_policy.read_authorized_bytes(path, maximum=MAX_MANIFEST_BYTES)
                    retained = scratch / ("eop" + path.suffix)
                    retained.write_bytes(data)
                    frames["eop_path"] = str(retained)
                    size += len(data)
                handler._enforce_approval_resource_ceiling({"input_bytes": size, "path_link_samples": work})
                return {**simulator, "frames": frames}

            chain, raw = evaluate_completed_run(
                source, request, exclude_ground_stations=excluded, protected=True, prepare_inputs=prepare
            )
    return raw, chain, digest


def _derive(
    handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Any, progress: Any
) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Access-chain derivation was cancelled before evaluation.")
        output = handler.path_policy.resolve_write(arguments["output_dir"])
        if output.exists():
            raise FileExistsError("Access-chain output_dir must be new or empty.")
        raw, chain, digest = _evaluate(handler, arguments)
        parent = output.parent
        with secure_staged_output(
            handler.path_policy,
            parent,
            require_empty=False,
            active_opid=handler.active_operation_id,
        ) as transaction:
            staged_output = transaction.staging_path / output.name
            raw_artifacts = write_access_chain_artifacts(
                raw,
                staged_output,
                include_timeline=chain.include_timeline,
                scenario_name=str(raw.get("source_run", {}).get("scenario_name", "")),
            )
            artifacts = transaction.rewrite(raw_artifacts)
            result = _project_result(raw, request_digest=digest, artifacts=artifacts, output_dir=str(output))
            transaction.publish()
            return result

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda _result: "completed",
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _replay(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        raw, _chain, digest = _evaluate(handler, arguments)
        return _project_result(raw, request_digest=digest, artifacts={}, output_dir="")

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda _result: "completed",
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def dispatch(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Any = None,
    progress: Any = None,
) -> dict[str, Any] | None:
    """Dispatch an access-chain tool, returning ``None`` for other contracts."""

    if contract.tool_id == "oel.derive_access_chain.v1":
        return _derive(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
    if contract.tool_id == "oel.replay_access_chain.v1":
        return _replay(handler, contract, arguments)
    return None


__all__ = ["CONTRACTS", "dispatch"]
