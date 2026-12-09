"""Protected MCP adapters for completed-run satellite checkpoints and OGP handoffs.

The interchange owners remain authoritative for product semantics and scenario
materialization.  This module only supplies the public MCP boundary: bounded
descriptor-bound reads, private staged writes, logical provenance, and the
distinct active/passive tool identities that prevent an ONP handoff from being
silently upgraded into a flight-software continuation.
"""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from integrations.oel_mcp.contracts import (
    MAX_MANIFEST_BYTES,
    MAX_REVIEW_STORE_BYTES,
    ToolContract,
    handling_properties,
    object_schema,
)
from integrations.oel_mcp.execution import (
    bounded_config_path_policy,
    cancellation_callback,
    secure_staged_file,
    secure_staged_output,
)
from integrations.oel_mcp.public_registry import APPROVAL_SCHEMA
from sim.interchange.materialization import materialize_ogp
from sim.interchange.satellite_checkpoints import (
    export_satellite_checkpoint,
    materialize_satellite_checkpoint,
)
from sim.interchange.validation import load_interchange_document

_PATH = {"type": "string", "minLength": 1, "maxLength": 4096}
_DIGEST = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
_OBJECT_ID = {"type": "string", "minLength": 1, "maxLength": 160}
_OBJECT_IDS = {"type": "array", "items": _OBJECT_ID, "maxItems": 64, "default": []}
_POSITIVE = {"type": "number", "exclusiveMinimum": 0.0, "maximum": 31_536_000.0}
_MAX_CHECKPOINT_OUTPUT_BYTES = MAX_MANIFEST_BYTES * 2
_MAX_CHECKPOINT_OUTPUT_FILES = 4
_MAX_CHECKPOINT_EXPORT_FILES = 1


def _write_contract(
    tool_id: str,
    title: str,
    description: str,
    properties: dict[str, Any],
    required: tuple[str, ...],
    *,
    oel_api: str,
    data_classes: tuple[str, ...],
    result_schema: dict[str, Any],
    limits: dict[str, Any] | None = None,
) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class="R1_write",
        oel_api=oel_api,
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=data_classes,
        writes=True,
        input_schema=object_schema(
            handling_properties({**properties, "approval": APPROVAL_SCHEMA}),
            required=(*required, "approval", "handling"),
        ),
        result_schema=result_schema,
        limits={
            "new_output_required": True,
            "operator_approval_required": True,
            "execution_authorized": False,
            **dict(limits or {}),
        },
    )


_EXPORT_RESULT = object_schema(
    {
        "status": {"const": "exported"},
        "product_path": _PATH,
        "product_id": {"type": "string", "minLength": 1},
        "object_id": _OBJECT_ID,
        "context_object_ids": {"type": "array", "items": _OBJECT_ID},
        "sample_index": {"type": "integer", "minimum": 0},
        "time_s": {"type": "number"},
        "execution_occurred": {"const": False},
    },
    required=(
        "status",
        "product_path",
        "product_id",
        "object_id",
        "context_object_ids",
        "sample_index",
        "time_s",
        "execution_occurred",
    ),
)

_MATERIALIZE_RESULT = object_schema(
    {
        "status": {"enum": ["materialized", "blocked"]},
        "scenario_path": _PATH,
        "manifest_path": {"type": "string"},
        "manifest_id": {"type": "string"},
        "source_product_id": {"type": "string"},
        "continuation_posture": {"enum": ["active_satellite_checkpoint", "passive_ogp_mean_elements"]},
        "validation": {"type": "object"},
        "failures": {"type": "array", "items": {"type": "object"}},
        "recommended_next_action": {"type": "string"},
        "execution_occurred": {"const": False},
        "execution_authorized": {"const": False},
    },
    required=(
        "status",
        "scenario_path",
        "manifest_path",
        "manifest_id",
        "source_product_id",
        "continuation_posture",
        "validation",
        "failures",
        "recommended_next_action",
        "execution_occurred",
        "execution_authorized",
    ),
)


CONTRACTS: tuple[ToolContract, ...] = (
    _write_contract(
        "oel.export_satellite_checkpoint.v1",
        "Export a satellite runtime checkpoint",
        (
            "Export one final satellite state and its restartable flight-software checkpoint from a "
            "completed deterministic run. The product is evidence only; no simulation is executed."
        ),
        {
            "completed_run": _PATH,
            "output_path": _PATH,
            "object_id": _OBJECT_ID,
            "context_object_ids": _OBJECT_IDS,
        },
        ("completed_run", "output_path", "object_id"),
        oel_api="sim.interchange.satellite_checkpoints.export_satellite_checkpoint",
        data_classes=("run_evidence", "satellite_checkpoint", "handoff_product"),
        result_schema=_EXPORT_RESULT,
        limits={
            "max_review_store_bytes": MAX_REVIEW_STORE_BYTES,
            "max_manifest_bytes": MAX_MANIFEST_BYTES,
            "max_output_bytes": MAX_MANIFEST_BYTES,
            "protected_review_reads": True,
            "execution_authorized": False,
        },
    ),
    _write_contract(
        "oel.materialize_satellite_checkpoint.v1",
        "Materialize an active satellite checkpoint",
        (
            "Materialize and safely validate an active satellite continuation from a promotable checkpoint. "
            "This is a distinct continuation surface from passive ONP handoff materialization and never executes it."
        ),
        {
            "checkpoint_product": _PATH,
            "scenario_name": {"type": "string", "minLength": 1, "maxLength": 160},
            "scenario_path": _PATH,
            "run_output_dir": _PATH,
            "duration_s": _POSITIVE,
            "dt_s": {**_POSITIVE, "maximum": 86_400.0},
            "trust_plugins": {"type": "boolean", "default": False},
            "trust_approval": APPROVAL_SCHEMA,
        },
        ("checkpoint_product", "scenario_name", "scenario_path", "run_output_dir", "duration_s", "dt_s", "trust_plugins"),
        oel_api="sim.interchange.satellite_checkpoints.materialize_satellite_checkpoint",
        data_classes=("satellite_checkpoint", "scenario_config", "handoff_manifest"),
        result_schema=_MATERIALIZE_RESULT,
        limits={
            "max_product_bytes": MAX_MANIFEST_BYTES,
            "max_source_bytes": MAX_REVIEW_STORE_BYTES,
            "max_output_bytes": _MAX_CHECKPOINT_OUTPUT_BYTES,
            "max_output_files": _MAX_CHECKPOINT_OUTPUT_FILES,
            "source_trust_approval_conditional": True,
            "continuation_posture": "active_satellite_checkpoint",
        },
    ),
    _write_contract(
        "oel.materialize_ogp_handoff.v1",
        "Materialize a passive OGP mean-element handoff",
        (
            "Materialize and safely validate a passive OGP scenario from a native mean-element product. "
            "The adapter preserves mean-element semantics without silently converting the product into an active checkpoint."
        ),
        {
            "ogp_product": _PATH,
            "scenario_name": {"type": "string", "minLength": 1, "maxLength": 160},
            "scenario_path": _PATH,
            "run_output_dir": _PATH,
            "duration_s": _POSITIVE,
            "dt_s": {**_POSITIVE, "maximum": 86_400.0},
            "trust_plugins": {"type": "boolean", "default": False},
            "trust_approval": APPROVAL_SCHEMA,
        },
        ("ogp_product", "scenario_name", "scenario_path", "run_output_dir", "duration_s", "dt_s", "trust_plugins"),
        oel_api="sim.interchange.materialization.materialize_ogp",
        data_classes=("ogp_mean_element_product", "scenario_config", "handoff_manifest"),
        result_schema=_MATERIALIZE_RESULT,
        limits={
            "max_product_bytes": MAX_MANIFEST_BYTES,
            "max_source_bytes": MAX_REVIEW_STORE_BYTES,
            "max_output_bytes": _MAX_CHECKPOINT_OUTPUT_BYTES,
            "max_output_files": _MAX_CHECKPOINT_OUTPUT_FILES,
            "source_trust_approval_conditional": True,
            "continuation_posture": "passive_ogp_mean_elements",
        },
    ),
)


def _path_key(value: str | Path) -> str:
    """Normalize the key used by the retained source digest reader."""

    return os.path.abspath(os.fspath(Path(value).expanduser()))


def _digest_keys(value: str | Path) -> tuple[str, ...]:
    raw = Path(value).expanduser()
    lexical = _path_key(raw)
    try:
        resolved = _path_key(raw.resolve())
    except OSError:
        resolved = lexical
    return tuple(dict.fromkeys((lexical, resolved)))


def _artifact_limit(path: Path) -> int:
    name = path.name.lower()
    if name.endswith((".sqlite", ".sqlite-wal", ".sqlite-shm", ".sqlite-journal", ".sqlite.gz")):
        return MAX_REVIEW_STORE_BYTES
    return MAX_MANIFEST_BYTES


@contextmanager
def _bind_product_snapshot(
    handler: Any,
    value: str | Path,
) -> Iterator[tuple[Path, Path, dict[str, Any], Callable[[Path], str | None], int, int]]:
    """Yield one sealed product snapshot and its descriptor-bound source reader."""

    source, payload = handler.path_policy.read_authorized_bytes(value, maximum=MAX_MANIFEST_BYTES)
    digest = hashlib.sha256(payload).hexdigest()
    with handler.path_policy.snapshot_read_bytes(
        source,
        payload,
        maximum=MAX_MANIFEST_BYTES,
    ) as (_logical_source, snapshot):
        snapshot_path = snapshot / source.name
        product = load_interchange_document(snapshot_path)
        records: dict[str, str] = {}
        for key in _digest_keys(source):
            records[key] = digest
        total_bytes = len(payload)
        file_count = 1

        provenance = product.get("provenance")
        artifacts = provenance.get("source_artifacts", []) if isinstance(provenance, dict) else []
        if isinstance(artifacts, list):
            if len(artifacts) > 128:
                raise ValueError("Interchange product declares too many source artifacts for MCP validation.")
            for raw_artifact in artifacts:
                if not isinstance(raw_artifact, dict):
                    continue
                raw_path = str(raw_artifact.get("path", "") or "").strip()
                if not raw_path:
                    continue
                candidate = Path(raw_path).expanduser()
                if not candidate.is_absolute():
                    candidate = source.parent / candidate
                logical, record = handler.path_policy.authorized_file_record(
                    candidate,
                    maximum=_artifact_limit(candidate),
                )
                total_bytes += int(record["bytes"])
                file_count += 1
                if total_bytes > MAX_REVIEW_STORE_BYTES:
                    raise ValueError("Product source artifacts exceed the MCP aggregate read budget.")
                source_digest = str(record["sha256"])
                for key in _digest_keys(logical):
                    records[key] = source_digest

        def source_digest_reader(path: Path) -> str | None:
            for key in _digest_keys(path):
                if key in records:
                    return records[key]
            return None

        # These totals are built from the descriptor-bound product snapshot
        # and source records consumed by validation; callers must not reopen
        # the visible product path for a second hash/identity read.
        yield source, snapshot_path, product, source_digest_reader, total_bytes, file_count


def _review_metrics(handler: Any, completed_run: Path) -> dict[str, int]:
    """Measure the bounded completed-run files before opening the workspace."""

    candidates = (
        completed_run / "review" / "run.sqlite",
        completed_run / "review" / "run.sqlite.gz",
        completed_run / "review" / "run.sqlite-wal",
        completed_run / "review" / "run.sqlite-shm",
        completed_run / "review" / "schema.json",
        completed_run / "review" / "evidence_capsule.json",
    )
    total = 0
    count = 0
    found_store = False
    for candidate in candidates:
        maximum = MAX_REVIEW_STORE_BYTES if "run.sqlite" in candidate.name else MAX_MANIFEST_BYTES
        try:
            _logical, record = handler.path_policy.authorized_file_record(candidate, maximum=maximum)
        except FileNotFoundError:
            continue
        total += int(record["bytes"])
        count += 1
        found_store = found_store or candidate.name in {"run.sqlite", "run.sqlite.gz"}
    if not found_store:
        raise FileNotFoundError("Completed-run review evidence is missing: expected review/run.sqlite or review/run.sqlite.gz.")
    if total > MAX_REVIEW_STORE_BYTES:
        raise ValueError("Completed-run review evidence exceeds the MCP aggregate read budget.")
    return {"input_bytes": total, "input_file_count": count}


def _enforce_resource_ceiling(handler: Any, metrics: dict[str, int]) -> None:
    enforce = getattr(handler, "_enforce_approval_resource_ceiling", None)
    if callable(enforce):
        enforce(metrics)


def _resource_metrics_with_output_bound(
    metrics: dict[str, int],
    *,
    max_output_bytes: int,
    max_output_files: int,
) -> dict[str, int]:
    """Add output fields before staging so every configured ceiling is bound.

    Input preparation happens before the producer opens a private write stage,
    but an approval grant may also constrain the resulting artifact.  A zero
    actual-output placeholder lets those grants pass the preflight; the
    measured staged bytes replace it immediately before publication.  The
    static maximum remains a host-computed capability bound throughout.
    """

    return {
        **dict(metrics),
        "output_bytes": 0,
        "output_file_count": 0,
        "max_output_bytes": int(max_output_bytes),
        "max_output_files": int(max_output_files),
    }


def _staged_output_metrics(
    *roots: str | Path,
    max_output_bytes: int,
    max_output_files: int,
) -> dict[str, int]:
    """Measure safe private staging trees before their publication boundary."""

    total_bytes = 0
    file_count = 0
    for raw_root in roots:
        root = Path(raw_root).expanduser()
        if not root.exists():
            continue
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Checkpoint staging root is not a private directory.")
        for path in root.rglob("*"):
            if path.is_symlink():
                raise ValueError("Checkpoint staging contains a symlink.")
            if not path.is_file():
                continue
            size = int(path.stat().st_size)
            if size > MAX_MANIFEST_BYTES:
                raise ValueError("Checkpoint output exceeds the per-artifact MCP size budget.")
            total_bytes += size
            file_count += 1
            if total_bytes > int(max_output_bytes):
                raise ValueError("Checkpoint output exceeds the aggregate MCP size budget.")
            if file_count > int(max_output_files):
                raise ValueError("Checkpoint output contains too many artifacts for MCP publication.")
    return {
        "output_bytes": total_bytes,
        "output_file_count": file_count,
        "max_output_bytes": int(max_output_bytes),
        "max_output_files": int(max_output_files),
    }


def _rewrite_materialization_result(
    raw: dict[str, Any],
    scenario_txn: Any,
    run_txn: Any,
    *,
    source_product_id: str,
) -> dict[str, Any]:
    rewritten = scenario_txn.rewrite(run_txn.rewrite(raw))
    return {
        "status": "materialized" if str(rewritten.get("status", "")) == "materialized" else "blocked",
        "scenario_path": str(rewritten.get("scenario_path", "")),
        "manifest_path": str(rewritten.get("manifest_path", "")),
        "manifest_id": str(rewritten.get("manifest_id", "")),
        "source_product_id": str(rewritten.get("source_product_id", "") or source_product_id),
        "validation": {
            "product": dict(rewritten.get("product_validation", {}) or {}),
            "safe_validation": dict(rewritten.get("safe_validation", {}) or {}),
            "ordinary_validation": dict(rewritten.get("ordinary_validation", {}) or {}),
        },
        "failures": [dict(item) for item in list(rewritten.get("failures", []) or [])],
        "recommended_next_action": str(rewritten.get("recommended_next_action", "")),
        "execution_occurred": False,
        "execution_authorized": False,
    }


def _export(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Any) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        cancellation_callback(cancel_event)()
        completed_run = handler.path_policy.resolve_read(arguments["completed_run"], kind="directory")
        metrics = _review_metrics(handler, completed_run)
        _enforce_resource_ceiling(
            handler,
            _resource_metrics_with_output_bound(
                metrics,
                max_output_bytes=MAX_MANIFEST_BYTES,
                max_output_files=_MAX_CHECKPOINT_EXPORT_FILES,
            ),
        )
        output = handler.path_policy.resolve_write(arguments["output_path"])
        context_ids = [str(item) for item in list(arguments.get("context_object_ids", []) or [])]
        with secure_staged_file(
            handler.path_policy,
            output,
            active_opid=getattr(handler, "active_operation_id", None),
        ) as (transaction, staged_output):
            raw = export_satellite_checkpoint(
                completed_run,
                output_path=staged_output,
                logical_output_path=output,
                writer=transaction.staging,
                object_id=str(arguments["object_id"]),
                context_object_ids=context_ids,
                overwrite=False,
            )
            raw = transaction.rewrite(raw)
            metrics.update(
                _staged_output_metrics(
                    transaction.staging_path,
                    max_output_bytes=MAX_MANIFEST_BYTES,
                    max_output_files=_MAX_CHECKPOINT_EXPORT_FILES,
                )
            )
            _enforce_resource_ceiling(handler, metrics)
            transaction.publish()
            return raw

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda _result: "completed",
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _materialize(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Any,
    active: bool,
) -> dict[str, Any]:
    posture = "active_satellite_checkpoint" if active else "passive_ogp_mean_elements"

    def operation() -> dict[str, Any]:
        cancellation_callback(cancel_event)()
        source_argument = arguments["checkpoint_product"] if active else arguments["ogp_product"]
        metrics = {"input_bytes": 0, "input_file_count": 0}
        source = handler.path_policy.resolve_read(source_argument, kind="file")
        logical_scenario = handler.path_policy.resolve_write(arguments["scenario_path"])
        output_dir = handler.path_policy.resolve_write(arguments["run_output_dir"])
        with _bind_product_snapshot(handler, source) as (
            logical_product,
            staged_product,
            product,
            reader,
            input_bytes,
            input_file_count,
        ):
            metrics["input_bytes"] = int(input_bytes)
            metrics["input_file_count"] = int(input_file_count)
            _enforce_resource_ceiling(
                handler,
                _resource_metrics_with_output_bound(
                    metrics,
                    max_output_bytes=_MAX_CHECKPOINT_OUTPUT_BYTES,
                    max_output_files=_MAX_CHECKPOINT_OUTPUT_FILES,
                ),
            )
            logical_manifest = logical_scenario.with_name(f"{logical_scenario.stem}.handoff_manifest.json")
            with secure_staged_file(
                handler.path_policy,
                logical_scenario,
                active_opid=getattr(handler, "active_operation_id", None),
            ) as (scenario_txn, staged_scenario_path):
                with secure_staged_output(
                    handler.path_policy,
                    output_dir,
                    require_empty=True,
                    active_opid=getattr(handler, "active_operation_id", None),
                ) as run_txn:
                    common = {
                        "scenario_name": str(arguments["scenario_name"]),
                        "scenario_path": staged_scenario_path,
                        "output_dir": run_txn.staging_path,
                        "duration_s": float(arguments["duration_s"]),
                        "dt_s": float(arguments["dt_s"]),
                        "logical_scenario_path": logical_scenario,
                        "logical_manifest_path": logical_manifest,
                        "logical_output_dir": output_dir,
                        "logical_product_path": logical_product,
                        "validation_path_policy": bounded_config_path_policy(
                            config_path=logical_scenario,
                            path_policy=handler.path_policy,
                        ),
                        "source_digest_reader": reader,
                        "trust_plugins": bool(arguments.get("trust_plugins", False)),
                        "overwrite": False,
                    }
                    if active:
                        raw = materialize_satellite_checkpoint(staged_product, **common)
                    else:
                        raw = materialize_ogp(staged_product, **common)
                    result = _rewrite_materialization_result(
                        raw,
                        scenario_txn,
                        run_txn,
                        source_product_id=str(product.get("product_id", "") or ""),
                    )
                    result["continuation_posture"] = posture
                    metrics.update(
                        _staged_output_metrics(
                            scenario_txn.staging_path,
                            run_txn.staging_path,
                            max_output_bytes=_MAX_CHECKPOINT_OUTPUT_BYTES,
                            max_output_files=_MAX_CHECKPOINT_OUTPUT_FILES,
                        )
                    )
                    _enforce_resource_ceiling(handler, metrics)
                    run_txn.publish()
                    scenario_txn.publish()
                    return result

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda result: "completed" if result["status"] == "materialized" else "partial",
        evidence=lambda result: {
            "complete": result["status"] == "materialized",
            "empty": False,
            "truncated": False,
        },
    )


def dispatch(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Any = None,
    progress: Any = None,
) -> dict[str, Any] | None:
    """Dispatch checkpoint and OGP handoff contracts."""

    if contract.tool_id == "oel.export_satellite_checkpoint.v1":
        return _export(handler, contract, arguments, cancel_event=cancel_event)
    if contract.tool_id == "oel.materialize_satellite_checkpoint.v1":
        return _materialize(handler, contract, arguments, cancel_event=cancel_event, active=True)
    if contract.tool_id == "oel.materialize_ogp_handoff.v1":
        return _materialize(handler, contract, arguments, cancel_event=cancel_event, active=False)
    return None


__all__ = ["CONTRACTS", "dispatch"]
