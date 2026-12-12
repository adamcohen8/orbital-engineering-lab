"""Bounded public MCP adapters for offline OEL Scale catalog workflows.

The Scale package remains the owner of catalog persistence, OGP propagation,
and sampled-distance screening.  This module only seals caller inputs,
enforces MCP-sized budgets, and publishes a new SQLite store.  In particular,
it never mutates a caller-owned catalog in place.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from threading import Event
from typing import Any, Mapping

import yaml

from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import cancellation_callback, secure_staged_file
from sim.scale.ingest import ingest_ogp_mean_element_product, ingest_tle_file
from sim.scale.store import summarize_store
from sim.scale.windows import sample_count_for_window

_PATH = {"type": "string", "minLength": 1, "maxLength": 4096}
_APPROVAL = object_schema(
    {
        "approval_id": {"type": "string", "minLength": 1, "maxLength": 120},
        "scope": {"type": "string", "enum": ["trust", "write", "execute"]},
        "operation_id": {
            "type": "string",
            "minLength": 1,
            "maxLength": 160,
            "pattern": "^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$",
        },
    },
    required=("approval_id", "scope"),
)

_MAX_SOURCE_FILE_BYTES = 64 * 1024 * 1024
_MAX_SOURCE_TOTAL_BYTES = 128 * 1024 * 1024
_MAX_SOURCE_FILES = 64
_MAX_CATALOG_OBJECTS = 2048
_MAX_CATALOG_ROWS = 250_000
_MAX_STORE_BYTES = 256 * 1024 * 1024

_MAX_SCREEN_OBJECTS = 32
_MAX_SCREEN_DURATION_S = 7 * 86_400.0
_MIN_SCREEN_STEP_S = 60.0
_MAX_SCREEN_SAMPLES_PER_OBJECT = 2_048
_MAX_SCREEN_PRODUCTS = 4_096
_MAX_SCREEN_SAMPLES = 250_000
_MAX_SCREEN_RUNTIME_S = 300.0
_MAX_SCREEN_MEMORY_MB = 1_024.0
_MAX_SCREEN_STORAGE_MB = 512.0
_SAFE_PREFIX = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")


def _effect_contract(
    tool_id: str,
    title: str,
    description: str,
    properties: Mapping[str, Any],
    required: tuple[str, ...],
    *,
    executes: bool,
    api: str,
) -> ToolContract:
    values = handling_properties({**dict(properties), "approval": _APPROVAL})
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class="R2_execute" if executes else "R1_write",
        oel_api=api,
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("offline_data", "scale_catalog"),
        writes=True,
        executes=executes,
        input_schema=object_schema(
            values,
            required=(*required, "approval", "handling"),
        ),
        result_schema={
            "type": "object",
            "properties": {"status": {"type": "string"}},
            "required": ["status"],
            "additionalProperties": True,
        },
        limits={
            "local_only": True,
            "external_communication": False,
            "new_output_required": True,
            "operator_approval_required": True,
            "max_source_file_bytes": _MAX_SOURCE_FILE_BYTES,
            "max_source_total_bytes": _MAX_SOURCE_TOTAL_BYTES,
            "max_catalog_objects": _MAX_CATALOG_OBJECTS,
            "max_catalog_rows": _MAX_CATALOG_ROWS,
            "max_store_bytes": _MAX_STORE_BYTES,
        },
    )


CONTRACTS: tuple[ToolContract, ...] = (
    _effect_contract(
        "oel.create_scale_catalog.v1",
        "Create an offline Scale catalog",
        "Create a new bounded Scale SQLite catalog from already-acquired TLE files and accepted OGP mean-element products.",
        {
            "tle_paths": {
                "type": "array",
                "maxItems": _MAX_SOURCE_FILES,
                "items": _PATH,
                "default": [],
            },
            "ogp_product_paths": {
                "type": "array",
                "maxItems": _MAX_SOURCE_FILES,
                "items": _PATH,
                "default": [],
            },
            "output_path": _PATH,
            "source_label": {"type": "string", "maxLength": 160, "default": ""},
            "object_id_prefix": {"type": "string", "pattern": "^[A-Za-z0-9_.:-]{1,80}$", "default": "norad"},
            "require_checksum": {"type": "boolean", "default": False},
            "max_file_bytes": {"type": "integer", "minimum": 1, "maximum": _MAX_SOURCE_FILE_BYTES, "default": _MAX_SOURCE_FILE_BYTES},
        },
        ("output_path",),
        executes=False,
        api="sim.scale.ingest.ingest_tle_file+ingest_ogp_mean_element_product",
    ),
    _effect_contract(
        "oel.screen_scale_catalog.v1",
        "Screen a Scale catalog for civilian conjunction candidates",
        "Run bounded passive OGP propagation and sampled-distance civilian collision-safety screening into a new Scale SQLite store.",
        {
            "store_path": _PATH,
            "output_path": _PATH,
            "start_jd_utc": {"type": "number"},
            "duration_s": {"type": "number", "exclusiveMinimum": 0, "maximum": _MAX_SCREEN_DURATION_S},
            "step_s": {"type": "number", "minimum": _MIN_SCREEN_STEP_S},
            "distance_threshold_km": {"type": "number", "exclusiveMinimum": 0, "maximum": 100_000.0},
            "object_ids": {
                "type": "array",
                "maxItems": _MAX_SCREEN_OBJECTS,
                "items": {"type": "string", "minLength": 1, "maxLength": 160},
                "default": [],
            },
            "max_file_bytes": {"type": "integer", "minimum": 1, "maximum": _MAX_STORE_BYTES, "default": _MAX_STORE_BYTES},
        },
        ("store_path", "output_path", "start_jd_utc", "duration_s", "step_s", "distance_threshold_km"),
        executes=True,
        api="sim.scale.run_ogp_propagation+sim.scale.run_pair_screening",
    ),
)

_CONTRACT_BY_ID = {contract.tool_id: contract for contract in CONTRACTS}


def _as_finite(value: Any, *, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be finite.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite.")
    return result


def _unique_json_pairs(pairs: list[tuple[str, Any]], *, field: str) -> dict[str, Any]:
    """Reject duplicate object names before a product reaches a Scale owner."""

    parsed: dict[str, Any] = {}
    for key, item in pairs:
        if key in parsed:
            raise ValueError(f"{field} contains duplicate JSON field {key!r}.")
        parsed[key] = item
    return parsed


def _caller_file_limit(arguments: Mapping[str, Any], *, default: int) -> int:
    raw = arguments.get("max_file_bytes", default)
    if isinstance(raw, bool):
        raise ValueError("max_file_bytes must be a positive integer.")
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("max_file_bytes must be a positive integer.") from exc
    if value <= 0:
        raise ValueError("max_file_bytes must be a positive integer.")
    return min(value, int(default))


def _read_sources(handler: Any, values: Any, *, maximum: int, total: int) -> tuple[list[tuple[Path, bytes]], int]:
    if values is None:
        return [], total
    if not isinstance(values, (list, tuple)):
        raise ValueError("source paths must be arrays of authorized files.")
    out: list[tuple[Path, bytes]] = []
    seen: set[Path] = set()
    for value in values:
        logical, payload = handler.path_policy.read_authorized_bytes(str(value), maximum=maximum)
        if logical in seen:
            raise ValueError(f"Duplicate source path is not allowed: {logical.name}.")
        seen.add(logical)
        total += len(payload)
        if total > _MAX_SOURCE_TOTAL_BYTES:
            raise ValueError("Authorized catalog inputs exceed the aggregate byte budget.")
        out.append((logical, payload))
    return out, total


def _store_limits(store_path: Path, *, maximum_bytes: int, max_objects: int = _MAX_CATALOG_OBJECTS) -> dict[str, Any]:
    if not store_path.is_file():
        raise FileNotFoundError(f"Scale store does not exist: {store_path}")
    size = int(store_path.stat().st_size)
    if size > maximum_bytes:
        raise ValueError("Scale store exceeds the bounded SQLite byte budget.")
    summary = summarize_store(store_path)
    if summary.catalog_object_count > max_objects:
        raise ValueError("Scale store exceeds the bounded catalog-object budget.")
    row_count = sum(int(value) for value in summary.table_counts.values())
    if row_count > _MAX_CATALOG_ROWS:
        raise ValueError("Scale store exceeds the bounded row budget.")
    return {
        "summary": summary,
        "size_bytes": size,
        "row_count": row_count,
    }


def _copy_bounded(source: Path, destination: Path, *, maximum: int) -> None:
    size = int(source.stat().st_size)
    if size > maximum:
        raise ValueError("Generated Scale store exceeds the bounded output byte budget.")
    with source.open("rb") as reader, destination.open("wb") as writer:
        remaining = size
        while remaining:
            chunk = reader.read(min(1024 * 1024, remaining))
            if not chunk:
                raise OSError("Generated Scale store changed while it was being staged.")
            writer.write(chunk)
            remaining -= len(chunk)
        writer.flush()


def _summary_payload(summary: Any, *, size_bytes: int, row_count: int) -> dict[str, Any]:
    return {
        "schema_version": str(summary.schema_version),
        "table_counts": dict(summary.table_counts),
        "catalog_object_ids": list(summary.catalog_object_ids),
        "current_object_ids": list(summary.current_object_ids),
        "catalog_object_count": int(summary.catalog_object_count),
        "current_object_state_count": int(summary.current_object_state_count),
        "conjunction_candidate_count": int(summary.conjunction_candidate_count),
        "open_invalidation_count": int(summary.open_invalidation_count),
        "size_bytes": int(size_bytes),
        "row_count": int(row_count),
    }


def _source_digest(logical: Path, payload: bytes) -> dict[str, Any]:
    return {"path": str(logical), "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}


def _seal_ogp_dependencies(
    handler: Any,
    logical: Path,
    payload: bytes,
    destination_root: Path,
    *,
    maximum: int,
    total: int,
) -> tuple[list[dict[str, Any]], int]:
    """Copy the product's declared source artifacts beside its sealed JSON.

    Accepted OGP envelopes bind validation to their source report.  A product
    snapshot is therefore not self-contained unless those declared relative
    artifacts are sealed too.  We intentionally support only normalized,
    product-relative files; an absolute or escaping dependency is rejected at
    the MCP boundary instead of being silently ignored.
    """

    try:
        document = json.loads(
            payload.decode("utf-8"),
            parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)),
            object_pairs_hook=lambda pairs: _unique_json_pairs(pairs, field="OGP product source"),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("OGP product source must contain finite UTF-8 JSON.") from exc
    if not isinstance(document, dict):
        raise ValueError("OGP product source must contain a JSON object.")
    provenance = document.get("provenance")
    if not isinstance(provenance, dict):
        return [], total
    artifacts = provenance.get("source_artifacts", []) or []
    if not isinstance(artifacts, list) or len(artifacts) > 32:
        raise ValueError("OGP product declares too many source artifacts.")
    records: list[dict[str, Any]] = []
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("OGP source artifact declarations must be objects.")
        raw_path = str(artifact.get("path", "")).strip()
        relative = Path(raw_path)
        if (
            not raw_path
            or relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise ValueError("OGP source artifact paths must be normalized product-relative files.")
        dependency = handler.path_policy.resolve_read_child(
            logical.parent,
            *relative.parts,
            kind="file",
        )
        dependency_logical, dependency_bytes = handler.path_policy.read_authorized_bytes(
            dependency,
            maximum=maximum,
        )
        total += len(dependency_bytes)
        if total > _MAX_SOURCE_TOTAL_BYTES:
            raise ValueError("Authorized catalog inputs exceed the aggregate byte budget.")
        target = destination_root.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(dependency_bytes)
        records.append(_source_digest(dependency_logical, dependency_bytes))
    return records, total


def _create_catalog(handler: Any, arguments: Mapping[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    check = cancellation_callback(cancel_event)
    limit = _caller_file_limit(arguments, default=_MAX_SOURCE_FILE_BYTES)
    tle_sources, total = _read_sources(handler, arguments.get("tle_paths", []), maximum=limit, total=0)
    ogp_sources, total = _read_sources(handler, arguments.get("ogp_product_paths", []), maximum=limit, total=total)
    if {path for path, _payload in tle_sources}.intersection(path for path, _payload in ogp_sources):
        raise ValueError("A source path cannot be supplied as both TLE and OGP input.")
    if not tle_sources and not ogp_sources:
        raise ValueError("At least one TLE or OGP product source is required.")
    if len(tle_sources) + len(ogp_sources) > _MAX_SOURCE_FILES:
        raise ValueError("Catalog inputs exceed the source-file count budget.")
    prefix = str(arguments.get("object_id_prefix", "norad") or "norad").strip()
    if not _SAFE_PREFIX.fullmatch(prefix):
        raise ValueError("object_id_prefix contains unsupported characters.")
    source_label = str(arguments.get("source_label", "") or "").strip()
    output = handler.path_policy.resolve_write(arguments["output_path"])
    source_records = [{"kind": "tle", **_source_digest(path, payload)} for path, payload in tle_sources]

    with tempfile.TemporaryDirectory(prefix="oel-mcp-scale-catalog-") as temporary:
        scratch = Path(temporary)
        store = scratch / "catalog.sqlite"
        from sim.scale.store import initialize_store

        initialize_store(store, description="MCP-staged OEL Scale catalog")
        tle_results: list[dict[str, Any]] = []
        ogp_results: list[dict[str, Any]] = []
        for index, (logical, payload) in enumerate(tle_sources):
            check()
            source = scratch / f"tle-{index:04d}.tle"
            source.write_bytes(payload)
            tle_results.append(
                ingest_tle_file(
                    source,
                    store_path=store,
                    source_label=source_label or logical.stem,
                    object_id_prefix=prefix,
                    require_checksum=bool(arguments.get("require_checksum", False)),
                )
            )
            if progress:
                progress(index + 1, len(tle_sources) + len(ogp_sources), "Ingested an authorized TLE source.")
        for index, (logical, payload) in enumerate(ogp_sources):
            check()
            source = scratch / f"ogp-{index:04d}.json"
            source.write_bytes(payload)
            dependencies, total = _seal_ogp_dependencies(
                handler,
                logical,
                payload,
                scratch,
                maximum=limit,
                total=total,
            )
            source_records.append(
                {
                    "kind": "ogp_mean_element_product",
                    **_source_digest(logical, payload),
                    "dependencies": dependencies,
                }
            )
            ogp_results.append(ingest_ogp_mean_element_product(source, store_path=store))
            if progress:
                progress(len(tle_sources) + index + 1, len(tle_sources) + len(ogp_sources), "Ingested an accepted OGP product.")

        limits = _store_limits(store, maximum_bytes=_MAX_STORE_BYTES)
        summary = limits["summary"]
        records_seen = sum(int(item.get("records_seen", 0) or 0) for item in tle_results)
        if records_seen > _MAX_CATALOG_OBJECTS or summary.catalog_object_count > _MAX_CATALOG_OBJECTS:
            raise ValueError("Catalog inputs exceed the bounded object budget.")
        check()
        with secure_staged_file(
            handler.path_policy,
            output,
            active_opid=getattr(handler, "active_operation_id", None),
        ) as (_transaction, staged):
            _copy_bounded(store, staged, maximum=_MAX_STORE_BYTES)
        if progress:
            progress(1, 1, "Published the new bounded Scale catalog.")
        return {
            "status": "completed",
            "store_path": str(output),
            "source_count": len(source_records),
            "source_bytes": total,
            "sources": source_records,
            "tle_ingests": [
                {
                    key: value
                    for key, value in result.items()
                    if key in {"status", "source_label", "source_digest", "records_seen", "objects_created", "tle_records_inserted", "od_solutions_inserted", "current_states_updated", "invalidations_inserted"}
                }
                for result in tle_results
            ],
            "ogp_ingests": [
                {
                    key: value
                    for key, value in result.items()
                    if key in {"status", "object_id", "source_product_id", "source_product_sha256", "reference_epoch_jd_utc", "od_solution_id", "od_solutions_inserted", "current_states_updated", "invalidations_inserted", "tle_text_generated"}
                }
                for result in ogp_results
            ],
            "summary": _summary_payload(summary, size_bytes=limits["size_bytes"], row_count=limits["row_count"]),
            "execution_occurred": False,
            "non_claims": [
                "Catalog creation normalized already-acquired inputs; it did not fetch provider data.",
                "No propagation or conjunction screening was performed.",
                "A current catalog is not an operational or collision-safety claim.",
            ],
        }


def _verify_sqlite(path: Path) -> None:
    try:
        with sqlite3.connect(path) as conn:
            result = conn.execute("PRAGMA quick_check").fetchone()
    except sqlite3.Error as exc:
        raise ValueError("Scale store is not a readable SQLite database.") from exc
    if not result or str(result[0]).lower() != "ok":
        raise ValueError("Scale store failed the SQLite integrity check.")


def _run_scale_owner_subprocess(
    config_path: Path,
    command: str,
    *,
    cancel_event: Event | None,
    deadline: float,
) -> dict[str, Any]:
    """Run one public Scale owner in a fresh process and return its summary.

    The Scale planner's portable fallback includes ``RUSAGE_CHILDREN`` when
    checking memory.  Running both owner phases in a fresh process keeps an
    unrelated MCP/test process's lifetime child peak from consuming this
    operation's bounded 1 GiB planner budget.  The owner still receives the
    original planner limits from ``config_path``; this helper only isolates
    accounting and bounds wall time/cancellation at the MCP boundary.
    """

    check = cancellation_callback(cancel_event)
    process: subprocess.Popen[str] | None = None
    stdout = ""
    stderr = ""
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "sim.scale", command, str(config_path), "--json"],
            # Resolve the same checked-out/exported OEL package as the MCP
            # owner even when the hosting client launched from another cwd.
            cwd=Path(__file__).resolve().parents[2],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        while True:
            check()
            remaining = float(deadline) - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError("Scale screening exceeded the bounded MCP runtime budget.")
            try:
                stdout, stderr = process.communicate(timeout=min(0.2, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
        if len(stdout) > 2 * 1024 * 1024 or len(stderr) > 2 * 1024 * 1024:
            raise ValueError("Scale owner returned an oversized process response.")
        if process.returncode != 0:
            detail = (stderr.strip() or stdout.strip())[-4_000:]
            raise RuntimeError(
                f"Scale {command} owner failed with exit code {process.returncode}"
                + (f": {detail}" if detail else ".")
            )
        try:
            payload = json.loads(stdout)
        except (TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Scale {command} owner returned invalid JSON.") from exc
        if not isinstance(payload, dict):
            raise RuntimeError(f"Scale {command} owner returned a non-object JSON payload.")
        if str(payload.get("status")) != "completed":
            raise RuntimeError(f"Scale {command} owner did not complete.")
        return payload
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1.0)


def _screen_catalog(handler: Any, arguments: Mapping[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    check = cancellation_callback(cancel_event)
    maximum = _caller_file_limit(arguments, default=_MAX_STORE_BYTES)
    source_path, source_bytes = handler.path_policy.read_authorized_bytes(arguments["store_path"], maximum=maximum)
    if not source_bytes:
        raise ValueError("Scale store is empty.")
    start = _as_finite(arguments["start_jd_utc"], field="start_jd_utc")
    duration = _as_finite(arguments["duration_s"], field="duration_s")
    step = _as_finite(arguments["step_s"], field="step_s")
    threshold = _as_finite(arguments["distance_threshold_km"], field="distance_threshold_km")
    if duration <= 0.0 or duration > _MAX_SCREEN_DURATION_S:
        raise ValueError("duration_s exceeds the bounded civilian-screening horizon.")
    if step < _MIN_SCREEN_STEP_S:
        raise ValueError("step_s is below the bounded civilian-screening cadence.")
    # The single propagation window is sampled after conversion to Julian
    # dates. Reuse the owner's cadence tolerance for budgets and evidence.
    sample_count = sample_count_for_window(
        start_jd_utc=start, end_jd_utc=start + duration / 86400.0, step_s=step
    )
    if sample_count > _MAX_SCREEN_SAMPLES_PER_OBJECT:
        raise ValueError("duration_s and step_s exceed the per-object sample budget.")
    if threshold <= 0.0 or threshold > 100_000.0:
        raise ValueError("distance_threshold_km is outside the bounded screening range.")
    raw_ids = arguments.get("object_ids", []) or []
    if not isinstance(raw_ids, (list, tuple)) or len(raw_ids) > _MAX_SCREEN_OBJECTS:
        raise ValueError("object_ids exceeds the bounded object-selection budget.")
    if any(not isinstance(item, str) or not item.strip() for item in raw_ids):
        raise ValueError("object_ids must be nonblank strings.")
    object_ids = tuple(item.strip() for item in raw_ids)
    if len(set(object_ids)) != len(object_ids):
        raise ValueError("object_ids must be unique.")
    output = handler.path_policy.resolve_write(arguments["output_path"])
    with tempfile.TemporaryDirectory(prefix="oel-mcp-scale-screen-") as temporary:
        scratch = Path(temporary)
        store = scratch / "catalog.sqlite"
        store.write_bytes(source_bytes)
        _verify_sqlite(store)
        before = _store_limits(store, maximum_bytes=maximum, max_objects=_MAX_SCREEN_OBJECTS)
        summary = before["summary"]
        if set(object_ids) - set(summary.current_object_ids):
            raise ValueError("Some requested object_ids have no current state in this Scale store.")
        selected_count = len(object_ids) or int(summary.current_object_state_count)
        if selected_count <= 0:
            raise ValueError("Scale store has no current OGP/TLE states to screen.")
        if selected_count > _MAX_SCREEN_OBJECTS:
            raise ValueError("Scale store exceeds the bounded screening object budget.")
        if selected_count * sample_count > _MAX_SCREEN_SAMPLES:
            raise ValueError("The requested screen exceeds the aggregate sample budget.")
        if int(summary.table_counts.get("propagation_products", 0)) > _MAX_SCREEN_PRODUCTS:
            raise ValueError("Scale store exceeds the bounded propagation-product budget.")
        config = {
            "name": "mcp_bounded_civilian_scale_screen",
            "description": "MCP-bounded passive OGP catalog screen",
            "scale_catalog": {
                "mode": "run",
                "store": {"backend": "sqlite", "path": str(store)},
                "selection": {
                    "current_state_policy": "latest_ogp_od_or_tle",
                    "object_filter": ({"object_ids": list(object_ids)} if object_ids else {}),
                },
                "propagation": {
                    "model": "ogp",
                    "backend": "scalar",
                    "output_frame": "teme",
                    "start_jd_utc": start,
                    "duration_s": duration,
                    "step_s": step,
                    "chunk_duration_s": duration,
                },
                "screening": {
                    "mode": "sampled_distance",
                    "distance_threshold_km": threshold,
                    "promotion_limit": _MAX_SCREEN_OBJECTS * (_MAX_SCREEN_OBJECTS - 1) // 2,
                    "numeric_backend": "python",
                },
                "onp_handoff": {"enabled": False, "output_dir": str(scratch / "onp")},
                "planner": {
                    "max_runtime_s": _MAX_SCREEN_RUNTIME_S,
                    "max_memory_mb": _MAX_SCREEN_MEMORY_MB,
                    "max_storage_mb": _MAX_SCREEN_STORAGE_MB,
                },
            },
        }
        config_path = scratch / "screen.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        check()
        deadline = time.monotonic() + _MAX_SCREEN_RUNTIME_S
        propagation = _run_scale_owner_subprocess(
            config_path,
            "propagate-ogp",
            cancel_event=cancel_event,
            deadline=deadline,
        )
        if propagation.get("selected_object_count") != selected_count or propagation.get("products_seen") != selected_count:
            raise ValueError("Scale propagation did not cover all selected objects.")
        if progress:
            progress(1, 2, "Completed bounded passive OGP propagation.")
        check()
        screening = _run_scale_owner_subprocess(
            config_path,
            "screen-pairs",
            cancel_event=cancel_event,
            deadline=deadline,
        )
        if screening.get("propagation_products_seen") != selected_count:
            raise ValueError("Scale screening did not cover all selected propagation products.")
        limits = _store_limits(store, maximum_bytes=_MAX_STORE_BYTES, max_objects=_MAX_SCREEN_OBJECTS)
        table_counts = dict(limits["summary"].table_counts)
        if int(table_counts.get("propagation_products", 0)) > _MAX_SCREEN_PRODUCTS:
            raise ValueError("Screen output exceeds the propagation-product row budget.")
        if int(table_counts.get("propagation_samples", 0)) > _MAX_SCREEN_SAMPLES:
            raise ValueError("Screen output exceeds the propagation-sample row budget.")
        check()
        with secure_staged_file(
            handler.path_policy,
            output,
            active_opid=getattr(handler, "active_operation_id", None),
        ) as (_transaction, staged):
            _copy_bounded(store, staged, maximum=_MAX_STORE_BYTES)
        if progress:
            progress(2, 2, "Published bounded civilian conjunction-screening evidence.")
        return {
            "status": "completed",
            "store_path": str(output),
            "source_store_path": str(source_path),
            "source_store_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "source_store_bytes": len(source_bytes),
            "parameters": {
                "start_jd_utc": start,
                "duration_s": duration,
                "step_s": step,
                "sample_count_per_object": sample_count,
                "distance_threshold_km": threshold,
                "object_ids": list(object_ids),
            },
            "propagation": {
                key: propagation[key]
                for key in ("selected_object_count", "products_seen", "products_inserted", "samples_inserted", "propagator_family", "propagator_name")
                if key in propagation
            },
            "screening": {
                key: screening[key]
                for key in ("propagation_products_seen", "pair_windows_seen", "pair_windows_inserted", "candidate_promotions_seen", "candidate_promotions_inserted", "screening_mode", "distance_threshold_km", "promotion_limit", "candidate_discovery")
                if key in screening
            },
            "summary": _summary_payload(limits["summary"], size_bytes=limits["size_bytes"], row_count=limits["row_count"]),
            "execution_occurred": True,
            "civilian_safety_scope": "sampled_distance_screening",
            "non_claims": [
                "This is sampled-distance screening at configured epochs, not continuous collision probability.",
                "No interpolation, covariance, nonlinear probability, maneuver recommendation, or operational authority was generated.",
                "Screening evidence is only as current and representative as the supplied offline catalog.",
            ],
        }


def dispatch(
    self: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Event | None = None,
    progress: Any | None = None,
) -> dict[str, Any] | None:
    """Dispatch the Scale family, returning ``None`` for unrelated contracts."""

    if contract.tool_id not in _CONTRACT_BY_ID:
        return None

    def operation() -> dict[str, Any]:
        if contract.tool_id == "oel.create_scale_catalog.v1":
            return _create_catalog(self, arguments, cancel_event=cancel_event, progress=progress)
        if contract.tool_id == "oel.screen_scale_catalog.v1":
            return _screen_catalog(self, arguments, cancel_event=cancel_event, progress=progress)
        raise ValueError(f"Unknown Scale MCP tool: {contract.tool_id}")

    return self._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda result: str(result.get("status", "completed")),
        evidence=lambda result: {
            "complete": str(result.get("status")) == "completed",
            "empty": False,
            "truncated": False,
        },
    )


__all__ = ["CONTRACTS", "dispatch"]
