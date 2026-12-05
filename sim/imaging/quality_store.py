"""Immutable review products for quality-qualified imaging intervals.

The ordinary imaging review store records individual collection opportunities.
This module stores the answer to a second, derived question: which intervals
meet a declared quality requirement, and what gaps can be established from
those intervals?  The product is intentionally a sibling artifact.  It never
modifies the source trajectory or the parent imaging product.

Only target summaries are read for a map request.  The complete reducer result
and interval witnesses are read when a caller asks for one exact target.
Products are content-bound and published by atomic directory replacement.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
from collections.abc import Iterable, Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

from sim.imaging.store import _read_legacy_product_file, _read_only_authorizer
from sim.security.input_reads import (
    SecureReadError,
    SecureReadRoot,
    secure_read_primitives_available,
    sqlite_connection_from_snapshot,
    sqlite_snapshot_bytes,
)

QUALITY_REVIEW_CONTRACT = "oel.imaging-quality-intervals.v1"
QUALITY_SCHEMA_VERSION = 1
QUALITY_MANIFEST_NAME = "quality_manifest.json"
QUALITY_DATABASE_NAME = "quality_review.sqlite"
QUALITY_MAX_MANIFEST_BYTES = 5_000_000
QUALITY_MAX_DATABASE_BYTES = 1_000_000_000
QUALITY_MAX_RESULT_BYTES = 20_000_000
QUALITY_MAX_TARGETS = 5_000_000


class QualityStoreError(ValueError):
    """Raised when a quality product is invalid, incomplete, or mismatched."""


def _json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise QualityStoreError("Quality product contains a value that is not JSON-safe.") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _sha256_file(path: Path, *, max_bytes: int) -> str:
    """Hash a bounded file without materializing the database in memory."""

    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise QualityStoreError(f"Quality database exceeds its bounded {max_bytes}-byte limit.")
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise QualityStoreError(f"{name} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise QualityStoreError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise QualityStoreError(f"{name} must be finite.")
    return result


def _optional_finite(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _finite(value, name)


def _text(value: Any, name: str, *, required: bool = True) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise QualityStoreError(f"{name} must be a non-empty string.")
    return value.strip()


def _digest_text(value: Any, name: str, *, required: bool = False) -> str | None:
    text = _text(value, name, required=required)
    if text is None:
        return None
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise QualityStoreError(f"{name} must be a lowercase SHA-256 digest.")
    return text


def _normalise_longitude(value: Any, *, allow_legacy_wrap: bool = False) -> float:
    longitude = _finite(value, "longitude_deg")
    # Quality products are literal point products, not spatial-nearest
    # lookups. Preserve the declared WGS84 longitude bit-for-bit (including
    # the distinct -180 and +180 endpoints) and reject values outside the
    # public coordinate contract. Legacy products that explicitly declare a
    # wrapped coordinate rule can be migrated before writing a new product.
    if not -180.0 <= longitude <= 180.0:
        if allow_legacy_wrap:
            return (longitude + 180.0) % 360.0 - 180.0
        raise QualityStoreError("longitude_deg must lie within [-180, 180].")
    return longitude


def _normalise_cell_index(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise QualityStoreError("cell_index must be a non-negative integer.")
    try:
        index = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise QualityStoreError("cell_index must be a non-negative integer.") from exc
    if index != value or index < 0:
        raise QualityStoreError("cell_index must be a non-negative integer.")
    return index


def _target_coordinates(target: Mapping[str, Any], index: int) -> tuple[float, float, float, int | None]:
    if not isinstance(target, Mapping):
        raise QualityStoreError(f"targets[{index}] must be a mapping.")
    latitude = _finite(target.get("latitude_deg"), f"targets[{index}].latitude_deg")
    if not -90.0 <= latitude <= 90.0:
        raise QualityStoreError(f"targets[{index}].latitude_deg must lie within [-90, 90].")
    longitude = _normalise_longitude(target.get("longitude_deg"))
    altitude = _finite(target.get("altitude_km", target.get("point_height_km", 0.0)), f"targets[{index}].altitude_km")
    cell_index = _normalise_cell_index(target.get("cell_index"))
    return latitude, longitude, altitude, cell_index


def _interval_values(result: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    value = result.get(key, ())
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or isinstance(value, (str, bytes)):
        raise QualityStoreError(f"result.{key} must be a sequence of interval mappings.")
    values: list[Mapping[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise QualityStoreError(f"result.{key}[{index}] must be a mapping.")
        values.append(item)
    return values


def _normalise_interval(item: Mapping[str, Any], *, kind: str, index: int) -> dict[str, Any]:
    start = _finite(item.get("start_s"), f"{kind}[{index}].start_s")
    end = _finite(item.get("end_s"), f"{kind}[{index}].end_s")
    if end < start:
        raise QualityStoreError(f"{kind}[{index}] has end_s before start_s.")
    if end == start:
        raise QualityStoreError(f"{kind}[{index}] must have positive duration.")
    duration = _optional_finite(item.get("duration_s"), f"{kind}[{index}].duration_s")
    if duration is None:
        duration = end - start
    if duration < 0.0 or not math.isclose(duration, end - start, rel_tol=1.0e-9, abs_tol=1.0e-9):
        raise QualityStoreError(f"{kind}[{index}].duration_s must match end_s - start_s.")
    evidence = item.get("evidence", item.get("witnesses", {}))
    reason = item.get("reason", item.get("reason_code"))
    status = str(item.get("status", kind)).strip() or kind
    # Retain the original interval record inside the evidence ledger.  This
    # keeps supporting collection IDs and threshold values available without
    # making the map path read this JSON column.
    raw = json.loads(_json(dict(item)))
    return {
        "kind": kind,
        "interval_index": int(index),
        "start_s": start,
        "end_s": end,
        "duration_s": duration,
        "status": status,
        "reason_json": _json(reason) if reason is not None else None,
        "evidence_json": _json(evidence),
        "interval_json": _json(raw),
    }


def _witness_id(value: Any) -> str | None:
    """Return a compact stable identifier from a reducer witness.

    Reducer evidence is intentionally extensible: an observation may identify
    itself as an acquisition, collection, candidate, or ordinary record.  The
    map path stores only this identifier; the exact-target path still returns
    the complete witness object from ``result_json`` and ``interval_json``.
    """

    if value is None:
        return None
    if isinstance(value, Mapping):
        for key in (
            "observation_id",
            "acquisition_id",
            "collection_id",
            "candidate_id",
            "record_id",
            "point_product_id",
            "witness_id",
            "id",
        ):
            candidate = value.get(key)
            if candidate is not None and not isinstance(candidate, (Mapping, list, tuple)):
                text = str(candidate).strip()
                if text:
                    return text
        for key in (
            "start_witness",
            "end_witness",
            "evidence",
            "witness",
            "record",
            "observation",
        ):
            if key in value:
                identifier = _witness_id(value[key])
                if identifier is not None:
                    return identifier
        return None
    if isinstance(value, (list, tuple)):
        for item in value:
            identifier = _witness_id(item)
            if identifier is not None:
                return identifier
        return None
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        text = str(value).strip()
        return text or None
    return None


def _maximum_gap_witness_ids(maximum: Mapping[str, Any] | None) -> tuple[str | None, str | None]:
    """Extract the left/right bounding opportunities from a maximum gap."""

    if maximum is None:
        return None, None
    before = maximum.get("start_witness")
    after = maximum.get("end_witness")
    before_span = maximum.get("before")
    after_span = maximum.get("after")
    if before is None and isinstance(before_span, Mapping):
        before = before_span.get("end_witness", before_span.get("evidence"))
    if after is None and isinstance(after_span, Mapping):
        after = after_span.get("start_witness", after_span.get("evidence"))
    return _witness_id(before), _witness_id(after)


def _result_summary(result: Mapping[str, Any], qualifying: list[dict[str, Any]], unknown: list[dict[str, Any]]) -> dict[str, Any]:
    maximum = result.get("maximum_gap")
    maximum = maximum if isinstance(maximum, Mapping) else None
    verified_gap = result.get("longest_verified_gap")
    verified_gap = verified_gap if isinstance(verified_gap, Mapping) else None
    direct_max_gap = _optional_finite(result.get("max_gap_s"), "result.max_gap_s")
    max_gap = direct_max_gap if maximum is not None else None
    if max_gap is None and maximum is not None:
        max_gap = _optional_finite(maximum.get("duration_s"), "result.maximum_gap.duration_s")
    longest_verified = _optional_finite(result.get("longest_verified_gap_s"), "result.longest_verified_gap_s")
    if longest_verified is None and verified_gap is not None:
        longest_verified = _optional_finite(verified_gap.get("duration_s"), "result.longest_verified_gap.duration_s")
    witness_gap = maximum or verified_gap
    longest_start = None if witness_gap is None else _optional_finite(witness_gap.get("start_s"), "result.gap.start_s")
    longest_end = None if witness_gap is None else _optional_finite(witness_gap.get("end_s"), "result.gap.end_s")
    maximum_before_id, maximum_after_id = _maximum_gap_witness_ids(maximum)
    boundary = result.get("boundary_gaps")
    boundary = boundary if isinstance(boundary, Mapping) else {}
    leading_record = boundary.get("leading") if isinstance(boundary.get("leading"), Mapping) else None
    trailing_record = boundary.get("trailing") if isinstance(boundary.get("trailing"), Mapping) else None
    leading = _optional_finite(
        result.get("leading_gap_s", None if leading_record is None else leading_record.get("duration_s")),
        "result.leading_gap_s",
    )
    trailing = _optional_finite(
        result.get("trailing_gap_s", None if trailing_record is None else trailing_record.get("duration_s")),
        "result.trailing_gap_s",
    )
    basis = result.get("evidence_basis")
    search = result.get("search") if isinstance(result.get("search"), Mapping) else {}
    if basis is None:
        basis = search.get("evidence_basis")
    estimated_max_gap = _optional_finite(
        search.get("estimated_max_gap_s", result.get("estimated_max_gap_s")),
        "result.search.estimated_max_gap_s",
    )
    search_cadence = _optional_finite(
        search.get("cadence_s", search.get("candidate_cadence_s")),
        "result.search.cadence_s",
    )
    search_tolerance = _optional_finite(
        search.get("tolerance_s", search.get("transition_tolerance_s")),
        "result.search.tolerance_s",
    )
    # Candidate-window searches retain a cadence approximation even when the
    # reducer can establish a gap between the returned collection windows.
    # Keep that distinction in the compact target summary so map consumers do
    # not mistake a sampled upper bound for a fully verified value.
    cadence = search.get("cadence_approximation")
    if isinstance(cadence, Mapping) and cadence.get("verified") is False:
        basis = {
            "kind": "sampled_upper_bound",
            "method": basis,
            "cadence_s": cadence.get("cadence_s"),
            "sampling_verified": False,
        }
    result_status = str(result.get("status", "complete" if qualifying else "no_qualifying_interval"))
    search_partial = bool(
        search.get("partial")
        or search.get("native_partial")
        or search.get("budget_truncated")
    )
    explicit_completeness = result.get("completeness_disposition", result.get("completeness"))
    if explicit_completeness is not None:
        completeness = str(explicit_completeness)
    elif search_partial or unknown or result_status in {"partial", "undetermined"}:
        completeness = "partial"
    elif result_status in {"no_qualifying_look", "no_qualifying_interval"} and not qualifying:
        completeness = "complete_no_qualifying_look"
    else:
        completeness = "complete"
    if max_gap is not None:
        default_max_status = "established"
    elif result_status == "no_evidence":
        default_max_status = "no_evidence"
    elif not qualifying and not unknown:
        default_max_status = "no_qualifying_look"
    elif len(qualifying) < 2 and not unknown:
        default_max_status = "no_two_qualifying_looks"
    else:
        default_max_status = "undetermined"
    max_status = str(result.get("maximum_gap_status", default_max_status))
    return {
        "status": result_status,
        "completeness_disposition": completeness,
        "maximum_gap_status": max_status,
        "max_gap_s": max_gap,
        "verified_max_gap_s": max_gap,
        "estimated_max_gap_s": estimated_max_gap,
        "search": {
            "evidence_basis": search.get("evidence_basis"),
            "cadence_s": search_cadence,
            "tolerance_s": search_tolerance,
            "partial": bool(search.get("partial") or search.get("native_partial") or search.get("budget_truncated")),
        },
        "longest_verified_gap_s": longest_verified,
        "longest_gap_start_s": longest_start,
        "longest_gap_end_s": longest_end,
        "maximum_gap_before_id": maximum_before_id,
        "maximum_gap_after_id": maximum_after_id,
        # These aliases make the left/right semantics explicit to map
        # consumers while the before/after names remain stable in storage.
        "maximum_gap_left_witness_id": maximum_before_id,
        "maximum_gap_right_witness_id": maximum_after_id,
        "leading_gap_s": leading,
        "trailing_gap_s": trailing,
        "qualifying_duration_s": sum(item["duration_s"] for item in qualifying),
        "unknown_duration_s": sum(item["duration_s"] for item in unknown),
        "qualifying_count": len(qualifying),
        "unknown_count": len(unknown),
        "evidence_basis": basis if basis is not None else {},
    }


def _normalise_target(target: Mapping[str, Any], index: int, analysis_id: str) -> dict[str, Any]:
    latitude, longitude, altitude, cell_index = _target_coordinates(target, index)
    raw_result = target.get("result")
    result: Mapping[str, Any]
    if raw_result is None:
        result = {"status": "no_evidence", "completeness_disposition": "not_evaluated"}
    elif isinstance(raw_result, Mapping):
        result = raw_result
    else:
        raise QualityStoreError(f"targets[{index}].result must be a mapping or null.")
    result_json = _json(dict(result))
    if len(result_json.encode("utf-8")) > QUALITY_MAX_RESULT_BYTES:
        raise QualityStoreError(f"targets[{index}].result exceeds the {QUALITY_MAX_RESULT_BYTES}-byte limit.")
    qualifying = [_normalise_interval(item, kind="qualifying", index=i) for i, item in enumerate(_interval_values(result, "qualifying_intervals"))]
    if not qualifying and "qualifying" in result:
        qualifying = [_normalise_interval(item, kind="qualifying", index=i) for i, item in enumerate(_interval_values(result, "qualifying"))]
    unknown = [_normalise_interval(item, kind="unknown", index=i) for i, item in enumerate(_interval_values(result, "unknown_intervals"))]
    if not unknown and "unknown" in result:
        unknown = [_normalise_interval(item, kind="unknown", index=i) for i, item in enumerate(_interval_values(result, "unknown"))]
    summary = _result_summary(result, qualifying, unknown)
    target_key = {
        "analysis_id": analysis_id,
        "cell_index": cell_index,
        "latitude_deg": latitude,
        "longitude_deg": longitude,
        "altitude_km": altitude,
    }
    target_id = _digest(target_key)
    summary_json = _json(summary)
    return {
        "target_id": target_id,
        "analysis_id": analysis_id,
        "cell_index": cell_index,
        "point_lat_deg": latitude,
        "point_lon_deg": longitude,
        "point_height_km": altitude,
        **summary,
        "summary_json": summary_json,
        "result_json": result_json,
        "qualifying": qualifying,
        "unknown": unknown,
    }


def _normalise_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise QualityStoreError("metadata must be a mapping.")
    analysis_id = _text(metadata.get("analysis_id", metadata.get("analysis_identity")), "metadata.analysis_id")
    source_run_id = _text(metadata.get("source_run_id", metadata.get("run_id", "quality-source")), "metadata.source_run_id")
    request = metadata.get("request", metadata.get("analysis_request", {}))
    if not isinstance(request, Mapping):
        raise QualityStoreError("metadata.request must be a mapping.")
    result = json.loads(_json(dict(metadata)))
    result["analysis_id"] = analysis_id
    result["source_run_id"] = source_run_id
    result["request"] = json.loads(_json(dict(request)))
    result["source_database_sha256"] = _digest_text(result.get("source_database_sha256"), "metadata.source_database_sha256")
    result["source_config_sha256"] = _digest_text(result.get("source_config_sha256"), "metadata.source_config_sha256")
    for field in ("parent_manifest_sha256", "evidence_manifest_sha256", "analysis_identity"):
        if result.get(field) is not None:
            result[field] = _digest_text(result[field], f"metadata.{field}")
    result["model_version"] = str(result.get("model_version", "oel.imaging-quality-intervals.v1"))
    result["time_start_s"] = _optional_finite(result.get("time_start_s"), "metadata.time_start_s")
    result["time_end_s"] = _optional_finite(result.get("time_end_s"), "metadata.time_end_s")
    if result["time_start_s"] is not None and result["time_end_s"] is not None and result["time_end_s"] < result["time_start_s"]:
        raise QualityStoreError("metadata.time_end_s must be at or after metadata.time_start_s.")
    return result


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        PRAGMA foreign_keys = ON;
        CREATE TABLE quality_analysis (
            analysis_id TEXT PRIMARY KEY,
            source_run_id TEXT NOT NULL,
            source_database_sha256 TEXT,
            source_config_sha256 TEXT,
            model_version TEXT NOT NULL,
            request_json TEXT NOT NULL,
            request_sha256 TEXT NOT NULL,
            time_start_s REAL,
            time_end_s REAL,
            status TEXT NOT NULL,
            completeness_disposition TEXT NOT NULL,
            metadata_json TEXT NOT NULL
        );
        CREATE TABLE quality_targets (
            target_id TEXT PRIMARY KEY,
            analysis_id TEXT NOT NULL REFERENCES quality_analysis(analysis_id),
            cell_index INTEGER,
            point_lat_deg REAL NOT NULL,
            point_lon_deg REAL NOT NULL,
            point_height_km REAL NOT NULL,
            status TEXT NOT NULL,
            completeness_disposition TEXT NOT NULL,
            maximum_gap_status TEXT NOT NULL,
            maximum_gap_before_id TEXT,
            maximum_gap_after_id TEXT,
            evidence_basis_json TEXT NOT NULL,
            max_gap_s REAL,
            longest_verified_gap_s REAL,
            verified_max_gap_s REAL,
            estimated_max_gap_s REAL,
            longest_gap_start_s REAL,
            longest_gap_end_s REAL,
            leading_gap_s REAL,
            trailing_gap_s REAL,
            qualifying_duration_s REAL NOT NULL,
            unknown_duration_s REAL NOT NULL,
            qualifying_count INTEGER NOT NULL,
            unknown_count INTEGER NOT NULL,
            summary_json TEXT NOT NULL,
            UNIQUE(analysis_id, cell_index, point_lat_deg, point_lon_deg, point_height_km)
        );
        CREATE TABLE quality_target_results (
            target_id TEXT PRIMARY KEY REFERENCES quality_targets(target_id),
            result_json TEXT NOT NULL
        );
        CREATE TABLE quality_intervals (
            target_id TEXT NOT NULL REFERENCES quality_targets(target_id),
            kind TEXT NOT NULL,
            interval_index INTEGER NOT NULL,
            start_s REAL NOT NULL,
            end_s REAL NOT NULL,
            duration_s REAL NOT NULL,
            status TEXT NOT NULL,
            reason_json TEXT,
            evidence_json TEXT NOT NULL,
            interval_json TEXT NOT NULL,
            PRIMARY KEY(target_id, kind, interval_index)
        );
        CREATE INDEX quality_targets_cell ON quality_targets(analysis_id, cell_index);
        CREATE INDEX quality_targets_coordinate ON quality_targets(analysis_id, point_lat_deg, point_lon_deg, point_height_km);
        CREATE INDEX quality_intervals_target ON quality_intervals(target_id, kind, start_s, end_s);
        """
    )


def _manifest(metadata: Mapping[str, Any], *, database_sha256: str, product_content_sha256: str, counts: Mapping[str, int]) -> dict[str, Any]:
    unsigned = {
        "schema": QUALITY_REVIEW_CONTRACT,
        "schema_version": QUALITY_SCHEMA_VERSION,
        "analysis_id": metadata["analysis_id"],
        "source_run_id": metadata["source_run_id"],
        "source_database_sha256": metadata.get("source_database_sha256"),
        "source_config_sha256": metadata.get("source_config_sha256"),
        "parent_manifest_sha256": metadata.get("parent_manifest_sha256"),
        "evidence_manifest_sha256": metadata.get("evidence_manifest_sha256"),
        "analysis_identity": metadata.get("analysis_identity"),
        "request_sha256": _digest(metadata["request"]),
        "model_version": metadata["model_version"],
        "database_sha256": database_sha256,
        "product_content_sha256": product_content_sha256,
        "counts": dict(counts),
        "metadata": json.loads(_json(dict(metadata))),
    }
    manifest = {**unsigned, "manifest_sha256": _digest(unsigned)}
    if len(_json(manifest).encode("utf-8")) > QUALITY_MAX_MANIFEST_BYTES:
        raise QualityStoreError("Quality manifest exceeds its bounded publication limit.")
    return manifest


def _insert_target(connection: sqlite3.Connection, target: Mapping[str, Any], analysis_id: str) -> tuple[int, int]:
    columns = (
        "target_id", "analysis_id", "cell_index", "point_lat_deg", "point_lon_deg", "point_height_km", "status",
        "completeness_disposition", "maximum_gap_status", "maximum_gap_before_id", "maximum_gap_after_id", "evidence_basis_json", "max_gap_s", "longest_verified_gap_s", "verified_max_gap_s", "estimated_max_gap_s", "longest_gap_start_s",
        "longest_gap_end_s", "leading_gap_s", "trailing_gap_s", "qualifying_duration_s", "unknown_duration_s",
        "qualifying_count", "unknown_count", "summary_json",
    )
    connection.execute(
        f"INSERT INTO quality_targets ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
        tuple(_json(target["evidence_basis"]) if key == "evidence_basis_json" else target[key] for key in columns),
    )
    connection.execute("INSERT INTO quality_target_results(target_id,result_json) VALUES (?,?)", (target["target_id"], target["result_json"]))
    interval_count = 0
    for kind in ("qualifying", "unknown"):
        for interval in target[kind]:
            connection.execute(
                "INSERT INTO quality_intervals(target_id,kind,interval_index,start_s,end_s,duration_s,status,reason_json,evidence_json,interval_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    target["target_id"], interval["kind"], interval["interval_index"], interval["start_s"], interval["end_s"],
                    interval["duration_s"], interval["status"], interval["reason_json"], interval["evidence_json"], interval["interval_json"],
                ),
            )
            interval_count += 1
    return 1, interval_count


def write_quality_product(output_dir: str | Path, metadata: Mapping[str, Any], targets: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Stream interval summaries into one immutable, content-bound product."""
    normalized_metadata = _normalise_metadata(metadata)
    root = Path(output_dir).expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise QualityStoreError(f"Quality output is not a directory: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{root.name}.", dir=str(root.parent)))
    target_count = interval_count = 0
    digest = hashlib.sha256()
    digest.update(_json({"metadata": normalized_metadata}).encode("utf-8"))
    try:
        database = temporary / QUALITY_DATABASE_NAME
        with closing(sqlite3.connect(database)) as connection:
            _create_schema(connection)
            request_json = _json(normalized_metadata["request"])
            connection.execute(
                "INSERT INTO quality_analysis VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    normalized_metadata["analysis_id"], normalized_metadata["source_run_id"], normalized_metadata.get("source_database_sha256"),
                    normalized_metadata.get("source_config_sha256"), normalized_metadata["model_version"], request_json, _digest(normalized_metadata["request"]),
                    normalized_metadata.get("time_start_s"), normalized_metadata.get("time_end_s"), normalized_metadata.get("status", "complete"),
                    normalized_metadata.get("completeness_disposition", "complete"), _json(normalized_metadata),
                ),
            )
            seen_ids: set[str] = set()
            seen_cells: set[int] = set()
            for index, item in enumerate(targets):
                if index >= QUALITY_MAX_TARGETS:
                    raise QualityStoreError(f"Quality product exceeds the {QUALITY_MAX_TARGETS}-target limit.")
                target = _normalise_target(item, index, normalized_metadata["analysis_id"])
                if target["target_id"] in seen_ids:
                    raise QualityStoreError(f"Duplicate quality target at targets[{index}].")
                if target["cell_index"] is not None and target["cell_index"] in seen_cells:
                    raise QualityStoreError(f"Duplicate quality cell at targets[{index}].")
                seen_ids.add(target["target_id"])
                if target["cell_index"] is not None:
                    seen_cells.add(target["cell_index"])
                canonical = {
                    key: target[key] for key in (
                        "target_id", "cell_index", "point_lat_deg", "point_lon_deg", "point_height_km", "summary_json", "result_json",
                    )
                }
                digest.update(_json(canonical).encode("utf-8"))
                target_count += 1
                _, inserted_intervals = _insert_target(connection, target, normalized_metadata["analysis_id"])
                interval_count += inserted_intervals
                if target_count % 2048 == 0:
                    connection.commit()
            connection.commit()
            connection.execute("VACUUM")
        if database.stat().st_size > QUALITY_MAX_DATABASE_BYTES:
            raise QualityStoreError("Quality review database exceeds its bounded publication limit.")
        database_sha256 = _sha256_file(database, max_bytes=QUALITY_MAX_DATABASE_BYTES)
        manifest = _manifest(
            normalized_metadata,
            database_sha256=database_sha256,
            product_content_sha256=digest.hexdigest(),
            counts={"targets": target_count, "intervals": interval_count},
        )
        (temporary / QUALITY_MANIFEST_NAME).write_text(_json(manifest) + "\n", encoding="utf-8")
        if root.exists():
            existing = validate_quality_product(root)
            if existing.get("product_content_sha256") == manifest["product_content_sha256"]:
                shutil.rmtree(temporary)
                return existing
            raise QualityStoreError("Refusing to overwrite an existing quality product with a different identity.")
        try:
            os.replace(temporary, root)
        except OSError as exc:
            # Another writer may have published the same product between the
            # existence check and the replacement. Reconcile by validating
            # the winner. A different product remains a hard identity error.
            if root.exists() and root.is_dir() and not root.is_symlink():
                existing = validate_quality_product(root)
                if existing.get("product_content_sha256") == manifest["product_content_sha256"]:
                    return existing
                raise QualityStoreError("Concurrent quality products have different identities.") from exc
            raise
        return manifest
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _validate_snapshot_manifest(manifest_bytes: bytes, database_bytes: bytes) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise QualityStoreError("Quality manifest is not valid UTF-8 JSON.") from exc
    if not isinstance(manifest, Mapping) or manifest.get("schema") != QUALITY_REVIEW_CONTRACT:
        raise QualityStoreError("Quality manifest has an unsupported schema.")
    if manifest.get("schema_version") != QUALITY_SCHEMA_VERSION:
        raise QualityStoreError("Quality manifest has an unsupported schema version.")
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest.get("manifest_sha256") != _digest(unsigned):
        raise QualityStoreError("Quality manifest digest does not match its contents.")
    actual_db = hashlib.sha256(database_bytes).hexdigest()
    if actual_db != manifest.get("database_sha256"):
        raise QualityStoreError("Quality database digest does not match its manifest.")
    _verify_manifest_analysis_row(dict(manifest), database_bytes)
    return dict(manifest)


def _read_legacy_verified(path: str | Path) -> tuple[Path, dict[str, Any], bytes]:
    """Use the existing bounded pathname compatibility reader off POSIX."""

    root = Path(path).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    if root.is_symlink():
        raise QualityStoreError("Quality product directory must not be symbolic.")
    database = root / QUALITY_DATABASE_NAME
    manifest_path = root / QUALITY_MANIFEST_NAME
    try:
        manifest_bytes, _ = _read_legacy_product_file(manifest_path, maximum=QUALITY_MAX_MANIFEST_BYTES)
        database_bytes, _ = _read_legacy_product_file(database, maximum=QUALITY_MAX_DATABASE_BYTES)
        for sidecar in (
            database.with_name(f"{QUALITY_DATABASE_NAME}-wal"),
            database.with_name(f"{QUALITY_DATABASE_NAME}-shm"),
            database.with_name(f"{QUALITY_DATABASE_NAME}-journal"),
        ):
            if sidecar.exists() or sidecar.is_symlink():
                raise QualityStoreError(f"Quality review database has a live SQLite sidecar: {sidecar.name}")
    except QualityStoreError:
        raise
    except (OSError, ValueError) as exc:
        raise QualityStoreError("Quality product could not be read through the compatibility route.") from exc
    return root, _validate_snapshot_manifest(manifest_bytes, database_bytes), database_bytes


def _read_verified(path: str | Path) -> tuple[Path, dict[str, Any], bytes]:
    """Capture one descriptor-bound product snapshot and bind its metadata."""
    if not secure_read_primitives_available():
        return _read_legacy_verified(path)
    root = Path(path).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    if root.is_symlink():
        raise QualityStoreError("Quality product directory must not be symbolic.")
    try:
        reader = SecureReadRoot.open(root, approved_roots=(root.parent,))
    except (OSError, SecureReadError) as exc:
        raise QualityStoreError("Quality product directory is missing or symbolic.") from exc
    try:
        records: dict[str, dict[str, Any] | None] = {}
        for name, maximum in ((QUALITY_MANIFEST_NAME, QUALITY_MAX_MANIFEST_BYTES), (QUALITY_DATABASE_NAME, QUALITY_MAX_DATABASE_BYTES)):
            try:
                records[name] = dict(reader.file_record(name, max_bytes=maximum))
            except FileNotFoundError as exc:
                raise QualityStoreError(f"Quality product member is missing: {name}") from exc
        for sidecar in (f"{QUALITY_DATABASE_NAME}-wal", f"{QUALITY_DATABASE_NAME}-shm", f"{QUALITY_DATABASE_NAME}-journal"):
            try:
                records[sidecar] = dict(reader.file_record(sidecar, max_bytes=QUALITY_MAX_DATABASE_BYTES))
            except FileNotFoundError:
                records[sidecar] = None
            if records[sidecar] is not None:
                raise QualityStoreError(f"Quality review database has a live SQLite sidecar: {sidecar}")
        manifest_bytes = reader.read_bytes(QUALITY_MANIFEST_NAME, max_bytes=QUALITY_MAX_MANIFEST_BYTES)
        database_bytes = sqlite_snapshot_bytes(reader, QUALITY_DATABASE_NAME, max_bytes=QUALITY_MAX_DATABASE_BYTES)
        for name, maximum in ((QUALITY_MANIFEST_NAME, QUALITY_MAX_MANIFEST_BYTES), (QUALITY_DATABASE_NAME, QUALITY_MAX_DATABASE_BYTES)):
            if dict(reader.file_record(name, max_bytes=maximum)) != records[name]:
                raise QualityStoreError("Quality product changed while its protected snapshot was captured.")
    except (OSError, SecureReadError) as exc:
        raise QualityStoreError("Quality product could not be read as one stable snapshot.") from exc
    finally:
        reader.close()
    return root, _validate_snapshot_manifest(manifest_bytes, database_bytes), database_bytes


def _verify_manifest_analysis_row(manifest: Mapping[str, Any], database_bytes: bytes) -> None:
    """Bind every public analysis identity field to the captured DB snapshot."""
    connection = None
    try:
        connection = sqlite_connection_from_snapshot(database_bytes)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.set_authorizer(_read_only_authorizer)
        rows = connection.execute("SELECT * FROM quality_analysis LIMIT 2").fetchall()
    except (sqlite3.Error, MemoryError) as exc:
        raise QualityStoreError("Quality review database could not be inspected securely.") from exc
    finally:
        if connection is not None:
            connection.close()
    if len(rows) != 1:
        raise QualityStoreError("Quality product must contain exactly one analysis row.")
    row = rows[0]
    for key in ("analysis_id", "source_run_id", "source_database_sha256", "source_config_sha256", "request_sha256", "model_version"):
        if row[key] != manifest.get(key):
            raise QualityStoreError(f"Quality manifest and analysis identity disagree for {key}.")
    try:
        metadata = json.loads(row["metadata_json"])
        request = json.loads(row["request_json"])
    except (TypeError, ValueError) as exc:
        raise QualityStoreError("Quality analysis metadata is not valid JSON.") from exc
    if _json(metadata) != _json(manifest.get("metadata", {})):
        raise QualityStoreError("Quality manifest metadata disagrees with its analysis row.")
    for key in ("parent_manifest_sha256", "evidence_manifest_sha256", "analysis_identity"):
        if manifest.get(key) != metadata.get(key):
            raise QualityStoreError(f"Quality manifest and analysis metadata disagree for {key}.")
    if _digest(request) != row["request_sha256"] or row["request_sha256"] != manifest.get("request_sha256"):
        raise QualityStoreError("Quality request identity disagrees with its analysis row.")


def validate_quality_product(product_dir: str | Path) -> dict[str, Any]:
    """Validate file integrity and declared row counts without loading results."""
    root, manifest, database_bytes = _read_verified(product_dir)
    with closing(sqlite_connection_from_snapshot(database_bytes)) as connection:
        connection.execute("PRAGMA query_only = ON")
        connection.set_authorizer(_read_only_authorizer)
        connection.row_factory = sqlite3.Row
        try:
            analysis = connection.execute("SELECT analysis_id FROM quality_analysis LIMIT 2").fetchall()
            targets = int(connection.execute("SELECT COUNT(*) FROM quality_targets").fetchone()[0])
            intervals = int(connection.execute("SELECT COUNT(*) FROM quality_intervals").fetchone()[0])
        except sqlite3.Error as exc:
            raise QualityStoreError("Quality review database schema is invalid.") from exc
    if len(analysis) != 1 or analysis[0]["analysis_id"] != manifest.get("analysis_id"):
        raise QualityStoreError("Quality analysis identity does not match its manifest.")
    counts = manifest.get("counts", {})
    if counts.get("targets") != targets or counts.get("intervals") != intervals:
        raise QualityStoreError("Quality manifest counts do not match its database.")
    return manifest


def _row_summary(row: sqlite3.Row) -> dict[str, Any]:
    result = {key: row[key] for key in row.keys()}
    if "maximum_gap_before_id" in result:
        result["maximum_gap_left_witness_id"] = result["maximum_gap_before_id"]
    if "maximum_gap_after_id" in result:
        result["maximum_gap_right_witness_id"] = result["maximum_gap_after_id"]
    return result


def _quality_target_columns(connection: sqlite3.Connection) -> set[str]:
    """Discover target columns without PRAGMA (the read authorizer denies it)."""

    try:
        cursor = connection.execute("SELECT * FROM quality_targets LIMIT 0")
    except sqlite3.Error as exc:
        raise QualityStoreError("Quality review database schema is invalid.") from exc
    return {str(item[0]) for item in (cursor.description or ())}


def _map_target_rows(connection: sqlite3.Connection) -> list[sqlite3.Row]:
    """Project a map-compatible target row across early store schemas."""

    available = _quality_target_columns(connection)
    required = {
        "target_id",
        "cell_index",
        "point_lat_deg",
        "point_lon_deg",
        "point_height_km",
        "status",
        "completeness_disposition",
        "maximum_gap_status",
        "evidence_basis_json",
        "max_gap_s",
        "longest_verified_gap_s",
        "verified_max_gap_s",
        "longest_gap_start_s",
        "longest_gap_end_s",
        "leading_gap_s",
        "trailing_gap_s",
        "qualifying_duration_s",
        "unknown_duration_s",
        "qualifying_count",
        "unknown_count",
    }
    missing = sorted(required - available)
    if missing:
        raise QualityStoreError(f"Quality review database is missing target columns: {', '.join(missing)}")
    columns = [
        "target_id", "cell_index", "point_lat_deg", "point_lon_deg", "point_height_km", "status",
        "completeness_disposition", "maximum_gap_status", "maximum_gap_before_id", "maximum_gap_after_id",
        "evidence_basis_json", "max_gap_s", "longest_verified_gap_s", "verified_max_gap_s",
        "estimated_max_gap_s",
        "longest_gap_start_s", "longest_gap_end_s", "leading_gap_s", "trailing_gap_s",
        "qualifying_duration_s", "unknown_duration_s", "qualifying_count", "unknown_count",
        # Early products may only retain the JSON summary; using it here lets
        # the map expose the same compact fields without reading full results.
        "summary_json",
    ]
    projection = [column for column in columns if column in available]
    return connection.execute(
        f"SELECT {','.join(projection)} FROM quality_targets "
        "ORDER BY COALESCE(cell_index, 9223372036854775807),point_lat_deg,point_lon_deg,point_height_km"
    ).fetchall()


def query_quality_product(
    product_dir: str | Path,
    *,
    latitude_deg: float | None = None,
    longitude_deg: float | None = None,
    altitude_km: float = 0.0,
    cell_index: int | None = None,
) -> dict[str, Any]:
    """Read map summaries or one exact target from a quality product.

    Supplying no target selector returns summaries only.  Supplying a cell
    index or exact coordinates returns the full reducer result and interval
    witnesses for that target.  Coordinates never select the nearest target.
    """
    root, manifest, database_bytes = _read_verified(product_dir)
    if (latitude_deg is None) != (longitude_deg is None):
        raise QualityStoreError("latitude_deg and longitude_deg must be supplied together.")
    selected_cell = _normalise_cell_index(cell_index)
    selected_point = None
    if latitude_deg is not None:
        latitude = _finite(latitude_deg, "latitude_deg")
        if not -90.0 <= latitude <= 90.0:
            raise QualityStoreError("latitude_deg must lie within [-90, 90].")
        metadata = manifest.get("metadata", {})
        allow_legacy_wrap = isinstance(metadata, Mapping) and (
            metadata.get("legacy_longitude_wrap") is True
            or metadata.get("longitude_normalization") == "wrapped_longitude"
        )
        selected_point = (
            latitude,
            _normalise_longitude(longitude_deg, allow_legacy_wrap=allow_legacy_wrap),
            _finite(altitude_km, "altitude_km"),
        )
    with closing(sqlite_connection_from_snapshot(database_bytes)) as connection:
        connection.execute("PRAGMA query_only = ON")
        connection.set_authorizer(_read_only_authorizer)
        connection.row_factory = sqlite3.Row
        if selected_cell is None and selected_point is None:
            rows = _map_target_rows(connection)
            summaries = []
            for row in rows:
                summary = _row_summary(row)
                evidence_json = summary.pop("evidence_basis_json", None)
                stored_summary_json = summary.pop("summary_json", None)
                stored_summary = {}
                if stored_summary_json is not None:
                    try:
                        stored_summary = json.loads(stored_summary_json)
                    except (TypeError, ValueError) as exc:
                        raise QualityStoreError("Quality target summary is not valid JSON.") from exc
                    if not isinstance(stored_summary, Mapping):
                        raise QualityStoreError("Quality target summary must be a JSON object.")
                    for key, value in stored_summary.items():
                        if key not in summary or summary[key] is None:
                            summary[key] = value
                if evidence_json is not None:
                    summary["evidence_basis"] = json.loads(evidence_json)
                elif "evidence_basis" not in summary:
                    summary["evidence_basis"] = stored_summary.get("evidence_basis", {})
                if "maximum_gap_before_id" in summary:
                    summary["maximum_gap_left_witness_id"] = summary["maximum_gap_before_id"]
                if "maximum_gap_after_id" in summary:
                    summary["maximum_gap_right_witness_id"] = summary["maximum_gap_after_id"]
                summaries.append(summary)
            grid_metadata = manifest.get("metadata", {}).get("grid")
            # A legacy/hand-authored product may omit grid metadata while
            # still carrying canonical cell rows.  If those rows coexist
            # with literal rows, infer the same denominator split from the
            # materialized cell indices; an all-literal product remains
            # directly queryable as a literal map.
            has_grid = isinstance(grid_metadata, Mapping) or (
                any(row.get("cell_index") is not None for row in summaries)
                and any(row.get("cell_index") is None for row in summaries)
            )
            grid_summaries = [row for row in summaries if row.get("cell_index") is not None] if has_grid else summaries
            literal_summaries = [row for row in summaries if row.get("cell_index") is None] if has_grid else []
            finite_gaps = [row["max_gap_s"] for row in grid_summaries if row["max_gap_s"] is not None]
            finite_verified = [row["longest_verified_gap_s"] for row in grid_summaries if row["longest_verified_gap_s"] is not None]
            finite_estimated = [row["estimated_max_gap_s"] for row in grid_summaries if row.get("estimated_max_gap_s") is not None]
            grid = dict(grid_metadata) if isinstance(grid_metadata, Mapping) else {}
            grid["cells"] = grid_summaries
            return {
                "schema": QUALITY_REVIEW_CONTRACT,
                "status": "completed",
                "query": {"kind": "map"},
                "analysis_id": manifest["analysis_id"],
                "summary": {
                    # A parent grid defines the map denominator. Literal
                    # targets remain available through exact point queries
                    # without silently changing whole-Earth coverage counts.
                    "target_count": len(grid_summaries),
                    "denominator_cell_count": len(grid_summaries),
                    "literal_target_count": len(literal_summaries),
                    "total_target_count": len(summaries),
                    # The reducer uses ``complete`` for a fully searched
                    # target that contains one or more qualifying spans.  Do
                    # not key this summary on that presentation status; use
                    # the persisted qualifying interval count instead.
                    "qualifying_target_count": sum((row.get("qualifying_count") or 0) > 0 for row in grid_summaries),
                    "verified_max_gap_s_min": min(finite_gaps) if finite_gaps else None,
                    "verified_max_gap_s_max": max(finite_gaps) if finite_gaps else None,
                    "max_gap_s_min": min(finite_gaps) if finite_gaps else None,
                    "max_gap_s_max": max(finite_gaps) if finite_gaps else None,
                    "longest_verified_gap_s_min": min(finite_verified) if finite_verified else None,
                    "longest_verified_gap_s_max": max(finite_verified) if finite_verified else None,
                    "estimated_max_gap_s_min": min(finite_estimated) if finite_estimated else None,
                    "estimated_max_gap_s_max": max(finite_estimated) if finite_estimated else None,
                },
                "grid": grid,
                "view_kind": manifest.get("metadata", {}).get("view_kind"),
                "request": manifest.get("metadata", {}).get("request", {}),
                "targets": grid_summaries,
                "literal_targets": literal_summaries,
                "manifest": manifest,
            }
        if selected_cell is not None and selected_point is not None:
            raise QualityStoreError("Select a cell_index or coordinates, not both.")
        if selected_cell is not None:
            row = connection.execute("SELECT * FROM quality_targets WHERE analysis_id=? AND cell_index=?", (manifest["analysis_id"], selected_cell)).fetchone()
        else:
            row = connection.execute(
                "SELECT * FROM quality_targets WHERE analysis_id=? AND point_lat_deg=? AND point_lon_deg=? AND point_height_km=?",
                (manifest["analysis_id"], *selected_point),
            ).fetchone()
        if row is None:
            return {
                "schema": QUALITY_REVIEW_CONTRACT,
                "status": "point_not_found",
                "query": {"cell_index": selected_cell, "latitude_deg": None if selected_point is None else selected_point[0], "longitude_deg": None if selected_point is None else selected_point[1], "altitude_km": None if selected_point is None else selected_point[2]},
                "analysis_id": manifest["analysis_id"],
                "target": None,
                "manifest": manifest,
            }
        target = _row_summary(row)
        target["evidence_basis"] = json.loads(target.pop("evidence_basis_json"))
        raw_result = connection.execute("SELECT result_json FROM quality_target_results WHERE target_id=?", (row["target_id"],)).fetchone()
        intervals = connection.execute(
            "SELECT kind,interval_index,start_s,end_s,duration_s,status,reason_json,evidence_json,interval_json FROM quality_intervals WHERE target_id=? ORDER BY kind,interval_index",
            (row["target_id"],),
        ).fetchall()
        target["summary"] = json.loads(target.pop("summary_json")) if "summary_json" in target else {}
        target["result"] = json.loads(raw_result["result_json"]) if raw_result else {}
        if not isinstance(target["summary"], Mapping):
            raise QualityStoreError("Quality target summary must be a JSON object.")
        # Hydrate fields from the JSON summary for products published before
        # the compact witness columns were added.  If that summary is also
        # old, derive the two IDs only for this exact-target read from the
        # already-authorized reducer result; map reads remain bounded.
        for key, value in target["summary"].items():
            target.setdefault(key, value)
        if target.get("maximum_gap_before_id") is None or target.get("maximum_gap_after_id") is None:
            maximum = target["result"].get("maximum_gap") if isinstance(target["result"], Mapping) else None
            before_id, after_id = _maximum_gap_witness_ids(maximum if isinstance(maximum, Mapping) else None)
            if target.get("maximum_gap_before_id") is None:
                target["summary"]["maximum_gap_before_id"] = before_id
                target["maximum_gap_before_id"] = before_id
            if target.get("maximum_gap_after_id") is None:
                target["summary"]["maximum_gap_after_id"] = after_id
                target["maximum_gap_after_id"] = after_id
            target["summary"]["maximum_gap_left_witness_id"] = target.get("maximum_gap_before_id")
            target["summary"]["maximum_gap_right_witness_id"] = target.get("maximum_gap_after_id")
            target["maximum_gap_left_witness_id"] = target.get("maximum_gap_before_id")
            target["maximum_gap_right_witness_id"] = target.get("maximum_gap_after_id")
        target["intervals"] = []
        for interval in intervals:
            item = _row_summary(interval)
            reason_json = item.pop("reason_json")
            item["reason"] = None if reason_json is None else json.loads(reason_json)
            item["evidence"] = json.loads(item.pop("evidence_json"))
            item["interval"] = json.loads(item.pop("interval_json"))
            target["intervals"].append(item)
        return {
            "schema": QUALITY_REVIEW_CONTRACT,
            "status": "completed",
            "query": {"cell_index": selected_cell, "latitude_deg": None if selected_point is None else selected_point[0], "longitude_deg": None if selected_point is None else selected_point[1], "altitude_km": None if selected_point is None else selected_point[2]},
            "analysis_id": manifest["analysis_id"],
            "target": target,
            "manifest": manifest,
        }


__all__ = [
    "QUALITY_DATABASE_NAME", "QUALITY_MANIFEST_NAME", "QUALITY_REVIEW_CONTRACT", "QualityStoreError",
    "query_quality_product", "validate_quality_product", "write_quality_product",
]
