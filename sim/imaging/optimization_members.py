"""Adapters from immutable imaging products to fleet-optimization evidence.

The constellation optimizer consumes one small, common representation for a
spacecraft member.  This module deliberately reads the existing immutable
imaging and quality stores instead of re-evaluating a trajectory.  A member
product therefore remains the source of truth for geometry, quality gates, and
support intervals.

The adapter preserves the distinction between a free-start opportunity search
(``independent_opportunity``) and observations made at the supplied trajectory
epochs (``recorded``).  It also preserves unknown evidence.  Missing evidence
is never silently converted to a failed or a successful opportunity.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Any

from sim.security.input_reads import sqlite_connection_from_snapshot

from .quality_recorded import QualityGate
from .quality_store import (
    QUALITY_MANIFEST_NAME,
    QUALITY_MAX_RESULT_BYTES,
    QualityStoreError,
    _read_only_authorizer,
    _read_verified,
)
from .store import (
    MANIFEST_NAME,
    ImagingReviewStore,
    ImagingStoreError,
    validate_imaging_product,
)

MEMBER_EVIDENCE_CONTRACT = "oel.imaging-optimization-member.v1"
MEMBER_EVIDENCE_VERSION = 1
_EPSILON_S = 1.0e-9


class OptimizationMemberError(ValueError):
    """Raised when an imaging product cannot be used as a fleet member."""


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OptimizationMemberError(f"{name} must be a non-empty string.")
    return value.strip()


def _finite(value: Any, name: str, *, required: bool = True) -> float | None:
    if value is None and not required:
        return None
    if isinstance(value, bool):
        raise OptimizationMemberError(f"{name} must be finite.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OptimizationMemberError(f"{name} must be finite.") from exc
    if not math.isfinite(number):
        raise OptimizationMemberError(f"{name} must be finite.")
    return number


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise OptimizationMemberError(f"{name} must be a mapping.")
    return value


def _literal_id(latitude: float, longitude: float, altitude_km: float = 0.0) -> str:
    """Stable literal-target identity independent of a run or product path.

    Keep the historical fixed-width spelling for values exactly representable
    at its published precision.  If a caller supplies a finer coordinate,
    retain enough round-trippable digits to prevent two distinct literal
    targets from becoming one optimizer cell merely because both rounded to
    the legacy display width.
    """

    def token(value: float, decimals: int) -> str:
        number = float(value)
        if not math.isfinite(number):
            raise OptimizationMemberError("literal target coordinates must be finite.")
        rounded = round(number, decimals)
        if number == rounded:
            return f"{number:+.{decimals}f}"
        return f"{number:+.17g}"

    return f"point:{token(latitude, 9)},{token(longitude, 9)},{token(altitude_km, 6)}"


def _scientific_value(value: Any) -> Any:
    """Remove transport/provenance fields while retaining logical witnesses."""

    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            name = str(key)
            lowered = name.lower()
            if (
                "path" in lowered
                or lowered in {"run_id", "product_dir", "source_run_id", "manifest_sha256",
                               "parent_manifest_sha256", "evidence_manifest_sha256",
                "source_database_sha256", "source_config_sha256", "source_sha256", "config_sha256",
                               "analysis_id"}
            ):
                continue
            result[name] = _scientific_value(item)
        return {key: result[key] for key in sorted(result)}
    if isinstance(value, (list, tuple)):
        return [_scientific_value(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise OptimizationMemberError("scientific evidence contains a non-finite value.")
        return value
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OptimizationMemberError("scientific evidence contains an unsupported value.") from exc
    if not math.isfinite(number):
        raise OptimizationMemberError("scientific evidence contains a non-finite value.")
    return number


def _safe_json(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError) as exc:
            raise OptimizationMemberError(f"{name} is not valid JSON.") from exc
    if not isinstance(value, Mapping):
        raise OptimizationMemberError(f"{name} must be a JSON object.")
    return _json_object(value, name)


def _validate_provenance(manifest: Mapping[str, Any], metadata: Mapping[str, Any]) -> None:
    """Reject explicitly stale/unsafe parent bindings before scoring."""

    for key in ("provenance_status", "parent_status", "source_status"):
        value = metadata.get(key)
        if value is not None and str(value).strip().lower() in {"stale", "unsafe", "invalid", "mismatch"}:
            raise OptimizationMemberError(f"product provenance is {value!r}.")
    parent = metadata.get("parent_manifest_sha256")
    evidence = metadata.get("evidence_manifest_sha256")
    if (parent is None) != (evidence is None):
        raise OptimizationMemberError("parent and evidence manifest bindings must be supplied together.")
    for key, value in (("parent_manifest_sha256", parent), ("evidence_manifest_sha256", evidence)):
        if value is not None and (
            not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value)
        ):
            raise OptimizationMemberError(f"{key} must be a lowercase SHA-256 digest.")
    source_identity = metadata.get("source_identity")
    if source_identity is not None:
        identity = _mapping(source_identity, "source_identity")
        for field in ("source_database_sha256", "source_config_sha256"):
            expected = manifest.get(field)
            actual = identity.get(field)
            if expected is not None and actual is not None and str(expected) != str(actual):
                raise OptimizationMemberError(f"source identity disagrees with manifest in {field}.")


def _json_object(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OptimizationMemberError(f"{name} is not valid JSON.") from exc
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError) as exc:
            raise OptimizationMemberError(f"{name} is not valid JSON.") from exc
    if not isinstance(value, Mapping):
        raise OptimizationMemberError(f"{name} must be a JSON object.")
    # Re-serializing at the boundary catches non-finite/non-JSON values from a
    # legacy product before the optimizer can make a cache key from them.
    try:
        return json.loads(json.dumps(dict(value), sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise OptimizationMemberError(f"{name} is not JSON-safe.") from exc


def _epoch(metadata: Mapping[str, Any], request: Mapping[str, Any], analysis: Mapping[str, Any] | None = None) -> float | None:
    """Return the product's absolute UTC epoch when it is explicitly bound.

    Existing elapsed-only products are still useful for a single design, so
    the adapter returns ``None`` for those products.  The optimizer can then
    reject a mixed-epoch fleet before scoring it.  No epoch is inferred from a
    directory name or from an arbitrary source run artifact.
    """

    candidates = (
        metadata.get("initial_jd_utc"),
        metadata.get("epoch_jd_utc"),
        metadata.get("reference_epoch_jd_utc"),
        request.get("initial_jd_utc"),
        request.get("epoch_jd_utc"),
        None if analysis is None else analysis.get("initial_jd_utc"),
    )
    for value in candidates:
        if value is None:
            continue
        return _finite(value, "epoch")
    return None


def _bounds(metadata: Mapping[str, Any], analysis: Mapping[str, Any] | None, rows: list[Mapping[str, Any]]) -> tuple[float, float]:
    starts = [metadata.get("time_start_s"), metadata.get("start_s")]
    ends = [metadata.get("time_end_s"), metadata.get("end_s")]
    if analysis is not None:
        starts.append(analysis.get("time_start_s"))
        ends.append(analysis.get("time_end_s"))
    start = next((value for value in starts if value is not None), None)
    end = next((value for value in ends if value is not None), None)
    if start is None:
        finite_starts = [_finite(row.get("start_s"), "interval.start_s") for row in rows if row.get("start_s") is not None]
        start = min(finite_starts) if finite_starts else None
    if end is None:
        finite_ends = [_finite(row.get("end_s"), "interval.end_s") for row in rows if row.get("end_s") is not None]
        end = max(finite_ends) if finite_ends else None
    start_number = _finite(start, "start_s")
    end_number = _finite(end, "end_s")
    assert start_number is not None and end_number is not None
    if end_number < start_number:
        raise OptimizationMemberError("end_s must be at or after start_s.")
    return start_number, end_number


def _view_kind(request: Mapping[str, Any], metadata: Mapping[str, Any], rows: list[Mapping[str, Any]]) -> str:
    raw = metadata.get("view_kind", request.get("view_kind"))
    if raw is None and rows:
        raw = rows[0].get("view_kind")
    if raw in ("collection_opportunities", "independent_opportunity", "independent_target"):
        return "independent_opportunity"
    if raw in ("simulated_acquisitions", "recorded", "trajectory"):
        return "recorded"
    # Legacy products used the request's independent-target pointing mode as
    # the only indicator.  Keep that compatibility route explicit.
    pointing = request.get("pointing")
    if isinstance(pointing, Mapping) and str(pointing.get("mode", "")).strip().lower() in {
        "independent_target", "independent-target",
    }:
        return "independent_opportunity"
    return "recorded"


def _grid_descriptor(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {"kind": "literal", "weight_source": "uniform"}
    grid = _mapping(raw, "grid")
    try:
        normalized = json.loads(json.dumps(dict(grid), sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise OptimizationMemberError("grid must be JSON-safe.") from exc
    # ``cells`` is a query result, not grid identity.  Leaving it in the
    # descriptor makes two otherwise compatible products appear incompatible.
    normalized.pop("cells", None)
    normalized.setdefault("kind", "healpix")
    normalized.setdefault("weight_source", "uniform")
    return normalized


def _weight(grid: Mapping[str, Any], cell_id: str, index: int) -> float:
    values = grid.get("cell_weights", grid.get("weights"))
    value = None
    if isinstance(values, Mapping):
        value = values.get(cell_id, values.get(str(index)))
    elif isinstance(values, (list, tuple)) and index < len(values):
        value = values[index]
    if value is None:
        value = grid.get("cell_area_km2", 1.0)
    weight = _finite(value, f"cell {cell_id} weight")
    assert weight is not None
    if weight < 0.0:
        raise OptimizationMemberError(f"cell {cell_id} weight must be nonnegative.")
    return weight


def _coordinates(row: Mapping[str, Any], *, name: str) -> tuple[float | None, float | None]:
    latitude = row.get("point_lat_deg", row.get("latitude_deg"))
    longitude = row.get("point_lon_deg", row.get("longitude_deg"))
    if latitude is None or longitude is None:
        return None, None
    latitude_number = _finite(latitude, f"{name}.latitude_deg")
    longitude_number = _finite(longitude, f"{name}.longitude_deg")
    assert latitude_number is not None and longitude_number is not None
    if not -90.0 <= latitude_number <= 90.0 or not -180.0 <= longitude_number <= 180.0:
        raise OptimizationMemberError(f"{name} coordinates are outside WGS84 bounds.")
    return latitude_number, longitude_number


def _same_number(left: Any, right: Any, *, tolerance: float = 1.0e-12) -> bool:
    """Compare persisted coordinate/time fields without string coercion."""

    try:
        left_number = float(left)
        right_number = float(right)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(left_number) and math.isfinite(right_number) and math.isclose(
        left_number, right_number, rel_tol=0.0, abs_tol=tolerance
    )


def _row_metrics(row: Mapping[str, Any]) -> dict[str, float]:
    values = row.get("metrics")
    values = values if isinstance(values, Mapping) else {}
    quality = row.get("quality")
    quality = quality if isinstance(quality, Mapping) else {}
    result: dict[str, float] = {}
    for key in (
        "coarser_axis_m", "resolution_axis_1_m", "resolution_axis_2_m", "ground_range_m",
        "azimuth_m", "ground_azimuth_m", "slant_azimuth_m", "range_projection_m",
        "gsd_axis_1_m", "gsd_axis_2_m", "snr_db", "cnr_db", "scr_db", "nesz_db",
    ):
        value = row.get(key, values.get(key, quality.get(key)))
        if value is None or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            result[key] = number
    return result


def _missing_threshold_metrics(gate: Mapping[str, Any], metrics: Mapping[str, Any]) -> list[str]:
    """Return gate metrics absent from one physical observation witness.

    Imaging products persist a disposition on each cell row, but that
    disposition is not enough to establish a conjunction gate.  In
    particular, a legacy/product writer can record a qualifying disposition
    while omitting one radiometric metric from the same observation.  Keep
    that row unresolved instead of allowing a different metric (or a merged
    support row) to stand in for the missing requirement.
    """

    thresholds = gate.get("thresholds", {})
    if not isinstance(thresholds, Mapping):
        return []
    return [str(name) for name in thresholds if name not in metrics]


def _imaging_quality_assessment(
    source: Mapping[str, Any],
    disposition: str,
    metrics: Mapping[str, Any],
    gate: Mapping[str, Any],
    quality_gate: QualityGate,
) -> tuple[str, dict[str, Any]]:
    """Assess one stored imaging row against the member's same-look gate.

    ``imaging_point_observations.disposition`` is primarily the evaluator's
    geometry/availability disposition.  It is not, by itself, proof that a
    later optimizer gate passed.  Re-run the already-recorded row through the
    canonical gate so a direct imaging product and a derived quality product
    have the same conjunction semantics.  No propagation or sensor physics
    is performed here.
    """

    if disposition not in {"qualifying", "qualified", "available", "usable", "success", "ok", "complete", "pass", "passed"}:
        return disposition or "unknown", {}
    missing_metrics = _missing_threshold_metrics(gate, metrics)
    if missing_metrics:
        return "unknown", {
            "reason": "completion_metric_unavailable",
            "missing_metrics": missing_metrics,
            "witness": dict(source),
        }
    if not source.get("observation_id") or not metrics:
        return "unknown", {
            "reason": "physical_completion_witness_unavailable",
            "witness": dict(source),
        }
    gate_row = dict(source)
    # Imaging stores use a wider compatibility set (for example ``complete``
    # and ``passed``), while QualityGate intentionally accepts only its
    # canonical quality dispositions.  The outer disposition membership above
    # already established that this row is an eligible look.
    gate_row["disposition"] = "qualifying"
    status, evidence = quality_gate.gate(gate_row)
    if status == "qualifying":
        return "qualifying", {"metrics": dict(metrics), "gate": evidence}
    return status, {
        **dict(evidence),
        "witness": dict(source),
    }


def _interval(row: Mapping[str, Any], *, horizon: tuple[float, float], status: str, source: Mapping[str, Any] | None = None) -> dict[str, Any]:
    start = _finite(row.get("start_s"), "interval.start_s")
    end = _finite(row.get("end_s"), "interval.end_s")
    assert start is not None and end is not None
    if end < start:
        raise OptimizationMemberError("interval.end_s must be at or after interval.start_s.")
    # Do not silently bridge an interval outside the declared horizon.  Small
    # round-off at an endpoint is harmless, but material disagreement indicates
    # that the product and its declared run bounds are not the same evidence.
    if start < horizon[0] - _EPSILON_S or end > horizon[1] + _EPSILON_S:
        raise OptimizationMemberError("interval lies outside the member time bounds.")
    result: dict[str, Any] = {
        "start_s": max(start, horizon[0]),
        "end_s": min(end, horizon[1]),
        "completion_s": min(end, horizon[1]),
        "status": status,
    }
    if source is not None:
        result["evidence"] = _scientific_value(dict(source))
        raw_completion = source.get("completion_s", source.get("acquisition_end_s", source.get("aperture_end_s")))
        if raw_completion is not None:
            completion = _finite(raw_completion, "interval.completion_s")
            assert completion is not None
            result["completion_s"] = completion
        result["acquisition_end_s"] = result["completion_s"]
    return result


def _gate(request: Mapping[str, Any], metadata: Mapping[str, Any]) -> dict[str, Any]:
    thresholds = request.get("thresholds", metadata.get("thresholds", {}))
    if thresholds is None:
        thresholds = {}
    if not isinstance(thresholds, Mapping):
        raise OptimizationMemberError("quality thresholds must be a mapping.")
    # Imaging point requests use named convenience fields while interval
    # requests use the canonical threshold mapping. Normalize both through the
    # same QualityGate owner so aliases cannot create incompatible fleet gates.
    threshold_values = dict(thresholds)
    aliases = {
        "max_resolution_m": "coarser_axis_m",
        "maximum_resolution_m": "coarser_axis_m",
        "min_snr_db": "snr_db",
        "minimum_snr_db": "snr_db",
        "min_cnr_db": "cnr_db",
        "minimum_cnr_db": "cnr_db",
        "min_scr_db": "scr_db",
        "minimum_scr_db": "scr_db",
    }
    limits = request.get("limits")
    limits = limits if isinstance(limits, Mapping) else {}
    for source, destination in aliases.items():
        if destination not in threshold_values:
            if source in threshold_values:
                threshold_values[destination] = threshold_values[source]
            elif source in request:
                threshold_values[destination] = request[source]
            elif source in limits:
                threshold_values[destination] = limits[source]
        threshold_values.pop(source, None)
    criterion = request.get("resolution_criterion")
    if criterion is None:
        criterion = metadata.get("resolution_criterion")
    convention = request.get("ground_resolution_convention")
    if convention is None:
        convention = metadata.get("ground_resolution_convention")
    try:
        normalized_gate = QualityGate(threshold_values, criterion, convention)
    except (TypeError, ValueError) as exc:
        raise OptimizationMemberError(f"quality gate is invalid: {exc}") from exc
    gate: dict[str, Any] = {
        "resolution_criterion": normalized_gate.resolution_criterion,
        "ground_resolution_convention": normalized_gate.ground_resolution_convention,
        "thresholds": dict(normalized_gate.thresholds),
        "threshold_directions": dict(normalized_gate.threshold_directions or {}),
    }
    payload = request.get("payload")
    if isinstance(payload, Mapping):
        mode = payload.get("mode")
        if mode is not None:
            gate["sensor_mode"] = str(mode).strip().lower()
    # Derived quality products carry the effective parent payload modes in
    # metadata because their compact request contains only the quality
    # options.  Preserve those modes for replay/provenance, while the fleet
    # compatibility signature below deliberately ignores them when the
    # physical metric definition is identical.
    raw_modes = metadata.get("sensor_modes", metadata.get("payload_modes"))
    if isinstance(raw_modes, (list, tuple, set)):
        modes = sorted({str(mode).strip().lower() for mode in raw_modes if str(mode).strip()})
        if modes:
            gate["sensor_modes"] = modes
            if len(modes) == 1 and "sensor_mode" not in gate:
                gate["sensor_mode"] = modes[0]
    gate["metric_domain"] = list(sorted(normalized_gate.thresholds))
    if "metric_group" in request:
        gate["metric_group"] = request["metric_group"]
    return gate


def _base_result(*, member_id: str, manifest: Mapping[str, Any], epoch: float | None, start_s: float, end_s: float,
                 semantics: str, gate: Mapping[str, Any], grid: Mapping[str, Any], cells: list[dict[str, Any]],
                 product_kind: str) -> dict[str, Any]:
    scientific_records = {
        "epoch": epoch,
        "start_s": start_s,
        "end_s": end_s,
        "semantics": semantics,
        "gate": dict(gate),
        "grid": dict(grid),
        "cells": [
            {
                "id": cell.get("id"),
                "cell_index": cell.get("cell_index"),
                "latitude_deg": cell.get("latitude_deg"),
                "longitude_deg": cell.get("longitude_deg"),
                "weight": cell.get("weight"),
                "continuous_support_certified": bool(cell.get("continuous_support_certified", False)),
                "qualified": [
                    {
                        "start_s": interval.get("start_s"),
                        "end_s": interval.get("end_s"),
                        "completion_s": interval.get("completion_s"),
                        "status": interval.get("status"),
                        "evidence": _scientific_value(interval.get("evidence", {})),
                    }
                    for interval in cell.get("qualified", ())
                ],
                "completion_events": [
                    _scientific_value(event)
                    for event in cell.get("completion_events", ())
                ],
                "unknown": [
                    {
                        "start_s": interval.get("start_s"),
                        "end_s": interval.get("end_s"),
                        "completion_s": interval.get("completion_s"),
                        "status": interval.get("status"),
                        "evidence": _scientific_value(interval.get("evidence", {})),
                    }
                    for interval in cell.get("unknown", ())
                ],
            }
            for cell in cells
        ],
    }

    scientific_digest = hashlib.sha256(
        json.dumps(scientific_records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    source_identity = {
        "analysis_id": manifest.get("analysis_id"),
        "source_run_id": manifest.get("source_run_id"),
        "source_database_sha256": manifest.get("source_database_sha256"),
        "source_config_sha256": manifest.get("source_config_sha256"),
        "model_version": manifest.get("model_version"),
    }
    return {
        "schema": MEMBER_EVIDENCE_CONTRACT,
        "schema_version": MEMBER_EVIDENCE_VERSION,
        "member_id": member_id,
        "product_kind": product_kind,
        "product_manifest_sha256": manifest.get("manifest_sha256"),
        "product_content_sha256": manifest.get("product_content_sha256"),
        "source_identity": source_identity,
        "provenance": {
            "parent_manifest_sha256": manifest.get("metadata", {}).get("parent_manifest_sha256")
            if isinstance(manifest.get("metadata"), Mapping) else None,
            "evidence_manifest_sha256": manifest.get("metadata", {}).get("evidence_manifest_sha256")
            if isinstance(manifest.get("metadata"), Mapping) else None,
        },
        "scientific_records_sha256": scientific_digest,
        "analysis_id": manifest.get("analysis_id"),
        "source_run_id": manifest.get("source_run_id"),
        "epoch": epoch,
        "start_s": start_s,
        "end_s": end_s,
        "semantics": semantics,
        "gate": dict(gate),
        "grid": dict(grid),
        "cells": cells,
    }


def _quality_snapshot(root: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Read one descriptor-bound quality snapshot and hydrate all targets."""

    try:
        _, manifest, database_bytes = _read_verified(root)
        with closing(sqlite_connection_from_snapshot(database_bytes)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            connection.set_authorizer(_read_only_authorizer)
            analysis_rows = connection.execute("SELECT * FROM quality_analysis LIMIT 2").fetchall()
            if len(analysis_rows) != 1:
                raise OptimizationMemberError("quality product must contain exactly one analysis row.")
            analysis = dict(analysis_rows[0])
            target_rows = [dict(row) for row in connection.execute(
                "SELECT * FROM quality_targets ORDER BY COALESCE(cell_index,9223372036854775807),point_lat_deg,point_lon_deg,point_height_km"
            ).fetchall()]
            result_rows = {}
            for row in connection.execute("SELECT target_id,result_json FROM quality_target_results").fetchall():
                raw_result = row["result_json"]
                if len(str(raw_result).encode("utf-8")) > QUALITY_MAX_RESULT_BYTES:
                    raise OptimizationMemberError("quality target result exceeds its bounded size.")
                result_rows[str(row["target_id"])] = json.loads(raw_result)
            interval_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in connection.execute(
                "SELECT target_id,kind,interval_index,start_s,end_s,duration_s,status,reason_json,evidence_json,interval_json "
                "FROM quality_intervals ORDER BY target_id,kind,interval_index"
            ).fetchall():
                item = dict(row)
                reason_json = item.pop("reason_json")
                evidence_json = item.pop("evidence_json")
                interval_json = item.pop("interval_json")
                item["reason"] = None if reason_json is None else json.loads(reason_json)
                item["evidence"] = json.loads(evidence_json)
                item["interval"] = json.loads(interval_json)
                interval_rows[str(item["target_id"])].append(item)
    except (QualityStoreError, OSError, ValueError, sqlite3.Error, MemoryError, json.JSONDecodeError) as exc:
        if isinstance(exc, OptimizationMemberError):
            raise
        raise OptimizationMemberError(str(exc)) from exc
    counts = manifest.get("counts", {}) if isinstance(manifest.get("counts"), Mapping) else {}
    if counts.get("targets") is not None and int(counts["targets"]) != len(target_rows):
        raise OptimizationMemberError("quality target count does not match its manifest.")
    target_ids = {str(row.get("target_id")) for row in target_rows}
    if set(result_rows) != target_ids:
        raise OptimizationMemberError("quality target result rows do not match target membership.")
    if not set(interval_rows) <= target_ids:
        raise OptimizationMemberError("quality interval rows reference an unknown target.")
    interval_count = sum(len(values) for values in interval_rows.values())
    if counts.get("intervals") is not None and int(counts["intervals"]) != interval_count:
        raise OptimizationMemberError("quality interval count does not match its manifest.")
    metadata = _json_object(analysis.get("metadata_json"), "quality metadata")
    if manifest.get("analysis_id") != analysis.get("analysis_id"):
        raise OptimizationMemberError("quality analysis identity disagrees with its manifest.")
    return dict(manifest), metadata, target_rows, result_rows, dict(interval_rows)
def _load_quality_member(root: Path, member_id: str) -> dict[str, Any]:
    manifest, metadata, target_rows, result_rows, interval_rows = _quality_snapshot(root)
    _validate_provenance(manifest, metadata)
    request = _mapping(metadata.get("request", {}), "quality request")
    grid = _grid_descriptor(metadata.get("grid"))
    has_grid_cells = any(row.get("cell_index") is not None for row in target_rows)
    start_s, end_s = _bounds(metadata, None, target_rows)
    epoch = _epoch(metadata, request)
    semantics = _view_kind(request, metadata, target_rows)
    gate = _gate(request, metadata)
    cells_by_key: dict[str, dict[str, Any]] = {}
    complete_dispositions = {"complete", "complete_no_qualifying_look", "complete_no_evidence"}
    for index, summary_row in enumerate(target_rows):
        cell_index = summary_row.get("cell_index")
        latitude, longitude = _coordinates(summary_row, name=f"quality target {cell_index or index}")
        if has_grid_cells and cell_index is None:
            # Literal targets are query conveniences and do not belong to the
            # common grid denominator when a grid product is present.
            continue
        altitude = float(summary_row.get("point_height_km", 0.0))
        identifier = str(cell_index) if cell_index is not None else _literal_id(latitude, longitude, altitude)
        target_id = str(summary_row.get("target_id"))
        cell = {
            "id": identifier,
            "cell_index": cell_index,
            "latitude_deg": latitude,
            "longitude_deg": longitude,
            "weight": _weight(grid, identifier, index),
            "qualified": [],
            "completion_events": [],
            "unknown": [],
            "continuous_support": [],
            "continuous_support_certified": False,
            "evidence": {
                "status": summary_row.get("status"),
                "completeness_disposition": summary_row.get("completeness_disposition"),
                "maximum_gap_status": summary_row.get("maximum_gap_status"),
            },
        }
        result = result_rows.get(target_id, {})
        if not isinstance(result, Mapping):
            raise OptimizationMemberError(f"quality target {identifier} result is not an object.")
        completion_domain = result.get("completion_domain", {})
        if isinstance(completion_domain, Mapping):
            cell["continuous_support_certified"] = bool(completion_domain.get("continuous_certified"))
        completion_events = result.get("completion_events", ())
        if completion_events is not None and not isinstance(completion_events, (list, tuple)):
            raise OptimizationMemberError(f"quality target {identifier} completion_events must be a list.")
        for event in completion_events or ():
            if not isinstance(event, Mapping):
                raise OptimizationMemberError(f"quality target {identifier} completion event is not a mapping.")
            event_source = dict(event)
            event_source.setdefault("completion_s", event_source.get("end_s"))
            if bool(event_source.get("start_censored")) or bool(event_source.get("end_censored")):
                possible_start = _finite(event_source.get("start_s", start_s), "completion_event.start_s")
                possible_end = _finite(event_source.get("end_s", end_s), "completion_event.end_s")
                assert possible_start is not None and possible_end is not None
                possible_left, possible_right = max(start_s, possible_start), min(end_s, possible_end)
                if possible_right > possible_left:
                    cell["unknown"].append({
                        "start_s": possible_left, "end_s": possible_right,
                        "completion_s": possible_right, "status": "unknown",
                        "evidence": {"reason": "completion_support_censored", "witness": dict(event_source)},
                    })
                continue
            completion_source = event_source.get("completion_source")
            if completion_source is None and event_source.get("witness_id") is not None:
                # A compact explicit completion ledger may carry a logical
                # witness ID instead of a full observation row.  It remains a
                # declared event, while native producers use the stronger
                # source tags and numeric metric ledger above.
                completion_source = "declared_event"
                event_source["completion_source"] = completion_source
            if completion_source not in {"recorded_observation", "native_candidate", "native_probe", "declared_event"}:
                possible_start = _finite(event_source.get("start_s", start_s), "completion_event.start_s")
                possible_end = _finite(event_source.get("end_s", end_s), "completion_event.end_s")
                assert possible_start is not None and possible_end is not None
                possible_left, possible_right = max(start_s, possible_start), min(end_s, possible_end)
                if possible_right > possible_left:
                    cell["unknown"].append({
                        "start_s": possible_left, "end_s": possible_right,
                        "completion_s": possible_right, "status": "unknown",
                        "evidence": {"reason": "completion_source_unverified", "witness": dict(event_source)},
                    })
                continue
            # Completion events are collection-completion evidence, not labels
            # on a reducer interval.  Require every metric in the declared
            # conjunction from that same acquisition.  A missing SNR/CNR/SCR
            # therefore remains unknown even if another threshold on the row
            # passed.
            event_metrics = _row_metrics(event_source)
            thresholds = gate.get("thresholds", {}) if isinstance(gate, Mapping) else {}
            missing_metrics = [name for name in thresholds if name not in event_metrics]
            if missing_metrics:
                possible_start = _finite(event_source.get("start_s", start_s), "completion_event.start_s")
                possible_end = _finite(event_source.get("end_s", end_s), "completion_event.end_s")
                assert possible_start is not None and possible_end is not None
                possible_left, possible_right = max(start_s, possible_start), min(end_s, possible_end)
                if possible_right >= possible_left:
                    cell["unknown"].append({
                        "start_s": possible_left, "end_s": possible_right,
                        "completion_s": possible_right, "status": "unknown",
                        "evidence": {
                            "reason": "completion_metric_unavailable",
                            "missing_metrics": missing_metrics,
                            "witness": dict(event_source),
                        },
                    })
                continue
            # Native producer events additionally require the physical end
            # time and observation identity.  Their numeric metrics must come
            # from the same acquisition, never from a merged support row.
            if completion_source in {"recorded_observation", "native_candidate", "native_probe"}:
                missing_witness = (
                    not event_source.get("observation_id")
                    or not event_metrics
                    or not any(key in event_source for key in ("completion_s", "acquisition_end_s", "aperture_end_s"))
                )
                if missing_witness:
                    possible_start = _finite(event_source.get("start_s", start_s), "completion_event.start_s")
                    possible_end = _finite(event_source.get("end_s", end_s), "completion_event.end_s")
                    assert possible_start is not None and possible_end is not None
                    possible_left, possible_right = max(start_s, possible_start), min(end_s, possible_end)
                    if possible_right >= possible_left:
                        cell["unknown"].append({
                            "start_s": possible_left, "end_s": possible_right,
                            "completion_s": possible_right, "status": "unknown",
                            "evidence": {"reason": "physical_completion_witness_unavailable", "witness": dict(event_source)},
                        })
                    continue
            elif completion_source == "declared_event" and not event_source.get("witness_id"):
                possible_start = _finite(event_source.get("start_s", start_s), "completion_event.start_s")
                possible_end = _finite(event_source.get("end_s", end_s), "completion_event.end_s")
                assert possible_start is not None and possible_end is not None
                possible_left, possible_right = max(start_s, possible_start), min(end_s, possible_end)
                if possible_right >= possible_left:
                    cell["unknown"].append({
                        "start_s": possible_left, "end_s": possible_right,
                        "completion_s": possible_right, "status": "unknown",
                        "evidence": {"reason": "completion_witness_id_unavailable", "witness": dict(event_source)},
                    })
                continue
            completion_value = _finite(event_source.get("completion_s"), "completion_event.completion_s")
            assert completion_value is not None
            if completion_value < start_s - _EPSILON_S:
                raise OptimizationMemberError(f"quality target {identifier} completion precedes the horizon.")
            if completion_value > end_s + _EPSILON_S:
                event_start = _finite(event_source.get("start_s"), "completion_event.start_s")
                assert event_start is not None
                cell["unknown"].append({
                    "start_s": max(start_s, event_start), "end_s": end_s,
                    "completion_s": end_s, "status": "unknown",
                    "evidence": {"reason": "completion_outside_horizon", "witness": dict(event_source)},
                })
                continue
            item = _interval(event_source, horizon=(start_s, end_s), status="qualifying", source=event_source)
            item["completion_event"] = True
            cell["qualified"].append(item)
            cell["completion_events"].append(item)
        for interval_row in interval_rows.get(target_id, ()):
            kind = str(interval_row.get("kind", "")).strip().lower()
            if kind == "qualifying" and cell["completion_events"]:
                # The reducer's merged support is retained below, while the
                # event list remains the only collection-completion ledger.
                continue
            raw_interval = interval_row.get("interval") if isinstance(interval_row.get("interval"), Mapping) else interval_row
            item = _interval(interval_row, horizon=(start_s, end_s), status=kind or "unknown", source=raw_interval)
            if kind == "qualifying":
                item["completion_event"] = False
                cell["continuous_support"].append(item)
                # Preserve legacy support evidence for inspection, but mark it
                # explicitly so a completion-event reducer cannot mistake the
                # merged interval's end for an acquisition end.
                cell["qualified"].append(item)
            elif kind == "unknown":
                reason = interval_row.get("reason")
                if reason is not None:
                    item["evidence"] = {"reason": reason}
                cell["unknown"].append(item)
        disposition = str(summary_row.get("completeness_disposition", ""))
        if disposition not in complete_dispositions and not cell["unknown"]:
            cell["unknown"].append({
                "start_s": start_s, "end_s": end_s, "completion_s": end_s,
                "status": "unknown", "evidence": {"reason": disposition or "incomplete_target"},
            })
        cells_by_key[identifier] = cell
    return _base_result(member_id=member_id, manifest=manifest, epoch=epoch, start_s=start_s, end_s=end_s,
                        semantics=semantics, gate=gate, grid=grid, cells=list(cells_by_key.values()),
                        product_kind="quality")


def _load_imaging_member(root: Path, member_id: str) -> dict[str, Any]:
    try:
        manifest = validate_imaging_product(root)
    except (ImagingStoreError, OSError, ValueError) as exc:
        raise OptimizationMemberError(str(exc)) from exc
    counts = manifest.get("counts") if isinstance(manifest.get("counts"), Mapping) else {}
    max_rows = max(1000, sum(int(value) for key, value in counts.items() if key != "analyses") + 32)
    try:
        with ImagingReviewStore(root, max_rows=max_rows, max_result_bytes=None) as store:
            analysis_rows = store.query("SELECT * FROM imaging_analyses LIMIT 2", max_rows=2)
            if len(analysis_rows) != 1:
                raise OptimizationMemberError("imaging product must contain exactly one analysis row.")
            analysis = analysis_rows[0]
            metadata_rows = store.query("SELECT key,value_json FROM imaging_product_metadata", max_rows=max_rows)
            metadata = {str(row["key"]): json.loads(row["value_json"]) for row in metadata_rows}
            point_rows = store.query("SELECT * FROM imaging_point_observations ORDER BY start_s,observation_id", max_rows=max_rows)
            cell_rows = store.query("SELECT * FROM imaging_cell_observations ORDER BY cell_index,start_s,collection_id", max_rows=max_rows)
            evaluated_rows = []
            if store.has_table("imaging_evaluated_points"):
                evaluated_rows = store.query("SELECT * FROM imaging_evaluated_points ORDER BY point_product_id", max_rows=max_rows)
    except (ImagingStoreError, OSError, ValueError, json.JSONDecodeError) as exc:
        raise OptimizationMemberError(str(exc)) from exc
    request = _json_object(analysis.get("request_json"), "imaging request")
    _validate_provenance(manifest, metadata)
    start_s, end_s = _bounds(metadata, analysis, [*point_rows, *cell_rows])
    epoch = _epoch(metadata, request, analysis)
    rows_for_kind = [*point_rows, *cell_rows]
    semantics = _view_kind(request, metadata, rows_for_kind)
    gate = _gate(request, metadata)
    quality_gate = QualityGate(
        gate.get("thresholds", {}),
        gate.get("resolution_criterion"),
        gate.get("ground_resolution_convention"),
        gate.get("threshold_directions", {}),
    )
    grid = _grid_descriptor(metadata.get("grid", request.get("grid")))
    groups: dict[str, dict[str, Any]] = {}
    grid_denominator = bool(cell_rows) and grid.get("kind") != "literal"

    def ensure_cell(identifier: str, row: Mapping[str, Any], index: int) -> dict[str, Any]:
        if identifier in groups:
            return groups[identifier]
        latitude, longitude = _coordinates(row, name=f"imaging cell {identifier}")
        return groups.setdefault(identifier, {
            "id": identifier,
            "cell_index": row.get("cell_index"),
            "latitude_deg": latitude,
            "longitude_deg": longitude,
            "weight": _weight(grid, identifier, index),
            "qualified": [],
            "completion_events": [],
            "unknown": [],
            "continuous_support": [],
            "continuous_support_certified": False,
            "evidence": {},
        })

    qualified_dispositions = {"qualifying", "qualified", "available", "usable", "success", "ok", "complete", "pass", "passed"}
    unknown_dispositions = {"unknown", "unavailable", "incomplete", "incomplete_history", "source_gap", "history_gap", "geometry_unsupported", "no_observation", "not_evaluated"}
    # One collection can contain observations for several literal targets.
    # Joining only on acquisition and time therefore lets the final point row
    # overwrite every cell's quality witness.  Keep all rows under the coarse
    # key and select a unique coordinate match for each map cell.  Coordinate
    # indexes keep this bounded when a shared collection has many targets.
    point_by_acquisition: dict[tuple[Any, Any, Any], list[Mapping[str, Any]]] = defaultdict(list)
    point_by_coordinate: dict[tuple[Any, Any, Any, Any, Any], list[Mapping[str, Any]]] = defaultdict(list)
    point_by_observation: dict[str, Mapping[str, Any]] = {}
    for row in point_rows:
        base_key = (row.get("acquisition_id"), row.get("start_s"), row.get("end_s"))
        point_by_acquisition[base_key].append(row)
        point_by_coordinate[base_key + (
            round(float(row["point_lat_deg"]), 12), round(float(row["point_lon_deg"]), 12)
        )].append(row)
        observation_id = row.get("observation_id")
        if observation_id is not None:
            point_by_observation[str(observation_id)] = row
    for index, row in enumerate(cell_rows):
        identifier = str(row.get("cell_index"))
        source = dict(row)
        cell_extra = _safe_json(row.get("extra_json"), "cell extra_json")
        source["metrics"] = _safe_json(row.get("metric_json"), "cell metric_json")
        base_candidates = point_by_acquisition.get((row.get("collection_id"), row.get("start_s"), row.get("end_s")), ())
        explicit_observation_id = cell_extra.get("observation_id")
        explicit_product_id = cell_extra.get("point_product_id")
        explicit_height = cell_extra.get("point_height_km")
        if explicit_observation_id is not None:
            point = point_by_observation.get(str(explicit_observation_id))
            if point is None:
                raise OptimizationMemberError(
                    f"imaging cell {identifier} references an unknown observation_id."
                )
            candidates = [point]
        elif explicit_product_id is not None:
            candidates = [
                candidate for candidate in base_candidates
                if str(candidate.get("point_product_id")) == str(explicit_product_id)
            ]
            if len(candidates) != 1:
                raise OptimizationMemberError(
                    f"imaging cell {identifier} point_product_id is ambiguous or unknown."
                )
            point = candidates[0]
        else:
            candidates = point_by_coordinate.get(
                (row.get("collection_id"), row.get("start_s"), row.get("end_s"),
                 round(float(row["point_lat_deg"]), 12), round(float(row["point_lon_deg"]), 12)),
                (),
            )
            if explicit_height is not None:
                candidates = [
                    candidate for candidate in candidates
                    if _same_number(candidate.get("point_height_km", 0.0), explicit_height)
                ]
            coordinate_matches = candidates
            point = coordinate_matches[0] if len(coordinate_matches) == 1 else None
        if point is not None:
            if point not in base_candidates:
                raise OptimizationMemberError(
                    f"imaging cell {identifier} witness does not match its collection and interval."
                )
            if not (
                _same_number(point.get("point_lat_deg"), row.get("point_lat_deg"))
                and _same_number(point.get("point_lon_deg"), row.get("point_lon_deg"))
            ):
                raise OptimizationMemberError(
                    f"imaging cell {identifier} witness coordinates conflict with the cell."
                )
            if explicit_height is not None and not _same_number(point.get("point_height_km", 0.0), explicit_height):
                raise OptimizationMemberError(
                    f"imaging cell {identifier} witness height conflicts with the cell."
                )
            if explicit_product_id is not None and str(point.get("point_product_id")) != str(explicit_product_id):
                raise OptimizationMemberError(
                    f"imaging cell {identifier} witness point_product_id conflicts with the cell."
                )
            if explicit_observation_id is not None and str(point.get("observation_id")) != str(explicit_observation_id):
                raise OptimizationMemberError(
                    f"imaging cell {identifier} witness observation_id conflicts with the cell."
                )
        if point is not None:
            source["observation_id"] = point.get("observation_id")
            source["acquisition_id"] = point.get("acquisition_id", row.get("collection_id"))
            source["quality"] = _safe_json(point.get("quality_json"), "observation quality_json")
            source["provenance"] = _safe_json(point.get("provenance_json"), "observation provenance_json")
            for key in ("coarser_axis_m", "resolution_axis_1_m", "resolution_axis_2_m", "snr_db", "cnr_db", "scr_db", "nesz_db"):
                if point.get(key) is not None:
                    source[key] = point[key]
        cell = ensure_cell(identifier, source, index)
        disposition = str(row.get("disposition", "unknown")).strip().lower()
        metrics = _row_metrics(source)
        source["metrics"] = metrics
        item = _interval(source, horizon=(start_s, end_s), status=disposition or "unknown", source=source)
        if disposition in qualified_dispositions:
            assessed_status, assessment = _imaging_quality_assessment(source, disposition, metrics, gate, quality_gate)
            if assessed_status == "qualifying":
                source["completion_source"] = "recorded_observation"
                item["evidence"]["completion_source"] = source["completion_source"]
                item["evidence"]["metrics"] = metrics
                item["evidence"]["gate"] = assessment.get("gate", {})
                item["completion_event"] = True
                cell["qualified"].append(item)
                cell["completion_events"].append(item)
            elif assessed_status == "unknown":
                item["status"] = "unknown"
                item["evidence"] = assessment
                cell["unknown"].append(item)
            else:
                item["status"] = "nonqualifying"
                item["evidence"] = assessment
                cell["evidence"].setdefault("nonqualifying", []).append(item)
        elif disposition in unknown_dispositions:
            cell["unknown"].append(item)
        else:
            # A declared failed quality gate is a known non-qualifying event,
            # and therefore contributes no opportunity interval.  Preserve it
            # as evidence without turning it into an unknown span.
            cell["evidence"].setdefault("nonqualifying", []).append(dict(item))
    # A grid cell row is the denominator record.  Point observations are
    # joined above for their metrics and witnesses, then omitted as separate
    # literal cells so a grid cannot be inflated by non-denominator targets.
    for index, row in enumerate(point_rows):
        if grid_denominator:
            continue
        # Point products can be literal targets, while cell products are the
        # map representation.  Keep both forms addressable by stable IDs.
        latitude, longitude = _coordinates(row, name=f"imaging point {index}")
        if latitude is None or longitude is None:
            raise OptimizationMemberError("literal imaging observations require coordinates.")
        identifier = _literal_id(latitude, longitude, float(row.get("point_height_km", 0.0)))
        cell = ensure_cell(identifier, row, index)
        disposition = str(row.get("disposition", "unknown")).strip().lower()
        source = dict(row)
        metrics = _row_metrics(source)
        source["metrics"] = metrics
        item = _interval(source, horizon=(start_s, end_s), status=disposition or "unknown", source=source)
        if disposition in qualified_dispositions:
            assessed_status, assessment = _imaging_quality_assessment(source, disposition, metrics, gate, quality_gate)
            if assessed_status == "qualifying":
                source["completion_source"] = "recorded_observation"
                item["evidence"]["completion_source"] = source["completion_source"]
                item["evidence"]["metrics"] = metrics
                item["evidence"]["gate"] = assessment.get("gate", {})
                item["completion_event"] = True
                cell["qualified"].append(item)
                cell["completion_events"].append(item)
            elif assessed_status == "unknown":
                item["status"] = "unknown"
                item["evidence"] = assessment
                cell["unknown"].append(item)
            else:
                item["status"] = "nonqualifying"
                item["evidence"] = assessment
                cell["evidence"].setdefault("nonqualifying", []).append(item)
        elif disposition in unknown_dispositions:
            cell["unknown"].append(item)
        else:
            cell["evidence"].setdefault("nonqualifying", []).append(dict(item))
    # Materialized evaluated points prove membership even when the evaluator
    # returned no row for a location.  Such a location is unresolved for fleet
    # scoring, so preserve a full unknown horizon.
    for index, row in enumerate(evaluated_rows):
        if grid_denominator:
            continue
        latitude, longitude = _coordinates(row, name=f"evaluated point {index}")
        if latitude is None or longitude is None:
            raise OptimizationMemberError("evaluated imaging points require coordinates.")
        identifier = _literal_id(latitude, longitude, float(row.get("point_height_km", 0.0)))
        cell = ensure_cell(identifier, row, index)
        if not cell["qualified"] and not cell["unknown"]:
            cell["unknown"].append({
                "start_s": start_s, "end_s": end_s, "completion_s": end_s,
                "status": "unknown", "evidence": {"reason": "no_observation_row"},
            })
    # A product with no materialized membership cannot establish global
    # no-coverage.  Leave the list empty, which the optimizer interprets as no
    # cells available in this member product.
    return _base_result(member_id=member_id, manifest=manifest, epoch=epoch, start_s=start_s, end_s=end_s,
                        semantics=semantics, gate=gate, grid=grid, cells=list(groups.values()),
                        product_kind="imaging")


def load_member(product_dir: str | Path, *, member_id: str) -> dict[str, Any]:
    """Load one immutable imaging or quality product for fleet scoring.

    ``product_dir`` must contain exactly one recognized OEL product manifest.
    The returned mapping is JSON-safe and contains interval witnesses for each
    represented cell.  Products with a missing UTC epoch return ``epoch=None``
    so a caller can issue a clear cross-member compatibility error.
    """

    identifier = _text(member_id, "member_id")
    root = Path(product_dir).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise OptimizationMemberError("product_dir must be a real directory.")
    quality_manifest = root / QUALITY_MANIFEST_NAME
    imaging_manifest = root / MANIFEST_NAME
    if quality_manifest.is_file() and imaging_manifest.is_file():
        raise OptimizationMemberError("product_dir contains both quality and imaging manifests.")
    if quality_manifest.is_file():
        return _load_quality_member(root, identifier)
    if imaging_manifest.is_file():
        return _load_imaging_member(root, identifier)
    raise OptimizationMemberError("product_dir is not an OEL imaging or quality product.")


def validate_member_compatibility(members: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate shared grid, epoch, horizon, semantics, and quality gate.

    This helper is intentionally small and deterministic so optimizer routes
    can call it before launching a campaign.  It does not compare payload
    physics beyond the normalized gate, which remains part of the member
    evidence identity.
    """

    if not members:
        raise OptimizationMemberError("At least one member is required.")
    required = {"grid", "epoch", "start_s", "end_s", "semantics", "gate", "cells"}
    for index, member in enumerate(members):
        missing = sorted(required - set(member))
        if missing:
            raise OptimizationMemberError(f"member[{index}] is missing fields: {', '.join(missing)}")
    first = members[0]
    def canonical(value: Any, name: str) -> str:
        try:
            return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise OptimizationMemberError(f"member {name} is not JSON-safe.") from exc

    def domain(member: Mapping[str, Any]) -> str:
        cells = member.get("cells")
        if not isinstance(cells, list):
            raise OptimizationMemberError("member cells must be a list.")
        records = []
        for cell in cells:
            if not isinstance(cell, Mapping) or not isinstance(cell.get("id"), str):
                raise OptimizationMemberError("member cells require stable string IDs.")
            records.append({
                "id": cell["id"],
                "cell_index": cell.get("cell_index"),
                "latitude_deg": cell.get("latitude_deg"),
                "longitude_deg": cell.get("longitude_deg"),
                "weight": cell.get("weight"),
            })
        return canonical(sorted(records, key=lambda item: item["id"]), "cell domain")

    def gate_signature(member: Mapping[str, Any], *, require_resolution_definition: bool) -> str:
        gate = member.get("gate")
        if not isinstance(gate, Mapping):
            raise OptimizationMemberError("member gate must be a mapping.")
        thresholds = gate.get("thresholds", {})
        if not isinstance(thresholds, Mapping):
            raise OptimizationMemberError("member gate thresholds must be a mapping.")
        resolution_metrics = {
            "coarser_axis_m", "resolution_axis_1_m", "resolution_axis_2_m",
            "ground_range_m", "azimuth_m", "ground_azimuth_m", "range_projection_m",
        }
        ground_resolution_metrics = {
            "coarser_axis_m", "resolution_axis_1_m", "resolution_axis_2_m",
            "ground_range_m", "azimuth_m", "ground_azimuth_m", "range_projection_m",
        }
        uses_ground_resolution = bool(resolution_metrics.intersection(thresholds))
        criterion = gate.get("resolution_criterion")
        convention = gate.get("ground_resolution_convention")
        if require_resolution_definition and uses_ground_resolution and (
            not isinstance(criterion, str) or not criterion.strip()
        ):
            raise OptimizationMemberError(
                "A numeric ground-resolution fleet gate requires a declared resolution criterion."
            )
        if require_resolution_definition and uses_ground_resolution and bool(ground_resolution_metrics.intersection(thresholds)):
            raw_modes = []
            if gate.get("sensor_mode") is not None:
                raw_modes.append(gate.get("sensor_mode"))
            if isinstance(gate.get("sensor_modes"), (list, tuple, set)):
                raw_modes.extend(gate.get("sensor_modes"))
            modes = {str(mode).strip().lower() for mode in raw_modes if str(mode).strip()}
            sar_mode = bool(modes.intersection({"sar", "stripmap", "spotlight"}))
            # EO resolution definitions have no SAR ground-response
            # convention; a declared EO mode plus a criterion is sufficient.
            # An unlabelled or SAR member must carry the physical convention
            # so a fleet cannot compare incompatible ground widths silently.
            if (sar_mode or not modes) and (not isinstance(convention, str) or not convention.strip()):
                raise OptimizationMemberError(
                    "A numeric ground-resolution fleet gate requires a declared resolution convention."
                )
        # Sensor mode remains in each member's gate and witness provenance.
        # It is deliberately excluded here because stripmap and spotlight,
        # or EO payload variants, can share a physically comparable metric
        # definition and threshold.
        return canonical({
            "thresholds": dict(thresholds),
            "threshold_directions": gate.get("threshold_directions", {}),
            "resolution_criterion": criterion,
            "ground_resolution_convention": convention,
            "metric_domain": gate.get("metric_domain", sorted(thresholds)),
        }, "gate")

    common = {
        "grid": canonical(first["grid"], "grid"),
        "domain": domain(first),
        "epoch": first["epoch"],
        "start_s": float(first["start_s"]),
        "end_s": float(first["end_s"]),
        "semantics": first["semantics"],
        "gate": gate_signature(first, require_resolution_definition=len(members) > 1),
    }
    for index, member in enumerate(members[1:], start=1):
        candidate = {
            "grid": canonical(member["grid"], "grid"),
            "domain": domain(member),
            "epoch": member["epoch"],
            "start_s": float(member["start_s"]),
            "end_s": float(member["end_s"]),
            "semantics": member["semantics"],
            "gate": gate_signature(member, require_resolution_definition=len(members) > 1),
        }
        for key, expected in common.items():
            if candidate[key] != expected:
                raise OptimizationMemberError(f"member[{index}] is incompatible in {key}.")
    if common["epoch"] is None:
        raise OptimizationMemberError("all members require an explicit canonical UTC epoch.")
    return {
        "grid": first["grid"], "epoch": common["epoch"], "start_s": common["start_s"],
        "end_s": common["end_s"], "semantics": first["semantics"], "gate": first["gate"],
        "member_count": len(members),
    }


__all__ = [
    "MEMBER_EVIDENCE_CONTRACT",
    "MEMBER_EVIDENCE_VERSION",
    "OptimizationMemberError",
    "load_member",
    "validate_member_compatibility",
]
