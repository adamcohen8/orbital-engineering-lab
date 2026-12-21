"""Project a bounded B reconstruction into an analyst-visible C history.

The reconstruction packet is a sealed, as-of result.  This module deliberately
does not reopen source files or re-run an estimator.  It validates the packet,
removes implementation and evaluator metadata, and emits two small products
that can be copied into an investigation record.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from sim.estimation.augmented_dynamics import canonical_digest

SCHEMA = "oel.orbint.reconstruction.v1"
SOURCES_SCHEMA = "oel.orbint.investigation_sources.v1"
HISTORY_SCHEMA = "oel.orbint.investigation_history.v1"
RECEIPT_SCHEMA = "oel.orbint.investigation_history_receipt.v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN = re.compile(
    r"(?:answer[ _-]?key|evaluator|ground[ _-]?truth|hidden|oracle|secret|"
    r"truth[ _-]?state|generator[ _-]?label|future[ _-]?data)",
    re.IGNORECASE,
)
_STATUSES = {"unique", "duplicate", "conflict", "separate", "outside_validity"}
_KINDS = {"observation", "catalog", "ephemeris", "context", "attitude"}
_COMPARISONS = {
    "not_native",
    "no_fit",
    "no_fit_observations",
    "shared_input",
    "unknown_lineage",
    "no_unique_rows",
    "related_check",
    "candidate",
}
_COVERAGE_FIELDS = {"epochs", "first_s", "last_s", "gaps_s"}
_SEGMENT_FIELDS = {"id", "stream", "first_s", "count", "last_s"}
_RECONSTRUCTION_FIELDS = {
    "schema",
    "object_id",
    "epoch_utc",
    "time_basis",
    "gap_s",
    "interpolation",
    "mode",
    "cutoff_s",
    "limit",
    "sources",
    "rows",
    "counts",
    "candidate_checks",
}
_SOURCE_FIELDS = (
    "id",
    "role",
    "format",
    "native_id",
    "identity_basis",
    "instrument",
    "frame",
    "parents",
    "group",
    "available_s",
    "errors",
    "corrections",
    "ancestors",
    "kind",
    "related",
    "counts",
    "rows",
    "coverage",
    "usable_coverage",
    "segments",
    "known_lineage",
    "comparison",
    "receiver",
)
_SOURCE_INPUT_FIELDS = set(_SOURCE_FIELDS) | {
    "file",
    "sha256",
    "metadata",
    "radio_units",
    "index",
    "solution",
}
_ROW_FIELDS = (
    "source",
    "row",
    "record_id",
    "epoch",
    "time_system",
    "time_s",
    "stream",
    "value",
    "units",
    "status",
    "first",
    "segment",
    "block",
    "index",
    "boundary",
    "valid_until_s",
    "usable",
)


def _fail(message: str) -> None:
    raise ValueError(message)


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail(f"{field} must be finite numeric data")
    return float(value)


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{field} must be non-empty text")
    return value


def _nonnegative_int(value: Any, field: str) -> int:
    if type(value) is not int or value < 0:
        _fail(f"{field} must be a nonnegative integer")
    return value


def _mapping(value: Any, fields: set[str], field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        _fail(f"{field} has unsupported nested fields")
    if any(not isinstance(key, str) for key in value):
        _fail(f"{field} has unsupported nested fields")
    return value


def _source_refs(value: Any, source_ids: set[str], field: str, *, nullable: bool = False) -> Any:
    if nullable and value is None:
        return None
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        _fail(f"{field} has invalid source references")
    if len(set(value)) != len(value):
        _fail(f"{field} has invalid source references")
    for item in value:
        if item not in source_ids:
            # Do not put an untrusted nested ID in a diagnostic.
            _fail(f"{field} has an unknown source reference")
    return value


def _counts(value: Any, field: str) -> dict[str, int]:
    if not isinstance(value, Mapping):
        _fail(f"{field} must be a status-count map")
    if any(not isinstance(key, str) or key not in _STATUSES for key in value):
        _fail(f"{field} has unsupported statuses")
    result = {}
    for key, count in value.items():
        result[key] = _nonnegative_int(count, f"{field}.{key}")
    return result


def _coverage(value: Any, field: str) -> dict[str, Any]:
    coverage = _mapping(value, _COVERAGE_FIELDS, field)
    epochs = _nonnegative_int(coverage["epochs"], f"{field}.epochs")
    first = _finite(coverage["first_s"], f"{field}.first_s")
    last = _finite(coverage["last_s"], f"{field}.last_s")
    if epochs == 0 or first > last:
        _fail(f"{field} has invalid time coverage")
    gaps = coverage["gaps_s"]
    if not isinstance(gaps, list):
        _fail(f"{field}.gaps_s must be an array")
    checked = []
    for gap in gaps:
        if not isinstance(gap, list) or len(gap) != 2:
            _fail(f"{field}.gaps_s has invalid time coverage")
        start = _finite(gap[0], f"{field}.gaps_s")
        stop = _finite(gap[1], f"{field}.gaps_s")
        if start > stop:
            _fail(f"{field}.gaps_s has invalid time coverage")
        checked.append([start, stop])
    return dict(epochs=epochs, first_s=first, last_s=last, gaps_s=checked)


def _coverage_map(value: Any, field: str) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        _fail(f"{field} must be a stream coverage map")
    result = {}
    for stream, coverage in value.items():
        if not isinstance(stream, str) or not stream.strip():
            _fail(f"{field} has an invalid stream")
        result[stream] = _coverage(coverage, f"{field}.{stream}")
    return result


def _segments(value: Any, field: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        _fail(f"{field} must be an array")
    result = []
    ids = set()
    for item in value:
        segment = _mapping(item, _SEGMENT_FIELDS, field)
        segment_id = _nonnegative_int(segment["id"], f"{field}.id")
        if segment_id in ids:
            _fail(f"{field} has duplicate segment IDs")
        ids.add(segment_id)
        stream = _text(segment["stream"], f"{field}.stream")
        first = _finite(segment["first_s"], f"{field}.first_s")
        last = _finite(segment["last_s"], f"{field}.last_s")
        if first > last:
            _fail(f"{field} has invalid segment times")
        result.append(
            dict(
                id=segment_id,
                stream=stream,
                first_s=first,
                count=_nonnegative_int(segment["count"], f"{field}.count"),
                last_s=last,
            )
        )
    return result


def _check_public_values(value: Any, path: str = "packet") -> None:
    """Reject evaluator labels before any packet content is projected."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                _fail(f"{path} has a non-text key")
            if _FORBIDDEN.search(key):
                _fail(f"{path} contains evaluator-only field {key!r}")
            _check_public_values(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _check_public_values(child, f"{path}[{index}]")
    elif isinstance(value, str) and _FORBIDDEN.search(value):
        _fail(f"{path} contains evaluator-only text")
    elif isinstance(value, float) and not math.isfinite(value):
        _fail(f"{path} contains a non-finite number")


def _sealed(packet: Any, expected_sha256: str) -> dict[str, Any]:
    if not isinstance(packet, Mapping) or set(packet) != {"data", "sha256"}:
        _fail("Expected a sealed B reconstruction packet")
    if not isinstance(expected_sha256, str) or _SHA256.fullmatch(expected_sha256) is None:
        _fail("expected_sha256 must be a lowercase SHA-256 digest")
    packet_digest = packet["sha256"]
    if packet_digest != expected_sha256 or _SHA256.fullmatch(str(packet_digest)) is None:
        _fail("B reconstruction digest does not match expected_sha256")
    data = packet["data"]
    if not isinstance(data, Mapping) or canonical_digest(data) != packet_digest:
        _fail("B reconstruction packet has an invalid digest")
    if data.get("schema") != SCHEMA:
        _fail("Expected an oel.orbint.reconstruction.v1 packet")
    _check_public_values(packet)
    return deepcopy(dict(data))


def _source_projection(
    source_id: str, source: Mapping[str, Any], cutoff_s: float, source_ids: set[str]
) -> dict[str, Any]:
    if not isinstance(source, Mapping):
        _fail(f"source {source_id!r} is not an object")
    if not set(source) <= _SOURCE_INPUT_FIELDS:
        _fail("B source has unsupported fields")
    if source.get("id") != source_id:
        _fail(f"source {source_id!r} has an inconsistent identity")
    if source.get("format") == "od" or source.get("kind") == "od":
        _fail("OD products cannot enter an analyst-visible as-of history")
    available = source.get("available_s")
    if available is None or _finite(available, f"source {source_id}.available_s") > cutoff_s:
        _fail(f"source {source_id!r} is not available at the declared cutoff")
    if not isinstance(source.get("role"), str) or source.get("role") not in {
        "fit",
        "check",
        "reference",
        "context",
    }:
        _fail(f"source {source_id!r} has an invalid role")
    if not isinstance(source.get("kind"), str) or source.get("kind") not in _KINDS:
        _fail("B source has an unsupported kind")
    if source.get("parents") is not None:
        _source_refs(source.get("parents"), source_ids, "source parents", nullable=True)
    _source_refs(source.get("ancestors"), source_ids, "source ancestors")
    _source_refs(source.get("related"), source_ids, "source related")
    if source.get("group") is not None:
        _text(source.get("group"), f"source {source_id}.group")
    for field in ("identity_basis", "instrument", "frame", "errors", "corrections", "kind"):
        if field in source:
            _text(source[field], f"source {source_id}.{field}")
    if "receiver" in source:
        _text(source["receiver"], f"source {source_id}.receiver")
    if "known_lineage" in source and not isinstance(source["known_lineage"], bool):
        _fail("source known_lineage must be boolean")
    if "comparison" in source and (
        not isinstance(source["comparison"], str) or source["comparison"] not in _COMPARISONS
    ):
        _fail("source has an unsupported comparison disposition")
    source_counts = _counts(source.get("counts"), f"source {source_id}.counts")
    source_coverage = _coverage(source.get("coverage"), f"source {source_id}.coverage")
    usable_coverage = _coverage_map(source.get("usable_coverage"), f"source {source_id}.usable_coverage")
    segments = _segments(source.get("segments"), f"source {source_id}.segments")
    row_count = _nonnegative_int(source.get("rows"), f"source {source_id}.rows")
    digest = source.get("sha256")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        _fail("source digest is not a lowercase SHA-256 digest")
    result: dict[str, Any] = {}
    for field in _SOURCE_FIELDS:
        if field in source and field not in {
            "id",
            "format",
            "native_id",
            "available_s",
            "counts",
            "coverage",
            "usable_coverage",
            "segments",
        }:
            result[field] = deepcopy(source[field])
    result.update(
        id=source_id,
        format=_text(source.get("format"), f"source {source_id}.format"),
        native_id=_text(source.get("native_id"), f"source {source_id}.native_id"),
        available_s=float(available),
        counts=source_counts,
        rows=row_count,
        coverage=source_coverage,
        usable_coverage=usable_coverage,
        segments=segments,
    )
    # A file path is intentionally absent.  The source ID and digest bind the
    # retained evidence without exposing the analyst's filesystem layout.
    result["source_digest"] = digest
    return result


def _row_projection(row: Mapping[str, Any], source_ids: set[str], cutoff_s: float) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        _fail("history rows must be objects")
    source_id = row.get("source")
    if not isinstance(source_id, str) or source_id not in source_ids:
        _fail("history row refers to a source outside the visible cutoff")
    index = row.get("row")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        _fail("history row crosswalk must use a nonnegative integer row")
    time_s = _finite(row.get("time_s"), f"row {source_id}:{index}.time_s")
    if time_s > cutoff_s:
        _fail("history row is newer than its declared cutoff")
    status = row.get("status")
    if not isinstance(status, str) or status not in _STATUSES:
        _fail(f"row {source_id}:{index} has an invalid status")
    for field in ("epoch", "time_system", "stream"):
        _text(row.get(field), f"row {source_id}:{index}.{field}")
    if "value" not in row or "units" not in row:
        _fail(f"row {source_id}:{index} is missing native value or units")
    result = {
        "source": source_id,
        "row": index,
        "record_id": f"{source_id}:{index}",
        "epoch": row["epoch"],
        "time_system": row["time_system"],
        "time_s": time_s,
        "stream": row["stream"],
        "value": deepcopy(row["value"]),
        "units": deepcopy(row["units"]),
        "status": status,
    }
    for field in _ROW_FIELDS:
        if field in result or field not in row or field == "record_id":
            continue
        result[field] = deepcopy(row[field])
    if "first" in result:
        first = result["first"]
        if (
            not isinstance(first, list)
            or len(first) != 2
            or not isinstance(first[0], str)
            or first[0] not in source_ids
            or type(first[1]) is not int
            or first[1] < 0
        ):
            _fail("history row has an invalid duplicate crosswalk")
    for field in ("block", "index", "segment"):
        if field in result:
            _nonnegative_int(result[field], f"row {source_id}:{index}.{field}")
    for field in ("boundary", "usable"):
        if field in result and not isinstance(result[field], bool):
            _fail(f"row {source_id}:{index}.{field} must be boolean")
    if "valid_until_s" in result:
        valid_until = _finite(result["valid_until_s"], f"row {source_id}:{index}.valid_until_s")
        if valid_until < time_s:
            _fail("history row validity ends before its sample time")
    return result


_SOURCE_REQUIRED_OUTPUT = {
    "id",
    "role",
    "format",
    "native_id",
    "frame",
    "instrument",
    "parents",
    "group",
    "available_s",
    "errors",
    "corrections",
    "ancestors",
    "kind",
    "related",
    "counts",
    "rows",
    "coverage",
    "usable_coverage",
    "segments",
    "known_lineage",
    "source_digest",
}
_SOURCE_OUTPUT_FIELDS = _SOURCE_REQUIRED_OUTPUT | {"identity_basis", "comparison", "receiver"}
_SOURCE_PRODUCT_FIELDS = {
    "schema",
    "object_id",
    "epoch_utc",
    "cutoff_s",
    "gap_s",
    "time_basis",
    "source_reconstruction_sha256",
    "items",
}
_HISTORY_PRODUCT_FIELDS = {
    "schema",
    "object_id",
    "epoch_utc",
    "cutoff_s",
    "gap_s",
    "time_basis",
    "interpolation",
    "source_reconstruction_sha256",
    "source_ids",
    "rows",
    "counts",
    "candidate_checks",
    "coverage",
    "limit",
    "receipt",
}
_RECEIPT_FIELDS = {"schema", "input_reconstruction_sha256", "projection_sha256"}
_VISIBLE_FORBIDDEN_FIELDS = {"file", "path", "header", "metadata", "estimate", "point", "raw"}


def _check_visible(value: Any, path: str = "projection") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str) or key.lower() in _VISIBLE_FORBIDDEN_FIELDS:
                _fail("projection contains a non-visible field")
            _check_visible(child, path + "." + key)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_visible(child, path)
    _check_public_values(value, path)


def _validate_projection_source(
    source_id: str, source: Mapping[str, Any], source_ids: set[str], cutoff_s: float
) -> None:
    if (
        not isinstance(source, Mapping)
        or set(source) - _SOURCE_OUTPUT_FIELDS
        or not _SOURCE_REQUIRED_OUTPUT <= set(source)
    ):
        _fail("stored source projection has unsupported fields")
    if source.get("id") != source_id:
        _fail("stored source projection has inconsistent source identity")
    if not isinstance(source.get("role"), str) or source.get("role") not in {
        "fit",
        "check",
        "reference",
        "context",
    }:
        _fail("stored source projection has an invalid role")
    if not isinstance(source.get("kind"), str) or source.get("kind") not in _KINDS:
        _fail("stored source projection has an unsupported kind")
    for field in ("format", "native_id", "frame", "instrument", "errors", "corrections", "kind"):
        _text(source.get(field), f"stored source {field}")
    if "identity_basis" in source:
        _text(source["identity_basis"], "stored source identity_basis")
    if "receiver" in source:
        _text(source["receiver"], "stored source receiver")
    if source.get("group") is not None:
        _text(source["group"], "stored source group")
    _source_refs(source.get("parents"), source_ids, "stored source parents", nullable=True)
    _source_refs(source.get("ancestors"), source_ids, "stored source ancestors")
    _source_refs(source.get("related"), source_ids, "stored source related")
    if "comparison" in source and (
        not isinstance(source["comparison"], str) or source["comparison"] not in _COMPARISONS
    ):
        _fail("stored source has an unsupported comparison disposition")
    if not isinstance(source.get("known_lineage"), bool):
        _fail("stored source known_lineage must be boolean")
    available = _finite(source.get("available_s"), "stored source available_s")
    if available > cutoff_s:
        _fail("stored source is newer than its declared cutoff")
    digest = source.get("source_digest")
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        _fail("stored source has an invalid source digest")
    _counts(source.get("counts"), "stored source counts")
    row_count = _nonnegative_int(source.get("rows"), "stored source rows")
    _coverage(source.get("coverage"), "stored source coverage")
    _coverage_map(source.get("usable_coverage"), "stored source usable_coverage")
    _segments(source.get("segments"), "stored source segments")
    if len(source_ids) < 1 or source_id not in source_ids:
        _fail("stored source identity is outside the source product")
    if row_count < 0:
        _fail("stored source row count is invalid")


def validate_projection(sources: Mapping[str, Any], history: Mapping[str, Any]) -> None:
    """Validate a persisted source/history pair without reopening B inputs.

    The check is intentionally independent of ``history_products``: callers
    loading a stored C pair can verify its receipt, identity crosswalk and
    as-of boundary without having the original source manifest or raw files.
    It raises ``ValueError`` on any mismatch and returns ``None`` on success.
    """

    if not isinstance(sources, Mapping) or set(sources) != _SOURCE_PRODUCT_FIELDS:
        _fail("stored source projection has an invalid shape")
    if not isinstance(history, Mapping) or set(history) != _HISTORY_PRODUCT_FIELDS:
        _fail("stored history projection has an invalid shape")
    if sources.get("schema") != SOURCES_SCHEMA or history.get("schema") != HISTORY_SCHEMA:
        _fail("stored projection has an invalid schema")
    for product in (sources, history):
        _text(product.get("object_id"), "stored projection object_id")
        _text(product.get("epoch_utc"), "stored projection epoch_utc")
        _text(product.get("time_basis"), "stored projection time_basis")
        _finite(product.get("cutoff_s"), "stored projection cutoff_s")
        _finite(product.get("gap_s"), "stored projection gap_s")
        if product["gap_s"] <= 0:
            _fail("stored projection gap_s must be positive")
        if (
            not isinstance(product.get("source_reconstruction_sha256"), str)
            or _SHA256.fullmatch(product["source_reconstruction_sha256"]) is None
        ):
            _fail("stored projection has an invalid reconstruction digest")
    if sources["object_id"] != history["object_id"] or sources["epoch_utc"] != history["epoch_utc"]:
        _fail("stored projection identity mismatch")
    if sources["cutoff_s"] != history["cutoff_s"] or sources["gap_s"] != history["gap_s"]:
        _fail("stored projection time-bound mismatch")
    if sources["time_basis"] != history["time_basis"]:
        _fail("stored projection time-basis mismatch")
    if sources["source_reconstruction_sha256"] != history["source_reconstruction_sha256"]:
        _fail("stored projection reconstruction digest mismatch")
    source_ids = set(sources["items"]) if isinstance(sources.get("items"), Mapping) else set()
    if not source_ids or any(not isinstance(item, str) or not item.strip() for item in source_ids):
        _fail("stored source projection has invalid source IDs")
    if history.get("source_ids") != sorted(source_ids):
        _fail("stored history source IDs do not match source projection")
    for source_id, source in sources["items"].items():
        _validate_projection_source(source_id, source, source_ids, sources["cutoff_s"])
    rows = history.get("rows")
    if not isinstance(rows, list):
        _fail("stored history rows must be an array")
    crosswalk = set()
    for row in rows:
        if (
            not isinstance(row, Mapping)
            or set(row) - set(_ROW_FIELDS)
            or not {
                "source",
                "row",
                "record_id",
                "epoch",
                "time_system",
                "time_s",
                "stream",
                "value",
                "units",
                "status",
            }
            <= set(row)
        ):
            _fail("stored history row has unsupported fields")
        source_id = row["source"]
        if not isinstance(source_id, str) or source_id not in source_ids:
            _fail("stored history row has an unknown source")
        index = _nonnegative_int(row["row"], "stored history row index")
        if row.get("record_id") != f"{source_id}:{index}":
            _fail("stored history row identity mismatch")
        if (source_id, index) in crosswalk:
            _fail("stored history has duplicate source row crosswalks")
        crosswalk.add((source_id, index))
        time_s = _finite(row["time_s"], "stored history row time_s")
        if time_s > history["cutoff_s"]:
            _fail("stored history row is newer than its declared cutoff")
        for field in ("epoch", "time_system", "stream"):
            _text(row[field], f"stored history row {field}")
        if not isinstance(row["status"], str) or row["status"] not in _STATUSES:
            _fail("stored history row has an invalid status")
        for field in ("block", "index", "segment"):
            if field in row:
                _nonnegative_int(row[field], f"stored history row {field}")
        for field in ("boundary", "usable"):
            if field in row and not isinstance(row[field], bool):
                _fail("stored history row has an invalid boolean metadata field")
        if "valid_until_s" in row and _finite(row["valid_until_s"], "stored history row valid_until_s") < time_s:
            _fail("stored history row validity ends before its sample time")
        if "first" in row:
            first = row["first"]
            if (
                not isinstance(first, list)
                or len(first) != 2
                or not isinstance(first[0], str)
                or first[0] not in source_ids
                or type(first[1]) is not int
                or first[1] < 0
            ):
                _fail("stored history row has an invalid duplicate crosswalk")
    for row in rows:
        if "first" in row and (row["first"][0], row["first"][1]) not in crosswalk:
            _fail("stored history has a dangling duplicate crosswalk")
    expected_counts = dict(Counter(row["status"] for row in rows))
    if history.get("counts") != expected_counts:
        _fail("stored history counts do not match its rows")
    for source_id, source in sources["items"].items():
        own_rows = [row for row in rows if row["source"] == source_id]
        if not own_rows:
            _fail("stored source has no retained history rows")
        if source["rows"] != len(own_rows):
            _fail("stored source row count does not match history rows")
        if source["counts"] != dict(Counter(row["status"] for row in own_rows)):
            _fail("stored source counts do not match history rows")
        own_epochs = sorted({row["time_s"] for row in own_rows})
        expected_source_coverage = {
            "epochs": len(own_epochs),
            "first_s": own_epochs[0],
            "last_s": own_epochs[-1],
            "gaps_s": [[a, b] for a, b in zip(own_epochs, own_epochs[1:]) if b - a > sources["gap_s"]],
        }
        if source["coverage"] != expected_source_coverage:
            _fail("stored source coverage does not match history rows")
        segment_ids = {segment["id"] for segment in source["segments"]}
        segment_streams = {segment["stream"] for segment in source["segments"]}
        streams = {row["stream"] for row in own_rows}
        if not segment_streams <= streams:
            _fail("stored source segments refer to an unknown stream")
        if not set(source["usable_coverage"]) <= streams:
            _fail("stored source coverage refers to an unknown stream")
        if any("segment" in row and row["segment"] not in segment_ids for row in own_rows):
            _fail("stored history row refers to an unknown source segment")
    candidate_checks = history.get("candidate_checks")
    if not isinstance(candidate_checks, list) or candidate_checks != sorted(candidate_checks):
        _fail("stored history candidate checks are not canonical")
    if any(not isinstance(item, str) or item not in source_ids for item in candidate_checks):
        _fail("stored history candidate checks have an unknown source")
    coverage = _coverage(history.get("coverage"), "stored history coverage")
    if rows:
        epochs = sorted({_finite(row["time_s"], "stored history row time_s") for row in rows})
        expected_coverage = {
            "epochs": len(epochs),
            "first_s": epochs[0],
            "last_s": epochs[-1],
            "gaps_s": [[a, b] for a, b in zip(epochs, epochs[1:]) if b - a > history["gap_s"]],
        }
        if coverage != expected_coverage:
            _fail("stored history coverage does not match its rows")
    receipt = history.get("receipt")
    if not isinstance(receipt, Mapping) or set(receipt) != _RECEIPT_FIELDS or receipt.get("schema") != RECEIPT_SCHEMA:
        _fail("stored history receipt has an invalid shape")
    if receipt.get("input_reconstruction_sha256") != sources["source_reconstruction_sha256"]:
        _fail("stored history receipt has an inconsistent input digest")
    body = {"sources": deepcopy(dict(sources)), "history": deepcopy(dict(history))}
    body["history"].pop("receipt")
    if receipt.get("projection_sha256") != canonical_digest(body):
        _fail("stored history receipt digest mismatch")
    _check_visible(sources)
    _check_visible(history)


def history_products(packet: Mapping[str, Any], *, expected_sha256: str) -> dict[str, dict[str, Any]]:
    """Admit a sealed as-of B packet and return portable C source/history products.

    Only native, availability-bound reconstruction packets are admitted.  The
    function never reads a path or executes a solver, and it fails closed for
    retrospective packets, OD products, future rows, evaluator labels and
    unknown source or row fields that could bypass the visibility boundary.
    """

    data = _sealed(packet, expected_sha256)
    if data.get("mode") != "declared_delivery_cutoff" or data.get("cutoff_s") is None:
        _fail("C requires a declared as-of delivery cutoff")
    if set(data) != _RECONSTRUCTION_FIELDS:
        _fail("B reconstruction has unsupported fields")
    if data.get("interpolation") != "none":
        _fail("C only admits native, non-interpolated B history")
    cutoff_s = _finite(data["cutoff_s"], "cutoff_s")
    gap_s = _finite(data.get("gap_s"), "gap_s")
    if gap_s <= 0:
        _fail("gap_s must be positive")
    raw_sources = data.get("sources")
    raw_rows = data.get("rows")
    if not isinstance(raw_sources, Mapping) or not raw_sources:
        _fail("B packet has no visible sources")
    if not isinstance(raw_rows, list):
        _fail("B packet history rows must be an array")
    source_ids = set(raw_sources)
    if any(not isinstance(key, str) or not key.strip() for key in source_ids):
        _fail("B source IDs must be non-empty text")
    sources = {
        source_id: _source_projection(source_id, raw_sources[source_id], cutoff_s, source_ids)
        for source_id in sorted(source_ids)
    }
    rows = [_row_projection(row, source_ids, cutoff_s) for row in raw_rows]
    crosswalk = [(row["source"], row["row"]) for row in rows]
    if len(crosswalk) != len(set(crosswalk)):
        _fail("B history contains duplicate source row crosswalks")
    counts = dict(Counter(row["status"] for row in rows))
    declared_counts = data.get("counts")
    if not isinstance(declared_counts, Mapping) or dict(declared_counts) != counts:
        _fail("B history counts do not match its retained rows")
    for source_id, source in sources.items():
        own_counts = dict(Counter(row["status"] for row in rows if row["source"] == source_id))
        if source.get("counts") != own_counts:
            _fail(f"source {source_id!r} counts do not match its retained rows")
        own_rows = [row for row in rows if row["source"] == source_id]
        if source.get("rows") != len(own_rows):
            _fail("source row count does not match its retained rows")
        streams = {row["stream"] for row in own_rows}
        if not set(source["usable_coverage"]) <= streams:
            _fail("source coverage refers to an unknown stream")
        segment_ids = {segment["id"] for segment in source["segments"]}
        if not {segment["stream"] for segment in source["segments"]} <= streams:
            _fail("source segments refer to an unknown stream")
        for row in own_rows:
            if "segment" in row and row["segment"] not in segment_ids:
                _fail("history row refers to an unknown source segment")
    crosswalk_set = set(crosswalk)
    for row in rows:
        if "first" in row:
            first = row["first"]
            if (first[0], first[1]) not in crosswalk_set or (first[0], first[1]) == (row["source"], row["row"]):
                _fail("history row has a dangling duplicate crosswalk")
    rows.sort(key=lambda row: (row["time_s"], row["source"], row["row"]))
    epochs = sorted({row["time_s"] for row in rows})
    coverage = {
        "epochs": len(epochs),
        "first_s": epochs[0],
        "last_s": epochs[-1],
        "gaps_s": [[a, b] for a, b in zip(epochs, epochs[1:]) if b - a > gap_s],
    }
    source_product = {
        "schema": SOURCES_SCHEMA,
        "object_id": _text(data.get("object_id"), "object_id"),
        "epoch_utc": _text(data.get("epoch_utc"), "epoch_utc"),
        "cutoff_s": cutoff_s,
        "gap_s": gap_s,
        "time_basis": _text(data.get("time_basis"), "time_basis"),
        "source_reconstruction_sha256": expected_sha256,
        "items": sources,
    }
    candidate_checks = data.get("candidate_checks")
    if not isinstance(candidate_checks, list):
        _fail("B candidate checks must be an array")
    if any(not isinstance(item, str) or item not in source_ids for item in candidate_checks):
        _fail("B candidate checks refer to an unknown source")
    history_product = {
        "schema": HISTORY_SCHEMA,
        "object_id": source_product["object_id"],
        "epoch_utc": source_product["epoch_utc"],
        "cutoff_s": cutoff_s,
        "gap_s": gap_s,
        "time_basis": source_product["time_basis"],
        "interpolation": "none",
        "source_reconstruction_sha256": expected_sha256,
        "source_ids": sorted(sources),
        "rows": rows,
        "counts": counts,
        "candidate_checks": sorted(candidate_checks),
        "coverage": coverage,
        "limit": "As-of evidence projection only. It does not fit, smooth, score or establish intent.",
    }
    receipt_body = {"sources": source_product, "history": history_product}
    history_product["receipt"] = {
        "schema": RECEIPT_SCHEMA,
        "input_reconstruction_sha256": expected_sha256,
        "projection_sha256": canonical_digest(receipt_body),
    }
    products = {"sources": source_product, "history": history_product}
    validate_projection(**products)
    return products


__all__ = [
    "HISTORY_SCHEMA",
    "RECEIPT_SCHEMA",
    "SCHEMA",
    "SOURCES_SCHEMA",
    "history_products",
    "validate_projection",
]
