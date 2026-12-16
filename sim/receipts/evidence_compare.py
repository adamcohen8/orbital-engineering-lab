"""Fail-closed comparison of review evidence receipts."""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from .evidence_hash import (
    DEFAULT_ABSOLUTE_TOLERANCE,
    DEFAULT_RELATIVE_TOLERANCE,
    compare_canonical_values,
    iter_normalized_rows,
)
from .evidence_review import build_store_fingerprint, open_review_snapshot

COMPARISON_SCHEMA = "oel.receipt.comparison.v1"
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_CHECKPOINT_FIELDS = ("checkpoints", "numerical_checkpoints")
_REFERENCE_CONFLICT_GROUPS = (
    ("review_sha256",),
    ("semantic_sha256", "semantic_hash"),
    ("checkpoints", "numerical_checkpoints"),
    ("checkpoint_policy",),
)


def _reference_view(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = payload.get("reference")
    if isinstance(nested, Mapping):
        # A top-level review identity is the most convenient API, while the
        # executable YAML contract carries it under ``receipt.reference``.
        merged = dict(nested)
        for key, value in payload.items():
            if key not in merged and key in {
                "review_sha256",
                "semantic_sha256",
                "semantic_hash",
                "checkpoints",
                "numerical_checkpoints",
                "checkpoint_policy",
                "review_path",
                "review_relative_path",
                "output_dir",
            }:
                merged[key] = value
        return merged
    return payload


def _safe_equal(left: Any, right: Any) -> bool:
    """Compare JSON-shaped values without allowing exotic equality to escape."""

    try:
        result = left == right
    except Exception:
        return False
    return isinstance(result, bool) and result


def _reference_conflict_errors(payload: Mapping[str, Any], label: str) -> list[str]:
    """Reject duplicate identity fields that disagree across receipt layers.

    Executable receipts carry the evidence reference under ``reference`` while
    direct callers often pass the reference itself.  The old merge behavior
    preferred the nested value and silently discarded a conflicting duplicate,
    allowing a tampered receipt to compare as exact.
    """

    sources: list[Mapping[str, Any]] = [payload]
    nested = payload.get("reference")
    if isinstance(nested, Mapping):
        sources.append(nested)
    errors: list[str] = []
    for group in _REFERENCE_CONFLICT_GROUPS:
        values: list[tuple[str, str, Any]] = []
        for source_index, source in enumerate(sources):
            source_name = "top-level" if source_index == 0 else "reference"
            for key in group:
                if key in source:
                    values.append((source_name, key, source[key]))
        if not values:
            continue
        baseline = values[0][2]
        if any(not _safe_equal(baseline, value) for _, _, value in values[1:]):
            names = ", ".join(f"{source}.{key}" for source, key, _ in values)
            errors.append(f"{label} evidence identity fields disagree: {names}")
    return errors


def _checkpoint_key(item: Mapping[str, Any]) -> tuple[Any, ...] | None:
    metric = item.get("metric")
    if not isinstance(metric, str) or not metric:
        return None
    key = (
        metric,
        item.get("table"),
        item.get("column"),
        item.get("object_id"),
        item.get("case_id"),
        item.get("unit"),
        item.get("frame"),
        item.get("schema"),
        item.get("kind"),
    )
    try:
        hash(key)
    except TypeError:
        return None
    return key


def _checkpoint_items(payload: Mapping[str, Any], *, label: str) -> tuple[list[Mapping[str, Any]], list[str]]:
    """Read both checkpoint aliases and retain malformed entries as errors."""

    present: list[tuple[str, Any]] = [(field, payload[field]) for field in _CHECKPOINT_FIELDS if field in payload]
    errors: list[str] = []
    lists: list[tuple[str, list[Any]]] = []
    for field, raw in present:
        if not isinstance(raw, list):
            errors.append(f"{label} {field} is not a list")
            continue
        lists.append((field, raw))
    if len(lists) == 2 and not _safe_equal(lists[0][1], lists[1][1]):
        errors.append(f"{label} checkpoint aliases disagree")
    if not lists:
        return [], errors
    items: list[Mapping[str, Any]] = []
    for index, item in enumerate(lists[0][1]):
        if not isinstance(item, Mapping):
            errors.append(f"{label} checkpoint[{index}] is not an object")
            continue
        if not isinstance(item.get("metric"), str) or not item.get("metric"):
            errors.append(f"{label} checkpoint[{index}] has missing or invalid metric")
        if "value" not in item:
            errors.append(f"{label} checkpoint[{index}] has no value")
        items.append(item)
    return items, errors


def _numeric_equal(expected: Any, actual: Any, tolerance: Mapping[str, Any]) -> tuple[bool, str | None]:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected == actual, None if expected == actual else "discrete value differs"
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        # Counts and classifications are intentionally exact.  Numeric
        # summaries use tolerance only for their floating-point statistics.
        if isinstance(expected, int) and isinstance(actual, int):
            return expected == actual, None if expected == actual else "discrete count differs"
        try:
            left = float(expected)
            right = float(actual)
            absolute = float(tolerance.get("absolute", DEFAULT_ABSOLUTE_TOLERANCE))
            relative = float(tolerance.get("relative", DEFAULT_RELATIVE_TOLERANCE))
        except (TypeError, ValueError, OverflowError):
            return False, "invalid numerical checkpoint"
        if not all(map(lambda value: value == value and abs(value) != float("inf"), (left, right))):
            return False, "non-finite numerical checkpoint"
        limit = max(absolute, relative * max(abs(left), abs(right)))
        return abs(left - right) <= limit, None if abs(left - right) <= limit else "numerical checkpoint differs"
    return expected == actual, None if expected == actual else "checkpoint values differ"


def _checkpoint_value_equal(expected: Any, actual: Any, tolerance: Mapping[str, Any]) -> tuple[bool, str | None]:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        if set(expected) != set(actual):
            return False, "checkpoint fields differ"
        for key in expected:
            if key == "tolerance":
                # The policy is metadata, not observed science, but it still
                # belongs to the signed checkpoint contract.  An earlier
                # implementation accepted any mapping here, so a receipt
                # could change its tolerance metadata and still compare exact.
                if not isinstance(expected[key], Mapping) or not isinstance(actual[key], Mapping):
                    return False, "invalid checkpoint tolerance policy"
                if dict(expected[key]) != dict(actual[key]):
                    return False, "checkpoint tolerance policies differ"
                continue
            equal, reason = _checkpoint_value_equal(expected[key], actual[key], tolerance)
            if not equal:
                return False, reason
        return True, None
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False, "checkpoint list lengths differ"
        for left, right in zip(expected, actual):
            equal, reason = _checkpoint_value_equal(left, right, tolerance)
            if not equal:
                return False, reason
        return True, None
    return _numeric_equal(expected, actual, tolerance)


def compare_checkpoints(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any]:
    """Compare the declared compact checkpoints and report coverage."""

    expected_items, expected_invalid = _checkpoint_items(expected, label="expected")
    actual_items, actual_invalid = _checkpoint_items(actual, label="actual")
    expected_map: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    actual_map: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    invalid: list[str] = expected_invalid + actual_invalid
    expected_policy = expected.get("checkpoint_policy")
    actual_policy = actual.get("checkpoint_policy")
    policy_equal = expected_policy == actual_policy
    if expected_policy is not None or actual_policy is not None:
        if not isinstance(expected_policy, Mapping) or not isinstance(actual_policy, Mapping):
            policy_equal = False
            invalid.append("checkpoint policy is missing or not an object")
        elif not policy_equal:
            invalid.append("checkpoint policies differ")
    for item in expected_items:
        key = _checkpoint_key(item)
        if key is None or key in expected_map:
            invalid.append("expected checkpoint has missing or duplicate identity")
        else:
            expected_map[key] = item
    for item in actual_items:
        key = _checkpoint_key(item)
        if key is None or key in actual_map:
            invalid.append("actual checkpoint has missing or duplicate identity")
        else:
            actual_map[key] = item
    matched: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []
    missing = []
    for key, item in sorted(expected_map.items(), key=lambda pair: repr(pair[0])):
        counterpart = actual_map.get(key)
        if counterpart is None:
            missing.append(list(key))
            continue
        tolerance = item.get("tolerance", {})
        actual_tolerance = counterpart.get("tolerance", {})
        if not isinstance(tolerance, Mapping):
            invalid.append(f"invalid tolerance policy for checkpoint {key!r}")
            continue
        if not isinstance(actual_tolerance, Mapping) or dict(actual_tolerance) != dict(tolerance):
            invalid.append(f"checkpoint tolerance policies differ for {key!r}")
            continue
        expected_value = item.get("value")
        actual_value = counterpart.get("value")
        equal, reason = _checkpoint_value_equal(expected_value, actual_value, tolerance)
        if equal:
            matched.append({"key": list(key), "reason": reason})
        else:
            differences.append({"key": list(key), "reason": reason})
    untested_actual = [list(key) for key in sorted(set(actual_map) - set(expected_map), key=repr)]
    return {
        "schema": "oel.review.checkpoint-comparison.v1",
        "matched": len(matched),
        "expected_count": len(expected_map),
        "actual_count": len(actual_map),
        "missing": missing,
        "untested_actual": untested_actual,
        "differences": differences,
        "invalid": invalid,
        "policy_equal": policy_equal,
        "all_expected_matched": bool(expected_map)
        and policy_equal
        and not missing
        and not differences
        and not invalid
        and not untested_actual,
        "covered": [item["key"] for item in matched],
    }


def _table_descriptors(connection: Any) -> dict[str, list[dict[str, Any]]]:
    rows = connection.execute(
        "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    output: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        table = str(row[0])
        name = '"' + table.replace('"', '""') + '"'
        info = connection.execute(f"PRAGMA table_info({name})").fetchall()
        output[table] = [
            {"name": str(item[1]), "type": str(item[2] or ""), "notnull": bool(item[3]), "primary_key": int(item[5])}
            for item in info
        ]
    return output


def full_local_row_comparison(
    left: Mapping[str, Any], right: Mapping[str, Any], *, max_differences: int = 32
) -> dict[str, Any]:
    """Compare every local row when both review stores are available."""

    left_conn = left["connection"]
    right_conn = right["connection"]
    left_desc = _table_descriptors(left_conn)
    right_desc = _table_descriptors(right_conn)
    missing_tables = sorted(set(left_desc) - set(right_desc))
    unexpected_tables = sorted(set(right_desc) - set(left_desc))
    differences: list[dict[str, Any]] = []
    tolerated = 0
    compared_rows = 0
    for table in sorted(set(left_desc) & set(right_desc)):
        if left_desc[table] != right_desc[table]:
            differences.append({"table": table, "reason": "table descriptors differ"})
            continue
        left_rows = iter(iter_normalized_rows(left_conn, table, left_desc[table], output_dir=Path(left["output_dir"])))
        right_rows = iter(
            iter_normalized_rows(right_conn, table, right_desc[table], output_dir=Path(right["output_dir"]))
        )
        index = 0
        sentinel = object()
        while True:
            expected_row = next(left_rows, sentinel)
            actual_row = next(right_rows, sentinel)
            if expected_row is sentinel and actual_row is sentinel:
                break
            compared_rows += 1
            if expected_row is sentinel or actual_row is sentinel:
                if len(differences) < max_differences:
                    differences.append({"table": table, "reason": "row counts differ", "row_index": index})
                index += 1
                continue
            equal, reason = compare_canonical_values(expected_row, actual_row)
            if not equal:
                if len(differences) < max_differences:
                    differences.append({"table": table, "row_index": index, "reason": reason})
            elif reason is not None:
                tolerated += 1
            index += 1
    all_rows_equal = not missing_tables and not unexpected_tables and not differences and tolerated == 0
    return {
        "available": True,
        "schema": "oel.review.full-row-comparison.v1",
        "all_rows_equal": all_rows_equal,
        "compared_rows": compared_rows,
        "tolerated_numeric_differences": tolerated,
        "missing_tables": missing_tables,
        "unexpected_tables": unexpected_tables,
        "differences": differences,
        "truncated": len(differences) >= max_differences,
    }


@contextmanager
def _local_bindings(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> Iterator[tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]]:
    """Open paths carried by receipts, retaining both until comparison ends."""

    bindings: list[dict[str, Any] | None] = []
    errors: list[str] = []
    for label, payload in (("expected", expected), ("actual", actual)):
        path = payload.get("review_path")
        if path is None and payload.get("output_dir") is not None:
            path = str(payload["output_dir"])
        if not path:
            bindings.append(None)
            continue
        try:
            candidate = Path(str(path))
            # ``review_path`` points at .../<output>/review/run.sqlite; bind
            # the logical output root so path normalization is identical to
            # the original reference call.
            review_root = candidate.parent.parent if candidate.name.startswith("run.sqlite") else candidate
            manager = open_review_snapshot(review_root)
            binding = manager.__enter__()
            bindings.append({"manager": manager, **binding})
        except Exception as exc:  # local evidence is optional for compact handoffs
            bindings.append(None)
            errors.append(f"{label} local review store unavailable: {type(exc).__name__}: {exc}")
    try:
        yield bindings[0], bindings[1], errors
    finally:
        for binding in bindings:
            if binding is not None:
                binding["manager"].__exit__(None, None, None)


def _declared_digest(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) and _DIGEST_RE.fullmatch(value) else None


def _digest_errors(payload: Mapping[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    for key in ("review_sha256", "semantic_sha256", "semantic_hash"):
        if key in payload and payload.get(key) is not None:
            value = payload.get(key)
            if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
                errors.append(f"{label} {key} is not a 64-character digest (lowercase hexadecimal required)")
    return errors


def _refresh_local_receipt(
    payload: Mapping[str, Any], binding: Mapping[str, Any] | None, *, label: str = "evidence"
) -> list[str]:
    if binding is None:
        return []
    try:
        fresh = build_store_fingerprint(binding)
    except Exception as exc:
        # A store can be changed after the receipt was created (including a
        # malformed sidecar).  Comparison is a validation surface and must
        # report that drift as a mismatch rather than raising out of the
        # receipt workflow.
        return [f"{label} retained local review store could not be fingerprinted: {type(exc).__name__}: {exc}"]
    errors: list[str] = []
    declared_review = _declared_digest(payload, "review_sha256")
    if declared_review is not None and declared_review != fresh.get("review_sha256"):
        errors.append("review_sha256 does not match the retained local review store")
    declared_semantic = _declared_digest(payload, "semantic_sha256") or _declared_digest(payload, "semantic_hash")
    if declared_semantic is not None and declared_semantic != fresh.get("semantic_sha256"):
        errors.append("semantic_sha256 does not match the retained local review store")
    return errors


def compare(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any]:
    """Compare two evidence references with explicit uncertainty states."""

    if not isinstance(expected, Mapping) or not isinstance(actual, Mapping):
        return {
            "schema": COMPARISON_SCHEMA,
            "status": "mismatch",
            "reason": "evidence references must be mappings",
            "details": {"errors": ["invalid evidence reference"]},
        }
    identity_conflicts = _reference_conflict_errors(expected, "expected") + _reference_conflict_errors(
        actual, "actual"
    )
    if identity_conflicts:
        return {
            "schema": COMPARISON_SCHEMA,
            "status": "mismatch",
            "reason": "conflicting evidence identity",
            "details": {"errors": identity_conflicts},
        }
    expected_view = _reference_view(expected)
    actual_view = _reference_view(actual)
    malformed = _digest_errors(expected_view, "expected") + _digest_errors(actual_view, "actual")
    if malformed:
        return {
            "schema": COMPARISON_SCHEMA,
            "status": "mismatch",
            "reason": "malformed evidence identity",
            "details": {"errors": malformed},
        }
    expected_raw = _declared_digest(expected_view, "review_sha256")
    actual_raw = _declared_digest(actual_view, "review_sha256")
    expected_semantic = _declared_digest(expected_view, "semantic_sha256") or _declared_digest(
        expected_view, "semantic_hash"
    )
    actual_semantic = _declared_digest(actual_view, "semantic_sha256") or _declared_digest(actual_view, "semantic_hash")
    if expected_raw is None and actual_raw is None:
        return {
            "schema": COMPARISON_SCHEMA,
            "status": "unverified",
            "reason": "neither evidence reference contains a review store identity",
            "details": {"errors": ["review store absent or unavailable"]},
        }
    if (expected_raw is None) != (actual_raw is None):
        return {
            "schema": COMPARISON_SCHEMA,
            "status": "mismatch",
            "reason": "one evidence reference has no review store",
            "details": {"expected_review_sha256": expected_raw, "actual_review_sha256": actual_raw},
        }
    with _local_bindings(expected_view, actual_view) as (left, right, local_errors):
        drift_errors = _refresh_local_receipt(expected_view, left, label="expected") + _refresh_local_receipt(
            actual_view, right, label="actual"
        )
        errors = local_errors + drift_errors
        raw_equal = expected_raw == actual_raw
        semantic_equal = (
            expected_semantic is not None and actual_semantic is not None and expected_semantic == actual_semantic
        )
        checkpoint = compare_checkpoints(expected_view, actual_view)
        full_rows: dict[str, Any] | None = None
        if left is not None and right is not None:
            full_rows = full_local_row_comparison(left, right)
        if checkpoint.get("invalid"):
            errors.extend(f"checkpoint comparison invalid: {item}" for item in checkpoint["invalid"])
        details: dict[str, Any] = {
            "expected_review_sha256": expected_raw,
            "actual_review_sha256": actual_raw,
            "review_sha256_equal": raw_equal,
            "expected_semantic_sha256": expected_semantic,
            "actual_semantic_sha256": actual_semantic,
            "semantic_sha256_equal": semantic_equal,
            "checkpoints": checkpoint,
            "full_local_rows": full_rows,
            "errors": errors,
        }
        if errors:
            status = "mismatch"
            reason = "local evidence failed identity or provenance checks"
        elif full_rows and any(full_rows[k] for k in ("missing_tables", "unexpected_tables", "differences")):
            status = "mismatch"
            reason = "local rows differ outside numerical tolerance"
        elif semantic_equal and not checkpoint.get("all_expected_matched"):
            status = "mismatch"
            reason = "reference checkpoints are missing or inconsistent"
        elif semantic_equal:
            status = "exact"
            reason = "scientific review identity matched"
        elif checkpoint.get("all_expected_matched"):
            status = "checkpoints_matched"
            reason = "declared numerical checkpoints matched; full scientific identity differs"
            if full_rows is None:
                reason += "; full store unverified"
        else:
            status = "mismatch"
            reason = "scientific review identity and declared checkpoints differ"
        return {"schema": COMPARISON_SCHEMA, "status": status, "reason": reason, "details": details}
