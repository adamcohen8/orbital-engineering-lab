"""Bind an ORBINT forecast to the information available when it was issued.

This module is deliberately a receipt builder, not another orbit-determination
engine.  ``delivery.select_snapshot`` owns the observation cutoff and the
continuous OD owner (or a separately sealed filter product) owns the state and
covariance.  The functions here join those products without refitting them.

The important boundary is causal: a filtered/as-of state may be issued, while
a retrospective smoother may not.  Auxiliary products are represented by
their source identity and availability time, so a later weather or mission-log
mutation cannot alter an already issued packet.  A corrected history is a new
child packet; the old packet is never rewritten.

The small API is useful for both the native OD path and synthetic H examples::

    packet = issue_forecast_vintage(
        snapshot,
        {"state": x, "covariance": p, "solution": "filtered",
         "conditioned_through_s": 1200.0},
        expected_snapshot_sha256=snapshot["sha256"],
        auxiliary=[{"id": "weather-1", "available_s": 1200.0}],
    )
    data = verify_forecast_vintage(packet, expected_sha256=packet["sha256"])

``snapshot`` is a sealed ``oel.orbint.tracking_snapshot.v1`` packet.  A state
product can be a simple mapping, a native continuous report/record, or a
sealed ``sim.review.od`` packet.  Only the normalized state and source receipt
are copied into the vintage.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.covariance import validate_covariance

from .delivery import _seal, verify_snapshot

SCHEMA = "oel.orbint.forecast_vintage.v1"
PARITY_SCHEMA = "oel.orbint.forecast_vintage_parity.v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SOLUTIONS = {"filtered", "as_of", "batch_as_of"}
_BATCH_SOLUTIONS = {"batch", "batch_as_of"}
_SOURCE_ID_KEYS = ("id", "source_id", "name")
_AVAILABILITY_KEYS = ("available_s", "available_at_s", "availability_s", "issued_s")
_TIME_KEYS = ("time_s", "event_s", "epoch_s")


def _fail(message: str) -> None:
    raise ValueError(message)


def _number(value: Any, field: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail(f"{field} must be a finite number")
    value = float(value)
    if nonnegative and value < 0:
        _fail(f"{field} must be nonnegative")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        _fail(f"{field} must be non-empty printable text")
    return value


def _digest(value: Any, field: str) -> str:
    value = _text(value, field)
    if _SHA256.fullmatch(value) is None:
        _fail(f"{field} must be a lowercase SHA-256 digest")
    return value


def _json_ready(value: Any) -> Any:
    """Convert common numerical containers to the JSON value domain."""

    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return copy.deepcopy(value)


def _json_copy(value: Any, field: str) -> Any:
    """Copy and check a value before it becomes part of an immutable receipt."""

    try:
        result = _json_ready(value)
        canonical_digest(result)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must contain finite JSON values") from exc
    return result


def _state_vector(value: Any, field: str) -> list[float]:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite state vector") from exc
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        _fail(f"{field} must be a finite state vector")
    return array.tolist()


def _covariance(value: Any, dimension: int, field: str) -> list[list[float]]:
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite covariance matrix") from exc
    if matrix.shape != (dimension, dimension) or not np.isfinite(matrix).all():
        _fail(f"{field} must be a finite square covariance matrix")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        _fail(f"{field} must be symmetric")
    try:
        validate_covariance(matrix.tolist(), dimension)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"{field} is not positive semidefinite") from exc
    return matrix.tolist()


def _sealed(value: Any, field: str) -> tuple[Mapping[str, Any], str | None]:
    """Unwrap a generic sealed JSON document and retain its source digest."""

    if not isinstance(value, Mapping):
        _fail(f"{field} must be a mapping")
    if set(value) == {"data", "sha256"}:
        data = value["data"]
        if not isinstance(data, Mapping):
            _fail(f"{field} sealed data must be a mapping")
        packet_sha = _digest(value["sha256"], f"{field}.sha256")
        if canonical_digest(data) != packet_sha:
            _fail(f"{field} digest mismatch")
        return data, packet_sha
    return value, None


def _source_id(value: Mapping[str, Any], field: str) -> str:
    for key in _SOURCE_ID_KEYS:
        if key in value:
            return _text(value[key], f"{field}.{key}")
    _fail(f"{field} requires a source id")


def _availability(value: Mapping[str, Any], cutoff_s: float, field: str) -> float:
    present = [key for key in _AVAILABILITY_KEYS if key in value]
    if len(present) != 1:
        _fail(f"{field} requires exactly one availability time")
    available = _number(value[present[0]], f"{field}.{present[0]}", nonnegative=True)
    if available > cutoff_s + 1e-12:
        _fail(f"{field} is unavailable at the issue cutoff")
    return available


def _receipt_sources(values: Any, cutoff_s: float, field: str, *, mission: bool = False) -> list[dict[str, Any]]:
    if values is None:
        return []
    if isinstance(values, Mapping):
        # A mapping is convenient for ``{"weather": {...}}`` and is made
        # deterministic without treating the mapping key as scientific data.
        entries = []
        for key, item in values.items():
            if not isinstance(item, Mapping):
                _fail(f"{field} entries must be mappings")
            value = dict(item)
            value.setdefault("id", key)
            entries.append(value)
    elif isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
        entries = list(values)
    else:
        _fail(f"{field} must be a list or mapping of source receipts")

    result = []
    seen = set()
    for index, raw in enumerate(entries):
        if not isinstance(raw, Mapping):
            _fail(f"{field}[{index}] must be a mapping")
        source = _json_copy(dict(raw), f"{field}[{index}]")
        sid = _source_id(source, f"{field}[{index}]")
        if sid in seen:
            _fail(f"{field} contains duplicate source ids")
        seen.add(sid)
        available = _availability(source, cutoff_s, f"{field}[{index}]")
        explicit = source.get("sha256", source.get("source_sha256"))
        source_sha = _digest(explicit, f"{field}[{index}].sha256") if explicit is not None else canonical_digest(source)
        event_time = None
        for key in _TIME_KEYS:
            if key in source:
                event_time = _number(source[key], f"{field}[{index}].{key}", nonnegative=True)
                break
        # Mission records are evidence of events, rather than forecasts.  A
        # future event must not enter an earlier issue even if the log file was
        # made available early.
        if mission and event_time is not None and event_time > cutoff_s + 1e-12:
            _fail(f"{field}[{index}] contains an event after the issue cutoff")
        role = source.get("role", source.get("kind"))
        if role is not None:
            role = _text(role, f"{field}[{index}].role")
        as_issued = source.get("as_issued", source.get("forecast", False))
        if type(as_issued) is not bool:
            _fail(f"{field}[{index}].as_issued must be boolean")
        # Forecast validity may extend beyond issue. Measured weather and
        # mission logs must be historical, including nested timestamped rows.
        times = [_number(source[k], k) for k in (*_TIME_KEYS, "forecast_through_s") if k in source]
        for row in source.get("records", []):
            if not isinstance(row, Mapping):
                _fail("Require timestamped auxiliary or mission records")
            times.extend(_number(row[k], k) for k in _TIME_KEYS if k in row)
            if any(k in row for k in _AVAILABILITY_KEYS):
                _availability(row, cutoff_s, field)
        if any(t > cutoff_s for t in times) and (mission or not as_issued):
            _fail("Future context requires an as-issued forecast and cannot include mission events")
        # The receipt keeps source identity and timing, not mutable weather or
        # log payloads.  A source's own digest is the immutable content pin.
        item = dict(id=sid, sha256=source_sha, available_s=available)
        if event_time is not None:
            item["time_s"] = event_time
        if role is not None:
            item["role"] = role
        if as_issued:
            item["as_issued"] = True
        if "forecast_through_s" in source:
            item["forecast_through_s"] = _number(
                source["forecast_through_s"], f"{field}[{index}].forecast_through_s", nonnegative=True
            )
        result.append(item)
    return sorted(result, key=lambda row: row["id"])


def _solution(value: Any, field: str) -> str:
    solution = "filtered" if value is None else _text(value, field).lower()
    if solution in ("smoothed", "smoother", "retrospective", "forecast"):
        _fail("smoothed or future-dependent state cannot be issued as an as-of forecast")
    if solution == "batch":
        return solution
    if solution not in _SOLUTIONS:
        _fail(f"Unsupported as-of solution {solution!r}")
    return solution


def _frame(value: Any, fallback: Any, field: str) -> Any:
    value = fallback if value is None else value
    if isinstance(value, str):
        return _text(value, field)
    if isinstance(value, Mapping):
        result = _json_copy(dict(value), field)
        if not result:
            _fail(f"{field} must not be empty")
        return result
    _fail(f"{field} must be a frame identity")


def _frame_axes(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in ("axes", "inertial_frame", "frame"):
            if isinstance(value.get(key), str):
                return value[key]
    return None


def _state_record(product: Mapping[str, Any], cutoff_s: float) -> tuple[dict[str, Any], str | None]:
    """Normalize supported native and synthetic filter products."""

    source, packet_sha = _sealed(product, "state_product")
    source = _json_copy(dict(source), "state_product")
    nested = source.get("state_product")
    if isinstance(nested, Mapping):
        source = nested
    original_source = source

    solution = _solution(source.get("solution"), "state_product.solution")
    as_of = source.get("as_of", source.get("as_of_cutoff", False))
    if type(as_of) is not bool:
        _fail("state_product.as_of must be boolean")
    if solution in _BATCH_SOLUTIONS and not (as_of or solution == "batch_as_of"):
        _fail("batch state products require an explicit as_of declaration")

    def check_prefix(row):
        for k in ("available_s", "inputs_available_s", "conditioned_through_s", "fit_through_s"):
            if k in row and _number(row[k], k) > cutoff_s:
                _fail("State conditioned on data unavailable at cutoff")
        if "solution" in row and _solution(row["solution"], "solution") not in _SOLUTIONS:
            _fail("Expected a filtered or explicitly as-of state")

    # Native continuous output: choose the last causal filtered record at or
    # before the cutoff.  A report with only smoothed records is rejected.
    records = source.get("records")
    if records is not None and "state" not in source:
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)) or not records:
            _fail("state_product.records must be a non-empty list")
        candidates = []
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                _fail(f"state_product.records[{index}] must be a mapping")
            time_s = _number(record.get("time_s"), f"state_product.records[{index}].time_s", nonnegative=True)
            if any("smooth" in str(key).lower() for key in record) and not {
                "filtered_state",
                "filtered_covariance",
            }.issubset(record):
                _fail("state_product contains a smoother or future-dependent field")
            if "filtered_state" not in record or "filtered_covariance" not in record:
                if "smoothed_state" in record or "smoothed_covariance" in record:
                    _fail("smoothed state records cannot be used for an as-of forecast")
                _fail("state_product record lacks a filtered state")
            if time_s <= cutoff_s + 1e-12:
                check_prefix(record)
                candidates.append((time_s, record))
        if not candidates:
            _fail("state_product has no filtered state available at the issue cutoff")
        state_time, record = max(candidates, key=lambda item: item[0])
        source = dict(
            source, state=record["filtered_state"], covariance=record["filtered_covariance"], state_epoch_s=state_time
        )
    elif "samples" in source and "state" not in source:
        samples = source["samples"]
        if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes, bytearray)) or not samples:
            _fail("state_product.samples must be a non-empty list")
        candidates = []
        for index, sample in enumerate(samples):
            if not isinstance(sample, Mapping):
                _fail(f"state_product.samples[{index}] must be a mapping")
            estimate = sample.get("estimate", sample)
            if not isinstance(estimate, Mapping):
                _fail(f"state_product.samples[{index}] lacks a state estimate")
            frame = estimate.get("frame", {})
            time_s = estimate.get("time_s", frame.get("elapsed_s") if isinstance(frame, Mapping) else None)
            if time_s is None:
                _fail("state_product sample lacks an elapsed state epoch")
            time_s = _number(time_s, f"state_product.samples[{index}].time_s", nonnegative=True)
            if "state" not in estimate or "covariance" not in estimate:
                _fail("state_product sample lacks state or covariance")
            if time_s <= cutoff_s + 1e-12:
                check_prefix(sample)
                check_prefix(estimate)
                candidates.append((time_s, estimate))
        if not candidates:
            _fail("state_product has no filtered sample available at the issue cutoff")
        state_time, estimate = max(candidates, key=lambda item: item[0])
        source = dict(source, state=estimate["state"], covariance=estimate["covariance"], state_epoch_s=state_time)

    if "state" not in source or "covariance" not in source:
        _fail("state_product requires state and covariance")
    state = _state_vector(source["state"], "state_product.state")
    covariance = _covariance(source["covariance"], len(state), "state_product.covariance")
    state_time = source.get("state_epoch_s", source.get("conditioned_through_s", source.get("fit_through_s", 0.0)))
    state_time = _number(state_time, "state_product.state_epoch_s", nonnegative=True)
    if state_time > cutoff_s + 1e-12:
        _fail("filtered state is conditioned beyond the issue cutoff")
    # These aliases appear in native filter receipts.  If present they are
    # independent causal claims and must all respect the issue boundary.
    for key in ("conditioned_through_s", "fit_through_s", "available_s", "closed_through_s"):
        if key in source and _number(source[key], f"state_product.{key}", nonnegative=True) > cutoff_s + 1e-12:
            _fail(f"state_product.{key} is after the issue cutoff")
    for key in source:
        lowered = str(key).lower()
        # Continuous reports retain smoother diagnostics and metadata beside
        # each causal record.  Reject only top-level fields that could be the
        # selected state itself; nested sibling diagnostics are ignored.
        if lowered in {
            "smoothed_state",
            "smoothed_covariance",
            "smoother_state",
            "smoother_covariance",
            "future_state",
            "future_covariance",
        }:
            _fail("state_product contains a smoother or future-dependent field")
    state_source_sha = source.get("source_sha256", source.get("sha256"))
    if "records" in original_source or "samples" in original_source:
        state_source_sha = None
    if state_source_sha is not None:
        state_source_sha = _digest(state_source_sha, "state_product.source_sha256")
    elif packet_sha is not None and "records" not in original_source and "samples" not in original_source:
        state_source_sha = packet_sha
    else:
        # A native continuous report normally retains both filtered and
        # smoothed records.  The receipt identity must be causal: records
        # after the selected epoch cannot affect an earlier forecast's source
        # digest.  Keep the selected prefix and stable metadata only.
        causal = {
            key: original_source[key]
            for key in (
                "schema",
                "solution",
                "object_id",
                "epoch_jd_utc",
                "inertial_frame",
                "source_ids",
                "measurement_ids",
            )
            if key in original_source
        }
        if isinstance(original_source.get("records"), list):
            causal["records"] = [
                dict(
                    time_s=record["time_s"],
                    filtered_state=record["filtered_state"],
                    filtered_covariance=record["filtered_covariance"],
                )
                for record in original_source["records"]
                if isinstance(record, Mapping)
                and type(record.get("time_s")) in (int, float)
                and float(record["time_s"]) <= state_time + 1e-12
                and "filtered_state" in record
                and "filtered_covariance" in record
            ]
        if isinstance(original_source.get("samples"), list):
            visible_samples = []
            for sample in original_source["samples"]:
                if not isinstance(sample, Mapping):
                    continue
                estimate = sample.get("estimate", sample)
                frame = estimate.get("frame", {}) if isinstance(estimate, Mapping) else {}
                time_s = estimate.get("time_s", frame.get("elapsed_s") if isinstance(frame, Mapping) else None)
                if type(time_s) in (int, float) and float(time_s) <= state_time + 1e-12:
                    visible_samples.append(
                        dict(time_s=time_s, state=estimate.get("state"), covariance=estimate.get("covariance"))
                    )
            causal["samples"] = visible_samples
        if "records" not in original_source and "samples" not in original_source:
            causal.update(state=state, covariance=covariance, state_epoch_s=state_time)
        state_source_sha = canonical_digest(causal)
    result = dict(
        state=state,
        covariance=covariance,
        state_epoch_s=state_time,
        solution="batch_as_of" if solution == "batch" else solution,
        state_product_sha256=state_source_sha,
        state_product_object_id=source.get("object_id"),
        state_product_epoch_jd_utc=source.get("epoch_jd_utc"),
        state_product_frame=source.get("frame", source.get("inertial_frame")),
        source_ids=source.get("source_ids", source.get("measurement_ids")),
    )
    return result, packet_sha


def _measurement_ids(snapshot_data: Mapping[str, Any], cutoff_s: float) -> list[str]:
    problem = snapshot_data.get("problem")
    rows = problem.get("measurements") if isinstance(problem, Mapping) else None
    if not isinstance(rows, list) or not rows:
        _fail("snapshot has no measurements")
    result = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            _fail(f"snapshot measurement {index} is invalid")
        mid = _text(row.get("measurement_id"), f"snapshot.measurements[{index}].measurement_id")
        if mid in result:
            _fail("snapshot contains duplicate measurement ids")
        result.append(mid)
        if (
            "time_s" in row
            and _number(row["time_s"], f"snapshot.measurements[{index}].time_s", nonnegative=True) > cutoff_s + 1e-12
        ):
            _fail("snapshot contains a measurement after its issue cutoff")
    return result


def _validate_state_identity(normalized: Mapping[str, Any], snapshot_data: Mapping[str, Any]) -> None:
    problem = snapshot_data["problem"]
    expected_object = problem.get("object_id")
    object_id = normalized.get("state_product_object_id")
    if object_id is not None and object_id != expected_object:
        _fail("state product object identity differs from the snapshot")
    expected_epoch = problem.get("epoch_jd_utc")
    product_epoch = normalized.get("state_product_epoch_jd_utc")
    if product_epoch is not None:
        if isinstance(product_epoch, str):
            if product_epoch != str(expected_epoch):
                _fail("state product epoch differs from the snapshot")
        elif _number(product_epoch, "state_product.epoch_jd_utc") != expected_epoch:
            _fail("state product epoch differs from the snapshot")
    expected_frame = problem.get("inertial_frame")
    product_frame = normalized.get("state_product_frame")
    product_axes = _frame_axes(product_frame)
    if product_axes is not None and product_axes != expected_frame:
        _fail("state product frame differs from the snapshot")
    state_ids = normalized.get("source_ids")
    if state_ids is not None:
        if not isinstance(state_ids, list) or any(not isinstance(item, str) for item in state_ids):
            _fail("state_product.source_ids must be measurement ids")
        visible = set(_measurement_ids(snapshot_data, snapshot_data["cutoff_s"]))
        if not set(state_ids).issubset(visible):
            _fail("state product uses a measurement unavailable in the snapshot")


def _validate_data(data: Mapping[str, Any], *, snapshot_data: Mapping[str, Any] | None = None) -> dict[str, Any]:
    required = {
        "schema",
        "cutoff_s",
        "state",
        "covariance",
        "snapshot_sha256",
        "source_ids",
        "epoch_jd_utc",
        "frame",
        "object_id",
        "solution",
        "state_epoch_s",
        "state_product_sha256",
        "auxiliary",
        "mission_log",
        "context",
    }
    if not isinstance(data, Mapping) or not required.issubset(data):
        _fail("forecast vintage is missing required fields")
    if data.get("schema") != SCHEMA:
        _fail("unexpected forecast vintage schema")
    cutoff = _number(data["cutoff_s"], "cutoff_s", nonnegative=True)
    state = _state_vector(data["state"], "state")
    covariance = _covariance(data["covariance"], len(state), "covariance")
    _digest(data["snapshot_sha256"], "snapshot_sha256")
    source_ids = data["source_ids"]
    if (
        not isinstance(source_ids, list)
        or not source_ids
        or any(not isinstance(item, str) or not item for item in source_ids)
    ):
        _fail("source_ids must be a non-empty list of measurement ids")
    if len(set(source_ids)) != len(source_ids):
        _fail("source_ids must be unique")
    _number(data["epoch_jd_utc"], "epoch_jd_utc")
    _frame(data["frame"], None, "frame")
    _text(data["object_id"], "object_id")
    solution = _solution(data["solution"], "solution")
    if solution == "batch" or solution == "batch_as_of":
        solution = "batch_as_of"
    state_epoch = _number(data["state_epoch_s"], "state_epoch_s", nonnegative=True)
    if state_epoch > cutoff + 1e-12:
        _fail("state epoch is after the issue cutoff")
    _digest(data["state_product_sha256"], "state_product_sha256")
    _receipt_sources(data["auxiliary"], cutoff, "auxiliary")
    _receipt_sources(data["mission_log"], cutoff, "mission_log", mission=True)
    _json_copy(data["context"], "context")
    if snapshot_data is not None:
        if snapshot_data.get("cutoff_s") != cutoff or _measurement_ids(snapshot_data, cutoff) != source_ids:
            _fail("forecast vintage does not match the pinned snapshot")
        problem = snapshot_data.get("problem", {})
        if data["object_id"] != problem.get("object_id") or data["epoch_jd_utc"] != problem.get("epoch_jd_utc"):
            _fail("forecast vintage identity differs from the pinned snapshot")
        if _frame_axes(data["frame"]) not in (None, problem.get("inertial_frame")):
            _fail("forecast vintage frame differs from the pinned snapshot")
    result = dict(data)
    result["cutoff_s"] = cutoff
    result["state"] = state
    result["covariance"] = covariance
    result["solution"] = solution
    result["state_epoch_s"] = state_epoch
    return result


def issue_forecast_vintage(
    snapshot: Mapping[str, Any],
    state_product: Mapping[str, Any],
    *,
    expected_snapshot_sha256: str,
    auxiliary: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None = None,
    mission_log: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None = None,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Seal an as-of filtered state and all issue-time source identities.

    The snapshot is verified by the existing delivery owner.  ``state_product``
    is only normalized; it is never refit.  A simple synthetic state mapping is
    accepted for examples, but it must still identify itself as filtered/as-of
    when it declares a solution mode.
    """

    expected_snapshot_sha256 = _digest(expected_snapshot_sha256, "expected_snapshot_sha256")
    snapshot_data = verify_snapshot(snapshot, expected_sha256=expected_snapshot_sha256)
    cutoff = _number(snapshot_data["cutoff_s"], "snapshot.cutoff_s", nonnegative=True)
    source_ids = _measurement_ids(snapshot_data, cutoff)
    normalized, _ = _state_record(state_product, cutoff)
    _validate_state_identity(normalized, snapshot_data)
    frame = _frame(normalized["state_product_frame"], snapshot_data["problem"].get("inertial_frame"), "frame")
    object_id = normalized["state_product_object_id"] or snapshot_data["problem"].get("object_id")
    epoch = snapshot_data["problem"].get("epoch_jd_utc")
    if epoch is None:
        _fail("snapshot does not declare epoch_jd_utc")
    context_copy = {} if context is None else _json_copy(dict(context), "context")
    data = dict(
        schema=SCHEMA,
        cutoff_s=cutoff,
        state=normalized["state"],
        covariance=normalized["covariance"],
        snapshot_sha256=expected_snapshot_sha256,
        source_ids=source_ids,
        epoch_jd_utc=_number(epoch, "epoch_jd_utc"),
        frame=frame,
        object_id=_text(object_id, "object_id"),
        solution=normalized["solution"],
        state_epoch_s=normalized["state_epoch_s"],
        state_product_sha256=normalized["state_product_sha256"],
        auxiliary=_receipt_sources(auxiliary, cutoff, "auxiliary"),
        mission_log=_receipt_sources(mission_log, cutoff, "mission_log", mission=True),
        context=context_copy,
    )
    return _seal(_json_copy(data, "forecast vintage"))


def verify_forecast_vintage(
    packet: Mapping[str, Any],
    *,
    expected_sha256: str | None = None,
    snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a vintage without reopening mutable future sources.

    Supplying ``snapshot`` additionally checks that the currently presented
    snapshot is exactly the one bound at issue.  Omitting it is intentional for
    future-mutation checks: the sealed packet remains verifiable after later
    observations or weather records arrive.
    """

    if not isinstance(packet, Mapping) or set(packet) != {"data", "sha256"}:
        _fail("Expected a sealed forecast vintage")
    packet_sha = _digest(packet.get("sha256"), "packet.sha256")
    if expected_sha256 is not None and packet_sha != _digest(expected_sha256, "expected_sha256"):
        _fail("forecast vintage digest mismatch")
    data = packet.get("data")
    if not isinstance(data, Mapping) or canonical_digest(data) != packet_sha:
        _fail("forecast vintage digest mismatch")
    snapshot_data = None
    if snapshot is not None:
        snapshot_data = verify_snapshot(snapshot, expected_sha256=data["snapshot_sha256"])
    return _validate_data(data, snapshot_data=snapshot_data)


def revise_forecast_vintage(
    parent: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    state_product: Mapping[str, Any],
    *,
    expected_parent_sha256: str,
    expected_snapshot_sha256: str,
    auxiliary: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None = None,
    mission_log: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]] | None = None,
    context: Mapping[str, Any] | None = None,
    correction: Mapping[str, Any] | None = None,
    contradictory_evidence: Sequence[str] = (),
    withdrawals: Sequence[str] = (),
) -> dict[str, Any]:
    """Issue a child vintage after late evidence, preserving the old receipt."""

    parent_sha = _digest(expected_parent_sha256, "expected_parent_sha256")
    parent_data = verify_forecast_vintage(parent, expected_sha256=parent_sha)
    if parent.get("sha256") != parent_sha:
        _fail("parent digest mismatch")
    child = issue_forecast_vintage(
        snapshot,
        state_product,
        expected_snapshot_sha256=expected_snapshot_sha256,
        auxiliary=auxiliary,
        mission_log=mission_log,
        context=parent_data["context"] if context is None else context,
    )
    child_data = child["data"]
    if child_data["cutoff_s"] < parent_data["cutoff_s"] - 1e-12:
        _fail("child vintage cutoff cannot precede its parent")
    if child_data["snapshot_sha256"] == parent_data["snapshot_sha256"] and (
        child_data["state"] == parent_data["state"] and child_data["covariance"] == parent_data["covariance"]
    ):
        _fail("revision has no effective state or source change")
    if correction is not None:
        correction = _json_copy(dict(correction), "correction")
    for field, values in (("contradictory_evidence", contradictory_evidence), ("withdrawals", withdrawals)):
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
            _fail(f"{field} must be a list of identifiers")
        if any(not isinstance(value, str) or not value.strip() for value in values):
            _fail(f"{field} must contain text identifiers")
    child_data.update(
        parent_sha256=parent_sha,
        revision=int(parent_data.get("revision", 0)) + 1,
        revision_kind="child",
        correction=correction,
        contradictory_evidence=list(contradictory_evidence),
        withdrawals=list(withdrawals),
    )
    return _seal(_json_copy(child_data, "child forecast vintage"))


def compare_as_of_products(
    products: Sequence[Mapping[str, Any]], *, atol: float = 1e-10, rtol: float = 1e-8
) -> dict[str, Any]:
    """Check continuous, interrupted and batch-as-of products for parity.

    This is a numerical identity check, not a qualification claim.  It keeps
    the methods and packet digests so a caller can report which owner produced
    each state.
    """

    if not isinstance(products, Sequence) or isinstance(products, (str, bytes, bytearray)) or len(products) < 2:
        _fail("compare_as_of_products requires at least two sealed vintages")
    if type(atol) not in (int, float) or not math.isfinite(atol) or atol < 0:
        _fail("atol must be a finite nonnegative number")
    if type(rtol) not in (int, float) or not math.isfinite(rtol) or rtol < 0:
        _fail("rtol must be a finite nonnegative number")
    values = [verify_forecast_vintage(packet) for packet in products]
    first = values[0]
    states = [np.asarray(value["state"], dtype=float) for value in values]
    covariances = [np.asarray(value["covariance"], dtype=float) for value in values]
    same_identity = all(
        value["cutoff_s"] == first["cutoff_s"]
        and value["snapshot_sha256"] == first["snapshot_sha256"]
        and value["object_id"] == first["object_id"]
        and value["state_epoch_s"] == first["state_epoch_s"]
        and value["epoch_jd_utc"] == first["epoch_jd_utc"]
        and value["auxiliary"] == first["auxiliary"]
        and value["mission_log"] == first["mission_log"]
        and _frame_axes(value["frame"]) == _frame_axes(first["frame"])
        for value in values[1:]
    )
    state_error = max(float(np.max(np.abs(state - states[0]))) for state in states[1:])
    covariance_error = max(float(np.max(np.abs(matrix - covariances[0]))) for matrix in covariances[1:])
    parity = same_identity and all(
        np.allclose(state, states[0], atol=atol, rtol=rtol)
        and np.allclose(matrix, covariances[0], atol=atol, rtol=rtol)
        for state, matrix in zip(states[1:], covariances[1:], strict=True)
    )
    methods = [str(value.get("method", value.get("solution", "unknown"))) for value in values]
    summary = dict(
        schema=PARITY_SCHEMA,
        status="parity" if parity else "mismatch",
        parity=parity,
        cutoff_s=first["cutoff_s"],
        methods=methods,
        packet_sha256=[packet["sha256"] for packet in products],
        state_max_abs_error=state_error,
        covariance_max_abs_error=covariance_error,
        tolerance=dict(atol=float(atol), rtol=float(rtol)),
    )
    summary["scientific_digest"] = canonical_digest(summary)
    return summary


# Short aliases are useful in notebooks and keep the H example readable.
issue_vintage = issue_forecast_vintage
verify_vintage = verify_forecast_vintage
revise_vintage = revise_forecast_vintage
as_of_parity = compare_as_of_products


__all__ = [
    "SCHEMA",
    "PARITY_SCHEMA",
    "issue_forecast_vintage",
    "verify_forecast_vintage",
    "revise_forecast_vintage",
    "compare_as_of_products",
    "issue_vintage",
    "verify_vintage",
    "revise_vintage",
    "as_of_parity",
]
