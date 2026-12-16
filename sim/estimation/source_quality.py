"""Auditable source-record quality screening for tracking measurements.

This module is deliberately placed before Doppler aggregation and before any
orbit-determination model is evaluated.  It only inspects the native source
record, its time support, link configuration and receiver/status fields.  A
screen returns a decision for every input row and never edits, repairs or
silently drops the supplied objects.

The two built-in adapters cover :class:`MROODFRecord` and
:class:`TNFObservation` without importing either parser at module import time.
The same ``SourceQualityAdapter`` contract can be used for another source
format or for a dictionary of normalized source fields.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Iterable, Mapping, Sequence

# These names are part of the review-store/qualification vocabulary.  Keep
# them stable: downstream reports can group the reasons without knowing the
# source format.
QUALITY_REASONS = (
    "missing_source_id",
    "missing_epoch",
    "missing_value",
    "nonfinite_value",
    "saturated",
    "sentinel",
    "status_missing",
    "status_invalid",
    "slip",
    "duplicate_source_id",
    "out_of_order",
    "gap_before",
    "gap_after",
    "overlap_before",
    "overlap_after",
    "configuration_change_before",
    "configuration_change_after",
    "step_before",
    "step_after",
    "curvature_before",
    "curvature_center",
    "curvature_after",
)

# Boundary reasons are retained in the per-row audit, but they are distinct
# from hard source failures.  A caller may use them to start a new aggregation
# span rather than discarding otherwise valid records.
BOUNDARY_REASONS = frozenset(
    {
        "gap_before",
        "gap_after",
        "overlap_before",
        "overlap_after",
        "configuration_change_before",
        "configuration_change_after",
    }
)
_BOUNDARY_BEFORE_REASONS = frozenset(reason for reason in BOUNDARY_REASONS if reason.endswith("_before"))
_BOUNDARY_AFTER_REASONS = frozenset(reason for reason in BOUNDARY_REASONS if reason.endswith("_after"))


def _none(_: Any) -> Any:
    return None


def _false(_: Any) -> bool:
    return False


def _status_none(_: Any) -> SourceStatus:
    return SourceStatus(valid=None, fields={})


@dataclass(frozen=True)
class SourceStatus:
    """Normalized status result returned by a source adapter.

    ``valid=None`` means that the source did not carry a usable validity
    status.  It is not treated as valid when ``require_status=True``.
    ``fields`` preserves the native values for the audit packet.
    """

    valid: bool | None
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceQualityAdapter:
    """Field accessors for one native tracking-record representation.

    Accessors are intentionally tiny callables so the screen can operate on
    parser dataclasses, dictionaries, or an application-specific record type.
    ``epoch`` is a representative time (normally the sample epoch or count
    midpoint); ``duration_s`` is optional support duration.
    """

    name: str
    source_id: Callable[[Any], Any]
    epoch: Callable[[Any], datetime | None]
    value: Callable[[Any], Any]
    configuration: Callable[[Any], Any] = _none
    stream: Callable[[Any], Any] = _none
    duration_s: Callable[[Any], float | None] = _none
    status: Callable[[Any], SourceStatus | tuple[bool | None, Mapping[str, Any]] | bool | None] = _status_none
    slipped: Callable[[Any], bool] = _false
    saturated: Callable[[Any], bool] = _false
    sentinel: Callable[[Any], bool] = _false


def _field(record: Any, *names: str, default: Any = None) -> Any:
    """Read the first present mapping key or object attribute."""

    for name in names:
        if isinstance(record, Mapping) and name in record:
            return record[name]
        if hasattr(record, name):
            return getattr(record, name)
    return default


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _status(value: Any, fields: Mapping[str, Any] | None = None) -> SourceStatus:
    if value is None:
        valid: bool | None = None
    else:
        valid = bool(value)
    return SourceStatus(valid=valid, fields=dict(fields or {}))


def _normalize_status(result: Any) -> SourceStatus:
    if isinstance(result, SourceStatus):
        return result
    if isinstance(result, tuple) and len(result) == 2:
        valid, fields = result
        if fields is None:
            fields = {}
        if not isinstance(fields, Mapping):
            raise TypeError("source adapter status fields must be a mapping")
        return _status(valid, fields)
    if isinstance(result, Mapping):
        if "valid" not in result:
            return SourceStatus(valid=None, fields=dict(result))
        fields = {key: value for key, value in result.items() if key != "valid"}
        return _status(result["valid"], fields)
    return _status(result)


def _configuration_key(value: Any) -> Any:
    """Make a configuration comparison deterministic and hash independent."""

    if isinstance(value, Mapping):
        return tuple(sorted((str(key), _configuration_key(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_configuration_key(item) for item in value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _json_value(value: Any) -> Any:
    """Convert audit details to JSON-safe scalars without leaking raw data."""

    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, float) and not math.isfinite(value):
            return str(value)
        return value
    # Native IDs are normally ints/strings.  For an application type, a
    # stable repr is preferable to failing report serialization.
    return repr(value)


@dataclass(frozen=True)
class SourceQualityDecision:
    """One auditable, input-indexed quality decision."""

    index: int
    source_id: Any
    accepted: bool
    reasons: tuple[str, ...]
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def boundary(self) -> bool:
        return any(reason in BOUNDARY_REASONS for reason in self.reasons)

    @property
    def hard_rejected(self) -> bool:
        return any(reason not in BOUNDARY_REASONS for reason in self.reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "source_id": _json_value(self.source_id),
            "accepted": self.accepted,
            "boundary": self.boundary,
            "hard_rejected": self.hard_rejected,
            "reasons": list(self.reasons),
            "details": _json_value(self.details),
        }


@dataclass(frozen=True)
class SourceQualityReport:
    """Complete, immutable result of a source quality screen."""

    source_kind: str
    decisions: tuple[SourceQualityDecision, ...]
    expected_interval_s: float | None = None
    interval_tolerance_s: float = 1.0e-6
    max_step: float | None = None
    max_second_difference: float | None = None

    @property
    def total(self) -> int:
        return len(self.decisions)

    @property
    def accepted_indices(self) -> tuple[int, ...]:
        return tuple(decision.index for decision in self.decisions if decision.accepted)

    @property
    def rejected_indices(self) -> tuple[int, ...]:
        return tuple(decision.index for decision in self.decisions if not decision.accepted)

    @property
    def boundary_indices(self) -> tuple[int, ...]:
        return tuple(decision.index for decision in self.decisions if decision.boundary)

    def accepted_records(self, records: Sequence[Any]) -> tuple[Any, ...]:
        """Return original rows that passed, without copying or modifying them."""

        if len(records) != self.total:
            raise ValueError("records length does not match this quality report")
        return tuple(records[index] for index in self.accepted_indices)

    def rejected_records(self, records: Sequence[Any]) -> tuple[Any, ...]:
        if len(records) != self.total:
            raise ValueError("records length does not match this quality report")
        return tuple(records[index] for index in self.rejected_indices)

    def aggregation_spans(self, records: Sequence[Any]) -> tuple[tuple[Any, ...], ...]:
        """Return accepted source rows partitioned at quality boundaries.

        This is the safe handoff for a count/bin aggregator.  Hard failures
        are omitted, while stream handoffs, gaps, overlaps and configuration
        transitions close the current span so a later bin cannot bridge an
        auditable boundary.
        The returned rows are the original objects in their input order.
        """

        if len(records) != self.total:
            raise ValueError("records length does not match this quality report")
        spans: list[tuple[Any, ...]] = []
        current: list[Any] = []
        unset_stream = object()
        previous_stream: Any = unset_stream

        def close() -> None:
            if current:
                spans.append(tuple(current))
                current.clear()

        for row, decision in zip(records, self.decisions):
            stream = decision.details.get("stream")
            if previous_stream is not unset_stream and stream != previous_stream:
                close()
            if any(reason in _BOUNDARY_BEFORE_REASONS for reason in decision.reasons):
                close()
            if not decision.hard_rejected:
                current.append(row)
            if decision.hard_rejected or any(reason in _BOUNDARY_AFTER_REASONS for reason in decision.reasons):
                close()
            previous_stream = stream
        close()
        return tuple(spans)

    def reason_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter()
        for decision in self.decisions:
            counts.update(decision.reasons)
        return {reason: counts[reason] for reason in QUALITY_REASONS if counts[reason]}

    def summary(self) -> dict[str, Any]:
        return {
            "source_kind": self.source_kind,
            "records": self.total,
            "accepted": len(self.accepted_indices),
            "rejected": len(self.rejected_indices),
            "boundary_records": len(self.boundary_indices),
            "reason_counts": self.reason_counts(),
            "expected_interval_s": self.expected_interval_s,
            "interval_tolerance_s": self.interval_tolerance_s,
            "max_step": self.max_step,
            "max_second_difference": self.max_second_difference,
        }

    def to_dict(self, *, include_decisions: bool = True) -> dict[str, Any]:
        result = self.summary()
        if include_decisions:
            result["decisions"] = [decision.to_dict() for decision in self.decisions]
        return result


def _append(decisions: list[dict[str, Any]], index: int, reason: str, **details: Any) -> None:
    entry = decisions[index]
    if reason not in entry["reasons"]:
        entry["reasons"].append(reason)
    if details:
        entry["details"].update(details)


def _validate_limit(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def screen_source_records(
    records: Iterable[Any],
    *,
    adapter: SourceQualityAdapter,
    expected_interval_s: float | None = None,
    interval_tolerance_s: float = 1.0e-6,
    max_step: float | None = None,
    max_second_difference: float | None = None,
    sentinel_values: Iterable[Any] = (),
    max_abs_value: float | None = None,
    require_status: bool = False,
) -> SourceQualityReport:
    """Screen source records before aggregation.

    Records remain in caller order.  A pairwise continuity or configuration
    finding is attached to both sides with ``before``/``after`` reasons, so a
    review can explain exactly where an aggregation span must be split.  The
    source row itself is never changed.  ``accepted`` is false for hard
    source findings.  Continuity and configuration findings are marked as
    boundaries so callers can split aggregation spans while retaining the
    valid row on each side.
    """

    if not isinstance(adapter, SourceQualityAdapter):
        raise TypeError("adapter must be a SourceQualityAdapter")
    expected_interval_s = _validate_limit(expected_interval_s, "expected_interval_s")
    max_step = _validate_limit(max_step, "max_step")
    max_second_difference = _validate_limit(max_second_difference, "max_second_difference")
    try:
        interval_tolerance_s = float(interval_tolerance_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("interval_tolerance_s must be a nonnegative finite number") from exc
    if not math.isfinite(interval_tolerance_s) or interval_tolerance_s < 0:
        raise ValueError("interval_tolerance_s must be a nonnegative finite number")
    if max_abs_value is not None:
        max_abs_value = _validate_limit(max_abs_value, "max_abs_value")
    sentinels = tuple(sentinel_values)
    rows = tuple(records)
    decisions: list[dict[str, Any]] = []
    source_ids: list[Any] = []
    epochs: list[datetime | None] = []
    values: list[float | None] = []
    durations: list[float | None] = []
    configurations: list[Any] = []
    streams: list[Any] = []

    for _index, row in enumerate(rows):
        try:
            source_id = adapter.source_id(row)
        except Exception:  # pragma: no cover - defensive adapter boundary
            source_id = None
        try:
            epoch = adapter.epoch(row)
        except Exception:  # pragma: no cover - defensive adapter boundary
            epoch = None
        try:
            raw_value = adapter.value(row)
        except Exception:  # pragma: no cover - defensive adapter boundary
            raw_value = None
        value = _as_float(raw_value)
        try:
            duration = _as_float(adapter.duration_s(row))
        except Exception:  # pragma: no cover - defensive adapter boundary
            duration = None
        try:
            configuration = _configuration_key(adapter.configuration(row))
        except Exception:  # pragma: no cover - defensive adapter boundary
            configuration = None
        try:
            stream = _configuration_key(adapter.stream(row))
        except Exception:  # pragma: no cover - defensive adapter boundary
            stream = None
        details: dict[str, Any] = {"source_kind": adapter.name}
        if stream is not None:
            details["stream"] = stream
        reasons: list[str] = []
        if source_id is None:
            reasons.append("missing_source_id")
        if not isinstance(epoch, datetime):
            reasons.append("missing_epoch")
        if raw_value is None:
            reasons.append("missing_value")
        elif value is None or not math.isfinite(value):
            reasons.append("nonfinite_value")
        if duration is not None and (not math.isfinite(duration) or duration <= 0):
            details["duration_s"] = duration
            reasons.append("nonfinite_value")
        if value is not None and math.isfinite(value):
            if any(value == sentinel for sentinel in sentinels):
                reasons.append("sentinel")
                details["sentinel_value"] = value
            if max_abs_value is not None and abs(value) >= max_abs_value:
                reasons.append("sentinel")
                details["max_abs_value"] = max_abs_value
        try:
            if adapter.saturated(row):
                reasons.append("saturated")
        except Exception as exc:  # pragma: no cover - defensive adapter boundary
            details["saturation_error"] = repr(exc)
        try:
            if adapter.sentinel(row):
                reasons.append("sentinel")
        except Exception as exc:  # pragma: no cover - defensive adapter boundary
            details["sentinel_error"] = repr(exc)
        try:
            if adapter.slipped(row):
                reasons.append("slip")
        except Exception as exc:  # pragma: no cover - defensive adapter boundary
            details["slip_error"] = repr(exc)
        try:
            status = _normalize_status(adapter.status(row))
        except Exception as exc:  # pragma: no cover - defensive adapter boundary
            status = SourceStatus(valid=False, fields={"adapter_error": repr(exc)})
        details["status"] = dict(status.fields)
        if status.valid is False:
            reasons.append("status_invalid")
        elif status.valid is None and require_status:
            reasons.append("status_missing")
        decisions.append({"source_id": source_id, "reasons": reasons, "details": details})
        source_ids.append(source_id)
        epochs.append(epoch if isinstance(epoch, datetime) else None)
        values.append(value if value is not None and math.isfinite(value) else None)
        durations.append(duration if duration is not None and math.isfinite(duration) and duration > 0 else None)
        configurations.append(configuration)
        streams.append(stream)

    # Duplicate source identities are a hard failure.  Preserve all duplicate
    # rows in the report rather than selecting one implicitly.
    source_id_keys = [None if source_id is None else _configuration_key(source_id) for source_id in source_ids]
    duplicate_counts = Counter(key for key in source_id_keys if key is not None)
    for index, (source_id, source_id_key) in enumerate(zip(source_ids, source_id_keys)):
        if source_id_key is not None and duplicate_counts[source_id_key] > 1:
            _append(decisions, index, "duplicate_source_id", duplicate_source_id=source_id)

    # Native ODF/TNF products commonly interleave stations, data formats and
    # link streams.  Continuity, step and curvature are meaningful only
    # against the previous row in the same stream.  Configuration changes are
    # likewise reported within a stream, rather than treating every station
    # handoff as an anomaly.
    previous_by_stream: dict[Any, int] = {}
    earlier_by_stream: dict[Any, int] = {}
    for index in range(len(rows)):
        stream = streams[index]
        previous_index = previous_by_stream.get(stream)
        earlier_index = earlier_by_stream.get(stream)
        if previous_index is None:
            previous_by_stream[stream] = index
            continue
        previous_epoch, epoch = epochs[previous_index], epochs[index]
        previous_value, value = values[previous_index], values[index]
        if previous_epoch is None or epoch is None:
            earlier_by_stream[stream] = previous_index
            previous_by_stream[stream] = index
            continue
        delta_s = (epoch - previous_epoch).total_seconds()
        if delta_s < 0:
            _append(decisions, previous_index, "out_of_order", next_delta_s=delta_s)
            _append(decisions, index, "out_of_order", previous_delta_s=delta_s)
        else:
            if expected_interval_s is not None:
                difference = delta_s - expected_interval_s
                if difference > interval_tolerance_s:
                    _append(
                        decisions, previous_index, "gap_after", delta_s=delta_s, expected_interval_s=expected_interval_s
                    )
                    _append(decisions, index, "gap_before", delta_s=delta_s, expected_interval_s=expected_interval_s)
                elif difference < -interval_tolerance_s:
                    _append(
                        decisions,
                        previous_index,
                        "overlap_after",
                        delta_s=delta_s,
                        expected_interval_s=expected_interval_s,
                    )
                    _append(
                        decisions, index, "overlap_before", delta_s=delta_s, expected_interval_s=expected_interval_s
                    )
            elif durations[previous_index] is not None and durations[index] is not None:
                support_gap_s = delta_s - (durations[previous_index] + durations[index]) / 2.0
                if support_gap_s > interval_tolerance_s:
                    _append(decisions, previous_index, "gap_after", support_gap_s=support_gap_s)
                    _append(decisions, index, "gap_before", support_gap_s=support_gap_s)
                elif support_gap_s < -interval_tolerance_s:
                    _append(decisions, previous_index, "overlap_after", support_gap_s=support_gap_s)
                    _append(decisions, index, "overlap_before", support_gap_s=support_gap_s)
        if configurations[previous_index] is not None and configurations[index] is not None:
            if configurations[previous_index] != configurations[index]:
                _append(
                    decisions, previous_index, "configuration_change_after", next_configuration=configurations[index]
                )
                _append(
                    decisions,
                    index,
                    "configuration_change_before",
                    previous_configuration=configurations[previous_index],
                )
        if previous_value is not None and value is not None and max_step is not None:
            step = value - previous_value
            if abs(step) > max_step:
                _append(decisions, previous_index, "step_after", step=step, max_step=max_step)
                _append(decisions, index, "step_before", step=step, max_step=max_step)
        if earlier_index is not None and max_second_difference is not None:
            earlier_value = values[earlier_index]
            if earlier_value is not None and previous_value is not None and value is not None:
                curvature = (value - previous_value) - (previous_value - earlier_value)
                if abs(curvature) > max_second_difference:
                    _append(
                        decisions,
                        earlier_index,
                        "curvature_after",
                        curvature=curvature,
                        max_second_difference=max_second_difference,
                    )
                    _append(
                        decisions,
                        previous_index,
                        "curvature_center",
                        curvature=curvature,
                        max_second_difference=max_second_difference,
                    )
                    _append(
                        decisions,
                        index,
                        "curvature_before",
                        curvature=curvature,
                        max_second_difference=max_second_difference,
                    )
        earlier_by_stream[stream] = previous_index
        previous_by_stream[stream] = index

    normalized: list[SourceQualityDecision] = []
    for index, entry in enumerate(decisions):
        reasons = tuple(reason for reason in QUALITY_REASONS if reason in entry["reasons"])
        normalized.append(
            SourceQualityDecision(
                index=index,
                source_id=entry["source_id"],
                accepted=not any(reason not in BOUNDARY_REASONS for reason in reasons),
                reasons=reasons,
                details=dict(entry["details"]),
            )
        )
    return SourceQualityReport(
        source_kind=adapter.name,
        decisions=tuple(normalized),
        expected_interval_s=expected_interval_s,
        interval_tolerance_s=interval_tolerance_s,
        max_step=max_step,
        max_second_difference=max_second_difference,
    )


def mro_odf_adapter() -> SourceQualityAdapter:
    """Return an adapter for native ``MROODFRecord`` rows."""

    def configuration(row: Any) -> tuple[Any, ...]:
        return (
            _field(row, "spacecraft_id"),
            _field(row, "receiving_station_id"),
            _field(row, "transmitting_station_id"),
            _field(row, "network_id"),
            _field(row, "observable_type_id"),
            _field(row, "uplink_band_id"),
            _field(row, "downlink_band_id"),
            _field(row, "exciter_band_id"),
            _field(row, "receiver_independent"),
            _field(row, "reference_frequency_hz"),
            _field(row, "compression_interval_s"),
            _field(row, "uplink_delay_ns"),
            _field(row, "downlink_delay_ns"),
        )

    def status(row: Any) -> SourceStatus:
        indicator = _field(row, "data_validity_indicator")
        return SourceStatus(
            valid=None if indicator is None else int(indicator) == 0,
            fields={"data_validity_indicator": indicator},
        )

    def stream(row: Any) -> tuple[Any, ...]:
        return (
            _field(row, "spacecraft_id"),
            _field(row, "network_id"),
            _field(row, "receiving_station_id"),
            _field(row, "transmitting_station_id"),
            _field(row, "observable_type_id"),
        )

    return SourceQualityAdapter(
        name="mro_odf",
        source_id=lambda row: _field(row, "source_record"),
        epoch=lambda row: _field(row, "epoch_utc"),
        value=lambda row: _field(row, "observable"),
        configuration=configuration,
        stream=stream,
        duration_s=lambda row: _field(row, "compression_interval_s"),
        status=status,
        saturated=lambda row: _field(row, "observable_integer") in (-(2**31), 2**31 - 1),
    )


def tnf_adapter() -> SourceQualityAdapter:
    """Return an adapter for native ``TNFObservation`` rows."""

    def epoch(row: Any) -> datetime | None:
        integration = _field(row, "integration_start_utc")
        if isinstance(integration, datetime):
            return integration
        metadata = _field(row, "metadata")
        block = _field(metadata, "block_epoch_utc")
        offset = _as_float(_field(row, "sample_offset_s", default=0.0))
        if isinstance(block, datetime) and offset is not None:
            return block + timedelta(seconds=offset)
        return None

    def configuration(row: Any) -> tuple[Any, ...]:
        metadata = _field(row, "metadata")
        return (
            _field(row, "mission_id"),
            _field(row, "format_code"),
            _field(row, "units"),
            _field(metadata, "spacecraft_id"),
            _field(metadata, "station_stream_source"),
            _field(metadata, "uplink_band"),
            _field(metadata, "downlink_station_id"),
            _field(metadata, "downlink_channel_number"),
            _field(metadata, "predicts_mode"),
            _field(metadata, "predicts_uplink_station"),
            _field(metadata, "validated_uplink_station"),
            _field(metadata, "validated_doppler_mode"),
            _field(metadata, "validated_spacecraft_coherency"),
            _field(metadata, "validated_downlink_band"),
            _field(row, "reference_frequency_hz"),
        )

    def status(row: Any) -> SourceStatus:
        validity = _field(row, "validity_flag")
        prefit = _field(row, "prefit_residual_validity")
        metadata = _field(row, "metadata")
        fts_valid = _field(metadata, "fts_valid")
        carrier_lock = _field(metadata, "carrier_lock_status")
        checks: list[tuple[str, bool]] = []
        if validity is not None:
            checks.append(("validity_flag", int(validity) == 0))
        if prefit is not None:
            checks.append(("prefit_residual_validity", int(prefit) == 1))
        if fts_valid is not None:
            checks.append(("fts_valid", int(fts_valid) == 1))
        # JPL TNF receiver metadata uses lock code 4 for carrier lock.  Keep
        # this check native and explicit; do not infer lock from signal power.
        if carrier_lock is not None:
            checks.append(("carrier_lock_status", int(carrier_lock) == 4))
        valid = None if not checks else all(result for _, result in checks)
        selected = tuple(name for name, result in checks if not result) or (checks[0][0] if checks else None)
        return SourceStatus(
            valid=valid,
            fields={
                "selected": selected,
                "validity_flag": validity,
                "prefit_residual_validity": prefit,
                "fts_valid": fts_valid,
                "carrier_lock_status": _field(metadata, "carrier_lock_status"),
                "spacecraft_transponder_lock": _field(metadata, "spacecraft_transponder_lock"),
            },
        )

    def stream(row: Any) -> tuple[Any, ...]:
        metadata = _field(row, "metadata")
        return (
            _field(row, "mission_id"),
            _field(row, "format_code"),
            _field(row, "units"),
            _field(metadata, "spacecraft_id"),
            _field(metadata, "station_stream_source"),
            _field(metadata, "downlink_station_id"),
            _field(metadata, "downlink_channel_number"),
        )

    return SourceQualityAdapter(
        name="tnf",
        source_id=lambda row: (_field(row, "sfdu_index"), _field(row, "sample_index")),
        epoch=epoch,
        value=lambda row: _field(row, "value"),
        configuration=configuration,
        stream=stream,
        duration_s=lambda row: _field(row, "integration_duration_s", "sample_interval_s"),
        status=status,
        slipped=lambda row: (_field(row, "slipped_cycles") or 0) != 0,
    )


def generic_source_adapter(
    *,
    name: str = "generic",
    source_id_fields: tuple[str, ...] = ("source_id", "source_record", "id"),
    epoch_fields: tuple[str, ...] = ("epoch", "epoch_utc", "time", "time_utc"),
    value_fields: tuple[str, ...] = ("value", "observable", "measurement"),
    configuration_fields: tuple[str, ...] = ("configuration", "config", "link_configuration"),
) -> SourceQualityAdapter:
    """Build an adapter for a mapping/object with conventional field names."""

    def status(row: Any) -> SourceStatus:
        valid = _field(row, "valid", "is_valid")
        if valid is None:
            validity = _field(row, "validity_flag", "data_validity_indicator")
            if validity is not None:
                valid = int(validity) == 0
        return SourceStatus(valid=None if valid is None else bool(valid), fields={"valid": valid})

    return SourceQualityAdapter(
        name=name,
        source_id=lambda row: _field(row, *source_id_fields),
        epoch=lambda row: _field(row, *epoch_fields),
        value=lambda row: _field(row, *value_fields),
        configuration=lambda row: _field(row, *configuration_fields),
        duration_s=lambda row: _field(row, "duration_s", "integration_duration_s"),
        status=status,
        slipped=lambda row: (_field(row, "slipped_cycles", "slip_count") or 0) != 0,
        saturated=lambda row: bool(_field(row, "saturated", default=False)),
        sentinel=lambda row: bool(_field(row, "sentinel", default=False)),
    )


def screen_mro_odf_records(records: Iterable[Any], **kwargs: Any) -> SourceQualityReport:
    """Screen MRO ODF records with native field/status semantics."""

    return screen_source_records(records, adapter=mro_odf_adapter(), **kwargs)


def screen_tnf_observations(records: Iterable[Any], **kwargs: Any) -> SourceQualityReport:
    """Screen TNF observations with native receiver/status semantics."""

    return screen_source_records(records, adapter=tnf_adapter(), **kwargs)


__all__ = [
    "BOUNDARY_REASONS",
    "QUALITY_REASONS",
    "SourceStatus",
    "SourceQualityAdapter",
    "SourceQualityDecision",
    "SourceQualityReport",
    "generic_source_adapter",
    "mro_odf_adapter",
    "tnf_adapter",
    "screen_source_records",
    "screen_mro_odf_records",
    "screen_tnf_observations",
]
