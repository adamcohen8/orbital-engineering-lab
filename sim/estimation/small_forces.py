"""Strict reader and OEL event adapter for NAV018 Small Forces Files.

The NAV018 SFF format is an interchange format for spacecraft small-force
reconstruction and prediction.  Its timestamps are ET strings, while its
delta-v values are J2000 m/s.  This module deliberately keeps the timestamp
conversion outside the file reader.  A caller must provide an explicit ET
epoch converter before an SFF can affect an OEL trajectory.

Reconstructed records can overlap.  The format does not define a universal
way to combine overlapping records, so schedule construction rejects them by
default.  ``overlap_policy="sum"`` is available for missions whose operations
documentation establishes that the vectors are additive.  It is recorded in
the schedule identity and never inferred from the file.

The resulting schedule implements the acceleration and jump protocol used by
the OEL augmented ONP estimator.  It can therefore be attached to an
``AugmentedONPDynamics`` instance by the explicit helper below.  Predicted
records are ECI velocity jumps applied at their ``STOPTIM`` epoch; their
optional source accumulation window is retained but is not smeared into a
continuous force.  Reconstructed records are constant acceleration
contributions over their declared intervals when the caller has explicitly
selected the additive policy.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "oel.nav018_sff.v1"
_RECORD_TYPES = frozenset({"P", "R"})
_TIME_FORMATS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S")
_MAX_REPORTED_OVERLAPS = 4096

# NAV018 calls the first three force values delta-V even for a predicted
# record.  They are always J2000 inertial quantities in metres/second for a
# velocity SFF.  OEL's Cartesian state and event protocol use kilometres and
# kilometres/second, so conversion is deliberately performed once, at the
# file-to-schedule boundary.
SOURCE_FRAME = "J2000"
SOURCE_DELTA_V_UNIT = "m/s"
OEL_DELTA_V_UNIT = "km/s"
SOURCE_GENERATION_TIME_SCALE = "UTC"
SOURCE_EVENT_TIME_SCALE = "ET"


def _finite(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be finite")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _parse_time(value: str, label: str) -> None:
    text = str(value).strip()
    for fmt in _TIME_FORMATS:
        try:
            datetime.strptime(text, fmt)
            return
        except ValueError:
            continue
    raise ValueError(f"{label} must use YYYY-MM-DD HH:MM:SS[.fff]")


def _vector3(value: Sequence[float], label: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f"{label} requires three components")
    result = tuple(_finite(item, label) for item in value)
    return result  # type: ignore[return-value]


@dataclass(frozen=True)
class SmallForcesRecord:
    """One NAV018 primary record with unmodified additional fields."""

    index: int
    record_type: str
    generation_utc: str
    start_et: str
    stop_et: str
    duration_s: float
    mass_change_kg: float
    delta_v_m_s: tuple[float, float, float]
    additional_fields: tuple[str, ...]
    line_number: int

    def __post_init__(self) -> None:
        if type(self.index) is not int or self.index <= 0:
            raise ValueError("NAV018 record index must be a positive integer")
        if self.record_type not in _RECORD_TYPES:
            raise ValueError("NAV018 supports only P and R velocity records")
        for text, label in (
            (self.generation_utc, "generation time"),
            (self.start_et, "start ET"),
            (self.stop_et, "stop ET"),
        ):
            _parse_time(text, label)
        _finite(self.duration_s, "duration")
        _finite(self.mass_change_kg, "mass change")
        _vector3(self.delta_v_m_s, "delta-v")
        if type(self.line_number) is not int or self.line_number < 1:
            raise ValueError("NAV018 line number must be positive")

    @property
    def is_prediction(self) -> bool:
        return self.record_type == "P"

    @property
    def delta_v_km_s(self) -> tuple[float, float, float]:
        """Return the J2000 delta-V converted from NAV018 m/s to km/s."""

        return tuple(component / 1000.0 for component in self.delta_v_m_s)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "record_type": self.record_type,
            "generation_utc": self.generation_utc,
            "start_et": self.start_et,
            "stop_et": self.stop_et,
            "duration_s": self.duration_s,
            "mass_change_kg": self.mass_change_kg,
            "delta_v_m_s": list(self.delta_v_m_s),
            "additional_fields": list(self.additional_fields),
            "line_number": self.line_number,
        }


@dataclass(frozen=True)
class SmallForcesFile:
    """Parsed NAV018 SFF with source receipt information."""

    source: str
    sha256: str
    header: Mapping[str, str]
    records: tuple[SmallForcesRecord, ...]
    _record_digest: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.records:
            raise ValueError("NAV018 SFF must contain at least one data record")
        if len({record.index for record in self.records}) != len(self.records):
            raise ValueError("NAV018 record indices must be unique")
        payload = [record.to_dict() for record in self.records]
        object.__setattr__(
            self,
            "_record_digest",
            hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        )

    @property
    def record_sha256(self) -> str:
        """Return a stable digest of parsed records, independent of ET origin.

        ``SmallForcesSchedule.event_sha256`` intentionally fingerprints the
        resolved elapsed epochs.  That digest therefore changes when a caller
        chooses a different elapsed-time origin.  This second digest is useful
        in a review receipt because it fingerprints the parsed NAV018 content
        without depending on that caller choice.
        """

        return self._record_digest

    def forecast_audit(
        self,
        epoch_to_seconds: Callable[[str], float],
        *,
        utc_to_seconds: Callable[[str], float],
        issue_s: float,
        available_s: float,
    ) -> SmallForcesForecastAudit:
        """Audit issue-time chronology without admitting a force schedule.

        The audit is intentionally side-effect free.  It checks the product
        production time, every record generation time, and (for reconstruction
        records) whether the reconstructed interval ends after the record was
        generated.  A future *predicted* event is not leakage: it is the
        purpose of a prediction file.  Callers can persist this compact audit
        alongside an issued forecast and then use :meth:`for_forecast` to
        enforce the same decision before a trajectory is propagated.
        """

        return audit_nav018_forecast(
            self,
            epoch_to_seconds,
            utc_to_seconds=utc_to_seconds,
            issue_s=issue_s,
            available_s=available_s,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "source": self.source,
            "sha256": self.sha256,
            "record_sha256": self.record_sha256,
            "header": dict(self.header),
            "records": [record.to_dict() for record in self.records],
        }


def read_nav018_sff(path: str | Path, *, expected_spacecraft_id: int | None = None) -> SmallForcesFile:
    """Read a fixed NAV018 text SFF without applying any force model.

    The header and all additional columns are preserved.  Only P and R
    velocity records are admitted.  Predicted acceleration records (A/X) are
    a distinct NAV018 product and fail closed until an acceleration-specific
    owner is implemented.
    """

    source = Path(path)
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("NAV018 SFF must be ASCII") from exc
    lines = text.splitlines()
    try:
        marker = next(i for i, line in enumerate(lines) if line.strip() == "$$EOH")
    except StopIteration as exc:
        raise ValueError("NAV018 SFF is missing the $$EOH header delimiter") from exc
    header: dict[str, str] = {}
    for line_number, line in enumerate(lines[:marker], 1):
        if not line.strip():
            continue
        if "=" not in line:
            raise ValueError(f"NAV018 header line {line_number} is not KEY=VALUE")
        key, value = (piece.strip() for piece in line.split("=", 1))
        if not key or key in header:
            raise ValueError(f"NAV018 header line {line_number} has a duplicate or empty key")
        header[key] = value
    required = {"MISSION_NAME", "SPACECRAFT_NAME", "DSN_SPACECRAFT_ID", "PRODUCTION_TIME", "PRODUCER_ID"}
    missing = sorted(required - set(header))
    if missing:
        raise ValueError(f"NAV018 SFF is missing required header fields: {', '.join(missing)}")
    try:
        spacecraft_id = int(header["DSN_SPACECRAFT_ID"])
    except ValueError as exc:
        raise ValueError("NAV018 DSN_SPACECRAFT_ID must be a positive integer") from exc
    if spacecraft_id <= 0:
        raise ValueError("NAV018 DSN_SPACECRAFT_ID must be positive")
    if expected_spacecraft_id is not None and spacecraft_id != expected_spacecraft_id:
        raise ValueError("NAV018 spacecraft ID does not match the expected spacecraft")
    _parse_time(header["PRODUCTION_TIME"], "production time")

    records: list[SmallForcesRecord] = []
    for line_number, line in enumerate(lines[marker + 1 :], marker + 2):
        if not line.strip():
            continue
        fields = [field.strip() for field in csv.reader([line]).__next__()]
        if len(fields) < 10:
            raise ValueError(f"NAV018 data line {line_number} has fewer than ten primary fields")
        try:
            index = int(fields[0])
        except ValueError as exc:
            raise ValueError(f"NAV018 data line {line_number} has an invalid record index") from exc
        record = SmallForcesRecord(
            index=index,
            record_type=fields[1],
            generation_utc=fields[2],
            start_et=fields[3],
            stop_et=fields[4],
            duration_s=_finite(fields[5], f"NAV018 line {line_number} duration"),
            mass_change_kg=_finite(fields[6], f"NAV018 line {line_number} mass change"),
            delta_v_m_s=_vector3(fields[7:10], f"NAV018 line {line_number} delta-v"),
            additional_fields=tuple(fields[10:]),
            line_number=line_number,
        )
        records.append(record)
    return SmallForcesFile(str(source), digest, header, tuple(records))


@dataclass(frozen=True)
class SmallForcesEvent:
    """Resolved event or reconstructed contribution in elapsed seconds."""

    source_index: int
    record_type: str
    start_s: float
    stop_s: float
    delta_v_km_s: tuple[float, float, float]
    mass_change_kg: float

    def __post_init__(self) -> None:
        if self.record_type not in _RECORD_TYPES:
            raise ValueError("Unsupported NAV018 event type")
        for value, label in ((self.start_s, "start epoch"), (self.stop_s, "stop epoch")):
            _finite(value, label)
        if self.record_type == "R" and self.stop_s <= self.start_s:
            raise ValueError("Reconstructed NAV018 intervals must have positive duration")
        if self.record_type == "P" and self.stop_s < self.start_s:
            raise ValueError("Predicted NAV018 events cannot run backwards in time")
        _vector3(self.delta_v_km_s, "delta-v")
        _finite(self.mass_change_kg, "mass change")

    @property
    def application_s(self) -> float:
        """Return the OEL jump epoch for a predicted velocity record.

        NAV018 predicted records identify an accumulation window.  ODP applies
        the resulting delta-v at the window's stop epoch; the original window
        is retained in the identity for auditability.
        """

        if self.record_type != "P":
            raise ValueError("reconstructed records do not have a jump epoch")
        return self.stop_s


@dataclass(frozen=True)
class SmallForcesForecastAudit:
    """Chronology decision for one NAV018 product at an issue time."""

    issue_s: float
    available_s: float
    produced_s: float
    record_count: int
    predicted_count: int
    reconstructed_count: int
    late_record_indices: tuple[int, ...]
    future_reconstruction_indices: tuple[int, ...]

    @property
    def admitted(self) -> bool:
        """Whether the complete product is safe to use at ``issue_s``."""

        return not (
            self.available_s > self.issue_s
            or self.produced_s > self.available_s
            or self.late_record_indices
            or self.future_reconstruction_indices
        )

    @property
    def reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if self.available_s > self.issue_s:
            reasons.append("file_arrived_after_issue")
        if self.produced_s > self.available_s:
            reasons.append("file_produced_after_availability")
        if self.late_record_indices:
            reasons.append("record_generated_after_availability")
        if self.future_reconstruction_indices:
            reasons.append("reconstruction_ends_after_generation")
        return tuple(reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue_s": self.issue_s,
            "available_s": self.available_s,
            "produced_s": self.produced_s,
            "record_count": self.record_count,
            "predicted_count": self.predicted_count,
            "reconstructed_count": self.reconstructed_count,
            "late_record_indices": list(self.late_record_indices),
            "future_reconstruction_indices": list(self.future_reconstruction_indices),
            "admitted": self.admitted,
            "reasons": list(self.reasons),
        }


def audit_nav018_forecast(
    source: SmallForcesFile,
    epoch_to_seconds: Callable[[str], float],
    *,
    utc_to_seconds: Callable[[str], float],
    issue_s: float,
    available_s: float,
) -> SmallForcesForecastAudit:
    """Return an issue-time chronology audit for a complete SFF product.

    This function performs no force conversion and never filters records.  A
    product either passes as a whole or is blocked, which prevents a caller
    from silently using a partial reconstruction history.  ``P`` records may
    describe future planned events.  ``R`` records may not describe an event
    that was not yet reconstructed when the record was generated.
    """

    issue = _finite(issue_s, "forecast issue")
    available = _finite(available_s, "file availability")
    if not isinstance(source, SmallForcesFile) or not callable(utc_to_seconds):
        raise TypeError("Forecast requires a SmallForcesFile and UTC converter")
    if not callable(epoch_to_seconds):
        raise TypeError("Forecast requires an ET converter")
    if "PRODUCTION_TIME" not in source.header:
        raise ValueError("Forecast requires a file production time")
    produced = _finite(utc_to_seconds(source.header["PRODUCTION_TIME"]), "file production epoch")
    late: list[int] = []
    future_reconstruction: list[int] = []
    for record in source.records:
        generated = _finite(utc_to_seconds(record.generation_utc), "record generation epoch")
        if generated > available:
            late.append(record.index)
        if record.record_type == "R":
            stop = _finite(epoch_to_seconds(record.stop_et), f"record {record.index} stop ET")
            if stop > generated:
                future_reconstruction.append(record.index)
    return SmallForcesForecastAudit(
        issue_s=issue,
        available_s=available,
        produced_s=produced,
        record_count=len(source.records),
        predicted_count=sum(record.is_prediction for record in source.records),
        reconstructed_count=sum(not record.is_prediction for record in source.records),
        late_record_indices=tuple(late),
        future_reconstruction_indices=tuple(future_reconstruction),
    )


class SmallForcesSchedule:
    """OEL augmented-ONP schedule built from explicit NAV018 semantics."""

    def __init__(
        self,
        source: SmallForcesFile,
        events: Sequence[SmallForcesEvent],
        *,
        overlap_policy: str,
        epoch_tolerance_s: float,
    ) -> None:
        if not isinstance(source, SmallForcesFile):
            raise TypeError("source must be a SmallForcesFile")
        if overlap_policy not in {"reject", "sum"}:
            raise ValueError("overlap_policy must be 'reject' or 'sum'")
        if not math.isfinite(epoch_tolerance_s) or epoch_tolerance_s <= 0:
            raise ValueError("epoch_tolerance_s must be positive and finite")
        if not events:
            raise ValueError("NAV018 schedule must contain at least one event")
        if any(not isinstance(event, SmallForcesEvent) for event in events):
            raise TypeError("events must contain SmallForcesEvent values")
        if len({event.source_index for event in events}) != len(events):
            raise ValueError("NAV018 event source indices must be unique")
        self.source = source
        self._forecast = None
        self._forecast_audit: SmallForcesForecastAudit | None = None
        self.events = tuple(sorted(events, key=lambda event: (event.start_s, event.stop_s, event.source_index)))
        self.overlap_policy = overlap_policy
        self.epoch_tolerance_s = float(epoch_tolerance_s)
        self.reconstructed = tuple(event for event in self.events if event.record_type == "R")
        self.predicted = tuple(event for event in self.events if event.record_type == "P")
        event_payload = [
            {
                "source_index": event.source_index,
                "record_type": event.record_type,
                "start_s": event.start_s,
                "stop_s": event.stop_s,
                "delta_v_km_s": list(event.delta_v_km_s),
                "mass_change_kg": event.mass_change_kg,
            }
            for event in self.events
        ]
        self.event_sha256 = hashlib.sha256(
            json.dumps(event_payload, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        overlap_pairs = []
        overlap_count = 0
        ordered = sorted(self.reconstructed, key=lambda event: (event.start_s, event.stop_s, event.source_index))
        active: list[SmallForcesEvent] = []
        for event in ordered:
            active = [candidate for candidate in active if candidate.stop_s > event.start_s + self.epoch_tolerance_s]
            if active:
                overlap_count += len(active)
                if len(overlap_pairs) < _MAX_REPORTED_OVERLAPS:
                    representative = max(active, key=lambda candidate: candidate.stop_s)
                    overlap_pairs.append((representative.source_index, event.source_index))
            active.append(event)
        self.overlap_pairs = tuple(overlap_pairs)
        self.overlap_count = overlap_count
        if self.overlap_pairs and overlap_policy == "reject":
            first = self.overlap_pairs[0]
            raise ValueError(
                f"NAV018 reconstructed intervals overlap at source records {first[0]} and {first[1]}; "
                "select an explicit mission-approved overlap_policy"
            )
        self.breakpoints = sorted({value for event in self.events for value in (event.start_s, event.stop_s)})
        self.control = self.identity()
        self.activation: dict[int, float] = {}
        self.commands: dict[str, tuple[float, float, list[int]]] = {}
        self.windows: dict[int, Any] = {}
        self.segments: list[Any] = []
        self.lag = None
        acceleration_breakpoints = sorted(
            {value for event in self.reconstructed for value in (event.start_s, event.stop_s)}
        )
        acceleration_changes: dict[float, np.ndarray] = {}
        for event in self.reconstructed:
            acceleration = np.asarray(event.delta_v_km_s, dtype=float) / (event.stop_s - event.start_s)
            acceleration_changes.setdefault(event.start_s, np.zeros(3, dtype=float))
            acceleration_changes[event.start_s] += acceleration
            acceleration_changes.setdefault(event.stop_s, np.zeros(3, dtype=float))
            acceleration_changes[event.stop_s] -= acceleration
        segment_acceleration = np.zeros(3, dtype=float)
        acceleration_values: list[np.ndarray] = []
        for boundary in acceleration_breakpoints[:-1]:
            segment_acceleration = segment_acceleration + acceleration_changes.get(boundary, 0.0)
            acceleration_values.append(segment_acceleration.copy())
        self._acceleration_breakpoints = tuple(acceleration_breakpoints)
        self._acceleration_values = tuple(acceleration_values)
        jumps: dict[float, tuple[np.ndarray, list[int], np.ndarray]] = {}
        for event in self.predicted:
            epoch = event.application_s
            if epoch in jumps:
                delta_v, source_indices, covariance = jumps[epoch]
                delta_v += np.asarray(event.delta_v_km_s, dtype=float)
                source_indices.append(event.source_index)
                jumps[epoch] = (delta_v, source_indices, covariance)
            else:
                jumps[epoch] = (
                    np.asarray(event.delta_v_km_s, dtype=float),
                    [event.source_index],
                    np.zeros((3, 3)),
                )
        self.jumps = jumps

    @classmethod
    def from_file(
        cls,
        source: SmallForcesFile,
        epoch_to_seconds: Callable[[str], float],
        *,
        overlap_policy: str = "reject",
        epoch_tolerance_s: float = 1.0e-9,
        expected_duration_tolerance_s: float = 2.0e-3,
    ) -> SmallForcesSchedule:
        if not isinstance(source, SmallForcesFile):
            raise TypeError("source must be a SmallForcesFile")
        if not callable(epoch_to_seconds):
            raise TypeError("epoch_to_seconds must be callable")
        if expected_duration_tolerance_s <= 0 or not math.isfinite(expected_duration_tolerance_s):
            raise ValueError("expected_duration_tolerance_s must be positive and finite")
        events: list[SmallForcesEvent] = []
        for record in source.records:
            try:
                start = _finite(epoch_to_seconds(record.start_et), f"record {record.index} start epoch")
                stop = _finite(epoch_to_seconds(record.stop_et), f"record {record.index} stop epoch")
            except Exception as exc:
                raise ValueError(f"Could not resolve NAV018 record {record.index} ET epoch") from exc
            duration = stop - start
            if record.record_type == "R":
                if duration <= 0 or abs(duration - record.duration_s) > expected_duration_tolerance_s:
                    raise ValueError(f"NAV018 reconstructed record {record.index} has inconsistent duration")
            elif duration < -epoch_tolerance_s:
                raise ValueError(f"NAV018 predicted record {record.index} has a reversed event window")
            elif record.duration_s < -expected_duration_tolerance_s:
                raise ValueError(f"NAV018 predicted record {record.index} has a negative duration")
            # NAV018 permits a predicted velocity record's DTIME to be an
            # estimated accumulation/event duration.  Unlike a reconstructed
            # record, it is not required to equal STOPTIM-STARTTIM.  The
            # predicted delta-V is still applied at STOPTIM, which is the
            # ODP event convention and avoids smearing a planned impulse.
            events.append(
                SmallForcesEvent(
                    record.index,
                    record.record_type,
                    start,
                    stop,
                    record.delta_v_km_s,
                    record.mass_change_kg,
                )
            )
        return cls(source, events, overlap_policy=overlap_policy, epoch_tolerance_s=epoch_tolerance_s)

    @classmethod
    def for_forecast(
        cls,
        source: SmallForcesFile,
        epoch_to_seconds: Callable[[str], float],
        *,
        utc_to_seconds: Callable[[str], float],
        issue_s: float,
        available_s: float,
        overlap_policy: str = "reject",
    ) -> SmallForcesSchedule:
        """Admit a whole, already delivered product at the specified forecast issue.

        Both converters must use the same elapsed-time origin as the two
        scalar epochs. A future planned maneuver is admissible. A future
        reconstruction or a product delivered later is not.
        """
        if not isinstance(source, SmallForcesFile):
            raise TypeError("Forecast requires a SmallForcesFile and UTC converter")
        audit = source.forecast_audit(
            epoch_to_seconds,
            utc_to_seconds=utc_to_seconds,
            issue_s=issue_s,
            available_s=available_s,
        )
        if audit.available_s > audit.issue_s:
            raise ValueError("Small forces file arrived after forecast issue")
        if audit.produced_s > audit.available_s:
            raise ValueError("File production time is later than declared availability")
        if audit.late_record_indices:
            raise ValueError(
                f"NAV018 record {audit.late_record_indices[0]} generated after declared availability"
            )
        if audit.future_reconstruction_indices:
            raise ValueError(
                f"NAV018 record {audit.future_reconstruction_indices[0]} reconstructs an event after its generation"
            )
        schedule = cls.from_file(source, epoch_to_seconds, overlap_policy=overlap_policy)
        schedule._forecast = {
            "issue_s": audit.issue_s,
            "available_s": audit.available_s,
            "produced_s": audit.produced_s,
        }
        schedule._forecast_audit = audit
        # ``control`` is consumed by the command/event interface.  Rebuild it
        # after admission so a downstream command receipt carries the same
        # chronology decision as the top-level schedule receipt.
        schedule.control = schedule.identity()
        return schedule

    def acceleration(self, _state: Sequence[float], t_s: float) -> np.ndarray:
        """Return additive reconstructed acceleration in km/s² at ``t_s``."""

        t = _finite(t_s, "elapsed epoch")
        if not self._acceleration_values or t < self._acceleration_breakpoints[0]:
            return np.zeros(3, dtype=float)
        index = bisect_right(self._acceleration_breakpoints, t) - 1
        if index < 0 or index >= len(self._acceleration_values):
            return np.zeros(3, dtype=float)
        return self._acceleration_values[index].copy()

    def impulse(self, t_s: float) -> np.ndarray:
        """Return all predicted impulses at an epoch in km/s."""

        t = _finite(t_s, "event epoch")
        result = np.zeros(3, dtype=float)
        for event in self.predicted:
            if abs(event.application_s - t) <= self.epoch_tolerance_s:
                result += np.asarray(event.delta_v_km_s, dtype=float)
        return result

    def jump(self, state: np.ndarray, epoch: float, direction: float, transition=None, noise=None) -> None:
        """Apply predicted P-record velocity jumps using the OEL event protocol."""

        x = np.asarray(state)
        if x.ndim != 1 or x.size < 6 or not np.isfinite(x[:6]).all():
            raise ValueError("state must contain a finite six-component Cartesian state")
        sign = _finite(direction, "event direction")
        if sign not in (-1.0, 1.0):
            raise ValueError("event direction must be +1 or -1")
        if transition is not None and np.asarray(transition).shape[0] < 6:
            raise ValueError("transition must have at least six rows")
        if noise is not None and np.asarray(noise).shape[0] < 6:
            raise ValueError("noise must have at least six rows")
        x[3:6] += sign * self.impulse(epoch)

    def status(self, t_s: float) -> dict[str, str]:
        t = _finite(t_s, "status epoch")
        return {
            str(event.source_index): (
                "pending"
                if t < (event.application_s if event.record_type == "P" else event.start_s)
                else "active"
                if event.record_type == "R" and t < event.stop_s
                else "executed"
            )
            for event in self.events
        }

    def identity(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "source": self.source.source,
            "source_sha256": self.source.sha256,
            "source_record_sha256": self.source.record_sha256,
            **({"forecast": dict(self._forecast)} if self._forecast is not None else {}),
            **({"forecast_audit": self._forecast_audit.to_dict()} if self._forecast_audit is not None else {}),
            "overlap_policy": self.overlap_policy,
            "overlap_pairs": [list(pair) for pair in self.overlap_pairs],
            "overlap_count": self.overlap_count,
            "epoch_tolerance_s": self.epoch_tolerance_s,
            "record_count": len(self.events),
            "reconstructed_count": len(self.reconstructed),
            "predicted_count": len(self.predicted),
            "event_sha256": self.event_sha256,
            "source_frame": SOURCE_FRAME,
            "source_delta_v_unit": SOURCE_DELTA_V_UNIT,
            "oel_delta_v_unit": OEL_DELTA_V_UNIT,
            "source_generation_time_scale": SOURCE_GENERATION_TIME_SCALE,
            "source_event_time_scale": SOURCE_EVENT_TIME_SCALE,
            "predicted_application": "STOPTIM impulse",
            "reconstructed_application": "constant acceleration over interval",
        }

    def receipt(self, records: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
        return {
            **self.identity(),
            "record_count": len(self.events),
            "reconstructed_count": len(self.reconstructed),
            "predicted_count": len(self.predicted),
            "status": self.status(float(records[-1]["time_s"])) if records else None,
        }


def attach_small_forces_schedule(dynamics: Any, schedule: SmallForcesSchedule) -> Any:
    """Attach a validated schedule to an OEL augmented dynamics instance.

    This helper keeps the existing estimator constructor stable while making
    the SFF-to-OEL connection explicit.  It refuses to replace a pre-existing
    command schedule and refreshes integration boundaries before propagation.
    """

    if not isinstance(schedule, SmallForcesSchedule):
        raise TypeError("schedule must be a SmallForcesSchedule")
    if not hasattr(dynamics, "schedule") or not hasattr(dynamics, "boundaries"):
        raise TypeError("dynamics must expose OEL schedule and boundaries attributes")
    if dynamics.schedule is not None:
        raise ValueError("cannot replace an existing OEL maneuver schedule")
    dynamics.schedule = schedule
    dynamics.boundaries = sorted(set(dynamics.boundaries) | set(schedule.breakpoints))
    return dynamics


__all__ = [
    "OEL_DELTA_V_UNIT",
    "SCHEMA",
    "SOURCE_DELTA_V_UNIT",
    "SOURCE_EVENT_TIME_SCALE",
    "SOURCE_FRAME",
    "SOURCE_GENERATION_TIME_SCALE",
    "SmallForcesEvent",
    "SmallForcesFile",
    "SmallForcesForecastAudit",
    "SmallForcesRecord",
    "SmallForcesSchedule",
    "attach_small_forces_schedule",
    "audit_nav018_forecast",
    "read_nav018_sff",
]
