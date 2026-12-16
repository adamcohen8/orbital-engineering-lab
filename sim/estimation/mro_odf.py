"""Bounded reader and provenance audit for NASA/JPL MRO Orbit Data Files.

The MRO radio-science archive publishes a PDS3 label alongside a fixed-length,
big-endian DSN TRK-2-18 Orbit Data File (ODF).  This module intentionally keeps
that native record format intact.  It decodes the orbit-data group into
record-level values and performs structural checks, but it does not turn a raw
ODF into estimation-ready observations without the station, timing, media and
transponder products required by the measurement model.

That boundary is important for a real-data study: a valid ODF is evidence that
records were admitted and decoded, not evidence that an orbit solution can be
fit or scored.  ``mro_study_status`` makes the remaining admission blockers
explicit instead of silently applying a reduced geometric approximation.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


class MROODFError(ValueError):
    """The supplied ODF or PDS label is not structurally admissible."""


class MROStudyBlocked(RuntimeError):
    """The ODF is structurally usable but lacks products needed for OD."""


class TRK218Error(MROODFError):
    """A TRK-2-18 ramp table or phase request is malformed."""


_ODF_EPOCH = datetime(1950, 1, 1, tzinfo=timezone.utc)
_TYPE_NAMES = {
    1: ("vlbi_doppler", "cycles"),
    2: ("vlbi_phase", "cycles"),
    3: ("quasar_vlbi_doppler", "cycles"),
    4: ("quasar_vlbi_phase", "cycles"),
    5: ("wideband_vlbi", "ns"),
    6: ("quasar_wideband_vlbi", "ns"),
    11: ("one_way_doppler", "Hz"),
    12: ("two_way_doppler", "Hz"),
    13: ("three_way_doppler", "Hz"),
    21: ("one_way_phase", "cycles"),
    22: ("two_way_phase", "cycles"),
    23: ("three_way_phase", "cycles"),
    36: ("pra_range", "range_units"),
    37: ("sra_range", "range_units"),
    41: ("gst_dn_range", "ns"),
    51: ("azimuth", "deg"),
    52: ("elevation", "deg"),
    53: ("hour_angle", "deg"),
    54: ("declination", "deg"),
    55: ("x_angle_east", "deg"),
    56: ("y_angle_east", "deg"),
    57: ("x_angle_south", "deg"),
    58: ("y_angle_south", "deg"),
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _label_value(label: str, key: str) -> str | None:
    match = re.search(rf"(?m)^\s*{re.escape(key)}\s*=\s*(.+?)\s*$", label)
    if not match:
        return None
    return match.group(1).strip()


def _quoted(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    return value


def _integer_label(label: str, key: str, *, required: bool = True) -> int | None:
    raw = _label_value(label, key)
    if raw is None:
        if required:
            raise MROODFError(f"PDS label is missing {key}")
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise MROODFError(f"PDS label {key} must be an integer") from exc
    return value


def _table_pointer(label: str, key: str) -> int:
    match = re.search(
        rf'(?m)^\s*\^{re.escape(key)}\s*=\s*\("[^"]+",\s*(\d+)\s*\)',
        label,
    )
    if match is None:
        raise MROODFError(f"PDS label is missing table pointer {key}")
    return int(match.group(1))


def _table_rows(label: str, key: str) -> int:
    marker = re.search(rf"(?m)^\s*OBJECT\s*=\s*{re.escape(key)}\s*$", label)
    if marker is None:
        raise MROODFError(f"PDS label is missing object {key}")
    rows = re.search(r"(?m)^\s*ROWS\s*=\s*(\d+)\s*$", label[marker.end() :])
    if rows is None:
        raise MROODFError(f"PDS label object {key} is missing ROWS")
    return int(rows.group(1))


def _parse_pds_time(raw: str | None) -> datetime | None:
    value = _quoted(raw)
    if value is None:
        return None
    for pattern in ("%Y-%jT%H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(value, pattern).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise MROODFError(f"Unsupported PDS UTC timestamp {value!r}")


def _bits(payload: bytes, start_bit: int, width: int) -> int:
    """Return a one-based, MSB-first bit field from a packed byte string."""

    if start_bit < 1 or width < 1 or start_bit + width - 1 > 8 * len(payload):
        raise MROODFError("ODF bit field is outside its record")
    value = int.from_bytes(payload, "big")
    shift = 8 * len(payload) - start_bit - width + 1
    return (value >> shift) & ((1 << width) - 1)


def _signed(raw: bytes) -> int:
    return int.from_bytes(raw, "big", signed=True)


def _epoch(seconds: int, milliseconds: int) -> datetime:
    return _ODF_EPOCH + timedelta(seconds=int(seconds), milliseconds=int(milliseconds))


@dataclass(frozen=True)
class MROODFRecord:
    """One decoded 36-byte orbit-data record, retaining source identity."""

    source_record: int
    raw_sha256: str
    seconds_since_1950: int
    fractional_millisecond: int
    epoch_utc: datetime
    downlink_delay_ns: int
    observable: float
    observable_integer: int
    observable_fractional: int
    observable_type_id: int
    observable_kind: str
    observable_units: str | None
    format_id: int
    receiving_station_id: int
    transmitting_station_id: int
    network_id: int
    downlink_band_id: int
    uplink_band_id: int
    exciter_band_id: int
    data_validity_indicator: int
    spacecraft_id: int
    receiver_independent: int
    reference_frequency_hz: float | None
    compression_interval_s: float | None
    uplink_delay_ns: int | None

    def doppler_interval_utc(self) -> tuple[datetime, datetime]:
        """Return the support of a midpoint-tagged compressed Doppler count.

        These are UTC receiver tags, before physical clock conversion. Use
        the mission time service for intervals crossing a UTC leap second.
        """
        if self.observable_type_id not in (11, 12, 13):
            raise MROODFError("Expected a one-, two- or three-way Doppler record")
        duration = self.compression_interval_s
        if duration is None or not np.isfinite(duration) or duration <= 0:
            raise MROODFError("Doppler count requires a positive compression interval")
        half = timedelta(seconds=duration / 2)
        return self.epoch_utc - half, self.epoch_utc + half

    def to_dict(self) -> dict[str, Any]:
        """Serialize without including the source path or raw private bytes."""

        return {
            "source_record": self.source_record,
            "raw_sha256": self.raw_sha256,
            "seconds_since_1950": self.seconds_since_1950,
            "fractional_millisecond": self.fractional_millisecond,
            "epoch_utc": self.epoch_utc.isoformat().replace("+00:00", "Z"),
            "downlink_delay_ns": self.downlink_delay_ns,
            "observable": self.observable,
            "observable_integer": self.observable_integer,
            "observable_fractional": self.observable_fractional,
            "observable_type_id": self.observable_type_id,
            "observable_kind": self.observable_kind,
            "observable_units": self.observable_units,
            "format_id": self.format_id,
            "receiving_station_id": self.receiving_station_id,
            "transmitting_station_id": self.transmitting_station_id,
            "network_id": self.network_id,
            "downlink_band_id": self.downlink_band_id,
            "uplink_band_id": self.uplink_band_id,
            "exciter_band_id": self.exciter_band_id,
            "data_validity_indicator": self.data_validity_indicator,
            "spacecraft_id": self.spacecraft_id,
            "receiver_independent": self.receiver_independent,
            "reference_frequency_hz": self.reference_frequency_hz,
            "compression_interval_s": self.compression_interval_s,
            "uplink_delay_ns": self.uplink_delay_ns,
        }


@dataclass(frozen=True)
class MROODFDocument:
    """Decoded orbit group plus non-sensitive source and label metadata."""

    source_name: str
    source_sha256: str
    label_sha256: str
    record_bytes: int
    file_records: int
    product_id: str | None
    target_name: str | None
    mission_name: str | None
    declared_station_ids: tuple[int, ...]
    declared_start_utc: datetime | None
    declared_stop_utc: datetime | None
    orbit_table_pointer: int
    orbit_table_rows: int
    records: tuple[MROODFRecord, ...]

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for row in self.records:
            counts[row.observable_kind] = counts.get(row.observable_kind, 0) + 1
        return {
            "source_name": self.source_name,
            "source_sha256": self.source_sha256,
            "label_sha256": self.label_sha256,
            "product_id": self.product_id,
            "target_name": self.target_name,
            "mission_name": self.mission_name,
            "record_bytes": self.record_bytes,
            "file_records": self.file_records,
            "orbit_table_pointer": self.orbit_table_pointer,
            "orbit_table_rows": self.orbit_table_rows,
            "decoded_records": len(self.records),
            "observable_counts": counts,
            "declared_station_ids": list(self.declared_station_ids),
            "record_station_ids": sorted({r.receiving_station_id for r in self.records}),
            "first_epoch_utc": self.records[0].epoch_utc.isoformat().replace("+00:00", "Z") if self.records else None,
            "last_epoch_utc": self.records[-1].epoch_utc.isoformat().replace("+00:00", "Z") if self.records else None,
        }

    def audit(self) -> dict[str, Any]:
        return audit_mro_odf(self)


@dataclass(frozen=True)
class TRK218Ramp:
    """One TRK-2-18 linear frequency-ramp record.

    Times are elapsed SI seconds from 1950-01-01 UTC, matching the ODF
    record time field.  ``start_hz`` is the frequency at ``start_s`` and
    ``rate_hz_s`` is the signed linear rate.  The packed station ID and the
    source record number remain attached so a calibration ledger can point
    back to the exact native record.
    """

    source_record: int
    table_station_id: int
    station_id: int
    start_s: float
    stop_s: float
    start_hz: float
    rate_hz_s: float
    start_ns_since_1950: int | None = None
    stop_ns_since_1950: int | None = None

    @property
    def stop_hz(self) -> float:
        """Return the frequency at the exclusive ramp endpoint."""

        duration = (
            (self.stop_ns_since_1950 - self.start_ns_since_1950) * 1.0e-9
            if self.start_ns_since_1950 is not None and self.stop_ns_since_1950 is not None
            else self.stop_s - self.start_s
        )
        return self.start_hz + self.rate_hz_s * duration

    def to_dict(self) -> dict[str, Any]:
        """Serialize the decoded ramp without source bytes."""

        return {
            "source_record": self.source_record,
            "table_station_id": self.table_station_id,
            "station_id": self.station_id,
            "start_s": self.start_s,
            "stop_s": self.stop_s,
            "start_hz": self.start_hz,
            "rate_hz_s": self.rate_hz_s,
            "start_ns_since_1950": self.start_ns_since_1950,
            "stop_ns_since_1950": self.stop_ns_since_1950,
        }


@dataclass(frozen=True)
class TRK218PhaseInterval:
    """One clipped interval contributing to an integrated ramp phase.

    The interval uses the same time coordinate as the phase query.  When a
    local origin is supplied, these are local offsets rather than seconds
    since 1950.
    """

    ramp_index: int
    source_record: int
    start_s: float
    stop_s: float
    phase_cycles: float


@dataclass(frozen=True)
class TRK218PhaseResult:
    """Auditable integral of a linear ramp relative to a reference."""

    phase_cycles: float
    start_s: float
    stop_s: float
    reference_hz: float
    ratio: float
    intervals: tuple[TRK218PhaseInterval, ...]
    time_origin_s: float | None = None

    @property
    def duration_s(self) -> float:
        return self.stop_s - self.start_s


def _decode_orbit_record(raw: bytes, source_record: int) -> MROODFRecord:
    if len(raw) != 36:
        raise MROODFError("ODF orbit record must contain exactly 36 bytes")
    seconds = int.from_bytes(raw[0:4], "big", signed=False)
    milliseconds = _bits(raw[4:8], 1, 10)
    downlink_delay = _bits(raw[4:8], 11, 22)
    observable_integer = _signed(raw[8:12])
    observable_fractional = _signed(raw[12:16])
    type_word = raw[16:28]
    format_id = _bits(type_word, 1, 3)
    receiving_station_id = _bits(type_word, 4, 7)
    transmitting_station_id = _bits(type_word, 11, 7)
    network_id = _bits(type_word, 18, 2)
    observable_type_id = _bits(type_word, 20, 6)
    downlink_band_id = _bits(type_word, 26, 2)
    uplink_band_id = _bits(type_word, 28, 2)
    exciter_band_id = _bits(type_word, 30, 2)
    data_validity_indicator = _bits(type_word, 32, 1)
    spacecraft_id = _bits(type_word, 40, 10)
    receiver_independent = _bits(type_word, 50, 1)
    frequency_high_millihz = _bits(type_word, 51, 22)
    frequency_low_millihz = _bits(type_word, 73, 24)
    ancillary = raw[28:36]
    # Items 20--22 are type-dependent.  Keep them as explicit raw-derived
    # values only where TRK-2-18 gives a common interpretation.
    compression_hundredths = _bits(ancillary, 21, 22)
    uplink_delay_ns = _bits(ancillary, 43, 22)
    kind, units = _TYPE_NAMES.get(observable_type_id, ("unknown", None))
    reference_frequency_hz = (
        ((frequency_high_millihz << 24) | frequency_low_millihz) * 1.0e-3
        if frequency_high_millihz or frequency_low_millihz
        else None
    )
    compression_interval_s = compression_hundredths * 0.01 if compression_hundredths else None
    return MROODFRecord(
        source_record=source_record,
        raw_sha256=_sha256(raw),
        seconds_since_1950=seconds,
        fractional_millisecond=milliseconds,
        epoch_utc=_epoch(seconds, milliseconds),
        downlink_delay_ns=downlink_delay,
        observable=observable_integer + observable_fractional * 1e-9,
        observable_integer=observable_integer,
        observable_fractional=observable_fractional,
        observable_type_id=observable_type_id,
        observable_kind=kind,
        observable_units=units,
        format_id=format_id,
        receiving_station_id=receiving_station_id,
        transmitting_station_id=transmitting_station_id,
        network_id=network_id,
        downlink_band_id=downlink_band_id,
        uplink_band_id=uplink_band_id,
        exciter_band_id=exciter_band_id,
        data_validity_indicator=data_validity_indicator,
        spacecraft_id=spacecraft_id,
        receiver_independent=receiver_independent,
        reference_frequency_hz=reference_frequency_hz,
        compression_interval_s=compression_interval_s,
        uplink_delay_ns=uplink_delay_ns,
    )


def _parse_station_ids(raw: str | None) -> tuple[int, ...]:
    if raw is None:
        return ()
    values = re.findall(r"\d+", raw)
    return tuple(int(x) for x in values)


def read_mro_odf(path: str | Path, *, label_path: str | Path | None = None) -> MROODFDocument:
    """Decode the MRO orbit-data group from a PDS3-labelled binary ODF.

    The parser is deliberately bounded to the fixed 36-byte format described
    by the accompanying label.  It does not guess an old FORMAT ID 1 layout,
    infer station coordinates, or reinterpret native Doppler counts as a
    reduced geometric measurement.
    """

    odf = Path(path)
    label = Path(label_path) if label_path is not None else odf.with_suffix(".lbl")
    try:
        raw = odf.read_bytes()
        label_raw = label.read_bytes()
    except OSError as exc:
        raise MROODFError(f"Unable to read MRO ODF and label: {exc}") from exc
    try:
        label_text = label_raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise MROODFError("MRO PDS label must be ASCII") from exc
    if _quoted(_label_value(label_text, "RECORD_TYPE")) != "FIXED_LENGTH":
        raise MROODFError("MRO ODF label must declare FIXED_LENGTH records")
    record_bytes = _integer_label(label_text, "RECORD_BYTES")
    file_records = _integer_label(label_text, "FILE_RECORDS")
    if record_bytes != 36:
        raise MROODFError("Only the documented 36-byte MRO ODF record format is supported")
    if len(raw) != record_bytes * file_records:
        raise MROODFError(
            f"ODF byte length {len(raw)} does not equal RECORD_BYTES*FILE_RECORDS ({record_bytes}*{file_records})"
        )
    pointer = _table_pointer(label_text, "ODF3C_TABLE")
    rows = _table_rows(label_text, "ODF3C_TABLE")
    start = pointer - 1  # PDS table pointers are one-based record numbers.
    if pointer < 2 or start + rows > file_records:
        raise MROODFError("ODF3C_TABLE pointer/row count is outside the ODF")
    records = tuple(
        _decode_orbit_record(raw[(start + i) * record_bytes : (start + i + 1) * record_bytes], pointer + i)
        for i in range(rows)
    )
    document = MROODFDocument(
        source_name=odf.name,
        source_sha256=_sha256(raw),
        label_sha256=_sha256(label_raw),
        record_bytes=record_bytes,
        file_records=file_records,
        product_id=_quoted(_label_value(label_text, "PRODUCT_ID")),
        target_name=_quoted(_label_value(label_text, "TARGET_NAME")),
        mission_name=_quoted(_label_value(label_text, "MISSION_NAME")),
        declared_station_ids=_parse_station_ids(_label_value(label_text, "DSN_STATION_NUMBER")),
        declared_start_utc=_parse_pds_time(_label_value(label_text, "START_TIME")),
        declared_stop_utc=_parse_pds_time(_label_value(label_text, "STOP_TIME")),
        orbit_table_pointer=pointer,
        orbit_table_rows=rows,
        records=records,
    )
    audit = audit_mro_odf(document)
    if not audit["passed"]:
        failed = ", ".join(check["name"] for check in audit["checks"] if not check["passed"])
        raise MROODFError(f"MRO ODF structural checks failed: {failed}")
    return document


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def audit_mro_odf(document: MROODFDocument) -> dict[str, Any]:
    """Run record-level independent checks without modifying the decoded rows."""

    records = document.records
    checks: list[dict[str, Any]] = []
    checks.append(
        _check(
            "declared_record_count",
            document.orbit_table_rows == len(records),
            f"label rows={document.orbit_table_rows}, decoded={len(records)}",
        )
    )
    checks.append(
        _check(
            "source_record_sequence",
            all(row.source_record == document.orbit_table_pointer + i for i, row in enumerate(records)),
            "source record IDs are contiguous and one-based",
        )
    )
    checks.append(
        _check(
            "format_id_2",
            all(row.format_id == 2 for row in records),
            "FORMAT ID is 2 for every decoded row",
        )
    )
    checks.append(
        _check(
            "finite_record_values",
            all(
                np.isfinite(
                    [
                        row.observable,
                        row.epoch_utc.timestamp(),
                        row.reference_frequency_hz or 0.0,
                        row.compression_interval_s or 0.0,
                    ]
                ).all()
                for row in records
            ),
            "decoded observables, times, frequencies and intervals are finite",
        )
    )
    checks.append(
        _check(
            "chronological_records",
            all(a.epoch_utc <= b.epoch_utc for a, b in zip(records, records[1:])),
            "orbit-data records are nondecreasing by UTC epoch",
        )
    )
    checks.append(
        _check(
            "declared_station_ids_present",
            set(document.declared_station_ids).issubset({row.receiving_station_id for row in records}),
            "each label-declared DSN station appears in the orbit group; extra IDs remain preserved",
        )
    )
    if records and document.declared_start_utc is not None:
        checks.append(
            _check(
                "label_start_time",
                abs((records[0].epoch_utc - document.declared_start_utc).total_seconds()) <= 1.0,
                "first orbit record is within one second of START_TIME",
            )
        )
    if records and document.declared_stop_utc is not None:
        checks.append(
            _check(
                "label_stop_time",
                abs((records[-1].epoch_utc - document.declared_stop_utc).total_seconds()) <= 1.0,
                "last orbit record is within one second of STOP_TIME",
            )
        )
    counts: dict[str, int] = {}
    for row in records:
        counts[row.observable_kind] = counts.get(row.observable_kind, 0) + 1
    return {
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "source_sha256": document.source_sha256,
        "label_sha256": document.label_sha256,
        "record_count": len(records),
        "observable_counts": counts,
        "invalid_record_count": sum(row.data_validity_indicator != 0 for row in records),
        "station_ids": sorted({row.receiving_station_id for row in records}),
        "unlisted_station_ids": sorted(
            {row.receiving_station_id for row in records} - set(document.declared_station_ids)
        ),
        "spacecraft_ids": sorted({row.spacecraft_id for row in records}),
    }


def mro_study_status(document: MROODFDocument) -> dict[str, Any]:
    """Return the real-data admission state without claiming a fitted orbit."""

    if document.declared_station_ids:
        station_blocker = "station coordinates, motion, antenna reference and EOP product are not in the ODF"
    else:
        station_blocker = (
            "the PDS label does not declare DSN station IDs; station identity, coordinates, motion, "
            "antenna reference and EOP product must be supplied separately"
        )

    return {
        "status": "structural_admission_only",
        "estimation_ready": False,
        "verified": [
            "PDS3 label and fixed-length binary size agree",
            "ODF3C table pointer and row count agree",
            "record-level epoch, format, station and validity checks",
            "native observable type and units are preserved",
        ],
        "blockers": [
            station_blocker,
            "frequency ramp, turnaround and count-convention calibration provenance is not admitted",
            "media, plasma, troposphere and station/spacecraft delay correction ledger is not admitted",
            "observation uncertainties and a pre-fit weighting policy are not supplied by the ODF",
            "an independent Mars trajectory/prior and a separate held-out pass are not present",
        ],
        "next_admission_products": [
            "documented DSN station and antenna metadata for each station ID",
            "TRK-2-18-compatible ramp and transponder calibration history",
            "time/EOP and media-correction records with signs, units and provenance",
            "mission event/maneuver history and an independent trajectory product",
            "a separate withheld pass or arc frozen before fitting",
        ],
        "record_summary": document.summary(),
    }


def require_estimation_ready(document: MROODFDocument) -> None:
    """Fail explicitly until required external calibration products are bound."""

    status = mro_study_status(document)
    raise MROStudyBlocked("MRO ODF is structurally admitted but not estimation-ready; " + "; ".join(status["blockers"]))


def records_by_type(document: MROODFDocument, type_ids: Iterable[int]) -> tuple[MROODFRecord, ...]:
    """Select native rows by ODF type without changing their semantics."""

    selected = set(int(value) for value in type_ids)
    return tuple(row for row in document.records if row.observable_type_id in selected)


@dataclass(frozen=True)
class TwoWayDopplerSpan:
    """Uninterrupted receiver count support in a single ODF, in UTC."""

    start_utc: datetime
    stop_utc: datetime
    source_records: tuple[int, ...]

    @property
    def duration_s(self) -> float:
        return (self.stop_utc - self.start_utc).total_seconds()


def _two_way_configuration(r: MROODFRecord, *, split_reference: bool) -> tuple:
    return (
        r.spacecraft_id,
        r.receiving_station_id,
        r.transmitting_station_id,
        r.network_id,
        r.uplink_band_id,
        r.downlink_band_id,
        r.exciter_band_id,
        r.reference_frequency_hz if split_reference else None,
        r.receiver_independent,
        r.compression_interval_s,
        r.uplink_delay_ns,
        r.downlink_delay_ns,
    )


def two_way_doppler_spans(
    records: Iterable[MROODFRecord], *, split_reference: bool = True
) -> tuple[TwoWayDopplerSpan, ...]:
    """Partition valid type-12 counts by continuous interval support.

    Pass one document in acquisition order. Interleaving stations is fine.
    Gaps, invalid counts and changes in link configuration interrupt a span.
    No measured frequency, predicted trajectory or residual enters the grouping.
    Setting split_reference=False permits *duration* across reference updates,
    never differencing frequencies across those updates. A completed span uses
    later records, so it is a batch diagnostic, not a real-time lock indicator.
    """
    if not isinstance(split_reference, bool):
        raise ValueError("split_reference must be a boolean")
    streams: dict[tuple, list[MROODFRecord]] = {}
    seen: set[int] = set()
    for row in records:
        if row.observable_type_id != 12:
            continue
        if row.source_record in seen:
            raise ValueError("Duplicate two-way Doppler source record")
        seen.add(row.source_record)
        stream = (row.spacecraft_id, row.network_id, row.receiving_station_id)
        streams.setdefault(stream, []).append(row)

    spans: list[TwoWayDopplerSpan] = []
    for rows in streams.values():
        ids: list[int] = []
        current = None
        first = previous = rows[0].doppler_interval_utc()[0]
        for row in rows:
            start, stop = row.doppler_interval_utc()
            if stop <= start:
                raise ValueError("Count duration below timestamp resolution")
            if start < previous:
                raise ValueError("Overlapping or unordered two-way Doppler intervals")
            configuration = _two_way_configuration(row, split_reference=split_reference)
            if ids and (start != previous or configuration != current or row.data_validity_indicator):
                spans.append(TwoWayDopplerSpan(first, previous, tuple(ids)))
                ids = []
            if not row.data_validity_indicator:
                if not ids:
                    first = start
                    current = configuration
                ids.append(row.source_record)
            previous = stop
        if ids:
            spans.append(TwoWayDopplerSpan(first, previous, tuple(ids)))
    return tuple(sorted(spans, key=lambda span: (span.start_utc, span.source_records[0])))


def screen_two_way_doppler_block(
    records: Sequence[MROODFRecord], *, max_step_hz: float, max_second_difference_hz: float | None = None
) -> dict[int, tuple[str, ...]]:
    """Flag a contiguous, homogeneous two-way block without altering any record.

    The caller must supply a count-to-count limit appropriate to its integration
    time, receiver and dynamics. An integer at the encoding limit is suspicious
    even when marked valid. A step identifies a pair, not the offending member.
    Return only flagged source records. Do not bridge gaps or receiver changes.
    """
    if not records or not np.isfinite(max_step_hz) or max_step_hz <= 0:
        raise ValueError("Expected a nonempty block and positive finite Doppler step limit")

    if max_second_difference_hz is not None and (
        not np.isfinite(max_second_difference_hz) or max_second_difference_hz <= 0
    ):
        raise ValueError("Expected a positive finite Doppler second difference limit")

    identity = _two_way_configuration(records[0], split_reference=True)
    flags: dict[int, list[str]] = {}
    earlier = previous = None
    for r in records:
        if (
            r.observable_type_id != 12
            or _two_way_configuration(r, split_reference=True) != identity
            or not r.compression_interval_s
        ):
            raise ValueError("Expected one homogeneous two-way Doppler block")
        if r.data_validity_indicator:
            flags.setdefault(r.source_record, []).append("invalid_flag")
        if r.observable_integer in (-(2**31), 2**31 - 1):
            flags.setdefault(r.source_record, []).append("integer_limit")
        if previous is not None:
            if r.epoch_utc - previous.epoch_utc != timedelta(seconds=r.compression_interval_s):
                raise ValueError("Expected contiguous Doppler epochs")
            if abs(r.observable - previous.observable) > max_step_hz:
                flags.setdefault(previous.source_record, []).append("step_after")
                flags.setdefault(r.source_record, []).append("step_before")
            if earlier is not None and max_second_difference_hz is not None:
                change = (r.observable - previous.observable) - (previous.observable - earlier.observable)
                if abs(change) > max_second_difference_hz:
                    flags.setdefault(earlier.source_record, []).append("curvature_after")
                    flags.setdefault(previous.source_record, []).append("curvature_center")
                    flags.setdefault(r.source_record, []).append("curvature_before")
        earlier, previous = previous, r
    return {key: tuple(reasons) for key, reasons in flags.items()}


def _trk218_ramp_tables(label: str) -> tuple[tuple[int, int, int], ...]:
    """Return ``(table station, pointer, rows)`` entries from a PDS label."""

    result: list[tuple[int, int, int]] = []
    for match in re.finditer(
        r'(?m)^\s*\^ODF4B(?P<station>\d+)_TABLE\s*=\s*\("[^"]+",\s*(?P<pointer>\d+)\s*\)',
        label,
    ):
        table_station = int(match.group("station"))
        key = f"ODF4B{table_station}_TABLE"
        result.append((table_station, int(match.group("pointer")), _table_rows(label, key)))
    return tuple(result)


def _decode_trk218_ramp(
    raw: bytes,
    source_record: int,
    table_station_id: int,
) -> TRK218Ramp:
    """Decode one 36-byte TRK-2-18 ramp data record.

    TRK-2-18 stores the ramp rate and its fractional billionth in signed
    fields.  The start frequency uses a 22-bit GHz part, an unsigned Hz
    modulo-billion part and an unsigned billionth-Hz part.  Keeping these
    fields separate until the final conversion avoids interpreting the
    packed station bits as part of the frequency.
    """

    if len(raw) != 36:
        raise TRK218Error("TRK-2-18 ramp records must contain exactly 36 bytes")
    start_integer = int.from_bytes(raw[0:4], "big", signed=False)
    start_fraction = int.from_bytes(raw[4:8], "big", signed=False)
    rate_integer = int.from_bytes(raw[8:12], "big", signed=True)
    rate_fraction = int.from_bytes(raw[12:16], "big", signed=True)
    packed = int.from_bytes(raw[16:20], "big", signed=False)
    station_id = packed & ((1 << 10) - 1)
    start_ghz = packed >> 10
    frequency_integer = int.from_bytes(raw[20:24], "big", signed=False)
    frequency_fraction = int.from_bytes(raw[24:28], "big", signed=False)
    stop_integer = int.from_bytes(raw[28:32], "big", signed=False)
    stop_fraction = int.from_bytes(raw[32:36], "big", signed=False)
    start_s = start_integer + start_fraction * 1.0e-9
    stop_s = stop_integer + stop_fraction * 1.0e-9
    start_hz = start_ghz * 1.0e9 + frequency_integer + frequency_fraction * 1.0e-9
    rate_hz_s = rate_integer + rate_fraction * 1.0e-9
    values = np.asarray((start_s, stop_s, start_hz, rate_hz_s), dtype=float)
    if max(start_fraction, stop_fraction, frequency_integer, frequency_fraction, abs(rate_fraction)) >= 10**9:
        raise TRK218Error(f"Invalid TRK-2-18 subfield in source record {source_record}")
    if not np.isfinite(values).all() or (stop_integer, stop_fraction) < (start_integer, start_fraction):
        raise TRK218Error(f"Invalid TRK-2-18 ramp interval in source record {source_record}")
    stop_hz = start_hz + rate_hz_s * ((stop_integer - start_integer) + (stop_fraction - start_fraction) * 1.0e-9)
    if start_hz <= 0.0 or not np.isfinite(stop_hz) or stop_hz <= 0.0:
        raise TRK218Error(f"TRK-2-18 ramp frequency is not positive in source record {source_record}")
    if not 1 <= table_station_id <= 127:
        raise TRK218Error(f"TRK-2-18 table station ID {table_station_id} is outside 1..127")
    if not 1 <= station_id <= 127:
        raise TRK218Error(f"TRK-2-18 packed station ID {station_id} is outside 1..127")
    if station_id != table_station_id:
        raise TRK218Error(
            f"TRK-2-18 table station {table_station_id} disagrees with packed station {station_id} "
            f"in source record {source_record}"
        )
    return TRK218Ramp(
        source_record=source_record,
        table_station_id=table_station_id,
        station_id=station_id,
        start_s=start_s,
        stop_s=stop_s,
        start_hz=start_hz,
        rate_hz_s=rate_hz_s,
        start_ns_since_1950=start_integer * 1_000_000_000 + start_fraction,
        stop_ns_since_1950=stop_integer * 1_000_000_000 + stop_fraction,
    )


def read_trk218_ramps(
    path: str | Path,
    *,
    label_path: str | Path | None = None,
    station_id: int | None = None,
) -> tuple[TRK218Ramp, ...]:
    """Read native TRK-2-18 linear frequency ramps from a PDS3 ODF.

    The ODF remains a raw source product.  This function only decodes the
    ramp groups and retains source record identity.  It does not infer a
    station location, transponder ratio, media correction, count sign or
    estimator weighting.  Pass ``station_id`` to select one packed DSN
    station after all table records have been structurally checked.
    """

    odf = Path(path)
    label = Path(label_path) if label_path is not None else odf.with_suffix(".lbl")
    try:
        raw = odf.read_bytes()
        label_raw = label.read_bytes()
    except OSError as exc:
        raise TRK218Error(f"Unable to read TRK-2-18 ODF and label: {exc}") from exc
    try:
        label_text = label_raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise TRK218Error("TRK-2-18 PDS label must be ASCII") from exc
    if _quoted(_label_value(label_text, "RECORD_TYPE")) != "FIXED_LENGTH":
        raise TRK218Error("TRK-2-18 label must declare FIXED_LENGTH records")
    record_bytes = _integer_label(label_text, "RECORD_BYTES")
    file_records = _integer_label(label_text, "FILE_RECORDS")
    if record_bytes != 36:
        raise TRK218Error("Only 36-byte TRK-2-18 ODF records are supported")
    if len(raw) != record_bytes * file_records:
        raise TRK218Error(
            f"ODF byte length {len(raw)} does not equal RECORD_BYTES*FILE_RECORDS ({record_bytes}*{file_records})"
        )
    if station_id is not None and (
        isinstance(station_id, bool) or not isinstance(station_id, int) or not 1 <= station_id <= 127
    ):
        raise TRK218Error("station_id must be an integer in 1..127")
    tables = _trk218_ramp_tables(label_text)
    if not tables:
        raise TRK218Error("TRK-2-18 label contains no frequency-ramp tables")
    pointers: set[int] = set()
    records: list[TRK218Ramp] = []
    for table_station_id, pointer, rows in tables:
        start = pointer - 1
        if pointer < 1 or rows < 1 or start + rows > file_records:
            raise TRK218Error(f"TRK-2-18 ramp table ODF4B{table_station_id} is outside the file")
        if pointer in pointers:
            raise TRK218Error(f"TRK-2-18 ramp table pointer {pointer} is duplicated")
        pointers.add(pointer)
        for index in range(rows):
            source_record = pointer + index
            record = _decode_trk218_ramp(
                raw[(start + index) * record_bytes : (start + index + 1) * record_bytes],
                source_record,
                table_station_id,
            )
            records.append(record)
    records.sort(key=lambda row: (row.station_id, row.start_s, row.source_record))
    if station_id is not None:
        records = [row for row in records if row.station_id == station_id]
    if not records:
        raise TRK218Error(f"No TRK-2-18 ramps found for station {station_id}")
    return tuple(records)


def integrate_trk218_ramp_phase(
    ramps: Sequence[TRK218Ramp],
    start_s: float,
    stop_s: float,
    *,
    reference_hz: float = 0.0,
    ratio: float = 1.0,
    require_contiguous: bool = True,
    time_origin_s: float | None = None,
) -> TRK218PhaseResult:
    """Integrate ``ratio * (ramp frequency - reference)`` in cycles.

    The integral is analytic for each linear ramp and is split at every ramp
    boundary.  A query crossing a gap or overlap raises by default.  The
    result keeps each clipped interval, allowing an estimator receipt to show
    exactly which source records contributed.  This helper does not apply a
    Doppler sign convention.  A caller that defines observed-minus-computed
    must apply that convention explicitly.  When ``time_origin_s`` is
    supplied, ``start_s`` and ``stop_s`` are local offsets from that absolute
    seconds-since-1950 origin.  This keeps large absolute epochs out of the
    caller's floating-point subtraction.  Returned intervals use those same
    local offsets.  With no origin, query limits and returned intervals use
    absolute seconds since 1950.
    """

    if not isinstance(ramps, Sequence) or not ramps:
        raise TRK218Error("At least one TRK-2-18 ramp is required")
    try:
        start_s = float(start_s)
        stop_s = float(stop_s)
        reference_hz = float(reference_hz)
        ratio = float(ratio)
        if time_origin_s is not None:
            time_origin_s = float(time_origin_s)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TRK218Error("Ramp phase limits and parameters must be numeric") from exc
    finite_values = (start_s, stop_s, reference_hz, ratio)
    if time_origin_s is not None:
        finite_values += (time_origin_s,)
    if not np.isfinite(finite_values).all() or stop_s <= start_s or ratio <= 0:
        raise TRK218Error("Invalid TRK-2-18 phase limits, reference, or ratio")
    if any(not isinstance(ramp, TRK218Ramp) for ramp in ramps):
        raise TRK218Error("ramps must contain TRK218Ramp values")
    stations = {ramp.station_id for ramp in ramps}
    if len(stations) != 1:
        raise TRK218Error("A phase integral must use one station's ramp history")
    # Scaling a fractional absolute epoch directly loses up to hundreds of ns.
    whole = 0 if time_origin_s is None else int(time_origin_s)
    fraction = 0.0 if time_origin_s is None else time_origin_s - whole

    def boundary(ramp: TRK218Ramp, *, stop: bool) -> float:
        value = ramp.stop_s if stop else ramp.start_s
        exact = ramp.stop_ns_since_1950 if stop else ramp.start_ns_since_1950
        if exact is not None and time_origin_s is not None:
            return (exact - whole * 10**9) * 1.0e-9 - fraction
        return value if time_origin_s is None else value - time_origin_s

    query_start = start_s
    query_stop = stop_s
    ordered = tuple(sorted(ramps, key=lambda ramp: (boundary(ramp, stop=False), ramp.source_record)))
    cursor = query_start
    seen = False
    intervals: list[TRK218PhaseInterval] = []
    contributions: list[float] = []
    for index, ramp in enumerate(ordered):
        ramp_start = boundary(ramp, stop=False)
        ramp_stop = boundary(ramp, stop=True)
        if not np.isfinite((ramp_start, ramp_stop, ramp.start_hz, ramp.rate_hz_s)).all() or ramp_stop < ramp_start:
            raise TRK218Error(f"Invalid ramp in source record {ramp.source_record}")
        if ramp_stop == ramp_start or ramp_stop <= query_start:
            continue
        if ramp_start >= query_stop:
            break
        if require_contiguous and ramp_start > cursor:
            raise TRK218Error(
                f"TRK-2-18 ramp history has a gap of {ramp_start - cursor:.12g} s "
                f"before source record {ramp.source_record}"
            )
        if seen and require_contiguous and ramp_start < cursor:
            raise TRK218Error(f"TRK-2-18 ramp history overlaps before source record {ramp.source_record}")
        left = max(query_start, ramp_start)
        right = min(query_stop, ramp_stop)
        if right <= left:
            continue
        offset_left = left - ramp_start
        offset_right = right - ramp_start
        contribution = ratio * (
            (ramp.start_hz - reference_hz) * (right - left)
            + 0.5 * ramp.rate_hz_s * (offset_right * offset_right - offset_left * offset_left)
        )
        intervals.append(
            TRK218PhaseInterval(
                index,
                ramp.source_record,
                left,
                right,
                float(contribution),
            )
        )
        contributions.append(float(contribution))
        cursor = max(cursor, right)
        seen = True
    if require_contiguous and cursor < query_stop:
        raise TRK218Error(f"TRK-2-18 ramp history ends {query_stop - cursor:.12g} s before query stop")
    if not intervals:
        raise TRK218Error("TRK-2-18 phase query does not intersect a ramp")
    return TRK218PhaseResult(
        phase_cycles=float(np.sum(np.asarray(contributions, dtype=float), dtype=np.longdouble)),
        start_s=start_s,
        stop_s=stop_s,
        reference_hz=reference_hz,
        ratio=ratio,
        intervals=tuple(intervals),
        time_origin_s=time_origin_s,
    )


__all__ = [
    "MROODFError",
    "MROStudyBlocked",
    "TRK218Error",
    "TRK218Ramp",
    "TRK218PhaseInterval",
    "TRK218PhaseResult",
    "MROODFRecord",
    "MROODFDocument",
    "read_mro_odf",
    "audit_mro_odf",
    "mro_study_status",
    "require_estimation_ready",
    "records_by_type",
    "screen_two_way_doppler_block",
    "read_trk218_ramps",
    "integrate_trk218_ramp_phase",
]
