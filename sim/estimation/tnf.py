"""Bounded reader for DSN TRK-2-34 Tracking and Navigation Files.

The TNF format is a stream of NASA/JPL SFDUs containing a primary CHDO,
station metadata and one tracking-data CHDO.  This module keeps that native
structure visible.  It decodes the Doppler-count, carrier-frequency,
total-count-phase, and carrier-phase products needed by OD quality checks.
It does not infer station coordinates, repair invalid records, or turn a TNF
into an estimation-ready observable.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO, Iterable


class TRK234Error(ValueError):
    """The TNF is malformed or a requested data type is unsupported."""


_SFDU_HEADER = 20
_AGG_HEADER = 4
_PRIMARY_HEADER = 8
_CHDO_HEADER = 4
_TNF_EPOCH = datetime(1958, 1, 1, tzinfo=timezone.utc)
_SUPPORTED_FORMAT_CODES = frozenset({0, 1, 6, 16, 17})
_EXPECTED_SECONDARY_TYPES = {
    0: 132,
    1: 133,
    2: 132,
    3: 133,
    4: 132,
    5: 133,
    6: 134,
    7: 134,
    8: 134,
    9: 132,
    10: 135,
    11: 134,
    12: 136,
    13: 136,
    14: 134,
    15: 134,
    16: 134,
    17: 134,
}

# These are the native value lengths from the TRK-2-34 secondary CHDO
# definitions.  Later revisions may append fields, so the parser requires
# the defined prefix rather than rejecting a longer revision outright.
_MIN_SECONDARY_LENGTHS = {
    132: 66,
    133: 110,
    134: 124,
    135: 88,
    136: 98,
}


def _u1(raw: bytes, offset: int) -> int:
    return raw[offset]


def _u2(raw: bytes, offset: int) -> int:
    return int.from_bytes(raw[offset : offset + 2], "big")


def _u4(raw: bytes, offset: int) -> int:
    return int.from_bytes(raw[offset : offset + 4], "big")


def _i4(raw: bytes, offset: int) -> int:
    return int.from_bytes(raw[offset : offset + 4], "big", signed=True)


def _f4(raw: bytes, offset: int) -> float:
    return struct.unpack_from(">f", raw, offset)[0]


def _f8(raw: bytes, offset: int) -> float:
    return struct.unpack_from(">d", raw, offset)[0]


def _ascii(raw: bytes, offset: int, size: int) -> str:
    return raw[offset : offset + size].rstrip(b" \x00").decode("ascii", "replace")


def _maybe(raw: bytes, offset: int | None, width: int, reader) -> Any:
    if offset is None or offset < 0 or offset + width > len(raw):
        return None
    return reader(raw, offset)



def _time_tag(year: int, doy: int, seconds: float) -> datetime:
    leap_year = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    max_doy = 366 if leap_year else 365
    if not 1958 <= year <= 3000 or not 1 <= doy <= max_doy:
        raise TRK234Error(f"Invalid TNF time tag year/day {year}/{doy}")
    if not math.isfinite(seconds) or not 0.0 <= seconds < 86400.0:
        raise TRK234Error(f"Invalid or unrepresentable TNF seconds-of-day {seconds!r}")
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, seconds=seconds)


def _phase(high: int, low: int, fraction: int, *, sign: int = 1) -> float:
    return sign * (high * 2.0**32 + low + fraction / 2.0**32)


@dataclass(frozen=True)
class TNFStationMetadata:
    """Metadata carried by the secondary CHDO, with unknown fields preserved."""

    secondary_type: int
    secondary_length: int
    originator_id: int | None
    last_modifier_id: int | None
    spacecraft_id: int | None
    record_sequence: int | None
    block_epoch_utc: datetime
    creation_day: int | None
    creation_millisecond: int | None
    station_stream_source: int | None
    uplink_band: int | None
    uplink_assembly_number: int | None
    transmitter_number: int | None
    downlink_station_id: int | None
    downlink_channel_number: int | None
    predicts_mode: int | None
    predicts_uplink_station: int | None
    validated_uplink_station: int | None
    validated_doppler_mode: int | None
    validated_spacecraft_coherency: int | None
    validated_downlink_band: int | None
    carrier_lock_status: int | None
    fts_valid: int | None
    spacecraft_transponder_lock: int | None

    def to_dict(self) -> dict[str, Any]:
        value = dict(self.__dict__)
        value["block_epoch_utc"] = self.block_epoch_utc.isoformat()
        return value


@dataclass(frozen=True)
class TNFObservation:
    """One native measurement or phase sample from one TNF SFDU."""

    source_offset: int
    source_length: int
    sfdu_index: int
    mission_id: int
    format_code: int
    data_chdo_type: int
    data_chdo_length: int
    metadata: TNFStationMetadata
    sample_index: int
    sample_offset_s: float
    value: float
    units: str
    validity_flag: int | None
    prefit_residual: float | None
    prefit_residual_validity: int | None
    prefit_residual_tolerance: int | None
    slipped_cycles: int | None
    doppler_pseudo_residual_hz: float | None
    received_signal_level_dbm: float | None
    reference_frequency_hz: float | None
    raw_sfdu_sha256: str
    integration_start_utc: datetime | None = None
    doppler_noise_hz: float | None = None

    @property
    def valid(self) -> bool | None:
        if self.validity_flag is not None:
            return self.validity_flag == 0
        if self.prefit_residual_validity is not None:
            return self.prefit_residual_validity == 1
        return None

    def to_dict(self) -> dict[str, Any]:
        value = dict(self.__dict__)
        value["metadata"] = self.metadata.to_dict()
        if self.doppler_noise_hz is None:
            value.pop("doppler_noise_hz")
        if self.integration_start_utc is not None:
            value["integration_start_utc"] = self.integration_start_utc.isoformat()
        return value


@dataclass(frozen=True)
class TNFDocument:
    """A structurally checked TNF and its decoded observations."""

    path: str
    sha256: str
    byte_count: int
    sfdu_count: int
    records: tuple[TNFObservation, ...]
    format_counts: dict[int, int]
    observation_counts: dict[int, int]
    label_path: str | None = None
    product_id: str | None = None
    declared_start_utc: datetime | None = None
    declared_stop_utc: datetime | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "byte_count": self.byte_count,
            "sfdu_count": self.sfdu_count,
            "format_counts": {str(k): v for k, v in self.format_counts.items()},
            "observation_counts": {str(k): v for k, v in self.observation_counts.items()},
            "decoded_observations": len(self.records),
            "product_id": self.product_id,
            "declared_start_utc": self.declared_start_utc.isoformat() if self.declared_start_utc else None,
            "declared_stop_utc": self.declared_stop_utc.isoformat() if self.declared_stop_utc else None,
        }

    def audit(self) -> dict[str, Any]:
        checks = [
            ("nonempty", self.byte_count > 0),
            ("sfdu_count", self.sfdu_count > 0),
            ("records_decoded", len(self.records) > 0),
            ("counts_agree", sum(self.format_counts.values()) == self.sfdu_count),
        ]
        return {"passed": all(ok for _, ok in checks), "checks": [{"name": n, "passed": ok} for n, ok in checks]}

    def receiver_quality(self) -> dict[str, Any]:
        """Summarize native receiver flags without applying an OD screen.

        The categories are counts of values carried by the TNF.  ``None`` is
        retained as ``not_present`` because an absent flag is not evidence of
        a valid measurement.  This report is intentionally descriptive: it
        does not remove records, replace residuals, or declare an estimation
        weight.
        """

        def count(values: Iterable[int | None]) -> dict[str, int]:
            result: dict[str, int] = {}
            for value in values:
                key = "not_present" if value is None else str(value)
                result[key] = result.get(key, 0) + 1
            return result

        slipped = [row.slipped_cycles for row in self.records if row.slipped_cycles is not None]
        return {
            "decoded_records": len(self.records),
            "validity_flag": count(row.validity_flag for row in self.records),
            "prefit_residual_validity": count(row.prefit_residual_validity for row in self.records),
            "prefit_residual_tolerance": count(row.prefit_residual_tolerance for row in self.records),
            "slipped_cycles": {
                "records_with_field": len(slipped),
                "records_nonzero": sum(value != 0 for value in slipped),
                "maximum_absolute": max((abs(value) for value in slipped), default=None),
            },
            "carrier_lock_status": count(row.metadata.carrier_lock_status for row in self.records),
            "fts_valid": count(row.metadata.fts_valid for row in self.records),
        }


def _parse_label(path: Path) -> tuple[str | None, datetime | None, datetime | None]:
    if not path.exists():
        raise TRK234Error(f"TNF label does not exist: {path}")
    text = path.read_text(encoding="utf-8-sig", errors="strict")
    if text.lstrip().startswith("<"):
        if "<!DOCTYPE" in text:
            raise TRK234Error("TNF XML labels must not declare a DTD")
        try:
            root = ET.fromstring(text)
        except ET.ParseError as exc:
            raise TRK234Error("Malformed TNF XML label") from exc
        product = root.findtext("./{*}Identification_Area/{*}logical_identifier", "").strip()
        times = root.find("./{*}Observation_Area/{*}Time_Coordinates")
        if not product or times is None:
            raise TRK234Error("Missing TNF PDS4 product identifier or time coordinates")

        def utc_tag(name: str) -> datetime:
            raw = times.findtext("{*}" + name, "").strip()
            if raw.endswith("Z"):
                for pattern in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ"):
                    try:
                        return datetime.strptime(raw, pattern).replace(tzinfo=timezone.utc)
                    except ValueError:
                        continue
            raise TRK234Error(f"Unsupported TNF PDS4 UTC timestamp {raw!r}")

        start, stop = utc_tag("start_date_time"), utc_tag("stop_date_time")
        if stop < start:
            raise TRK234Error("Reversed TNF PDS4 time coordinates")
        return product, start, stop

    def value(name: str) -> str | None:
        match = re.search(rf"(?m)^\s*{re.escape(name)}\s*=\s*(.+?)\s*$", text)
        if match is None:
            return None
        result = match.group(1).strip()
        return result.strip('"')

    def timestamp(name: str) -> datetime | None:
        raw = value(name)
        if raw is None:
            return None
        for pattern in ("%Y-%jT%H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(raw, pattern).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        raise TRK234Error(f"Unsupported TNF label timestamp {raw!r}")

    return value("PRODUCT_ID") or value("FILE_NAME"), timestamp("START_TIME"), timestamp("STOP_TIME")


def _metadata(raw: bytes) -> TNFStationMetadata:
    if len(raw) < 20:
        raise TRK234Error("Secondary CHDO is shorter than its label")
    secondary_type = _u2(raw, 0)
    secondary_length = _u2(raw, 2)
    if secondary_length != len(raw) - 4:
        raise TRK234Error("Secondary CHDO length does not match its value")
    minimum_length = _MIN_SECONDARY_LENGTHS.get(secondary_type)
    if minimum_length is not None and secondary_length < minimum_length:
        raise TRK234Error(
            f"Secondary CHDO type {secondary_type} is shorter than its TRK-2-34 definition "
            f"({secondary_length} < {minimum_length})"
        )
    # The five secondary CHDOs share the spacecraft prefix, but their time
    # and station fields are intentionally different.  Do not apply the
    # derived-data offsets to the uplink or downlink records.
    if secondary_type == 132:
        seq_offset, year_offset, doy_offset, sec_offset = 12, 16, 18, 20
        creation_day_offset, creation_ms_offset = 28, 30
        uplink_band_offset = 35
        uplink_assembly_offset, transmitter_offset = 36, 37
        downlink_station_offset, downlink_channel_offset = None, None
        predicts_mode_offset, predicts_station_offset = None, None
        fts_offset, lock_offset = 42, None
        validated_offsets = (None, None, None, None)
        spacecraft_transponder_lock_offset = None
        station_stream_offset = None
    elif secondary_type == 133:
        seq_offset, year_offset, doy_offset, sec_offset = 12, 16, 18, 20
        creation_day_offset, creation_ms_offset = 28, 30
        uplink_band_offset = 39
        uplink_assembly_offset, transmitter_offset = None, None
        downlink_station_offset, downlink_channel_offset = 34, 36
        predicts_mode_offset, predicts_station_offset = 37, 38
        fts_offset, lock_offset = 48, 49
        validated_offsets = (None, None, None, None)
        spacecraft_transponder_lock_offset = None
        station_stream_offset = None
    elif secondary_type == 134:
        seq_offset, year_offset, doy_offset, sec_offset = 8, 12, 14, 16
        creation_day_offset, creation_ms_offset = 24, 26
        uplink_band_offset = 31
        uplink_assembly_offset, transmitter_offset = 32, 33
        downlink_station_offset, downlink_channel_offset = 50, 52
        predicts_mode_offset, predicts_station_offset = 53, 54
        fts_offset, lock_offset = 64, 65
        validated_offsets = (80, 81, 82, 83)
        spacecraft_transponder_lock_offset = 84
        station_stream_offset = 30
    elif secondary_type == 135:
        seq_offset, year_offset, doy_offset, sec_offset = 8, 12, 14, 16
        creation_day_offset, creation_ms_offset = 24, 26
        uplink_band_offset = 36
        uplink_assembly_offset, transmitter_offset = None, None
        downlink_station_offset, downlink_channel_offset = 31, 33
        predicts_mode_offset, predicts_station_offset = 34, 35
        fts_offset, lock_offset = 72, 73
        validated_offsets = (None, None, None, None)
        spacecraft_transponder_lock_offset = None
        station_stream_offset = None
    elif secondary_type == 136:
        seq_offset, year_offset, doy_offset, sec_offset = 8, 12, 14, 16
        creation_day_offset, creation_ms_offset = 24, 26
        uplink_band_offset = 35
        uplink_assembly_offset, transmitter_offset = None, None
        downlink_station_offset, downlink_channel_offset = 30, 32
        predicts_mode_offset, predicts_station_offset = 33, 34
        fts_offset, lock_offset = 52, 53
        validated_offsets = (56, 57, 58, None)
        spacecraft_transponder_lock_offset = 59
        station_stream_offset = None
    else:
        raise TRK234Error(f"Unsupported secondary CHDO type {secondary_type}")
    year = _maybe(raw, year_offset, 2, _u2)
    doy = _maybe(raw, doy_offset, 2, _u2)
    seconds = _maybe(raw, sec_offset, 8, _f8)
    if year is None or doy is None or seconds is None:
        raise TRK234Error("Secondary CHDO has no complete time tag")
    return TNFStationMetadata(
        secondary_type=secondary_type,
        secondary_length=secondary_length,
        originator_id=_maybe(raw, 4, 1, _u1),
        last_modifier_id=_maybe(raw, 5, 1, _u1),
        spacecraft_id=_maybe(raw, 7, 1, _u1),
        record_sequence=_maybe(raw, seq_offset, 4, _u4),
        block_epoch_utc=_time_tag(year, doy, seconds),
        creation_day=_maybe(raw, creation_day_offset, 2, _u2),
        creation_millisecond=_maybe(raw, creation_ms_offset, 4, _u4),
        station_stream_source=_maybe(raw, station_stream_offset, 1, _u1),
        uplink_band=_maybe(raw, uplink_band_offset, 1, _u1),
        uplink_assembly_number=_maybe(raw, uplink_assembly_offset, 1, _u1),
        transmitter_number=_maybe(raw, transmitter_offset, 1, _u1),
        downlink_station_id=_maybe(raw, downlink_station_offset, 1, _u1)
        if downlink_station_offset is not None
        else None,
        downlink_channel_number=_maybe(raw, downlink_channel_offset, 1, _u1)
        if downlink_channel_offset is not None
        else None,
        predicts_mode=_maybe(raw, predicts_mode_offset, 1, _u1) if predicts_mode_offset is not None else None,
        predicts_uplink_station=_maybe(raw, predicts_station_offset, 1, _u1)
        if predicts_station_offset is not None
        else None,
        validated_uplink_station=_maybe(raw, validated_offsets[0], 1, _u1),
        validated_doppler_mode=_maybe(raw, validated_offsets[1], 1, _u1),
        validated_spacecraft_coherency=_maybe(raw, validated_offsets[2], 1, _u1),
        validated_downlink_band=_maybe(raw, validated_offsets[3], 1, _u1),
        carrier_lock_status=_maybe(raw, lock_offset, 1, _u1) if lock_offset is not None else None,
        fts_valid=_maybe(raw, fts_offset, 1, _u1),
        spacecraft_transponder_lock=_maybe(raw, spacecraft_transponder_lock_offset, 1, _u1),
    )


def _observation_values(
    data: bytes,
    format_code: int,
    *,
    source_offset: int,
    source_length: int,
    sfdu_index: int,
    mission_id: int,
    metadata: TNFStationMetadata,
    raw_hash: str,
    first_downlink_phase_only: bool = False,
) -> list[TNFObservation]:
    if len(data) < 4:
        raise TRK234Error("Tracking data CHDO is shorter than its label")
    chdo_type, chdo_length = _u2(data, 0), _u2(data, 2)
    if chdo_length != len(data) - 4:
        raise TRK234Error("Tracking data CHDO length does not match its value")
    if chdo_type != 10:
        raise TRK234Error(f"Unsupported tracking data CHDO type {chdo_type}")

    def make(index: int, offset: float, value: float, units: str, **kwargs: Any) -> TNFObservation:
        return TNFObservation(
            source_offset=source_offset,
            source_length=source_length,
            sfdu_index=sfdu_index,
            mission_id=mission_id,
            format_code=format_code,
            data_chdo_type=chdo_type,
            data_chdo_length=chdo_length,
            metadata=metadata,
            sample_index=index,
            sample_offset_s=offset,
            value=float(value),
            units=units,
            raw_sfdu_sha256=raw_hash,
            **{**common, **kwargs},
        )

    common = dict(
        validity_flag=None,
        prefit_residual=None,
        prefit_residual_validity=None,
        prefit_residual_tolerance=None,
        slipped_cycles=None,
        doppler_pseudo_residual_hz=None,
        received_signal_level_dbm=None,
        reference_frequency_hz=None,
        integration_start_utc=None,
    )
    if format_code == 6:
        if chdo_length != 56:
            raise TRK234Error(f"TRK-2-34 Doppler CHDO must have length 56, got {chdo_length}")
        return [
            make(
                0,
                0.0,
                _f8(data, 30),
                "cycles",
                validity_flag=_u1(data, 51),
                doppler_pseudo_residual_hz=_f8(data, 38),
                received_signal_level_dbm=_f4(data, 10),
                reference_frequency_hz=_f8(data, 14),
            )
        ]
    if format_code == 16:
        if chdo_length < 56 or (chdo_length - 38) % 18:
            raise TRK234Error(f"Invalid TRK-2-34 carrier CHDO length {chdo_length}")
        count = (chdo_length - 38) // 18
        sample_interval = _f4(data, 30)
        if not 0.0 < sample_interval <= 3600.0:
            raise TRK234Error("Carrier CHDO observation interval is outside 0..3600 seconds")
        if not 1 <= count <= 100 or _u2(data, 28) != count:
            raise TRK234Error("Carrier CHDO observation count is inconsistent")
        return [
            make(
                i,
                i * sample_interval,
                _f8(data, 34 + 18 * i),
                "Hz",
                prefit_residual=_f4(data, 42 + 18 * i),
                prefit_residual_validity=_u1(data, 46 + 18 * i),
                prefit_residual_tolerance=_u1(data, 47 + 18 * i),
                received_signal_level_dbm=_f4(data, 24),
            )
            for i in range(count)
        ]
    if format_code == 17:
        if chdo_length < 72 or (chdo_length - 50) % 22:
            raise TRK234Error(f"Invalid TRK-2-34 total-phase CHDO length {chdo_length}")
        count = (chdo_length - 50) // 22
        sample_interval = _f4(data, 30)
        if not 0.0 < sample_interval <= 3600.0:
            raise TRK234Error("Total-phase CHDO observation interval is outside 0..3600 seconds")
        if not 1 <= count <= 100 or _u2(data, 28) != count:
            raise TRK234Error("Total-phase CHDO observation count is inconsistent")
        block_start = _time_tag(_u2(data, 34), _u2(data, 36), _f8(data, 38))
        return [
            make(
                i,
                i * sample_interval,
                _phase(_u4(data, 46 + 22 * i), _u4(data, 50 + 22 * i), _u4(data, 54 + 22 * i)),
                "cycles",
                prefit_residual=_f4(data, 58 + 22 * i),
                prefit_residual_validity=_u1(data, 62 + 22 * i),
                prefit_residual_tolerance=_u1(data, 63 + 22 * i),
                received_signal_level_dbm=_f4(data, 24),
                integration_start_utc=block_start,
            )
            for i in range(count)
        ]
    if format_code == 0:
        if chdo_length != 76:
            raise TRK234Error(f"Uplink phase CHDO must have length 76, got {chdo_length}")
        return [
            make(
                0,
                0.0,
                _phase(_u4(data, 4), _u4(data, 8), _u4(data, 12)),
                "cycles",
                reference_frequency_hz=_f8(data, 16),
            )
        ]
    if format_code == 1:
        # Downlink phase consists of ten 0.1-second samples plus an average.
        if chdo_length != 228:
            raise TRK234Error(f"Downlink phase CHDO must have length 228, got {chdo_length}")
        # The ten samples are followed by an averaged phase, the downlink
        # frequency and the receiver's Doppler quality fields.  Preserve the
        # latter on each sample so a caller can apply a policy without the
        # parser silently screening a slipped-cycle or residual record.
        return [
            make(
                i,
                i / 10.0,
                _phase(_u4(data, 28 + 12 * i), _u4(data, 32 + 12 * i), _u4(data, 36 + 12 * i)),
                "cycles",
                doppler_pseudo_residual_hz=_f4(data, 168),
                doppler_noise_hz=_f4(data, 172),
                slipped_cycles=_i4(data, 176),
                reference_frequency_hz=_f8(data, 160),
            )
            for i in range(1 if first_downlink_phase_only else 10)
        ]
    return []


def read_tnf(
    path: str | Path,
    *,
    label_path: str | Path | None = None,
    format_codes: Iterable[int] | None = None,
    max_sfdus: int | None = None,
    first_downlink_phase_only: bool = False,
) -> TNFDocument:
    """Read a TRK-2-34 TNF with bounded format and length checks.

    ``format_codes`` limits decoded observations while still walking every
    SFDU, which makes the structural count an auditable file property.  The
    parser preserves invalid observations and native validity flags.  It never
    screens, repairs or silently drops a record. For receiver diagnostics
    only, first_downlink_phase_only retains sample zero of each format-1
    SFDU with its shared quality fields. It leaves other formats unchanged.
    """
    source = Path(path)
    with source.open("rb") as stream:
        return _decode_tnf(stream, source, label_path, format_codes, max_sfdus, first_downlink_phase_only, None)


def scan_tnf(
    path: str | Path,
    consume: Callable[[TNFObservation], None],
    *,
    label_path: str | Path | None = None,
    format_codes: Iterable[int] | None = None,
    max_sfdus: int | None = None,
    first_downlink_phase_only: bool = False,
) -> dict[str, Any]:
    """Visit decoded observations in native order without retaining the archive.

    Returns the same metadata as read_tnf(...).summary(). The callback should
    retain only needed values. Its results are provisional until this function
    returns successfully, since a later record can fail validation. Exceptions
    from the callback propagate and close the input.
    """
    if not callable(consume):
        raise TRK234Error("consume must be callable")
    source = Path(path)
    with source.open("rb") as stream:
        doc = _decode_tnf(stream, source, label_path, format_codes, max_sfdus, first_downlink_phase_only, consume)
    return {**doc.summary(), "decoded_observations": sum(doc.observation_counts.values())}


def _decode_tnf(
    stream: BinaryIO,
    source: Path,
    label_path: str | Path | None,
    format_codes: Iterable[int] | None,
    max_sfdus: int | None,
    first_downlink_phase_only: bool,
    consume: Callable[[TNFObservation], None] | None,
) -> TNFDocument:
    if not isinstance(first_downlink_phase_only, bool):
        raise TRK234Error("first_downlink_phase_only must be a boolean")
    byte_count = os.fstat(stream.fileno()).st_size
    digest = hashlib.sha256()
    if byte_count < _SFDU_HEADER:
        raise TRK234Error("TNF is shorter than one SFDU label")
    selected = _SUPPORTED_FORMAT_CODES if format_codes is None else frozenset(format_codes)
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 17 for v in selected):
        raise TRK234Error("format_codes must contain integers from 0 through 17")
    if max_sfdus is not None and (isinstance(max_sfdus, bool) or not isinstance(max_sfdus, int) or max_sfdus <= 0):
        raise TRK234Error("max_sfdus must be a positive integer")
    label_file = None if label_path is None else Path(label_path)
    product_id = start = stop = None
    if label_file is not None:
        product_id, start, stop = _parse_label(label_file)
    observations: list[TNFObservation] = []
    formats: dict[int, int] = {}
    counts: dict[int, int] = {}
    offset = 0
    sfdu_index = 0
    while offset < byte_count:
        if max_sfdus is not None and sfdu_index >= max_sfdus:
            raise TRK234Error("TNF exceeds max_sfdus bound")
        if byte_count - offset < _SFDU_HEADER:
            raise TRK234Error(f"Trailing bytes at TNF offset {offset}")
        header = stream.read(_SFDU_HEADER)
        digest.update(header)
        if (
            header[:4] != b"NJPL"
            or header[4:5] != b"2"
            or header[5:6] != b"I"
            or header[8:12] not in {b"C123", b"C124", b"C125", b"C126", b"C127"}
        ):
            raise TRK234Error(f"Invalid TRK-2-34 SFDU label at offset {offset}")
        value_length = int.from_bytes(header[12:20], "big")
        total = _SFDU_HEADER + value_length
        if value_length < 40 or offset + total > byte_count:
            raise TRK234Error(f"Invalid SFDU length {value_length} at offset {offset}")
        # Two unsigned 16-bit lengths bound the portion used for decoding.
        # Hash any additional padding in chunks even for a very large SFDU.
        body = stream.read(min(value_length, 36 + 2 * 65535 + 4 - _SFDU_HEADER))
        digest.update(body)
        sfdu = header + body
        record_digest = hashlib.sha256(sfdu)
        remaining = total - len(sfdu)
        while remaining:
            chunk = stream.read(min(remaining, 65536))
            if not chunk:
                raise TRK234Error(f"Truncated TNF at offset {offset}")
            digest.update(chunk)
            record_digest.update(chunk)
            remaining -= len(chunk)
        aggregate_type, aggregate_length = _u2(sfdu, 20), _u2(sfdu, 22)
        if aggregate_type != 1 or aggregate_length < 12 or 24 + aggregate_length > total:
            raise TRK234Error(f"Invalid aggregation CHDO at offset {offset}")
        primary = sfdu[24:32]
        if _u2(primary, 0) != 2 or _u2(primary, 2) != 4:
            raise TRK234Error(f"Invalid primary CHDO at offset {offset}")
        mission_id, format_code = _u1(primary, 6), _u1(primary, 7)
        formats[format_code] = formats.get(format_code, 0) + 1
        secondary_type, secondary_length = _u2(sfdu, 32), _u2(sfdu, 34)
        secondary_end = 36 + secondary_length
        if secondary_type not in {132, 133, 134, 135, 136} or secondary_end + 4 > total:
            raise TRK234Error(f"Invalid secondary CHDO at offset {offset}")
        expected_secondary = _EXPECTED_SECONDARY_TYPES.get(format_code)
        if expected_secondary is not None and secondary_type != expected_secondary:
            raise TRK234Error(
                f"Secondary CHDO {secondary_type} does not match format {format_code} (expected {expected_secondary})"
            )
        secondary = _metadata(sfdu[32:secondary_end])
        data_type, data_length = _u2(sfdu, secondary_end), _u2(sfdu, secondary_end + 2)
        if data_type != 10 or secondary_end + 4 + data_length > total:
            raise TRK234Error(f"Invalid tracking CHDO at offset {offset}")
        if data_type == 10 and selected is not None and format_code in selected:
            data = sfdu[secondary_end : secondary_end + 4 + data_length]
            decoded = _observation_values(
                data,
                format_code,
                source_offset=offset,
                source_length=total,
                sfdu_index=sfdu_index,
                mission_id=mission_id,
                metadata=secondary,
                raw_hash=record_digest.hexdigest(),
                first_downlink_phase_only=first_downlink_phase_only,
            )
            if consume is None:
                observations.extend(decoded)
            else:
                for record in decoded:
                    consume(record)
            counts[format_code] = counts.get(format_code, 0) + len(decoded)
        offset += total
        sfdu_index += 1
    if offset != byte_count or stream.read(1):
        raise TRK234Error("TNF parser did not consume the complete file")
    return TNFDocument(
        path=str(source),
        sha256=digest.hexdigest(),
        byte_count=byte_count,
        sfdu_count=sfdu_index,
        records=tuple(observations),
        format_counts=formats,
        observation_counts=counts,
        label_path=None if label_file is None else str(label_file),
        product_id=product_id,
        declared_start_utc=start,
        declared_stop_utc=stop,
    )


__all__ = ["TRK234Error", "TNFStationMetadata", "TNFObservation", "TNFDocument", "read_tnf", "scan_tnf"]
