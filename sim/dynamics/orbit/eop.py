"""Governed IERS Earth-orientation ingestion for canonical frame transforms."""

from __future__ import annotations

import csv
import hashlib
import io
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from sim.dynamics.orbit.frame_time import (
    EarthOrientation,
    Epoch,
    FrameTimeError,
    TimeScale,
    _calendar_microseconds,
    _leap_table,
    _utc_offset_for_seconds,
    _utc_parts_from_tai,
    parse_epoch,
)

EOP_CONTRACT = "oel.iers-eop.v1"
_MJD_UNIX_EPOCH = 40587.0


class EopError(ValueError):
    """Raised when an EOP source cannot satisfy the governed public contract."""


@dataclass(frozen=True)
class EopRecord:
    mjd_utc: float
    xp_arcsec: float
    yp_arcsec: float
    dut1_s: float
    dx_mas: float = 0.0
    dy_mas: float = 0.0
    lod_ms: float | None = None
    quality: str = "observed"
    ddpsi_mas: float = 0.0
    ddeps_mas: float = 0.0
    dat_s: float | None = None


@dataclass(frozen=True)
class EopSeries:
    records: tuple[EopRecord, ...]
    source_format: str
    source_label: str
    source_sha256: str

    def __post_init__(self) -> None:
        if len(self.records) < 2:
            raise EopError("An EOP series requires at least two records for bounded interpolation.")
        for line_number, record in enumerate(self.records, start=1):
            _validate_record(record, line_number)
        mjd = [record.mjd_utc for record in self.records]
        if any(later <= earlier for earlier, later in zip(mjd, mjd[1:])):
            raise EopError("EOP records must have unique, strictly increasing MJD epochs.")
        if not self.source_label.strip() or not _is_sha256(self.source_sha256):
            raise EopError("EOP source provenance requires a label and lowercase SHA-256 digest.")

    @property
    def start_mjd_utc(self) -> float:
        return self.records[0].mjd_utc

    @property
    def stop_mjd_utc(self) -> float:
        return self.records[-1].mjd_utc

    def sample(self, epoch: Epoch) -> EarthOrientation:
        # Form the MJD directly. Subtracting 2400000.5 from a scalar JD can
        # round the last 20 microseconds of a leap day into the next DUT1 step.
        _, _, offset, inside_leap = _utc_parts_from_tai(epoch.tai_seconds)
        if inside_leap:
            raise FrameTimeError("Scalar Julian dates at a UTC leap-second instant are outside the v1 contract.")
        days, seconds = divmod(epoch.tai_seconds - offset, 86400.0)
        midnight = _MJD_UNIX_EPOCH + days
        mjd = midnight + seconds / 86400.0
        if seconds:
            # Sub-microsecond synthetic epochs can still round to midnight.
            mjd = min(max(mjd, math.nextafter(midnight, math.inf)), math.nextafter(midnight + 1.0, -math.inf))
        if mjd < self.start_mjd_utc or mjd > self.stop_mjd_utc:
            raise EopError(
                f"EOP epoch MJD {mjd:.9f} is outside source coverage "
                f"[{self.start_mjd_utc:.9f}, {self.stop_mjd_utc:.9f}]."
            )
        # Only the bracketing records affect linear interpolation. Any DUT1
        # wraps before the left endpoint cancel when the UTC step is restored.
        right = min(bisect_right(self.records, mjd, key=lambda row: row.mjd_utc), len(self.records) - 1)
        records = self.records[right - 1 : right + 1]
        grid = np.asarray([record.mjd_utc for record in records], dtype=float)

        def interpolate(field: str) -> float:
            values = np.asarray([float(getattr(record, field)) for record in records], dtype=float)
            return float(np.interp(mjd, grid, values))

        mas_to_rad = math.pi / (180.0 * 3600.0 * 1000.0)
        return EarthOrientation(
            dut1_s=_interpolate_dut1(mjd, grid, records),
            xp_arcsec=interpolate("xp_arcsec"),
            yp_arcsec=interpolate("yp_arcsec"),
            dx_mas=interpolate("dx_mas"),
            dy_mas=interpolate("dy_mas"),
            ddpsi_rad=interpolate("ddpsi_mas") * mas_to_rad,
            ddeps_rad=interpolate("ddeps_mas") * mas_to_rad,
            source=f"{self.source_label} ({self.source_format}, linearly interpolated)",
            source_sha256=self.source_sha256,
        )

    def resolve_ut1(self, text: str) -> Epoch:
        """Invert sampled DUT1 without extrapolating or crossing a UTC leap."""
        # UT1 and TAI have the same civil syntax. Use the linear calendar
        # reading only to seed the nearest record, even if the UT1 label falls
        # just outside the file's UTC bounds. Only the solved UTC is sampled.
        nominal = parse_epoch(text, TimeScale.TAI).tai_seconds
        mjd = _MJD_UNIX_EPOCH + nominal / 86400.0
        right = bisect_left(self.records, mjd, key=lambda row: row.mjd_utc)
        nearby = self.records[max(0, right - 1) : right + 1]
        nearest = min(nearby, key=lambda row: abs(row.mjd_utc - mjd))
        dut1 = nearest.dut1_s
        # Match the rounded UT1 label of any sample, including interior
        # midnights after a leap. Subtracting 0.1 us precision DUT1 from a
        # whole-microsecond label can otherwise land on the wrong UTC day.
        sample_utc = (nearest.mjd_utc - _MJD_UNIX_EPOCH) * 86400.0
        if _calendar_microseconds(nominal) == _calendar_microseconds(sample_utc, offset_s=dut1):
            return Epoch(sample_utc + _utc_offset_for_seconds(sample_utc), TimeScale.UT1, text)
        for _ in range(6):
            epoch = parse_epoch(text, TimeScale.UT1, dut1_s=dut1)
            sampled = self.sample(epoch).dut1_s
            # Near a half-microsecond tie, even a converged correction
            # can change the civil label and the UTC day at a leap step.
            if abs(sampled - dut1) < 0.25e-6 and parse_epoch(text, TimeScale.UT1, dut1_s=sampled) == epoch:
                return epoch
            dut1 = sampled
        raise EopError("UT1 input has no consistent sampled UTC epoch, possibly during a leap second.")

    def receipt(self, *, as_of: datetime | None = None, max_observed_age_days: float = 45.0) -> dict[str, Any]:
        maximum_age = float(max_observed_age_days)
        if not math.isfinite(maximum_age) or maximum_age < 0.0:
            raise EopError("max_observed_age_days must be finite and non-negative.")
        observed = [record for record in self.records if record.quality != "predicted"]
        last_observed = observed[-1] if observed else None
        payload: dict[str, Any] = {
            "schema": "oel.iers-eop-receipt.v1",
            "contract": EOP_CONTRACT,
            "source_format": self.source_format,
            "source_label": self.source_label,
            "source_sha256": self.source_sha256,
            "record_count": len(self.records),
            "coverage_mjd_utc": [self.start_mjd_utc, self.stop_mjd_utc],
            "last_observed_mjd_utc": None if last_observed is None else last_observed.mjd_utc,
            "interpolation": "linear; no extrapolation",
            "prediction_present": any(record.quality == "predicted" for record in self.records),
        }
        if as_of is not None:
            if as_of.tzinfo is None:
                as_of = as_of.replace(tzinfo=timezone.utc)
            as_of_mjd = _datetime_to_mjd(as_of)
            eligible_observed = [record for record in observed if record.mjd_utc <= as_of_mjd]
            last_observed = eligible_observed[-1] if eligible_observed else None
            observed_age = None if last_observed is None else as_of_mjd - last_observed.mjd_utc
            right_index = min(int(np.searchsorted(
                np.asarray([record.mjd_utc for record in self.records], dtype=float),
                as_of_mjd,
                side="left",
            )), len(self.records) - 1)
            left_index = max(0, right_index - (self.records[right_index].mjd_utc > as_of_mjd))
            prediction_used = any(
                self.records[index].quality == "predicted"
                for index in {left_index, right_index}
            )
            if as_of_mjd < self.start_mjd_utc:
                status = "not-yet-valid"
            elif as_of_mjd > self.stop_mjd_utc:
                status = "expired"
            elif observed_age is None:
                status = "prediction-only"
            elif observed_age > maximum_age:
                status = "stale"
            elif prediction_used:
                status = "prediction-only"
            else:
                status = "current"
            payload["last_observed_mjd_utc"] = None if last_observed is None else last_observed.mjd_utc
            payload["freshness"] = {
                "as_of_utc": as_of.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                "as_of_mjd_utc": as_of_mjd,
                "max_observed_age_days": maximum_age,
                "observed_age_days": observed_age,
                "status": status,
            }
        return payload


def load_iers_eop(path: str | Path, *, source_format: str = "auto", require_nutation: bool = False) -> EopSeries:
    """Read EOP. USNO finals.all requires explicit finals1980.

    Fixed-width finals.all and finals2000A.all share a layout but carry
    different angular corrections. Auto retains the finals2000A convention.
    Set require_nutation for finals1980 studies requiring both measured
    fields to be present. Prediction status remains in each row's quality.
    """
    source = Path(path).expanduser().resolve()
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    selected = str(source_format or "auto").strip().lower()
    if selected == "auto":
        selected = "c04_csv" if "," in next((line for line in text.splitlines() if line.strip()), "") else "finals2000a"
    if require_nutation and selected != "finals1980":
        raise EopError("require_nutation requires explicit source_format='finals1980'.")
    if selected == "finals2000a":
        records = tuple(_parse_finals2000a(text.splitlines()))
    elif selected == "finals1980":
        records = tuple(_parse_finals(text.splitlines(), iau1980=True, require_nutation=require_nutation))
    elif selected == "celestrak-csv":
        return parse_celestrak_eop(text, source_label=source.name, source_sha256=digest)
    elif selected == "c04_csv":
        records = tuple(_parse_c04_csv(text))
    else:
        raise EopError("source_format must be auto, finals2000a, finals1980, c04_csv, or celestrak-csv.")
    return EopSeries(records, selected, source.name, digest)


def parse_celestrak_eop(text: str, *, source_label: str, source_sha256: str) -> EopSeries:
    """CelesTrak CSV uses arcseconds and seconds; C04 uses different units."""
    reader = csv.DictReader(io.StringIO(text))
    fields = {"DATE", "MJD", "X", "Y", "UT1-UTC", "LOD", "DPSI", "DEPS", "DX", "DY", "DAT", "DATA_TYPE"}
    if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)) or set(reader.fieldnames) != fields:
        raise EopError("Expected the documented CelesTrak EOP CSV columns.")
    records = []
    for line, row in enumerate(reader, 2):
        try:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("row length")
            day = datetime.strptime(row["DATE"], "%Y-%m-%d").replace(tzinfo=timezone.utc)
            mjd = float(row["MJD"])
            if abs(mjd - _datetime_to_mjd(day)) > 1e-8 or row["DATA_TYPE"] not in {"O", "P"}:
                raise ValueError("date/quality")
            records.append(EopRecord(mjd, float(row["X"]), float(row["Y"]), float(row["UT1-UTC"]),
                dx_mas=1000 * float(row["DX"]), dy_mas=1000 * float(row["DY"]),
                lod_ms=1000 * float(row["LOD"]), quality="observed" if row["DATA_TYPE"] == "O" else "predicted",
                ddpsi_mas=1000 * float(row["DPSI"]), ddeps_mas=1000 * float(row["DEPS"]), dat_s=float(row["DAT"])))
        except (ValueError, TypeError) as exc:
            raise EopError(f"Invalid CelesTrak EOP row {line}.") from exc
    return EopSeries(tuple(records), "celestrak-csv", source_label, source_sha256)


def encode_eop_all(series: EopSeries) -> bytes:
    """Serialize explicit DAT/equinox fields for OEL's existing frame owner."""
    lines = ["# Derived from " + series.source_sha256]
    # Preserve chronological order even if observed and predicted rows alternate.
    for predicted, records in groupby(series.records, key=lambda row: row.quality == "predicted"):
        group = list(records)
        section = "PREDICTED" if predicted else "OBSERVED"
        lines.append(f"NUM_{section}_POINTS {len(group)}")
        for row in group:
            if row.dat_s is None:
                raise EopError("EOP-All export requires source-provided TAI-UTC; no leap-second guessing.")
            day = datetime.fromtimestamp((row.mjd_utc - 40587) * 86400, timezone.utc)
            values = [day.year, day.month, day.day, row.mjd_utc, row.xp_arcsec, row.yp_arcsec, row.dut1_s,
                      (row.lod_ms or 0) / 1000, row.ddpsi_mas / 1000, row.ddeps_mas / 1000,
                      row.dx_mas / 1000, row.dy_mas / 1000, row.dat_s]
            lines.append(" ".join(format(v, ".15g") for v in values))
    return ("\n".join(lines) + "\n").encode()


def audit_eop_series(
    series: EopSeries,
    *,
    as_of: datetime,
    max_observed_age_days: float = 45.0,
) -> dict[str, Any]:
    receipt = series.receipt(as_of=as_of, max_observed_age_days=max_observed_age_days)
    status = receipt["freshness"]["status"]
    return {
        "schema": "oel.iers-eop-audit.v1",
        "status": "pass" if status == "current" else "warning" if status == "prediction-only" else "fail",
        "eop": receipt,
        "non_claims": [
            "The audit checks source identity, coverage, and freshness; it does not certify EOP accuracy.",
            "Prediction use remains explicit and does not become observed data through interpolation.",
        ],
    }


def _parse_finals2000a(lines: Iterable[str]) -> Iterable[EopRecord]:
    yield from _parse_finals(lines, iau1980=False)


def _parse_finals(lines: Iterable[str], *, iau1980: bool, require_nutation: bool = False) -> Iterable[EopRecord]:
    label = "finals1980" if iau1980 else "finals2000A"
    for line_number, line in enumerate(lines, start=1):
        # The full USNO file ends with date/MJD rows beyond the prediction horizon.
        if not line[15:].strip():
            continue
        try:
            mjd = float(line[7:15])
        except ValueError:
            continue
        if len(line) < 68:
            raise EopError(f"Invalid {label} numeric field on line {line_number}.")
        final_pole_ut1 = (line[134:144], line[144:154], line[154:165])
        use_final_pole_ut1 = len(line) >= 165 and all(field.strip() for field in final_pole_ut1)
        # USNO readme.finals and readme.finals2000A assign these mas
        # columns to dPsi/dEpsilon and dX/dY respectively.
        rapid_first, rapid_second = line[97:106].strip(), line[116:125].strip()
        final_first, final_second = line[165:175].strip(), line[175:185].strip()
        uses_rapid_offsets = bool((not final_first and rapid_first) or (not final_second and rapid_second))
        if require_nutation:
            # Check the selected fixed-width fields before optional values
            # become zero. A truncated numeric suffix may still parse.
            first_end = 175 if final_first else 106
            second_end = 185 if final_second else 125
            if (
                not (final_first or rapid_first)
                or not (final_second or rapid_second)
                or len(line) < max(first_end, second_end)
                or (uses_rapid_offsets and line[95:96] not in {"I", "P"})
            ):
                raise EopError(f"Incomplete {label} nutation corrections at MJD {mjd} on line {line_number}.")
        try:
            if use_final_pole_ut1:
                xp, yp, dut1 = map(float, final_pole_ut1)
                flags = set()
            else:
                xp, yp, dut1 = float(line[18:27]), float(line[37:46]), float(line[58:68])
                flags = {line[16:17], line[57:58]}
            if uses_rapid_offsets:
                flags.add(line[95:96])
            first = _optional_float(final_first or rapid_first, 0.0)
            second = _optional_float(final_second or rapid_second, 0.0)
            lod = _optional_float(line[79:86], math.nan)
        except ValueError as exc:
            raise EopError(f"Invalid {label} numeric field on line {line_number}.") from exc
        if not flags.issubset({"I", "P"}):
            raise EopError(f"Invalid {label} quality flag on line {line_number}.")
        if "P" in flags:
            quality = "predicted"
        elif flags:
            quality = "observed-rapid"
        else:
            quality = "observed-final"
        record = EopRecord(
            mjd_utc=mjd,
            xp_arcsec=xp,
            yp_arcsec=yp,
            dut1_s=dut1,
            dx_mas=0.0 if iau1980 else first,
            dy_mas=0.0 if iau1980 else second,
            ddpsi_mas=first if iau1980 else 0.0,
            ddeps_mas=second if iau1980 else 0.0,
            lod_ms=None if math.isnan(lod) else lod,
            quality=quality,
        )
        _validate_record(record, line_number)
        yield record


def _parse_c04_csv(text: str) -> Iterable[EopRecord]:
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise EopError("IERS C04 CSV has no header.")
    if {"DPSI", "DEPS", "DAT", "DATA_TYPE"}.issubset(reader.fieldnames):
        raise EopError("CelesTrak EOP units require explicit source_format='celestrak-csv'.")
    for line_number, row in enumerate(reader, start=2):
        normalized = {_column_key(key): str(value or "").strip() for key, value in row.items() if key is not None}
        try:
            record = EopRecord(
                mjd_utc=float(_pick(normalized, "mjd", "mjdutc")),
                xp_arcsec=float(_pick(normalized, "x", "xp", "xpole", "xarcsec")),
                yp_arcsec=float(_pick(normalized, "y", "yp", "ypole", "yarcsec")),
                dut1_s=float(_pick(normalized, "ut1utc", "dut1", "ut1minusutc")),
                dx_mas=float(_pick(normalized, "dx", "dxmas", default="0")),
                dy_mas=float(_pick(normalized, "dy", "dymas", default="0")),
                lod_ms=float(_pick(normalized, "lod", "lodms")) if _pick(normalized, "lod", "lodms", default="") else None,
                quality=_normalize_quality(_pick(normalized, "datatype", "quality", default="observed-final")),
            )
        except ValueError as exc:
            raise EopError(f"Invalid IERS C04 CSV numeric field on line {line_number}.") from exc
        _validate_record(record, line_number)
        yield record


def _validate_record(record: EopRecord, line_number: int) -> None:
    values = (
        record.mjd_utc,
        record.xp_arcsec,
        record.yp_arcsec,
        record.dut1_s,
        record.dx_mas,
        record.dy_mas,
        record.ddpsi_mas,
        record.ddeps_mas,
    )
    if not all(math.isfinite(value) for value in values):
        raise EopError(f"EOP line {line_number} contains non-finite values.")
    if abs(record.xp_arcsec) >= 10 or abs(record.yp_arcsec) >= 10 or abs(record.dut1_s) >= 2:
        raise EopError(f"EOP line {line_number} is outside bounded polar-motion/DUT1 limits.")
    if record.lod_ms is not None and not math.isfinite(float(record.lod_ms)):
        raise EopError(f"EOP line {line_number} contains a non-finite LOD value.")
    if record.dat_s is not None and (not math.isfinite(record.dat_s) or not 0 <= record.dat_s <= 100 or record.dat_s != int(record.dat_s)):
        raise EopError(f"EOP line {line_number} has invalid TAI-UTC.")
    if record.quality not in {"observed", "observed-final", "observed-rapid", "predicted"}:
        raise EopError(f"EOP line {line_number} has unsupported quality {record.quality!r}.")


@lru_cache(maxsize=1)
def _leap_mjds() -> tuple[float, float, tuple[float, ...]]:
    table = _leap_table()
    return (
        _datetime_to_mjd(table.valid_from),
        _datetime_to_mjd(table.valid_through_exclusive),
        tuple(_datetime_to_mjd(entry.effective_utc) for entry in table.entries[1:]),
    )


def _interpolate_dut1(mjd: float, grid: np.ndarray, records: tuple[EopRecord, ...]) -> float:
    """Interpolate continuous UT1-TAI while preserving UTC leap discontinuities."""

    # Sparse records may span a step, or drift by nearly one second
    # with no step at all. Prefer actual transition dates to a heuristic.
    start, stop, transitions = _leap_mjds()
    if len(records) == 2:
        before = bisect_right(transitions, grid[0])
        count = bisect_right(transitions, grid[1]) - before
        if count or (start <= grid[0] and grid[1] < stop):
            if mjd == grid[1]:
                return records[1].dut1_s
            values = (records[0].dut1_s, records[1].dut1_s - count)
            restored = bisect_right(transitions, mjd) - before
            return float(np.interp(mjd, grid, values)) + restored

    continuous: list[float] = []
    wraps: list[int] = []
    wrap = 0
    previous = float(records[0].dut1_s)
    continuous.append(previous)
    wraps.append(wrap)
    for record in records[1:]:
        current = float(record.dut1_s)
        delta = current - previous
        nearest_integer = int(round(delta))
        if abs(nearest_integer) == 1 and abs(delta - nearest_integer) <= 0.1:
            wrap -= nearest_integer
        continuous.append(current + wrap)
        wraps.append(wrap)
        previous = current
    interpolated = float(np.interp(mjd, grid, np.asarray(continuous, dtype=float)))
    record_index = int(np.searchsorted(grid, mjd, side="right") - 1)
    return interpolated - wraps[max(0, min(record_index, len(wraps) - 1))]


def _normalize_quality(value: str) -> str:
    key = str(value or "").strip().lower()
    aliases = {
        "observed": "observed",
        "observed-final": "observed-final",
        "final": "observed-final",
        "observed-rapid": "observed-rapid",
        "rapid": "observed-rapid",
        "predicted": "predicted",
        "prediction": "predicted",
        "p": "predicted",
    }
    if key not in aliases:
        raise EopError(f"Unsupported EOP quality {value!r}.")
    return aliases[key]


def _column_key(value: str) -> str:
    return "".join(character for character in str(value).lower() if character.isalnum())


def _pick(row: dict[str, str], *keys: str, default: str | None = None) -> str:
    for key in keys:
        if key in row and row[key] != "":
            return row[key]
    if default is not None:
        return default
    raise EopError(f"IERS C04 CSV is missing one of the required columns: {keys}.")


def _optional_float(value: str, default: float) -> float:
    return default if not value.strip() else float(value)


def _datetime_to_mjd(value: datetime) -> float:
    unix_days = value.astimezone(timezone.utc).timestamp() / 86400.0
    return _MJD_UNIX_EPOCH + unix_days


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


__all__ = [
    "EOP_CONTRACT",
    "EopError",
    "EopRecord",
    "EopSeries",
    "audit_eop_series",
    "load_iers_eop",
]
