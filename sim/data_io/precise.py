"""User-facing SP3-c/d and Sentinel EOF adapters with explicit time/frame semantics."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from numbers import Real

import numpy as np

from sim.frame_time import Epoch

from .common import read_text, xml_root
from .contracts import DataIOError, Trajectory
from .time import at, format_time, parse_time

# Hilla SP3-c/d P records, columns 61-80. Accuracy exponents precede
# the E/P clock and M/P orbit flags. Omitted trailing columns are blanks.
_SP3_POSITION_SUFFIX = re.compile(r" [ 0-9+-]{2} [ 0-9+-]{2} [ 0-9+-]{2} [ 0-9+-]{3} [ E][ P]  [ M][ P] *")


def _validate_sp3_flags(flags, sample_count, discontinuities=()):
    if not isinstance(flags, (list, tuple)) or len(flags) != sample_count:
        raise DataIOError("SP3 requires one source flag string per sample.")
    for flag in flags:
        if not isinstance(flag, str) or not _SP3_POSITION_SUFFIX.fullmatch(flag.ljust(20)):
            raise DataIOError("Invalid SP3 position accuracy or event flag columns.")
    maneuvers = [i for i, flag in enumerate(flags) if flag[18:19] == "M"]
    if not set(discontinuities).issubset(maneuvers):
        raise DataIOError("SP3 cannot preserve a trajectory discontinuity without a matching source maneuver flag.")
    return maneuvers


def _sp3_missing_clock(field: str) -> bool:
    """Return whether a fixed-width SP3 clock field is its positive sentinel."""

    # SP3 reserves 999999[.9…] only for unavailable clock and clock-rate
    # values.  Position/velocity records use an all-zero vector for an absent
    # value, and a negative clock value near this magnitude remains data.
    value = field.strip()
    if value.startswith("+"):
        value = value[1:]
    if value in {"999999", "999999."}:
        return True
    whole, separator, fraction = value.partition(".")
    return whole == "999999" and bool(separator) and bool(fraction) and set(fraction) == {"9"}


def _validate_sp3_clock_records(metadata, sample_count):
    """Validate optional source clock records before formatting fixed-width fields."""

    records = metadata.get("sp3_clock_records")
    if records is None:
        return None
    if not isinstance(records, (list, tuple)):
        raise DataIOError("SP3 clock records must be a sequence when supplied.")
    if not records:
        return None
    if len(records) != sample_count:
        raise DataIOError("SP3 clock records require one record per sample.")
    allowed = {"clock_microseconds", "clock_rate_1e4_microseconds_s"}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise DataIOError(f"SP3 clock record {index} must be an object.")
        unknown = set(record) - allowed
        if unknown:
            raise DataIOError(f"SP3 clock record {index} has unsupported fields: {sorted(map(str, unknown))}.")
        for key, value in record.items():
            if value is None:
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise DataIOError(f"SP3 clock record {index} field {key} must be finite numeric data or null.")
            try:
                finite = np.isfinite(float(value))
            except OverflowError:
                finite = False
            if not finite:
                raise DataIOError(f"SP3 clock record {index} field {key} must be finite numeric data or null.")
    return records


def _epoch(fields, scale):
    if len(fields) < 6:
        raise DataIOError("Incomplete precise-orbit epoch.")
    try:
        y, m, d, h, minute = map(int, fields[:5])
        seconds = Decimal(fields[5])
    except (ValueError, InvalidOperation) as exc:
        raise DataIOError("Invalid precise-orbit epoch fields.") from exc
    if not seconds.is_finite() or not 0 <= seconds < 61:
        raise DataIOError("Invalid precise-orbit epoch seconds.")
    bounded_seconds = seconds.quantize(Decimal("0.000001"))
    if bounded_seconds != seconds:
        raise DataIOError("Precise-orbit epochs must be representable to microsecond precision.")
    second_text = format(bounded_seconds, "f")
    whole, _, fraction = second_text.partition(".")
    fraction = fraction.rstrip("0")
    value = f"{y:04}-{m:02}-{d:02}T{h:02}:{minute:02}:{int(whole):02}" + ("." + fraction if fraction else "")
    return parse_time(value, scale)


def _sp3_calendar(epoch, time_system):
    stamp = format_time(epoch, time_system).removesuffix("Z")
    if stamp[17:19] == "60":
        raise DataIOError("SP3 UTC output cannot represent a leap-second sample in this profile; select GPS or TAI.")
    return datetime.fromisoformat(stamp)


def _sp3_time_system(lines, *, compact):
    # SP3-c/d: only columns 10-12 of the first %c record declare the scale.
    # A supported token elsewhere cannot rescue an unsupported designation.
    supported = {"UTC", "GPS", "TAI"}
    scale = None
    for line in lines:
        if line.startswith("*"):
            break
        if line.startswith("%c"):
            words = line.split()
            field = words[3] if compact and len(words) >= 4 else line[9:12]
            if scale is None:
                if field not in supported:
                    raise DataIOError("SP3 requires UTC, GPS, or TAI in its header.")
                scale = field
            elif field not in {"ccc", "   ", "", scale}:
                raise DataIOError("Conflicting SP3 time-system declarations.")
            if any(word in supported for word in words[4:]):
                raise DataIOError("Conflicting SP3 time-system declarations.")
    if scale is None:
        raise DataIOError("SP3 requires UTC, GPS, or TAI in its header.")
    return scale


@dataclass(frozen=True)
class _Sp3Samples:
    object_id: str
    scale: str
    epochs: list[Epoch]
    times: np.ndarray
    positions: list[list[float]]
    velocities: list[np.ndarray | None]
    clocks: list[dict[str, float | None]]
    flags: list[str]
    breaks: list[int]


def _sp3_rows(lines, object_id, scale, other_rows):
    """Stream the first selection while grouping undecoded rows for later selections."""
    current = None
    for line in lines:
        if line.startswith("*"):
            current = _epoch(line[1:].split(), scale)
            yield current, None
        elif current is not None and line.startswith("%c"):
            raise DataIOError("SP3 time-system declarations must precede the data.")
        elif line[:1] in {"P", "V"}:
            satellite = line[1:4]
            if satellite == object_id:
                yield current, line
            elif other_rows and satellite in other_rows:
                other_rows[satellite].append((current, line))
        elif line.startswith(("EP", "EV")):
            raise DataIOError("SP3 correlation records require a separately supported covariance profile.")


def _sp3_samples(lines, object_id, *, compact=False, other_rows=None) -> _Sp3Samples:
    """Decode native samples before trajectory or validation velocity policy.

    Only the validation reader accepts headerless, space-delimited excerpts.
    """
    if not compact:
        if not lines or lines[0][:2] not in {"#c", "#d"} or lines[0][2:3] not in {"P", "V"}:
            raise DataIOError("Expected an SP3-c/d position or PV file.")
        if lines[-1] != "EOF":
            raise DataIOError("Truncated SP3 file: missing EOF at the end.")
    if any(line.rstrip() == "EOF" for line in lines[:-1]):
        raise DataIOError("SP3 EOF must occur only at the end.")
    scale = _sp3_time_system(lines, compact=compact)
    if object_id is None:
        ids = sorted({line[1:4] for line in lines if line.startswith("P")})
        if len(ids) != 1:
            raise DataIOError(f"Select an SP3 satellite explicitly: {ids}.")
        object_id = ids[0]
    rows = _sp3_rows(lines, object_id, scale, other_rows)
    return _decode_sp3_samples(lines, object_id, scale, rows, compact=compact)


def _decode_sp3_samples(lines, object_id, scale, rows, *, compact=False, epoch_count=0) -> _Sp3Samples:
    epochs, positions, velocities, clocks, flags = [], [], [], [], []
    epoch_seen = set()
    velocity_seen = False
    for current, line in rows:
        if line is None:
            epoch_count += 1
        else:
            if compact and len(line) < 60:
                fields = line[4:].split()
            else:
                fields = [line[4:18], line[18:32], line[32:46], line[46:60]] if len(line) >= 60 else []
            if current is None or len(fields) != 4:
                raise DataIOError("SP3 record lacks epoch or required columns.")
            try:
                values = [float(field) for field in fields]
            except (TypeError, ValueError, OverflowError) as exc:
                raise DataIOError("SP3 state records require finite numeric fields.") from exc
            if not all(map(math.isfinite, values)):
                raise DataIOError("SP3 state records require finite numeric fields.")
            if line[0] == "P":
                if current.tai_seconds in epoch_seen:
                    raise DataIOError("Duplicate SP3 object/epoch position record.")
                epoch_seen.add(current.tai_seconds)
                if all(v == 0 for v in values[:3]):
                    raise DataIOError("SP3 missing/invalid position records cannot become states.")
                epochs.append(current)
                positions.append(values[:3])
                velocities.append(None)
                velocity_seen = False
                clocks.append(
                    {
                        "clock_microseconds": None if _sp3_missing_clock(fields[3]) else values[3],
                        "clock_rate_1e4_microseconds_s": None,
                    }
                )
                flags.append(line[60:])
            else:
                if not epochs or epochs[-1].tai_seconds != current.tai_seconds or velocity_seen:
                    raise DataIOError("SP3 velocity must follow its unique position record.")
                velocity_seen = True
                # SP3 reserves the all-zero vector for a bad or absent PV record.
                if any(value != 0 for value in values[:3]):
                    velocities[-1] = np.asarray(values[:3]) * 1e-4
                clocks[-1]["clock_rate_1e4_microseconds_s"] = (
                    None if _sp3_missing_clock(fields[3]) else values[3]
                )
    if not epochs:
        raise DataIOError(f"No SP3 records for {object_id}.")
    if len(epochs) != epoch_count:
        raise DataIOError("SP3 requires a position for the selected satellite at every epoch.")
    times = np.asarray([e.tai_seconds - epochs[0].tai_seconds for e in epochs])
    interval = times[1] if epoch_count > 1 else None
    if not compact:
        try:
            count = int(lines[0][32:39])
            if lines[1].startswith("##"):
                interval = float(lines[1][24:38])
        except ValueError as exc:
            raise DataIOError("Invalid SP3 epoch count or interval.") from exc
        if _epoch(lines[0][3:31].split(), scale).tai_seconds != epochs[0].tai_seconds:
            raise DataIOError("SP3 first epoch differs from its header.")
        if count != epoch_count:
            raise DataIOError("SP3 epoch count differs from its header.")
    if epoch_count > 1 and (
        not math.isfinite(interval) or interval <= 0 or not np.allclose(np.diff(times), interval, rtol=0, atol=1e-6)
    ):
        raise DataIOError("SP3 samples do not follow a continuous epoch interval.")
    breaks = _validate_sp3_flags(flags, len(epochs))
    return _Sp3Samples(object_id, scale, epochs, times, positions, velocities, clocks, flags, breaks)


def read_sp3(path, *, object_id: str | None = None, frame: str, derive_velocity=False) -> Trajectory:
    lines = read_text(path).rstrip().splitlines()
    data = _sp3_samples(lines, object_id)
    return _sp3_trajectory(lines, data, frame, derive_velocity)


def _read_sp3_tracks(path, object_ids, *, frame: str, derive_velocity=False) -> list[Trajectory]:
    """Read a sequence of distinct, explicitly selected SP3 objects in caller order."""
    if not object_ids:
        return []
    lines = read_text(path).rstrip().splitlines()
    pending = {satellite: [] for satellite in object_ids[1:]}
    first = _sp3_samples(lines, object_ids[0], other_rows=pending)
    tracks = [_sp3_trajectory(lines, first, frame, derive_velocity)]
    # The first track checked every epoch marker and the shared file structure.
    # Decode remaining records in selection order so a malformed later satellite
    # cannot mask an earlier error, even when its records came first on disk.
    for satellite in object_ids[1:]:
        data = _decode_sp3_samples(
            lines, satellite, first.scale, pending.pop(satellite), epoch_count=len(first.epochs)
        )
        tracks.append(_sp3_trajectory(lines, data, frame, derive_velocity))
    return tracks


def _sp3_trajectory(lines, data, frame, derive_velocity) -> Trajectory:
    velocities = data.velocities
    derived = False
    if any(v is None for v in velocities):
        if not derive_velocity or len(data.epochs) < 3 or data.breaks:
            raise DataIOError(
                "SP3 lacks velocity: explicitly request finite-difference derivation on a continuous arc of at least three samples."
            )
        if any(v is not None for v in velocities):
            raise DataIOError("Mixed measured and derived SP3 velocities are not supported.")
        velocities = np.gradient(np.asarray(data.positions), data.times, axis=0, edge_order=2)
        derived = True
    return Trajectory(
        data.object_id,
        "EARTH",
        frame,
        data.epochs[0],
        data.times,
        np.hstack((data.positions, velocities)),
        metadata={
            "sp3_version": lines[0][1],
            "sp3_time_system": data.scale,
            "sp3_header": lines[0],
            "sp3_clock_records": data.clocks,
            "sp3_flags": data.flags,
            "discontinuity_sample_indices": data.breaks,
            "velocities_derived": derived,
            "derivation": "three-point finite differences" if derived else None,
        },
    )


def encode_sp3(trajectory: Trajectory, *, satellite_id: str, time_system="GPS", coordinate_system="ITRF") -> bytes:
    t = trajectory
    if t.center.upper() != "EARTH" or t.frame != "ITRF":
        raise DataIOError("SP3 output requires explicitly transformed Earth/ITRF states.")
    if len(satellite_id) != 3 or not satellite_id[0].isalpha() or not satellite_id[1:].isdigit():
        raise DataIOError("SP3 requires an explicit three-character satellite identifier, e.g. G01 or L01.")
    if t.covariances is not None:
        raise DataIOError("SP3 covariance mapping is outside this profile; use OEM/trajectory JSON.")
    if not 1 <= len(coordinate_system) <= 5:
        raise DataIOError("SP3 coordinate-system identifier must fit five columns.")
    time_system = time_system.upper() if isinstance(time_system, str) else ""
    if time_system not in {"UTC", "GPS", "TAI"}:
        raise DataIOError("SP3 output time system must be UTC, GPS, or TAI.")
    flags = t.metadata.get("sp3_flags", [])
    _validate_sp3_flags(flags, len(t.times_s) if flags else 0, t.metadata.get("discontinuity_sample_indices", ()))
    intervals = np.diff(t.times_s)
    if intervals.size and not np.allclose(intervals, intervals[0], atol=1e-6, rtol=0):
        raise DataIOError("SP3 output requires regular samples.")
    epoch = at(t.epoch, t.times_s[0])
    dt = _sp3_calendar(epoch, time_system)
    sec = dt.second + dt.microsecond / 1e6
    date = f"{dt.year:4} {dt.month:02} {dt.day:02} {dt.hour:02} {dt.minute:02} {sec:11.8f}"
    gps_origin = parse_time("1980-01-06T00:00:00", "GPS")
    gps_seconds = epoch.tai_seconds - gps_origin.tai_seconds
    week, sow = int(gps_seconds // 604800), gps_seconds % 604800
    # SP3 MJD and fractional day use the declared file time system.
    days = (dt - datetime(1858, 11, 17)).total_seconds() / 86400
    lines = [
        f"#dV{date} {len(t.times_s):7d} ORBIT {coordinate_system:5s} FIT OEL ",
        f"## {week:4d} {sow:15.8f} {(intervals[0] if intervals.size else 0):14.8f} {int(days):5d} {days % 1:15.13f}",
        "+    1   " + satellite_id + "  0" * 16,
    ]
    lines += ["+        " + "  0" * 17 for _ in range(4)]
    lines += ["++       " + "  0" * 17 for _ in range(5)]
    lines += [
        f"%c M  cc {time_system:3s} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
        "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000",
        "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000",
        "%i    0    0    0    0      0      0      0      0         0",
        "%i    0    0    0    0      0      0      0      0         0",
    ]
    lines += ["/* OEL bounded sampled PV export; clock absent unless preserved from source."]
    lines += ["/* No orbit accuracy or clock accuracy is implied." for _ in range(3)]
    clocks = _validate_sp3_clock_records(t.metadata, len(t.times_s))
    previous_epoch = None
    for i, (time, pv) in enumerate(zip(t.times_s, t.states)):
        dt = _sp3_calendar(at(t.epoch, time), time_system)
        if previous_epoch is not None and dt <= previous_epoch:
            raise DataIOError("SP3 output precision cannot preserve distinct sample epochs.")
        previous_epoch = dt
        lines.append(
            f"*  {dt.year:4d} {dt.month:02} {dt.day:02} {dt.hour:02} {dt.minute:02} {dt.second + dt.microsecond / 1e6:11.8f}"
        )
        clock = clocks[i] if clocks is not None else {}
        clock_microseconds = clock.get("clock_microseconds")
        clock_rate = clock.get("clock_rate_1e4_microseconds_s")
        for key, values, offset in (
            ("P", pv[:3], clock_microseconds),
            ("V", pv[3:] * 1e4, clock_rate),
        ):
            numbers = [*values, 999999.999999 if offset is None else offset]
            formatted = [f"{v:14.6f}" for v in numbers]
            if any(len(v) != 14 for v in formatted):
                raise DataIOError("SP3 field width overflow.")
            if offset is not None and _sp3_missing_clock(formatted[3]):
                raise DataIOError(f"SP3 clock field for {key} rounds to the missing-data marker.")
            if all(float(value) == 0 for value in formatted[:3]):
                raise DataIOError(f"SP3 {key} vector rounds to the missing-data marker.")
            lines.append(key + satellite_id + "".join(formatted) + (flags[i] if flags and key == "P" else ""))
    return ("\n".join([*lines, "EOF"]) + "\n").encode()


def read_sentinel_eof(path, *, frame: str, object_id: str) -> Trajectory:
    root = xml_root(read_text(path))
    nodes = root.findall(".//List_of_OSVs")
    if len(nodes) != 1:
        raise DataIOError("Sentinel EOF requires one List_of_OSVs.")
    records, epochs, auxiliary = [], [], []
    for node in nodes[0]:
        if node.tag != "OSV":
            raise DataIOError("Unsupported EOF orbit-record type.")
        fields = {}
        for child in node:
            if child.tag in fields or list(child):
                raise DataIOError("Duplicate or nonscalar EOF field.")
            fields[child.tag] = (child.text or "").strip()
            declared_unit = child.get("units")
            expected = "m/s" if child.tag in {"VX", "VY", "VZ"} else "m" if child.tag in {"X", "Y", "Z"} else None
            if expected is not None and declared_unit not in {None, expected}:
                raise DataIOError(f"EOF {child.tag} requires {expected} units.")
        required = {"UTC", "X", "Y", "Z", "VX", "VY", "VZ"}
        if not required <= fields.keys() or set(fields) - required - {"TAI", "UT1", "Absolute_Orbit", "Quality"}:
            raise DataIOError("Incomplete/unsupported EOF state fields.")
        try:
            epoch = parse_time(fields["UTC"].removeprefix("UTC="))
            record = [float(fields[k]) / 1000 for k in ("X", "Y", "Z", "VX", "VY", "VZ")]
        except (TypeError, ValueError, OverflowError) as exc:
            raise DataIOError("EOF state records require finite numeric fields and a valid UTC epoch.") from exc
        if any(not math.isfinite(value) for value in record):
            raise DataIOError("EOF state records require finite numeric fields.")
        epochs.append(epoch)
        records.append(record)
        auxiliary.append({k: value for k, value in fields.items() if k not in {"X", "Y", "Z", "VX", "VY", "VZ"}})
    if not epochs or int(nodes[0].get("count", -1)) != len(epochs):
        raise DataIOError("EOF orbit count mismatch.")
    return Trajectory(
        object_id,
        "EARTH",
        frame,
        epochs[0],
        [e.tai_seconds - epochs[0].tai_seconds for e in epochs],
        records,
        metadata={"source_format": "sentinel-eof", "original_units": "m,m/s", "source_auxiliary_records": auxiliary},
    )
