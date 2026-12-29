"""Documented CelesTrak weather syntax and existing MSIS table mapping.

No density calculations live here. Source fields remain available for audit.
The numeric table preserves the existing consumer's adjusted centered F10.7
and previous-day observed F10.7 selection; it does not change model semantics.
"""
from __future__ import annotations

import csv
import io
import math
from collections.abc import Callable
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from sim.utils.file_version import file_version

FIELDS = ["DATE", "BSRN", "ND", *[f"KP{i}" for i in range(1, 9)], "KP_SUM",
          *[f"AP{i}" for i in range(1, 9)], "AP_AVG", "CP", "C9", "ISN", "F10.7_OBS", "F10.7_ADJ",
          "F10.7_DATA_TYPE", "F10.7_OBS_CENTER81", "F10.7_OBS_LAST81", "F10.7_ADJ_CENTER81", "F10.7_ADJ_LAST81"]
TABLE_FIELDS = ["BSRN", "ND", *[f"KP{i}" for i in range(1, 9)], "KP_SUM", *[f"AP{i}" for i in range(1, 9)],
                "AP_AVG", "CP", "C9", "ISN", "F10.7_ADJ", "F10.7_ADJ_CENTER81", "F10.7_ADJ_LAST81",
                "F10.7_OBS", "F10.7_OBS_CENTER81", "F10.7_OBS_LAST81"]
QUALITIES = {"OBS", "INT", "PRD", "PRM", "PRF"}


class _ConflictingWeather:
    """Check only scalar cells requested by the three SW-All consumers."""

    def __init__(self, values, conflicts):
        self.values = values
        self.conflicts = conflicts

    def __getitem__(self, cell: tuple[int, int]):
        day = self.conflicts.get(cell)
        if day is not None:
            raise ValueError(f"Conflicting SW-All values for {date(*day)} at column index {cell[1]}.")
        return self.values[cell]


@lru_cache(maxsize=4)
def _load_swdata(
    path: str, version: tuple = (),
) -> tuple[np.ndarray | _ConflictingWeather, dict[tuple[int, int, int], int]]:
    """Load one SW-All table and its date index as one bounded cache entry.

    The table and index must share a cache lifetime.  Keeping an index in a
    separate process-global map lets it outlive an explicit loader cache clear
    and can select a stale row after a file is replaced.  Returning both from
    one bounded cache entry also lets the MSIS backends share parsing and makes
    replacement deterministic. Bounded histories supply a file version.
    Standalone callbacks retain their original path-scoped cache lifetime.
    """

    arr = np.loadtxt(str(Path(path).expanduser().resolve()), dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] < 30:
        raise ValueError(f"Unexpected SW-All shape {arr.shape} from {path}")
    arr.setflags(write=False)
    date_index: dict[tuple[int, int, int], int] = {}
    conflicts = {}
    for row_index, row in enumerate(arr):
        components = tuple(float(value) for value in row[:3])
        if not all(math.isfinite(value) and value.is_integer() for value in components):
            continue
        day = tuple(int(value) for value in components)
        first = date_index.setdefault(day, row_index)
        if first != row_index:
            # Keep explicit overrides, unused bins and unselected dates legal.
            original = arr[first]
            equal = (row == original) | (np.isnan(row) & np.isnan(original))
            for column in np.flatnonzero(~equal):
                conflicts[first, int(column)] = day
    if version and file_version(path) != version:
        raise RuntimeError(f"ONP resource changed while loading space weather: {path}")
    return (_ConflictingWeather(arr, conflicts) if conflicts else arr), date_index


class _HistoryWeather:
    """One lazily loaded SW-All input for a bounded native history."""

    def __init__(self):
        self.signature = None
        self.table = None
        self.earliest_day = None  # Lazily bound to this history's date index.
        self.nrl_inputs = None  # Last validated table-only UTC bin, local to this history.

    def load(self, raw_path):
        if self.table is None:
            path = Path(str(raw_path)).expanduser()
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[3] / path
            # Keep the lexical path so the return guard sees retargeted links.
            version = file_version(path)
            self.table = _load_swdata(str(path), version)
            self.signature = (str(path), *version)
        return self.table


def _weather_table(env, raw_path, resolve):
    # Select the table only after the model checks for explicit overrides.
    # All date, 3-hour bin and geomagnetic history selection stays per stage.
    weather = env.get("_history_sw_table")
    if isinstance(weather, _HistoryWeather):
        return weather.load(raw_path)
    return _load_swdata(resolve(str(raw_path)))


def _validate_weather_value(value, field: str, *, positive: bool = False) -> float:
    """Validate one solar-flux or geomagnetic input shared by MSIS backends."""

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite number.") from exc
    if not math.isfinite(result) or (result <= 0.0 if positive else result < 0.0):
        qualifier = "positive" if positive else "finite and nonnegative"
        raise ValueError(f"{field} must be {qualifier}.")
    return result


def _msis_ap_history(
    sw_table,
    row_for_day: Callable[[date], int],
    dt_utc: datetime,
    *,
    model_name: str,
) -> tuple[float, ...]:
    """Select NRLMSISE-00 Ap inputs from an SW-All table.

    The table stores AP1..AP8 for the UTC bins of each day.  NRLMSISE-00
    consumes the current bin, the three preceding bins, and two trailing
    eight-bin averages.  MSIS-86's maintained HPOP switch 9 is active but
    consumes only daily Ap, so it does not call this history selector.
    """

    current_day = dt_utc.date()
    current_index = row_for_day(current_day)
    if current_index < 0:
        raise RuntimeError(f"{model_name} SW data missing day {current_day}")

    rows = {0: current_index}
    slot = min(max(int(dt_utc.hour // 3), 0), 7)
    # The oldest NRLMSISE history bin is 19 bins before the current one.
    # At/after 09:00 UTC that bin is only two calendar days back; before
    # 09:00 it crosses into the third prior calendar date.
    required_days = max(-divmod(slot + offset, 8)[0] for offset in range(-19, 0))
    for day_offset in range(1, required_days + 1):
        day = current_day - timedelta(days=day_offset)
        index = row_for_day(day)
        if index < 0:
            raise RuntimeError(
                f"{model_name} SW data needs the current day and {required_days} consecutive prior days for ap history"
            )
        rows[day_offset] = index

    ap_field = f"{model_name} three-hour Ap"

    def ap_at(bin_offset: int) -> float:
        day_offset, slot_index = divmod(slot + bin_offset, 8)
        # Reject invalid bins before a positive neighbor can mask them in a mean.
        return _validate_weather_value(sw_table[rows[-day_offset], 14 + slot_index], ap_field)

    daily = float(sw_table[current_index, 22])
    current = ap_at(0)
    return (
        daily,
        current,
        ap_at(-1),
        ap_at(-2),
        ap_at(-3),
        sum(ap_at(offset) for offset in range(-4, -12, -1)) / 8.0,
        sum(ap_at(offset) for offset in range(-12, -20, -1)) / 8.0,
    )


def parse_celestrak_weather(text: str):
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != FIELDS:
        raise ValueError("Expected the documented CelesTrak space-weather CSV columns.")
    result = []
    previous = None
    for number, row in enumerate(reader, 2):
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"Invalid weather row length at {number}.")
        day = date.fromisoformat(row["DATE"])
        if previous is not None and day <= previous:
            raise ValueError("Weather dates must be unique and strictly increasing.")
        previous = day
        if row["F10.7_DATA_TYPE"] not in QUALITIES:
            raise ValueError(f"Unknown weather flux qualifier at row {number}.")
        values = dict(row)
        for field in TABLE_FIELDS:
            value = None if row[field] == "" else float(row[field])
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"Invalid weather value at row {number}.")
            values[field] = value
        values["date"] = day
        result.append(values)
    if not result:
        raise ValueError("Weather source is empty.")
    return result


def check_msis_coverage(rows, start: date, stop: date, *, allow_predictions=False):
    """stop is the last date actually sampled, not an exclusive midnight."""
    by_date = {row["date"]: row for row in rows}
    required = {f"AP{i}" for i in range(1, 9)} | {"AP_AVG", "F10.7_OBS", "F10.7_ADJ_CENTER81"}
    day = start - timedelta(days=3)
    while day <= stop:
        row = by_date.get(day)
        if row is None or any(row[k] is None for k in required):
            raise ValueError(f"MSIS inputs missing on {day}; include three prior days and complete required indices.")
        # Match both consumers' positive flux requirement on the sampled days.
        if day >= start:
            _validate_weather_value(row["F10.7_ADJ_CENTER81"], f"MSIS adjusted F10.7 on {day}", positive=True)
            prior = day - timedelta(days=1)
            _validate_weather_value(by_date[prior]["F10.7_OBS"], f"MSIS observed F10.7 on {prior}", positive=True)
        if not allow_predictions and row["F10.7_DATA_TYPE"] not in {"OBS", "INT"}:
            raise ValueError(f"Predicted weather on {day} requires allow_predictions=true.")
        day += timedelta(days=1)


def encode_msis_table(rows) -> bytes:
    lines = ["# OEL MSIS weather table v1; source quality and unused missing values remain in the acquisition receipt/source CSV."]
    for row in rows:
        day = row["date"]
        # Unused unavailable columns remain NaN; required columns are checked by study preflight.
        values = [day.year, day.month, day.day, *[float("nan") if row[k] is None else row[k] for k in TABLE_FIELDS]]
        lines.append(" ".join(format(v, ".15g") for v in values))
    return ("\n".join(lines) + "\n").encode()
