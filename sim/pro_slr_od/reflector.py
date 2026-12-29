"""Source-bound ILRS center-of-mass corrections, separate from fitted biases."""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy
from datetime import date
from functools import partial
from pathlib import Path

from sim.dynamics.orbit.epoch import julian_date_to_datetime
from sim.pro_slr_od.timing import slr_table_epoch_jd


class MissingCenterOfMassError(LookupError):
    """No table row covers this valid instrument request."""


class CenterOfMassTable:
    """One explicitly identified satellite table; no average/default fallback.

    Rows use the ILRS model's inclusive dates and wavelength bands. Ambiguous
    hardware transitions raise rather than selecting an arbitrary last row.
    A compatible ILRS data-handling model remains the caller's responsibility.
    """

    def __init__(self, path, *, satellite_ilrs_id, expected_sha256, source_url):
        self.path = Path(path).resolve()
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if self.sha256 != expected_sha256 or len(expected_sha256) != 64:
            raise ValueError("Center-of-mass table SHA-256 mismatch.")
        if not str(satellite_ilrs_id).isdigit() or not str(source_url).startswith("https://"):
            raise ValueError("Center-of-mass table requires satellite identity and source URL.")
        self.identity = dict(satellite_ilrs_id=str(satellite_ilrs_id), sha256=self.sha256, source_url=str(source_url))
        self.entries = []
        for number, line in enumerate(raw.decode("utf8").splitlines(), start=1):
            if not line.strip() or line.startswith("*"):
                continue
            fields = line.split()
            if len(fields) != 9:
                raise ValueError(f"Invalid center-of-mass table row {number}.")
            pad = int(fields[0])
            start = date(int(fields[3]), int(fields[2]), int(fields[1]))
            end = date(int(fields[6]), int(fields[5]), int(fields[4]))
            wave, value = float(fields[7]), float(fields[8])
            if start > end or not math.isfinite(wave) or wave <= 0 or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid center-of-mass table values at row {number}.")
            self.entries.append((pad, start, end, wave, value, number))
        if not self.entries:
            raise ValueError("Empty center-of-mass table.")

    def correction(self, *, satellite_ilrs_id, pad_id, observation_date, wavelength_nm):
        return self._correction(
            satellite_ilrs_id=satellite_ilrs_id, pad_id=pad_id,
            observation_date=observation_date, wavelength_nm=wavelength_nm, by_pad=None,
        )

    def _correction(self, *, satellite_ilrs_id, pad_id, observation_date, wavelength_nm, by_pad):
        if str(satellite_ilrs_id) != self.identity["satellite_ilrs_id"]:
            raise ValueError("Center-of-mass table satellite mismatch.")
        wave = float(wavelength_nm)
        if not math.isfinite(wave) or wave <= 0:
            raise ValueError("Center-of-mass wavelength must be finite and positive.")
        selected_wave = 694.0 if 600.0 <= wave <= 700.0 else 1064.0 if wave >= 1000.0 else wave
        indexed = by_pad is not None and type(pad_id) in (int, str)
        entries = by_pad.get(int(pad_id), ()) if indexed else self.entries
        matches = [
            entry
            for entry in entries
            if (indexed or entry[0] == int(pad_id))
            and entry[1] <= observation_date <= entry[2]
            and abs(entry[3] - selected_wave) <= 50.0
        ]
        if not matches:
            raise MissingCenterOfMassError(
                "No authoritative center-of-mass correction for satellite, pad, date and wavelength."
            )
        if len(matches) != 1:
            raise ValueError("Ambiguous center-of-mass hardware/date/wavelength interval.")
        entry = matches[0]
        return dict(
            **self.identity,
            table_line=entry[5],
            pad_id=int(pad_id),
            wavelength_nm=wave,
            table_wavelength_nm=entry[3],
            start_date=entry[1].isoformat(),
            end_date=entry[2].isoformat(),
            correction_mm=entry[4],
            prediction_offset_km=-entry[4] / 1.0e6,
            status="modeled",
        )


def attach_reflector_wavelengths(rows, packets):
    """Bind CoM wavelength from CRD C0 even when media is already corrected."""
    by_source = {}
    for packet in packets:
        key = str(packet["source_sha256"])
        if key in by_source:
            raise ValueError("Duplicate reflector source identity.")
        by_source[key] = packet
    result = deepcopy(list(rows))
    for row in result:
        if row["correction_flags"].get("center_of_mass_applied", False):
            continue
        packet = by_source[str(row["source_sha256"])]
        _, si, pi = str(row["measurement_id"]).split(":")
        session = packet["sessions"][int(si)]
        point = session["normal_points"][int(pi)]
        if (
            session["station"]["code"].upper() != row["station_id"]
            or float(point["time_jd_utc"]) != float(row["time_jd_utc"])
            or str(session["target"]["ilrs_id"]) != str(row["target_metadata"]["ilrs_id"])
        ):
            raise ValueError("Reflector CRD observation identity mismatch.")
        wavelengths = {
            float(record["raw"].split()[2])
            for record in session["configuration_records"]
            if record["record_type"] == "C0" and record["raw"].split()[3] == point["system_configuration_id"]
        }
        if len(wavelengths) != 1:
            raise ValueError("Reflector correction requires one matching CRD C0 wavelength.")
        wave = wavelengths.pop()
        if not math.isfinite(wave) or wave <= 0.0:
            raise ValueError("Invalid reflector CRD wavelength.")
        if "slr_reflector_wavelength_nm" in row and float(row["slr_reflector_wavelength_nm"]) != wave:
            raise ValueError("Conflicting reflector wavelength.")
        row["slr_reflector_wavelength_nm"] = wave
    return result


_TABLE_CORRECTION = CenterOfMassTable.correction


def _plain_lookup_row(row):
    """A custom mapping or conversion can change the table during a lookup."""
    if type(row) is not dict:
        return False
    for key, value in row.items():
        if type(key) is not str:
            return False
        if key in {"target_metadata", "station_metadata", "correction_flags", "slr_media"}:
            if type(value) is not dict:
                return False
            for field, item in value.items():
                if type(field) is not str:
                    return False
                if field in {"ilrs_id", "cdp_pad_id", "center_of_mass_applied", "wavelength_nm"}:
                    if not _plain_scalar(item):
                        return False
        elif key in {"station_id", "time_jd_utc", "epoch_offset_s", "slr_reflector_wavelength_nm"}:
            if not _plain_scalar(value):
                return False
    return True


def _plain_scalar(value):
    kind = type(value)
    return kind is str or kind is int or kind is float or kind is bool or value is None


def _batch_correction(table):
    """Narrow candidates by pad only, keeping every row in table order."""
    if (
        type(table) is not CenterOfMassTable
        or type(table).correction is not _TABLE_CORRECTION
        or "correction" in vars(table)
    ):
        return None
    identity = vars(table).get("identity")
    if type(identity) is not dict or any(type(k) is not str or type(v) is not str for k, v in identity.items()):
        return None
    entries = vars(table).get("entries")
    if type(entries) is not list or not entries:
        return None
    by_pad = {}
    for entry in entries:
        if (
            type(entry) is not tuple or len(entry) != 6 or type(entry[0]) is not int
            or type(entry[1]) is not date or type(entry[2]) is not date
            or type(entry[3]) is not float or type(entry[4]) is not float or type(entry[5]) is not int
        ):
            return None
        by_pad.setdefault(entry[0], []).append(entry)
    return partial(table._correction, by_pad=by_pad)


def apply_center_of_mass(rows, *, table, unresolved_station_ids=()):
    """Copy rows and attach a physical prediction offset; leave observations raw.

    Missing coverage fails by default. An explicit development-only exception
    records an unresolved station; it confers no station calibration or freeze
    eligibility. A fitted residual bias is still a distinct estimated parameter.
    """
    allowed = set(map(str, unresolved_station_ids))
    result = deepcopy(list(rows))
    # Keep scalar dispatch for the whole batch if any lookup can invoke
    # user code. Validate only types here, leaving conversions in row order.
    build_index = len(result) > 1 and all(map(_plain_lookup_row, result))
    indexed = None
    for row in result:
        if "slr_center_of_mass" in row:
            raise ValueError("SLR center-of-mass model is already attached.")
        if str(row["target_metadata"]["ilrs_id"]) != table.identity["satellite_ilrs_id"]:
            raise ValueError("Center-of-mass table satellite mismatch.")
        if row["correction_flags"].get("center_of_mass_applied", False):
            row["slr_center_of_mass"] = dict(**table.identity, status="already_applied", prediction_offset_km=0.0)
            continue
        try:
            day = julian_date_to_datetime(slr_table_epoch_jd(row)).date()
            if build_index:
                indexed = _batch_correction(table)
                build_index = False
            value = (indexed or table.correction)(
                satellite_ilrs_id=row["target_metadata"]["ilrs_id"],
                pad_id=row["station_metadata"]["cdp_pad_id"],
                observation_date=day,
                wavelength_nm=row.get("slr_reflector_wavelength_nm", row.get("slr_media", {}).get("wavelength_nm")),
            )
        except MissingCenterOfMassError:
            if str(row["station_id"]) not in allowed:
                raise
            value = dict(**table.identity, status="unresolved_development_only", prediction_offset_km=0.0)
        row["slr_center_of_mass"] = value
    return result


def center_of_mass_prediction_offset(row):
    """Validate physical correction status before scalar or native prediction."""
    value = row.get("slr_center_of_mass")
    if value is None:
        return 0.0
    offset = float(value["prediction_offset_km"])
    status = value["status"]
    if (
        not math.isfinite(offset)
        or status not in {"modeled", "already_applied", "unresolved_development_only"}
        or (status == "modeled" and (offset >= 0.0 or row["correction_flags"].get("center_of_mass_applied", False)))
        or (status != "modeled" and offset != 0.0)
    ):
        raise ValueError("Invalid or double-applied center-of-mass prediction offset.")
    return offset
