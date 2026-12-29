"""Modern GP/OMM catalogs and representable TLEs, without Cartesian relabeling."""

from __future__ import annotations

import csv
import io
import math
from calendar import isleap
from dataclasses import dataclass

import numpy as np

from sim.dynamics.orbit.epoch import julian_date_to_datetime
from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_rust
from sim.dynamics.orbit.tle import (
    TLEElements,
    _ogp_ephemeris_error,
    ogp_mean_elements_from_mapping,
    parse_tle_lines,
    with_tle_checksum,
)
from sim.frame_time import epoch_julian_date

from .common import json_bytes, read_text, strict_json
from .contracts import MAX_OBJECTS, DataIOError, Trajectory
from .time import creation_time, parse_time

FIELDS = {
    "MEAN_MOTION": "mean_motion_rev_per_day",
    "ECCENTRICITY": "eccentricity",
    "INCLINATION": "inclination_deg",
    "RA_OF_ASC_NODE": "raan_deg",
    "ARG_OF_PERICENTER": "argp_deg",
    "MEAN_ANOMALY": "mean_anomaly_deg",
    "BSTAR": "bstar",
    "MEAN_MOTION_DOT": "mean_motion_derivative_rev_per_day2",
    "MEAN_MOTION_DDOT": "mean_motion_second_derivative_rev_per_day3",
    "ELEMENT_SET_NO": "element_number",
    "REV_AT_EPOCH": "revolution_number",
    "NORAD_CAT_ID": "norad_number",
    "CLASSIFICATION_TYPE": "classification",
    "EPHEMERIS_TYPE": "ephemeris_type",
}
REQUIRED = {
    "EPOCH",
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
}
_OPTIONAL_CSV_NUMERIC_FIELDS = {
    "BSTAR",
    "ELEMENT_SET_NO",
    "GM",
    "MEAN_MOTION_DDOT",
    "MEAN_MOTION_DOT",
    "NORAD_CAT_ID",
    "REV_AT_EPOCH",
}


@dataclass(frozen=True)
class CatalogRecord:
    elements: TLEElements
    fields: dict

    @property
    def object_id(self):
        return str(
            self.fields.get("NORAD_CAT_ID") or self.fields.get("OBJECT_ID") or self.fields.get("OBJECT_NAME") or ""
        )


def from_gp_fields(fields: dict, *, provider_profile="celestrak-gp") -> CatalogRecord:
    """Named provider profiles permit their documented constant-context omissions."""
    value = dict(fields)
    if any(isinstance(value.get(key), bool) for key in FIELDS):
        raise DataIOError("GP fields must not use booleans as numeric values.")
    missing = REQUIRED - value.keys()
    if missing:
        raise DataIOError(f"Missing GP fields: {sorted(missing)}.")
    defaults = {"CENTER_NAME": "EARTH", "REF_FRAME": "TEME", "TIME_SYSTEM": "UTC", "MEAN_ELEMENT_THEORY": "SGP4"}
    for key, expected in defaults.items():
        if key not in value:
            if provider_profile not in {"celestrak-gp", "spacetrack-gp"}:
                raise DataIOError(f"Missing OMM field {key}; provider defaults require an explicit profile.")
            value[key] = expected
        if str(value[key]).upper() != expected:
            raise DataIOError(f"OGP requires {key}={expected}.")
    if str(value.get("EPHEMERIS_TYPE", "0")) not in {"", "0"}:
        raise DataIOError(
            "Only ordinary SGP4/SDP4 GP ephemeris type 0 is supported; XP/other theories require their own owner."
        )
    if "GM" in value:
        gm = _gp_float(value["GM"], "GM")
        if gm != 398600.8:
            raise DataIOError(
                "OGP GP materialization requires its declared WGS-72 GM; another gravity convention is not silently substituted."
            )
    cat = str(value.get("NORAD_CAT_ID", ""))
    if cat and (not cat.isdigit() or not 1 <= int(cat) <= 999_999_999):
        raise DataIOError("NORAD_CAT_ID must be a positive integer of at most nine digits.")
    for key in ("ELEMENT_SET_NO", "REV_AT_EPOCH"):
        if key in value and not _gp_float(value[key], key).is_integer():
            raise DataIOError(f"{key} must be an integer.")
    epoch = parse_time(str(value["EPOCH"]), "UTC")
    mapping = {dest: value[key] for key, dest in FIELDS.items() if key in value}
    mapping.update(
        epoch_jd_utc=epoch_julian_date(epoch, "UTC"), international_designator=str(value.get("OBJECT_ID", ""))
    )
    for key in ("RA_OF_ASC_NODE", "ARG_OF_PERICENTER", "MEAN_ANOMALY"):
        angle = _gp_float(value[key], key)
        if not 0 <= angle < 360:
            raise DataIOError(f"{key} must be in [0,360).")
    if not any(value.get(key) for key in ("NORAD_CAT_ID", "OBJECT_ID", "OBJECT_NAME")):
        raise DataIOError("A catalog record requires an object identifier.")
    try:
        elements = ogp_mean_elements_from_mapping(mapping)
    except (ValueError, TypeError, OverflowError) as exc:
        raise DataIOError(f"Invalid GP mean elements: {exc}") from exc
    return CatalogRecord(elements, value)


def _gp_float(value, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DataIOError(f"{field} must be a finite number.") from exc
    if not math.isfinite(result):
        raise DataIOError(f"{field} must be a finite number.")
    return result


def from_elements(elements: TLEElements, *, object_name=None, object_id=None) -> CatalogRecord:
    epoch = julian_date_to_datetime(elements.epoch_jd_utc)
    if elements.line1 and elements.epoch_text:
        from sim.dynamics.orbit.epoch import datetime_to_julian_date
        from sim.dynamics.orbit.tle import tle_epoch_to_datetime

        # Preserve the native 864 us ticks unless the elements were re-epoched.
        encoded = tle_epoch_to_datetime(elements.epoch_text)
        if datetime_to_julian_date(encoded) == elements.epoch_jd_utc:
            epoch = encoded
    value = {key: getattr(elements, dest) for key, dest in FIELDS.items()}
    value.update(
        EPOCH=epoch.isoformat().replace("+00:00", "Z"),
        OBJECT_NAME=object_name or elements.norad_number or "OEL OBJECT",
        OBJECT_ID=object_id if object_id is not None else elements.international_designator,
    )
    return from_gp_fields(value)


def read_catalog(path, *, format: str, provider_profile="celestrak-gp") -> list[CatalogRecord]:
    return parse_catalog(read_text(path), format=format, provider_profile=provider_profile)


def parse_catalog(raw: str, *, format: str, provider_profile="celestrak-gp") -> list[CatalogRecord]:
    """Parse serialized catalog bytes without an intermediate filesystem artifact."""
    return _unique_catalog(decode_catalog_deliveries(raw, format=format, provider_profile=provider_profile))


def decode_catalog_deliveries(raw: str, *, format: str, provider_profile="celestrak-gp") -> list[CatalogRecord]:
    """Decode before reconciliation. Consumers needing a unique catalog must use parse_catalog."""
    if format == "gp-json":
        values = strict_json(raw)
        values = values if isinstance(values, list) else [values]
    elif format == "gp-csv":
        reader = csv.DictReader(io.StringIO(raw))
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise DataIOError("Catalog CSV requires unique column names.")
        values = []
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise DataIOError("Catalog CSV rows must match the header width.")
            # DictWriter leaves an empty cell when another record supplied an
            # optional numeric column that this record has no value for.
            values.append(
                {key: value for key, value in row.items() if value != "" or key not in _OPTIONAL_CSV_NUMERIC_FIELDS}
            )
    elif format in {"omm-kvn", "omm-xml"}:
        from .navigation import parse_navigation

        document = parse_navigation(raw, format=format)
        from sim.interchange.ccsds_odm import OmmMessage, _with_unit

        if not isinstance(document, OmmMessage):
            raise DataIOError("Expected an OMM.")
        values = [
            {
                **document.mean_elements,
                **document.tle_parameters,
                "OBJECT_ID": document.metadata.object_id,
                "OBJECT_NAME": document.metadata.object_name,
                "CENTER_NAME": document.metadata.center_name,
                "REF_FRAME": document.metadata.ref_frame,
                "TIME_SYSTEM": document.metadata.time_system,
                "MEAN_ELEMENT_THEORY": document.metadata.mean_element_theory,
                # GP rows have no separate units map. Keep each custom unit in
                # its KVN value so a later OMM export can recover the annotation.
                **{
                    key: _with_unit(value, document.units.get(key))
                    for key, value in document.user_defined.items()
                },
            }
        ]
        for field in ("creation_date", "originator", "message_id", "classification"):
            if (item := getattr(document.header, field)) is not None:
                values[0][field.upper()] = item
        if document.covariance is not None:
            from sim.interchange.ccsds_odm import _COVARIANCE_KEYS, _COVARIANCE_POSITIONS

            values[0].update(
                {key: document.covariance.matrix[i][j] for key, (i, j) in zip(_COVARIANCE_KEYS, _COVARIANCE_POSITIONS)}
            )
            if document.covariance.ref_frame:
                values[0]["COV_REF_FRAME"] = document.covariance.ref_frame
    elif format == "tle":
        lines = [line.rstrip() for line in raw.splitlines() if line.strip()]
        result = []
        index = 0
        while index < len(lines):
            name = None
            if not lines[index].startswith("1 "):
                name = lines[index].removeprefix("0 ")
                index += 1
            if index + 1 >= len(lines):
                raise DataIOError("Incomplete TLE pair.")
            try:
                elements = parse_tle_lines(lines[index], lines[index + 1], require_checksum=True)
            except ValueError as exc:
                raise DataIOError(str(exc)) from exc
            result.append(from_elements(elements, object_name=name))
            index += 2
        if not result or len(result) > MAX_OBJECTS:
            raise DataIOError("Empty or oversized TLE catalog.")
        return result
    else:
        raise DataIOError(f"Not a catalog format: {format}.")
    if (
        not isinstance(values, list)
        or not 1 <= len(values) <= MAX_OBJECTS
        or any(not isinstance(v, dict) for v in values)
    ):
        raise DataIOError("Expected a bounded catalog of mappings.")
    records = [from_gp_fields(value, provider_profile=provider_profile) for value in values]
    return records


def _unique_catalog(records: list[CatalogRecord]) -> list[CatalogRecord]:
    identities = set()
    norad_ids = set()
    for record in records:
        epoch = record.elements.epoch_jd_utc
        identity = (record.object_id, epoch)
        # Only an explicit catalog number has numeric identity. Preserve
        # source spelling and treat fallback object IDs and names as text.
        number = record.fields.get("NORAD_CAT_ID")
        norad = (int(number), epoch) if number else None
        if identity in identities or norad in norad_ids:
            raise DataIOError("Duplicate object/epoch catalog records.")
        identities.add(identity)
        if norad is not None:
            norad_ids.add(norad)
    return records


def _tle_minimum_exponent(value: float) -> str | None:
    # The standard formatter normalizes to five significant digits. Below
    # 0.10000e-9 this overflows the one-digit exponent, but a leading-zero
    # mantissa at exponent -9 can still encode multiples of 1e-14.
    if not 0 < abs(value) < 1e-10:
        return None
    if abs(value) < 1e-14:
        raise DataIOError("TLE compact field is below the smallest nonzero magnitude.")
    return f"{round(value * 1e14): 06d}-9"


def encode_tle(record: CatalogRecord) -> str:
    """Use the independent SGP4 package's standard formatter; never truncate IDs."""
    e = record.elements
    if error := _ogp_ephemeris_error(e):
        raise DataIOError(error)
    if not str(e.norad_number).isdigit() or not 1 <= int(e.norad_number) <= 99999:
        raise DataIOError("TLE requires a representable five-digit NORAD ID; export OMM/GP for larger IDs.")
    dt = julian_date_to_datetime(e.epoch_jd_utc)
    if not 1957 <= dt.year <= 2056:
        raise DataIOError("Epoch is outside the unambiguous TLE year window 1957..2056.")
    if not 0 <= e.element_number <= 9999 or not 0 <= e.revolution_number <= 99999:
        raise DataIOError("TLE element/revolution number cannot be represented.")
    try:
        from sgp4.api import WGS72, Satrec
        from sgp4.exporter import export_tle
    except ImportError as exc:
        raise DataIOError("TLE formatting requires the 'sgp4' IO dependency.") from exc
    # Reserve fixed-width fields on the formatting-only Satrec when its
    # normalized exponent would overflow. Restore them after width checks.
    ddot_field = _tle_minimum_exponent(e.mean_motion_second_derivative_rev_per_day3)
    bstar_field = _tle_minimum_exponent(e.bstar)
    sat = Satrec()
    # SGP4's init inputs use radians/minute and the TLE derivative conventions.
    sat.sgp4init(
        WGS72,
        "i",
        int(e.norad_number),
        e.epoch_jd_utc - 2433281.5,
        0.0 if bstar_field else e.bstar,
        e.mean_motion_derivative_rev_per_day2 * 2 * math.pi / 1440**2,
        0.0 if ddot_field else e.mean_motion_second_derivative_rev_per_day3 * 2 * math.pi / 1440**3,
        e.eccentricity,
        math.radians(e.argp_deg),
        math.radians(e.inclination_deg),
        math.radians(e.mean_anomaly_deg),
        e.mean_motion_rev_per_day * 2 * math.pi / 1440,
        math.radians(e.raan_deg),
    )
    sat.classification = e.classification or "U"
    designator = str(e.international_designator)
    if "-" in designator and len(designator.split("-")[0]) == 4:
        designator = designator[2:].replace("-", "")
    if len(designator) > 8 or not designator.isascii():
        raise DataIOError("International designator cannot be represented in a TLE.")
    sat.intldesg = designator
    sat.elnum, sat.revnum = e.element_number, e.revolution_number
    line1, line2 = export_tle(sat)
    # The formatter strips the first zero even if rounding carried the
    # magnitude to one. That can change the value without a width overflow.
    if line1[33:35] not in {" .", "-."}:
        raise DataIOError("MEAN_MOTION_DOT cannot be represented in the TLE field.")
    if len(line1) != 69 or len(line2) != 69:
        raise DataIOError("TLE field width overflow.")
    if ddot_field or bstar_field:
        line1 = with_tle_checksum(
            f"{line1[:44]}{ddot_field or line1[44:52]} {bstar_field or line1[53:61]}{line1[61:]}"
        )
    days_in_year = 366 if isleap(dt.year) else 365
    if line1[20:32] == f"{days_in_year + 1:03d}.00000000":
        next_year = dt.year + 1
        if next_year > 2056:
            raise DataIOError("Rounded epoch is outside the unambiguous TLE year window 1957..2056.")
        line1 = with_tle_checksum(f"{line1[:18]}{next_year % 100:02d}001.00000000{line1[32:]}")
    # Fixed-width rounding can carry a periodic angle up to a full turn.
    for start in (17, 34, 43):
        stop = start + 8
        if line2[start:stop] == "360.0000":
            line2 = line2[:start] + "  0.0000" + line2[stop:]
    line2 = with_tle_checksum(line2)
    parse_tle_lines(line1, line2, require_checksum=True)
    return f"{line1}\n{line2}\n"


def encode_catalog(records: list[CatalogRecord], *, format: str) -> bytes:
    if not records or len(records) > MAX_OBJECTS:
        raise DataIOError("A bounded nonempty catalog is required.")
    if format == "gp-json":
        return json_bytes([r.fields for r in records])
    if format == "gp-csv":
        keys = list(dict.fromkeys(k for r in records for k in r.fields))
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(r.fields for r in records)
        return stream.getvalue().encode()
    if format == "tle":
        if any(r.fields.get("CLASSIFICATION") for r in records):
            raise DataIOError("TLE cannot preserve a message classification banner; export OMM/GP instead.")
        if any(
            any(key.startswith(("CX_", "CY_", "CZ_")) or key == "COV_REF_FRAME" for key in r.fields) for r in records
        ):
            raise DataIOError("TLE cannot preserve supplied covariance; export OMM/GP instead.")
        return "".join(encode_tle(record) for record in records).encode()
    if format in {"omm-kvn", "omm-xml"}:
        if len(records) != 1:
            raise DataIOError("The bounded OMM profile writes one object per file; use GP JSON/CSV for catalogs.")
        r = records[0]
        values = {"CCSDS_OMM_VERS": "3.0", "CREATION_DATE": creation_time(), "ORIGINATOR": "OEL", **r.fields}
        # SGP4-family products use WGS-72. This bounded OMM owner requires GM;
        # preserve the source value or state the family constant explicitly.
        values.setdefault("GM", 398600.8)
        element_keys = list(FIELDS)
        element_keys.insert(element_keys.index("BSTAR"), "GM")
        keys = [
            "CCSDS_OMM_VERS",
            "CREATION_DATE",
            "ORIGINATOR",
            "CLASSIFICATION",
            "MESSAGE_ID",
            "OBJECT_NAME",
            "OBJECT_ID",
            "CENTER_NAME",
            "REF_FRAME",
            "TIME_SYSTEM",
            "MEAN_ELEMENT_THEORY",
            "EPOCH",
            *element_keys,
        ]
        from sim.interchange.ccsds_odm import _COVARIANCE_KEYS

        keys += ["COV_REF_FRAME", *_COVARIANCE_KEYS]
        supported = set(keys)
        extras = set(values) - supported
        if any(not key.startswith("USER_DEFINED_") for key in extras):
            raise DataIOError(f"OMM output would lose provider-specific fields: {sorted(extras)}.")
        kvn = "\n".join(f"{key} = {values[key]}" for key in [*keys, *sorted(extras)] if key in values) + "\n"
        from sim.interchange.ccsds_odm import parse_odm_kvn

        from .navigation import encode_navigation

        return encode_navigation(parse_odm_kvn(kvn), format=format)
    raise DataIOError(f"Unsupported catalog output: {format}.")


def propagate_catalog(record: CatalogRecord, *, start_epoch: str, duration_s: float, step_s: float) -> Trajectory:
    if not np.isfinite(duration_s) or duration_s <= 0 or not np.isfinite(step_s) or step_s <= 0:
        raise DataIOError("duration_s and step_s must be finite and positive.")
    intervals = duration_s / step_s
    if not np.isfinite(intervals) or intervals > 199_999:
        raise DataIOError("Requested OGP history exceeds the sample limit.")
    count = max(2, int(np.ceil(intervals)) + 1)
    epoch = parse_time(start_epoch)
    times = np.unique(np.minimum(np.arange(count) * step_s, duration_s))
    start_offset_min = (epoch_julian_date(epoch, "UTC") - record.elements.epoch_jd_utc) * 1440.0
    result = ogp_propagate_teme_batch_rust([record.elements], start_offset_min + times / 60.0)
    if not np.all(result.success):
        raise DataIOError(f"OGP propagation failed: {result.errors.tolist()}.")
    positions, velocities = result.position_teme_km[0], result.velocity_teme_km_s[0]
    return Trajectory(
        record.object_id,
        "EARTH",
        "TEME",
        epoch,
        times,
        np.hstack((positions, velocities)),
        str(record.fields.get("OBJECT_NAME", record.object_id)),
        metadata={"gp_input": record.fields, "propagation": "OEL OGP", "runtime_backend": result.backend},
    )
