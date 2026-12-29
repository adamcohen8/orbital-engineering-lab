"""Bounded CCSDS CDM 1.0 KVN interchange for public analysis workflows."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from sim.data_io.common import read_bytes as read_bounded_bytes
from sim.data_io.contracts import DataIOError
from sim.frame_time import FrameTimeError, TimeScale, parse_epoch

CCSDS_CDM_PROFILE = "oel.ccsds-cdm-kvn.v0.1"
MAX_CDM_BYTES = 8 * 1024 * 1024
MAX_CDM_LINES = 100_000
_UNIT_VALUE = re.compile(r"^(?P<value>.*?)\s*\[(?P<unit>[^\]]+)\]\s*$")
_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$")
_HEADER_KEYS = ("CCSDS_CDM_VERS", "CREATION_DATE", "ORIGINATOR", "MESSAGE_FOR", "MESSAGE_ID")
_POSITION_KEYS = ("RELATIVE_POSITION_R", "RELATIVE_POSITION_T", "RELATIVE_POSITION_N")
_VELOCITY_KEYS = ("RELATIVE_VELOCITY_R", "RELATIVE_VELOCITY_T", "RELATIVE_VELOCITY_N")
_SCREEN_KEYS = (
    "START_SCREEN_PERIOD",
    "STOP_SCREEN_PERIOD",
    "SCREEN_START",  # Legacy OEL spellings.
    "SCREEN_STOP",
    "SCREEN_VOLUME_FRAME",
    "SCREEN_VOLUME_SHAPE",
    "SCREEN_VOLUME_X",
    "SCREEN_VOLUME_Y",
    "SCREEN_VOLUME_Z",
    "SCREEN_ENTRY_TIME",
    "SCREEN_EXIT_TIME",
)
_RELATIVE_KEYS = (
    "TCA",
    "MISS_DISTANCE",
    "RELATIVE_SPEED",
    *_POSITION_KEYS,
    *_VELOCITY_KEYS,
    *_SCREEN_KEYS,
    "COLLISION_PROBABILITY",
    "COLLISION_PROBABILITY_METHOD",
)
_OBJECT_METADATA_KEYS = (
    "OBJECT",
    "OBJECT_DESIGNATOR",
    "CATALOG_NAME",
    "OBJECT_NAME",
    "INTERNATIONAL_DESIGNATOR",
    "OBJECT_TYPE",
    "OPERATOR_CONTACT_POSITION",
    "OPERATOR_ORGANIZATION",
    "OPERATOR_PHONE",
    "OPERATOR_EMAIL",
    "EPHEMERIS_NAME",
    "COVARIANCE_METHOD",
    "MANEUVERABLE",
    "ORBIT_CENTER",
    "REF_FRAME",
    "GRAVITY_MODEL",
    "ATMOSPHERIC_MODEL",
    "N_BODY_PERTURBATIONS",
    "SOLAR_RAD_PRESSURE",
    "EARTH_TIDES",
    "INTRACK_THRUST",
)
_OD_KEYS = (
    "TIME_LASTOB_START",
    "TIME_LASTOB_END",
    "RECOMMENDED_OD_SPAN",
    "ACTUAL_OD_SPAN",
    "OBS_AVAILABLE",
    "OBS_USED",
    "TRACKS_AVAILABLE",
    "TRACKS_USED",
    "RESIDUALS_ACCEPTED",
    "WEIGHTED_RMS",
)
_ADDITIONAL_KEYS = (
    "AREA_PC",
    "AREA_DRG",
    "AREA_SRP",
    "MASS",
    "CD_AREA_OVER_MASS",
    "CR_AREA_OVER_MASS",
    "THRUST_ACCELERATION",
    "SEDR",
)
# CCSDS 508.0-B-1 Tables 3-2 and 3-4. Keep values in the existing
# metadata maps unit-free and use the same unit table on input and output.
_OPTIONAL_UNITS = {
    "SCREEN_VOLUME_X": "m",
    "SCREEN_VOLUME_Y": "m",
    "SCREEN_VOLUME_Z": "m",
    "RECOMMENDED_OD_SPAN": "d",
    "ACTUAL_OD_SPAN": "d",
    "RESIDUALS_ACCEPTED": "%",
    "AREA_PC": "m**2",
    "AREA_DRG": "m**2",
    "AREA_SRP": "m**2",
    "MASS": "kg",
    "CD_AREA_OVER_MASS": "m**2/kg",
    "CR_AREA_OVER_MASS": "m**2/kg",
    "THRUST_ACCELERATION": "m/s**2",
    "SEDR": "W/kg",
}
_OPTIONAL_DATES = {
    "START_SCREEN_PERIOD",
    "STOP_SCREEN_PERIOD",
    "SCREEN_START",
    "SCREEN_STOP",
    "SCREEN_ENTRY_TIME",
    "SCREEN_EXIT_TIME",
    "TIME_LASTOB_START",
    "TIME_LASTOB_END",
}
_COUNTS = {"OBS_AVAILABLE", "OBS_USED", "TRACKS_AVAILABLE", "TRACKS_USED"}
_STATE_KEYS = ("X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT")
_COVARIANCE_KEYS = (
    "CR_R",
    "CT_R",
    "CT_T",
    "CN_R",
    "CN_T",
    "CN_N",
    "CRDOT_R",
    "CRDOT_T",
    "CRDOT_N",
    "CRDOT_RDOT",
    "CTDOT_R",
    "CTDOT_T",
    "CTDOT_N",
    "CTDOT_RDOT",
    "CTDOT_TDOT",
    "CNDOT_R",
    "CNDOT_T",
    "CNDOT_N",
    "CNDOT_RDOT",
    "CNDOT_TDOT",
    "CNDOT_NDOT",
)
_COVARIANCE_POSITIONS = (
    (0, 0),
    (1, 0),
    (1, 1),
    (2, 0),
    (2, 1),
    (2, 2),
    (3, 0),
    (3, 1),
    (3, 2),
    (3, 3),
    (4, 0),
    (4, 1),
    (4, 2),
    (4, 3),
    (4, 4),
    (5, 0),
    (5, 1),
    (5, 2),
    (5, 3),
    (5, 4),
    (5, 5),
)
_UNSUPPORTED_EXTENDED_COVARIANCE_PREFIXES = ("CDRG_", "CSRP_", "CTHR_")


class CcsdsCdmError(ValueError):
    """Raised when a CDM is invalid or outside OEL's bounded public profile."""


@dataclass(frozen=True)
class CdmHeader:
    version: str
    creation_date: str
    originator: str
    message_for: str | None = None
    message_id: str | None = None


@dataclass(frozen=True)
class CdmRelativeMetadata:
    tca: str
    miss_distance_m: float
    relative_speed_m_s: float | None = None
    relative_position_rtn_m: tuple[float, float, float] | None = None
    relative_velocity_rtn_m_s: tuple[float, float, float] | None = None
    collision_probability: float | None = None
    collision_probability_method: str | None = None
    optional: Mapping[str, str] | None = None


@dataclass(frozen=True)
class CdmObject:
    object: str
    metadata: Mapping[str, str]
    state_eci_km_km_s: tuple[float, float, float, float, float, float]
    covariance_rtn_si: tuple[tuple[float, ...], ...]
    od_parameters: Mapping[str, str]
    additional_parameters: Mapping[str, str]
    user_defined: Mapping[str, str]


@dataclass(frozen=True)
class CdmMessage:
    header: CdmHeader
    relative: CdmRelativeMetadata
    objects: tuple[CdmObject, CdmObject]
    user_defined: Mapping[str, str] | None = None
    comments: tuple[str, ...] = ()
    source_sha256: str | None = None


def _assignment(line: str, line_number: int) -> tuple[str, str, str | None]:
    if "=" not in line:
        raise CcsdsCdmError(f"line {line_number}: expected KEY = VALUE assignment.")
    key, raw_value = (part.strip() for part in line.split("=", 1))
    if not key or not raw_value or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
        raise CcsdsCdmError(f"line {line_number}: malformed CDM assignment.")
    match = _UNIT_VALUE.match(raw_value)
    value = match.group("value").strip() if match else raw_value
    unit = match.group("unit").strip() if match else None
    if not value:
        raise CcsdsCdmError(f"line {line_number}: {key} requires a value.")
    # User-defined fields are stored and serialized as opaque strings.
    # Keep any bracketed unit with the value for semantic comparison.
    if key.startswith("USER_DEFINED_"):
        return key, raw_value, None
    return key, value, unit


def _normalized_unit(unit: str) -> str:
    return unit.replace(" ", "").replace("^", "**")


def _validate_unit(key: str, unit: str | None, line_number: int) -> None:
    if unit is None:
        return
    expected: set[str] | None = None
    if key in _OPTIONAL_UNITS:
        expected = {_OPTIONAL_UNITS[key]}
    elif key == "MISS_DISTANCE" or key in _POSITION_KEYS:
        expected = {"m"}
    elif key == "RELATIVE_SPEED" or key in _VELOCITY_KEYS:
        expected = {"m/s", "m*s**-1"}
    elif key in _RELATIVE_KEYS or key in _OD_KEYS:
        raise CcsdsCdmError(f"line {line_number}: {key} does not accept a unit.")
    elif key in _STATE_KEYS[:3]:
        expected = {"km"}
    elif key in _STATE_KEYS[3:]:
        expected = {"km/s", "km*s**-1"}
    elif key in _COVARIANCE_KEYS:
        row, column = _COVARIANCE_POSITIONS[_COVARIANCE_KEYS.index(key)]
        expected = (
            {"m**2"}
            if row < 3 and column < 3
            else {"m**2/s**2", "m**2*s**-2"}
            if row >= 3 and column >= 3
            else {"m**2/s", "m**2*s**-1"}
        )
    if expected is not None and _normalized_unit(unit) not in expected:
        raise CcsdsCdmError(f"line {line_number}: {key} unit [{unit}] is invalid; expected one of {sorted(expected)}.")


def _finite(values: Mapping[str, str], key: str) -> float:
    value = values.get(key)
    if value is None:
        raise CcsdsCdmError(f"CDM is missing required keyword {key}.")
    if not _NUMBER.fullmatch(value):
        raise CcsdsCdmError(f"CDM keyword {key} must be numeric.")
    result = float(value)
    if not math.isfinite(result):
        raise CcsdsCdmError(f"CDM keyword {key} must be finite.")
    # Binary rounding can turn a nonzero variance into zero or an invalid
    # probability into exactly one. Check the source digits at those boundaries.
    if result == 0.0 or (key == "COLLISION_PROBABILITY" and result == 1.0):
        try:
            exact = Decimal(value)
        except InvalidOperation as exc:
            raise CcsdsCdmError(f"CDM keyword {key} is outside the supported numeric range.") from exc
        if result == 0.0 and not exact.is_zero():
            raise CcsdsCdmError(f"CDM keyword {key} underflows to zero.")
        if key == "COLLISION_PROBABILITY" and exact > 1:
            raise CcsdsCdmError("COLLISION_PROBABILITY must be finite and lie in [0, 1].")
    return result


def _date(value: str, key: str) -> None:
    try:
        parse_epoch(value, TimeScale.UTC)
    except (FrameTimeError, ValueError) as exc:
        raise CcsdsCdmError(f"{key} must be a valid UTC CCSDS epoch: {exc}") from exc


def _validate_optional(values: Mapping[str, str]) -> None:
    for key, value in values.items():
        if not isinstance(value, str):
            raise CcsdsCdmError(f"CDM keyword {key} must contain text.")
        if key in _OPTIONAL_DATES:
            _date(value, key)
        elif key in _COUNTS:
            if not re.fullmatch(r"[+]?[0-9]+", value) or _finite(values, key) > 2147483647:
                raise CcsdsCdmError(f"{key} must be a nonnegative 32-bit integer.")
        elif key in _OPTIONAL_UNITS or key == "WEIGHTED_RMS":
            number = _finite(values, key)
            if key == "RESIDUALS_ACCEPTED" and not 0.0 <= number <= 100.0:
                raise CcsdsCdmError("RESIDUALS_ACCEPTED must be a percentage in [0, 100].")


def _optional_vector(values: Mapping[str, str], keys: tuple[str, str, str]) -> tuple[float, float, float] | None:
    # Each reported vector is optional. Never fill a partial vector with zero.
    if not any(key in values for key in keys):
        return None
    return tuple(_finite(values, key) for key in keys)


def _covariance(values: Mapping[str, str]) -> tuple[tuple[float, ...], ...]:
    missing = [key for key in _COVARIANCE_KEYS if key not in values]
    if missing:
        raise CcsdsCdmError(f"CDM object covariance is missing: {missing}.")
    matrix = np.zeros((6, 6), dtype=float)
    for key, (row, column) in zip(_COVARIANCE_KEYS, _COVARIANCE_POSITIONS, strict=True):
        matrix[row, column] = matrix[column, row] = _finite(values, key)
    return tuple(tuple(float(value) for value in row) for row in matrix)


def _object(values: Mapping[str, str], expected: str) -> CdmObject:
    required_metadata = (
        "OBJECT",
        "OBJECT_DESIGNATOR",
        "CATALOG_NAME",
        "OBJECT_NAME",
        "INTERNATIONAL_DESIGNATOR",
        "EPHEMERIS_NAME",
        "COVARIANCE_METHOD",
        "MANEUVERABLE",
        "REF_FRAME",
    )
    missing = [key for key in required_metadata if not values.get(key, "").strip()]
    if missing:
        raise CcsdsCdmError(f"{expected} metadata is missing: {missing}.")
    if values["OBJECT"].upper() != expected:
        raise CcsdsCdmError(f"CDM object segments must be ordered OBJECT1 then OBJECT2; found {values['OBJECT']!r}.")
    state = tuple(_finite(values, key) for key in _STATE_KEYS)
    return CdmObject(
        object=expected,
        metadata={key: values[key] for key in _OBJECT_METADATA_KEYS if key in values and key != "OBJECT"},
        state_eci_km_km_s=state,
        covariance_rtn_si=_covariance(values),
        od_parameters={key: values[key] for key in _OD_KEYS if key in values},
        additional_parameters={key: values[key] for key in _ADDITIONAL_KEYS if key in values},
        user_defined={key: value for key, value in values.items() if key.startswith("USER_DEFINED_")},
    )


def parse_cdm_kvn(text: str, *, source_sha256: str | None = None) -> CdmMessage:
    if not isinstance(text, str) or "\x00" in text:
        raise CcsdsCdmError("CDM input must be NUL-free Unicode text.")
    if len(text.encode("utf-8")) > MAX_CDM_BYTES:
        raise CcsdsCdmError(f"CDM input exceeds the {MAX_CDM_BYTES}-byte limit.")
    # Other splitlines() separators could promote comment text to a report.
    if re.search(r"[\v\f\x1c-\x1e\x85\u2028\u2029]", text):
        raise CcsdsCdmError("CDM records require CR or LF line breaks.")
    lines = text.splitlines()
    if len(lines) > MAX_CDM_LINES:
        raise CcsdsCdmError(f"CDM input exceeds the {MAX_CDM_LINES} line limit.")
    preamble: dict[str, str] = {}
    object_values: list[dict[str, str]] = []
    active = preamble
    comments: list[str] = []
    first_key: str | None = None
    for line_number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("COMMENT"):
            comment = line[len("COMMENT") :].strip()
            if not comment:
                raise CcsdsCdmError(f"line {line_number}: COMMENT requires text.")
            comments.append(comment)
            continue
        key, value, unit = _assignment(line, line_number)
        _validate_unit(key, unit, line_number)
        if first_key is None:
            first_key = key
            if key != "CCSDS_CDM_VERS":
                raise CcsdsCdmError("The first non-comment CDM keyword must be CCSDS_CDM_VERS.")
        if any(key.startswith(prefix) for prefix in _UNSUPPORTED_EXTENDED_COVARIANCE_PREFIXES):
            raise CcsdsCdmError(f"line {line_number}: {key} is outside the public 6x6 RTN covariance profile.")
        if key == "OBJECT":
            active = {}
            object_values.append(active)
        if key in active:
            raise CcsdsCdmError(f"line {line_number}: duplicate keyword {key} in one CDM segment.")
        active[key] = value
    if first_key != "CCSDS_CDM_VERS":
        raise CcsdsCdmError("The first non-comment CDM keyword must be CCSDS_CDM_VERS.")
    if len(object_values) != 2:
        raise CcsdsCdmError("The bounded CDM profile requires exactly OBJECT1 and OBJECT2 segments.")
    allowed_preamble = set(_HEADER_KEYS) | set(_RELATIVE_KEYS)
    unknown_preamble = sorted(
        key for key in preamble if key not in allowed_preamble and not key.startswith("USER_DEFINED_")
    )
    allowed_object = (
        set(_OBJECT_METADATA_KEYS) | set(_OD_KEYS) | set(_ADDITIONAL_KEYS) | set(_STATE_KEYS) | set(_COVARIANCE_KEYS)
    )
    unknown_objects = sorted(
        {
            key
            for values in object_values
            for key in values
            if key not in allowed_object and not key.startswith("USER_DEFINED_")
        }
    )
    if unknown_preamble or unknown_objects:
        raise CcsdsCdmError(f"Unsupported CDM keywords: {unknown_preamble + unknown_objects}.")
    for key in ("CCSDS_CDM_VERS", "CREATION_DATE", "ORIGINATOR"):
        if not preamble.get(key, "").strip():
            raise CcsdsCdmError(f"CDM is missing required header keyword {key}.")
    required_relative = ("TCA", "MISS_DISTANCE")
    missing_relative = [key for key in required_relative if not preamble.get(key, "").strip()]
    if missing_relative:
        raise CcsdsCdmError(f"CDM relative metadata is missing: {missing_relative}.")
    message = CdmMessage(
        header=CdmHeader(
            version=preamble["CCSDS_CDM_VERS"],
            creation_date=preamble["CREATION_DATE"],
            originator=preamble["ORIGINATOR"],
            message_for=preamble.get("MESSAGE_FOR"),
            message_id=preamble.get("MESSAGE_ID"),
        ),
        relative=CdmRelativeMetadata(
            tca=preamble["TCA"],
            miss_distance_m=_finite(preamble, "MISS_DISTANCE"),
            relative_speed_m_s=_finite(preamble, "RELATIVE_SPEED") if "RELATIVE_SPEED" in preamble else None,
            relative_position_rtn_m=_optional_vector(preamble, _POSITION_KEYS),
            relative_velocity_rtn_m_s=_optional_vector(preamble, _VELOCITY_KEYS),
            collision_probability=_finite(preamble, "COLLISION_PROBABILITY")
            if "COLLISION_PROBABILITY" in preamble
            else None,
            collision_probability_method=preamble.get("COLLISION_PROBABILITY_METHOD"),
            optional={key: preamble[key] for key in _SCREEN_KEYS if key in preamble},
        ),
        objects=(_object(object_values[0], "OBJECT1"), _object(object_values[1], "OBJECT2")),
        user_defined={key: value for key, value in preamble.items() if key.startswith("USER_DEFINED_")},
        comments=tuple(comments),
        source_sha256=source_sha256,
    )
    validate_cdm(message)
    return message


def read_cdm_kvn(path: str | Path, *, max_bytes: int = MAX_CDM_BYTES) -> CdmMessage:
    source = Path(path).expanduser().resolve()
    limit = int(max_bytes)
    try:
        raw = read_bounded_bytes(source, limit=limit)
    except DataIOError as exc:
        raise CcsdsCdmError(f"CDM input exceeds the {limit} byte limit.") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CcsdsCdmError("CDM KVN must be valid UTF-8.") from exc
    return parse_cdm_kvn(text, source_sha256=hashlib.sha256(raw).hexdigest())


def _validate_text_fields(*values: str | None) -> None:
    for value in values:
        if value is not None and (
            not isinstance(value, str) or re.search(r"[\x00\r\n\v\f\x1c-\x1e\x85\u2028\u2029]", value)
        ):
            raise CcsdsCdmError("CDM fields and comments must be single-line, NUL-free text.")


def _validate_user_defined(fields: Mapping[str, str]) -> None:
    # These keys are written verbatim. They must never become standard fields.
    for key, value in fields.items():
        if not isinstance(key, str) or not re.fullmatch(r"USER_DEFINED_[A-Z0-9_]*", key):
            raise CcsdsCdmError("CDM user fields require a USER_DEFINED_ keyword.")
        _validate_text_fields(value)


def validate_cdm(message: CdmMessage) -> None:
    from sim.analysis.conjunction_probability import ConjunctionProbabilityError, validate_covariance

    if message.header.version != "1.0":
        raise CcsdsCdmError(f"{CCSDS_CDM_PROFILE} supports CCSDS CDM version 1.0 only.")
    if len(message.objects) != 2 or tuple(item.object.upper() for item in message.objects) != ("OBJECT1", "OBJECT2"):
        raise CcsdsCdmError("The bounded CDM profile requires exactly OBJECT1 then OBJECT2.")
    _validate_text_fields(
        message.header.creation_date,
        message.header.originator,
        message.header.message_for,
        message.header.message_id,
        message.relative.tca,
        message.relative.collision_probability_method,
        *(message.relative.optional or {}).values(),
        *message.comments,
    )
    _validate_user_defined(message.user_defined or {})
    _date(message.header.creation_date, "CREATION_DATE")
    _date(message.relative.tca, "TCA")
    _validate_optional(message.relative.optional or {})
    scalar_values = [("MISS_DISTANCE", message.relative.miss_distance_m)]
    if message.relative.relative_speed_m_s is not None:
        scalar_values.append(("RELATIVE_SPEED", message.relative.relative_speed_m_s))
    if message.relative.collision_probability is not None:
        scalar_values.append(("COLLISION_PROBABILITY", message.relative.collision_probability))
    for label, value in scalar_values:
        # Assessment subtracts computed values directly from the supplied scalars.
        if isinstance(value, bool) or not isinstance(value, Real):
            raise CcsdsCdmError(f"{label} must be finite numeric data.")
        try:
            finite_value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CcsdsCdmError(f"{label} must be finite numeric data.") from exc
        if not math.isfinite(finite_value):
            raise CcsdsCdmError(f"{label} must be finite numeric data.")
        if label == "COLLISION_PROBABILITY":
            if not 0.0 <= value <= 1.0:
                raise CcsdsCdmError("COLLISION_PROBABILITY must be finite and lie in [0, 1].")
        elif finite_value < 0.0:
            raise CcsdsCdmError("MISS_DISTANCE and RELATIVE_SPEED must be nonnegative.")
    for vector in (message.relative.relative_position_rtn_m, message.relative.relative_velocity_rtn_m_s):
        if vector is None:
            continue
        try:
            components = np.asarray(vector, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CcsdsCdmError("CDM relative position and velocity must contain finite length-3 vectors.") from exc
        if components.shape != (3,) or not np.all(np.isfinite(components)):
            raise CcsdsCdmError("CDM relative position and velocity must contain finite length-3 vectors.")
    for item in message.objects:
        _validate_text_fields(*item.metadata.values(), *item.od_parameters.values(), *item.additional_parameters.values())
        _validate_user_defined(item.user_defined)
        _validate_optional(item.od_parameters)
        _validate_optional(item.additional_parameters)
        try:
            state = np.asarray(item.state_eci_km_km_s, dtype=float)
            covariance = np.asarray(item.covariance_rtn_si, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CcsdsCdmError(f"{item.object} state and covariance must be numeric arrays.") from exc
        if state.shape != (6,) or not np.all(np.isfinite(state)):
            raise CcsdsCdmError(f"{item.object} state must contain six finite values.")
        if covariance.shape != (6, 6) or not np.all(np.isfinite(covariance)):
            raise CcsdsCdmError(f"{item.object} covariance must be a finite 6x6 matrix.")
        scale = max(1.0, float(np.max(np.abs(covariance))))
        if float(np.max(np.abs(covariance - covariance.T))) > 1.0e-12 * scale:
            raise CcsdsCdmError(f"{item.object} covariance must be symmetric.")
        # Use the same mixed-unit checks as Pc. Large position variances
        # must not hide impossible velocity correlations or negative variances.
        try:
            validate_covariance(covariance, dimension=6)
        except ConjunctionProbabilityError as exc:
            raise CcsdsCdmError(f"{item.object} covariance is not positive semidefinite: {exc}") from exc


def _format_number(value: float) -> str:
    return format(float(value), ".17g")


def _optional_assignment(key: str, value: str) -> str:
    unit = _OPTIONAL_UNITS.get(key)
    return f"{key} = {value} [{unit}]" if unit else f"{key} = {value}"


def serialize_cdm_kvn(message: CdmMessage) -> str:
    validate_cdm(message)
    lines = [
        f"CCSDS_CDM_VERS = {message.header.version}",
        f"CREATION_DATE = {message.header.creation_date}",
        f"ORIGINATOR = {message.header.originator}",
    ]
    lines.extend(f"COMMENT {comment}" for comment in message.comments)
    for key, value in (("MESSAGE_FOR", message.header.message_for), ("MESSAGE_ID", message.header.message_id)):
        if value is not None:
            lines.append(f"{key} = {value}")
    for key in sorted(message.user_defined or {}):
        lines.append(f"{key} = {(message.user_defined or {})[key]}")
    relative = message.relative
    lines.extend(
        (
            f"TCA = {relative.tca}",
            f"MISS_DISTANCE = {_format_number(relative.miss_distance_m)} [m]",
        )
    )
    if relative.relative_speed_m_s is not None:
        lines.append(f"RELATIVE_SPEED = {_format_number(relative.relative_speed_m_s)} [m/s]")
    if relative.relative_position_rtn_m is not None:
        for key, value in zip(_POSITION_KEYS, relative.relative_position_rtn_m, strict=True):
            lines.append(f"{key} = {_format_number(value)} [m]")
    if relative.relative_velocity_rtn_m_s is not None:
        for key, value in zip(_VELOCITY_KEYS, relative.relative_velocity_rtn_m_s, strict=True):
            lines.append(f"{key} = {_format_number(value)} [m/s]")
    for key in _SCREEN_KEYS:
        if relative.optional and key in relative.optional:
            lines.append(_optional_assignment(key, relative.optional[key]))
    if relative.collision_probability is not None:
        lines.append(f"COLLISION_PROBABILITY = {_format_number(relative.collision_probability)}")
    if relative.collision_probability_method is not None:
        lines.append(f"COLLISION_PROBABILITY_METHOD = {relative.collision_probability_method}")
    for item in message.objects:
        lines.append("")
        lines.append(f"OBJECT = {item.object}")
        for key in _OBJECT_METADATA_KEYS[1:]:
            if key in item.metadata:
                lines.append(f"{key} = {item.metadata[key]}")
        for collection, keys in ((item.od_parameters, _OD_KEYS), (item.additional_parameters, _ADDITIONAL_KEYS)):
            for key in keys:
                if key in collection:
                    lines.append(_optional_assignment(key, collection[key]))
        for key, value, unit in zip(
            _STATE_KEYS, item.state_eci_km_km_s, ("km", "km", "km", "km/s", "km/s", "km/s"), strict=True
        ):
            lines.append(f"{key} = {_format_number(value)} [{unit}]")
        covariance = np.asarray(item.covariance_rtn_si, dtype=float)
        for key, (row, column) in zip(_COVARIANCE_KEYS, _COVARIANCE_POSITIONS, strict=True):
            unit = "m**2" if row < 3 and column < 3 else "m**2/s**2" if row >= 3 and column >= 3 else "m**2/s"
            lines.append(f"{key} = {_format_number(covariance[row, column])} [{unit}]")
        for key in sorted(item.user_defined):
            lines.append(f"{key} = {item.user_defined[key]}")
    return "\n".join(lines) + "\n"


def write_cdm_kvn(message: CdmMessage, path: str | Path) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(serialize_cdm_kvn(message), encoding="utf-8")
    return target


def inspect_cdm(message_or_path: CdmMessage | str | Path) -> dict[str, Any]:
    if isinstance(message_or_path, CdmMessage):
        message = message_or_path
        validate_cdm(message)
    else:
        message = read_cdm_kvn(message_or_path)
    reported_position = message.relative.relative_position_rtn_m
    reported_position_norm = None if reported_position is None else float(np.linalg.norm(reported_position))
    ready_issues: list[str] = []
    for item in message.objects:
        if item.metadata.get("REF_FRAME", "").upper() not in {"EME2000", "GCRF"}:
            ready_issues.append(f"{item.object} REF_FRAME is not EME2000 or GCRF.")
    # The assessment subtracts the two Cartesian states directly. Matching
    # axes do not establish a common origin. An omitted center defaults to Earth.
    centers = {item.metadata.get("ORBIT_CENTER", "EARTH").upper() for item in message.objects}
    if len(centers) != 1:
        ready_issues.append("OBJECT1 and OBJECT2 ORBIT_CENTER values differ; a common origin is required.")
    frames = {item.metadata.get("REF_FRAME", "").upper() for item in message.objects}
    if len(frames) != 1:
        ready_issues.append("OBJECT1 and OBJECT2 REF_FRAME values differ; explicit frame conversion is required.")
    return {
        "profile": CCSDS_CDM_PROFILE,
        "valid": True,
        "analysis_ready": not ready_issues,
        "analysis_ready_issues": ready_issues,
        "version": message.header.version,
        "tca": message.relative.tca,
        "objects": [
            {
                "object": item.object,
                "object_name": item.metadata.get("OBJECT_NAME"),
                "object_designator": item.metadata.get("OBJECT_DESIGNATOR"),
                "ref_frame": item.metadata.get("REF_FRAME"),
            }
            for item in message.objects
        ],
        "reported": {
            "miss_distance_m": message.relative.miss_distance_m,
            "relative_speed_m_s": message.relative.relative_speed_m_s,
            "collision_probability": message.relative.collision_probability,
        },
        "semantic_checks": {
            "relative_position_norm_m": reported_position_norm,
            "miss_distance_minus_position_norm_m": None
            if reported_position_norm is None
            else message.relative.miss_distance_m - reported_position_norm,
        },
        "source_sha256": message.source_sha256,
        "limitations": [
            "The public profile accepts one KVN message with exactly two objects and 6x6 RTN covariances.",
            "XML, NDM containers, extended drag/SRP/thrust covariance terms, and operational disposition are not supported.",
            "Inspection validates structure and semantics; it does not endorse the source or reported probability.",
        ],
    }


def compare_cdm(left: CdmMessage | str | Path, right: CdmMessage | str | Path) -> dict[str, Any]:
    left_message = read_cdm_kvn(left) if not isinstance(left, CdmMessage) else left
    right_message = read_cdm_kvn(right) if not isinstance(right, CdmMessage) else right
    left_text = serialize_cdm_kvn(left_message)
    right_text = serialize_cdm_kvn(right_message)
    return {
        "equivalent": left_text == right_text,
        "left_canonical_sha256": hashlib.sha256(left_text.encode("utf-8")).hexdigest(),
        "right_canonical_sha256": hashlib.sha256(right_text.encode("utf-8")).hexdigest(),
    }


__all__ = [
    "CCSDS_CDM_PROFILE",
    "CcsdsCdmError",
    "CdmHeader",
    "CdmMessage",
    "CdmObject",
    "CdmRelativeMetadata",
    "compare_cdm",
    "inspect_cdm",
    "parse_cdm_kvn",
    "read_cdm_kvn",
    "serialize_cdm_kvn",
    "validate_cdm",
    "write_cdm_kvn",
]
