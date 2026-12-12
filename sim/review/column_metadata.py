"""Shared review-column metadata semantics.

The review writer and the legacy sidecar reader must agree on the physical
unit implied by a column name.  Keeping this resolver in the review package
prevents a reader repair from drifting away from the writer's current
metadata contract.
"""

from __future__ import annotations

from typing import Any

_UNIT_SUFFIXES = (
    ("_km3_s2", "km^3/s^2"),
    ("_m3_s2", "m^3/s^2"),
    ("_j_m2", "J/m^2"),
    ("_kg_m3", "kg/m^3"),
    ("_kg_m2", "kg/m^2"),
    ("_w_m2", "W/m^2"),
    ("_m2", "m^2"),
    ("_km_s2", "km/s^2"),
    ("_m_s2", "m/s^2"),
    ("_deg_s", "deg/s"),
    ("_kg_s", "kg/s"),
    ("_km_s", "km/s"),
    ("_m_s", "m/s"),
    ("_rad_s", "rad/s"),
    ("_n_m", "N m"),
    ("_db_hz", "dB-Hz"),
    ("_dbw", "dBW"),
    ("_dbi", "dBi"),
    ("_db", "dB"),
    ("_arcsec", "arcsec"),
    ("_bits", "bit"),
    ("_days", "day"),
    ("_jd_utc", "JD UTC"),
    ("_min", "min"),
    ("_bytes", "byte"),
    ("_percent", "%"),
    ("_fraction", "1"),
    ("_wh", "Wh"),
    ("_hz", "Hz"),
    ("_pa", "Pa"),
    ("_deg", "deg"),
    ("_rad", "rad"),
    ("_km", "km"),
    ("_m", "m"),
    ("_kg", "kg"),
    ("_k", "K"),
    ("_w", "W"),
    ("_j", "J"),
    ("_ns", "ns"),
    ("_n", "N"),
    ("_s", "s"),
)
_BOOLEAN_COLUMNS = frozenset({
    "available", "access", "line_of_sight", "start_censored", "end_censored",
    "enabled", "burn_active", "burn_applied", "burn_requested", "saturated",
    "deadline_missed", "fuel_depleted", "actuator_limited", "alignment_ok",
    "tle_age_warning", "polar_motion_applied", "nutation_corrections_applied",
    "within_atmosphere_domain", "recovery_available", "slot_recovery_found",
    "feasible", "verified", "within_tolerances", "lambert_short_way", "passed",
    "satisfied", "calibrated", "mathematically_valid", "truth_assisted",
    "equatorial_conditioned", "circular_conditioned", "propagate_to_initial_epoch",
})
_COUNT_COLUMNS = frozenset({"samples", "sample_index", "interval_index"})
_DIMENSIONLESS_COLUMNS = frozenset({
    "battery_soc", "ecc", "quat_w", "quat_x", "quat_y", "quat_z",
    "actual_quat_w", "actual_quat_x", "actual_quat_y", "actual_quat_z",
    "desired_quat_w", "desired_quat_x", "desired_quat_y", "desired_quat_z",
})
_EXACT_UNITS = {
    "applied_torque_norm_nm": "N m",
    "requested_torque_norm_nm": "N m",
    "max_tle_age_days_warning": "day",
}

# Exact defaults emitted before review schema 0.15.  A recognized old
# sidecar is repaired only when its stored value still matches this old
# producer default. A caller-supplied value such as ``"furlong"`` therefore
# remains visible as a metadata conflict.
_LEGACY_UNIT_SUFFIXES = (
    ("_n_m", "N m"),
    ("_kg_s", "kg/s"),
    ("_km_s", "km/s"),
    ("_rad_s", "rad/s"),
    ("_db_hz", "dB-Hz"),
    ("_dbw", "dBW"),
    ("_dbi", "dBi"),
    ("_deg", "deg"),
    ("_rad", "rad"),
    ("_km", "km"),
    ("_wh", "Wh"),
    ("_hz", "Hz"),
    ("_bytes", "byte"),
    ("_ns", "ns"),
    ("_n", "N"),
    ("_s", "s"),
    ("_fraction", "1"),
)
_LEGACY_BOOLEAN_COLUMNS = frozenset({
    "available", "access", "line_of_sight", "start_censored", "end_censored",
})


def review_column_metadata(column_name: str) -> dict[str, Any]:
    """Return the current OEL metadata contract for one SQLite column."""

    name = str(column_name)
    if name in _DIMENSIONLESS_COLUMNS:
        unit = "1"
    elif name in _EXACT_UNITS:
        unit = _EXACT_UNITS[name]
    else:
        for suffix, candidate in _UNIT_SUFFIXES:
            if name.endswith(suffix):
                unit = candidate
                break
        else:
            unit = None
    if name.endswith("_count") or name in _COUNT_COLUMNS:
        unit = "count"
    if name in _BOOLEAN_COLUMNS:
        unit = "boolean"
    return {
        "unit": unit,
        "description": name.replace("_", " ").strip().capitalize() + ".",
    }


def legacy_review_column_metadata(column_name: str) -> dict[str, Any]:
    """Return the exact pre-0.15 OEL producer default for one column."""

    name = str(column_name)
    for suffix, candidate in _LEGACY_UNIT_SUFFIXES:
        if name.endswith(suffix):
            unit = candidate
            break
    else:
        unit = None
    if name.endswith("_count") or name in _COUNT_COLUMNS:
        unit = "count"
    if name in _LEGACY_BOOLEAN_COLUMNS:
        unit = "boolean"
    return {
        "unit": unit,
        "description": name.replace("_", " ").strip().capitalize() + ".",
    }


__all__ = ["legacy_review_column_metadata", "review_column_metadata"]
