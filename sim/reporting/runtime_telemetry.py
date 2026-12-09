"""Typed review evidence for runtime-specific sampled telemetry.

The simulation already carries these histories through the single-run payload.
This module keeps their review projection separate from the general database
writer while preserving missing samples as SQL NULL values.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterator
from typing import Any

import numpy as np

from sim.config import iter_object_sections

ROCKET_METRIC_UNITS = {
    "stage_index": "count",
    "q_dyn_pa": "Pa",
    "mach": "1",
    "throttle_cmd": "1",
    "altitude_km": "km",
    "speed_km_s": "km/s",
    "vertical_speed_km_s": "km/s",
    "horizontal_speed_km_s": "km/s",
    "flight_path_angle_deg": "deg",
    "apoapsis_alt_km": "km",
    "periapsis_alt_km": "km",
    "eccentricity": "1",
    "alpha_deg": "deg",
    "beta_deg": "deg",
    "tvc_gimbal_deg": "deg",
    "aero_force_n": "N",
    "aero_moment_nm": "N m",
    "thrust_to_weight": "1",
    "propellant_remaining_kg": "kg",
    "propellant_remaining_fraction": "1",
    "guidance_phase_code": "code",
}
REENTRY_METRIC_UNITS = {
    "active": "boolean",
    "altitude_km": "km",
    "density_kg_m3": "kg/m^3",
    "relative_speed_m_s": "m/s",
    "dynamic_pressure_pa": "Pa",
    "drag_decel_m_s2": "m/s^2",
    "lift_accel_m_s2": "m/s^2",
    "lift_to_drag": "1",
    "g_load": "g",
    "heat_rate_w_m2": "W/m^2",
    "heat_load_j_m2": "J/m^2",
}
HEATING_METRIC_UNITS = {
    "density_kg_m3": "kg/m^3",
    "relative_speed_m_s": "m/s",
    "dynamic_pressure_pa": "Pa",
    "heat_rate_w_m2": "W/m^2",
    "heat_load_j_m2": "J/m^2",
}
KNOWLEDGE_COMPONENTS = (
    ("position_x", "km"),
    ("position_y", "km"),
    ("position_z", "km"),
    ("velocity_x", "km/s"),
    ("velocity_y", "km/s"),
    ("velocity_z", "km/s"),
)
# Built-in own-state vectors contain translation, then optional attitude and body rates.
_BELIEF_COMPONENTS = (
    *((name, unit, "ECI") for name, unit in KNOWLEDGE_COMPONENTS),
    *((f"q_{axis}", "1", "body_from_eci") for axis in "wxyz"),
    *((f"omega_{axis}", "rad/s", "body") for axis in "xyz"),
)
RELATIVE_COMPONENTS = (
    ("relative_r", "km"),
    ("relative_i", "km"),
    ("relative_c", "km"),
    ("relative_r_dot", "km/s"),
    ("relative_i_dot", "km/s"),
    ("relative_c_dot", "km/s"),
)
MEASUREMENT_COMPONENTS = {
    "relative_range": (("range", "km"),),
    "relative_range_rate": (("range", "km"), ("range_rate", "km/s")),
    "relative_angles": (("azimuth", "rad"), ("elevation", "rad")),
    "relative_angles_range": (
        ("azimuth", "rad"),
        ("elevation", "rad"),
        ("range", "km"),
    ),
    "relative_angles_range_rate": (
        ("azimuth", "rad"),
        ("elevation", "rad"),
        ("range", "km"),
        ("range_rate", "km/s"),
    ),
}


def _float_or_none(value: Any) -> float | None:
    """Return a finite scalar for SQLite, preserving missingness as NULL."""

    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _bool_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(bool(value))


def _landing_object_id(gear_by_object: dict[str, Any], contact: dict[str, Any] | None) -> str | None:
    if contact is not None and contact.get("object_id") is not None:
        return str(contact["object_id"])
    if len(gear_by_object) == 1:
        return str(next(iter(gear_by_object)))
    return None


def _landing_events(summary: dict[str, Any]) -> Iterator[tuple[str, int, str, dict[str, Any]]]:
    """Yield retained landing events in deterministic order.

    ``rocket_landing_gear_by_object`` is the owning producer's normalized
    record.  The legacy ``rocket_touchdown`` summary is used only when that
    record is absent, so a run cannot duplicate its first-contact row.
    """

    gear_by_object = dict(summary.get("rocket_landing_gear_by_object", {}) or {})
    for object_id in sorted(gear_by_object):
        gear = dict(gear_by_object[object_id] or {})
        contact = gear.get("touchdown")
        if isinstance(contact, dict):
            yield str(object_id), 0, "touchdown", contact
        rebound_time = _float_or_none(gear.get("first_rebound_time_s"))
        if rebound_time is not None:
            yield str(object_id), 1, "rebound", {
                "time_s": rebound_time,
                "outcome": "rebound",
            }
        terminal = gear.get("terminal_event")
        if isinstance(terminal, dict):
            yield str(object_id), 2, "terminal", terminal
    if not gear_by_object:
        contact = summary.get("rocket_touchdown")
        if isinstance(contact, dict):
            object_id = _landing_object_id(gear_by_object, contact)
            if object_id is not None:
                yield object_id, 0, "touchdown", contact


def _landing_gear_for_event(
    summary: dict[str, Any],
    *,
    object_id: str,
    event_kind: str,
    event: dict[str, Any],
) -> dict[str, Any]:
    """Return only gear state actually recorded for this event."""

    if event_kind == "touchdown":
        statuses = event.get("gear_status")
        if isinstance(statuses, dict):
            return {
                str(leg_id): {"status": status}
                for leg_id, status in sorted(statuses.items())
            }
        # A legacy touchdown summary has no per-leg state.
        return {}
    gear = dict(dict(summary.get("rocket_landing_gear_by_object", {}) or {}).get(object_id, {}) or {})
    if event_kind == "terminal":
        legs = gear.get("legs")
        return {str(leg_id): dict(state or {}) for leg_id, state in sorted(dict(legs or {}).items())}
    return {}


def insert_landing_evidence(conn: sqlite3.Connection, *, summary: dict[str, Any]) -> None:
    """Retain typed landing/contact, failed-limit, and per-leg evidence.

    The simulation already computes this evidence in the rocket landing-gear
    producer.  Keep event identity and measured scalars in relational columns;
    callers can inspect contact/terminal outcomes, impact energy, failed checks,
    and leg loads without parsing the human-readable ``events.message``.
    """

    gear_by_object = dict(summary.get("rocket_landing_gear_by_object", {}) or {})

    def contact_rows() -> Iterator[tuple[Any, ...]]:
        for object_id, event_index, event_kind, event in _landing_events(summary):
            gear = dict(gear_by_object.get(object_id, {}) or {})
            yield (
                object_id,
                event_index,
                event_kind,
                _float_or_none(event.get("time_s")),
                event.get("contact_point_id"),
                event.get("contact_point_status"),
                event.get("outcome"),
                event.get("reason"),
                _float_or_none(event.get("normal_energy_j")),
                _float_or_none(event.get("normal_closing_speed_m_s")),
                _float_or_none(event.get("contact_normal_closing_speed_m_s")),
                _float_or_none(event.get("lateral_speed_m_s")),
                _float_or_none(event.get("tilt_deg")),
                _float_or_none(event.get("angular_rate_deg_s")),
                _float_or_none(event.get("surface_altitude_m")),
                _float_or_none(event.get("contact_height_m")),
                _float_or_none(gear.get("first_rebound_time_s")),
                _int_or_none(len(list(event.get("failed_limits", ()) or ()))),
                json.dumps(
                    list(event.get("failed_limits", ()) or ()),
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )

    conn.executemany(
        "INSERT INTO rocket_landing_contacts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        contact_rows(),
    )

    def check_rows() -> Iterator[tuple[Any, ...]]:
        for object_id, event_index, event_kind, event in _landing_events(summary):
            checks = dict(event.get("checks", {}) or {})
            failed = {str(name) for name in list(event.get("failed_limits", ()) or ())}
            for name, raw_check in sorted(checks.items()):
                check = dict(raw_check or {})
                failed.discard(str(name))
                yield (
                    object_id,
                    event_index,
                    event_kind,
                    str(name),
                    _float_or_none(check.get("value")),
                    _float_or_none(check.get("limit")),
                    _bool_int(check.get("passed")),
                )
            # A geometric failure such as body_strike has no numeric limit,
            # but remains queryable as a failed typed check.
            for name in sorted(failed):
                yield (object_id, event_index, event_kind, name, None, None, 0)

    conn.executemany(
        "INSERT INTO rocket_landing_limit_checks VALUES (?, ?, ?, ?, ?, ?, ?)",
        check_rows(),
    )

    def leg_rows() -> Iterator[tuple[Any, ...]]:
        for object_id, event_index, event_kind, event in _landing_events(summary):
            legs = _landing_gear_for_event(
                summary,
                object_id=object_id,
                event_kind=event_kind,
                event=event,
            )
            for leg_id, raw_leg in sorted(legs.items()):
                leg = dict(raw_leg or {})
                yield (
                    object_id,
                    event_index,
                    event_kind,
                    _float_or_none(event.get("time_s")),
                    str(leg_id),
                    leg.get("status"),
                    _float_or_none(leg.get("extension")),
                    _float_or_none(leg.get("compression_m")),
                    _float_or_none(leg.get("normal_load_n")),
                    _float_or_none(leg.get("peak_compression_m")),
                    _float_or_none(leg.get("peak_normal_load_n")),
                    _float_or_none(leg.get("last_command_time_s")),
                    _float_or_none(leg.get("last_lock_time_s")),
                    leg.get("last_rejected_action"),
                    _float_or_none(leg.get("last_rejection_time_s")),
                )

    conn.executemany(
        "INSERT INTO rocket_landing_legs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        leg_rows(),
    )


def insert_runtime_histories(
    conn: sqlite3.Connection,
    *,
    cfg: Any,
    payload: dict[str, Any],
    t_s: np.ndarray,
) -> None:
    """Insert sampled rocket, atmospheric, and knowledge histories.

    Metric histories are intentionally long-form. A row is retained for every
    configured sample and metric, with a NULL value for a nonfinite sample.
    Knowledge vectors are stored one component per row so SQL can select a
    single component without unpacking JSON. Published knowledge state rows
    retain the producer's target ECI belief; measurement rows use the owning
    model's RIC/ECI or explicit ``MEASUREMENT:<model>`` label, with NULL only
    when the source configuration does not identify an observer.
    """

    times = np.asarray(t_s, dtype=float).reshape(-1)

    sections = {
        str(object_id): section
        for object_id, section in iter_object_sections(cfg, enabled_only=True)
    }

    def knowledge_descriptor(
        observer_id: str,
        *,
        measurement: bool = False,
    ) -> tuple[str | None, tuple[tuple[str, str], ...]]:
        from sim.knowledge.object_tracking import resolve_knowledge_models

        section = sections.get(observer_id)
        if section is None:
            return None, () if measurement else KNOWLEDGE_COMPONENTS
        if not measurement:
            # snapshot() publishes target ECI even for relative-state filters.
            return "ECI", KNOWLEDGE_COMPONENTS
        estimation = (section.knowledge or {}).get("estimation") or {}
        _, model = resolve_knowledge_models(estimation.get("type", "ekf"), estimation.get("measurement_model", "state"))
        if model == "state":
            return "ECI", KNOWLEDGE_COMPONENTS
        if model == "relative_state":
            return "RIC", RELATIVE_COMPONENTS
        return f"MEASUREMENT:{model}", MEASUREMENT_COMPONENTS[model]

    def metric_rows(
        histories: dict[str, Any],
        units: dict[str, str],
    ) -> Iterator[tuple[int, float, str, str, float | None, str | None]]:
        for object_id, raw_metrics in sorted(dict(histories or {}).items()):
            if not isinstance(raw_metrics, dict):
                continue
            for metric_name, raw_values in sorted(raw_metrics.items()):
                values = np.asarray(raw_values, dtype=float).reshape(-1)
                n = min(int(times.size), int(values.size))
                for index in range(n):
                    time = float(times[index])
                    if not math.isfinite(time):
                        continue
                    value = float(values[index])
                    yield (
                        index,
                        time,
                        str(object_id),
                        str(metric_name),
                        value if math.isfinite(value) else None,
                        units.get(str(metric_name)),
                    )

    rocket_ids = [
        str(object_id)
        for object_id, _ in iter_object_sections(cfg, enabled_only=True, kind="rocket")
    ]
    rocket_payload = dict(payload.get("rocket_metrics", {}) or {})
    if rocket_payload:
        rocket_object_id = rocket_ids[0] if len(rocket_ids) == 1 else "rocket"
        conn.executemany(
            "INSERT INTO rocket_metrics VALUES (?, ?, ?, ?, ?, ?)",
            metric_rows({rocket_object_id: rocket_payload}, ROCKET_METRIC_UNITS),
        )

    conn.executemany(
        "INSERT INTO reentry_metrics VALUES (?, ?, ?, ?, ?, ?)",
        metric_rows(dict(payload.get("reentry_metrics_by_object", {}) or {}), REENTRY_METRIC_UNITS),
    )
    conn.executemany(
        "INSERT INTO aerodynamic_heating VALUES (?, ?, ?, ?, ?, ?)",
        metric_rows(dict(payload.get("aerodynamic_heating_by_object", {}) or {}), HEATING_METRIC_UNITS),
    )

    def knowledge_rows(
        histories: dict[str, Any],
        *,
        measurement: bool = False,
    ) -> Iterator[tuple[int, float, str, str, int, str, float | None, str, str | None]]:
        for observer_id, targets in sorted(dict(histories or {}).items()):
            if not isinstance(targets, dict):
                continue
            for target_id, raw_values in sorted(targets.items()):
                values = np.asarray(raw_values, dtype=float)
                if values.ndim != 2:
                    continue
                n = min(int(times.size), int(values.shape[0]))
                frame, configured_components = knowledge_descriptor(
                    str(observer_id), measurement=measurement
                )
                component_count = int(values.shape[1])
                if measurement and configured_components:
                    # The runtime history buffer is fixed at six columns for
                    # transport compatibility, but the producer writes only
                    # the configured measurement dimension.  Do not expose
                    # padded scalar/range slots as Cartesian measurements.
                    component_count = min(component_count, len(configured_components))
                for sample_index in range(n):
                    time = float(times[sample_index])
                    if not math.isfinite(time):
                        continue
                    for component_index in range(component_count):
                        if component_index < len(configured_components):
                            component_name, units = configured_components[component_index]
                        else:
                            prefix = "measurement" if measurement else "component"
                            component_name, units = f"{prefix}_{component_index}", "unknown"
                        value = float(values[sample_index, component_index])
                        yield (
                            sample_index,
                            time,
                            str(observer_id),
                            str(target_id),
                            component_index,
                            component_name,
                            value if math.isfinite(value) else None,
                            units,
                            frame,
                        )

    conn.executemany(
        "INSERT INTO knowledge_state VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        knowledge_rows(dict(payload.get("knowledge_by_observer", {}) or {})),
    )
    conn.executemany(
        "INSERT INTO knowledge_measurements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        knowledge_rows(
            dict(payload.get("knowledge_measurements_by_observer", {}) or {}),
            measurement=True,
        ),
    )


def _sample_vectors(
    histories: dict[str, Any], t_s: np.ndarray,
) -> Iterator[tuple[int, float, str, np.ndarray]]:
    """Yield vectors at the producer's recorded grid, preserving nonfinite components."""
    for object_id, raw in sorted(histories.items()):
        values = np.asarray(raw, dtype=float)
        if values.ndim != 2 or not values.shape[1]:
            continue
        for index, (time, vector) in enumerate(zip(t_s, values)):
            if math.isfinite(time):
                yield index, float(time), str(object_id), vector


def insert_belief_and_torque_histories(conn: sqlite3.Connection, *, payload: dict[str, Any], t_s: np.ndarray) -> None:
    """Project the single-run producer's own-state and applied-torque histories."""
    frames = dict(conn.execute("SELECT object_id, state_frame FROM object_state_frame"))

    def belief_rows():
        for index, time, object_id, vector in _sample_vectors(payload.get("belief_by_object") or {}, t_s):
            known_layout = len(vector) in (6, 10, 13)
            state_frame = frames.get(object_id, "eci")
            for column, value in enumerate(vector):
                name, units, frame = (
                    _BELIEF_COMPONENTS[column] if known_layout else (f"component_{column}", "unknown", None)
                )
                if state_frame != "eci" and frame == "ECI":
                    frame = state_frame
                elif state_frame != "eci" and frame == "body_from_eci":
                    frame = "body_from_inertial"
                yield index, time, object_id, column, name, _float_or_none(value), units, frame

    conn.executemany("INSERT INTO object_belief VALUES (?, ?, ?, ?, ?, ?, ?, ?)", belief_rows())
    insert_applied_torque(conn, payload=payload, t_s=t_s)


def insert_applied_torque(conn: sqlite3.Connection, *, payload: dict[str, Any], t_s: np.ndarray) -> None:
    """Write body-frame torque (N m) with the producer's sample time and missing values."""
    rows = (
        (index, time, object_id, *(_float_or_none(value) for value in vector))
        for index, time, object_id, vector in _sample_vectors(payload.get("applied_torque_by_object") or {}, t_s)
        if len(vector) == 3
    )
    conn.executemany("INSERT INTO torque VALUES (?, ?, ?, ?, ?, ?)", rows)
