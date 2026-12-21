"""Extract one comparable native observable from a sealed U1 prediction.

This module is intentionally a small boundary between the native prediction
adapters and the ORBINT comparison code.  It does not convert units, unwrap
angles, or use simulated sensor samples.  The prediction owner has already
chosen the observable convention.  The extractor validates that convention,
checks the packet digest, and returns one typed value with its provenance.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from sim.estimation.augmented_dynamics import canonical_digest

SCHEMA = "oel.orbint.comparison_observable.v1"
_DIGEST = re.compile(r"^[0-9a-f]{64}$")

_GROUND_UNITS = {
    "azimuth_deg": "deg",
    "elevation_deg": "deg",
    "range_km": "km",
    "range_rate_km_s": "km/s",
}
_PV_UNITS = {
    "x_km": "km",
    "y_km": "km",
    "z_km": "km",
    "vx_km_s": "km/s",
    "vy_km_s": "km/s",
    "vz_km_s": "km/s",
}
_OPTICAL_UNITS = {"ra_deg": "deg", "dec_deg": "deg"}
_FORBIDDEN_KEYS = {
    "observed",
    "native",
    "native_observed",
    "source_record",
    "observed_time_of_flight_s",
    "observed_two_way_range_km",
    "simulated",
    "simulation",
}


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite numeric data")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be finite numeric data") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite numeric data")
    return result


def _digest(value: Any) -> str:
    try:
        return canonical_digest(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("prediction packet contains non-JSON or non-finite data") from exc


def _require_digest(packet: Mapping[str, Any]) -> str:
    supplied = packet.get("sha256")
    if not isinstance(supplied, str) or not _DIGEST.fullmatch(supplied):
        raise ValueError("prediction packet requires a SHA-256 digest")
    body = {key: value for key, value in packet.items() if key != "sha256"}
    if _digest(body) != supplied:
        raise ValueError("prediction packet digest mismatch")
    return supplied


def _contains_forbidden(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(str(key) in _FORBIDDEN_KEYS or _contains_forbidden(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden(item) for item in value)
    return False


def _safe_copy(value: Any, field: str) -> Any:
    """Copy a provenance value while rejecting non-finite or executable data."""

    try:
        result = copy.deepcopy(value)
        json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be JSON-safe") from exc
    return result


def _period(component: str, units: str) -> float | None:
    if component in {"azimuth_deg", "ra_deg"}:
        if units != "deg":
            raise ValueError(f"{component} must be expressed in degrees")
        return 360.0
    if component == "azimuth":
        if units != "rad":
            raise ValueError("camera azimuth must be expressed in radians")
        return 2.0 * math.pi
    return None


def _base_result(
    *,
    packet: Mapping[str, Any],
    packet_sha256: str,
    measurement_id: str,
    component: str,
    profile: str,
    value: Any,
    units: Any,
    epoch_s: Any,
    request_sha256: Any,
    corrections: Any,
    period: float | None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not isinstance(measurement_id, str) or not measurement_id.strip():
        raise ValueError("measurement_id must be nonempty text")
    if not isinstance(component, str) or not component.strip():
        raise ValueError("component must be nonempty text")
    if not isinstance(units, str) or not units.strip():
        raise ValueError("observable units are required")
    if not isinstance(request_sha256, str) or not _DIGEST.fullmatch(request_sha256):
        raise ValueError("prediction request requires a SHA-256 digest")
    if epoch_s is not None:
        epoch_s = _finite(epoch_s, "epoch_s")
    value = _finite(value, "predicted observable")
    if _contains_forbidden(corrections) or _contains_forbidden(provenance):
        raise ValueError("prediction provenance contains measured or simulated data")
    result = {
        "schema": SCHEMA,
        "measurement_id": measurement_id,
        "profile": profile,
        "component": component,
        "value": value,
        "units": units,
        "period": period,
        "epoch_s": epoch_s,
        "request_sha256": request_sha256,
        "corrections": _safe_copy(corrections, "corrections"),
        "provenance": _safe_copy(dict(provenance or {}), "provenance"),
        "packet_sha256": packet_sha256,
    }
    return result


def _native(packet: Mapping[str, Any], *, measurement_id: str, component: str, profile: str, packet_sha256: str):
    if packet.get("schema") != "oel.measurement_prediction.v1":
        raise ValueError("unsupported native prediction schema")
    simulation = packet.get("sensor_simulation")
    if isinstance(simulation, Mapping) and simulation.get("enabled") is True:
        raise ValueError("simulated sensor predictions are not comparable observations")
    rows = packet.get("rows")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("native prediction packet requires rows")
    ids: set[str] = set()
    selected = None
    for item in rows:
        if not isinstance(item, Mapping):
            raise ValueError("native prediction rows must be mappings")
        row_id = item.get("measurement_id")
        if not isinstance(row_id, str) or not row_id.strip() or row_id in ids:
            raise ValueError("native prediction rows require unique measurement IDs")
        ids.add(row_id)
        if row_id == measurement_id:
            selected = item
    if selected is None:
        raise ValueError(f"measurement_id {measurement_id!r} is missing from prediction packet")
    row = selected
    if row.get("kind") != profile:
        raise ValueError(f"measurement profile {profile!r} does not match native row")
    if row.get("status") != "predicted" or row.get("mask") is not True or row.get("valid") is not True:
        raise ValueError("measurement row is unavailable, masked, or invalid")
    if _contains_forbidden(row):
        raise ValueError("native prediction row contains measured or simulated data")
    names = row.get("components")
    units = row.get("units")
    values = row.get("predicted")
    if (
        not isinstance(names, Sequence)
        or isinstance(names, (str, bytes))
        or not isinstance(units, Sequence)
        or isinstance(units, (str, bytes))
        or not isinstance(values, Sequence)
        or isinstance(values, (str, bytes))
        or len(names) == 0
        or len(names) != len(units)
        or len(names) != len(values)
        or len(set(names)) != len(names)
    ):
        raise ValueError("native prediction components, units, and values are inconsistent")
    if profile == "ground":
        expected = _GROUND_UNITS
    elif profile == "optical":
        expected = _OPTICAL_UNITS
    elif profile == "pv":
        expected = _PV_UNITS
    else:
        raise ValueError("native prediction profile must be pv, ground, or optical")
    if component not in names or component not in expected:
        raise ValueError(f"unsupported {profile} component {component!r}")
    index = list(names).index(component)
    if units[index] != expected[component]:
        raise ValueError(f"{component} units disagree with the native owner")
    if any(name not in expected or units[i] != expected[name] for i, name in enumerate(names)):
        raise ValueError("native component units disagree with their component names")
    provenance = row.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("native prediction row requires safe provenance")
    request_sha256 = provenance.get("request_sha256")
    if not isinstance(row.get("corrections"), (Mapping, Sequence)) or isinstance(row.get("corrections"), (str, bytes)):
        raise ValueError("native prediction row requires corrections")
    extras = {
        key: _safe_copy(provenance[key], key)
        for key in ("frame", "inertial_frame", "station_id", "participants", "time_system", "owner", "model_sha256")
        if key in provenance
    }
    if "model" in packet and isinstance(packet["model"], Mapping):
        # The complete owner identity can contain a native-backend marker.
        # Keep the digest and owner already present in safe row provenance
        # instead of copying executable/backend metadata into this result.
        extras["model_sha256"] = packet["model"].get("sha256")
    return _base_result(
        packet=packet,
        packet_sha256=packet_sha256,
        measurement_id=measurement_id,
        component=component,
        profile=profile,
        value=values[index],
        units=units[index],
        period=_period(component, units[index]),
        epoch_s=row.get("time_s"),
        request_sha256=request_sha256,
        corrections=row["corrections"],
        provenance=extras,
    )


def _signal(packet: Mapping[str, Any], *, measurement_id: str, component: str, profile: str, packet_sha256: str):
    if packet.get("schema") != "oel.measurement_prediction.signals.v1":
        raise ValueError("unsupported signal prediction schema")
    if packet.get("profile") != profile:
        raise ValueError(f"signal profile {profile!r} does not match packet")
    if _contains_forbidden(packet):
        raise ValueError("signal prediction packet contains measured or simulated data")
    values = packet.get("values")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError("signal prediction packet requires values")
    request_sha256 = packet.get("request_sha256")
    epoch_s = packet.get("epoch_s")
    selected = None
    derived = False
    if profile == "gnss_code":
        for item in values:
            if not isinstance(item, Mapping) or not isinstance(item.get("sv"), str) or not item["sv"]:
                raise ValueError("GNSS signal values require transmitter identities")
            if item.get("observable") != "ionosphere_free_code" or item.get("units") != "m":
                raise ValueError("unsupported GNSS signal component")
            if component == f"{item['sv']}_code_m":
                if selected is not None:
                    raise ValueError("duplicate GNSS component")
                selected = item
        if selected is None:
            raise ValueError(f"GNSS component {component!r} is missing from prediction packet")
        units = "m"
        period = None
    elif profile == "radio":
        if component not in {"range", "doppler"}:
            raise ValueError(f"unsupported radio component {component!r}")
        matches = [item for item in values if isinstance(item, Mapping) and item.get("observable") == component]
        if len(matches) != 1:
            raise ValueError("radio component is missing or ambiguous")
        selected = matches[0]
        units = selected.get("units")
        period = None
    elif profile == "camera":
        if component not in {"azimuth", "elevation"}:
            raise ValueError(f"unsupported camera component {component!r}")
        matches = [item for item in values if isinstance(item, Mapping) and item.get("observable") == component]
        if len(matches) != 1:
            raise ValueError("camera component is missing or ambiguous")
        selected = matches[0]
        units = selected.get("units")
        period = _period(component, units)
    elif profile == "laser":
        if component == "one_way_range":
            matches = [
                item for item in values if isinstance(item, Mapping) and item.get("observable") == "two_way_range"
            ]
            if len(matches) != 1 or matches[0].get("units") != "km":
                raise ValueError("one-way laser range requires one two-way range value in km")
            selected = matches[0]
            # The SLR owner already returns c times round-trip delay divided by two.
            value = _finite(selected.get("value"), "two-way laser range")
            units = "km"
            period = None
            derived = True
        elif component in {"two_way_time_of_flight", "two_way_range"}:
            matches = [item for item in values if isinstance(item, Mapping) and item.get("observable") == component]
            if len(matches) != 1:
                raise ValueError("laser component is missing or ambiguous")
            selected = matches[0]
            units = selected.get("units")
            expected = "s" if component == "two_way_time_of_flight" else "km"
            if units != expected:
                raise ValueError("laser component units disagree with the owner")
            value = selected.get("value")
            period = None
        else:
            raise ValueError(f"unsupported laser component {component!r}")
    else:
        raise ValueError("unsupported signal profile")
    if not isinstance(selected, Mapping):
        raise ValueError("selected signal value is invalid")
    if not derived:
        value = selected.get("value")
    if not isinstance(units, str) or not units.strip():
        raise ValueError("signal value requires units")
    extras: dict[str, Any] = {}
    for key in ("participants", "endpoints", "epoch_event", "available_through_gps_s"):
        if key in packet:
            extras[key] = _safe_copy(packet[key], key)
    if "sv" in selected:
        extras["sv"] = selected["sv"]
    if "ledger" in selected:
        extras["value_ledger"] = _safe_copy(selected["ledger"], "value ledger")
    extras["derived_one_way"] = derived
    return _base_result(
        packet=packet,
        packet_sha256=packet_sha256,
        measurement_id=measurement_id,
        component=component,
        profile=profile,
        value=value,
        units=units,
        period=period,
        epoch_s=epoch_s,
        request_sha256=request_sha256,
        corrections=selected.get("ledger", packet.get("corrections")),
        provenance=extras,
    )


def extract_observable(
    packet: Mapping[str, Any], *, measurement_id: str, component: str, profile: str
) -> dict[str, Any]:
    """Extract one validated native observable from a sealed U1 packet.

    ``measurement_prediction`` packets identify rows by ``measurement_id``.
    Signal packets contain no source-row identity, so the caller supplies an
    external ID.  Signal component names follow the owner packet exactly,
    with GNSS code rows named ``<SV>_code_m``.  ``one_way_range`` is the
    same one-way equivalent already supplied by the two-way laser owner.
    """

    if not isinstance(packet, Mapping):
        raise ValueError("prediction packet must be a mapping")
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("profile must be nonempty text")
    if profile not in {"pv", "ground", "optical", "laser", "radio", "camera", "gnss_code"}:
        raise ValueError(f"unsupported comparison profile {profile!r}")
    packet_sha256 = _require_digest(packet)
    if profile in {"pv", "ground", "optical"}:
        return _native(
            packet, measurement_id=measurement_id, component=component, profile=profile, packet_sha256=packet_sha256
        )
    return _signal(
        packet, measurement_id=measurement_id, component=component, profile=profile, packet_sha256=packet_sha256
    )


__all__ = ["SCHEMA", "extract_observable"]
