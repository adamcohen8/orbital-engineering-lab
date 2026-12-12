from __future__ import annotations

from datetime import timezone
from pathlib import Path

import numpy as np

from sim.dynamics.orbit.epoch import _validated_position_vector, julian_date_to_datetime
from sim.utils.file_version import file_version

_LOADED_KERNELS: set[tuple[int, str, tuple]] = set()


def _provider_call(call, *args):
    try:
        return call(*args)
    except Exception as exc:
        raise RuntimeError(f"SPICE provider request failed: {exc}") from exc


_DEFAULT_TARGETS = {
    "sun": "SUN",
    "moon": "MOON",
    "mercury": "MERCURY BARYCENTER",
    "venus": "VENUS BARYCENTER",
    "mars": "MARS BARYCENTER",
    "jupiter": "JUPITER BARYCENTER",
    "saturn": "SATURN BARYCENTER",
    "uranus": "URANUS BARYCENTER",
    "neptune": "NEPTUNE BARYCENTER",
    "pluto": "PLUTO BARYCENTER",
}


def _normalize_vec3(v: object) -> np.ndarray:
    return _validated_position_vector(v, "SPICE position")


def _load_kernels_if_needed(kernels: list[str], sp) -> None:
    # SPICE prioritizes more recently loaded kernels. A process-wide union
    # of every prior scenario's paths can answer a later request from the
    # wrong file, even when the caller returned to its original input set.
    paths = dict.fromkeys(str(Path(k).expanduser().resolve()) for k in kernels)
    requested = []
    for index, path in enumerate(paths):
        try:
            requested.append((index, path, file_version(path)))
        except OSError as exc:
            raise RuntimeError(f"SPICE kernel file not found: {path}") from exc
    if _LOADED_KERNELS and hasattr(sp, "ktotal") and _provider_call(sp.ktotal, "ALL") == 0:
        _LOADED_KERNELS.clear()
    if _LOADED_KERNELS == set(requested):
        return
    # Only unload kernels furnished by this owner, never clear the global
    # pool. Track each successful operation so a failed load is recoverable.
    for entry in sorted(_LOADED_KERNELS, reverse=True):
        _provider_call(sp.unload, entry[1])
        _LOADED_KERNELS.remove(entry)
    for entry in requested:
        _provider_call(sp.furnsh, entry[1])
        _LOADED_KERNELS.add(entry)


def _body_target(name: str, env: dict) -> str:
    key = str(name).strip().lower()
    if key in {"sun", "moon"} and f"spice_{key}_target" in env:
        return str(env[f"spice_{key}_target"])
    if "spice_body_target_map" in env:
        targets = {str(k).strip().lower(): str(v) for k, v in env["spice_body_target_map"].items()}
        if key in targets:
            return targets[key]
    if key not in _DEFAULT_TARGETS:
        raise RuntimeError(f"Unsupported SPICE body name '{name}'.")
    return _DEFAULT_TARGETS[key]


def spice_sun_moon_positions_eci_km(jd_utc: float, env: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Resolve Sun/Moon ECI vectors using SPICE.

    Supported env settings:
    - spice_ephemeris_callable(jd_utc, env) -> {"sun_pos_eci_km": ..., "moon_pos_eci_km": ...}
    - spice_kernels: list[str] paths to kernels (.bsp/.tls/.tpc etc)
    - spice_frame: default "J2000"
    - spice_abcorr: default "NONE"
    - spice_observer: default "EARTH"
    - spice_sun_target: default "SUN"
    - spice_moon_target: default "MOON"
    """
    cb = env.get("spice_ephemeris_callable", None)
    if callable(cb):
        out = cb(float(jd_utc), env)
        if isinstance(out, dict) and "sun_pos_eci_km" in out and "moon_pos_eci_km" in out:
            return _normalize_vec3(out["sun_pos_eci_km"]), _normalize_vec3(out["moon_pos_eci_km"])
        raise RuntimeError("spice_ephemeris_callable must return dict with 'sun_pos_eci_km' and 'moon_pos_eci_km'.")

    try:
        import spiceypy as sp  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "SPICE mode requested but spiceypy is unavailable. Install 'spiceypy' "
            "or provide env['spice_ephemeris_callable']."
        ) from exc

    kernels = [str(k) for k in env.get("spice_kernels", [])]
    if not kernels:
        raise RuntimeError(
            "SPICE mode requested but no kernels provided. Set env['spice_kernels'] "
            "or provide env['spice_ephemeris_callable']."
        )
    _load_kernels_if_needed(kernels, sp)

    frame = str(env.get("spice_frame", "J2000"))
    abcorr = str(env.get("spice_abcorr", "NONE"))
    observer = str(env.get("spice_observer", "EARTH"))
    sun_target = _body_target("sun", env)
    moon_target = _body_target("moon", env)

    dt_utc = julian_date_to_datetime(float(jd_utc)).astimezone(timezone.utc)
    et = float(_provider_call(sp.str2et, dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%f")))

    sun_state, _ = _provider_call(sp.spkezr, sun_target, et, frame, abcorr, observer)
    moon_state, _ = _provider_call(sp.spkezr, moon_target, et, frame, abcorr, observer)
    return _normalize_vec3(sun_state[:3]), _normalize_vec3(moon_state[:3])


def spice_body_position_eci_km(body_name: str, jd_utc: float, env: dict) -> np.ndarray:
    name = str(body_name).strip().lower()
    cb = env.get("spice_body_ephemeris_callable", None)
    if callable(cb):
        out = cb(name, float(jd_utc), env)
        return _normalize_vec3(out)

    try:
        import spiceypy as sp  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "SPICE body position requested but spiceypy is unavailable. Install 'spiceypy' "
            "or provide env['spice_body_ephemeris_callable']."
        ) from exc

    kernels = [str(k) for k in env.get("spice_kernels", [])]
    if not kernels:
        raise RuntimeError(
            "SPICE body position requested but no kernels provided. Set env['spice_kernels'] "
            "or provide env['spice_body_ephemeris_callable']."
        )
    _load_kernels_if_needed(kernels, sp)

    frame = str(env.get("spice_frame", "J2000"))
    abcorr = str(env.get("spice_abcorr", "NONE"))
    observer = str(env.get("spice_observer", "EARTH"))
    target = _body_target(body_name, env)

    dt_utc = julian_date_to_datetime(float(jd_utc)).astimezone(timezone.utc)
    et = float(_provider_call(sp.str2et, dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%f")))
    state, _ = _provider_call(sp.spkezr, target, et, frame, abcorr, observer)
    return _normalize_vec3(state[:3])


def spice_supported_body_names() -> tuple[str, ...]:
    return tuple(sorted(_DEFAULT_TARGETS.keys()))
