"""Resource-bound native assembly for built-in ONP integration stages.

Configuration and resource loading use the existing Python owners. Native
contexts assemble numeric stages; Python atmosphere/custom ephemeris owners
remain callbacks. Standalone stages retain live resource invalidation.
"""

from __future__ import annotations

import math
import os
from operator import is_
from pathlib import Path

import numpy as np

from sim.dynamics.orbit import atmosphere as _atmosphere
from sim.dynamics.orbit import epoch as _epoch
from sim.dynamics.orbit import nrlmsise00_backend as _nrl
from sim.dynamics.orbit.frames import (
    FRAME_MODEL_IAU76_80_EOP,
    FrameContext,
    _load_eop_stage_table,
)

# Missing frame slots always use this frozen, resource-free definition.
# _frame_spec still builds independent numeric lists for each slot.
_EMPTY_FRAME = FrameContext()

_NRL_OWNERS = (
    (_atmosphere, "density_from_model", _atmosphere.density_from_model),
    (_atmosphere, "density_nrlmsise00", _atmosphere.density_nrlmsise00),
    (_atmosphere, "_datetime_from_env_t_s", _atmosphere._datetime_from_env_t_s),
    (_atmosphere, "_nrlmsise00_local_solar_time_hr", _atmosphere._nrlmsise00_local_solar_time_hr),
    (
        _atmosphere,
        "_nrlmsise00_local_solar_time_from_sun_longitude_hr",
        _atmosphere._nrlmsise00_local_solar_time_from_sun_longitude_hr,
    ),
    (_atmosphere, "_nrlmsise00_sun_longitude_rad", _atmosphere._nrlmsise00_sun_longitude_rad),
    (_atmosphere, "resolve_sun_position_eci_km", _atmosphere.resolve_sun_position_eci_km),
    (_atmosphere, "_nrlmsise00_backend", _atmosphere._nrlmsise00_backend),
    (_epoch, "julian_date_to_datetime", _epoch.julian_date_to_datetime),
    (_atmosphere, "julian_date_to_datetime", _atmosphere.julian_date_to_datetime),
    (_nrl, "_day_of_year", _nrl._day_of_year),
    (np, "round", np.round),
    (np, "floor", np.floor),
    (_nrl, "nrlmsise00_density", _nrl.nrlmsise00_density),
    (_nrl, "_solar_geomagnetic_inputs", _nrl._solar_geomagnetic_inputs),
    (_nrl, "_native_density_kernel", _nrl._native_density_kernel),
    (_nrl, "_native_low_altitude_density_kernel", _nrl._native_low_altitude_density_kernel),
)


# Importing this adapter after an owner has already been replaced must not
# designate that hook as canonical. Establish NumPy owners from their defining
# modules, then retain public-owner identity checks on every stage.
def _canonical_startup_owner(module, name, owner):
    from functools import _lru_cache_wrapper
    from types import FunctionType

    implementation = owner.__wrapped__ if type(owner) is _lru_cache_wrapper else owner
    source_module = _epoch if name in ("julian_date_to_datetime", "resolve_sun_position_eci_km") else module
    return (
        type(implementation) is FunctionType
        and implementation.__code__.co_name == name
        and Path(implementation.__code__.co_filename).resolve() == Path(source_module.__file__).resolve()
    )


def _canonical_numpy_startup_owners():
    # The public aliases may already contain user hooks. Independent defining
    # owners must be available and recognizable; otherwise keep the callback.
    try:
        from types import FunctionType

        from numpy._core import _multiarray_umath, fromnumeric, umath

        owner = fromnumeric.round
        implementation = owner._implementation
        return (
            np.round is owner
            and type(owner) is _multiarray_umath._ArrayFunctionDispatcher
            and type(implementation) is FunctionType
            and implementation.__code__.co_name == "round"
            and Path(implementation.__code__.co_filename).resolve() == Path(fromnumeric.__file__).resolve()
            and np.floor is umath.floor
            and type(np.floor) is type(_multiarray_umath.add)
            and type(np.floor).__name__ == "ufunc"
            and np.floor.__name__ == "floor"
        )
    except (ImportError, AttributeError, TypeError):
        return False


_NRL_STARTUP_CANONICAL = _canonical_numpy_startup_owners() and all(
    _canonical_startup_owner(module, name, owner)
    for module, name, owner in _NRL_OWNERS
    if module.__name__.startswith("sim.")
)

_NRL_SCALAR_TYPES = (int, float, np.float16, np.float32, np.float64, np.longdouble)


def _nrl_history_snapshot(history):
    # Check shape and canonical scalar types before equality or conversion.
    # In particular [array([4.]), ...] is not an unchanged scalar history.
    if type(history) not in (list, tuple, np.ndarray):
        return None
    try:
        if len(history) != 7:
            return None
        values = tuple(history)
        if any(type(value) not in _NRL_SCALAR_TYPES for value in values):
            return None
        if not all(math.isfinite(float(value)) for value in values):
            return None
        return values
    except (TypeError, ValueError, OverflowError):
        return None


def _explicit_nrlmsise00_inputs(env):
    if not _NRL_STARTUP_CANONICAL:
        return None
    # Leave every table path on its existing non-strict Python path resolver,
    # parsed-table cache and per-call resource/error policy, even with overrides.
    for key in ("nrlmsise00_sw_path", "msis_sw_path"):
        value = env.get(key)
        # Do not invoke comparisons on unsupported array/custom path inputs
        # during setup; the original callback owns their deferred errors.
        if value is not None and not (type(value) is str and value == ""):
            return None
    if any(getattr(module, name) is not owner for module, name, owner in _NRL_OWNERS):
        return None
    values = [env.get("nrlmsise00_" + key, env.get(key)) for key in ("f107a", "f107", "ap")]
    history = _nrl_history_snapshot(env.get("nrlmsise00_ap_a"))
    if history is None:
        return None
    try:
        if len(history) != 7:
            return None
        values += list(history)
        if any(type(value) not in _NRL_SCALAR_TYPES for value in values):
            return None
        drivers = [float(value) for value in values]
        if not all(np.isfinite(drivers)):
            return None
        # Match the Python NRLMSISE weather-input contract.  Invalid negative
        # flux/Ap values must fall back to the owner callback so it can raise a
        # useful validation error; packing them into the native stage would
        # otherwise produce a finite but physically meaningless density.
        if drivers[0] <= 0.0 or drivers[1] <= 0.0 or drivers[2] < 0.0 or any(value < 0.0 for value in drivers[3:]):
            return None
        lst = env.get("nrlmsise00_lst_hr")
        if lst is not None:
            if type(lst) not in _NRL_SCALAR_TYPES:
                return None
            lst = float(lst)
            if not np.isfinite(lst):
                return None
    except (TypeError, ValueError, OverflowError):
        return None
    return drivers, lst


def _frame_spec(context: FrameContext | None, *, guard=False):
    if context is None:
        context = _EMPTY_FRAME
    path = context.eop_path
    mode = 0
    if context.model == FRAME_MODEL_IAU76_80_EOP and context.eop_rotation_available:
        mode = 2 if context.eop_extrapolation == "hold" else 1
    table = [] if not path or (mode == 0 and not guard) else [row.tolist() for row in _load_eop_stage_table(str(path))]
    values = [
        0.0 if context.xp_arcsec is None else float(context.xp_arcsec),
        0.0 if context.yp_arcsec is None else float(context.yp_arcsec),
        0.0 if context.dut1_s is None else float(context.dut1_s),
        context.tt_minus_utc_s - 32.184 if context.dat_s is None else float(context.dat_s),
        context.ddpsi_rad,
        context.ddeps_rad,
        0.0,
    ]
    return mode, context.jd_utc_start, values, table, "" if not path else os.path.expanduser(str(path))


def try_native_stage_context(
    propagator, codes, scalars, env, native_env, native, harmonic_frame, drag_frame, density_frame, de440_path, fallback,
    resources=None,
):
    from sim.dynamics.orbit import atmosphere as atmosphere_owner

    density_from_model = atmosphere_owner.density_from_model
    from sim.dynamics.orbit.epoch import active_epoch_eop_paths, resolve_sun_moon_positions, resolve_time_dependent_env
    from sim.dynamics.orbit.rust_force_plan import (
        _FRAME_FIELDS,
        _SCALAR_TYPES,
        _resource_signature,
        _stage_resource_paths,
    )
    from sim.rust_environment_backend import _extension

    constructor = getattr(_extension(), "ONPStageContext", None)
    if constructor is None or env.get("_rust_stage_preparation_disabled", False):
        return None
    # Keep arbitrary hooks on the original adapter, including their environment
    # dictionaries and observable invocation order.
    for key, value in env.items():
        if not str(key).startswith("_") and callable(value):
            return None
    paths = _stage_resource_paths(env, de440_path)
    # Relative EOP paths follow the current working directory on each call.
    # The reference adapter owns that uncommon dynamic-path policy.
    if (paths and os.name != "posix") or any(not os.path.isabs(path) for path in paths):
        return None
    signatures = {path: _resource_signature(path) for path in paths}

    jd = env.get("jd_utc_start")
    mode = str(env.get("ephemeris_mode", "analytic_enhanced")).lower()
    # Route either half of a sampled history through the Python owner, which
    # validates completeness before selecting any fallback ephemeris.
    explicit_bodies = any(
        key in env for key in (
            "sun_pos_eci_km", "moon_pos_eci_km",
            "sun_ephemeris_time_s", "moon_ephemeris_time_s",
            "sun_ephemeris_eci_km", "moon_ephemeris_eci_km",
        )
    )
    de440 = bool(
        de440_path is not None
        and de440_path.suffix.lower() == ".npz"
        and native is not None
        and mode in {"de440", "hpop_de440", "de440_hpop"}
        and (jd is not None or "jd_utc" in env)
        and not explicit_bodies
    )
    body_mode = 1 if de440 else 0
    if not explicit_bodies:
        if jd is None and "jd_utc" not in env:
            body_mode = 4
        elif mode in {"analytic_simple", "simple"}:
            body_mode = 2
        elif mode in {"analytic_enhanced", "enhanced", ""}:
            body_mode = 3

    # Older stage adapters only populate Sun vectors for body forces.
    # In a drag-only plan, de440_path is set only for computed solar time.
    if not any(code in codes for code in (3, 4, 5)) and not (
        de440 and getattr(constructor, "supports_drag_only_solar_time", lambda: False)()
    ):
        body_mode = 0
    density = env.get("density_kg_m3")
    model = str(env.get("atmosphere_model", "")).lower()
    explicit = None
    if (
        density is None
        and model == "nrlmsise00"
        and 2 in codes
        and body_mode == 1
        and (jd is not None or env.get("jd_utc") is not None)
        and hasattr(constructor, "supports_nrlmsise00_inputs")
        and constructor.supports_nrlmsise00_inputs()
    ):
        explicit = _explicit_nrlmsise00_inputs(env)
    # Built-in atmosphere owners read versioned tables under the same history
    # guard. Custom providers and unrecognized ephemerides remain live.
    pinned = bool(
        resources is not None and resources.versions is not None
        and (de440_path is None or de440)
        and (body_mode or resources.spice is not None or not any(code in codes for code in (3, 4, 5)))
        and (2 not in codes or density is not None or model in {
            "exponential", "ussa1976", "msis86", "msis-86", "hpop_msis86", "nrlmsise00",
            "jacchia70", "jacchia-70", "hpop_jacchia70", "jb2006", "jb2008",
            "harris_priester", "harris-priester", "hp", "hpop_harris_priester",
        })
    )
    if pinned and tuple(signatures.values()) != resources.versions:
        raise RuntimeError("ONP resources changed while preparing native history")

    def frozen(value):
        if value is None or isinstance(value, _SCALAR_TYPES):
            return value
        if isinstance(value, Path):
            return str(value)
        if type(value) is FrameContext:
            return tuple((name, frozen(getattr(value, name))) for name in _FRAME_FIELDS)
        if isinstance(value, np.ndarray):
            return value.shape, str(value.dtype), value.tobytes()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (tuple, list)):
            return tuple(frozen(item) for item in value)
        if isinstance(value, dict):
            return tuple(sorted((str(key), frozen(item)) for key, item in value.items()))
        raise TypeError("unsupported native stage environment value")

    try:
        key = (
            tuple(codes),
            float(scalars[5]),
            id(native),
            tuple(signatures.items()),
            pinned,
            tuple(
                sorted(
                    (str(name), frozen(value))
                    for name, value in env.items()
                    if not str(name).startswith("_")
                    and name not in {"world_truth", "sim_t_s", "object_id", "spherical_harmonics_terms"}
                )
            ),
        )
    except TypeError:
        return None
    cache = getattr(propagator, "_rust_stage_context_cache", None)
    if cache is None:
        cache = propagator._rust_stage_context_cache = {}
    # A lazy SW-All loader belongs to one history. Its captured table must
    # never escape through the propagator's persistent stage cache.
    cacheable = "_history_sw_table" not in native_env and "_kernel_history" not in native_env
    cached = cache.get(key) if cacheable else None
    if cached is not None and not cached.using_fallback():
        if pinned:
            resources.bind()
        return cached
    frames = []
    for prepared in (harmonic_frame, drag_frame, density_frame):
        context = None if prepared is None else prepared.context
        if context is not None and context.model == FRAME_MODEL_IAU76_80_EOP and context.jd_utc_start is None:
            return None
        frames.append(_frame_spec(context))
    if not (hasattr(constructor, "supports_eop_nutation") and constructor.supports_eop_nutation()):
        if any(table and any(any(column) for column in table[5:]) for _, _, _, table, _ in frames):
            return None  # Older wheels retain the corrected Python stage adapter.
        frames = [(mode, jd, values, table[:5], path) for mode, jd, values, table, path in frames]
    body_path = env.get("de440_eop_path") or env.get("spherical_harmonics_eop_path") or env.get("drag_eop_path")
    body_context = FrameContext(
        model=FRAME_MODEL_IAU76_80_EOP, jd_utc_start=jd, eop_path=body_path if body_mode == 1 else None, dat_s=37.0
    )
    # Ephemeris interpolation always has error-on-coverage policy, independent
    # of the frame's configured hold policy.
    frames.append(_frame_spec(body_context if body_mode == 1 else None))
    # The stage ABI has one elapsed-time guard. Use the same active
    # resources as resolved_jd_utc, including its multi-table validation.
    epoch_paths = active_epoch_eop_paths(env) if body_mode in (1, 2, 3) else ()
    if len(epoch_paths) > 1:
        return None
    epoch_path = next(iter(epoch_paths), None)
    frames.append(
        _frame_spec(FrameContext(jd_utc_start=jd, eop_path=epoch_path), guard=True)
    )

    def bodies(time):
        resolved = resolve_time_dependent_env(
            native_env, float(time), cache_override=propagator._builtin_time_env_cache
        )
        result = tuple(
            np.asarray(value, dtype=float).tolist() for value in resolve_sun_moon_positions(resolved, float(time))
        )
        while len(propagator._builtin_time_env_cache) > 8:
            propagator._builtin_time_env_cache.pop(next(iter(propagator._builtin_time_env_cache)))
        return result

    density_mode = 0 if density is not None else 2
    if 2 in codes and density is None and not model:
        return None
    if density is None and model == "exponential":
        density_mode = 1
    density_values = [
        0.0 if density is None else float(density),
        float(env.get("exponential_reference_density_kg_m3", 1.225)),
        float(env.get("exponential_reference_altitude_km", 0.0)),
        float(env.get("exponential_scale_height_km", 8.5)),
        float(env.get("exponential_ceiling_altitude_km", 1000.0)),
        float(scalars[5]),
    ]
    # DE440 vectors already have the same resource/epoch guards as the
    # reference resolver. Keep other ephemeris modes on their original route.
    density_body_inputs = bool(
        model == "nrlmsise00"
        and body_mode == 1
        and callable(getattr(atmosphere_owner, "_nrlmsise00_sun_longitude_rad", None))
        and env.get("nrlmsise00_lst_hr") is None
        and hasattr(constructor, "supports_density_body_inputs")
        and constructor.supports_density_body_inputs()
    )

    density_frame_inputs = bool(
        density_body_inputs
        and density_frame is not None
        and hasattr(constructor, "supports_density_frame_inputs")
        and constructor.supports_density_frame_inputs()
    )

    def atmosphere(time, raw_state, coordinates, prepared_bodies=None, prepared_rotation=None):
        # Per-call scratch: no state-derived coordinates survive the callback.
        stage_env = dict(native_env)
        stage_env["_native_density_coordinates"] = coordinates
        if prepared_rotation is not None:
            stage_env["_native_density_rotation"] = np.asarray(prepared_rotation, dtype=float).reshape(3, 3)
        if prepared_bodies is not None:
            stage_env["sun_pos_eci_km"], stage_env["moon_pos_eci_km"] = prepared_bodies
        return float(density_from_model(model, np.asarray(raw_state, dtype=float)[:3], float(time), env=stage_env))

    body_options = {"density_body_inputs": True} if density_body_inputs else {}
    if str(env.get("srp_shadow_model", "")).lower() == "conical_ellipsoid" and 3 in codes:
        if not (hasattr(constructor, "supports_shadow_frame_inputs") and constructor.supports_shadow_frame_inputs()):
            return None
        body_options["shadow_frame_inputs"] = True
    if density_frame_inputs:
        body_options["density_frame_inputs"] = True
    if explicit is not None:
        history = env["nrlmsise00_ap_a"]
        history_snapshot = tuple(history)
        # Only the projection is independent of the spacecraft state.
        # K2 and K3 share it, but each gets its own longitude, solar time
        # and density. A single entry also covers K4 followed by K1.
        projection = None
        def solar(time, longitude, sun, rotation):
            nonlocal projection
            for module, name, owner in _NRL_OWNERS:
                if getattr(module, name) is not owner:
                    return None
            # An unchanged list of the original immutable scalars needs
            # no conversion. Recheck replaced items and arrays through
            # the ordinary type, shape and finite-value guards.
            if history is not history_snapshot and not (
                type(history) is list
                and len(history) == 7
                and all(map(is_, history, history_snapshot))
            ):
                live_history = _nrl_history_snapshot(history)
                if live_history is None or live_history != history_snapshot:
                    return None
            if explicit[1] is not None:
                return explicit[1]
            if projection is None or projection[0] != time or projection[1] != sun or projection[2] != rotation:
                rotated_sun = np.asarray(rotation, dtype=float).reshape(3, 3) @ np.asarray(sun, dtype=float).reshape(3)
                sun_longitude = math.atan2(float(rotated_sun[1]), float(rotated_sun[0]))
                projection = (time, sun, rotation, sun_longitude)
            else:
                sun_longitude = projection[3]
            return atmosphere_owner._nrlmsise00_local_solar_time_from_sun_longitude_hr(
                longitude,
                sun_longitude,
            )
        body_options["nrlmsise00_inputs"] = (explicit[0], explicit[1], solar)
    result = constructor(
        native,
        frames,
        codes,
        density_mode,
        density_values,
        str(env.get("geodetic_model", "")).lower() == "wgs84",
        atmosphere,
        bodies,
        body_mode,
        jd,
        env.get("jd_utc"),
        env.get("de440_tai_utc_s"),
        [] if pinned else paths,
        fallback,
        **body_options,
    )
    # Reject a snapshot assembled across a concurrent rewrite.
    if pinned:
        resources.bind()
    elif any(_resource_signature(path) != signature for path, signature in signatures.items()):
        return None
    if not cacheable:
        return result
    cache[key] = result
    while len(cache) > 8:
        cache.pop(next(iter(cache)))
    return result
