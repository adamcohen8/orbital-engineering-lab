"""Resource-bound native assembly for built-in ONP integration stages.

Configuration and resource loading use the existing Python owners. Native
contexts assemble numeric stages; Python atmosphere/custom ephemeris owners
remain callbacks. Standalone stages retain live resource invalidation.
"""

from __future__ import annotations

import marshal
import math
import os
from contextvars import ContextVar
from pathlib import Path
from threading import Lock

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
_geometry_provider = ContextVar("onp_geometry_provider", default=None)

# The campaign provider has its own lifetime and memory limit. A serial
# fixed-step history may reuse one immutable geometry table across newly
# constructed propagators. Never retain a propagator, driver or callback.
_last_geometry = None
_geometry_lock = Lock()


def _local_geometry(signature, prepare):
    global _last_geometry
    # Compare exact float bits (including signed zeros), even inside frame
    # tuples. Binary format 2 encodes doubles without rounding or alias
    # tracking. These process-local keys are never deserialized.
    try:
        key = marshal.dumps(signature, 2)
    except (TypeError, ValueError, OverflowError):
        return None
    if len(key) > 65536:
        return None
    with _geometry_lock:
        if _last_geometry is not None and _last_geometry[0] == key:
            return _last_geometry[1]
    # Never hold a lock while invoking a live owner.
    payload = prepare()
    if payload is not None:
        with _geometry_lock:
            _last_geometry = (key, payload)
    return payload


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


_EXPECTED_NRL = tuple(owner for _, _, owner in _NRL_OWNERS)


def _nrl_owners_current(expected=_EXPECTED_NRL):
    # Direct module attributes let CPython specialize these live identity
    # checks. Keep the order and short circuit on the first replaced owner.
    return (
        len(expected) == 17
        and _atmosphere.density_from_model is expected[0]
        and _atmosphere.density_nrlmsise00 is expected[1]
        and _atmosphere._datetime_from_env_t_s is expected[2]
        and _atmosphere._nrlmsise00_local_solar_time_hr is expected[3]
        and _atmosphere._nrlmsise00_local_solar_time_from_sun_longitude_hr is expected[4]
        and _atmosphere._nrlmsise00_sun_longitude_rad is expected[5]
        and _atmosphere.resolve_sun_position_eci_km is expected[6]
        and _atmosphere._nrlmsise00_backend is expected[7]
        and _epoch.julian_date_to_datetime is expected[8]
        and _atmosphere.julian_date_to_datetime is expected[9]
        and _nrl._day_of_year is expected[10]
        and np.round is expected[11]
        and np.floor is expected[12]
        and _nrl.nrlmsise00_density is expected[13]
        and _nrl._solar_geomagnetic_inputs is expected[14]
        and _nrl._native_density_kernel is expected[15]
        and _nrl._native_low_altitude_density_kernel is expected[16]
    )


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
    if not _nrl_owners_current():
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
    resources=None, *, tide_bodies=False,
):
    from sim.dynamics.orbit import atmosphere as atmosphere_owner

    density_from_model = atmosphere_owner.density_from_model
    from sim.dynamics.orbit.epoch import (
        active_epoch_eop_paths,
        resolve_body_position_eci_km,
        resolve_sun_moon_positions,
        resolve_sun_position_eci_km,
        resolve_time_dependent_env,
    )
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
            # Native mode 4 fixes the Sun on +X. A supplied direction
            # needs the same one-AU fallback as the Python force owner. A
            # Moon-only stage should not publish an unused fixed Sun row.
            if (
                any(code in (3, 4) for code in codes)
                and "sun_dir_eci" not in env
                and "sun_dir_eci_unit" not in env
            ):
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
    # The compact frame ABI advances every rotation by stage time.
    # A fixed current JD needs the adapter's zero-offset density rotation.
    if 2 in codes and density is None and jd is None and env.get("jd_utc") is not None and model != "exponential":
        return None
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

    body_path = env.get("de440_eop_path") or env.get("spherical_harmonics_eop_path") or env.get("drag_eop_path")
    clock = None
    clock_version = None
    if body_mode == 1 and not body_path and env.get("de440_tai_utc_s") is None:
        # With no supplied offset or EOP, the offset can change across
        # arbitrary (including backward) stage queries. Use the same clock
        # as the reference resolver and bind shared rows to its leap table.
        from sim.dynamics.orbit.de440_hpop import _de440_tai_minus_utc
        from sim.dynamics.orbit.frame_time import _leap_table

        if not getattr(constructor, "supports_de440_clock", lambda: False)():
            if pinned:
                resources.bind()
            return None
        clock = _de440_tai_minus_utc
        clock_version = _leap_table().sha256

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
        # Most live environment fields are simple scalars. Keep the same
        # sorted snapshot and recursively freeze all compound values.
        fields = [
            (str(name), value if type(value) in (float, str, int, bool) else frozen(value))
            for name, value in env.items()
            if not str(name).startswith("_")
            and name not in {"world_truth", "sim_t_s", "object_id", "spherical_harmonics_terms"}
        ]
        fields.sort()
        key = (
            tuple(codes),
            float(scalars[5]),
            id(native),
            tuple(signatures.items()),
            pinned,
            explicit is not None,
            tide_bodies,
            clock_version,
            tuple(fields),
        )
    except TypeError:
        return None
    cache = getattr(propagator, "_rust_stage_context_cache", None)
    if cache is None:
        cache = propagator._rust_stage_context_cache = {}
    # A lazy SW-All loader belongs to one history. Its captured table must
    # never escape through the propagator's persistent stage cache.
    cacheable = "_history_sw_table" not in native_env and "_kernel_history" not in native_env
    provider = _geometry_provider.get()
    grid = resources.grid if pinned else None
    if (provider is None and pinned and cacheable and explicit is not None and de440
            and hasattr(constructor, "_geometry_capacity")):
        schedule = getattr(resources, "fixed_grid", None)
        if schedule and 0 < schedule[2] <= constructor._geometry_capacity():
            grid = schedule
            provider = _local_geometry
    share = (provider is not None and pinned and grid and cacheable
             and hasattr(constructor, "_geometry_bytes")
             and (2 not in codes or explicit is not None)
             and (body_mode == 1 or (1 in codes and not any(c in codes for c in (3, 4, 5)))))
    # Never install schedule data into a previously published context.
    if share:
        cacheable = False
    if cacheable:
        # Native callbacks retain the objects in the shallow native_env copy.
        # Equal snapshots from different mutable owners are not interchangeable.
        # Keep these process-local identities out of shared geometry signatures.
        owners = tuple(sorted(
            (str(name), id(value)) for name, value in env.items()
            if isinstance(value, (np.ndarray, list, tuple, dict))
            and not str(name).startswith("_")
            and name not in {"world_truth", "sim_t_s", "object_id", "spherical_harmonics_terms"}
        ))
        key = (key, owners)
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
    body_context = FrameContext(
        model=FRAME_MODEL_IAU76_80_EOP,
        jd_utc_start=jd if jd is not None else env.get("jd_utc"),
        eop_path=body_path if body_mode == 1 else None,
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
    precision_body_inputs = False

    def bodies(time):
        needs_moon = 5 in codes or precision_body_inputs
        needs_sun = any(code in (3, 4) for code in codes) or density_body_inputs or precision_body_inputs
        required_bodies = (
            None if needs_sun and needs_moon
            else "moon" if needs_moon
            else "sun" if needs_sun
            else ()
        )
        resolved = resolve_time_dependent_env(
            native_env,
            float(time),
            cache_override=propagator._builtin_time_env_cache,
            required_bodies=required_bodies,
        )
        if needs_sun and needs_moon:
            values = resolve_sun_moon_positions(resolved, float(time))
        elif needs_sun:
            values = (resolve_sun_position_eci_km(resolved, float(time)), np.zeros(3))
        elif needs_moon:
            values = (np.zeros(3), resolve_body_position_eci_km("moon", resolved, float(time)))
        else:
            values = (np.zeros(3), np.zeros(3))
        result = tuple(np.asarray(value, dtype=float).tolist() for value in values)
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
        2 in codes
        and model == "nrlmsise00"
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
    if clock is not None:
        body_options["de440_clock"] = clock
    if tide_bodies and de440 and pinned and hasattr(constructor, "_geometry_bytes"):
        precision_body_inputs = True
        body_options["precision_body_inputs"] = True
    if str(env.get("srp_shadow_model", "")).lower() == "conical_ellipsoid" and 3 in codes:
        if not (hasattr(constructor, "supports_shadow_frame_inputs") and constructor.supports_shadow_frame_inputs()):
            return None
        body_options["shadow_frame_inputs"] = True
    if density_frame_inputs:
        body_options["density_frame_inputs"] = True
    if explicit is not None:
        history = env["nrlmsise00_ap_a"]
        history_snapshot = tuple(history)

        def current():
            if not _nrl_owners_current():
                return False
            # An unchanged list of the original immutable scalars needs
            # no conversion. Recheck replaced items and arrays through
            # the ordinary type, shape and finite-value guards.
            if history is not history_snapshot and not (
                type(history) is list
                and len(history) == 7
                and history[0] is history_snapshot[0]
                and history[1] is history_snapshot[1]
                and history[2] is history_snapshot[2]
                and history[3] is history_snapshot[3]
                and history[4] is history_snapshot[4]
                and history[5] is history_snapshot[5]
                and history[6] is history_snapshot[6]
            ):
                live_history = _nrl_history_snapshot(history)
                if live_history is None or live_history != history_snapshot:
                    return False
            return True

        def project(packed=None):
            if packed is None:
                return current()
            if not current():
                return None
            geometry = np.frombuffer(packed, dtype=np.float64, count=12)
            rotated = geometry[:9].reshape(3, 3) @ geometry[9:]
            return math.atan2(float(rotated[1]), float(rotated[0]))

        def project_batch(packed):
            if not current():
                return None
            rows = np.frombuffer(packed, dtype=np.float64).reshape(-1, 12)
            rotations = rows[:, :9].reshape(-1, 3, 3)
            sun = rows[:, 9:, None]
            rotated = (rotations @ sun)[:, :, 0]
            values = np.fromiter(map(math.atan2, rotated[:, 1], rotated[:, 0]), float, len(rows))
            first = project(packed)
            if first is None or values[0].tobytes() != np.float64(first).tobytes():
                return None
            return values.tobytes()

        # Older wheels own neither projection caching nor the arithmetic tail.
        projection = None

        def solar(time, longitude, sun, rotation):
            nonlocal projection
            if not current():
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

        native_solar = hasattr(constructor, "supports_native_solar_time") and constructor.supports_native_solar_time()
        if native_solar:
            body_options["native_solar_time"] = True
        body_options["nrlmsise00_inputs"] = (explicit[0], explicit[1], project if native_solar else solar)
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
    if share:
        # Cross-process identity uses content and version, never an object id.
        # Frame tables are pinned by their paths and digests.
        frame_key = tuple((mode, epoch, values, path) for mode, epoch, values, _, path in frames)
        native_key = (getattr(propagator, "_rust_environment_context_cache", None) or (None,))[0]
        if provider is _local_geometry and (
            native_key is None or any(path and path not in resources.files for *_, path in frames)
        ):
            return result
        signature = ("onp-geometry-v1", grid, key[:2], key[3:], frame_key,
                     native_key, resources.verify())

        def prepare():
            try:
                if provider is _local_geometry:
                    return result._geometry_bytes(*grid, project_batch=project_batch)
                return result._geometry_bytes(*grid)
            except (ValueError, OverflowError):
                # Let live stages report gaps in coverage in caller order.
                return None

        payload = provider(signature, prepare)
        if payload is not None:
            result._bind_geometry(*grid[:2], payload)
    if not cacheable:
        return result
    cache[key] = result
    while len(cache) > 8:
        cache.pop(next(iter(cache)))
    return result
