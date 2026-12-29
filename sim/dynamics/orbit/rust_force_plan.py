"""Stage adapter for the opt-in Rust ONP force plan.

Python retains configuration and resource policy. Persistent Rust contexts
assemble built-in stages; atmosphere and custom models retain their callbacks.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import fields
from datetime import datetime
from functools import partial
from pathlib import Path
from types import FunctionType

import numpy as np

from sim.aero.core import atmosphere_relative_velocity_eci_km_s
from sim.dynamics.orbit.atmosphere import _density_frame_clock, density_from_model
from sim.dynamics.orbit.de440_hpop import (
    _load_de440_light,
    _resolve_path,
    default_de440_coeff_path,
)
from sim.dynamics.orbit.environment import (
    EARTH_RADIUS_KM,
    EARTH_ROT_RATE_RAD_S,
    MOON_MU_KM3_S2,
    SUN_MU_KM3_S2,
    SUN_RADIUS_KM,
    srp_pressure_n_m2,
)
from sim.dynamics.orbit.epoch import (
    AU_KM,
    resolve_body_position_eci_km,
    resolve_sun_moon_positions,
    resolve_sun_position_eci_km,
    resolve_time_dependent_env,
)
from sim.dynamics.orbit.frames import (
    FRAME_MODEL_IAU76_80_EOP,
    FrameContext,
    PreparedFrameEvaluator,
    _load_nut80_table,
    frame_context_from_environment,
    normalize_frame_model,
)
from sim.dynamics.orbit.propagator import (
    OrbitPropagator,
    _current_harmonic_table,
    drag_plugin,
    j2_plugin,
    j3_plugin,
    j4_plugin,
    spherical_harmonics_plugin,
    srp_plugin,
    third_body_moon_plugin,
    third_body_sun_plugin,
)
from sim.dynamics.orbit.spherical_harmonics import SphericalHarmonicTerm
from sim.rust_environment_backend import (
    try_configure_environment_de440_body,
    try_create_environment_context,
    try_create_force_context,
)
from sim.utils.file_version import stage_versions, version_sha256

_FRAME_FIELDS = tuple(field.name for field in fields(FrameContext))
_SCALAR_TYPES = (str, bool, int, float, datetime)
_FLOAT64 = np.dtype(np.float64)
_INT64 = np.dtype(np.int64)
_FLOAT64_LABEL = str(_FLOAT64)
_INT64_LABEL = str(_INT64)

_STANDARD_HARMONIC_FIELDS = tuple(field.name for field in fields(SphericalHarmonicTerm)) == (
    "n", "m", "c_nm", "s_nm", "normalized",
)

_CODES = {
    spherical_harmonics_plugin: 1, drag_plugin: 2, srp_plugin: 3,
    third_body_sun_plugin: 4, third_body_moon_plugin: 5,
    j2_plugin: 6, j3_plugin: 7, j4_plugin: 8,
}


def force_codes(propagator, env):
    from sim import rust_environment_backend
    from sim.dynamics.orbit.rust_precision_force_plan import precision_code

    supports_precision_force_plan = getattr(rust_environment_backend, "supports_precision_force_plan", lambda: False)
    codes = []
    for plugin in propagator.plugins:
        # Ordinary Python functions have identity hash/equality. Never hash
        # arbitrary callable objects or ask them to compare with built-ins.
        if type(plugin) is FunctionType:
            builtin = _CODES.get(plugin)
        else:
            builtin = next((code for known, code in _CODES.items() if plugin is known), None)
        code = builtin if builtin is not None else precision_code(plugin)
        if code is None or (code > 8 and (env.get("_rust_precision_force_plan_disabled") or not supports_precision_force_plan())):
            return None
        codes.append(code)
    if 1 in codes and str(env.get("srp_shadow_model", "")).lower() == "conical_ellipsoid":
        context = frame_context_from_environment(env)
        if (context.model != normalize_frame_model(env.get("spherical_harmonics_frame_model", "simple"))
                or context.eop_path != env.get("spherical_harmonics_eop_path")):
            # The compact native stage has one shared Earth rotation. Distinct
            # gravity/shadow frames remain on the authoritative plugin route.
            return None
    return codes


def native_force_plan_codes(propagator, env):
    """Return native-plan force codes when the environment is representable.

    The compact native frame carries an optional ``jd_utc_start`` plus elapsed
    stage time.  A current-only ``jd_utc`` is intentionally kept on the
    authoritative Python callback route because deriving the start epoch in a
    plan would require binding the caller's stage clock into the immutable
    frame context.  This preserves the explicit-start optimized path while
    preventing a silent identity-frame substitution.
    """

    codes = force_codes(propagator, env)
    if codes is None:
        return None
    if 1 in codes and env.get("jd_utc_start") is None and env.get("jd_utc") is not None:
        return None
    return codes


def _unchanged_harmonics(terms, snapshot):
    # Check the actual scalar objects retained in the signature. This catches
    # edits to the list or its terms, including replacement of +0.0 by -0.0.
    if len(terms) != len(snapshot):
        return False
    for term, (_, scalars) in zip(terms, snapshot):
        if (type(term) is not SphericalHarmonicTerm
                or term.n is not scalars[0][1] or term.m is not scalars[1][1]
                or term.c_nm is not scalars[2][1] or term.s_nm is not scalars[3][1]
                or term.normalized is not scalars[4][1]):
            return False
    return True


# Slots 0..6 hold the seven flattened harmonic tables in _native_force_context.
# Limit ephemeris snapshots to four MiB per propagator, including both clocks.
_EPHEMERIS_TABLE_SLOTS = {
    "sun_ephemeris_time_s": 7, "sun_ephemeris_eci_km": 8,
    "moon_ephemeris_time_s": 9, "moon_ephemeris_eci_km": 10,
}
_NUTATION_COEFFICIENT_SLOT = 11
_NUTATION_TERM_SLOT = 12


def immutable_builtin_plan_signature(propagator, env: dict, ctx) -> tuple | None:
    """Bind speculative passive rows to all built-in numeric inputs.

    Arbitrary callables/objects are excluded from speculation. Mutable world
    truth and internal scratch caches are not read by these built-in forces;
    compiled harmonic coefficient content is bound separately.
    """
    codes = native_force_plan_codes(propagator, env)
    if codes is None:
        return None

    def frozen(value, key=None):
        if type(value) is SphericalHarmonicTerm:
            # Thousands of terms can be revisited at each passive sample.
            # Snapshot the loader's plain scalars directly, preserving field
            # order and names. Other inputs still need recursive freezing.
            if (
                _STANDARD_HARMONIC_FIELDS
                and type(value.n) is int and type(value.m) is int
                and type(value.c_nm) is float and type(value.s_nm) is float
                and type(value.normalized) is bool
            ):
                return ("SphericalHarmonicTerm", (
                    ("n", value.n), ("m", value.m), ("c_nm", value.c_nm),
                    ("s_nm", value.s_nm), ("normalized", value.normalized),
                ))
            return ("SphericalHarmonicTerm", tuple(
                (field.name, frozen(getattr(value, field.name)))
                for field in fields(SphericalHarmonicTerm)
            ))
        if type(value) is FrameContext:
            return ("FrameContext", tuple((name, frozen(getattr(value, name))) for name in _FRAME_FIELDS),
                    None if value.eop_path is None else _resource_signature(os.path.expanduser(value.eop_path)))
        if value is None or isinstance(value, _SCALAR_TYPES):
            return value
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            # Passive sample boundaries revisit the same histories. Retain
            # digests only under the exact byte guard used for force tables.
            if (type(propagator) is OrbitPropagator and type(value) is np.ndarray and type(key) is str
                    and key in _EPHEMERIS_TABLE_SLOTS and value.dtype is _FLOAT64
                    and value.flags.c_contiguous and value.nbytes <= 1024 * 1024):
                return _cached_table_signature(propagator, _EPHEMERIS_TABLE_SLOTS[key], value)
            return _table_signature(value)
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (tuple, list)):
            if (_STANDARD_HARMONIC_FIELDS and type(value) in (tuple, list) and value
                    and type(value[0]) is SphericalHarmonicTerm):
                cached = getattr(propagator, "_rust_term_snapshot", None)
                if cached is not None and _unchanged_harmonics(value, cached):
                    return cached
                snapshot = tuple(frozen(item) for item in value)
                if all(type(t) is SphericalHarmonicTerm and type(t.n) is int and type(t.m) is int
                       and type(t.c_nm) is float and type(t.s_nm) is float and type(t.normalized) is bool
                       for t in value):
                    propagator._rust_term_snapshot = snapshot
                return snapshot
            return tuple(frozen(item) for item in value)
        if isinstance(value, dict):
            return tuple(sorted((str(key), frozen(item)) for key, item in value.items()))
        raise ValueError("unsupported speculative environment value")

    try:
        values = tuple(sorted(
            (str(key), frozen(value, key)) for key, value in env.items()
            if not str(key).startswith("_") and key not in {"world_truth", "sim_t_s"}
        ))
        resources = tuple(sorted(
            (str(key), _resource_signature(os.path.expanduser(str(value))))
            for key, value in env.items() if str(key).endswith("_path") and value not in (None, "")
        ))
        harmonic = env.get("_compiled_spherical_harmonics_terms")
        harmonic_signature = None if harmonic is None else (
            harmonic.n_max, harmonic.m_max, harmonic.all_normalized,
            tuple(_table_signature(getattr(harmonic, name)) for name in (
                "c_nm", "s_nm", "legendre_diag_scale", "legendre_subdiag_scale",
                "legendre_recur_a", "legendre_recur_b", "legendre_recur_c",
            )),
        )
        return (
            id(propagator), str(propagator.numeric_backend), str(propagator.integrator), str(propagator.model),
            tuple(codes),
            tuple(frozen(getattr(plugin, f.name)) for plugin in propagator.plugins if hasattr(plugin, "__dataclass_fields__") for f in fields(plugin) if f.init),
            tuple((_table_signature(plugin._factors), _table_signature(plugin._coefficients)) for plugin in propagator.plugins if hasattr(plugin, "_coefficients")),
            float(ctx.mu_km3_s2), float(ctx.mass_kg), float(ctx.area_m2), float(ctx.cd), float(ctx.cr),
            values, resources, harmonic_signature,
        )
    except (AttributeError, TypeError, ValueError):
        return None


def _resource_signature(path) -> tuple:
    """Return a small invalidation key for a native copied resource."""
    try:
        from sim.utils.file_version import file_version

        version = file_version(path)
    except OSError:
        return (str(path), None)
    return (str(path), *version)


def _stage_resource_paths(env, de440_path):
    paths = {
        os.path.expanduser(str(value))
        for key, value in env.items()
        if str(key).endswith("eop_path") and value not in (None, "")
    }
    if de440_path is not None:
        paths.add(str(de440_path))
    return sorted(paths)


class HistoryResources:
    """Guard one synchronous history. Never put this object in a cached plan."""

    def __init__(self):
        self.grid = None
        self.fixed_grid = None
        self.versions = None
        self.files = {}
        self.bound = False
        self.weather = None
        self.spice = None

    def prepare(self, paths):
        if os.name != "posix" or not all(map(os.path.isabs, paths)):
            return
        versions = tuple(map(_resource_signature, paths))
        # Leave missing or unused files to the ordinary force-specific policy.
        if all(version[1] is not None for version in versions):
            self.versions = versions

    def bind(self):
        self.files.update((v[0], v[1:]) for v in self.versions)
        self.bound = True
        self.verify()

    def stages(self):
        # An ineligible nested call must not inherit an enclosing snapshot.
        scope = stage_versions(self.files if self.bound else None)
        return self.spice.stages(scope) if self.spice is not None else scope

    def verify(self):
        if self.weather is not None and self.weather.signature is not None:
            path, *version = self.weather.signature
            self.files[path] = tuple(version)
        if self.spice is not None:
            self.spice.verify()
        digests = []
        for path, version in self.files.items():
            if _resource_signature(path)[1:] != version:
                raise RuntimeError(f"ONP resource changed during native history: {path}")
            digests.append((path, version_sha256(path, version)))
        return tuple(sorted(digests))


def _table_signature(values) -> tuple:
    array = np.asarray(values)
    # The harmonic and nutation tables repeatedly use these exact native
    # dtypes. Avoid formatting the same dtype label on each call.
    dtype = array.dtype
    if dtype is _FLOAT64:
        label = _FLOAT64_LABEL
    elif dtype is _INT64:
        label = _INT64_LABEL
    else:
        label = str(dtype)
    return (array.shape, label, hashlib.sha256(array.tobytes()).hexdigest())


_TABLE_SIGNATURE_CACHE_MIN_BYTES = 4096


def _cached_table_signature(propagator, index, values, *, min_bytes=_TABLE_SIGNATURE_CACHE_MIN_BYTES) -> tuple:
    """Return an exact table signature with a cheap mutation guard.

    ``make_plan`` recreates flattened views of the same harmonic arrays for
    each mechanical interval.  Hashing those tables on every call was a
    measurable part of active coupled propagation.  Keep the previous bytes
    for each table slot and compare the current bytes exactly.  A changed
    shape, dtype, or any element rebuilds the digest and replaces the snapshot.
    The cache is bounded by the fixed number of tables and retains no array
    objects or data pointers.

    This is an invalidation optimization only.  It never treats object
    identity or an array length as proof that contents are unchanged.
    """
    array = np.asarray(values)
    if array.nbytes < min_bytes:
        return _table_signature(array)
    dtype = array.dtype
    label = _FLOAT64_LABEL if dtype is _FLOAT64 else _INT64_LABEL if dtype is _INT64 else str(dtype)
    cache = getattr(propagator, "_rust_table_signature_cache", None)
    if cache is None:
        cache = []
        propagator._rust_table_signature_cache = cache
    while len(cache) <= index:
        cache.append(None)
    entry = cache[index]
    matches = entry is not None and entry[0] == array.shape and entry[1] == label
    # An equal-length prefix comparison checks all bits of the live buffer,
    # including signed zeros and NaN payloads, without copying it on a hit.
    if (matches and (dtype is _FLOAT64 or dtype is _INT64) and array.flags.c_contiguous
            and len(entry[2]) == array.nbytes and entry[2].startswith(array)):
        return entry[3]
    try:
        raw = array.tobytes()
    except (TypeError, ValueError):
        return _table_signature(array)
    if matches and entry[2] == raw:
        return entry[3]
    signature = (array.shape, label, hashlib.sha256(raw).hexdigest())
    cache[index] = (array.shape, label, raw, signature)
    return signature


def _configure_native_environment_context(propagator, env: dict, *, need_de440: bool):
    """Create/reuse a native context while preserving Python resource policy."""
    coefficients, terms = _load_nut80_table()
    # Both fixed IAU-80 tables recur at every scalar interval. The 106x4
    # term table falls just below the general snapshot size threshold.
    coeff_signature = (
        _cached_table_signature(propagator, _NUTATION_COEFFICIENT_SLOT, coefficients, min_bytes=0),
        _cached_table_signature(propagator, _NUTATION_TERM_SLOT, terms, min_bytes=0),
    )
    coeff_path = None
    if need_de440:
        coeff_path_raw = env.get("de440_coeff_path")
        coeff_path = default_de440_coeff_path() if coeff_path_raw is None else _resolve_path(str(coeff_path_raw))
    de440_signature = _resource_signature(coeff_path) if coeff_path is not None and coeff_path.suffix.lower() == ".npz" else None
    key = (coeff_signature, de440_signature)
    cached = getattr(propagator, "_rust_environment_context_cache", None)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == key:
        return cached[1]
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] != key:
        # Prepared Sun/Moon rows are keyed by epoch and configuration.  A
        # rewritten DE440/EOP resource must invalidate those rows before the
        # newly configured native context is used.
        prepared = getattr(propagator, "_builtin_time_env_cache", None)
        if isinstance(prepared, dict):
            prepared.clear()
    context = try_create_environment_context(coefficients, terms)
    if context is None:
        return None
    if de440_signature is not None:
        light = _load_de440_light(str(coeff_path))
        bodies = light.get("body_set", light.get("bodies", ()))
        if not {"earthmoon", "moon", "sun"}.issubset(bodies):
            raise RuntimeError("OEL DE440 light file must include earthmoon, moon, and sun")
        for body_index, body in enumerate(("earthmoon", "moon", "sun")):
            starts = np.asarray(light.get(f"{body}_start_jd_tdb", light["row_start_jd_tdb"]), dtype=float)
            ends = np.asarray(light.get(f"{body}_end_jd_tdb", light["row_end_jd_tdb"]), dtype=float)
            coeff_count, segments, span_days = light["body_specs"][body]
            records = light["body_records"][body]
            try_configure_environment_de440_body(
                context,
                body_index,
                row_starts_jd_tdb=starts,
                row_ends_jd_tdb=ends,
                coeff_count=int(coeff_count),
                segments=int(segments),
                span_days=float(span_days),
                x_rows=np.asarray(records[2], dtype=float),
                y_rows=np.asarray(records[3], dtype=float),
                z_rows=np.asarray(records[4], dtype=float),
            )
    propagator._rust_environment_context_cache = (key, context)
    return context


def _native_force_context(propagator, codes, scalars, shadow, dims, tables, ctx=None):
    table_signature = tuple(_cached_table_signature(propagator, index, table) for index, table in enumerate(tables))
    from sim.dynamics.orbit.rust_precision_force_plan import precision_code, precision_signature, specifications
    precision_key = tuple(precision_signature(plugin, ctx) for plugin in propagator.plugins if precision_code(plugin) is not None) if ctx is not None else ()
    key = (precision_key, tuple(codes), tuple(float(value) for value in scalars), int(shadow), tuple(dims), table_signature)
    cached = getattr(propagator, "_rust_force_context_cache", None)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == key:
        return cached[1]
    kwargs = {"precision_specs": specifications(propagator.plugins, ctx)} if precision_key else {}
    context = try_create_force_context(codes, scalars, shadow, dims, tables, **kwargs)
    if context is not None:
        propagator._rust_force_context_cache = (key, context)
    return context


def _prepared_frame(propagator, env, model_key, path_key, native_context):
    # Look up standard scalar inputs before constructing and validating
    # another FrameContext. Resource freshness still belongs to refresh().
    inputs = dict(
        model=env.get(model_key, "simple"), jd_utc_start=env.get("jd_utc_start"),
        eop_path=env.get(path_key), eop_extrapolation=env.get("eop_extrapolation", "error") or "error",
        tt_minus_utc_s=69.184 if env.get("tt_minus_utc_s") is None else float(env["tt_minus_utc_s"]),
        dut1_s=env.get("dut1_s"), xp_arcsec=env.get("xp_arcsec"), yp_arcsec=env.get("yp_arcsec"),
        dat_s=env.get("dat_s"), ddpsi_rad=float(env.get("ddpsi_rad", 0.0) or 0.0),
        ddeps_rad=float(env.get("ddeps_rad", 0.0) or 0.0), source="rust_onp",
    )
    # Nonstandard values can have mutable conversions or comparison
    # operators. Validate and normalize those through the original owner.
    context = None
    if (type(inputs["model"]) is str and type(inputs["eop_extrapolation"]) is str
            and all(v is None or type(v) in (str, int, float) for v in inputs.values())):
        key = (tuple(inputs.values()), id(native_context))
    else:
        context = FrameContext(**inputs)
        key = (context, id(native_context))
    cache = getattr(propagator, "_rust_prepared_frame_cache", None)
    if cache is None:
        cache = {}
        propagator._rust_prepared_frame_cache = cache
    prepared = cache.get(key)
    if prepared is None:
        prepared = PreparedFrameEvaluator(context if context is not None else FrameContext(**inputs), native_context)
        cache[key] = prepared
        while len(cache) > 8:
            cache.pop(next(iter(cache)))
    return prepared


def _two_body_stage(_time, _state):
    # Compatibility callback for scalar steps and older wheels.
    return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 10


def history_options(callback, context):
    """Only bypass the original no-op. A wrapped stage must still run."""
    if callback is _two_body_stage and getattr(context, "SUPPORTS_TWO_BODY_HISTORY", False):
        return {"two_body": True}
    return {}


def make_plan(propagator, state, t_s, env, ctx, history=None):
    """Return immutable Rust plan inputs and an authoritative stage callback."""

    codes = native_force_plan_codes(propagator, env)
    if codes is None:
        raise ValueError("Rust force plan does not support the selected plugin/environment")
    if 1 in codes and _current_harmonic_table(env) is None:
        spherical_harmonics_plugin(t_s, np.asarray(state, dtype=float), env, ctx)
    harmonic = env.get("_compiled_spherical_harmonics_terms")
    if 1 in codes and (harmonic is None or not harmonic.all_normalized):
        raise ValueError("Rust harmonics require compiled, fully normalized terms")
    dims = (0, 0) if harmonic is None else (int(harmonic.n_max), int(harmonic.m_max))
    tables = [] if harmonic is None else [
        np.asarray(getattr(harmonic, key), dtype=float).ravel()
        for key in (
            "c_nm", "s_nm", "legendre_diag_scale", "legendre_subdiag_scale",
            "legendre_recur_a", "legendre_recur_b", "legendre_recur_c",
        )
    ]
    shadow_name = str(env.get("srp_shadow_model", "conical")).lower()
    shadow = 0 if shadow_name in ("none", "off", "disabled") else 1 if shadow_name in ("cylindrical", "cylinder") else 3 if shadow_name == "conical_ellipsoid" else 2
    omega_raw = env.get("drag_earth_rotation_rad_s")
    scalars = [
        float(ctx.mu_km3_s2),
        float(env.get("spherical_harmonics_reference_radius_km", EARTH_RADIUS_KM)),
        float(ctx.mass_kg),
        float(env.get("drag_coefficient", ctx.cd)),
        float(env.get("drag_area_m2", ctx.area_m2)),
        float(EARTH_ROT_RATE_RAD_S if omega_raw is None else omega_raw),
        float(env.get("srp_area_m2", ctx.area_m2)),
        float(ctx.cr),
        srp_pressure_n_m2(env),
        float(AU_KM), float(EARTH_RADIUS_KM), float(SUN_RADIUS_KM),
        float(SUN_MU_KM3_S2), float(MOON_MU_KM3_S2),
        float(env.get("spherical_harmonics_mu_km3_s2", ctx.mu_km3_s2)),
    ]
    if all(code in (6, 7, 8) for code in codes):
        # These ordered zonal forces have no stage environment dependencies.
        # Rust still evaluates all four state derivatives at every RK4 step.
        force_context = _native_force_context(propagator, codes, scalars, shadow, dims, tables, ctx)
        if not codes:
            return codes, scalars, shadow, dims, tables, _two_body_stage, force_context
        empty_stage = _two_body_stage(None, None)
        return codes, scalars, shadow, dims, tables, lambda _time, _state: empty_stage, force_context
    stage_env_cache = {}
    # Rust owns the repeated arithmetic only. Resource loading, EOP coverage,
    # ephemeris resolution, and custom callbacks remain authoritative in this
    # Python preparation closure.
    native_env = dict(env)
    native_env["_rust_numeric_backend"] = "rust"
    if history is not None and 2 in codes and any(
        key in env for key in ("nrlmsise00_sw_path", "msis_sw_path", "msis86_sw_path", "jacchia70_sw_path")
    ):
        from sim.dynamics.orbit.space_weather_data import _HistoryWeather

        history.weather = _HistoryWeather()
        native_env["_history_sw_table"] = history.weather
    ephemeris_mode = str(env.get("ephemeris_mode", "analytic_enhanced") or "analytic_enhanced").strip().lower()
    has_bodies = 3 in codes or 4 in codes or 5 in codes
    # Drag can need the Sun for local solar time even without radiation
    # or third-body gravity. A supplied Sun or fixed local time must not
    # introduce a dependency on a coefficient file.
    need_solar_time = (
        2 in codes and env.get("density_kg_m3") is None
        and str(env.get("atmosphere_model", "")).lower() == "nrlmsise00"
        and env.get("nrlmsise00_lst_hr") is None
        and not callable(env.get("ephemeris_callable"))
        and not any(key in env for key in ("sun_pos_eci_km", "sun_ephemeris_time_s", "sun_ephemeris_eci_km"))
    )
    # Without an absolute epoch the resolver uses fixed or supplied
    # vectors. Precision forces may supply a separate frame epoch.
    de440_mode = ephemeris_mode in {"de440", "hpop_de440", "de440_hpop"} and (
        "jd_utc_start" in env or "jd_utc" in env or any(code in (9, 11, 14) for code in codes)
    )
    tide_bodies = False
    # A drag-only solar projection uses the base context's metre-first
    # arithmetic. Do not replace that vector with a precision-only one.
    if history is not None and de440_mode and 11 in codes and not has_bodies and 2 not in codes:
        from sim.acceleration.settings import acceleration_enabled_from_mode
        from sim.dynamics.orbit.rust_precision_force_plan import needs_tide_bodies

        tide_bodies = acceleration_enabled_from_mode() and needs_tide_bodies(propagator.plugins, env)
    need_de440 = (has_bodies or need_solar_time or tide_bodies) and de440_mode
    if need_de440 and not need_solar_time and not tide_bodies:
        # Supplied histories and vectors outrank the DE440 fallback. Let the
        # stage resolver validate them and defer callable fallback to that
        # resolver, which can still load the file if a provider omits a body.
        def supplied(body):
            return any(f"{body}_{field}" in env for field in ("pos_eci_km", "ephemeris_time_s", "ephemeris_eci_km"))

        need_de440 = not callable(env.get("ephemeris_callable")) and (
            (any(code in (3, 4, 9, 11, 14) for code in codes) and not supplied("sun"))
            or (any(code in (5, 11) for code in codes) and not supplied("moon"))
        )
    need_native_frame = bool(
        (1 in codes and normalize_frame_model(env.get("spherical_harmonics_frame_model", "simple")) == FRAME_MODEL_IAU76_80_EOP)
        or (2 in codes and any(normalize_frame_model(model) == FRAME_MODEL_IAU76_80_EOP for model in (
            env.get("drag_frame_model", "simple"),
            env.get("density_frame_model", env.get("drag_frame_model", "simple")),
        )))
    )
    de440_path = None
    if need_de440:
        raw_path = env.get("de440_coeff_path")
        de440_path = default_de440_coeff_path() if raw_path is None else _resolve_path(str(raw_path))
    # Bracket native coefficient and frame construction, including the base
    # forces in a precision plan. Keep arbitrary Python providers live.
    if history is not None and not any(callable(v) for v in env.values()):
        if ephemeris_mode in {"spice", "spiceypy"} and env.get("spice_kernels") is not None:
            from sim.dynamics.orbit.spice import KernelHistory

            if KernelHistory.supports(env["spice_kernels"]):
                history.spice = KernelHistory(history.files, env["spice_kernels"])
                native_env["_kernel_history"] = history.spice
        history.prepare(_stage_resource_paths(env, de440_path))
    native_environment_context = _configure_native_environment_context(
        propagator, env, need_de440=need_de440,
    ) if (has_bodies or need_native_frame or need_de440) else None
    # Never send a frame-only context to the ephemeris resolver.
    if need_de440 and native_environment_context is not None:
        native_env["_rust_environment_context"] = native_environment_context
    harmonic_frame = _prepared_frame(
        propagator, env, "spherical_harmonics_frame_model", "spherical_harmonics_eop_path",
        native_environment_context,
    ) if 1 in codes else (PreparedFrameEvaluator(frame_context_from_environment(env), native_environment_context)
                         if shadow == 3 and 3 in codes else None)
    drag_frame = density_frame = None
    if 2 in codes:
        drag_frame = _prepared_frame(
            propagator, env, "drag_frame_model", "drag_eop_path", native_environment_context,
        )
        density_env = dict(env)
        if env.get("density_kg_m3") is None and str(env.get("atmosphere_model", "")).lower() != "exponential":
            # Only the density frame uses an atmosphere-specific epoch.
            _, density_env["jd_utc_start"] = _density_frame_clock(env, 0.0)
        density_env.setdefault("density_frame_model", env.get("drag_frame_model", "simple"))
        density_env.setdefault("density_eop_path", env.get("drag_eop_path"))
        density_frame = _prepared_frame(
            propagator, density_env, "density_frame_model", "density_eop_path", native_environment_context,
        )
        native_env["_prepared_density_frame"] = density_frame
    prepared_frames = set(frame for frame in (harmonic_frame, drag_frame, density_frame) if frame is not None)
    de440_signature = _resource_signature(de440_path) if de440_path is not None else None
    eop_paths = tuple(sorted({str(env[key]) for key in (
        "spherical_harmonics_eop_path", "drag_eop_path", "density_eop_path", "de440_eop_path", "eop_path",
    ) if env.get(key)}))
    eop_signature = tuple(_resource_signature(path) for path in eop_paths)
    force_context = _native_force_context(propagator, codes, scalars, shadow, dims, tables, ctx)
    # Caller-owned, bounded reuse of exact frame preparation. The aero owner
    # keys every frame input and EOP metadata; state values stay uncached.
    frame_cache = getattr(propagator, "_rust_atmosphere_frame_cache", None)
    if frame_cache is None:
        frame_cache = {}
        propagator._rust_atmosphere_frame_cache = frame_cache
    empty_stage = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 10

    def stage_inputs(stage_time, raw_state, *, _density_only=False):
        nonlocal native_environment_context, de440_signature, eop_signature
        for frame in prepared_frames:
            frame.refresh()
        current_eop_signature = tuple(_resource_signature(path) for path in eop_paths)
        if current_eop_signature != eop_signature:
            stage_env_cache.clear()
            propagator._builtin_time_env_cache.clear()
            eop_signature = current_eop_signature
        # A batch keeps native coefficients alive across steps, but a rewritten
        # or deleted ephemeris file must still invalidate prepared stage rows.
        if de440_path is not None:
            signature = _resource_signature(de440_path)
            if signature != de440_signature:
                native_environment_context = _configure_native_environment_context(
                    propagator, env, need_de440=True,
                )
                native_env["_rust_environment_context"] = native_environment_context
                stage_env_cache.clear()
                de440_signature = signature
        x = np.asarray(raw_state, dtype=float).reshape(6)
        if has_bodies:
            stage_env = stage_env_cache.get(stage_time)
            if stage_env is None:
                needs_sun_for_stage = any(code in (3, 4) for code in codes) or need_solar_time
                stage_env = resolve_time_dependent_env(
                    native_env,
                    float(stage_time),
                    cache_override=propagator._builtin_time_env_cache,
                    required_bodies=(
                        None if 5 in codes and needs_sun_for_stage
                        else "moon" if 5 in codes
                        else "sun"
                    ),
                )
                stage_env_cache[stage_time] = stage_env
                while len(stage_env_cache) > 8:
                    stage_env_cache.pop(next(iter(stage_env_cache)))
                while len(propagator._builtin_time_env_cache) > 8:
                    propagator._builtin_time_env_cache.pop(next(iter(propagator._builtin_time_env_cache)))
        else:
            stage_env = env
        result = empty_stage.copy()
        if harmonic_frame is not None:
            result[:9] = harmonic_frame.rotation(float(stage_time)).ravel().tolist()
        if 2 in codes:
            density = stage_env.get("density_kg_m3")
            if density is None:
                model = stage_env.get("atmosphere_model")
                if model in (None, ""):
                    raise ValueError("Drag requires an explicit atmosphere_model or density_kg_m3")
                density = density_from_model(str(model).lower(), x[:3], stage_time, env=native_env)
            if _density_only:
                return float(density)
            omega = stage_env.get("drag_earth_rotation_rad_s")
            v_rel = atmosphere_relative_velocity_eci_km_s(
                x[:3], x[3:], t_s=float(stage_time),
                earth_rotation_rad_s=float(EARTH_ROT_RATE_RAD_S if omega is None else omega),
                frame_model=str(stage_env.get("drag_frame_model", "simple")),
                jd_utc_start=stage_env.get("jd_utc_start"),
                eop_path=stage_env.get("drag_eop_path"),
                dut1_s=stage_env.get("dut1_s"),
                xp_arcsec=stage_env.get("xp_arcsec"),
                yp_arcsec=stage_env.get("yp_arcsec"),
                dat_s=stage_env.get("dat_s"),
                tt_minus_utc_s=stage_env.get("tt_minus_utc_s"),
                ddpsi_rad=float(stage_env.get("ddpsi_rad", 0.0) or 0.0),
                ddeps_rad=float(stage_env.get("ddeps_rad", 0.0) or 0.0),
                eop_extrapolation=str(stage_env.get("eop_extrapolation", "error") or "error"),
                _frame_cache=frame_cache,
                _numeric_backend="rust",
                _prepared_frame=drag_frame,
            )
            result[9] = float(density)
            result[10:13] = v_rel.tolist()
        # Precision forces reuse nonzero base rows as resolved ephemerides.
        # An unrequested static vector can still be superseded by a history.
        sun = stage_env.get("sun_pos_eci_km") if 3 in codes or 4 in codes else None
        moon = stage_env.get("moon_pos_eci_km") if 5 in codes else None
        if ((3 in codes or 4 in codes) and sun is None) or (5 in codes and moon is None):
            if 5 in codes and (3 in codes or 4 in codes):
                resolved_sun, resolved_moon = resolve_sun_moon_positions(stage_env, stage_time)
                sun = resolved_sun if sun is None else sun
                moon = resolved_moon if moon is None else moon
            elif 3 in codes or 4 in codes:
                sun = resolve_sun_position_eci_km(stage_env, stage_time)
            elif 5 in codes:
                moon = resolve_body_position_eci_km("moon", stage_env, stage_time)
        if sun is not None:
            result[13:16] = np.asarray(sun, dtype=float).reshape(3).tolist()
        if moon is not None:
            result[16:19] = np.asarray(moon, dtype=float).reshape(3).tolist()
        return result

    if 2 in codes and all(code in (2, 6, 7, 8) for code in codes) and normalize_frame_model(
        env.get("drag_frame_model", "simple")
    ) != FRAME_MODEL_IAU76_80_EOP:
        stage_inputs._simple_drag_density_callback = partial(stage_inputs, _density_only=True)
        stage_inputs._simple_drag_jd_utc_start = env.get("jd_utc_start")
    from sim.dynamics.orbit.rust_stage_context import try_native_stage_context
    try:
        native_stage = try_native_stage_context(
            propagator, codes, scalars, env, native_env, native_environment_context,
            harmonic_frame, drag_frame, density_frame, de440_path, stage_inputs, history, tide_bodies=tide_bodies,
        )
    except (TypeError, ValueError):
        # Unsupported snapshot metadata retains the reference adapter and its
        # force-specific validation, including unused atmosphere fields.
        native_stage = None
    if any(code > 8 for code in codes):
        from sim.dynamics.orbit.rust_precision_force_plan import wrap_stages
        # Precision-only body lookups can read DE440 through the Python
        # resolver even when the base native stage needs no ephemeris.
        # Bind the file to the immutable table without forcing a base lookup.
        immutable_resources = None
        if (native_stage is not None and 2 not in codes
                and (history is None or history.spice is None)
                and env.get("_precision_immutable_sampled", False)):
            table_path = de440_path
            sun_missing = "sun_pos_eci_km" not in env and "sun_ephemeris_time_s" not in env
            moon_missing = "moon_pos_eci_km" not in env and "moon_ephemeris_time_s" not in env
            if table_path is None and de440_mode and (
                (sun_missing and any(code in (9, 11, 14) for code in codes)) or (moon_missing and 11 in codes)
            ):
                raw_path = env.get("de440_coeff_path")
                table_path = default_de440_coeff_path() if raw_path is None else _resolve_path(str(raw_path))
            immutable_resources = eop_paths + ((str(table_path),) if table_path else ())
        return codes, scalars, shadow, dims, tables, wrap_stages(
            native_stage if native_stage is not None else stage_inputs, propagator.plugins,
            native_env if history is not None and history.spice is not None else env, ctx,
            tide_bodies=tide_bodies and native_stage is not None,
            history=history if history is not None and history.bound else None,
            immutable_resources=immutable_resources,
        ), force_context
    return codes, scalars, shadow, dims, tables, native_stage if native_stage is not None else stage_inputs, force_context
