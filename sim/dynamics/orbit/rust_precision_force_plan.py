"""Precision force descriptors and exact stage metadata for the native ONP plan.

Frame/resource policy stays with the existing Python owners. Rust evaluates
spacecraft-dependent acceleration using the same authoritative force kernels.
"""
from __future__ import annotations

import math
import os
from dataclasses import fields
from functools import lru_cache
from pathlib import Path

import numpy as np

from sim.dynamics.orbit import frames as frame_ops
from sim.dynamics.orbit.earth_planets import EarthPlanets
from sim.dynamics.orbit.environment import MOON_MU_KM3_S2, SUN_MU_KM3_S2
from sim.dynamics.orbit.epoch import resolve_sun_moon_positions, resolve_sun_position_eci_km
from sim.dynamics.orbit.frames import FrameContext, _eci_to_ecef_rotation_at, eci_to_ecef_rotation_context
from sim.pro_perturbations.earth_radiation import REFERENCE_JD_UTC, EarthRadiationPressure, _quadrature
from sim.pro_perturbations.ecom import ECOM2Radiation
from sim.pro_perturbations.empirical import EmpiricalRICAcceleration
from sim.pro_perturbations.ocean_tides import OceanTides
from sim.pro_perturbations.schwarzschild import SchwarzschildAcceleration
from sim.pro_perturbations.solid_earth_tides import SolidEarthTides
from sim.utils.file_version import stage_file_version, version_sha256

_CLASSES = {
    EarthRadiationPressure: 9,
    SchwarzschildAcceleration: 10,
    SolidEarthTides: 11,
    OceanTides: 12,
    EmpiricalRICAcceleration: 13,
    ECOM2Radiation: 14,
    EarthPlanets: 15,
}
_TIME_OWNERS = (FrameContext.at, eci_to_ecef_rotation_context, resolve_sun_moon_positions)


@lru_cache(maxsize=131072)
def _prepared_frame(context, time, resource, at_owner, rotation_owner):
    """Only immutable, state-independent frame rows; bind resources and hooks.

    Repeated OD integrations revisit identical epochs. Force coefficients and
    spacecraft state never enter this cache. The bound limits retained memory.
    """
    frame = at_owner(context, time)
    if type(context) is FrameContext and at_owner is _TIME_OWNERS[0] and rotation_owner is _TIME_OWNERS[1]:
        rotation = _eci_to_ecef_rotation_at(time, frame)
    else:
        rotation = rotation_owner(time, frame)
    rotation.setflags(write=False)
    return frame, rotation


def precision_code(plugin):
    """Exact types only: subclasses retain their Python call contract."""
    code = _CLASSES.get(type(plugin))
    if code == 15:
        from sim.rust_orbit_backend import _extension
        if getattr(_extension(), "ONP_EARTH_PLANETS_VERSION", 0) != 1:
            raise ValueError("third_body_planets requires a matching native wheel")
        return code
    if code == 14:
        from sim.rust_orbit_backend import _extension
        return code if getattr(_extension(), "ONP_ECOM2_VERSION", 0) == 1 else None
    if code == 13:
        from sim.rust_orbit_backend import _extension
        if plugin.angular_frequency_rad_s and getattr(_extension(), "ONP_EMPIRICAL_RIC_HARMONIC_VERSION", 0)!=1:
            return None
        return code if getattr(_extension(), "ONP_EMPIRICAL_RIC_VERSION", 0) == 1 else None
    if code is not None and (code == 10 or type(plugin.frames) is FrameContext):
        return code
    return None


def precision_signature(plugin, ctx):
    code = precision_code(plugin)
    settings = tuple((f.name, getattr(plugin, f.name)) for f in fields(plugin) if f.init)
    tables = () if code != 12 else (id(plugin._factors), id(plugin._coefficients), plugin.coefficient_sha256)
    return code, settings, tables, float(ctx.area_m2)


def specifications(plugins, ctx):
    rows = []
    for plugin in plugins:
        code = precision_code(plugin)
        if code == 9:
            area = ctx.area_m2 if plugin.area_m2 is None else plugin.area_m2
            rows.append((code, [float(area), float(plugin.albedo), float(plugin.infrared)],
                         [array.ravel().tolist() for array in _quadrature(plugin.quadrature_order)]))
        elif code == 15:
            rows.append(plugin.specification())
        elif code == 14:
            rows.append((code, list(plugin.coefficients_km_s2), []))
        elif code == 13:
            values=list(plugin.coefficients_km_s2)
            if plugin.angular_frequency_rad_s:
                values.extend([*plugin.cosine_km_s2,*plugin.sine_km_s2,plugin.angular_frequency_rad_s,plugin.reference_time_s])
            rows.append((code,values,[]))
        elif code == 10:
            rows.append((code, [], []))
        elif code == 11:
            rows.append((code, [float(plugin.tide_system == "zero_tide"), float(plugin.pole_tide), SUN_MU_KM3_S2, MOON_MU_KM3_S2], []))
        elif code == 12:
            rows.append((code, [float(plugin.degree), float(plugin.pole_tide)],
                         [plugin._factors.ravel().tolist(), plugin._coefficients.ravel().tolist()]))
    return rows


def needs_tide_bodies(plugins, env):
    """Admit the built-in DE440 owner only at the base plan's epoch."""
    if (resolve_sun_moon_positions is not _TIME_OWNERS[2]
            or resolve_sun_moon_positions.__module__ != "sim.dynamics.orbit.epoch"
            or env.get("jd_utc_start") is None
            or any(callable(value) for value in env.values())
            or any(key in env for key in (
                "sun_pos_eci_km", "moon_pos_eci_km", "sun_ephemeris_time_s",
                "moon_ephemeris_time_s", "sun_ephemeris_eci_km", "moon_ephemeris_eci_km",
            ))):
        return False
    return any(type(p) is SolidEarthTides and p.frames.jd_utc_start == env["jd_utc_start"] for p in plugins)


@lru_cache(maxsize=256)
def _tide_frames(frame, epochs, version):
    """Retain state-independent Earth frames, at most 32 MiB of packed numbers.

    The byte key includes every clock bit. A replaced EOP table, including
    a rewrite at the same path, cannot reuse a previous version's frames.
    No ephemerides, forces or spacecraft data are retained.
    """
    times = np.frombuffer(epochs, dtype=np.float64)
    values = frame_ops._eop_rotation_batch(frame, times)
    if values is None:
        return None
    rotation, jd_tt, jd_ut1, xp, yp, tt = values
    return np.column_stack((rotation.reshape(-1, 9), jd_tt, jd_ut1, xp, yp, tt)).tobytes()


def _tide_block(inputs, frame, radius, solid):
    bodies = np.frombuffer(inputs, dtype=np.float64).reshape(-1, 7)
    times = bodies[:, 0]
    version = stage_file_version(os.path.expanduser(frame.eop_path))
    packed = _tide_frames(frame, times.tobytes(), version)
    if packed is None:
        return None
    values = np.frombuffer(packed, dtype=np.float64).reshape(-1, 14)
    rotation = values[:, :9].reshape(-1, 3, 3)
    # Every column is assigned below.  Avoid zero-filling the 21-column
    # staging array for each 1024-row tide block while keeping the same byte
    # layout and arithmetic.
    rows = np.empty((len(times), 21))
    rows[:, :9] = rotation.reshape(-1, 9)
    if solid:
        rows[:, 9:12] = (rotation @ bodies[:, 1:4, None])[:, :, 0]
        rows[:, 12:15] = (rotation @ bodies[:, 4:7, None])[:, :, 0]
    else:
        rows[:, 9:15] = 0.0
    rows[:, 15:19] = values[:, 9:13]
    rows[:, 19] = (frame.jd_utc_start - REFERENCE_JD_UTC) * 86400 + times + values[:, 13] - 52.184
    rows[:, 20] = radius
    return rows.tobytes()


def wrap_stages(base, plugins, env, ctx, *, immutable_resources=None, history=None, tide_bodies=False):
    selected = [plugin for plugin in plugins if precision_code(plugin) is not None]
    planets = [p for p in selected if type(p) is EarthPlanets]
    if planets:
        if len(planets)!=1 or selected[-1] is not planets[0]:
            raise ValueError("EarthPlanets must be the last precision force and appear once")
        planets[0].check_environment(env)
        from sim.rust_orbit_backend import _extension
        selected[-1].resources(history)
        if len(selected) > 1:
            base = wrap_stages(base, [p for p in plugins if type(p) is not EarthPlanets], env, ctx,
                               history=history, tide_bodies=tide_bodies)
        elif len(plugins) == 1:
            base = None
        return _extension().ONPPlanetStages(base)
    empty = np.eye(3).ravel().tolist() + [0.0] * 11 + [6378.137]
    # Ocean coefficients are owned by the plugin. Reject a file that no longer
    # matches the loaded array instead of labelling the old data with a new hash.
    if history is not None:
        from sim.utils.file_version import file_version

        for plugin in selected:
            if precision_code(plugin) == 12:
                path = os.path.join(os.getcwd(), plugin.coeff_path)
                version = file_version(path)
                if version_sha256(path, version) != plugin.coefficient_sha256:
                    raise RuntimeError(f"Ocean tide coefficients changed; rebuild the force model: {path}")
                history.files[path] = version
    # Only exact time-dependent frames are cached. Every state is evaluated.
    cache = {}
    # Keep just the previous precision suffix. K2/K3 and K4/next K1
    # often share it, even when their density and relative velocity differ.
    reusable = (
        history is not None and history.spice is None
        and getattr(base, "native_preparation", False)
        and all(precision_code(p) in (10, 11, 12) for p in selected)
        and all(not getattr(p, "frames", None) or not p.frames.eop_path
                or os.path.expanduser(p.frames.eop_path) in history.files for p in selected)
        and (FrameContext.at, eci_to_ecef_rotation_context, resolve_sun_moon_positions) == _TIME_OWNERS
    )
    previous = None

    def prepare_frame(frames, time):
        resource = None
        if frames.eop_path:
            path = os.path.expanduser(frames.eop_path)
            try:
                resource = stage_file_version(path)
            except OSError:
                resource = (path, None)
        key = (frames, float(time), resource)
        prepared = cache.get(key)
        if prepared is None:
            prepared = _prepared_frame(frames, float(time), resource,
                FrameContext.at, eci_to_ecef_rotation_context)
            cache[key] = prepared
            while len(cache) > 8:
                cache.pop(next(iter(cache)))
        return prepared

    def precision_row(frame, rotation, time, sun, moon):
        jd = frame.jd_utc_start + float(time) / 86400
        elapsed = (frame.jd_utc_start - REFERENCE_JD_UTC) * 86400 + float(time) + frame.tt_minus_utc_s - 52.184
        return rotation.ravel().tolist() + sun.tolist() + moon.tolist() + [
            jd + frame.tt_minus_utc_s / 86400, jd + (frame.dut1_s or 0.0) / 86400,
            float(frame.xp_arcsec or 0.0), float(frame.yp_arcsec or 0.0), elapsed,
            float(env.get("spherical_harmonics_reference_radius_km", 6378.137)),
        ]

    def assemble(time, result):
        nonlocal previous
        if reusable and previous is not None and previous[0] == time and time != 0.:
            if tide_bodies:
                result[13:19] = [0.] * 6
            result.extend(previous[1])
            return result
        eligible = reusable
        for plugin in selected:
            code = precision_code(plugin)
            if code == 14:
                row = list(empty)
                sun = result[13:16]
                if not any(sun):
                    sun = resolve_sun_position_eci_km(env, time)
                row[9:12] = list(sun)
                result.extend(row)
                continue
            if code in (10, 13):
                row=list(empty)
                if code == 13:
                    row[19] = float(time)
                result.extend(row)
                continue
            if code == 9:
                area = ctx.area_m2 if plugin.area_m2 is None else plugin.area_m2
                if not all(math.isfinite(v) for v in (area, ctx.cr, ctx.mass_kg)) or area < 0 or ctx.cr < 0 or ctx.mass_kg <= 0:
                    raise ValueError("Earth radiation requires positive mass and nonnegative finite area/Cr.")
                # Immutable rows may be reused after the fitted response moves
                # away from zero. Their geometry must not depend on that value.
                if (area == 0 or ctx.cr == 0) and immutable_resources is None:
                    result.extend(empty)
                    continue
            frame, rotation = prepare_frame(plugin.frames, time)
            sun = moon = np.zeros(3)
            if code == 9:
                if (frame.jd_utc_start == env.get("jd_utc_start")
                        and any(result[13:16])):
                    # The shared base stage already evaluated this exact Sun
                    # ephemeris. Earth radiation has no Moon dependency.
                    sun = np.asarray(result[13:16])
                else:
                    eligible = False
                    sun = resolve_sun_position_eci_km(
                        dict(env, jd_utc_start=frame.jd_utc_start, _rust_numeric_backend="rust"), time
                    )
                sun = rotation @ sun
            elif code == 11:
                if (frame.jd_utc_start == env.get("jd_utc_start")
                        and any(result[13:16]) and any(result[16:19])):
                    # The shared base stage already evaluated these exact
                    # ephemerides at this epoch. Preserve separate-frame
                    # epochs and missing-body cases on the reference owner.
                    sun, moon = np.asarray(result[13:16]), np.asarray(result[16:19])
                else:
                    eligible = False
                    sun, moon = resolve_sun_moon_positions(dict(env, jd_utc_start=frame.jd_utc_start, _rust_numeric_backend="rust"), time)
                sun, moon = rotation @ sun, rotation @ moon
            result.extend(precision_row(frame, rotation, time, sun, moon))
        if eligible:
            previous = time, result[19:]
        if tide_bodies:
            # Preserve the zero base columns when only precision forces use them.
            result[13:19] = [0.] * 6
        return result

    # A common tide frame can feed one native assembly for all ordered rows.
    # Keep the sampled-table contract and custom ephemeris providers separate.
    #
    # Active RK4 callers have live resources. Admit only canonical owners,
    # and require a wheel that can refresh geometry at *both* midpoints.
    live = (
        history is None and getattr(base, "native_preparation", False)
        and all(precision_code(p) in (10, 11, 12) for p in selected)
        and (FrameContext.at, eci_to_ecef_rotation_context, resolve_sun_moon_positions) == _TIME_OWNERS
    )
    if (reusable or live) and immutable_resources is None:
        from sim.rust_orbit_backend import _extension

        native = getattr(_extension(), "ONPStageContext", None)
        codes = [precision_code(p) for p in selected]
        frames = [p.frames for p in selected if hasattr(p, "frames")]
        if (type(base) is native and hasattr(native, "_with_tides") and frames
                and all(f == frames[0] for f in frames)
                and frames[0].jd_utc_start == env.get("jd_utc_start")
                and not any(callable(value) for value in env.values())):
            solid = 11 in codes

            def geometry(time, bodies):
                frame, rotation = prepare_frame(frames[0], time)
                sun = moon = np.zeros(3)
                if solid:
                    # Retain NumPy's projection order on every BLAS backend.
                    sun = rotation @ np.asarray(bodies[:3])
                    moon = rotation @ np.asarray(bodies[3:])
                return precision_row(frame, rotation, time, sun, moon)

            packed = base._with_tides(codes, geometry, assemble, empty, tide_bodies)
            if packed is not None and live:
                if hasattr(packed, "_use_live_geometry"):
                    packed._use_live_geometry()
                    return packed
            elif packed is not None:
                grid = getattr(history, "fixed_grid", None)
                frame = frames[0]
                if (grid and hasattr(packed, "_set_tide_batch") and frame.eop_path
                        and frame.model == frame_ops.FRAME_MODEL_IAU76_80_EOP):
                    radius = float(env.get("spherical_harmonics_reference_radius_km", 6378.137))

                    def prepare_block(inputs):
                        block = _tide_block(inputs, frame, radius, solid)
                        if block is None:
                            return None
                        # Check the backend's reduction and matrix-product
                        # conventions against an ordinary scalar evaluation.
                        first = np.frombuffer(inputs, dtype=np.float64, count=7)
                        check = geometry(float(first[0]), first[1:])
                        if not block.startswith(np.asarray(check, dtype=np.float64).tobytes()):
                            return None
                        return block

                    packed._set_tide_batch(*grid, prepare_block)
                return packed

    def stage(time, state):
        return assemble(time, list(base(time, state)))

    # Ordinary per-state callbacks never build an immutable table. Avoid
    # resolving source paths on every such step.
    if immutable_resources is None:
        return stage

    # Only canonical, native, time-only input owners qualify. Custom hooks and
    # atmosphere retain ordinary per-state callback semantics and call order.
    current=(FrameContext.at,eci_to_ecef_rotation_context,resolve_sun_moon_positions)
    canonical=all(a is b and Path(a.__code__.co_filename).resolve().parent == Path(__file__).resolve().parent
                  for a,b in zip(current,_TIME_OWNERS,strict=True))
    if canonical and all(precision_code(p) in {9,10,11,12,13,14} for p in selected):
        resources=tuple(sorted(set(immutable_resources) | {os.path.expanduser(p.frames.eop_path)
            for p in selected if hasattr(p,"frames") and p.frames.eop_path}
            | {str(p.coeff_path) for p in selected if precision_code(p)==12}))
        settings=tuple((precision_code(p),None if precision_code(p)==14 else
                        tuple((f.name,getattr(p,f.name)) for f in fields(p) if f.init
                              and not (precision_code(p)==9 and f.name=="area_m2"))) for p in selected)
        stage._oel_time_only_key=(base,settings,current)
        stage._oel_time_only_resources=resources
        stage._oel_guarded_history = history is not None
    return stage


def immutable_sampled_stages(propagator, callback, state, times, widths, sample_ends=None):
    """Bounded exact-stage reuse across state/radiation sensitivity trials.

    Standalone tables retain live resource checks. Bounded histories check
    the same versions around the call. Only the owner-generated metadata above can
    admit a time-only stage table; custom/state-dependent paths stay unchanged.
    """
    key=getattr(callback,"_oel_time_only_key",None)
    if key is None:
        return callback
    if (times.shape!=widths.shape or np.any(~np.isfinite(times)) or np.any(~np.isfinite(widths))
            or np.any(widths<=0) or np.any(np.diff(times)<0)
            or np.any((times==0)&np.signbit(times))):
        return callback  # Preserve ordinary schedule validation/error ownership.
    if sample_ends and (sample_ends[0]<=0 or sample_ends[-1]>len(widths)
                        or any(a>=b for a,b in zip(sample_ends,sample_ends[1:]))):
        return callback
    from sim.dynamics.orbit.rust_force_plan import _resource_signature
    from sim.rust_orbit_backend import _extension
    constructor=getattr(_extension(),"ONPImmutableStageTable",None)
    if constructor is None:
        return callback
    capacity=getattr(_extension(),"ONP_IMMUTABLE_STAGE_TABLE_MAX_EPOCHS",131072)
    if type(capacity) is not int or not 131072<=capacity<=262144 or len(times)>capacity:
        return callback
    paths=callback._oel_time_only_resources
    resources=tuple(_resource_signature(path) for path in paths)
    guarded = getattr(callback, "_oel_guarded_history", False)
    if guarded and not all(
        version[1] is not None and os.path.isabs(path) and version == (path, *stage_file_version(path))
        for path, version in zip(paths, resources)
    ):
        return callback
    signature=(key,resources,guarded,times.tobytes(),widths.tobytes())
    cached=getattr(propagator,"_rust_precision_sampled_stage_cache",None)
    if cached is not None and cached[0]==signature:
        return cached[1]
    epochs=np.unique(np.r_[times,times+.5*widths,times+widths])
    if len(epochs)>capacity:
        return callback
    rows=[callback(float(t),state) for t in epochs]
    # Refuse a mixed-resource preparation snapshot, preserving ordinary policy.
    if resources!=tuple(_resource_signature(path) for path in paths):
        return callback
    table=constructor(epochs.tolist(),rows,[] if guarded else list(paths),callback)
    propagator._rust_precision_sampled_stage_cache=(signature,table)
    return table
