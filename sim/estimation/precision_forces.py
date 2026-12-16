"""Explicit, fixed-spacecraft ONP configuration shared by precision OD studies."""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sim.dynamics.orbit.frames import FrameContext
from sim.dynamics.orbit.propagator import (
    OrbitPropagator,
    drag_plugin,
    spherical_harmonics_plugin,
    srp_plugin,
    third_body_moon_plugin,
    third_body_sun_plugin,
)
from sim.dynamics.orbit.rust_force_plan import make_plan
from sim.dynamics.orbit.spherical_harmonics import configure_spherical_harmonics_env
from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.pro_perturbations.earth_radiation import EarthRadiationPressure
from sim.pro_perturbations.ocean_tides import OceanTides
from sim.pro_perturbations.schwarzschild import SchwarzschildAcceleration
from sim.pro_perturbations.solid_earth_tides import SolidEarthTides

_FRAME = "iau76_80_eop"
_WEATHER = {"nrlmsise00_f107", "nrlmsise00_f107a", "nrlmsise00_ap"}


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def precision_earth_orbit(
    epoch_jd_utc,
    *,
    gravity_path,
    eop_path,
    de440_path,
    degree,
    step_s,
    context,
    solar_area_m2=None,
    weather=None,
    ocean_path=None,
    order=None,
    spectral_density=(0.0, 0.0, 0.0),
    quadrature=8,
    gravity_frame=_FRAME,
):
    """Use explicit GGM03C, Earth orientation and DE440 assets with native RK4.

    A supplied weather triple enables drag with fixed indices throughout
    propagation. The analyst chooses the weather vintage available at issue.
    Omitting weather disables drag. Ocean tides require a separate FES2004 file.
    """
    if gravity_frame not in (_FRAME, "hpop_like"):
        raise ValueError("Unknown precision gravity frame")
    order = degree if order is None else order
    if type(degree) is not int or type(order) is not int or degree < 2 or not 0 <= order <= degree:
        raise ValueError("Invalid gravity degree or order")
    if not all(
        type(v) in (int, float) and math.isfinite(v) and v > 0
        for v in (epoch_jd_utc, step_s, context.mass_kg, context.mu_km3_s2, context.area_m2, context.cr)
    ):
        raise ValueError("Expected positive epoch, step and physical parameters")
    if solar_area_m2 is not None and (not math.isfinite(solar_area_m2) or solar_area_m2 <= 0):
        raise ValueError("Expected positive solar area")
    if weather is not None:
        if (
            not isinstance(weather, dict)
            or set(weather) != _WEATHER
            or not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in weather.values())
            or min(weather["nrlmsise00_f107"], weather["nrlmsise00_f107a"], context.cd) <= 0
            or not math.isfinite(context.cd)
        ):
            raise ValueError("Drag requires positive Cd, observed flux, mean flux and nonnegative Ap")
    files = dict(gravity=gravity_path, eop=eop_path, de440=de440_path)
    if ocean_path is not None:
        files["ocean"] = ocean_path
    assets = {k: Path(v).expanduser().resolve(strict=True) for k, v in files.items()}
    hashes = {k: _hash(v) for k, v in assets.items()}
    eop = str(assets["eop"])
    frame = FrameContext(model=_FRAME, jd_utc_start=epoch_jd_utc, eop_path=eop)
    env = configure_spherical_harmonics_env(
        dict(jd_utc_start=epoch_jd_utc, eop_extrapolation="error"),
        dict(
            spherical_harmonics=dict(
                enabled=True,
                degree=degree,
                order=order,
                source="hpop_ggm03",
                coeff_path=str(assets["gravity"]),
                reference_radius_km=6378.1363,
                frame_model=gravity_frame,
                eop_path=eop,
            )
        ),
    )
    terms = env["spherical_harmonics_terms"]
    if max(r.n for r in terms) != degree or max(r.m for r in terms) != order:
        raise ValueError("Gravity coefficients do not cover requested degree and order")
    env.update(ephemeris_mode="de440", de440_coeff_path=str(assets["de440"]), srp_shadow_model="conical")
    if solar_area_m2 is not None:
        env["srp_area_m2"] = solar_area_m2
    bodies = [third_body_sun_plugin, third_body_moon_plugin]
    # Preserve the existing accumulation order of the passive laser fits.
    if weather is None:
        bodies.reverse()
    forces = [
        spherical_harmonics_plugin,
        *bodies,
        srp_plugin,
        SchwarzschildAcceleration(),
        SolidEarthTides(frame, "zero_tide"),
        EarthRadiationPressure(frame, quadrature_order=quadrature, area_m2=solar_area_m2),
    ]
    if weather is not None:
        forces.append(drag_plugin)
        env.update(
            atmosphere_model="nrlmsise00",
            drag_frame_model=_FRAME,
            drag_eop_path=eop,
            density_frame_model=_FRAME,
            density_eop_path=eop,
            **weather,
        )
    if ocean_path is not None:
        forces.append(OceanTides(frame, str(assets["ocean"]), degree=6, order=6))
    identity = dict(
        epoch_jd_utc=epoch_jd_utc,
        context=asdict(context),
        degree=degree,
        order=order,
        frame_model=_FRAME,
        gravity_frame=gravity_frame,
        weather=weather,
        solar_area_m2=solar_area_m2,
        quadrature=quadrature,
        asset_sha256=hashes,
        forces=[getattr(f, "__name__", type(f).__name__) for f in forces],
    )
    return _FixedEarthDynamics(
        propagator=OrbitPropagator(model="two_body", integrator="rk4", numeric_backend="rust", plugins=forces),
        context=context,
        environment=env,
        step_s=step_s,
        acceleration_spectral_density=spectral_density,
        model_identity=identity,
    )


def sample_native(orbit, state, times_s, *, origin_s):
    """Return exact grid samples of a fixed ONP arc, without interpolation."""
    x = np.asarray(state, dtype=float)
    offsets = np.asarray(times_s, dtype=float) - origin_s
    if (
        orbit.parameters
        or orbit.events
        or orbit.schedule
        or x.shape != (6,)
        or not np.isfinite(x).all()
        or offsets.ndim != 1
        or not offsets.size
        or not np.isfinite(offsets).all()
        or offsets[0] <= 0
        or np.any(np.diff(offsets) <= 0)
    ):
        raise ValueError("Expected a fixed six-state arc and increasing future sample epochs")
    ends = np.rint(offsets / orbit.step_s).astype(int)
    if ends[-1] > 10_000_000 or not np.array_equal(ends * orbit.step_s, offsets):
        raise ValueError("Forecast times must lie on the RK4 grid within ten million steps")
    states = orbit.propagator.try_propagate_sampled_steps(
        x, np.full(ends[-1], orbit.step_s), ends, origin_s, np.zeros(3), orbit.environment, orbit.context
    )
    if (
        states is None
        or states.shape != (len(ends) + 1, 6)
        or not np.array_equal(states[0], x)
        or not np.isfinite(states).all()
    ):
        raise ValueError("Native ONP sampling unavailable or invalid")
    return states[1:]


class _PreparedOrbit(OrbitPropagator):
    """Reuse a native force plan for repeated filter and sensitivity evaluations."""

    def __init__(self, orbit, state):
        super().__init__(model="two_body", integrator="rk4", numeric_backend="rust", plugins=orbit.propagator.plugins)
        self.ctx = orbit.context
        sample_native(orbit, state, [orbit.step_s], origin_s=0.0)
        *_, self.stage, self.plan = make_plan(orbit.propagator, state, 0.0, orbit.environment, self.ctx)
        self.env = orbit.environment.copy()

    def _verify(self, env, ctx):
        if ctx != self.ctx or env != self.env:
            raise ValueError("Prepared force plan inputs changed")

    def propagate(self, x_eci, dt_s, t_s, command_accel_eci_km_s2, env, ctx):
        self._verify(env, ctx)
        return np.asarray(self.plan.rk4(x_eci, t_s, dt_s, command_accel_eci_km_s2, self.stage))

    def acceleration_at(self, *, x_eci, t_s, command_accel_eci_km_s2, env, ctx):
        self._verify(env, ctx)
        return np.asarray(self.plan.acceleration(x_eci, self.stage(t_s, x_eci), command_accel_eci_km_s2))


def prepare_native(orbit, state):
    """Return a fixed-parameter ONP copy backed by the maintained Rust force plan."""
    if orbit.propagator.integrator != "rk4" or orbit.propagator.numeric_backend != "rust":
        raise ValueError("Prepared OD requires the native RK4 backend")
    result = copy.copy(orbit)
    result.environment = orbit.environment.copy()
    result.propagator = _PreparedOrbit(result, np.asarray(state, dtype=float))
    return result


class _FixedEarthDynamics(AugmentedONPDynamics):
    """Bind to the first actual orbit trial and reuse the plan within this solve."""

    def predict(self, state, time_s, dt_s):
        if not isinstance(self.propagator, _PreparedOrbit):
            self.propagator = _PreparedOrbit(self, np.asarray(state, dtype=float))
        return super().predict(state, time_s, dt_s)
