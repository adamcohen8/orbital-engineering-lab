"""Small, auditable ONP forward model for effective physical properties.

``PropertyArc`` is deliberately a forward adapter.  It evaluates the checked
in drag and solar-pressure plugins while exposing only the effective
area-to-mass ratios that an observation arc can support.  Profiles are relative
multipliers, so a result always carries the base model normalization supplied
by the caller.
"""

from __future__ import annotations

import math
from copy import deepcopy
from numbers import Real
from typing import Any, Mapping

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator, drag_plugin, srp_plugin
from sim.numeric_backend import DEFAULT_RUST, normalize_numeric_backend, orbit_binary_identity, stage_receipt

SCHEMA = "oel.property_arc.model.v1"
_ALLOWED = {
    "schema",
    "initial_state",
    "mass_kg",
    "drag_coefficient",
    "reflectivity_coefficient",
    "density_kg_m3",
    "sun_pos_eci_km",
    "shadow_model",
    "profile_interpolation",
    "density_profile",
    "area_profile",
    "srp_area_profile",
}
_PROFILE_KEYS = {"time_s", "multiplier"}


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not np.isfinite(result) or (positive and result <= 0.0):
        raise ValueError(f"{name} must be finite and positive" if positive else f"{name} must be finite")
    return result


def _vector(value, name, size=3):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != size:
        raise ValueError(f"{name} must contain {size} finite values")
    return np.asarray([_number(x, name) for x in value])


def _profile(value: Any, name: str) -> tuple[tuple[float, float], ...]:
    if value is None:
        return ((0.0, 1.0),)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list")
    result: list[tuple[float, float]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict) or set(item) != _PROFILE_KEYS:
            raise ValueError(f"{name}[{index}] must contain time_s and multiplier")
        time_s = _number(item["time_s"], f"{name}[{index}].time_s")
        multiplier = _number(item["multiplier"], f"{name}[{index}].multiplier", positive=True)
        if time_s < 0.0 or (result and time_s <= result[-1][0]):
            raise ValueError(f"{name} times must increase from zero")
        result.append((time_s, multiplier))
    if result[0][0] != 0.0:
        raise ValueError(f"{name} must start at time zero")
    return tuple(result)


def _profile_plugin(owner, fields):
    """Evaluate all changing factors at the stage requested by ONP."""
    varied = {key: tuple(zip(*profile)) for key, profile in fields.items() if len(profile) > 1}
    if not varied:
        return owner

    def acceleration(t_s, x_eci, env, ctx):
        stage = dict(env)
        for key, (times, values) in varied.items():
            stage[key] = env[key] * float(np.interp(t_s, times, values))
        return owner(t_s, x_eci, stage, ctx)

    return acceleration


class PropertyArc:
    """Propagate one Earth-centered ECI arc under effective force properties.

    The model uses kilometres and seconds.  ``drag_m2_kg`` and ``srp_m2_kg``
    are Cd A/m and Cr A/m, including the coefficients.  ``area_profile`` and
    ``srp_area_profile`` multiply those ratios, while ``density_profile``
    multiplies the declared base density.  All profile values are linearly
    interpolated between their declared knots.  The forward model does not fit
    parameters or turn a profile into evidence.
    """

    def __init__(self, model: Mapping[str, Any], times_s: list[float], *, numeric_backend=DEFAULT_RUST):
        if not isinstance(model, Mapping):
            raise ValueError("model must be a mapping")
        unknown = set(model) - _ALLOWED
        if unknown:
            raise ValueError(f"unsupported model fields: {sorted(unknown)}")
        if model.get("schema", SCHEMA) != SCHEMA:
            raise ValueError(f"model schema must be {SCHEMA}")
        self.model = deepcopy(dict(model))
        self.initial_state = _vector(model.get("initial_state"), "initial_state", 6)
        if np.linalg.norm(self.initial_state[:3]) <= 6378.137:
            raise ValueError("Initial state must lie above Earth")
        self.mass_kg = _number(model.get("mass_kg"), "mass_kg", positive=True)
        self.cd = _number(model.get("drag_coefficient"), "drag_coefficient", positive=True)
        self.cr = _number(model.get("reflectivity_coefficient"), "reflectivity_coefficient", positive=True)
        self.density = _number(model.get("density_kg_m3"), "density_kg_m3", positive=True)
        self.sun = _vector(model.get("sun_pos_eci_km"), "sun_pos_eci_km")
        if np.linalg.norm(self.sun) < 1.0e7:
            raise ValueError("Require a distant Earth-to-Sun vector in km")
        self.shadow_model = str(model.get("shadow_model", "none")).lower()
        if self.shadow_model not in {"none", "cylindrical", "conical", "conical_ellipsoid"}:
            raise ValueError("shadow_model must be none, cylindrical, conical or conical_ellipsoid")
        if model.get("profile_interpolation", "linear") != "linear":
            raise ValueError("profile_interpolation must be linear")
        self.density_profile = _profile(model.get("density_profile"), "density_profile")
        self.area_profile = _profile(model.get("area_profile"), "area_profile")
        self.srp_area_profile = _profile(model.get("srp_area_profile"), "srp_area_profile")
        if not isinstance(times_s, list) or len(times_s) > 4096:
            raise ValueError("Require a bounded epoch list")
        self.times = _vector(times_s, "times_s", len(times_s))
        if self.times.ndim != 1 or not len(self.times) or not np.all(np.isfinite(self.times)):
            raise ValueError("times_s must be a nonempty finite list")
        if self.times[0] < 0.0 or np.any(np.diff(self.times) <= 0.0):
            raise ValueError("times_s must be strictly increasing and nonnegative")
        if self.times[-1] > 86400.0:
            raise ValueError("Fixed Sun and density profiles support at most one day")
        drag = _profile_plugin(drag_plugin, dict(density_kg_m3=self.density_profile, drag_area_m2=self.area_profile))
        solar = _profile_plugin(srp_plugin, dict(srp_area_m2=self.srp_area_profile))
        self._requested = None if numeric_backend is DEFAULT_RUST else numeric_backend
        self._propagator = OrbitPropagator(
            model="two_body", integrator="rk4", numeric_backend=normalize_numeric_backend(numeric_backend),
            plugins=[drag, solar]
        )

    def numeric_stage(self):
        """Report interpolation callbacks separately from a fully native force plan."""
        path = self._propagator.last_numeric_path
        return stage_receipt(
            "property_arc.orbit", self._requested, self._propagator.numeric_backend, [path],
            binding=path, binary=orbit_binary_identity() if path and path.startswith("rust") else None,
        )

    def _boundaries(self, start: float, end: float) -> list[float]:
        points = {start, end}
        for profile in (self.density_profile, self.area_profile, self.srp_area_profile):
            points.update(time for time, _ in profile if start < time < end)
        return sorted(points)

    def predict(self, drag_m2_kg: float, srp_m2_kg: float, *, refinement: int = 1) -> np.ndarray:
        drag = _number(drag_m2_kg, "drag_m2_kg", positive=True)
        srp = _number(srp_m2_kg, "srp_m2_kg", positive=True)
        if isinstance(refinement, bool) or not isinstance(refinement, int) or refinement < 1 or refinement > 256:
            raise ValueError("refinement must be an integer from one through 256")
        state = self.initial_state.copy()
        output: list[np.ndarray] = []
        cursor = 0.0

        def constant(profile):
            return profile[0][1] if len(profile) == 1 else 1.0

        env = dict(
            density_kg_m3=self.density * constant(self.density_profile),
            drag_area_m2=drag * self.mass_kg * constant(self.area_profile) / self.cd,
            drag_coefficient=self.cd,
            drag_frame_model="simple",
            srp_area_m2=srp * self.mass_kg * constant(self.srp_area_profile) / self.cr,
            srp_shadow_model=self.shadow_model,
            sun_pos_eci_km=self.sun.tolist(),
        )
        context = OrbitContext(EARTH_MU_KM3_S2, self.mass_kg, env["drag_area_m2"], self.cd, self.cr)
        for target in self.times:
            target = float(target)
            boundaries = self._boundaries(cursor, target)
            for start, end in zip(boundaries, boundaries[1:]):
                count = math.ceil((end - start) / 10.0) * refinement
                width = (end - start) / count
                for index in range(count):
                    state = self._propagator.propagate(state, width, start + index * width, np.zeros(3), env, context)
                    if not np.all(np.isfinite(state)) or np.linalg.norm(state[:3]) <= 6378.137:
                        raise ValueError("Force arc left the supported above-Earth regime")
            output.append(state.copy())
            cursor = target
        return np.asarray(output, dtype=float)


__all__ = ["SCHEMA", "PropertyArc"]
