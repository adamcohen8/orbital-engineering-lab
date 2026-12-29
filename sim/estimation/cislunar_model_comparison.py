"""Frozen-frame cislunar model comparisons for estimation studies.

This module keeps the *reference* physical trajectory on the existing OEL
numerical propagation owner and puts the CR3BP trajectory in the same physical
frame before it is scored.  It is deliberately an analysis surface rather
than a second propagator: :class:`CislunarEphemerisONP` is a small adapter over
``OrbitPropagator`` and its existing third-body acceleration plugins.

The comparison helpers use one immutable prior, one availability mask and one
noise draw for every model in a matrix.  Consequently a difference between a
matched and a mismatched result is attributable to the dynamics or geometry,
not to a newly sampled observation set.  The synthetic ephemeris constructor
is intended for public examples and regression fixtures; it is clearly marked
as such and must not be presented as a lunar ephemeris qualification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Sequence

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.cr3bp import EARTH_MOON_CR3BP, CR3BPSystem
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import (
    OrbitPropagator,
    third_body_moon_plugin,
    third_body_sun_plugin,
)
from sim.estimation.od_dynamics import CircularEarthMoon

SCHEMA_VERSION = "oel.cislunar_model_comparison.v1"


def _finite(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _state(value, name="state") -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite six-vector")
    return result.copy()


def _epochs(value) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or result.size < 2 or not np.isfinite(result).all() or np.any(np.diff(result) <= 0):
        raise ValueError("epochs_s must contain at least two strictly increasing finite epochs")
    return result.copy()


def _readonly(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value).copy()
    value.flags.writeable = False
    return value


@dataclass(frozen=True)
class CislunarEphemeris:
    """Geometric Earth-centered Moon/Sun ephemeris consumed by the ONP.

    Positions and velocities are J2000-like inertial vectors relative to the
    Earth origin.  The OEL propagator only consumes the position columns for
    third-body accelerations, while velocities make the alignment and audit
    frame explicit.  The arrays are frozen after validation so a comparison
    cannot silently change its ephemeris halfway through a run.
    """

    times_s: np.ndarray
    moon_states_km_s: np.ndarray
    sun_states_km_s: np.ndarray
    source: str = "caller-supplied geometric ephemeris"
    time_scale: str = "study elapsed seconds"
    frame: str = "Earth-centered J2000"

    def __post_init__(self) -> None:
        times = _epochs(self.times_s)
        moon = np.asarray(self.moon_states_km_s, dtype=float)
        sun = np.asarray(self.sun_states_km_s, dtype=float)
        if moon.shape != (times.size, 6) or sun.shape != (times.size, 6):
            raise ValueError("Moon and Sun ephemerides must have shape (N, 6)")
        if not np.isfinite(moon).all() or not np.isfinite(sun).all():
            raise ValueError("Ephemeris states must be finite")
        for value, name in ((times, "times_s"), (moon, "moon_states_km_s"), (sun, "sun_states_km_s")):
            object.__setattr__(self, name, _readonly(value))
        if not str(self.source).strip() or not str(self.time_scale).strip() or not str(self.frame).strip():
            raise ValueError("Ephemeris provenance fields are required")

    @property
    def coverage_s(self) -> tuple[float, float]:
        return float(self.times_s[0]), float(self.times_s[-1])

    def state_at(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Return linearly interpolated Moon and Sun states at ``time_s``."""

        t = _finite(time_s, "time_s")
        low, high = self.coverage_s
        if not low <= t <= high:
            raise ValueError(f"Ephemeris time {t:g} s is outside [{low:g}, {high:g}] s")
        # Each strided component would otherwise be copied in full by
        # np.interp. The validated grid is strictly increasing and covers t.
        right = int(self.times_s.searchsorted(t))
        if self.times_s[right] == t:
            # Match np.interp at a knot, including signed zero. Callers own
            # fresh writable vectors even when no interpolation is needed.
            return self.moon_states_km_s[right].copy(), self.sun_states_km_s[right].copy()
        bracket = slice(right - 1, right + 1)
        times = self.times_s[bracket]
        moon = np.array([np.interp(t, times, self.moon_states_km_s[bracket, i]) for i in range(6)])
        sun = np.array([np.interp(t, times, self.sun_states_km_s[bracket, i]) for i in range(6)])
        return moon, sun

    @classmethod
    def synthetic(
        cls, times_s: Sequence[float], *, source: str = "public synthetic lunar control"
    ) -> CislunarEphemeris:
        """Build a bounded, non-astronomical ephemeris for smoke tests.

        This fixture has a small eccentricity and a slowly changing solar
        direction.  It exercises time-dependent third-body forces without
        smuggling a claim of agreement with a real lunar ephemeris into the
        public example.
        """

        times = _epochs(times_s)
        radius = 384400.0
        eccentricity = 0.055
        n_moon = 2.6652e-6
        phase = 0.37 + n_moon * times
        anomaly = phase + 2.0 * eccentricity * np.sin(phase)
        radius_t = radius * (1.0 - eccentricity * np.cos(phase))
        moon_pos = np.column_stack(
            (radius_t * np.cos(anomaly), radius_t * np.sin(anomaly), 0.025 * radius * np.sin(0.5 * phase))
        )
        moon_vel = np.gradient(moon_pos, times, axis=0, edge_order=1)
        au = 149597870.7
        n_sun = 1.991e-7
        sun_phase = -1.1 + n_sun * times
        sun_pos = np.column_stack((au * np.cos(sun_phase), au * np.sin(sun_phase), 0.02 * au * np.sin(0.4 * sun_phase)))
        sun_vel = np.gradient(sun_pos, times, axis=0, edge_order=1)
        return cls(times, np.column_stack((moon_pos, moon_vel)), np.column_stack((sun_pos, sun_vel)), source=source)


class CislunarEphemerisONP:
    """Existing Earth ONP force owner with explicit Moon/Sun ephemerides."""

    frame = "Earth-centered J2000"

    def __init__(
        self,
        ephemeris: CislunarEphemeris,
        duration_s: float,
        *,
        include_solar: bool = True,
        integrator: str = "dopri5",
        numeric_backend: str = "rust",
        adaptive_atol: float = 1.0e-9,
        adaptive_rtol: float = 1.0e-7,
    ):
        self.ephemeris = ephemeris
        self.duration_s = _finite(duration_s, "duration_s")
        if self.duration_s <= 0 or self.duration_s > ephemeris.coverage_s[1] or ephemeris.coverage_s[0] > 0:
            raise ValueError("Physical arc must be positive and covered by an ephemeris beginning at t=0")
        if integrator not in {"rk4", "rkf78", "adaptive", "dopri5"}:
            raise ValueError("Unsupported ONP integrator")
        if numeric_backend not in {"python", "rust"}:
            raise ValueError("numeric_backend must be python or rust")
        adaptive_atol = _finite(adaptive_atol, "adaptive_atol")
        adaptive_rtol = _finite(adaptive_rtol, "adaptive_rtol")
        if adaptive_atol <= 0.0 or adaptive_rtol <= 0.0:
            raise ValueError("adaptive tolerances must be positive")
        plugins = [third_body_moon_plugin]
        if include_solar:
            plugins.append(third_body_sun_plugin)
        self.propagator = OrbitPropagator(
            model="two_body",
            integrator=integrator,
            plugins=plugins,
            numeric_backend=numeric_backend,
            adaptive_atol=adaptive_atol,
            adaptive_rtol=adaptive_rtol,
            # The Python reference path still invokes the explicitly selected
            # plugins when acceleration_mode is off; this setting avoids the
            # legacy, process-wide acceleration-mode aliases.
            acceleration_mode="off",
        )
        self.context = OrbitContext(EARTH_MU_KM3_S2, 100.0)
        self.environment = {
            "moon_ephemeris_time_s": ephemeris.times_s,
            "moon_ephemeris_eci_km": ephemeris.moon_states_km_s[:, :3],
            "sun_ephemeris_time_s": ephemeris.times_s,
            "sun_ephemeris_eci_km": ephemeris.sun_states_km_s[:, :3],
        }
        self.metadata = {
            "model": "earth_onp_third_body",
            "propagator": "OEL OrbitPropagator",
            "integrator": integrator,
            "numeric_backend": numeric_backend,
            "forces": [
                "Earth point mass",
                "Moon direct-minus-indirect",
                *(["Sun direct-minus-indirect"] if include_solar else []),
            ],
            "ephemeris_source": ephemeris.source,
            "frame": self.frame,
            "duration_s": self.duration_s,
            "adaptive_atol": adaptive_atol,
            "adaptive_rtol": adaptive_rtol,
        }

    def propagate(self, state, start_s: float, end_s: float) -> np.ndarray:
        start, end = _finite(start_s, "start_s"), _finite(end_s, "end_s")
        if not 0 <= start <= end <= self.duration_s:
            raise ValueError("ONP propagation interval is outside the declared arc")
        x = _state(state)
        if end == start:
            return x
        return _state(self.propagator.propagate(x, end - start, start, np.zeros(3), self.environment, self.context))

    def transition(
        self, state, start_s: float, end_s: float, *, steps: Sequence[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Finite-difference transition from the same ONP propagation path."""

        x = _state(state)
        h = np.asarray((1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6) if steps is None else steps, dtype=float)
        if h.shape != (6,) or np.any(h <= 0) or not np.isfinite(h).all():
            raise ValueError("transition steps must be six positive finite values")
        y = self.propagate(x, start_s, end_s)
        if self.propagator.numeric_backend == "rust":
            from sim.rust_relative_backend import finite_difference_stm

            samples = np.array([self.propagate(x + sign * dx, start_s, end_s)
                                for dx in np.diag(h) for sign in (1, -1)])
            return y, finite_difference_stm(samples.reshape(6, 12), h)
        phi = np.column_stack(
            [
                (
                    self.propagate(x + np.eye(6)[i] * h[i], start_s, end_s)
                    - self.propagate(x - np.eye(6)[i] * h[i], start_s, end_s)
                )
                / (2.0 * h[i])
                for i in range(6)
            ]
        )
        return y, phi


@dataclass(frozen=True)
class FrozenCircularAlignment:
    """One epoch-fixed physical↔rotating CR3BP alignment.

    ``basis_eci_from_rotating`` is constructed once from the physical Moon
    separation and angular momentum.  No future epoch is re-aligned.
    """

    epoch_s: float
    basis_eci_from_rotating: np.ndarray
    mean_motion_rad_s: float
    system: CR3BPSystem = EARTH_MOON_CR3BP
    alignment_source: str = "Earth-Moon separation and relative angular momentum"

    def __post_init__(self) -> None:
        epoch = _finite(self.epoch_s, "epoch_s")
        basis = np.asarray(self.basis_eci_from_rotating, dtype=float)
        if (
            basis.shape != (3, 3)
            or not np.isfinite(basis).all()
            or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-10, rtol=0.0)
        ):
            raise ValueError("basis_eci_from_rotating must be an orthonormal finite 3x3 matrix")
        if np.linalg.det(basis) <= 0:
            raise ValueError("basis_eci_from_rotating must be right-handed")
        n = _finite(self.mean_motion_rad_s, "mean_motion_rad_s")
        if n <= 0:
            raise ValueError("mean_motion_rad_s must be positive")
        object.__setattr__(self, "epoch_s", epoch)
        object.__setattr__(self, "basis_eci_from_rotating", _readonly(basis))
        object.__setattr__(self, "mean_motion_rad_s", n)

    @classmethod
    def from_ephemeris(
        cls, ephemeris: CislunarEphemeris, epoch_s: float = 0.0, *, system: CR3BPSystem = EARTH_MOON_CR3BP
    ) -> FrozenCircularAlignment:
        moon, _sun = ephemeris.state_at(epoch_s)
        r, v = moon[:3], moon[3:]
        rnorm = float(np.linalg.norm(r))
        h = np.cross(r, v)
        hnorm = float(np.linalg.norm(h))
        if rnorm <= 0 or hnorm <= 0:
            raise ValueError("Earth-Moon ephemeris requires nonzero separation and angular momentum")
        e1 = r / rnorm
        e3 = h / hnorm
        e2 = np.cross(e3, e1)
        basis = np.column_stack((e1, e2, e3))
        # Use the declared circular system rate, while retaining the measured
        # angular rate for diagnostics through the explicit alignment source.
        return cls(epoch_s, basis, system.mean_motion_rad_s, system=system)

    def _rotation(self, time_s: float) -> np.ndarray:
        dt = _finite(time_s, "time_s") - self.epoch_s
        angle = self.mean_motion_rad_s * dt
        c, s = np.cos(angle), np.sin(angle)
        return self.basis_eci_from_rotating @ np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))

    def from_rotating(self, state, time_s: float = 0.0) -> np.ndarray:
        x = _state(state)
        rmat = self._rotation(time_s)
        omega_cross = np.array(
            ((0.0, -self.mean_motion_rad_s, 0.0), (self.mean_motion_rad_s, 0.0, 0.0), (0.0, 0.0, 0.0))
        )
        out = np.empty(6)
        out[:3] = rmat @ x[:3]
        out[3:] = rmat @ (x[3:] + omega_cross @ x[:3])
        return out

    def to_rotating(self, state, time_s: float = 0.0) -> np.ndarray:
        x = _state(state)
        rmat = self._rotation(time_s)
        omega_cross = np.array(
            ((0.0, -self.mean_motion_rad_s, 0.0), (self.mean_motion_rad_s, 0.0, 0.0), (0.0, 0.0, 0.0))
        )
        out = np.empty(6)
        out[:3] = rmat.T @ x[:3]
        out[3:] = rmat.T @ x[3:] - omega_cross @ out[:3]
        return out

    def jacobian_from_rotating(self, time_s: float = 0.0) -> np.ndarray:
        rmat = self._rotation(time_s)
        omega_cross = np.array(
            ((0.0, -self.mean_motion_rad_s, 0.0), (self.mean_motion_rad_s, 0.0, 0.0), (0.0, 0.0, 0.0))
        )
        return np.block([[rmat, np.zeros((3, 3))], [rmat @ omega_cross, rmat]])

    def earth_centered_to_barycentric(self, state, ephemeris: CislunarEphemeris, time_s: float = 0.0) -> np.ndarray:
        x = _state(state)
        moon, _sun = ephemeris.state_at(time_s)
        mu = self.system.mu
        return x + np.r_[-mu * moon[:3], -mu * moon[3:]]


class CislunarEphemerisFitModel:
    """Model adapter exposing physical ONP propagation to the joint fitter.

    The estimator state remains in the frozen rotating barycentric frame. The
    adapter maps each initial state to the Earth-centered ONP frame, advances
    it with the selected ephemeris and maps the result back at the requested
    epoch.  ``states_at`` evaluates each unique epoch once per residual,
    which matters because crosslink range and range-rate rows share epochs.
    """

    def __init__(self, physical: CislunarEphemerisONP, alignment: FrozenCircularAlignment):
        if alignment.epoch_s != 0.0:
            raise ValueError("CislunarEphemerisFitModel requires an alignment at epoch zero")
        self.physical = physical
        self.alignment = alignment
        self.duration_s = physical.duration_s
        self.system = alignment.system
        self.metadata = dict(physical.metadata)
        self.metadata.update({"fit_frame": "frozen rotating barycentric", "alignment_epoch_s": alignment.epoch_s})

    def _one(self, state: np.ndarray, time_s: float) -> np.ndarray:
        if state.size < 12 or not np.isfinite(state).all():
            raise ValueError("physical cislunar fit state must contain two finite six-state blocks")
        moon0, _ = self.physical.ephemeris.state_at(0.0)
        blocks = []
        for block in (state[:6], state[6:12]):
            earth = self.alignment.from_rotating(block) + self.system.mu * moon0
            propagated = self.physical.propagate(earth, 0.0, float(time_s))
            barycentric = self.alignment.earth_centered_to_barycentric(
                propagated, self.physical.ephemeris, float(time_s)
            )
            blocks.append(self.alignment.to_rotating(barycentric, float(time_s)))
        output = np.concatenate((*blocks, state[12:]))
        return output

    def _time(self, value: float) -> float:
        time = _finite(value, "epoch")
        if not 0.0 <= time <= self.duration_s:
            raise ValueError("epoch outside physical cislunar OD coverage")
        return time

    def state_at(self, initial_state, time_s: float) -> np.ndarray:
        return self._one(np.asarray(initial_state, dtype=float).reshape(-1), self._time(time_s))

    def states_at(self, initial_state, epochs_s: Sequence[float]) -> tuple[np.ndarray, ...]:
        state = np.asarray(initial_state, dtype=float).reshape(-1)
        times = tuple(self._time(t) for t in epochs_s)
        samples = {t: self._one(state, t) for t in dict.fromkeys(times)}
        return tuple(samples[t].copy() for t in times)


def cislunar_ephemeris_fit_model(
    ephemeris: CislunarEphemeris,
    alignment: FrozenCircularAlignment,
    *,
    duration_s: float | None = None,
    integrator: str = "dopri5",
    numeric_backend: str = "rust",
    adaptive_atol: float = 1.0e-9,
    adaptive_rtol: float = 1.0e-7,
) -> CislunarEphemerisFitModel:
    """Construct the physical ONP adapter used by paired cislunar fits."""

    duration = float(ephemeris.coverage_s[1] if duration_s is None else duration_s)
    physical = CislunarEphemerisONP(
        ephemeris,
        duration,
        integrator=integrator,
        numeric_backend=numeric_backend,
        adaptive_atol=adaptive_atol,
        adaptive_rtol=adaptive_rtol,
    )
    return CislunarEphemerisFitModel(physical, alignment)


@dataclass(frozen=True)
class CrosslinkObservations:
    epochs_s: np.ndarray
    observed: np.ndarray
    truth: np.ndarray
    sigma: np.ndarray
    available: np.ndarray
    seed: int
    source: str = "independent instantaneous crosslink generator"

    def __post_init__(self) -> None:
        epochs = _epochs(self.epochs_s)
        observed, truth = np.asarray(self.observed, dtype=float), np.asarray(self.truth, dtype=float)
        sigma = np.asarray(self.sigma, dtype=float)
        available = np.asarray(self.available, dtype=bool)
        if (
            observed.shape != (epochs.size, 2)
            or truth.shape != observed.shape
            or sigma.shape != (2,)
            or available.shape != (epochs.size,)
        ):
            raise ValueError("Crosslink arrays have incompatible shapes")
        if (
            not np.isfinite(observed[available]).all()
            or not np.isfinite(truth).all()
            or not np.isfinite(sigma).all()
            or np.any(sigma <= 0)
        ):
            raise ValueError("Crosslink values must be finite and sigma positive")
        if not np.any(available):
            raise ValueError("Crosslink observations require at least one available epoch")
        for name, value in (
            ("epochs_s", epochs),
            ("observed", observed),
            ("truth", truth),
            ("sigma", sigma),
            ("available", available),
        ):
            object.__setattr__(self, name, _readonly(value))
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA_VERSION,
            "source": self.source,
            "epochs_s": self.epochs_s.tolist(),
            "observed": self.observed.tolist(),
            "truth": self.truth.tolist(),
            "sigma": self.sigma.tolist(),
            "available": self.available.tolist(),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class AbsoluteTrackingObservations:
    """Shared Cartesian anchor packet in the estimator's native frame."""

    epochs_s: np.ndarray
    observed: np.ndarray
    truth: np.ndarray
    sigma_position_km: float
    sigma_velocity_km_s: float
    available: np.ndarray
    seed: int
    include_velocity: bool = False
    source: str = "independent synthetic Cartesian anchor generator"

    def __post_init__(self) -> None:
        epochs = _epochs(self.epochs_s)
        observed = np.asarray(self.observed, dtype=float)
        truth = np.asarray(self.truth, dtype=float)
        available = np.asarray(self.available, dtype=bool)
        if observed.shape != (epochs.size, 2, 6) or truth.shape != observed.shape:
            raise ValueError("Absolute tracking states must have shape (N, 2, 6)")
        if available.shape != (epochs.size,):
            raise ValueError("available must have one value per absolute-tracking epoch")
        if not np.isfinite(truth).all() or not np.isfinite(observed[available]).all():
            raise ValueError("Absolute tracking values must be finite")
        position_sigma = _finite(self.sigma_position_km, "sigma_position_km")
        velocity_sigma = _finite(self.sigma_velocity_km_s, "sigma_velocity_km_s")
        if position_sigma <= 0 or velocity_sigma <= 0:
            raise ValueError("Absolute tracking sigmas must be positive")
        for name, value in (("epochs_s", epochs), ("observed", observed), ("truth", truth), ("available", available)):
            object.__setattr__(self, name, _readonly(value))
        object.__setattr__(self, "sigma_position_km", position_sigma)
        object.__setattr__(self, "sigma_velocity_km_s", velocity_sigma)
        object.__setattr__(self, "include_velocity", bool(self.include_velocity))
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")

    @property
    def sigma(self) -> np.ndarray:
        return np.array([self.sigma_position_km] * 3 + [self.sigma_velocity_km_s] * 3)

    def to_dict(self) -> dict:
        return {
            "schema": "oel.cislunar_absolute_tracking.v1",
            "source": self.source,
            "epochs_s": self.epochs_s.tolist(),
            "observed": self.observed.tolist(),
            "truth": self.truth.tolist(),
            "sigma_position_km": self.sigma_position_km,
            "sigma_velocity_km_s": self.sigma_velocity_km_s,
            "include_velocity": self.include_velocity,
            "available": self.available.tolist(),
            "seed": self.seed,
        }


def generate_absolute_tracking_observations(
    epochs_s,
    first_states,
    second_states,
    *,
    sigma_position_km: float = 1.0,
    sigma_velocity_km_s: float = 1.0e-3,
    seed: int = 0,
    available: Sequence[bool] | None = None,
    add_noise: bool = True,
    include_velocity: bool = False,
) -> AbsoluteTrackingObservations:
    """Generate one fixed-noise Cartesian-anchor packet for paired fits."""

    epochs = _epochs(epochs_s)
    first, second = np.asarray(first_states, dtype=float), np.asarray(second_states, dtype=float)
    truth = np.stack((first, second), axis=1)
    if truth.shape != (epochs.size, 2, 6) or not np.isfinite(truth).all():
        raise ValueError("Absolute tracking states must have shape (N, 2, 6)")
    mask = np.ones(epochs.size, dtype=bool) if available is None else np.asarray(available, dtype=bool)
    if mask.shape != (epochs.size,):
        raise ValueError("available must have one value per absolute-tracking epoch")
    position_sigma = _finite(sigma_position_km, "sigma_position_km")
    velocity_sigma = _finite(sigma_velocity_km_s, "sigma_velocity_km_s")
    if position_sigma <= 0 or velocity_sigma <= 0:
        raise ValueError("Absolute tracking sigmas must be positive")
    rng = np.random.default_rng(seed)
    sigma = np.array([position_sigma] * 3 + [velocity_sigma] * 3)
    observed = truth.copy()
    if add_noise:
        observed += rng.normal(size=truth.shape) * sigma
    observed[~mask] = np.nan
    return AbsoluteTrackingObservations(
        epochs, observed, truth, position_sigma, velocity_sigma, mask, seed, bool(include_velocity)
    )


def absolute_tracking_observation_set(observations: AbsoluteTrackingObservations):
    """Convert anchors into typed cislunar observation rows."""

    from sim.estimation.cislunar_od import CislunarObservation, CislunarObservationSet

    rows = []
    components = ("state_position", "state_velocity") if observations.include_velocity else ("state_position",)
    requested = int(observations.epochs_s.size * 2 * len(components))
    for index, time in enumerate(observations.epochs_s):
        if not observations.available[index]:
            continue
        for target_index, target in enumerate(("a", "b")):
            state = observations.observed[index, target_index]
            for kind in components:
                if kind == "state_position":
                    value, sigma = state[:3], observations.sigma[:3]
                else:
                    value, sigma = state[3:], observations.sigma[3:]
                rows.append(
                    CislunarObservation(
                        time_s=float(time),
                        kind=kind,
                        value=value,
                        sigma=sigma,
                        target=target,
                        clocked=False,
                        sensor_name=f"absolute-{target}-{kind}",
                    )
                )
    return CislunarObservationSet(
        tuple(rows),
        requested_count=requested,
        omitted_count=requested - len(rows),
        omission_reasons=("absolute tracking unavailable at declared epoch",) if requested != len(rows) else (),
    )


def screen_model_adequacy(model, state_native, observations, *, rms_limit: float = 3.0, max_sigma_limit: float = 6.0):
    """Score one fitted model on the supplied rows and recommend a fallback.

    The screen is deliberately a disposition aid.  It does not turn a
    synthetic fit into flight qualification and it never replaces the model
    with a different propagator.  A failed screen returns ``use_ephemeris``
    when the declared model is CR3BP so a caller can preserve the mismatch.
    """

    from sim.estimation.cislunar_od import _observation_residual, predict_cislunar_observation

    if _finite(rms_limit, "rms_limit") <= 0 or _finite(max_sigma_limit, "max_sigma_limit") <= 0:
        raise ValueError("residual limits must be positive")

    rows = tuple(observations.observations if hasattr(observations, "observations") else observations)
    if not rows:
        raise ValueError("adequacy screening requires observations")
    residuals = []
    epochs = tuple(dict.fromkeys(row.time_s for row in rows))
    propagated = dict(
        zip(
            epochs,
            model.states_at(state_native, epochs)
            if hasattr(model, "states_at")
            else (model.state_at(state_native, time) for time in epochs),
            strict=True,
        )
    )
    for row in rows:
        predicted = propagated[row.time_s]
        value = predict_cislunar_observation(model, predicted, row, estimate_clocks=len(state_native) >= 16)
        residuals.extend((_observation_residual(row.value, value, row.kind) / row.sigma).tolist())
    values = np.asarray(residuals, dtype=float)
    rms = float(np.sqrt(np.mean(values * values)))
    maximum = float(np.max(np.abs(values)))
    model_name = str(getattr(model, "metadata", {}).get("model", "CR3BP"))
    passed = bool(rms <= float(rms_limit) and maximum <= float(max_sigma_limit))
    return {
        "status": "adequate" if passed else "model_mismatch",
        "weighted_rms": rms,
        "max_abs_sigma": maximum,
        "sample_count": int(values.size),
        "recommendation": "retain_model"
        if passed
        else ("use_ephemeris" if "cr3bp" in model_name.lower() else "review_force_model"),
        "limits": {"weighted_rms": float(rms_limit), "max_abs_sigma": float(max_sigma_limit)},
    }


def _crosslink_values(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (
        first.shape != second.shape
        or first.ndim != 2
        or first.shape[1] != 6
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("Crosslink state histories must have shape (N,6)")
    delta = second[:, :3] - first[:, :3]
    distance = np.linalg.norm(delta, axis=1)
    if np.any(distance <= 0):
        raise ValueError("Crosslink endpoints cannot coincide")
    rate = np.einsum("ij,ij->i", delta, second[:, 3:] - first[:, 3:]) / distance
    return np.column_stack((distance, rate))


def generate_crosslink_observations(
    epochs_s,
    first_states,
    second_states,
    *,
    sigma_range_km: float = 0.01,
    sigma_range_rate_km_s: float = 1e-5,
    seed: int = 0,
    available: Sequence[bool] | None = None,
    add_noise: bool = True,
) -> CrosslinkObservations:
    epochs = _epochs(epochs_s)
    truth = _crosslink_values(first_states, second_states)
    sigma = np.array(
        (_finite(sigma_range_km, "sigma_range_km"), _finite(sigma_range_rate_km_s, "sigma_range_rate_km_s"))
    )
    if np.any(sigma <= 0):
        raise ValueError("Crosslink sigmas must be positive")
    mask = np.ones(epochs.size, dtype=bool) if available is None else np.asarray(available, dtype=bool)
    if mask.shape != (epochs.size,):
        raise ValueError("available must have one value per epoch")
    rng = np.random.default_rng(seed)
    observed = truth.copy()
    if add_noise:
        observed += rng.normal(size=truth.shape) * sigma
    observed[~mask] = np.nan
    return CrosslinkObservations(epochs, observed, truth, sigma, mask, seed)


def crosslink_observation_set(observations: CrosslinkObservations):
    """Convert the shared range/range-rate packet to the cislunar OD contract.

    The conversion deliberately creates separate typed rows for range and
    range-rate.  Unavailable epochs are omitted, with the requested and
    omitted counts retained in the resulting set; no unavailable value is
    interpolated or silently replaced.
    """

    from sim.estimation.cislunar_od import CislunarObservation, CislunarObservationSet

    rows = []
    for index, time in enumerate(observations.epochs_s):
        if not observations.available[index]:
            continue
        rows.extend(
            (
                CislunarObservation(
                    time_s=float(time),
                    kind="inter_range",
                    value=[float(observations.observed[index, 0])],
                    sigma=[float(observations.sigma[0])],
                    source="a",
                    target="b",
                    sensor_name="shared-crosslink-range",
                ),
                CislunarObservation(
                    time_s=float(time),
                    kind="inter_range_rate",
                    value=[float(observations.observed[index, 1])],
                    sigma=[float(observations.sigma[1])],
                    source="a",
                    target="b",
                    sensor_name="shared-crosslink-range-rate",
                ),
            )
        )
    requested = int(2 * observations.epochs_s.size)
    return CislunarObservationSet(
        tuple(rows),
        requested_count=requested,
        omitted_count=requested - len(rows),
        omission_reasons=("crosslink unavailable at declared epoch",) if requested != len(rows) else (),
    )


def fit_shared_crosslink_forecast(
    *,
    model,
    prior_state_native,
    prior_covariance,
    observations: CrosslinkObservations,
    fit_through_s: float,
    truth_state_native=None,
    max_nfev: int = 20,
    absolute_tracking: AbsoluteTrackingObservations | None = None,
    require_absolute_observability: bool = False,
    holdout_rms_limit: float = 3.0,
) -> dict:
    """Fit the shared crosslinks with OEL's centralized cislunar estimator.

    Use CislunarCR3BP and CislunarEphemerisFitModel with identical observed
    crosslinks and optional absolute fixes in the frozen rotating frame.  Crosslink-only rank deficiency
    is preserved as ``ambiguity_status`` instead of being converted into an
    absolute-navigation claim.
    """

    from sim.estimation.cislunar_od import CislunarObservationSet, fit_cislunar_joint_od

    holdout_rms_limit = _finite(holdout_rms_limit, "holdout_rms_limit")
    if holdout_rms_limit <= 0:
        raise ValueError("holdout_rms_limit must be positive")
    fit_through = _finite(fit_through_s, "fit_through_s")
    if not observations.epochs_s[0] < fit_through < observations.epochs_s[-1]:
        raise ValueError("fit_through_s must split the shared crosslink arc")
    full_set = crosslink_observation_set(observations)
    anchor_set = None if absolute_tracking is None else absolute_tracking_observation_set(absolute_tracking)
    all_rows = tuple(full_set.observations) + (() if anchor_set is None else tuple(anchor_set.observations))
    all_rows = tuple(sorted(all_rows, key=lambda row: (row.time_s, row.sensor_name)))
    fit_rows = tuple(row for row in all_rows if row.time_s <= fit_through)
    if not any(row.time_s <= fit_through for row in full_set.observations):
        raise ValueError("No available crosslinks in the fit interval")
    fit_set = CislunarObservationSet(tuple(fit_rows), requested_count=len(fit_rows), omitted_count=0)
    prior = np.asarray(prior_state_native, dtype=float).reshape(-1)
    covariance = np.asarray(prior_covariance, dtype=float)
    result = fit_cislunar_joint_od(
        model,
        prior,
        covariance,
        fit_set,
        estimate_clocks=False,
        max_nfev=int(max_nfev),
        robust_loss="linear",
    )
    fitted = np.asarray(result.state, dtype=float)
    adequacy = screen_model_adequacy(model, fitted, fit_set)
    absolute_rank = int(result.data_rank)
    absolute_status = (
        "not_requested"
        if absolute_tracking is None and not require_absolute_observability
        else "sufficient"
        if anchor_set is not None
        and any(r.time_s <= fit_through for r in anchor_set.observations)
        and absolute_rank >= 12
        else "insufficient_absolute_observability"
    )
    history = np.array([model.state_at(fitted, float(t)) for t in observations.epochs_s])
    predicted = _crosslink_values(history[:, :6], history[:, 6:12])
    residual = observations.observed - predicted
    fit_mask = observations.available & (observations.epochs_s <= fit_through)
    holdout_mask = observations.available & (observations.epochs_s > fit_through)

    def metric(mask):
        if not np.any(mask):
            return {"count": 0, "range_rms_km": None, "range_rate_rms_km_s": None, "normalized_rms": None}
        scaled = residual[mask] / observations.sigma
        return {
            "count": int(np.count_nonzero(mask)),
            "range_rms_km": float(np.sqrt(np.mean(residual[mask, 0] ** 2))),
            "range_rate_rms_km_s": float(np.sqrt(np.mean(residual[mask, 1] ** 2))),
            "normalized_rms": float(np.sqrt(np.mean(scaled * scaled))),
        }

    holdout = metric(holdout_mask)
    # Keep out-of-sample scoring separate from the pre-forecast fit decision.
    status = adequacy["status"]
    if absolute_status == "insufficient_absolute_observability":
        status = "blocked_insufficient_absolute_observability"
    elif not result.batch.success:
        status = "solver_failed"
    elif status == "adequate":
        if not holdout["count"]:
            status = "missing_holdout"
        elif holdout["normalized_rms"] > holdout_rms_limit:
            status = "holdout_failed"

    report = {
        "schema": "oel.cislunar_shared_crosslink_fit.v1",
        "model": getattr(model, "metadata", {}).get("model", "CR3BP"),
        "fit_through_s": fit_through,
        "observations": {
            "requested_count": full_set.requested_count + (0 if anchor_set is None else anchor_set.requested_count),
            "fit_count": len(fit_set.observations),
            "holdout": holdout,
            "holdout_rms_limit": holdout_rms_limit,
            "fit": metric(fit_mask),
            "seed": observations.seed,
            "absolute_tracking": None
            if absolute_tracking is None
            else {
                "seed": absolute_tracking.seed,
                "include_velocity": absolute_tracking.include_velocity,
                "available_count": int(np.count_nonzero(absolute_tracking.available)),
                "fit_count": int(
                    np.count_nonzero(absolute_tracking.available & (absolute_tracking.epochs_s <= fit_through))
                ),
            },
        },
        "solver": {
            "success": bool(result.batch.success),
            "message": str(result.batch.message),
            "nfev": int(result.batch.nfev),
            "initial_cost": float(result.batch.initial_cost),
            "cost": float(result.batch.cost),
            "weighted_rms": float(result.weighted_rms),
        },
        "model_adequacy": adequacy,
        "absolute_observability": {
            "status": absolute_status,
            "required": bool(require_absolute_observability),
            "data_rank": absolute_rank,
            "parameter_count": int(len(result.state)),
        },
        "qualification_status": status,
        "observability": {
            "data_rank": int(result.data_rank),
            "data_full_rank": bool(result.data_full_rank),
            "ambiguity_status": result.ambiguity_status,
        },
        "state_native": fitted.tolist(),
        "covariance_diagonal": None if result.covariance is None else np.diag(result.covariance).tolist(),
        "controls": {
            "same_observation_packet": True,
            "future_data_excluded": True,
            "clock_states_estimated": False,
            "absolute_anchors_are_native_frame": absolute_tracking is not None,
        },
    }
    if truth_state_native is not None:
        truth = np.asarray(truth_state_native, dtype=float).reshape(-1)
        if truth.shape != fitted.shape:
            raise ValueError("truth_state_native must match the fitted state dimension")
        error = fitted - truth
        report["initial_state_error"] = {
            "spacecraft_a_position_km": float(np.linalg.norm(error[:3])),
            "spacecraft_a_velocity_km_s": float(np.linalg.norm(error[3:6])),
            "spacecraft_b_position_km": float(np.linalg.norm(error[6:9])),
            "spacecraft_b_velocity_km_s": float(np.linalg.norm(error[9:12])),
        }
    return report


def _history(
    model,
    kind: Literal["physical", "circular"],
    state,
    epochs: np.ndarray,
    alignment: FrozenCircularAlignment,
    physical: CislunarEphemerisONP,
    circular: CircularEarthMoon,
) -> np.ndarray:
    x = _state(state)
    out = []
    if kind == "physical":
        for t in epochs:
            native = physical.propagate(x, 0.0, float(t))
            out.append(alignment.earth_centered_to_barycentric(native, physical.ephemeris, float(t)))
    elif kind == "circular":
        for t in epochs:
            native = circular.propagate(x, 0.0, float(t))
            out.append(alignment.from_rotating(native, float(t)))
    else:
        raise ValueError("kind must be physical or circular")
    return np.asarray(out)


def _state_metrics(error: np.ndarray, epochs: np.ndarray, requirement_km: float) -> dict:
    position = np.linalg.norm(error[:, :3], axis=1)
    velocity = np.linalg.norm(error[:, 3:], axis=1)
    passing = position <= requirement_km
    crossing = np.flatnonzero(~passing)
    first_cross = None if crossing.size == 0 else float(epochs[crossing[0]])
    passing_epochs = np.flatnonzero(passing)
    return {
        "position_rms_km": float(np.sqrt(np.mean(position * position))),
        "position_p95_km": float(np.percentile(position, 95.0)),
        "position_max_km": float(np.max(position)),
        "velocity_rms_km_s": float(np.sqrt(np.mean(velocity * velocity))),
        "first_crossing_s": first_cross,
        "last_passing_s": None if passing_epochs.size == 0 else float(epochs[passing_epochs[-1]]),
        "passing_samples": int(np.count_nonzero(passing)),
        "requirement_km": float(requirement_km),
    }


def _alignment_metadata(alignment: FrozenCircularAlignment) -> dict:
    return {
        "epoch_s": alignment.epoch_s,
        "basis_eci_from_rotating": alignment.basis_eci_from_rotating.tolist(),
        "mean_motion_rad_s": alignment.mean_motion_rad_s,
        "system": asdict(alignment.system),
        "source": alignment.alignment_source,
    }


def evaluate_model_pair(
    *,
    truth_kind: Literal["physical", "circular"],
    forecast_kind: Literal["physical", "circular"],
    epochs_s,
    truth_states: tuple[np.ndarray, np.ndarray],
    forecast_states: tuple[np.ndarray, np.ndarray],
    observations: CrosslinkObservations,
    fit_through_s: float,
    requirement_km: float = 10.0,
    model_metadata: dict | None = None,
) -> dict:
    epochs = _epochs(epochs_s)
    if not np.array_equal(epochs, observations.epochs_s):
        raise ValueError("Model comparison requires observation epochs identical to forecast epochs")
    fit_through = _finite(fit_through_s, "fit_through_s")
    if not epochs[0] < fit_through < epochs[-1]:
        raise ValueError("fit_through_s must split the supplied epochs")
    truth_a, truth_b = np.asarray(truth_states[0], dtype=float), np.asarray(truth_states[1], dtype=float)
    forecast_a, forecast_b = np.asarray(forecast_states[0], dtype=float), np.asarray(forecast_states[1], dtype=float)
    if (
        truth_a.shape != (epochs.size, 6)
        or truth_b.shape != truth_a.shape
        or forecast_a.shape != truth_a.shape
        or forecast_b.shape != truth_a.shape
    ):
        raise ValueError("Truth and forecast histories must have shape (N,6)")
    predicted_obs = _crosslink_values(forecast_a, forecast_b)
    residual = observations.observed - predicted_obs
    fit = observations.available & (epochs <= fit_through)
    holdout = observations.available & (epochs > fit_through)

    def obs_metric(mask):
        if not np.any(mask):
            return {"count": 0, "range_rms_km": None, "range_rate_rms_km_s": None, "normalized_rms": None}
        scaled = residual[mask] / observations.sigma
        return {
            "count": int(np.count_nonzero(mask)),
            "range_rms_km": float(np.sqrt(np.mean(residual[mask, 0] ** 2))),
            "range_rate_rms_km_s": float(np.sqrt(np.mean(residual[mask, 1] ** 2))),
            "normalized_rms": float(np.sqrt(np.mean(scaled * scaled))),
        }

    return {
        "schema": SCHEMA_VERSION,
        "truth_kind": truth_kind,
        "forecast_kind": forecast_kind,
        "fit_through_s": fit_through,
        "observations": {
            "seed": observations.seed,
            "available_count": int(np.count_nonzero(observations.available)),
            "fit": obs_metric(fit),
            "holdout": obs_metric(holdout),
        },
        "spacecraft": {
            "first": _state_metrics(forecast_a - truth_a, epochs, requirement_km),
            "second": _state_metrics(forecast_b - truth_b, epochs, requirement_km),
        },
        "controls": {"same_prior": True, "same_epochs": True, "same_availability": True, "same_observation_draw": True},
        "model_metadata": dict(model_metadata or {}),
    }


def run_cislunar_model_matrix(
    *,
    epochs_s,
    initial_states_earth_centered: tuple[np.ndarray, np.ndarray],
    ephemeris: CislunarEphemeris,
    fit_through_s: float,
    system: CR3BPSystem = EARTH_MOON_CR3BP,
    seed: int = 0,
    availability: Sequence[bool] | None = None,
    requirement_km: float = 10.0,
    sigma_range_km: float = 0.01,
    sigma_range_rate_km_s: float = 1e-5,
    physical_integrator: str = "dopri5",
    physical_numeric_backend: str = "rust",
) -> dict:
    """Run matched and mismatched physical/CR3BP forecast cases.

    The returned reports are useful for X4 and for the cislunar navigation
    exercise: the two matched cases are solver/measurement controls, while
    the two mismatched cases hold the physical observations and prior fixed.
    """

    epochs = _epochs(epochs_s)
    if abs(float(epochs[0])) > 1e-12 or epochs[-1] > ephemeris.coverage_s[1]:
        raise ValueError("epochs must start at zero and lie inside ephemeris coverage")
    if len(initial_states_earth_centered) != 2:
        raise ValueError("Provide two spacecraft initial states")
    alignment = FrozenCircularAlignment.from_ephemeris(ephemeris, 0.0, system=system)
    physical = CislunarEphemerisONP(
        ephemeris, float(epochs[-1]), integrator=physical_integrator, numeric_backend=physical_numeric_backend
    )
    circular = CircularEarthMoon(float(epochs[-1]), system=system)
    initial_physical = tuple(_state(value, "initial state") for value in initial_states_earth_centered)
    initial_circular = tuple(
        alignment.to_rotating(alignment.earth_centered_to_barycentric(value, ephemeris, 0.0))
        for value in initial_physical
    )
    physical_hist = tuple(
        _history(physical, "physical", value, epochs, alignment, physical, circular) for value in initial_physical
    )
    circular_hist = tuple(
        _history(circular, "circular", value, epochs, alignment, physical, circular) for value in initial_circular
    )
    physical_obs = generate_crosslink_observations(
        epochs,
        physical_hist[0],
        physical_hist[1],
        sigma_range_km=sigma_range_km,
        sigma_range_rate_km_s=sigma_range_rate_km_s,
        seed=seed,
        available=availability,
    )
    circular_obs = generate_crosslink_observations(
        epochs,
        circular_hist[0],
        circular_hist[1],
        sigma_range_km=sigma_range_km,
        sigma_range_rate_km_s=sigma_range_rate_km_s,
        seed=seed,
        available=availability,
    )
    reports = {
        "matched_ephemeris": evaluate_model_pair(
            truth_kind="physical",
            forecast_kind="physical",
            epochs_s=epochs,
            truth_states=physical_hist,
            forecast_states=physical_hist,
            observations=physical_obs,
            fit_through_s=fit_through_s,
            requirement_km=requirement_km,
            model_metadata=physical.metadata,
        ),
        "mismatched_cr3bp": evaluate_model_pair(
            truth_kind="physical",
            forecast_kind="circular",
            epochs_s=epochs,
            truth_states=physical_hist,
            forecast_states=circular_hist,
            observations=physical_obs,
            fit_through_s=fit_through_s,
            requirement_km=requirement_km,
            model_metadata={**circular.metadata(), "alignment": _alignment_metadata(alignment)},
        ),
        "matched_cr3bp": evaluate_model_pair(
            truth_kind="circular",
            forecast_kind="circular",
            epochs_s=epochs,
            truth_states=circular_hist,
            forecast_states=circular_hist,
            observations=circular_obs,
            fit_through_s=fit_through_s,
            requirement_km=requirement_km,
            model_metadata={**circular.metadata(), "alignment": _alignment_metadata(alignment)},
        ),
        "mismatched_ephemeris": evaluate_model_pair(
            truth_kind="circular",
            forecast_kind="physical",
            epochs_s=epochs,
            truth_states=circular_hist,
            forecast_states=physical_hist,
            observations=circular_obs,
            fit_through_s=fit_through_s,
            requirement_km=requirement_km,
            model_metadata=physical.metadata,
        ),
    }
    # `asdict` would include writable NumPy objects in the alignment metadata;
    # retain a compact audit record in the portable matrix instead.
    alignment_record = _alignment_metadata(alignment)
    return {
        "schema": SCHEMA_VERSION,
        "epochs_s": epochs.tolist(),
        "fit_through_s": float(fit_through_s),
        "alignment": alignment_record,
        "ephemeris": {
            "source": ephemeris.source,
            "frame": ephemeris.frame,
            "time_scale": ephemeris.time_scale,
            "coverage_s": list(ephemeris.coverage_s),
        },
        "controls": {
            "prior": "same physical initial states transformed once at epoch zero",
            "observation_seed": seed,
            "availability": None if availability is None else np.asarray(availability, dtype=bool).tolist(),
            "measurement_sigmas": [sigma_range_km, sigma_range_rate_km_s],
        },
        "reports": reports,
    }
