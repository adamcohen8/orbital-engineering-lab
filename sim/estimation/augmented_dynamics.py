"""Augmented ONP transitions for the shared sequential OD estimator.

Physics remains in OrbitPropagator. Sensitivities differentiate that owner;
continuous noise uses the local generator and integrated spectral density.
Noise discretization is refined with the integration grid, not measurement cadence.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
from scipy.linalg import expm

from sim.estimation.covariance import validate_central_steps, validate_covariance
from sim.numeric_backend import normalize_numeric_backend

ORBIT_NAMES = ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s")


@dataclass(frozen=True)
class AugmentedParameter:
    name: str
    kind: str
    unit: str
    step: float
    model: str = "constant"
    spectral_density: float = 0.0
    mean: float = 0.0
    correlation_time_s: float | None = None
    station_id: str | None = None
    estimate: bool = True
    pass_id: str | None = None
    active_from_s: float = 0.0
    retire_s: float | None = None
    signal_id: str | None = None

    def active(self, t):
        return self.active_from_s <= t and (self.retire_s is None or t < self.retire_s)

    def applies(self, row):
        return (
            self.active(row["time_s"])
            and (not self.pass_id or self.pass_id == row.get("pass_id"))
            and (not self.signal_id or self.signal_id == row.get("signal_id"))
        )

    def __post_init__(self):
        units = {
            "cd_scale": "1",
            "srp_scale": "1",
            "range_bias": "km",
            "execution_error": "km/s",
            "clock_offset": "s",
            "clock_drift": "s/s",
            "range_drift": "km/s",
            "ra_bias": "deg",
            "dec_bias": "deg",
            "gnss_clock": "m",
            "gnss_drift": "m/s",
            "inter_system_bias": "m",
        }
        if (
            self.kind not in units
            or self.unit != units[self.kind]
            or not isinstance(self.name, str)
            or not self.name.strip()
        ):
            raise ValueError("declare a supported parameter kind, name and native unit")
        if self.model not in {"constant", "random_walk", "gauss_markov"}:
            raise ValueError("parameter model must be constant, random_walk or gauss_markov")
        if (
            not np.all(np.isfinite([self.step, self.spectral_density, self.mean]))
            or self.step <= 0
            or self.spectral_density < 0
        ):
            raise ValueError("parameter step must be positive and spectral density nonnegative")
        if self.model == "constant" and self.spectral_density != 0:
            raise ValueError("constant parameters cannot have process noise")
        if self.model == "gauss_markov":
            if (
                self.correlation_time_s is None
                or not np.isfinite(self.correlation_time_s)
                or self.correlation_time_s <= 0
            ):
                raise ValueError("Gauss-Markov parameters require positive correlation_time_s")
        elif self.correlation_time_s is not None:
            raise ValueError("correlation time applies only to Gauss-Markov parameters")
        if not isinstance(self.estimate, bool):
            raise ValueError("estimate must be boolean")
        if self.pass_id is not None and (
            self.kind not in {"range_bias", "range_drift", "ra_bias", "dec_bias"}
            or not isinstance(self.pass_id, str)
            or not self.pass_id.strip()
        ):
            raise ValueError("pass_id requires a named range or optical offset")
        if (
            type(self.active_from_s) not in (int, float)
            or not np.isfinite(self.active_from_s)
            or self.active_from_s < 0
            or self.retire_s is not None
            and (
                type(self.retire_s) not in (int, float)
                or not np.isfinite(self.retire_s)
                or self.retire_s <= self.active_from_s
            )
            or self.signal_id is not None
            and (not isinstance(self.signal_id, str) or not self.signal_id.strip())
        ):
            raise ValueError("Invalid tracking state window")
        if self.kind in {"execution_error", "cd_scale", "srp_scale"} and (
            self.active_from_s or self.retire_s is not None or self.signal_id
        ):
            raise ValueError("Only sensor states support explicit arc windows")
        if self.kind == "execution_error" and (self.model != "constant" or self.station_id is not None):
            raise ValueError("Execution errors are constant ECI increments bound to commands")
        if self.kind not in {"cd_scale", "srp_scale", "execution_error"} and not self.station_id:
            raise ValueError("sensor parameters require an explicit station_id")

    @property
    def rate(self):
        return 1.0 / self.correlation_time_s if self.model == "gauss_markov" else 0.0


def discrete_noise(generator, spectral_density, dt_s, *, numeric_backend="rust"):
    """Exact integral for this locally frozen linear generator, including cross terms."""
    a, q = np.asarray(generator), np.asarray(spectral_density)
    n = len(a)
    if a.shape != (n, n) or not np.all(np.isfinite(a)) or not np.isfinite(dt_s) or dt_s < 0:
        raise ValueError("invalid continuous-noise generator or interval")
    validate_covariance(q, n, name="spectral density")
    if normalize_numeric_backend(numeric_backend) == "rust":
        from sim.rust_estimation_backend import stochastic_integrals

        integrated, _ = stochastic_integrals(a, q[None], dt_s)
        return integrated[0]
    block = np.block([[a, q], [np.zeros_like(a), -a.T]]) * dt_s
    e = expm(block)
    result = e[:n, n:] @ e[:n, :n].T
    return 0.5 * (result + result.T)


@dataclass(frozen=True)
class _RtnAcceleration:
    values: tuple[float, float, float]

    def __call__(self, t_s, x_eci, env, ctx):
        from sim.estimation.forecast_verification import _rtn_matrix

        return _rtn_matrix(x_eci).T @ self.values


class AugmentedONPDynamics:
    """Fixed named slots; inactive parameters remain correlated consider states.

    Events change estimation masks/noise statistics at explicit integration
    boundaries. Slots are retained so cross-covariance is never discarded.
    Smoothing stops across a statistics/mask change (a declared segment boundary).
    """

    def __init__(
        self,
        *,
        propagator,
        context,
        environment,
        parameters=(),
        step_s=20.0,
        acceleration_spectral_density=(0.0, 0.0, 0.0),
        model_identity=None,
        events=(),
        maneuver_control=None,
    ):
        self.propagator, self.context = propagator, context
        self.last_numeric_path = None
        self.last_numeric_paths = set()
        self.last_noise_path = None
        self.environment = copy.deepcopy(dict(environment))
        self.parameters = tuple(parameters)
        self.step_s = float(step_s)
        self.events = copy.deepcopy(list(events))
        self.spectral_density = np.asarray(acceleration_spectral_density, dtype=float)
        self.model_identity = copy.deepcopy(model_identity or {})
        self.state_names = (*ORBIT_NAMES, *(p.name for p in self.parameters))
        self.state_units = (*(["km"] * 3), *(["km/s"] * 3), *(p.unit for p in self.parameters))
        self.steps = np.array([1e-3] * 3 + [1e-6] * 3 + [p.step for p in self.parameters])
        if len(set(self.state_names)) != len(self.state_names):
            raise ValueError("parameter names and kind/station bindings must be unique")
        self.schedule = None
        if maneuver_control is not None:
            from sim.estimation.tracking_events import CommandSchedule

            self.schedule = CommandSchedule(maneuver_control, self.parameters)
            if any("delta_v_eci_km_s" in e for e in self.events):
                raise ValueError("Use commands for every impulse in maneuver mode")
        elif any(
            p.kind == "execution_error" or p.active_from_s or p.retire_s is not None or p.signal_id
            for p in self.parameters
        ):
            raise ValueError("Execution errors and state windows require explicit maneuver mode")
        for i, p in enumerate(self.parameters):
            for other in self.parameters[:i]:
                if (
                    p.kind != "execution_error"
                    and (p.kind, p.station_id, p.pass_id) == (other.kind, other.station_id, other.pass_id)
                    and (not p.signal_id or not other.signal_id or p.signal_id == other.signal_id)
                    and max(p.active_from_s, other.active_from_s) < min(p.retire_s or np.inf, other.retire_s or np.inf)
                ):
                    raise ValueError("parameter names and kind/station bindings must be unique")
        if self.propagator.state_frame != "eci" or not np.isfinite(self.step_s) or self.step_s <= 0:
            raise ValueError("augmented OD requires ECI ONP and a positive finite step")
        if (
            self.spectral_density.shape != (3,)
            or np.any(~np.isfinite(self.spectral_density))
            or np.any(self.spectral_density < 0)
        ):
            raise ValueError("three nonnegative acceleration spectral densities are required")
        slots = {
            (p.kind, p.station_id, p.pass_id, p.signal_id, p.active_from_s, p.retire_s): i
            for i, p in enumerate(self.parameters, 6)
        }
        self.drift_pairs = []
        for i, p in enumerate(self.parameters, 6):
            offset = {"clock_drift": "clock_offset", "range_drift": "range_bias", "gnss_drift": "gnss_clock"}.get(
                p.kind
            )
            if offset:
                j = slots.get((offset, p.station_id, p.pass_id, p.signal_id, p.active_from_s, p.retire_s))
                if j is None:
                    raise ValueError("Drift requires a matching offset state")
                self.drift_pairs.append((j, i))
        for event in self.events:
            if "delta_v_eci_km_s" in event:
                dv = np.asarray(event["delta_v_eci_km_s"], float)
                if dv.shape != (3,) or not np.isfinite(dv).all():
                    raise ValueError("Known impulse requires three finite ECI velocity increments")
            if (
                set(event) - {"delta_v_eci_km_s"} != {"time_s", "parameters"}
                or not np.isfinite(event["time_s"])
                or event["time_s"] <= 0
            ):
                raise ValueError("events require a positive epoch and parameter changes")
            for name, changes in event["parameters"].items():
                if name not in self.state_names[6:] or set(changes) - {
                    "estimate",
                    "spectral_density",
                    "model",
                    "correlation_time_s",
                    "mean",
                }:
                    raise ValueError("events may change only declared parameter masks/statistics")
        if any(a["time_s"] >= b["time_s"] for a, b in zip(self.events, self.events[1:])):
            raise ValueError("event epochs must be strictly increasing")
        self.boundaries = sorted(
            {e["time_s"] for e in self.events} | (self.schedule.breakpoints if self.schedule else set())
        )
        # Validate every resulting parameter configuration before executing.
        for t in [0.0, *[e["time_s"] for e in self.events]]:
            params = self.parameters_at(t)
            if any(params[j - 6].rate for j, _ in self.drift_pairs):
                raise ValueError("An integrated drift requires a non-decaying offset")

    def identity(self):
        backend = getattr(self.propagator, "numeric_backend", None)
        implementation = {}
        if backend == "rust":
            from sim.numeric_backend import orbit_binary_identity
            implementation["orbit_binary"] = orbit_binary_identity()
        return {
            "numeric_backend": backend,
            **implementation,
            "owner": __name__,
            **({"maneuver_control": self.schedule.control} if self.schedule else {}),
            "state_names": list(self.state_names),
            "parameters": [asdict(p) for p in self.parameters],
            "events": self.events,
            "step_s": self.step_s,
            "acceleration_spectral_density": self.spectral_density.tolist(),
            "noise_model": ("substep_local_continuous_Van_Loan" if backend == "python"
                            else "substep_local_continuous_Lyapunov"),
            "deterministic_adaptive_sensitivity": "whole_interval_for_constant_zero_noise_states",
            "model": self.model_identity,
        }

    def parameters_at(self, t):
        params = list(self.parameters)
        for event in self.events:
            if event["time_s"] <= t:
                params = [replace(p, **event["parameters"].get(p.name, {})) for p in params]
        return params

    def update_mask(self, t):
        mask = np.array([True] * 6 + [p.estimate and p.active(t) for p in self.parameters_at(t)])
        if self.schedule:
            for i, start in self.schedule.activation.items():
                mask[i] &= t >= start
        return mask

    def boundary_at(self, t, previous_t):
        return any(previous_t < e["time_s"] <= t for e in self.events)

    def stabilize(self, covariance):
        # Preserve an already positive-definite covariance exactly. Repeated
        # eigendecomposition in fixed engineering units loses tiny orbital
        # directions beside broad, inactive station-bias priors on long arcs.
        result = np.asarray(covariance, dtype=float)
        result = 0.5 * (result + result.T)
        if not np.all(np.isfinite(result)) or np.any(np.diag(result) < 0):
            raise ValueError("augmented covariance has invalid variances")
        positive = np.diag(result) > 0
        if np.any(result[~positive, :] != 0) or np.any(result[:, ~positive] != 0):
            raise ValueError("augmented covariance couples a zero-variance coordinate")
        if not np.any(positive):
            return result
        scales = np.sqrt(np.diag(result)[positive])
        normalized = result[np.ix_(positive, positive)] / np.outer(scales, scales)
        try:
            np.linalg.cholesky(normalized)
            return result
        except np.linalg.LinAlgError:
            eig, vectors = np.linalg.eigh(normalized)
        if eig[0] < -1e-10 * len(scales):
            raise ValueError("augmented covariance lost positive semidefiniteness")
        result[np.ix_(positive, positive)] = ((vectors * np.maximum(eig, 0.0)) @ vectors.T) * np.outer(scales, scales)
        return 0.5 * (result + result.T)

    def force_inputs(self, state):
        ctx, env = self.context, dict(self.environment)
        for p, value in zip(self.parameters, state[6:], strict=True):
            if p.kind in {"cd_scale", "srp_scale"}:
                if value <= 0:
                    raise ValueError("estimated physical force scales must remain positive")
                if p.kind == "cd_scale":
                    ctx = replace(ctx, cd=self.context.cd * value)
                    env["drag_coefficient"] = ctx.cd
                else:
                    ctx = replace(ctx, cr=self.context.cr * value)
        return ctx, env

    def _active_slots(self, parameters, epoch):
        offsets = {i: j for j, i in self.drift_pairs}
        return [(i, p.mean, p.rate, p.spectral_density, offsets.get(i))
                for i, p in enumerate(parameters, 6) if p.active(epoch)]

    def _map(self, state, t, h, parameters):
        if parameters and getattr(self.propagator, "numeric_backend", None) == "rust":
            from sim.rust_estimation_backend import augmented_trials

            mid, end = augmented_trials(state, (), h, self._active_slots(parameters, t + h / 2))[0]
            return self._advance_trial(mid, end, t, h)
        middle, end = state.copy(), state.copy()
        for i, p in enumerate(parameters, 6):
            if not p.active(t + h / 2):
                continue
            middle[i] = p.mean + (state[i] - p.mean) * np.exp(-p.rate * h / 2)
            end[i] = p.mean + (state[i] - p.mean) * np.exp(-p.rate * h)
        for j, i in self.drift_pairs:
            p = parameters[i - 6]
            if not p.active(t + h / 2):
                continue
            integral = h if not p.rate else -np.expm1(-p.rate * h) / p.rate
            end[j] += p.mean * h + (state[i] - p.mean) * integral
        return self._advance_trial(middle, end, t, h)

    def _advance_trial(self, middle, end, t, h):
        ctx, env = self.force_inputs(middle)
        # Adaptive step history must not leak from a preceding sensitivity trial.
        prop = copy.copy(self.propagator)
        prop._rkf78_h_next = prop._rkf78_last_t_s = None
        end[:6] = prop.propagate(
            x_eci=middle[:6].copy(),
            dt_s=h,
            t_s=t,
            command_accel_eci_km_s2=self.schedule.acceleration(middle, t + h / 2) if self.schedule else np.zeros(3),
            env=env,
            ctx=ctx,
        )
        self.last_numeric_path = getattr(prop, "last_numeric_path", None)
        if self.last_numeric_path:
            self.last_numeric_paths.add(self.last_numeric_path)
        return end

    def _transition_step(self, x, t, h, parameters):
        validate_central_steps(x, self.steps)
        if len(x) == 6 and self.schedule is None and getattr(self.propagator, "numeric_backend", None) == "rust":
            from sim.rust_relative_backend import finite_difference_stm, try_orbit_trial_batch

            rows = np.vstack([x, *[x + sign * dx for dx in np.diag(self.steps) for sign in (1, -1)]])
            trials = try_orbit_trial_batch(self.propagator, rows, [h], self.context)
            if trials is not None:
                self.last_numeric_path = self.propagator.last_numeric_path
                self.last_numeric_paths.add(self.last_numeric_path)
                return trials[0], finite_difference_stm(trials[1:].reshape(6, 12), self.steps)
            # Full force plans and adaptive propagators must evaluate each
            # perturbation with its own reset integration history.
            nominal = self._map(x, t, h, parameters)
            samples = np.array([self._map(row, t, h, parameters) for row in rows[1:]])
            return nominal, finite_difference_stm(samples.reshape(6, 12), self.steps)
        if getattr(self.propagator, "numeric_backend", None) == "rust":
            from sim.rust_estimation_backend import augmented_transition, augmented_trials

            trials = augmented_trials(x, self.steps, h, self._active_slots(parameters, t + h / 2))
            # Clock and station states do not affect the force model.
            batch = None
            if not self.schedule and not any(p.kind in {"cd_scale", "srp_scale"} for p in parameters):
                from sim.rust_relative_backend import try_orbit_trial_batch

                batch = try_orbit_trial_batch(self.propagator, trials[:13, 0, :6], [h], self.context)
            if batch is None:
                for mid, end in trials:
                    self._advance_trial(mid, end, t, h)
            else:
                trials[:13, 1, :6] = batch
                trials[13:, 1, :6] = batch[0]
                self.last_numeric_path = self.propagator.last_numeric_path
                self.last_numeric_paths.add(self.last_numeric_path)
            return trials[0, 1].copy(), augmented_transition(self.steps, trials[1:, 1])
        nominal = self._map(x, t, h, parameters)
        phi = np.empty((len(x), len(x)))
        for i, step in enumerate(self.steps):
            plus, minus = x.copy(), x.copy()
            plus[i] += step
            minus[i] -= step
            phi[:, i] = (self._map(plus, t, h, parameters) - self._map(minus, t, h, parameters)) / (2 * step)
        return nominal, phi

    def _generator(self, state, t, parameters):
        n = len(state)
        # Noise is linearized at a different state. Only the Cartesian
        # and force-scale slots are differenced for acceleration.
        axes = [*range(6), *(i for i, p in enumerate(parameters, 6) if p.kind in {"cd_scale", "srp_scale"})]
        validate_central_steps(state[axes], self.steps[axes])
        if getattr(self.propagator, "numeric_backend", None) == "rust":
            from sim.rust_estimation_backend import augmented_generator, augmented_trials

            samples = np.zeros((n, 2, 3))
            trials = augmented_trials(state, self.steps, 0., ())[1:, 0].reshape(n, 2, n)
            for i, pair in enumerate(trials):
                if i >= 6 and parameters[i - 6].kind not in {"cd_scale", "srp_scale"}:
                    continue
                for j, trial in enumerate(pair):
                    ctx, env = self.force_inputs(trial)
                    samples[i, j] = self.propagator.acceleration_at(
                        t_s=t, x_eci=trial[:6], command_accel_eci_km_s2=np.zeros(3), env=env, ctx=ctx
                    )
            return augmented_generator(self.steps, samples, self.spectral_density, self._active_slots(parameters, t))
        a, q = np.zeros((n, n)), np.zeros((n, n))
        a[:3, 3:6] = np.eye(3)
        q[3:6, 3:6] = np.diag(self.spectral_density)
        for i, step in enumerate(self.steps):
            # Measurement-only states cannot change the acceleration.
            if i >= 6 and parameters[i - 6].kind not in {"cd_scale", "srp_scale"}:
                continue
            accelerations = []
            for sign in (1, -1):
                trial = state.copy()
                trial[i] += sign * step
                ctx, env = self.force_inputs(trial)
                accelerations.append(
                    self.propagator.acceleration_at(
                        t_s=t, x_eci=trial[:6], command_accel_eci_km_s2=np.zeros(3), env=env, ctx=ctx
                    )
                )
            a[3:6, i] = (accelerations[0] - accelerations[1]) / (2 * step)
        for i, p in enumerate(parameters, 6):
            if not p.active(t):
                continue
            a[i, i], q[i, i] = -p.rate, p.spectral_density
        for j, i in self.drift_pairs:
            if parameters[i - 6].active(t):
                a[j, i] = 1.0
        return a, q

    def _impulse(self, state, epoch, direction, transition=None, noise=None):
        if self.schedule:
            self.schedule.jump(state, epoch, direction, transition, noise)
        # The state exactly at an event is post-impulse. A prescribed
        # additive ECI velocity jump has identity state transition.
        for event in self.events:
            if "delta_v_eci_km_s" in event and abs(event["time_s"] - epoch) < 1e-10:
                state[3:6] += direction * np.asarray(event["delta_v_eci_km_s"])

    def at_offset(self, state, time_s, offset_s):
        """Deterministic ONP trajectory for retarded tracking events."""
        if not np.isfinite(offset_s):
            raise ValueError("Invalid tracking time offset")
        if self.schedule and any(
            min(time_s, time_s + offset_s) < epoch <= max(time_s, time_s + offset_s) and np.any(q)
            for epoch, (_, _, q) in self.schedule.jumps.items()
        ):
            raise ValueError("Light-time or clock correction crosses an unobserved impulse disturbance")
        if offset_s >= 0:
            return self.propagate_mean(state, time_s, offset_s)
        x = np.asarray(state, float).copy()
        t, stop = time_s, time_s + offset_s
        while t > stop + 1e-10:
            self._impulse(x, t, -1)
            boundary = max([stop, *[b for b in self.boundaries if b < t - 1e-10]])
            h = min(t - boundary, self.step_s)
            x = self._map(x, t, -h, self.parameters_at(t - h / 2))
            t -= h
        return x

    def predict(self, state, time_s, dt_s):
        return self._predict(state, time_s, dt_s, resolve_rtn=False)

    def with_rtn_acceleration(self, acceleration_km_s2):
        """Copy the six-state model with a constant empirical acceleration in moving RTN.

        ONP evaluates the direction at each force evaluation. This is an
        explicit empirical term and makes no assumption about its physical source.
        """
        if self.parameters or self.schedule or self.events:
            raise ValueError("empirical acceleration requires uncontrolled six-state dynamics")
        values = np.asarray(acceleration_km_s2, dtype=float)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("expected three finite RTN accelerations")
        prop = copy.copy(self.propagator)
        if any(isinstance(plugin, _RtnAcceleration) for plugin in prop.plugins):
            raise ValueError("empirical RTN acceleration already configured")
        prop.plugins = [*prop.plugins, _RtnAcceleration(tuple(map(float, values)))]
        return AugmentedONPDynamics(
            propagator=prop,
            context=self.context,
            environment=self.environment,
            step_s=self.step_s,
            acceleration_spectral_density=self.spectral_density.copy(),
            model_identity=dict(self.model_identity, empirical_acceleration_rtn_km_s2=values.tolist()),
        )

    def predict_rtn_response(self, state, time_s, dt_s):
        """Return the nominal state, transition, constant RTN force sensitivity and unit noise kernels.

        Columns of the 6x3 sensitivity map an acceleration constant in the
        moving RTN frame (km/s²) to a first-order Cartesian state change.
        Each 6x6 kernel maps a white acceleration density (km²/s³) on one
        of R, T and N to its state covariance. These are unit responses,
        independent of the configured spectral density. Use either a
        weighted sum of kernels or the ordinary predict noise, never both.
        """
        if (
            self.parameters
            or self.schedule
            or self.events
            or self.propagator.integrator in {"adaptive", "rkf78", "dopri5"}
        ):
            raise ValueError("RTN response requires fixed-step six-state dynamics without events or controls")
        return self._predict(state, time_s, dt_s, resolve_rtn=True)

    def _predict(self, state, time_s, dt_s, *, resolve_rtn):
        x = np.asarray(state, dtype=float).copy()
        if (
            x.shape != (len(self.state_names),)
            or not np.all(np.isfinite(x))
            or not np.isfinite(time_s + dt_s)
            or dt_s < 0
        ):
            raise ValueError("invalid augmented prediction state or interval")
        n = len(x)
        self.last_numeric_paths.clear()
        self.last_numeric_path = None
        self.last_noise_path = None
        backend = normalize_numeric_backend(getattr(self.propagator, "numeric_backend", None))
        noise_path = "rust_stochastic_integrals" if backend == "rust" else "python_van_loan"
        transition, noise = np.eye(n), np.zeros((n, n))
        if resolve_rtn:
            from sim.estimation.forecast_verification import _rtn_matrix

            sensitivity = np.zeros((6, 3))
            kernels = np.zeros((3, 6, 6))
        t, stop = float(time_s), float(time_s + dt_s)
        while t < stop - 1e-10:
            boundary = min([stop, *[b for b in self.boundaries if b > t + 1e-10]])
            parameters = self.parameters_at(t)
            # With constant parameters and no continuous noise, one adaptive
            # interval gives the same maintained dynamics without artificial
            # restart boundaries. Stochastic or time-varying states retain
            # the declared covariance integration grid.
            adaptive_interval = (
                self.propagator.integrator in {"adaptive", "rkf78", "dopri5"}
                and not np.any(self.spectral_density)
                and all(p.rate == 0 and p.spectral_density == 0 for p in parameters)
            )
            h = boundary - t if adaptive_interval else min(self.step_s, boundary - t)
            nominal, phi = self._transition_step(x, t, h, parameters)
            if resolve_rtn:
                middle = self._map(x, t, h / 2, parameters)
                a, _ = self._generator(middle, t + h / 2, parameters)
                axes = _rtn_matrix(middle)
                injection = np.zeros((6, 3))
                injection[3:] = axes.T
                # The ONP transition carries earlier increments. Integrate
                # all three new channels on the same frozen midpoint grid.
                channels = np.stack([np.outer(v, v) for v in injection.T])
                if backend == "rust":
                    from sim.rust_estimation_backend import stochastic_integrals

                    local, response = stochastic_integrals(a, channels, h, injection)
                else:
                    augmented = np.zeros((9, 9))
                    augmented[:6, :6] = a
                    augmented[:6, 6:] = injection
                    response = expm(augmented * h)[:6, 6:]
                    local = np.stack([discrete_noise(a, q, h, numeric_backend=backend) for q in channels])
                self.last_noise_path = noise_path
            elif np.any(self.spectral_density) or any(p.spectral_density for p in parameters):
                midpoint = self._map(x, t, h / 2, parameters)
                a, q = self._generator(midpoint, t + h / 2, parameters)
                local_noise = discrete_noise(a, q, h, numeric_backend=backend)
                self.last_noise_path = noise_path
            else:
                local_noise = np.zeros_like(noise)
            if backend == "rust":
                from sim.rust_estimation_backend import augmented_accumulate

                if resolve_rtn:
                    transition, sensitivity, kernels = augmented_accumulate(
                        phi, transition, kernels, local, sensitivity=sensitivity, response=response
                    )
                else:
                    transition, noise = augmented_accumulate(phi, transition, noise, local_noise)
            else:
                if resolve_rtn:
                    sensitivity = phi @ sensitivity + response
                    kernels = phi @ kernels @ phi.T + local
                else:
                    noise = phi @ noise @ phi.T + local_noise
                transition = phi @ transition
            x, t = nominal, t + h
            self._impulse(x, t, 1, transition, noise)
        if resolve_rtn:
            return x, transition, sensitivity, np.stack([self.stabilize(k) for k in kernels])
        return x, transition, self.stabilize(noise)

    def propagate_mean(self, state, time_s, dt_s):
        """Same ONP mean as prediction, without unnecessary covariance work."""
        x, t, stop = np.asarray(state, dtype=float).copy(), float(time_s), float(time_s + dt_s)
        if dt_s < 0 or not np.isfinite(stop):
            raise ValueError("mean propagation requires an ordered finite interval")
        while t < stop - 1e-10:
            boundary = min([stop, *[b for b in self.boundaries if b > t + 1e-10]])
            h = min(self.step_s, boundary - t)
            x = self._map(x, t, h, self.parameters_at(t))
            t += h
            self._impulse(x, t, 1)
        return x


def log_force_partials(design, drag_m2_kg, srp_m2_kg):
    """Chain effective ONP partials through common log area, mass, density, Cd and Cr factors."""
    partials = np.asarray(design, dtype=float)
    if partials.ndim != 2 or partials.shape[1] != 2 or not np.isfinite(partials).all():
        raise ValueError("Require finite drag and solar sensitivity columns")
    if not np.isfinite([drag_m2_kg, srp_m2_kg]).all() or min(drag_m2_kg, srp_m2_kg) <= 0:
        raise ValueError("Effective force parameters must be positive")
    drag, solar = partials.T * np.array([[drag_m2_kg], [srp_m2_kg]])
    return np.column_stack([drag + solar, -drag - solar, drag, drag, solar])


def canonical_digest(value: Any):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
