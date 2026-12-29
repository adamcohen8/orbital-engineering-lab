"""ONP histories and shared-OD covariance transitions, including an impulse map."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from sim.analysis.conjunction_geometry import StateHistory
from sim.analysis.conjunction_probability import ric_basis
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2, EARTH_RADIUS_KM
from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin
from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.numeric_backend import normalize_numeric_backend


def _next_step_epoch(time_s: float, duration_s: float, step_s: float, burn_time_s: float | None) -> float:
    end_s = min(time_s + step_s, duration_s)
    if burn_time_s is not None and time_s < burn_time_s < end_s:
        return burn_time_s
    return end_s


def count_propagation_steps(duration_s: float, step_s: float, burn_time_s: float | None = None) -> int:
    """Count the intervals traversed on a validated propagation time grid."""
    time_s = 0.0
    steps = 0
    while time_s < duration_s:
        time_s = _next_step_epoch(time_s, duration_s, step_s, burn_time_s)
        steps += 1
    return steps


def dynamics(problem, obj, *, numeric_backend="rust"):
    backend = normalize_numeric_backend(numeric_backend)
    prop = OrbitPropagator(
        integrator="rk4", numeric_backend=backend, plugins=[j2_plugin] if problem["force_model"] == "j2" else []
    )
    return AugmentedONPDynamics(
        propagator=prop,
        context=OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=100),
        environment={},
        step_s=problem["step_s"],
        acceleration_spectral_density=obj["acceleration_spectral_density_km2_s3"],
    )


def impulse(state, burn):
    """Same instantaneous ECI/RIC impulse convention as public targeting."""
    x = np.asarray(state, dtype=float).copy()
    basis = ric_basis(x) if burn["frame"] == "ric" else np.eye(3)
    x[3:] += basis @ np.asarray(burn["delta_v_m_s"]) / 1000
    return x


def impulse_covariance(state, cov, burn):
    # Differentiate the local RIC steering map, including state-dependent axes.
    jac = np.eye(6)
    if burn["frame"] == "ric":
        for i, h in enumerate([1e-3] * 3 + [1e-6] * 3):
            plus, minus = state.copy(), state.copy()
            plus[i] += h
            minus[i] -= h
            jac[:, i] = (impulse(plus, burn) - impulse(minus, burn)) / (2 * h)
    basis = ric_basis(state) if burn["frame"] == "ric" else np.eye(3)
    g = np.vstack((np.zeros((3, 3)), basis / 1000))
    out = jac @ cov @ jac.T + g @ np.asarray(burn["execution_covariance_m2_s2"]) @ g.T
    return impulse(state, burn), 0.5 * (out + out.T), jac


@dataclass
class UncertainHistory:
    history: StateHistory
    covariances: list
    incoming_covariances: list
    dynamics: AugmentedONPDynamics
    burn_jacobian: list | None

    def at(self, time_s, *, side="right"):
        if side not in {"left", "right"}:
            raise ValueError("covariance history side must be 'left' or 'right'")
        ts = np.asarray(self.history.times_s)
        i = max(0, int(np.searchsorted(ts, time_s, side="right")) - 1)
        if not np.isfinite(time_s) or time_s < ts[0] or time_s > ts[-1]:
            raise ValueError("covariance extrapolation is forbidden")
        state = np.array(self.history.states_eci_km_km_s[i])
        cov = np.array(self.covariances[i])
        if time_s == ts[i]:
            if side == "left":
                state[3:] = self.history.incoming_velocities_eci_km_s[i]
                cov = np.array(self.incoming_covariances[i])
            return state, cov
        x, phi, q = self.dynamics.predict(state, float(ts[i]), time_s - ts[i])
        return x, self.dynamics.stabilize(phi @ cov @ phi.T + q)


def propagate(problem, obj, *, burn=None, covariance=True, state=None, numeric_backend="rust"):
    return _propagate(
        problem, obj, burn=burn, covariance=covariance, state=state, numeric_backend=numeric_backend
    )


def _mean_coast(dyn, state, start, duration, burn):
    """Batch full RK4 steps after dispatch. None selects scalar for the remaining coast."""
    if (
        type(dyn) is not AugmentedONPDynamics or dyn.last_numeric_path != "rust_native_zonal"
        or dyn.parameters or dyn.schedule is not None or dyn.events
        or type(dyn.propagator) is not OrbitPropagator or dyn.propagator.integrator != "rk4"
        or np.geterr() != {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
        or type(start) is not float or type(duration) not in (int, float)
        or (burn is not None and type(burn) not in (int, float))
    ):
        return None
    plugins = dyn.propagator.plugins
    if plugins and (len(plugins) != 1 or plugins[0] is not j2_plugin):
        return None

    # Never cross an impulse, a fractional final step, or a rounded epoch
    # where propagate_mean would see a different width or no step at all.
    stop = min(burn, duration) if burn is not None and start <= burn else duration
    step, count = dyn.step_s, 0
    while count < 4096:
        end = start + step
        if end > stop or end - start != step or not start < end - 1e-10:
            break
        count += 1
        start = end
    if count < 2:
        return iter(())

    from sim.rust_orbit_backend import _extension, propagate_history_eci

    native = _extension()
    packed = getattr(native, "propagate_history_eci_bytes", None)
    if not callable(packed if packed is not None else getattr(native, "propagate_history_eci", None)):
        return None
    try:
        rows = propagate_history_eci(
            state, step, count, dyn.context.mu_km3_s2,
            include_j2=bool(plugins), command_accel_eci_km_s2=np.zeros(3),
        )
    except ValueError:
        # Replay in order so e.g. an earlier Earth intersection wins over
        # a later invalid native state in the same proposed block.
        return None
    return iter(rows[1:])


def _propagate(problem, obj, *, burn, covariance, state, numeric_backend, previous=None):
    dyn = dynamics(problem, obj, numeric_backend=numeric_backend)
    burn_time_s = None if burn is None else burn["time_s"]
    x = np.array(obj["state_eci_km_km_s"] if state is None else state, dtype=float)
    p = np.array(obj["uncertainty"]["covariance"])
    ts, xs, ps, incoming, incoming_ps = [], [], [], [], []
    t, jac = 0.0, None
    coast = None
    if covariance is False and type(problem) is dict and type(problem["step_s"]) in (int, float):
        coast = iter(())
    if previous is not None:
        # Search trials differ only in the primary impulse. Restart strictly
        # before BOTH burns: an inserted fractional knot is not a grid point
        # and a coincident knot would carry the previous outgoing velocity.
        previous_burn, prior = previous
        h = prior.history
        i = bisect_left(h.times_s, min(burn_time_s, previous_burn)) - 1
        if i > 0:
            t = h.times_s[i]
            x = np.array(h.states_eci_km_km_s[i])
            p = np.array(prior.covariances[i])
            ts = list(h.times_s[:i])
            xs = list(h.states_eci_km_km_s[:i])
            incoming = list(h.incoming_velocities_eci_km_s[:i])
            ps = prior.covariances[:i]
            incoming_ps = prior.incoming_covariances[:i]
    while True:
        if not np.all(np.isfinite(x)) or np.linalg.norm(x[:3]) <= EARTH_RADIUS_KM:
            raise ValueError("nonfinite or Earth-intersecting history outside conjunction model envelope")
        pre, pre_p = x.copy(), p.copy()
        # The step planner inserts the exact burn epoch. A tolerance here
        # can fire twice when a scheduled sample falls just before the burn.
        if burn is not None and t == burn_time_s:
            if covariance:
                x, p, j = impulse_covariance(x, p, burn)
                jac = j.tolist()
            else:
                x = impulse(x, burn)
        ts.append(t)
        xs.append(x.copy())
        incoming.append(pre[3:].copy())
        ps.append(p.tolist())
        incoming_ps.append(pre_p.tolist())
        if t >= problem["duration_s"]:
            break
        end = _next_step_epoch(t, problem["duration_s"], problem["step_s"], burn_time_s)
        if covariance:
            x, phi, q = dyn.predict(x, t, end - t)
            p = dyn.stabilize(phi @ p @ phi.T + q)
        else:
            # Keep all per-epoch validity checks and both sides of every
            # impulse. Only replace repeated native calls on the same coast.
            row = next(coast, None) if coast is not None else None
            if row is None:
                x = dyn.propagate_mean(x, t, end - t)
                if coast is not None and end < problem["duration_s"]:
                    coast = _mean_coast(dyn, x, end, problem["duration_s"], burn_time_s)
            else:
                x = row.copy()
        t = end
    h = StateHistory.from_arrays(ts, xs, incoming_velocities_eci_km_s=incoming)
    return UncertainHistory(h, ps, incoming_ps, dyn, jac)


def _burn_search_propagator():
    """Share successful histories only within one fixed, validated burn search."""
    secondaries = {}
    primary = None

    def trial(problem, obj, *, numeric_backend, burn=None):
        nonlocal primary
        if burn is None:
            key = obj["object_id"]
            if key not in secondaries:
                secondaries[key] = propagate(problem, obj, numeric_backend=numeric_backend)
            return secondaries[key]

        result = _propagate(
            problem, obj, burn=burn, covariance=True, state=None, numeric_backend=numeric_backend,
            previous=primary,
        )
        if primary is None or burn["time_s"] > primary[0]:
            primary = burn["time_s"], result
        return result

    return trial
