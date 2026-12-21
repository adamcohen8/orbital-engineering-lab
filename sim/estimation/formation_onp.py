"""Conditional formation fits using ONP for both spacecraft."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.elements import rv_to_coe_eci
from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin
from sim.earth_reference import EARTH_MU_KM3_S2 as MU
from sim.earth_reference import EARTH_RADIUS_KM
from sim.rust_relative_backend import eci_relative_to_ric_batch, ric_relative_to_eci_batch, try_orbit_trial_batch
from sim.utils.frames import ric_dcm_ir_from_rv

from .formation_arcs import array
from .relative_onp_variational import _interval_widths
from .structure_fits import formation_bases

_CONDITIONS = (
    "Earth ONP conditional on a fixed epoch chief. Rectangular RIC uses the position/velocity-only "
    "frame rate. Constrained families impose equal osculating two-body energy at epoch. Initial geometry "
    "does not establish persistence or control. Covariance is local and excludes force and chief uncertainty."
)

LIMITATIONS = "Passive " + _CONDITIONS
CONFIGURED_LIMITATIONS = "Configured " + _CONDITIONS + " Commands and vehicle properties are fixed hypotheses."


def _check_orbits(states):
    r, v = states[:, :3], states[:, 3:]
    radii = np.linalg.norm(r, axis=1)
    if (
        not np.isfinite(states).all()
        or np.any(radii <= EARTH_RADIUS_KM)
        or np.any(np.linalg.norm(np.cross(r, v), axis=1) < 1e-8)
        or np.any(np.sum(v * v, axis=1) >= 2 * MU / radii)
    ):
        raise ValueError("Require bound Earth orbits above the reference radius at sampled epochs")


def _check_perigee(state):
    elements = rv_to_coe_eci(state[:3], state[3:])
    if elements.a_km * (1 - elements.ecc) <= EARTH_RADIUS_KM:
        raise ValueError("Initial osculating orbit intersects Earth")


def _trials(chief, name, basis, parameters):
    """Differentiate the constrained epoch map as well as the subsequent flow."""
    steps = np.full(len(parameters), 1e-3)  # km, including both scaled velocity quadratures
    if name == "free":
        steps[3:] = 1e-6  # km/s
    offsets = np.diag(steps)
    trials = np.vstack((parameters, parameters + offsets, parameters - offsets))
    relative = trials @ basis.T
    deputies = ric_relative_to_eci_batch(relative, np.broadcast_to(chief, relative.shape))
    if name != "free":
        # Solve the energy constraint for inertial velocity along the chief I axis.
        # Use the co-directional root. Its circular-chief tangent is ydot = -2 n x.
        along = ric_dcm_ir_from_rv(chief[:3], chief[3:])[:, 1]
        speed_sq = chief[3:] @ chief[3:] + 2 * MU * (
            1 / np.linalg.norm(deputies[:, :3], axis=1) - 1 / np.linalg.norm(chief[:3])
        )
        velocity = deputies[:, 3:]
        component = velocity @ along
        remaining = speed_sq - np.sum((velocity - component[:, None] * along) ** 2, axis=1)
        if np.any(remaining <= 0):
            raise ValueError("No regular co-directional equal-energy solution")
        correction = np.sqrt(remaining) - component
        relative[:, 4] += correction
        velocity += correction[:, None] * along
    return relative, np.vstack((chief, deputies)), steps


def _history(initial, propagate, count):
    relative, seeds, steps = initial
    _check_orbits(seeds)
    _check_perigee(seeds[1])
    history = [relative]
    for states in propagate(seeds, count):
        _check_orbits(states)
        history.append(eci_relative_to_ric_batch(states[1:], np.broadcast_to(states[0], states[1:].shape)))
    samples = np.stack(history, axis=1).reshape(len(relative), -1)
    plus, minus = np.split(samples[1:], 2)
    return samples[0], (plus - minus).T / (2 * steps)


def _fit(name, basis, chief, propagate, states, factor, n):
    count = len(states)
    dimension = basis.shape[1]
    # Use the observed PV at epoch as the local seed. The dependent along-track
    # velocity is supplied by the energy constraint for every restricted family.
    scale = np.array([1, 1, 1, 1 / n, 0 if name != "free" else 1 / n, 1 / n])
    seed = np.linalg.lstsq(scale[:, None] * basis, scale * states[0], rcond=None)[0]

    @lru_cache(maxsize=1)
    def evaluate(parameters):
        initial = _trials(chief, name, basis, np.asarray(parameters))
        pv, jac = _history(initial, propagate, count)
        weighted = solve_triangular(factor, np.column_stack((pv - states.ravel(), jac)), lower=True)
        return weighted[:, 0], weighted[:, 1:]

    result = least_squares(
        lambda x: evaluate(tuple(x))[0], seed, jac=lambda x: evaluate(tuple(x))[1], x_scale="jac", max_nfev=40
    )
    singular = np.linalg.svd(result.jac, compute_uv=False)
    rank = int(np.sum(singular > singular[0] * 1e-11))
    record = dict(id=name, dimension=dimension, rank=rank, singular_values=singular.tolist(), evaluations=result.nfev)
    if not result.success:
        return dict(record, status="failed", reason="ONP discovery fit did not converge")
    if rank < dimension:
        return dict(record, status="unobservable", reason="Rank-deficient discovery fit")

    # Replay the same integration breaks through discovery and both future
    # windows. Only the whitened discovery Jacobian enters the inverse.
    pv, jac = _history(_trials(chief, name, basis, result.x), propagate, None)
    inverse = np.linalg.pinv(result.jac, rcond=1e-11)
    epoch_root = jac[:6] @ inverse
    forecast_root = jac[6 * count :] @ inverse
    if name not in ("free", "offset"):
        a, b = result.x[1:3]
        record["radial_amplitude_km"] = float(np.hypot(a, b))
        record["radial_phase_rad"] = float(np.arctan2(b, a)) if np.hypot(a, b) > 1e-10 else None
    return dict(
        record,
        status="fitted",
        parameters=result.x.tolist(),
        parameter_covariance=(inverse @ inverse.T).tolist(),
        fit_nis=float(2 * result.cost),
        initial_state=pv[:6].tolist(),
        initial_covariance=(epoch_root @ epoch_root.T).tolist(),
        residuals=(states - pv.reshape(-1, 6)[:count]).tolist(),
        predictions=pv.reshape(-1, 6)[count:].tolist(),
        prediction_covariance=(forecast_root @ forecast_root.T).tolist(),
    )


def fit_onp_formation(
    times,
    states,
    noise,
    future,
    mean_motion_rad_s,
    *,
    chief_initial_state_eci_km_s,
    force_model,
    integration_substep_s,
    epoch_utc=None,
    objects=None,
    families=None,
):
    """Fit the epoch geometries under a common, pinned Earth force model."""
    chief = array(chief_initial_state_eci_km_s, (6,))
    if any(isinstance(value, (bool, np.bool_)) for value in chief_initial_state_eci_km_s):
        raise ValueError("Require numeric chief PV components")
    _check_orbits(chief[None, :])
    _check_perigee(chief)
    n = float(array(mean_motion_rad_s, ()))
    step = float(array(integration_substep_s, ()))
    if not np.isclose(n, np.sqrt(MU / np.linalg.norm(chief[:3]) ** 3), rtol=1e-6, atol=0):
        raise ValueError("Use the circular reference mean motion at the supplied chief radius")
    if not isinstance(force_model, dict) and force_model not in ("two_body", "j2"):
        raise ValueError("ONP formation force_model requires two_body, j2 or a configuration")
    durations = np.diff(np.r_[times, future])
    if not 0 < step <= 30 or step < future[-1] / 20000 or np.sum(np.ceil(durations / step)) > 20000:
        raise ValueError("Use a positive ONP substep up to 30 seconds and at most 20000 integration steps")
    if np.any(durations <= 1e-12):
        raise ValueError("ONP sample spacing must exceed the interval resolution")
    bases = formation_bases(n)
    if families is not None:
        if (
            not isinstance(families, list)
            or not all(isinstance(f, str) for f in families)
            or "free" not in families
            or len(families) < 2
            or len(set(families)) != len(families)
            or not set(families) <= bases.keys()
        ):
            raise ValueError("Require distinct ONP families with free and at least one geometry")
        bases = {name: basis for name, basis in bases.items() if name in families}
    if isinstance(force_model, dict):
        from .formation_forces import configured_pair

        epochs = np.r_[times, future]
        leader, follower = configured_pair(force_model, epoch_utc, objects, step, epochs)

        @lru_cache(maxsize=2)
        def chief_path(count):
            return leader.trajectory(chief, epochs[:count])

        def propagate(states, count):
            histories = [chief_path(count), *(follower.trajectory(x, epochs[:count]) for x in states[1:])]
            return np.stack(histories, axis=1)[1:]
    else:
        intervals = [_interval_widths(dt, step) for dt in durations]
        propagator = OrbitPropagator(
            integrator="rk4",
            numeric_backend="rust",
            plugins=[j2_plugin] if force_model == "j2" else [],
            acceleration_mode="off",
        )
        context = OrbitContext(mu_km3_s2=MU, mass_kg=1.0)

        def propagate(states, count):
            for widths in intervals if count is None else intervals[: count - 1]:
                states = try_orbit_trial_batch(propagator, states, widths, context)
                if states is None:
                    raise RuntimeError("ONP formation fits require the native RK4 orbit trial kernel")
                yield states

    factor = np.linalg.cholesky(noise)
    results = []
    for name, basis in bases.items():
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                row = _fit(name, basis, chief, propagate, states, factor, n)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            row = dict(id=name, status="failed", reason=str(exc))
        results.append(row)
    return results
