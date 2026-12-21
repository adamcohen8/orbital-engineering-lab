"""Conditional geometry fits for rectangular relative motion and periodic halo controls."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares, minimize_scalar

from sim.dynamics.orbit.relative_linear import RelativeLinearDynamics

from .formation_arcs import array
from .periodic_orbits import BRANCHES, SYSTEM, correct_member, propagate_states_with_stm, trajectory


def formation_bases(n):
    """Columns map the center and radial quadratures to the initial HCW state."""
    center = np.array([0, 1, 0, 0, 0, 0])
    a = np.array([1, 0, 0, 0, -2 * n, 0])
    b = np.array([0, 2, 0, n, 0, 0])
    c = np.array([0, 0, 1, 0, 0, 0])
    d = np.array([0, 0, 0, 0, 0, n])
    return dict(
        free=np.eye(6),
        offset=center[:, None],
        in_plane=np.column_stack((center, a, b)),
        bounded=np.column_stack((center, a, b, c, d)),
        circle_ic_positive=np.column_stack((center, a + 2 * c, b + 2 * d)),
        circle_ic_negative=np.column_stack((center, a - 2 * c, b - 2 * d)),
    )


def _linear_result(name, design, target, projection):
    parameters, _, rank, s = np.linalg.lstsq(design, target, rcond=1e-11)
    record = dict(id=name, rank=int(rank), dimension=len(parameters), singular_values=s.tolist())
    if rank < len(parameters):
        return dict(record, status="unobservable")
    inverse = np.linalg.pinv(design, rcond=1e-11)
    predictions = projection @ parameters
    root = projection @ inverse
    return dict(
        record,
        status="fitted",
        parameters=parameters.tolist(),
        parameter_covariance=(inverse @ inverse.T).tolist(),
        fit_nis=float(np.linalg.norm(design @ parameters - target) ** 2),
        predictions=predictions.reshape(-1, 6).tolist(),
        prediction_covariance=(root @ root.T).tolist(),
    )


def fit_formation(times, states, noise, future, mean_motion_rad_s):
    n = float(array(mean_motion_rad_s, ()))
    if n <= 0:
        raise ValueError("Positive chief mean motion required")
    dynamics = RelativeLinearDynamics.hcw(n, numeric_backend="python")
    history = np.vstack([dynamics.state_transition_matrix(t) for t in times])
    forecast = np.vstack([dynamics.state_transition_matrix(t) for t in future])
    factor = np.linalg.cholesky(noise)
    target = solve_triangular(factor, states.ravel(), lower=True)
    design = solve_triangular(factor, history, lower=True)
    results = []
    for name, basis in formation_bases(n).items():
        row = _linear_result(name, design @ basis, target, forecast @ basis)
        if row["status"] == "fitted":
            row["initial_state"] = (basis @ row["parameters"]).tolist()
            row["initial_covariance"] = (basis @ row["parameter_covariance"] @ basis.T).tolist()
            row["residuals"] = (states - (history @ row["initial_state"]).reshape(-1, 6)).tolist()
            if name not in ("free", "offset"):
                a, b = row["parameters"][1:3]
                row["radial_amplitude_km"] = float(np.hypot(a, b))
                row["radial_phase_rad"] = float(np.arctan2(b, a)) if np.hypot(a, b) > 1e-10 else None
        results.append(row)
    return results


def _phase(sample, period, times, states, whiten):
    def cost(fraction):
        residual = whiten((sample(times + fraction * period) - states).ravel())
        return float(residual @ residual)

    grid = np.arange(64) / 64
    scores = np.array([cost(f) for f in grid])
    minima = np.flatnonzero((scores <= np.roll(scores, 1)) & (scores <= np.roll(scores, -1)))
    fits = [
        minimize_scalar(cost, method="bounded", bounds=(grid[j] - 1 / 64, grid[j] + 1 / 64), options={"xatol": 1e-12})
        for j in sorted(minima, key=lambda j: scores[j])[:6]
    ]
    if not fits or not all(fit.success for fit in fits):
        raise ValueError("Unresolved phase sweep")
    return sorted((float(fit.fun), float(fit.x % 1)) for fit in fits)


def fixed_member_id(branch, z_offset_km):
    """Canonical coordinate in the bounded, signed section of a named branch."""
    offset = float(array(z_offset_km, ())) or 0.0
    if branch not in BRANCHES or abs(offset) > 100:
        raise ValueError("Require a supported halo branch within the local 100 km section")
    return f"{branch}@{offset!r}km"


def _halo(branch, times, states, whiten, future, refine, fixed_offset=None):
    offset = 0.0 if fixed_offset is None else fixed_offset
    member = correct_member(branch) if fixed_offset is None else correct_member(branch, z_offset_km=offset)
    period = member["data"]["period_s"]
    sample = trajectory(member)
    solutions = _phase(sample, period, times, states, whiten)
    score, phase = solutions[0]
    trace = [dict(offset_km=offset, phase_cycles=phase, nis=score, accepted=True)]

    def sensitivity(t):
        epoch = t + phase * period
        tangent = ((sample(epoch + 1) - sample(epoch - 1)) / 2).ravel()
        if not refine:
            return tangent[:, None]
        z_column = (shifted(t + phase * neighbor["data"]["period_s"]) - sample(epoch)).ravel() / step
        return np.column_stack((tangent, z_column))

    if refine:
        # Profile out phase after each correction. Always recompute covariance
        # at the accepted member, particularly near fast lunar passages.
        for iteration in range(7):
            step = -0.05 if offset > 0 else 0.05
            neighbor = correct_member(branch, z_offset_km=offset + step)
            shifted = trajectory(neighbor)
            if iteration == 6:
                break
            update = np.linalg.lstsq(
                whiten(sensitivity(times)), whiten((states - sample(times + phase * period)).ravel()), rcond=1e-11
            )[0]
            trial = float(np.clip(offset + update[1], -100, 100))
            if abs(trial - offset) < 1e-5:
                break
            revised = correct_member(branch, z_offset_km=trial)
            revised_sample = trajectory(revised)
            revised_period = revised["data"]["period_s"]
            trials = _phase(revised_sample, revised_period, times, states, whiten)
            candidate, new_phase = trials[0]
            trace.append(dict(offset_km=trial, phase_cycles=new_phase, nis=candidate, accepted=candidate < score))
            if candidate >= score:
                break
            solutions = trials
            score, phase, member, sample, period, offset = (
                candidate,
                new_phase,
                revised,
                revised_sample,
                revised_period,
                trial,
            )
    design = whiten(sensitivity(times))
    if np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError("Ambiguous phase or member")
    inverse = np.linalg.pinv(design)
    root = sensitivity(future) @ inverse
    return dict(
        id=branch if fixed_offset is None else fixed_member_id(branch, offset),
        status="fitted",
        fit_nis=score,
        phase_cycles=phase,
        phase_profile=[dict(nis=v, phase_cycles=f) for v, f in solutions],
        residuals=(states - sample(times + phase * period)).tolist(),
        initial_state=sample(np.array([phase * period]))[0].tolist(),
        parameter_covariance=(inverse @ inverse.T).tolist(),
        parameter_units=["s", "km"] if refine else ["s"],
        phase_sigma_s=float(np.linalg.norm(inverse[0])),
        member=member,
        member_refinement=refine,
        refinement_trace=trace,
        at_member_bound=abs(offset) == 100,
        member_sigma_km=float(np.linalg.norm(inverse[1])) if refine else None,
        predictions=sample(future + phase * period).tolist(),
        prediction_covariance=(root @ root.T).tolist(),
        scope="Local linear uncertainty conditional on chosen phase basin and branch.",
    )


def _fit_free_halo_control(times, states, factor, future):
    """Warm-start long arcs without conditioning the free fit on a halo."""
    # A noisy first state can leave the local basin on an unstable arc.
    # Grow from at most half a primary revolution to the full discovery arc.
    # Cholesky prefixes whiten the matching marginal. Only the final solve
    # supplies the estimate and covariance, so no sample is counted twice.
    sizes = [len(times)]
    while times[sizes[-1] - 1] * SYSTEM.mean_motion_rad_s > np.pi and sizes[-1] > 3:
        sizes.append((sizes[-1] + 1) // 2)
    seed = states[0]
    trace = []
    for count in reversed(sizes):
        result = _solve_free_arc(times[:count], states[:count], factor[: 6 * count, : 6 * count], seed)
        rank = int(np.linalg.matrix_rank(result.jac))
        trace.append(dict(rows=count, evaluations=result.nfev, success=result.success, rank=rank))
        if result.success and rank == 6:
            seed = result.x
    if not result.success:
        return dict(id="free", status="failed", reason="Free-state solver did not converge", fit_trace=trace)
    if rank < 6:
        return dict(id="free", status="unobservable", reason="Rank-deficient state fit", fit_trace=trace)
    prediction, stm = propagate_states_with_stm(result.x, future)
    inverse = np.linalg.pinv(result.jac)
    root = stm.reshape(-1, 6) @ inverse
    return dict(
        id="free",
        status="fitted",
        fit_trace=trace,
        fit_nis=float(2 * result.cost),
        initial_state=result.x.tolist(),
        residuals=(-(factor @ result.fun).reshape(-1, 6)).tolist(),
        initial_covariance=(inverse @ inverse.T).tolist(),
        predictions=prediction.tolist(),
        prediction_covariance=(root @ root.T).tolist(),
    )


def _solve_free_arc(times, states, factor, seed):
    @lru_cache(maxsize=1)
    def evaluate(state):
        pv, stm = propagate_states_with_stm(state, times)
        residual = (pv - states).ravel()
        weighted = solve_triangular(factor, np.column_stack((residual, stm.reshape(-1, 6))), lower=True)
        return weighted[:, 0], weighted[:, 1:]

    return least_squares(
        lambda x: evaluate(tuple(x))[0],
        seed,
        jac=lambda x: evaluate(tuple(x))[1],
        x_scale="jac",
        max_nfev=24,
    )


def fit_halos(times, states, noise, future, branches, refine_member, members=None):
    if (
        not isinstance(branches, list)
        or not (branches or members)
        or len(set(branches)) != len(branches)
        or not set(branches) <= BRANCHES.keys()
        or type(refine_member) is not bool
    ):
        raise ValueError("Choose distinct supported halo branches and boolean member refinement")
    if members is None:
        members = []
    if (
        not isinstance(members, list)
        or len(members) > 128
        or (len(branches) + len(members) + 1) * (6 * len(future)) ** 2 > 8_000_000
    ):
        raise ValueError("Split the grid or shorten the forecast to fit the covariance budget")
    fixed = {}
    for m in members:
        if not isinstance(m, dict) or set(m) != {"branch", "z_offset_km"}:
            raise ValueError("A fixed member requires branch and z_offset_km")
        key = fixed_member_id(**m)
        if key in fixed or (not refine_member and m["branch"] in branches and m["z_offset_km"] == 0):
            raise ValueError("Duplicate fixed member")
        fixed[key] = (m["branch"], float(m["z_offset_km"]))
    factor = np.linalg.cholesky(noise)

    def whiten(x):
        return solve_triangular(factor, x, lower=True)

    rows = [_fit_free_halo_control(times, states, factor, future)]
    for key, (branch, offset) in [*((b, (b, None)) for b in branches), *fixed.items()]:
        try:
            rows.append(_halo(branch, times, states, whiten, future, refine_member and offset is None, offset))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            rows.append(dict(id=key, status="failed", reason=str(exc)))
    return rows


def predict_formation_policy(initial, mean_motion_rad_s, times_s, *, target_ric, max_accel_km_s2, navigation_bias):
    """Closed-loop hypotheses use simulated belief and the public sampled PD controller."""
    from sim.control.orbit.hcw_pd import HCWPDController
    from sim.core.models import StateBelief
    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
    from sim.utils.frames import ric_rect_to_curv

    n = float(array(mean_motion_rad_s, ()))
    dynamics = RelativeLinearDynamics.hcw(n, numeric_backend="python")
    radius = (EARTH_MU_KM3_S2 / n**2) ** (1 / 3)
    # For a circular reference the controller's local RIC basis is identical at every tick.
    chief = [radius, 0, 0, 0, n * radius, 0]
    target = array(target_ric, (6,))
    bias = array(navigation_bias, (6,))
    control = HCWPDController(max_accel_km_s2=float(array(max_accel_km_s2, ())), mean_motion_rad_s=n)
    state = array(initial, (6,))
    predictions = []
    decisions = []
    previous = 0.0
    for end in times_s:
        phi, g = dynamics.discrete_matrices(float(end) - previous)
        belief = state + bias
        control.desired_state_ric = dynamics.state_transition_matrix(previous) @ target
        packet = StateBelief(np.r_[ric_rect_to_curv(belief, radius), chief], np.zeros((12, 12)), previous)
        command = control.act(packet, previous, 0.0)
        accel = command.mode_flags["accel_ric_km_s2"]
        decisions.append(
            dict(time_s=previous, belief=belief.tolist(), target=control.desired_state_ric.tolist(), acceleration=accel)
        )
        state = phi @ state + g @ accel
        predictions.append(state)
        previous = float(end)
    return np.array(predictions), decisions


def policy_candidate(free, n, cutoff, future, policy):
    dynamics = RelativeLinearDynamics.hcw(n, numeric_backend="python")
    initial = dynamics.state_transition_matrix(cutoff) @ free["initial_state"]

    def path(x):
        return predict_formation_policy(x, n, future - cutoff, **policy)

    values, decisions = path(initial)
    step = np.array([1e-6] * 3 + [1e-9] * 3)
    jac = np.column_stack(
        [
            ((path(initial + d)[0] - path(initial - d)[0]) / (2 * h)).ravel()
            for d, h in zip(np.diag(step), step, strict=True)
        ]
    )
    stm = dynamics.state_transition_matrix(cutoff)
    p = stm @ np.array(free["initial_covariance"]) @ stm.T
    return dict(
        id="formation_feedback",
        status="fitted",
        predictions=values.tolist(),
        decisions=decisions,
        prediction_covariance=(jac @ p @ jac.T).tolist(),
        fit_nis=free["fit_nis"],
        scope="Hypothesized circular-chief controller engaged at cutoff with sampled, biased PV feedback. No event attribution.",
    )
