"""Within-gap ONP impulse profiles and local, correlated event uncertainty."""

from copy import deepcopy

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar

from sim.pro_tracking_od.continuous import validate_problem


def interval_response(model, state, start, end, response, epoch):
    if epoch == end:
        return response[:, 3:]
    before = model.propagate_mean(state, start, epoch - start)
    _, phi, _ = model.predict(before, epoch, end - epoch)
    return response @ phi[:, 3:]


def minimize_epoch(start, end, cost, *, initial=None):
    """Stay inside the selected gap and retain the incumbent on ties."""
    if end - start < 1e-4:
        raise ValueError("Continuous impulse search requires gaps of at least 0.1 ms")
    lower = start + 1e-6
    trials = {}

    def objective(t):
        t = float(t)
        if t not in trials:
            trials[t] = cost(t)
        return trials[t]

    if initial is not None:
        objective(initial)
    endpoint = objective(end)
    objective(lower)
    objective((start + end) / 2)
    fit = minimize_scalar(objective, bounds=(lower, end), method="bounded", options={"xatol": 0.01, "maxiter": 64})
    if not fit.success:
        raise ValueError("Impulse time search did not converge")
    return min(trials, key=trials.get), endpoint, len(trials)


def refine_interval(model, state, start, end, response, y):
    """Profile out all three velocity increments at each time in (start,end]."""
    trials = {}

    def cost(epoch):
        g = interval_response(model, state, start, end, response, epoch)
        dv, _, rank, _ = np.linalg.lstsq(g, y, rcond=1e-10)
        if rank != 3:
            raise ValueError("Rank-deficient impulse response")
        error = y - g @ dv
        trials[epoch] = (float(error @ error), dv.tolist())
        return trials[epoch][0]

    epoch, endpoint, _ = minimize_epoch(start, end, cost)
    error, dv = trials[epoch]
    return dict(
        kind="impulse",
        at_s=epoch,
        previous_epoch_s=start,
        first_affected_s=end,
        endpoint_weighted_sse=endpoint,
        weighted_sse=error,
        evaluations=len(trials),
        shortlisted=False,
        variant=dict(kind="impulse", at_s=epoch, delta_v_km_s=dv),
    )


def _event_partials(problem, model, state, start, end, at, index, timing):
    """Differentiate the first post-event state without crossing a measurement."""
    after = model.propagate_mean(state, start, at - start)
    velocity = np.eye(6)[:, 3:] if at == end else model.predict(after, at, end - at)[1][:, 3:]
    if not timing:
        return velocity
    # Shift the command through the same ONP boundary handling as the filter.
    # At an endpoint use the derivative from inside the selected gap.
    if end - start < 1e-4:
        raise ValueError("Insufficient separation for event-time sensitivity")
    half = min(0.5, (end - start) / 4)
    left = max(start + 1e-6, at - half)
    right = min(end, at + half)

    def shifted(epoch):
        shifted_problem = deepcopy(problem)
        shifted_problem["maneuver_control"]["commands"][index]["time_s"] = epoch
        shifted_model = validate_problem(shifted_problem)[2]
        return shifted_model.predict(state, start, end - start)[0]

    timing = (shifted(right) - shifted(left)) / (right - left)
    return np.column_stack((timing, velocity))


def _parameter_root(whitened):
    """Square root of inverse information, in native units, without normal equations."""
    scale = np.linalg.norm(whitened, axis=0)
    if np.any(scale == 0):
        raise ValueError("Unobservable fitted parameter")
    _, singular, vt = np.linalg.svd(whitened / scale, full_matrices=False)
    if singular[-1] <= singular[0] * 1e-10:
        raise ValueError("Rank-deficient parameter information")
    return (vt.T / singular) / scale[:, None]


def project_uncertainty(records, transitions, forecast_arcs, width, increments):
    """Map fitted parameter errors to all future observations, using the same Cartesian gains."""
    g = np.zeros((6, width))
    whitened = []
    for previous, row in zip(records[:-1], records[1:], strict=True):
        state_term, observation_term = increments(previous.filtered_state, previous.epoch_s, row.epoch_s)
        g = row.transition_from_previous @ g + state_term
        h = g + observation_term
        s = row.innovation_covariance
        whitened.append(solve_triangular(np.linalg.cholesky(s), h, lower=True))
        g = g - row.predicted_covariance @ np.linalg.solve(s, h)
    root = _parameter_root(np.vstack(whitened))
    sensitivity = []
    for phi, arc in zip(transitions, forecast_arcs, strict=True):
        state_term, observation_term = increments(*arc)
        g = phi @ g + state_term
        sensitivity.append(g + observation_term)
    projected = np.vstack(sensitivity) @ root
    return root, projected @ projected.T


def impulse_uncertainty(problem, model, records, variant, transitions, *, timing, forecast_arcs):
    """Project parameter error through the discovery updates and the frozen forecasts."""
    events = variant.get("events", [variant])
    starts = [next(i for i, r in enumerate(records) if r.epoch_s >= e["at_s"]) for e in events]
    if len(set(starts)) != len(starts):
        raise ValueError("Require separate observed gaps for fitted impulses")
    if any(not np.linalg.norm(e["delta_v_km_s"]) for e in events):
        raise ValueError("Zero impulse has no identifiable event time")
    width = 4 if timing else 3
    dimension = width * len(events)

    def increments(state, start, end):
        block = np.zeros((6, dimension))
        for k, event in enumerate(events):
            at = event["at_s"]
            if start < at <= end:
                block[:, width * k : width * (k + 1)] = _event_partials(
                    problem, model, state, start, end, at, k, timing
                )
        if "next_event" in variant:
            at = variant["next_event"]["at_s"]
            if start < at <= end:
                # The forecast correction depends on the historical fit.
                # Combine the responses before projecting to keep cross terms.
                partials = _event_partials(problem, model, state, start, end, at, len(events), timing)
                block += partials @ np.asarray(variant["repeat_jacobian"])
        return block, 0

    root, increment = project_uncertainty(records, transitions, forecast_arcs, dimension, increments)
    covariance = root @ root.T
    summaries = []
    for k, i in enumerate(starts):
        at = events[k]["at_s"]
        dv = np.array(events[k]["delta_v_km_s"])
        magnitude = np.linalg.norm(dv)
        start, end = records[i - 1].epoch_s, records[i].epoch_s
        time_sigma = float(np.linalg.norm(root[width * k])) if timing else None
        magnitude_sigma = float(np.linalg.norm((dv / magnitude) @ root[width * (k + 1) - 3 : width * (k + 1)]))
        flags = []
        if timing and (at - time_sigma <= start or at + time_sigma > end):
            flags.append("time_sigma_crosses_observation")
        if magnitude <= 2 * magnitude_sigma:
            flags.append("weak_magnitude")
        summaries.append(
            dict(
                interval_s=[start, end],
                time_sigma_s=time_sigma,
                magnitude_m_s=float(magnitude * 1000),
                magnitude_sigma_m_s=magnitude_sigma * 1000,
                flags=flags,
            )
        )
    names = ["at_s", "dv_x_km_s", "dv_y_km_s", "dv_z_km_s"]
    if not timing:
        names = names[1:]
    uncertainty = dict(method="local_innovation_information", covariance=covariance.tolist())
    if len(events) == 1:
        uncertainty.update(
            **summaries[0],
            parameter_order=names,
            scope="Local to the selected observation gap and impulse model. No search or model uncertainty.",
        )
    else:
        uncertainty.update(
            events=summaries,
            parameter_order=[f"event_{k}.{name}" for k in range(len(events)) for name in names],
            scope="Conditional on the event count, gaps and frame rotations. No cycle jitter or model uncertainty.",
        )
    return uncertainty, increment
