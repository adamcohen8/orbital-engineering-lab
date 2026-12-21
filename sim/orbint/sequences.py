"""Bounded joint impulse search, order selection and a one-cycle recurrence test."""

from itertools import combinations
from math import comb, log

import numpy as np
from scipy.stats import chi2

from sim.pro_tracking_od.continuous import validate_problem
from sim.utils.frames import ric_dcm_ir_from_rv

from .refinement import interval_response, minimize_epoch

BEAM = 32
ENUMERATION_LIMIT = 16000


def slots(count, order):
    """Two affected samples before the next impulse, on a gap-index grid."""
    return comb(count - order + 1, order) if count >= 2 * order - 1 else 0


def _indices(count, order, parents):
    if slots(count, order) <= ENUMERATION_LIMIT:
        for indices in combinations(range(2, count + 2), order):
            if all(b - a >= 2 for a, b in zip(indices, indices[1:])):
                yield indices
        return
    yield from sorted(
        {tuple(sorted((*p, i))) for p in parents for i in range(2, count + 2) if all(abs(i - j) >= 2 for j in p)}
    )


def _solve(y, blocks):
    design = np.column_stack(blocks)
    dv, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-10)
    if rank != design.shape[1]:
        return None
    residual = y - design @ dv
    return float(residual @ residual), dv.reshape(-1, 3)


def _refine(y, model, states, responses, times, indices, middle):
    # Coordinate descent over gaps. At every evaluation solve *all* velocity
    # components simultaneously, so earlier events can change with later ones.
    epochs = [(times[i - 1] + times[i]) / 2 if middle else times[i] for i in indices]
    blocks = [middle[i] if middle else responses[:, i, :3] for i in indices]
    evaluations = 0
    for _ in range(2):
        for k, i in enumerate(indices):
            basis = np.column_stack((responses[:, i, 10:], responses[:, i, :3]))

            def block(t, i=i, basis=basis):
                return interval_response(model, states[i - 1], times[i - 1], times[i], basis, t)

            def cost(t, k=k, block=block):
                fit = _solve(y, [*blocks[:k], block(t), *blocks[k + 1 :]])
                if fit is None:
                    raise ValueError("Rank-deficient joint impulse refinement")
                return fit[0]

            epoch, _, calls = minimize_epoch(times[i - 1], times[i], cost, initial=epochs[k])
            epochs[k] = epoch
            blocks[k] = block(epoch)
            evaluations += calls
    return epochs, _solve(y, blocks), evaluations


def profiles(y, responses, times, model, states, max_events, per_family):
    """Shortlist by order. Bound large combinatorial grids before exact fits."""
    count = len(times) - 4
    parents = []
    levels = []
    retained = []
    # Screen a second phase before shortlisting. An off-grid change can
    # otherwise be assigned to the previous gap by the endpoint-only screen.
    midpoints = {}
    if states:
        for i in range(2, count + 2):
            basis = np.column_stack((responses[:, i, 10:], responses[:, i, :3]))
            midpoints[i] = interval_response(
                model, states[i - 1], times[i - 1], times[i], basis, (times[i - 1] + times[i]) / 2
            )
    for order in range(2, max_events + 1):
        candidates = []
        rejected = 0
        for indices in _indices(count, order, parents):
            fit = _solve(y, [responses[:, i, :3] for i in indices])
            other = _solve(y, [midpoints[i] for i in indices]) if midpoints else None
            use_middle = other is not None and (fit is None or other[0] < fit[0])
            if use_middle:
                fit = other
            if fit is None:
                rejected += 1
                continue
            candidates.append((fit[0], indices, fit[1], use_middle))
        candidates.sort(key=lambda item: item[:2])
        parents = [indices for _, indices, _, _ in candidates[:BEAM]]
        levels.append(
            dict(
                order=order,
                possible=slots(count, order),
                searched=len(candidates) + rejected,
                rank_deficient=rejected,
                retained=len(candidates[:per_family]),
                phases_per_slot=2 if states else 1,
            )
        )
        for initial, indices, dv, use_middle in candidates[:per_family]:
            epochs = [times[i] for i in indices]
            error, calls = initial, 0
            if states:
                epochs, (error, dv), calls = _refine(
                    y, model, states, responses, times, indices, midpoints if use_middle else None
                )
            events = [dict(at_s=t, delta_v_km_s=v.tolist()) for t, v in zip(epochs, dv, strict=True)]
            retained.append(
                dict(
                    kind="sequence",
                    shortlisted=True,
                    weighted_sse=error,
                    grid_weighted_sse=initial,
                    start_phase="midpoint" if use_middle else "endpoint",
                    intervals_s=[[times[i - 1], times[i]] for i in indices],
                    evaluations=calls,
                    variant=dict(kind="sequence", events=events),
                )
            )
    return retained, levels


def penalized_score(variant, log_score, count):
    """BIC-style discovery heuristic. A time plus three components per impulse."""
    size = {"passive": 0, "density": 3, "bias": 7, "impulse": 4, "sequence": 4 * len(variant.get("events", []))}
    return log_score - 0.5 * size[variant["kind"]] * log(6 * count)


def diagnosis(problem, forecasts, plan, cutoff, horizon, margin, floor):
    """Withhold pattern claims unless discovery alone supports a repeated history."""
    if any("error" in f for f in forecasts):
        return dict(status="incomplete_fit")
    count = len(problem["measurements"])
    ranking = sorted(
        [
            dict(id=f["ids"][0], penalized_log_score=penalized_score(f["variant"], f["fit_log_score"], count))
            for f in forecasts
        ],
        key=lambda x: -x["penalized_log_score"],
    )
    result = dict(
        discovery_ranking=ranking,
        scope="Exploratory fit. One fixed next correction versus stopping. No objective inferred.",
    )
    fitted = next((f for f in forecasts if f["variant"]["kind"] == "sequence"), None)
    if not fitted:
        return dict(result, status="no_sequence")
    events = fitted["variant"]["events"]
    rows, _, model, _, _ = validate_problem(problem)
    times = [r["time_s"] for r in rows]
    timeline = []
    rotations = []
    for event in events:
        t = event["at_s"]
        i = int(np.searchsorted(times, t))
        previous = rows[i - 1]
        state = model.propagate_mean(np.array(previous["vector"]), times[i - 1], t - times[i - 1])
        axes = ric_dcm_ir_from_rv(state[:3], state[3:])
        rotations.append(axes.T)
        local = axes.T @ event["delta_v_km_s"]
        timeline.append(
            dict(
                **event,
                interval_s=times[i - 1 : i + 1],
                delta_v_ric_km_s=local.tolist(),
                bracket_ids=[previous["measurement_id"], rows[i]["measurement_id"]],
            )
        )
    gaps = np.diff([e["at_s"] for e in events])
    period = float(np.mean(gaps))
    deviation = float(np.max(np.abs(gaps - period)))
    vectors = np.array([e["delta_v_ric_km_s"] for e in timeline])
    mean = vectors.mean(axis=0)
    scatter = (
        float(np.max(np.linalg.norm(vectors - mean, axis=1)) / np.linalg.norm(mean))
        if np.linalg.norm(mean) > 0
        else None
    )
    dimension = len(fitted["impulse_uncertainty"]["parameter_order"])
    tail = float(chi2.sf(fitted["discovery_nis"], 6 * count - dimension))
    result.update(
        candidate_timeline=timeline,
        intervals_s=gaps.tolist(),
        mean_interval_s=period,
        max_interval_deviation_s=deviation,
        relative_scatter=scatter,
        discovery_upper_tail=tail,
        largest_sampling_gap_s=float(max(np.diff(times))),
    )
    if ranking[0]["id"] != "sequence" or ranking[0]["penalized_log_score"] - ranking[1]["penalized_log_score"] < margin:
        return dict(result, status="insufficient_separation")
    if tail < floor:
        return dict(result, status="inadequate_history")
    result["history_supported"] = True
    if len(events) < 3:
        return dict(result, status="too_few_intervals")
    if any("weak_magnitude" in item["flags"] for item in fitted["impulse_uncertainty"]["events"]):
        return dict(result, status="weak_event")
    if deviation > plan["max_interval_deviation_s"]:
        return dict(result, status="irregular_timing")
    if scatter is None or scatter > plan["max_relative_scatter"]:
        return dict(result, status="inconsistent_vectors")
    at = events[-1]["at_s"] + period
    if not cutoff + 1e-6 < at <= horizon:
        return dict(result, status="no_future_opportunity")
    if at + period <= horizon:
        return dict(result, status="multiple_future_opportunities")
    reference = model.propagate_mean(np.array(fitted["filtered_state"]), times[-1], at - times[-1])
    future_axes = ric_dcm_ir_from_rv(reference[:3], reference[3:])
    delta = future_axes @ mean
    width = dimension // len(events)
    jacobian = np.zeros((width, dimension))
    for k, rotation in enumerate(rotations):
        jacobian[-3:, width * (k + 1) - 3 : width * (k + 1)] = future_axes @ rotation / len(events)
    if width == 4:
        # t_next = t_last + (t_last - t_first)/(n-1).
        jacobian[0, 0] = -1 / (len(events) - 1)
        jacobian[0, -width] = 1 + 1 / (len(events) - 1)
    result["repeat_jacobian"] = jacobian.tolist()
    return dict(result, status="forecast_issued", next_event=dict(at_s=at, delta_v_km_s=delta.tolist()))
