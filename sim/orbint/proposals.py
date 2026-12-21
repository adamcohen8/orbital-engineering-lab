"""Profile one change at a time in a linearization of the discovery arc."""

from copy import deepcopy

import numpy as np
from scipy.linalg import block_diag, solve_triangular

from sim.estimation.forecast_verification import joint_innovation_covariance
from sim.pro_tracking_od.continuous import validate_problem

from .competition import MAX_VARIANTS
from .refinement import refine_interval
from .sequences import profiles, slots

DENSITY_STEP = 0.01


def _has_density(problem):
    sim = problem["scenario"]["simulator"]
    return bool(sim["dynamics"]["orbit"].get("drag") and (sim.get("environment", {}).get("density_kg_m3") or 0) > 0)


def _density_models(problem):
    if not _has_density(problem):
        return []
    models = []
    for scale in (1 + DENSITY_STEP, 1 - DENSITY_STEP):
        changed = deepcopy(problem)
        changed["scenario"]["simulator"]["environment"]["density_kg_m3"] *= scale
        models.append(validate_problem(changed)[2])
    return models


def _responses(problem, rows, model, density, refine):
    """Whiten observations and all step responses in the same joint metric.

    Each onset owns ten columns: three instantaneous velocity components,
    six persistent measurement components and one density scale step.
    Subtracting two density steps gives a finite interval.
    """
    n = len(rows)
    width = 13 if refine else 10
    terms = np.zeros((n, n, 6, width))
    states = []
    state = np.array(problem["initial_state"], dtype=float)
    residuals, transitions, noise = [], [], []
    t = 0.0
    for i, row in enumerate(rows):
        end = row["time_s"]
        f, q = np.eye(6), np.zeros((6, 6))
        if end > t:
            old = state
            state, f, q = model.predict(state, t, end - t)
            if density:
                high, low = [m.propagate_mean(old, t, end - t) for m in density]
                terms[i, :i, :, 9] = (high - low) / (2 * DENSITY_STEP)
        if i:
            terms[i, :i, :, :3] = f @ terms[i - 1, :i, :, :3]
            terms[i, :i, :, 9] += terms[i - 1, :i, :, 9] @ f.T
        if refine:
            # A change inside this gap may affect position as well as velocity
            # by the first post-event sample. Carry both response blocks.
            if i:
                terms[i, :i, :, 10:] = f @ terms[i - 1, :i, :, 10:]
            terms[i, i, :3, 10:] = np.eye(3)
            states.append(state.copy())
        terms[i, i, 3:, :3] = np.eye(3)
        terms[i, : i + 1, :, 3:9] = np.eye(6)
        transitions.append(f)
        noise.append(q)
        residuals.append(row["vector"] - state)
        t = end
    cov = joint_innovation_covariance(
        problem["initial_covariance"], transitions, noise, [np.eye(6)] * n, block_diag(*(r["covariance"] for r in rows))
    )
    scale = np.sqrt(cov.diagonal())
    root = scale[:, None] * np.linalg.cholesky(cov / np.outer(scale, scale))
    matrix = terms.transpose(0, 2, 1, 3).reshape(6 * n, -1)
    whitened = solve_triangular(root, np.column_stack((np.ravel(residuals), matrix)), lower=True)
    return whitened[:, 0], whitened[:, 1:].reshape(6 * n, n, width), states


def _profile(y, response, kind, start, stop=None):
    x, _, rank, _ = np.linalg.lstsq(response, y, rcond=1e-10)
    entry = dict(kind=kind, at_s=start, shortlisted=False)
    if stop is not None:
        entry["until_s"] = stop
    if rank < response.shape[1]:
        return dict(entry, rejection="rank_deficient")
    if kind == "density":
        if x[0] <= -1:
            return dict(entry, rejection="nonpositive_density")
        variant = dict(kind=kind, at_s=start, until_s=stop, factor=float(1 + x[0]))
    elif kind == "bias":
        variant = dict(kind=kind, at_s=start, offset_km_km_s=x.tolist())
    else:
        variant = dict(kind=kind, at_s=start, delta_v_km_s=x.tolist())
    error = y - response @ x
    return dict(entry, variant=variant, weighted_sse=float(error @ error))


def grid_size(problem, sequence=None):
    """Count the declared grid without constructing a propagator or evaluating trials."""
    if not 5 <= len(problem["measurements"]) <= 160:
        raise ValueError("Use 5 to 160 discovery epochs")
    density = _has_density(problem)
    count = len(problem["measurements"]) - 4
    size = 1 + 2 * count + (count * (count + 3) // 2 if density else 0)
    if sequence:
        n = sequence["max_events"]
        if not slots(count, n):
            raise ValueError("More observations needed for the requested event count")
        size += sum(slots(count, j) for j in range(2, n + 1))
    return size, density


def propose(problem, *, horizon_s, per_family, refine=False, sequence=None):
    """Use every eligible observed onset. None for per_family retains the whole bounded grid."""
    size, _ = grid_size(problem, sequence)
    rows, _, model, _, _ = validate_problem(problem)
    times = [r["time_s"] for r in rows]
    density = _density_models(problem)
    if sequence:
        n = sequence["max_events"]
    if per_family is None and size > MAX_VARIANTS:
        raise ValueError(f"Exhaustive grid has {size} slots, limit {MAX_VARIANTS}. Shorten discovery or use targeted.")
    y, responses, states = _responses(problem, rows, model, density, refine)
    trials = []
    for i in range(2, len(times) - 2):
        at = times[i]
        if refine:
            response = np.column_stack((responses[:, i, 10:], responses[:, i, :3]))
            trials.append(refine_interval(model, states[i - 1], times[i - 1], at, response, y))
        else:
            trials.append(_profile(y, responses[:, i, :3], "impulse", at))
        trials.append(_profile(y, responses[:, i, 3:9], "bias", at))
        if density:
            step = responses[:, i, 9:10]
            for j in range(i + 1, len(times) - 1):
                trials.append(_profile(y, step - responses[:, j, 9:10], "density", at, times[j]))
            trials.append(_profile(y, step, "density", at, horizon_s))
    previous = dict(zip(times[1:], times[:-1], strict=True))
    for trial in trials:
        if "previous_epoch_s" not in trial:
            trial["previous_epoch_s"] = previous[trial["at_s"]]
        if trial["kind"] == "density":
            trial["persists_through_forecast"] = trial["until_s"] == horizon_s
    groups = [dict(id="passive", variants=[dict(kind="passive")])]
    for kind in ("impulse", "bias", "density"):
        candidates = [t for t in trials if t["kind"] == kind and "variant" in t]
        best = sorted(candidates, key=lambda t: t["weighted_sse"])[:per_family]
        if best:
            for trial in best:
                trial["shortlisted"] = True
            groups.append(dict(id=kind, variants=[t["variant"] for t in best]))
    extra = {}
    if sequence:
        retained, levels = profiles(y, responses, times, model, states, n, per_family)
        if not retained:
            raise ValueError("No identifiable joint impulse profiles")
        groups.append(dict(id="sequence", variants=[r["variant"] for r in retained]))
        trials.extend(retained)
        extra = dict(sequence_search=levels, unsearched=sum(level["possible"] - level["searched"] for level in levels))
    return groups, dict(
        **extra,
        engine="ONP",
        method="linearized_joint_least_squares",
        epochs_s=times,
        parameter_scope=(
            "Joint impulses in distinct observation gaps. Density and bias are competing explanations."
            if sequence
            else "One change. Impulse timing within sampled gaps. Other changes at observations."
            if refine
            else "One change at an observed epoch. A persistent density step has no inferred end."
        ),
        density_parameter="Multiplier of the configured ONP density. Physical cause unresolved." if density else None,
        density_step=DENSITY_STEP if density else None,
        density_exclusion=None if density else "Requires drag with positive baseline density",
        passive_weighted_sse=float(y @ y),
        trials=trials,
        grid_size=size,
        exact_count=sum(len(g["variants"]) for g in groups),
        rejected_count=sum("rejection" in t for t in trials)
        + sum(level["rank_deficient"] for level in extra.get("sequence_search", [])),
    )
