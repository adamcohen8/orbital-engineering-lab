"""Compare archived or simulated range opportunities under a fixed budget.

Enumerate feasible subsets through the tracking-network owner. Project the
original G draws onto each subset jointly, preserving cross-pass errors.
Only the separate realized_opportunities action accepts observed values.
"""

from copy import deepcopy
from itertools import combinations
from math import fsum, isclose, log, sqrt

import numpy as np
from scipy.special import logsumexp

from sim.analysis.tracking_network import NetworkConstraints, TrackingPass, schedule_feasibility

from .comparison_contract import OBSERVATIONS, digest, observation_packet, schedule, text, unique
from .comparison_likelihood import score_draws
from .competition import _fields, _number
from .delivery import _open, _seal
from .forecast_contract import native

REQUEST = "oel.orbint.opportunity_request.v1"
PROPOSAL = "oel.orbint.opportunity_proposal.v1"
REALIZED = "oel.orbint.realized_opportunities.v1"


def _inventory(issue, request):
    _fields(request["network"], "constraints candidates")
    network = request["network"]
    cutoff = _number(request["cutoff_s"])
    constraints = NetworkConstraints(**{"decision_time_s": cutoff, **network["constraints"]})
    if constraints.decision_time_s != cutoff or constraints.minimum_passes:
        raise ValueError("Use the issue cutoff and permit no observation")
    records = network["candidates"]
    if not isinstance(records, list) or len(records) > constraints.exhaustive_limit:
        raise ValueError("Opportunity inventory exceeds exact enumeration limit")
    plan = issue["plan"]
    active = schedule(plan["rows"])
    components = issue["candidates"][0]["attempts"][0]["components"]
    index = {r["row_id"]: (r, c) for r, c in zip(active, components, strict=True)}
    inventory = {}
    seen = set()
    for spec in records:
        _fields(spec, "id row_ids tracking_pass")
        item = TrackingPass(**spec["tracking_pass"])
        key = text(spec["id"])
        if key in inventory or key != item.pass_id or "+" in key or key == "no_observation":
            raise ValueError("Require distinct unambiguous pass identifiers")
        if item.start_s <= cutoff or item.forecast_issue_s > cutoff:
            raise ValueError("Use available predictions of future measurements")
        if not isinstance(spec["row_ids"], list):
            raise ValueError("Require a native row list")
        for rid in unique(spec["row_ids"]):
            if rid in seen or rid not in index:
                raise ValueError("Require distinct scheduled row IDs")
            seen.add(rid)
            row, component = index[rid]
            if row["profile"] != "ground" or row["component"] not in ("range_km", "range_rate_km_s"):
                raise ValueError("Use verified ground range or range-rate predictions")
            if (
                component["provenance"]["station_id"] != item.station_id
                or not item.start_s <= row["epoch_s"] <= item.end_s
            ):
                raise ValueError("Pass station or time does not cover the native measurement")
        inventory[key] = item
    return inventory, constraints


def _project(issue, ids):
    plan = issue["plan"]
    indices = {r["row_id"]: i for i, r in enumerate(schedule(plan["rows"]))}
    ix = [indices[rid] for rid in ids]
    weights = [d["weight"] for d in plan["draws"]]
    return {
        c["id"]: dict(
            predictions=np.asarray([a["prediction"] for a in c["attempts"]])[:, ix],
            covariances=np.asarray([a["covariance"] for a in c["attempts"]])[:, ix][:, :, ix],
            weights=weights,
            periods=None,
            sample_ids=ids,
            arc_id=plan["arc_id"],
        )
        for c in issue["candidates"]
    }


def _scores(block, value):
    return {model: score_draws(value, **mixture)["log_score"] for model, mixture in block.items()}


def _estimate(block, prior, seed, n):
    """Stratify by model. Keep Monte Carlo variability separate from model spread."""
    rng = np.random.default_rng(seed)
    samples = {}
    for model, mix in block.items():
        differences = {name: [] for name in block if name != model}
        info = []
        for j in rng.choice(len(mix["weights"]), size=n, p=mix["weights"]):
            y = rng.multivariate_normal(mix["predictions"][j], mix["covariances"][j])
            scores = _scores(block, y)
            for rival in differences:
                differences[rival].append(scores[model] - scores[rival])
            if prior:
                info.append(scores[model] - logsumexp([log(prior[k]) + s for k, s in scores.items()]))
        samples[model] = differences, info

    def estimate(strata):
        mean = fsum(w * np.mean(values) for w, values in strata)
        error = sqrt(fsum(w * w * np.var(values, ddof=1) / n for w, values in strata))
        return mean, error

    pairs = []
    for a, b in combinations(sorted(block), 2):
        gap, se = estimate([(0.5, samples[a][0][b]), (0.5, samples[b][0][a])])
        pairs.append(dict(models=[a, b], separation_nats=gap, standard_error_nats=se))
    if prior:
        gain, se = estimate([(prior[k], samples[k][1]) for k in block])
    else:
        weakest = min(pairs, key=lambda p: p["separation_nats"])
        gain, se = weakest["separation_nats"], weakest["standard_error_nats"]
    return dict(
        pairwise=pairs, expected_gain_nats=gain if prior else None, ranking_gain_nats=gain, standard_error_nats=se
    )


def _choose(rows, prior, floor, tolerance):
    feasible = [r for r in rows if r["feasible"]]
    ranked = sorted(feasible, key=lambda r: (-r["ranking_gain_nats"], r["cost"], r["id"]))
    useful = [r for r in ranked if r["ranking_gain_nats"] - 2 * r["standard_error_nats"] > floor]
    first = min(useful, key=lambda r: (r["available_s"], r["cost"], r["id"]), default=None)
    earliest = (
        dict(candidate_id=first["id"], informative=True, available_s=first["available_s"], row_ids=first["row_ids"])
        if first
        else None
    )
    baseline = dict(id="no_observation", cost=0.0, expected_gain_nats=0.0, row_ids=[])
    selected = None
    if not ranked:
        status, reason = "no_feasible", "No pass set fits the network constraints and budget"
    elif ranked[0] not in useful:
        status, reason = (
            "no_useful",
            "The leading estimate fails to clear the information floor with numerical uncertainty",
        )
    elif len(ranked) > 1 and ranked[0]["ranking_gain_nats"] - ranked[1]["ranking_gain_nats"] <= tolerance + 2 * sum(
        r["standard_error_nats"] for r in ranked[:2]
    ):
        status, reason = "tie", "Numerical uncertainty or the declared tolerance prevents ranking"
    else:
        selected = ranked[0]
        status, reason = (
            ("selected", "Highest estimated information gain")
            if prior
            else ("unweighted_pairwise", "Largest minimum symmetric pairwise separation")
        )
    alternative = next((r for r in ranked if r is not selected), baseline)
    return dict(
        status=status,
        reason=reason,
        selected=selected,
        earliest_useful=earliest,
        strongest_alternative=alternative,
        no_observation=baseline,
    )


def propose_opportunities(issue, request, *, expected_sha256):
    """Return an offline proposal. No access to the outcome archive."""
    frozen = native(issue, expected_sha256)
    required = set("schema arc_id cutoff_s objective budget network seed samples".split())
    if (
        not isinstance(request, dict)
        or not required <= request.keys()
        or set(request) - required - {"model_weights", "limits"}
    ):
        raise ValueError("Unsupported opportunity request fields")
    if (
        request["schema"] != REQUEST
        or request["objective"] != "hypothesis_discrimination"
        or request["arc_id"] != frozen["plan"]["arc_id"]
    ):
        raise ValueError("Require a discrimination request matching the issue arc")
    models = sorted(c["id"] for c in frozen["candidates"])
    prior = request.get("model_weights")
    if prior is not None and (
        not isinstance(prior, dict)
        or sorted(prior) != models
        or any(_number(w) <= 0 for w in prior.values())
        or not isclose(fsum(prior.values()), 1.0, rel_tol=1.0e-12)
    ):
        raise ValueError("Require positive normalized model weights")
    budget = request["budget"]
    _fields(budget, "max_cost max_count")
    count = budget["max_count"]
    cost = _number(budget["max_cost"])
    n, seed = request["samples"], request["seed"]
    if (
        type(count) is not int
        or count < 0
        or cost < 0
        or type(n) is not int
        or not 2 <= n <= 4096
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("Invalid budget, seed or sample count")
    limits = request.get("limits", {})
    floor = _number(limits.get("min_gain", 1.0e-9))
    tolerance = _number(limits.get("tie_tolerance", 1.0e-9))
    if min(floor, tolerance) < 0 or set(limits) - {"min_gain", "tie_tolerance"}:
        raise ValueError("Invalid information limits")
    inventory, constraints = _inventory(frozen, request)
    ids = {s["id"]: s["row_ids"] for s in request["network"]["candidates"]}
    rows = []
    for size in range(1, min(count, len(ids)) + 1):
        for keys in combinations(sorted(ids), size):
            if len(rows) >= constraints.max_evaluations:
                raise ValueError("Request exceeds exhaustive schedule evaluation budget")
            passes = [inventory[k] for k in keys]
            _, reasons = schedule_feasibility(passes, constraints)
            total = fsum(item.cost_station_minutes for item in passes)
            if total > cost:
                reasons = (*reasons, "cost_budget")
            bound = [rid for k in keys for rid in ids[k]]
            row = dict(
                id="+".join(keys),
                row_ids=bound,
                feasible=not reasons,
                cost=total,
                available_s=max(item.end_s for item in passes),
                feasibility_reasons=list(reasons),
            )
            if not reasons:
                row.update(_estimate(_project(frozen, bound), prior, seed, n))
            rows.append(row)
    return _seal(
        deepcopy(
            dict(
                schema=PROPOSAL,
                issue_sha256=expected_sha256,
                request=request,
                models=models,
                alternatives=rows,
                **_choose(rows, prior, floor, tolerance),
            )
        )
    )


def realized_opportunities(proposal, issue, observations, *, expected_sha256, observations_sha256):
    """Evaluate only delivered subsets. Preserve the predictive mean before updating."""
    choice = _open(proposal, PROPOSAL, digest(expected_sha256))
    frozen = native(issue, choice["issue_sha256"])
    obs = _open(observations, OBSERVATIONS, digest(observations_sha256))
    plan = frozen["plan"]
    values = obs["values"]
    if observation_packet(plan["arc_id"], plan["rows"], values)["sha256"] != observations_sha256:
        raise ValueError("Observation schedule or arc mismatch")
    prior = choice["request"].get("model_weights")
    outcomes = []
    for row in choice["alternatives"]:
        if not row["feasible"]:
            continue
        ids = row["row_ids"]
        if not set(ids) <= values.keys():
            outcomes.append(dict(id=row["id"], status="missing_counterfactual"))
            continue
        y = np.array([values[k] for k in ids])
        block = _project(frozen, ids)
        scores = _scores(block, y)
        best, second = sorted(scores.values(), reverse=True)[:2]
        errors = {
            name: (y - np.average(m["predictions"], axis=0, weights=m["weights"])).tolist() for name, m in block.items()
        }
        gain = None
        posterior = None
        if prior:
            evidence = logsumexp([log(prior[k]) + s for k, s in scores.items()])
            posterior = {k: float(np.exp(log(prior[k]) + s - evidence)) for k, s in scores.items()}
            gain = fsum(posterior[k] * (s - evidence) for k, s in scores.items())
        outcomes.append(
            dict(
                id=row["id"],
                status="observed",
                log_scores=scores,
                best_minus_second_nats=best - second,
                residuals=errors,
                conditional_weights=posterior,
                realized_gain_nats=gain,
            )
        )
    name = choice["selected"]["id"] if choice["selected"] else None
    return _seal(
        dict(
            schema=REALIZED,
            proposal_sha256=expected_sha256,
            issue_sha256=issue["sha256"],
            observations_sha256=observations_sha256,
            no_scheduling=True,
            selected=next((r for r in outcomes if r["id"] == name), None),
            alternatives=outcomes,
            missing_counterfactuals=[r["id"] for r in outcomes if r["status"] == "missing_counterfactual"],
        )
    )
