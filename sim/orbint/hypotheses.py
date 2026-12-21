"""Versioned competing models. Freeze the decision rules before opening either test window."""

from copy import deepcopy
from itertools import combinations

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest

from . import discovery
from .competition import _cartesian
from .delivery import _open, _seal
from .policy_actions import PolicyFailure
from .policy_contract import compile_study
from .policy_forecast import discrimination, forecast, training

ISSUE = "oel.orbint.policy_issue.v1"
RANK = "oel.orbint.policy_rank.v1"
RESULT = "oel.orbint.policy_confirmation.v1"


def inspect_models(snapshot, request):
    """Validate data-only definitions and expose unresolved dependencies without running any candidate."""
    plan = compile_study(request, _cartesian(snapshot))
    return dict(
        schema="oel.orbint.policy_readiness.v1",
        models=plan["models"],
        issues=plan["issues"],
        ready=not plan["issues"] and sum(m["mechanism"] != "unknown" for m in plan["models"]) >= 2,
    )


def issue_models(snapshot, request, *, expected_sha256):
    if not expected_sha256:
        raise ValueError("Pin the discovery snapshot")
    data = _cartesian(snapshot, expected_sha256)
    study = compile_study(request, data)
    plan = study["plan"]
    base = discovery.discover(
        snapshot, {k: v for k, v in plan.items() if k != "behavior"}, expected_sha256=expected_sha256
    )
    return _issue(data, study, base)


def _issue(data, study, base):
    problem = data["problem"]
    plan = study["plan"]
    spec = plan["behavior"]
    times = study["times_s"]
    frozen = deepcopy(base["data"]["issued"]["data"])
    issues = study["issues"].copy()
    forecasts = []
    cache = {}
    context = None
    try:
        context = training(problem, frozen, times, spec)
    except PolicyFailure as exc:
        issues.append(dict(status=str(exc)))
    if context:
        for model in study["models"]:
            if model["mechanism"] == "unknown":
                continue
            try:
                forecasts.append(forecast(model, problem, context, spec, times, cache))
            except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                issues.append(
                    dict(
                        id=model["id"],
                        status=str(exc) if isinstance(exc, PolicyFailure) else "policy_execution",
                        diagnostic=str(exc),
                    )
                )
    if len(forecasts) < 2:
        issues.append(dict(status="insufficient_distinct_models"))
    history = frozen.pop("pattern")
    frozen["forecasts"] = forecasts
    frozen["design"]["hypotheses"] = [dict(id=f["ids"][0], variants=[f["variant"]]) for f in forecasts]
    search = _seal(dict(schema=discovery.SEARCH, plan=plan, issued=_seal(frozen)))
    return _seal(
        dict(
            schema=ISSUE,
            discovery_sha256=frozen["discovery_sha256"],
            base_sha256=base["sha256"],
            status="review_required" if issues else "issued",
            issues=issues,
            models=study["models"],
            discovery_history=context["history"] if context else [],
            common_fit={
                key: context["fitted"][key]
                for key in ("variant", "filtered_state", "filtered_covariance", "fit_log_score")
            }
            if context
            else None,
            pattern=history,
            search=search,
            pairwise=discrimination(forecasts, times),
            intent_established=False,
            scope="Conditional on the discovery fit, fixed actions and declared onboard assumptions. Study weights are descriptive.",
        )
    )


def _ready(issue, digest):
    if not digest:
        raise ValueError("Pin the original policy issue")
    frozen = _open(issue, ISSUE, digest)
    if frozen["status"] != "issued":
        raise ValueError("Resolve incomplete policy forecasts before comparison")
    return frozen


def verify_models(snapshot, request, issue, *, expected_sha256):
    if not expected_sha256:
        raise ValueError("Pin the original policy issue")
    frozen = _open(issue, ISSUE, expected_sha256)
    if issue_models(snapshot, request, expected_sha256=frozen["discovery_sha256"])["sha256"] != expected_sha256:
        raise ValueError("Policy issue replay mismatch")
    return True


def rank_models(issue, selection, *, expected_sha256, selection_sha256):
    if not selection_sha256:
        raise ValueError("Pin the selection snapshot")
    search = _ready(issue, expected_sha256)["search"]
    ranked = discovery.rank(search, selection, expected_sha256=search["sha256"], selection_sha256=selection_sha256)
    return _seal(dict(schema=RANK, issue_sha256=expected_sha256, ranking=ranked))


def confirm_models(issue, ranking, later, *, expected_sha256, later_sha256):
    if not later_sha256:
        raise ValueError("Pin the confirmation snapshot")
    if not expected_sha256:
        raise ValueError("Pin the policy ranking")
    rank = _open(ranking, RANK, expected_sha256)
    frozen = _ready(issue, rank["issue_sha256"])
    r = rank["ranking"]
    report = discovery.confirm(frozen["search"], r, later, expected_sha256=r["sha256"], later_sha256=later_sha256)
    summary = report["summary"]
    ids = summary["confirmed_ids"]
    if ids and any(ids[0] in pair["ids"] and pair["joint_distance_sigma"] <= 1.0 for pair in frozen["pairwise"]):
        summary.update(confirmed_ids=[], outcome="ambiguous")
    names = {m["id"]: m["mechanism"] for m in frozen["models"]}
    summary["supported_mechanisms"] = [names[key] for key in summary["confirmed_ids"]]
    summary["unknown_required"] = summary["outcome"] == "no_supported_hypothesis"
    summary["intent_established"] = False
    summary["vehicle_sensitivity"] = vehicle_sensitivity(frozen["models"], summary)
    summary["equivalent_groups"] = [p["ids"] for p in frozen["pairwise"] if p["joint_distance_sigma"] <= 1.0]
    return _seal(
        dict(
            schema=RESULT,
            issue_sha256=rank["issue_sha256"],
            ranking_sha256=expected_sha256,
            later_sha256=later["sha256"],
            summary=summary,
            mechanisms=names,
            report=report["report"],
        )
    )


def vehicle_sensitivity(models, summary):
    """Compare like-for-like objective pairs within each vehicle and navigation assumption."""
    worlds = {}
    for m in models:
        if m["claim_level"] != "objective":
            continue
        nav = canonical_digest(m["navigation"])
        vehicle = canonical_digest(m["vehicle"])
        objective = canonical_digest([m["mechanism"], m["parameters"]])
        worlds.setdefault(nav, {}).setdefault(vehicle, {})[objective] = m["id"]
    reports = []
    for stage in ("selection", "confirmation"):
        window = summary[stage]
        if window["status"] != "complete":
            continue
        scores = {row["ids"][0]: row for row in window["evidence"]}
        for nav, vehicles in sorted(worlds.items()):
            objectives = sorted(set().union(*(v.keys() for v in vehicles.values())))
            for a, b in combinations(objectives, 2):
                entries = []
                for vehicle, choices in sorted(vehicles.items()):
                    if not {a, b} <= choices.keys():
                        continue
                    x, y = scores[choices[a]], scores[choices[b]]
                    delta = x["log_score"] - y["log_score"]
                    choice = None if abs(delta) < window["min_margin_nats"] else a if delta > 0 else b
                    passes = bool(choice and scores[choices[choice]]["adequate"])
                    entries.append(
                        dict(
                            vehicle_sha256=vehicle,
                            ids=[choices[a], choices[b]],
                            delta_nats=delta,
                            higher_scoring_objective=choice,
                            adequate_preference=choice if passes else None,
                        )
                    )

                def reversed_preference(key, rows=entries):
                    return len({e[key] for e in rows if e[key] is not None}) > 1

                if entries:
                    reports.append(
                        dict(
                            window=stage,
                            navigation_sha256=nav,
                            objectives=[a, b],
                            vehicles=entries,
                            score_reversal=reversed_preference("higher_scoring_objective"),
                            adequate_reversal=reversed_preference("adequate_preference"),
                        )
                    )
    return reports
