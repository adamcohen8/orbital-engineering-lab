"""ORBINT-specific engineering decision composition.

The numerical entry points remain in :mod:`sim.estimation.engineering_decisions`.
This module owns the sealed F/U4 products and the study protocol that composes
them, so the estimation package never depends on the ORBINT interface.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from itertools import combinations
from typing import Any

import numpy as np

from sim.analysis.tracking_network import (
    NetworkConstraints,
    TrackingPass,
    _measurement_covariance,
    evaluate_schedule,
)
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.engineering_decisions import (
    formation_flight,
    mission_design,
    sensor_performance,
)
from sim.estimation.physical_observability import analyze_physical_observability

from .forecast_opportunities import propose_opportunities, realized_opportunities
from .hypotheses import _ready

ENGINEERING_PLAN = "oel.orbint.engineering_observation_plan.v1"
ENGINEERING_ASSESSMENT = "oel.orbint.engineering_observation_assessment.v1"
KNOWLEDGE = "oel.orbint.engineering_knowledge.v1"
NAVIGATION_CROSS = "oel.orbint.navigation_cross.v1"
UNNECESSARY_MANEUVER = "oel.orbint.study_unnecessary_maneuver.v1"
NEXT_OBSERVATION = "oel.orbint.study_next_observation.v1"
GENERALIZATION = "oel.orbint.study_generalization.v1"
OBJECTIVE_REQUEST = "oel.orbint.engineering_objective_request.v1"

_HEX = re.compile(r"^[0-9a-fA-F]{64}$")
_FORBIDDEN = re.compile(
    r"^(?:__.*|module|modules|import|imports|callable|factory|plugin|plugins|python|code|eval|exec|class)$",
    re.IGNORECASE,
)
_TRUTH_WORD = re.compile(r"(?:ground[_-]?truth|hidden[_-]?truth|evaluator|oracle|answer[_-]?key)", re.IGNORECASE)


def _guard(value: Any, path: str = "inputs") -> None:
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            if _FORBIDDEN.fullmatch(key) or key.startswith("__"):
                raise ValueError(f"{path}.{key} cannot contain executable input")
            _guard(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _guard(item, f"{path}[{index}]")
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must contain finite JSON numbers")
    if value is None or isinstance(value, (str, int, float, bool)):
        return
    raise ValueError(f"{path} must contain JSON values only")


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _guard(value, name)
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be strict JSON") from exc
    return dict(value)


def _pin(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return value.lower()


def _sealed_data(packet: Mapping[str, Any], name: str) -> dict[str, Any]:
    if set(packet) != {"data", "sha256"} or not isinstance(packet.get("data"), Mapping):
        raise ValueError(f"{name} must be a sealed owner product")
    if canonical_digest(packet["data"]) != packet["sha256"]:
        raise ValueError(f"{name} digest mismatch")
    return dict(packet["data"])


def _public_belief(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("A knowledge record must contain an object belief or null")
    _guard(value, "belief")
    encoded = json.dumps(value, sort_keys=True, allow_nan=False)
    if _TRUTH_WORD.search(encoded):
        raise ValueError("A spacecraft knowledge record cannot contain evaluator truth")
    return deepcopy(dict(value))


def _age(decision_s: Any, event_s: Any) -> float | None:
    if (
        isinstance(decision_s, (int, float))
        and not isinstance(decision_s, bool)
        and isinstance(event_s, (int, float))
        and not isinstance(event_s, bool)
    ):
        return float(decision_s - event_s)
    return None


def _issue_forecasts(issue: Mapping[str, Any], expected_sha256: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ready = _ready(issue, _pin(expected_sha256, "expected_sha256"))
    forecasts = ready["search"]["data"]["issued"]["data"].get("forecasts", [])
    if not isinstance(forecasts, list):
        raise ValueError("Pinned policy issue has no forecast list")
    return ready, forecasts


def _aliases(ready: Mapping[str, Any]) -> dict[str, str]:
    result = {}
    for model in ready.get("models", []):
        model_id = model.get("id")
        aliases = model.get("aliases", [])
        if isinstance(model_id, str) and isinstance(aliases, list) and aliases:
            alias = aliases[0].get("id") if isinstance(aliases[0], Mapping) else None
            result[model_id] = alias if isinstance(alias, str) else model_id
    return result


def _objective_inventory(
    request: Mapping[str, Any],
) -> tuple[dict[str, Any], NetworkConstraints, list[tuple[dict[str, Any], TrackingPass]]]:
    """Validate an objective request and construct the maintained network owner inputs."""

    required = {"schema", "objective", "cutoff_s", "budget", "network"}
    if request.get("schema") != OBJECTIVE_REQUEST or not required <= set(request):
        raise ValueError(f"objective requests require {sorted(required)} and schema {OBJECTIVE_REQUEST!r}")
    if request.get("objective") not in {"state_accuracy", "parameter_information"}:
        raise ValueError("objective must be state_accuracy or parameter_information")
    network = request["network"]
    if not isinstance(network, Mapping) or set(network) != {"constraints", "candidates"}:
        raise ValueError("network requires exactly constraints and candidates")
    constraints_raw = network["constraints"]
    if not isinstance(constraints_raw, Mapping):
        raise ValueError("network.constraints must be an object")
    cutoff = request["cutoff_s"]
    if type(cutoff) not in (int, float) or not math.isfinite(cutoff):
        raise ValueError("cutoff_s must be finite")
    if "decision_time_s" in constraints_raw and constraints_raw["decision_time_s"] != cutoff:
        raise ValueError("network decision_time_s must match cutoff_s")
    constraints = NetworkConstraints(**{"decision_time_s": float(cutoff), **dict(constraints_raw)})
    budget = request["budget"]
    if not isinstance(budget, Mapping) or set(budget) != {"max_cost", "max_count"}:
        raise ValueError("budget requires max_cost and max_count")
    max_cost = budget["max_cost"]
    max_count = budget["max_count"]
    if type(max_cost) not in (int, float) or not math.isfinite(max_cost) or max_cost < 0:
        raise ValueError("budget.max_cost must be a finite nonnegative number")
    if type(max_count) is not int or max_count < 0:
        raise ValueError("budget.max_count must be a nonnegative integer")
    records = network["candidates"]
    if not isinstance(records, list) or len(records) > constraints.exhaustive_limit or len(records) > 18:
        raise ValueError("exact objective enumeration is limited to the declared public candidate bound")
    if (1 << len(records)) > constraints.max_evaluations:
        raise ValueError("exact objective enumeration exceeds max_evaluations")
    inventory: list[tuple[dict[str, Any], TrackingPass]] = []
    identifiers: set[str] = set()
    for index, raw in enumerate(records):
        if not isinstance(raw, Mapping) or "id" not in raw or "tracking_pass" not in raw:
            raise ValueError(f"network.candidates[{index}] requires id and tracking_pass")
        if set(raw) - {"id", "tracking_pass", "parameter_geometry", "parameter_row_ids"}:
            raise ValueError(f"network.candidates[{index}] contains unsupported fields")
        identifier = raw["id"]
        if (
            not isinstance(identifier, str)
            or not identifier.strip()
            or "+" in identifier
            or identifier == "no_observation"
        ):
            raise ValueError("candidate IDs must be distinct, nonempty and cannot be schedule delimiters")
        if identifier in identifiers:
            raise ValueError("candidate IDs must be unique")
        tracking_raw = raw["tracking_pass"]
        if not isinstance(tracking_raw, Mapping):
            raise ValueError(f"network.candidates[{index}].tracking_pass must be an object")
        item = TrackingPass(**dict(tracking_raw))
        if identifier != item.pass_id:
            raise ValueError("candidate id must equal tracking_pass.pass_id")
        identifiers.add(identifier)
        inventory.append((dict(raw), item))
    return {"max_cost": float(max_cost), "max_count": max_count}, constraints, inventory


def _rank_control(request: Mapping[str, Any], *, parameter_count: int | None = None) -> dict[str, Any]:
    raw = request.get("rank_control", {})
    if not isinstance(raw, Mapping):
        raise ValueError("rank_control must be an object")
    allowed = {
        "minimum_rank",
        "require_full_rank",
        "maximum_condition",
        "rank_rtol",
        "minimum_separation",
        "parameter_names",
        "parameter_units",
        "parameter_scales",
        "physical_names",
        "nuisance_names",
        "prior_covariance",
    }
    if set(raw) - allowed:
        raise ValueError("rank_control contains unsupported fields")
    minimum_rank = raw.get("minimum_rank", 1)
    if type(minimum_rank) is not int or minimum_rank < 0:
        raise ValueError("rank_control.minimum_rank must be a nonnegative integer")
    require_full = raw.get("require_full_rank", False)
    if type(require_full) is not bool:
        raise ValueError("rank_control.require_full_rank must be boolean")
    maximum_condition = raw.get("maximum_condition", 1.0e8)
    if type(maximum_condition) not in (int, float) or not math.isfinite(maximum_condition) or maximum_condition <= 0:
        raise ValueError("rank_control.maximum_condition must be finite and positive")
    result = dict(raw)
    result.update(
        minimum_rank=minimum_rank,
        require_full_rank=require_full,
        maximum_condition=float(maximum_condition),
    )
    if parameter_count is not None:
        names = result.get("parameter_names")
        if (
            not isinstance(names, list)
            or len(names) != parameter_count
            or not all(isinstance(name, str) and name for name in names)
        ):
            raise ValueError("parameter-information rank control requires parameter_names matching parameter geometry")
        if len(set(names)) != len(names):
            raise ValueError("rank_control.parameter_names must be unique")
        units = result.get("parameter_units", [""] * parameter_count)
        if (
            not isinstance(units, list)
            or len(units) != parameter_count
            or not all(isinstance(unit, str) for unit in units)
        ):
            raise ValueError("rank_control.parameter_units must match parameter_names")
        physical = result.get("physical_names", names)
        nuisance = result.get("nuisance_names", [])
        if (
            not isinstance(physical, list)
            or not isinstance(nuisance, list)
            or set(physical) | set(nuisance) != set(names)
            or set(physical) & set(nuisance)
        ):
            raise ValueError("rank_control physical_names and nuisance_names must partition parameter_names")
        if not physical:
            raise ValueError("rank_control requires at least one physical parameter")
        prior = result.get("prior_covariance")
        if prior is None:
            raise ValueError("parameter_information requires rank_control.prior_covariance")
        prior_array = np.asarray(prior, dtype=float)
        if prior_array.shape != (parameter_count, parameter_count) or not np.all(np.isfinite(prior_array)):
            raise ValueError("rank_control.prior_covariance must match parameter dimension")
        if (
            not np.allclose(prior_array, prior_array.T, rtol=0.0, atol=1.0e-12)
            or np.min(np.linalg.eigvalsh(prior_array)) <= 0
        ):
            raise ValueError("rank_control.prior_covariance must be positive definite")
        scales = result.get("parameter_scales", [1.0] * parameter_count)
        if (
            not isinstance(scales, list)
            or len(scales) != parameter_count
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in scales)
        ):
            raise ValueError("rank_control.parameter_scales must be positive and match parameter_names")
        rank_rtol = result.get("rank_rtol", 1.0e-10)
        minimum_separation = result.get("minimum_separation", 0.05)
        if (
            type(rank_rtol) not in (int, float)
            or not 0 < rank_rtol < 1
            or type(minimum_separation) not in (int, float)
            or minimum_separation < 0
        ):
            raise ValueError("rank_control rank tolerances are invalid")
        result.update(
            parameter_names=list(names),
            parameter_units=list(units),
            physical_names=list(physical),
            nuisance_names=list(nuisance),
            parameter_scales=[float(value) for value in scales],
            prior_covariance=prior_array.tolist(),
            rank_rtol=float(rank_rtol),
            minimum_separation=float(minimum_separation),
        )
    return result


def _parameter_geometry(raw: Mapping[str, Any], item: TrackingPass, parameter_count: int) -> np.ndarray:
    supplied = raw.get("parameter_geometry")
    if supplied is None:
        if parameter_count != 6:
            raise ValueError("each candidate requires parameter_geometry when parameter dimension is not six")
        return np.asarray(item.geometry_matrix, dtype=float)
    array = np.asarray(supplied, dtype=float)
    if array.shape != (len(item.geometry_matrix), parameter_count) or not np.all(np.isfinite(array)):
        raise ValueError("parameter_geometry must match the pass rows and declared parameter dimension")
    return array


def _objective_rows(
    request: Mapping[str, Any],
    constraints: NetworkConstraints,
    inventory: list[tuple[dict[str, Any], TrackingPass]],
    budget: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    objective = request["objective"]
    parameter_control = None
    parameter_count = None
    if objective == "parameter_information":
        parameter_names = (
            request.get("rank_control", {}).get("parameter_names")
            if isinstance(request.get("rank_control"), Mapping)
            else None
        )
        if not isinstance(parameter_names, list) or not parameter_names:
            raise ValueError("parameter_information requires rank_control.parameter_names")
        parameter_count = len(parameter_names)
        parameter_control = _rank_control(request, parameter_count=parameter_count)
    else:
        parameter_control = _rank_control(request)
    baseline_constraints = replace(constraints, minimum_passes=0)
    no_value_eval = evaluate_schedule((), baseline_constraints)
    no_value = {
        "id": "no_observation",
        "schedule_ids": [],
        "feasible": True,
        "owner_feasible": True,
        "cost": 0.0,
        "feasibility_reasons": [],
        "rank_ok": objective == "state_accuracy" or parameter_control["minimum_rank"] == 0,
        "rank_reason": "no_observation",
        "value": no_value_eval.predicted_position_3sigma_km if objective == "state_accuracy" else None,
        "information_gain": 0.0 if objective == "parameter_information" else None,
        "rank": 0 if objective == "parameter_information" else None,
        "condition_number": None,
        "posterior_covariance": None,
    }
    rows = [no_value]
    parameter_prior = (
        np.asarray(parameter_control["prior_covariance"], dtype=float) if objective == "parameter_information" else None
    )
    for size in range(1, len(inventory) + 1):
        for indices in combinations(range(len(inventory)), size):
            specs = [inventory[index][0] for index in indices]
            chosen = [inventory[index][1] for index in indices]
            owner = evaluate_schedule(chosen, constraints)
            ids = [item.pass_id for item in chosen]
            identifier = "+".join(ids)
            reasons = list(owner.reasons)
            cost = math.fsum(item.cost_station_minutes for item in chosen)
            if cost > budget["max_cost"] + 1.0e-12:
                reasons.append("cost_budget")
            if size > budget["max_count"]:
                reasons.append("count_budget")
            feasible = owner.feasible and not reasons
            row = {
                "id": identifier,
                "schedule_ids": ids,
                "feasible": feasible,
                "owner_feasible": owner.feasible,
                "cost": cost,
                "feasibility_reasons": list(dict.fromkeys(reasons)),
                "qualifies": owner.qualifies,
                "position_requirement_km": _position_requirement(constraints),
                "predicted_position_3sigma_km": owner.predicted_position_3sigma_km,
                "margin_km": owner.margin_km,
                "information_trace": owner.information_trace,
                "condition_number": owner.condition_number,
                "posterior_covariance": owner.to_dict().get("posterior_covariance"),
            }
            if objective == "state_accuracy":
                condition = owner.condition_number
                rank_ok = (
                    (condition is not None and condition <= parameter_control["maximum_condition"])
                    if parameter_control["require_full_rank"]
                    else True
                )
                row.update(rank_ok=rank_ok, rank_reason=None if rank_ok else "state_information_rank_control")
            else:
                design_blocks = [
                    _parameter_geometry(spec, item, parameter_count) for spec, item in zip(specs, chosen, strict=True)
                ]
                design = np.vstack(design_blocks)
                row_ids = [f"{item.pass_id}:{offset}" for item in chosen for offset in range(len(item.geometry_matrix))]
                covariance = _measurement_covariance(chosen, constraints)
                analysis_request = {
                    "schema": "oel.physical_observability.request.v1",
                    "design": design.tolist(),
                    "row_ids": row_ids,
                    "parameter_names": parameter_control["parameter_names"],
                    "parameter_units": parameter_control["parameter_units"],
                    "parameter_scales": parameter_control["parameter_scales"],
                    "nuisance_names": parameter_control["nuisance_names"],
                    "physical_names": parameter_control["physical_names"],
                    "measurement_covariance": covariance.tolist(),
                    "prior_covariance": parameter_control["prior_covariance"],
                    "rank_rtol": parameter_control["rank_rtol"],
                    "minimum_separation": parameter_control["minimum_separation"],
                    "model": {"family": "tracking_network", "revision": "engineering-objective-v1"},
                }
                analysis = analyze_physical_observability(analysis_request)
                data_only = analysis["data_only"]
                report = analysis["prior_influence"]["posterior_report"]
                posterior = np.asarray(report["posterior_covariance"], dtype=float)
                sign_prior, log_prior = np.linalg.slogdet(parameter_prior)
                sign_post, log_post = np.linalg.slogdet(posterior)
                gain = float(log_prior - log_post) if sign_prior > 0 and sign_post > 0 else None
                physical_rank = int(data_only["physical_rank_after_nuisance_projection"])
                physical_full = bool(data_only["physical_full_rank_after_nuisance_projection"])
                condition = data_only["arc_report"].get("condition_number")
                rank_ok = physical_rank >= parameter_control["minimum_rank"]
                if parameter_control["require_full_rank"] and not physical_full:
                    rank_ok = False
                if condition is not None and condition > parameter_control["maximum_condition"]:
                    rank_ok = False
                row.update(
                    parameter_information=analysis,
                    information_gain=gain,
                    rank=physical_rank,
                    condition_number=condition,
                    rank_ok=rank_ok,
                    rank_reason=None if rank_ok else "parameter_rank_control",
                    posterior_covariance=posterior.tolist(),
                )
            rows.append(row)
    return rows, parameter_control, no_value


def _position_requirement(constraints):
    # The tracking-network owner represents an omitted upper bound by +inf.
    # Null explicitly denotes an absent requirement on the JSON boundary.
    value = constraints.position_requirement_km
    return None if value == math.inf else value


def plan_engineering_objective(request: Mapping[str, Any]) -> dict:
    """Enumerate state or parameter observation schedules exactly offline."""

    request = _object(request, "request")
    budget, constraints, inventory = _objective_inventory(request)
    rows, rank_control, no_value = _objective_rows(request, constraints, inventory, budget)
    eligible = [
        row
        for row in rows
        if row["id"] != "no_observation"
        and row["feasible"]
        and row.get("rank_ok", True)
        and (
            row.get("predicted_position_3sigma_km") is not None
            if request["objective"] == "state_accuracy"
            else row.get("information_gain") is not None
        )
    ]
    tolerance = (
        float(request.get("limits", {}).get("tie_tolerance", 1.0e-9))
        if isinstance(request.get("limits", {}), Mapping)
        else 1.0e-9
    )
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("limits.tie_tolerance must be finite and nonnegative")
    if request["objective"] == "state_accuracy":
        baseline_value = no_value["value"]
        for row in rows:
            if row["id"] != "no_observation" and row.get("predicted_position_3sigma_km") is not None:
                row["improvement"] = float(baseline_value - row["predicted_position_3sigma_km"])
        eligible.sort(key=lambda row: (-row["improvement"], row["cost"], row["id"]))
        score_key = "improvement"
    else:
        eligible.sort(key=lambda row: (-row["information_gain"], row["cost"], row["id"]))
        score_key = "information_gain"
    if not eligible:
        status = "no_feasible" if not any(row["feasible"] for row in rows[1:]) else "no_rank_sufficient"
        selected = None
        reason = "No feasible schedule satisfies the declared objective and rank controls"
    elif eligible[0][score_key] <= tolerance:
        status = "no_useful"
        selected = None
        reason = "The best schedule does not improve the no-observation baseline beyond the declared tolerance"
    elif len(eligible) > 1 and abs(eligible[0][score_key] - eligible[1][score_key]) <= tolerance:
        status = "tie"
        selected = None
        reason = "The leading schedules are tied within the declared objective tolerance"
    else:
        status = "selected"
        selected = eligible[0]
        reason = "Highest declared objective improvement under the exact common-cost enumeration"
    return {
        "schema": ENGINEERING_PLAN,
        "status": status,
        "reason": reason,
        "objective": request["objective"],
        "selected_id": selected["id"] if selected else None,
        "selected": deepcopy(selected),
        "no_observation": deepcopy(no_value),
        "alternatives": rows,
        "rank_control": rank_control,
        "budget": budget,
        "constraints": dict(constraints.to_dict(), position_requirement_km=_position_requirement(constraints)),
        "exact_enumeration": {
            "candidate_ids": [item.pass_id for _, item in inventory],
            "evaluated_schedule_count": len(rows),
            "total_schedule_count": 1 << len(inventory),
            "complete_power_set": True,
            "order": "no_observation_then_cardinality_then_candidate_id",
        },
        "future_values_used": False,
        "no_scheduling": True,
        "evidence_limitations": [
            "The state result is a first-order tracking-network covariance screen, not a nonlinear OD qualification.",
            "The parameter result is a local U3 design/rank and prior-posterior comparison; it is not global uniqueness.",
            "Shared station errors are carried by the tracking-network covariance owner; unmodeled errors remain outside the claim.",
            "Costs are the declared station-minute costs and common budget only; no live resource availability is inferred.",
            "No realized observation values were read while ranking schedules.",
        ],
    }


def plan_engineering_observation(
    issue: Mapping[str, Any] | None,
    request: Mapping[str, Any],
    *,
    expected_sha256: str | None = None,
) -> dict:
    """Freeze a U4 opportunity comparison before any future values are read."""

    request = _object(request, "request")
    if request.get("objective") in {"state_accuracy", "parameter_information"}:
        return plan_engineering_objective(request)
    if issue is None:
        raise ValueError("hypothesis_discrimination requires a pinned issue")
    issue = _object(issue, "issue")
    if expected_sha256 is None:
        raise ValueError("hypothesis_discrimination requires expected_sha256")
    pin = _pin(expected_sha256, "expected_sha256")
    proposal = propose_opportunities(issue, request, expected_sha256=pin)
    data = _sealed_data(proposal, "proposal")
    return {
        "schema": ENGINEERING_PLAN,
        "status": "complete"
        if data.get("status") in {"selected", "unweighted_pairwise", "tie", "no_useful"}
        else data.get("status"),
        "proposal": proposal,
        "issue_sha256": pin,
        "objective": request.get("objective"),
        "selected_id": data.get("selected", {}).get("id") if data.get("selected") else None,
        "no_observation": deepcopy(data.get("no_observation")),
        "earliest_useful": deepcopy(data.get("earliest_useful")),
        "strongest_alternative": deepcopy(data.get("strongest_alternative")),
        "future_values_used": False,
        "no_scheduling": True,
        "limitations": [
            "This is an offline comparison of the declared candidate set.",
            "A recommendation is not a tasking or collection command.",
            "A tied or no-useful result must remain unresolved until new evidence exists.",
        ],
    }


def assess_engineering_observation(
    proposal: Mapping[str, Any],
    issue: Mapping[str, Any],
    observations: Mapping[str, Any],
    *,
    expected_sha256: str,
    observations_sha256: str,
) -> dict:
    """Score a revealed U4 packet without changing its frozen proposal."""

    proposal = _object(proposal, "proposal")
    issue = _object(issue, "issue")
    observations = _object(observations, "observations")
    proposal_pin = _pin(expected_sha256, "expected_sha256")
    observation_pin = _pin(observations_sha256, "observations_sha256")
    result = realized_opportunities(
        proposal, issue, observations, expected_sha256=proposal_pin, observations_sha256=observation_pin
    )
    data = _sealed_data(result, "realized opportunities")
    return {
        "schema": ENGINEERING_ASSESSMENT,
        "status": "complete",
        "assessment": result,
        "selected": deepcopy(data.get("selected")),
        "missing_counterfactuals": list(data.get("missing_counterfactuals", [])),
        "proposal_sha256": proposal_pin,
        "observations_sha256": observation_pin,
        "future_values_used": True,
        "no_scheduling": True,
        "limitations": [
            "Only delivered values were scored.",
            "Unobserved feasible alternatives remain missing counterfactuals.",
            "This result does not revise the original recommendation or schedule a sensor.",
        ],
    }


def inspect_engineering_knowledge(
    issue: Mapping[str, Any], *, expected_sha256: str, model_id: str, decision_index: int
) -> dict:
    """Project one U5 decision's onboard knowledge, packet clock and state age."""

    issue = _object(issue, "issue")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty exact forecast ID")
    if type(decision_index) is not int or decision_index < 0:
        raise ValueError("decision_index must be a nonnegative integer")
    pin = _pin(expected_sha256, "expected_sha256")
    ready, forecasts = _issue_forecasts(issue, pin)
    forecast = next((item for item in forecasts if item.get("ids") == [model_id]), None)
    if forecast is None:
        raise ValueError("model_id does not exactly match a frozen F forecast")
    decisions = forecast.get("variant", {}).get("decisions", [])
    if decision_index >= len(decisions):
        raise ValueError("decision_index is outside the frozen forecast")
    decision = decisions[decision_index]
    belief = _public_belief(decision.get("belief"))
    decision_s = decision.get("at_s")
    access_status = belief.get("status") if isinstance(belief, Mapping) else "unavailable"
    return {
        "schema": KNOWLEDGE,
        "status": "unavailable" if belief is None else "ready",
        "role": "simulated_policy",
        "source": "frozen_F_policy_issue",
        "issue_sha256": pin,
        "model_id": model_id,
        "model_alias": _aliases(ready).get(model_id, model_id),
        "decision_index": decision_index,
        "decision_s": decision_s,
        "access_status": access_status,
        "belief": belief,
        "state_age_s": _age(decision_s, belief.get("estimate_s") if belief else None),
        "packet_age_s": _age(decision_s, belief.get("delivery_s") if belief else None),
        "acquisition_age_s": _age(decision_s, belief.get("acquisition_s") if belief else None),
        "truth_excluded": True,
        "future_telemetry_used": False,
        "limitations": [
            "This is simulated onboard knowledge retained by the F policy forecast.",
            "It is not authorized mission telemetry or analyst smoothing.",
            "A belief record cannot establish controller intent or physical accuracy.",
        ],
    }


def compare_navigation_histories(
    issue: Mapping[str, Any], *, expected_sha256: str, model_ids: Sequence[str] | None = None
) -> dict:
    """Cross visible policy decisions and navigation histories without intent claims."""

    issue = _object(issue, "issue")
    pin = _pin(expected_sha256, "expected_sha256")
    ready, forecasts = _issue_forecasts(issue, pin)
    wanted = None if model_ids is None else {str(value) for value in model_ids}
    aliases = _aliases(ready)
    traces = []
    prediction_groups: dict[str, list[str]] = defaultdict(list)
    decision_groups: dict[str, list[str]] = defaultdict(list)
    unsupported_models: list[str] = []
    for forecast in forecasts:
        model_id = forecast.get("ids", [None])[0]
        if not isinstance(model_id, str) or (
            wanted is not None and model_id not in wanted and aliases.get(model_id) not in wanted
        ):
            continue
        alias = aliases.get(model_id, model_id)
        decisions = forecast.get("variant", {}).get("decisions", [])
        if not decisions:
            unsupported_models.append(alias)
        rows = []
        for index, decision in enumerate(decisions):
            record = inspect_engineering_knowledge(issue, expected_sha256=pin, model_id=model_id, decision_index=index)
            action = {
                "delta_v_m_s": decision.get("delta_v_m_s"),
                "execution_s": decision.get("execution_s"),
                "features": deepcopy(decision.get("features")),
                "pulses": decision.get("pulses"),
            }
            rows.append(
                {
                    "decision_index": index,
                    "decision_s": record["decision_s"],
                    "access_status": record["access_status"],
                    "state_age_s": record["state_age_s"],
                    "packet_age_s": record["packet_age_s"],
                    "action": action,
                    "knowledge_digest": canonical_digest(
                        {"belief": record["belief"], "access_status": record["access_status"]}
                    ),
                }
            )
        decision_fingerprint = canonical_digest(rows)
        prediction_fingerprint = canonical_digest(forecast.get("predictions", []))
        prediction_groups[prediction_fingerprint].append(alias)
        decision_groups[decision_fingerprint].append(alias)
        traces.append(
            {
                "model_id": model_id,
                "model_alias": alias,
                "decision_trace": rows,
                "decision_fingerprint": decision_fingerprint,
                "visible_prediction_sha256": prediction_fingerprint,
                "has_onboard_knowledge": any(row["access_status"] != "unavailable" for row in rows),
            }
        )
    equivalent = [
        sorted(aliases.get(item, item) for item in pair.get("ids", []))
        for pair in ready.get("pairwise", [])
        if pair.get("joint_distance_sigma", float("inf")) <= 1.0
    ]
    return {
        "schema": NAVIGATION_CROSS,
        "status": "complete" if traces else "no_data",
        "issue_sha256": pin,
        "traces": traces,
        "visible_prediction_groups": sorted((sorted(values) for values in prediction_groups.values()), key=str),
        "decision_trace_groups": sorted((sorted(values) for values in decision_groups.values()), key=str),
        "unsupported_models": sorted(unsupported_models),
        "equivalent_prediction_pairs": equivalent,
        "intent_established": False,
        "truth_excluded": True,
        "future_telemetry_used": False,
        "limitations": [
            "A shared prediction or decision trace is observational equivalence, not proof of a shared controller.",
            "The evaluator must reveal later telemetry in a separate child revision.",
            "Missing onboard knowledge remains unavailable and is never imputed from truth.",
        ],
    }


def study_unnecessary_maneuver(
    issue: Mapping[str, Any],
    *,
    expected_sha256: str,
    later_issue: Mapping[str, Any] | None = None,
    later_expected_sha256: str | None = None,
) -> dict:
    """Run the navigation cross on a frozen baseline and optional child issue."""

    baseline = compare_navigation_histories(issue, expected_sha256=expected_sha256)
    if (later_issue is None) != (later_expected_sha256 is None):
        raise ValueError("later_issue and later_expected_sha256 must be supplied together")
    later = (
        None
        if later_issue is None
        else compare_navigation_histories(later_issue, expected_sha256=later_expected_sha256)
    )
    return {
        "schema": UNNECESSARY_MANEUVER,
        "status": "complete",
        "baseline": baseline,
        "later_child": later,
        "future_telemetry_used": later is not None,
        "intent_established": False,
        "unsupported_mechanisms_remain_unknown": True,
        "decision_trace_replay": "visible_policy_decisions_only",
        "limitations": [
            "The baseline is frozen before any later child evidence is read.",
            "A consistent maneuver can be caused by policy, navigation, reference or environment alternatives.",
            "This product cannot recover hidden onboard truth without corroborating telemetry.",
        ],
    }


def study_next_observation(
    proposal: Mapping[str, Any],
    issue: Mapping[str, Any],
    *,
    expected_sha256: str,
    observations: Mapping[str, Any] | None = None,
    observations_sha256: str | None = None,
) -> dict:
    """Freeze a J9 choice, then optionally score one independently revealed packet."""

    proposal = _object(proposal, "proposal")
    issue = _object(issue, "issue")
    proposal_pin = _pin(expected_sha256, "expected_sha256")
    frozen = _sealed_data(proposal, "proposal")
    if frozen.get("schema") != "oel.orbint.opportunity_proposal.v1":
        raise ValueError("proposal must be an opportunity proposal")
    if frozen.get("issue_sha256") != issue.get("sha256"):
        raise ValueError("proposal and issue are not bound to the same frozen arc")
    if observations is None:
        if observations_sha256 is not None:
            raise ValueError("observations_sha256 requires observations")
        assessment = None
    else:
        if observations_sha256 is None:
            raise ValueError("observations_sha256 is required when observations are revealed")
        assessment = assess_engineering_observation(
            proposal, issue, observations, expected_sha256=proposal_pin, observations_sha256=observations_sha256
        )
    selected = frozen.get("selected")
    return {
        "schema": NEXT_OBSERVATION,
        "status": "frozen" if assessment is None else "assessed",
        "proposal_sha256": proposal_pin,
        "recommendation": {
            "objective": frozen.get("request", {}).get("objective"),
            "selected": deepcopy(selected),
            "selected_id": selected.get("id") if selected else None,
            "earliest_useful": deepcopy(frozen.get("earliest_useful")),
            "strongest_alternative": deepcopy(frozen.get("strongest_alternative")),
            "no_observation": deepcopy(frozen.get("no_observation")),
            "status": frozen.get("status"),
        },
        "assessment": assessment,
        "future_values_used": assessment is not None,
        "no_scheduling": True,
        "regret_reference": "not_claimed_without_a_predeclared_complete_archive",
        "limitations": [
            "The recommendation is fixed before the optional revealed values.",
            "A revealed packet evaluates available alternatives; it does not schedule collection.",
            "Missing counterfactuals remain unknown and cannot be scored as failures.",
        ],
    }


def generalization_client(client: str, request: Mapping[str, Any]) -> dict:
    """Run one clean-install engineering client without search machinery."""

    if not isinstance(client, str) or not client.strip():
        raise ValueError("client must be a non-empty string")
    request = _object(request, "request")
    name = client.strip().lower()
    if name == "sensor_performance":
        if set(request) == {"request"}:
            request = _object(request["request"], "request")
        owner = "sim.estimation.engineering_decisions.sensor_performance"
        result = sensor_performance(request)
    elif name == "flight_software_navigation":
        required = {"issue", "expected_sha256", "model_id", "decision_index"}
        if set(request) != required:
            raise ValueError(f"flight_software_navigation requires {sorted(required)}")
        owner = "sim.orbint.engineering_decisions.inspect_engineering_knowledge"
        result = inspect_engineering_knowledge(**request)
    elif name == "mission_design":
        required = {"prediction", "uncertainty_request", "observability_request"}
        if not required <= set(request):
            raise ValueError(f"mission_design requires {sorted(required)}")
        owner = [
            "sim.estimation.engineering_decisions.mission_design",
            "sim.estimation.physical_observability.analyze_physical_observability",
        ]
        result = mission_design(request["prediction"], request["uncertainty_request"], request["observability_request"])
    elif name == "tracking_network":
        if "request" not in request:
            raise ValueError("tracking_network requires request")
        issue = request.get("issue")
        expected = request.get("expected_sha256")
        if request["request"].get("objective") not in {"state_accuracy", "parameter_information"}:
            if issue is None or expected is None:
                raise ValueError("hypothesis-discrimination tracking_network requires issue and expected_sha256")
        owner = "sim.orbint.forecast_opportunities.propose_opportunities"
        result = plan_engineering_observation(issue, request["request"], expected_sha256=expected)
    elif name == "formation_flight":
        if set(request) == {"request"}:
            request = _object(request["request"], "request")
        owner = "sim.estimation.engineering_decisions.formation_flight"
        result = formation_flight(request)
    else:
        raise ValueError(
            "client must be one of sensor_performance, flight_software_navigation, mission_design, tracking_network, formation_flight"
        )
    return {
        "schema": GENERALIZATION,
        "status": "complete",
        "client": name,
        "owner": owner,
        "result": result,
        "uses_search": False,
        "uses_private_orchestration": False,
        "truth_excluded": True,
        "limitations": [
            "This is a direct engineering-client replay, not a sealed agent evaluation.",
            "Owner-specific qualification and input profile limits remain in force.",
        ],
    }


def generalization_matrix(cases: Mapping[str, Mapping[str, Any]]) -> dict:
    """Run exactly the five J10 direct clients."""

    cases = _object(cases, "cases")
    expected = {
        "sensor_performance",
        "flight_software_navigation",
        "mission_design",
        "tracking_network",
        "formation_flight",
    }
    if set(cases) != expected:
        raise ValueError(f"cases must contain exactly {sorted(expected)}")
    results = {name: generalization_client(name, cases[name]) for name in sorted(cases)}
    return {
        "schema": GENERALIZATION,
        "status": "complete",
        "clients": results,
        "client_count": len(results),
        "all_direct": all(
            not item["uses_search"] and not item["uses_private_orchestration"] for item in results.values()
        ),
        "truth_excluded": True,
        "limitations": [
            "Generalization means clients consume public owner contracts; it does not upgrade owner qualification.",
            "A blocked or unsupported owner input remains blocked or unsupported in its client.",
        ],
    }


__all__ = [
    "ENGINEERING_ASSESSMENT",
    "ENGINEERING_PLAN",
    "GENERALIZATION",
    "KNOWLEDGE",
    "NAVIGATION_CROSS",
    "NEXT_OBSERVATION",
    "UNNECESSARY_MANEUVER",
    "assess_engineering_observation",
    "compare_navigation_histories",
    "generalization_client",
    "generalization_matrix",
    "inspect_engineering_knowledge",
    "plan_engineering_objective",
    "plan_engineering_observation",
    "study_next_observation",
    "study_unnecessary_maneuver",
]
