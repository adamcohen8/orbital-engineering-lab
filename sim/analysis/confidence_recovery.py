"""Bounded design recovery and independent requalification records.

This module is deliberately small and transport-neutral.  It connects a
retained engineering assessment to a new design search, then to a fresh
confirmation population.  Simulation remains with the caller's existing
owner.  Every decision is made from explicit JSON-compatible records.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Mapping

from sim.analysis.engineering_margins import (
    canonical_unit,
    evaluate_margin_matrix,
    inferred_units,
    metric_availability,
    resolve_metric,
)
from sim.analysis.study_lifecycle import _clone, _semantic_sha256

SCHEMA = "oel.confidence.recovery.v1"
SCREEN = "oel.confidence.recovery_screen.v1"
SELECTION = "oel.confidence.recovery_selection.v1"
CONFIRMATION = "oel.confidence.recovery_confirmation.v1"
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SCREEN_ROW_FIELDS = frozenset({"id", "config", "config_hash", "execution", "status", "error", "evidence", "results"})
_CONFIRMATION_ROW_FIELDS = _SCREEN_ROW_FIELDS | frozenset({"index", "role", "seed", "source"})
_COMPLETED_STATUSES = frozenset({"passed", "failed", "unknown", "uncertain", "out_of_domain"})


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _identifier(value: Any, field: str) -> str:
    identifier = _text(value, field)
    if _IDENTIFIER.fullmatch(identifier) is None:
        raise ValueError(f"{field} must be a portable identifier")
    return identifier


def _digest(value: Any, field: str) -> str:
    digest = _text(value, field).lower()
    if _SHA256.fullmatch(digest) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return digest


def _deep_set(root: dict[str, Any], path: str, value: Any) -> None:
    """Set a declared dotted/list path without importing execution helpers."""

    path = _text(path, "parameter path")
    current: Any = root
    tokens = path.split(".")
    if any(not token for token in tokens):
        raise ValueError(f"Parameter path {path!r} contains an empty segment")
    for index, token in enumerate(tokens):
        last = index == len(tokens) - 1
        if "[" in token and token.endswith("]"):
            key, index_text = token[:-1].split("[", 1)
            if not index_text.isdigit():
                raise ValueError(f"Parameter path {path!r} has an invalid list index")
            item_index = int(index_text)
            if key:
                if not isinstance(current, Mapping) or key not in current:
                    raise KeyError(f"Parameter path {path!r} does not exist")
                current = current[key]
            if not isinstance(current, list):
                raise TypeError(f"Parameter path {path!r} does not address a list")
            if item_index >= len(current):
                raise KeyError(f"Parameter path {path!r} list index is out of range")
            if last:
                current[item_index] = value
                return
            current = current[item_index]
            continue
        if last:
            if not isinstance(current, dict) or token not in current:
                raise KeyError(f"Parameter path {path!r} does not exist")
            current[token] = value
            return
        if not isinstance(current, Mapping) or token not in current:
            raise KeyError(f"Parameter path {path!r} does not exist")
        current = current[token]
    raise ValueError(f"Parameter path {path!r} does not identify a writable field")


def _candidate(candidate: Mapping[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(candidate, Mapping):
        raise ValueError("Each recovery candidate must be a mapping")
    if set(candidate) - {"id", "config", "cost", "metadata"}:
        raise ValueError("Unknown recovery candidate field")
    identifier = _identifier(candidate.get("id"), "candidate id")
    config = candidate.get("config")
    if not isinstance(config, Mapping) or not config:
        raise ValueError("Candidate config must be a non-empty mapping")
    row = {"id": identifier, "config": _clone(dict(config))}
    row["cost"] = _finite(candidate.get("cost", 0.0), "candidate cost")
    if row["cost"] < 0:
        raise ValueError("Candidate cost cannot be negative")
    metadata = candidate.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("Candidate metadata must be a mapping")
    row["metadata"] = _clone(dict(metadata))
    row["index"] = index
    row["config_hash"] = _semantic_sha256(row["config"])
    return row


def _validate_requirements(requirements: Any) -> list[dict[str, Any]]:
    if not isinstance(requirements, list) or not requirements:
        raise ValueError("At least one requirement is required")
    normalized: list[dict[str, Any]] = []
    for index, requirement in enumerate(requirements):
        try:
            # Keep the authored v1 mapping shape while validating the shared
            # engineering-margin contract, including units and availability.
            from sim.analysis.engineering_margins import Requirement

            Requirement.from_mapping(requirement, field=f"requirements[{index}]")
        except (TypeError, ValueError) as exc:
            raise ValueError(str(exc)) from exc
        normalized.append(_clone(dict(requirement)))
    return normalized


def make_plan(
    *,
    question: str,
    requirements: list[dict[str, Any]],
    baseline: Mapping[str, Any],
    candidates: list[Mapping[str, Any]],
    objective: Mapping[str, Any],
    source: Mapping[str, Any],
    confirmation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze a baseline, bounded design population and selection policy.

    ``objective.metric`` is resolved from retained evidence using the same
    dotted/slash path rules as engineering requirements.  ``sense`` is
    ``minimize`` or ``maximize``.  Confirmation settings are metadata only
    and never cause a solver call.
    """

    question = _text(question, "question")
    requirements = _validate_requirements(requirements)
    if not isinstance(baseline, Mapping) or not baseline:
        raise ValueError("A baseline design is required")
    baseline_candidate = _candidate({"id": "baseline", "config": baseline}, 0)
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("At least one candidate is required")
    rows = [_candidate(c, i + 1) for i, c in enumerate(candidates)]
    ids = [baseline_candidate["id"], *(r["id"] for r in rows)]
    if len(set(ids)) != len(ids):
        raise ValueError("Recovery candidate IDs must be unique")
    objective = dict(objective)
    allowed = {"metric", "sense", "units", "tie_tolerance", "cost_weight"}
    if set(objective) - allowed:
        raise ValueError("Unknown recovery objective field")
    metric = _text(objective.get("metric"), "objective metric")
    sense = objective.get("sense")
    if sense not in ("minimize", "maximize"):
        raise ValueError("Objective sense must be minimize or maximize")
    units = canonical_unit(_text(objective.get("units", "unitless"), "objective units"))
    tolerance = _finite(objective.get("tie_tolerance", 0.0), "objective tie_tolerance")
    if tolerance < 0:
        raise ValueError("Objective tie_tolerance cannot be negative")
    weight = _finite(objective.get("cost_weight", 0.0), "objective cost_weight")
    if weight < 0:
        raise ValueError("Objective cost_weight cannot be negative")
    objective = {
        "metric": metric,
        "sense": sense,
        "units": units,
        "tie_tolerance": tolerance,
        "cost_weight": weight,
    }
    if not isinstance(source, Mapping) or not source:
        raise ValueError("A source identity is required")
    if confirmation is None:
        confirmation = {
            "method": "fixed_independent_cases",
            "independent_stream": True,
            "requires_screen_exclusion": True,
        }
    elif not isinstance(confirmation, Mapping):
        raise ValueError("Confirmation policy must be a mapping")
    confirmation = _clone(dict(confirmation))
    if "method" in confirmation:
        confirmation["method"] = _text(confirmation["method"], "confirmation method")
    for flag in ("independent_stream", "requires_screen_exclusion"):
        if flag in confirmation and not isinstance(confirmation[flag], bool):
            raise ValueError(f"confirmation {flag} must be boolean")
    varying_paths = confirmation.get("varying_paths", [])
    if not isinstance(varying_paths, list) or any(not isinstance(path, str) or not path for path in varying_paths):
        raise ValueError("confirmation varying_paths must be a list of non-empty paths")
    if len(set(varying_paths)) != len(varying_paths):
        raise ValueError("confirmation varying_paths must be unique")
    record = {
        "schema_version": SCHEMA,
        "question": question,
        "requirements": requirements,
        "baseline": baseline_candidate,
        "candidates": rows,
        "objective": objective,
        "source": _clone(dict(source)),
        "confirmation": confirmation,
    }
    return _clone(record | {"plan_sha256": _semantic_sha256(record)})


def validate_plan(plan: Mapping[str, Any]) -> None:
    """Validate a frozen recovery plan and its content identity."""

    if not isinstance(plan, Mapping) or plan.get("schema_version") != SCHEMA:
        raise ValueError("Expected a confidence recovery plan")
    expected_fields = {
        "schema_version", "question", "requirements", "baseline", "candidates", "objective", "source", "confirmation",
        "plan_sha256",
    }
    if set(plan) != expected_fields:
        raise ValueError("Recovery plan has an invalid field set")
    try:
        expected = make_plan(
            question=plan["question"],
            requirements=plan["requirements"],
            baseline=plan["baseline"]["config"],
            candidates=[
                {k: v for k, v in row.items() if k in {"id", "config", "cost", "metadata"}}
                for row in plan["candidates"]
            ],
            objective=plan["objective"],
            source=plan["source"],
            confirmation=plan["confirmation"],
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid confidence recovery plan: {exc}") from exc
    expected_digest = _semantic_sha256({key: value for key, value in plan.items() if key != "plan_sha256"})
    if _digest(plan.get("plan_sha256"), "plan_sha256") != expected_digest:
        raise ValueError("Recovery plan digest changed")
    if _clone(dict(plan)) != expected:
        raise ValueError("Recovery plan changed")


def _finding(requirements: list[dict[str, Any]], evidence: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    results = evaluate_margin_matrix(requirements, evidence)["results"]
    statuses = {r["status"] for r in results}
    if "error" in statuses:
        return "error", results
    if "violated" in statuses:
        return "failed", results
    if statuses == {"passed"}:
        return "passed", results
    return "unknown", results


def _run_candidate(
    plan: Mapping[str, Any], candidate: Mapping[str, Any], runner: Callable[[dict[str, Any]], Mapping[str, Any]]
) -> dict[str, Any]:
    try:
        raw = runner(_clone(candidate["config"]))
    except Exception as exc:  # Keep solver failures separate from physical failures.
        return {
            "id": candidate["id"],
            "config": _clone(candidate["config"]),
            "config_hash": candidate["config_hash"],
            "execution": "error",
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "evidence": None,
            "results": [],
        }
    try:
        if not isinstance(raw, Mapping):
            raise ValueError("Recovery runner must return a mapping")
        runner_status = raw.get("status", "completed")
        if runner_status == "error":
            return {
                "id": candidate["id"],
                "config": _clone(candidate["config"]),
                "config_hash": candidate["config_hash"],
                "execution": "error",
                "status": "error",
                "error": _text(raw.get("error", "runner reported error"), "runner error"),
                "evidence": None,
                "results": [],
            }
        if runner_status not in ("completed", "uncertain", "out_of_domain"):
            raise ValueError("Runner returned an unsupported status")
        evidence = raw.get("evidence", raw)
        if not isinstance(evidence, Mapping):
            raise ValueError("Completed recovery result requires evidence")
        status, results = _finding(plan["requirements"], evidence)
        if runner_status in ("uncertain", "out_of_domain"):
            status = runner_status
        return {
            "id": candidate["id"],
            "config": _clone(candidate["config"]),
            "config_hash": candidate["config_hash"],
            "execution": "completed",
            "status": status,
            "error": None,
            "evidence": _clone(dict(evidence)),
            "results": _clone(results),
        }
    except Exception as exc:  # Preserve malformed/unresolved owner results as replayable errors.
        return {
            "id": candidate["id"],
            "config": _clone(candidate["config"]),
            "config_hash": candidate["config_hash"],
            "execution": "error",
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "evidence": None,
            "results": [],
        }


def screen(plan: Mapping[str, Any], runner: Callable[[dict[str, Any]], Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate baseline and every declared candidate once."""

    validate_plan(plan)
    candidates = [plan["baseline"], *plan["candidates"]]
    rows = [_run_candidate(plan, c, runner) for c in candidates]
    record = {
        "schema_version": SCREEN,
        "plan_sha256": plan["plan_sha256"],
        "population": rows,
        "screen_sha256": None,
    }
    record["screen_sha256"] = _semantic_sha256({k: v for k, v in record.items() if k != "screen_sha256"})
    verify_screen(plan, record)
    return _clone(record)


def _verify_row(
    plan: Mapping[str, Any], candidate: Mapping[str, Any], row: Mapping[str, Any], *, confirmation: bool = False
) -> None:
    fields = _CONFIRMATION_ROW_FIELDS if confirmation else _SCREEN_ROW_FIELDS
    if not isinstance(row, Mapping) or set(row) != fields:
        raise ValueError("Recovery result row has an invalid field set")
    if row.get("id") != candidate["id"] or row.get("config") != candidate["config"]:
        raise ValueError("Recovery result row configuration changed")
    if row.get("config_hash") != candidate["config_hash"] or _semantic_sha256(row.get("config")) != row.get("config_hash"):
        raise ValueError("Recovery result row configuration identity changed")
    if not isinstance(row.get("results"), list):
        raise ValueError("Recovery result row findings must be a list")
    execution = row.get("execution")
    status = row.get("status")
    if execution == "error":
        if status != "error" or not isinstance(row.get("error"), str) or not row["error"].strip():
            raise ValueError("Recovery error row is malformed")
        if row.get("evidence") is not None or row["results"]:
            raise ValueError("Recovery error row must not contain evidence")
        return
    if execution != "completed" or status not in _COMPLETED_STATUSES:
        raise ValueError("Recovery result row has an invalid execution status")
    if row.get("error") is not None or not isinstance(row.get("evidence"), Mapping):
        raise ValueError("Completed recovery row must contain evidence and no error")
    finding_status, finding_results = _finding(plan["requirements"], row["evidence"])
    if row["results"] != finding_results:
        raise ValueError("Recovery finding changed")
    if status in {"uncertain", "out_of_domain"}:
        return
    if status != finding_status:
        raise ValueError("Recovery finding status changed")


def _screen_population(plan: Mapping[str, Any], screen_packet: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if not isinstance(screen_packet, Mapping) or set(screen_packet) != {
        "schema_version", "plan_sha256", "population", "screen_sha256"
    }:
        raise ValueError("Expected a recovery screen packet")
    if screen_packet.get("schema_version") != SCREEN:
        raise ValueError("Expected a recovery screen packet")
    if screen_packet.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("Screen packet belongs to a different plan")
    if _digest(screen_packet.get("screen_sha256"), "screen_sha256") != _semantic_sha256(
        {key: screen_packet[key] for key in ("schema_version", "plan_sha256", "population")}
    ):
        raise ValueError("Screen packet changed")
    population = screen_packet.get("population")
    expected_candidates = [plan["baseline"], *plan["candidates"]]
    if not isinstance(population, list) or len(population) != len(expected_candidates):
        raise ValueError("Screen population does not match plan")
    by_id: dict[str, Mapping[str, Any]] = {}
    for candidate, row in zip(expected_candidates, population, strict=True):
        _verify_row(plan, candidate, row)
        if row["id"] in by_id:
            raise ValueError("Screen population contains duplicate candidate IDs")
        by_id[row["id"]] = row
    return by_id


def verify_screen(plan: Mapping[str, Any], screen_packet: Mapping[str, Any]) -> None:
    """Verify a retained screen packet without invoking its runner."""

    validate_plan(plan)
    _screen_population(plan, screen_packet)


def _declared_metric_units(evidence: Mapping[str, Any], metric: str) -> str | None:
    found, raw = resolve_metric(evidence, metric)
    if not found and isinstance(evidence.get("summary"), Mapping):
        found, raw = resolve_metric(evidence["summary"], metric)
    if found and isinstance(raw, Mapping) and isinstance(raw.get("units"), str):
        return canonical_unit(raw["units"])
    availability = evidence.get("metric_availability")
    if isinstance(availability, Mapping):
        keys = (metric, metric.replace(".", "/"), metric.rsplit(".", 1)[-1])
        declaration: Any = None
        for key in keys:
            if key in availability:
                declaration = availability[key]
                break
        if declaration is None:
            found_declaration, declaration = resolve_metric(availability, metric)
            if not found_declaration:
                declaration = None
        if isinstance(declaration, Mapping) and isinstance(declaration.get("units"), str):
            return canonical_unit(declaration["units"])
    return None


def _objective_evaluation(plan: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[float | None, str]:
    if row.get("status") != "passed":
        return None, f"screen_status:{row.get('status', 'missing')}"
    evidence = row.get("evidence")
    if not isinstance(evidence, Mapping):
        return None, "objective_evidence_missing"
    metric = plan["objective"]["metric"]
    availability = metric_availability(evidence, metric)
    if availability.get("status") != "evaluated":
        return None, f"objective_{availability.get('status', 'unavailable')}"
    value = availability.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None, "objective_value_invalid"
    expected_units = canonical_unit(plan["objective"]["units"])
    observed_units = _declared_metric_units(evidence, metric) or inferred_units(metric)
    if observed_units is None:
        return None, "objective_units_unknown"
    if canonical_unit(observed_units) != expected_units:
        return None, "objective_units_incompatible"
    return float(value), "eligible"


def _objective_value(plan: Mapping[str, Any], row: Mapping[str, Any]) -> float | None:
    return _objective_evaluation(plan, row)[0]


def select(plan: Mapping[str, Any], screen_packet: Mapping[str, Any]) -> dict[str, Any]:
    """Select the lowest-cost or best-objective feasible candidate.

    The baseline is reported for comparison and is never selected as a
    redesigned candidate.  Ties remain explicit and are resolved by declared
    candidate order only when the objective values are within tolerance.
    """

    validate_plan(plan)
    by_id = _screen_population(plan, screen_packet)
    baseline = by_id["baseline"]
    feasible = []
    for candidate in plan["candidates"]:
        row = by_id[candidate["id"]]
        value, _reason = _objective_evaluation(plan, row)
        if value is not None:
            cost = plan["objective"]["cost_weight"] * candidate["cost"]
            score = value - cost if plan["objective"]["sense"] == "maximize" else value + cost
            feasible.append((score, candidate, row, value))
    sense = plan["objective"]["sense"]
    feasible.sort(key=lambda item: (-item[0] if sense == "maximize" else item[0], item[1]["index"]))
    winner = feasible[0] if feasible else None
    ties = []
    if winner:
        for item in feasible:
            if abs(item[0] - winner[0]) <= plan["objective"]["tie_tolerance"]:
                ties.append(item[1]["id"])
    result = {
        "schema_version": SELECTION,
        "plan_sha256": plan["plan_sha256"],
        "screen_sha256": screen_packet["screen_sha256"],
        "baseline": baseline,
        "eligible": [item[1]["id"] for item in feasible],
        "status": "selected" if winner else "no_feasible_candidate",
        "selected_id": winner[1]["id"] if winner else None,
        "selected_value": winner[3] if winner else None,
        "ties": ties,
        "selection_basis": "objective_then_declared_order" if winner else "none",
    }
    result["selection_sha256"] = _semantic_sha256(result)
    return _clone(result)


def _validate_selection_shape(plan: Mapping[str, Any], selection: Mapping[str, Any]) -> None:
    fields = {
        "schema_version", "plan_sha256", "screen_sha256", "baseline", "eligible", "status",
        "selected_id", "selected_value", "ties", "selection_basis", "selection_sha256",
    }
    if not isinstance(selection, Mapping) or set(selection) != fields:
        raise ValueError("Recovery selection has an invalid field set")
    if selection.get("schema_version") != SELECTION:
        raise ValueError("Expected a recovery selection packet")
    if selection.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("Recovery selection belongs to a different plan")
    _digest(selection.get("screen_sha256"), "selection screen_sha256")
    if _digest(selection.get("selection_sha256"), "selection_sha256") != _semantic_sha256(
        {key: selection[key] for key in fields if key != "selection_sha256"}
    ):
        raise ValueError("Recovery selection changed")
    if not isinstance(selection.get("baseline"), Mapping):
        raise ValueError("Recovery selection baseline is invalid")
    if not isinstance(selection.get("eligible"), list):
        raise ValueError("Recovery selection eligibility is invalid")
    candidate_ids = [candidate["id"] for candidate in plan["candidates"]]
    if any(not isinstance(item, str) for item in selection["eligible"]):
        raise ValueError("Recovery selection eligible IDs are invalid")
    if len(selection["eligible"]) != len(set(selection["eligible"])) or any(item not in candidate_ids for item in selection["eligible"]):
        raise ValueError("Recovery selection eligible IDs are invalid")
    if selection.get("status") == "selected":
        if selection.get("selected_id") not in selection["eligible"]:
            raise ValueError("Recovery selection selected_id is not eligible")
        if (
            isinstance(selection.get("selected_value"), bool)
            or not isinstance(selection.get("selected_value"), (int, float))
            or not math.isfinite(float(selection["selected_value"]))
        ):
            raise ValueError("Recovery selection selected_value is invalid")
        if selection.get("selection_basis") != "objective_then_declared_order":
            raise ValueError("Recovery selection basis is invalid")
    elif selection.get("status") == "no_feasible_candidate":
        if selection.get("selected_id") is not None or selection.get("selected_value") is not None:
            raise ValueError("No-feasible selection must not choose a candidate")
        if selection.get("selection_basis") != "none":
            raise ValueError("No-feasible selection basis is invalid")
    else:
        raise ValueError("Recovery selection status is invalid")
    if not isinstance(selection.get("ties"), list) or len(selection["ties"]) != len(set(selection["ties"])):
        raise ValueError("Recovery selection ties are invalid")
    if any(item not in selection["eligible"] for item in selection["ties"]):
        raise ValueError("Recovery selection ties must be eligible candidates")


def verify_selection(
    plan: Mapping[str, Any], screen_packet: Mapping[str, Any], selection: Mapping[str, Any]
) -> None:
    """Verify a retained selection against the exact screen, without a runner."""

    validate_plan(plan)
    _screen_population(plan, screen_packet)
    _validate_selection_shape(plan, selection)
    expected = select(plan, screen_packet)
    if _clone(dict(selection)) != expected:
        raise ValueError("Recovery selection changed")


def _validate_selection_for_confirmation(plan: Mapping[str, Any], selection: Mapping[str, Any]) -> dict[str, Any]:
    _validate_selection_shape(plan, selection)
    if selection["status"] != "selected":
        raise ValueError("Cannot confirm without a selected candidate")
    selected = next((candidate for candidate in plan["candidates"] if candidate["id"] == selection["selected_id"]), None)
    if selected is None:
        raise ValueError("Selected candidate is not in the plan")
    return selected


def confirm(
    plan: Mapping[str, Any],
    selection: Mapping[str, Any],
    cases: list[Mapping[str, Any]],
    runner: Callable[[dict[str, Any]], Mapping[str, Any]],
) -> dict[str, Any]:
    """Run a fresh, explicitly supplied confirmation population.

    Case configs must differ from the selected design's config identity.  The
    caller supplies independent draws or scenarios, which are recorded with
    their role and source identity.  Screen evidence is never reused.
    """

    validate_plan(plan)
    selected = _validate_selection_for_confirmation(plan, selection)
    if not isinstance(cases, list) or not cases:
        raise ValueError("At least one confirmation case is required")
    prepared: list[dict[str, Any]] = []
    ids = set()
    seeds = set()
    screen_hashes = {plan["baseline"]["config_hash"], *(candidate["config_hash"] for candidate in plan["candidates"])}
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping) or set(case) - {"id", "config", "seed", "role", "source"}:
            raise ValueError("Invalid confirmation case")
        identifier = _identifier(case.get("id"), "confirmation case id")
        if identifier in ids:
            raise ValueError("Duplicate confirmation case id")
        ids.add(identifier)
        config = case.get("config")
        if not isinstance(config, Mapping) or not config:
            raise ValueError("Confirmation case config is required")
        config = _clone(dict(config))
        config_hash = _semantic_sha256(config)
        if plan["confirmation"].get("requires_screen_exclusion", True) and config_hash in screen_hashes:
            raise ValueError("Confirmation case reuses a screen configuration")
        seed = case.get("seed")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed in seeds:
                raise ValueError("Confirmation seeds must be unique nonnegative integers")
            seeds.add(seed)
        varying = plan["confirmation"].get("varying_paths", [])
        if varying:
            left, right = _clone(selected["config"]), _clone(dict(config))
            for path in varying:
                try:
                    _deep_set(left, path, "__varying__")
                    _deep_set(right, path, "__varying__")
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Unknown confirmation varying path {path}") from exc
            if left != right:
                raise ValueError("Confirmation changed a non-varying selected input")
        role = _text(case.get("role", "confirmation"), "confirmation role")
        if role != "confirmation":
            raise ValueError("Confirmation cases must have role confirmation")
        source = _clone(case.get("source", "independent"))
        prepared.append(
            {
                "index": index,
                "id": identifier,
                "config": config,
                "config_hash": config_hash,
                "role": role,
                "seed": seed,
                "source": source,
            }
        )
    rows = []
    for case in prepared:
        row = _run_candidate(plan, case, runner)
        row.update({key: case[key] for key in ("index", "role", "seed", "source")})
        rows.append(row)
    passed = sum(row["status"] == "passed" for row in rows)
    status = (
        "passed"
        if passed == len(rows)
        else "failed"
        if any(row["status"] == "failed" for row in rows)
        else "inconclusive"
    )
    record = {
        "schema_version": CONFIRMATION,
        "plan_sha256": plan["plan_sha256"],
        "selection_sha256": selection["selection_sha256"],
        "candidate_id": selected["id"],
        "cases": rows,
        "status": status,
        "counts": {
            "planned": len(rows),
            "passed": passed,
            "failed": sum(row["status"] == "failed" for row in rows),
            "inconclusive": len(rows) - passed - sum(row["status"] == "failed" for row in rows),
        },
    }
    record["confirmation_sha256"] = _semantic_sha256(record)
    return _clone(record)


def verify_confirmation(plan: Mapping[str, Any], confirmation: Mapping[str, Any]) -> None:
    """Verify a confirmation packet without executing its runner."""

    validate_plan(plan)
    fields = {
        "schema_version", "plan_sha256", "selection_sha256", "candidate_id", "cases", "status", "counts",
        "confirmation_sha256",
    }
    if not isinstance(confirmation, Mapping) or set(confirmation) != fields or confirmation.get("schema_version") != CONFIRMATION:
        raise ValueError("Expected a confirmation packet")
    without_digest = {key: confirmation[key] for key in fields if key != "confirmation_sha256"}
    if _digest(confirmation.get("confirmation_sha256"), "confirmation_sha256") != _semantic_sha256(without_digest):
        raise ValueError("Confirmation packet changed")
    if confirmation.get("plan_sha256") != plan["plan_sha256"]:
        raise ValueError("Confirmation belongs to a different recovery plan")
    _digest(confirmation.get("selection_sha256"), "confirmation selection_sha256")
    selected = next((candidate for candidate in plan["candidates"] if candidate["id"] == confirmation.get("candidate_id")), None)
    if selected is None:
        raise ValueError("Confirmation candidate is not in the plan")
    if not isinstance(confirmation.get("cases"), list) or not confirmation["cases"]:
        raise ValueError("Confirmation has no cases")
    screen_hashes = {plan["baseline"]["config_hash"], *(candidate["config_hash"] for candidate in plan["candidates"])}
    ids: set[str] = set()
    seeds: set[int] = set()
    varying = plan["confirmation"].get("varying_paths", [])
    for index, row in enumerate(confirmation["cases"]):
        if not isinstance(row, Mapping) or set(row) != _CONFIRMATION_ROW_FIELDS:
            raise ValueError("Confirmation contains an invalid case")
        if row.get("index") != index or row.get("role") != "confirmation":
            raise ValueError("Confirmation case identity changed")
        if row.get("id") in ids:
            raise ValueError("Confirmation contains duplicate case IDs")
        ids.add(row["id"])
        if row.get("seed") is not None:
            if isinstance(row["seed"], bool) or not isinstance(row["seed"], int) or row["seed"] < 0 or row["seed"] in seeds:
                raise ValueError("Confirmation seeds changed")
            seeds.add(row["seed"])
        if plan["confirmation"].get("requires_screen_exclusion", True) and row.get("config_hash") in screen_hashes:
            raise ValueError("Confirmation case reuses a screen configuration")
        if varying:
            left, right = _clone(selected["config"]), _clone(row["config"])
            try:
                for path in varying:
                    _deep_set(left, path, "__varying__")
                    _deep_set(right, path, "__varying__")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Unknown confirmation varying path {path}") from exc
            if left != right:
                raise ValueError("Confirmation changed a non-varying selected input")
        _verify_row(plan, {"id": row["id"], "config": row["config"], "config_hash": row["config_hash"]}, row, confirmation=True)
    expected_counts = {
        "planned": len(confirmation["cases"]),
        "passed": sum(row["status"] == "passed" for row in confirmation["cases"]),
        "failed": sum(row["status"] == "failed" for row in confirmation["cases"]),
        "inconclusive": sum(row["status"] not in ("passed", "failed") for row in confirmation["cases"]),
    }
    if confirmation.get("counts") != expected_counts:
        raise ValueError("Confirmation counts changed")
    expected_status = (
        "passed"
        if expected_counts["passed"] == expected_counts["planned"]
        else "failed"
        if expected_counts["failed"]
        else "inconclusive"
    )
    if confirmation.get("status") != expected_status:
        raise ValueError("Confirmation status changed")


__all__ = [
    "SCHEMA",
    "SCREEN",
    "SELECTION",
    "CONFIRMATION",
    "make_plan",
    "validate_plan",
    "screen",
    "verify_screen",
    "select",
    "verify_selection",
    "confirm",
    "verify_confirmation",
]
