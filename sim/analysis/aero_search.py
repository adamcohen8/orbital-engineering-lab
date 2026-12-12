"""Bounded deterministic search and evidence for atmospheric missions.

Search orchestration lives here. Every candidate is evaluated by a caller supplied
mission runner, which must use the authoritative OEL simulator.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from sim.analysis.engineering_margins import metric_availability

SCHEMA = "oel.aero_mission_search.v1"
EVIDENCE_SCHEMA = "oel.aero_mission_search_evidence.v1"
_MAX_VARIABLES, _MAX_EVALUATIONS, _MAX_HOLDOUTS = 32, 4096, 32
_MAX_SAMPLES = 2_000_000


class AeroSearchError(ValueError):
    """Invalid search definition or evidence packet."""


MissionRunner = Callable[[Mapping[str, Any]], Mapping[str, Any]]
HoldoutRunner = Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]]


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise AeroSearchError(f"{name} must be numeric.")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise AeroSearchError(f"{name} must be numeric.") from exc
    if not math.isfinite(out):
        raise AeroSearchError(f"{name} must be finite.")
    return out


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise AeroSearchError(f"{name} must be an object.")
    return dict(value)


def _lookup(value: Mapping[str, Any], quantity: str) -> float:
    current: Any = value
    parts = [x for x in str(quantity).replace("/", ".").split(".") if x]
    if not parts:
        raise AeroSearchError("A metric quantity cannot be empty.")
    for part in parts:
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(quantity)
        current = current[part]
    return _finite(current, f"summary.{quantity}")


def _metric_state(
    summary: Mapping[str, Any], quantity: str, *, candidate: Mapping[str, Any] | None = None
) -> tuple[str, float | None, str | None]:
    """Return availability, numeric value and reason for one search metric."""

    state = metric_availability(summary, quantity, candidate=candidate)
    status = str(state.get("status", "unavailable"))
    if status != "evaluated":
        return status, None, str(state.get("reason", status))
    try:
        return status, _finite(state.get("value"), f"summary.{quantity}"), None
    except AeroSearchError as exc:
        return "invalid", None, str(exc)


def _variable_path(path: str) -> tuple[str, ...]:
    parts = tuple(x for x in str(path).replace("/", ".").split(".") if x)
    if not parts:
        raise AeroSearchError("A variable path cannot be empty.")
    return parts


def _set_path(target: dict[str, Any], path: str, value: Any) -> None:
    parts = _variable_path(path)
    current = target
    for part in parts[:-1]:
        child = current.get(part)
        if child is None:
            child = {}
            current[part] = child
        if not isinstance(child, dict):
            raise AeroSearchError(f"Variable path {path!r} crosses a non-object field.")
        current = child
    current[parts[-1]] = value


@dataclass(frozen=True)
class SearchVariable:
    name: str
    path: str
    initial: float
    lower: float
    upper: float
    values: tuple[float, ...]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SearchVariable:
        raw = dict(value)
        extra = sorted(set(raw) - {"name", "path", "initial", "lower", "upper", "values", "grid"})
        if extra:
            raise AeroSearchError(f"Unknown variable fields: {extra}.")
        name, path = str(raw.get("name", "")).strip(), str(raw.get("path", "")).strip()
        if not name or not path:
            raise AeroSearchError("Each variable requires name and path.")
        initial = _finite(raw.get("initial"), f"variable {name}.initial")
        lower, upper = (
            _finite(raw.get("lower"), f"variable {name}.lower"),
            _finite(raw.get("upper"), f"variable {name}.upper"),
        )
        if lower > upper or not lower <= initial <= upper:
            raise AeroSearchError(f"Variable {name!r} has invalid bounds.")
        if raw.get("values") is not None:
            values = tuple(_finite(x, f"variable {name}.values") for x in raw["values"])
            if not values or len(set(values)) != len(values) or any(x < lower or x > upper for x in values):
                raise AeroSearchError(f"Variable {name!r}.values is invalid.")
        else:
            count = int(raw.get("grid", 3))
            if count < 2 or count > 64:
                raise AeroSearchError(f"Variable {name!r}.grid must be between 2 and 64.")
            # Emit the supplied bounds exactly. A rounded endpoint outside the
            # interval would make the saved problem fail its own replay validation.
            knots = {lower, initial, upper}
            for i in range(1, count - 1):
                value = lower + (upper - lower) * i / (count - 1)
                if not math.isfinite(value):
                    fraction = i / (count - 1)
                    value = (1 - fraction) * lower + fraction * upper
                knots.add(min(upper, max(lower, value)))
            values = tuple(sorted(knots))
        return cls(name, path, initial, lower, upper, values)

    def to_mapping(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "initial": self.initial,
            "lower": self.lower,
            "upper": self.upper,
            "values": list(self.values),
        }


@dataclass(frozen=True)
class SearchConstraint:
    quantity: str
    lower: float | None = None
    upper: float | None = None
    tolerance: float = 0.0

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> SearchConstraint:
        raw = dict(value)
        extra = sorted(set(raw) - {"name", "quantity", "lower", "upper", "tolerance"})
        if extra:
            raise AeroSearchError(f"Unknown constraint fields: {extra}.")
        quantity = str(raw.get("quantity", "")).strip()
        lower = None if raw.get("lower") is None else _finite(raw["lower"], f"constraint {quantity}.lower")
        upper = None if raw.get("upper") is None else _finite(raw["upper"], f"constraint {quantity}.upper")
        tolerance = _finite(raw.get("tolerance", 0.0), f"constraint {quantity}.tolerance")
        if (
            not quantity
            or tolerance < 0
            or (lower is None and upper is None)
            or (lower is not None and upper is not None and lower > upper)
        ):
            raise AeroSearchError(f"Invalid constraint {quantity!r}.")
        return cls(quantity, lower, upper, tolerance)

    def violation(self, summary: Mapping[str, Any], *, candidate: Mapping[str, Any] | None = None) -> str | None:
        status, actual, reason = _metric_state(summary, self.quantity, candidate=candidate)
        if status != "evaluated" or actual is None:
            return f"metric {self.quantity!r} unavailable ({status}): {reason or status}"
        if self.lower is not None and actual < self.lower - self.tolerance:
            return f"{self.quantity}={actual:g} below {self.lower:g}"
        if self.upper is not None and actual > self.upper + self.tolerance:
            return f"{self.quantity}={actual:g} above {self.upper:g}"
        return None


@dataclass(frozen=True)
class AeroMissionSearchProblem:
    name: str
    candidate_base: dict[str, Any]
    variables: tuple[SearchVariable, ...]
    objective_quantity: str
    objective_sense: str
    constraints: tuple[SearchConstraint, ...]
    evaluation_budget: int
    holdout_cases: tuple[dict[str, Any], ...]
    holdout_top_k: int
    require_runner_feasible: bool

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> AeroMissionSearchProblem:
        raw = dict(value)
        extra = sorted(
            set(raw)
            - {
                "schema_version",
                "name",
                "candidate_base",
                "variables",
                "objective",
                "constraints",
                "evaluation_budget",
                "holdout_cases",
                "holdout_top_k",
                "require_runner_feasible",
            }
        )
        if extra:
            raise AeroSearchError(f"Unknown search fields: {extra}.")
        if raw.get("schema_version") != SCHEMA:
            raise AeroSearchError(f"schema_version must be {SCHEMA!r}.")
        variables = tuple(SearchVariable.from_mapping(x) for x in raw.get("variables", []))
        if not variables or len(variables) > _MAX_VARIABLES or len({x.name for x in variables}) != len(variables):
            raise AeroSearchError(f"variables must contain unique entries (maximum {_MAX_VARIABLES}).")
        paths = sorted(_variable_path(variable.path) for variable in variables)
        if any(path == following[:len(path)] for path, following in zip(paths, paths[1:])):
            raise AeroSearchError("Variable paths must not overlap.")
        objective = _mapping(raw.get("objective"), "objective")
        quantity, sense = (
            str(objective.get("quantity", "")).strip(),
            str(objective.get("sense", "minimize")).lower().strip(),
        )
        if not quantity or sense not in {"minimize", "maximize"}:
            raise AeroSearchError("objective needs quantity and sense=minimize|maximize.")
        budget = int(raw.get("evaluation_budget", 64))
        if budget < 1 or budget > _MAX_EVALUATIONS:
            raise AeroSearchError(f"evaluation_budget must be between 1 and {_MAX_EVALUATIONS}.")
        holdouts = tuple(_mapping(x, "holdout_case") for x in raw.get("holdout_cases", []))
        top_k = int(raw.get("holdout_top_k", 1))
        if len(holdouts) > _MAX_HOLDOUTS or top_k < 0 or top_k > budget:
            raise AeroSearchError("Invalid holdout count or holdout_top_k.")
        require_runner_feasible = raw.get("require_runner_feasible", True)
        if not isinstance(require_runner_feasible, bool):
            raise AeroSearchError("require_runner_feasible must be boolean.")
        return cls(
            str(raw.get("name", "")).strip() or "aero_mission_search",
            copy.deepcopy(_mapping(raw.get("candidate_base", {}), "candidate_base")),
            variables,
            quantity,
            sense,
            tuple(SearchConstraint.from_mapping(x) for x in raw.get("constraints", [])),
            budget,
            holdouts,
            top_k,
            require_runner_feasible,
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA,
            "name": self.name,
            "candidate_base": copy.deepcopy(self.candidate_base),
            "variables": [x.to_mapping() for x in self.variables],
            "objective": {"quantity": self.objective_quantity, "sense": self.objective_sense},
            "constraints": [x.__dict__.copy() for x in self.constraints],
            "evaluation_budget": self.evaluation_budget,
            "holdout_cases": [copy.deepcopy(x) for x in self.holdout_cases],
            "holdout_top_k": self.holdout_top_k,
            "require_runner_feasible": self.require_runner_feasible,
        }


def _candidate_grid(problem: AeroMissionSearchProblem) -> list[dict[str, float]]:
    # Enumerate a mixed-radix grid without materialising a potentially huge
    # Cartesian product.  Every emitted row contains every declared variable,
    # including when the evaluation budget is smaller than the full grid.
    sizes = [len(variable.values) for variable in problem.variables]
    total = 1
    for size in sizes:
        total *= size
    count = min(total, problem.evaluation_budget)
    rows: list[dict[str, float]] = []
    for ordinal in range(count):
        index = ordinal
        row: dict[str, float] = {}
        for variable, size in zip(problem.variables, sizes):
            slot = index % size
            index //= size
            row[variable.name] = variable.values[slot]
        rows.append(row)
    initial = {v.name: v.initial for v in problem.variables}
    if initial not in rows:
        rows.insert(0, initial)
    return rows[: problem.evaluation_budget]


def _candidate_config(problem: AeroMissionSearchProblem, values: Mapping[str, float]) -> dict[str, Any]:
    result = copy.deepcopy(problem.candidate_base)
    by_name = {v.name: v for v in problem.variables}
    for name, value in values.items():
        _set_path(result, by_name[name].path, float(value))
    return result


def _vehicle_identity(
    candidate: Mapping[str, Any],
    runner_result: Mapping[str, Any] | None = None,
    summary: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Resolve and bind the vehicle used by one nominal or holdout run.

    Search candidates may omit ``vehicle`` to select the atmospheric adapter's
    historical default.  Resolve that default here as well as explicit
    definitions so the evidence packet still carries a stable physical-input
    identity.  A runner may report its own identity; when it does, it must
    agree with the candidate rather than silently evaluating a different
    vehicle.
    """

    from sim.analysis.vehicle_definition import resolve_vehicle_definition

    vehicle = resolve_vehicle_definition(candidate.get("vehicle"))
    digest = vehicle.content_sha256
    declared: list[Any] = []
    for source in (runner_result, summary):
        if isinstance(source, Mapping) and source.get("vehicle_definition_sha256") is not None:
            declared.append(source["vehicle_definition_sha256"])
    if any(str(value) != digest for value in declared):
        raise AeroSearchError(
            "runner vehicle_definition_sha256 does not match the candidate vehicle definition."
        )
    return {"vehicle_id": vehicle.vehicle_id, "vehicle_definition_sha256": digest}


def _runner_result(result: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not isinstance(result, Mapping):
        raise AeroSearchError("Mission runner must return a mapping.")
    summary = _mapping(result.get("summary", result), "runner.summary")
    if "metric_availability" in result:
        if "metric_availability" in summary and result["metric_availability"] != summary["metric_availability"]:
            raise AeroSearchError("Conflicting metric availability declarations.")
        summary["metric_availability"] = result["metric_availability"]
    samples_raw = result.get("samples", [])
    if (
        not isinstance(samples_raw, Sequence)
        or isinstance(samples_raw, (str, bytes))
        or len(samples_raw) > _MAX_SAMPLES
    ):
        raise AeroSearchError("runner.samples must be a bounded array.")
    samples = [_mapping(x, "runner.sample") for x in samples_raw]
    _canonical({"summary": summary, "samples": samples})
    return summary, samples


def _scalar_items(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    items: dict[str, Any] = {}
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(child, Mapping):
            items.update(_scalar_items(child, path))
        elif isinstance(child, (int, float, bool)) or child is None:
            items[path] = child
    return items


def _raw_lookup(value: Mapping[str, Any], quantity: str) -> tuple[bool, Any]:
    current: Any = value
    for part in [x for x in str(quantity).replace("/", ".").split(".") if x]:
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _assess_feasibility(
    problem: AeroMissionSearchProblem,
    summary: Mapping[str, Any],
    *,
    candidate: Mapping[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Apply the same mission and search constraints to nominal and holdout cases."""
    runner_feasible = summary.get("feasible", True)
    violations = [x for c in problem.constraints if (x := c.violation(summary, candidate=candidate)) is not None]
    if not isinstance(runner_feasible, bool):
        return False, ["runner.summary.feasible must be boolean", *violations]
    # A relaxed target may rank a recovered shortfall. Never promote a
    # non-exit, depleted vehicle or safety violation to a recovery result.
    invalid_flight = "status" in summary and (
        summary["status"] != "completed" or summary.get("violations", "") not in ("", "plane")
    )
    if invalid_flight or (not runner_feasible and problem.require_runner_feasible):
        detail = summary.get("violations") or "runner reported infeasible"
        violations.append(f"runner: {detail}")
    return runner_feasible, violations


def run_search(
    problem: AeroMissionSearchProblem | Mapping[str, Any],
    runner: MissionRunner,
    *,
    holdout_runner: HoldoutRunner | None = None,
) -> dict[str, Any]:
    """Run the declared grid and retain every outcome, including failures."""
    if not isinstance(problem, AeroMissionSearchProblem):
        problem = AeroMissionSearchProblem.from_mapping(problem)
    records: list[dict[str, Any]] = []
    for ordinal, values in enumerate(_candidate_grid(problem)):
        candidate = _candidate_config(problem, values)
        record: dict[str, Any] = {"ordinal": ordinal, "variables": dict(values), "candidate_sha256": _sha(candidate)}
        try:
            runner_output = runner(candidate)
            summary, samples = _runner_result(runner_output)
            record.update(_vehicle_identity(candidate, runner_output, summary))
            runner_feasible, violations = _assess_feasibility(problem, summary, candidate=candidate)
            try:
                objective_status, objective, objective_reason = _metric_state(
                    summary, problem.objective_quantity, candidate=candidate
                )
                if objective_status != "evaluated" or objective is None:
                    raise AeroSearchError(
                        f"metric {problem.objective_quantity!r} unavailable ({objective_status}): "
                        f"{objective_reason or objective_status}"
                    )
            except (KeyError, AeroSearchError) as exc:
                objective, violations = None, [str(exc), *violations]
            record.update(
                summary=summary,
                sample_count=len(samples),
                objective_value=objective,
                violations=violations,
                runner_feasible=runner_feasible,
                partial_recovery=not runner_feasible,
                feasible=objective is not None and not violations,
            )
            metric_names = {problem.objective_quantity, *(item.quantity for item in problem.constraints)}
            record["metric_availability"] = {
                quantity: metric_availability(summary, quantity, candidate=candidate)
                for quantity in sorted(metric_names)
            }
        except Exception as exc:
            record.update(
                sample_count=0,
                objective_value=None,
                violations=[f"runner_error: {type(exc).__name__}: {exc}"],
                feasible=False,
            )
        records.append(record)
    feasible = [x for x in records if x.get("feasible")]
    feasible.sort(
        key=lambda x: (
            (x["objective_value"] if problem.objective_sense == "minimize" else -x["objective_value"]),
            x["candidate_sha256"],
        )
    )
    best = feasible[0] if feasible else None
    holdouts: list[dict[str, Any]] = []
    if best and holdout_runner and problem.holdout_cases and problem.holdout_top_k:
        for candidate_record in feasible[: problem.holdout_top_k]:
            candidate = _candidate_config(problem, candidate_record["variables"])
            for case in problem.holdout_cases:
                name, overrides = str(case.get("name", "holdout")), dict(case.get("overrides", {}))
                effective = {**candidate, **overrides}
                try:
                    runner_output = holdout_runner(candidate, overrides)
                    summary, samples = _runner_result(runner_output)
                    identity = _vehicle_identity(effective, runner_output, summary)
                    runner_feasible, violations = _assess_feasibility(problem, summary, candidate=effective)
                    metric_names = {item.quantity for item in problem.constraints}
                    holdouts.append(
                        {
                            "name": name,
                            "candidate_ordinal": candidate_record["ordinal"],
                            "summary": summary,
                            "sample_count": len(samples),
                            "runner_feasible": runner_feasible,
                            "partial_recovery": not runner_feasible,
                            "feasible": not violations,
                            "violations": violations,
                            "metric_availability": {
                                quantity: metric_availability(summary, quantity, candidate=effective)
                                for quantity in sorted(metric_names)
                            },
                            "candidate_sha256": _sha(candidate),
                            "overrides_sha256": _sha(overrides),
                            **identity,
                        }
                    )
                except Exception as exc:
                    try:
                        identity = _vehicle_identity(effective)
                    except Exception:
                        identity = {}
                    holdouts.append(
                        {
                            "name": name,
                            "candidate_ordinal": candidate_record["ordinal"],
                            "feasible": False,
                            "violations": [f"runner_error: {type(exc).__name__}: {exc}"],
                            "candidate_sha256": _sha(candidate),
                            "overrides_sha256": _sha(overrides),
                            **identity,
                        }
                    )
    if best is None:
        disposition = "no_feasible_candidate"
    elif best.get("runner_feasible", True):
        disposition = "feasible_candidate_found"
    else:
        disposition = "partial_recovery_candidate_found"
    packet = {
        "schema_version": EVIDENCE_SCHEMA,
        "problem": problem.to_mapping(),
        "problem_sha256": _sha(problem.to_mapping()),
        "implementation": "sim.analysis.aero_search",
        "evaluations": records,
        "feasible_count": len(feasible),
        "best": best,
        "holdouts": holdouts,
        "search_disposition": disposition,
        "global_optimum_claim": False,
    }
    packet["evidence_sha256"] = _sha(packet)
    return packet


def write_evidence(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, Any]:
    packet = copy.deepcopy(dict(result))
    expected = packet.pop("evidence_sha256", None)
    if expected != _sha(packet):
        raise AeroSearchError("Search evidence digest does not match contents.")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    payload = dict(packet, evidence_sha256=expected)
    encoded = _canonical(payload) + b"\n"
    path = root / "aero_mission_search.json"
    path.write_bytes(encoded)
    return {
        "schema_version": EVIDENCE_SCHEMA,
        "path": str(path),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "evidence_sha256": expected,
        "bytes": len(encoded),
    }


def read_evidence(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text())
    if value.get("schema_version") != EVIDENCE_SCHEMA:
        raise AeroSearchError("Unsupported aero search evidence schema.")
    expected = value.get("evidence_sha256")
    packet = dict(value)
    packet.pop("evidence_sha256", None)
    if expected != _sha(packet):
        raise AeroSearchError("Aero search evidence digest mismatch.")
    return value


def _metric_mismatches(
    expected: Mapping[str, Any], actual: Mapping[str, Any], quantities: set[str], *, prefix: str = ""
) -> dict[str, dict[str, Any]]:
    """Compare retained scalar metrics without silently dropping unavailable values."""
    mismatches = {}
    for key, value in expected.items():
        path = f"{prefix}{key}"
        observed = actual.get(key)
        if isinstance(value, Mapping):
            nested = observed if isinstance(observed, Mapping) else {}
            mismatches.update(_metric_mismatches(value, nested, quantities, prefix=f"{path}."))
        elif path in quantities or (isinstance(value, (int, float)) and not isinstance(value, bool)):
            value = _finite(value, path)
            try:
                metric = _finite(observed, path)
            except AeroSearchError:
                mismatches[path] = {
                    "expected": value,
                    "actual": observed,
                    "reason": "invalid" if key in actual else "missing",
                }
            else:
                if not math.isclose(metric, value, rel_tol=1e-9, abs_tol=1e-9):
                    mismatches[path] = {"expected": value, "actual": metric}
    return mismatches


def replay_evidence(path: str | Path, runner: MissionRunner) -> dict[str, Any]:
    packet = read_evidence(path)
    best = packet.get("best")
    if not best:
        return {"status": "no_feasible_candidate", "matched": True, "evidence_sha256": packet["evidence_sha256"]}
    problem = AeroMissionSearchProblem.from_mapping(packet["problem"])
    candidate = _candidate_config(problem, best["variables"])
    runner_output = runner(candidate)
    summary, samples = _runner_result(runner_output)
    actual_identity = _vehicle_identity(candidate, runner_output, summary)
    expected = best["summary"]
    # Declared quantities may be numeric strings, including in nested summaries.
    quantities = {
        ".".join(part for part in quantity.replace("/", ".").split(".") if part)
        for quantity in (problem.objective_quantity, *(c.quantity for c in problem.constraints))
    }
    mismatches = _metric_mismatches(expected, summary, quantities)
    expected_digest = best.get("vehicle_definition_sha256")
    if expected_digest is not None and actual_identity["vehicle_definition_sha256"] != expected_digest:
        mismatches["vehicle_definition_sha256"] = {
            "expected": expected_digest,
            "actual": actual_identity["vehicle_definition_sha256"],
            "reason": "vehicle_definition_changed",
        }
    expected_availability = best.get("metric_availability", {})
    for quantity, expected_state in expected_availability.items():
        metric_path = ".".join(part for part in quantity.replace("/", ".").split(".") if part)
        if metric_path in mismatches:
            continue
        actual_state = metric_availability(summary, quantity, candidate=candidate)
        # Compare declared metrics through the same resolver used for ranking.
        # It understands arrays and wrappers as well as scalar summary fields.
        if expected_state.get("status") == actual_state.get("status") == "evaluated":
            old = expected_state["value"]
            new = actual_state["value"]
            if not math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-9):
                mismatches[metric_path] = {"expected": old, "actual": new}
        elif actual_state != expected_state:
            mismatches[f"availability.{quantity}"] = {
                "expected": expected_state,
                "actual": actual_state,
                "reason": "availability_changed",
            }
    for key in ("status", "violations"):
        if expected.get(key) != summary.get(key):
            mismatches[key] = {"expected": expected.get(key), "actual": summary.get(key)}
    if "feasible" in expected or "feasible" in summary:
        expected_flag = expected.get("feasible", True)
        if summary.get("feasible") is not expected_flag:
            mismatches["feasible"] = {"expected": expected_flag, "actual": summary.get("feasible")}
    return {
        "status": "replayed",
        "matched": not mismatches,
        "mismatches": mismatches,
        "sample_count": len(samples),
        "evidence_sha256": packet["evidence_sha256"],
    }


# Domain-qualified aliases keep the shared analysis namespace unambiguous.
run_aero_mission_search = run_search
read_aero_search_evidence = read_evidence
replay_aero_search_evidence = replay_evidence
write_aero_search_evidence = write_evidence

__all__ = [
    "AeroMissionSearchProblem",
    "AeroSearchError",
    "SearchConstraint",
    "SearchVariable",
    "read_evidence",
    "replay_evidence",
    "run_search",
    "write_evidence",
    "read_aero_search_evidence",
    "replay_aero_search_evidence",
    "run_aero_mission_search",
    "write_aero_search_evidence",
]
