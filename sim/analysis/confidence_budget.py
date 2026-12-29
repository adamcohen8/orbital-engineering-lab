"""Bounded engineering uncertainty budgets over retained case evidence.

This module deliberately consumes observations instead of advancing a
simulation.  It attributes variation in a declared metric to factors in a
balanced design, reports model and numerical alternatives separately, and
suggests follow-up measurements from the observed margin spread.  The
calculation is descriptive.  It is not a probability of mission success and
does not infer untested regions.
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import product
from typing import Any, Mapping, Sequence

from sim.analysis.study_lifecycle import _clone, _semantic_sha256

SCHEMA = "oel.confidence.budget.v1"

__all__ = [
    "SCHEMA",
    "make_budget_plan",
    "budget_cases",
    "evaluate_budget",
    "recommend_followups",
]

_KINDS = {"aleatory", "design", "model", "numerical"}
_OPERATORS = {"less_than", "less_than_or_equal", "greater_than", "greater_than_or_equal"}


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite numeric")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be finite numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite numeric")
    return result


def _unique_numbers(values: Any, field: str) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)) or not values:
        raise ValueError(f"{field} must be a non-empty sequence")
    result = [_number(value, f"{field}[{i}]") for i, value in enumerate(values)]
    if len(set(result)) != len(result):
        raise ValueError(f"{field} contains duplicate levels")
    return result


def make_budget_plan(
    question: str,
    factors: Sequence[Mapping[str, Any]],
    outputs: Sequence[Mapping[str, Any]],
    *,
    baseline: Mapping[str, Any] | None = None,
    design: str = "full_factorial",
    resource_budget: Mapping[str, Any] | None = None,
    replicates: int = 1,
    correlation_groups: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Freeze a bounded budget design.

    Factors are explicit, finite level sets.  ``kind`` identifies whether a
    factor is an aleatory input, a design choice, a model alternative, or a
    numerical setting.  Those classes remain separate in the resulting
    report.  Outputs contain an id and units and may include a threshold and
    operator for margin classification.
    """

    if design != "full_factorial":
        raise ValueError("Only the explicit full_factorial budget design is supported")
    if not isinstance(factors, Sequence) or isinstance(factors, (str, bytes, bytearray)) or not factors:
        raise ValueError("factors must be a non-empty sequence")
    if not isinstance(outputs, Sequence) or isinstance(outputs, (str, bytes, bytearray)) or not outputs:
        raise ValueError("outputs must be a non-empty sequence")
    normalized_factors: list[dict[str, Any]] = []
    factor_ids: set[str] = set()
    for index, raw in enumerate(factors):
        if not isinstance(raw, Mapping):
            raise ValueError(f"factors[{index}] must be a mapping")
        item = dict(raw)
        identifier = _text(item.get("id"), f"factors[{index}].id")
        if identifier in factor_ids:
            raise ValueError(f"duplicate factor id {identifier!r}")
        factor_ids.add(identifier)
        kind = _text(item.get("kind", "aleatory"), f"factors[{index}].kind").lower()
        if kind not in _KINDS:
            raise ValueError(f"factors[{index}].kind must be one of {sorted(_KINDS)}")
        units = _text(item.get("units"), f"factors[{index}].units")
        source = _text(item.get("source"), f"factors[{index}].source")
        levels = _unique_numbers(item.get("levels"), f"factors[{index}].levels")
        nominal = _number(item.get("nominal", levels[0]), f"factors[{index}].nominal")
        if nominal not in levels:
            raise ValueError(f"factors[{index}].nominal must be one of its levels")
        normalized = {
            "id": identifier,
            "kind": kind,
            "units": units,
            "source": source,
            "levels": levels,
            "nominal": nominal,
        }
        if "convergence_tolerance" in item:
            normalized["convergence_tolerance"] = _number(
                item["convergence_tolerance"], f"factors[{index}].convergence_tolerance"
            )
            if normalized["convergence_tolerance"] < 0:
                raise ValueError(f"factors[{index}].convergence_tolerance must be nonnegative")
        normalized_factors.append(normalized)
    normalized_outputs: list[dict[str, Any]] = []
    output_ids: set[str] = set()
    for index, raw in enumerate(outputs):
        if not isinstance(raw, Mapping):
            raise ValueError(f"outputs[{index}] must be a mapping")
        identifier = _text(raw.get("id"), f"outputs[{index}].id")
        if identifier in output_ids:
            raise ValueError(f"duplicate output id {identifier!r}")
        output_ids.add(identifier)
        row = {"id": identifier, "units": _text(raw.get("units"), f"outputs[{index}].units")}
        if "threshold" in raw:
            row["threshold"] = _number(raw["threshold"], f"outputs[{index}].threshold")
            operator = _text(raw.get("operator"), f"outputs[{index}].operator")
            if operator not in _OPERATORS:
                raise ValueError(f"outputs[{index}].operator is unsupported")
            row["operator"] = operator
        normalized_outputs.append(row)
    if baseline is None:
        baseline = {factor["id"]: factor["nominal"] for factor in normalized_factors}
    if set(baseline) != factor_ids:
        raise ValueError("baseline must provide exactly one value for every factor")
    baseline_values = {key: _number(value, f"baseline.{key}") for key, value in baseline.items()}
    for factor in normalized_factors:
        if baseline_values[factor["id"]] not in factor["levels"]:
            raise ValueError(f"baseline.{factor['id']} must be one of the declared levels")
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    groups = []
    used_correlation_ids: set[str] = set()
    for index, raw in enumerate(correlation_groups):
        if not isinstance(raw, Mapping):
            raise ValueError(f"correlation_groups[{index}] must be a mapping")
        name = _text(raw.get("name"), f"correlation_groups[{index}].name")
        ids = raw.get("ids")
        if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes, bytearray)) or len(ids) < 2:
            raise ValueError(f"correlation_groups[{index}].ids must contain at least two factors")
        ids = [_text(value, f"correlation_groups[{index}].ids[{j}]") for j, value in enumerate(ids)]
        if (
            len(set(ids)) != len(ids)
            or any(value not in factor_ids for value in ids)
            or used_correlation_ids.intersection(ids)
        ):
            raise ValueError(f"correlation_groups[{index}] has duplicate or unknown factor ids")
        matrix = raw.get("correlation")
        if (
            not isinstance(matrix, Sequence)
            or len(matrix) != len(ids)
            or any(not isinstance(row, Sequence) or len(row) != len(ids) for row in matrix)
        ):
            raise ValueError(f"correlation_groups[{index}].correlation must be a square matrix")
        numeric = [[_number(value, f"correlation_groups[{index}].correlation") for value in row] for row in matrix]
        for row_index, row in enumerate(numeric):
            if any(value < -1 or value > 1 for value in row) or abs(row[row_index] - 1.0) > 1e-12:
                raise ValueError(f"correlation_groups[{index}] must have unit diagonal and values in [-1, 1]")
            for col_index in range(len(ids)):
                if abs(row[col_index] - numeric[col_index][row_index]) > 1e-12:
                    raise ValueError(f"correlation_groups[{index}] must be symmetric")
        groups.append({"name": name, "ids": ids, "correlation": numeric})
        used_correlation_ids.update(ids)
    cases = math.prod(len(factor["levels"]) for factor in normalized_factors) * replicates
    budget = dict(resource_budget or {})
    if "max_cases" in budget and (not isinstance(budget["max_cases"], int) or cases > budget["max_cases"]):
        raise ValueError("full-factorial budget exceeds max_cases")
    record = {
        "schema_version": SCHEMA,
        "question": _text(question, "question"),
        "design": design,
        "factors": normalized_factors,
        "outputs": normalized_outputs,
        "baseline": baseline_values,
        "resource_budget": budget,
        "replicates": replicates,
        "correlation_groups": groups,
    }
    return _clone(record | {"plan_sha256": _semantic_sha256(record)})


def budget_cases(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return deterministic full-factorial case identities for a plan."""

    if plan.get("schema_version") != SCHEMA:
        raise ValueError("unsupported budget plan schema")
    factors = plan.get("factors")
    if not isinstance(factors, list) or not factors:
        raise ValueError("budget plan has no factors")
    result = []
    index = 0
    for replicate in range(int(plan.get("replicates", 1))):
        for values in product(*(factor["levels"] for factor in factors)):
            inputs = {factor["id"]: value for factor, value in zip(factors, values, strict=True)}
            result.append(
                {
                    "case_id": f"case-{index:04d}",
                    "index": index,
                    "replicate": replicate,
                    "inputs": inputs,
                    "role": "discovery",
                }
            )
            index += 1
    return result


def _variance(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / len(values)


def _margin(value: float, output: Mapping[str, Any]) -> float | None:
    if "threshold" not in output:
        return None
    threshold = output["threshold"]
    operator = output["operator"]
    if operator in {"less_than", "less_than_or_equal"}:
        return threshold - value
    return value - threshold


def _classify(value: float, output: Mapping[str, Any]) -> str | None:
    margin = _margin(value, output)
    if margin is None:
        return None
    return "passed" if margin >= 0 else "failed"


def _observed_correlations(plan: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Report correlations as diagnostics without treating them as independent inputs."""

    reports = []
    for group in plan.get("correlation_groups", []):
        ids = group["ids"]
        pairs = []
        for left_index, left in enumerate(ids):
            for right in ids[left_index + 1 :]:
                left_values = [float(row["inputs"][left]) for row in rows]
                right_values = [float(row["inputs"][right]) for row in rows]
                if len(left_values) < 2:
                    correlation = None
                    status = "insufficient_data"
                else:
                    left_mean = sum(left_values) / len(left_values)
                    right_mean = sum(right_values) / len(right_values)
                    left_dev = sum((value - left_mean) ** 2 for value in left_values)
                    right_dev = sum((value - right_mean) ** 2 for value in right_values)
                    if left_dev == 0 or right_dev == 0:
                        correlation = None
                        status = "constant_input"
                    else:
                        covariance = sum(
                            (a - left_mean) * (b - right_mean) for a, b in zip(left_values, right_values, strict=True)
                        )
                        correlation = covariance / math.sqrt(left_dev * right_dev)
                        status = "observed"
                pairs.append({"left": left, "right": right, "correlation": correlation, "status": status})
        reports.append(
            {
                "name": group["name"],
                "ids": ids,
                "declared": group["correlation"],
                "pairs": pairs,
                "interpretation": "joint effects; independent first-order fractions are not identified from correlated inputs",
            }
        )
    return reports


def _interval(values: Sequence[float]) -> list[float] | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    standard_error = math.sqrt(_variance(values) / len(values))
    return [mean - 1.96 * standard_error, mean + 1.96 * standard_error]


def _sampled_variance(plan: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], output_id: str) -> dict[str, Any]:
    """Estimate independent aleatory effects on fixed non-aleatory slices.

    Design, model, numerical, and declared-correlated factors are held at the
    plan baseline. Replicate estimates are retained separately and provide the
    uncertainty interval. This keeps the result from silently pooling unlike
    uncertainty classes.
    """

    factors = {row["id"]: row for row in plan["factors"]}
    correlated = {identifier for group in plan.get("correlation_groups", []) for identifier in group["ids"]}
    independent = [
        identifier
        for identifier, factor in factors.items()
        if factor["kind"] == "aleatory" and identifier not in correlated
    ]
    if not independent:
        return {
            "status": "no_independent_factors",
            "factor_ids": [],
            "case_count": 0,
            "replicate_count": 0,
            "factors": {},
        }
    fixed_ids = [identifier for identifier in factors if identifier not in independent]
    fixed_rows = [
        row
        for row in rows
        if all(row["inputs"][identifier] == plan["baseline"][identifier] for identifier in fixed_ids)
    ]
    if not fixed_rows:
        return {
            "status": "insufficient_data",
            "factor_ids": independent,
            "case_count": 0,
            "replicate_count": 0,
            "factors": {},
        }
    # Keep observation order within each replicate and for the pooled variance.
    by_replicate: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in fixed_rows:
        by_replicate[row["replicate"]].append(row)
    estimates: dict[str, dict[str, list[float]]] = {
        identifier: {"first": [], "total": []} for identifier in independent
    }
    all_values = [float(row["outputs"][output_id]) for row in fixed_rows]
    for replicate in sorted(by_replicate):
        sample = by_replicate[replicate]
        values = [float(row["outputs"][output_id]) for row in sample]
        variance = _variance(values)
        if len(values) < 2 or variance == 0:
            continue
        for identifier in independent:
            by_level: dict[float, list[float]] = defaultdict(list)
            for row in sample:
                by_level[float(row["inputs"][identifier])].append(float(row["outputs"][output_id]))
            if len(by_level) < len(factors[identifier]["levels"]):
                continue
            mean = sum(values) / len(values)
            level_means = {level: sum(items) / len(items) for level, items in by_level.items()}
            first_ss = sum(len(by_level[level]) * (level_mean - mean) ** 2 for level, level_mean in level_means.items())
            other_ids = [candidate for candidate in independent if candidate != identifier]
            conditional: dict[tuple[float, ...], list[float]] = defaultdict(list)
            for row in sample:
                conditional[tuple(float(row["inputs"][candidate]) for candidate in other_ids)].append(
                    float(row["outputs"][output_id])
                )
            conditional_means = {key: sum(items) / len(items) for key, items in conditional.items()}
            residual = sum(
                (
                    float(row["outputs"][output_id])
                    - conditional_means[tuple(float(row["inputs"][candidate]) for candidate in other_ids)]
                )
                ** 2
                for row in sample
            ) / len(sample)
            estimates[identifier]["first"].append(first_ss / (len(sample) * variance))
            estimates[identifier]["total"].append(residual / variance)
    report_factors = {}
    for identifier in independent:
        first_values = estimates[identifier]["first"]
        total_values = estimates[identifier]["total"]
        report_factors[identifier] = {
            "first_order": None if not first_values else sum(first_values) / len(first_values),
            "first_order_ci95": _interval(first_values),
            "total_effect": None if not total_values else sum(total_values) / len(total_values),
            "total_effect_ci95": _interval(total_values),
            "replicate_estimates": len(first_values),
            "status": "supported" if len(first_values) >= 2 else "insufficient_replicates",
        }
    return {
        "status": "supported"
        if all(row["status"] == "supported" for row in report_factors.values())
        else "insufficient_replicates",
        "factor_ids": independent,
        "case_count": len(fixed_rows),
        "replicate_count": len(by_replicate),
        "total_variance": _variance(all_values) if all_values else None,
        "fixed_factors": {identifier: plan["baseline"][identifier] for identifier in fixed_ids},
        "factors": report_factors,
        "method": "balanced replicated sampled variance on baseline fixed non-aleatory slice",
    }


def _validate_observations(
    plan: Mapping[str, Any], observations: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    expected_cases = budget_cases(plan)
    expected_by_inputs = {
        (tuple(row["inputs"][factor["id"]] for factor in plan["factors"]), row["replicate"]): row
        for row in expected_cases
    }
    outputs = {row["id"]: row for row in plan["outputs"]}
    seen: set[str] = set()
    seen_inputs: set[tuple[tuple[float, ...], int]] = set()
    valid: list[dict[str, Any]] = []
    if not isinstance(observations, Sequence) or isinstance(observations, (str, bytes, bytearray)):
        raise ValueError("observations must be a sequence")
    for index, raw in enumerate(observations):
        if not isinstance(raw, Mapping):
            raise ValueError(f"observations[{index}] must be a mapping")
        case_id = _text(raw.get("case_id"), f"observations[{index}].case_id")
        if case_id in seen:
            raise ValueError(f"duplicate observation case_id {case_id!r}")
        seen.add(case_id)
        inputs = raw.get("inputs")
        if not isinstance(inputs, Mapping) or set(inputs) != set(plan["baseline"]):
            raise ValueError(f"observations[{index}].inputs must match plan factors")
        key = tuple(
            _number(inputs[factor["id"]], f"observations[{index}].inputs.{factor['id']}") for factor in plan["factors"]
        )
        replicate = raw.get("replicate", 0)
        if type(replicate) is not int or replicate < 0:
            raise ValueError(f"observation {case_id!r}.replicate must be a nonnegative integer")
        input_key = (key, replicate)
        expected = expected_by_inputs.get(input_key)
        if expected is None:
            raise ValueError(f"observation {case_id!r} has inputs outside the declared design")
        if input_key in seen_inputs:
            raise ValueError(f"observation {case_id!r} duplicates a declared input combination")
        seen_inputs.add(input_key)
        values = raw.get("outputs")
        if not isinstance(values, Mapping) or set(values) != set(outputs):
            raise ValueError(f"observations[{index}].outputs must match plan outputs")
        row = {
            "case_id": case_id,
            "replicate": replicate,
            "inputs": dict(inputs),
            "outputs": {},
            "status": raw.get("status", "complete"),
        }
        if row["status"] not in {"complete", "failed", "unavailable"}:
            raise ValueError(f"observation {case_id!r} has unsupported status")
        if row["status"] == "unavailable":
            continue
        for output_id in outputs:
            row["outputs"][output_id] = _number(values[output_id], f"observations[{index}].outputs.{output_id}")
        valid.append(row)
    return valid, {row["case_id"]: row for row in expected_cases}


def evaluate_budget(plan: Mapping[str, Any], observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate factor effects without pooling model or numerical uncertainty."""

    if _semantic_sha256({key: value for key, value in plan.items() if key != "plan_sha256"}) != plan.get("plan_sha256"):
        raise ValueError("budget plan digest mismatch")
    rows, expected_by_id = _validate_observations(plan, observations)
    outputs = {row["id"]: row for row in plan["outputs"]}
    factors = {row["id"]: row for row in plan["factors"]}
    report_outputs: dict[str, Any] = {}
    for output_id, output in outputs.items():
        values = [row["outputs"][output_id] for row in rows]
        overall_mean = sum(values) / len(values) if values else None
        total_variance = _variance(values) if values else None
        factor_reports: dict[str, Any] = {}
        for factor_id, factor in factors.items():
            by_level: dict[float, list[float]] = defaultdict(list)
            for row in rows:
                by_level[float(row["inputs"][factor_id])].append(row["outputs"][output_id])
            means = {str(level): sum(items) / len(items) for level, items in sorted(by_level.items()) if items}
            ss = (
                sum(
                    len(by_level[float(level)]) * (mean - overall_mean) ** 2
                    for level, mean in ((float(k), v) for k, v in means.items())
                )
                if overall_mean is not None
                else 0.0
            )
            conditional_other: dict[tuple[float, ...], list[float]] = defaultdict(list)
            other_ids = [candidate for candidate in factors if candidate != factor_id]
            for row in rows:
                conditional_other[tuple(float(row["inputs"][candidate]) for candidate in other_ids)].append(
                    row["outputs"][output_id]
                )
            conditional_means = {key: sum(items) / len(items) for key, items in conditional_other.items()}
            residual_variance = (
                sum(
                    (
                        row["outputs"][output_id]
                        - conditional_means[tuple(float(row["inputs"][candidate]) for candidate in other_ids)]
                    )
                    ** 2
                    for row in rows
                )
                / len(rows)
                if rows
                else None
            )
            total_effect = (
                residual_variance / total_variance if total_variance and residual_variance is not None else None
            )
            paired_effect = None
            if len(factor["levels"]) == 2:
                low, high = map(float, factor["levels"])
                paired: dict[tuple[float, ...], dict[int, float]] = defaultdict(dict)
                other_ids = [candidate for candidate in factors if candidate != factor_id]
                for row in rows:
                    key = tuple(float(row["inputs"][candidate]) for candidate in other_ids)
                    paired[key][row["replicate"] * 2 + int(float(row["inputs"][factor_id]) == high)] = row["outputs"][
                        output_id
                    ]
                differences = []
                for values_by_replica in paired.values():
                    for replicate in range(int(plan.get("replicates", 1))):
                        low_value = values_by_replica.get(replicate * 2)
                        high_value = values_by_replica.get(replicate * 2 + 1)
                        if low_value is not None and high_value is not None:
                            differences.append(high_value - low_value)
                if differences:
                    mean_difference = sum(differences) / len(differences)
                    standard_error = (
                        math.sqrt(_variance(differences) / len(differences)) if len(differences) > 1 else None
                    )
                    paired_effect = {
                        "status": "supported" if len(differences) >= 2 else "insufficient_replicates",
                        "n": len(differences),
                        "mean_difference": mean_difference,
                        "ci95": None
                        if standard_error is None
                        else [mean_difference - 1.96 * standard_error, mean_difference + 1.96 * standard_error],
                        "method": "paired replicate differences with normal 95% interval",
                    }
            factor_reports[factor_id] = {
                "kind": factor["kind"],
                "units": factor["units"],
                "level_means": means,
                "effect_range": max(means.values()) - min(means.values()) if means else None,
                "sum_squares": ss,
                "variance_fraction": ss / (len(rows) * total_variance) if total_variance and rows else None,
                "first_order_effect": ss / (len(rows) * total_variance) if total_variance and rows else None,
                "total_effect": total_effect,
                "status": "supported" if all(len(items) > 0 for items in by_level.values()) else "insufficient_data",
                "cases_by_level": {str(level): len(items) for level, items in sorted(by_level.items())},
                "paired_effect": paired_effect or {"status": "insufficient_data", "n": 0},
            }
        interactions: dict[str, Any] = {}
        factor_ids = list(factors)
        for left_index, left in enumerate(factor_ids):
            for right in factor_ids[left_index + 1 :]:
                left_levels = factors[left]["levels"]
                right_levels = factors[right]["levels"]
                if len(left_levels) != 2 or len(right_levels) != 2:
                    continue
                cells: dict[tuple[float, float], list[float]] = defaultdict(list)
                for row in rows:
                    cells[(float(row["inputs"][left]), float(row["inputs"][right]))].append(row["outputs"][output_id])
                if set(cells) != {
                    (float(left_levels[0]), float(right_levels[0])),
                    (float(left_levels[0]), float(right_levels[1])),
                    (float(left_levels[1]), float(right_levels[0])),
                    (float(left_levels[1]), float(right_levels[1])),
                }:
                    continue
                a, b = map(float, left_levels)
                c, d = map(float, right_levels)
                means = {key: sum(values) / len(values) for key, values in cells.items()}
                contrast = means[(a, c)] - means[(a, d)] - means[(b, c)] + means[(b, d)]
                interactions[f"{left}__{right}"] = {
                    "contrast": contrast,
                    "absolute_contrast": abs(contrast),
                    "units": output["units"],
                }
        baseline_inputs = plan["baseline"]
        baseline_rows = [
            row for row in rows if all(row["inputs"][factor] == value for factor, value in baseline_inputs.items())
        ]
        baseline_value = (
            sum(row["outputs"][output_id] for row in baseline_rows) / len(baseline_rows) if baseline_rows else None
        )
        separated = {
            factor_id: {"kind": factor["kind"], "factor": factor_id}
            for factor_id, factor in factors.items()
            if factor["kind"] in {"model", "numerical"}
        }
        numerical_factors = {}
        for factor_id, factor in factors.items():
            if factor["kind"] != "numerical":
                continue
            level_means = factor_reports.get(factor_id, {}).get("level_means", {})
            ordered = [level_means.get(str(level)) for level in factor["levels"]]
            deltas = [
                abs(right - left) for left, right in zip(ordered, ordered[1:]) if left is not None and right is not None
            ]
            tolerance = factor.get("convergence_tolerance")
            numerical_factors[factor_id] = {
                "status": "stable"
                if tolerance is not None and deltas and max(deltas) <= tolerance
                else ("unstable" if tolerance is not None and deltas else "insufficient_data"),
                "tolerance": tolerance,
                "successive_differences": deltas,
                "max_difference": max(deltas, default=None),
            }
        report_outputs[output_id] = {
            "units": output["units"],
            "case_count": len(rows),
            "complete_case_count": len(rows),
            "unresolved_case_count": len(expected_by_id) - len(rows),
            "replicate_count": int(plan.get("replicates", 1)),
            "mean": overall_mean,
            "variance": total_variance,
            "baseline": baseline_value,
            "baseline_margin": _margin(baseline_value, output) if baseline_value is not None else None,
            "baseline_status": _classify(baseline_value, output) if baseline_value is not None else None,
            "factors": factor_reports,
            "interactions": interactions,
            "separate_uncertainty": separated,
            "convergence": numerical_factors,
            "correlations": _observed_correlations(plan, rows),
            "attribution_warning": "correlated inputs require joint interpretation"
            if plan.get("correlation_groups")
            else None,
            "sampled_variance": _sampled_variance(plan, rows, output_id),
        }
    expected_keys = {
        tuple(row["inputs"][factor["id"]] for factor in plan["factors"]): case_id
        for case_id, row in expected_by_id.items()
    }
    observed_keys = {tuple(row["inputs"][factor["id"]] for factor in plan["factors"]) for row in rows}
    missing_case_ids = [case_id for key, case_id in expected_keys.items() if key not in observed_keys]
    report = {
        "schema_version": SCHEMA,
        "plan_sha256": plan["plan_sha256"],
        "expected_case_count": len(expected_by_id),
        "observation_count": len(observations),
        "complete_count": len(rows),
        "unresolved_count": len(expected_by_id) - len(rows),
        "missing_case_count": len(missing_case_ids),
        "missing_case_ids": missing_case_ids,
        "outputs": report_outputs,
    }
    report["follow_ups"] = recommend_followups(report)
    report["report_sha256"] = _semantic_sha256(report)
    return _clone(report)


def recommend_followups(report: Mapping[str, Any], *, costs: Mapping[str, float] | None = None) -> list[dict[str, Any]]:
    """Rank candidate follow-ups by observed effect per declared cost."""

    costs = costs or {}
    ranked: list[dict[str, Any]] = []
    for output_id, output in report.get("outputs", {}).items():
        for factor_id, factor in output.get("factors", {}).items():
            effect = factor.get("effect_range")
            if effect is None:
                continue
            cost = float(costs.get(factor_id, 1.0))
            if not math.isfinite(cost) or cost <= 0:
                raise ValueError(f"cost for {factor_id!r} must be positive and finite")
            ranked.append(
                {
                    "factor": factor_id,
                    "output": output_id,
                    "kind": factor["kind"],
                    "effect_range": effect,
                    "cost": cost,
                    "effect_per_cost": effect / cost,
                    "reason": "largest observed margin or output spread per declared follow-up cost",
                }
            )
    return sorted(ranked, key=lambda row: (-row["effect_per_cost"], row["factor"], row["output"]))
