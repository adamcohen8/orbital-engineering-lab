"""Independent audit of a retained orbital-computing confidence assessment.

This module deliberately does not execute an OEL solver or call the assessment
evaluator.  It checks the ledger, recomputes the joint disposition and exact
one-sided binomial bound, and (when resource records are retained) integrates
the load intervals and scans the resource history.  The result is suitable
for use as a second implementation in tests and review tooling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

AUDIT_SCHEMA = "oel.computing_confidence_audit.v1"


class AuditError(ValueError):
    """Raised when an assessment cannot be audited as a JSON record."""


def _finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _same_number(left: Any, right: Any, *, absolute: float = 1.0e-8, relative: float = 1.0e-8) -> bool:
    a, b = _finite(left), _finite(right)
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= absolute + relative * max(abs(a), abs(b))


def _canonical(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def _semantic_text_sha256(value: str) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _binomial_cdf(k: int, n: int, probability: float) -> float:
    """Return P[X <= k] using log terms and log-sum-exp.

    This is intentionally independent of OEL's beta-quantile implementation.
    The bounded confidence campaigns use modest n, while the log form keeps
    the calculation useful for the 2,995-trial reference case.
    """

    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if probability <= 0.0:
        return 1.0
    if probability >= 1.0:
        return 0.0
    log_p = math.log(probability)
    log_q = math.log1p(-probability)
    terms = []
    for successes in range(k + 1):
        terms.append(
            math.lgamma(n + 1)
            - math.lgamma(successes + 1)
            - math.lgamma(n - successes + 1)
            + successes * log_p
            + (n - successes) * log_q
        )
    peak = max(terms)
    return min(1.0, math.exp(peak) * sum(math.exp(term - peak) for term in terms))


def exact_lower_bound(successes: int, trials: int, confidence: float) -> float | None:
    """Compute a one-sided exact lower confidence bound for a success rate.

    The independent unit is one completed Bernoulli trial.  With no trials the
    result is unavailable.  The returned bound is conservative to the
    requested confidence and handles zero and all-success cases explicitly.
    """

    if isinstance(successes, bool) or isinstance(trials, bool):
        raise AuditError("successes and trials must be integers")
    if not isinstance(successes, int) or not isinstance(trials, int):
        raise AuditError("successes and trials must be integers")
    if trials < 0 or successes < 0 or successes > trials:
        raise AuditError("successes must lie in [0, trials]")
    if not 0.0 < confidence < 1.0 or not math.isfinite(confidence):
        raise AuditError("confidence must be strictly between zero and one")
    if trials == 0 or successes == 0:
        return None if trials == 0 else 0.0
    alpha = 1.0 - confidence
    if successes == trials:
        return math.exp(math.log(alpha) / trials)
    # The lower endpoint solves P_p(X <= successes - 1) = confidence.
    low, high = 0.0, 1.0
    for _ in range(90):
        midpoint = (low + high) / 2.0
        if _binomial_cdf(successes - 1, trials, midpoint) > confidence:
            low = midpoint
        else:
            high = midpoint
    return high


def minimum_trials(target: float, confidence: float, allowed_failures: int = 0) -> int:
    """Independent bounded oracle using the tolerated failure count at the target."""
    if type(allowed_failures) is not int or not 0 <= allowed_failures < 10000:
        raise AuditError("allowed_failures outside audit range")
    if not (0 < target < 1 and 0 < confidence < 1):
        raise AuditError("target and confidence must lie strictly between zero and one")
    low, high = allowed_failures + 1, 10000
    if _binomial_cdf(allowed_failures, high, 1 - target) > 1 - confidence:
        raise AuditError("plan exceeds the independent audit limit of 10,000 trials")
    while low < high:
        mid = (low + high) // 2
        if _binomial_cdf(allowed_failures, mid, 1 - target) <= 1 - confidence:
            high = mid
        else:
            low = mid + 1
    return high


def _walk(mapping: Mapping[str, Any], path: str) -> Any:
    current: Any = mapping
    for token in path.replace("/", ".").strip(".").split("."):
        if not token:
            continue
        if isinstance(current, Mapping) and token in current:
            current = current[token]
        else:
            return None
    return current


def _metric_value(evidence: Mapping[str, Any], metric: str) -> tuple[float | None, str | None, str]:
    candidates = [evidence.get(metric), _walk(evidence, metric)]
    metrics = evidence.get("metrics")
    if isinstance(metrics, Mapping):
        candidates.extend([metrics.get(metric), _walk(metrics, metric)])
    availability = evidence.get("metric_availability")
    declaration = _walk(availability, metric) if isinstance(availability, Mapping) else None
    if isinstance(declaration, Mapping) and declaration.get("status") not in {"evaluated", "available"}:
        return None, declaration.get("units"), str(declaration.get("status"))
    for candidate in candidates:
        if candidate is None:
            continue
        if isinstance(candidate, Mapping):
            status = str(candidate.get("status", candidate.get("availability", "evaluated")))
            if status not in {"evaluated", "available", ""}:
                return None, candidate.get("units"), status
            return _finite(candidate.get("value", candidate.get("observed"))), candidate.get("units"), status
        return _finite(candidate), (declaration.get("units") if isinstance(declaration, Mapping) else None), "evaluated"
    if isinstance(declaration, Mapping):
        return (
            None,
            declaration.get("units"),
            str(declaration.get("status", declaration.get("availability", "unavailable"))),
        )
    return None, None, "unavailable"


def _resource_rows(evidence: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    resources: Any = evidence.get("resource_records", evidence.get("spacecraft_resource_records", evidence))
    if isinstance(resources, Mapping) and isinstance(resources.get("records"), Mapping):
        resources = resources["records"]
    if not isinstance(resources, Mapping):
        return [], []
    loads = resources.get("resource_loads", resources.get("loads", []))
    history = resources.get("spacecraft_resources", resources.get("resource_history", resources.get("history", [])))
    if not history:
        history = evidence.get("resource_history", evidence.get("spacecraft_resources", []))
    if isinstance(history, Mapping):
        history = [row for rows in history.values() if isinstance(rows, Sequence) for row in rows]
    return (
        [row for row in loads if isinstance(row, Mapping)]
        if isinstance(loads, Sequence) and not isinstance(loads, (str, bytes))
        else [],
        [row for row in history if isinstance(row, Mapping)]
        if isinstance(history, Sequence) and not isinstance(history, (str, bytes))
        else [],
    )


def reconcile_resource_evidence(
    evidence: Mapping[str, Any], *, service_end_s: float = 600.0, load_id: str = "compute_payload"
) -> dict[str, Any]:
    """Reintegrate load intervals and scan retained thermal/power histories."""

    loads, history = _resource_rows(evidence)
    requested = served = 0.0
    intervals = 0
    for row in loads:
        if str(row.get("load_id", "")) != load_id:
            continue
        end = _finite(row.get("time_s"))
        start = _finite(row.get("interval_start_s"))
        if end is None or start is None or end <= start:
            continue
        width = max(0.0, min(end, service_end_s) - max(start, 0.0))
        if width <= 0.0:
            continue
        req = _finite(row.get("requested_w"))
        got = _finite(row.get("served_w"))
        if req is None or got is None:
            continue
        requested += req * width
        served += got * width
        intervals += 1
    result: dict[str, Any] = {
        "service_intervals": intervals,
        "requested_energy_j": requested if intervals else None,
        "served_energy_j": served if intervals else None,
        "served_fraction": (served / requested) if requested > 0.0 else None,
        "peak_temperature_k": None,
        "minimum_battery_soc": None,
    }
    temperatures = []
    for row in history:
        # The resource controller tracks the sub-step maximum.  It is the
        # authoritative payload peak when it is present.  Output-clock node
        # samples remain a useful fallback for older evidence packets.
        temperatures.extend(
            value
            for value in (
                _finite(row.get("resource_control.compute_payload.peak_temperature_k")),
                _finite(row.get("thermal_node.payload.temperature_k")),
                _finite(row.get("temperature_k")) if "thermal_node.payload.temperature_k" not in row else None,
            )
            if value is not None
        )
    socs = [_finite(row.get("battery_soc")) for row in history]
    socs = [value for value in socs if value is not None]
    if temperatures:
        result["peak_temperature_k"] = max(temperatures)
    if socs:
        result["minimum_battery_soc"] = min(socs)
    return result


def _case_evidence(
    case: Mapping[str, Any], assessment_path: Path, *, derive_case_paths: bool = False
) -> Mapping[str, Any]:
    raw = case.get("evidence", case.get("metrics", {}))
    if isinstance(raw, Mapping):
        merged = dict(raw)
        if derive_case_paths:
            iteration = case.get("iteration")
            try:
                index = int(iteration)
            except (TypeError, ValueError) as exc:
                raise AuditError(f"case iteration is not an integer: {iteration!r}") from exc
            run_dir = assessment_path.parent / "runs" / f"mc_run_{index:04d}"
            records_path = run_dir / "spacecraft_resource_records.json"
            history_path = run_dir / "spacecraft_resources.json"
            config_path = run_dir / "effective_config.json"
            if not records_path.is_file() or not history_path.is_file() or not config_path.is_file():
                raise AuditError(f"missing retained evidence for iteration {index}: {run_dir}")
            records = json.loads(records_path.read_text(encoding="utf-8"))
            history = json.loads(history_path.read_text(encoding="utf-8"))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(records, Mapping) or not isinstance(history, Mapping) or not isinstance(config, Mapping):
                raise AuditError(f"retained evidence for iteration {index} is not an object")
            merged["resource_records"] = records
            merged["resource_history"] = history.get("objects", {})
            merged["effective_config"] = config
        return merged
    return {}


def _battery_residual(history: list[Mapping[str, Any]], initial_soc: float, battery_capacity_wh: float) -> float:
    """Check cumulative bus-side energy, cell losses and charge against stored Wh at every sample."""
    if len(history) != 376:
        raise AuditError("expected 376 battery samples including the 750 s tail")
    residuals = []
    for i, row in enumerate(history):
        fields = (
            "time_s",
            "battery_energy_wh",
            "battery_soc",
            "battery_charge_energy_j",
            "battery_discharge_energy_j",
            "battery_loss_energy_j",
        )
        if any(_finite(row.get(field)) is None for field in fields) or row["time_s"] != 2 * i:
            raise AuditError("missing or misaligned battery history")
        expected_j = math.fsum(
            (
                initial_soc * battery_capacity_wh * 3600,
                row["battery_charge_energy_j"],
                -row["battery_discharge_energy_j"],
                -row["battery_loss_energy_j"],
            )
        )
        residuals.extend(
            [
                abs(row["battery_energy_wh"] * 3600 - expected_j),
                abs(row["battery_soc"] * battery_capacity_wh * 3600 - expected_j),
            ]
        )
    return max(residuals)


def _requirements(plan: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    raw = plan.get("requirements", [])
    return [item for item in raw if isinstance(item, Mapping)] if isinstance(raw, Sequence) else []


def _joint_status(results: Sequence[Mapping[str, Any]]) -> str:
    statuses = [str(row.get("status", "unknown")) for row in results]
    if any(status in {"violated", "failed"} for status in statuses):
        return "failed"
    if not statuses:
        return "unknown"
    return "passed" if all(status == "passed" for status in statuses) else "unknown"


def _load_verified_campaign_capacity(assessment_path: Path, plan: Mapping[str, Any]) -> float:
    """Read the frozen campaign YAML beside an assessment and return its capacity."""

    campaign_path = assessment_path.parent / "campaign.yaml"
    if not campaign_path.is_file():
        raise AuditError(f"verified campaign.yaml is missing: {campaign_path}")
    text = campaign_path.read_text(encoding="utf-8")
    source = plan.get("source")
    study = source.get("study") if isinstance(source, Mapping) else None
    expected_hash = study.get("campaign_sha256") if isinstance(study, Mapping) else None
    if not isinstance(expected_hash, str) or _semantic_text_sha256(text) != expected_hash:
        raise AuditError("campaign.yaml does not match the frozen campaign identity")
    try:
        import yaml

        campaign = yaml.safe_load(text)
    except Exception as exc:  # pragma: no cover - environment setup failure
        raise AuditError(f"campaign.yaml cannot be parsed: {exc}") from exc
    if not isinstance(campaign, Mapping):
        raise AuditError("campaign.yaml is not an object")
    capacity = _finite(_walk(campaign, "objects.spacecraft.specs.power.battery_capacity_wh"))
    if capacity is None or capacity <= 0.0:
        raise AuditError("campaign.yaml has no positive spacecraft battery_capacity_wh")
    return capacity


def audit_assessment(
    assessment: Mapping[str, Any],
    *,
    assessment_path: str | Path = "assessment.json",
    derive_case_paths: bool = False,
) -> dict[str, Any]:
    """Audit an assessment mapping and return a serializable audit packet."""

    if not isinstance(assessment, Mapping):
        raise AuditError("assessment must be an object")
    plan = assessment.get("plan")
    if not isinstance(plan, Mapping):
        raise AuditError("assessment.plan must be an object")
    trials = plan.get("trials", [])
    cases = assessment.get("cases", [])
    findings = assessment.get("findings", [])
    if not isinstance(trials, Sequence) or isinstance(trials, (str, bytes)):
        raise AuditError("assessment.plan.trials must be a list")
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)):
        raise AuditError("assessment.cases must be a list")
    issues: list[str] = []
    finding_by_iteration: dict[str, Mapping[str, Any]] = {}
    duplicate_findings: set[str] = set()
    for item in findings:
        if not isinstance(item, Mapping):
            issues.append("finding is not an object")
            continue
        key = str(item.get("iteration"))
        if key in finding_by_iteration:
            duplicate_findings.add(key)
        finding_by_iteration[key] = item
    path = Path(assessment_path).expanduser()
    requirements = _requirements(plan)
    expected_requirements = {
        "thermal": "thermal.peak_temperature_k",
        "battery": "battery.minimum_soc",
        "service": "compute.served_fraction",
    }
    seen_requirements = {str(item.get("requirement_id")): str(item.get("metric")) for item in requirements}
    if seen_requirements != expected_requirements or len(requirements) != 3:
        issues.append("assessment must contain exactly the thermal, battery and service requirements")
    case_rows: list[dict[str, Any]] = []
    independent_passed = independent_failed = independent_unknown = independent_errors = 0
    issues.extend(f"duplicate finding for iteration {key}" for key in sorted(duplicate_findings))
    trial_iterations = [str(item.get("iteration")) for item in trials if isinstance(item, Mapping)]
    if len(trial_iterations) != len(set(trial_iterations)):
        issues.append("plan.trials contains duplicate iteration identifiers")
    if set(trial_iterations) != set(finding_by_iteration):
        issues.append("findings differ from planned trial IDs")
    production = assessment.get("schema_version") == "oel.confidence.assessment.v1"
    battery_capacity_wh: float | None = None
    if production and derive_case_paths:
        try:
            battery_capacity_wh = _load_verified_campaign_capacity(path, plan)
        except AuditError as exc:
            issues.append(str(exc))
    if production:
        expected = {
            "thermal": ("less_than_or_equal", 335, "K"),
            "battery": ("greater_than_or_equal", 0.2, "fraction"),
            "service": ("greater_than_or_equal", 0.95, "fraction"),
        }
        if (
            plan.get("confidence") != 0.95
            or plan.get("target") != 0.99
            or plan.get("sampling", {}).get("method") != "fixed_iid_monte_carlo"
            or any(
                (item.get("operator"), item.get("limit"), item.get("units")) != expected.get(item.get("requirement_id"))
                or item.get("tolerance") != 0
                for item in requirements
            )
        ):
            issues.append("unexpected demonstration design")
    seen_case_iterations: set[str] = set()
    trial_by_iteration = {str(item.get("iteration")): item for item in trials if isinstance(item, Mapping)}
    for case in cases:
        if not isinstance(case, Mapping):
            issues.append("case is not an object")
            continue
        iteration = case.get("iteration")
        iteration_key = str(iteration)
        if iteration_key in seen_case_iterations:
            issues.append(f"duplicate case for iteration {iteration}")
        seen_case_iterations.add(iteration_key)
        if iteration_key not in set(trial_iterations):
            issues.append(f"case iteration {iteration} is absent from plan.trials")
        execution = str(case.get("execution", "completed"))
        try:
            evidence = _case_evidence(case, path, derive_case_paths=derive_case_paths)
        except AuditError as exc:
            issues.append(f"iteration {iteration}: {exc}")
            evidence = dict(case.get("evidence", {}) or {}) if isinstance(case.get("evidence"), Mapping) else {}
        reconciled = reconcile_resource_evidence(
            evidence,
            service_end_s=float(plan.get("service_end_s", case.get("service_end_s", 600.0))),
            load_id=str(plan.get("load_id", "compute_payload")),
        )
        loads, history = _resource_rows(evidence)
        if execution == "completed":
            if not loads:
                issues.append(f"iteration {iteration}: retained resource-load evidence is missing")
            if not history:
                issues.append(f"iteration {iteration}: retained thermal/power history is missing")
        if production and execution == "completed":
            try:
                trial = trial_by_iteration[str(iteration)]
                initial = trial["sampled_parameters"]["objects.spacecraft.specs.power.initial_soc"]
                effective_capacity = _finite(
                    _walk(
                        evidence.get("effective_config", {}),
                        "objects.spacecraft.specs.power.battery_capacity_wh",
                    )
                )
                if battery_capacity_wh is None:
                    raise AuditError("verified campaign battery capacity is unavailable")
                if effective_capacity is None or not _same_number(
                    effective_capacity, battery_capacity_wh, absolute=1.0e-9, relative=1.0e-12
                ):
                    raise AuditError(
                        f"effective config battery capacity {effective_capacity!r} disagrees with campaign {battery_capacity_wh!r}"
                    )
                residual = _battery_residual(history, float(initial), battery_capacity_wh)
                reconciled["max_battery_residual_j"] = residual
                if residual > 1e-5:
                    issues.append(f"iteration {iteration} battery energy residual exceeds 10 microjoules")
                if reconciled["service_intervals"] != 600 or reconciled["requested_energy_j"] != 150000000:
                    issues.append(f"iteration {iteration} did not retain the full 150 MJ request")
            except (AuditError, KeyError, IndexError, TypeError) as exc:
                issues.append(f"iteration {iteration} battery evidence error {exc}")
        independent_metric_names = {
            "thermal.peak_temperature_k": reconciled.get("peak_temperature_k"),
            "battery.minimum_soc": reconciled.get("minimum_battery_soc"),
            "compute.served_fraction": reconciled.get("served_fraction"),
        }
        for metric_name, independent_value in independent_metric_names.items():
            recorded_value, _, recorded_status = _metric_value(evidence, metric_name)
            if independent_value is None:
                issues.append(f"iteration {iteration}: cannot independently reconstruct {metric_name}")
            elif recorded_status not in {"evaluated", "available", ""} or recorded_value is None:
                issues.append(f"iteration {iteration}: recorded {metric_name} is unavailable")
            elif not _same_number(recorded_value, independent_value, absolute=2e-8, relative=2e-8):
                issues.append(
                    f"iteration {iteration}: {metric_name} recorded {recorded_value!r} != reconstructed {independent_value!r}"
                )
        results: list[dict[str, Any]] = []
        for requirement in requirements:
            metric = str(requirement.get("metric", ""))
            observed = independent_metric_names.get(metric)
            units = requirement.get("units")
            operator = str(requirement.get("operator", ""))
            limit = _finite(requirement.get("limit"))
            tolerance = _finite(requirement.get("tolerance", 0.0)) or 0.0
            if execution != "completed" or observed is None or limit is None:
                result_status = "unknown" if execution == "completed" else "error"
                reason = "metric_unavailable" if execution == "completed" else "execution_error"
            elif operator in {"less_than", "less_than_or_equal"}:
                passed = observed < limit + tolerance if operator == "less_than" else observed <= limit + tolerance
                result_status, reason = ("passed", "") if passed else ("violated", "limit_exceeded")
            elif operator in {"greater_than", "greater_than_or_equal"}:
                passed = observed > limit - tolerance if operator == "greater_than" else observed >= limit - tolerance
                result_status, reason = ("passed", "") if passed else ("violated", "limit_exceeded")
            elif operator == "equals":
                passed = abs(observed - limit) <= tolerance
                result_status, reason = ("passed", "") if passed else ("violated", "limit_exceeded")
            else:
                result_status, reason = "unknown", "unsupported_operator"
            results.append(
                {
                    "requirement_id": requirement.get("requirement_id"),
                    "metric": metric,
                    "observed": observed,
                    "units": units,
                    "status": result_status,
                    "reason": reason,
                }
            )
        status = "error" if execution != "completed" else _joint_status(results)
        if status == "passed":
            independent_passed += 1
        elif status == "failed":
            independent_failed += 1
        elif status == "error":
            independent_errors += 1
        else:
            independent_unknown += 1
        recorded = finding_by_iteration.get(str(iteration), {})
        recorded_status = str(recorded.get("status", "missing"))
        if recorded_status != status:
            issues.append(f"iteration {iteration}: recorded status {recorded_status!r} != independent {status!r}")
        recorded_results = recorded.get("results", []) if isinstance(recorded, Mapping) else []
        recorded_by_id = {str(row.get("requirement_id")): row for row in recorded_results if isinstance(row, Mapping)}
        for result_row in results:
            requirement_id = str(result_row.get("requirement_id"))
            recorded_row = recorded_by_id.get(requirement_id)
            if recorded_row is None:
                issues.append(f"iteration {iteration}: finding is missing requirement {requirement_id}")
            elif str(recorded_row.get("status")) != str(result_row.get("status")):
                issues.append(f"iteration {iteration}: requirement {requirement_id} status disagrees")
            elif str(result_row.get("metric")) in independent_metric_names:
                recorded_observed = _finite(recorded_row.get("observed"))
                independent_observed = independent_metric_names[str(result_row.get("metric"))]
                if (
                    recorded_observed is None
                    or independent_observed is None
                    or not _same_number(
                        recorded_observed,
                        independent_observed,
                        absolute=2e-8,
                        relative=2e-8,
                    )
                ):
                    issues.append(f"iteration {iteration}: requirement {requirement_id} observed value disagrees")
        case_rows.append(
            {
                "iteration": iteration,
                "execution": execution,
                "status": status,
                "recorded_status": recorded_status,
                "results": results,
                "reconciled": reconciled,
            }
        )
    completed = sum(
        1 for case in cases if isinstance(case, Mapping) and str(case.get("execution", "completed")) == "completed"
    )
    planned = len(trials)
    attempted = len(cases)
    recorded_counts = assessment.get("counts", {}) if isinstance(assessment.get("counts"), Mapping) else {}
    lower_bound = exact_lower_bound(
        independent_passed, independent_passed + independent_failed, float(plan.get("confidence", 0.95))
    )
    incomplete = independent_unknown or independent_errors or attempted != planned or planned == 0
    if incomplete:
        lower_bound = None
    target = _finite(plan.get("target"))
    decision = (
        "inconclusive"
        if incomplete
        else (
            "demonstrated"
            if target is not None and lower_bound is not None and lower_bound >= target
            else "not_demonstrated"
        )
    )
    expected_counts = {
        "planned": planned,
        "attempted": attempted,
        "completed": completed,
        "passed": independent_passed,
        "failed": independent_failed,
        "unknown": independent_unknown,
        "errored": independent_errors,
        "eligible": independent_passed + independent_failed,
        "unattempted": max(0, planned - attempted),
    }
    required_count_keys = (
        "planned",
        "attempted",
        "completed",
        "passed",
        "failed",
        "unknown",
        "errored",
        "eligible",
        "unattempted",
    )
    for key in required_count_keys:
        recorded = _finite(recorded_counts.get(key))
        value = expected_counts[key]
        if recorded is None:
            issues.append(f"count {key} is missing")
        elif recorded != value or type(recorded_counts[key]) is not int:
            issues.append(f"count {key}: recorded {int(recorded)} != independent {value}")
    recorded_bound = assessment.get("lower_bound")
    if (recorded_bound is None) != (lower_bound is None) or (
        recorded_bound is not None
        and lower_bound is not None
        and not _same_number(recorded_bound, lower_bound, absolute=2e-10, relative=2e-9)
    ):
        issues.append("recorded lower_bound does not match independent exact bound")
    if assessment.get("decision") != decision:
        issues.append(f"recorded decision {assessment.get('decision')!r} != independent {decision!r}")
    return {
        "schema_version": AUDIT_SCHEMA,
        "valid": not issues,
        "issues": issues,
        "target": target,
        "confidence": plan.get("confidence"),
        "decision": decision,
        "lower_bound": lower_bound,
        "recorded_lower_bound": recorded_bound,
        "counts": expected_counts,
        "recorded_counts": _canonical(recorded_counts),
        "cases": case_rows,
    }


def audit_file(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    value = json.loads(source.read_text(encoding="utf-8"))
    return audit_assessment(value, assessment_path=source, derive_case_paths=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assessment", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = audit_file(args.assessment)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
