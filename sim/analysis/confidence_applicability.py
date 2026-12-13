"""Scoped model contracts and independent comparison records for frozen studies."""

from __future__ import annotations

import math
from datetime import date

from sim.analysis.study_graph import DependencyRule, validate_capability_graph
from sim.analysis.study_lifecycle import _domain_digest, _semantic_sha256

SCHEMA = "oel.confidence.applicability.v1"
METHODS = {"analytic_verification", "synthetic_truth", "cross_code", "calibration", "independent_measurement"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _fields(data, keys):
    _require(isinstance(data, dict) and set(data) == set(keys.split()), f"Expected fields {keys}")


def _ranges(ranges, variables):
    _require(isinstance(ranges, dict) and ranges.keys() <= variables.keys(), "Unknown domain variable")
    for bounds in ranges.values():
        _require(
            isinstance(bounds, list) and len(bounds) == 2 and all(map(_number, bounds)) and bounds[0] <= bounds[1],
            "Invalid interval",
        )


def _owners(models, dependencies):
    """Resolve metric lineage with the study graph's ID, edge and cycle checks."""
    owners = {}
    for key, model in models.items():
        for metric in model["metrics"]:
            owners.setdefault(metric, set()).add(key)
    steps = [
        dict(step_id=m, capability="metric", depends_on=dependencies.get(m, []))
        for m in sorted(owners.keys() | dependencies.keys())
    ]
    catalog = {"metric": {"dependency_rules": [DependencyRule("metric", "metric", "/digest", "/sources")]}}
    for metric in validate_capability_graph(steps, contract_catalog=catalog):
        for parent in dependencies.get(metric, []):
            owners.setdefault(metric, set()).update(owners[parent])
        _require(owners.get(metric), "Metric without an owner")
    return owners


def _violation(model, values):
    for name, (lo, hi) in model["limits"].items():
        if name in values and not lo <= values[name] <= hi:
            return dict(variable=name, value=values[name], interval=[lo, hi])
    for left, right in model["less_equal"]:
        if left in values and right in values and values[left] > values[right]:
            return dict(rule=[left, right], values=[values[left], values[right]])
    return None


def preflight(spec, requirements, trials):
    """Validate declarations before execution and flag known excursions without suppressing exploration."""
    _fields(spec, "schema_version as_of by_config claims dependencies references")
    _require(spec["schema_version"] == SCHEMA, "Unknown applicability schema")
    _require(
        all(isinstance(spec[k], dict) for k in ("by_config", "claims", "dependencies", "references")),
        "Expected applicability mappings",
    )
    date.fromisoformat(spec["as_of"])
    _require(set(spec["by_config"]) == {t["config_hash"] for t in trials}, "Expected one scope per configuration")
    _require(set(spec["claims"]) == {r["requirement_id"] for r in requirements}, "Missing claim policy")
    _require(all(c in METHODS | {"domain"} for c in spec["claims"].values()), "Unknown comparison method")
    refs = spec["references"]
    _require(isinstance(refs, dict), "Expected comparison records")
    for key, ref in refs.items():
        _fields(
            ref,
            "scope_sha256 metric method source source_sha256 tested units tolerance residual disposition valid_from valid_until supersedes",
        )
        _require(
            any(r["metric"] == ref["metric"] and r["units"] == ref["units"] for r in requirements),
            "Comparison metric or units mismatch",
        )
        _domain_digest(ref["scope_sha256"], "reference scope")
        _domain_digest(ref["source_sha256"], "comparison source")
        _require(
            _text(key) and _text(ref["source"]) and _text(ref["units"]) and ref["method"] in METHODS,
            "Invalid comparison",
        )
        _require(
            ref["disposition"] in {"accepted", "rejected", "pending"}
            and all(_number(ref[k]) and ref[k] >= 0 for k in ("residual", "tolerance")),
            "Invalid comparison result",
        )
        _require(
            date.fromisoformat(ref["valid_from"]) <= date.fromisoformat(ref["valid_until"]), "Invalid validity dates"
        )
        _require(isinstance(ref["supersedes"], list), "Expected superseded reference IDs")
        for old in ref["supersedes"]:
            _require(
                old in refs
                and all(ref[k] == refs[old][k] for k in ("scope_sha256", "method", "metric", "units"))
                and date.fromisoformat(refs[old]["valid_from"]) < date.fromisoformat(ref["valid_from"]),
                "Invalid supersession",
            )
    findings = {}
    for config, models in spec["by_config"].items():
        findings[config] = {}
        for key, m in models.items():
            _fields(m, "scope assumptions metrics limits less_equal initial start_s end_s max_gap_s references")
            scope = m["scope"]
            _fields(scope, "model version component config_hash fidelity variables")
            _require(
                _text(key)
                and all(_text(scope[k]) for k in ("model", "version", "component", "fidelity"))
                and scope["config_hash"] == config,
                "Scope mismatch",
            )
            variables = scope["variables"]
            _require(isinstance(variables, dict) and variables, "Expected scoped variables")
            for name, v in variables.items():
                _fields(v, "role units frame")
                _require(
                    _text(name) and v["role"] in ("input", "output") and _text(v["units"]) and _text(v["frame"]),
                    "Invalid variable",
                )
            _require(
                _text(m["assumptions"])
                and isinstance(m["metrics"], list)
                and m["metrics"]
                and all(map(_text, m["metrics"])),
                "Expected assumptions and affected metrics",
            )
            _ranges(m["limits"], variables)
            _require(isinstance(m["initial"], dict) and isinstance(m["less_equal"], list), "Invalid model rules")
            for left, right in m["less_equal"]:
                _require(
                    left in variables
                    and right in variables
                    and all(variables[left][k] == variables[right][k] for k in ("units", "frame")),
                    "Incompatible coupled rule",
                )
            _require(
                _number(m["start_s"])
                and (m["end_s"] is None or _number(m["end_s"]) and m["end_s"] >= m["start_s"])
                and _number(m["max_gap_s"])
                and m["max_gap_s"] > 0,
                "Invalid sampling contract",
            )
            _require(
                m["initial"].keys() <= variables.keys() and all(map(_number, m["initial"].values())),
                "Invalid preflight values",
            )
            _require(isinstance(m["references"], list) and set(m["references"]) <= refs.keys(), "Missing reference")
            for link in m["references"]:
                _ranges(refs[link]["tested"], variables)
            findings[config][key] = _violation(m, m["initial"])
        owners = _owners(models, spec["dependencies"])
        _require(all(r["metric"] in owners for r in requirements), "Unbound metric")
    return findings


def _comparison(ref, model, extrema, as_of, superseded):
    if ref["scope_sha256"] != _semantic_sha256(model["scope"]):
        return "incompatible"
    if superseded:
        return "superseded"
    if not date.fromisoformat(ref["valid_from"]) <= as_of <= date.fromisoformat(ref["valid_until"]):
        return "stale"
    if ref["disposition"] != "accepted" or ref["residual"] > ref["tolerance"]:
        return "unaccepted"
    if (
        not extrema
        or ref["tested"].keys() != model["scope"]["variables"].keys()
        or any(
            name not in extrema or not lo <= extrema[name]["min"] <= extrema[name]["max"] <= hi
            for name, (lo, hi) in ref["tested"].items()
        )
    ):
        return "outside_tested_range"
    return "supported"


def _inspect(model, history, refs, as_of):
    scope = model["scope"]
    initial = _violation(model, model["initial"])
    result = dict(
        component=scope["component"],
        coverage="unknown",
        preflight=initial,
        first_violation=None,
        extrema={},
        gaps=[],
        comparisons={},
    )
    if not isinstance(history, dict) or not history:
        return dict(result, reason="missing_history")
    if history.get("scope") != scope:
        return dict(result, coverage="unsupported", reason="incompatible_scope")
    samples = history.get("samples")
    end = model["end_s"] if model["end_s"] is not None else history.get("end_s")
    start = model["start_s"]
    if not isinstance(samples, list) or not samples or not _number(end) or end < start:
        return dict(result, reason="missing_window")
    variables = scope["variables"]
    previous = None
    for sample in samples:
        if (
            not isinstance(sample, dict)
            or not _number(t := sample.get("time_s"))
            or not start <= t <= end
            or (previous is not None and t <= previous)
        ):
            return dict(result, coverage="unsupported", reason="invalid_epoch")
        if (previous is None and t != start) or (previous is not None and t - previous > model["max_gap_s"]):
            result["gaps"].append([start if previous is None else previous, t])
        previous = t
        if any(not _number(sample.get(name)) for name in variables):
            result["gaps"].append([t, t])
            continue
        for name in variables:
            value = sample[name]
            limits = result["extrema"].setdefault(name, dict(min=value, max=value, min_time_s=t, max_time_s=t))
            for key, better in (("min", value < limits["min"]), ("max", value > limits["max"])):
                if better:
                    limits[key] = value
                    limits[key + "_time_s"] = t
        if result["first_violation"] is None and (bad := _violation(model, sample)):
            result["first_violation"] = dict(time_s=t, **bad)
    if previous != end:
        result["gaps"].append([previous, end])
    retired = {key for r in refs.values() if date.fromisoformat(r["valid_from"]) <= as_of for key in r["supersedes"]}
    for link in model["references"]:
        result["comparisons"][link] = _comparison(refs[link], model, result["extrema"], as_of, link in retired)
    if result["gaps"]:
        result.update(coverage="unsupported", reason="incomplete_history")
    elif initial or result["first_violation"]:
        result["coverage"] = "extrapolated"
    elif model["limits"].keys() == variables.keys():
        result["coverage"] = "in_domain"
    else:
        result["reason"] = "undocumented_limits"
    return result


def inspect_case(spec, config, requirements, histories):
    """Separate realized domain coverage from evidence for each dependent claim."""
    _require(isinstance(histories, dict), "Expected model histories")
    models = spec["by_config"][config]
    refs = spec["references"]
    owners = _owners(models, spec["dependencies"])
    reports = {
        key: _inspect(m, histories.get(key), refs, date.fromisoformat(spec["as_of"])) for key, m in models.items()
    }
    blocked = {}
    for req in requirements:
        name = req["requirement_id"]
        method = spec["claims"][name]
        for owner in sorted(owners[req["metric"]]):
            report = reports[owner]
            if report["coverage"] != "in_domain" or (
                method != "domain"
                and not any(
                    status == "supported" and refs[link]["method"] == method and refs[link]["metric"] == req["metric"]
                    for link, status in report["comparisons"].items()
                )
            ):
                blocked.setdefault(name, []).append(owner)
    return dict(models=reports, blocked=blocked)
