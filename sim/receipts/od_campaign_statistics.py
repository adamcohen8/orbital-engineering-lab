"""JSON-safe summaries for standalone OD campaign results."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def json_ready(value: Any, *, _path: str = "$") -> Any:
    """Convert solver output into strict JSON data.

    Non-finite solver values represent an unavailable metric rather than a
    valid scientific number.  They are retained as JSON ``null`` so a failed
    or divergent case remains in campaign denominators without emitting
    non-standard NaN/Infinity tokens.
    """

    value = _scalar(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, (str, int, float, bool)):
                raise ValueError(f"unsupported JSON key at {_path}")
            output[str(key)] = json_ready(item, _path=f"{_path}.{key}")
        return output
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist(), _path=_path)
    if isinstance(value, (list, tuple)):
        return [json_ready(item, _path=f"{_path}[{index}]") for index, item in enumerate(value)]
    # Paths are common in adapter artifacts but should never prevent the root
    # receipt from being serialized.
    from pathlib import Path

    if isinstance(value, Path):
        return str(value)
    raise ValueError(f"unsupported JSON value {type(value).__name__} at {_path}")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(json_ready(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def finite_number(value: Any) -> float | None:
    value = _scalar(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def scalar_metrics(result: Any, *, paths: Sequence[Any] | Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Extract declared scalar metrics, or the solver's metric/summary map."""

    if not isinstance(result, Mapping):
        return {}
    if paths:
        specs: list[tuple[str, str]] = []
        if isinstance(paths, Mapping):
            specs = [(str(name), str(path)) for name, path in paths.items()]
        else:
            for spec in paths:
                if isinstance(spec, str):
                    specs.append((spec, spec))
                elif isinstance(spec, Mapping):
                    path = spec.get("path", spec.get("parameter_path", spec.get("name")))
                    name = spec.get("name", path)
                    if isinstance(path, str) and isinstance(name, str):
                        specs.append((name, path))
        output: dict[str, Any] = {}
        for name, path in specs:
            value = deep_get(result, path)
            if value is None:
                continue
            if finite_number(value) is not None or isinstance(value, (str, bool)):
                output[name] = json_ready(value)
        return output
    for section in ("metrics", "summary"):
        candidate = result.get(section)
        if isinstance(candidate, Mapping):
            output: dict[str, Any] = {}
            for name, value in candidate.items():
                if finite_number(value) is not None or isinstance(value, (str, bool)):
                    output[str(name)] = json_ready(value)
            if output:
                return output
    # Standalone OD adapters expose their common evidence under fit/holdout;
    # retain those metric names without requiring every campaign author to
    # repeat an obvious metric definition.
    nested_output: dict[str, Any] = {}
    for section in ("fit", "holdout", "fit_metrics", "holdout_metrics"):
        candidate = result.get(section)
        if section in {"fit", "holdout"} and isinstance(candidate, Mapping):
            candidate = candidate.get("metrics")
        if not isinstance(candidate, Mapping):
            continue
        prefix = section if section.endswith("_metrics") else section
        for name, value in candidate.items():
            if finite_number(value) is not None or isinstance(value, (str, bool)):
                nested_output[f"{prefix}.{name}"] = json_ready(value)
    if nested_output:
        return nested_output
    return {}


def deep_get(root: Any, path: str, default: Any = None) -> Any:
    current = root
    for token in str(path).split("."):
        if "[" in token and token.endswith("]"):
            key, index_text = token[:-1].split("[", 1)
            if key:
                if not isinstance(current, Mapping) or key not in current:
                    return default
                current = current[key]
            try:
                current = current[int(index_text)]
            except (IndexError, KeyError, TypeError, ValueError):
                return default
        else:
            if not isinstance(current, Mapping) or token not in current:
                return default
            current = current[token]
    return current


def stats(values: Sequence[Any]) -> dict[str, Any]:
    numeric = [number for value in values if (number := finite_number(value)) is not None]
    if not numeric:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None, "p05": None, "p50": None, "p95": None}
    array = np.asarray(numeric, dtype=float)
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "p05": float(np.percentile(array, 5.0)),
        "p50": float(np.percentile(array, 50.0)),
        "p95": float(np.percentile(array, 95.0)),
    }


def aggregate_cases(cases: Sequence[Mapping[str, Any]], *, result_key: str = "result") -> dict[str, Any]:
    metric_values: dict[str, list[Any]] = {}
    completed = 0
    failed = 0
    for case in cases:
        if str(case.get("disposition", "completed")) == "completed":
            completed += 1
        else:
            failed += 1
        metrics = case.get("metrics")
        if not isinstance(metrics, Mapping):
            metrics = scalar_metrics(case.get(result_key, {}))
        for name, value in metrics.items():
            metric_values.setdefault(str(name), []).append(value)
    return {
        "case_count": int(len(cases)),
        "completed_count": int(completed),
        "failed_count": int(failed),
        "metrics": {name: stats(values) for name, values in sorted(metric_values.items())},
    }


def sensitivity_summary(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize response ranges and correlations without inventing a model."""

    rows: dict[str, list[tuple[Any, Mapping[str, Any]]]] = {}
    for case in cases:
        if case.get("disposition") != "completed":
            continue
        sampled = case.get("sampled_parameters", {})
        if not isinstance(sampled, Mapping):
            continue
        for path, value in sampled.items():
            rows.setdefault(str(path), []).append((value, case))
    rankings: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for path, entries in sorted(rows.items()):
        metrics: dict[str, Any] = {}
        metric_names = sorted({str(name) for _, case in entries for name in dict(case.get("metrics", {}) or {})})
        max_effect = 0.0
        for metric in metric_names:
            grouped: dict[str, list[float]] = {}
            for parameter_value, case in entries:
                value = finite_number(dict(case.get("metrics", {}) or {}).get(metric))
                if value is None:
                    continue
                key = json.dumps(json_ready(parameter_value), sort_keys=True, separators=(",", ":"))
                grouped.setdefault(key, []).append(value)
            means = {key: float(np.mean(values)) for key, values in grouped.items() if values}
            if means:
                effect = float(max(means.values()) - min(means.values()))
                max_effect = max(max_effect, abs(effect))
            else:
                effect = None
            metrics[metric] = {"value_means": means, "effect_range": effect}
        details[path] = {"sample_count": len(entries), "metrics": metrics}
        rankings.append({"parameter_path": path, "max_effect_range": max_effect, "sample_count": len(entries)})
    rankings.sort(key=lambda row: (-float(row["max_effect_range"]), row["parameter_path"]))
    return {"parameters": details, "ranking": rankings}


def comparison_summary(cases: Sequence[Mapping[str, Any]], estimator_names: Sequence[str]) -> dict[str, Any]:
    names = [str(name) for name in estimator_names]
    per_estimator: dict[str, dict[str, Any]] = {}
    for name in names:
        rows = []
        for case in cases:
            estimators = case.get("estimators", {})
            if isinstance(estimators, Mapping) and isinstance(estimators.get(name), Mapping):
                row = dict(estimators[name])
                row["case_id"] = case.get("case_id")
                rows.append(row)
        per_estimator[name] = aggregate_cases(rows)
    deltas: dict[str, Any] = {}
    if names:
        reference = names[0]
        for name in names[1:]:
            metric_values: dict[str, list[float]] = {}
            paired_count = 0
            for case in cases:
                estimators = case.get("estimators", {})
                if not isinstance(estimators, Mapping):
                    continue
                left = estimators.get(name)
                right = estimators.get(reference)
                if not isinstance(left, Mapping) or not isinstance(right, Mapping):
                    continue
                if left.get("disposition") != "completed" or right.get("disposition") != "completed":
                    continue
                paired_count += 1
                left_metrics = dict(left.get("metrics", {}) or {})
                right_metrics = dict(right.get("metrics", {}) or {})
                for metric in sorted(set(left_metrics) & set(right_metrics)):
                    left_value = finite_number(left_metrics.get(metric))
                    right_value = finite_number(right_metrics.get(metric))
                    if left_value is not None and right_value is not None:
                        metric_values.setdefault(metric, []).append(left_value - right_value)
            deltas[name] = {
                "reference": reference,
                "paired_count": paired_count,
                "metrics": {metric: stats(values) for metric, values in sorted(metric_values.items())},
            }
    return {"paired": True, "reference": names[0] if names else None, "estimators": per_estimator, "deltas": deltas}


__all__ = [
    "aggregate_cases",
    "canonical_bytes",
    "comparison_summary",
    "deep_get",
    "digest",
    "json_ready",
    "scalar_metrics",
    "sensitivity_summary",
    "stats",
]
