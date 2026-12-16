"""Seeded Monte Carlo, sensitivity, and paired-comparison OD receipts.

This adapter owns campaign orchestration only.  It does not implement an OD
solver and it never invokes another campaign.  Every base case is delegated to
``sim.receipts.od`` with a resolved settings mapping and a case-owned output
directory.  The public campaign methods are:

``od_monte_carlo``
    Draw declared variations and bundles with an explicit ``master_seed``.
``od_sensitivity``
    Run one-at-a-time, Latin-hypercube, or two-parameter-grid designs.
``od_comparison``
    Run two or more named base estimators against the same generated cases.

The accepted input shape is intentionally small and maps directly to the
standalone OD study contract.  Common base settings can be supplied directly
or under ``base``/``base_study``.  Campaign controls may be placed under
``campaign`` or the method-specific ``monte_carlo``, ``sensitivity``, or
``comparison`` mapping; direct controls are also accepted for programmatic
callers.  ``base_method`` (or ``base.method``) names the non-campaign OD
adapter and defaults to ``onp_batch``.  Campaign method names are never passed
back to this module.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping

from sim.execution.parameter_paths import set_parameter_path_value, validate_parameter_path_exists

from . import od as od_dispatch
from .od_campaign_sampling import (
    draw_monte_carlo_case,
    lhs_value,
    parse_bundles,
    parse_constraints,
    parse_variations,
    set_values,
    stable_seed,
    validate_master_seed,
)
from .od_campaign_statistics import (
    aggregate_cases,
    comparison_summary,
    digest,
    json_ready,
    scalar_metrics,
    sensitivity_summary,
)

METHODS = ("od_monte_carlo", "od_sensitivity", "od_comparison")
SCHEMA = "oel.od_campaign.v1"

_BASE_METHOD_KEYS = ("base_method", "od_method", "estimator_method", "solver_method")
_SECTION_KEYS = ("campaign", "monte_carlo", "sensitivity", "comparison")
_CONTROL_KEYS = {
    "master_seed",
    "seed",
    "iterations",
    "samples",
    "count",
    "cases",
    "variations",
    "parameters",
    "bundles",
    "correlated_normals",
    "constraints",
    "max_attempts",
    "failure_policy",
    "retention",
    "metrics",
    "metric_definitions",
    "include_baseline",
    "design",
    "method",
    "base_method",
    "od_method",
    "estimator_method",
    "solver_method",
    "estimators",
    "paired",
    "common_random_numbers",
    "worker_count",
    "workers",
    "resume",
}


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return copy.deepcopy(dict(value))


def _positive_int(value: Any, field: str, *, default: int | None = None) -> int:
    if value is None and default is not None:
        value = default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return int(value)


def _deep_merge(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(left))
    for key, value in right.items():
        if isinstance(result.get(key), Mapping) and isinstance(value, Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _reject_nested_campaigns(value: Any, *, field: str = "settings", nested: bool = False) -> None:
    if isinstance(value, Mapping):
        if nested and any(key in value for key in _SECTION_KEYS):
            raise ValueError(f"nested campaign settings are not supported at {field}")
        for key, item in value.items():
            _reject_nested_campaigns(item, field=f"{field}.{key}", nested=nested or key in _SECTION_KEYS)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_nested_campaigns(item, field=f"{field}[{index}]", nested=nested)


def _base_settings(settings: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    source = _mapping(settings, "settings")
    declared_methods: list[Any] = []
    for key in _BASE_METHOD_KEYS:
        if key in source:
            declared_methods.append(source.pop(key))
    container_key = next((key for key in ("base", "base_study", "base_settings") if key in source), None)
    if container_key is not None:
        base = _mapping(source.pop(container_key), f"settings.{container_key}")
        if any(key in base for key in _SECTION_KEYS):
            raise ValueError("base study may not contain a nested campaign")
    else:
        base = source
    base_method: Any = None
    for key in _BASE_METHOD_KEYS:
        if key in base:
            declared_methods.append(base.pop(key))
    for candidate in declared_methods:
        if base_method is not None and candidate != base_method:
            raise ValueError("base method is declared more than once")
        base_method = candidate
    if base_method is None and isinstance(base.get("method"), str):
        # Direct programmatic calls occasionally retain the base method after
        # the YAML parser has removed the campaign method.
        base_method = base.pop("method")
    if base_method is None:
        base_method = "onp_batch"
    if not isinstance(base_method, str) or not base_method.strip():
        raise ValueError("base_method must be a non-empty string")
    if base_method in METHODS:
        raise ValueError("nested OD campaign methods are not supported")
    # A direct settings mapping can contain campaign controls.  Do not pass
    # them to a typed base adapter, where they would be unknown fields.
    for key in list(base):
        if key in _CONTROL_KEYS or key in _SECTION_KEYS:
            base.pop(key, None)
    return base_method.strip(), base


def _campaign_controls(settings: Mapping[str, Any], method: str) -> dict[str, Any]:
    source = _mapping(settings, "settings")
    output: dict[str, Any] = {}
    for key in (
        "campaign",
        {"od_monte_carlo": "monte_carlo", "od_sensitivity": "sensitivity", "od_comparison": "comparison"}[method],
    ):
        if key not in source:
            continue
        section = _mapping(source[key], f"settings.{key}")
        if "campaign" in section:
            raise ValueError("nested campaign settings are not supported")
        if unknown := set(section) - _CONTROL_KEYS:
            raise ValueError(f"unknown {key} controls: {sorted(unknown)}")
        output = _deep_merge(output, section)
    # Direct controls make the Python API convenient and keep the YAML parser's
    # already-normalized mapping usable without an extra wrapper.
    for key in _CONTROL_KEYS:
        if key in source and key not in _SECTION_KEYS:
            output[key] = copy.deepcopy(source[key])
    return output


def _resolved_sources(sources: Mapping[str, Any]) -> dict[str, Path]:
    if not isinstance(sources, Mapping):
        raise ValueError("sources must be a mapping of names to resolved paths")
    output: dict[str, Path] = {}
    for name, value in sources.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("source names must be non-empty strings")
        if not isinstance(value, Path):
            value = Path(value)
        path = value.expanduser().absolute()
        if not path.is_absolute() or path.is_symlink() or not path.is_file():
            raise ValueError(f"source {name!r} must be an existing file: {path}")
        output[name] = path
    return output


def _source_manifest(sources: Mapping[str, Path]) -> dict[str, Any]:
    manifest: dict[str, Any] = {}
    for name, path in sorted(sources.items()):
        hasher = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                hasher.update(chunk)
                size += len(chunk)
        manifest[str(name)] = {"path": str(path), "bytes": size, "sha256": hasher.hexdigest()}
    return manifest


def _base_validate(base_method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    if base_method in METHODS:
        raise ValueError("nested OD campaign methods are not supported")
    od_dispatch.validate_method(base_method, copy.deepcopy(dict(settings)), dict(sources))


def _validate_parameter_paths(base: Mapping[str, Any], paths: list[str], *, field: str) -> None:
    for index, path in enumerate(paths):
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{field}[{index}] must be a non-empty parameter path")
        try:
            validate_parameter_path_exists(dict(base), path.strip(), allow_input_file=True)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{field}[{index}] targets an unavailable base setting: {path!r}") from exc


def _reject_paired_input_variations(paths: list[str], *, field: str) -> None:
    """Keep observations/truth common to every paired estimator."""

    for path in paths:
        first = str(path).split(".", 1)[0].split("[", 1)[0]
        if first in {"observations", "truth", "reference", "data_sources"}:
            raise ValueError(f"{field} may not vary paired observations or truth: {path!r}")


def _correlated_normals(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError("correlated_normals must be a list")
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        row = _mapping(item, f"correlated_normals[{index}]")
        paths = row.get("parameter_paths", row.get("paths"))
        means = row.get("means")
        stds = row.get("stds", row.get("standard_deviations"))
        correlation = row.get("correlation", row.get("correlation_matrix"))
        if not isinstance(paths, (list, tuple)) or not paths:
            raise ValueError(f"correlated_normals[{index}].parameter_paths must be a non-empty list")
        paths = [str(path).strip() for path in paths]
        if any(not path for path in paths) or len(set(paths)) != len(paths):
            raise ValueError(f"correlated_normals[{index}].parameter_paths must be unique strings")
        if any(path in seen for path in paths):
            raise ValueError("correlated-normal parameter paths may occur in only one group")
        seen.update(paths)
        if not isinstance(means, (list, tuple)) or len(means) != len(paths):
            raise ValueError(f"correlated_normals[{index}].means must match parameter_paths")
        if not isinstance(stds, (list, tuple)) or len(stds) != len(paths):
            raise ValueError(f"correlated_normals[{index}].stds must match parameter_paths")
        if not isinstance(correlation, (list, tuple)) or len(correlation) != len(paths):
            raise ValueError(f"correlated_normals[{index}].correlation must be square")
        for row_values in correlation:
            if not isinstance(row_values, (list, tuple)) or len(row_values) != len(paths):
                raise ValueError(f"correlated_normals[{index}].correlation must be square")
        import numpy as np

        try:
            matrix = np.asarray(correlation, dtype=float)
            if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1.0e-12):
                raise ValueError("correlation matrix must be symmetric")
            np.linalg.cholesky(matrix)
            means_f = [float(value) for value in means]
            stds_f = [float(value) for value in stds]
            if any(not math.isfinite(value) for value in means_f + stds_f) or any(value <= 0.0 for value in stds_f):
                raise ValueError("correlated normal means/stds must be finite and stds > 0")
        except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
            raise ValueError(f"invalid correlated_normals[{index}]") from exc
        output.append({"parameter_paths": paths, "means": means_f, "stds": stds_f, "correlation": matrix.tolist()})
    return output


def _metric_paths(control: Mapping[str, Any]) -> Any:
    return control.get("metrics", control.get("metric_definitions"))


def _retention(control: Mapping[str, Any]) -> str:
    retention = str(control.get("retention", "full") or "full").strip().lower()
    if retention not in {"full", "compact"}:
        raise ValueError("retention must be full or compact")
    return retention


def _failure_policy(control: Mapping[str, Any]) -> str:
    policy = str(control.get("failure_policy", "continue") or "continue").strip().lower()
    if policy not in {"continue", "fail_fast"}:
        raise ValueError("failure_policy must be continue or fail_fast")
    return policy


def _resume(control: Mapping[str, Any]) -> bool:
    value = control.get("resume", False)
    if type(value) is not bool:
        raise ValueError("resume must be boolean")
    return value


def _mc_plan(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    base_method, base = _base_settings(settings)
    control = _campaign_controls(settings, "od_monte_carlo")
    iterations = _positive_int(control.get("iterations", control.get("count", control.get("samples"))), "iterations")
    master_seed = validate_master_seed(control.get("master_seed"))
    variations = parse_variations(control.get("variations"))
    bundles = parse_bundles(control.get("bundles"))
    constraints = parse_constraints(control.get("constraints"))
    correlated = _correlated_normals(control.get("correlated_normals"))
    max_attempts = _positive_int(control.get("max_attempts"), "max_attempts", default=max(10, iterations * 10))
    _validate_parameter_paths(base, [variation.parameter_path for variation in variations], field="variations")
    _validate_parameter_paths(
        base,
        [path for bundle in bundles for option in bundle.options for path in option.values],
        field="bundles.values",
    )
    _validate_parameter_paths(
        base, [path for group in correlated for path in group["parameter_paths"]], field="correlated_normals"
    )
    constraint_paths = [constraint.left_path for constraint in constraints] + [
        constraint.right_path for constraint in constraints if constraint.right_path is not None
    ]
    _validate_parameter_paths(base, constraint_paths, field="constraints")
    _base_validate(base_method, base, sources)
    return {
        "method": "od_monte_carlo",
        "base_method": base_method,
        "base": base,
        "control": control,
        "iterations": iterations,
        "master_seed": master_seed,
        "variations": variations,
        "bundles": bundles,
        "constraints": constraints,
        "correlated_normals": correlated,
        "max_attempts": max_attempts,
        "retention": _retention(control),
        "failure_policy": _failure_policy(control),
        "metric_paths": _metric_paths(control),
        "resume": _resume(control),
    }


def _sensitivity_parameters(control: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = control.get("parameters")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("sensitivity.parameters must be a non-empty list")
    output: list[dict[str, Any]] = []
    paths: set[str] = set()
    for index, item in enumerate(raw):
        row = _mapping(item, f"sensitivity.parameters[{index}]")
        path = row.get("parameter_path", row.get("path"))
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"sensitivity.parameters[{index}].parameter_path is required")
        path = path.strip()
        if path in paths:
            raise ValueError(f"sensitivity.parameters contains duplicate path {path!r}")
        paths.add(path)
        output.append({**row, "parameter_path": path})
    return output


def _sensitivity_plan(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    base_method, base = _base_settings(settings)
    control = _campaign_controls(settings, "od_sensitivity")
    design_candidate = control.get("design")
    if design_candidate is None:
        # ``method`` may be retained by a direct caller as the base adapter's
        # method.  Only interpret it as a sensitivity design when it is one of
        # the three declared design names.
        candidate = str(control.get("method", "") or "").strip().lower()
        design_candidate = candidate if candidate in {"one_at_a_time", "lhs", "two_parameter_grid"} else None
    design = str(design_candidate or "one_at_a_time").strip().lower()
    if design not in {"one_at_a_time", "lhs", "two_parameter_grid"}:
        raise ValueError("sensitivity design must be one_at_a_time, lhs, or two_parameter_grid")
    master_seed = validate_master_seed(control.get("master_seed"))
    parameters = _sensitivity_parameters(control)
    _validate_parameter_paths(
        base, [parameter["parameter_path"] for parameter in parameters], field="sensitivity.parameters"
    )
    if design == "one_at_a_time":
        for index, parameter in enumerate(parameters):
            values = parameter.get("values")
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError(f"sensitivity.parameters[{index}].values must be a non-empty list")
    elif design == "two_parameter_grid":
        if len(parameters) != 2:
            raise ValueError("two_parameter_grid requires exactly two parameters")
        for index, parameter in enumerate(parameters):
            if not isinstance(parameter.get("values"), (list, tuple)) or not parameter["values"]:
                raise ValueError(f"sensitivity.parameters[{index}].values must be a non-empty list")
    else:
        _positive_int(control.get("samples"), "sensitivity.samples")
        for index, parameter in enumerate(parameters):
            distribution = str(parameter.get("distribution", "uniform") or "uniform").strip().lower()
            if distribution == "uniform":
                if parameter.get("low") is None or parameter.get("high") is None:
                    raise ValueError(f"sensitivity.parameters[{index}] requires low/high for uniform LHS")
            elif distribution == "normal":
                if parameter.get("mean") is None or parameter.get("std") is None:
                    raise ValueError(f"sensitivity.parameters[{index}] requires mean/std for normal LHS")
            else:
                raise ValueError(f"sensitivity.parameters[{index}].distribution must be uniform or normal")
    include_baseline = control.get("include_baseline", False)
    if type(include_baseline) is not bool:
        raise ValueError("sensitivity.include_baseline must be boolean")
    _base_validate(base_method, base, sources)
    return {
        "method": "od_sensitivity",
        "base_method": base_method,
        "base": base,
        "control": control,
        "design": design,
        "master_seed": master_seed,
        "parameters": parameters,
        "samples": control.get("samples"),
        "include_baseline": include_baseline,
        "retention": _retention(control),
        "failure_policy": _failure_policy(control),
        "metric_paths": _metric_paths(control),
        "resume": _resume(control),
    }


def _estimator_specs(control: Mapping[str, Any], base: Mapping[str, Any], base_method: str) -> list[dict[str, Any]]:
    raw = control.get("estimators")
    if isinstance(raw, Mapping):
        raw = [{"name": name, "settings": value} for name, value in raw.items()]
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        raise ValueError("comparison.estimators must contain at least two estimators")
    output: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, item in enumerate(raw):
        row = _mapping(item, f"comparison.estimators[{index}]")
        name = row.get("name", row.get("label"))
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"comparison.estimators[{index}].name is required")
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,79}", name) or name.endswith("."):
            raise ValueError("estimator name must be a safe single directory name")
        if name.casefold() in names:
            raise ValueError(f"comparison.estimators contains duplicate name {name!r}")
        names.add(name.casefold())
        overrides = row.get("settings", row.get("overrides", {}))
        if not isinstance(overrides, Mapping):
            raise ValueError(f"comparison.estimators[{index}].settings must be a mapping")
        effective = _deep_merge(base, overrides)
        estimator_method = row.get("method", effective.pop("base_method", effective.pop("method", base_method)))
        if not isinstance(estimator_method, str) or not estimator_method.strip() or estimator_method in METHODS:
            raise ValueError(f"comparison.estimators[{index}] has an invalid base method")
        if any(key in effective for key in _SECTION_KEYS):
            raise ValueError("comparison estimator may not contain a nested campaign")
        output.append({"name": name, "method": estimator_method.strip(), "settings": effective})
    return output


def _validate_paired_source_bindings(estimators: list[dict[str, Any]]) -> None:
    fields = (
        "observations",
        "observation_source",
        "packet",
        "tracking",
        "truth",
        "truth_source",
        "reference",
        "reference_source",
    )
    reference = estimators[0]["settings"]
    for estimator in estimators[1:]:
        candidate = estimator["settings"]
        for field in fields:
            left = reference.get(field)
            right = candidate.get(field)
            if left is not None and right is not None and left != right:
                raise ValueError(f"paired estimators must share the {field!r} source binding")


def _comparison_plan(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    base_method, base = _base_settings(settings)
    control = _campaign_controls(settings, "od_comparison")
    paired = control.get("paired", True)
    if paired is not True:
        raise ValueError("OD estimator comparison requires paired=true")
    if control.get("common_random_numbers", True) is not True:
        raise ValueError("OD estimator comparison requires common_random_numbers=true")
    cases = _positive_int(control.get("cases", control.get("iterations", control.get("samples"))), "comparison.cases")
    master_seed = validate_master_seed(control.get("master_seed"))
    estimators = _estimator_specs(control, base, base_method)
    _validate_paired_source_bindings(estimators)
    variations = parse_variations(control.get("variations"), field="comparison.variations")
    bundles = parse_bundles(control.get("bundles"), field="comparison.bundles")
    constraints = parse_constraints(control.get("constraints"), field="comparison.constraints")
    correlated = _correlated_normals(control.get("correlated_normals"))
    max_attempts = _positive_int(control.get("max_attempts"), "comparison.max_attempts", default=max(10, cases * 10))
    _reject_paired_input_variations(
        [variation.parameter_path for variation in variations], field="comparison.variations"
    )
    _reject_paired_input_variations(
        [path for bundle in bundles for option in bundle.options for path in option.values],
        field="comparison.bundles.values",
    )
    for estimator in estimators:
        est_settings = estimator["settings"]
        _validate_parameter_paths(
            est_settings,
            [variation.parameter_path for variation in variations],
            field="comparison.variations",
        )
        _validate_parameter_paths(
            est_settings,
            [path for bundle in bundles for option in bundle.options for path in option.values],
            field="comparison.bundles.values",
        )
        _validate_parameter_paths(
            est_settings,
            [path for group in correlated for path in group["parameter_paths"]],
            field="comparison.correlated_normals",
        )
        constraint_paths = [constraint.left_path for constraint in constraints] + [
            constraint.right_path for constraint in constraints if constraint.right_path is not None
        ]
        _validate_parameter_paths(est_settings, constraint_paths, field="comparison.constraints")
        _base_validate(estimator["method"], est_settings, sources)
    return {
        "method": "od_comparison",
        "base_method": base_method,
        "base": base,
        "control": control,
        "cases": cases,
        "master_seed": master_seed,
        "estimators": estimators,
        "variations": variations,
        "bundles": bundles,
        "constraints": constraints,
        "correlated_normals": correlated,
        "max_attempts": max_attempts,
        "retention": _retention(control),
        "failure_policy": _failure_policy(control),
        "metric_paths": _metric_paths(control),
        "resume": _resume(control),
    }


def _plan(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    from sim.pro_features import FEATURE_CAMPAIGNS, require_pro_feature

    require_pro_feature(FEATURE_CAMPAIGNS)
    if method not in METHODS:
        raise ValueError(f"unsupported OD campaign method {method!r}")
    if not isinstance(settings, Mapping):
        raise ValueError("settings must be a mapping")
    _reject_nested_campaigns(settings)
    _worker_count(_campaign_controls(settings, method))
    if method == "od_monte_carlo":
        return _mc_plan(settings, sources)
    if method == "od_sensitivity":
        return _sensitivity_plan(settings, sources)
    return _comparison_plan(settings, sources)


def validate(method: str, settings: dict, sources: dict[str, Path]) -> None:
    """Validate campaign controls and delegate each base estimator validation."""

    if not isinstance(method, str):
        raise ValueError("OD campaign method must be a string")
    resolved = _resolved_sources(sources)
    _plan(method, settings, resolved)


def _error(exc: BaseException) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc) or type(exc).__name__}


def _case_result(
    *,
    case_id: str,
    case_index: int,
    seed: int,
    stream_id: str,
    sampled_parameters: Mapping[str, Any],
    bundle_options: Mapping[str, str],
    result: Any = None,
    exc: BaseException | None = None,
    retention: str,
    metric_paths: Any,
    output_dir: Path,
    attempts: int = 1,
) -> dict[str, Any]:
    if exc is not None:
        return {
            "case_id": case_id,
            "case_index": case_index,
            "seed": seed,
            "stream_id": stream_id,
            "attempts": attempts,
            "sampled_parameters": json_ready(dict(sampled_parameters)),
            "bundle_options": json_ready(dict(bundle_options)),
            "disposition": "failed",
            "error": _error(exc),
            "metrics": {},
        }
    if not isinstance(result, Mapping):
        return _case_result(
            case_id=case_id,
            case_index=case_index,
            seed=seed,
            stream_id=stream_id,
            sampled_parameters=sampled_parameters,
            bundle_options=bundle_options,
            exc=TypeError("base OD adapter must return a mapping"),
            retention=retention,
            metric_paths=metric_paths,
            output_dir=output_dir,
            attempts=attempts,
        )
    ready = json_ready(dict(result))
    metrics = scalar_metrics(ready, paths=metric_paths)
    row: dict[str, Any] = {
        "case_id": case_id,
        "case_index": case_index,
        "seed": seed,
        "stream_id": stream_id,
        "attempts": attempts,
        "sampled_parameters": json_ready(dict(sampled_parameters)),
        "bundle_options": json_ready(dict(bundle_options)),
        "disposition": "completed",
        "metrics": metrics,
        "result_sha256": digest(ready),
    }
    if retention == "full":
        row["result"] = ready
    else:
        row["result"] = None
        row["result_retained"] = False
    return row


def _invoke_base(
    *,
    base_method: str,
    settings: Mapping[str, Any],
    sources: Mapping[str, Path],
    case_dir: Path,
    case_args: dict[str, Any],
    retention: str,
    metric_paths: Any,
    failure_policy: str,
) -> dict[str, Any]:
    storage = TemporaryDirectory() if retention == "compact" else nullcontext(case_dir)
    try:
        with storage as working:
            case_dir = Path(working)
            case_dir.mkdir(parents=True, exist_ok=True)
            result = od_dispatch.run_method(base_method, copy.deepcopy(dict(settings)), dict(sources), case_dir)
            # Scientific case identity must survive moving the declared inputs.
            result = od_dispatch._scientific(result, case_dir, sources)
        return _case_result(
            retention=retention, metric_paths=metric_paths, output_dir=case_dir, **case_args, result=result
        )
    except Exception as exc:
        if failure_policy == "fail_fast":
            raise
        return _case_result(retention=retention, metric_paths=metric_paths, output_dir=case_dir, **case_args, exc=exc)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    from .runtime import _publish

    data = json_ready(payload)
    if path.parent.name == "cases":
        data = {**data, "case_sha256": digest(data)}
    _publish(path, (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def _open_output_dir(output_dir: Path, *, resume: bool = False) -> None:
    if output_dir.exists() and (not output_dir.is_dir() or (any(output_dir.iterdir()) and not resume)):
        raise ValueError("OD campaign output directory must be new or empty")
    output_dir.mkdir(parents=True, exist_ok=True)


def _resume_case(path: Path, expected: Mapping[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot resume unreadable OD campaign case {path}") from exc
    if not isinstance(loaded, Mapping):
        raise ValueError(f"cannot resume malformed OD campaign case {path}")
    if loaded.pop("case_sha256", None) != digest(loaded):
        raise ValueError(f"OD campaign resume integrity mismatch for {path.name}")
    for key in ("case_id", "case_index", "seed", "sampled_parameters"):
        if loaded.get(key) != expected.get(key):
            raise ValueError(f"OD campaign resume identity mismatch for {path.name}: {key}")
    return json_ready(dict(loaded))


def _root_report(
    *,
    method: str,
    plan: Mapping[str, Any],
    sources: Mapping[str, Path],
    output_dir: Path,
    cases: list[dict[str, Any]],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    summary = aggregate_cases(cases)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "method": method,
        "status": "completed"
        if summary["failed_count"] == 0
        else ("partial" if summary["completed_count"] else "failed"),
        "master_seed": int(plan["master_seed"]),
        "base_method": plan.get("base_method"),
        "case_count": summary["case_count"],
        "completed_count": summary["completed_count"],
        "failed_count": summary["failed_count"],
        "source_manifest": _source_manifest(sources),
        "base_settings_sha256": digest(plan.get("base", {})),
        "campaign_settings": json_ready(
            {k: v for k, v in (plan.get("control") or {}).items() if k not in ("resume", "workers", "worker_count")}
        ),
        "design": {
            "generator": "oel.od_campaign.v1",
            "master_seed": int(plan["master_seed"]),
            "case_identity": "logical_index_and_seed",
            "retention": plan.get("retention", "full"),
            "max_attempts": plan.get("max_attempts"),
            "failure_policy": plan.get("failure_policy", "continue"),
            "metric_definitions": json_ready(plan.get("metric_paths")),
        },
        "summary": summary,
        "cases": cases,
        "output_dir": str(output_dir),
    }
    if extra:
        report.update(copy.deepcopy(dict(extra)))
    return json_ready(report)


def _worker_count(control):
    import os

    requested = _positive_int(control.get("worker_count", control.get("workers", 1)), "worker_count")
    return min(requested, os.cpu_count() or 1)


def _dispatch(plan, solve, design):
    """Use bounded dispatch while retaining the same logical reduction order."""
    from sim.execution.thread_campaign import ThreadCampaignExecutor

    workers = _worker_count(plan["control"])
    if workers == 1:
        return [solve(item) for item in design]
    tasks = ({"index": i, "item": item} for i, item in enumerate(design))
    results = {}
    with ThreadCampaignExecutor(max_workers=workers) as pool:
        for future, task in pool.iter_completed(lambda work: solve(work["item"]), tasks):
            if future is not None:
                results[task["index"]] = future.result()
    return [results[i] for i in range(len(results))]


def _run_monte_carlo(plan: Mapping[str, Any], sources: Mapping[str, Path], output_dir: Path) -> dict[str, Any]:
    def one(case_index):
        sampled_settings = None
        sampled: dict[str, Any] = {}
        labels: dict[str, str] = {}
        accepted_seed = stable_seed(int(plan["master_seed"]), "mc", case_index, 0)
        accepted_attempt = 0
        last_error: BaseException | None = None
        for attempt in range(int(plan["max_attempts"])):
            try:
                sampled_settings, sampled, labels, accepted_seed = draw_monte_carlo_case(
                    plan["base"],
                    plan["variations"],
                    plan["bundles"],
                    plan["correlated_normals"],
                    plan["constraints"],
                    master_seed=int(plan["master_seed"]),
                    case_index=case_index,
                    attempt=attempt,
                )
                accepted_attempt = attempt
                break
            except ValueError as exc:
                if "does not satisfy declared constraints" not in str(exc):
                    raise
                last_error = exc
        case_id = f"mc_{case_index:06d}"
        stream_id = hashlib.sha256(f"{case_id}|{accepted_seed}".encode()).hexdigest()[:16]
        case_args = dict(
            case_id=case_id,
            case_index=case_index,
            seed=accepted_seed,
            stream_id=stream_id,
            sampled_parameters=sampled,
            bundle_options=labels,
            attempts=accepted_attempt + 1,
        )
        case_path = output_dir / "cases" / f"{case_id}.json"
        resumed = _resume_case(case_path, case_args) if plan.get("resume") else None
        if resumed is not None:
            row = resumed
        elif sampled_settings is None:
            row = _case_result(
                retention=plan["retention"],
                metric_paths=plan["metric_paths"],
                output_dir=output_dir,
                exc=last_error or ValueError("no admissible case was generated"),
                **case_args,
            )
        else:
            row = _invoke_base(
                base_method=str(plan["base_method"]),
                settings=sampled_settings,
                sources=sources,
                case_dir=output_dir / "cases" / case_id,
                case_args=case_args,
                retention=str(plan["retention"]),
                metric_paths=plan["metric_paths"],
                failure_policy=str(plan["failure_policy"]),
            )
        if resumed is None:
            _write_json(case_path, row)
        return row

    cases = _dispatch(plan, one, range(int(plan["iterations"])))
    return _root_report(method="od_monte_carlo", plan=plan, sources=sources, output_dir=output_dir, cases=cases)


def _sensitivity_design(plan: Mapping[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    base = plan["base"]
    parameters = list(plan["parameters"])
    design = str(plan["design"])
    output: list[tuple[int, dict[str, Any]]] = []
    if plan["include_baseline"]:
        output.append((0, {"sampled_parameters": {}, "settings": copy.deepcopy(base), "label": "baseline"}))
    next_index = len(output)
    if design == "one_at_a_time":
        for parameter in parameters:
            for value_index, value in enumerate(parameter["values"]):
                settings = copy.deepcopy(base)
                set_parameter_path_value(
                    settings, parameter["parameter_path"], copy.deepcopy(value), allow_input_file=True
                )
                output.append(
                    (
                        next_index,
                        {
                            "sampled_parameters": {parameter["parameter_path"]: copy.deepcopy(value)},
                            "settings": settings,
                            "parameter_path": parameter["parameter_path"],
                            "value_index": value_index,
                        },
                    )
                )
                next_index += 1
        return output
    if design == "two_parameter_grid":
        first, second = parameters
        for first_index, first_value in enumerate(first["values"]):
            for second_index, second_value in enumerate(second["values"]):
                settings = copy.deepcopy(base)
                set_parameter_path_value(
                    settings, first["parameter_path"], copy.deepcopy(first_value), allow_input_file=True
                )
                set_parameter_path_value(
                    settings, second["parameter_path"], copy.deepcopy(second_value), allow_input_file=True
                )
                output.append(
                    (
                        next_index,
                        {
                            "sampled_parameters": {
                                first["parameter_path"]: copy.deepcopy(first_value),
                                second["parameter_path"]: copy.deepcopy(second_value),
                            },
                            "settings": settings,
                            "grid_indices": [first_index, second_index],
                        },
                    )
                )
                next_index += 1
        return output
    samples = _positive_int(plan.get("samples"), "sensitivity.samples")
    import numpy as np

    columns: dict[str, list[float]] = {}
    for parameter_index, parameter in enumerate(parameters):
        rng = np.random.default_rng(stable_seed(int(plan["master_seed"]), "lhs", parameter_index))
        units = (rng.permutation(samples).astype(float) + rng.random(samples)) / float(samples)
        columns[parameter["parameter_path"]] = [
            lhs_value(parameter, unit, field=f"sensitivity.parameters[{parameter_index}]") for unit in units
        ]
    for sample_index in range(samples):
        sampled = {
            parameter["parameter_path"]: columns[parameter["parameter_path"]][sample_index] for parameter in parameters
        }
        output.append((next_index, {"sampled_parameters": sampled, "settings": set_values(base, sampled)}))
        next_index += 1
    return output


def _run_sensitivity(plan: Mapping[str, Any], sources: Mapping[str, Path], output_dir: Path) -> dict[str, Any]:
    def one(item):
        logical_index, design_row = item
        case_id = f"sensitivity_{logical_index:06d}"
        seed = stable_seed(int(plan["master_seed"]), "sensitivity", logical_index)
        stream_id = hashlib.sha256(f"{case_id}|{seed}".encode()).hexdigest()[:16]
        case_args = dict(
            case_id=case_id,
            case_index=logical_index,
            seed=seed,
            stream_id=stream_id,
            sampled_parameters=design_row["sampled_parameters"],
            bundle_options={},
            attempts=1,
        )
        case_path = output_dir / "cases" / f"{case_id}.json"
        resumed = _resume_case(case_path, case_args) if plan.get("resume") else None
        row = (
            resumed
            if resumed is not None
            else _invoke_base(
                base_method=str(plan["base_method"]),
                settings=design_row["settings"],
                sources=sources,
                case_dir=output_dir / "cases" / case_id,
                case_args=case_args,
                retention=str(plan["retention"]),
                metric_paths=plan["metric_paths"],
                failure_policy=str(plan["failure_policy"]),
            )
        )
        for key in ("parameter_path", "value_index", "grid_indices", "label"):
            if key in design_row:
                row[key] = json_ready(design_row[key])
        if resumed is None:
            _write_json(case_path, row)
        return row

    cases = _dispatch(plan, one, _sensitivity_design(plan))
    return _root_report(
        method="od_sensitivity",
        plan=plan,
        sources=sources,
        output_dir=output_dir,
        cases=cases,
        extra={"sensitivity": sensitivity_summary(cases)},
    )


def _run_comparison(plan: Mapping[str, Any], sources: Mapping[str, Path], output_dir: Path) -> dict[str, Any]:
    names = [str(estimator["name"]) for estimator in plan["estimators"]]

    def one(case_index):
        sampled_settings, sampled, labels, seed = (
            None,
            {},
            {},
            stable_seed(int(plan["master_seed"]), "comparison", case_index, 0),
        )
        accepted_attempt = 0
        last_error: BaseException | None = None
        for attempt in range(int(plan["max_attempts"])):
            try:
                sampled_settings, sampled, labels, seed = draw_monte_carlo_case(
                    plan["estimators"][0]["settings"],
                    plan["variations"],
                    plan["bundles"],
                    plan["correlated_normals"],
                    plan["constraints"],
                    master_seed=int(plan["master_seed"]),
                    case_index=case_index,
                    attempt=attempt,
                )
                accepted_attempt = attempt
                break
            except ValueError as exc:
                if "does not satisfy declared constraints" not in str(exc):
                    raise
                last_error = exc
        case_id = f"comparison_{case_index:06d}"
        stream_id = hashlib.sha256(f"{case_id}|{seed}".encode()).hexdigest()[:16]
        row: dict[str, Any] = {
            "case_id": case_id,
            "case_index": case_index,
            "seed": seed,
            "stream_id": stream_id,
            "attempts": accepted_attempt + 1,
            "sampled_parameters": json_ready(sampled),
            "bundle_options": json_ready(labels),
            "matched_case": True,
            "common_draw_id": stream_id,
            "estimators": {},
        }
        case_path = output_dir / "cases" / f"{case_id}.json"
        resume_expected = {
            "case_id": case_id,
            "case_index": case_index,
            "seed": seed,
            "sampled_parameters": json_ready(sampled),
        }
        resumed = _resume_case(case_path, resume_expected) if plan.get("resume") else None
        if resumed is not None:
            row = resumed
        elif sampled_settings is None:
            failure = _error(last_error or ValueError("no admissible case was generated"))
            for name in names:
                row["estimators"][name] = {"disposition": "failed", "error": failure, "metrics": {}}
        else:
            for estimator in plan["estimators"]:
                effective = set_values(estimator["settings"], sampled)
                estimator_case_args = dict(
                    case_id=case_id,
                    case_index=case_index,
                    seed=seed,
                    stream_id=stream_id,
                    sampled_parameters=sampled,
                    bundle_options=labels,
                    attempts=accepted_attempt + 1,
                )
                child = _invoke_base(
                    base_method=str(estimator["method"]),
                    settings=effective,
                    sources=sources,
                    case_dir=output_dir / "cases" / case_id / str(estimator["name"]),
                    case_args=estimator_case_args,
                    retention=str(plan["retention"]),
                    metric_paths=plan["metric_paths"],
                    failure_policy=str(plan["failure_policy"]),
                )
                # The outer comparison case owns identity and paired controls;
                # avoid repeating those fields in each estimator payload.
                for key in (
                    "case_id",
                    "case_index",
                    "seed",
                    "stream_id",
                    "attempts",
                    "sampled_parameters",
                    "bundle_options",
                ):
                    child.pop(key, None)
                row["estimators"][str(estimator["name"])] = child
        row["disposition"] = (
            "completed"
            if all(dict(value).get("disposition") == "completed" for value in row["estimators"].values())
            else "failed"
        )
        if resumed is None:
            _write_json(case_path, row)
        return row

    cases = _dispatch(plan, one, range(int(plan["cases"])))
    return _root_report(
        method="od_comparison",
        plan=plan,
        sources=sources,
        output_dir=output_dir,
        cases=cases,
        extra={"comparison": comparison_summary(cases, names)},
    )


def run(method: str, settings: dict, sources: dict[str, Path], output_dir: Path) -> dict:
    """Run a deterministic OD campaign and return a strict JSON-ready report."""

    resolved = _resolved_sources(sources)
    plan = _plan(method, settings, resolved)
    target = Path(output_dir)
    from .core import digest as content_digest
    from .environment import capture

    marker = target / "campaign_identity.json"
    science = copy.deepcopy(settings)
    for key in ("resume", "workers", "worker_count"):
        science.pop(key, None)
    for field in _SECTION_KEYS:
        if isinstance(science.get(field), dict):
            for key in ("resume", "workers", "worker_count"):
                science[field].pop(key, None)
    identity = {
        "method": method,
        "settings_sha256": content_digest(science),
        "inputs": {name: record["sha256"] for name, record in _source_manifest(resolved).items()},
        "build": capture()["build_fingerprint"],
    }
    _open_output_dir(target, resume=bool(plan.get("resume", False)))
    if any(target.iterdir()):
        if any(child.is_symlink() for child in target.rglob("*")):
            raise ValueError("OD campaign resume refuses symlinks")
        if not marker.is_file() or json.loads(marker.read_text(encoding="utf-8")) != identity:
            raise ValueError("OD campaign resume identity mismatch for study, inputs or build")
    else:
        _write_json(marker, identity)
    if method == "od_monte_carlo":
        report = _run_monte_carlo(plan, resolved, target)
    elif method == "od_sensitivity":
        report = _run_sensitivity(plan, resolved, target)
    else:
        report = _run_comparison(plan, resolved, target)
    _write_json(target / "od_campaign_receipt.json", report)
    return report


__all__ = ["METHODS", "SCHEMA", "run", "validate"]
