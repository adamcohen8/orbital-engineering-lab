"""Deterministic design generation for standalone OD campaigns.

The campaign adapter deliberately keeps design generation separate from the OD
solvers.  A design is a pure function of the declared settings, master seed,
and logical case index.  This makes case identities independent of completion
order and gives paired estimators one common draw to consume.
"""

from __future__ import annotations

import copy
import hashlib
import math
import operator
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Iterable

import numpy as np

from sim.execution.monte_carlo_preparation import sample_monte_carlo_variation
from sim.execution.parameter_paths import set_parameter_path_value


@dataclass(frozen=True)
class Variation:
    parameter_path: str
    mode: str = "choice"
    options: tuple[Any, ...] = ()
    weights: tuple[float, ...] = ()
    low: float | None = None
    high: float | None = None
    mean: float | None = None
    std: float | None = None


@dataclass(frozen=True)
class BundleOption:
    label: str
    values: dict[str, Any]
    weight: float = 1.0


@dataclass(frozen=True)
class Bundle:
    name: str
    options: tuple[BundleOption, ...]


@dataclass(frozen=True)
class Constraint:
    left_path: str
    op: str
    right_path: str | None = None
    right_value: Any = None


_COMPARATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    return dict(value)


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _number_or_none(value: Any, field: str) -> float | None:
    if value is None:
        return None
    return _finite_number(value, field)


def parse_variations(raw: Any, *, field: str = "variations") -> list[Variation]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field} must be a list")
    output: list[Variation] = []
    paths: set[str] = set()
    for index, item in enumerate(raw):
        row = _mapping(item, f"{field}[{index}]")
        path = row.get("parameter_path", row.get("path"))
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{field}[{index}].parameter_path must be a non-empty string")
        path = path.strip()
        if path in paths:
            raise ValueError(f"{field} contains duplicate parameter_path {path!r}")
        paths.add(path)
        mode = str(row.get("mode", row.get("distribution", "choice")) or "choice").strip().lower()
        if mode not in {"choice", "uniform", "normal", "truncated_normal"}:
            raise ValueError(f"{field}[{index}].mode must be choice, uniform, normal, or truncated_normal")
        options_raw = row.get("options", row.get("values", ()))
        if options_raw is None:
            options_raw = ()
        if not isinstance(options_raw, (list, tuple)):
            raise ValueError(f"{field}[{index}].options must be a list")
        options = tuple(copy.deepcopy(options_raw))
        weights_raw = row.get("weights", ())
        if weights_raw is None:
            weights_raw = ()
        if not isinstance(weights_raw, (list, tuple)):
            raise ValueError(f"{field}[{index}].weights must be a list")
        weights = tuple(_finite_number(v, f"{field}[{index}].weights[{j}]") for j, v in enumerate(weights_raw))
        if mode == "choice":
            if not options:
                raise ValueError(f"{field}[{index}] with mode=choice requires options")
            if weights and len(weights) != len(options):
                raise ValueError(f"{field}[{index}].weights must match options")
            if weights and (any(weight < 0.0 for weight in weights) or not any(weight > 0.0 for weight in weights)):
                raise ValueError(f"{field}[{index}].weights must contain a positive weight")
        elif options:
            raise ValueError(f"{field}[{index}].options is only valid with mode=choice")
        low = _number_or_none(row.get("low"), f"{field}[{index}].low")
        high = _number_or_none(row.get("high"), f"{field}[{index}].high")
        mean = _number_or_none(row.get("mean"), f"{field}[{index}].mean")
        std = _number_or_none(row.get("std"), f"{field}[{index}].std")
        if mode == "uniform":
            if low is None or high is None or high < low:
                raise ValueError(f"{field}[{index}] with mode=uniform requires low <= high")
        elif mode == "normal":
            if mean is None or std is None or std <= 0.0:
                raise ValueError(f"{field}[{index}] with mode=normal requires mean and std > 0")
        elif mode == "truncated_normal":
            if low is None or high is None or high < low or mean is None or std is None or std <= 0.0:
                raise ValueError(f"{field}[{index}] with mode=truncated_normal requires low <= high, mean, and std > 0")
        output.append(
            Variation(
                parameter_path=path,
                mode=mode,
                options=options,
                weights=weights,
                low=low,
                high=high,
                mean=mean,
                std=std,
            )
        )
    return output


def parse_bundles(raw: Any, *, field: str = "bundles") -> list[Bundle]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field} must be a list")
    output: list[Bundle] = []
    names: set[str] = set()
    for index, item in enumerate(raw):
        row = _mapping(item, f"{field}[{index}]")
        name = row.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{field}[{index}].name must be a non-empty string")
        name = name.strip()
        if name in names:
            raise ValueError(f"{field} contains duplicate bundle {name!r}")
        names.add(name)
        options_raw = row.get("options")
        if not isinstance(options_raw, (list, tuple)) or not options_raw:
            raise ValueError(f"{field}[{index}].options must be a non-empty list")
        options: list[BundleOption] = []
        labels: set[str] = set()
        for option_index, option in enumerate(options_raw):
            option_row = _mapping(option, f"{field}[{index}].options[{option_index}]")
            label = option_row.get("label", option_row.get("name"))
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{field}[{index}].options[{option_index}].label is required")
            label = label.strip()
            if label in labels:
                raise ValueError(f"{field}[{index}] contains duplicate option {label!r}")
            labels.add(label)
            values = option_row.get("values", option_row.get("parameters", {}))
            if not isinstance(values, dict):
                raise ValueError(f"{field}[{index}].options[{option_index}].values must be a mapping")
            weight = _finite_number(option_row.get("weight", 1.0), f"{field}[{index}].options[{option_index}].weight")
            if weight < 0.0:
                raise ValueError(f"{field}[{index}].options[{option_index}].weight must be non-negative")
            options.append(BundleOption(label=label, values=copy.deepcopy(values), weight=weight))
        if not any(option.weight > 0.0 for option in options):
            raise ValueError(f"{field}[{index}] must contain a positive option weight")
        output.append(Bundle(name=name, options=tuple(options)))
    return output


def parse_constraints(raw: Any, *, field: str = "constraints") -> list[Constraint]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{field} must be a list")
    output: list[Constraint] = []
    for index, item in enumerate(raw):
        row = _mapping(item, f"{field}[{index}]")
        left = row.get("left_path", row.get("left"))
        op = row.get("op")
        if not isinstance(left, str) or not left.strip():
            raise ValueError(f"{field}[{index}].left_path is required")
        if op not in _COMPARATORS:
            raise ValueError(f"{field}[{index}].op is unsupported")
        right_path = row.get("right_path")
        has_value = "right_value" in row or "right" in row
        right_value = row.get("right_value", row.get("right"))
        if right_path is not None and (not isinstance(right_path, str) or not right_path.strip()):
            raise ValueError(f"{field}[{index}].right_path must be a non-empty string")
        if right_path is not None and has_value:
            raise ValueError(f"{field}[{index}] must provide only right_path or right_value")
        if right_path is None and not has_value:
            raise ValueError(f"{field}[{index}] requires right_path or right_value")
        output.append(
            Constraint(
                left_path=left.strip(),
                op=str(op),
                right_path=right_path.strip() if isinstance(right_path, str) else None,
                right_value=copy.deepcopy(right_value),
            )
        )
    return output


def _path_value(root: dict[str, Any], path: str) -> Any:
    current: Any = root
    for token in path.split("."):
        if "[" in token and token.endswith("]"):
            key, index_text = token[:-1].split("[", 1)
            if key:
                if not isinstance(current, dict) or key not in current:
                    raise KeyError(path)
                current = current[key]
            if not isinstance(current, (list, tuple)):
                raise KeyError(path)
            current = current[int(index_text)]
        else:
            if not isinstance(current, dict) or token not in current:
                raise KeyError(path)
            current = current[token]
    return current


def constraints_hold(root: dict[str, Any], constraints: Iterable[Constraint]) -> bool:
    for constraint in constraints:
        left = _path_value(root, constraint.left_path)
        right = (
            _path_value(root, constraint.right_path) if constraint.right_path is not None else constraint.right_value
        )
        if constraint.op in {"<", "<=", ">", ">="}:
            if isinstance(left, bool) or isinstance(right, bool):
                raise ValueError(f"constraint '{constraint.left_path}' requires numeric operands")
            try:
                left = float(left)
                right = float(right)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"constraint '{constraint.left_path}' requires numeric operands") from exc
            if not math.isfinite(left) or not math.isfinite(right):
                return False
        if not _COMPARATORS[constraint.op](left, right):
            return False
    return True


def stable_seed(master_seed: int, *parts: Any) -> int:
    """Return a portable 64-bit seed derived from declared logical identity."""

    payload = "|".join(["oel.od_campaign.v1", str(int(master_seed)), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big", signed=False)


def _draw_bundle(bundle: Bundle, rng: np.random.Generator) -> BundleOption:
    weights = np.asarray([option.weight for option in bundle.options], dtype=float)
    if np.any(weights < 0.0) or not np.any(weights > 0.0):
        raise ValueError(f"bundle '{bundle.name}' has no positive option weight")
    probability = weights / weights.sum()
    return bundle.options[int(rng.choice(len(bundle.options), p=probability))]


def draw_monte_carlo_case(
    base_settings: dict[str, Any],
    variations: list[Variation],
    bundles: list[Bundle],
    correlated_normals: list[dict[str, Any]],
    constraints: list[Constraint],
    *,
    master_seed: int,
    case_index: int,
    attempt: int = 0,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], int]:
    """Generate one MC case, retrying only the declared constraint envelope."""

    seed = stable_seed(master_seed, "mc", case_index, attempt)
    rng = np.random.default_rng(seed)
    settings = copy.deepcopy(base_settings)
    sampled: dict[str, Any] = {}
    labels: dict[str, str] = {}
    for variation in variations:
        value = sample_monte_carlo_variation(variation, rng)
        set_parameter_path_value(settings, variation.parameter_path, value)
        sampled[variation.parameter_path] = copy.deepcopy(value)
    for group in correlated_normals:
        paths = [str(path) for path in group["parameter_paths"]]
        means = np.asarray(group["means"], dtype=float)
        stds = np.asarray(group["stds"], dtype=float)
        correlation = np.asarray(group["correlation"], dtype=float)
        transform = np.linalg.cholesky(correlation)
        draws = means + stds * (transform @ rng.normal(size=len(paths)))
        for path, value in zip(paths, draws, strict=True):
            scalar = float(value)
            set_parameter_path_value(settings, path, scalar)
            sampled[path] = scalar
    for bundle in bundles:
        option = _draw_bundle(bundle, rng)
        labels[bundle.name] = option.label
        for path, value in option.values.items():
            set_parameter_path_value(settings, str(path), copy.deepcopy(value), allow_input_file=True)
            sampled[str(path)] = copy.deepcopy(value)
    if constraints and not constraints_hold(settings, constraints):
        raise ValueError("sampled case does not satisfy declared constraints")
    return settings, sampled, labels, seed


def lhs_value(parameter: dict[str, Any], unit_sample: float, *, field: str) -> float:
    unit = float(np.clip(float(unit_sample), 1.0e-12, 1.0 - 1.0e-12))
    distribution = str(parameter.get("distribution", "uniform") or "uniform").strip().lower()
    if distribution == "uniform":
        low = _finite_number(parameter.get("low"), f"{field}.low")
        high = _finite_number(parameter.get("high"), f"{field}.high")
        if high < low:
            raise ValueError(f"{field}.high must be >= low")
        return float(low + unit * (high - low))
    if distribution == "normal":
        mean = _finite_number(parameter.get("mean"), f"{field}.mean")
        std = _finite_number(parameter.get("std"), f"{field}.std")
        if std <= 0.0:
            raise ValueError(f"{field}.std must be > 0")
        return float(NormalDist(mu=mean, sigma=std).inv_cdf(unit))
    raise ValueError(f"{field}.distribution must be uniform or normal")


def validate_master_seed(value: Any, *, field: str = "master_seed") -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field} must be an explicit integer")
    return int(value)


def set_values(settings: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(settings)
    for path, value in values.items():
        set_parameter_path_value(result, str(path), copy.deepcopy(value), allow_input_file=True)
    return result


__all__ = [
    "Bundle",
    "BundleOption",
    "Constraint",
    "Variation",
    "constraints_hold",
    "draw_monte_carlo_case",
    "lhs_value",
    "parse_bundles",
    "parse_constraints",
    "parse_variations",
    "set_values",
    "stable_seed",
    "validate_master_seed",
]
