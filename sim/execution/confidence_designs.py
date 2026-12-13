"""Translate named uncertainty inputs to OEL owners without implementing a sampler."""

from __future__ import annotations

import math
from copy import deepcopy
from itertools import product
from typing import Any

import numpy as np

from sim.analysis.confidence_uncertainty import compile_uncertainty
from sim.analysis.engineering_margins import canonical_unit, inferred_units
from sim.analysis.orbit_lifetime import OrbitLifetimeComparisonProblem
from sim.analysis.study_lifecycle import _clone, _semantic_sha256
from sim.config.scenario.analysis import (
    _parse_analysis_monte_carlo_section,
    _parse_covariance_object_section,
    _parse_mc_correlated_normal,
    _parse_sensitivity_section,
)
from sim.execution.monte_carlo_preparation import _parameter_value
from sim.execution.parameter_paths import (
    set_parameter_path_value,
    validate_parameter_path_claims,
    validate_parameter_path_exists,
)

Record = dict[str, Any]
_COMMON = {
    "id",
    "parameter_path",
    "nominal",
    "source",
    "units",
    "distribution",
    "scope",
    "uncertainty_type",
    "validity",
    "owner",
}
_PARAMS = {
    "uniform": {"low", "high"},
    "bounds": {"low", "high"},
    "normal": {"std"},
    "truncated_normal": {"low", "high", "std"},
}


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite number.")
    return value


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty label.")
    return value.strip()


def _inputs(base: Record, inputs: list[Record]) -> list[Record]:
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("Declare at least one input.")
    out = []
    for raw in inputs:
        if not isinstance(raw, dict):
            raise ValueError("Expected an uncertainty mapping.")
        mode = _text(raw.get("distribution"))
        if mode not in _PARAMS or set(raw) - (_COMMON | _PARAMS[mode]):
            raise ValueError("Unsupported uncertainty mapping.")
        item = _clone(raw)
        item["distribution"] = mode
        path = _text(item.get("parameter_path"))
        try:
            aliases = validate_parameter_path_exists(base, path)
            canonical = aliases[0]
        except KeyError as exc:
            raise ValueError(f"Unknown input path {path}") from exc
        item["parameter_path"] = canonical
        item["id"] = _text(item.get("id"))
        item["source"] = _text(item.get("source"))
        item["owner"] = _text(item.get("owner", canonical.rsplit(".", 1)[0]))
        item["validity"] = _text(item.get("validity", "declared scenario only"))
        item["scope"] = item.get("scope", "trial")
        if item["scope"] not in ("trial", "vehicle"):
            raise ValueError("Only offsets fixed for a whole trial or vehicle are supported.")
        nature = "epistemic" if mode == "bounds" else "aleatory"
        if item.setdefault("uncertainty_type", nature) != nature:
            raise ValueError("A bound carries no probability and a draw requires an aleatory input.")
        nominal = _number(item.get("nominal"))
        if any(nominal != _number(_parameter_value(base, alias)) for alias in aliases):
            raise ValueError("Nominal input differs from the scenario.")
        field = canonical.split(".")[-1].split("[")[0]
        units = _text(item.get("units"))
        expected = {"initial_soc": "fraction", "infrared_emissivity": "fraction", "drag_coefficient": "unitless"}.get(
            field, inferred_units(field)
        )
        if not expected or canonical_unit(units) != expected:
            raise ValueError(f"Unknown or incompatible units for {canonical}")
        item["units"] = expected
        if "std" in _PARAMS[mode] and _number(item.get("std")) <= 0:
            raise ValueError("Positive std required.")
        if "low" in _PARAMS[mode]:
            low, high = _number(item.get("low")), _number(item.get("high"))
            if not (low < high and low <= nominal <= high and math.isfinite(high - low)):
                raise ValueError("Invalid input support.")
            if expected == "fraction" and not 0 <= low < high <= 1:
                raise ValueError("Fraction outside [0,1].")
        elif expected == "fraction":
            raise ValueError("Fractions require bounded support.")
        out.append(item)
    if len({i["id"] for i in out}) != len(out):
        raise ValueError("Duplicate input ID.")
    validate_parameter_path_claims(base, [(i["id"], i["parameter_path"], False) for i in out])
    return out


def _groups(items, groups):
    by_id = {i["id"]: i for i in items}
    used, names = set(), set()
    result = []
    for g in groups:
        if not isinstance(g, dict) or set(g) != {"name", "ids", "correlation"} or not isinstance(g["ids"], list):
            raise ValueError("Expected a named correlation with ordered input IDs.")
        name = _text(g["name"])
        ids = [_text(i) for i in g["ids"]]
        if (
            len(set(ids)) != len(ids)
            or name in names
            or any(i in used or i not in by_id or by_id[i]["distribution"] != "normal" for i in ids)
        ):
            raise ValueError("Only disjoint normal inputs can share a correlation.")
        members = [by_id[i] for i in ids]
        if len({i["scope"] for i in members}) != 1:
            raise ValueError("Incompatible correlation scopes.")
        raw = dict(
            name=name,
            parameter_paths=[i["parameter_path"] for i in members],
            means=[i["nominal"] for i in members],
            stds=[i["std"] for i in members],
            correlation=g["correlation"],
        )
        _parse_mc_correlated_normal(raw)
        result.append(raw)
        names.add(name)
        used.update(ids)
    return result, used


def _packet(kind, base, items, payload):
    record = dict(
        schema_version="oel.confidence.design.v1",
        kind=kind,
        base_sha256=_semantic_sha256(base),
        inputs=items,
        **payload,
    )
    return _clone(record | {"design_sha256": _semantic_sha256(record)})


def monte_carlo_design(base, inputs, *, settings, groups=()):
    """Keep legacy option ordering, paired seeds, linked bundles and path checks."""
    items = _inputs(base, inputs)
    correlations, used = _groups(items, groups)
    if not isinstance(settings, dict) or set(settings) & {"variations", "correlated_normals"}:
        raise ValueError("Declare variations and correlations only through the shared inputs.")
    variations = []
    for item in items:
        mode = item["distribution"]
        if item["id"] in used:
            continue
        if mode == "bounds":
            raise ValueError("Bounds do not define probabilities.")
        if mode == "uniform":
            uniform = {
                k: item[k]
                for k in ("id", "parameter_path", "distribution", "nominal", "low", "high", "units", "source")
            }
            variations.extend(compile_uncertainty(base, [uniform]))
        else:
            variations.append(
                dict(
                    parameter_path=item["parameter_path"],
                    mode=mode,
                    mean=item["nominal"],
                    **{k: item[k] for k in _PARAMS[mode]},
                )
            )
    mc = dict(**settings, variations=variations, correlated_normals=correlations)
    validated = _parse_analysis_monte_carlo_section(mc)
    if validated.base_seed < 0 or validated.iterations <= 0:
        raise ValueError("Expected positive iterations and a nonnegative seed.")
    for constraint in validated.constraints:
        validate_parameter_path_exists(base, constraint.left_path)
        if constraint.right_path is not None:
            validate_parameter_path_exists(base, constraint.right_path)
    claims = [(i["id"], i["parameter_path"], False) for i in items]
    for bundle in validated.bundles:
        claims.extend((bundle.name, path, True) for path in bundle.options[0].values)
    validate_parameter_path_claims(base, claims)
    return _packet(
        "monte_carlo", base, items, dict(analysis=dict(enabled=True, study_type="monte_carlo", monte_carlo=mc))
    )


def sensitivity_design(base, inputs, *, method="one_at_a_time", samples=0, seed=0):
    items = _inputs(base, inputs)
    if method not in ("lhs", "one_at_a_time", "two_parameter_grid"):
        raise ValueError("Unsupported sensitivity method.")
    if method == "two_parameter_grid" and len(items) != 2:
        raise ValueError("Grid requires exactly two inputs.")
    if method == "lhs" and (type(samples) is not int or samples <= 0 or type(seed) is not int or seed < 0):
        raise ValueError("Latin hypercube requires a positive sample count and nonnegative seed.")
    if method != "lhs" and (samples or seed):
        raise ValueError("Only LHS accepts sample and seed settings.")
    parameters = []
    for item in items:
        mode = item["distribution"]
        row = dict(parameter_path=item["parameter_path"])
        if method == "lhs" and mode in ("uniform", "normal"):
            row.update(distribution=mode, **{k: item[k] for k in _PARAMS[mode]})
            if mode == "normal":
                row["mean"] = item["nominal"]
        elif method != "lhs" and mode in ("bounds", "uniform"):
            row["values"] = sorted({item["low"], item["nominal"], item["high"]})
        else:
            raise ValueError("Unsupported input distribution for sensitivity design.")
        parameters.append(row)
    section = dict(method=method, parameters=parameters, seed=seed, samples=samples)
    _parse_sensitivity_section(section)
    return _packet(
        "sensitivity",
        base,
        items,
        dict(
            analysis=dict(
                enabled=True, study_type="sensitivity", baseline={"mode": "run", "enabled": True}, sensitivity=section
            ),
            interaction=method == "two_parameter_grid",
        ),
    )


def covariance_design(base, inputs, *, object_id, epoch_jd_utc, frame="eci", groups=()):
    """Project one epoch's independent or jointly normal uncertainty to OEL ECI order."""
    if frame != "eci" or _number(epoch_jd_utc) != base["simulator"].get("initial_jd_utc"):
        raise ValueError("Covariance requires a matching explicit epoch and ECI frame.")
    items = _inputs(base, inputs)
    correlations, _ = _groups(items, groups)
    paths = [
        f"objects.{object_id}.initial_state.{name}[{k}]"
        for name in ("position_eci_km", "velocity_eci_km_s")
        for k in range(3)
    ]
    matrix = np.zeros((6, 6))
    for item in items:
        if item["parameter_path"] not in paths:
            raise ValueError("Expected one object's ECI position or velocity coordinates.")
        index = paths.index(item["parameter_path"])
        if item["distribution"] == "uniform" and math.isclose(
            item["nominal"], (item["low"] + item["high"]) / 2, rel_tol=0, abs_tol=1e-12
        ):
            matrix[index, index] = (item["high"] - item["low"]) ** 2 / 12
        elif item["distribution"] == "normal":
            matrix[index, index] = item["std"] ** 2
        else:
            raise ValueError("Covariance requires centered uniform or normal moments.")
    for group in correlations:
        idx = [paths.index(p) for p in group["parameter_paths"]]
        matrix[np.ix_(idx, idx)] = np.outer(group["stds"], group["stds"]) * group["correlation"]
    section = dict(frame=frame, matrix=matrix.tolist())
    _parse_covariance_object_section(section, "confidence.covariance")
    return _packet(
        "covariance",
        base,
        items,
        dict(
            epoch_jd_utc=epoch_jd_utc,
            coordinates=paths,
            units=["km"] * 3 + ["km/s"] * 3,
            groups=list(correlations),
            assumption="Local linear propagation about the nominal state. Unlisted coordinates are fixed.",
            analysis=dict(enabled=True, study_type="covariance", covariance=dict(objects={object_id: section})),
        ),
    )


def stress_design(base, inputs, *, budget=64):
    """Enumerate a bounded set of corners. Never turn a range into a probability."""
    items = _inputs(base, inputs)
    if type(budget) is not int or not 1 <= budget <= 4096 or 2 ** len(items) > budget:
        raise ValueError("Corner set exceeds declared budget.")
    if any(i["distribution"] not in ("uniform", "bounds") for i in items):
        raise ValueError("Explicit bounded support required.")
    cases = []
    for choices in product(("low", "high"), repeat=len(items)):
        values = {i["parameter_path"]: i[k] for i, k in zip(items, choices, strict=True)}
        cases.append(dict(case_id="-".join(choices), values=values))
    return _packet("stress", base, items, dict(cases=cases, scope="listed corners only"))


def stress_cases(base, design):
    """Rebuild the recorded design before applying fixed values, including scheduled loads."""
    validated = stress_design(base, design["inputs"], budget=4096)
    if _semantic_sha256(validated) != _semantic_sha256(design):
        raise ValueError("Stress design or base changed.")
    for case in validated["cases"]:
        config = deepcopy(base)
        for path, value in case["values"].items():
            set_parameter_path_value(config, path, value)
        yield case["case_id"], config


def lifetime_design(base, inputs, *, comparison_id, alternatives=(), budget=16):
    """Map fixed atmosphere parameters and named model alternatives to the lifetime owner."""
    stress = stress_design(base, inputs, budget=budget)
    if any(not i["parameter_path"].startswith("atmosphere.parameters.") for i in stress["inputs"]):
        raise ValueError("Lifetime comparisons may change only atmosphere assumptions.")
    cases = [dict(case_id=key, atmosphere=config["atmosphere"]) for key, config in stress_cases(base, stress)]
    cases.extend(alternatives)
    if len(cases) > budget:
        raise ValueError("Lifetime alternatives exceed budget.")
    problem = OrbitLifetimeComparisonProblem.from_mapping(
        dict(
            schema_version="oel.orbit_lifetime_comparison_problem.v1",
            base_problem=base,
            comparison_id=comparison_id,
            cases=cases,
        )
    )
    return _packet(
        "lifetime",
        base,
        stress["inputs"],
        dict(
            problem=problem.to_dict(),
            scope="Fixed for the entire modeled history. No probability or interpolated drift.",
        ),
    )
