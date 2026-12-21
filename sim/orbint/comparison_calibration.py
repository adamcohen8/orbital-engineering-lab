"""Calibrate native-observation comparison gates on independent arcs.

This module owns the small amount of calibration needed before an ORBINT
comparison can interpret a likelihood margin.  It deliberately does not fit a
trajectory or choose a model.  Every input arc is scored by the maintained U2
correlated-innovation owner, while the paired, symmetric displaced forecasts
provide a control for whether the score can separate a known alternative.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.covariance import validate_covariance

from .comparison_likelihood import score_draws
from .delivery import _open, _seal

SCHEMA = "oel.orbint.comparison_calibration.v1"
MINIMUM_UNITS = 20


def _finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("calibration evidence cannot contain non-finite values")
    return value


def _vector(value: Any, dimension: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != (dimension,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite vector of dimension {dimension}")
    return result


def _arc_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("each calibration case requires a nonempty arc_id")
    return value.strip()


def _sample_ids(value: Any, dimension: int) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("sample_ids must be a sequence")
    result = [str(item).strip() for item in value]
    if len(result) != dimension or any(not item for item in result) or len(set(result)) != len(result):
        raise ValueError("sample_ids must uniquely identify every component")
    return result


def _controls(value: Any, dimension: int) -> list[dict[str, Any]]:
    """Normalize the required plus/minus displaced control pair."""

    if isinstance(value, Mapping):
        if set(value) != {"plus", "minus"}:
            raise ValueError("null_displacements must contain plus and minus")
        raw = [("plus", value["plus"]), ("minus", value["minus"])]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        raw = []
        for index, item in enumerate(value):
            if isinstance(item, Mapping):
                label = item.get("label", item.get("id", ("plus", "minus")[index]))
                displacement = item.get("displacement", item.get("vector"))
            else:
                label, displacement = ("plus", "minus")[index], item
            raw.append((label, displacement))
    else:
        raise ValueError("provide a paired plus/minus null displacement")
    labels = [str(label).strip() for label, _ in raw]
    if labels != ["plus", "minus"]:
        raise ValueError("null displacement labels must be plus and minus")
    plus = _vector(raw[0][1], dimension, "plus displacement")
    minus = _vector(raw[1][1], dimension, "minus displacement")
    if not np.allclose(minus, -plus, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("null displacements must be symmetric")
    if not np.any(plus):
        raise ValueError("null displacements must separate a control")
    return [
        {"label": "plus", "displacement": plus.tolist()},
        {"label": "minus", "displacement": minus.tolist()},
    ]


def _case(case: Mapping[str, Any], index: int, dimension: int | None):
    if not isinstance(case, Mapping):
        raise ValueError(f"calibration case {index} must be a mapping")
    arc = _arc_id(case.get("arc_id", case.get("unit_id")))
    residual = np.asarray(case.get("residual"), dtype=float)
    if residual.ndim != 1 or residual.size == 0 or not np.all(np.isfinite(residual)):
        raise ValueError(f"calibration case {arc!r} residual must be a finite vector")
    d = int(residual.size)
    if dimension is not None and d != dimension:
        raise ValueError("all calibration cases must have one common dimension")
    covariance = np.asarray(case.get("covariance"), dtype=float)
    try:
        validate_covariance(covariance, d, name=f"calibration covariance for {arc}")
    except ValueError as exc:
        raise ValueError(f"calibration covariance for {arc} must be positive definite") from exc
    # score_uncertainty_prediction additionally requires a positive-definite
    # matrix because it whitens the complete block.
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"calibration covariance for {arc} must be positive definite") from exc
    samples = _sample_ids(case.get("sample_ids"), d)
    provenance = case.get("provenance")
    if not isinstance(provenance, Mapping) or not provenance:
        raise ValueError(f"calibration case {arc!r} requires provenance")
    if provenance.get("independent") is not True:
        raise ValueError(f"calibration case {arc!r} must explicitly declare independent=true")
    controls = _controls(case.get("null_displacements"), d)
    return arc, residual, covariance, samples, dict(provenance), controls


def _score(
    arc: str,
    observed: np.ndarray,
    prediction: np.ndarray,
    covariance: np.ndarray,
    samples: list[str],
) -> dict[str, Any]:
    """Score one frozen draw through the normalized U1/U2 comparison owner."""

    packet = score_draws(
        observed.tolist(),
        [prediction.tolist()],
        [covariance.tolist()],
        [1.0],
        [None] * len(observed),
        sample_ids=samples,
        arc_id=arc,
    )
    draw = packet["draws"][0]
    # U2's joint NIS divided by the dimension is the normalized per-component
    # diagnostic.  Retain it separately from the normalized Gaussian density.
    packet = dict(packet)
    packet["joint_nis"] = float(draw["mahalanobis_sq"])
    packet["nis_per_dof"] = float(draw["u2"]["nis_per_dof"])
    packet["max_nis_per_component"] = float(draw["u2"]["nis_per_dof"])
    packet["score_digest"] = packet["sha256"]
    return packet


def calibrate_comparison(cases: Sequence[Mapping[str, Any]], *, domain: Mapping[str, Any], quantile: float = 0.99):
    """Freeze comparison thresholds from independent, matched calibration arcs.

    A case's residual is the observation minus the reference prediction.  A
    displaced control changes the prediction by the supplied vector, so its
    innovation is ``residual - displacement``.  ``max_nis_per_component`` is
    the upper empirical quantile of normalized joint NIS per component.
    ``margin_nats`` is the upper quantile of the absolute score separation
    between the paired controls.  These are calibration gates and carry no
    probability claim beyond the supplied finite sample.
    """

    if not isinstance(domain, Mapping) or not domain:
        raise ValueError("domain must be a nonempty mapping")
    q = _finite(quantile, "quantile")
    if not 0.5 <= q < 1.0:
        raise ValueError("quantile must be at least 0.5 and below 1")
    if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence) or len(cases) < MINIMUM_UNITS:
        raise ValueError(f"at least {MINIMUM_UNITS} independent calibration cases are required")
    declared_dimension = domain.get("dimension")
    if declared_dimension is not None:
        if isinstance(declared_dimension, (bool, np.bool_)) or not isinstance(declared_dimension, (int, np.integer)):
            raise ValueError("domain dimension must be a positive integer")
        if int(declared_dimension) < 1:
            raise ValueError("domain dimension must be a positive integer")
        declared_dimension = int(declared_dimension)
    normalized = []
    dimension = declared_dimension
    ids: set[str] = set()
    for index, item in enumerate(cases):
        parsed = _case(item, index, dimension)
        arc = parsed[0]
        if arc in ids:
            raise ValueError(f"duplicate calibration arc_id: {arc}")
        ids.add(arc)
        dimension = dimension or int(parsed[1].size)
        normalized.append(parsed)

    baseline_rows, controls_rows = [], []
    max_components, margins = [], []
    for arc, residual, covariance, samples, provenance, controls in normalized:
        baseline = _score(arc, residual, np.zeros_like(residual), covariance, samples)
        control_scores = []
        for control in controls:
            displacement = np.asarray(control["displacement"], dtype=float)
            scored = _score(arc, residual, displacement, covariance, samples)
            control_scores.append(
                {
                    "label": control["label"],
                    "log_score": scored["log_score"],
                    "joint_nis": scored["joint_nis"],
                    "max_nis_per_component": scored["max_nis_per_component"],
                    "score_digest": scored["score_digest"],
                }
            )
        # The two controls are equally weighted null alternatives.  Their
        # score separation is the calibration quantity.  A reference-vs-null
        # margin is retained as descriptive evidence and is never used as the
        # gate because it can be negative when noise favors one null.
        margin = float(abs(control_scores[0]["log_score"] - control_scores[1]["log_score"]))
        reference_margin = float(baseline["log_score"] - max(item["log_score"] for item in control_scores))
        max_components.append(baseline["max_nis_per_component"])
        margins.append(margin)
        baseline_rows.append(
            {
                "arc_id": arc,
                "provenance": _json_value(provenance),
                "score": {
                    "joint_nis": baseline["joint_nis"],
                    "nis_per_dof": baseline["nis_per_dof"],
                    "max_nis_per_component": baseline["max_nis_per_component"],
                    "score_digest": baseline["score_digest"],
                },
            }
        )
        controls_rows.append(
            {
                "arc_id": arc,
                "controls": control_scores,
                "margin_nats": margin,
                "reference_minus_best_control_nats": reference_margin,
            }
        )

    max_threshold = float(np.quantile(max_components, q, method="linear"))
    margin_threshold = float(np.quantile(margins, q, method="linear"))
    data = {
        "schema": SCHEMA,
        "domain": _json_value(copy.deepcopy(dict(domain))),
        "domain_sha256": canonical_digest(_json_value(dict(domain))),
        "dimension": dimension,
        "quantile": q,
        "unit_ids": sorted(ids),
        "max_nis_per_component": max_threshold,
        "margin_nats": margin_threshold,
        "calibration": {
            "unit_count": len(normalized),
            "independent": True,
            "tail_probability": 1.0 - q,
            "max_nis_per_component_values": [float(value) for value in max_components],
            "margin_nats_values": [float(value) for value in margins],
            "max_nis_per_component_quantile": max_threshold,
            "margin_nats_quantile": margin_threshold,
            "paired_controls": controls_rows,
            "matched_reference": baseline_rows,
            "claim": "finite_sample_calibration_gate",
        },
        "purpose": "comparison_threshold_calibration",
    }
    return _seal(data)


def read_calibration(
    packet: Mapping[str, Any], *, expected_sha256: str, domain: Mapping[str, Any], arc_id: str
) -> dict[str, Any]:
    """Read a calibration packet while keeping the evaluated arc out-of-sample."""

    if not isinstance(expected_sha256, str) or not expected_sha256:
        raise ValueError("expected_sha256 is required")
    if not isinstance(domain, Mapping) or not domain:
        raise ValueError("domain must be a nonempty mapping")
    arc = _arc_id(arc_id)
    data = _open(packet, SCHEMA, expected_sha256)
    if canonical_digest(_json_value(dict(domain))) != data.get("domain_sha256"):
        raise ValueError("calibration domain mismatch")
    if arc in data["unit_ids"]:
        raise ValueError("evaluation arc must be disjoint from calibration units")
    if not data["calibration"].get("independent") or data["calibration"].get("unit_count") < MINIMUM_UNITS:
        raise ValueError("calibration packet does not contain the required independent units")
    return data


def synthetic_calibration(
    domain: Mapping[str, Any], covariance: Sequence[Sequence[float]] | np.ndarray, *, seed: int, count: int = 128
):
    """Generate a deterministic development-only calibration fixture."""

    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be an integer")
    if not isinstance(domain, Mapping) or not domain:
        raise ValueError("domain must be a nonempty mapping")
    cov = np.asarray(covariance, dtype=float)
    if cov.ndim != 2 or cov.shape[0] == 0 or cov.shape[1] != cov.shape[0]:
        raise ValueError("covariance must be a nonempty square matrix")
    validate_covariance(cov, cov.shape[0], name="synthetic covariance")
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("synthetic covariance must be positive definite") from exc
    if domain.get("dimension") != cov.shape[0]:
        raise ValueError("domain dimension must match covariance")
    if type(count) is not int or count < MINIMUM_UNITS:
        raise ValueError(f"count must be at least {MINIMUM_UNITS}")
    rng = np.random.default_rng(int(seed))
    # A one-sigma Mahalanobis displacement is a useful finite control.  The
    # Cholesky factor maps a unit vector into the native covariance geometry,
    # so this remains unit-scaled under correlated and non-dimensional inputs.
    displacement = (np.linalg.cholesky(cov) @ (np.ones(cov.shape[0]) / np.sqrt(cov.shape[0]))).tolist()
    cases = []
    for index in range(count):
        residual = rng.multivariate_normal(np.zeros(cov.shape[0]), cov)
        cases.append(
            {
                "arc_id": f"synthetic-cal-{index:04d}",
                "residual": residual.tolist(),
                "covariance": cov.tolist(),
                "sample_ids": [f"component-{j}" for j in range(cov.shape[0])],
                "null_displacements": {"plus": displacement, "minus": (-np.asarray(displacement)).tolist()},
                "provenance": {
                    "source": "seeded_synthetic_gaussian",
                    "independent": True,
                    "seed": int(seed),
                    "draw_index": index,
                },
            }
        )
    packet = calibrate_comparison(cases, domain=domain)
    packet["data"]["purpose"] = "development_only_synthetic_calibration"
    packet["data"]["synthetic"] = {"seed": int(seed), "count": count, "covariance": cov.tolist()}
    packet["sha256"] = canonical_digest(packet["data"])
    return packet


__all__ = ["SCHEMA", "MINIMUM_UNITS", "calibrate_comparison", "read_calibration", "synthetic_calibration"]
