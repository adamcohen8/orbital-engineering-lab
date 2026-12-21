"""Draw-mixture likelihoods for held-out orbital observations.

This module is deliberately a scoring adapter.  It does not choose a model,
fit a trajectory, or apply an adequacy threshold.  Each draw is scored with
the maintained U2 joint-uncertainty owner and the resulting draw likelihoods
are combined into a weighted posterior-predictive mixture.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sim.estimation.uncertainty_propagation import score_uncertainty_prediction

from .prediction import gaussian_log_terms

SCHEMA = "oel.orbint.comparison_likelihood.v1"


def _json_value(value: Any) -> Any:
    """Return a JSON-safe value while rejecting non-finite numbers."""

    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return _json_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("likelihood packets cannot contain non-finite values")
    return value


def _digest(value: Any) -> str:
    payload = json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _finite_array(value: Any, name: str, *, dimensions: int | None = None) -> np.ndarray:
    """Convert an input to a finite float array, rejecting boolean arrays."""

    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a numeric array")
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if array.dtype.kind == "b":
        raise ValueError(f"{name} must contain numeric values")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if dimensions is not None and array.ndim != dimensions:
        raise ValueError(f"{name} must have {dimensions} dimensions")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _validate_ids(sample_ids: Sequence[Any], dimension: int, arc_id: str) -> tuple[str, ...]:
    if isinstance(sample_ids, (str, bytes)) or not isinstance(sample_ids, (Sequence, np.ndarray)):
        raise ValueError("sample_ids must be a sequence of unique nonempty strings")
    ids = tuple(sample_ids)
    if len(ids) != dimension or any(not isinstance(value, str) or not value.strip() for value in ids):
        raise ValueError("sample_ids must match the observation dimension")
    if len(set(ids)) != len(ids):
        raise ValueError("sample_ids must be unique")
    if not isinstance(arc_id, str) or not arc_id.strip():
        raise ValueError("arc_id must be a nonempty string")
    return ids


def _periods(value: Sequence[Any] | None, dimension: int) -> tuple[float | None, ...]:
    if value is None:
        return (None,) * dimension
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)) or len(value) != dimension:
        raise ValueError("periods must be a sequence matching the observation dimension")
    result: list[float | None] = []
    for item in value:
        if item is None:
            result.append(None)
            continue
        if isinstance(item, (bool, np.bool_)):
            raise ValueError("periods must be positive finite numbers or None")
        try:
            period = float(item)
        except (TypeError, ValueError) as exc:
            raise ValueError("periods must be positive finite numbers or None") from exc
        if not math.isfinite(period) or period <= 0.0:
            raise ValueError("periods must be positive finite numbers or None")
        result.append(period)
    return tuple(result)


def _wrapped_residual(observed: np.ndarray, prediction: np.ndarray, periods: tuple[float | None, ...]) -> np.ndarray:
    residual = observed - prediction
    for index, period in enumerate(periods):
        if period is not None:
            # Use the symmetric principal interval [-period/2, period/2).
            residual[index] = (residual[index] + 0.5 * period) % period - 0.5 * period
    return residual


def _logsumexp(values: np.ndarray) -> float:
    largest = float(np.max(values))
    if not math.isfinite(largest):
        raise ValueError("likelihood terms must be finite")
    total = float(np.sum(np.exp(values - largest)))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("likelihood mixture underflowed")
    return largest + math.log(total)


def _validate_result(result: Mapping[str, Any], name: str) -> tuple[list[Mapping[str, Any]], np.ndarray, float]:
    if not isinstance(result, Mapping) or result.get("schema") != SCHEMA:
        raise ValueError(f"{name} is not a comparison-likelihood packet")
    draws = result.get("draws")
    if not isinstance(draws, list) or not draws:
        raise ValueError(f"{name} must contain at least one draw")
    weights = []
    logs = []
    for index, draw in enumerate(draws):
        if not isinstance(draw, Mapping):
            raise ValueError(f"{name} draw {index} is invalid")
        weight = draw.get("weight")
        log_likelihood = draw.get("log_score", draw.get("log_likelihood"))
        if isinstance(weight, (bool, np.bool_)) or isinstance(log_likelihood, (bool, np.bool_)):
            raise ValueError(f"{name} draw values must be numeric")
        try:
            weight = float(weight)
            log_likelihood = float(log_likelihood)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} draw values must be numeric") from exc
        if not math.isfinite(weight) or weight <= 0.0 or not math.isfinite(log_likelihood):
            raise ValueError(f"{name} draw values must be finite and positive where required")
        weights.append(weight)
        logs.append(log_likelihood)
    arc_id = result.get("arc_id")
    if not isinstance(arc_id, str) or not arc_id.strip():
        raise ValueError(f"{name} has no arc identity")
    return draws, np.asarray(weights, dtype=float), float(result.get("log_score"))


def score_draws(
    observed: Sequence[float],
    predictions: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]],
    weights: Sequence[float],
    periods: Sequence[float | None] | None,
    *,
    sample_ids: Sequence[str],
    arc_id: str,
) -> dict[str, Any]:
    """Score a weighted set of joint predictive draws.

    ``predictions[i]`` and ``covariances[i]`` belong to one shared draw.  The
    returned ``log_score`` is the log of the normalized weighted Gaussian
    mixture density.  ``weight`` is the normalized prior draw weight and
    ``posterior_contribution`` is its normalized contribution after observing
    the residual.  The U2 scorer supplies the correlated Mahalanobis result.
    """

    measured = _finite_array(observed, "observed", dimensions=1)
    predicted = _finite_array(predictions, "predictions", dimensions=2)
    covariance = _finite_array(covariances, "covariances", dimensions=3)
    raw_weights = _finite_array(weights, "weights", dimensions=1)
    count, dimension = predicted.shape
    if count < 1 or dimension < 1:
        raise ValueError("predictions must contain at least one nonempty draw")
    if measured.shape != (dimension,):
        raise ValueError("observed must match the prediction dimension")
    if covariance.shape != (count, dimension, dimension):
        raise ValueError("covariances must contain one square matrix per prediction")
    if raw_weights.shape != (count,) or np.any(raw_weights <= 0.0):
        raise ValueError("weights must be finite and strictly positive")
    # Normalize in log space so a valid but very large importance weight does
    # not overflow before the mixture is formed.
    log_raw_weights = np.log(raw_weights)
    normalized_log_weights = log_raw_weights - _logsumexp(log_raw_weights)
    normalized = np.exp(normalized_log_weights)
    ids = _validate_ids(sample_ids, dimension, arc_id)
    wrapped_periods = _periods(periods, dimension)

    draws: list[dict[str, Any]] = []
    log_terms = np.empty(count, dtype=float)
    for index in range(count):
        residual = _wrapped_residual(measured, predicted[index], wrapped_periods)
        # This call owns covariance validation and the correlated joint NIS.
        diagnostic = score_uncertainty_prediction(
            residual,
            covariance[index],
            sample_ids=ids,
            arc_id=arc_id,
        )
        log_likelihood, logdet = gaussian_log_terms(diagnostic["joint_nis"], covariance[index])
        log_terms[index] = normalized_log_weights[index] + log_likelihood
        draws.append(
            {
                "index": index,
                "residuals": residual.tolist(),
                "mahalanobis_sq": float(diagnostic["joint_nis"]),
                "log_determinant": float(logdet),
                "log_score": float(log_likelihood),
                "log_likelihood": float(log_likelihood),
                "raw_weight": float(raw_weights[index]),
                "weight": float(normalized[index]),
                "posterior_contribution": None,
                "u2": diagnostic,
            }
        )

    log_score = _logsumexp(log_terms)
    posterior = np.exp(log_terms - np.max(log_terms))
    posterior /= posterior.sum()
    if not np.all(np.isfinite(posterior)) or not math.isclose(
        float(np.sum(posterior)), 1.0, rel_tol=0.0, abs_tol=1e-10
    ):
        raise ValueError("nonfinite posterior draw contributions")
    for draw, contribution in zip(draws, posterior, strict=True):
        draw["posterior_contribution"] = float(contribution)
        # A descriptive alias keeps packets easy to consume without changing
        # the distinction between prior and posterior weights.
        draw["normalized_posterior_contribution"] = float(contribution)
    posterior_ess = float(1.0 / np.sum(np.square(posterior)))
    prior_ess = float(1.0 / np.sum(np.square(normalized)))
    result: dict[str, Any] = {
        "schema": SCHEMA,
        "arc_id": arc_id,
        "sample_ids": list(ids),
        "periods": list(wrapped_periods),
        "dimension": dimension,
        "draw_count": count,
        "log_score": float(log_score),
        "draws": draws,
        "effective_sample_size": posterior_ess,
        "posterior_effective_sample_size": posterior_ess,
        "prior_effective_sample_size": prior_ess,
        "score_type": "normalized_weighted_joint_gaussian_mixture",
    }
    result["sha256"] = _digest(result)
    return result


def paired_margin_error(first: Mapping[str, Any], second: Mapping[str, Any]) -> float:
    """Estimate Monte Carlo standard error of a paired log-score margin.

    The same independently sampled draw index must appear in both packets.
    The calculation uses a delta-method influence estimate for the two
    weighted mixture means, so common draw variation cancels.  It reports a
    numerical sampling error only and makes no decision about a threshold.
    """

    first_draws, first_weights, first_log_score = _validate_result(first, "first")
    second_draws, second_weights, second_log_score = _validate_result(second, "second")
    if len(first_draws) != len(second_draws):
        raise ValueError("paired packets must contain the same number of draws")
    if first.get("arc_id") != second.get("arc_id") or first.get("sample_ids") != second.get("sample_ids"):
        raise ValueError("paired packets must share the arc and observation identities")
    if not np.allclose(first_weights, second_weights, rtol=0.0, atol=1e-12):
        raise ValueError("paired packets must use the same draw weights")
    del first_log_score, second_log_score
    try:
        first_posterior = np.asarray([float(draw["posterior_contribution"]) for draw in first_draws], dtype=float)
        second_posterior = np.asarray([float(draw["posterior_contribution"]) for draw in second_draws], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("paired packets must retain posterior draw contributions") from exc
    if (
        not np.all(np.isfinite(first_posterior))
        or not np.all(np.isfinite(second_posterior))
        or np.any(first_posterior < 0.0)
        or np.any(second_posterior < 0.0)
        or not np.isclose(np.sum(first_posterior), 1.0, rtol=0.0, atol=1.0e-10)
        or not np.isclose(np.sum(second_posterior), 1.0, rtol=0.0, atol=1.0e-10)
    ):
        raise ValueError("paired packets must contain normalized posterior contributions")
    # The posterior contributions are the delta-method influence terms for
    # each mixture mean.  The finite-sample correction estimates the variance
    # of the paired mean from n iid draws.
    influence = first_posterior - second_posterior
    error = (
        float(np.sqrt(np.sum(np.square(influence))) * math.sqrt(len(influence) / (len(influence) - 1)))
        if len(influence) > 1
        else 0.0
    )
    if not math.isfinite(error):
        raise ValueError("paired margin uncertainty is nonfinite")
    return error


__all__ = ["SCHEMA", "paired_margin_error", "score_draws"]
