"""Horizon-by-horizon diagnostics for frozen native forecasts.

The comparison issuer owns the forecast receipt and the observation archive.
This module is intentionally a read-only consumer of those two products.  It
does not refit a state, fill an unavailable observation, or create another
prediction.  A horizon is merely a named, non-overlapping view of the rows
that were already accepted by :mod:`sim.orbint.comparison`.

``horizon_diagnostics`` keeps the native coordinate for every component while
using the U2 joint likelihood owner for the score.  That distinction matters:
the residual table is useful to an engineer, but a collection of marginal
residuals must not replace the correlated score used for ranking hypotheses.

``aggregate_histories`` has a deliberately small contract for cross-case
uncertainty.  Each record contains one paired score margin for one history;
repeated records with the same ``history_id`` are averaged within that history
before a bootstrap over histories is formed.  Consequently repeated forecasts
from one history cannot masquerade as independent histories.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest

from .comparison_contract import ISSUE, OBSERVATIONS, digest, observation_packet, schedule, text
from .comparison_likelihood import paired_margin_error, score_draws
from .delivery import _open

SCHEMA = "oel.orbint.forecast_diagnostics.v1"
HISTORY_SCHEMA = "oel.orbint.history_aggregate.v1"
_INTERVAL_LEVEL = 0.95
_NORMAL_QUANTILE_95 = 1.959963984540054
_BOOTSTRAP_REPLICATES = 4000


def _finite(value: Any, field: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def _json_value(value: Any) -> Any:
    """Convert common numeric containers into finite JSON values."""

    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return _json_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("diagnostic packets cannot contain non-finite numbers")
    return value


def _normalise_weights(draws: Sequence[Mapping[str, Any]]) -> list[float]:
    raw = [_finite(draw["weight"], "draw weight") for draw in draws]
    if not raw or any(value <= 0.0 for value in raw):
        raise ValueError("draw weights must be positive")
    total = math.fsum(raw)
    return [value / total for value in raw]


def _wrapped_delta(observed: float, predicted: float, period: float | None) -> float:
    residual = observed - predicted
    if period is not None:
        residual = (residual + 0.5 * period) % period - 0.5 * period
    return residual


def _normal_cdf(value: float, mean: float, sigma: float) -> float:
    if sigma <= 1.0e-15:
        return 1.0 if value >= mean else 0.0
    return 0.5 * (1.0 + math.erf((value - mean) / (sigma * math.sqrt(2.0))))


def _mixture_cdf(value: float, means: Sequence[float], sigmas: Sequence[float], weights: Sequence[float]) -> float:
    return float(
        math.fsum(
            weight * _normal_cdf(value, mean, sigma) for mean, sigma, weight in zip(means, sigmas, weights, strict=True)
        )
    )


def _mixture_quantile(
    probability: float, means: Sequence[float], sigmas: Sequence[float], weights: Sequence[float]
) -> float:
    """Invert a one-dimensional Gaussian-mixture CDF without sampling."""

    if not 0.0 < probability < 1.0:
        raise ValueError("mixture quantile probability must be between zero and one")
    scale = max(max(sigmas, default=0.0), 1.0e-12)
    lower = min(means, default=0.0) - 12.0 * scale
    upper = max(means, default=0.0) + 12.0 * scale
    while _mixture_cdf(lower, means, sigmas, weights) > probability:
        lower -= max(scale, upper - lower)
    while _mixture_cdf(upper, means, sigmas, weights) < probability:
        upper += max(scale, upper - lower)
    for _ in range(100):
        midpoint = 0.5 * (lower + upper)
        if _mixture_cdf(midpoint, means, sigmas, weights) < probability:
            lower = midpoint
        else:
            upper = midpoint
    return 0.5 * (lower + upper)


def _unwrap_mixture(
    means: Sequence[float], observed: float | None, period: float | None, weights: Sequence[float]
) -> tuple[list[float], float | None]:
    """Place a circular mixture on one local branch before CDF inversion."""

    if period is None:
        return list(means), observed
    angles = [2.0 * math.pi * value / period for value in means]
    x = math.fsum(weight * math.cos(angle) for weight, angle in zip(weights, angles, strict=True))
    y = math.fsum(weight * math.sin(angle) for weight, angle in zip(weights, angles, strict=True))
    center = means[0] if math.hypot(x, y) < 1.0e-12 else math.atan2(y, x) * period / (2.0 * math.pi)
    unwrapped = [center + _wrapped_delta(value, center, period) for value in means]
    unwrapped_observed = center + _wrapped_delta(observed, center, period) if observed is not None else None
    return unwrapped, unwrapped_observed


def _validate_horizons(horizons: Any, active: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(horizons, (str, bytes)) or not isinstance(horizons, Sequence):
        raise ValueError("horizons must be a sequence of horizon mappings")
    if not horizons:
        raise ValueError("horizons must not be empty")
    active_ids = {row["row_id"] for row in active}
    result: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_rows: set[str] = set()
    for horizon in horizons:
        if not isinstance(horizon, Mapping):
            raise ValueError("each horizon must be a mapping")
        required = {"id", "start_s", "end_s", "row_ids"}
        if not required <= set(horizon):
            raise ValueError("each horizon requires id, start_s, end_s and row_ids")
        identifier = text(horizon["id"])
        if identifier in seen_ids:
            raise ValueError("horizon IDs must be unique")
        start = _finite(horizon["start_s"], "horizon start_s")
        end = _finite(horizon["end_s"], "horizon end_s")
        if end < start:
            raise ValueError("horizon end_s must not precede start_s")
        row_ids = horizon["row_ids"]
        if isinstance(row_ids, (str, bytes)) or not isinstance(row_ids, Sequence):
            raise ValueError("horizon row_ids must be a sequence")
        ids = [text(row_id) for row_id in row_ids]
        if len(ids) != len(set(ids)):
            raise ValueError("horizon row_ids must be unique")
        unknown = sorted(set(ids) - active_ids)
        if unknown:
            raise ValueError(f"horizon contains unknown or inactive rows: {unknown}")
        rows = [next(row for row in active if row["row_id"] == row_id) for row_id in ids]
        outside = [row["row_id"] for row in rows if not start <= _finite(row["epoch_s"], "row epoch_s") <= end]
        if outside:
            raise ValueError(f"horizon rows fall outside its declared interval: {outside}")
        if seen_rows.intersection(ids):
            raise ValueError("horizons may not reuse observation rows")
        seen_rows.update(ids)
        seen_ids.add(identifier)
        result.append(dict(id=identifier, start_s=start, end_s=end, row_ids=ids))

    # An interval overlap would make a history-level total count the same
    # observation twice.  Adjacent closed intervals are allowed; they represent
    # two consecutive windows sharing a boundary but not a scheduled row.
    for index, left in enumerate(result):
        for right in result[index + 1 :]:
            if max(left["start_s"], right["start_s"]) < min(left["end_s"], right["end_s"]):
                raise ValueError(f"horizons overlap: {left['id']} and {right['id']}")
    return result


def _attempt_records(
    issue_data: Mapping[str, Any], plan: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    candidates = issue_data.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("issue receipt has no candidate records")
    draws = plan.get("draws")
    if not isinstance(draws, list) or not draws:
        raise ValueError("issue receipt has no draw design")
    draw_ids = [text(draw["id"]) for draw in draws]
    if len(draw_ids) != len(set(draw_ids)):
        raise ValueError("issue draw IDs must be unique")
    draw_weights = {
        identifier: _finite(draw["weight"], "draw weight") for identifier, draw in zip(draw_ids, draws, strict=True)
    }
    result: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise ValueError("issue candidate is invalid")
        identifier = text(candidate.get("id"))
        attempts = candidate.get("attempts")
        if not isinstance(attempts, list):
            raise ValueError("candidate attempts must be a list")
        by_draw: dict[str, Mapping[str, Any]] = {}
        for attempt in attempts:
            if not isinstance(attempt, Mapping):
                raise ValueError("candidate attempt is invalid")
            draw_id = text(attempt.get("id"))
            if draw_id not in draw_weights or draw_id in by_draw:
                raise ValueError("candidate has an unexpected or duplicate draw attempt")
            by_draw[draw_id] = attempt
        complete = [by_draw[draw_id] for draw_id in draw_ids if by_draw.get(draw_id, {}).get("status") == "complete"]
        result.append(
            dict(
                id=identifier,
                status=text(candidate.get("status")),
                attempts=by_draw,
                complete=complete,
                complete_draw_ids=[
                    draw_id for draw_id in draw_ids if by_draw.get(draw_id, {}).get("status") == "complete"
                ],
                planned_draw_ids=draw_ids,
            )
        )
    if len({candidate["id"] for candidate in result}) != len(result):
        raise ValueError("issue candidate IDs must be unique")
    return result, draw_weights


def _row_component(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "row_id": row["row_id"],
        "measurement_id": row["measurement_id"],
        "profile": row["profile"],
        "component": row["component"],
        "units": row["units"],
        "epoch_s": float(row["epoch_s"]),
    }


def _prediction_arrays(
    candidate: Mapping[str, Any], indices: Sequence[int], active: Sequence[Mapping[str, Any]]
) -> tuple[list[str], list[list[float]], list[list[list[float]]], list[float | None], list[Mapping[str, Any]]]:
    attempts = candidate["complete"]
    if not attempts:
        return [], [], [], [], []
    selected_ids: list[str] = []
    predictions: list[list[float]] = []
    covariances: list[list[list[float]]] = []
    periods: list[float | None] | None = None
    components: list[Mapping[str, Any]] | None = None
    for attempt in attempts:
        prediction = attempt.get("prediction")
        covariance = attempt.get("covariance")
        attempt_components = attempt.get("components")
        if (
            not isinstance(prediction, Sequence)
            or isinstance(prediction, (str, bytes))
            or len(prediction) != len(active)
        ):
            raise ValueError(f"candidate {candidate['id']} has an invalid native prediction")
        array = np.asarray(covariance, dtype=float)
        if array.shape != (len(active), len(active)) or not np.all(np.isfinite(array)):
            raise ValueError(f"candidate {candidate['id']} has an invalid native covariance")
        if not isinstance(attempt_components, list) or len(attempt_components) != len(active):
            raise ValueError(f"candidate {candidate['id']} has invalid native components")
        selected_ids.append(text(attempt["id"]))
        predictions.append([_finite(prediction[index], "native prediction") for index in indices])
        covariances.append(array[np.ix_(indices, indices)].tolist())
        current_periods: list[float | None] = []
        for component in (attempt_components[index] for index in indices):
            period = component.get("period")
            if period is not None:
                period = _finite(period, "component period")
                if period <= 0.0:
                    raise ValueError("component period must be positive")
            current_periods.append(period)
        if periods is None:
            periods = current_periods
            components = [attempt_components[index] for index in indices]
        elif current_periods != periods:
            raise ValueError("native component angle periods changed between draws")
    assert periods is not None and components is not None
    return selected_ids, predictions, covariances, periods, components


def _interval_row(
    row: Mapping[str, Any],
    period: float | None,
    observed: float | None,
    predictions: Sequence[float],
    covariances: Sequence[Sequence[Sequence[float]]],
    weights: Sequence[float],
) -> dict[str, Any]:
    widths: list[float] = []
    intervals: list[dict[str, float]] = []
    sigmas: list[float] = []
    for prediction, covariance in zip(predictions, covariances, strict=True):
        variance = _finite(covariance[0][0], "native variance")
        if variance < 0.0:
            raise ValueError("native covariance diagonal must be nonnegative")
        sigma = math.sqrt(variance)
        sigmas.append(sigma)
        width = 2.0 * _NORMAL_QUANTILE_95 * sigma
        widths.append(width)
        intervals.append(dict(lower=float(prediction - 0.5 * width), upper=float(prediction + 0.5 * width)))
    mixture_means, mixture_observed = _unwrap_mixture(predictions, observed, period, weights)
    lower = _mixture_quantile(0.5 * (1.0 - _INTERVAL_LEVEL), mixture_means, sigmas, weights)
    upper = _mixture_quantile(0.5 * (1.0 + _INTERVAL_LEVEL), mixture_means, sigmas, weights)
    mixture_cdf = (
        _mixture_cdf(mixture_observed, mixture_means, sigmas, weights) if mixture_observed is not None else None
    )
    mixture_coverage = (
        float(mixture_cdf is not None and lower <= mixture_observed <= upper) if mixture_observed is not None else None
    )
    result = _row_component(row)
    result.update(
        interval_level=_INTERVAL_LEVEL,
        intervals=intervals,
        mixture_interval=dict(lower=float(lower), upper=float(upper), cdf_at_observed=mixture_cdf),
        mixture_cdf_at_observed=mixture_cdf,
        sharpness=float(upper - lower),
        interval_width=float(upper - lower),
        draw_interval_width=float(math.fsum(weight * width for weight, width in zip(weights, widths, strict=True))),
        interval_coverage=mixture_coverage,
        interval_coverage_method="weighted_gaussian_mixture_cdf",
    )
    return result


def _residual_rows(
    rows: Sequence[Mapping[str, Any]],
    observed: Mapping[str, float],
    indices: Sequence[int],
    periods: Sequence[float | None],
    predictions: Sequence[Sequence[float]],
    covariances: Sequence[Sequence[Sequence[float]]],
    weights: Sequence[float],
    score: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], float | None, float | None]:
    score_draws_by_index = score.get("draws", []) if score else []
    by_row: list[dict[str, Any]] = []
    coverage_values: list[float] = []
    sharpness_values: list[float] = []
    for local, (row, period) in enumerate(zip((rows[index] for index in indices), periods, strict=True)):
        row_id = row["row_id"]
        measured = observed.get(row_id)
        residual_values = [
            _wrapped_delta(measured, prediction[local], period) if measured is not None else None
            for prediction in predictions
        ]
        # Keep covariance slicing explicit.  The nested form is easier to audit
        # than indexing a flattened matrix and is what score_draws receives.
        marginal_covariances = [[[covariance[local][local]]] for covariance in covariances]
        interval = _interval_row(
            row,
            period,
            measured,
            [prediction[local] for prediction in predictions],
            marginal_covariances,
            weights,
        )
        interval["residuals"] = residual_values
        interval["weighted_mean_residual"] = (
            float(
                math.fsum(
                    weight * value for weight, value in zip(weights, residual_values, strict=True) if value is not None
                )
            )
            if measured is not None
            else None
        )
        interval["weighted_mean_absolute_residual"] = (
            float(
                math.fsum(
                    weight * abs(value)
                    for weight, value in zip(weights, residual_values, strict=True)
                    if value is not None
                )
            )
            if measured is not None
            else None
        )
        if score_draws_by_index and measured is not None:
            # score_draws owns wrapping, so preserve its exact residual in the
            # native report as well as the deterministic weighted summary above.
            interval["scored_residuals"] = [draw["residuals"][local] for draw in score_draws_by_index]
        by_row.append(interval)
        if interval["interval_coverage"] is not None:
            coverage_values.append(interval["interval_coverage"])
        sharpness_values.append(interval["sharpness"])
    return (
        by_row,
        float(math.fsum(coverage_values) / len(coverage_values)) if coverage_values else None,
        float(math.fsum(sharpness_values) / len(sharpness_values)) if sharpness_values else None,
    )


def _score_difference(first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any]:
    margin = float(first["log_score"] - second["log_score"])
    error = None
    paired = first.get("draw_ids") == second.get("draw_ids")
    if paired:
        try:
            error = float(paired_margin_error(first["score"], second["score"]))
        except ValueError:
            # A partial candidate may have a useful descriptive score but cannot
            # be paired against a full candidate.  Keep the margin and say why.
            error = None
            paired = False
    return dict(
        candidate_id=first["id"],
        against=second["id"],
        margin_nats=margin,
        standard_error=error,
        score_difference=margin,
        paired=paired,
    )


def horizon_diagnostics(
    issue: Mapping[str, Any],
    observations: Mapping[str, Any],
    horizons: Sequence[Mapping[str, Any]],
    *,
    expected_sha256: str,
    observations_sha256: str,
) -> list[dict[str, Any]]:
    """Return native residual, interval and paired-score diagnostics per horizon.

    The observation packet may be partial.  A partial horizon reports the
    available rows and their predictive sharpness but deliberately has no
    joint score.  Rows are never imputed and a row cannot occur in two
    horizons.  Candidate draws that were failed or abandoned remain visible in
    the execution section; only complete draws enter U2's ``score_draws``.
    """

    issue_data = _open(issue, ISSUE, digest(expected_sha256))
    observation_data = _open(observations, OBSERVATIONS, digest(observations_sha256))
    plan = issue_data.get("plan")
    if not isinstance(plan, Mapping):
        raise ValueError("issue receipt has no frozen plan")
    active = schedule(plan.get("rows"))
    if observation_data.get("arc_id") != plan.get("arc_id"):
        raise ValueError("observation arc differs from the frozen issue")
    if observation_data.get("schedule_sha256") != canonical_digest(plan["rows"]):
        raise ValueError("observation schedule differs from the frozen issue")
    if observation_packet(plan["arc_id"], plan["rows"], observation_data["values"])["sha256"] != observations_sha256:
        raise ValueError("observation schedule or arc mismatch")
    horizon_specs = _validate_horizons(horizons, active)
    candidates, draw_weights = _attempt_records(issue_data, plan)
    active_index = {row["row_id"]: index for index, row in enumerate(active)}
    observed_values = {
        row_id: _finite(value, "observation value") for row_id, value in observation_data["values"].items()
    }
    control_id = text(plan.get("control"))
    if control_id not in {candidate["id"] for candidate in candidates}:
        raise ValueError("frozen control is not a candidate")
    output: list[dict[str, Any]] = []

    for specification in horizon_specs:
        row_ids = specification["row_ids"]
        missing = [row_id for row_id in row_ids if row_id not in observed_values]
        available = [row_id for row_id in row_ids if row_id in observed_values]
        coverage = dict(
            requested_row_ids=list(row_ids),
            available_row_ids=available,
            missing_row_ids=missing,
            requested_count=len(row_ids),
            available_count=len(available),
            fraction=(float(len(available) / len(row_ids)) if row_ids else None),
            complete=bool(row_ids) and not missing,
            available=bool(row_ids),
            reason="no scheduled rows in this horizon" if not row_ids else None,
        )
        candidate_reports: list[dict[str, Any]] = []
        score_reports: list[dict[str, Any]] = []
        for candidate in candidates:
            candidate_indices = [active_index[row_id] for row_id in row_ids]
            draw_ids, predictions, covariances, periods, _components = (
                _prediction_arrays(candidate, candidate_indices, active) if row_ids else ([], [], [], [], [])
            )
            weights = [draw_weights[draw_id] for draw_id in draw_ids]
            weights = _normalise_weights([dict(weight=weight) for weight in weights]) if weights else []
            score = None
            if draw_ids and not missing:
                score = score_draws(
                    [observed_values[row_id] for row_id in row_ids],
                    predictions,
                    covariances,
                    [draw_weights[draw_id] for draw_id in draw_ids],
                    periods,
                    sample_ids=row_ids,
                    arc_id=plan["arc_id"],
                )
            residuals, interval_coverage, sharpness = (
                _residual_rows(
                    active,
                    observed_values,
                    candidate_indices,
                    periods,
                    predictions,
                    covariances,
                    weights,
                    score,
                )
                if draw_ids
                else ([], None, None)
            )
            if not row_ids:
                score_status = "not_available"
            elif score is None:
                score_status = "not_ready" if not draw_ids or missing else "review_required"
            elif len(draw_ids) < len(candidate["planned_draw_ids"]):
                score_status = "partial"
            else:
                score_status = "complete"
            report = dict(
                id=candidate["id"],
                status=score_status,
                frozen_status=candidate["status"],
                execution=dict(
                    planned_draw_ids=list(candidate["planned_draw_ids"]),
                    complete_draw_ids=list(candidate["complete_draw_ids"]),
                    missing_draw_ids=[
                        draw_id for draw_id in candidate["planned_draw_ids"] if draw_id not in candidate["attempts"]
                    ],
                    failed_draw_ids=[
                        draw_id
                        for draw_id, attempt in candidate["attempts"].items()
                        if attempt.get("status") in {"failed", "not_evaluated"}
                    ],
                    failed_attempts=[
                        {
                            "id": draw_id,
                            "status": attempt.get("status"),
                            "error": attempt.get("error"),
                        }
                        for draw_id, attempt in candidate["attempts"].items()
                        if attempt.get("status") in {"failed", "not_evaluated"}
                    ],
                ),
                coverage=deepcopy(coverage),
                residuals=residuals,
                per_component=residuals,
                interval_coverage_by_component={item["row_id"]: item["interval_coverage"] for item in residuals},
                sharpness_by_component={item["row_id"]: item["sharpness"] for item in residuals},
                interval_coverage=interval_coverage,
                interval_sharpness=sharpness,
                sharpness=sharpness,
                score=score,
                log_score=float(score["log_score"]) if score else None,
                draw_count=len(draw_ids),
                draw_ids=list(draw_ids),
                sample_ids=list(row_ids),
            )
            candidate_reports.append(report)
            if score is not None:
                score_reports.append(report)

        score_reports.sort(key=lambda report: (-float(report["log_score"]), report["id"]))
        control_report = next((report for report in score_reports if report["id"] == control_id), None)
        alternative_report = next((report for report in score_reports if report["id"] != control_id), None)
        margins: list[dict[str, Any]] = []
        for report in score_reports:
            if control_report is not None and report["id"] != control_id:
                margin = _score_difference(report, control_report)
                margin["against_role"] = "control"
                margins.append(margin)
            if alternative_report is not None and report["id"] != alternative_report["id"]:
                margin = _score_difference(report, alternative_report)
                margin["against_role"] = "strongest_alternative"
                margins.append(margin)
        for report in candidate_reports:
            report["paired_score_differences"] = [
                margin for margin in margins if margin["candidate_id"] == report["id"]
            ]
        coverage["interval_coverage_by_candidate"] = {
            report["id"]: report["interval_coverage"] for report in candidate_reports
        }
        coverage["sharpness_by_candidate"] = {report["id"]: report["sharpness"] for report in candidate_reports}
        if not row_ids:
            status = "not_available"
        elif not available:
            status = "not_ready"
        elif missing:
            status = "not_ready"
        elif issue_data.get("status") != "issued" or any(
            report["status"] != "complete" for report in candidate_reports
        ):
            status = "review_required"
        else:
            status = "complete"
        output.append(
            dict(
                schema=SCHEMA,
                id=specification["id"],
                status=status,
                issue_sha256=expected_sha256,
                observations_sha256=observations_sha256,
                arc_id=plan["arc_id"],
                start_s=specification["start_s"],
                end_s=specification["end_s"],
                row_ids=list(row_ids),
                coverage=coverage,
                execution=dict(
                    issue_status=issue_data.get("status"),
                    planned=issue_data.get("planned"),
                    attempted=issue_data.get("attempted"),
                    completed=issue_data.get("completed"),
                ),
                control_id=control_id,
                strongest_alternative_id=alternative_report["id"] if alternative_report else None,
                paired_score_differences=margins,
                paired_score_differences_by_candidate={
                    report["id"]: report["paired_score_differences"] for report in candidate_reports
                },
                candidates=candidate_reports,
            )
        )
    return _json_value(output)


def _history_record(record: Mapping[str, Any], index: int) -> tuple[str, float, dict[str, Any]]:
    if not isinstance(record, Mapping):
        raise ValueError(f"history record {index} must be a mapping")
    history_id = text(record.get("history_id"))
    value = record.get("margin_nats")
    if value is None:
        value = record.get("score_difference")
    margin = _finite(value, "history margin_nats")
    status = record.get("status", "complete")
    if status != "complete":
        raise ValueError("history aggregation accepts complete paired score records only")
    pair: dict[str, Any] = {}
    for field in ("candidate_id", "against", "candidate_a", "candidate_b", "horizon_id"):
        if field in record and record[field] is not None:
            pair[field] = text(record[field])
    return history_id, margin, pair


def aggregate_histories(records: Sequence[Mapping[str, Any]], *, seed: int = 0) -> dict[str, Any]:
    """Aggregate paired score margins with uncertainty over independent histories.

    Contract: each record is ``{"history_id": str, "margin_nats": number}``,
    with optional candidate and horizon labels.  Repeated records with one
    ``history_id`` are repeated forecasts from that same history; their mean is
    one history-level observation.  A fixed-seed percentile bootstrap then
    estimates a 95% interval over those history-level means.  At least two
    distinct histories are required for an inferential interval; one history
    receives a descriptive point estimate and no uncertainty interval.
    """

    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence) or not records:
        raise ValueError("records must be a nonempty sequence")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    grouped: OrderedDict[str, list[float]] = OrderedDict()
    metadata = None
    record_count = 0
    for index, record in enumerate(records):
        history_id, margin, pair = _history_record(record, index)
        grouped.setdefault(history_id, []).append(margin)
        record_count += 1
        if metadata is not None and metadata != pair:
            raise ValueError("Keep one candidate contrast and horizon across histories")
        metadata = pair
    history_values = [float(math.fsum(values) / len(values)) for values in grouped.values()]
    count = len(history_values)
    values = np.asarray(history_values, dtype=float)
    mean = float(np.mean(values))
    median = float(np.median(values))
    standard_error = float(np.std(values, ddof=1) / math.sqrt(count)) if count > 1 else None
    if count > 1:
        rng = np.random.default_rng(seed)
        samples = values[rng.integers(0, count, size=(_BOOTSTRAP_REPLICATES, count))].mean(axis=1)
        interval = [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
        status = "complete"
    else:
        interval = None
        status = "insufficient_independent_histories"
    data = dict(
        schema=HISTORY_SCHEMA,
        status=status,
        independent_unit="history_id",
        method="paired_history_mean_percentile_bootstrap",
        confidence_level=0.95,
        seed=seed,
        bootstrap_replicates=_BOOTSTRAP_REPLICATES if count > 1 else 0,
        record_count=record_count,
        history_count=count,
        repeated_history_count=sum(len(values) > 1 for values in grouped.values()),
        repeat_counts={history_id: len(values) for history_id, values in grouped.items()},
        history_values=[
            dict(
                history_id=history_id,
                margin_nats=value,
                repeat_count=len(grouped[history_id]),
                **metadata,
            )
            for history_id, value in zip(grouped, history_values, strict=True)
        ],
        mean_margin_nats=mean,
        median_margin_nats=median,
        standard_error=standard_error,
        interval_nats=interval,
        contract=(
            "One record is one paired log-score margin for one history. "
            "Repeated forecasts sharing history_id are averaged before bootstrap; "
            "they are not independent observations."
        ),
    )
    data["sha256"] = canonical_digest(data)
    return _json_value(data)


__all__ = ["HISTORY_SCHEMA", "SCHEMA", "aggregate_histories", "horizon_diagnostics"]
