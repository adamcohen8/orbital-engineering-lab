"""Forecast scoring and evidence gates for orbit-determination studies.

This module deliberately scores a *frozen* forecast.  It does not fit an
estimator, select a force model, or tune a covariance from the rows being
scored.  The same functions can therefore be used by a study driver and by a
small auditor that only has a saved forecast packet.

States use the OEL native Cartesian convention (ECI, Earth-centred, km and
km/s).  Position errors and local-frame components are reported in metres;
velocity errors are reported in m/s.  The qualification helper distinguishes
descriptive empirical evidence from a covariance qualification: one real arc
is useful for a forecast comparison, but cannot supply the independent-unit
count required for a population calibration.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sim.estimation.covariance import validate_covariance

_STATE_DIMENSION = 6
_POSITION_DIMENSION = 3
_HORIZON_TOLERANCE_S = 1.0e-6


def _json_value(value: Any) -> Any:
    """Convert numpy containers for packet hashing without allowing NaN."""
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("forecast packets cannot contain non-finite values")
    return value


def _array(name: str, values: Any, *, dimensions: int) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != dimensions or not result.size or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite non-empty array with {dimensions} dimensions")
    return result


def _state_array(name: str, values: Any) -> np.ndarray:
    result = _array(name, values, dimensions=2)
    if result.shape[1] != _STATE_DIMENSION:
        raise ValueError(f"{name} must have six state components [r, v]")
    return result


def _covariance_array(name: str, values: Any, count: int, dimension: int = _STATE_DIMENSION) -> np.ndarray:
    result = _array(name, values, dimensions=3)
    if result.shape != (count, dimension, dimension):
        raise ValueError(f"{name} must have shape ({count}, {dimension}, {dimension})")
    for covariance in result:
        validate_covariance(covariance, dimension, name=name)
    return result


def _unique_ids(values: Sequence[Any], count: int) -> list[str]:
    values = list(values)
    ids = [str(value) for value in values]
    if (
        len(ids) != count
        or any(value is None or isinstance(value, bool) for value in values)
        or any(not value.strip() for value in ids)
        or len(set(ids)) != count
    ):
        raise ValueError("sample IDs must be distinct, non-empty and one per forecast row")
    return ids


def _rtn_matrix(reference_state: np.ndarray) -> np.ndarray:
    """Map inertial position perturbations to the reference RTN basis."""
    position = np.asarray(reference_state[:3], dtype=float)
    velocity = np.asarray(reference_state[3:], dtype=float)
    radius = np.linalg.norm(position)
    angular_momentum = np.cross(position, velocity)
    h_norm = np.linalg.norm(angular_momentum)
    if radius <= 0.0 or h_norm <= 0.0:
        raise ValueError("RTN scoring requires a nonzero reference radius and angular momentum")
    radial = position / radius
    cross_track = angular_momentum / h_norm
    in_track = np.cross(cross_track, radial)
    return np.stack([radial, in_track, cross_track])


def _rtn_components(reference_state: np.ndarray, position_error_m: np.ndarray) -> np.ndarray:
    return _rtn_matrix(reference_state) @ position_error_m


def _cross_blocks(values, estimates, references):
    # A cross block is not itself a covariance matrix. Only the full joint
    # distribution must be symmetric positive semidefinite.
    if values is None:
        return None
    if references is None or estimates is None:
        raise ValueError("estimate/reference cross covariance requires reference covariance and estimate covariance")
    cross = _array("estimate_reference_cross_covariances", values, dimensions=3)
    if cross.shape != estimates.shape:
        raise ValueError("one matching estimate/reference cross covariance is required per epoch")
    for p, r, c in zip(estimates, references, cross, strict=True):
        validate_covariance(np.block([[p, c], [c.T, r]]), 2 * len(p), name="joint estimate/reference covariance")
    return cross


def _effective_covariance(
    estimate_covariance: np.ndarray,
    reference_covariance: np.ndarray | None,
    cross_covariance: np.ndarray | None,
) -> np.ndarray:
    if reference_covariance is None:
        if cross_covariance is not None:
            raise ValueError("estimate/reference cross covariance requires reference covariance")
        return estimate_covariance
    if cross_covariance is None:
        raise ValueError("unknown reference dependence")
    return estimate_covariance + reference_covariance - cross_covariance - cross_covariance.T


def verify_forecast_partition(
    *,
    fit_times_s: Sequence[float],
    forecast_times_s: Sequence[float],
    forecast_origin_s: float,
    forecast_sample_ids: Sequence[Any],
    fit_sample_ids: Sequence[Any] = (),
) -> dict[str, Any]:
    """Verify that a scored forecast is strictly future and disjoint.

    The check is intentionally independent of the estimator.  A study should
    save this result beside its state arrays and refuse to call a forecast
    empirical evidence when the check fails.
    """
    fit_times = _array("fit_times_s", fit_times_s, dimensions=1)
    forecast_times = _array("forecast_times_s", forecast_times_s, dimensions=1)
    if not np.isfinite(forecast_origin_s):
        raise ValueError("forecast_origin_s must be finite")
    if np.any(np.diff(fit_times) <= 0) or np.any(np.diff(forecast_times) <= 0):
        raise ValueError("fit and forecast times must be strictly increasing")
    forecast_ids = _unique_ids(forecast_sample_ids, len(forecast_times))
    if fit_sample_ids is None or isinstance(fit_sample_ids, (str, bytes)):
        raise ValueError("fit sample IDs must be a sequence")
    raw_fit_ids = list(fit_sample_ids)
    if len(raw_fit_ids) != len(fit_times):
        # Keep the partition report available to the caller so score_forecast
        # can wrap the failed contract in its stable error message. A partial
        # ID list cannot establish disjointness, even if its known subset has
        # no overlap with the forecast.
        fit_ids = [str(value) for value in raw_fit_ids]
    else:
        fit_ids = _unique_ids(raw_fit_ids, len(fit_times))
    fit_ids_complete = len(fit_ids) == len(fit_times)
    overlap = sorted(set(fit_ids) & set(forecast_ids))
    future = bool(np.all(forecast_times > float(forecast_origin_s)))
    fit_before_cutoff = bool(np.all(fit_times <= float(forecast_origin_s)))
    passed = fit_ids_complete and not overlap and future and fit_before_cutoff
    return {
        "passed": passed,
        "fit_count": len(fit_times),
        "forecast_count": len(forecast_times),
        "forecast_origin_s": float(forecast_origin_s),
        "fit_ends_at_or_before_origin": fit_before_cutoff,
        "forecast_is_strictly_future": future,
        "fit_sample_ids_complete": fit_ids_complete,
        "sample_id_overlap": overlap,
        "no_future_data_in_estimate": passed,
    }


def score_forecast(
    *,
    times_s: Sequence[float],
    predicted_states_km_km_s: Sequence[Sequence[float]],
    reference_states_km_km_s: Sequence[Sequence[float]],
    forecast_origin_s: float,
    horizons_s: Sequence[float],
    sample_ids: Sequence[Any] | None = None,
    predicted_covariances: Sequence[Sequence[Sequence[float]]] | None = None,
    reference_covariances: Sequence[Sequence[Sequence[float]]] | None = None,
    estimate_reference_cross_covariances: Sequence[Sequence[Sequence[float]]] | None = None,
    fit_times_s: Sequence[float] | None = None,
    fit_sample_ids: Sequence[Any] = (),
    horizon_tolerance_s: float = _HORIZON_TOLERANCE_S,
) -> dict[str, Any]:
    """Score an untouched forecast against a separately supplied reference.

    ``times_s`` must be the forecast sampling times, not the estimator's fit
    history.  Every requested horizon must have one exact (within tolerance)
    row.  Metrics contain both endpoint values and the interval RMS from the
    cutoff through that endpoint, which prevents a good endpoint from hiding
    a large excursion earlier in the outage.
    """
    times = _array("times_s", times_s, dimensions=1)
    predicted = _state_array("predicted_states_km_km_s", predicted_states_km_km_s)
    reference = _state_array("reference_states_km_km_s", reference_states_km_km_s)
    if predicted.shape != reference.shape or len(times) != len(predicted):
        raise ValueError("times and predicted/reference arrays must contain the same rows")
    if np.any(np.diff(times) <= 0):
        raise ValueError("forecast times must be strictly increasing")
    if not np.isfinite(forecast_origin_s) or np.any(times <= float(forecast_origin_s)):
        raise ValueError("forecast rows must all be strictly after forecast_origin_s")
    horizons = _array("horizons_s", horizons_s, dimensions=1)
    if np.any(horizons <= 0) or np.any(np.diff(horizons) <= 0):
        raise ValueError("horizons_s must be strictly increasing positive values")
    if horizon_tolerance_s < 0 or not np.isfinite(horizon_tolerance_s):
        raise ValueError("horizon_tolerance_s must be finite and nonnegative")
    ids = _unique_ids(sample_ids if sample_ids is not None else [f"sample-{i}" for i in range(len(times))], len(times))
    if fit_times_s is None:
        fit_times = np.asarray([forecast_origin_s], dtype=float)
    else:
        fit_times = _array("fit_times_s", fit_times_s, dimensions=1)
    partition = verify_forecast_partition(
        fit_times_s=fit_times,
        forecast_times_s=times,
        forecast_origin_s=forecast_origin_s,
        forecast_sample_ids=ids,
        fit_sample_ids=fit_sample_ids,
    )
    if fit_times_s is None and len(fit_sample_ids) == 0:
        # The cutoff suffices to describe later errors, but it does not
        # identify any observations used for estimation.
        partition["fit_count"] = 0
    elif not partition["passed"]:
        raise ValueError(f"forecast partition failed: {partition}")

    predicted_cov = None
    if predicted_covariances is not None:
        predicted_cov = _covariance_array("predicted_covariances", predicted_covariances, len(times))
    reference_cov = None
    if reference_covariances is not None:
        reference_cov = _covariance_array("reference_covariances", reference_covariances, len(times))
    cross_cov = _cross_blocks(estimate_reference_cross_covariances, predicted_cov, reference_cov)
    can_normalize = predicted_cov is not None and (reference_cov is None or cross_cov is not None)

    errors = predicted - reference
    position_errors_m = errors[:, :3] * 1000.0
    velocity_errors_m_s = errors[:, 3:] * 1000.0
    rtn = np.asarray([_rtn_components(state, error) for state, error in zip(reference, position_errors_m, strict=True)])
    position_norm_m = np.linalg.norm(position_errors_m, axis=1)
    velocity_norm_m_s = np.linalg.norm(velocity_errors_m_s, axis=1)
    effective_covariances = None
    position_nis = np.full(len(times), np.nan)
    state_nees = np.full(len(times), np.nan)
    if can_normalize:
        effective_covariances = []
        for index in range(len(times)):
            covariance = _effective_covariance(
                predicted_cov[index],
                None if reference_cov is None else reference_cov[index],
                None if cross_cov is None else cross_cov[index],
            )
            validate_covariance(covariance, _STATE_DIMENSION, name="effective forecast covariance")
            effective_covariances.append(covariance)
            try:
                white = np.linalg.solve(np.linalg.cholesky(covariance), errors[index])
            except np.linalg.LinAlgError as exc:
                raise ValueError("normalized forecast statistics require nonsingular error covariance") from exc
            position_nis[index] = float(white[:3] @ white[:3])
            state_nees[index] = float(white @ white)
        effective_covariances = np.asarray(effective_covariances)

    def _indices_for_horizon(horizon: float) -> tuple[int, np.ndarray]:
        elapsed = times - float(forecast_origin_s)
        candidate = np.flatnonzero(np.isclose(elapsed, horizon, rtol=0.0, atol=horizon_tolerance_s))
        if len(candidate) != 1:
            raise ValueError(f"horizon {horizon:g}s must match exactly one forecast row")
        endpoint = int(candidate[0])
        return endpoint, np.arange(endpoint + 1)

    horizon_rows: list[dict[str, Any]] = []
    used = set()
    for horizon in horizons:
        endpoint, interval = _indices_for_horizon(float(horizon))
        if endpoint in used:
            raise ValueError("distinct horizons cannot reuse the same forecast row")
        used.add(endpoint)
        interval_position = position_errors_m[interval]
        interval_velocity = velocity_errors_m_s[interval]
        interval_rtn = rtn[interval]
        row: dict[str, Any] = {
            "horizon_s": float(horizon),
            "endpoint_sample_id": ids[endpoint],
            "endpoint_time_s": float(times[endpoint]),
            "endpoint_position_error_m": float(position_norm_m[endpoint]),
            "endpoint_velocity_error_m_s": float(velocity_norm_m_s[endpoint]),
            "endpoint_rtn_error_m": rtn[endpoint].tolist(),
            "interval_sample_count": int(len(interval)),
            "interval_position_rms_m": float(np.sqrt(np.mean(np.sum(interval_position**2, axis=1)))),
            "interval_velocity_rms_m_s": float(np.sqrt(np.mean(np.sum(interval_velocity**2, axis=1)))),
            "interval_rtn_rms_m": np.sqrt(np.mean(interval_rtn**2, axis=0)).tolist(),
            "interval_position_bias_m": np.mean(interval_position, axis=0).tolist(),
            "interval_rtn_bias_m": np.mean(interval_rtn, axis=0).tolist(),
        }
        if predicted_cov is not None:
            rotation = _rtn_matrix(reference[endpoint])
            formal_rtn = rotation @ predicted_cov[endpoint, :3, :3] @ rotation.T
            row["endpoint_formal_rtn_sigma_m"] = (1000 * np.sqrt(np.maximum(np.diag(formal_rtn), 0))).tolist()
            row["endpoint_formal_position_rss_sigma_m"] = 1000 * float(np.sqrt(np.trace(formal_rtn)))
        if can_normalize:
            difference_rtn = rotation @ effective_covariances[endpoint, :3, :3] @ rotation.T
            row["endpoint_difference_rtn_sigma_m"] = (1000 * np.sqrt(np.diag(difference_rtn))).tolist()
            row["endpoint_position_nis"] = float(position_nis[endpoint])
            row["endpoint_state_nees"] = float(state_nees[endpoint])
            row["interval_position_nis_mean"] = float(np.mean(position_nis[interval]))
            row["interval_state_nees_mean"] = float(np.mean(state_nees[interval]))
        else:
            row["endpoint_position_nis"] = None
            row["endpoint_state_nees"] = None
            row["interval_position_nis_mean"] = None
            row["interval_state_nees_mean"] = None
        horizon_rows.append(row)

    report = {
        "schema_version": 1,
        "units": {"state": ["km"] * 3 + ["km/s"] * 3, "position_error": "m", "velocity_error": "m/s"},
        "forecast_origin_s": float(forecast_origin_s),
        "sample_ids": ids,
        "sample_count": len(times),
        "fit_sample_count": partition["fit_count"],
        "partition": partition,
        "horizons": horizon_rows,
        "reference_uncertainty": "supplied" if reference_cov is not None else "not_supplied",
        "estimate_reference_cross_covariance": "supplied" if cross_cov is not None else "not_supplied",
        "normalization_basis": (
            "estimate_minus_reference" if cross_cov is not None else "estimate_only" if can_normalize else "unavailable"
        ),
        "covariance_status": (
            "scored"
            if can_normalize
            else "unavailable_reference_dependence"
            if predicted_cov is not None
            else "not_supplied"
        ),
        "state_error_km_km_s": errors.tolist(),
        "position_error_m": position_errors_m.tolist(),
        "velocity_error_m_s": velocity_errors_m_s.tolist(),
        "rtn_error_m": rtn.tolist(),
        "position_nis": position_nis.tolist() if can_normalize else None,
        "state_nees": state_nees.tolist() if can_normalize else None,
        "qualification_status": "descriptive_forecast_only",
        "qualification_note": "A single real arc is not an independent-unit covariance calibration.",
    }
    return report


def assess_empirical_forecasts(
    members: Sequence[Mapping[str, Any]],
    *,
    development_ids: Sequence[Any] = (),
    minimum_independent_members: int = 100,
) -> dict[str, Any]:
    """Assess independent forecast members without tuning on the evaluation set.

    Members are one forecast at one fixed horizon.  The function returns a
    descriptive result for any count, but only invokes the population
    covariance protocol when the caller supplies at least the declared minimum
    number of disjoint units *and* reference uncertainty/dependence metadata.
    """
    # The G protocol's 100-member floor is a qualification rule, not a
    # convenience default.  Callers may use the lower-level descriptive
    # scorer for small controls, but this function must never label one as an
    # empirical population assessment.
    if not isinstance(minimum_independent_members, int) or minimum_independent_members < 100:
        raise ValueError("empirical qualification requires minimum_independent_members >= 100")
    if not members:
        return {
            "status": "unavailable_no_members",
            "qualification_performed": False,
            "member_count": 0,
            "minimum_independent_members": minimum_independent_members,
        }
    ids = _unique_ids([member.get("trial_id") for member in members], len(members))
    development = {str(value) for value in development_ids}
    for field in ("arc_id", "independent_unit_id"):
        if any(field in record for record in members):
            units = _unique_ids([record.get(field) for record in members], len(members))
            if development.intersection(units):
                raise ValueError("qualification arcs overlap development IDs")
    if any("horizon_s" in m for m in members):
        horizons = np.asarray([m.get("horizon_s", np.nan) for m in members], dtype=float)
        if not np.all(np.isfinite(horizons)) or horizons[0] <= 0 or np.any(horizons != horizons[0]):
            raise ValueError("empirical members must share a fixed positive horizon")
    overlap = sorted(set(ids) & development)
    if overlap:
        raise ValueError(f"qualification members overlap development IDs: {overlap}")
    required = {"error", "estimate_covariance"}
    missing = sorted(set.union(*(required - set(m) for m in members)))
    if missing:
        return {
            "status": "unavailable_missing_covariance_packet",
            "qualification_performed": False,
            "member_count": len(members),
            "missing_fields": missing,
        }
    errors = np.asarray([member["error"] for member in members], dtype=float)
    covariances = np.asarray([member["estimate_covariance"] for member in members], dtype=float)
    if errors.ndim != 2 or errors.shape[1] != 6 or covariances.shape != (len(members), 6, 6):
        raise ValueError("empirical members require six-state errors and matching six-state covariance")
    if not np.all(np.isfinite(errors)):
        raise ValueError("empirical members require finite six-state errors")
    for index, covariance in enumerate(covariances):
        validate_covariance(covariance, 6, name=f"estimate covariance {index}")
    reference_covariances = None
    cross_covariances = None
    reference_values = [member.get("reference_covariance") for member in members]
    reference_uncertainty = all(value is not None for value in reference_values)
    if any(value is not None for value in reference_values) and not reference_uncertainty:
        raise ValueError("reference covariance must be supplied for every empirical member")
    cross_values = [member.get("estimate_reference_cross_covariance") for member in members]
    cross_known = all(value is not None for value in cross_values)
    if any(value is not None for value in cross_values) and not cross_known:
        raise ValueError("estimate/reference cross covariance must be supplied for every empirical member")
    if cross_known and not reference_uncertainty:
        raise ValueError("estimate/reference cross covariance requires reference covariance")
    if reference_uncertainty:
        reference_covariances = np.asarray(reference_values, dtype=float)
        cross_covariances = np.asarray(cross_values, dtype=float) if cross_known else None
        if reference_covariances.shape != covariances.shape:
            raise ValueError("reference covariance shape must match estimate covariance shape")
        for index, covariance in enumerate(reference_covariances):
            validate_covariance(covariance, 6, name=f"reference covariance {index}")
        if cross_covariances is not None and (
            cross_covariances.shape != covariances.shape or not np.all(np.isfinite(cross_covariances))
        ):
            raise ValueError("estimate/reference cross covariance shape must match estimate covariance shape")
        if cross_covariances is not None:
            effective = covariances + reference_covariances - cross_covariances - np.swapaxes(
                cross_covariances, -1, -2
            )
            for index, (estimate, reference, cross, error_covariance) in enumerate(
                zip(covariances, reference_covariances, cross_covariances, effective, strict=True)
            ):
                validate_covariance(
                    np.block([[estimate, cross], [cross.T, reference]]),
                    12,
                    name=f"joint estimate/reference covariance {index}",
                )
                validate_covariance(error_covariance, 6, name=f"effective error covariance {index}")
    result: dict[str, Any] = {
        "status": "descriptive_only",
        "qualification_performed": False,
        "member_count": len(members),
        "minimum_independent_members": minimum_independent_members,
        "development_ids": sorted(development),
        "reference_uncertainty": "supplied" if reference_uncertainty else "not_supplied",
        "reference_cross_covariance": "supplied" if cross_known else "not_supplied",
        "mean_error": np.mean(errors, axis=0).tolist(),
        "position_rms_m": float(np.sqrt(np.mean(np.sum((errors[:, :3] * 1000.0) ** 2, axis=1)))),
        "notes": [],
    }
    if len(members) < minimum_independent_members:
        result["status"] = "unavailable_insufficient_independent_members"
        result["notes"].append("Adjacent timestamps within one arc are not independent units.")
    elif not reference_uncertainty:
        result["status"] = "unavailable_reference_uncertainty"
        result["notes"].append(
            "Reference covariance and estimate/reference dependence are required for full-state calibration."
        )
    elif not cross_known:
        result["status"] = "unavailable_reference_dependence"
        result["notes"].append(
            "Estimate/reference cross-covariance must be characterized; zero is not an independence assumption."
        )
    else:
        from sim.estimation.covariance_calibration import assess_covariance

        calibrated_covariances = (
            covariances + reference_covariances - cross_covariances - np.swapaxes(cross_covariances, -1, -2)
        )
        for index, (estimate, reference, cross) in enumerate(
            zip(covariances, reference_covariances, cross_covariances, strict=True)
        ):
            validate_covariance(
                np.block([[estimate, cross], [cross.T, reference]]),
                12,
                name=f"joint estimate/reference covariance {index}",
            )
            validate_covariance(calibrated_covariances[index], 6, name=f"effective error covariance {index}")
        assessment = assess_covariance(
            errors,
            calibrated_covariances,
            trial_ids=ids,
            development_ids=(),
            minimum_members=minimum_independent_members,
        )
        result.update(assessment)
        result["status"] = "empirical_consistent" if assessment["passed"] else "empirical_inconsistent"
        result["qualification_performed"] = True
    return result


def reconstruct_forecast_report(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute a report from saved arrays, without calling an estimator.

    The packet must retain all inputs to :func:`score_forecast`.  A digest of
    the canonical packet is included so a study can bind the independent
    auditor output to the exact saved bytes.
    """
    required = {
        "times_s",
        "predicted_states_km_km_s",
        "reference_states_km_km_s",
        "forecast_origin_s",
        "horizons_s",
    }
    missing = sorted(required - set(packet))
    if missing:
        raise ValueError(f"forecast packet missing required fields: {missing}")
    report = score_forecast(
        times_s=packet["times_s"],
        predicted_states_km_km_s=packet["predicted_states_km_km_s"],
        reference_states_km_km_s=packet["reference_states_km_km_s"],
        forecast_origin_s=packet["forecast_origin_s"],
        horizons_s=packet["horizons_s"],
        sample_ids=packet.get("sample_ids"),
        predicted_covariances=packet.get("predicted_covariances"),
        reference_covariances=packet.get("reference_covariances"),
        estimate_reference_cross_covariances=packet.get("estimate_reference_cross_covariances"),
        fit_times_s=packet.get("fit_times_s"),
        fit_sample_ids=packet.get("fit_sample_ids", ()),
    )
    canonical = json.dumps(_json_value(dict(packet)), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    report["packet_sha256"] = hashlib.sha256(canonical).hexdigest()
    report["reconstructed_without_estimator"] = True
    return report


__all__ = [
    "assess_empirical_forecasts",
    "as_qualification_records",
    "qualify_with_protocol",
    "reconstruct_forecast_report",
    "score_forecast",
    "verify_forecast_partition",
]


def as_qualification_records(
    packet: Mapping[str, Any],
    *,
    mode: str = "predicted",
    member_id: str = "forecast-arc",
) -> list[dict[str, Any]]:
    """Adapt an array forecast packet to the G qualification owner.

    ``forecast_verification`` owns chronological array scoring and the future
    data partition.  ``forecast_qualification`` owns frozen multi-member
    protocols, requirement margins, and population-level covariance verdicts.
    This adapter is the intentionally small bridge between those contracts;
    it does not turn rows from one arc into independent members.
    """
    required = {
        "times_s",
        "predicted_states_km_km_s",
        "reference_states_km_km_s",
        "horizons_s",
        "forecast_origin_s",
    }
    missing = sorted(required - set(packet))
    if missing:
        raise ValueError(f"forecast packet missing required fields: {missing}")
    times = _array("times_s", packet["times_s"], dimensions=1)
    predicted = _state_array("predicted_states_km_km_s", packet["predicted_states_km_km_s"])
    reference = _state_array("reference_states_km_km_s", packet["reference_states_km_km_s"])
    horizons = _array("horizons_s", packet["horizons_s"], dimensions=1)
    if len(times) != len(predicted) or predicted.shape != reference.shape or len(horizons) != len(times):
        raise ValueError("qualification bridge requires one horizon and reference per forecast state")
    if not isinstance(member_id, str) or not member_id.strip():
        raise ValueError("member_id must be a non-empty string")
    covariance_values = packet.get("predicted_covariances")
    if covariance_values is None:
        raise ValueError("qualification records require predicted_covariances")
    covariance = _covariance_array("predicted_covariances", covariance_values, len(times))
    reference_covariance_values = packet.get("reference_covariances")
    reference_covariance = (
        None
        if reference_covariance_values is None
        else _covariance_array("reference_covariances", reference_covariance_values, len(times))
    )
    cross_values = packet.get("estimate_reference_cross_covariances")
    cross = _cross_blocks(cross_values, covariance, reference_covariance)
    origin = float(packet["forecast_origin_s"])
    fit_sample_ids_value = packet.get("fit_sample_ids", ())
    cutoff_only = "fit_times_s" not in packet and fit_sample_ids_value is not None and len(fit_sample_ids_value) == 0
    partition = verify_forecast_partition(
        fit_times_s=packet.get("fit_times_s", [origin]),
        forecast_times_s=times,
        forecast_origin_s=origin,
        forecast_sample_ids=packet.get("sample_ids", list(range(len(times)))),
        fit_sample_ids=fit_sample_ids_value,
    )
    if (
        (not cutoff_only and not partition["passed"])
        or not partition["forecast_is_strictly_future"]
        or np.any(np.diff(horizons) <= 0)
        or np.any(horizons <= 0)
        or not np.allclose(times - origin, horizons, rtol=0, atol=_HORIZON_TOLERANCE_S)
    ):
        raise ValueError("qualification requires disjoint future rows at their declared horizons")
    records = []
    for index, horizon in enumerate(horizons):
        record: dict[str, Any] = {
            "member_id": f"{member_id}:{index}",
            "arc_id": packet.get("arc_id", member_id),
            "independent_unit_id": packet.get("independent_unit_id", member_id),
            "independence": packet.get("reference_dependence"),
            "issue_time_s": origin,
            "sequence_id": member_id,
            "sequence_index": index,
            "mode": mode,
            "horizon_s": float(horizon),
            "estimate": predicted[index].tolist(),
            "truth": reference[index].tolist(),
            "estimate_covariance": covariance[index].tolist(),
        }
        if reference_covariance is not None:
            record["reference_covariance"] = reference_covariance[index].tolist()
        if cross is not None:
            record["estimate_reference_cross_covariance"] = cross[index].tolist()
        records.append(record)
    return records


def qualify_with_protocol(
    packet: Mapping[str, Any],
    protocol: Mapping[str, Any] | Any,
    *,
    evidence_class: str = "known_synthetic_truth",
) -> dict[str, Any]:
    """Run the shared G qualification owner on one scored forecast packet.

    The import is local to keep the array scorer usable in minimal installs;
    the parent owner remains authoritative for requirements and population
    qualification.  With one real arc this normally returns ``unavailable``
    because the protocol's independent-member floor is deliberately unmet.
    """
    from sim.estimation.forecast_qualification import qualify_forecast_records

    if evidence_class != "known_synthetic_truth" and any(
        packet.get(key) is None for key in ("fit_times_s", "fit_sample_ids", "sample_ids")
    ):
        raise ValueError("empirical qualification requires explicit fit times and fit and forecast sample IDs")
    return qualify_forecast_records(
        as_qualification_records(packet),
        protocol,
        evidence_class=evidence_class,
        reconstructed=True,
    )


def joint_innovation_covariance(
    initial_covariance, transitions, process_covariances, measurement_partials, measurement_covariance
):
    """Predict the stacked measurement error covariance of a frozen forecast.

    Each transition starts at the preceding epoch, first at issue. Process
    increments are independent of each other and the initial error. The
    supplied full measurement noise covariance can correlate any rows, but
    must be independent of state and process errors. Partials are grouped
    by epoch, each with one or more measurement rows. No measurement updates
    occur in this interval.
    """
    prior = _array("initial_covariance", initial_covariance, dimensions=2)
    n = len(prior)
    state = validate_covariance(prior, n, name="initial_covariance")
    transforms = _array("transitions", transitions, dimensions=3)
    count = len(transforms)
    if transforms.shape != (count, n, n) or len(measurement_partials) != count:
        raise ValueError("one state transition, process covariance and measurement block per epoch required")
    increments = _covariance_array("process_covariances", process_covariances, count, n)
    partials = [_array("measurement_partials", block, dimensions=2) for block in measurement_partials]
    if any(block.shape[1] != n for block in partials):
        raise ValueError("measurement partials must match state dimension")
    total = sum(map(len, partials))
    noise = validate_covariance(measurement_covariance, total, name="measurement_covariance")
    projected = np.empty_like(noise)
    history = np.empty((n, total))
    start = 0
    for f, q, h in zip(transforms, increments, partials, strict=True):
        state = f @ state @ f.T + q
        state = (state + state.T) / 2
        end = start + len(h)
        history[:, :start] = f @ history[:, :start]
        history[:, start:end] = state @ h.T
        projected[start:end, :end] = h @ history[:, :end]
        projected[:start, start:end] = projected[start:end, :start].T
        start = end
    return validate_covariance(noise + projected, total, name="joint innovation covariance")


def joint_innovation_covariance_from_initial_partials(
    initial_covariance, prediction_partials, measurement_covariance
):
    """Project a complete prediction differentiated at the fit epoch.

    Each row of prediction_partials is the derivative of a predicted
    measurement with respect to the *initial* state. For example, perturb
    the fit once per column and recompute every retarded count endpoint.
    Propagation is already in these derivatives. Applying another state
    transition or projecting a propagated state covariance double counts it.

    Measurement errors may correlate across rows, independently of the
    initial state. This deterministic forecast includes no process noise.
    For local observation derivatives and interval process increments use
    joint_innovation_covariance instead.
    """
    h = _array("prediction_partials", prediction_partials, dimensions=2)
    count, dimension = h.shape
    prior = validate_covariance(initial_covariance, dimension, name="initial_covariance")
    noise = validate_covariance(measurement_covariance, count, name="measurement_covariance")
    # Long Doppler arcs can have nearly cancelling state and force terms.
    # Form a Gram matrix to preserve symmetry at the scale of the prediction.
    try:
        root = np.linalg.cholesky(prior)
    except np.linalg.LinAlgError:
        # A validated semidefinite prior can have exact constraints. Factor
        # in correlation units to avoid erasing small native-unit variances.
        scale = np.sqrt(prior.diagonal())
        scale[scale == 0] = 1.0
        corr = prior / np.outer(scale, scale)
        eigenvalues, vectors = np.linalg.eigh(0.5 * (corr + corr.T))
        root = scale[:, None] * vectors * np.sqrt(np.maximum(eigenvalues, 0.0))
    mapped = h @ root
    projected = mapped @ mapped.T + noise
    return validate_covariance(projected, count, name="joint innovation covariance")


def score_correlated_innovations(innovations, joint_covariance, *, sample_ids, arc_id):
    """Whiten ordered scalar components of one held-out measurement arc.

    The chi-square reference assumes centered Gaussian errors with covariance
    fixed independently of the observed innovations. Marginal z scores share
    uncertainty. Only the conditional, whitened components contribute to NIS.
    """
    from scipy.stats import chi2

    values = _array("innovations", innovations, dimensions=1)
    count = len(values)
    if not isinstance(arc_id, str) or not arc_id.strip() or isinstance(sample_ids, (str, bytes)):
        raise ValueError("provide a nonempty arc_id and a list of sample IDs")
    ids = _unique_ids(sample_ids, count)
    joint = validate_covariance(joint_covariance, count, name="joint innovation covariance")
    scales = np.sqrt(np.diag(joint))
    if np.any(scales == 0):
        raise ValueError("joint innovation covariance must be positive definite")
    marginal = values / scales
    correlation = joint / np.outer(scales, scales)
    try:
        white = np.linalg.solve(np.linalg.cholesky(correlation), marginal)
    except np.linalg.LinAlgError as exc:
        raise ValueError("joint innovation covariance must be positive definite") from exc
    nis = float(white @ white)
    if not np.isfinite(nis):
        raise ValueError("nonfinite joint NIS")
    lower, upper = float(chi2.cdf(nis, count)), float(chi2.sf(nis, count))
    centered = white - white.mean()
    norm = float(centered @ centered)
    digest = hashlib.sha256(
        json.dumps([arc_id, ids, values.tolist(), joint.tolist()], separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return {
        "arc_id": arc_id,
        "sample_ids": ids,
        "input_sha256": digest,
        "arc_count": 1,
        "claim": "single_arc_diagnostic",
        "dof": count,
        "joint_nis": nis,
        "nis_per_dof": nis / count,
        "lower_tail_probability": lower,
        "upper_tail_probability": upper,
        "two_sided_p": 2 * min(lower, upper),
        "marginal_z": marginal.tolist(),
        "whitened_innovations": white.tolist(),
        "whitened_lag_one": float(centered[1:] @ centered[:-1] / norm) if count > 2 and norm > 0 else None,
    }
