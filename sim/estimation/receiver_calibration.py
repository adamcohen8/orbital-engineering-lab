"""Causal receiver-history calibration for empirical forecast covariance.

This module calibrates a *forecast of the orbit-product error*, rather than
the physical orbit estimator or its process noise.  A model is fitted on
independent development issue records.  At a later issue time it may use
only forecast-to-receiver discrepancies that have matured by that time.  The
model is deliberately opt-in and serializable so a saved profile can be
audited without importing a validation driver.

The input vectors are in an analyst-declared common coordinate system.  For
orbital work, callers should form the local RTN or other appropriate error
coordinates before passing them here.  This owner does not silently rotate,
scale, or interpret a state vector.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import numpy as np

from .covariance import validate_covariance

RECEIVER_CALIBRATION_SCHEMA_VERSION = "oel.receiver_calibration.v1"


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("receiver calibration values must be finite")
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _time_seconds(value: Any, *, name: str = "issue_time") -> float:
    """Normalize a numeric or ISO date/time issue stamp to seconds.

    Numeric values are already seconds.  Dates are interpreted at UTC
    midnight.  A caller using daily integer epochs can set ``time_step_s`` in
    :func:`build_matured_receiver_proxies` and in the profile's records.
    """

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite time")
    if isinstance(value, (int, float, np.integer, np.floating)):
        value = float(value)
    else:
        text = str(value).strip()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                parsed = datetime.combine(date.fromisoformat(text), datetime.min.time())
            except ValueError as exc:
                raise ValueError(f"{name} must be numeric or ISO date/time") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        value = parsed.timestamp()
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _vector(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float).reshape(-1)
    if not array.size or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite non-empty vector")
    return array


def _matrix(value: Any, dimension: int, name: str, *, positive: bool = True) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (dimension, dimension) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite {dimension}x{dimension} matrix")
    array = 0.5 * (array + array.T)
    validate_covariance(array, dimension, name=name)
    if positive:
        try:
            np.linalg.cholesky(array)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"{name} must be positive definite") from exc
    return array


def _record_id(record: Mapping[str, Any], index: int) -> str:
    value = record.get("issue_id", record.get("id", index))
    text = str(value).strip()
    if not text:
        raise ValueError("issue IDs must be non-empty")
    return text


def _normalize_proxy_rows(records: Sequence[Mapping[str, Any]], *, require_error: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_times: set[float] = set()
    proxy_dimension = error_dimension = None
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError("receiver issue records must be mappings")
        if str(record.get("status", "scored")).lower() in {"unavailable", "omitted", "rejected"}:
            continue
        issue_id = _record_id(record, index)
        issue_time = _time_seconds(record.get("issue_time_s", record.get("issue_time")))
        if issue_id in seen_ids or issue_time in seen_times:
            raise ValueError("receiver issue IDs and times must be unique")
        seen_ids.add(issue_id)
        seen_times.add(issue_time)
        proxy = _vector(record.get("proxy"), f"proxy for {issue_id}")
        if proxy_dimension is None:
            proxy_dimension = len(proxy)
        if len(proxy) != proxy_dimension:
            raise ValueError("all receiver proxy vectors must have one dimension")
        row: dict[str, Any] = {"issue_id": issue_id, "issue_time_s": issue_time, "proxy": proxy}
        if "target_error" in record or "error" in record:
            error = _vector(record.get("target_error", record.get("error")), f"target_error for {issue_id}")
            if error_dimension is None:
                error_dimension = len(error)
            if len(error) != error_dimension:
                raise ValueError("all receiver target-error vectors must have one dimension")
            row["target_error"] = error
        elif require_error:
            raise ValueError(f"training record {issue_id} is missing target_error")
        rows.append(row)
    rows.sort(key=lambda row: (row["issue_time_s"], row["issue_id"]))
    if not rows:
        raise ValueError("at least one scored receiver issue record is required")
    if require_error and any("target_error" not in row for row in rows):
        raise ValueError("every training record must have target_error")
    return rows


def _normalize_prediction_rows(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize issue rows while retaining not-yet-matured proxies."""

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_times: set[float] = set()
    dimension = None
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError("receiver issue records must be mappings")
        if str(record.get("status", "scored")).lower() in {"unavailable", "omitted", "rejected"}:
            continue
        issue_id = _record_id(record, index)
        issue_time = _time_seconds(record.get("issue_time_s", record.get("issue_time")))
        if issue_id in seen_ids or issue_time in seen_times:
            raise ValueError("receiver issue IDs and times must be unique")
        seen_ids.add(issue_id)
        seen_times.add(issue_time)
        raw_proxy = record.get("proxy")
        proxy = None if raw_proxy is None else _vector(raw_proxy, f"proxy for {issue_id}")
        if proxy is not None:
            if dimension is None:
                dimension = len(proxy)
            if len(proxy) != dimension:
                raise ValueError("all receiver proxy vectors must have one dimension")
        rows.append({"issue_id": issue_id, "issue_time_s": issue_time, "proxy": proxy})
    rows.sort(key=lambda row: (row["issue_time_s"], row["issue_id"]))
    if not rows:
        raise ValueError("at least one scored receiver issue record is required")
    return rows


def _receiver_horizons(values: Sequence[int]) -> tuple[int, ...]:
    message = "horizon_days must contain distinct positive integers"
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(message)
    horizons = []
    for value in values:
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(value) or value != np.floor(value):
                raise ValueError(message)
        elif isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, (int, np.integer)):
            raise ValueError(message)
        horizons.append(int(value))
    if not horizons or len(set(horizons)) != len(horizons) or min(horizons) <= 0:
        raise ValueError(message)
    return tuple(horizons)


def build_matured_receiver_proxies(
    records: Sequence[Mapping[str, Any]],
    *,
    horizon_days: Sequence[int] = (1, 2, 3),
    time_step_s: float = 86_400.0,
    state_key: str = "state",
    forecasts_key: str = "forecasts",
    transform: Callable[[np.ndarray, np.ndarray], Sequence[float]] | None = None,
    include_incomplete: bool = False,
) -> list[dict[str, Any]]:
    """Build issue-time proxy rows from matured forecasts.

    Each record supplies a current receiver ``state`` and a mapping of
    forecast horizon to predicted state.  A current row can use a previous
    forecast only after the exact horizon has elapsed.  ``transform`` receives
    ``(forecast_state, current_receiver_state)`` and may convert the
    difference into RTN or another analyst-declared coordinate system.
    """

    horizons = _receiver_horizons(horizon_days)
    step = float(time_step_s)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("time_step_s must be finite and positive")
    prepared = []
    by_time: dict[float, dict[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError("receiver issue records must be mappings")
        if str(record.get("status", "scored")).lower() in {"unavailable", "omitted", "rejected"}:
            continue
        issue_id = _record_id(record, index)
        issue_time = _time_seconds(record.get("issue_time_s", record.get("issue_time")))
        if issue_time in by_time:
            raise ValueError("receiver issue times must be unique")
        state = _vector(record.get(state_key), f"{state_key} for {issue_id}")
        raw_forecasts = record.get(forecasts_key)
        if not isinstance(raw_forecasts, Mapping):
            raise ValueError(f"{forecasts_key} for {issue_id} must be a horizon mapping")
        forecasts = {}
        for horizon in horizons:
            value = raw_forecasts.get(horizon, raw_forecasts.get(str(horizon)))
            if value is not None:
                forecast = _vector(value, f"forecast {horizon} for {issue_id}")
                if len(forecast) != len(state):
                    raise ValueError("forecast and receiver states must have one dimension")
                forecasts[horizon] = forecast
        row = dict(record)
        row.update(issue_id=issue_id, issue_time_s=issue_time, state=state, forecasts=forecasts)
        prepared.append(row)
        by_time[issue_time] = row
    prepared.sort(key=lambda row: (row["issue_time_s"], row["issue_id"]))
    result: list[dict[str, Any]] = []
    for current in prepared:
        pieces = []
        source_ids = []
        for horizon in horizons:
            prior = by_time.get(current["issue_time_s"] - horizon * step)
            if prior is None or horizon not in prior["forecasts"]:
                break
            predicted = prior["forecasts"][horizon]
            if transform is None and predicted.shape != current["state"].shape:
                raise ValueError("matured forecast and current receiver state must have matching dimensions")
            piece = (
                predicted - current["state"]
                if transform is None
                else _vector(transform(predicted.copy(), current["state"].copy()), "transformed receiver proxy")
            )
            pieces.append(piece)
            source_ids.append(prior["issue_id"])
        if len(pieces) != len(horizons):
            if include_incomplete:
                row = {"issue_id": current["issue_id"], "issue_time_s": current["issue_time_s"], "proxy": None}
                if "target_error" in current:
                    row["target_error"] = current["target_error"]
                result.append(row)
            continue
        row = {
            "issue_id": current["issue_id"],
            "issue_time_s": current["issue_time_s"],
            "proxy": np.concatenate(pieces),
        }
        if "target_error" in current:
            row["target_error"] = current["target_error"]
        row["proxy_source_issue_ids"] = source_ids
        result.append(row)
    if not result:
        raise ValueError("no complete matured receiver proxy records were available")
    return result


def _design(proxy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = proxy.mean(axis=0)
    centered = proxy - mean
    design = np.column_stack((np.ones(len(proxy)), centered))
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("receiver proxy design is rank deficient")
    covariance = np.cov(proxy, rowvar=False, ddof=1)
    covariance = _matrix(covariance, proxy.shape[1], "proxy covariance")
    return mean, design, covariance


def leave_one_issue_out_covariance(
    proxy: Sequence[Sequence[float]], target_error: Sequence[Sequence[float]]
) -> np.ndarray:
    """Estimate residual covariance from leave-one-issue-out predictions."""

    x = np.asarray(proxy, dtype=float)
    y = np.asarray(target_error, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("proxy and target_error must be matching two-dimensional arrays")
    mean, design, _ = _design(x)
    if len(x) <= design.shape[1] + 1:
        raise ValueError("leave-one-issue-out calibration needs more records than fitted parameters")
    q, _ = np.linalg.qr(design, mode="reduced")
    leverage = np.sum(q * q, axis=1)
    if np.any(leverage >= 1.0 - 1.0e-10):
        raise ValueError("leave-one-issue-out calibration has a unit-leverage issue")
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coefficients
    errors = residual / (1.0 - leverage)[:, None]
    return _matrix(np.cov(errors, rowvar=False, ddof=1), y.shape[1], "leave-one-issue-out residual covariance")


def purged_residual_covariance(
    issue_times_s: Sequence[float],
    proxy: Sequence[Sequence[float]],
    target_error: Sequence[Sequence[float]],
    *,
    purge_window_s: float,
) -> np.ndarray:
    """Estimate residual covariance while excluding nearby issue records."""

    times = np.asarray(issue_times_s, dtype=float).reshape(-1)
    x = np.asarray(proxy, dtype=float)
    y = np.asarray(target_error, dtype=float)
    if len(times) != len(x) or len(x) != len(y) or len(times) < 3:
        raise ValueError("purged calibration arrays must have matching nonempty lengths")
    window = float(purge_window_s)
    if not np.isfinite(window) or window < 0.0:
        raise ValueError("purge_window_s must be finite and nonnegative")
    errors = []
    for index, time in enumerate(times):
        keep = np.abs(times - time) > window
        if np.count_nonzero(keep) <= x.shape[1] + 1:
            raise ValueError("purged calibration leaves too few records for one issue")
        design = np.column_stack((np.ones(np.count_nonzero(keep)), x[keep] - x[keep].mean(axis=0)))
        if np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError("purged receiver proxy design is rank deficient")
        coefficients, *_ = np.linalg.lstsq(design, y[keep], rcond=None)
        point = np.concatenate(([1.0], x[index] - x[keep].mean(axis=0)))
        errors.append(y[index] - point @ coefficients)
    return _matrix(np.cov(np.asarray(errors), rowvar=False, ddof=1), y.shape[1], "purged residual covariance")


@dataclass(frozen=True)
class CausalReceiverCalibrationModel:
    """Frozen causal map from matured receiver history to product error."""

    training_issue_ids: tuple[str, ...]
    training_times_s: tuple[float, ...]
    proxy_mean: np.ndarray
    proxy_covariance: np.ndarray
    gain: np.ndarray
    residual_mean: np.ndarray
    residual_covariance: np.ndarray
    window_days: float = 56.0
    prior_count: int = 7
    horizon_days: tuple[int, ...] = (1, 2, 3)
    time_step_s: float = 86_400.0
    residual_estimator: str = "sample"
    source: str = ""
    schema_version: str = RECEIVER_CALIBRATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        ids = tuple(str(v) for v in self.training_issue_ids)
        times = tuple(float(v) for v in self.training_times_s)
        if not ids or len(ids) != len(set(ids)) or len(times) != len(ids) or not np.all(np.isfinite(times)):
            raise ValueError("training issue IDs and times must be finite and distinct")
        proxy_mean = _vector(self.proxy_mean, "proxy_mean")
        proxy_cov = _matrix(self.proxy_covariance, len(proxy_mean), "proxy_covariance")
        gain = np.asarray(self.gain, dtype=float)
        residual_mean = _vector(self.residual_mean, "residual_mean")
        if gain.shape != (len(residual_mean), len(proxy_mean)) or not np.all(np.isfinite(gain)):
            raise ValueError("gain must match residual and proxy dimensions")
        residual_cov = _matrix(self.residual_covariance, len(residual_mean), "residual_covariance")
        horizons = _receiver_horizons(self.horizon_days)
        if self.schema_version != RECEIVER_CALIBRATION_SCHEMA_VERSION:
            raise ValueError("unsupported receiver calibration schema")
        if self.residual_estimator not in {"sample", "leave_one_issue_out", "purged"}:
            raise ValueError("unsupported residual estimator")
        if int(self.prior_count) < 1 or float(self.window_days) <= 0.0 or float(self.time_step_s) <= 0.0:
            raise ValueError("window_days, prior_count and time_step_s must be positive")
        object.__setattr__(self, "training_issue_ids", ids)
        object.__setattr__(self, "training_times_s", times)
        object.__setattr__(self, "proxy_mean", proxy_mean)
        object.__setattr__(self, "proxy_covariance", proxy_cov)
        object.__setattr__(self, "gain", gain.copy())
        object.__setattr__(self, "residual_mean", residual_mean)
        object.__setattr__(self, "residual_covariance", residual_cov)
        object.__setattr__(self, "horizon_days", horizons)
        object.__setattr__(self, "window_days", float(self.window_days))
        object.__setattr__(self, "prior_count", int(self.prior_count))
        object.__setattr__(self, "time_step_s", float(self.time_step_s))
        object.__setattr__(self, "source", str(self.source))

    @property
    def training_end_s(self) -> float:
        return max(self.training_times_s)

    @property
    def digest(self) -> str:
        return _digest(self.to_mapping(include_digest=False))

    def to_mapping(self, *, include_digest: bool = True) -> dict[str, Any]:
        value = {
            "schema_version": self.schema_version,
            "training_issue_ids": list(self.training_issue_ids),
            "training_times_s": list(self.training_times_s),
            "training_end_s": self.training_end_s,
            "proxy_mean": self.proxy_mean.tolist(),
            "proxy_covariance": self.proxy_covariance.tolist(),
            "gain": self.gain.tolist(),
            "residual_mean": self.residual_mean.tolist(),
            "residual_covariance": self.residual_covariance.tolist(),
            "window_days": self.window_days,
            "prior_count": self.prior_count,
            "horizon_days": list(self.horizon_days),
            "time_step_s": self.time_step_s,
            "residual_estimator": self.residual_estimator,
            "source": self.source,
        }
        if include_digest:
            value["sha256"] = _digest(value)
        return value

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> CausalReceiverCalibrationModel:
        if not isinstance(mapping, Mapping):
            raise TypeError("receiver calibration model must be a mapping")
        value = dict(mapping)
        digest = value.pop("sha256", None)
        if digest is not None and digest != _digest(value):
            raise ValueError("receiver calibration model digest mismatch")
        allowed = {
            "schema_version",
            "training_issue_ids",
            "training_times_s",
            "training_end_s",
            "proxy_mean",
            "proxy_covariance",
            "gain",
            "residual_mean",
            "residual_covariance",
            "window_days",
            "prior_count",
            "horizon_days",
            "time_step_s",
            "residual_estimator",
            "source",
        }
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"unknown receiver calibration fields: {', '.join(unknown)}")
        value.pop("training_end_s", None)
        return cls(**value)

    def predict(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        finite_training: bool = False,
        source: str | None = None,
    ) -> dict[str, Any]:
        """Predict means and covariance using causal, already matured history."""

        if source is not None and self.source and str(source) != self.source:
            raise ValueError("receiver calibration source does not match the frozen model")
        rows = _normalize_prediction_rows(records)
        if any(row["issue_time_s"] <= self.training_end_s + max(self.horizon_days) * self.time_step_s for row in rows):
            raise ValueError("forecast issue records overlap the training or purge interval")
        if set(row["issue_id"] for row in rows) & set(self.training_issue_ids):
            raise ValueError("forecast issue IDs overlap training")
        xmean = self.proxy_mean
        xcov = self.proxy_covariance
        gain = self.gain
        output = []
        matured: list[tuple[float, np.ndarray]] = []
        history_window_s = (self.window_days + max(self.horizon_days)) * self.time_step_s
        for row in rows:
            # The current matured proxy is available at the issue time.  Sort
            # order ensures no later record can enter the current update.
            if row["proxy"] is not None:
                if row["proxy"].shape != xmean.shape:
                    raise ValueError(
                        f"receiver proxy dimension for {row['issue_id']} must match the frozen model ({len(xmean)})"
                    )
                matured.append((row["issue_time_s"], row["proxy"]))
            recent = [proxy for issue_time, proxy in matured if row["issue_time_s"] - issue_time < history_window_s]
            if recent:
                recent_array = np.asarray(recent)
                weight = self.prior_count / (self.prior_count + len(recent_array))
                center = weight * xmean + (1.0 - weight) * recent_array.mean(axis=0)
                scatter = weight * (xcov + np.outer(xmean - center, xmean - center))
                scatter += (1.0 - weight) * (recent_array - center).T @ (recent_array - center) / len(recent_array)
            else:
                center, scatter = xmean, xcov
            covariance = self.residual_covariance + gain @ scatter @ gain.T
            if finite_training:
                p = len(xmean) + 1
                n = len(self.training_issue_ids)
                leverage = 1.0 / n + np.trace(np.linalg.solve(xcov, scatter)) / (n - 1)
                if n <= p:
                    raise ValueError("finite-training correction needs residual degrees of freedom")
                covariance = covariance * (1.0 + leverage) * (n - 1) / (n - p)
            covariance = _matrix(covariance, len(self.residual_mean), "forecast covariance")
            mean = self.residual_mean + gain @ center
            output.append(
                {
                    "issue_id": row["issue_id"],
                    "issue_time_s": row["issue_time_s"],
                    "proxy_count": len(recent),
                    "mean": mean.tolist(),
                    "covariance": covariance.tolist(),
                }
            )
        return {
            "schema_version": self.schema_version,
            "model_sha256": self.digest,
            "source": self.source,
            "forecasts": output,
        }


def fit_causal_receiver_calibration(
    records: Sequence[Mapping[str, Any]],
    *,
    window_days: float = 56.0,
    prior_count: int = 7,
    horizon_days: Sequence[int] = (1, 2, 3),
    time_step_s: float = 86_400.0,
    residual_estimator: str = "sample",
    purge_window_days: float | None = None,
    source: str = "",
    minimum_records: int = 10,
) -> CausalReceiverCalibrationModel:
    """Fit a causal receiver-history model on development records only."""

    horizon_days = _receiver_horizons(horizon_days)
    rows = _normalize_proxy_rows(records, require_error=True)
    if len(rows) < max(int(minimum_records), 2):
        raise ValueError("insufficient independent receiver development records")
    x = np.asarray([row["proxy"] for row in rows])
    y = np.asarray([row["target_error"] for row in rows])
    xmean, design, xcov = _design(x)
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("receiver proxy design is rank deficient")
    # The design is centered for numerical conditioning.  Store the
    # uncentered intercept so prediction at a proxy ``x`` is
    # ``residual_mean + gain @ x``.
    gain = coefficients[1:].T
    intercept = coefficients[0] - gain @ xmean
    residual = y - (intercept + x @ gain.T)
    estimator = str(residual_estimator).strip().lower()
    if estimator == "sample":
        residual_cov = _matrix(np.cov(residual, rowvar=False, ddof=1), y.shape[1], "residual covariance")
    elif estimator == "leave_one_issue_out":
        residual_cov = leave_one_issue_out_covariance(x, y)
    elif estimator == "purged":
        purge_days = max(float(purge_window_days if purge_window_days is not None else max(horizon_days)), 0.0)
        residual_cov = purged_residual_covariance(
            [row["issue_time_s"] for row in rows], x, y, purge_window_s=purge_days * float(time_step_s)
        )
    else:
        raise ValueError("residual_estimator must be sample, leave_one_issue_out or purged")
    return CausalReceiverCalibrationModel(
        training_issue_ids=tuple(row["issue_id"] for row in rows),
        training_times_s=tuple(row["issue_time_s"] for row in rows),
        proxy_mean=xmean,
        proxy_covariance=xcov,
        gain=gain,
        residual_mean=intercept,
        residual_covariance=residual_cov,
        window_days=window_days,
        prior_count=prior_count,
        horizon_days=horizon_days,
        time_step_s=time_step_s,
        residual_estimator=estimator,
        source=source,
    )


def predict_causal_receiver_calibration(
    model: CausalReceiverCalibrationModel | Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    finite_training: bool = False,
    source: str | None = None,
) -> dict[str, Any]:
    """Apply a frozen model to strictly later issue records."""

    normalized = (
        model
        if isinstance(model, CausalReceiverCalibrationModel)
        else CausalReceiverCalibrationModel.from_mapping(model)
    )
    return normalized.predict(records, finite_training=finite_training, source=source)


__all__ = [
    "RECEIVER_CALIBRATION_SCHEMA_VERSION",
    "CausalReceiverCalibrationModel",
    "build_matured_receiver_proxies",
    "fit_causal_receiver_calibration",
    "leave_one_issue_out_covariance",
    "predict_causal_receiver_calibration",
    "purged_residual_covariance",
]
