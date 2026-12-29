"""Executable receipt adapter for causal receiver-history calibration.

The receipt adapter is the public YAML/Python boundary around
``sim.estimation.receiver_calibration``.  It owns source selection, source
digests, the small JSON authoring conveniences used by the operations
packets, and serialization of a frozen model.  It does not implement a
second estimator.

The adapter accepts either already-matured rows::

    {"issue_id": "d-04", "issue_time_s": 345600,
     "proxy": [...], "target_error": [...]}

or daily receiver issue rows with ``state`` and ``forecasts``.  The latter
are converted to causal matured proxies by the maintained estimation owner.
The retained operations packet form (``records`` keyed by date and a
``predictors`` mapping) is also accepted without importing the private
validation driver.

``apply_receiver_calibration_forecast`` is the intentionally small bridge
used by the precision-Earth receiver forecast.  It checks that the history
is an issue-time prefix, discards only pre-training history, and delegates
the prediction to the frozen source-bound model.  Reference errors are
never read by that bridge.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

import numpy as np

from sim.estimation.receiver_calibration import (
    CausalReceiverCalibrationModel,
    _receiver_horizons,
    build_matured_receiver_proxies,
    fit_causal_receiver_calibration,
)

METHODS = ("receiver_calibration",)
SCHEMA = "oel.od_receiver_calibration_receipt.v1"

_MISSING = object()
_SOURCE_FIELDS = (
    "records_source",
    "training_source",
    "development_source",
    "observations",
    "records",
    "training",
    "development",
    "source",
)
_HISTORY_FIELDS = ("history_source", "matured_history_source", "history", "forecast_history")
_MODEL_FIELDS = ("model_source", "calibration_profile", "profile", "model")
_SECTIONS = {"fit", "calibration", "prediction", "forecast"}
_SETTING_FIELDS = {
    *_SOURCE_FIELDS,
    *_HISTORY_FIELDS,
    *_MODEL_FIELDS,
    "source_id",
    "source_identity",
    "operation",
    "mode",
    "window_days",
    "prior_count",
    "horizon_days",
    "time_step_s",
    "residual_estimator",
    "purge_window_days",
    "minimum_records",
    "finite_training",
    "include_incomplete",
    "fit_until_s",
    "fit_until",
    "fit_issue_ids",
    "issue_id",
    "transform",
    "state_key",
    "forecasts_key",
    "records_data",
    "history_data",
    "model_data",
    "output_filename",
    "fit",
    "calibration",
    "prediction",
    "forecast",
}
_SECTION_FIELDS = {
    "window_days",
    "prior_count",
    "horizon_days",
    "time_step_s",
    "residual_estimator",
    "purge_window_days",
    "minimum_records",
    "finite_training",
    "include_incomplete",
    "fit_until_s",
    "fit_until",
    "fit_issue_ids",
    "issue_id",
    "transform",
    "state_key",
    "forecasts_key",
    "source_id",
    "source_identity",
}


def _json(value: Any) -> Any:
    """Return strict JSON-compatible values and reject non-finite numbers."""

    # Importing numpy here would make the receipt boundary needlessly heavy;
    # the owner already returns ordinary lists.  This small recursive helper
    # also handles scalar values emitted by callers using numpy.
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, bytearray)):
        try:
            return _json(value.tolist())
        except (TypeError, ValueError):
            pass
    if isinstance(value, Mapping):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if isinstance(value, (bool, str, int)) or value is None:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("receiver calibration evidence cannot contain nonfinite values")
        return value
    # numpy scalar values expose ``item`` but not all third-party objects do.
    item = getattr(value, "item", None)
    if callable(item):
        return _json(item())
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(_json(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _canonical_method(method: str) -> str:
    if not isinstance(method, str) or not method.strip():
        raise ValueError("orbit_determination.method must be a non-empty string")
    candidate = method.strip().lower().replace("-", "_")
    if candidate not in METHODS:
        raise ValueError(f"unsupported receiver-calibration method {method!r}; choose from {METHODS}")
    return candidate


def _source_manifest(sources: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    if not isinstance(sources, Mapping):
        raise ValueError("sources must be a mapping of logical IDs to resolved Path objects")
    manifest: dict[str, dict[str, Any]] = {}
    for raw_name, raw_path in sources.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("source IDs must be non-empty strings")
        if not isinstance(raw_path, Path):
            raise ValueError(f"source {raw_name!r} must be a resolved pathlib.Path")
        path = raw_path.expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"source {raw_name!r} is not an available file: {path}")
        data = path.read_bytes()
        manifest[raw_name] = {
            "path": str(path),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    return manifest


def _read_source(path: Path) -> Any:
    if path.suffix.lower() != ".json":
        raise ValueError(f"receiver calibration source must be UTF-8 JSON: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"source is not valid UTF-8 JSON: {path}") from exc


def _candidate_source(
    settings: Mapping[str, Any],
    sources: Mapping[str, Path],
    fields: Sequence[str],
    *,
    required: bool,
    label: str,
    fallback: str | None = None,
) -> tuple[str, Path] | None:
    """Resolve one logical source without accepting arbitrary filesystem paths."""

    for field in fields:
        value = settings.get(field)
        if not isinstance(value, str) or not value.strip():
            if value is not None and not isinstance(value, (Mapping, list, tuple)):
                raise ValueError(f"settings.{field} must name a declared data source")
            continue
        name = value.strip()
        if name not in sources:
            # ``source`` can be an analyst's binding ID rather than a source
            # selector.  It is safe to defer that ambiguity when one source
            # remains; multiple sources must be named explicitly.
            if field == "source" and len(sources) == 1:
                break
            raise ValueError(f"settings.{field} refers to undeclared data source {name!r}")
        return name, sources[name]
    if fallback is not None and fallback in sources:
        return fallback, sources[fallback]
    if len(sources) == 1:
        name = next(iter(sources))
        return name, sources[name]
    if required:
        raise ValueError(f"receiver calibration requires a {label} source")
    return None


def _inline_records(settings: Mapping[str, Any], *, history: bool = False) -> Any:
    fields = ("history_data", "history") if history else ("records_data", "records")
    for field in fields:
        value = settings.get(field, _MISSING)
        if value is not _MISSING and not isinstance(value, str):
            return value
    return _MISSING


def _inline_model(settings: Mapping[str, Any]) -> Mapping[str, Any] | None:
    for field in ("model_data", "model"):
        value = settings.get(field)
        if isinstance(value, Mapping):
            return value
    return None


def _source_payload(
    settings: Mapping[str, Any],
    sources: Mapping[str, Path],
    *,
    history: bool = False,
    required: bool = True,
    fallback: str | None = None,
) -> tuple[Any, str | None, Path | None]:
    # Only an omitted history may default to another archive. An explicit
    # null selector or payload must never change which observations are used.
    if history and any(settings.get(field, _MISSING) is None for field in ("history_data", *_HISTORY_FIELDS)):
        raise ValueError("receiver calibration prediction history cannot be null")
    inline = _inline_records(settings, history=history)
    if inline is not _MISSING:
        return inline, None, None
    fields = _HISTORY_FIELDS if history else _SOURCE_FIELDS
    selected = _candidate_source(
        settings,
        sources,
        fields,
        required=required,
        label="history" if history else "records",
        fallback=fallback,
    )
    if selected is None:
        return None, None, None
    name, path = selected
    payload = _read_source(path)
    if history and payload is None:
        raise ValueError("receiver calibration prediction history cannot be null")
    return payload, name, path


def _model_payload(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> tuple[Any, str | None, Path | None]:
    inline = _inline_model(settings)
    if inline is not None:
        return inline, None, None
    selected = _candidate_source(
        settings,
        sources,
        _MODEL_FIELDS,
        required=True,
        label="calibration-model",
    )
    assert selected is not None
    name, path = selected
    return _read_source(path), name, path


def _time_seconds(value: Any, *, name: str = "issue_time") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite time")
    if isinstance(value, (int, float)):
        value = float(value)
    else:
        text = str(value).strip()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                parsed = datetime.combine(date.fromisoformat(text), time.min)
            except ValueError as exc:
                raise ValueError(f"{name} must be numeric or ISO date/time") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        value = parsed.timestamp()
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _record_list(payload: Any) -> list[dict[str, Any]]:
    """Extract issue rows from the public and retained packet shapes."""

    if isinstance(payload, Mapping):
        raw = _MISSING
        for field in ("records", "issues", "proxies", "history"):
            if field in payload:
                raw = payload[field]
                break
        if raw is _MISSING:
            # A single issue row is useful in the Python API and makes a small
            # receipt easy to author.
            if any(field in payload for field in ("proxy", "state", "predictors", "issue_time", "issue_time_s")):
                raw = [payload]
            else:
                raise ValueError("receiver calibration source must contain records, issues or proxies")
    else:
        raw = payload
    rows: list[dict[str, Any]] = []
    if isinstance(raw, Mapping):
        iterable = raw.items()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        iterable = enumerate(raw)
    else:
        raise ValueError("receiver calibration records must be a list or mapping")
    for key, value in iterable:
        if not isinstance(value, Mapping):
            raise ValueError(f"receiver record {key!r} must be a mapping")
        row = {str(name): item for name, item in value.items()}
        row.setdefault("issue_id", str(key))
        predictors = row.get("predictors")
        if isinstance(predictors, Mapping):
            # This is the public shape used by the retained operations packet;
            # the conversion is deliberately structural and contains no
            # validation-driver import.
            row.setdefault("issue_time", predictors.get("issue", predictors.get("issue_time")))
            row.setdefault("state", predictors.get("state"))
            daily = predictors.get("daily", {})
            if isinstance(daily, Mapping):
                daily_one = daily.get(1, daily.get("1"))
                daily_two = daily.get(2, daily.get("2"))
            elif isinstance(daily, Sequence) and not isinstance(daily, (str, bytes, bytearray)):
                daily_one = daily[1] if len(daily) > 1 else None
                daily_two = daily[2] if len(daily) > 2 else None
            else:
                daily_one = daily_two = None
            forecasts = {1: predictors.get("forecast24"), 2: daily_one, 3: daily_two}
            row.setdefault("forecasts", forecasts)
            if "target_error" not in row and "errors_m" in row:
                row["target_error"] = row["errors_m"]
        if "issue_time_s" not in row and "issue_time" not in row and "issued_at" in row:
            row["issue_time"] = row["issued_at"]
        rows.append(row)
    if not rows:
        raise ValueError("receiver calibration source contains no records")
    return rows


def _settings_value(settings: Mapping[str, Any], field: str, default: Any = None) -> Any:
    if field in settings:
        return settings[field]
    for section in ("calibration", "fit", "prediction", "forecast"):
        value = settings.get(section)
        if isinstance(value, Mapping) and field in value:
            return value[field]
    return default


def _mode(settings: Mapping[str, Any]) -> str:
    value = _settings_value(settings, "mode", _settings_value(settings, "operation", "fit"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("receiver calibration mode must be fit, apply or fit_and_predict")
    value = value.strip().lower().replace("-", "_")
    aliases = {
        "calibrate": "fit",
        "predict": "apply",
        "fit_apply": "fit_and_predict",
        "calibrate_and_predict": "fit_and_predict",
    }
    value = aliases.get(value, value)
    if value not in {"fit", "apply", "fit_and_predict"}:
        raise ValueError("receiver calibration mode must be fit, apply or fit_and_predict")
    return value


def _horizons(settings: Mapping[str, Any]) -> tuple[int, ...]:
    value = _settings_value(settings, "horizon_days", (1, 2, 3))
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError("horizon_days must be a non-empty list of distinct positive integers")
    return _receiver_horizons(value)


def _time_step(settings: Mapping[str, Any]) -> float:
    value = _settings_value(settings, "time_step_s", 86_400.0)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError("time_step_s must be finite and positive")
    return float(value)


def _transform_name(settings: Mapping[str, Any]) -> str:
    value = _settings_value(settings, "transform", "identity")
    if value is None:
        return "identity"
    if not isinstance(value, str) or value.strip().lower() not in {
        "identity",
        "position_difference",
        "position_error",
        "state_difference",
    }:
        raise ValueError("transform must be identity/position_difference/position_error/state_difference")
    return value.strip().lower()


def _proxy_transform(settings: Mapping[str, Any]):
    name = _transform_name(settings)
    if name in {"identity", "state_difference"}:
        return None
    if name in {"position_difference", "position_error"}:
        if name == "position_error":
            # This named transform is the public equivalent
            # of the retained operations packet's position-error convention:
            # ECI difference -> local RIC rectangular -> curvilinear meters.
            # Import lazily so identity/state-only receipts do not pay for
            # frame helpers.
            from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_to_curv

            def position_error(forecast: Any, state: Any) -> list[float]:
                chief = np.asarray(forecast, dtype=float)
                other = np.asarray(state, dtype=float)
                if chief.size < 6 or other.size < 6:
                    raise ValueError("position_error requires six-component Cartesian states")
                if float(chief[:3] @ other[:3]) <= 0.0:
                    raise ValueError("position_error requires states in the same local chart")
                difference = eci_relative_to_ric_rect(other, chief)
                return (-ric_rect_to_curv(difference, float(np.linalg.norm(chief[:3])))[:3] * 1000.0).tolist()

            return position_error

        def position_difference(forecast: Any, state: Any) -> list[float]:
            predicted = list(forecast)
            current = list(state)
            if len(predicted) < 3 or len(current) < 3:
                raise ValueError("position_difference requires at least three state components")
            return [float(predicted[index]) - float(current[index]) for index in range(3)]

        return position_difference
    raise AssertionError(name)


def _prepared_rows(
    settings: Mapping[str, Any],
    payload: Any,
    *,
    for_fit: bool,
    model: CausalReceiverCalibrationModel | None = None,
) -> list[dict[str, Any]]:
    rows = _record_list(payload)
    # A mature row is intentionally recognized by the presence of ``proxy``;
    # its value may be None only for prediction startup rows.
    mature_flags = ["proxy" in row for row in rows]
    if any(mature_flags) and not all(mature_flags):
        raise ValueError("receiver records must either all contain proxy or all contain state/forecasts")
    if all(mature_flags):
        result = []
        for row in rows:
            copy = dict(row)
            if "issue_time_s" not in copy and "issue_time" not in copy:
                raise ValueError("matured receiver records require issue_time_s or issue_time")
            result.append(copy)
        return result
    # Named transforms are deliberately limited at the YAML boundary.  The
    # owner always computes forecast minus receiver state; richer coordinate
    # transforms belong in the input packet or Python API.
    # Raw history must mature on the same grid and in the same feature order
    # as the frozen model, including when the caller omits those settings.
    if model is not None:
        if (
            _settings_value(settings, "horizon_days", _MISSING) is not _MISSING
            and _horizons(settings) != model.horizon_days
        ):
            raise ValueError("horizon_days must match the frozen receiver model")
        if (
            _settings_value(settings, "time_step_s", _MISSING) is not _MISSING
            and _time_step(settings) != model.time_step_s
        ):
            raise ValueError("time_step_s must match the frozen receiver model")
        settings = {**settings, "horizon_days": model.horizon_days, "time_step_s": model.time_step_s}
    transform = _proxy_transform(settings)
    return build_matured_receiver_proxies(
        rows,
        horizon_days=_horizons(settings),
        time_step_s=_time_step(settings),
        state_key=str(_settings_value(settings, "state_key", "state")),
        forecasts_key=str(_settings_value(settings, "forecasts_key", "forecasts")),
        transform=transform,
        include_incomplete=not for_fit or bool(_settings_value(settings, "include_incomplete", False)),
    )


def _binding(settings: Mapping[str, Any], payload: Any, logical_name: str | None) -> str:
    explicit = _settings_value(settings, "source_id", _settings_value(settings, "source_identity"))
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip():
            raise ValueError("source_id must be a non-empty string")
        return explicit.strip()
    if isinstance(payload, Mapping) and isinstance(payload.get("source"), str) and payload["source"].strip():
        return str(payload["source"]).strip()
    return "" if logical_name is None else str(logical_name)


def _prediction_binding(
    settings: Mapping[str, Any], payload: Any, logical_name: str | None, model: CausalReceiverCalibrationModel
) -> str:
    """Resolve application identity without confusing source roles.

    A YAML study commonly declares the frozen model as ``profile`` and the
    issue sequence as ``history``.  Those logical source IDs are different
    names even when the model is explicitly bound to the same archive.  An
    explicit ``source_id`` or payload ``source`` wins; otherwise the frozen
    model's own binding is the only safe default.
    """

    explicit = _settings_value(settings, "source_id", _settings_value(settings, "source_identity"))
    if explicit is not None:
        return str(explicit)
    if isinstance(payload, Mapping) and isinstance(payload.get("source"), str) and payload["source"].strip():
        return str(payload["source"]).strip()
    if model.source:
        return model.source
    return "" if logical_name is None else str(logical_name)


def _model_from_payload(payload: Any) -> CausalReceiverCalibrationModel:
    if not isinstance(payload, Mapping):
        raise ValueError("receiver calibration model source must be a mapping")
    candidate: Any = payload
    for field in ("model", "receiver_calibration", "profile"):
        nested = payload.get(field)
        if isinstance(nested, Mapping) and "gain" in nested:
            candidate = nested
            break
    return CausalReceiverCalibrationModel.from_mapping(candidate)


def _fit_rows(settings: Mapping[str, Any], payload: Any) -> list[dict[str, Any]]:
    rows = _prepared_rows(settings, payload, for_fit=True)
    fit_ids = _settings_value(settings, "fit_issue_ids")
    if fit_ids is not None:
        if not isinstance(fit_ids, Sequence) or isinstance(fit_ids, (str, bytes, bytearray)):
            raise ValueError("fit_issue_ids must be a list of issue IDs")
        wanted = {str(item) for item in fit_ids}
        rows = [row for row in rows if str(row.get("issue_id")) in wanted]
    boundary = _settings_value(settings, "fit_until_s", _settings_value(settings, "fit_until"))
    if boundary is not None:
        cutoff = _time_seconds(boundary, name="fit_until")
        rows = [row for row in rows if _time_seconds(row.get("issue_time_s", row.get("issue_time"))) <= cutoff]
    if not rows:
        raise ValueError("fit selection contains no receiver records")
    return rows


def _fit_model(settings: Mapping[str, Any], payload: Any, logical_name: str | None) -> CausalReceiverCalibrationModel:
    rows = _fit_rows(settings, payload)
    estimator = _settings_value(settings, "residual_estimator", "sample")
    if not isinstance(estimator, str):
        raise ValueError("residual_estimator must be sample, leave_one_issue_out or purged")
    return fit_causal_receiver_calibration(
        rows,
        window_days=float(_settings_value(settings, "window_days", 56.0)),
        prior_count=int(_settings_value(settings, "prior_count", 7)),
        horizon_days=_horizons(settings),
        time_step_s=_time_step(settings),
        residual_estimator=estimator,
        purge_window_days=_settings_value(settings, "purge_window_days"),
        source=_binding(settings, payload, logical_name),
        minimum_records=int(_settings_value(settings, "minimum_records", 10)),
    )


def _history_for_prediction(
    model: CausalReceiverCalibrationModel,
    settings: Mapping[str, Any],
    payload: Any,
    *,
    source: str | None,
    latest_time_s: float | None = None,
    same_fit_input: bool = False,
) -> tuple[list[dict[str, Any]], str | None]:
    rows = _prepared_rows(settings, payload, for_fit=False, model=model)
    if model.source and source is None:
        source = model.source
    if source is not None and model.source and source != model.source:
        raise ValueError("receiver calibration source does not match the frozen model")
    training_ids = set(model.training_issue_ids)
    # Mature raw histories before splitting. Only the archive used in this fit
    # can contain its training rows, and only at their original issue times.
    fitted = dict(zip(model.training_issue_ids, model.training_times_s, strict=True)) if same_fit_input else {}
    cutoff = model.training_end_s + max(model.horizon_days) * model.time_step_s
    selected: list[dict[str, Any]] = []
    for row in rows:
        issue_id = str(row.get("issue_id"))
        issue_time = _time_seconds(row.get("issue_time_s", row.get("issue_time")))
        if latest_time_s is not None and issue_time > latest_time_s + 1.0e-9:
            raise ValueError("receiver calibration history contains a future issue record")
        if fitted.get(issue_id) == issue_time:
            continue
        if issue_id in training_ids:
            raise ValueError("receiver calibration history overlaps frozen training IDs")
        if issue_time <= cutoff:
            # Old prefix rows are not usable as adaptive history after the
            # frozen purge interval.  Dropping them is safe and lets a full
            # archive be supplied without accidentally reusing development
            # observations.
            continue
        # Keep the model owner's exclusions when projecting mature rows to proxies.
        if str(row.get("status", "scored")).lower() in {"unavailable", "omitted", "rejected"}:
            continue
        selected.append(
            {
                "issue_id": issue_id,
                "issue_time_s": issue_time,
                "proxy": row.get("proxy"),
            }
        )
    selected.sort(key=lambda row: (row["issue_time_s"], row["issue_id"]))
    return selected, source


def apply_receiver_calibration_forecast(
    forecast: Mapping[str, Any],
    model: CausalReceiverCalibrationModel | Mapping[str, Any] | Path | str,
    matured_history: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    source: str | None = None,
    issue_id: str | None = None,
    issue_time_s: float | str | None = None,
    finite_training: bool = False,
) -> dict[str, Any]:
    """Attach one causal calibrated receiver forecast to a precision forecast.

    Parameters are intentionally data-only so the callable can be used by
    the precision-Earth receipt without importing a YAML driver.  ``forecast``
    must contain ``forecast_origin_s`` and, when present, all ``times_s`` must
    be strictly after that origin.  ``matured_history`` may be either the
    normalized proxy rows or raw state/forecast issue rows.  Rows after the
    issue time are rejected; rows inside the frozen training/purge interval
    are ignored after their training-ID overlap is checked.

    The physical state covariance is not silently altered: the empirical
    receiver-product mean/covariance can be in RTN, daily blocks, or another
    analyst-declared space.  It is attached under ``receiver_calibration``
    with its source and model digest for the caller to consume explicitly.
    """

    if not isinstance(forecast, Mapping):
        raise TypeError("forecast must be a mapping")
    if isinstance(model, CausalReceiverCalibrationModel):
        normalized_model = model
    elif isinstance(model, (Path, str)):
        normalized_model = _model_from_payload(_read_source(Path(model).expanduser().resolve()))
    else:
        normalized_model = CausalReceiverCalibrationModel.from_mapping(model)
    if issue_time_s is None:
        issue_time_s = forecast.get("forecast_origin_s")
    if issue_time_s is None:
        raise ValueError("forecast requires forecast_origin_s or issue_time_s")
    origin = _time_seconds(issue_time_s, name="forecast_origin_s")
    if forecast.get("forecast_origin_s") is not None and origin != _time_seconds(
        forecast["forecast_origin_s"], name="forecast_origin_s"
    ):
        raise ValueError("issue_time_s must match forecast_origin_s")
    times = forecast.get("times_s")
    if times is not None:
        if not isinstance(times, Sequence) or isinstance(times, (str, bytes, bytearray)):
            raise ValueError("forecast.times_s must be a sequence")
        numeric_times = [_time_seconds(item, name="forecast time") for item in times]
        if (
            not numeric_times
            or any(item <= origin for item in numeric_times)
            or any(a >= b for a, b in zip(numeric_times, numeric_times[1:]))
        ):
            raise ValueError("precision forecast times must be strictly after forecast origin")
    if source is None:
        source = forecast.get("source") or forecast.get("source_id")
    if normalized_model.source and source is None:
        source = normalized_model.source
    if normalized_model.source and str(source) != normalized_model.source:
        raise ValueError("receiver calibration source does not match the frozen model")

    # Normalize history through the same source-independent path as the
    # receipt adapter.  A direct callable receives mature rows most often,
    # but accepting raw daily rows keeps precision-Earth integration simple.
    history_payload: Any = matured_history if isinstance(matured_history, Mapping) else list(matured_history)
    chosen_id = issue_id or forecast.get("issue_id") or forecast.get("forecast_issue_id")
    if chosen_id is None:
        chosen_id = f"precision-{origin:.9f}"
    chosen_id = str(chosen_id)
    history, source = _history_for_prediction(
        normalized_model,
        {},
        history_payload,
        source=source,
        latest_time_s=origin,
    )
    current = [row for row in history if abs(float(row["issue_time_s"]) - origin) <= 1.0e-9]
    if current:
        if len(current) != 1 or current[0]["issue_id"] != chosen_id:
            raise ValueError("matured receiver history has a conflicting issue at forecast origin")
    else:
        history.append({"issue_id": chosen_id, "issue_time_s": origin, "proxy": None})
        history.sort(key=lambda row: (row["issue_time_s"], row["issue_id"]))
    predicted = normalized_model.predict(
        history,
        finite_training=bool(finite_training),
        source=source,
    )
    selected = next((row for row in predicted["forecasts"] if row["issue_id"] == chosen_id), None)
    if selected is None:  # pragma: no cover - the current row is inserted above.
        raise ValueError("receiver calibration did not produce the requested issue forecast")
    result = deepcopy(dict(forecast))
    result["receiver_calibration"] = {
        "schema_version": predicted["schema_version"],
        "model_sha256": predicted["model_sha256"],
        "source": predicted.get("source", ""),
        "issue_id": selected["issue_id"],
        "issue_time_s": selected["issue_time_s"],
        "proxy_count": selected["proxy_count"],
        "mean": selected["mean"],
        "covariance": selected["covariance"],
        "history_basis": "matured_issue_prefix",
        "causal": True,
    }
    return result


# Descriptive aliases keep the bridge easy to discover while retaining one
# implementation owner.
apply_calibrated_receiver_forecast = apply_receiver_calibration_forecast
apply_receiver_calibration = apply_receiver_calibration_forecast


def _validate_settings(settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    config = _mapping(settings, "analysis.orbit_determination")
    if "method" in config:
        raise ValueError("receipt adapter settings must exclude analysis.orbit_determination.method")
    unknown = sorted(set(config) - _SETTING_FIELDS)
    if unknown:
        raise ValueError(f"unknown receiver calibration settings: {', '.join(unknown)}")
    for section in _SECTIONS:
        value = config.get(section)
        if value is not None:
            nested = _mapping(value, f"settings.{section}")
            extra = sorted(set(nested) - _SECTION_FIELDS)
            if extra:
                raise ValueError(f"unknown receiver calibration {section} settings: {', '.join(extra)}")
    _source_manifest(sources)
    mode = _mode(config)
    if mode in {"fit", "fit_and_predict"}:
        _horizons(config)
        payload, _, _ = _source_payload(config, sources, required=True)
        # This performs structural normalization and catches missing target
        # errors before a run can create a partial receipt.
        rows = _fit_rows(config, payload)
        if any("target_error" not in row and "error" not in row for row in rows):
            raise ValueError("receiver calibration fit records require target_error")
        _transform_name(config)
    if mode == "apply":
        model_payload, _, _ = _model_payload(config, sources)
        model = _model_from_payload(model_payload)
        history_payload, _, _ = _source_payload(
            config,
            sources,
            history=True,
            required=True,
            fallback=None,
        )
        _prepared_rows(config, history_payload, for_fit=False, model=model)
        declared = _settings_value(config, "source_id", _settings_value(config, "source_identity"))
        if model.source and declared is not None and str(declared) != model.source:
            raise ValueError("source_id does not match the frozen receiver model")
    return config


def validate(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> None:
    """Validate a receiver-calibration receipt without writing or running it."""

    canonical = _canonical_method(method)
    config = _validate_settings(settings, sources)
    if _mode(config) == "fit_and_predict":
        _source_payload(config, sources, history=True, required=False)
    assert canonical == METHODS[0]


def _base_result(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path]) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "method": method,
        "status": "completed",
        "settings": _json(settings),
        "sources": _source_manifest(sources),
        "settings_sha256": _digest(settings),
    }


def _run_predictions(
    settings: Mapping[str, Any],
    model: CausalReceiverCalibrationModel,
    payload: Any,
    *,
    source: str | None,
    same_fit_input: bool = False,
) -> dict[str, Any]:
    history, source = _history_for_prediction(
        model, settings, payload, source=source, same_fit_input=same_fit_input
    )
    if not history:
        raise ValueError("no receiver issue records remain after the frozen training/purge interval")
    return model.predict(
        history,
        finite_training=bool(_settings_value(settings, "finite_training", False)),
        source=source,
    )


def run(method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], output_dir: Path) -> dict[str, Any]:
    """Fit/apply a causal receiver model and write a portable JSON receipt."""

    canonical = _canonical_method(method)
    config = _validate_settings(settings, sources)
    if not isinstance(output_dir, Path):
        raise ValueError("output_dir must be a pathlib.Path")
    output = output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    mode = _mode(config)
    result = _base_result(canonical, config, sources)

    model: CausalReceiverCalibrationModel
    model_source_name: str | None = None
    if mode in {"fit", "fit_and_predict"}:
        records_payload, model_source_name, _ = _source_payload(config, sources, required=True)
        model = _fit_model(config, records_payload, model_source_name)
    else:
        model_payload, model_source_name, _ = _model_payload(config, sources)
        model = _model_from_payload(model_payload)

    result["model"] = model.to_mapping(include_digest=True)
    result["model_sha256"] = model.digest
    result["source_binding"] = model.source
    result["owner"] = "sim.estimation.receiver_calibration"
    result["causal_policy"] = {
        "matured_history_only": True,
        "future_issue_records_rejected": True,
        "training_issue_overlap_rejected": True,
        "reference_errors_consumed": False,
    }

    if mode == "fit_and_predict":
        history_payload, history_name, _ = _source_payload(config, sources, history=True, required=False)
        same_fit_input = history_payload is None or (history_name is not None and history_name == model_source_name)
        if same_fit_input:
            history_payload, history_name = records_payload, model_source_name
        result["forecasts"] = _run_predictions(
            config,
            model,
            history_payload,
            source=_prediction_binding(config, history_payload, history_name, model),
            same_fit_input=same_fit_input,
        )
    elif mode == "apply":
        history_payload, history_name, _ = _source_payload(config, sources, history=True, required=True)
        result["forecasts"] = _run_predictions(
            config,
            model,
            history_payload,
            source=_prediction_binding(config, history_payload, history_name, model),
        )

    model_path = output / "receiver_calibration.json"
    model_path.write_text(
        json.dumps(_json(model.to_mapping(include_digest=True)), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result["model_file"] = str(model_path)
    output_file = output / str(config.get("output_filename", "receiver_calibration_receipt.json"))
    result["output_file"] = str(output_file)
    result["evidence_sha256"] = _digest(result)
    output_file.write_text(
        json.dumps(_json(result), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return _json(result)


__all__ = [
    "METHODS",
    "SCHEMA",
    "apply_calibrated_receiver_forecast",
    "apply_receiver_calibration",
    "apply_receiver_calibration_forecast",
    "run",
    "validate",
]
