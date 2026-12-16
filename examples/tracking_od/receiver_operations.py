"""Run a durable causal receiver-history operations replay.

The campaign packet is intentionally an issue-time product: it contains the
frozen calibration model, issue timestamps, receiver states, forecast inputs
and source receipts, but no reference truth.  Reference errors are accepted
only by the separate ``score`` command.  This makes the example usable from an
installed OEL wheel without importing private validation code or silently
turning a retrospective product into issue-time information.

Example::

    python examples/tracking_od/receiver_operations.py run campaign.json \
        --output evidence/receiver-operations
    python examples/tracking_od/receiver_operations.py score \
        evidence/receiver-operations scores.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from sim.estimation.receiver_calibration import (
    CausalReceiverCalibrationModel,
    build_matured_receiver_proxies,
    predict_causal_receiver_calibration,
)

CAMPAIGN_SCHEMA = "oel.receiver_operations.campaign.v1"
ISSUE_SCHEMA = "oel.receiver_operations.issue.v1"
SCORE_SCHEMA = "oel.receiver_operations.scores.v1"
RESULT_SCHEMA = "oel.receiver_operations.result.v1"
SCORING_SCHEMA = "oel.receiver_operations.scoring.v1"


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def canonical_digest(value: Any) -> str:
    """Return the digest used by campaign, issue and scoring receipts."""
    return hashlib.sha256(
        json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: str | Path) -> Any:
    location = Path(path)
    try:
        return json.loads(location.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON receipt {location}") from exc


def _write_json(path: str | Path, value: Any) -> None:
    """Atomically write a JSON receipt, retaining complete files on interruption."""
    location = Path(path).expanduser().resolve()
    location.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary_name = tempfile.mkstemp(prefix=f".{location.name}.", dir=location.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, location)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _sealed(value: Any, *, path: str | Path) -> dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get("sha256"), str):
        raise ValueError(f"missing receipt digest in {path}")
    body = dict(value)
    digest = body.pop("sha256")
    if digest != canonical_digest(body):
        raise ValueError(f"changed receipt {path}")
    body["sha256"] = digest
    return body


def _sealed_write(path: str | Path, body: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(_jsonable(body))
    payload["sha256"] = canonical_digest(payload)
    _write_json(path, payload)
    return payload


def _date_key(value: Any) -> str:
    text = str(value)
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError as exc:
        raise ValueError(f"record ID must be an ISO calendar date: {value}") from exc


def _horizon_tuple(value: Any, *, label: str) -> tuple[int, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{label} must be an ordered list of positive integer hours")
    values: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{label} must contain only integer hours")
        values.append(int(item))
    result = tuple(values)
    if not result or any(item <= 0 for item in result) or len(set(result)) != len(result):
        raise ValueError(f"{label} must contain distinct positive integer hours")
    if result != tuple(sorted(result)):
        raise ValueError(f"{label} must be in ascending order")
    return result


def _calendar_gap_dates(dates: Sequence[str]) -> list[str]:
    if not dates:
        return []
    first = date.fromisoformat(dates[0])
    last = date.fromisoformat(dates[-1])
    present = set(dates)
    return [
        (first + timedelta(days=offset)).isoformat()
        for offset in range((last - first).days + 1)
        if (first + timedelta(days=offset)).isoformat() not in present
    ]


def _records(campaign: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw = campaign.get("records")
    if isinstance(raw, Mapping):
        values = []
        for key, raw_record in raw.items():
            if not isinstance(raw_record, Mapping):
                raise ValueError(f"campaign record {key} must be a mapping")
            key_day = _date_key(key)
            record_day = _date_key(raw_record.get("day", key_day))
            if record_day != key_day:
                raise ValueError(f"campaign record key {key_day} disagrees with record day {record_day}")
            values.append((key_day, raw_record))
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        values = []
        for index, raw_record in enumerate(raw):
            if not isinstance(raw_record, Mapping):
                raise ValueError(f"campaign record at list index {index} must be a mapping")
            candidate = raw_record.get("day", raw_record.get("issue_id"))
            if candidate is None:
                raise ValueError(f"campaign record at list index {index} has no date key")
            values.append((_date_key(candidate), raw_record))
    else:
        raise ValueError("campaign records must be a mapping or list")
    result: dict[str, dict[str, Any]] = {}
    for key, raw_record in values:
        day = _date_key(raw_record.get("day", key))
        if day in result:
            raise ValueError(f"duplicate campaign date {day}")
        record = dict(raw_record)
        record["day"] = day
        # Truth is a separate scoring input.  Rejecting these names catches a
        # contaminated portable packet before it reaches the issue owner.
        forbidden = {"errors_m", "truth", "truth_state", "reference", "sp3", "target_error"}
        present = sorted(forbidden & set(record))
        if present:
            raise ValueError(f"issue-time campaign record {day} contains scoring fields: {', '.join(present)}")
        record["status"] = str(record.get("status", "available")).lower()
        if "issue_time_s" not in record:
            if record["status"] not in {"unavailable", "omitted", "rejected", "missing"}:
                raise ValueError(f"available campaign record {day} is missing issue_time_s")
        else:
            try:
                issue_time = float(record["issue_time_s"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"campaign record {day} issue_time_s must be finite") from exc
            if not np.isfinite(issue_time):
                raise ValueError(f"campaign record {day} issue_time_s must be finite")
            record["issue_time_s"] = issue_time
        result[day] = record
    if not result:
        raise ValueError("campaign contains no records")
    ordered = dict(sorted(result.items()))
    previous_time: tuple[float, str] | None = None
    for day, record in ordered.items():
        if "issue_time_s" not in record:
            continue
        current = (float(record["issue_time_s"]), day)
        if previous_time is not None and current[0] <= previous_time[0]:
            raise ValueError(
                "campaign issue_time_s must be strictly increasing by calendar date "
                f"({previous_time[1]}={previous_time[0]}, {day}={current[0]})"
            )
        previous_time = current
    return ordered


def _load_campaign(path: str | Path) -> dict[str, Any]:
    campaign = _sealed(_read_json(path), path=path)
    if campaign.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError(f"expected {CAMPAIGN_SCHEMA}")
    _records(campaign)
    metadata = campaign.get("campaign")
    if not isinstance(metadata, Mapping):
        raise ValueError("portable campaign must contain campaign metadata")
    _horizon_tuple(metadata.get("horizons_h"), label="campaign horizons_h")
    model = campaign.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("portable campaign must embed a serialized calibration model")
    CausalReceiverCalibrationModel.from_mapping(model)
    return campaign


def _load_model(campaign: Mapping[str, Any], model_path: str | Path | None = None) -> CausalReceiverCalibrationModel:
    if model_path is None:
        raw = campaign.get("model")
    else:
        raw = _sealed(_read_json(model_path), path=model_path)
    if not isinstance(raw, Mapping):
        raise ValueError("missing receiver calibration model")
    return CausalReceiverCalibrationModel.from_mapping(raw)


def _model_digest(model: CausalReceiverCalibrationModel) -> str:
    return model.digest


def _issue_storage_bytes(root: Path) -> int:
    """Count the immutable issue packet, excluding later scoring receipts."""
    paths = [root / "manifest.json"]
    issue_dir = root / "issues"
    if issue_dir.exists():
        paths.extend(sorted(issue_dir.glob("*.json")))
    return sum(path.stat().st_size for path in paths if path.is_file())


def _issue_time_digest(issue: Mapping[str, Any]) -> str:
    body = {key: value for key, value in issue.items() if key not in {"score", "issue_elapsed_s", "issue_time_sha256"}}
    return canonical_digest(body)


def _state_forecast_rows(
    records: Mapping[str, Mapping[str, Any]], model: CausalReceiverCalibrationModel
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build causal proxy rows from portable state/forecast inputs.

    A preparation tool may provide an explicitly derived ``proxy`` when its
    coordinate transform is part of the private input receipt.  Otherwise the
    public owner forms the proxy in the declared input coordinates.  No truth
    or future record is consulted here.
    """
    horizon_days = tuple(model.horizon_days)
    rows: list[dict[str, Any]] = []
    state_rows: list[dict[str, Any]] = []
    invalid: dict[str, str] = {}
    for day, record in records.items():
        if record["status"] in {"unavailable", "omitted", "rejected", "missing"}:
            continue
        try:
            issue_time = float(record["issue_time_s"])
            if not np.isfinite(issue_time):
                raise ValueError("issue_time_s must be finite")
            explicit_proxy = record.get("proxy")
            if explicit_proxy is not None:
                proxy = np.asarray(explicit_proxy, dtype=float).reshape(-1)
                if proxy.shape != model.proxy_mean.shape or not np.isfinite(proxy).all():
                    raise ValueError("proxy has the wrong finite dimension")
                rows.append({"issue_id": day, "issue_time_s": issue_time, "proxy": proxy})
                continue
            state = np.asarray(record["state"], dtype=float).reshape(-1)
            if not state.size or not np.isfinite(state).all():
                raise ValueError("state must be a non-empty finite vector")
            raw_forecasts = record["forecasts"]
            if not isinstance(raw_forecasts, Mapping):
                raise ValueError("forecasts must be a horizon mapping")
            forecasts = {}
            for horizon in horizon_days:
                value = raw_forecasts.get(str(horizon), raw_forecasts.get(horizon))
                if value is None:
                    raise ValueError(f"missing {horizon}-day forecast input")
                forecast = np.asarray(value, dtype=float).reshape(-1)
                if forecast.shape != state.shape or not np.isfinite(forecast).all():
                    raise ValueError(f"forecast {horizon}-day input must match the finite state dimension")
                forecasts[horizon] = forecast
            state_rows.append(
                {
                    "issue_id": day,
                    "issue_time_s": issue_time,
                    "state": state,
                    "forecasts": forecasts,
                }
            )
        except (KeyError, TypeError, ValueError) as exc:
            invalid[day] = str(exc)
    # Build each state-derived row from a chronological prefix.  A malformed
    # future row therefore cannot make the public builder reject an otherwise
    # valid earlier prefix, and a bad row is retained as an issue-time
    # rejection rather than silently dropped.
    clean_state_prefix: list[dict[str, Any]] = []
    for row in state_rows:
        day = row["issue_id"]
        clean_state_prefix.append(row)
        try:
            matured = build_matured_receiver_proxies(
                clean_state_prefix,
                horizon_days=horizon_days,
                time_step_s=model.time_step_s,
                include_incomplete=True,
            )
            current = next(item for item in matured if item["issue_id"] == day)
            proxy = current.get("proxy")
            if proxy is not None:
                proxy = np.asarray(proxy, dtype=float).reshape(-1)
                if proxy.shape != model.proxy_mean.shape or not np.isfinite(proxy).all():
                    raise ValueError("matured proxy has the wrong finite dimension")
                current["proxy"] = proxy
            rows.append(current)
        except (KeyError, StopIteration, TypeError, ValueError) as exc:
            invalid[day] = str(exc)
            clean_state_prefix.pop()
    rows.sort(key=lambda row: (row["issue_time_s"], row["issue_id"]))
    return rows, invalid


def _issue_receipt(
    day: str,
    record: Mapping[str, Any],
    model: CausalReceiverCalibrationModel,
    forecast: Mapping[str, Any] | None,
    *,
    reason: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    source = record.get("source", {})
    source_refit = record.get(
        "source_refit_sha256", source.get("refit_sha256") if isinstance(source, Mapping) else None
    )
    issue_inputs = {key: _jsonable(record[key]) for key in ("state", "forecasts", "proxy") if key in record}
    base = {
        "day": day,
        "issued_at": record.get("issue_time_s"),
        "source_parent_sha256": record.get(
            "source_parent_sha256", source.get("parent_sha256") if isinstance(source, Mapping) else None
        ),
        "source_refit_sha256": source_refit,
        "source_status": record.get("source_status", record.get("status")),
        "source_receipt": source,
        "independent_daily_fit": record.get(
            "independent_daily_fit", source.get("independent_daily_fit") if isinstance(source, Mapping) else None
        ),
        "model_sha256": _model_digest(model),
        "status": "rejected",
        "rationale": reason or "forecast unavailable",
        "matured_history_count": 0,
        "forecast_mean": None,
        "forecast_covariance": None,
        "issue_inputs": issue_inputs,
        "issue_elapsed_s": 0.0,
        "score": None,
    }
    if forecast is not None:
        mean = np.asarray(forecast["mean"], dtype=float)
        covariance = np.asarray(forecast["covariance"], dtype=float)
        if mean.ndim != 1 or covariance.shape != (len(mean), len(mean)):
            base["rationale"] = "calibration forecast shape is invalid"
        elif np.isfinite(mean).all() and np.isfinite(covariance).all():
            try:
                np.linalg.cholesky((covariance + covariance.T) * 0.5)
            except np.linalg.LinAlgError:
                base["rationale"] = "calibration forecast covariance is not positive definite"
            else:
                base.update(
                    status="accepted" if int(forecast.get("proxy_count", 0)) else "degraded",
                    rationale=(
                        "matured receiver history available"
                        if int(forecast.get("proxy_count", 0))
                        else "prior-only adaptive history"
                    ),
                    matured_history_count=int(forecast.get("proxy_count", 0)),
                    forecast_mean=mean.tolist(),
                    forecast_covariance=((covariance + covariance.T) * 0.5).tolist(),
                )
        else:
            base["rationale"] = "calibration forecast contains nonfinite values"
    base["issue_elapsed_s"] = time.perf_counter() - started
    base["issue_time_sha256"] = _issue_time_digest(base)
    return base


def _issue_file(path: Path, manifest_sha256: str) -> dict[str, Any]:
    packet = _sealed(_read_json(path), path=path)
    if packet.get("schema") != ISSUE_SCHEMA or packet.get("manifest_sha256") != manifest_sha256:
        raise ValueError(f"issue receipt identity mismatch: {path}")
    issue = packet.get("issue")
    if not isinstance(issue, Mapping) or issue.get("day") is None:
        raise ValueError(f"invalid issue receipt: {path}")
    if issue.get("issue_time_sha256") != _issue_time_digest(issue):
        raise ValueError(f"issue-time digest mismatch: {path}")
    return dict(issue)


def run(
    campaign_path: str | Path,
    output: str | Path,
    *,
    model_path: str | Path | None = None,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """Issue or resume all campaign dates, preserving each file-backed vintage."""
    campaign_path = Path(campaign_path).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    campaign = _load_campaign(campaign_path)
    model = _load_model(campaign, model_path)
    records = _records(campaign)
    dates = list(records)
    protocol_body = {
        "schema": RESULT_SCHEMA,
        "campaign_sha256": campaign["sha256"],
        "campaign_source": campaign.get("campaign", {}).get("source", ""),
        "model_sha256": model.digest,
        "dates": dates,
        "issue_policy": {
            "future_reference_errors_available_at_issue": False,
            "scoring_command_is_separate": True,
            "matured_history_only": True,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    manifest = dict(protocol_body, sha256=canonical_digest(protocol_body))
    if manifest_path.exists():
        existing = _sealed(_read_json(manifest_path), path=manifest_path)
        if existing != manifest:
            raise ValueError("campaign or protocol changed; resume requires the original packet")
    elif any(output.iterdir()):
        raise ValueError("resume directory has files but no matching manifest")
    else:
        _write_json(manifest_path, manifest)
    issue_dir = output / "issues"
    issue_dir.mkdir(exist_ok=True)
    prediction_rows, invalid = _state_forecast_rows(records, model)
    forecast_by_day: dict[str, Mapping[str, Any]] = {}
    if prediction_rows:
        try:
            prediction = predict_causal_receiver_calibration(model, prediction_rows, source=model.source or None)
            forecast_by_day = {str(row["issue_id"]): row for row in prediction["forecasts"]}
        except ValueError as exc:
            # Isolate a failing row by replaying chronological prefixes.  A
            # bad future row must not poison forecasts already issued for
            # earlier dates.  Any row that still fails is retained as a
            # rejected issue below.
            invalid["__prediction__"] = str(exc)
            for index, row in enumerate(prediction_rows):
                try:
                    prefix = predict_causal_receiver_calibration(
                        model, prediction_rows[: index + 1], source=model.source or None
                    )
                    forecast_by_day[str(row["issue_id"])] = prefix["forecasts"][-1]
                except ValueError as row_exc:
                    invalid[str(row["issue_id"])] = str(row_exc)
    issue_rows: dict[str, dict[str, Any]] = {}
    for index, day in enumerate(dates):
        path = issue_dir / f"{day}.json"
        if path.exists():
            issue_rows[day] = _issue_file(path, manifest["sha256"])
            continue
        record = records[day]
        if record.get("status") in {"unavailable", "omitted", "rejected", "missing"}:
            issue = _issue_receipt(day, record, model, None, reason=str(record.get("reason", "source unavailable")))
        elif day in invalid:
            issue = _issue_receipt(day, record, model, None, reason=invalid[day])
        elif "__prediction__" in invalid:
            issue = _issue_receipt(day, record, model, None, reason=invalid["__prediction__"])
        else:
            issue = _issue_receipt(day, record, model, forecast_by_day.get(day))
        _sealed_write(
            path,
            {"schema": ISSUE_SCHEMA, "manifest_sha256": manifest["sha256"], "issue": issue},
        )
        issue_rows[day] = issue
        if stop_after is not None and index + 1 >= stop_after:
            raise RuntimeError("receiver operations replay stopped after requested issue count")
    issues = [issue_rows[day] for day in dates]
    rejected = [issue for issue in issues if issue["status"] == "rejected"]
    calendar_gap_dates = _calendar_gap_dates(dates)
    source_unavailable = [
        issue["day"] for issue in issues if issue.get("source_status") in {"unavailable", "omitted", "missing"}
    ]
    result_body = {
        "schema": RESULT_SCHEMA,
        "manifest_sha256": manifest["sha256"],
        "campaign_sha256": campaign["sha256"],
        "model_sha256": model.digest,
        "campaign": campaign.get("campaign", {}),
        "availability_disclosure": {
            "issue_records_present": dates,
            "missing_issue_dates": calendar_gap_dates,
            "calendar_gap_dates": calendar_gap_dates,
            "calendar_gap_count": len(calendar_gap_dates),
            "source_unavailable_dates": source_unavailable,
            "rejected_issue_dates": [issue["day"] for issue in rejected],
            "exact_arrival_timestamps_available": bool(
                campaign.get("campaign", {}).get("arrival_timestamps_available", False)
            ),
        },
        "causal_audit": {
            "forecast_fields": ["issue_time_s", "state", "forecasts", "proxy"],
            "reference_fields": [],
            "reference_error_visibility_at_issue": False,
            "issue_time_digest_field": "issue_time_sha256",
            "model_source": "sim.estimation.receiver_calibration",
        },
        "calibration_continuity": {
            "history_policy": {
                "window_days": model.window_days,
                "prior_count": model.prior_count,
                "horizon_days": list(model.horizon_days),
            },
            "matured_history_count_by_day": {issue["day"]: issue["matured_history_count"] for issue in issues},
            "prior_only_dates": [issue["day"] for issue in issues if issue["status"] == "degraded"],
            "source_unavailable_dates": source_unavailable,
        },
        "independent_daily_fit": [
            {
                "day": issue["day"],
                "source_status": issue.get("source_status"),
                "fit": issue.get("independent_daily_fit"),
            }
            for issue in issues
        ],
        "issues": issues,
        "metrics": {
            "calendar_days": len(dates),
            "calendar_span_days": (date.fromisoformat(dates[-1]) - date.fromisoformat(dates[0])).days + 1,
            "calendar_gap_count": len(calendar_gap_dates),
            "issues_attempted": len(issues),
            "accepted": sum(issue["status"] == "accepted" for issue in issues),
            "degraded": sum(issue["status"] == "degraded" for issue in issues),
            "rejected": len(rejected),
            "scored_issues": 0,
            "analyst_interventions": 0,
            "operator_minutes": 0.0,
            "staffing_basis": "automated file-backed replay; not a live staffing estimate",
            "median_issue_latency_s": float(np.median([issue["issue_elapsed_s"] for issue in issues]))
            if issues
            else None,
            "p95_issue_latency_s": float(np.percentile([issue["issue_elapsed_s"] for issue in issues], 95))
            if issues
            else None,
            "storage_bytes": 0,
            "storage_basis": "manifest and immutable per-date issue receipts; scoring receipts excluded",
        },
        "limitations": [
            "issue-time campaign packets contain no reference truth",
            "arrival timestamps are disclosed only when the preparation receipt provides them",
            "replay staffing and latency are not live qualification evidence",
        ],
    }
    result_body["metrics"]["storage_bytes"] = _issue_storage_bytes(output)
    result = dict(result_body, sha256=canonical_digest(result_body))
    _write_json(output / "result.json", result)
    return result


def _score_block(error: Any, mean: Any, covariance: Any) -> dict[str, Any]:
    y = np.asarray(error, dtype=float).reshape(-1) - np.asarray(mean, dtype=float).reshape(-1)
    c = np.asarray(covariance, dtype=float)
    if y.shape != (3,) or c.shape != (3, 3) or not np.isfinite(y).all() or not np.isfinite(c).all():
        raise ValueError("score block must contain a finite three-component vector and covariance")
    c = (c + c.T) * 0.5
    try:
        chol = np.linalg.cholesky(c)
    except np.linalg.LinAlgError as exc:
        raise ValueError("score covariance is not positive definite") from exc
    normalized = np.linalg.solve(chol, y)
    sigma = np.sqrt(np.diag(c))
    return {
        "observed_rms_m": float(np.sqrt(np.mean(np.asarray(error, dtype=float).reshape(-1) ** 2))),
        "forecast_rms_m": float(np.sqrt(np.mean(np.asarray(mean, dtype=float).reshape(-1) ** 2))),
        "error_rms_m": float(np.sqrt(np.mean(y**2))),
        "nis": float(normalized @ normalized),
        "nis_per_dof": float((normalized @ normalized) / 3.0),
        "inside_one_sigma": int(np.sum(np.abs(y) <= sigma)),
        "components": y.tolist(),
    }


def _load_scores(path: str | Path) -> dict[str, Any]:
    scores = _sealed(_read_json(path), path=path)
    if scores.get("schema") != SCORE_SCHEMA or not isinstance(scores.get("records"), Mapping):
        raise ValueError(f"expected {SCORE_SCHEMA} with records")
    if not isinstance(scores.get("campaign_sha256"), str) or not scores["campaign_sha256"]:
        raise ValueError("score packet must bind campaign_sha256")
    _horizon_tuple(scores.get("horizons_h"), label="score horizons_h")
    for key, record in scores["records"].items():
        day = _date_key(key)
        if day != key:
            raise ValueError(f"score record key must be canonical ISO date: {key}")
        if not isinstance(record, Mapping):
            raise ValueError(f"score record {day} must be a mapping")
    return scores


def score_campaign(
    campaign_output: str | Path,
    score_input: str | Path,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Score sealed issue receipts with a separate reference-error packet."""
    root = Path(campaign_output).expanduser().resolve()
    result = _sealed(_read_json(root / "result.json"), path=root / "result.json")
    scores = _load_scores(score_input)
    if scores["campaign_sha256"] != result.get("campaign_sha256"):
        raise ValueError("score packet campaign_sha256 does not match the issue campaign")
    score_records = scores["records"]
    issues = result["issues"]
    horizons = _horizon_tuple(result.get("campaign", {}).get("horizons_h"), label="campaign horizons_h")
    score_horizons = _horizon_tuple(scores.get("horizons_h"), label="score horizons_h")
    if score_horizons != horizons:
        raise ValueError("score packet horizons_h order does not match the issue campaign")
    issue_days = {issue["day"] for issue in issues}
    extra_score_dates = sorted(set(score_records) - issue_days)
    if extra_score_dates:
        raise ValueError("score packet contains dates outside the issue campaign: " + ", ".join(extra_score_dates))
    scored_rows = []
    missing = []
    for issue in issues:
        day = issue["day"]
        raw = score_records.get(day)
        if raw is None:
            missing.append({"day": day, "reason": "separate score record unavailable"})
            continue
        if issue["status"] == "rejected" or issue["forecast_mean"] is None:
            missing.append({"day": day, "reason": "issue was rejected before scoring"})
            continue
        if not isinstance(raw, Mapping) or "errors_m" not in raw:
            missing.append({"day": day, "reason": "score record has no errors_m"})
            continue
        errors = np.asarray(raw["errors_m"], dtype=float)
        mean = np.asarray(issue["forecast_mean"], dtype=float).reshape(-1)
        covariance = np.asarray(issue["forecast_covariance"], dtype=float)
        if (
            errors.shape != (len(horizons), 3)
            or mean.shape != (len(horizons) * 3,)
            or covariance.shape != mean.shape + mean.shape
        ):
            missing.append({"day": day, "reason": "score dimensions do not match issue forecast"})
            continue
        blocks = []
        try:
            for index, horizon in enumerate(horizons):
                segment = slice(3 * index, 3 * index + 3)
                block = _score_block(errors[index], mean[segment], covariance[segment, segment])
                block["horizon_h"] = horizon
                blocks.append(block)
        except ValueError as exc:
            missing.append({"day": day, "reason": str(exc)})
            continue
        scored_rows.append(
            {
                "day": day,
                "issue_time_sha256": issue["issue_time_sha256"],
                "score_source": raw.get("source", scores.get("source", {})) if isinstance(raw, Mapping) else {},
                "score": blocks,
            }
        )
    by_horizon = {}
    for horizon in horizons:
        blocks = [block for row in scored_rows for block in row["score"] if block["horizon_h"] == horizon]
        by_horizon[str(horizon)] = {
            "count": len(blocks),
            "mean_nis_per_dof": float(np.mean([block["nis_per_dof"] for block in blocks])) if blocks else None,
            "observed_rms_m": float(np.sqrt(np.mean([block["observed_rms_m"] ** 2 for block in blocks])))
            if blocks
            else None,
            "forecast_error_rms_m": float(np.sqrt(np.mean([block["error_rms_m"] ** 2 for block in blocks])))
            if blocks
            else None,
            "one_sigma_component_fraction": (
                float(sum(block["inside_one_sigma"] for block in blocks) / (3 * len(blocks))) if blocks else None
            ),
        }
    body = {
        "schema": SCORING_SCHEMA,
        "campaign_result_sha256": result["sha256"],
        "score_packet_sha256": scores["sha256"],
        "issues_attempted": len(issues),
        "scored_issues": len(scored_rows),
        "missing_data": missing,
        "horizons": by_horizon,
        "causal_audit": {
            "issue_packet_is_sealed_before_score": True,
            "reference_error_visibility_at_issue": False,
            "score_field": "errors_m",
        },
        "issues": scored_rows,
        "limitations": ["reference scoring is a separate post-issue operation"],
    }
    scored = dict(body, sha256=canonical_digest(body))
    destination = Path(output).expanduser().resolve() if output else root / "scoring.json"
    if destination.exists():
        existing = _sealed(_read_json(destination), path=destination)
        if existing != scored:
            raise ValueError(f"refusing to overwrite changed scoring receipt {destination}")
    else:
        _write_json(destination, scored)
    return scored


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    issue = commands.add_parser("run", help="issue or resume a portable campaign")
    issue.add_argument("campaign", type=Path)
    issue.add_argument("--output", type=Path, required=True)
    issue.add_argument("--model", type=Path)
    score = commands.add_parser("score", help="score sealed issue receipts with a separate packet")
    score.add_argument("campaign_output", type=Path)
    score.add_argument("score_input", type=Path)
    score.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "run":
        result = run(args.campaign, args.output, model_path=args.model)
    else:
        result = score_campaign(args.campaign_output, args.score_input, args.output)
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key in {"schema", "sha256", "metrics", "scored_issues", "issues_attempted", "horizons"}
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
