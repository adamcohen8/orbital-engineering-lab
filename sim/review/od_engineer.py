"""Engineer-facing review of one issued orbit determination solution.

This module is deliberately an auditor.  It reads a completed OD result and
does not run an estimator, alter observations, or infer values that the result
does not contain.  The output is a compact, content-addressed review packet
that separates three kinds of evidence:

* solution evidence from the estimator's retained records,
* predicted covariance growth and quality gates, and
* realized forecast scores against a supplied reference packet.

The last category is optional.  A solution without a reference can still be
reviewed, but it cannot receive an empirical accuracy disposition.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA = "oel.od_engineer_review.v1"
OD_ENGINEER_REVIEW_SCHEMA = SCHEMA
_DISPOSITIONS = {"accepted", "degraded", "review_required", "rejected", "stale", "unobservable"}


def _canonical(value: Any) -> Any:
    # Dense retained covariances contain mostly plain JSON numbers. Keep
    # subclasses on the original conversion path, including NumPy scalars.
    kind = type(value)
    if kind is float and math.isfinite(value):
        return value
    if kind is int or kind is str or kind is bool or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("OD review cannot contain non-finite numbers")
    return value


def _digest(value: Any) -> str:
    raw = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _array(value: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return result


def _records(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    records = result.get("records")
    if not isinstance(records, list):
        raise ValueError("OD result records must be a list")
    rows = [row for row in records if isinstance(row, Mapping)]
    if len(rows) != len(records):
        raise ValueError("OD result records must be objects")
    return rows


def _receipt_rows(value: Any) -> list[Mapping[str, Any]]:
    if isinstance(value, list):
        return [row for row in value if isinstance(row, Mapping)]
    if isinstance(value, Mapping) and isinstance(value.get("records"), list):
        return [row for row in value["records"] if isinstance(row, Mapping)]
    return []


def _normalize_result_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Accept a retained continuous result or a standalone receipt envelope.

    Receipt adapters intentionally keep their direct producer payload under
    ``solver_report``.  This adapter only promotes rows that already carry
    state/covariance semantics; a measurement covariance or a scalar range
    covariance is never re-labelled as an orbital state covariance.
    """

    result = dict(raw)
    direct = result.get("solver_report")
    if isinstance(direct, Mapping):
        for key, value in direct.items():
            result.setdefault(key, value)
        result["_review_receipt"] = {
            "status": "standalone_solver_report",
            "method": result.get("method"),
            "solver_report_schema": direct.get("schema"),
            "solver_report_keys": sorted(str(key) for key in direct),
        }
    records = _receipt_rows(result.get("records"))
    if not records:
        records = _receipt_rows(result.get("fit"))
    if records:
        result["records"] = records
    else:
        # A geodetic precision receipt, for example, has a valid solver report
        # and holdout residuals but deliberately no state covariance.  Keep it
        # reviewable while making the missing uncertainty evidence explicit.
        result["records"] = []
    holdout = result.get("holdout")
    holdout_rows = _receipt_rows(holdout)
    if holdout_rows:
        result["holdout"] = holdout_rows
    elif "holdout" not in result:
        result["holdout"] = []
    if not str(result.get("object_id", "")).strip():
        solver_object_id = direct.get("object_id") if isinstance(direct, Mapping) else None
        result["object_id"] = str(
            solver_object_id or result.get("method", "standalone-od")
        )

    # Preserve forecast rows supplied by a receipt under the same explicit
    # source key used by the operations path when they contain full state and
    # covariance.  Incomplete scalar/measurement forecasts remain visible in
    # ``receipt_forecasts`` but are not promoted into covariance growth.
    forecast_candidates = result.get("operational_ephemeris")
    if not isinstance(forecast_candidates, list):
        forecast_candidates = result.get("forecasts", [])
    if isinstance(forecast_candidates, list):
        result["receipt_forecasts"] = [dict(row) for row in forecast_candidates if isinstance(row, Mapping)]
        complete = [
            row
            for row in result["receipt_forecasts"]
            if all(key in row for key in ("time_s", "state", "covariance"))
        ]
        if complete and len(complete) == len(result["receipt_forecasts"]) and "operational_ephemeris" not in result:
            result["operational_ephemeris"] = complete
    if "tracking_audit" not in result:
        observations = result.get("observations")
        observation_rows = observations if isinstance(observations, list) else []
        residual_rows = result.get("residuals") if isinstance(result.get("residuals"), list) else []
        residual_by_id = {
            str(row.get("measurement_id", row.get("observation_id", row.get("sample_id", "")))): row
            for row in residual_rows
            if isinstance(row, Mapping)
        }
        audit_rows = []
        for row in observation_rows:
            if not isinstance(row, Mapping):
                continue
            identifier = str(row.get("measurement_id", row.get("observation_id", row.get("sample_id", ""))))
            residual = residual_by_id.get(identifier, {}) if identifier else {}
            partition = row.get("partition", residual.get("partition"))
            accepted = row.get("measurement_accepted", residual.get("measurement_accepted", row.get("assimilated")))
            if partition == "holdout" or row.get("disposition") == "scored_holdout":
                decision = "withheld"
            elif partition == "excluded" or row.get("disposition") == "excluded":
                decision = "excluded"
            elif accepted is False:
                decision = "rejected" if partition == "fit" else "unclassified"
            elif accepted is True or row.get("disposition") == "used_for_fit":
                decision = "accepted"
            else:
                decision = "unclassified"
            values = residual.get("residual", residual.get("innovation"))
            normalized = residual.get("normalized", residual.get("normalized_residual"))
            if values is None and row.get("residual") is not None:
                values = row["residual"]
            if normalized is None and row.get("normalized") is not None:
                normalized = row["normalized"]
            components = row.get("components", [row.get("measurement_type", row.get("kind", "measurement"))])
            if not isinstance(components, list):
                components = [components]
            audit = {
                "measurement_id": identifier or f"observation-{len(audit_rows):06d}",
                "station_id": row.get("station_id", row.get("station")),
                "pass_id": row.get("pass_id", row.get("arc_id")),
                "signal_id": row.get("signal_id", row.get("channel", row.get("measurement_type"))),
                "kind": row.get("kind", row.get("measurement_type")),
                "time_s": row.get("time_s", row.get("elapsed_s")),
                "partition": partition or ("fit" if accepted is True else "unassigned"),
                "decision": row.get("decision", decision),
                "components": [str(component) for component in components],
            }
            if values is not None:
                audit["residual"] = values if isinstance(values, list) else [values]
            if normalized is not None:
                audit["normalized"] = normalized if isinstance(normalized, list) else [normalized]
            audit_rows.append(audit)
        if audit_rows:
            result["tracking_audit"] = {"rows": audit_rows, "source": "standalone_receipt"}
    return result


def _state_cov(row: Mapping[str, Any], state_key: str, covariance_key: str) -> tuple[np.ndarray, np.ndarray] | None:
    if state_key not in row or covariance_key not in row:
        return None
    state = _array(row[state_key], state_key)
    covariance = _array(row[covariance_key], covariance_key)
    if state.ndim != 1 or state.size < 6 or covariance.shape != (state.size, state.size):
        raise ValueError(f"{state_key} and {covariance_key} must contain a six-state prefix and matching covariance")
    if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-14):
        raise ValueError(f"{covariance_key} must be symmetric")
    if np.min(np.linalg.eigvalsh(covariance)) < -1e-12:
        raise ValueError(f"{covariance_key} must be positive semidefinite")
    return state, covariance


def _parameter_names(result: Mapping[str, Any], dimension: int | None = None) -> list[str]:
    """Return the estimator's declared state order without inventing labels."""

    identifiability = result.get("identifiability")
    candidates = []
    if isinstance(identifiability, Mapping):
        candidates = identifiability.get("parameter_order", [])
    if not candidates:
        candidates = result.get("parameter_order", [])
    names = [str(value) for value in candidates] if isinstance(candidates, list) else []
    if dimension is not None and len(names) < dimension:
        names.extend(f"state_{index}" for index in range(len(names), dimension))
    return names[:dimension] if dimension is not None else names


def _ric_sigmas(state: np.ndarray, covariance: np.ndarray) -> tuple[list[float], list[float]] | None:
    """Project the Cartesian covariance with OEL's authoritative RTN basis.

    The basis and units intentionally come from the forecast-verification owner;
    this review layer does not maintain a second frame implementation.  The
    velocity values are the inertial velocity covariance projected onto the
    same instantaneous RTN axes, matching the existing covariance diagnostics
    convention.
    """

    try:
        from sim.estimation.forecast_verification import _rtn_matrix

        basis = _rtn_matrix(state[:6])
    except (ImportError, ValueError, np.linalg.LinAlgError):
        return None
    position = basis @ covariance[:3, :3] @ basis.T
    velocity = basis @ covariance[3:6, 3:6] @ basis.T
    return (
        (1000.0 * np.sqrt(np.maximum(np.diag(position), 0.0))).tolist(),
        (1000.0 * np.sqrt(np.maximum(np.diag(velocity), 0.0))).tolist(),
    )


def _state_growth(
    records: Sequence[Mapping[str, Any]],
    state_key: str,
    covariance_key: str,
    *,
    parameter_names: Sequence[str] = (),
) -> list[dict[str, Any]]:
    growth = []
    for row in records:
        pair = _state_cov(row, state_key, covariance_key)
        if pair is None:
            continue
        state, covariance = pair
        time_s = _number(row.get("time_s", row.get("elapsed_s")), "record time_s")
        position = covariance[:3, :3]
        velocity = covariance[3:6, 3:6]
        row_out = {
            "time_s": time_s,
            "position_rss_sigma_m": float(1000.0 * np.sqrt(max(np.trace(position), 0.0))),
            "velocity_rss_sigma_m_s": float(1000.0 * np.sqrt(max(np.trace(velocity), 0.0))),
            "position_sigma_m": (1000.0 * np.sqrt(np.maximum(np.diag(position), 0.0))).tolist(),
            "velocity_sigma_m_s": (1000.0 * np.sqrt(np.maximum(np.diag(velocity), 0.0))).tolist(),
            "state_key": state_key,
            "state_dimension": int(state.size),
        }
        ric = _ric_sigmas(state, covariance)
        if ric is not None:
            row_out.update(
                position_rtn_sigma_m=ric[0],
                velocity_rtn_sigma_m_s=ric[1],
                position_rtn_rss_sigma_m=float(np.linalg.norm(ric[0])),
                velocity_rtn_rss_sigma_m_s=float(np.linalg.norm(ric[1])),
                ric_convention="instantaneous RTN axes; inertial velocity covariance projected onto RTN",
            )
        else:
            row_out["ric_status"] = "unavailable_degenerate_or_invalid_orbit"
        names = list(parameter_names)
        if len(names) < state.size:
            names.extend(f"state_{index}" for index in range(len(names), state.size))
        if state.size > 6:
            row_out["parameter_sigma"] = [
                {"index": index, "name": names[index], "sigma": float(np.sqrt(max(covariance[index, index], 0.0)))}
                for index in range(6, state.size)
            ]
        else:
            row_out["parameter_sigma"] = []
        growth.append(row_out)
    return growth


def _growth_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    state_keys: Sequence[tuple[str, str]],
    parameter_names: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Normalize one of the several retained forecast row layouts."""

    growth = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        for state_key, covariance_key in state_keys:
            if state_key in row and covariance_key in row:
                growth.extend(_state_growth([row], state_key, covariance_key, parameter_names=parameter_names))
                break
    return growth


def _terminal_growth(rows: Sequence[Mapping[str, Any]], growth: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """A partial history is useful, but its last complete pair may be an earlier epoch."""
    if not growth or not rows or not isinstance(rows[-1], Mapping):
        return {}
    state_key = growth[-1]["state_key"]
    covariance_key = state_key.removesuffix("state") + "covariance"
    if state_key not in rows[-1] or covariance_key not in rows[-1]:
        return {}
    return growth[-1]


def _numeric_values(value: Any, name: str) -> list[float]:
    """Read a scalar/vector numeric field; nonnumeric audit labels are absent."""

    if value is None or isinstance(value, (str, bytes, Mapping)):
        return []
    try:
        values = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return []
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a finite scalar or vector")
    return values.tolist()


def _first_numeric(row: Mapping[str, Any], fields: Sequence[str], name: str) -> list[float]:
    for field in fields:
        if field in row:
            values = _numeric_values(row.get(field), field)
            if values:
                return values
    return []


def _measurement_group_labels(row: Mapping[str, Any], count: int) -> list[str]:
    components = row.get("components")
    if isinstance(components, list) and len(components) == count:
        return [str(value) for value in components]
    component = row.get("component", row.get("channel", row.get("signal_id", row.get("kind", "value"))))
    if count == 1:
        return [str(component)]
    return [f"component_{index}" for index in range(count)]


def _fit_postfit_values(row: Mapping[str, Any], count: int, *, postfit: bool) -> list[float]:
    fields = (
        ("postfit_residual", "postfit_innovation", "fit_residual", "postfit")
        if postfit
        else ("prefit_residual", "prefit_innovation", "residual", "innovation")
    )
    values = _first_numeric(row, fields, "postfit residual" if postfit else "prefit residual")
    return values if len(values) == count else values[:count] if len(values) > count else []


def _fit_postfit_normalized(row: Mapping[str, Any], count: int, *, postfit: bool) -> list[float]:
    fields = (
        ("postfit_normalized", "postfit_normalized_residual", "postfit_whitened_residual")
        if postfit
        else ("prefit_normalized", "prefit_normalized_residual", "normalized", "normalized_residual", "whitened_residual")
    )
    values = _first_numeric(row, fields, "postfit normalized residual" if postfit else "prefit normalized residual")
    return values if len(values) == count else values[:count] if len(values) > count else []


def _residual_statistics(values: Sequence[float], normalized: Sequence[float]) -> dict[str, Any]:
    residual = np.asarray(values, dtype=float)
    z_values = np.asarray(normalized, dtype=float)
    return {
        "count": int(residual.size),
        "rms": float(np.sqrt(np.mean(residual**2))) if residual.size else None,
        "mean": float(np.mean(residual)) if residual.size else None,
        "normalized_count": int(z_values.size),
        "normalized_rms": float(np.sqrt(np.mean(z_values**2))) if z_values.size else None,
        "normalized_mean": float(np.mean(z_values)) if z_values.size else None,
    }


def _grouped_residuals(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, dict[str, dict[str, list[float]]]] = {
        key: defaultdict(lambda: {"prefit": [], "postfit": [], "prefit_normalized": [], "postfit_normalized": []})
        for key in ("station", "pass", "channel", "component")
    }
    all_prefit: list[float] = []
    all_postfit: list[float] = []
    all_prefit_normalized: list[float] = []
    all_postfit_normalized: list[float] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        prefit = _first_numeric(row, ("prefit_residual", "prefit_innovation", "residual", "innovation"), "prefit residual")
        count = len(prefit)
        postfit = _fit_postfit_values(row, count, postfit=True) if count else []
        prefit_z = _fit_postfit_normalized(row, count, postfit=False) if count else []
        postfit_z = _fit_postfit_normalized(row, count, postfit=True) if count else []
        if not prefit and not postfit:
            continue
        labels = _measurement_group_labels(row, count or len(postfit) or 1)
        if not count:
            count = len(postfit)
        stations = str(row.get("station_id", row.get("station", row.get("site", "unstated"))) or "unstated")
        passes = str(row.get("pass_id", row.get("pass", row.get("arc_id", "unstated"))) or "unstated")
        channel = str(
            row.get("channel", row.get("signal_id", row.get("measurement_type", row.get("kind", "unstated"))))
            or "unstated"
        )
        for dimension, key in (("station", stations), ("pass", passes), ("channel", channel)):
            groups[dimension][key]["prefit"].extend(prefit)
            groups[dimension][key]["postfit"].extend(postfit)
            groups[dimension][key]["prefit_normalized"].extend(prefit_z)
            groups[dimension][key]["postfit_normalized"].extend(postfit_z)
        for index, label in enumerate(labels):
            if index < len(prefit):
                groups["component"][label]["prefit"].append(prefit[index])
            if index < len(postfit):
                groups["component"][label]["postfit"].append(postfit[index])
            if index < len(prefit_z):
                groups["component"][label]["prefit_normalized"].append(prefit_z[index])
            if index < len(postfit_z):
                groups["component"][label]["postfit_normalized"].append(postfit_z[index])
        all_prefit.extend(prefit)
        all_postfit.extend(postfit)
        all_prefit_normalized.extend(prefit_z)
        all_postfit_normalized.extend(postfit_z)

    def render(group: Mapping[str, Mapping[str, Sequence[float]]]) -> dict[str, Any]:
        return {
            str(name): {
                "prefit": _residual_statistics(value["prefit"], value["prefit_normalized"]),
                "postfit": _residual_statistics(value["postfit"], value["postfit_normalized"]),
            }
            for name, value in sorted(group.items())
        }

    return {
        "prefit": _residual_statistics(all_prefit, all_prefit_normalized),
        "postfit": _residual_statistics(all_postfit, all_postfit_normalized),
        "grouped": {dimension: render(group) for dimension, group in groups.items()},
        "postfit_status": "available" if all_postfit else "unavailable_not_retained",
    }


def _measurement_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    audit = result.get("tracking_audit")
    if not isinstance(audit, Mapping):
        return {"status": "unavailable", "reason": "tracking_audit not retained"}
    rows = audit.get("rows")
    if not isinstance(rows, list):
        return {"status": "unavailable", "reason": "tracking_audit.rows not retained"}
    decisions = Counter()
    stations = Counter()
    passes = Counter()
    residuals: dict[str, list[float]] = defaultdict(list)
    normalized: dict[str, list[float]] = defaultdict(list)
    times = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        decision = str(row.get("decision", "unknown"))
        decisions[decision] += 1
        station = row.get("station_id", row.get("station"))
        pass_id = row.get("pass_id")
        if station is not None and str(station).strip():
            stations[str(station)] += 1
        if pass_id is not None and str(pass_id).strip():
            passes[str(pass_id)] += 1
        if row.get("time_s") is not None:
            times.append(_number(row["time_s"], "observation time_s"))
        components = row.get("components", [])
        errors = row.get("residual", [])
        z_values = row.get("normalized", [])
        if isinstance(components, list) and isinstance(errors, list):
            for component, error in zip(components, errors, strict=False):
                residuals[str(component)].append(_number(error, "residual"))
        if isinstance(components, list) and isinstance(z_values, list):
            for component, z_value in zip(components, z_values, strict=False):
                normalized[str(component)].append(_number(z_value, "normalized residual"))
    residual_summary = {}
    for component in sorted(residuals):
        values = np.asarray(residuals[component], dtype=float)
        z_values = np.asarray(normalized.get(component, []), dtype=float)
        residual_summary[component] = {
            "count": int(values.size),
            "rms": float(np.sqrt(np.mean(values**2))) if values.size else None,
            "mean": float(np.mean(values)) if values.size else None,
            "normalized_rms": float(np.sqrt(np.mean(z_values**2))) if z_values.size else None,
            "normalized_mean": float(np.mean(z_values)) if z_values.size else None,
        }
    grouped = _grouped_residuals(rows)
    return {
        "status": "available",
        "row_count": len(rows),
        "decisions": dict(sorted(decisions.items())),
        "accepted_count": int(sum(v for key, v in decisions.items() if key in {"fit", "accepted", "predict_only"})),
        "rejected_count": int(sum(v for key, v in decisions.items() if key in {"rejected", "excluded"})),
        "station_count": len(stations),
        "pass_count": len(passes),
        "stations": dict(sorted(stations.items())),
        "passes": dict(sorted(passes.items())),
        "time_range_s": [min(times), max(times)] if times else None,
        "residuals": residual_summary,
        "prefit": grouped["prefit"],
        "postfit": grouped["postfit"],
        "postfit_status": grouped["postfit_status"],
        "grouped": grouped["grouped"],
        "audit_layout": {
            "source": "tracking_audit.rows",
            "fields": sorted({str(key) for row in rows if isinstance(row, Mapping) for key in row}),
            "prefit_fields": ["prefit_residual", "prefit_innovation", "residual", "innovation"],
            "postfit_fields": ["postfit_residual", "postfit_innovation", "fit_residual", "postfit"],
        },
    }


def _innovation_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize retained innovations without reconstructing a measurement model."""

    records = result.get("records")
    if not isinstance(records, list):
        return {"status": "unavailable", "reason": "OD result records not retained"}
    rows = []
    values: list[float] = []
    total_nis = 0.0
    total_dof = 0
    for record in records:
        if not isinstance(record, Mapping) or "innovation" not in record:
            continue
        innovation = _numeric_values(record.get("innovation"), "innovation")
        if not innovation:
            continue
        dimension = int(record.get("measurement_dimension", len(innovation)))
        if dimension != len(innovation) or dimension < 1:
            raise ValueError("innovation dimension does not match retained innovation")
        nis = record.get("nis")
        nis_value = _number(nis, "nis") if nis is not None else None
        values.extend(innovation)
        if nis_value is not None:
            total_nis += nis_value
            total_dof += dimension
        rows.append(
            {
                "time_s": _number(record.get("time_s"), "innovation time_s"),
                "measurement_dimension": dimension,
                "nis": nis_value,
                "measurement_accepted": record.get("measurement_accepted"),
                "nis_gate_threshold": _number(record["nis_gate_threshold"], "nis_gate_threshold")
                if record.get("nis_gate_threshold") is not None
                else None,
            }
        )
    if not rows:
        return {"status": "unavailable", "reason": "innovations not retained"}
    result_summary: dict[str, Any] = {
        "status": "available",
        "epoch_count": len(rows),
        "component_count": len(values),
        "nis_sum": total_nis if total_dof else None,
        "dof": total_dof,
        "nis_per_dof": total_nis / total_dof if total_dof else None,
        "normalized_rms": math.sqrt(total_nis / total_dof) if total_dof else None,
        "epochs": rows,
    }
    owner = result.get("innovation_statistics")
    if isinstance(owner, Mapping):
        result_summary["owner_statistics"] = dict(owner)
    return result_summary


def _parameter_correlation_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    identifiability = result.get("identifiability")
    if not isinstance(identifiability, Mapping):
        return {"status": "unavailable", "reason": "identifiability diagnostics not retained"}
    matrix = identifiability.get("terminal_correlation")
    if matrix is None:
        return {"status": "unavailable", "reason": "terminal parameter correlation not retained"}
    correlation = _array(matrix, "terminal_correlation")
    if correlation.ndim != 2 or correlation.shape[0] != correlation.shape[1]:
        raise ValueError("terminal_correlation must be square")
    if not np.allclose(correlation, correlation.T, rtol=1e-8, atol=1e-10):
        raise ValueError("terminal_correlation must be symmetric")
    names = _parameter_names(result, correlation.shape[0])
    pairs = []
    for left, right in zip(*np.triu_indices(correlation.shape[0], k=1), strict=True):
        pairs.append(
            {
                "first": names[left],
                "second": names[right],
                "indices": [int(left), int(right)],
                "correlation": float(correlation[left, right]),
                "absolute_correlation": float(abs(correlation[left, right])),
            }
        )
    pairs.sort(key=lambda item: (-item["absolute_correlation"], item["first"], item["second"]))
    off_diagonal = np.asarray([item["absolute_correlation"] for item in pairs], dtype=float)
    return {
        "status": "available",
        "parameter_order": names,
        "matrix": correlation.tolist(),
        "max_abs_off_diagonal": float(np.max(off_diagonal)) if off_diagonal.size else 0.0,
        "pairs": pairs,
        "source": "identifiability.terminal_correlation",
    }


def _event_time(event: Mapping[str, Any]) -> float | None:
    for key in ("time_s", "epoch_s", "start_s", "at_s", "event_time_s"):
        if event.get(key) is not None:
            try:
                return _number(event[key], key)
            except ValueError:
                return None
    return None


def _timeline(result: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collect retained maneuver, coverage, and issue-boundary events."""

    events: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        time_s = _event_time(record)
        if time_s is None:
            continue
        if record.get("maneuver_warning") or record.get("maneuver_confirmed") or record.get("reinitialized"):
            events.append(
                {
                    "time_s": time_s,
                    "kind": "maneuver",
                    "warning": bool(record.get("maneuver_warning")),
                    "confirmed": bool(record.get("maneuver_confirmed")),
                    "reinitialized": bool(record.get("reinitialized")),
                }
            )
    maneuver = result.get("maneuver_recovery")
    if isinstance(maneuver, Mapping):
        for event in maneuver.get("events", []) or []:
            if isinstance(event, Mapping):
                item = dict(event)
                time_s = _event_time(item)
                if time_s is not None:
                    item.update(time_s=time_s, kind="maneuver")
                    events.append(item)
    for source_key in ("events", "coverage_timeline", "coverage_events", "coverage_intervals", "coverage"):
        source = result.get(source_key)
        values = source if isinstance(source, list) else [source] if isinstance(source, Mapping) else []
        for event in values:
            if not isinstance(event, Mapping):
                continue
            item = dict(event)
            time_s = _event_time(item)
            if time_s is None and item.get("stop_s") is not None:
                time_s = _event_time({"time_s": item["stop_s"]})
            if time_s is not None:
                item.update(time_s=time_s, kind=source_key.removesuffix("_timeline").removesuffix("_events"))
                events.append(item)
    if result.get("operational_issue_epoch_s") is not None:
        events.append(
            {
                "time_s": _number(result["operational_issue_epoch_s"], "operational_issue_epoch_s"),
                "kind": "issue_boundary",
                "source": "operation_ledger",
            }
        )
    unique = {}
    for event in events:
        key = _digest(event)
        unique[key] = event
    ordered = sorted(unique.values(), key=lambda item: (item["time_s"], str(item.get("kind", "")), _digest(item)))
    return {
        "status": "available" if ordered else "unavailable",
        "events": ordered,
        "maneuver_source": "maneuver_recovery" if isinstance(maneuver, Mapping) else "unavailable",
        "coverage_source": next(
            (key for key in ("coverage_timeline", "coverage_events", "coverage_intervals", "coverage") if result.get(key)),
            "unavailable",
        ),
    }


def _reference_binding(reference: Mapping[str, Any] | None, expected: Sequence[str]) -> dict[str, Any]:
    if reference is None:
        return {"status": "unavailable", "reason": "no reference supplied", "verified": False}
    if not isinstance(reference, Mapping):
        return {"status": "invalid", "reason": "reference must be an object", "verified": False}
    binding = reference.get("binding") if isinstance(reference.get("binding"), Mapping) else {}
    candidates = [
        reference.get("issued_solution_sha256"),
        reference.get("solution_sha256"),
        reference.get("source_sha256"),
        binding.get("issued_solution_sha256"),
        binding.get("solution_sha256"),
        binding.get("source_sha256"),
    ]
    candidate = next((str(value) for value in candidates if value), None)
    if candidate is None:
        return {
            "status": "unbound",
            "verified": False,
            "reason": "reference does not declare the issued solution digest",
        }
    matches = [str(value) for value in expected if value]
    if candidate not in matches:
        return {
            "status": "mismatch",
            "verified": False,
            "reference_solution_sha256": candidate,
            "expected_solution_sha256": matches,
            "reason": "reference digest does not match the issued solution",
        }
    return {"status": "verified", "verified": True, "reference_solution_sha256": candidate}


def _realized(reference: Mapping[str, Any] | None, *, expected_bindings: Sequence[str] = ()) -> dict[str, Any]:
    if reference is None:
        return {"status": "unavailable", "reason": "no independently supplied forecast reference", "binding": _reference_binding(None, expected_bindings)}
    if not isinstance(reference, Mapping):
        return {"status": "invalid", "reason": "reference must be an object", "binding": _reference_binding(reference, expected_bindings)}
    from sim.estimation.forecast_verification import reconstruct_forecast_report

    binding = _reference_binding(reference, expected_bindings)
    if binding["status"] == "mismatch":
        return {"status": "invalid", "reason": binding["reason"], "binding": binding}
    try:
        report = reconstruct_forecast_report(reference)
    except (TypeError, ValueError, KeyError) as exc:
        return {"status": "invalid", "reason": str(exc), "binding": binding}
    report["status"] = "available"
    report["binding"] = binding
    if not binding.get("verified"):
        # Keep the forecast-verification owner's established posture while the
        # binding block makes the missing provenance explicit to reviewers.
        report["qualification_status"] = "descriptive_forecast_only"
    return report


def _terminal_issue_summary(
    result: Mapping[str, Any],
    *,
    operation: str | None = None,
    disposition: Mapping[str, Any] | None = None,
    forecast_terminal: Mapping[str, Any],
) -> dict[str, Any]:
    records = result.get("records") if isinstance(result.get("records"), list) else []
    formal = _state_growth(records, "predicted_state", "predicted_covariance") if records else []
    if not formal and records:
        formal = _state_growth(records, "filtered_state", "filtered_covariance")
    formal_terminal = _terminal_growth(records, formal)
    return {
        "operation": operation,
        "disposition": None if disposition is None else disposition.get("disposition", disposition.get("status")),
        "solution_sha256": str(result.get("result_sha256", _digest(result))),
        "terminal_formal_position_rss_sigma_m": formal_terminal.get("position_rss_sigma_m"),
        "terminal_formal_velocity_rss_sigma_m_s": formal_terminal.get("velocity_rss_sigma_m_s"),
        "terminal_forecast_position_rss_sigma_m": forecast_terminal.get("position_rss_sigma_m"),
        "terminal_forecast_velocity_rss_sigma_m_s": forecast_terminal.get("velocity_rss_sigma_m_s"),
        "accepted_epochs": result.get("accepted_count"),
        "rejected_epochs": result.get("rejected_count"),
    }


def _compare_issue_vintages(
    current: Mapping[str, Any],
    previous_result: Mapping[str, Any] | None,
    *,
    previous_operation: str | None = None,
    previous_disposition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if previous_result is None:
        return {"status": "unavailable", "reason": "no previous issued operation"}
    previous_rows = previous_result.get("operational_ephemeris")
    previous_forecast = (
        _growth_from_rows(
            previous_rows,
            state_keys=(("state", "covariance"), ("predicted_state", "predicted_covariance")),
            parameter_names=_parameter_names(previous_result),
        )
        if isinstance(previous_rows, list)
        else []
    )
    previous = _terminal_issue_summary(
        previous_result,
        operation=previous_operation,
        disposition=previous_disposition,
        forecast_terminal=_terminal_growth(previous_rows, previous_forecast),
    )
    current_summary = _terminal_issue_summary(
        current.get("result", {}),
        operation=current.get("operation"),
        disposition=current.get("disposition"),
        forecast_terminal=current["forecast_terminal"],
    )
    delta = {}
    for key in (
        "terminal_formal_position_rss_sigma_m",
        "terminal_formal_velocity_rss_sigma_m_s",
        "terminal_forecast_position_rss_sigma_m",
        "terminal_forecast_velocity_rss_sigma_m_s",
        "accepted_epochs",
        "rejected_epochs",
    ):
        old, new = previous.get(key), current_summary.get(key)
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            delta[key] = new - old
        else:
            delta[key] = None
    return {"status": "available", "previous": previous, "current": current_summary, "delta": delta}


def _quality(result: Mapping[str, Any], requirement_results: list[dict[str, Any]]) -> dict[str, Any]:
    gates = result.get("quality_gates")
    if not isinstance(gates, Mapping):
        gate_report = {"status": "unavailable", "passed": None, "fields": {}}
    else:
        boolean_fields = {str(k): bool(v) for k, v in gates.items() if isinstance(v, bool)}
        gate_report = {
            "status": "available",
            "passed": bool(boolean_fields) and all(boolean_fields.values()),
            "fields": boolean_fields,
        }
    failed = [item for item in requirement_results if item["status"] in {"fail", "unavailable"}]
    if failed or gate_report.get("passed") is False:
        disposition = "rejected" if any(item["status"] == "fail" for item in failed) else "review_required"
    elif gate_report.get("passed") is True and requirement_results:
        disposition = "accepted"
    else:
        disposition = "review_required"
    return {"disposition": disposition, "quality_gates": gate_report, "requirements": requirement_results}


def _requirement_results(requirements: Sequence[Mapping[str, Any]], report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Evaluate only metrics present in the report.

    A requirement never passes by silently substituting a nearby metric.  The
    accepted forms are ``metric`` plus ``limit`` and ``direction`` where
    direction is ``at_most`` or ``at_least``.
    """
    output = []
    for requirement in requirements:
        if not isinstance(requirement, Mapping):
            raise ValueError("requirements must be objects")
        name = str(requirement.get("name", "")).strip()
        metric = str(requirement.get("metric", "")).strip()
        if not name or not metric:
            raise ValueError("each requirement needs name and metric")
        direction = requirement.get("direction", "at_most")
        if direction not in {"at_most", "at_least"}:
            raise ValueError("requirement direction must be at_most or at_least")
        limit = _number(requirement.get("limit"), f"requirement {name} limit")
        value = report
        try:
            for part in metric.split("."):
                value = value[part]
            value = _number(value, metric)
        except (KeyError, TypeError, ValueError):
            output.append(
                {"name": name, "metric": metric, "limit": limit, "direction": direction, "status": "unavailable"}
            )
            continue
        passed = value <= limit if direction == "at_most" else value >= limit
        margin = limit - value if direction == "at_most" else value - limit
        output.append(
            {
                "name": name,
                "metric": metric,
                "value": value,
                "limit": limit,
                "direction": direction,
                "margin": margin,
                "status": "pass" if passed else "fail",
            }
        )
    return output


def build_engineer_review(
    result: Mapping[str, Any],
    *,
    source_sha256: str | None = None,
    reference: Mapping[str, Any] | None = None,
    requirements: Sequence[Mapping[str, Any]] = (),
    quality_policy: Mapping[str, Any] | None = None,
    issued_at_s: float | None = None,
    ephemeris: Sequence[Mapping[str, Any]] = (),
    operation_quality: Mapping[str, Any] | None = None,
    operation_metadata: Mapping[str, Any] | None = None,
    previous_result: Mapping[str, Any] | None = None,
    previous_operation: str | None = None,
    previous_quality: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a review packet from one completed OD result.

    ``result`` is normally the retained ``result.json`` from continuous or
    sequential OD.  ``reference`` is a separate, frozen forecast packet and is
    never used to change the solution metrics.
    """
    if not isinstance(result, Mapping):
        raise ValueError("OD result must be an object")
    raw_solution_digest = _digest(result)
    result = _normalize_result_payload(result)
    records = _records(result)
    object_id = str(result.get("object_id", result.get("spacecraft", ""))).strip()
    if not object_id:
        raise ValueError("OD result must identify object_id")
    names = _parameter_names(result)
    filtered = _state_growth(records, "filtered_state", "filtered_covariance", parameter_names=names) or _state_growth(
        records, "state", "covariance", parameter_names=names
    )
    predicted = _state_growth(records, "predicted_state", "predicted_covariance", parameter_names=names)
    smoothed = _state_growth(records, "smoothed_state", "smoothed_covariance", parameter_names=names)
    holdout = result.get("holdout", [])
    holdout_rows = holdout if isinstance(holdout, list) else []
    operation_ephemeris = result.get("operational_ephemeris")
    if isinstance(operation_ephemeris, list):
        forecast_rows = [row for row in operation_ephemeris if isinstance(row, Mapping)]
        forecast_source = "operational_ephemeris"
    elif ephemeris:
        forecast_rows = [row for row in ephemeris if isinstance(row, Mapping)]
        forecast_source = "operation_quality_ephemeris"
    elif result.get("receipt_forecasts"):
        forecast_rows = result["receipt_forecasts"]
        forecast_source = "receipt_forecasts"
    else:
        forecast_rows = holdout_rows
        forecast_source = "holdout"
    forecast_growth = _growth_from_rows(
        forecast_rows,
        state_keys=(("state", "covariance"), ("predicted_state", "predicted_covariance")),
        parameter_names=names,
    )
    holdout_growth = _growth_from_rows(
        holdout_rows,
        state_keys=(("state", "covariance"), ("predicted_state", "predicted_covariance")),
        parameter_names=names,
    )
    # The normalized result is read-only for the remainder of this review.
    # Its digest can differ from both the raw input and a producer's binding.
    normalized_digest = _digest(result)
    expected_bindings = [
        str(value)
        for value in (
            source_sha256,
            result.get("result_sha256"),
            raw_solution_digest,
            normalized_digest,
            None if operation_metadata is None else operation_metadata.get("result_sha256"),
        )
        if value
    ]
    realized = _realized(reference, expected_bindings=expected_bindings)
    formal_terminal = _terminal_growth(records, predicted)
    forecast_terminal = _terminal_growth(forecast_rows, forecast_growth)
    terminal_fields = (
        "position_rss_sigma_m",
        "velocity_rss_sigma_m_s",
        "position_rtn_rss_sigma_m",
        "velocity_rtn_rss_sigma_m_s",
    )
    flat_metrics = {
        "predicted": {f"terminal_{key}": formal_terminal.get(key) for key in terminal_fields},
        "forecast": {
            "source": forecast_source,
            **{f"terminal_{key}": forecast_terminal.get(key) for key in terminal_fields},
            "row_count": len(forecast_rows),
        },
        "measurement": _measurement_summary(result),
        "innovation": _innovation_summary(result),
    }
    if realized.get("status") == "available":
        flat_metrics["realized"] = {
            "first_horizon_position_error_m": realized["horizons"][0]["endpoint_position_error_m"]
            if realized.get("horizons")
            else None,
            "last_horizon_position_error_m": realized["horizons"][-1]["endpoint_position_error_m"]
            if realized.get("horizons")
            else None,
        }
    # Keep unbound scores visible for inspection, outside acceptance decisions.
    eligible_metrics = flat_metrics.copy()
    if not realized.get("binding", {}).get("verified") or not realized.get("partition", {}).get("passed"):
        eligible_metrics.pop("realized", None)
    requirement_results = _requirement_results(requirements, eligible_metrics)
    evaluated_quality = operation_quality
    if evaluated_quality is None and quality_policy is not None:
        if issued_at_s is None:
            raise ValueError("issued_at_s is required when quality_policy is supplied")
        try:
            from sim.od_operations.quality import assess_solution
        except ImportError as exc:
            raise ValueError("the OD operations quality owner is unavailable") from exc
        evaluated_quality = assess_solution(
            result,
            quality_policy,
            issued_at_s=issued_at_s,
            ephemeris=forecast_rows,
        )
    if evaluated_quality is not None:
        evaluated_quality = dict(evaluated_quality)
        evaluated_quality.setdefault("disposition", evaluated_quality.get("status"))
        evaluated_quality.setdefault("requirements", requirement_results)
        evaluated_quality.setdefault("source", "operation_ledger" if operation_quality is not None else "quality_policy")
    limitations = [
        "This packet reviews a completed solution and does not independently rerun the estimator.",
        "Predicted covariance is formal uncertainty until an independent reference packet is supplied.",
    ]
    if realized.get("status") != "available":
        limitations.append("No independent realized forecast comparison is available.")
    if reference is not None and not realized.get("binding", {}).get("verified", False):
        limitations.append("The supplied reference is not cryptographically bound to this issued solution.")
    if not result.get("identifiability"):
        limitations.append("Observability diagnostics were not retained by the estimator.")
    if not records:
        limitations.append(
            "The source receipt did not retain per-epoch Cartesian state/covariance records; formal covariance growth is unavailable."
        )
    if forecast_rows and not forecast_growth:
        limitations.append("Forecast rows have no full Cartesian covariance. Their uncertainty horizon is unavailable.")
    elif forecast_rows and not forecast_terminal:
        limitations.append("The final forecast row lacks a state and covariance pair. Terminal uncertainty is unavailable.")
    if result.get("_review_receipt"):
        limitations.append(
            "The standalone solver_report is read-only producer evidence; its covariance units and coverage claims remain producer-specific."
        )
    stable_operation_keys = {
        "operation",
        "index",
        "label",
        "parent_operation",
        "parent_operation_sha256",
        "result_sha256",
        "previous_issued_operation",
    }
    operation_binding = {
        str(key): value
        for key, value in (operation_metadata or {}).items()
        if key in stable_operation_keys
    }
    solution_digest = str(result.get("result_sha256", normalized_digest))
    if operation_binding:
        operation_binding.setdefault("result_sha256", solution_digest)
    current_for_comparison = {
        "operation": operation_binding.get("operation"),
        "disposition": evaluated_quality,
        "result": result,
        "forecast_terminal": forecast_terminal,
    }
    data = {
        "schema": SCHEMA,
        "object_id": object_id,
        "source_sha256": source_sha256 or solution_digest,
        "solution_sha256": solution_digest,
        "metrics": flat_metrics,
        "measurement": flat_metrics["measurement"],
        "innovation": flat_metrics["innovation"],
        "parameter_correlations": _parameter_correlation_summary(result),
        "covariance_growth": {
            "filtered": filtered,
            "predicted": predicted,
            "smoothed": smoothed,
            "forecast": forecast_growth,
            "holdout": holdout_growth,
        },
        "forecast_rows": {
            "source": forecast_source,
            "rows": [dict(row) for row in forecast_rows],
        },
        "observability": result.get("identifiability", {"status": "unavailable"}),
        "maneuvers": result.get("maneuver_recovery", {"status": "unavailable"}),
        "timeline": _timeline(result, records),
        "realized": realized,
        "quality": evaluated_quality or _quality(result, requirement_results),
        "operation": operation_binding or {"status": "unbound"},
        "receipt": result.get("_review_receipt", {"status": "continuous_result"}),
        "previous_issue": _compare_issue_vintages(
            current_for_comparison,
            previous_result,
            previous_operation=previous_operation,
            previous_disposition=previous_quality,
        ),
        "limitations": limitations,
        "provenance": {
            "workflow_schema": result.get("workflow_schema", result.get("schema")),
            "review_basis": "retained OD result and optional independent forecast packet",
            "future_data_used_for_solution": False,
        },
    }
    return {"data": data, "sha256": _digest(data)}


def verify_engineer_review(packet: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(packet, Mapping) or set(packet) != {"data", "sha256"}:
        raise ValueError("engineer review packet must contain data and sha256")
    if packet["sha256"] != _digest(packet["data"]):
        raise ValueError("engineer review digest mismatch")
    data = packet["data"]
    if not isinstance(data, Mapping) or data.get("schema") != SCHEMA:
        raise ValueError("unknown engineer review schema")
    disposition = data.get("quality", {}).get("disposition")
    if disposition not in _DISPOSITIONS:
        raise ValueError("invalid engineer review disposition")
    return dict(data)


def review_solution(
    path: str | Path,
    *,
    reference_path: str | Path | None = None,
    requirements_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    issued_at_s: float | None = None,
) -> dict[str, Any]:
    source_path = Path(path)
    operation_quality = None
    operation_metadata = None
    stored_engineer_review = None
    previous_result = None
    previous_operation = None
    previous_quality = None
    if source_path.is_dir():
        result_path = source_path / "result.json"
        disposition_path = source_path / "disposition.json"
        manifest_path = source_path / "manifest.json"
        if not result_path.is_file():
            raise ValueError("OD operation directory must contain result.json")
        if disposition_path.is_file():
            operation_quality = json.loads(disposition_path.read_text(encoding="utf-8"))
        if manifest_path.is_file():
            operation_metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
            if operation_metadata.get("operation") != source_path.name:
                raise ValueError("OD operation manifest identity mismatch")
            review_path = source_path / str(operation_metadata.get("engineer_review_path", "engineer-review.json"))
            if operation_metadata.get("engineer_review_sha256") or operation_metadata.get("engineer_review_file_sha256"):
                if not review_path.is_file():
                    raise ValueError("OD operation engineer review receipt is missing")
                stored_engineer_review = json.loads(review_path.read_text(encoding="utf-8"))
                if stored_engineer_review.get("sha256") != _digest(stored_engineer_review.get("data")):
                    raise ValueError("OD operation engineer review digest mismatch")
                if stored_engineer_review.get("sha256") != operation_metadata.get("engineer_review_sha256"):
                    raise ValueError("OD operation engineer review binding mismatch")
                if operation_metadata.get("engineer_review_file_sha256") != hashlib.sha256(
                    review_path.read_bytes()
                ).hexdigest():
                    raise ValueError("OD operation engineer review receipt does not match manifest")
    else:
        result_path = source_path
    source = result_path.read_bytes()
    result = json.loads(source.decode("utf-8"))
    if operation_metadata is not None:
        expected_result_digest = operation_metadata.get("result_sha256")
        if expected_result_digest and expected_result_digest != _digest(result):
            raise ValueError("OD operation result digest does not match manifest")
        expected_file_digest = operation_metadata.get("result_file_sha256")
        if expected_file_digest and expected_file_digest != hashlib.sha256(source).hexdigest():
            raise ValueError("OD operation result receipt does not match manifest")
        previous_operation = operation_metadata.get("previous_issued_operation") or operation_metadata.get(
            "parent_operation"
        )
        if previous_operation:
            previous_dir = source_path.parent / str(previous_operation)
            previous_result_path = previous_dir / "result.json"
            if previous_result_path.is_file():
                previous_result = json.loads(previous_result_path.read_text(encoding="utf-8"))
                previous_disposition_path = previous_dir / "disposition.json"
                if previous_disposition_path.is_file():
                    previous_quality = json.loads(previous_disposition_path.read_text(encoding="utf-8"))
    reference = None if reference_path is None else json.loads(Path(reference_path).read_text(encoding="utf-8"))
    requirements = ()
    if requirements_path is not None:
        raw = json.loads(Path(requirements_path).read_text(encoding="utf-8"))
        requirements = raw.get("requirements", raw) if isinstance(raw, Mapping) else raw
    policy = None
    if policy_path is not None:
        raw_policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        policy = raw_policy.get("policy", raw_policy) if isinstance(raw_policy, Mapping) else raw_policy
    packet = build_engineer_review(
        result,
        source_sha256=hashlib.sha256(source).hexdigest(),
        reference=reference,
        requirements=requirements,
        quality_policy=policy,
        issued_at_s=issued_at_s
        if issued_at_s is not None
        else result.get("operational_issue_epoch_s"),
        operation_quality=operation_quality,
        operation_metadata=operation_metadata,
        previous_result=previous_result,
        previous_operation=previous_operation,
        previous_quality=previous_quality,
    )
    if (
        stored_engineer_review is not None
        and reference is None
        and not requirements
        and policy is None
        and issued_at_s is None
        and packet["sha256"] != stored_engineer_review.get("sha256")
    ):
        raise ValueError("OD operation engineer review content drift")
    return packet


def describe_engineer_review(packet: Mapping[str, Any]) -> str:
    data = verify_engineer_review(packet)
    quality = data["quality"]
    measurement = data["measurement"]
    lines = [f"# OD engineer review · {data['object_id']}", "", f"Disposition: {quality['disposition']}"]
    if measurement.get("status") == "available":
        lines.extend(
            [
                f"Measurements: {measurement['row_count']} rows",
                f"Identified stations: {measurement['station_count']} · identified passes: {measurement['pass_count']}",
                f"Accepted: {measurement['accepted_count']} · rejected: {measurement['rejected_count']}",
                "Decisions: " + ", ".join(f"{key} {count}" for key, count in measurement["decisions"].items()),
            ]
        )
    forecast_growth = data["covariance_growth"]["forecast"]
    growth = forecast_growth or data["covariance_growth"]["predicted"]
    metric_group = "forecast" if forecast_growth else "predicted"
    if growth and data["metrics"][metric_group]["terminal_position_rss_sigma_m"] is not None:
        terminal = growth[-1]
        label = "formal"
        if forecast_growth:
            label = "holdout" if data["forecast_rows"]["source"] == "holdout" else "operational forecast"
        lines.extend(
            [
                f"Terminal {label} position RSS sigma: {terminal['position_rss_sigma_m']:.6g} m",
                f"Terminal {label} velocity RSS sigma: {terminal['velocity_rss_sigma_m_s']:.6g} m/s",
            ]
        )
    elif not growth and data["covariance_growth"]["filtered"]:
        filtered = data["covariance_growth"]["filtered"][-1]
        lines.extend(
            [
                f"Last filtered position RSS sigma: {filtered['position_rss_sigma_m']:.6g} m",
                f"Last filtered velocity RSS sigma: {filtered['velocity_rss_sigma_m_s']:.6g} m/s",
            ]
        )
    realized = data["realized"]
    if realized.get("status") == "available" and realized.get("horizons"):
        lines.append(
            f"Realized forecast: {realized['horizons'][-1]['endpoint_position_error_m']:.6g} m at {realized['horizons'][-1]['horizon_s']:.6g} s"
        )
    lines.extend(
        [
            "",
            "Limitations",
            *[f"- {item}" for item in data["limitations"]],
            "",
            f"Source SHA-256: {data['source_sha256']}",
            f"Review SHA-256: {packet['sha256']}",
        ]
    )
    return "\n".join(lines) + "\n"


def render_engineer_review(packet: Mapping[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """Write a compact Markdown/JSON review and OEL-styled covariance plots."""
    data = verify_engineer_review(packet)
    root = Path(output_dir)
    root.mkdir(parents=False, exist_ok=False)
    (root / "review.json").write_text(
        json.dumps(packet, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    (root / "summary.md").write_text(describe_engineer_review(packet), encoding="utf-8")
    figures = {}

    def save_figure(fig, figure_path: Path, artifact_id: str):
        from sim.plotting.quality import apply_plot_quality_policy
        from sim.plotting.style import artifact_metadata, save_oel_figure

        quality = apply_plot_quality_policy(fig).to_dict()
        save_oel_figure(
            fig,
            figure_path,
            dpi=130,
            metadata=artifact_metadata(scenario_name="OD review", artifact_id=artifact_id),
            artifact_id=artifact_id,
            style_name="oel_dark",
        )
        figures[figure_path.name] = {"quality": quality, "sha256": hashlib.sha256(figure_path.read_bytes()).hexdigest()}

    growth = data["covariance_growth"]
    preferred_series = ("filtered", "predicted", "forecast", "smoothed", "holdout")
    series = [(key, growth[key]) for key in preferred_series if growth.get(key)]
    # Keep the review plot legible and quality-checkable.  The JSON packet
    # retains every series; the figure focuses on the causal filter, its
    # one-step prediction, and the explicit operational forecast.
    series = series[:3]
    if series:
        import matplotlib.pyplot as plt

        from sim.plotting.style import artifact_metadata, oel_plot_context

        figure_path = root / "covariance_growth.png"
        with oel_plot_context(
            style_name="oel_dark",
            metadata=artifact_metadata(scenario_name="OD review", artifact_id="covariance_growth"),
        ):
            fig, axis = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
            try:
                for key, rows in series:
                    axis.plot(
                        [row["time_s"] for row in rows],
                        [row["position_rss_sigma_m"] for row in rows],
                        label=f"{key} position RSS",
                    )
                axis.set(
                    xlabel="Elapsed time (s)",
                    ylabel="Formal position RSS sigma (m)",
                    title=f"OD covariance growth · {data['object_id']}",
                )
                axis.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
                save_figure(fig, figure_path, "covariance_growth")
            finally:
                plt.close(fig)

    grouped = data["measurement"].get("grouped", {})
    component_groups = grouped.get("component", {}) if isinstance(grouped, Mapping) else {}
    if component_groups:
        import matplotlib.pyplot as plt

        from sim.plotting.style import oel_plot_context

        names = list(component_groups)
        x = np.arange(len(names), dtype=float)
        prefit = [component_groups[name]["prefit"].get("rms") for name in names]
        postfit = [component_groups[name]["postfit"].get("rms") for name in names]
        with oel_plot_context(
            style_name="oel_dark",
            metadata={"scenario_name": "OD review", "artifact_id": "residual_groups"},
        ):
            fig, axis = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
            try:
                width = 0.38
                axis.bar(x - width / 2.0, [value or 0.0 for value in prefit], width, label="Prefit RMS")
                if any(value is not None for value in postfit):
                    axis.bar(x + width / 2.0, [value or 0.0 for value in postfit], width, label="Postfit RMS")
                axis.set(
                    xlabel="Measurement component",
                    ylabel="Residual RMS (native units)",
                    title=f"OD residual groups · {data['object_id']}",
                )
                axis._oel_categorical_x = True
                axis.set_xticks(x, labels=names, rotation=35, ha="right")
                axis.legend(loc="best")
                save_figure(fig, root / "residual_groups.png", "residual_groups")
            finally:
                plt.close(fig)

    innovation_epochs = data["innovation"].get("epochs", []) if isinstance(data["innovation"], Mapping) else []
    innovation_epochs = [row for row in innovation_epochs if row.get("nis") is not None]
    if innovation_epochs:
        import matplotlib.pyplot as plt

        from sim.plotting.style import oel_plot_context

        with oel_plot_context(
            style_name="oel_dark",
            metadata={"scenario_name": "OD review", "artifact_id": "innovation_nis"},
        ):
            fig, axis = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
            try:
                times = [row["time_s"] for row in innovation_epochs]
                nis = [row["nis"] for row in innovation_epochs]
                axis.plot(times, nis, marker="o", label="NIS")
                thresholds = [row.get("nis_gate_threshold") for row in innovation_epochs]
                if all(value is not None for value in thresholds):
                    axis.plot(times, thresholds, linestyle="--", label="Gate threshold")
                axis.set(
                    xlabel="Elapsed time (s)",
                    ylabel="Normalized innovation squared",
                    title=f"OD innovations · {data['object_id']}",
                )
                axis.legend(loc="best")
                save_figure(fig, root / "innovation_nis.png", "innovation_nis")
            finally:
                plt.close(fig)
    manifest = {"schema": "oel.od_engineer_review_render.v1", "packet_sha256": packet["sha256"], "figures": figures}
    (root / "figures.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


__all__ = [
    "SCHEMA",
    "OD_ENGINEER_REVIEW_SCHEMA",
    "build_engineer_review",
    "describe_engineer_review",
    "render_engineer_review",
    "review_solution",
    "verify_engineer_review",
]
