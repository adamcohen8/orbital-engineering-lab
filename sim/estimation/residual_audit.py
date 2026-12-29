from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np


def build_residual_audit(
    records: Sequence[Mapping[str, Any]],
    *,
    decision_records: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Summarize standardized residual evidence without discarding source rows."""

    normalized = [dict(record) for record in records]
    return {
        "schema_version": 1,
        "residual_space": "cholesky_whitened_when_available_else_diagonal_normalized",
        "overall": _statistics(normalized),
        "by_partition": _group_statistics(normalized, "partition"),
        "by_measurement_type": _group_statistics(normalized, "measurement_type"),
        "by_station": _group_statistics(normalized, "station_id"),
        "by_arc": _group_statistics(normalized, "arc_id"),
        "decisions": _decision_statistics(decision_records),
    }


def residual_records_from_vectors(
    values: Sequence[float] | np.ndarray,
    *,
    partition: str,
    measurement_type: str,
    component_count: int,
    arc_id: str,
) -> list[dict[str, Any]]:
    residual = np.asarray(values, dtype=float).reshape(-1)
    if component_count <= 0:
        raise ValueError("component_count must be positive.")
    return [
        {
            "residual_index": int(index),
            "observation_index": int(index // component_count),
            "component_index": int(index % component_count),
            "partition": str(partition),
            "measurement_type": str(measurement_type),
            "arc_id": str(arc_id),
            "whitened_residual": float(value),
        }
        for index, value in enumerate(residual)
    ]


def _group_statistics(records: Sequence[Mapping[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        raw = record.get(key)
        if raw in (None, ""):
            continue
        groups.setdefault(str(raw), []).append(record)
    return [{key: value, **_statistics(groups[value])} for value in sorted(groups)]


def _residual_serial_statistics(values: np.ndarray) -> tuple[float | None, float | None]:
    """Compute centered lag and raw-energy Durbin-Watson for at least two residuals."""
    lag1 = None
    # Repeated nonbinary fractions can differ from their floating-point mean.
    if not np.all(values == values[0]):
        centered = values - float(np.mean(values))
        centered_energy = float(np.dot(centered, centered))
        if centered_energy > 0.0:
            lag1 = float(np.dot(centered[:-1], centered[1:]) / centered_energy)
    raw_energy = float(np.dot(values, values))
    differences = np.diff(values)
    durbin_watson = None if raw_energy <= 0.0 else float(np.dot(differences, differences) / raw_energy)
    return lag1, durbin_watson


def _statistics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = np.array([value for record in records if (value := _residual_value(record)) is not None], dtype=float)
    finite = values[np.isfinite(values)]
    nonfinite_count = int(values.size - finite.size)
    if finite.size == 0:
        return {
            "residual_count": 0,
            "nonfinite_count": nonfinite_count,
            "mean": None,
            "standard_deviation": None,
            "rms": None,
            "median": None,
            "p95_absolute": None,
            "max_absolute": None,
            "lag1_autocorrelation": None,
            "durbin_watson": None,
            "whiteness_status": "nonfinite_values" if nonfinite_count else "insufficient_samples",
        }
    lag1 = None
    durbin_watson = None
    whiteness_status = "nonfinite_values" if nonfinite_count else "insufficient_samples"
    if finite.size >= 2 and not nonfinite_count:
        lag1, durbin_watson = _residual_serial_statistics(finite)
        whiteness_status = "computed"
    return {
        "residual_count": int(finite.size),
        "nonfinite_count": nonfinite_count,
        "mean": float(np.mean(finite)),
        "standard_deviation": float(np.std(finite)),
        "rms": float(np.sqrt(np.mean(finite * finite))),
        "median": float(np.median(finite)),
        "p95_absolute": float(np.percentile(np.abs(finite), 95.0)),
        "max_absolute": float(np.max(np.abs(finite))),
        "lag1_autocorrelation": lag1,
        "durbin_watson": durbin_watson,
        "whiteness_status": whiteness_status,
    }


def _residual_value(record: Mapping[str, Any]) -> float | None:
    for key in ("whitened_residual", "normalized_residual", "standardized_residual"):
        if record.get(key) is not None:
            return float(record[key])
    return None


def _decision_statistics(decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [dict(row) for row in decisions]
    reason_counts: Counter[str] = Counter()
    for row in rows:
        reason_counts.update(str(reason) for reason in list(row.get("reasons", []) or []))
    accepted = sum(bool(row.get("accepted", False)) for row in rows)
    downweighted = sum(float(row.get("robust_weight", 1.0)) < 1.0 - 1.0e-12 for row in rows)
    return {
        "decision_count": len(rows),
        "accepted_count": accepted,
        "rejected_count": len(rows) - accepted,
        "downweighted_count": downweighted,
        "reason_counts": dict(sorted(reason_counts.items())),
    }


def tracking_audit(measurement, evidence, states, *, sequential, priors=None):
    """Reconcile every distinct input. Side predictions never change a fit boundary."""
    import copy
    from bisect import bisect_right

    ledger = copy.deepcopy(measurement.decisions)
    times = sorted(states)
    for side in measurement.side:
        t = side["time_s"]
        start = times[bisect_right(times, t) - 1]
        x, p = states[start]
        if sequential and t in priors:
            x, p = priors[t]
        elif sequential:
            x, phi, q = measurement.dynamics.predict(x, start, t - start)
            p = phi @ p @ phi.T + q
        else:
            x = measurement.dynamics.propagate_mean(x, start, t - start)
        evidence.append((measurement.evaluate(side, x, with_jacobian=sequential), p, "predict_only"))
    for value, p, action in evidence:
        s = np.array(value["covariance"])
        if p is not None:
            h = np.array(value["jacobian"])
            s += h @ p @ h.T
        z = np.array(value["innovation"]) / np.sqrt(np.diag(s))
        i = 0
        for record in value["records"]:
            d = ledger[record["measurement_id"]]
            n = len(record["components"])
            d.update(
                decision=action,
                residual=value["innovation"][i : i + n],
                normalized=z[i : i + n].tolist(),
                normalization="prior_innovation_sigma" if p is not None else "measurement_sigma",
            )
            i += n
            if action == "rejected":
                d.update(resulting_weight=[0.0] * n, gate_reason="joint innovation gate")
            if record["kind"] == "radio":
                d["elevation_deg"] = record["events"]["end"]["legs"]["downlink"].get("station_elevation_deg")
            if "receive_elevation_deg" in record["events"]:
                d["elevation_deg"] = record["events"]["receive_elevation_deg"]
    for d in ledger.values():
        el = d.get("elevation_deg")
        d["elevation_bin"] = (
            "unknown" if el is None else "below 15" if el < 15 else "15 to 45" if el < 45 else "45 and above"
        )
        if "decision" not in d:
            if d["prefit"] not in ("reject", "exclude"):
                raise ValueError("Missing tracking decision")
            d["decision"] = d["prefit"]
    result = dict(distinct_input_count=len(ledger), rows=list(ledger.values()))
    for part in ("fit", "holdout"):
        rows = [d for d in ledger.values() if d["partition"] == part]
        summary = {}
        for key in ("station_id", "signal_id", "pass_id", "elevation_bin"):
            groups = {}
            for d in rows:
                groups.setdefault(str(d[key] or "unknown"), []).append(d)
            summary[key] = {}
            for name, group in groups.items():
                rejected = sum(d["decision"] in ("reject", "rejected") for d in group)
                normalized = [dict(normalized_residual=z) for d in group for z in d.get("normalized", [])]
                summary[key][name] = dict(
                    rows=len(group),
                    rejected=rejected,
                    rejection_fraction=rejected / len(group),
                    measurement_ids=[d["measurement_id"] for d in group],
                    statistics=_statistics(normalized),
                )
        summary["first_discrepancy"] = next(
            (
                d["measurement_id"]
                for d in rows
                if d["decision"] == "rejected" or any(abs(z) >= 3 for z in d.get("normalized", []))
            ),
            None,
        )
        result[part] = summary
    return result
