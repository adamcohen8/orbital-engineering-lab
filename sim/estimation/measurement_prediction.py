"""As-issued native measurement prediction for ORBINT and engineering clients.

This module is a small adapter around the authoritative tracking measurement
owner.  It deliberately does not fit a state, reduce an observable, or score a
forecast.  A caller supplies a validated trajectory and normalized measurement
rows.  The adapter applies an availability cutoff, asks
``TrackingMeasurementModel`` for a noiseless native prediction, and returns a
sealed result whose rows contain no measured values or innovations.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.measurement_evidence import components
from sim.observation_contracts import tracking_record_digest

from .tracking_measurements import TrackingMeasurementModel

SCHEMA = "oel.measurement_prediction.v1"
_KINDS = {"pv", "ground", "optical"}
_SAFE_PROVENANCE = (
    "measurement_id",
    "source_format",
    "station_id",
    "participants",
    "inertial_frame",
    "time_system",
)
_OBSERVATION_FIELDS = {
    "values",
    "vector",
    "ra_deg",
    "dec_deg",
    "observed",
    "observed_time_of_flight_s",
    "observed_two_way_range_km",
    "native_observed",
    "source_record",
    "source_metadata",
    "source_sha256",
    "record_sha256",
}


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be finite numeric data")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must be finite numeric data") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite numeric data")
    return result


def _sensor_seed(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("sensor_seed must be a nonnegative integer")
    result = int(value)
    if result < 0 or result >= 2**63:
        raise ValueError("sensor_seed must be in [0, 2**63)")
    return result


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _json_value(value: Any) -> Any:
    """Convert numpy/scalar containers while rejecting non-finite values."""

    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    # Path-like model metadata and lightweight owner identifiers are part of
    # provenance, not executable inputs.  Keep their stable text form in the
    # digest rather than relying on an implementation-specific serializer.
    if hasattr(value, "__fspath__"):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("prediction metadata contains a non-finite value")
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def _trajectory_values(trajectory: Any) -> tuple[str, str, np.ndarray, np.ndarray, str]:
    """Return identity and a sampled PV history without interpolating it."""

    if hasattr(trajectory, "times_s") and hasattr(trajectory, "states"):
        raw_times = trajectory.times_s
        times = np.asarray(raw_times, dtype=float)
        states = np.asarray(trajectory.states, dtype=float)
        object_id = getattr(trajectory, "object_id", None)
        frame = getattr(trajectory, "frame", None)
        metadata = getattr(trajectory, "metadata", {})
        center = getattr(trajectory, "center", None)
        epoch = getattr(trajectory, "epoch", None)
    elif isinstance(trajectory, Mapping):
        raw_times = trajectory.get("times_s")
        times = np.asarray(raw_times, dtype=float)
        states = np.asarray(trajectory.get("states"), dtype=float)
        object_id = trajectory.get("object_id")
        frame = trajectory.get("frame")
        metadata = trajectory.get("metadata", {})
        center = trajectory.get("center")
        epoch = trajectory.get("epoch")
    else:
        raise ValueError("trajectory must expose times_s, states, object_id and frame")
    if not isinstance(object_id, str) or not object_id.strip():
        raise ValueError("trajectory object_id must be nonempty")
    if frame not in ("EME2000", "GCRF"):
        raise ValueError("trajectory requires a named physical frame")
    if center is not None and str(center).upper() != "EARTH":
        raise ValueError("Earth tracking requires an Earth-centered trajectory")
    if times.ndim != 1 or len(times) == 0 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("trajectory times must be finite and strictly increasing")
    if states.shape != (len(times), 6) or not np.isfinite(states).all():
        raise ValueError("trajectory states must be finite six-component Cartesian states")
    if not isinstance(metadata, Mapping):
        raise ValueError("trajectory metadata must be a mapping")
    # Private list/tuple conversions can retain their validated order
    # across requests. Preserve aliasing for all caller-provided arrays.
    if type(raw_times) is list or type(raw_times) is tuple:
        times = np.frombuffer(times.tobytes(), dtype=float)
    identity = {
        "object_id": object_id,
        "center": center,
        "frame": frame,
        "epoch": _json_value(epoch),
        "times_s": times.tolist(),
        "states": states.tolist(),
        "metadata": _json_value(dict(metadata)),
    }
    return object_id, frame, times, states, _digest(identity)


def _state_at(trajectory: Any, times: np.ndarray, states: np.ndarray, time_s: float) -> np.ndarray:
    """Resolve an exact retained state or an explicit caller-owned provider."""

    start, candidates = 0, times
    # _trajectory_values validated a finite, strictly increasing schedule.
    # Read-only flags alone do not protect against prior writable aliases.
    # Recheck borrowed storage after any provider calls. Keep the original
    # scan when a distant subtraction could warn or raise on overflow.
    if (
        times.ndim == 1
        and times.size > 4
        and times.dtype == np.float64
        and type(time_s) is float
        and math.isfinite(float(times[0]) - time_s)
        and math.isfinite(float(times[-1]) - time_s)
        and (
            (type(times.base) is bytes and times.flags.c_contiguous)
            or (times[:-1] < times[1:]).all()
        )
    ):
        split = int(times.searchsorted(time_s))
        # Distance is monotone on each side of the insertion point. The
        # nearest two on either side suffice to detect every ambiguity.
        start = max(0, split - 2)
        candidates = times[start : split + 2]
    matches = np.flatnonzero(np.isclose(candidates, time_s, atol=1e-9, rtol=0.0))
    if len(matches) > 1:
        raise ValueError("Ambiguous trajectory sample within time tolerance")
    if len(matches):
        return states[start + int(matches[0])].copy()
    provider: Callable[[float], Any] | None = None
    if isinstance(trajectory, Mapping):
        candidate = trajectory.get("state_at")
        if callable(candidate):
            provider = candidate
    else:
        candidate = getattr(trajectory, "state_at", None)
        if callable(candidate):
            provider = candidate
    if provider is None:
        raise ValueError(
            f"trajectory has no retained state at time_s={time_s:g}; "
            "supply an explicit state_at provider owned by the dynamics workflow"
        )
    value = np.asarray(provider(time_s), dtype=float)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError("state_at must return a finite six-component state")
    return value


def _redact_observation(row: Mapping[str, Any]) -> dict[str, Any]:
    """Replace measured fields before calling the owner, preserving shape only."""

    result = copy.deepcopy(dict(row))
    kind = result.get("kind")
    if kind == "ground":
        names = list(result.get("components", ()))
        result["values"] = {name: 0.0 for name in names}
        if "vector" in result:
            result["vector"] = [0.0] * len(names)
    elif kind == "optical":
        result["ra_deg"] = 0.0
        result["dec_deg"] = 0.0
    elif kind == "pv":
        vector = result.get("vector")
        if vector is None:
            raise ValueError("PV prediction rows require vector shape")
        result["vector"] = [0.0] * len(vector)
    elif kind == "epoch_rows":
        result["epoch_rows"] = [_redact_observation(item) for item in result["epoch_rows"]]
    else:
        raise ValueError(f"unsupported native prediction kind: {kind!r}")
    # ``verify_observation`` intentionally checks row identity.  Redaction is
    # a new in-memory owner input, so update only that internal digest; the
    # observed file and record digests are excluded from provenance. This keeps
    # the owner strict while ensuring a changed observed value cannot affect a
    # prediction or its packet digest.
    if "record_sha256" in result:
        result["record_sha256"] = tracking_record_digest(result)
    return result


def _provenance(row: Mapping[str, Any], model: Mapping[str, Any], trajectory_digest: str) -> dict[str, Any]:
    result = {key: _json_value(row[key]) for key in _SAFE_PROVENANCE if key in row}
    result.update(
        trajectory_sha256=trajectory_digest,
        model_sha256=model["sha256"],
        owner=model["owner"],
        request_sha256=_request_digest(row),
    )
    return result


def _request_digest(row: Mapping[str, Any]) -> str:
    """Digest permitted forecast inputs while excluding all observed fields."""

    safe = {key: copy.deepcopy(value) for key, value in row.items() if key not in _OBSERVATION_FIELDS}
    if "vector" in row:
        safe["observable_dimension"] = len(row["vector"])
    elif "components" in row:
        safe["observable_dimension"] = len(row["components"])
    elif row.get("kind") == "optical":
        safe["observable_dimension"] = 2
    return _digest(_json_value(safe))


def _request_metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    """Copy non-observation scheduling metadata into a result row."""

    result: dict[str, Any] = {}
    if "available_s" in row:
        result["available_s"] = row["available_s"]
    if row.get("partition") is not None:
        result["partition"] = row["partition"]
    return result


def _mask_reason(row: Mapping[str, Any], default: str) -> str:
    reason = row.get("mask_reason", default)
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("mask_reason must be nonempty text")
    return reason.strip()


def _safe_corrections(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return correction terms without source identities or raw source data."""

    terms: list[dict[str, Any]] = []
    for record in records:
        for correction in record.get("corrections", ()):
            terms.append(
                {
                    str(key): _json_value(value)
                    for key, value in correction.items()
                    if key not in {"source", "source_sha256", "record_sha256", "source_record", "source_metadata"}
                }
            )
    return terms


def _simulate_sensor(
    predicted: Sequence[float],
    covariance: Sequence[Sequence[float]],
    names: Sequence[str],
    seed: int,
    measurement_id: str,
) -> list[float]:
    """Draw one reproducible synthetic native sensor sample, independent per row."""

    # Deriving a child stream from the ID keeps a row's synthetic sample stable
    # when a caller changes ordering or masks another request.
    child = int(hashlib.sha256(f"{seed}:{measurement_id}".encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(child)
    mean = np.asarray(predicted, dtype=float)
    noise = rng.multivariate_normal(np.zeros(len(mean)), np.asarray(covariance, dtype=float))
    sample = mean + noise
    for index, name in enumerate(names):
        if name in {"azimuth_deg", "ra_deg"}:
            sample[index] %= 360.0
    return sample.tolist()


def _model_identity(model: TrackingMeasurementModel) -> dict[str, Any]:
    dynamics = model.dynamics
    if hasattr(dynamics, "identity") and callable(dynamics.identity):
        dynamics_identity = _json_value(dynamics.identity())
    else:
        dynamics_identity = {"class": f"{type(dynamics).__module__}.{type(dynamics).__qualname__}"}
    frame_context = getattr(model.frame_context, "model", None)
    identity = _json_value(
        {
            "owner": f"{type(model).__module__}.{type(model).__qualname__}",
            "dynamics": dynamics_identity,
            "inertial_frame": model.inertial_frame,
            "frame_model": model.frame_model,
            "target": model.target,
            "eop_path": model.eop_path,
            "frame_context_model": frame_context,
            "slr_min_elevation_deg": model.slr_min_elevation_deg,
        }
    )
    identity["sha256"] = _digest(identity)
    return identity


def _request_rows(requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence) or not requests:
        raise ValueError("requests must be a nonempty sequence of mappings")
    rows = []
    seen: set[str] = set()
    for item in requests:
        if not isinstance(item, Mapping):
            raise ValueError("each measurement request must be a mapping")
        row = copy.deepcopy(dict(item))
        measurement_id = row.get("measurement_id")
        if not isinstance(measurement_id, str) or not measurement_id.strip() or measurement_id in seen:
            raise ValueError("measurement_id values must be unique nonempty strings")
        seen.add(measurement_id)
        row["time_s"] = _finite(row.get("time_s"), f"{measurement_id}.time_s")
        if "time_jd_utc" in row:
            row["time_jd_utc"] = _finite(row["time_jd_utc"], f"{measurement_id}.time_jd_utc")
        if "available_s" in row and row["available_s"] is not None:
            row["available_s"] = _finite(row["available_s"], f"{measurement_id}.available_s")
        mask = row.get("mask", True)
        if not isinstance(mask, bool):
            raise ValueError(f"{measurement_id}.mask must be boolean")
        row["mask"] = mask
        if "mask_reason" in row and (not isinstance(row["mask_reason"], str) or not row["mask_reason"].strip()):
            raise ValueError(f"{measurement_id}.mask_reason must be nonempty text")
        if row.get("partition") not in {None, "fit", "holdout", "excluded", "unassigned"}:
            raise ValueError(f"{measurement_id}.partition is unsupported")
        if row.get("kind") not in _KINDS:
            raise ValueError(f"{measurement_id}.kind must be pv, ground or optical")
        rows.append(row)
    return sorted(rows, key=lambda item: (item["time_s"], item["measurement_id"]))


def validate_prediction_request(
    requests: Sequence[Mapping[str, Any]], *, issue_cutoff_s: float | None = None
) -> tuple[dict[str, Any], ...]:
    """Validate and canonically order requests without inspecting observations."""

    if issue_cutoff_s is not None:
        issue_cutoff_s = _finite(issue_cutoff_s, "issue_cutoff_s")
    return tuple(_request_rows(requests))


def predict_measurements(
    model: TrackingMeasurementModel,
    trajectory: Any,
    requests: Sequence[Mapping[str, Any]],
    *,
    issue_cutoff_s: float | None = None,
    include_jacobian: bool = False,
    simulate_sensor: bool = False,
    sensor_seed: int | None = None,
) -> dict[str, Any]:
    """Predict supported native measurements from a retained trajectory.

    Rows unavailable at ``issue_cutoff_s`` are returned as masked status rows.
    Unknown availability is excluded at a cutoff.  The returned packet never
    includes an observation value, innovation or raw source record.  The
    existing measurement owner performs all geometry, timing, corrections and
    physical validity checks.
    """

    if not isinstance(model, TrackingMeasurementModel):
        raise ValueError("model must be a TrackingMeasurementModel")
    if not isinstance(include_jacobian, bool) or not isinstance(simulate_sensor, bool):
        raise ValueError("include_jacobian and simulate_sensor must be boolean")
    if sensor_seed is not None:
        sensor_seed = _sensor_seed(sensor_seed)
    if simulate_sensor and sensor_seed is None:
        raise ValueError("simulate_sensor requires an explicit sensor_seed")
    if sensor_seed is not None and not simulate_sensor:
        raise ValueError("sensor_seed requires simulate_sensor=True")
    object_id, frame, times, states, trajectory_digest = _trajectory_values(trajectory)
    if model.inertial_frame is not None and frame != model.inertial_frame:
        raise ValueError("trajectory frame does not match measurement model frame")
    if model.target is not None and model.target != object_id:
        raise ValueError("trajectory object_id does not match measurement model target")
    if issue_cutoff_s is not None:
        issue_cutoff_s = _finite(issue_cutoff_s, "issue_cutoff_s")
    rows = _request_rows(requests)
    model_identity = _model_identity(model)
    output_rows = []
    for row in rows:
        identity = row["measurement_id"]
        available = row.get("available_s")
        if not row["mask"]:
            output = {
                "measurement_id": identity,
                "time_s": row["time_s"],
                "kind": row["kind"],
                "mask": False,
                "status": "masked",
                "valid": None,
                "reason": _mask_reason(row, "request mask is false"),
            }
            output.update(_request_metadata(row))
            output_rows.append(output)
            continue
        if issue_cutoff_s is not None and (available is None or available > issue_cutoff_s):
            output = {
                "measurement_id": identity,
                "time_s": row["time_s"],
                "kind": row["kind"],
                "mask": False,
                "status": "unavailable",
                "valid": None,
                "reason": "source was not available at issue cutoff",
            }
            output.update(_request_metadata(row))
            output_rows.append(output)
            continue
        if row["kind"] in ("ground", "optical") and "time_jd_utc" not in row:
            raise ValueError("Require an absolute UTC tag on reduced observations")
        request_frame = row.get("inertial_frame", frame)
        if request_frame != frame:
            raise ValueError(
                f"measurement {identity} frame {request_frame!r} does not match trajectory frame {frame!r}"
            )
        state = _state_at(trajectory, times, states, row["time_s"])
        if state.shape[0] != len(model.dynamics.state_names):
            if state.shape[0] == 6 and len(model.dynamics.state_names) != 6:
                raise ValueError("trajectory state does not include declared augmented parameter slots")
            raise ValueError("trajectory state dimension does not match measurement dynamics")
        # The model validates the full normalized row.  Observed values are
        # replaced with zeros so a future holdout cannot affect this operation.
        safe_row = _redact_observation(row)
        evidence = model.evaluate(safe_row, state, with_jacobian=include_jacobian)
        names, units, _ = components(safe_row)
        records = evidence.get("records", [])
        provenance = _provenance(row, model_identity, trajectory_digest)
        if records:
            provenance.update(
                frame=records[0].get("frame") or frame,
                components=records[0].get("components", names),
                correction_count=len(records[0].get("corrections", [])),
            )
        output = {
            "measurement_id": identity,
            "time_s": row["time_s"],
            "kind": row["kind"],
            "mask": True,
            "status": "predicted",
            "valid": True,
            "components": list(names),
            "units": list(units),
            "predicted": list(evidence["native_predicted"]),
            "covariance": _json_value(evidence["native_covariance"]),
            "corrections": _safe_corrections(records),
            "provenance": provenance,
        }
        if simulate_sensor:
            output["simulated"] = _simulate_sensor(
                evidence["native_predicted"],
                evidence["native_covariance"],
                names,
                sensor_seed,
                identity,
            )
            output["simulation"] = {
                "kind": "synthetic_native_gaussian",
                "seed": sensor_seed,
                "units": list(units),
            }
        output.update(_request_metadata(row))
        if include_jacobian:
            output["jacobian"] = _json_value(evidence["native_jacobian"])
            output["parameter_order"] = list(evidence["parameter_order"])
            output["parameter_units"] = list(evidence["parameter_units"])
        output_rows.append(output)
    packet = {
        "schema": SCHEMA,
        "object_id": object_id,
        "frame": frame,
        "issue_cutoff_s": issue_cutoff_s,
        "interpolation": "none",
        "sensor_simulation": {
            "enabled": simulate_sensor,
            "seed": sensor_seed,
            "distribution": "multivariate_normal" if simulate_sensor else None,
        },
        "model": model_identity,
        "trajectory_sha256": trajectory_digest,
        "rows": output_rows,
        "summary": {
            "requested": len(rows),
            "predicted": sum(item["status"] == "predicted" for item in output_rows),
            "masked": sum(item["status"] == "masked" for item in output_rows),
            "unavailable": sum(item["status"] == "unavailable" for item in output_rows),
        },
    }
    packet["sha256"] = canonical_digest(packet)
    return packet


predict_observations = predict_measurements


@dataclass(frozen=True)
class MeasurementPredictionRequest:
    """Typed request helper for callers constructing one native row."""

    measurement_id: str
    time_s: float
    kind: str
    available_s: float | None = None
    mask: bool = True
    partition: str | None = None

    def to_mapping(self) -> dict[str, Any]:
        result = {
            "measurement_id": self.measurement_id,
            "time_s": self.time_s,
            "kind": self.kind,
            "available_s": self.available_s,
            "mask": self.mask,
        }
        if self.partition is not None:
            result["partition"] = self.partition
        return result


__all__ = [
    "SCHEMA",
    "MeasurementPredictionRequest",
    "predict_measurements",
    "predict_observations",
    "validate_prediction_request",
]
