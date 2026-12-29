"""Portable adapters for standalone orbit-determination evidence.

The receipt layer deliberately stays thin.  It owns input selection, fit and
holdout boundaries, source identity, and a stable JSON-shaped evidence record;
the numerical work remains in the maintained OD owners in
``sim.estimation``.  In particular, this module does not implement a second
filter, propagator, or GNSS measurement model.

The public adapter contract is intentionally small::

    METHODS
    validate(method, settings, sources)
    run(method, settings, sources, output_dir)

``settings`` is the ``analysis.orbit_determination`` mapping after its
``method`` member has been removed.  ``sources`` contains already-resolved
``Path`` values.  The supported JSON observation form is the normal OEL
``oel.observation_packet``; a compact list-of-rows form is accepted as an
authoring convenience and normalized through ``sim.observations`` before any
solver is called.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.covariance import validate_covariance
from sim.estimation.gnss_measurements import observations as normalize_gnss_observations
from sim.estimation.gnss_od import recover
from sim.estimation.gnss_products import Broadcast, Precise
from sim.estimation.partitioning import partition_time_arc
from sim.estimation.relative_od import (
    _measurement_innovation,
    _relative_transition_cache,
    hcw_measurement_vector,
    make_relative_od_arc,
    normalize_relative_od_dynamics,
    solve_batch_relative_od,
)
from sim.estimation.sequential_od import (
    SequentialODConfig,
    SequentialProcessNoise,
    _measurement,
    _predict_ukf,
    _quadratic,
    predict_sequential_state_covariance,
    run_sequential_orbit_od,
)
from sim.observations import ObservationPacket, ingest_observations, observation_packet_from_dict

# Keep the names stable and discoverable.  Aliases are accepted by
# ``validate``/``run`` for callers migrating from the direct solver names, but
# are intentionally not duplicated in METHODS.
METHODS = (
    "sequential_ekf",
    "sequential_ukf",
    "sequential_smoother",
    "relative_od",
    "gnss_code",
    "gnss_positions",
    "gnss_phase",
)
SCHEMA = "oel.receipt.od_sequential.v1"

_RELATIVE_MODEL_METHODS = {f"relative_od_{model}": model for model in ("hcw", "ss_j2", "th", "ya")}
_ALIASES = {
    "ekf": "sequential_ekf",
    "ukf": "sequential_ukf",
    "sequential": "sequential_ekf",
    "rts": "sequential_smoother",
    "smoother": "sequential_smoother",
    "sequential_rts": "sequential_smoother",
    "relative": "relative_od",
    "relative_batch": "relative_od",
    "gnss": "gnss_code",
    "gnss_position": "gnss_positions",
    "gnss_postprocessed": "gnss_code",
}

_SEQUENTIAL_METHODS = {"sequential_ekf", "sequential_ukf", "sequential_smoother"}
_GNSS_METHODS = {"gnss_code", "gnss_positions", "gnss_phase"}
_RELATIVE_METHODS = {"relative_od"}
_CONFIG_FIELDS = {item.name for item in fields(SequentialODConfig)}
_SOURCE_ALIASES = {
    "observations": ("observations", "observation_packet", "tracking"),
    "receiver": ("receiver", "observations", "observation_rinex"),
    "navigation": ("navigation", "broadcast", "nav"),
    "precise": ("precise", "sp3", "orbit"),
    "clock": ("clock", "clk", "precise_clock"),
}
_SOURCE_FIELDS = {
    "observations": ("observations", "observation_source", "packet", "source", "tracking"),
    "receiver": ("receiver", "receiver_source", "observations", "observation_source", "source"),
    "navigation": ("navigation", "navigation_source", "broadcast", "nav", "source"),
    "precise": ("precise", "precise_source", "sp3", "orbit", "source"),
    "clock": ("clock", "clock_source", "clk", "precise_clock", "source"),
}


def _canonical_method(method: str) -> str:
    if not isinstance(method, str) or not method.strip():
        raise ValueError("OD receipt method must be a non-empty string.")
    value = method.strip().lower().replace("-", "_")
    value = _ALIASES.get(value, value)
    # Convenient explicit relative-model spellings retain one adapter and use
    # the suffix as the solver setting.  This keeps the method contract broad
    # without creating near-duplicate receipt implementations.
    if value in _RELATIVE_MODEL_METHODS:
        value = "relative_od"
    if value not in METHODS:
        valid = ", ".join(METHODS)
        raise ValueError(f"unsupported OD receipt method {method!r}; valid methods: {valid}")
    return value


def _source_path(
    sources: Mapping[str, Path],
    role: str,
    *,
    required: bool = True,
    settings: Mapping[str, Any] | None = None,
) -> Path | None:
    for field in _SOURCE_FIELDS[role]:
        candidate = None if settings is None else settings.get(field)
        if candidate is None:
            continue
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError(f"{field} must name a declared data source")
        if candidate not in sources:
            raise ValueError(f"{field} refers to undeclared data source {candidate!r}")
        value = sources[candidate]
        if not isinstance(value, Path):
            raise TypeError(f"source {candidate!r} must be a pathlib.Path")
        path = value.expanduser()
        if not path.is_absolute():
            raise ValueError(f"source {candidate!r} must be an already-resolved absolute path")
        if not path.is_file():
            raise ValueError(f"source {candidate!r} does not exist or is not a regular file: {path}")
        if path.stat().st_size <= 0:
            raise ValueError(f"source {candidate!r} is empty: {path}")
        return path
    for key in _SOURCE_ALIASES[role]:
        if key in sources:
            value = sources[key]
            if not isinstance(value, Path):
                raise TypeError(f"source {key!r} must be a pathlib.Path")
            path = value.expanduser()
            if not path.is_absolute():
                raise ValueError(f"source {key!r} must be an already-resolved absolute path")
            if not path.is_file():
                raise ValueError(f"source {key!r} does not exist or is not a regular file: {path}")
            if path.stat().st_size <= 0:
                raise ValueError(f"source {key!r} is empty: {path}")
            return path
    if required:
        names = ", ".join(_SOURCE_ALIASES[role])
        raise ValueError(f"missing {role} source; provide one of: {names}")
    return None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"source is not a readable JSON document: {path}") from exc


def _source_manifest(sources: Mapping[str, Path]) -> dict[str, dict[str, Any]]:
    if not isinstance(sources, Mapping) or not sources:
        raise ValueError("sources must be a non-empty mapping of logical IDs to paths")
    result: dict[str, dict[str, Any]] = {}
    for key in sorted(sources):
        value = sources[key]
        if not isinstance(key, str) or not key.strip():
            raise TypeError("source keys must be non-empty strings")
        if not isinstance(value, Path):
            raise TypeError(f"source {key!r} must be a pathlib.Path")
        path = value.expanduser()
        if not path.is_absolute():
            raise ValueError(f"source {key!r} must be an already-resolved absolute path")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"source {key!r} does not exist or is not a regular file: {path}")
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                size += len(block)
                digest.update(block)
        result[key] = {"path": str(path), "bytes": size, "sha256": digest.hexdigest()}
    return result


def _jsonable(value: Any, *, _depth: int = 0) -> Any:
    """Convert solver values to strict JSON values and reject non-finite data."""
    if _depth > 80:
        raise ValueError("OD receipt value exceeds maximum nesting depth")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist(), _depth=_depth + 1)
    if isinstance(value, np.generic):
        return _jsonable(value.item(), _depth=_depth + 1)
    if is_dataclass(value):
        return _jsonable(asdict(value), _depth=_depth + 1)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item, _depth=_depth + 1) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item, _depth=_depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_jsonable(item, _depth=_depth + 1) for item in sorted(value, key=str)]
    if isinstance(value, (float, np.floating)):
        output = float(value)
        if not math.isfinite(output):
            raise ValueError("OD receipt contains a non-finite numeric value")
        return output
    if isinstance(value, (int, bool, str)) or value is None:
        return value
    raise TypeError(f"unsupported non-JSON value in OD receipt: {type(value).__name__}")


def _settings_mapping(settings: dict[str, Any], method: str) -> dict[str, Any]:
    if not isinstance(settings, dict):
        raise TypeError("OD receipt settings must be a dict")
    if "method" in settings:
        raise ValueError("settings must be analysis.orbit_determination with method removed")
    resolved = dict(settings)
    model = _RELATIVE_MODEL_METHODS.get(method.strip().lower().replace("-", "_"))
    if model is not None:
        if "dynamics_model" in resolved and normalize_relative_od_dynamics(resolved["dynamics_model"]) != model:
            raise ValueError("relative OD method conflicts with dynamics_model")
        resolved["dynamics_model"] = model
    return resolved


def _observation_packet(path: Path, settings: Mapping[str, Any]) -> ObservationPacket:
    payload = _read_json(path)
    if isinstance(payload, list):
        return ingest_observations(
            object_id=str(settings.get("object_id", "target")),
            observations=payload,
            source_label=str(settings.get("source_label", path.name)),
            frame=str(settings.get("frame", "eci")),
            position_units=str(settings.get("position_units", "km")),
            velocity_units=str(settings.get("velocity_units", "km/s")),
            time_units=str(settings.get("time_units", "s")),
        )
    if not isinstance(payload, Mapping):
        raise ValueError(f"observation source must contain a packet object or row list: {path}")
    if payload.get("kind") == "oel.observation_packet":
        return observation_packet_from_dict(payload)
    rows = payload.get("observations", payload.get("rows"))
    if not isinstance(rows, list):
        raise ValueError("observation source must contain an observation packet or observations list")
    return ingest_observations(
        object_id=str(payload.get("object_id", settings.get("object_id", "target"))),
        observations=rows,
        source_label=str(payload.get("source", settings.get("source_label", path.name))),
        frame=str(payload.get("frame", settings.get("frame", "eci"))),
        position_units=str(payload.get("position_units", settings.get("position_units", "km"))),
        velocity_units=str(payload.get("velocity_units", settings.get("velocity_units", "km/s"))),
        time_units=str(payload.get("time_units", settings.get("time_units", "s"))),
    )


def _vector(value: Any, size: int, name: str) -> np.ndarray:
    try:
        output = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite length-{size} numeric vector") from exc
    if output.size != size or not np.all(np.isfinite(output)):
        raise ValueError(f"{name} must be a finite length-{size} numeric vector")
    return output


def _matrix(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    try:
        output = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite {shape[0]}x{shape[1]} matrix") from exc
    if output.shape != shape or not np.all(np.isfinite(output)):
        raise ValueError(f"{name} must be a finite {shape[0]}x{shape[1]} matrix")
    return output


def _initial_value(settings: Mapping[str, Any], name: str) -> Any:
    value = settings.get(name)
    if value is not None:
        return value
    alias = "initial_state" if name == "initial_state_eci_km_s" else "initial_covariance"
    value = settings.get(alias)
    if isinstance(value, Mapping):
        for key in ("eci_km_s", "state", "value", "matrix", "covariance"):
            if key in value:
                return value[key]
    return value


def _config(settings: Mapping[str, Any], method: str) -> SequentialODConfig:
    raw = dict(settings.get("config", settings.get("solver", {})) or {})
    if not isinstance(raw, dict):
        raise TypeError("sequential config must be a mapping")
    # Also accept direct SequentialODConfig fields.  Study fields such as
    # fit_duration_s remain outside the estimator configuration.
    for key in _CONFIG_FIELDS:
        if key in settings and key not in raw:
            raw[key] = settings[key]
    unknown = set(raw) - _CONFIG_FIELDS
    if unknown:
        raise ValueError(f"unsupported sequential config fields: {', '.join(sorted(unknown))}")
    if "process_noise" in raw and not isinstance(raw["process_noise"], SequentialProcessNoise):
        noise = raw["process_noise"]
        if not isinstance(noise, Mapping):
            raise TypeError("process_noise must be a mapping")
        raw["process_noise"] = SequentialProcessNoise(**dict(noise))
    if method == "sequential_ekf":
        expected = "ekf"
    elif method == "sequential_ukf":
        expected = "ukf"
    else:
        expected = str(raw.get("estimator", "ekf"))
    if "estimator" in raw and str(raw["estimator"]).lower() != expected:
        raise ValueError(f"method {method!r} conflicts with estimator={raw['estimator']!r}")
    raw["estimator"] = expected
    try:
        return SequentialODConfig(**raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid sequential OD configuration: {exc}") from exc


def _context(settings: Mapping[str, Any]) -> OrbitContext:
    raw = dict(settings.get("orbit_context", {}) or {})
    if not isinstance(raw, dict):
        raise TypeError("orbit_context must be a mapping")
    allowed = {"mu_km3_s2", "mass_kg", "area_m2", "cd", "cr"}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unsupported orbit_context fields: {', '.join(sorted(unknown))}")
    raw.setdefault("mu_km3_s2", EARTH_MU_KM3_S2)
    raw.setdefault("mass_kg", 100.0)
    try:
        return OrbitContext(**raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid orbit_context: {exc}") from exc


def _propagator(settings: Mapping[str, Any], config: SequentialODConfig) -> OrbitPropagator:
    configured = settings.get("propagator", {})
    if isinstance(configured, str):
        if configured.strip().lower() not in {"onp", "numerical", "two_body", "two-body"}:
            raise ValueError("sequential OD supports the ONP/two_body propagator only")
        raw = {}
    else:
        raw = dict(configured or {})
    if not isinstance(raw, dict):
        raise TypeError("propagator must be a mapping")
    allowed = {
        "model",
        "cr3bp_system_name",
        "integrator",
        "adaptive_atol",
        "adaptive_rtol",
        "acceleration_mode",
        "numeric_backend",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"unsupported propagator fields: {', '.join(sorted(unknown))}")
    raw.setdefault("model", str(settings.get("dynamics_model", "two_body")))
    raw.setdefault("numeric_backend", config.numeric_backend)
    if str(raw["model"]).strip().lower() != "two_body":
        raise ValueError("sequential OD supports the ECI two_body ONP model only")
    try:
        return OrbitPropagator(**raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid propagator: {exc}") from exc


def _partition_rows(
    packet: ObservationPacket,
    settings: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows = packet.observations
    if not rows:
        raise ValueError("observation packet is empty")
    times = np.asarray([float(row["time_s"]) for row in rows], dtype=float)
    if np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
        raise ValueError("sequential OD receipt requires strictly increasing observation times")
    fit_block = settings.get("fit", {})
    holdout_block = settings.get("holdout", {})
    if fit_block is not None and not isinstance(fit_block, Mapping):
        raise TypeError("fit must be a mapping when supplied")
    if holdout_block is not None and not isinstance(holdout_block, Mapping):
        raise TypeError("holdout must be a mapping when supplied")
    fit_duration = settings.get("fit_duration_s", dict(fit_block or {}).get("duration_s"))
    holdout_duration = settings.get("holdout_duration_s", dict(holdout_block or {}).get("duration_s"))
    if fit_duration is not None:
        try:
            fit_duration_value = float(fit_duration)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("fit_duration_s must be finite") from exc
        if not np.isfinite(fit_duration_value) or fit_duration_value <= 0.0:
            raise ValueError("fit_duration_s must be finite and positive")
        fit_end = float(times[0]) + fit_duration_value
        if holdout_duration is None:
            holdout_end = float(times[-1])
        else:
            holdout_duration_value = float(holdout_duration)
            holdout_end = fit_end + holdout_duration_value
        if not np.isfinite(holdout_end) or holdout_end < fit_end:
            raise ValueError("holdout_duration_s must be finite and nonnegative")
    else:
        fit_end = None
        holdout_end = None
    fit: list[dict[str, Any]] = []
    fit_indices: list[int] = []
    holdout: list[dict[str, Any]] = []
    holdout_indices: list[int] = []
    excluded: list[dict[str, Any]] = []
    for index, raw in enumerate(rows):
        row = dict(raw)
        declared = str(row.get("partition", "unassigned") or "unassigned").lower()
        if declared == "excluded":
            excluded.append(
                {"source_index": index, "observation_id": row.get("observation_id"), "reason": "declared_excluded"}
            )
            continue
        if declared == "holdout":
            if fit_end is not None and float(row["time_s"]) <= fit_end:
                raise ValueError("declared holdout observation is at or before the fit boundary")
            holdout.append(row)
            holdout_indices.append(index)
            continue
        if fit_end is not None and float(row["time_s"]) > fit_end:
            if holdout_end is None or float(row["time_s"]) <= holdout_end:
                holdout.append(row)
                holdout_indices.append(index)
            else:
                excluded.append(
                    {
                        "source_index": index,
                        "observation_id": row.get("observation_id"),
                        "reason": "outside_declared_arc",
                    }
                )
            continue
        fit.append(row)
        fit_indices.append(index)
    if any(float(row["time_s"]) <= float(fit[-1]["time_s"]) for row in holdout) if fit and holdout else False:
        raise ValueError("holdout observations must occur strictly after the final fit epoch")
    if len(fit) < 3:
        raise ValueError("sequential OD receipt requires at least three fit observations")
    if any(str(row.get("partition", "unassigned")).lower() == "fit" for row in rows) and fit_end is not None:
        # A declared fit row beyond the explicit time boundary is future data,
        # not something the adapter may silently relabel.
        declared_fit_after = [
            row
            for row in rows
            if str(row.get("partition", "unassigned")).lower() == "fit" and float(row["time_s"]) > fit_end
        ]
        if declared_fit_after:
            raise ValueError("declared fit observation lies beyond fit_duration_s")
    return (
        fit,
        holdout,
        excluded,
        {
            "strategy": "declared_partition" if fit_end is None else "declared_partition_then_time_window",
            "fit_duration_s": None if fit_end is None else float(fit_end - times[0]),
            "holdout_duration_s": None if fit_end is None else float(max(0.0, holdout_end - fit_end)),
            "fit_source_indices": fit_indices,
            "holdout_source_indices": holdout_indices,
            "excluded_source_indices": [item["source_index"] for item in excluded],
        },
    )


def _packet_with_rows(packet: ObservationPacket, rows: Sequence[Mapping[str, Any]]) -> ObservationPacket:
    data = packet.to_dict()
    # A solver input may contain only fit rows.  All selected rows are made
    # explicitly unassigned so the direct sequential owner can validate them;
    # the original partitions remain in the receipt's boundary record.
    data["observations"] = [{**dict(row), "partition": "unassigned"} for row in rows]
    return observation_packet_from_dict(data)


def _truth_rows(
    settings: Mapping[str, Any],
    sources: Mapping[str, Path],
    original_rows: Sequence[Mapping[str, Any]],
    selected_indices: Sequence[int],
) -> np.ndarray | None:
    value: Any = settings.get("truth_states_eci_km_s")
    if value is None:
        truth_path = sources.get("truth")
        if truth_path is not None:
            payload = _read_json(truth_path)
            if isinstance(payload, Mapping):
                value = payload.get("truth_states_eci_km_s", payload.get("states_eci_km_s", payload.get("states")))
            else:
                value = payload
    if value is None:
        candidates = []
        for row in original_rows:
            candidate = row.get("truth_state_eci_km_s", row.get("truth_state"))
            candidates.append(candidate)
        if all(item is not None for item in candidates):
            value = candidates
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 6 or not np.all(np.isfinite(array)):
        raise ValueError("truth states must be a finite N x 6 ECI array")
    if array.shape[0] == len(original_rows):
        return array[np.asarray(selected_indices, dtype=int)]
    if array.shape[0] == len(selected_indices):
        return array
    raise ValueError("truth state count must match the source rows or selected fit/holdout rows")


def _measurement_record(
    row: Mapping[str, Any], record: Mapping[str, Any], *, partition: str, source_index: int
) -> dict[str, Any]:
    z, h, r = _measurement(row)
    state = np.asarray(record.get("predicted_state", record.get("state", [])), dtype=float)
    covariance = np.asarray(record.get("predicted_covariance", record.get("covariance", [])), dtype=float)
    if state.size < 6 or covariance.shape[0] < 6:
        raise ValueError("sequential solver record lacks a six-state prediction")
    jacobian = h[:, : state.size]
    innovation_covariance = jacobian @ covariance @ jacobian.T + r
    innovation = np.asarray(record.get("innovation", z - jacobian @ state), dtype=float)
    predicted_measurement = np.asarray(record.get("predicted_measurement", jacobian @ state), dtype=float)
    return {
        "source_index": int(source_index),
        "sample_index": int(record.get("sample_index", source_index)),
        "observation_id": row.get("observation_id", f"observation:{source_index:06d}"),
        "partition": partition,
        "time_s": float(row["time_s"]),
        "measurement_dimension": int(z.size),
        "observed_measurement": z.tolist(),
        "predicted_measurement": predicted_measurement.tolist(),
        "innovation": innovation.tolist(),
        "innovation_covariance": innovation_covariance.tolist(),
        "nis": float(_quadratic(innovation, innovation_covariance)),
        "measurement_accepted": record.get("measurement_accepted"),
    }


def _forecast_records(
    rows: Sequence[Mapping[str, Any]],
    source_indices: Sequence[int],
    terminal: Mapping[str, Any],
    *,
    config: SequentialODConfig,
    propagator: OrbitPropagator,
    context: OrbitContext,
    environment: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not rows:
        return []
    times = np.asarray([float(row["time_s"]) for row in rows], dtype=float)
    initial_time = float(terminal["time_s"])
    if np.any(times <= initial_time) or np.any(np.diff(times) <= 0.0):
        raise ValueError("holdout epochs must be strictly later than the final fit epoch")
    state0 = np.asarray(terminal["filtered_state"], dtype=float)
    covariance0 = np.asarray(terminal["filtered_covariance"], dtype=float)
    if config.estimator == "ekf":
        predicted = predict_sequential_state_covariance(
            state0,
            covariance0,
            initial_time_s=initial_time,
            prediction_times_s=times,
            config=config,
            propagator=propagator,
            orbit_context=context,
            environment=environment,
        )
    else:
        # The public helper is intentionally EKF-named.  Use the same private
        # UKF predictor as the direct sequential owner for UKF holdout parity.
        current_state, current_covariance, current_time = state0, covariance0, initial_time
        predicted = []
        for target in times:
            current_state, current_covariance, _bundle = _predict_ukf(
                current_state,
                current_covariance,
                current_time,
                float(target - current_time),
                propagator,
                context,
                dict(environment),
                config,
            )
            predicted.append(
                {
                    "time_s": float(target),
                    "state_eci_km_km_s": current_state.tolist(),
                    "covariance_eci_km_km_s": current_covariance.tolist(),
                }
            )
            current_time = float(target)
    output: list[dict[str, Any]] = []
    for row, source_index, forecast in zip(rows, source_indices, predicted, strict=True):
        state = np.asarray(forecast["state_eci_km_km_s"], dtype=float)
        covariance = np.asarray(forecast["covariance_eci_km_km_s"], dtype=float)
        z, h, r = _measurement(row)
        predicted_measurement = h @ state
        innovation = z - predicted_measurement
        innovation_covariance = h @ covariance @ h.T + r
        output.append(
            {
                "source_index": int(source_index),
                "observation_id": row.get("observation_id", f"observation:{source_index:06d}"),
                "time_s": float(row["time_s"]),
                "assimilated": False,
                "predicted_state": state.tolist(),
                "predicted_covariance": covariance.tolist(),
                "observed_measurement": z.tolist(),
                "predicted_measurement": predicted_measurement.tolist(),
                "innovation": innovation.tolist(),
                "innovation_covariance": innovation_covariance.tolist(),
                "nis": float(_quadratic(innovation, innovation_covariance)),
            }
        )
    return output


def _state_covariance_evidence(
    fit_records: Sequence[Mapping[str, Any]],
    holdout_records: Sequence[Mapping[str, Any]],
    checks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "frame": "ECI",
        "state_order": ["x", "y", "z", "vx", "vy", "vz"],
        "state_units": ["km", "km", "km", "km/s", "km/s", "km/s"],
        "fit": [
            {
                "sample_index": row.get("sample_index"),
                "time_s": row.get("time_s"),
                "predicted": row.get("predicted_covariance"),
                "filtered": row.get("filtered_covariance"),
                "smoothed": row.get("smoothed_covariance"),
            }
            for row in fit_records
        ],
        "holdout": [
            {
                "source_index": row.get("source_index"),
                "time_s": row.get("time_s"),
                "predicted": row.get("predicted_covariance"),
                "innovation": row.get("innovation_covariance"),
            }
            for row in holdout_records
        ],
        "checks": dict(checks or {}),
    }


def _precision_code_observations(result):
    """Expose the same link residuals used in the code fit and prediction."""
    rows = []
    decisions = {record["time_s"]: record.get("measurement_accepted") for record in result["records"]}
    for partition, epochs in (("fit", result.get("measurements", [])), ("holdout", result.get("holdout", []))):
        for epoch in epochs:
            for term in epoch.get("terms", []):
                if "code_residual_m" not in term:
                    continue
                accepted = decisions.get(epoch["time_s"]) if partition == "fit" else False
                decision = "accepted" if accepted else ("rejected" if accepted is False else "unclassified")
                rows.append({
                    "observation_id": f"code:{partition}:{len(rows):06d}",
                    "time_s": epoch["time_s"],
                    "source_index": epoch.get("source_index"),
                    "partition": partition,
                    "measurement_type": "code",
                    "signal_id": term["sv"],
                    "code_ids": term.get("code_ids", []),
                    "observed": term["code_m"],
                    "predicted": term["predicted_m"],
                    "residual": term["code_residual_m"],
                    "units": "m",
                    "accepted": accepted,
                    "decision": decision if partition == "fit" else "withheld",
                })
    return rows


def _review_observations(
    residual_records: Sequence[Mapping[str, Any]], *, units: str = "native"
) -> list[dict[str, Any]]:
    """Expand vector innovations into stable scalar review rows."""
    output: list[dict[str, Any]] = []
    for record in residual_records:
        observed = record.get("observed_measurement")
        predicted = record.get("predicted_measurement")
        innovation = record.get("innovation", record.get("residual"))
        if not isinstance(observed, Sequence) or isinstance(observed, (str, bytes, bytearray)):
            continue
        if not isinstance(predicted, Sequence) or not isinstance(innovation, Sequence):
            continue
        for component, (measured, estimate, residual) in enumerate(zip(observed, predicted, innovation, strict=False)):
            output.append(
                {
                    "observation_id": record.get("observation_id", f"observation:{len(output):06d}"),
                    "source_index": record.get("source_index"),
                    "time_s": record.get("time_s"),
                    "partition": record.get("partition"),
                    "measurement_type": "od_component",
                    "component": component,
                    "observed": measured,
                    "predicted": estimate,
                    "residual": residual,
                    "innovation": residual,
                    "units": units,
                    "accepted": record.get("measurement_accepted", record.get("assimilated") is not False),
                    "decision": (
                        "withheld" if record.get("partition") != "fit"
                        else "rejected" if record.get("measurement_accepted") is False
                        else "assimilated"
                    ),
                }
            )
    return output


def _write_report(output_dir: Path, report: Mapping[str, Any]) -> dict[str, Any]:
    output = output_dir.expanduser()
    if not output.is_absolute():
        raise ValueError("output_dir must be an absolute pathlib.Path")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "od_sequential_report.json"
    payload = _jsonable(report)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}


def _common_report(
    method: str,
    settings: Mapping[str, Any],
    sources: Mapping[str, Path],
    solver: str,
    source_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "oel.receipt.od_sequential.v1",
        "method": method,
        "solver": {"module": solver.rsplit(".", 1)[0], "function": solver.rsplit(".", 1)[-1]},
        "settings": _jsonable(dict(settings)),
        "sources": _jsonable(source_manifest),
        "fit": {"count": 0, "records": []},
        "holdout": {"count": 0, "records": [], "status": "not_evaluated"},
        "residuals": [],
        "covariance": {},
    }


def _run_sequential(
    method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    packet_path = _source_path(sources, "observations", settings=settings)
    assert packet_path is not None
    packet = _observation_packet(packet_path, settings)
    if str(packet.to_dict().get("frame", "")).upper() != "ECI":
        raise ValueError("sequential OD receipt requires an ECI observation packet")
    fit_rows, holdout_rows, excluded_rows, partition = _partition_rows(packet, settings)
    original_rows = packet.observations
    fit_indices = partition["fit_source_indices"]
    holdout_indices = partition["holdout_source_indices"]
    initial = _vector(_initial_value(settings, "initial_state_eci_km_s"), 6, "initial_state_eci_km_s")
    covariance = _matrix(_initial_value(settings, "initial_covariance"), (6, 6), "initial_covariance")
    validate_covariance(covariance, 6, name="initial_covariance")
    config = _config(settings, method)
    propagator = _propagator(settings, config)
    context = _context(settings)
    environment = dict(settings.get("environment", {}) or {})
    if not isinstance(environment, dict):
        raise TypeError("environment must be a mapping")
    fit_packet = _packet_with_rows(packet, fit_rows)
    truth_fit = _truth_rows(settings, sources, original_rows, fit_indices)
    solver_report = run_sequential_orbit_od(
        fit_packet,
        initial_state_eci_km_s=initial,
        initial_covariance=covariance,
        config=config,
        propagator=propagator,
        orbit_context=context,
        environment=environment,
        truth_states_eci_km_s=truth_fit,
    )
    fit_records = list(solver_report["records"])
    holdout_records = _forecast_records(
        holdout_rows,
        holdout_indices,
        fit_records[-1],
        config=config,
        propagator=propagator,
        context=context,
        environment=environment,
    )
    residuals = [
        _measurement_record(row, record, partition="fit", source_index=source_index)
        for row, record, source_index in zip(fit_rows, fit_records, fit_indices, strict=True)
    ]
    for _row, record in zip(holdout_rows, holdout_records, strict=True):
        residuals.append(
            {
                "source_index": record["source_index"],
                "observation_id": record["observation_id"],
                "partition": "holdout",
                "time_s": record["time_s"],
                "observed_measurement": record["observed_measurement"],
                "predicted_measurement": record["predicted_measurement"],
                "innovation": record["innovation"],
                "innovation_covariance": record["innovation_covariance"],
                "nis": record["nis"],
                "measurement_accepted": False,
            }
        )
    covariance_evidence = _state_covariance_evidence(
        fit_records,
        holdout_records,
        solver_report.get("covariance_checks"),
    )
    report = _common_report(
        method,
        settings,
        sources,
        "sim.estimation.sequential_od.run_sequential_orbit_od",
        manifest,
    )
    report.update(
        {
            "object_id": packet.to_dict().get("object_id"),
            "state_contract": solver_report.get("state_contract"),
            "boundary": {
                **partition,
                "fit_count": len(fit_rows),
                "holdout_count": len(holdout_rows),
                "excluded": excluded_rows,
                "fit_sample_ids": [row.get("observation_id") for row in fit_rows],
                "holdout_sample_ids": [row.get("observation_id") for row in holdout_rows],
            },
            "fit": {
                "count": len(fit_records),
                "records": fit_records,
                "solver_metrics": {
                    "accepted_count": solver_report.get("accepted_count"),
                    "rejected_count": solver_report.get("rejected_count"),
                    "innovation_statistics": solver_report.get("innovation_statistics"),
                },
            },
            "holdout": {
                "count": len(holdout_records),
                "status": "evaluated" if holdout_records else "not_evaluated",
                "records": holdout_records,
            },
            "residuals": residuals,
            "observations": _review_observations(residuals, units="km or km/s"),
            "forecasts": holdout_records,
            "covariance": {
                "fit": covariance_evidence["fit"],
                "holdout": covariance_evidence["holdout"],
            },
            "covariance_contract": {
                "frame": covariance_evidence["frame"],
                "state_order": covariance_evidence["state_order"],
                "state_units": covariance_evidence["state_units"],
                "checks": covariance_evidence["checks"],
            },
            "smoothing": {
                "available": True,
                "records": [
                    {
                        "sample_index": row.get("sample_index"),
                        "time_s": row.get("time_s"),
                        "state": row.get("smoothed_state"),
                        "covariance": row.get("smoothed_covariance"),
                    }
                    for row in fit_records
                ],
            },
            "solver_report": solver_report,
            "direct_solver_parity": {
                "status": "direct_owner_used",
                "fit_sample_ids_preserved": True,
                "fit_records_are_direct_solver_records": True,
                "holdout_assimilated": False,
            },
            "evidence_status": "ready"
            if solver_report.get("quality_gates", {}).get("covariance_symmetric_psd", False)
            else "review_required",
        }
    )
    return report


def _load_relative_source(path: Path) -> dict[str, Any]:
    payload = _read_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError("relative OD source must be a JSON object")
    if isinstance(payload.get("arc"), Mapping):
        payload = payload["arc"]
    return dict(payload)


def _relative_settings(settings: Mapping[str, Any], payload: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(payload)
    merged.update({key: value for key, value in settings.items() if key not in {"method"}})
    return merged


def _relative_args(settings: Mapping[str, Any], payload: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    merged = _relative_settings(settings, payload)
    required = ("times_s", "measurements", "measurement_model", "noise_diag")
    missing = [key for key in required if key not in merged]
    if missing:
        raise ValueError(f"relative OD source/settings missing: {', '.join(missing)}")
    arc = make_relative_od_arc(
        times_s=merged["times_s"],
        measurements=merged["measurements"],
        measurement_model=str(merged["measurement_model"]),
        noise_diag=merged["noise_diag"],
        covariance_blocks=merged.get("covariance_blocks"),
        measurement_origin=str(merged.get("measurement_origin", "chief")),
    )
    model = normalize_relative_od_dynamics(str(merged.get("dynamics_model", "hcw")))
    initial = _vector(merged.get("initial_guess_ric"), 6, "initial_guess_ric")
    kwargs = {
        "dynamics_model": model,
        "initial_guess_ric": initial,
        "fit_duration_s": merged.get("fit_duration_s"),
        "holdout_duration_s": merged.get("holdout_duration_s"),
        "mean_motion_rad_s": merged.get("mean_motion_rad_s"),
        "chief_initial_state_eci_km_s": None
        if merged.get("chief_initial_state_eci_km_s") is None
        else _vector(merged["chief_initial_state_eci_km_s"], 6, "chief_initial_state_eci_km_s"),
        "truth_initial_relative_state_ric": None
        if merged.get("truth_initial_relative_state_ric") is None
        else _vector(merged["truth_initial_relative_state_ric"], 6, "truth_initial_relative_state_ric"),
        "max_nfev": int(merged.get("max_nfev", 40)),
        "robust_loss": str(merged.get("robust_loss", "linear")),
        "robust_f_scale": float(merged.get("robust_f_scale", 1.0)),
        "sigma_clip_threshold": merged.get("sigma_clip_threshold"),
        "prior_mean_native": None
        if merged.get("prior_mean_native") is None
        else _vector(merged["prior_mean_native"], 6, "prior_mean_native"),
        "prior_covariance_native": None
        if merged.get("prior_covariance_native") is None
        else _matrix(merged["prior_covariance_native"], (6, 6), "prior_covariance_native"),
        "mu_km3_s2": float(merged.get("mu_km3_s2", 398600.4418)),
        "j2": float(merged.get("j2", 1.08262668e-3)),
        "earth_radius_km": float(merged.get("earth_radius_km", 6378.137)),
        "maximum_ss_eccentricity": float(merged.get("maximum_ss_eccentricity", 0.01)),
        "integration_substep_s": float(merged.get("integration_substep_s", 10.0)),
        "transition_evaluation_method": str(merged.get("transition_evaluation_method", "direct")),
        "numeric_backend": str(merged.get("numeric_backend", "rust")),
    }
    return arc, kwargs


def _relative_residuals(
    arc: Any, report: Mapping[str, Any], kwargs: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    times = np.asarray([item.time_s for item in arc.observations], dtype=float)
    partition = partition_time_arc(
        times, fit_duration_s=kwargs.get("fit_duration_s"), holdout_duration_s=kwargs.get("holdout_duration_s")
    )
    estimated = _vector(report["estimated_initial_state_ric"], 6, "estimated_initial_state_ric")
    provenance: dict[str, Any] = {}
    transitions = _relative_transition_cache(
        kwargs["dynamics_model"],
        times,
        mean_motion_rad_s=kwargs.get("mean_motion_rad_s"),
        chief_initial_state_eci_km_s=kwargs.get("chief_initial_state_eci_km_s"),
        mu_km3_s2=kwargs["mu_km3_s2"],
        j2=kwargs["j2"],
        earth_radius_km=kwargs["earth_radius_km"],
        maximum_ss_eccentricity=kwargs["maximum_ss_eccentricity"],
        integration_substep_s=kwargs["integration_substep_s"],
        transition_evaluation_method=kwargs["transition_evaluation_method"],
        numeric_backend=kwargs["numeric_backend"],
        provenance=provenance,
    )
    fit, holdout = [], []
    for index, (obs, include_fit, include_holdout) in enumerate(
        zip(arc.observations, partition.fit_mask, partition.holdout_mask, strict=True)
    ):
        state = transitions[float(obs.time_s)] @ estimated
        predicted = hcw_measurement_vector(arc.measurement_model, state, measurement_origin=arc.measurement_origin)
        residual = _measurement_innovation(arc.measurement_model, obs.vector, predicted)
        covariance = (
            obs.covariance
            if obs.covariance is not None
            else np.diag(np.square(np.sqrt(np.maximum(obs.noise_diag, 1e-18))))
        )
        covariance = np.asarray(covariance, dtype=float)
        item = {
            "source_index": index,
            "observation_id": f"relative:observation:{index:06d}",
            "time_s": float(obs.time_s),
            "measurement_model": arc.measurement_model,
            "frame": "RIC",
            "observed_measurement": obs.vector.tolist(),
            "predicted_measurement": np.asarray(predicted).tolist(),
            "residual": np.asarray(residual).tolist(),
            "covariance": covariance.tolist(),
            "weighted_residual": np.linalg.solve(np.linalg.cholesky(covariance), residual).tolist(),
        }
        if include_fit:
            fit.append({**item, "partition": "fit"})
        elif include_holdout:
            holdout.append({**item, "partition": "holdout"})
    return fit, holdout, {"partition": partition.summary, "transition_provenance": provenance}


def _run_relative(
    settings: Mapping[str, Any], sources: Mapping[str, Path], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    path = _source_path(sources, "observations", settings=settings)
    assert path is not None
    payload = _load_relative_source(path)
    arc, kwargs = _relative_args(settings, payload)
    report = solve_batch_relative_od(arc, output_dir=None, **kwargs)
    fit_residuals, holdout_residuals, boundaries = _relative_residuals(arc, report, kwargs)
    output = _common_report(
        "relative_od",
        settings,
        sources,
        "sim.estimation.relative_od.solve_batch_relative_od",
        manifest,
    )
    output.update(
        {
            "state_contract": {
                "frame": "RIC",
                "representation": "relative_cartesian_position_velocity",
                "units": ["km", "km", "km", "km/s", "km/s", "km/s"],
                "order": ["R_km", "I_km", "C_km", "Rdot_km_s", "Idot_km_s", "Cdot_km_s"],
            },
            "boundary": boundaries,
            "fit": {"count": len(fit_residuals), "records": fit_residuals, "metrics": report.get("fit_metrics")},
            "holdout": {
                "count": len(holdout_residuals),
                "status": "evaluated" if holdout_residuals else "not_evaluated",
                "records": holdout_residuals,
                "metrics": report.get("holdout_metrics"),
            },
            "residuals": [*fit_residuals, *holdout_residuals],
            "observations": _review_observations([*fit_residuals, *holdout_residuals], units="RIC native"),
            "forecasts": holdout_residuals,
            "covariance": {
                "fit": [
                    {
                        "covariance_id": "relative_od:parameter_covariance",
                        "matrix": report.get("covariance_native"),
                        "partition": "fit",
                        "frame": "RIC",
                    }
                ],
                "holdout": [],
            },
            "covariance_contract": {
                "parameter_order": report.get("solver", {}).get("parameter_names", []),
                "parameter_units": ["km", "km", "km", "km/s", "km/s", "km/s"],
                "parameter_covariance_native": report.get("covariance_native"),
                "measurement_covariance_in_residual_records": True,
            },
            "smoothing": {"available": False},
            "solver_report": report,
            "direct_solver_parity": {
                "status": "direct_owner_used",
                "selected_sample_ids_preserved": True,
                "holdout_assimilated": False,
            },
            "evidence_status": report.get("quality_gates", {}).get("evidence_status", "review_required"),
        }
    )
    return output


def _pair_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    raw = settings.get("signal_pairs", settings.get("pairs"))
    if raw is None:
        raw = {
            "G": {
                "code": ["C1W", "C2W"],
                "phase": ["L1C", "L2W"],
                "sigma_code_m": 1.0,
                "sigma_phase_m": 0.01,
            }
        }
    if not isinstance(raw, Mapping):
        raise TypeError("signal_pairs must be a mapping")
    output = {}
    from sim.estimation.gnss_measurements import SignalPair

    for system, value in raw.items():
        if not isinstance(value, Mapping):
            raise TypeError(f"GNSS signal pair {system!r} must be a mapping")
        output[str(system)] = SignalPair(
            tuple(value["code"]),
            tuple(value["phase"]),
            float(value.get("sigma_code_m", 1.0)),
            float(value.get("sigma_phase_m", 0.01)),
            tuple(value.get("code_bias_m", (0.0, 0.0))),
            tuple(value.get("phase_bias_m", (0.0, 0.0))),
        )
    return output


def _gnss_rows(path: Path, settings: Mapping[str, Any]) -> list[dict[str, Any]]:
    if path.suffix.lower() in {".json", ".jsn"}:
        payload = _read_json(path)
        if isinstance(payload, Mapping):
            rows = payload.get("epochs", payload.get("rows", payload.get("observations")))
        else:
            rows = payload
        if not isinstance(rows, list):
            raise ValueError("GNSS JSON source must contain epochs/rows")
        return [dict(row) for row in rows]
    from sim.data_io.rinex import read_rinex

    document = read_rinex(path)
    return normalize_gnss_observations(
        document,
        _pair_settings(settings),
        numeric_backend=settings.get("numeric_backend", "rust"),
        receipt=str(settings.get("receiver_receipt", path.name)),
        source_corrections=list(settings.get("source_corrections", []) or []),
        receiver_clock_applied=bool(settings.get("receiver_clock_applied", False)),
        first=int(settings.get("first", 0)),
        stop=None if settings.get("stop") is None else int(settings["stop"]),
    )


def _gnss_product(rows: Sequence[Mapping[str, Any]], settings: Mapping[str, Any], sources: Mapping[str, Path]):
    mode = str(settings.get("product_mode", "broadcast")).strip().lower()
    if mode == "broadcast":
        path = _source_path(sources, "navigation", settings=settings)
        assert path is not None
        from sim.data_io.rinex import read_rinex

        document = read_rinex(path)
        fit_count = int(settings.get("fit_count", len(rows) - int(settings.get("holdout_count", 1))))
        cutoff = float(settings.get("cutoff_gps_s", rows[fit_count - 1]["tag"]))
        return Broadcast(
            document,
            cutoff_gps_s=cutoff,
            receipt=str(settings.get("product_receipt", path.name)),
            message_duration_s=float(settings.get("message_duration_s", 30.0)),
        )
    if mode in {"precise", "postprocessed"}:
        path = _source_path(sources, "precise", settings=settings)
        assert path is not None
        if path.suffix.lower() in {".json", ".jsn"}:
            payload = _read_json(path)
            if isinstance(payload, Mapping) and isinstance(payload.get("gnss_product"), Mapping):
                payload = payload["gnss_product"]
            if isinstance(payload, Mapping) and isinstance(payload.get("records"), Mapping):
                # This is the frozen precise-product interchange emitted by
                # sim.estimation.mixed_gnss.  It retains support epochs,
                # clocks, event flags, frame and relativity conventions.
                from sim.estimation.mixed_gnss import _product

                return _product(dict(payload))
        from sim.data_io.precise import _read_sp3_tracks
        from sim.data_io.rinex import read_rinex_clocks

        svs = sorted({str(signal["sv"]) for row in rows for signal in row.get("signals", [])})
        trajectories = _read_sp3_tracks(
            path, svs, frame=str(settings.get("sp3_frame", "ITRF")), derive_velocity=True
        )
        clock_path = _source_path(sources, "clock", required=False, settings=settings)
        clocks = None if clock_path is None else read_rinex_clocks(clock_path, time_system="GPS")
        return Precise(
            trajectories,
            receipt=str(settings.get("product_receipt", path.name)),
            realization=str(settings.get("realization", "IGSR3")),
            relativity_in_clock=bool(settings.get("relativity_in_clock", False)),
            clocks=clocks,
            orbit_step_s=float(settings.get("orbit_step_s", 300.0)),
            clock_step_s=float(settings.get("clock_step_s", 30.0)),
        )
    raise ValueError("product_mode must be broadcast, precise, or postprocessed")


def _gnss_rotation(settings: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]):
    matrices = settings.get("rotation_matrices")
    if matrices is None and any("eci_to_fixed" in row for row in rows):
        if not all("eci_to_fixed" in row for row in rows):
            raise ValueError("Prepared GNSS rotations require eci_to_fixed at every epoch")
        matrices = [row["eci_to_fixed"] for row in rows]
    if matrices is not None:
        array = np.asarray(matrices, dtype=float)
        if array.shape != (len(rows), 3, 3):
            raise ValueError("rotation_matrices must have one 3x3 matrix per GNSS epoch")
        if not np.allclose(np.einsum("nij,nkj->nik", array, array), np.eye(3), atol=1e-10, rtol=0.0):
            raise ValueError("rotation_matrices must be orthogonal")
        # recover() asks for elapsed GPS seconds, even for irregular or thinned arcs.
        by_time = {row["tag"] - rows[0]["tag"]: matrix for row, matrix in zip(rows, array, strict=True)}
        return by_time.__getitem__
    rotation = dict(settings.get("rotation", {}) or {})
    kind = str(rotation.get("kind", settings.get("rotation_model", "identity"))).lower()
    if kind == "identity":
        return lambda _time: np.eye(3)
    if kind in {"earth_z", "earth_rotation"}:
        rate = float(rotation.get("rate_rad_s", 7.2921151467e-5))
        origin = float(rotation.get("origin_s", 0.0))

        def earth_z(time_s):
            angle = rate * (float(time_s) - origin)
            c, s = math.cos(angle), math.sin(angle)
            return np.array(((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)))

        return earth_z
    raise ValueError("GNSS rotation requires identity, earth_z, or explicit rotation_matrices")


def _gnss_orbit(settings: Mapping[str, Any], product: Any, rows: Sequence[Mapping[str, Any]]):
    from sim.estimation.augmented_dynamics import AugmentedONPDynamics

    prop = OrbitPropagator(
        model=str(settings.get("orbit_model", "two_body")),
        integrator=str(settings.get("orbit_integrator", "rk4")),
        numeric_backend=str(settings.get("numeric_backend", "rust")),
    )
    context = _context(settings)
    return AugmentedONPDynamics(
        propagator=prop,
        context=context,
        environment=dict(settings.get("environment", {}) or {}),
        step_s=float(settings.get("orbit_step_s", getattr(product, "step", 30.0))),
        acceleration_spectral_density=tuple(settings.get("orbit_process_noise", (0.0, 0.0, 0.0))),
        model_identity={"adapter": "oel.receipt.od_sequential.v1", "product_mode": getattr(product, "mode", "unknown")},
    )


def _run_gnss(
    method: str, settings: Mapping[str, Any], sources: Mapping[str, Path], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    receiver_path = _source_path(sources, "receiver", settings=settings)
    assert receiver_path is not None
    rows = _gnss_rows(receiver_path, settings)
    mode = {"gnss_code": "code", "gnss_positions": "positions", "gnss_phase": "phase"}[method]
    product = _gnss_product(rows, settings, sources)
    if "precision_earth" in settings:
        from .od_precision import settings_for_arc

        orbit, rotation, profile = settings_for_arc(settings, sources, rows, _context(settings))
    else:
        rotation = _gnss_rotation(settings, rows)
        orbit = _gnss_orbit(settings, product, rows)
    fit_count = int(settings.get("fit_count", len(rows) - int(settings.get("holdout_count", 1))))
    if not 3 <= fit_count < len(rows):
        raise ValueError("GNSS receipt requires at least three fit epochs and one holdout epoch")
    systems = tuple(settings.get("systems", ("G",)))
    fit_options = dict(
        fit_count=fit_count,
        acquisition_count=int(settings.get("acquisition_count", 6)),
        mode=mode,
        systems=systems,
        prior_eci=None if settings.get("prior_eci") is None else _vector(settings["prior_eci"], 6, "prior_eci"),
        clock_noise=tuple(settings.get("clock_noise", (0.1, 0.0001))),
        gate_probability=float(settings.get("gate_probability", 0.999)),
        object_id=str(settings.get("object_id", "receiver")),
        max_gap_s=float(settings.get("max_gap_s", 15.0)),
        slip_m=float(settings.get("slip_m", 1.0)),
        clock_jump_m=float(settings.get("clock_jump_m", 1.0e5)),
        signal_quality_model=settings.get("signal_quality_model"),
    )
    if "precision_earth" in settings:
        from .od_precision import run_precision

        result = run_precision(rows, product, orbit, rotation, profile, settings, fit_options, sources)
    else:
        result = recover(rows, product, orbit, rotation, **fit_options)
    fit_records = list(result.get("records", []))
    holdout_records = list(result.get("holdout", []))
    residuals = []
    for record in fit_records:
        residuals.append(
            {
                "partition": "fit",
                "time_s": record.get("time_s"),
                "observed_measurement": record.get("observed_measurement"),
                "predicted_measurement": record.get("predicted_measurement"),
                "innovation": record.get("innovation"),
                "nis": record.get("nis"),
                "measurement_accepted": record.get("measurement_accepted"),
                "predicted_covariance": record.get("predicted_covariance"),
                "filtered_covariance": record.get("filtered_covariance"),
            }
        )
    residuals.extend(
        {
            "partition": "holdout",
            "time_s": record.get("time_s"),
            "innovation": record.get("innovation"),
            "observed_measurement": [term["code_m"] for term in record.get("terms", ())],
            "predicted_measurement": [term["predicted_m"] for term in record.get("terms", ())],
            "innovation_covariance": record.get("innovation_covariance"),
            "nis": record.get("nis"),
            "assimilated": False,
        }
        for record in holdout_records
    )
    owner = "sim.estimation.gnss_od.recover"
    if "precision_earth" in settings:
        owner = "sim.estimation.precision_gnss.recover_precision_gnss"
    report = _common_report(method, settings, sources, owner, manifest)
    if forecast := result.get("precision_gnss", {}).get("forecast"):
        from .od_precision import forecast_rows

        predictions = forecast_rows(forecast, fit_options["object_id"])
    else:
        predictions = holdout_records
    report.update(
        {
            "measurement_mode": mode,
            "measurement_terms": result.get("measurements", []),
            "fit": {"count": len(fit_records), "records": fit_records, "batch": result.get("batch")},
            "holdout": {
                "count": len(holdout_records),
                "status": "evaluated" if holdout_records else "not_evaluated",
                "records": holdout_records,
            },
            "residuals": residuals,
            "observations": (
                _precision_code_observations(result) if mode == "code" or "precision_earth" in settings
                else _review_observations(residuals, units="m")
            ),
            "forecasts": predictions,
            "covariance": {
                "fit": [
                    {
                        "time_s": row.get("time_s"),
                        "predicted": row.get("predicted_covariance"),
                        "filtered": row.get("filtered_covariance"),
                    }
                    for row in fit_records
                ],
                "holdout": [
                    {
                        "time_s": row.get("time_s"),
                        "predicted": row.get("covariance"),
                        "innovation": row.get("innovation_covariance"),
                    }
                    for row in holdout_records
                ],
            },
            "covariance_contract": {
                "frame": "ECI",
                "state_order": result.get("state_contract", {}).get("names", ["x", "y", "z", "vx", "vy", "vz"]),
                "state_units": result.get("state_contract", {}).get(
                    "units", ["km", "km", "km", "km/s", "km/s", "km/s"]
                ),
                "measurement_units": "m",
            },
            "smoothing": {
                "available": True,
                "records": [
                    {
                        "time_s": row.get("time_s"),
                        "state": row.get("smoothed_state"),
                        "covariance": row.get("smoothed_covariance"),
                    }
                    for row in fit_records
                ],
            },
            "solver_report": result,
            "direct_solver_parity": {
                "status": "direct_owner_used",
                "fit_sample_ids_preserved": True,
                "holdout_assimilated": False,
            },
            "evidence_status": "ready" if fit_records and holdout_records else "review_required",
        }
    )
    return report


def validate(method: str, settings: dict, sources: dict[str, Path]) -> None:
    """Validate an OD receipt request without executing a solver."""
    canonical = _canonical_method(method)
    settings = _settings_mapping(settings, method)
    if not isinstance(sources, dict):
        raise TypeError("OD receipt sources must be a dict[str, Path]")
    _source_manifest(sources)
    if canonical in _SEQUENTIAL_METHODS:
        path = _source_path(sources, "observations", settings=settings)
        assert path is not None
        packet = _observation_packet(path, settings)
        if str(packet.to_dict().get("frame", "")).upper() != "ECI":
            raise ValueError("sequential OD receipt requires an ECI observation packet")
        _partition_rows(packet, settings)
        _vector(_initial_value(settings, "initial_state_eci_km_s"), 6, "initial_state_eci_km_s")
        covariance = _matrix(_initial_value(settings, "initial_covariance"), (6, 6), "initial_covariance")
        validate_covariance(covariance, 6, name="initial_covariance")
        _config(settings, canonical)
        _propagator(settings, _config(settings, canonical))
        _context(settings)
        if "environment" in settings and not isinstance(settings["environment"], Mapping):
            raise TypeError("environment must be a mapping")
        return
    if canonical in _RELATIVE_METHODS:
        path = _source_path(sources, "observations", settings=settings)
        assert path is not None
        _relative_args(settings, _load_relative_source(path))
        return
    if canonical in _GNSS_METHODS:
        for field in ("receiver_clock_applied", "relativity_in_clock"):
            if field in settings and type(settings[field]) is not bool:
                raise ValueError(f"{field} must be a boolean")
        _source_path(sources, "receiver", settings=settings)
        _source_path(sources, "navigation", required=False, settings=settings)
        _source_path(sources, "precise", required=False, settings=settings)
        product_mode = str(settings.get("product_mode", "broadcast")).lower()
        if product_mode == "broadcast":
            _source_path(sources, "navigation", settings=settings)
        elif product_mode in {"precise", "postprocessed"}:
            _source_path(sources, "precise", settings=settings)
        else:
            raise ValueError("product_mode must be broadcast, precise, or postprocessed")
        _pair_settings(settings)
        fit_count = settings.get("fit_count")
        if fit_count is not None and (isinstance(fit_count, bool) or int(fit_count) < 3):
            raise ValueError("fit_count must be at least three")
        if "signal_quality_model" in settings:
            from sim.estimation.receiver_quality import normalize_gnss_signal_quality_model

            normalize_gnss_signal_quality_model(settings["signal_quality_model"])
        rows = _gnss_rows(_source_path(sources, "receiver", settings=settings), settings)  # type: ignore[arg-type]
        if "precision_earth" in settings:
            from .od_precision import settings_for_arc

            settings_for_arc(settings, sources, rows, _context(settings))
        return


def run(method: str, settings: dict, sources: dict[str, Path], output_dir: Path) -> dict[str, Any]:
    """Execute one declared OD adapter and return strict JSON-ready evidence."""
    canonical = _canonical_method(method)
    settings = _settings_mapping(settings, method)
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir must be a pathlib.Path")
    validate(canonical, settings, sources)
    manifest = _source_manifest(sources)
    if canonical in _SEQUENTIAL_METHODS:
        report = _run_sequential(canonical, settings, sources, manifest)
    elif canonical in _RELATIVE_METHODS:
        report = _run_relative(settings, sources, manifest)
    else:
        report = _run_gnss(canonical, settings, sources, manifest)
    report = _jsonable(report)
    # Artifact metadata is intentionally outside the scientific payload so the
    # recorded hash is stable and does not recursively hash itself.
    report["artifact"] = _write_report(output_dir, report)
    return _jsonable(report)


__all__ = ["METHODS", "SCHEMA", "run", "validate"]
