from __future__ import annotations

from bisect import bisect_left, insort
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import sqrt, ulp
from pathlib import Path
from typing import Any

import numpy as np

from sim.public_api.config import (
    MetricCallback,
    SimulationConfig,
)
from sim.public_api.snapshots import SimulationSnapshot
from sim.scenarios import ScenarioBuilder as ScenarioBuilder
from sim.scenarios import ValidationIssue as ValidationIssue

_STATE_COLUMNS = [
    "x_eci_km",
    "y_eci_km",
    "z_eci_km",
    "vx_eci_km_s",
    "vy_eci_km_s",
    "vz_eci_km_s",
    "q0",
    "q1",
    "q2",
    "q3",
    "wx_body_rad_s",
    "wy_body_rad_s",
    "wz_body_rad_s",
    "mass_kg",
]
_RIC_STATE_COLUMNS = [
    "r_km",
    "i_km",
    "c_km",
    "rdot_km_s",
    "idot_km_s",
    "cdot_km_s",
]
_ECI_REL_STATE_COLUMNS = [
    "dx_eci_km",
    "dy_eci_km",
    "dz_eci_km",
    "dvx_eci_km_s",
    "dvy_eci_km_s",
    "dvz_eci_km_s",
]


def _closest_approach_metric(payload: dict[str, Any]) -> float:
    from sim.execution.metrics import closest_approach_from_run_payload

    return closest_approach_from_run_payload(payload)


def _as_array_map(value: Any) -> dict[str, np.ndarray]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, np.ndarray] = {}
    for key, arr in value.items():
        try:
            out[str(key)] = np.array(arr, dtype=float)
        except (TypeError, ValueError):
            continue
    return out


def _history_ids(value: Any) -> list[str]:
    """Match the converted history keys without retaining the converted arrays."""
    if type(value) is not dict or any(type(key) is not str for key in value):
        return sorted(_as_array_map(value))
    names = []
    for key, history in value.items():
        # The payload is mutable. Recheck convertibility on every lookup,
        # dropping each temporary before reading the next object's rows.
        if type(history) is not np.ndarray or history.dtype != np.dtype(float):
            try:
                np.array(history, dtype=float)
            except (TypeError, ValueError):
                continue
        names.append(key)
    return sorted(names)


def _selected_history(value: Any, oid: str) -> np.ndarray:
    """Convert one history while retaining legacy malformed-payload diagnostics."""
    if type(value) is dict and all(type(key) is str for key in value):
        if oid not in value:
            raise KeyError(f"Unknown object_id {oid!r}. Available objects: {_history_ids(value)}")
        try:
            return np.array(value[oid], dtype=float)
        except (TypeError, ValueError):
            pass
    # Legacy keys can collide after str() conversion. The complete map also
    # determines which histories are valid for the unknown-object error.
    histories = _as_array_map(value)
    if oid not in histories:
        raise KeyError(f"Unknown object_id {oid!r}. Available objects: {sorted(histories.keys())}")
    return histories[oid]


def _as_nested_array_map(value: Any) -> dict[str, dict[str, np.ndarray]]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, dict[str, np.ndarray]] = {}
    for key, inner in value.items():
        if not isinstance(inner, dict):
            continue
        out[str(key)] = _as_array_map(inner)
    return out


def _as_2d_state_history(value: Any, *, width: int = 6) -> np.ndarray:
    return _validate_state_history_shape(np.array(value, dtype=float), width=width)


def _validate_state_history_shape(arr: np.ndarray, *, width: int) -> np.ndarray:
    if arr.size == 0:
        return np.empty((0, width), dtype=float)
    if arr.ndim == 1:
        if arr.size < width:
            raise ValueError(f"State history must have at least {width} columns.")
        return arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] < width:
        raise ValueError(f"State history must be a 2D array with at least {width} columns.")
    return arr


def _json_safe_metric_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe_metric_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_metric_value(v) for v in value]
    return value


def _metric_callback_name(callback: MetricCallback, index: int) -> str:
    name = str(getattr(callback, "__name__", "") or "").strip()
    if name and name != "<lambda>":
        return name
    return f"metric_{index}"


def _evaluate_metric_callbacks(
    result: SimulationResult,
    metrics: Mapping[str, MetricCallback] | list[MetricCallback] | tuple[MetricCallback, ...] | None,
) -> dict[str, Any]:
    if metrics is None:
        return {}
    out: dict[str, Any] = {}
    if isinstance(metrics, Mapping):
        iterable = list(metrics.items())
    else:
        iterable = [(_metric_callback_name(callback, idx), callback) for idx, callback in enumerate(metrics)]
    for name, callback in iterable:
        value = callback(result)
        if isinstance(value, Mapping):
            for key, item in value.items():
                out[str(key)] = _json_safe_metric_value(item)
        else:
            out[str(name)] = _json_safe_metric_value(value)
    return out


def _aggregate_custom_metrics(run_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({str(key) for row in run_metrics for key in row.keys()})
    values_by_key: dict[str, list[Any]] | None = None
    if len(keys) > 1 and all(type(row) is dict and all(type(key) is str for key in row) for row in run_metrics):
        # Index present metrics in run order. Other key or mapping types still
        # use their own membership and lookup behavior for the string keys.
        values_by_key = {key: [] for key in keys}
        for row in run_metrics:
            for key, value in row.items():
                values_by_key[key].append(value)
    aggregate: dict[str, Any] = {"run_count": int(len(run_metrics))}
    for key in keys:
        values = values_by_key[key] if values_by_key is not None else [row.get(key) for row in run_metrics if key in row]
        bool_values = [bool(v) for v in values if isinstance(v, (bool, np.bool_))]
        if bool_values and len(bool_values) == len(values):
            true_count = int(sum(1 for v in bool_values if v))
            aggregate[key] = {
                "true_count": true_count,
                "false_count": int(len(bool_values) - true_count),
                "probability_true": float(true_count / max(len(bool_values), 1)),
            }
            continue
        numeric: list[float] = []
        for value in values:
            if isinstance(value, (bool, np.bool_)):
                continue
            try:
                x = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(x):
                numeric.append(x)
        if numeric:
            arr = np.array(numeric, dtype=float)
            aggregate[key] = {
                "count": int(arr.size),
                "mean": float(np.mean(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "p05": float(np.percentile(arr, 5)),
                "p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
            }
    return aggregate


def _range_scale(units: str) -> float:
    key = str(units or "km").strip().lower()
    if key in {"km", "kilometer", "kilometers"}:
        return 1.0
    if key in {"m", "meter", "meters"}:
        return 1000.0
    raise ValueError("range units must be 'km' or 'm'.")


def _validate_event_radius_km(radius_km: float) -> float:
    radius = float(radius_km)
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("radius_km must be finite and nonnegative.")
    return radius


def _exact_closest_position(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Round once after projecting onto the segment in exact input coordinates."""
    from fractions import Fraction

    a = [Fraction(float(x)) for x in start]
    d = [Fraction(float(x)) - y for x, y in zip(end, a, strict=True)]
    denom = sum(x * x for x in d)
    if not denom:
        return start
    fraction = min(1, max(0, -sum(x * y for x, y in zip(a, d, strict=True)) / denom))
    return np.array([float(x + fraction * y) for x, y in zip(a, d, strict=True)])


def _projected_range(
    start: np.ndarray, end: np.ndarray, delta: np.ndarray,
    denom: float, fraction: float, radius_km: float | None,
) -> float:
    miss = float(np.linalg.norm(start + fraction * delta))
    if radius_km is not None and 0.0 < fraction < 1.0:
        # The rounded fraction can spoil a tangent even on the original
        # segment. Re-evaluate ambiguous projections, never widen the radius.
        if abs(miss - radius_km) <= 16.0 * ulp(max(radius_km, sqrt(denom))):
            return float(np.linalg.norm(_exact_closest_position(start, end)))
    return miss


def _segment_minimum_range(
    start: np.ndarray,
    end: np.ndarray,
    radius_km: float | None = None,
) -> tuple[float, float]:
    delta = end - start
    denom = float(np.dot(delta, delta))
    fraction = 0.0 if denom <= 0.0 else float(np.clip(-np.dot(start, delta) / denom, 0.0, 1.0))
    return _projected_range(start, end, delta, denom, fraction, radius_km), fraction


def _segment_sphere_entry_fraction(start: np.ndarray, end: np.ndarray, radius_km: float) -> float | None:
    start_range = float(np.linalg.norm(start))
    if start_range <= radius_km:
        return 0.0
    delta = end - start
    a = float(np.dot(delta, delta))
    if a <= 0.0:
        return None
    # Test the actual miss distance before solving for entry. The quadratic
    # discriminant can cancel to zero on long, nearly tangent segments.
    center = -float(np.dot(start, delta)) / a
    if center <= 0.0 or (center > 1.0 and float(np.linalg.norm(end)) > radius_km):
        return None
    miss = _projected_range(start, end, delta, a, center, radius_km)
    if miss > radius_km:
        return None
    half_width = float(np.sqrt((radius_km - miss) * (radius_km + miss) / a))
    # Rationalize the smaller root to retain close-to-start crossings.
    entry = (start_range - radius_km) * (start_range + radius_km) / (a * (center + half_width))
    return min(entry, 1.0)


def _contains_event_time(sorted_times: list[float], time_s: float) -> bool:
    index = bisect_left(sorted_times, time_s)
    return any(
        np.isclose(time_s, candidate, rtol=0.0, atol=1.0e-12)
        for candidate in sorted_times[max(0, index - 1):index + 1]
    )


def _records_dataframe(records: list[dict[str, Any]]) -> Any:
    try:
        import pandas as pd  # type: ignore
    except Exception:
        return records
    return pd.DataFrame.from_records(records)


def _numeric_metric_value(row: Mapping[str, Any], metric: str) -> float:
    try:
        return float(row.get(metric))
    except (TypeError, ValueError):
        return float("nan")


def _artifact_paths(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _artifact_paths(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_artifact_paths(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class MetricStudyResult(dict):
    """Dictionary result with convenience methods for custom metric studies."""

    def metrics_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for run in list(self.get("runs", []) or []):
            run_dict = dict(run)
            row = {
                "iteration": int(run_dict.get("iteration", len(records))),
                "seed": run_dict.get("seed"),
            }
            sampled = dict(run_dict.get("sampled_parameters", {}) or {})
            row.update({f"sampled.{key}": value for key, value in sampled.items()})
            row.update(dict(run_dict.get("metrics", {}) or {}))
            records.append(row)
        return records

    def metrics_dataframe(self) -> Any:
        return _records_dataframe(self.metrics_records())

    def failures(self, metric: str) -> list[dict[str, Any]]:
        return [dict(run) for run in list(self.get("runs", []) or []) if bool(dict(run).get("metrics", {}).get(metric))]

    def top(self, metric: str, *, n: int = 10, smallest: bool = True) -> list[dict[str, Any]]:
        runs = [dict(run) for run in list(self.get("runs", []) or [])]
        runs = [run for run in runs if np.isfinite(_numeric_metric_value(dict(run).get("metrics", {}) or {}, metric))]
        return sorted(
            runs,
            key=lambda run: _numeric_metric_value(dict(run).get("metrics", {}) or {}, metric),
            reverse=not bool(smallest),
        )[: int(max(n, 0))]


@dataclass
class SimulationResult:
    config: SimulationConfig
    payload: dict[str, Any]

    def _snapshot_time_s(self) -> np.ndarray:
        return np.array(self.payload.get("time_s", []), dtype=float).reshape(-1)

    def _snapshot_history(self, payload_key: str) -> Mapping[str, Any]:
        """Return a live payload mapping without copying full histories.

        ``SimulationResult.payload`` is public and mutable. Snapshot access
        therefore converts only the requested row so caller edits are visible
        to subsequent reads.
        """

        value = self.payload.get(payload_key, {})
        return value if isinstance(value, Mapping) else {}

    def _snapshot_time_count(self) -> int:
        value = self.payload.get("time_s", [])
        try:
            if len(value) and np.asarray(value[0]).ndim != 0:
                return int(np.asarray(value, dtype=float).size)
            return int(len(value))
        except TypeError:
            return int(np.array(value, dtype=float).reshape(-1).size)

    def _snapshot_time_at(self, step_index: int) -> float:
        value = self.payload.get("time_s", [])
        try:
            item = value[step_index]
            if np.asarray(item).ndim != 0:
                item = np.asarray(value, dtype=float).reshape(-1)[step_index]
        except (IndexError, KeyError, TypeError):
            item = np.array(value, dtype=float).reshape(-1)[step_index]
        return float(np.asarray(item, dtype=float))

    def _snapshot_rows(self, payload_key: str, step_index: int) -> dict[str, np.ndarray]:
        rows: dict[str, np.ndarray] = {}
        for object_id, history in self._snapshot_history(payload_key).items():
            try:
                if len(history) <= step_index:
                    continue
                row = history[step_index]
            except (IndexError, KeyError, TypeError):
                continue
            try:
                rows[str(object_id)] = np.array(row, dtype=float)
            except (TypeError, ValueError):
                continue
        return rows

    @property
    def analysis(self) -> dict[str, Any]:
        return dict(self.payload.get("analysis", {}) or {})

    @property
    def analysis_study_type(self) -> str:
        analysis = self.analysis
        if bool(analysis.get("enabled", False)):
            return str(analysis.get("study_type", "unknown"))
        if self.is_monte_carlo:
            return "monte_carlo"
        return "single_run"

    @property
    def is_batch_analysis(self) -> bool:
        return self.analysis_study_type in {"monte_carlo", "sensitivity", "covariance"}

    @property
    def is_monte_carlo(self) -> bool:
        return bool(dict(self.payload.get("monte_carlo", {}) or {}).get("enabled", False))

    @property
    def summary(self) -> dict[str, Any]:
        if isinstance(self.payload.get("summary"), dict):
            return dict(self.payload["summary"])
        if isinstance(self.payload.get("run"), dict):
            return dict(self.payload["run"])
        return {}

    @property
    def time_s(self) -> np.ndarray:
        return np.array(self.payload.get("time_s", []), dtype=float).reshape(-1)

    @property
    def truth(self) -> dict[str, np.ndarray]:
        return _as_array_map(self.payload.get("truth_by_object", {}))

    @property
    def target_reference_orbit(self) -> np.ndarray:
        arr = np.array(self.payload.get("target_reference_orbit_truth", []), dtype=float)
        if arr.size == 0:
            return np.empty((0, 6), dtype=float)
        if arr.ndim == 1:
            return arr.reshape(-1, 6)
        return arr

    @property
    def belief(self) -> dict[str, np.ndarray]:
        return _as_array_map(self.payload.get("belief_by_object", {}))

    @property
    def applied_thrust(self) -> dict[str, np.ndarray]:
        return _as_array_map(self.payload.get("applied_thrust_by_object", {}))

    @property
    def applied_torque(self) -> dict[str, np.ndarray]:
        return _as_array_map(self.payload.get("applied_torque_by_object", {}))

    @property
    def knowledge(self) -> dict[str, dict[str, np.ndarray]]:
        return _as_nested_array_map(self.payload.get("knowledge_by_observer", {}))

    @property
    def ground_station_access(self) -> dict[str, Any]:
        return dict(self.payload.get("ground_station_access", {}) or {})

    @property
    def ground_station_measurements(self) -> dict[str, Any]:
        return dict(self.payload.get("ground_station_measurements", {}) or {})

    @property
    def artifacts(self) -> dict[str, Any]:
        if self.is_batch_analysis:
            return dict(self.payload.get("artifacts", {}) or {})
        summary = self.summary
        artifacts: dict[str, Any] = {
            "plots": dict(summary.get("plot_outputs", {}) or {}),
            "animations": dict(summary.get("animation_outputs", {}) or {}),
        }
        orbital_analysis = dict(self.payload.get("orbital_analysis", {}) or {})
        if orbital_analysis:
            artifacts["orbital_analysis"] = {
                "coverage": [dict(item.get("artifacts", {}) or {}) for item in orbital_analysis.get("coverage", [])],
                "directed_links": [
                    dict(item.get("artifacts", {}) or {}) for item in orbital_analysis.get("directed_links", [])
                ],
            }
            if orbital_analysis.get("access_chains"):
                artifacts["orbital_analysis"]["access_chains"] = [
                    dict(item["artifacts"]) for item in orbital_analysis["access_chains"]
                ]
        if summary.get("history_binary_outputs"):
            artifacts["history_npz"] = dict(summary.get("history_binary_outputs", {}) or {})
        return artifacts

    @property
    def output_dir(self) -> Path:
        return Path(self.config.scenario.outputs.output_dir)

    def _review_lookup_allowed(self) -> bool:
        # A failed replacement can leave a previous run at the same path.
        # Legacy summaries without a publication status still use discovery.
        status = str(self.summary.get("review_store_status") or "").strip().lower()
        return status not in {"missing", "failed"} and not status.startswith("failed:")

    def review(self) -> Any:
        from sim.review import ReviewStoreNotFoundError, ReviewWorkspace

        if not self._review_lookup_allowed():
            raise ReviewStoreNotFoundError("This simulation result did not publish a review store.")
        return ReviewWorkspace.open(self.output_dir)

    def evidence_manifest(self) -> dict[str, Any]:
        from sim.plotting.style import get_oel_version
        from sim.review.evidence_capsule import evidence_file_exists, evidence_file_sha256

        output_dir = self.output_dir
        review_db = output_dir / "review" / "run.sqlite"
        review_schema = output_dir / "review" / "schema.json"
        review_saved_views = output_dir / "review" / "saved_views.json"
        review_compressed = output_dir / "review" / "run.sqlite.gz"
        review_capsule = output_dir / "review" / "evidence_capsule.json"
        lookup_review = self._review_lookup_allowed()
        review_db_exists = lookup_review and review_db.is_file()
        review_evidence_exists = lookup_review and evidence_file_exists(review_db)
        return {
            "schema_version": 1,
            "scenario_name": self.config.scenario_name,
            "scenario_description": self.config.scenario.scenario_description,
            "study_type": self.analysis_study_type,
            "oel_version": get_oel_version(),
            "config": {
                "source_path": str(self.config.source_path) if self.config.source_path is not None else None,
                "output_dir": str(output_dir),
                "duration_s": float(self.config.scenario.simulator.duration_s),
                "dt_s": float(self.config.scenario.simulator.dt_s),
            },
            "summary": dict(self.summary),
            "metrics": dict(self.metrics),
            "artifacts": _artifact_paths(self.artifacts),
            "review": {
                "enabled": bool(self.config.scenario.outputs.review.enabled),
                "detail": str(self.config.scenario.outputs.review.detail),
                "db_path": str(review_db),
                "db_exists": review_db_exists,
                "evidence_exists": review_evidence_exists,
                "storage": (
                    "sqlite"
                    if review_db_exists
                    else "sqlite_gzip_capsule"
                    if review_evidence_exists
                    else "missing"
                ),
                "logical_sha256": evidence_file_sha256(review_db) if review_evidence_exists else None,
                "compressed_path": str(review_compressed),
                "compressed_exists": lookup_review and review_compressed.is_file(),
                "capsule_manifest_path": str(review_capsule),
                "capsule_manifest_exists": lookup_review and review_capsule.is_file(),
                "schema_path": str(review_schema),
                "schema_exists": lookup_review and review_schema.is_file(),
                "saved_views_path": str(review_saved_views),
                "saved_views_exists": lookup_review and review_saved_views.is_file(),
            },
        }

    @property
    def metrics(self) -> dict[str, Any]:
        if self.is_monte_carlo:
            return dict(self.payload.get("aggregate_stats", {}) or {})
        if self.analysis_study_type == "sensitivity":
            return {
                "parameter_count": int(self.analysis.get("parameter_count", 0)),
                "run_count": int(self.analysis.get("run_count", 0)),
                "metrics": list(self.analysis.get("metrics", []) or []),
            }
        out = dict(self.summary)
        closest_approach_km = _closest_approach_metric(self.payload)
        if np.isfinite(closest_approach_km):
            out["closest_approach_km"] = float(closest_approach_km)
        return out

    @property
    def num_steps(self) -> int:
        return int(self.time_s.size)

    @property
    def object_ids(self) -> tuple[str, ...]:
        if type(self) is not SimulationResult:
            return tuple(sorted(self.truth.keys()))
        return tuple(_history_ids(self.payload.get("truth_by_object")))

    @property
    def reference_object_id(self) -> str | None:
        value = self.summary.get("reference_object_id")
        text = str(value or "").strip()
        return text or None

    @property
    def primary_pair(self) -> tuple[str, str] | None:
        raw = self.summary.get("primary_object_pair")
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            a = str(raw[0])
            b = str(raw[1])
            if a and b and a != b:
                return a, b
        ids = self.object_ids
        if "chaser" in ids and "target" in ids:
            return "chaser", "target"
        # pairs() is lexicographic. The first pair needs only two IDs.
        return (ids[0], ids[1]) if len(ids) >= 2 else None

    def pairs(self) -> list[tuple[str, str]]:
        ids = list(self.object_ids)
        return [(a, b) for idx, a in enumerate(ids) for b in ids[idx + 1 :]]

    def snapshot(self, step_index: int) -> SimulationSnapshot:
        if self.is_batch_analysis:
            raise RuntimeError("Snapshots are only available for single-run results.")
        sample_count = self._snapshot_time_count()
        if step_index < 0 or step_index >= sample_count:
            raise IndexError(f"step_index {step_index} is out of range for {sample_count} samples.")

        time_s = self._snapshot_time_at(step_index)
        truth = self._snapshot_rows("truth_by_object", step_index)
        belief = self._snapshot_rows("belief_by_object", step_index)
        thrust = self._snapshot_rows("applied_thrust_by_object", step_index)
        torque = self._snapshot_rows("applied_torque_by_object", step_index)
        from sim.spacecraft_resources.artifacts import resource_records_snapshot, resource_snapshot

        return SimulationSnapshot(
            step_index=int(step_index),
            time_s=time_s,
            truth=truth,
            belief=belief,
            applied_thrust=thrust,
            applied_torque=torque,
            ground_segment=deepcopy(
                next(
                    (
                        row
                        for row in self.payload.get("ground_segment", [])
                        if abs(row["time_s"] - time_s) < 1e-9
                    ),
                    {},
                )
            ),
            spacecraft_resources=resource_snapshot(self.payload.get("spacecraft_resources", {}), time_s),
            spacecraft_resource_records=resource_records_snapshot(
                {"objects": self.payload.get("spacecraft_resources", {}), **dict(self.payload.get("spacecraft_resource_records", {}) or {})},
                time_s,
            ),
            state_metadata={key: self.summary[key] for key in ("central_body", "origin_center_id", "inertial_axes") if key in self.summary},
        )

    def state_history(self, object_id: str) -> np.ndarray:
        oid = str(object_id)
        if oid == "target_reference":
            return self.target_reference_orbit
        history = _selected_history(self.payload.get("truth_by_object"), oid)
        return _validate_state_history_shape(history, width=6)

    def _state_history_for_query(self, object_id: str) -> np.ndarray:
        """Return a validated live history without converting every object."""

        oid = str(object_id)
        if oid == "target_reference":
            return _as_2d_state_history(self.target_reference_orbit, width=6)
        histories = self._snapshot_history("truth_by_object")
        if oid not in histories:
            raise KeyError(f"Unknown object_id {oid!r}. Available objects: {sorted(histories.keys())}")
        return _as_2d_state_history(histories[oid], width=6)

    def time_window_mask(self, start_s: float | None = None, end_s: float | None = None) -> np.ndarray:
        t_s = self._snapshot_time_s()
        mask = np.ones(t_s.shape, dtype=bool)
        if start_s is not None:
            mask &= t_s >= float(start_s)
        if end_s is not None:
            mask &= t_s <= float(end_s)
        return mask

    def relative_state(
        self,
        deputy: str,
        chief: str,
        *,
        frame: str = "ric_rect",
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> np.ndarray:
        dep = self._state_history_for_query(deputy)
        ref = self._state_history_for_query(chief)
        t_s = self._snapshot_time_s()
        n = int(min(dep.shape[0], ref.shape[0], t_s.size))
        if n <= 0:
            return np.empty((0, 6), dtype=float)
        dep = dep[:n, :6]
        ref = ref[:n, :6]
        mask = self.time_window_mask(start_s=start_s, end_s=end_s)[:n]
        indices = np.flatnonzero(mask)
        frame_key = str(frame or "ric_rect").strip().lower()
        planetary = self.summary.get("central_body", "earth") != "earth"
        if planetary and frame_key != "inertial":
            raise ValueError("Planetary relative states require frame='inertial'; Earth ECI/RIC recipes are unsupported")
        if frame_key in {"eci", "inertial"}:
            rel = dep[indices] - ref[indices]
        elif frame_key in {"ric", "ric_rect", "rect", "rectangular"}:
            from sim.utils.frames import _BUILTIN_ECI_RELATIVE_TO_RIC_RECT, eci_relative_to_ric_rect

            if not indices.size:
                return np.empty((0, 6), dtype=float)
            if indices.size == 1 or eci_relative_to_ric_rect is not _BUILTIN_ECI_RELATIVE_TO_RIC_RECT:
                rows = [eci_relative_to_ric_rect(dep[k], ref[k]) for k in indices]
                return np.array(np.vstack(rows), dtype=float)

            from sim.rust_relative_backend import eci_relative_to_ric_batch

            rel = np.empty((indices.size, 6), dtype=float)
            batch_size = 8_192
            for start in range(0, indices.size, batch_size):
                selected = indices[start : start + batch_size]
                deputies = dep[selected]
                chiefs = ref[selected]
                if np.isfinite(deputies).all() and np.isfinite(chiefs).all():
                    rel[start : start + selected.size] = eci_relative_to_ric_batch(deputies, chiefs)
                else:
                    # Rust checks the entire batch for nonfinite inputs before
                    # frame geometry. Preserve the first error in sample order.
                    for i, k in enumerate(selected, start):
                        rel[i] = eci_relative_to_ric_rect(dep[k], ref[k])
            return rel
        elif frame_key in {"ric_curv", "curv", "curvilinear"}:
            from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_to_curv

            rows = []
            for k in indices:
                rect = eci_relative_to_ric_rect(dep[k, :6], ref[k, :6])
                rows.append(ric_rect_to_curv(rect, r0_km=float(np.linalg.norm(ref[k, :3]))))
            rel = np.vstack(rows) if rows else np.empty((0, 6), dtype=float)
        else:
            raise ValueError("frame must be one of 'eci', 'ric_rect', or 'ric_curv'.")
        return np.array(rel, dtype=float)

    def range_between(
        self,
        a: str,
        b: str,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        units: str = "km",
    ) -> np.ndarray:
        rel = self.relative_state(a, b, frame="inertial" if self.summary.get("central_body", "earth") != "earth" else "eci", start_s=start_s, end_s=end_s)
        if rel.size == 0:
            return np.array([], dtype=float)
        return np.linalg.norm(rel[:, :3], axis=1) * _range_scale(units)

    def min_range(
        self,
        a: str,
        b: str,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        units: str = "km",
    ) -> float:
        ranges = self.range_between(a, b, start_s=start_s, end_s=end_s, units=units)
        finite = ranges[np.isfinite(ranges)]
        return float(np.min(finite)) if finite.size else float("nan")

    def time_of_min_range(
        self,
        a: str,
        b: str,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> float:
        ranges = self.range_between(a, b, start_s=start_s, end_s=end_s)
        times = self.time_s[self.time_window_mask(start_s=start_s, end_s=end_s)]
        n = int(min(ranges.size, times.size))
        if n <= 0:
            return float("nan")
        finite_idx = np.where(np.isfinite(ranges[:n]))[0]
        if finite_idx.size == 0:
            return float("nan")
        local = int(finite_idx[int(np.argmin(ranges[finite_idx]))])
        return float(times[local])

    def _pair_event_window(
        self, a: str, b: str, start_s: float | None, end_s: float | None,
    ) -> tuple[np.ndarray, np.ndarray, bool, dict[int, tuple[float, float, np.ndarray, np.ndarray]]]:
        """Clip the existing linear position segments, including partial edge segments."""
        frame = "inertial" if self.summary.get("central_body", "earth") != "earth" else "eci"
        times = self.time_s
        start = float(start_s) if start_s is not None else -np.inf
        end = float(end_s) if end_s is not None else np.inf
        if (not times.size or (start_s is None and end_s is None) or not start <= end
                or not np.all(np.isfinite(times)) or np.any(times[1:] <= times[:-1])):
            # Preserve sample selection for nonchronological caller-supplied payloads.
            positions = self.relative_state(a, b, frame=frame, start_s=start_s, end_s=end_s)
            selected = times[self.time_window_mask(start_s, end_s)]
            return selected[:len(positions)], positions[:, :3], False, {}

        # Include at most one neighbor on each side, even for long histories.
        first = max(0, int(np.searchsorted(times, start, side="right")) - 1)
        last = min(times.size - 1, int(np.searchsorted(times, end)))
        positions = self.relative_state(a, b, frame=frame, start_s=times[first], end_s=times[last])[:, :3]
        times = times[first:first + len(positions)]

        def edge(bound: float, index: int) -> np.ndarray:
            # Use only the immediately adjacent rows. A missing position
            # remains a gap even if a later sample is finite.
            segment = slice(index - 1, index + 1)
            if start == end and np.isfinite(positions[segment]).all():
                # A singleton query has no segment loop to recover a tangent.
                a_pos, b_pos = positions[segment]
                _, fraction = _segment_minimum_range(a_pos, b_pos)
                if bound == times[index - 1] + fraction * (times[index] - times[index - 1]):
                    return _exact_closest_position(a_pos, b_pos)
            return np.array([np.interp(bound, times[segment], axis) for axis in positions[segment].T])

        left = int(np.searchsorted(times, start))
        right = int(np.searchsorted(times, end, side="right"))
        window = times[left:right]
        rows = positions[left:right]
        if 0 < left < times.size and times[left] > start:
            window = np.append(start, window)
            rows = np.vstack((edge(start, left), rows))
        clipped_end = start < end and 0 < right < times.size and times[right - 1] < end
        if clipped_end:
            window = np.append(window, end)
            rows = np.vstack((rows, edge(end, right)))
        # Refitting a shorter segment through rounded edge positions can turn
        # an exact tangency into a miss. Retain the original segment when its
        # closest point is in the window, including contact at zero radius.
        originals = {}
        if window.size >= 2:
            for i in {0, window.size - 2}:
                if window[i] == times[i] and window[i + 1] == times[i + 1]:
                    continue
                a_pos, b_pos = positions[i], positions[i + 1]
                if not (np.isfinite(a_pos).all() and np.isfinite(b_pos).all()):
                    continue
                _, fraction = _segment_minimum_range(a_pos, b_pos)
                if start <= times[i] + fraction * (times[i + 1] - times[i]) <= end:
                    originals[i] = (times[i], times[i + 1], a_pos.copy(), b_pos.copy())
        return window, rows, bool(clipped_end), originals

    def collision_event(
        self,
        a: str,
        b: str,
        *,
        radius_km: float,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> dict[str, Any]:
        radius = _validate_event_radius_km(radius_km)
        times, rel, _, originals = self._pair_event_window(a, b, start_s, end_s)
        n = times.size
        min_range_km = float("nan")
        event_time_s: float | None = None
        if n > 0:
            for idx in range(n):
                pos = np.asarray(rel[idx, :3], dtype=float)
                if not bool(np.all(np.isfinite(pos))):
                    continue
                candidate = float(np.linalg.norm(pos))
                if not np.isfinite(min_range_km) or candidate < min_range_km:
                    min_range_km = candidate
                    event_time_s = float(times[idx])
            for idx in range(n - 1):
                start = np.asarray(rel[idx, :3], dtype=float)
                end = np.asarray(rel[idx + 1, :3], dtype=float)
                if not bool(np.all(np.isfinite(start))) or not bool(np.all(np.isfinite(end))):
                    continue
                t0, t1 = times[idx], times[idx + 1]
                if idx in originals:
                    t0, t1, start, end = originals[idx]
                candidate, fraction = _segment_minimum_range(start, end, radius)
                if not np.isfinite(min_range_km) or candidate < min_range_km:
                    min_range_km = candidate
                    event_time_s = float(t0 + fraction * (t1 - t0))
        hit = bool(np.isfinite(min_range_km) and min_range_km <= radius)
        return {
            "event": hit,
            "threshold_km": radius,
            "min_range_km": min_range_km,
            "time_s": event_time_s,
        }

    def keepout_violations(
        self,
        a: str,
        b: str,
        *,
        radius_km: float,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> list[dict[str, float]]:
        radius = _validate_event_radius_km(radius_km)
        times, rel, clipped_end, originals = self._pair_event_window(a, b, start_s, end_s)
        n = times.size
        violations: list[dict[str, float]] = []
        # A window opening inside the sphere is already a violation. An
        # interpolated closing boundary only limits the final entry search.
        for idx in range(n - int(clipped_end)):
            pos = np.asarray(rel[idx, :3], dtype=float)
            if bool(np.all(np.isfinite(pos))):
                sample_range = float(np.linalg.norm(pos))
                if sample_range <= radius:
                    violations.append(
                        {"time_s": float(times[idx]), "range_km": sample_range, "threshold_km": radius}
                    )
        # Keep the two sorted time indexes separate. Ordinary chronological
        # crossings append in order without moving future sampled violations.
        sample_times = sorted(row["time_s"] for row in violations)
        crossing_times: list[float] = []
        for idx in range(n - 1):
            start = np.asarray(rel[idx, :3], dtype=float)
            end = np.asarray(rel[idx + 1, :3], dtype=float)
            if not bool(np.all(np.isfinite(start))) or not bool(np.all(np.isfinite(end))):
                continue
            t0, t1 = times[idx], times[idx + 1]
            if idx in originals:
                # The clipped opening may already be a sampled violation.
                # A straight segment cannot exit and then enter again.
                if float(np.linalg.norm(start)) <= radius:
                    continue
                t0, t1, start, end = originals[idx]
            fraction = _segment_sphere_entry_fraction(start, end, radius)
            if fraction is None or fraction <= 0.0:
                continue
            crossing_time = float(t0 + fraction * (t1 - t0))
            if idx in originals:
                # The closest point is inside the window. If rounding moves
                # a tangent root outside, keep the event at the clipped edge.
                crossing_time = min(max(crossing_time, float(times[idx])), float(times[idx + 1]))
            if (_contains_event_time(sample_times, crossing_time)
                    or _contains_event_time(crossing_times, crossing_time)):
                continue
            insort(crossing_times, crossing_time)
            violations.append({"time_s": crossing_time, "range_km": radius, "threshold_km": radius})
        return sorted(violations, key=lambda row: row["time_s"])

    def first_crossing(
        self,
        values: np.ndarray,
        *,
        threshold: float,
        direction: str = "below",
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> dict[str, Any]:
        arr = np.array(values, dtype=float).reshape(-1)
        time_s = self.time_s
        window_mask = self.time_window_mask(start_s=start_s, end_s=end_s)
        times = time_s[window_mask]
        if arr.size == time_s.size:
            arr = arr[window_mask]
        elif arr.size != times.size:
            n_total = int(min(arr.size, time_s.size))
            arr = arr[:n_total][window_mask[:n_total]]
            times = time_s[:n_total][window_mask[:n_total]]
        n = int(min(arr.size, times.size))
        key = str(direction or "below").strip().lower()
        if key in {"below", "<", "<="}:
            mask = arr[:n] <= float(threshold)
        elif key in {"above", ">", ">="}:
            mask = arr[:n] >= float(threshold)
        else:
            raise ValueError("direction must be 'below' or 'above'.")
        hits = np.where(mask & np.isfinite(arr[:n]))[0]
        if hits.size == 0:
            return {"event": False, "time_s": None, "value": None, "threshold": float(threshold)}
        idx = int(hits[0])
        return {"event": True, "time_s": float(times[idx]), "value": float(arr[idx]), "threshold": float(threshold)}

    def to_records(self, kind: str = "truth", *, object_id: str) -> list[dict[str, Any]]:
        key = str(kind or "truth").strip().lower()
        aliases = {"thrust": "applied_thrust", "torque": "applied_torque"}
        kind_name = aliases.get(key, key)
        if kind_name not in {"truth", "belief", "applied_thrust", "applied_torque"}:
            raise ValueError("kind must be one of 'truth', 'belief', 'applied_thrust', or 'applied_torque'.")
        oid = str(object_id)
        arr = _selected_history(self.payload.get(f"{kind_name}_by_object"), oid)
        if arr.ndim != 2:
            return []
        if key in {"applied_thrust", "thrust"}:
            columns = ["ax_eci_km_s2", "ay_eci_km_s2", "az_eci_km_s2"]
        elif key in {"applied_torque", "torque"}:
            columns = ["tx_body_nm", "ty_body_nm", "tz_body_nm"]
        else:
            columns = _STATE_COLUMNS[: arr.shape[1]]
        summary = self.summary
        planetary = summary.get("central_body", "earth") != "earth"
        if planetary:
            columns = [name.replace("_eci_", "_inertial_") for name in columns]
        times = self.time_s
        n = int(min(times.size, arr.shape[0]))
        records = []
        for idx in range(n):
            row = {"time_s": float(times[idx]), "object_id": oid}
            if planetary:
                row.update(origin_center_id=summary["origin_center_id"], inertial_axes="J2000")
            row.update({columns[j]: float(arr[idx, j]) for j in range(min(len(columns), arr.shape[1]))})
            records.append(row)
        return records

    def to_dataframe(self, kind: str = "truth", *, object_id: str) -> Any:
        return _records_dataframe(self.to_records(kind, object_id=object_id))

    def relative_records(
        self,
        deputy: str,
        chief: str,
        *,
        frame: str = "ric_rect",
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> list[dict[str, Any]]:
        rel = self.relative_state(deputy, chief, frame=frame, start_s=start_s, end_s=end_s)
        times = self.time_s[self.time_window_mask(start_s=start_s, end_s=end_s)]
        n = int(min(rel.shape[0], times.size))
        frame_key = str(frame or "ric_rect").strip().lower()
        columns = _ECI_REL_STATE_COLUMNS if frame_key in {"eci", "inertial"} else _RIC_STATE_COLUMNS
        summary = self.summary
        planetary = summary.get("central_body", "earth") != "earth"
        if planetary:
            columns = [name.replace("_eci", "_inertial") for name in columns]
        records = []
        for idx in range(n):
            row = {"time_s": float(times[idx]), "deputy": str(deputy), "chief": str(chief), "frame": frame_key}
            row.update({columns[j]: float(rel[idx, j]) for j in range(min(len(columns), rel.shape[1]))})
            if planetary:
                row.update(origin_center_id=summary["origin_center_id"], inertial_axes="J2000")
            records.append(row)
        return records

    def relative_dataframe(
        self,
        deputy: str,
        chief: str,
        *,
        frame: str = "ric_rect",
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> Any:
        return _records_dataframe(
            self.relative_records(deputy, chief, frame=frame, start_s=start_s, end_s=end_s)
        )

    def evaluate_metrics(
        self,
        metrics: Mapping[str, MetricCallback] | list[MetricCallback] | tuple[MetricCallback, ...],
    ) -> dict[str, Any]:
        return _evaluate_metric_callbacks(self, metrics)
