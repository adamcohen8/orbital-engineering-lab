"""Normalized ONP, OGP, and completed-run histories for orbital analysis."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from sim.analysis.directed_link import (
    DirectedLinkConfig,
    DirectedLinkResult,
    LinkEndpointHistory,
    evaluate_directed_link,
    evaluate_directed_link_sample,
    spacecraft_endpoint_history,
)
from sim.analysis.global_coverage import GlobalCoverageConfig, GlobalCoverageResult, evaluate_global_coverage
from sim.analysis.healpix import cached_healpix_wgs84_centers
from sim.analysis.observer_target_geometry import evaluate_surface_targets_ecef
from sim.dynamics.orbit.frames import FrameContext, eci_to_ecef_rotation_context, normalize_frame_model
from sim.trajectory import REVIEW_IMPULSE_COLUMNS, TrajectoryEvent, hermite_state, review_uses_ogp
from sim.utils.geodesy import WGS84_A_KM, WGS84_B_KM
from sim.utils.quaternion import (
    _sign_continuous_quaternion_history,
    normalize_quaternion,
    quaternion_to_dcm_bn,
)


@dataclass(frozen=True)
class AnalysisState:
    time_s: float
    position_eci_km: np.ndarray
    velocity_eci_km_s: np.ndarray
    attitude_quat_bn: np.ndarray | None


@dataclass(frozen=True)
class AnalysisHistory:
    object_id: str
    product_kind: str
    state_provider_id: str
    frame: str
    initial_jd_utc: float
    times_s: np.ndarray
    position_eci_km: np.ndarray
    velocity_eci_km_s: np.ndarray
    attitude_quat_bn: np.ndarray | None = None
    attitude_source_kind: str = "not_required"
    attitude_provider_id: str | None = None
    refinement_source: str = "history_hermite_slerp"
    evaluator_at_time: Callable[[float], AnalysisState] | None = None
    events: tuple[TrajectoryEvent, ...] = ()
    frame_model: str | None = None
    time_scale_model: str | None = None
    max_gap_s: float | None = None
    _events_by_sample: dict[int, TrajectoryEvent] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("object_id", "product_kind", "state_provider_id"):
            value = str(getattr(self, name) or "").strip()
            if not value:
                raise ValueError(f"{name} must be a non-empty string.")
            object.__setattr__(self, name, value)
        if str(self.frame).strip().lower() != "eci":
            raise ValueError("Orbital analysis histories must be expressed in canonical ECI.")
        object.__setattr__(self, "frame", "eci")
        if self.frame_model is not None:
            object.__setattr__(self, "frame_model", normalize_frame_model(self.frame_model))
        if self.time_scale_model is not None and (
            not isinstance(self.time_scale_model, str) or not self.time_scale_model.strip()
        ):
            raise ValueError("time_scale_model must be a non-empty string.")
        if self.max_gap_s is not None:
            if type(self.max_gap_s) not in (int, float) or not np.isfinite(self.max_gap_s) or self.max_gap_s <= 0:
                raise ValueError("max_gap_s must be finite and positive.")
            object.__setattr__(self, "max_gap_s", float(self.max_gap_s))
        epoch = float(self.initial_jd_utc)
        if not np.isfinite(epoch):
            raise ValueError("initial_jd_utc must be finite.")
        object.__setattr__(self, "initial_jd_utc", epoch)
        times = np.asarray(self.times_s, dtype=float).reshape(-1)
        position = np.asarray(self.position_eci_km, dtype=float)
        velocity = np.asarray(self.velocity_eci_km_s, dtype=float)
        if times.size < 1 or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0.0):
            raise ValueError("times_s must be finite and strictly increasing.")
        if position.shape != (times.size, 3) or velocity.shape != position.shape:
            raise ValueError("Position and velocity histories must have shape (samples, 3).")
        if np.any(~np.isfinite(position)) or np.any(~np.isfinite(velocity)):
            raise ValueError("Position and velocity histories must be finite.")
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "position_eci_km", position)
        object.__setattr__(self, "velocity_eci_km_s", velocity)
        attitude = self.attitude_quat_bn
        source_kind = str(self.attitude_source_kind or "").strip().lower()
        provider_id = None if self.attitude_provider_id is None else str(self.attitude_provider_id).strip()
        if attitude is None:
            if source_kind != "not_required" or provider_id:
                raise ValueError("Missing attitude must be labeled not_required with no provider.")
        else:
            attitude = np.array(attitude, dtype=float, copy=True)
            if attitude.shape != (times.size, 4) or np.any(~np.isfinite(attitude)):
                raise ValueError("Attitude history must be finite with shape (samples, 4).")
            norms = np.linalg.norm(attitude, axis=1)
            if np.any(np.abs(norms - 1.0) > 1.0e-10):
                raise ValueError("Attitude history must contain normalized quaternions.")
            if source_kind not in {"achieved", "replay", "analytic_ideal"} or not provider_id:
                raise ValueError("Attitude evidence requires a supported source kind and provider ID.")
            attitude = _sign_continuous_quaternion_history(attitude)
            object.__setattr__(self, "attitude_quat_bn", attitude)
        object.__setattr__(self, "attitude_source_kind", source_kind)
        object.__setattr__(self, "attitude_provider_id", provider_id or None)
        refinement_source = str(self.refinement_source or "").strip()
        if not refinement_source:
            raise ValueError("refinement_source must be a non-empty string.")
        object.__setattr__(self, "refinement_source", refinement_source)
        events = tuple(self.events or ())
        first: dict[int, TrajectoryEvent] = {}
        last: dict[int, TrajectoryEvent] = {}
        seen_ids: set[str] = set()
        for event in events:
            if not isinstance(event, TrajectoryEvent):
                raise ValueError("history events must contain TrajectoryEvent values")
            if event.object_id != self.object_id:
                raise ValueError("history event object_id does not match the history")
            if event.frame.strip().lower() != "eci":
                raise ValueError("history event frame must be canonical ECI")
            if event.sample_index >= times.size:
                raise ValueError("history event sample_index lies outside the retained history")
            if event.event_id in seen_ids:
                raise ValueError("history event identifiers must be unique")
            if abs(event.time_s - float(times[event.sample_index])) > 1.0e-9:
                raise ValueError("history event time_s does not match its retained sample")
            # An engine impulse copies the preceding state exactly. Multiple
            # burns at one knot must form a continuous, ordered velocity chain.
            previous = last.get(event.sample_index)
            if previous is not None and not (
                previous.kind == event.kind == "impulsive_maneuver"
                and any(previous.delta_v_eci_m_s or ()) and any(event.delta_v_eci_m_s or ())
                and previous.time_s == event.time_s
                and previous.post_state_eci == event.pre_state_eci
                and previous.pre_state_eci[:3] == event.pre_state_eci[:3] == event.post_state_eci[:3]
            ):
                raise ValueError("history events at one sample must be a continuous chain of impulses")
            first.setdefault(event.sample_index, event)
            last[event.sample_index] = event
            seen_ids.add(event.event_id)
        for event in last.values():
            post = np.asarray(event.post_state_eci, dtype=float)
            if not np.allclose(post, np.concatenate((position[event.sample_index], velocity[event.sample_index])), rtol=0.0, atol=1.0e-9):
                raise ValueError("history event post_state_eci does not match the retained post-event state")
        object.__setattr__(self, "events", tuple(sorted(events, key=lambda event: event.sample_index)))
        # Left limits and incoming arcs use the state before the first burn.
        object.__setattr__(self, "_events_by_sample", first)

    def state_at(self, time_s: float, *, side: str = "right") -> AnalysisState:
        value = float(time_s)
        if not np.isfinite(value) or value < self.times_s[0] or value > self.times_s[-1]:
            raise ValueError("Requested refinement epoch is outside the retained history.")
        if side not in {"left", "right"}:
            raise ValueError("Interpolation side must be 'left' or 'right'.")
        upper = int(np.searchsorted(self.times_s, value, side="left"))
        if self.times_s[upper] == value:
            event = self._events_by_sample.get(upper)
            attitude = self._attitude_at(upper, value)
            if event is not None and side == "left":
                pre = np.asarray(event.pre_state_eci, dtype=float)
                return AnalysisState(value, pre[:3].copy(), pre[3:].copy(), attitude)
            if self.evaluator_at_time is None or event is not None:
                return AnalysisState(
                    value, self.position_eci_km[upper].copy(), self.velocity_eci_km_s[upper].copy(), attitude,
                )
        elif self.max_gap_s is not None and self.times_s[upper] - self.times_s[upper - 1] > self.max_gap_s:
            raise ValueError("Interpolation interval exceeds max_gap_s.")
        if self.evaluator_at_time is not None:
            if self.events:
                raise ValueError("Event-bearing histories require an event-aware refinement evaluator.")
            state = self.evaluator_at_time(value)
            return _validated_state(value, state, require_attitude=self.attitude_quat_bn is not None)
        index = upper - 1
        attitude = _interpolate_attitude(self.times_s, self.attitude_quat_bn, index, value)
        t0, t1 = float(self.times_s[index]), float(self.times_s[index + 1])
        dt = t1 - t0
        u = (value - t0) / dt
        event = self._events_by_sample.get(index + 1)
        right_position = self.position_eci_km[index + 1]
        right_velocity = self.velocity_eci_km_s[index + 1]
        if event is not None:
            pre = np.asarray(event.pre_state_eci, dtype=float)
            right_position, right_velocity = pre[:3], pre[3:]
        position, velocity = hermite_state(
            self.position_eci_km[index], self.velocity_eci_km_s[index],
            right_position, right_velocity, dt, u,
        )
        return AnalysisState(value, position, velocity, attitude)

    def _attitude_at(self, index: int, time_s: float) -> np.ndarray | None:
        return _interpolate_attitude(self.times_s, self.attitude_quat_bn, index, time_s)

    def with_attitude_replay(
        self,
        attitudes_quat_bn: np.ndarray,
        *,
        attitude_source_kind: str,
        attitude_provider_id: str,
    ) -> AnalysisHistory:
        """Attach explicit same-epoch replay or analytic-ideal attitude to an OGP history."""

        if self.attitude_quat_bn is not None:
            raise ValueError("Normalized history already contains attitude evidence.")

        def evaluate_with_replay(time_s: float) -> AnalysisState:
            state = self.state_at(time_s)
            index = int(np.searchsorted(self.times_s, time_s, side="right") - 1)
            attitude = _interpolate_attitude(self.times_s, normalized_replay, index, time_s)
            return AnalysisState(time_s, state.position_eci_km, state.velocity_eci_km_s, attitude)

        replay = AnalysisHistory(
            object_id=self.object_id,
            product_kind=self.product_kind,
            state_provider_id=self.state_provider_id,
            frame=self.frame,
            initial_jd_utc=self.initial_jd_utc,
            times_s=self.times_s,
            position_eci_km=self.position_eci_km,
            velocity_eci_km_s=self.velocity_eci_km_s,
            attitude_quat_bn=attitudes_quat_bn,
            attitude_source_kind=attitude_source_kind,
            attitude_provider_id=attitude_provider_id,
            refinement_source=self.refinement_source,
            evaluator_at_time=None if self.evaluator_at_time is None else evaluate_with_replay,
            events=self.events, frame_model=self.frame_model,
            time_scale_model=self.time_scale_model, max_gap_s=self.max_gap_s,
        )
        normalized_replay = replay.attitude_quat_bn
        return replay

    def link_endpoint(self, *, require_attitude: bool) -> LinkEndpointHistory:
        if require_attitude and self.attitude_quat_bn is None:
            raise ValueError(f"Directional terminal on {self.object_id!r} requires explicit attitude evidence.")
        return spacecraft_endpoint_history(
            asset_id=self.object_id,
            state_provider_id=self.state_provider_id,
            initial_jd_utc=self.initial_jd_utc,
            times_s=self.times_s,
            positions_eci_km=self.position_eci_km,
            velocities_eci_km_s=self.velocity_eci_km_s,
            attitudes_quat_bn=self.attitude_quat_bn,
            attitude_source_kind=self.attitude_source_kind if self.attitude_quat_bn is not None else "not_required",
            attitude_provider_id=self.attitude_provider_id if self.attitude_quat_bn is not None else None,
        )


def _validated_state(time_s: float, state: AnalysisState, *, require_attitude: bool) -> AnalysisState:
    if not (isinstance(state, AnalysisState) and abs(float(state.time_s) - time_s) <= 1.0e-9):
        raise ValueError("Provider must return AnalysisState for the requested epoch.")
    position = np.asarray(state.position_eci_km, dtype=float).reshape(-1)
    velocity = np.asarray(state.velocity_eci_km_s, dtype=float).reshape(-1)
    if position.size != 3 or velocity.size != 3 or np.any(~np.isfinite(position)) or np.any(~np.isfinite(velocity)):
        raise ValueError("Provider state must contain finite three-vector position and velocity.")
    attitude = state.attitude_quat_bn
    if attitude is not None:
        attitude = np.asarray(attitude, dtype=float).reshape(-1)
        if attitude.size != 4 or np.any(~np.isfinite(attitude)):
            raise ValueError("Provider attitude must contain four finite scalar-first values.")
        norm = float(np.linalg.norm(attitude))
        if abs(norm - 1.0) > 1.0e-10:
            raise ValueError("Provider attitude quaternion must be normalized within 1e-10.")
    if require_attitude and attitude is None:
        raise ValueError("Provider omitted required attitude evidence.")
    return AnalysisState(time_s, position, velocity, attitude)


def _interpolate_attitude(
    times_s: np.ndarray, attitudes: np.ndarray | None, index: int, time_s: float,
) -> np.ndarray | None:
    if attitudes is None:
        return None
    if index == times_s.size - 1 or time_s == times_s[index]:
        return attitudes[index].copy()
    fraction = (time_s - float(times_s[index])) / float(times_s[index + 1] - times_s[index])
    return _slerp(attitudes[index], attitudes[index + 1], fraction)


def _slerp(left: np.ndarray, right: np.ndarray, fraction: float) -> np.ndarray:
    q0 = normalize_quaternion(left)
    q1 = normalize_quaternion(right)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(max(dot, -1.0), 1.0)
    if dot > 0.9995:
        return normalize_quaternion(q0 + float(fraction) * (q1 - q0))
    angle = float(np.arccos(dot))
    return normalize_quaternion(
        np.sin((1.0 - fraction) * angle) / np.sin(angle) * q0
        + np.sin(fraction * angle) / np.sin(angle) * q1
    )


def history_from_single_run(
    *, object_id: str, times_s: np.ndarray, truth_state: np.ndarray,
    initial_jd_utc: float, attitude_enabled: bool, state_provider_id: str,
    product_kind: str = "onp_completed_run", events: tuple[TrajectoryEvent, ...] = (),
    frame_model: str | None = None, time_scale_model: str | None = None,
) -> AnalysisHistory:
    truth = np.asarray(truth_state, dtype=float)
    if truth.ndim != 2 or truth.shape[1] < 6:
        raise ValueError("Single-run truth state must contain position and velocity columns.")
    attitudes = None
    attitude_kind = "not_required"
    attitude_provider = None
    if attitude_enabled:
        if truth.shape[1] < 10:
            raise ValueError("Attitude-enabled truth state is missing quaternion columns.")
        attitudes = truth[:, 6:10]
        attitude_kind = "achieved"
        attitude_provider = f"{state_provider_id}:achieved_attitude"
    return AnalysisHistory(
        object_id=object_id, product_kind=product_kind, state_provider_id=state_provider_id,
        frame="eci", initial_jd_utc=initial_jd_utc, times_s=times_s,
        position_eci_km=truth[:, :3], velocity_eci_km_s=truth[:, 3:6],
        attitude_quat_bn=attitudes, attitude_source_kind=attitude_kind,
        attitude_provider_id=attitude_provider,
        events=events, frame_model=frame_model, time_scale_model=time_scale_model,
    )


def history_from_review_store(path: str | Path, *, object_id: str) -> AnalysisHistory:
    database = Path(path).expanduser().resolve()
    if database.is_dir():
        database = database / "review" / "run.sqlite"
    if not database.is_file():
        raise FileNotFoundError(f"Completed-run review store not found: {database}")
    # Keep metadata, states and maneuvers on the same read transaction even
    # when the caller passes a live database rather than an export snapshot.
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        # Older review stores predate the sample count and configuration digest.
        conn.row_factory = sqlite3.Row
        metadata_rows = conn.execute("SELECT * FROM run_metadata LIMIT 2").fetchall()
        conn.row_factory = None
        if len(metadata_rows) != 1:
            raise ValueError("Review-store orbital analysis requires exactly one run_metadata row.")
        metadata = dict(metadata_rows[0])
        config_json = metadata.get("config_json")
        if metadata.get("config_sha256") is not None and (
            not isinstance(config_json, str)
            or hashlib.sha256(config_json.encode("utf-8")).hexdigest() != metadata["config_sha256"]
        ):
            raise ValueError("Review-store configuration digest mismatch.")
        frames = conn.execute(
            "SELECT state_frame FROM object_state_frame WHERE object_id = ? LIMIT 2", (object_id,),
        ).fetchall()
        if len(frames) != 1:
            raise ValueError(f"Review-store adapter requires exactly one state frame for {object_id!r}.")
        time_rows = conn.execute("SELECT sample_index, time_s FROM time_samples ORDER BY sample_index").fetchall()
        if metadata.get("samples") is not None and metadata["samples"] != len(time_rows):
            raise ValueError("Review-store time_samples count does not match run_metadata.")
        rows = conn.execute(
            "SELECT sample_index, time_s, pos_x_eci_km, pos_y_eci_km, pos_z_eci_km, "
            "vel_x_eci_km_s, vel_y_eci_km_s, vel_z_eci_km_s, quat_w, quat_x, quat_y, quat_z "
            "FROM object_state WHERE object_id = ? ORDER BY sample_index", (object_id,),
        ).fetchall()
        event_rows = []
        tables = {str(row[0]) for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "impulsive_maneuvers" in tables:
            # The review writer inserts impulses in execution order, independent of their IDs.
            event_rows = conn.execute(
                f"SELECT {', '.join(REVIEW_IMPULSE_COLUMNS)} FROM impulsive_maneuvers WHERE object_id = ? ORDER BY sample_index, rowid",
                (object_id,),
            ).fetchall()
    events = tuple(TrajectoryEvent.from_review_row(row) for row in event_rows)
    return history_from_review_rows(
        object_id=object_id, state_frame=frames[0][0],
        time_rows=time_rows, rows=rows,
        config=json.loads(config_json) if config_json else {},
        state_provider_id=f"review:{database.name}:{object_id}", events=events,
    )


def history_from_review_rows(*, object_id, state_frame, time_rows, rows, config, state_provider_id, events=()):
    """Validate the same trajectory columns supplied by a frozen review snapshot."""
    if len(rows) == 0:
        raise ValueError(f"Review store contains no object_state rows for {object_id!r}.")
    if str(state_frame).lower() != "eci":
        raise ValueError("Review-store adapter requires an explicit canonical ECI object_state frame.")
    samples = np.asarray(time_rows, dtype=float)
    states = np.asarray(rows, dtype=float)
    expected_indices = np.arange(len(time_rows))
    if samples.shape != (expected_indices.size, 2) or not np.array_equal(samples[:, 0], expected_indices):
        raise ValueError("Review-store time_samples history is incomplete or non-contiguous.")
    if states.shape != (expected_indices.size, 12) or not np.array_equal(states[:, 0], expected_indices):
        raise ValueError(f"Review-store object_state history for {object_id!r} is incomplete or non-contiguous.")
    if not np.allclose(states[:, 1], samples[:, 1], rtol=0.0, atol=1.0e-12):
        raise ValueError(f"Review-store object_state times for {object_id!r} do not match time_samples.")
    simulator = dict(config.get("simulator", {}) or {})
    if simulator.get("initial_jd_utc") is None:
        raise ValueError("Review-store orbital analysis requires simulator.initial_jd_utc provenance.")
    attitude = dict(dict(simulator.get("dynamics", {}) or {}).get("attitude", {}) or {})
    object_config = dict(dict(config.get("objects", {}) or {}).get(object_id, {}) or {})
    attitude_enabled = bool(attitude.get("enabled", True)) and str(
        object_config.get("runtime_profile", "") or ""
    ).strip().lower() != "trajectory_only"
    if review_uses_ogp(config, object_id):
        attitude_enabled = False
    frames = simulator.get("frames") or {}
    return history_from_single_run(
        frame_model=frames.get("model", frames.get("frame_model")),
        time_scale_model=frames.get("time_scale_model"),
        object_id=object_id, times_s=states[:, 1], truth_state=states[:, 2:],
        initial_jd_utc=float(simulator.get("initial_jd_utc")),
        attitude_enabled=attitude_enabled, events=tuple(events),
        state_provider_id=state_provider_id, product_kind="review_store",
    )


def history_from_ogp_product(product: Any) -> AnalysisHistory:
    if str(getattr(product, "status", "completed")) != "completed":
        raise ValueError("OGP propagation product must be completed.")
    if str(getattr(product, "output_frame", "")).lower() != "eci":
        raise ValueError("OGP adapter requires an ECI output product; TEME must be transformed upstream.")
    samples = list(getattr(product, "samples", []) or [])
    if not samples:
        raise ValueError("OGP propagation product contains no samples.")
    def value(row: Any, key: str) -> Any:
        return row.get(key) if isinstance(row, dict) else getattr(row, key)
    errors = [str(value(row, "error") or "") for row in samples]
    if any(errors):
        raise ValueError("OGP propagation product contains failed samples.")
    sample_indices = [int(value(row, "sample_index")) for row in samples]
    if sample_indices != list(range(len(samples))):
        raise ValueError("OGP propagation product sample indices must be contiguous and zero-based.")
    times_s = np.asarray([value(row, "t_s") for row in samples], dtype=float)
    jd_utc = np.asarray([value(row, "jd_utc") for row in samples], dtype=float)
    expected_jd_utc = float(product.start_jd_utc) + times_s / 86400.0
    if np.any(~np.isfinite(jd_utc)) or not np.allclose(jd_utc, expected_jd_utc, rtol=0.0, atol=5.0e-12):
        raise ValueError("OGP propagation product sample epochs do not match start_jd_utc plus t_s.")
    declared_count = int(getattr(product, "sample_count", len(samples)))
    if declared_count != len(samples):
        raise ValueError("OGP propagation product sample_count does not match retained samples.")
    return AnalysisHistory(
        object_id=str(product.object_id), product_kind="ogp_product",
        state_provider_id=str(product.propagation_product_id), frame="eci",
        initial_jd_utc=float(product.start_jd_utc),
        times_s=times_s,
        position_eci_km=np.asarray([[value(row, key) for key in ("pos_x_km", "pos_y_km", "pos_z_km")] for row in samples]),
        velocity_eci_km_s=np.asarray([[value(row, key) for key in ("vel_x_km_s", "vel_y_km_s", "vel_z_km_s")] for row in samples]),
    )


def directed_link_refinement_evaluator(
    config: DirectedLinkConfig,
    *,
    tx_history: AnalysisHistory,
    rx_history: AnalysisHistory,
    frame_context: FrameContext,
) -> Callable[[float], tuple[bool, str]]:
    """Bind arbitrary-epoch endpoint providers to the authoritative scalar link kernel."""

    tx_directional = not config.tx_terminal.pattern.attitude_independent
    rx_directional = not config.rx_terminal.pattern.attitude_independent

    def endpoint(history: AnalysisHistory, time_s: float, require_attitude: bool) -> LinkEndpointHistory:
        state = history.state_at(time_s)
        if require_attitude and state.attitude_quat_bn is None:
            raise ValueError(f"Directional terminal on {history.object_id!r} requires attitude at refinement epoch.")
        attitude = None if state.attitude_quat_bn is None else np.asarray([state.attitude_quat_bn])
        return spacecraft_endpoint_history(
            asset_id=history.object_id,
            state_provider_id=history.state_provider_id,
            initial_jd_utc=history.initial_jd_utc,
            times_s=np.asarray([time_s]),
            positions_eci_km=np.asarray([state.position_eci_km]),
            velocities_eci_km_s=np.asarray([state.velocity_eci_km_s]),
            attitudes_quat_bn=attitude,
            attitude_source_kind=history.attitude_source_kind if attitude is not None else "not_required",
            attitude_provider_id=history.attitude_provider_id if attitude is not None else None,
        )

    def evaluate(time_s: float) -> tuple[bool, str]:
        result = evaluate_directed_link_sample(
            config,
            tx_history=endpoint(tx_history, time_s, tx_directional),
            rx_history=endpoint(rx_history, time_s, rx_directional),
            frame_context=frame_context,
        )
        return bool(result.samples.available[0]), str(result.samples.primary_reason[0])

    return evaluate


def global_coverage_refinement_evaluator(
    history: AnalysisHistory,
    *,
    order: int,
    half_angle_rad: float,
    quat_body_from_sensor: tuple[float, float, float, float],
    max_range_km: float | None,
    frame_context: FrameContext,
    numeric_backend: str = "rust",
) -> Callable[[float, np.ndarray], tuple[np.ndarray, tuple[str, ...]]]:
    """Bind arbitrary-epoch history evidence to the authoritative coverage geometry kernel."""

    if history.attitude_quat_bn is None:
        raise ValueError("Directional global coverage requires explicit attitude evidence.")
    sensor_to_body = quaternion_to_dcm_bn(np.asarray(quat_body_from_sensor, dtype=float))
    boresight_body = sensor_to_body @ np.array([0.0, 0.0, 1.0], dtype=float)

    def evaluate(time_s: float, cell_indices: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
        state = history.state_at(time_s)
        if state.attitude_quat_bn is None:
            raise ValueError("Coverage refinement provider omitted required attitude evidence.")
        rotation = eci_to_ecef_rotation_context(float(time_s), frame_context)
        position_ecef = rotation @ state.position_eci_km
        ellipsoid_level = (
            (position_ecef[0] / WGS84_A_KM) ** 2
            + (position_ecef[1] / WGS84_A_KM) ** 2
            + (position_ecef[2] / WGS84_B_KM) ** 2
        )
        if ellipsoid_level <= 1.0:
            raise ValueError("Coverage refinement source is on or inside WGS84.")
        body_from_eci = quaternion_to_dcm_bn(state.attitude_quat_bn)
        boresight_ecef = rotation @ (body_from_eci.T @ boresight_body)
        cells = cached_healpix_wgs84_centers(order, np.asarray(cell_indices, dtype=np.int64))
        geometry = evaluate_surface_targets_ecef(
            observer_ecef_km=position_ecef,
            target_ecef_km=cells.ecef_km,
            target_outward_normal_ecef=cells.outward_normal_ecef,
            boresight_ecef=boresight_ecef,
            half_angle_rad=half_angle_rad,
            max_range_km=max_range_km,
            angular_tolerance_rad=1.0e-12,
            range_tolerance_km=1.0e-9,
            numeric_backend=numeric_backend,
        )
        available = np.asarray(geometry.available, dtype=bool)
        reasons = tuple("available" if value else "not_covered" for value in available)
        return available, reasons

    return evaluate


def evaluate_history_global_coverage(
    config: GlobalCoverageConfig,
    *,
    history: AnalysisHistory,
    frame_context: FrameContext,
) -> GlobalCoverageResult:
    """Evaluate one normalized ONP/OGP history through batch and scalar coverage paths."""

    if config.source_asset_id != history.object_id:
        raise ValueError("Coverage config source asset does not match the normalized history.")
    if config.state_provider_id != history.state_provider_id:
        raise ValueError("Coverage config state provider does not match the normalized history.")
    if history.attitude_quat_bn is None:
        raise ValueError("Directional global coverage requires explicit attitude evidence.")
    if config.attitude_source_kind != history.attitude_source_kind:
        raise ValueError("Coverage config attitude source kind does not match the normalized history.")
    if config.attitude_provider_id != history.attitude_provider_id:
        raise ValueError("Coverage config attitude provider does not match the normalized history.")
    _require_frame_epoch(history, frame_context, role="coverage source")
    evaluator = global_coverage_refinement_evaluator(
        history,
        order=config.order,
        half_angle_rad=config.half_angle_rad,
        quat_body_from_sensor=config.quat_body_from_sensor,
        max_range_km=config.max_range_km,
        frame_context=frame_context,
        numeric_backend=config.numeric_backend,
    )
    return evaluate_global_coverage(
        config,
        times_s=history.times_s,
        positions_eci_km=history.position_eci_km,
        attitudes_quat_bn=history.attitude_quat_bn,
        frame_context=frame_context,
        evaluator_at_time=evaluator if config.transition_time_tolerance_s is not None else None,
        refinement_provider_id=(
            f"{history.state_provider_id}:{history.refinement_source}"
            if config.transition_time_tolerance_s is not None
            else None
        ),
    )


def evaluate_history_directed_link(
    config: DirectedLinkConfig,
    *,
    tx_history: AnalysisHistory,
    rx_history: AnalysisHistory,
    frame_context: FrameContext,
) -> DirectedLinkResult:
    """Evaluate two normalized histories through batch and scalar directed-link paths."""

    _require_frame_epoch(tx_history, frame_context, role="directed-link transmitter")
    _require_frame_epoch(rx_history, frame_context, role="directed-link receiver")
    tx_directional = not config.tx_terminal.pattern.attitude_independent
    rx_directional = not config.rx_terminal.pattern.attitude_independent
    evaluator = directed_link_refinement_evaluator(
        config,
        tx_history=tx_history,
        rx_history=rx_history,
        frame_context=frame_context,
    )
    return evaluate_directed_link(
        config,
        tx_history=tx_history.link_endpoint(require_attitude=tx_directional),
        rx_history=rx_history.link_endpoint(require_attitude=rx_directional),
        frame_context=frame_context,
        evaluator_at_time=evaluator if config.transition_time_tolerance_s is not None else None,
        refinement_provider_id=(
            f"tx={tx_history.state_provider_id}:{tx_history.refinement_source};"
            f"rx={rx_history.state_provider_id}:{rx_history.refinement_source}"
            if config.transition_time_tolerance_s is not None
            else None
        ),
    )


def _require_frame_epoch(history: AnalysisHistory, frame_context: FrameContext, *, role: str) -> None:
    frame_epoch = frame_context.jd_utc_start
    if frame_epoch is None or not np.isclose(
        float(history.initial_jd_utc), float(frame_epoch), rtol=0.0, atol=1.0e-12
    ):
        raise ValueError(
            f"{role} history initial_jd_utc must match the frame context jd_utc_start."
        )


__all__ = [
    "AnalysisHistory", "AnalysisState", "history_from_ogp_product",
    "history_from_review_store", "history_from_single_run",
    "directed_link_refinement_evaluator",
    "evaluate_history_directed_link",
    "evaluate_history_global_coverage",
    "global_coverage_refinement_evaluator",
]
