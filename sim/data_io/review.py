"""Read-only, identity-bound extraction from completed OEL review stores."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from sim.dynamics.orbit.epoch import julian_date_to_datetime
from sim.frame_time import tai_minus_utc
from sim.review import ReviewWorkspace
from sim.trajectory import REVIEW_IMPULSE_COLUMNS, TrajectoryEvent, TrajectoryHistoryError, review_uses_ogp

from .common import digest
from .contracts import MAX_SAMPLES, AttitudeHistory, DataIOError, Trajectory
from .time import at, parse_time, review_elapsed_si_seconds

PV_COLUMNS = ("pos_x_eci_km", "pos_y_eci_km", "pos_z_eci_km", "vel_x_eci_km_s", "vel_y_eci_km_s", "vel_z_eci_km_s")


@dataclass(frozen=True)
class ReviewSelection:
    trajectory: Trajectory
    receipt: dict[str, Any]
    attitude: AttitudeHistory | None = None


def trajectory_for_review_oem(trajectory: Trajectory) -> Trajectory:
    """Keep OEM export restricted to a continuous UTC selection."""
    start = at(trajectory.epoch, trajectory.times_s[0])
    stop = at(trajectory.epoch, trajectory.times_s[-1])
    if tai_minus_utc(start) != tai_minus_utc(stop):
        raise DataIOError(
            "OEM export cannot span a UTC leap second in a review timeline. "
            "Use oel io export-review to select samples before or after the leap second."
        )
    return trajectory


def select_review_sample(selection, *, sample_index=None, final=False):
    """Select one exact saved row, including its aligned mass/covariance/attitude."""
    trajectory = selection.trajectory
    index = len(trajectory.times_s) - 1 if final else sample_index
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(trajectory.times_s):
        raise DataIOError("Select one valid integer review sample index.")
    selected_sample = selection.receipt["sample_indices"][index]
    covariance_samples = selection.receipt["covariance_sample_indices"]
    covariance_dispositions = selection.receipt["covariance_dispositions"]
    cov_indices = [i for i, sample in enumerate(covariance_samples) if sample == selected_sample]
    receipt = {
        **selection.receipt,
        "sample_indices": [selected_sample],
        "selected_row_index": index,
        "covariance_sample_indices": [covariance_samples[i] for i in cov_indices],
        "covariance_dispositions": [covariance_dispositions[i] for i in cov_indices],
    }
    metadata = {
        **trajectory.metadata,
        "review": receipt,
        "mass_kg_by_sample": [trajectory.metadata["mass_kg_by_sample"][index]],
    }
    metadata.pop("discontinuity_sample_indices", None)
    events = [dict(event, sample_index=0) for event in metadata.pop("trajectory_events", ())
              if event["sample_index"] == index]
    if events:
        metadata["trajectory_events"] = events
    trajectory = replace(
        trajectory,
        times_s=trajectory.times_s[index : index + 1],
        states=trajectory.states[index : index + 1],
        covariance_times_s=None if not cov_indices else trajectory.covariance_times_s[cov_indices],
        covariances=None if not cov_indices else trajectory.covariances[cov_indices],
        metadata=metadata,
    )
    attitude = selection.attitude
    if attitude is not None:
        attitude = replace(
            attitude,
            times_s=attitude.times_s[index : index + 1],
            quaternions=attitude.quaternions[index : index + 1],
            rates_rad_s=None if attitude.rates_rad_s is None else attitude.rates_rad_s[index : index + 1],
            metadata={**attitude.metadata, "review": receipt},
        )
    return ReviewSelection(trajectory, receipt, attitude)


def _rows(workspace, sql, parameters=(), *, limit=MAX_SAMPLES):
    result = workspace.query(sql, parameters, max_rows=limit, max_vm_steps=max(250_000, limit * 300))
    if result.truncated:
        raise DataIOError("Review selection exceeds the explicit row/resource limit; narrow the selection.")
    return list(result.rows)


def read_review(completed_run, *, object_id=None, start_s=None, stop_s=None, include_attitude=False) -> ReviewSelection:
    """Select saved truth, with no simulation calls and no log/config fallback."""
    with ReviewWorkspace.open(completed_run) as workspace, workspace.frozen_query_batch():
        identity = workspace.evidence_identity()
        if "run_metadata" not in workspace.tables():
            raise DataIOError(
                "This review contains domain results rather than simulation state history; use object export on the completed tracking-OD workflow for fitted estimates."
            )
        metadata = _rows(workspace, "SELECT run_id, config_json, config_sha256 FROM run_metadata", limit=2)
        if len(metadata) != 1:
            raise DataIOError("Exactly one source run is required.")
        raw_config = metadata[0]["config_json"]
        if digest(raw_config.encode()) != metadata[0]["config_sha256"]:
            raise DataIOError("Review configuration identity mismatch.")
        config = json.loads(raw_config)
        if include_attitude and not config.get("simulator", {}).get("dynamics", {}).get("attitude", {}).get(
            "enabled", True
        ):
            raise DataIOError("The source run disabled attitude; placeholder quaternions are not an attitude product.")
        initial_jd = config.get("simulator", {}).get("initial_jd_utc")
        if initial_jd is None or not np.isfinite(float(initial_jd)):
            raise DataIOError("An absolute source initial_jd_utc is required.")
        epoch = parse_time(julian_date_to_datetime(float(initial_jd)).isoformat().replace("+00:00", "Z"))
        tables = workspace.tables()
        planetary = "planetary_state" in tables
        table = "planetary_state" if planetary else "object_state"
        objects = _rows(workspace, f"SELECT DISTINCT object_id FROM {table} ORDER BY object_id", limit=10_001)
        ids = [str(row["object_id"]) for row in objects]
        if object_id is None:
            if len(ids) != 1:
                raise DataIOError(f"Explicit object selection required: {ids}.")
            object_id = ids[0]
        if object_id not in ids:
            raise DataIOError(f"No history for object {object_id!r}.")
        start_s = None if start_s is None else float(start_s)
        stop_s = None if stop_s is None else float(stop_s)
        if start_s is not None and not np.isfinite(start_s):
            raise DataIOError("start_s must be finite.")
        if stop_s is not None and not np.isfinite(stop_s):
            raise DataIOError("stop_s must be finite.")
        if start_s is not None and stop_s is not None and start_s > stop_s:
            raise DataIOError("start_s must not exceed stop_s.")
        if planetary:
            env = _rows(workspace, "SELECT central_body, inertial_axes FROM planetary_environment", limit=2)
            if len(env) != 1 or env[0]["inertial_axes"] != "J2000":
                raise DataIOError("Unsupported planetary review axes.")
            center, frame = str(env[0]["central_body"]).upper(), "SPICE:J2000"
            names = (
                "x_inertial_km",
                "y_inertial_km",
                "z_inertial_km",
                "vx_inertial_km_s",
                "vy_inertial_km_s",
                "vz_inertial_km_s",
            )
        else:
            frames = _rows(
                workspace, "SELECT state_frame FROM object_state_frame WHERE object_id = ?", (object_id,), limit=2
            )
            declared = str(frames[0]["state_frame"]).upper() if len(frames) == 1 else ""
            if declared not in {"ECI", "TEME"}:
                raise DataIOError("Named Earth ECI/TEME evidence required; rotating CR3BP/other frames are not ECI.")
            if include_attitude and declared != "ECI":
                raise DataIOError("Native TEME catalog states do not establish an attitude reference convention.")
            if include_attitude and review_uses_ogp(config, object_id):
                raise DataIOError("OGP retains static initial attitude only, so it cannot supply an attitude product.")
            center, frame, names = "EARTH", {"ECI": "EME2000", "TEME": "TEME"}[declared], PV_COLUMNS
        conditions, parameters = ["object_id = ?"], [object_id]
        for operator, value in ((">=", start_s), ("<=", stop_s)):
            if value is not None:
                conditions.append(f"time_s {operator} ?")
                parameters.append(value)
        columns = "sample_index, time_s, mass_kg, " + ", ".join(names)
        if include_attitude:
            if planetary:
                raise DataIOError("Planetary review does not contain attitude histories.")
            columns += ", quat_w, quat_x, quat_y, quat_z, omega_x_rad_s, omega_y_rad_s, omega_z_rad_s"
        query = f"SELECT {columns} FROM {table} WHERE {' AND '.join(conditions)} ORDER BY sample_index"
        rows = _rows(workspace, query, tuple(parameters))
        if not rows:
            raise DataIOError("Selected review interval has no samples.")
        if any(row["mass_kg"] is None or not np.isfinite(row["mass_kg"]) or row["mass_kg"] <= 0 for row in rows):
            raise DataIOError("Review samples require positive finite saved mass.")
        sample_indices = [int(row["sample_index"]) for row in rows]
        if any(later <= earlier for earlier, later in zip(sample_indices, sample_indices[1:])):
            raise DataIOError("Review sample indices must be strictly increasing.")
        scalar_times = [float(row["time_s"]) for row in rows]
        # Planetary ONP advances TT by elapsed SI seconds. Only the Earth
        # review clock needs its scalar UTC offsets converted across leaps.
        elapsed_times = scalar_times if planetary else review_elapsed_si_seconds(epoch, scalar_times)
        discontinuities = []
        trajectory_events = []
        if not planetary and "impulsive_maneuvers" in tables:
            # A complete selection must account for every event, including
            # an orphan whose index falls outside the saved state history.
            bounded = start_s is not None or stop_s is not None
            bounds = "AND sample_index BETWEEN ? AND ?" if bounded else ""
            impulses = _rows(
                workspace,
                f"SELECT {', '.join(REVIEW_IMPULSE_COLUMNS)} FROM impulsive_maneuvers "
                f"WHERE object_id = ? {bounds} ORDER BY sample_index, maneuver_id",
                (object_id, sample_indices[0], sample_indices[-1]) if bounded else (object_id,),
            )
            if impulses and declared != "ECI":
                raise DataIOError("Review impulse evidence requires canonical ECI state samples.")
            selected_indices = {sample: index for index, sample in enumerate(sample_indices)}
            for row in impulses:
                try:
                    event = TrajectoryEvent.from_review_row(row)
                except TrajectoryHistoryError as exc:
                    raise DataIOError(f"Unsupported review impulse evidence: {exc}") from exc
                index = selected_indices.get(event.sample_index)
                if index is None:
                    raise DataIOError("Review impulse evidence references an unretained sample.")
                if abs(event.time_s - scalar_times[index]) > 1e-9:
                    raise DataIOError("Review impulse time does not match its retained sample.")
                event = replace(event, sample_index=index, time_s=float(elapsed_times[index]))
                if event.frame.strip().lower() != "eci":
                    raise DataIOError("Review impulse evidence must use canonical ECI frame.")
                trajectory_events.append(event.to_mapping())
            # A selection beginning at the post-event sample does not contain
            # a crossing interval. Preserve the event for side-aware clients,
            # while retaining the legacy sampler's discontinuity guard only
            # for intervals whose right endpoint is the event sample.
            discontinuities = sorted({int(event["sample_index"]) for event in trajectory_events if int(event["sample_index"]) > 0})
        covariance_times, matrices = [], []
        covariance_sample_indices = []
        covariance_dispositions = []
        if not planetary and "object_state_covariance" in tables:
            selected_states = " AND ".join(f"s.{condition}" for condition in conditions)
            covs = _rows(
                workspace,
                "SELECT c.* FROM object_state_covariance c JOIN object_state s "
                "ON s.object_id = c.object_id AND s.sample_index = c.sample_index "
                f"WHERE {selected_states} ORDER BY s.sample_index",
                tuple(parameters),
                limit=len(rows),
            )
            selected = dict(zip(sample_indices, zip(scalar_times, elapsed_times), strict=True))
            previous_sample = None
            for row in covs:
                sample_index = int(row["sample_index"])
                if sample_index not in selected or sample_index == previous_sample:
                    raise DataIOError("Review covariance must align to a unique selected state sample.")
                previous_sample = sample_index
                expected_covariance_frame = "ECI" if frame == "EME2000" else "TEME"
                if str(row["frame"]).upper() != expected_covariance_frame or not row["mathematically_valid"]:
                    raise DataIOError("Invalid/noncanonical review covariance.")
                if json.loads(row["component_order_json"]) != ["x", "y", "z", "vx", "vy", "vz"]:
                    raise DataIOError("Unsupported review covariance ordering.")
                if json.loads(row["units_json"]) != ["km", "km", "km", "km/s", "km/s", "km/s"]:
                    raise DataIOError("Unsupported review covariance units.")
                try:
                    covariance_time = float(row["time_s"])
                except (TypeError, ValueError, OverflowError) as exc:
                    raise DataIOError("Covariance and state sample epochs disagree.") from exc
                scalar_time, elapsed_time = selected[sample_index]
                if not np.isfinite(covariance_time) or abs(covariance_time - scalar_time) > 1e-9:
                    raise DataIOError("Covariance and state sample epochs disagree.")
                covariance_times.append(elapsed_time)
                matrices.append(json.loads(row["covariance_json"]))
                covariance_sample_indices.append(sample_index)
                covariance_dispositions.append(
                    {"calibrated": bool(row["calibrated"]), "scope": row["calibration_scope"]}
                )
        after = workspace.evidence_identity()
        if after["sha256"] != identity["sha256"]:
            raise DataIOError("Source review evidence changed while reading.")
        receipt = {
            "source_review_store": identity,
            "source_run_id": metadata[0]["run_id"],
            "source_config_sha256": metadata[0]["config_sha256"],
            "object_id": object_id,
            "sample_indices": sample_indices,
            "query": query,
            "parameters": parameters,
            "covariance_sample_indices": covariance_sample_indices,
            "covariance_dispositions": covariance_dispositions,
            "interpretation": "completed simulated truth; not an independently measured orbit",
        }
        trajectory = Trajectory(
            object_id=object_id,
            center=center,
            frame=frame,
            epoch=epoch,
            times_s=elapsed_times,
            states=[[row[n] for n in names] for row in rows],
            covariance_times_s=covariance_times or None,
            covariances=matrices or None,
            metadata={
                "review": receipt,
                "mass_kg_by_sample": [row["mass_kg"] for row in rows],
                **({"discontinuity_sample_indices": discontinuities} if discontinuities else {}),
                **({"trajectory_events": trajectory_events} if trajectory_events else {}),
                "object_specs": config.get("objects", {}).get(object_id, {}).get("specs", {}),
                "seed_simulator": {
                    **{
                        key: config["simulator"][key]
                        for key in ("environment", "frames", "plugin_validation")
                        if key in config.get("simulator", {})
                    },
                    "dynamics": {"orbit": config.get("simulator", {}).get("dynamics", {}).get("orbit", {})},
                },
                "review_binding": {
                    "completed_run": str(Path(completed_run).expanduser().resolve()),
                    "sha256": identity["sha256"],
                },
                **({"planetary_config": config.get("simulator", {}).get("planetary", {})} if planetary else {}),
            },
        )
        attitude = None
        if include_attitude:
            attitude = AttitudeHistory(
                object_id,
                frame,
                "SC_BODY_1",
                epoch,
                trajectory.times_s,
                [[row[n] for n in ("quat_w", "quat_x", "quat_y", "quat_z")] for row in rows],
                [[row[n] for n in ("omega_x_rad_s", "omega_y_rad_s", "omega_z_rad_s")] for row in rows],
                {"review": receipt},
            )
        return ReviewSelection(trajectory, receipt, attitude)
