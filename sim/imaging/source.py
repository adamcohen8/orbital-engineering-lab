"""Read identity-bound trajectory evidence for retrospective imaging."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory, history_from_review_rows
from sim.dynamics.orbit.frames import FrameContext, frame_context_from_mapping
from sim.review.workspace import ReviewWorkspace
from sim.trajectory import REVIEW_IMPULSE_COLUMNS, TrajectoryEvent

MAX_EVENTS = 100_000


@dataclass(frozen=True)
class ImagingSource:
    history: AnalysisHistory
    frames: FrameContext
    identity: dict


def _rows(workspace, sql, parameters=(), *, limit=2):
    result = workspace.query(sql, parameters, max_rows=limit, max_vm_steps=12_000_000)
    if result.truncated:
        raise ValueError("Incomplete imaging source query; review evidence exceeded its read budget.")
    return result.rows


def load_source(run_dir: str | Path, object_id: str) -> ImagingSource:
    """Freeze a settled database and normalize the owner's canonical ECI state rows."""
    with ReviewWorkspace.open(run_dir) as workspace:
        workspace.freeze_source()
        if workspace.has_live_wal():
            raise ValueError("Imaging requires a settled source review database.")
        with workspace.frozen_query_batch():
            metadata, = _rows(workspace, "SELECT run_id, config_json, config_sha256 FROM run_metadata")
            config_raw = metadata["config_json"]
            if hashlib.sha256(config_raw.encode()).hexdigest() != metadata["config_sha256"]:
                raise ValueError("Source configuration digest mismatch.")
            config = json.loads(config_raw)
            frame_rows = _rows(workspace, "SELECT state_frame FROM object_state_frame WHERE object_id = ?", (object_id,))
            if len(frame_rows) != 1:
                raise ValueError(f"Source requires one recorded state frame for {object_id!r}.")
            count = _rows(workspace, "SELECT COUNT(*) AS count FROM time_samples")[0]["count"]
            if count < 2 or count > 2_000_000:
                raise ValueError("Imaging replay requires 2 to 2,000,000 retained epochs.")
            times = np.empty((count, 2), dtype=float)
            states = np.empty((count, 12), dtype=float)
            for start in range(0, count, 2048):
                stop = min(start + 2048, count)
                epochs = _rows(
                    workspace, "SELECT sample_index, time_s FROM time_samples "
                    "WHERE sample_index >= ? AND sample_index < ? ORDER BY sample_index",
                    (start, stop), limit=2048,
                )
                batch = _rows(
                    workspace, "SELECT sample_index, time_s, pos_x_eci_km, pos_y_eci_km, pos_z_eci_km, "
                    "vel_x_eci_km_s, vel_y_eci_km_s, vel_z_eci_km_s, quat_w, quat_x, quat_y, quat_z "
                    "FROM object_state WHERE object_id = ? AND sample_index >= ? AND sample_index < ? "
                    "ORDER BY sample_index", (object_id, start, stop), limit=2048,
                )
                if len(epochs) != stop - start or len(batch) != stop - start:
                    raise ValueError("Source trajectory has missing epochs.")
                times[start:stop] = [tuple(row.values()) for row in epochs]
                states[start:stop] = [tuple(row.values()) for row in batch]
            event_rows = []
            if "impulsive_maneuvers" in workspace.tables():
                event_rows = _rows(
                    workspace,
                    f"SELECT {', '.join(REVIEW_IMPULSE_COLUMNS)} FROM impulsive_maneuvers WHERE object_id = ? ORDER BY sample_index, maneuver_id",
                    (object_id,), limit=MAX_EVENTS,
                )
            events = tuple(TrajectoryEvent.from_review_row(row) for row in event_rows)
            source_digest = workspace.source_db_record()["sha256"]
            history = history_from_review_rows(
                object_id=object_id, state_frame=frame_rows[0]["state_frame"], time_rows=times,
                rows=states, config=config, state_provider_id=f"review:{source_digest}:{object_id}", events=events,
            )
        workspace.assert_source_unchanged()
    frames = frame_context_from_mapping(
        config["simulator"].get("frames") or {}, jd_utc_start=history.initial_jd_utc,
        source="completed_run_imaging",
    )
    identity = {
        "run_id": metadata["run_id"], "source_sha256": source_digest,
        "config_sha256": metadata["config_sha256"], "object_id": object_id,
        "initial_jd_utc": history.initial_jd_utc, "frame_context": frames.metadata(),
        "state_provider_id": history.state_provider_id, "attitude_source_kind": history.attitude_source_kind,
    }
    return ImagingSource(history, frames, identity)
