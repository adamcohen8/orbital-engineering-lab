from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from sim.dynamics.orbit.frames import frame_context_from_mapping
from sim.imaging.api import _ground_track


def _source(times: list[float], *, sample_count: int | None = None) -> SimpleNamespace:
    count = len(times)
    # A fixed inertial point keeps this test about sample retention and break
    # metadata rather than about orbit dynamics.
    positions = np.tile(np.asarray([7000.0, 0.0, 0.0]), (count, 1))
    history = SimpleNamespace(times_s=np.asarray(times, dtype=float), position_eci_km=positions)
    return SimpleNamespace(
        history=history,
        frames=frame_context_from_mapping({}, jd_utc_start=2451545.0),
    )


def test_ground_track_breaks_large_history_gap_and_retains_both_endpoints() -> None:
    track, breaks = _ground_track(_source([0.0, 1.0, 2.0, 10.0, 11.0]), return_breaks=True)

    assert [row["time_s"] for row in track] == [0.0, 1.0, 2.0, 10.0, 11.0]
    assert breaks == [10.0]
    json.dumps({"ground_track": track, "ground_track_break_before_s": breaks}, allow_nan=False)


def test_ground_track_filters_explicit_valid_segments_and_preserves_segment_endpoints() -> None:
    track, breaks = _ground_track(
        _source([0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0]),
        segments=(
            {"start_s": 0.0, "end_s": 2.0},
            {"start_s": 10.0, "end_s": 12.0},
        ),
        return_breaks=True,
    )

    assert [row["time_s"] for row in track] == [0.0, 1.0, 2.0, 10.0, 11.0, 12.0]
    assert breaks == [10.0]


def test_ground_track_decimation_keeps_gap_anchors() -> None:
    import sim.imaging.api as api

    original_limit = api._MAX_TRACK_SAMPLES
    api._MAX_TRACK_SAMPLES = 3
    try:
        track, breaks = _ground_track(
            _source([0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0]),
            return_breaks=True,
        )
    finally:
        api._MAX_TRACK_SAMPLES = original_limit

    times = [row["time_s"] for row in track]
    assert {0.0, 3.0, 10.0, 12.0}.issubset(times)
    assert breaks == [10.0]
