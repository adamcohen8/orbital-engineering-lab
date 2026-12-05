"""Tests for the reusable native broadside search context."""

from __future__ import annotations

import math

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext
from sim.imaging.broadside import prepare_broadside
from sim.imaging.geometry import EarthPoint


def _history() -> AnalysisHistory:
    times = np.arange(-10.0, 11.0, 1.0)
    count = times.size
    return AnalysisHistory(
        object_id="satellite",
        product_kind="test",
        state_provider_id="fixture",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=times,
        position_eci_km=np.repeat([[6878.137, 0.0, 0.0]], count, axis=0),
        velocity_eci_km_s=np.repeat([[0.0, 7.612608, 0.0]], count, axis=0),
        attitude_quat_bn=np.repeat([[1.0, 0.0, 0.0, 0.0]], count, axis=0),
        attitude_source_kind="achieved",
        attitude_provider_id="fixture-attitude",
    )


def test_broadside_context_returns_both_native_look_commands() -> None:
    history = _history()
    search = prepare_broadside(history, FrameContext(), history.times_s[::4])

    left = search.commands(EarthPoint(3.0, 0.0), -10.0, 10.0, 0.0, math.pi / 2.0, "left")
    right = search.commands(EarthPoint(-3.0, 0.0), -10.0, 10.0, 0.0, math.pi / 2.0, "right")

    assert left and right
    assert left[0][0] == 0.0
    assert right[0][0] == 0.0
    assert left[0][1]["azimuth_rad"] == 0.0
    assert right[0][1]["azimuth_rad"] == math.pi
    assert search.commands(EarthPoint(0.0, 0.0), -10.0, 10.0, 0.0, math.pi / 2.0) == ()


def test_broadside_search_clips_windows_and_does_not_bridge_segments() -> None:
    history = _history()
    search = prepare_broadside(history, FrameContext(), history.times_s[::4])
    point = EarthPoint(3.0, 0.0)
    bounds = (0.0, math.pi / 2.0)

    # The exact crossing at t=0 is retained at either clipped endpoint.
    assert search.commands(point, 0.0, 1.0, *bounds)[0][0] == 0.0
    assert search.commands(point, -1.0, 0.0, *bounds)[0][0] == 0.0
    # A sample just outside the requested window cannot leak into its answer.
    assert search.commands(point, 0.1, 0.5, *bounds) == ()
    # A trusted-history gap containing the crossing is never interpolated.
    assert search.commands(point, -1.0, 0.5, *bounds, segments=((-0.5, -0.1), (0.1, 0.5))) == ()
