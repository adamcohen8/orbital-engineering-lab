"""Tests for exact-epoch target-side discovery shared by EO and SAR."""

from __future__ import annotations

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext
from sim.imaging.target_discovery import (
    TargetDiscoveryIndex,
    target_visibility_mask,
    target_visible_at,
)
from sim.utils.geodesy import geodetic_to_ecef_km


def _history() -> AnalysisHistory:
    times = np.array([0.0, 10.0])
    position = geodetic_to_ecef_km(0.0, 0.0, 500.0)
    return AnalysisHistory(
        object_id="target-discovery-fixture",
        product_kind="test",
        state_provider_id="fixture",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=times,
        position_eci_km=np.repeat(position[None, :], times.size, axis=0),
        velocity_eci_km_s=np.zeros((times.size, 3)),
    )


def test_exact_epoch_line_of_sight_rejects_far_side_target() -> None:
    history = _history()
    frames = FrameContext()
    assert target_visible_at(history, frames, {"latitude_deg": 0.0, "longitude_deg": 0.0}, 0.0)
    assert not target_visible_at(history, frames, {"latitude_deg": 0.0, "longitude_deg": 180.0}, 0.0)


def test_global_mask_and_index_share_the_same_conservative_result() -> None:
    history = _history()
    frames = FrameContext()
    points = [
        {"latitude_deg": 0.0, "longitude_deg": 0.0},
        {"latitude_deg": 0.0, "longitude_deg": 180.0},
        {"latitude_deg": 10.0, "longitude_deg": 0.0},
    ]
    expected = target_visibility_mask(history, frames, points, 0.0)
    index = TargetDiscoveryIndex.at_epoch(history, frames, points, 0.0)

    assert expected.tolist() == [True, False, True]
    assert index.visible.tolist() == expected.tolist()
    assert index.provenance["safe_for_pruning"] is True
    assert index.provenance["hidden_count"] == 1


def test_target_discovery_does_not_claim_a_whole_run_bound() -> None:
    """The index is explicitly tied to one epoch, avoiding sparse-gap pruning."""
    history = _history()
    index = TargetDiscoveryIndex.at_epoch(
        history,
        FrameContext(),
        [{"latitude_deg": 0.0, "longitude_deg": 0.0}],
        5.0,
    )
    assert index.epoch_s == 5.0
    assert index.to_dict()["provenance"]["method"] == "exact_wgs84_segment_clearance"


def test_negative_altitude_is_retained_for_authoritative_geometry() -> None:
    history = _history()
    point = {"latitude_deg": 0.0, "longitude_deg": 180.0, "altitude_km": -1.0}
    assert target_visible_at(history, FrameContext(), point, 0.0)
    assert bool(target_visibility_mask(history, FrameContext(), [point], 0.0)[0])


def test_whole_run_span_is_conservative_and_falls_back_on_large_gaps() -> None:
    history = _history()
    index = TargetDiscoveryIndex.for_trajectory(history, FrameContext(), 0.0, 10.0, 10.0)
    assert index.provenance["safe_for_pruning"] is True
    assert index.may_contain({"latitude_deg": 0.0, "longitude_deg": 180.0}) is False
    assert index.may_contain({"latitude_deg": 0.0, "longitude_deg": 180.0, "altitude_km": 0.2})

    sparse = AnalysisHistory(
        object_id=history.object_id,
        product_kind=history.product_kind,
        state_provider_id=history.state_provider_id,
        frame=history.frame,
        initial_jd_utc=history.initial_jd_utc,
        times_s=np.array([0.0, 10.0]),
        position_eci_km=history.position_eci_km,
        velocity_eci_km_s=history.velocity_eci_km_s,
    )
    fallback = TargetDiscoveryIndex.for_trajectory(sparse, FrameContext(), 0.0, 10.0, 1.0)
    assert fallback.provenance["safe_for_pruning"] is False
    assert fallback.may_contain({"latitude_deg": 0.0, "longitude_deg": 180.0}) is True
