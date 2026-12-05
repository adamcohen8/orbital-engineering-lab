"""Independent reference checks for the native fleet rolling-window scorer."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import pytest

from sim.analysis.healpix import wgs84_points_to_healpix_nested
from sim.imaging.optimization_members import load_member
from sim.imaging.optimization_score import (
    FleetScoreError,
    score_fleet,
    score_fleet_map,
    score_fleet_point,
    status_for_area_ratio,
)
from sim.imaging.quality_store import write_quality_product


def _member(member_id: str, completions: list[float], *, start: float = 0.0, end: float = 24.0, unknown=()):
    return {
        "member_id": member_id,
        "epoch": 2_460_000.5,
        "start_s": start,
        "end_s": end,
        "semantics": "independent_opportunity",
        "grid": {"kind": "test", "order": 1},
        "cells": [
            {
                "id": "cell-0",
                "latitude_deg": 10.0,
                "longitude_deg": 20.0,
                "weight": 1.0,
                "qualified": [{"start_s": value, "end_s": value, "witness_id": f"{member_id}-{value}"} for value in completions],
                "unknown": list(unknown),
            }
        ],
    }


def _reference_pass(completions: list[float], start: float, end: float, window: float) -> bool:
    """The elementary event-gap oracle used independently of the scorer."""

    points = sorted({start, end, *completions})
    return all(right - left <= window + 1e-10 for left, right in zip(points, points[1:]))


def test_exact_completion_events_reduce_fleet_gap():
    a = _member("a", [0.0, 8.0, 16.0, 24.0])
    b = _member("b", [4.0, 12.0, 20.0])

    only_a = score_fleet([a], window_s=6.0, required_fraction=1.0)
    fleet = score_fleet([a, b], window_s=6.0, required_fraction=1.0)

    assert only_a["status"] == "fail"
    assert not _reference_pass([0.0, 8.0, 16.0, 24.0], 0.0, 24.0, 6.0)
    assert fleet["status"] == "pass"
    assert fleet["lower_fraction"] == pytest.approx(1.0)
    assert fleet["area_ratio"][0] == fleet["area_ratio"][1] == fleet["area_ratio"][2]
    assert status_for_area_ratio(fleet["area_ratio"], 1.0) == "pass"
    assert fleet["worst_gap_s"] == pytest.approx(4.0)
    assert fleet["cells"][0]["status"] == "pass"
    assert fleet["cells"][0]["id"] == "cell-0"
    maximum_gap = fleet["cells"][0]["maximum_gap"]
    assert maximum_gap["duration_s"] == pytest.approx(4.0)
    assert maximum_gap["before"]["member_id"] == "a"
    assert maximum_gap["before"]["observation_id"] == "a-0.0"
    assert maximum_gap["after"]["member_id"] == "b"
    assert maximum_gap["after"]["observation_id"] == "b-4.0"
    assert maximum_gap["kind"] == "verified"


def test_unknown_evidence_produces_trivalent_bounds():
    result = score_fleet(
        [_member("a", [], unknown=({"start_s": 0.0, "end_s": 24.0, "reason": "unmeasured"},))],
        window_s=6.0,
        required_fraction=1.0,
    )
    assert result["status"] == "unresolved"
    assert result["lower_fraction"] == pytest.approx(0.0)
    assert result["upper_fraction"] == pytest.approx(1.0)
    assert result["cells"][0]["status"] == "unresolved"
    assert result["cells"][0]["unknown_witnesses"][0]["reason"] == "unmeasured"
    assert result["worst_gap_s"] == pytest.approx(24.0)
    assert result["worst_gap_is_observed_side_bound"] is True
    maximum_gap = result["cells"][0]["maximum_gap"]
    assert maximum_gap["before"]["kind"] == "run_start"
    assert maximum_gap["after"]["kind"] == "run_end"
    assert maximum_gap["unknown_intersects"] is True
    assert maximum_gap["kind"] == "observed_side_bound"


def test_legacy_support_interval_without_completion_ledger_cannot_prove_service():
    member = _member("a", [], end=24.0)
    member["cells"][0]["qualified"] = [
        {"start_s": 0.0, "end_s": 24.0, "completion_s": 24.0, "completion_event": False, "status": "qualifying"}
    ]
    result = score_fleet([member], window_s=6.0, required_fraction=1.0)
    assert result["status"] == "unresolved"
    assert result["lower_fraction"] == pytest.approx(0.0)
    assert result["upper_fraction"] == pytest.approx(1.0)
    assert result["cells"][0]["qualified_witnesses"] == []
    assert result["cells"][0]["maximum_gap"]["kind"] == "observed_side_bound"


def test_quality_product_legacy_merged_interval_is_unknown_without_completion_event(tmp_path):
    product = tmp_path / "legacy-quality"
    write_quality_product(
        product,
        {
            "analysis_id": "legacy-support",
            "source_run_id": "legacy-run",
            "initial_jd_utc": 2_460_000.5,
            "time_start_s": 0.0,
            "time_end_s": 24.0,
            "view_kind": "collection_opportunities",
            "grid": {"kind": "literal", "cell_area_km2": 1.0},
            "request": {"view_kind": "collection_opportunities", "thresholds": {"coarser_axis_m": 1.0}},
        },
        [
            {
                "cell_index": 0,
                "latitude_deg": 10.0,
                "longitude_deg": 20.0,
                "result": {
                    "status": "complete",
                    "completeness_disposition": "complete",
                    # This is the legacy merged support range.  It has a
                    # misleading end, but no certified completion ledger.
                    "qualifying_intervals": [{"start_s": 0.0, "end_s": 24.0, "evidence": {"observation_id": "merged"}}],
                    "completion_events": [],
                },
            }
        ],
    )
    member = load_member(product, member_id="legacy")
    assert member["cells"][0]["qualified"][0]["completion_event"] is False
    result = score_fleet([member], window_s=6.0, required_fraction=1.0)
    assert result["status"] == "unresolved"
    assert result["lower_fraction"] == pytest.approx(0.0)
    assert result["upper_fraction"] == pytest.approx(1.0)


def test_quality_product_explicit_completion_events_prove_service(tmp_path):
    product = tmp_path / "event-quality"
    events = [
        {
            "start_s": value,
            "end_s": value,
            "completion_s": value,
            "completion_source": "native_candidate",
            "observation_id": f"event-{value:g}",
            "witness_id": f"event-{value:g}",
            "metrics": {"coarser_axis_m": 0.5},
        }
        for value in (0.0, 8.0, 16.0, 24.0)
    ]
    write_quality_product(
        product,
        {
            "analysis_id": "event-support",
            "source_run_id": "event-run",
            "initial_jd_utc": 2_460_000.5,
            "time_start_s": 0.0,
            "time_end_s": 24.0,
            "view_kind": "collection_opportunities",
            "grid": {"kind": "literal", "cell_area_km2": 1.0},
            "request": {"view_kind": "collection_opportunities", "thresholds": {"coarser_axis_m": 1.0}},
        },
        [
            {
                "cell_index": 0,
                "latitude_deg": 10.0,
                "longitude_deg": 20.0,
                "result": {
                    "status": "complete",
                    "completeness_disposition": "complete",
                    "qualifying_intervals": [{"start_s": 0.0, "end_s": 24.0}],
                    "completion_events": events,
                },
            }
        ],
    )
    member = load_member(product, member_id="eventful")
    assert len(member["cells"][0]["completion_events"]) == 4
    result = score_fleet([member], window_s=8.0, required_fraction=1.0)
    assert result["status"] == "pass"
    assert result["worst_gap_s"] == pytest.approx(8.0)


def test_same_cells_and_every_window_have_distinct_aggregation():
    cells = [
        {"id": "a", "latitude_deg": 0.0, "longitude_deg": 0.0, "weight": 1.0, "qualified": [], "unknown": []},
        {"id": "b", "latitude_deg": 1.0, "longitude_deg": 1.0, "weight": 1.0, "qualified": [], "unknown": []},
    ]
    member = _member("m", [0.0, 6.0, 12.0], end=12.0)
    member["cells"] = [
        {**cells[0], "qualified": [{"start_s": 0.0, "end_s": 0.0}, {"start_s": 6.0, "end_s": 6.0}, {"start_s": 12.0, "end_s": 12.0}]},
        {**cells[1], "qualified": [{"start_s": 3.0, "end_s": 3.0}]},
    ]
    same = score_fleet([member], window_s=6.0, required_fraction=0.75, selector="same_cells")
    changing = score_fleet([member], window_s=6.0, required_fraction=0.5, selector="every_window")
    assert same["status"] == "fail"
    assert changing["status"] == "pass"
    assert changing["lower_fraction"] == pytest.approx(0.5)
    assert len(changing["windows"]) >= 1


def test_run_edges_and_short_horizon_are_explicitly_unresolved():
    edge = score_fleet([_member("a", [], start=5.0, end=20.0, unknown=({"start_s": 5.0, "end_s": 20.0},))], window_s=6.0, required_fraction=1.0)
    assert edge["status"] == "unresolved"
    assert edge["run_edges"] == [{"member_id": "a", "start_s": 5.0, "end_s": 20.0}]
    short = score_fleet([_member("a", [0.0], end=4.0)], window_s=6.0, required_fraction=1.0)
    assert short["status"] == "unresolved"
    assert short["reason"] == "horizon_shorter_than_window"


def test_point_and_map_entry_points_share_score():
    member = _member("a", [0.0, 6.0, 12.0, 18.0, 24.0])
    full = score_fleet_map([member], window_s=6.0, required_fraction=1.0)
    point = score_fleet_point([member], latitude_deg=10.0, longitude_deg=20.0, window_s=6.0)
    assert point["query"]["selected_cell_id"] == "cell-0"
    assert point["lower_fraction"] == pytest.approx(full["lower_fraction"])
    assert point["cells"][0]["id"] == "cell-0"
    assert full["grid"] == {"kind": "test", "order": 1}


@pytest.mark.parametrize("selected", list(itertools.chain.from_iterable(itertools.combinations(range(0, 13), size) for size in range(1, 4))))
def test_event_gap_oracle_matches_known_cell_bound(selected):
    completions = [float(value * 2) for value in selected]
    result = score_fleet([_member("a", completions)], window_s=4.0, required_fraction=1.0)
    expected = _reference_pass(completions, 0.0, 24.0, 4.0)
    assert result["cells"][0]["lower_pass"] is expected


def test_validation_rejects_epoch_and_grid_mismatches():
    one = _member("a", [0.0, 6.0, 12.0, 18.0, 24.0])
    two = _member("b", [0.0, 6.0, 12.0, 18.0, 24.0])
    two["epoch"] += 1.0
    with pytest.raises(FleetScoreError, match="same absolute epoch"):
        score_fleet([one, two], window_s=6.0, required_fraction=1.0)
    two["epoch"] = one["epoch"]
    two["cells"][0]["weight"] = 2.0
    with pytest.raises(FleetScoreError, match="differs between fleet members"):
        score_fleet([one, two], window_s=6.0, required_fraction=1.0)


def test_one_ulp_temporal_gap_is_not_padded_into_a_pass():
    endpoint = math.nextafter(12.0, math.inf)
    member = _member("a", [0.0, 6.0, endpoint], end=endpoint)
    result = score_fleet([member], window_s=6.0, required_fraction=1.0)
    assert result["status"] == "fail"
    assert result["cells"][0]["status"] == "fail"
    assert result["worst_gap_s"] > 6.0


def test_healpix_point_query_uses_wgs84_nested_index_at_poles_and_dateline():
    indices = sorted({int(wgs84_points_to_healpix_nested(1, lat, lon)) for lat, lon in ((90.0, 0.0), (-90.0, 0.0), (0.0, 180.0), (0.0, -180.0))})
    member = _member("a", [0.0, 10.0], end=10.0)
    member["grid"] = {"kind": "healpix", "order": 1}
    member["cells"] = [
        {
            "id": str(index),
            "cell_index": index,
            "latitude_deg": None,
            "longitude_deg": None,
            "weight": 1.0,
            "qualified": [{"start_s": 0.0, "end_s": 0.0}, {"start_s": 10.0, "end_s": 10.0}],
            "unknown": [],
        }
        for index in indices
    ]
    for latitude, longitude in ((90.0, 0.0), (-90.0, 0.0), (0.0, 180.0), (0.0, -180.0)):
        result = score_fleet_point([member], latitude_deg=latitude, longitude_deg=longitude, window_s=10.0)
        expected = int(wgs84_points_to_healpix_nested(1, latitude, longitude))
        assert result["query"]["requested_cell_index"] == expected
        assert result["query"]["selected_cell_id"] == str(expected)
        assert result["status"] == "pass"


def test_literal_point_absence_is_reported_without_nearest_substitution():
    member = _member("a", [0.0, 10.0], end=10.0)
    result = score_fleet_point([member], latitude_deg=0.1, longitude_deg=0.1, window_s=10.0)
    assert result["status"] == "point_not_found"
    assert result["reason"] == "point_not_found"
    assert result["cells"] == []


def test_weighted_sweep_cancellation_matches_fraction_oracle_at_exact_threshold():
    member = _member("weighted", [0.0, 6.0, 12.0], end=12.0)
    weights = [0.1 + (index % 5) * 0.2 for index in range(20)]
    member["cells"] = [
        {
            "id": f"cell-{index}",
            "latitude_deg": None,
            "longitude_deg": None,
            "weight": weight,
            "qualified": [{"start_s": 0.0, "end_s": 0.0}, {"start_s": 6.0, "end_s": 6.0}, {"start_s": 12.0, "end_s": 12.0}],
            "unknown": [],
        }
        for index, weight in enumerate(weights)
    ]
    all_cells = score_fleet([member], window_s=6.0, required_fraction=1.0, selector="every_window")
    assert all_cells["status"] == "pass"
    assert all_cells["lower_fraction"] == pytest.approx(1.0)
    assert all("area_ratio" in row for row in all_cells["windows"])

    # Remove one cell's middle completion.  The exact lower bound is 19/20
    # when equal weights are used, and remains stable across repeated sweep
    # add/remove cancellation at shared endpoints.
    equal = dict(member)
    equal["cells"] = [dict(cell, weight=1.0) for cell in member["cells"]]
    equal["cells"][-1] = dict(equal["cells"][-1], qualified=[{"start_s": 0.0, "end_s": 0.0}, {"start_s": 12.0, "end_s": 12.0}])
    threshold = float(Fraction(19, 20))
    result = score_fleet([equal], window_s=6.0, required_fraction=threshold, selector="every_window")
    assert result["status"] == "pass"
    assert Fraction(result["lower_fraction"]).limit_denominator(100) == Fraction(19, 20)
    assert status_for_area_ratio(result["area_ratio"], threshold) == "pass"
    same = score_fleet([equal], window_s=6.0, required_fraction=1.0, selector="same_cells")
    assert same["status"] == "fail"
