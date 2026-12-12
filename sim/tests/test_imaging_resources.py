from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sim.imaging.api import validate_imaging_request
from sim.imaging.resources import ImagingResourceError, estimate_imaging_work

ROOT = Path(__file__).resolve().parents[2]


def _request() -> dict:
    return json.loads((ROOT / "examples/imaging/coastal_eo_request.json").read_text(encoding="utf-8"))


def test_literal_point_validation_rejects_bad_coordinates_before_model_access() -> None:
    request = _request()
    request.pop("grid")
    request["points"] = [{"latitude_deg": True, "longitude_deg": 0.0}]
    with pytest.raises(ValueError, match=r"points\[0\].*latitude_deg"):
        validate_imaging_request(request)

    request["points"] = [{"latitude_deg": 91.0, "longitude_deg": 0.0}]
    with pytest.raises(ValueError, match=r"points\[0\]"):
        validate_imaging_request(request)


def test_unbounded_global_grid_is_rejected_without_iterating_centers(monkeypatch) -> None:
    request = _request()
    request["grid"] = {"order": 10, "allow_full": True, "chunk_size": 32}
    import sim.imaging.spatial as spatial

    monkeypatch.setattr(spatial, "select_cell_indices", lambda *_args, **_kwargs: pytest.fail("global grid iterated"))
    with pytest.raises(ImagingResourceError, match="max_points"):
        validate_imaging_request(request)


def test_regional_grid_structural_validation_does_not_walk_tree(monkeypatch) -> None:
    request = _request()
    request["grid"] = {
        "order": 20,
        "bounds": {"latitude_min_deg": 40.0, "latitude_max_deg": 41.0,
                    "longitude_min_deg": -106.0, "longitude_max_deg": -105.0},
        "max_cells": 1_000_000_000,
    }
    import sim.imaging.spatial as spatial

    monkeypatch.setattr(spatial, "estimate_grid_resources", lambda *_args, **_kwargs: pytest.fail("regional grid walked during validation"))
    validate_imaging_request(request)


def test_resource_receipt_counts_each_acquisition_window_and_segments() -> None:
    request = _request()
    request.pop("grid")
    request["points"] = [{"latitude_deg": 40.0, "longitude_deg": -105.0}]
    request["acquisitions"] = [
        {"acquisition_id": "a", "start_s": 0.0, "end_s": 2.0},
        {"acquisition_id": "b", "start_s": 8.0, "end_s": 10.0},
    ]
    request["segments"] = [
        {"name": "first", "start_s": 0.0, "end_s": 2.0},
        {"name": "second", "start_s": 8.0, "end_s": 10.0},
    ]
    receipt = estimate_imaging_work(request, np.arange(11, dtype=float))
    data = receipt.to_dict()
    assert data["point_count"] == 1
    assert data["acquisition_count"] == 2
    assert data["retained_history_epoch_count"] == 6
    assert data["discovery_epoch_count"] == 8
    assert data["candidate_evaluation_count"] == 8
    assert [window["history_epoch_count"] for window in data["windows"]] == [3, 3]


def test_segment_validation_rejects_overlap_and_unknown_fields() -> None:
    request = _request()
    request["segments"] = [
        {"start_s": 0.0, "end_s": 10.0},
        {"start_s": 9.0, "end_s": 12.0},
    ]
    with pytest.raises(ValueError, match="non-overlapping"):
        validate_imaging_request(request)
    request["segments"] = [{"start_s": 0.0, "end_s": 10.0, "unexpected": 1}]
    with pytest.raises(ValueError, match="Unknown segments"):
        validate_imaging_request(request)


def test_acquisition_cadence_and_local_segments_have_preflight_limits() -> None:
    request = _request()
    request.pop("grid")
    request["points"] = [{"latitude_deg": 0.0, "longitude_deg": 0.0}]
    request["acquisitions"] = [{"acquisition_id": "x", "start_s": 0.0, "end_s": 2.0, "cadence_s": 0.8}]
    # Two one-second retained spans each split in two, including the center.
    request["limits"] = {"max_discovery_epochs": 4}
    with pytest.raises(ImagingResourceError, match="max_discovery_epochs"):
        estimate_imaging_work(request, [0.0, 1.0, 2.0])
    request["acquisitions"][0]["segments"] = [{"start_s": 0., "end_s": 1.}, {"start_s": 1., "end_s": 2.}]
    request["limits"] = {"max_segments": 1}
    with pytest.raises(ImagingResourceError, match="max_segments"):
        estimate_imaging_work(request, [0.0, 1.0, 2.0])


def test_pushbroom_work_estimate_includes_retained_line_timing_arrays() -> None:
    request = {
        "points": [{"latitude_deg": 0., "longitude_deg": 0.}],
        "payload": {"mode": "pushbroom", "line_count": 1000, "line_period_s": 0.001},
        "acquisitions": [{"acquisition_id": "x", "start_s": 0., "end_s": 1.}],
        "limits": {"max_estimated_bytes": 1_000_000},
    }
    with pytest.raises(ImagingResourceError, match="max_estimated_bytes"):
        estimate_imaging_work(request, [0.0, 1.0])
    request["acquisitions"][0]["line_index"] = 20
    assert estimate_imaging_work(request, [0.0, 1.0]).estimated_bytes < 1_000_000


@pytest.mark.parametrize("key", ["sample_step_s", "step_s"])
def test_discovery_preflight_sees_cadence_alongside_sampling_tolerance(key) -> None:
    request = {
        "points": [{"latitude_deg": 0., "longitude_deg": 0.}],
        "acquisitions": [{"acquisition_id": "x", "start_s": 0., "end_s": 1.}],
        "sampling": {"transition_tolerance_s": 1.e-4},
        key: 0.01,
        "limits": {"max_discovery_epochs": 10},
    }
    with pytest.raises(ImagingResourceError, match="max_discovery_epochs"):
        estimate_imaging_work(request, [0., 1.])


def _native_broadside_request() -> dict:
    return {
        "analysis_id": "native-broadside",
        "object_id": "satellite",
        "payload_id": "sar",
        "view_kind": "collection_opportunities",
        "payload": {
            "mode": "stripmap",
            "wavelength_m": 0.031,
            "range_bandwidth_hz": 299.0e6,
            "minimum_aperture_duration_s": 0.12,
            "look_side": "either",
        },
        "pointing": {
            "mode": "independent_broadside",
            "minimum_incidence_rad": 0.5,
            "maximum_incidence_rad": 0.9,
        },
        "grid": {"order": 5, "allow_full": True},
        "discovery_cadence_s": 0.05,
    }


def test_native_independent_broadside_is_a_bounded_collection_request() -> None:
    request = _native_broadside_request()
    normalized = validate_imaging_request(request)
    assert normalized["view_kind"] == "collection_opportunities"
    assert normalized["pointing"]["mode"] == "independent_broadside"

    from sim.imaging.api import _grid_config

    _, grid = _grid_config(request["grid"], estimate=True, max_points=250_000)
    receipt = estimate_imaging_work(request, np.arange(5_678.0), grid=grid)
    assert receipt.point_count == 12_288
    # A 50 ms legacy discovery setting must not create a point-by-epoch
    # Cartesian estimate for the shared native crossing pass.
    assert receipt.discovery_epoch_count == 5_678
    assert receipt.shared_broadside_dot_sample_count == 5_678 * 12_288
    assert receipt.candidate_evaluation_count == 5_678 + 12_288 * 20
    assert receipt.estimated_bytes < 4_000_000_000


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        ({"view_kind": "simulated_acquisitions"}, "collection_opportunities"),
        ({"payload": {"mode": "spotlight"}}, "stripmap only"),
        ({"pointing": {"mode": "independent_broadside", "minimum_incidence_rad": 0.9, "maximum_incidence_rad": 0.5}}, "must exceed"),
        ({"pointing": {"mode": "independent_broadside", "minimum_incidence_rad": 0.5, "maximum_incidence_rad": 0.9, "look_side": "left"}}, "Unknown independent_broadside"),
    ],
)
def test_native_independent_broadside_rejects_ambiguous_requests(edit, message) -> None:
    request = _native_broadside_request()
    for key, value in edit.items():
        request[key] = value
    if "payload" in edit:
        request["payload"] = {**_native_broadside_request()["payload"], **value}
    if request["view_kind"] == "simulated_acquisitions":
        request["acquisitions"] = [{"acquisition_id": "fixed", "start_s": 0.0, "end_s": 10.0}]
    with pytest.raises(ValueError, match=message):
        validate_imaging_request(request)


def test_native_independent_broadside_rejects_acquisition_pointing_override() -> None:
    request = _native_broadside_request()
    request["acquisitions"] = [{
        "acquisition_id": "override",
        "start_s": 0.0,
        "end_s": 10.0,
        "pointing": {"mode": "nadir"},
    }]
    with pytest.raises(ValueError, match="request-level"):
        validate_imaging_request(request)


def test_native_broadside_rejects_acquisition_spotlight_mode() -> None:
    request = _native_broadside_request()
    request["acquisitions"] = [{
        "acquisition_id": "spotlight",
        "start_s": 0.0,
        "end_s": 10.0,
        "mode": "spotlight",
    }]
    with pytest.raises(ValueError, match="stripmap acquisitions"):
        validate_imaging_request(request)


def test_normal_request_rejects_acquisition_independent_broadside() -> None:
    request = _native_broadside_request()
    request["pointing"] = {"mode": "nadir"}
    request["view_kind"] = "simulated_acquisitions"
    request["acquisitions"] = [{
        "acquisition_id": "mixed",
        "start_s": 0.0,
        "end_s": 10.0,
        "pointing": {"mode": "independent_broadside"},
    }]
    with pytest.raises(ValueError, match="request-level"):
        validate_imaging_request(request)


def test_native_broadside_preflight_rejects_excessive_shared_dot_work() -> None:
    request = _native_broadside_request()
    request["limits"] = {"max_broadside_dot_samples": 1_000}
    from sim.imaging.api import _grid_config

    _, grid = _grid_config(request["grid"], estimate=True, max_points=250_000)
    with pytest.raises(ImagingResourceError, match="max_broadside_dot_samples"):
        estimate_imaging_work(request, np.arange(5_678.0), grid=grid)


def test_native_broadside_preflight_accounts_for_fine_refinement_cadence() -> None:
    request = _native_broadside_request()
    request["discovery_cadence_s"] = 1.0e-6
    request["limits"] = {"max_candidate_evaluations": 10_000_000}
    from sim.imaging.api import _grid_config

    _, grid = _grid_config(request["grid"], estimate=True, max_points=250_000)
    with pytest.raises(ImagingResourceError, match="candidate evaluation estimate"):
        estimate_imaging_work(request, np.arange(5_678.0), grid=grid)
