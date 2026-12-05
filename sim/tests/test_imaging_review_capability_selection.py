"""Review selections over the shared EO/SAR imaging capability."""

from __future__ import annotations

from pathlib import Path

import pytest

from sim.imaging.query import best_point_resolution
from sim.imaging.store import write_imaging_product
from sim.review.imaging import query_imaging_map


def _collection_product(tmp_path: Path) -> Path:
    root = tmp_path / "collection-product"
    write_imaging_product(
        root,
        analysis={
            "analysis_id": "collection-analysis",
            "source_run_id": "run",
            "model_version": "test",
            "request": {
                "view_kind": "collection_opportunities",
                "payload": {"mode": "spotlight"},
            },
            "time_start_s": 0.0,
            "time_end_s": 20.0,
        },
        collections=[{
            "collection_id": "opportunity",
            "spacecraft_id": "sat",
            "payload_id": "sar",
            "mode": "spotlight",
            "view_kind": "collection_opportunities",
            "start_s": 4.0,
            "end_s": 8.0,
        }],
        point_observations=[{
            "observation_id": "point-opportunity",
            "acquisition_id": "opportunity",
            "spacecraft_id": "sat",
            "payload_id": "sar",
            "mode": "spotlight",
            "view_kind": "collection_opportunities",
            "point_lat_deg": 10.0,
            "point_lon_deg": 20.0,
            "start_s": 4.0,
            "end_s": 8.0,
            "resolution_axis_1_m": 1.0,
            "resolution_axis_2_m": 2.0,
            "snr_db": 12.0,
        }],
        cell_observations=[{
            "cell_index": 0,
            "collection_id": "opportunity",
            "view_kind": "collection_opportunities",
            "start_s": 4.0,
            "end_s": 8.0,
            "point_lat_deg": 0.0,
            "point_lon_deg": 0.0,
            "metrics": {"ground_range_m": 1.0, "snr_db": 12.0},
            "disposition": "qualifying",
        }],
        metadata={
            "initial_jd_utc": 2441318.5,
            "grid": {"order": 0},
            "opportunity_epoch_s": 5.0,
            "evaluated_points": [{"latitude_deg": 10.0, "longitude_deg": 20.0}],
        },
    )
    return root


def test_point_review_infers_bound_collection_opportunity_view(tmp_path: Path) -> None:
    product = _collection_product(tmp_path)
    result = best_point_resolution(
        product,
        {
            "latitude_deg": 10.0,
            "longitude_deg": 20.0,
            "time_utc": "1972-01-02T00:00:05Z",
        },
    )

    assert result["status"] == "available"
    assert result["request"]["view_kind"] == "collection_opportunities"
    assert result["winner"]["observation_id"] == "point-opportunity"
    assert result["search"]["time_basis"] == "utc"


def test_map_review_infers_bound_view_and_accepts_iso_utc_without_selector(tmp_path: Path) -> None:
    product = _collection_product(tmp_path)
    result = query_imaging_map(
        product,
        {
            "metric": "ground_range_m",
            "time_utc": "1972-01-02T00:00:05Z",
        },
    )

    assert result["status"] == "completed"
    assert result["request"]["view_kind"] == "collection_opportunities"
    assert result["summary"]["qualifying_cell_count"] == 1
    assert result["grid"]["best_metric"] == [1.0]


def test_map_review_accepts_a_single_allowed_mode_string(tmp_path: Path) -> None:
    product = _collection_product(tmp_path)
    result = query_imaging_map(
        product,
        {"metric": "ground_range_m", "allowed_modes": "spotlight"},
    )
    assert result["summary"]["qualifying_cell_count"] == 1


def test_map_iso_utc_uses_point_half_open_end_semantics(tmp_path: Path) -> None:
    product = _collection_product(tmp_path)
    inside = query_imaging_map(
        product,
        {"metric": "ground_range_m", "time_utc": "1972-01-02T00:00:07.999999Z"},
    )
    at_end = query_imaging_map(
        product,
        {"metric": "ground_range_m", "time_utc": "1972-01-02T00:00:08Z"},
    )

    assert inside["summary"]["qualifying_cell_count"] == 1
    assert at_end["summary"]["qualifying_cell_count"] == 0
    assert inside["summary"]["time_basis"] == at_end["summary"]["time_basis"] == "utc"


def test_map_completed_by_supports_elapsed_iso_and_julian_utc_selectors(tmp_path: Path) -> None:
    product = _collection_product(tmp_path)
    elapsed = query_imaging_map(
        product,
        {"metric": "ground_range_m", "time_selector": "completed_by", "completed_by_s": 8.0},
    )
    iso = query_imaging_map(
        product,
        {
            "metric": "ground_range_m",
            "time_selector": "completed_by",
            "completed_by_utc": "1972-01-02T00:00:08Z",
        },
    )
    julian = query_imaging_map(
        product,
        {
            "metric": "ground_range_m",
            "time_selector": "completed_by",
            "completed_by_jd_utc": 2441318.5 + 8.0 / 86400.0,
        },
    )
    assert elapsed["summary"]["qualifying_cell_count"] == 1
    assert iso["summary"]["qualifying_cell_count"] == 1
    assert julian["summary"]["qualifying_cell_count"] == 1
    assert iso["summary"]["time_basis"] == julian["summary"]["time_basis"] == "utc"


def test_map_rejects_time_fields_that_conflict_with_explicit_selector() -> None:
    from sim.review.imaging import validate_imaging_map_request

    with pytest.raises(ValueError, match="whole_run map selection cannot include"):
        validate_imaging_map_request({"time_selector": "whole_run", "time_s": 10.0})
    with pytest.raises(ValueError, match="range map selection cannot include"):
        validate_imaging_map_request(
            {"time_selector": "range", "time_s": 10.0, "from_s": 0.0, "to_s": 20.0}
        )


def test_point_review_does_not_report_negative_evidence_outside_bound_epoch(tmp_path: Path) -> None:
    product = _collection_product(tmp_path)
    result = best_point_resolution(
        product,
        {
            "latitude_deg": 10.0,
            "longitude_deg": 20.0,
            "time_selector": "at_time",
            "time_s": 15.0,
        },
    )

    assert result["status"] == "unavailable"
    assert result["disposition"] == "opportunity_epoch_outside_product"
    assert result["bound_opportunity_epoch_s"] == 5.0
    assert result["blocker"]["code"] == "opportunity_epoch_outside_product"


def test_utc_map_selection_fails_closed_for_legacy_unsupported_epoch(tmp_path: Path) -> None:
    # Preserve the immutable supported product and create a tiny legacy
    # product below to exercise the review boundary's provenance decision.
    legacy = tmp_path / "legacy-product"
    write_imaging_product(
        legacy,
        analysis={
            "analysis_id": "legacy-analysis",
            "source_run_id": "run",
            "model_version": "test",
            "request": {"view_kind": "collection_opportunities"},
            "time_start_s": 0.0,
            "time_end_s": 20.0,
        },
        cell_observations=[{
            "cell_index": 0,
            "view_kind": "collection_opportunities",
            "start_s": 4.0,
            "end_s": 8.0,
            "point_lat_deg": 0.0,
            "point_lon_deg": 0.0,
            "metrics": {"ground_range_m": 1.0},
        }],
        metadata={"initial_jd_utc": 2400000.5, "grid": {"order": 0}},
    )

    try:
        query_imaging_map(legacy, {"metric": "ground_range_m", "time_utc": "1972-01-02T00:00:05Z"})
    except ValueError as exc:
        assert "supported absolute initial UTC provenance" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("unsupported legacy UTC provenance was accepted")


def test_mixed_elapsed_and_iso_time_sources_are_rejected(tmp_path: Path) -> None:
    product = _collection_product(tmp_path)
    with pytest.raises(ValueError, match="one at-time source"):
        query_imaging_map(
            product,
            {
                "metric": "ground_range_m",
                "time_utc": "1972-01-02T00:00:05Z",
                "time_s": 5.0,
            },
        )
    with pytest.raises(ValueError, match="either elapsed or UTC bounds"):
        best_point_resolution(
            product,
            {
                "latitude_deg": 10.0,
                "longitude_deg": 20.0,
                "from_utc": "1972-01-02T00:00:04Z",
                "from_s": 4.0,
                "to_s": 8.0,
            },
        )
