from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim.analysis.healpix import cached_healpix_wgs84_centers
from sim.imaging.inspection import write_imaging_inspection
from sim.imaging.mapping import (
    ImagingMapConfig,
    ImagingPointObservation,
    _evaluated_grid_cell_index,
    _evaluated_grid_cell_indices,
    evaluate_imaging_map,
)
from sim.imaging.store import write_imaging_product
from sim.review.imaging import query_imaging_map


def _observation(identifier: str, *, disposition: str = "qualifying") -> ImagingPointObservation:
    return ImagingPointObservation(
        observation_id=identifier,
        acquisition_id=identifier,
        longitude_deg=-105.0,
        latitude_deg=40.0,
        start_s=1.0,
        end_s=2.0,
        metrics={"snr_db": 12.0},
        disposition=disposition,
        mode="stripmap",
    )


def test_access_is_a_native_binary_figure_of_merit() -> None:
    result = evaluate_imaging_map(
        (_observation("qualifying"), _observation("rejected", disposition="no_observation")),
        ImagingMapConfig("native-access", metric="access"),
    )

    assert result.config.metric_direction == "max"
    assert result.covered.tolist() == [True]
    assert result.best_metric.tolist() == [1.0]
    assert result.winner_observation_id == ("qualifying",)
    assert result.summary["qualifying_cell_count"] == 1


def test_access_does_not_require_a_quality_metric_column() -> None:
    result = evaluate_imaging_map(
        (_observation("qualifying"),),
        ImagingMapConfig("native-access", metric="access", include_empty_grid=False),
    )

    assert result.metric_values["access"].tolist() == [1.0]
    assert result.summary["metric"] == "access"


def test_product_access_promotes_complete_no_opportunity_to_zero_and_inspector_mask(tmp_path: Path) -> None:
    order = 1
    centers = cached_healpix_wgs84_centers(order, np.asarray([0, 1], dtype=np.int64))
    latitudes = np.rad2deg(centers.geodetic_latitude_rad)
    longitudes = np.rad2deg(centers.longitude_rad)
    product = tmp_path / "product"
    write_imaging_product(
        product,
        analysis={
            "analysis_id": "access-product",
            "source_run_id": "run",
            "model_version": "test",
            "request": {"view_kind": "collection_opportunities"},
            "time_start_s": 0.0,
            "time_end_s": 10.0,
        },
        collections=[
            {
                "collection_id": "pass-a",
                "spacecraft_id": "sat",
                "payload_id": "sar",
                "mode": "stripmap",
                "view_kind": "collection_opportunities",
                "start_s": 1.0,
                "end_s": 2.0,
            }
        ],
        cell_observations=[
            {
                "cell_index": 0,
                "collection_id": "pass-a",
                "view_kind": "collection_opportunities",
                "start_s": 1.0,
                "end_s": 2.0,
                "point_lat_deg": float(latitudes[0]),
                "point_lon_deg": float(longitudes[0]),
                "metrics": {"snr_db": 12.0},
                "disposition": "qualifying",
                "observation_id": "obs-a",
            }
        ],
        metadata={
            "grid": {"order": order},
            "evaluated_points": [
                {
                    "point_product_id": "point-a",
                    "latitude_deg": float(latitudes[0]),
                    "longitude_deg": float(longitudes[0]),
                    "point_height_km": 0.0,
                    "opportunity_search": {"status": "complete", "partial": False, "candidates": ["pass-a"]},
                },
                {
                    "point_product_id": "point-b",
                    "latitude_deg": float(latitudes[1]),
                    "longitude_deg": float(longitudes[1]),
                    "point_height_km": 0.0,
                    "opportunity_search": {"status": "no_opportunity", "partial": False, "candidates": []},
                },
                {
                    "point_product_id": "point-c",
                    "latitude_deg": float(cached_healpix_wgs84_centers(order, np.asarray([2], dtype=np.int64)).geodetic_latitude_rad[0] * 180.0 / np.pi),
                    "longitude_deg": float(cached_healpix_wgs84_centers(order, np.asarray([2], dtype=np.int64)).longitude_rad[0] * 180.0 / np.pi),
                    "point_height_km": 0.0,
                    "opportunity_search": {"status": "no_opportunity", "partial": True, "candidates": []},
                },
                {
                    "point_product_id": "point-d",
                    "latitude_deg": float(cached_healpix_wgs84_centers(order, np.asarray([3], dtype=np.int64)).geodetic_latitude_rad[0] * 180.0 / np.pi),
                    "longitude_deg": float(cached_healpix_wgs84_centers(order, np.asarray([3], dtype=np.int64)).longitude_rad[0] * 180.0 / np.pi),
                    "point_height_km": 0.0,
                    "opportunity_search": {"status": "unavailable", "partial": False},
                },
            ],
        },
    )

    result = query_imaging_map(
        str(product),
        {"metric": "access", "view_kind": "collection_opportunities", "order": order},
    )
    grid = result["grid"]
    zero_index = next(index for index, value in enumerate(grid["best_metric"]) if value == 0.0)
    assert result["summary"]["cell_status_counts"] == {
        "qualifying": 1,
        "no_qualifying_geometry": 1,
        "no_evidence": 2,
    }
    assert grid["cell_status"][zero_index] == "no_qualifying_geometry"
    assert sum(value is None for value in grid["best_metric"]) == 2

    inspection_path = tmp_path / "inspection.html"
    inspection = write_imaging_inspection(
        product,
        inspection_path,
        request={"metric": "access", "view_kind": "collection_opportunities"},
    )
    assert inspection["cell_count"] == 1
    embedded = inspection_path.read_text(encoding="utf-8").split(
        '<script id="oel-inspection-data" type="application/json">', 1
    )[1].split("</script>", 1)[0]
    payload = json.loads(embedded)
    assert payload["access_no_opportunity_count"] == 1
    assert len(payload["access_no_opportunity_mask_base64"]) > 0
    assert "data.opportunity_epoch_s == null ? null" in inspection_path.read_text(encoding="utf-8")
    assert "complete no-opportunity" in inspection_path.read_text(encoding="utf-8")


def test_literal_point_is_not_promoted_to_a_grid_center_access_cell() -> None:
    centers = cached_healpix_wgs84_centers(1, np.asarray([0], dtype=np.int64))
    latitude = float(np.rad2deg(centers.geodetic_latitude_rad[0])) + 1.0e-4
    longitude = float(np.rad2deg(centers.longitude_rad[0]))
    assert _evaluated_grid_cell_index(
        latitude, longitude, 0.0,
        {"opportunity_search": {"status": "no_opportunity", "partial": False, "candidates": []}},
        order=1,
    ) is None
    assert _evaluated_grid_cell_index(
        latitude, longitude, 0.0,
        {"cell_index": None, "opportunity_search": {"status": "no_opportunity"}},
        order=1,
    ) is None
    assert _evaluated_grid_cell_index(
        float(np.rad2deg(centers.geodetic_latitude_rad[0])),
        float(np.rad2deg(centers.longitude_rad[0])),
        0.0,
        {"cell_index": 0},
        order=1,
    ) == 0
    assert _evaluated_grid_cell_index(
        float(np.rad2deg(centers.geodetic_latitude_rad[0])),
        float(np.rad2deg(centers.longitude_rad[0])),
        1.0,
        {"cell_index": 0},
        order=1,
    ) is None


def test_batch_membership_matches_single_center_boundary_in_mixed_order():
    for order in (2, 10, 29):
        face_size = 4**order
        points = []
        expected = []
        for cell in (face_size - 1, 5 * face_size, 0, 8 * face_size, face_size - 1):
            center = cached_healpix_wgs84_centers(order, np.asarray([cell], dtype=np.int64))
            lat = float(np.rad2deg(center.geodetic_latitude_rad[0]))
            lon = float(np.rad2deg(center.longitude_rad[0]))
            boundary = lat - 1.0e-8 if lat > 0 else lat + 1.0e-8
            for latitude in (lat, boundary, np.nextafter(boundary, lat), np.nextafter(boundary, 0.0)):
                for evidence in ({"cell_index": cell}, {}):
                    points.append((latitude, lon + 360.0, 0.0, evidence))
                    expected.append(cell if abs(latitude - lat) <= 1.0e-8 else None)
            for bad_index in (None, False, "0", -1, 12 * face_size):
                points.append((lat, lon, 0.0, {"cell_index": bad_index}))
                expected.append(None)
        assert _evaluated_grid_cell_indices(points, order) == expected


def test_epoch_specific_access_zero_is_not_reused_at_a_different_time(tmp_path: Path) -> None:
    centers = cached_healpix_wgs84_centers(1, np.asarray([0], dtype=np.int64))
    latitude = float(np.rad2deg(centers.geodetic_latitude_rad[0]))
    longitude = float(np.rad2deg(centers.longitude_rad[0]))
    product = tmp_path / "epoch-product"
    write_imaging_product(
        product,
        analysis={
            "analysis_id": "epoch-access",
            "source_run_id": "run",
            "model_version": "test",
            "request": {"view_kind": "collection_opportunities", "opportunity_epoch_s": 5.0},
            "time_start_s": 0.0,
            "time_end_s": 10.0,
        },
        collections=[],
        cell_observations=[{
            "cell_index": 0,
            "collection_id": "pass-a",
            "view_kind": "collection_opportunities",
            "start_s": 4.0,
            "end_s": 6.0,
            "point_lat_deg": latitude,
            "point_lon_deg": longitude,
            "metrics": {"snr_db": 12.0},
            "disposition": "qualifying",
            "observation_id": "obs-a",
        }],
        metadata={
            "grid": {"order": 1},
            "opportunity_epoch_s": 5.0,
            "evaluated_points": [{
                "point_product_id": "point-a",
                "latitude_deg": latitude,
                "longitude_deg": longitude,
                "point_height_km": 0.0,
                "cell_index": 0,
                "opportunity_search": {"status": "no_opportunity", "partial": False, "candidates": []},
            }],
        },
    )
    at_epoch = query_imaging_map(str(product), {
        "metric": "access", "view_kind": "collection_opportunities", "order": 1,
        "time_selector": "at_time", "time_s": 5.0,
    })
    assert at_epoch["grid"]["best_metric"][0] == 1.0
    away = query_imaging_map(str(product), {
        "metric": "access", "view_kind": "collection_opportunities", "order": 1,
        "time_selector": "at_time", "time_s": 5.1,
    })
    # The stored aperture overlaps 5.1 s, so read-only review retains the same
    # row semantics as point queries even though the independent-target
    # center epoch was 5 s.  A time outside the stored aperture remains empty.
    assert away["grid"]["best_metric"][0] == 1.0
    outside = query_imaging_map(str(product), {
        "metric": "access", "view_kind": "collection_opportunities", "order": 1,
        "time_selector": "at_time", "time_s": 7.0,
    })
    assert outside["grid"]["best_metric"][0] is None
    assert outside["grid"]["cell_status"][0] == "no_evidence"
