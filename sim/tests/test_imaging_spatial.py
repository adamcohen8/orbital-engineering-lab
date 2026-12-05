from __future__ import annotations

import numpy as np
import pytest

import sim.imaging.spatial as spatial
from sim.analysis.healpix import cached_healpix_wgs84_centers, healpix_npix
from sim.imaging.spatial import (
    GeoreferencedSurfaceScene,
    SpatialBounds,
    SpatialGridConfig,
    SpatialResourceError,
    UniformSurfaceScene,
    build_candidate_index,
    estimate_grid_resources,
    iter_grid_points,
    materialize_healpix_grid,
    sample_scene,
    select_cell_indices,
)


def test_explicit_sparse_high_order_grid_does_not_materialize_global_grid() -> None:
    config = SpatialGridConfig(order=20, cell_indices=(0, 1, 10_000_000), max_cells=8)
    grid = materialize_healpix_grid(config)
    assert grid.size == 3
    assert grid.provenance["cell_count"] == 3
    assert grid.provenance["grid_id"].startswith("healpix_nest")
    assert grid.cell_area_km2 < 1.0


def test_regional_bounds_select_centers_and_antimeridian() -> None:
    config = SpatialGridConfig(
        order=4,
        bounds=SpatialBounds(10.0, 20.0, 170.0, -170.0),
        max_cells=500,
    )
    indices = select_cell_indices(config)
    assert indices.ndim == 1
    assert indices.size > 0
    grid = materialize_healpix_grid(config)
    assert np.all(grid.latitude_deg >= 10.0)
    assert np.all(grid.latitude_deg <= 20.0)
    assert np.all((grid.longitude_deg >= 170.0) | (grid.longitude_deg <= -170.0))


def test_regional_pruning_keeps_wide_antimeridian_interval() -> None:
    # The interval [−48°, 180°] U [−180°, −51°] includes the order-one
    # center at (19.55°, 135°).  A Manhattan angular bound exceeds π for its
    # order-zero parent and used to prune that parent incorrectly.
    bounds = SpatialBounds(10.032389925015593, 21.487197106385608, -48.293332211394954, -51.74397511215852)
    config = SpatialGridConfig(order=1, bounds=bounds, max_cells=100)
    centers = cached_healpix_wgs84_centers(1, np.arange(48, dtype=np.int64))
    expected = np.flatnonzero(bounds.contains(
        np.degrees(centers.geodetic_latitude_rad), np.degrees(centers.longitude_rad)
    ))
    assert np.array_equal(select_cell_indices(config), expected)
    assert spatial._bound_distance_to_region(19.552022266396005, 135.0, bounds) <= np.pi


def test_bounds_treat_positive_and_negative_180_as_the_same_meridian() -> None:
    eastern_edge = SpatialBounds(-1.0, 1.0, 170.0, 180.0)
    assert eastern_edge.contains(0.0, 180.0) is True
    assert eastern_edge.contains(0.0, -180.0) is True

    meridian = SpatialBounds(-1.0, 1.0, 180.0, 180.0)
    assert meridian.contains(0.0, 180.0) is True
    assert meridian.contains(0.0, -180.0) is True


def test_full_high_order_grid_requires_streaming_or_explicit_selection() -> None:
    with pytest.raises(SpatialResourceError):
        select_cell_indices(SpatialGridConfig(order=10, max_cells=1000))
    config = SpatialGridConfig(order=10, max_cells=1000, allow_full=True, chunk_size=31)
    first = next(iter(config and __import__("sim.imaging.spatial", fromlist=["iter_healpix_grid"]).iter_healpix_grid(config)))
    assert first.size == 31
    assert first.cell_index[0] == 0
    estimate = estimate_grid_resources(config)
    assert estimate.full_materialization is True
    assert estimate.peak_bytes < 100_000


def test_grid_points_adapter_is_sorted_and_bounded() -> None:
    config = SpatialGridConfig(order=2, cell_indices=(1, 7, 11), chunk_size=2)
    points = list(iter_grid_points(config))
    assert [point[0] for point in points] == [1, 7, 11]
    assert all(-90.0 <= point[1] <= 90.0 and -180.0 <= point[2] <= 180.0 for point in points)


def test_candidate_index_queries_literal_point_and_half_open_time() -> None:
    index = build_candidate_index([
        {"id": "a", "lat_deg": 40.0, "lon_deg": -105.0, "start_s": 0.0, "end_s": 8.0},
        {"id": "b", "lat_deg": 40.1, "lon_deg": -105.0, "start_s": 8.0, "end_s": 12.0},
    ])
    assert [item.candidate_id for item in index.query(latitude_deg=40.0, longitude_deg=-105.0, at_time_s=0.0)] == ["a"]
    assert index.query(latitude_deg=40.0, longitude_deg=-105.0, at_time_s=8.0) == ()
    assert [item.candidate_id for item in index.query(latitude_deg=40.05, longitude_deg=-105.0, margin_deg=0.1)] == ["a", "b"]
    assert index.provenance["records_sha256"]


def test_uniform_scene_and_missing_scene_are_explicit() -> None:
    uniform = UniformSurfaceScene(-15.0, clutter_sigma0_db=-20.0)
    assert sample_scene(uniform, 40.0, -105.0) == {
        "sigma0_db": -15.0, "clutter_sigma0_db": -20.0, "available": True, "reason": None,
    }
    missing = sample_scene(None, 40.0, -105.0)
    assert missing["available"] is False
    assert missing["reason"] == "scene_not_supplied"


def test_georeferenced_scene_bilinear_interpolation_and_missing_cells() -> None:
    scene = GeoreferencedSurfaceScene(
        latitudes_deg=(0.0, 1.0), longitudes_deg=(10.0, 11.0),
        sigma0_db=np.array([[-20.0, -18.0], [-16.0, -14.0]]),
        clutter_sigma0_db=np.array([[-30.0, -28.0], [-26.0, -24.0]]),
    )
    result = scene.sample(0.5, 10.5)
    assert result.available is True
    assert result.sigma0_db == pytest.approx(10.0 * np.log10(np.mean(10.0 ** (np.array([-20.0, -18.0, -16.0, -14.0]) / 10.0))))
    assert result.clutter_sigma0_db == pytest.approx(10.0 * np.log10(np.mean(10.0 ** (np.array([-30.0, -28.0, -26.0, -24.0]) / 10.0))))
    assert scene.provenance["radiometry_interpolation"] == "bilinear_linear_power_db10"
    missing = scene.sample(2.0, 10.5)
    assert missing.available is False
    assert missing.reason == "scene_missing_or_outside_domain"


def test_georeferenced_scene_ignores_zero_weight_mask_and_records_masked_clutter() -> None:
    scene = GeoreferencedSurfaceScene(
        latitudes_deg=(0.0, 1.0), longitudes_deg=(10.0, 11.0),
        sigma0_db=np.array([[-20.0, np.nan], [-16.0, -14.0]]),
        clutter_sigma0_db=np.array([[-30.0, np.nan], [-26.0, -24.0]]),
    )
    corner = scene.sample(0.0, 10.0)
    assert corner.available is True
    assert corner.sigma0_db == pytest.approx(-20.0)
    assert corner.clutter_sigma0_db == pytest.approx(-30.0)
    edge = scene.sample(0.5, 10.0)
    assert edge.available is True
    assert edge.sigma0_db == pytest.approx(10.0 * np.log10(np.mean(10.0 ** (np.array([-20.0, -16.0]) / 10.0))))
    assert edge.reason is None

    masked_background = GeoreferencedSurfaceScene(
        latitudes_deg=(0.0, 1.0), longitudes_deg=(10.0, 11.0),
        sigma0_db=np.array([[-20.0, -18.0], [-16.0, -14.0]]),
        clutter_sigma0_db=np.full((2, 2), np.nan),
    ).sample(0.5, 10.5)
    assert masked_background.available is True
    assert masked_background.sigma0_db is not None
    assert masked_background.clutter_sigma0_db is None
    assert masked_background.reason == "clutter_masked"


def test_resource_estimate_uses_streaming_peak_not_global_bytes() -> None:
    config = SpatialGridConfig(order=8, cell_indices=(1, 2), chunk_size=1)
    estimate = estimate_grid_resources(config)
    assert estimate.selected_cells == 2
    assert estimate.peak_bytes < 10_000
    assert estimate.total_cells == healpix_npix(8)
