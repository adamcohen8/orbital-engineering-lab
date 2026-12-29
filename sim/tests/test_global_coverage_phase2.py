from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sim.analysis.coverage_queries import (
    COVERAGE_QUERY_SCHEMA_VERSION,
    CoveragePointQuery,
    CoverageRegionMask,
    evaluate_coverage_queries,
    validate_global_coverage_product,
    write_coverage_query_artifacts,
)
from sim.analysis.global_coverage import (
    GlobalCoverageConfig,
    GlobalCoverageResult,
    evaluate_global_coverage,
    summarize_sampled_coverage_mask,
)
from sim.analysis.healpix import (
    WGS84_SURFACE_AREA_KM2,
    authalic_latitude_rad,
    geodetic_latitude_from_authalic_rad,
    healpix_nested_cell_indices,
    healpix_nested_centers_authalic,
    healpix_npix,
    healpix_wgs84_centers,
    wgs84_points_to_healpix_nested,
)
from sim.dynamics.orbit.frames import FrameContext, eci_to_ecef_rotation_context
from sim.utils.geodesy import WGS84_A_KM
from sim.utils.quaternion import dcm_to_quaternion_bn


def _synthetic_global_result() -> GlobalCoverageResult:
    order = 5
    cells = healpix_wgs84_centers(order)
    times = np.array([0.0, 1.0, 2.0, 4.0])
    mask = np.zeros((times.size, healpix_npix(order)), dtype=bool)
    mask[:, 10] = [False, True, True, False]
    mask[:, 20] = [True, True, False, True]
    metrics = summarize_sampled_coverage_mask(mask, times)
    covered_count = np.count_nonzero(mask, axis=1).astype(np.int64)
    config = GlobalCoverageConfig(
        analysis_id="phase2_synthetic",
        source_asset_id="spacecraft",
        state_provider_id="spacecraft.truth",
        attitude_source_kind="achieved",
        attitude_provider_id="spacecraft.attitude_truth",
        sensor_id="spacecraft.imager",
        order=order,
        half_angle_rad=0.2,
        quat_body_from_sensor=(1.0, 0.0, 0.0, 0.0),
    )
    return GlobalCoverageResult(
        config=config,
        frame_metadata={"frame": "synthetic"},
        times_s=times,
        covered_cell_count=covered_count,
        instantaneous_covered_fraction=covered_count.astype(float) / healpix_npix(order),
        cell_geodetic_latitude_deg=np.rad2deg(cells.geodetic_latitude_rad),
        cell_longitude_deg=np.rad2deg(cells.longitude_rad),
        cell_metrics=metrics,
        summary={
            "status": "complete",
            "domain_disposition": "global_earth",
            "analysis_id": "phase2_synthetic",
            "grid_identity": "healpix_nest_wgs84_authalic_v1",
            "order": order,
            "sample_count": int(times.size),
            "horizon_start_s": float(times[0]),
            "horizon_end_s": float(times[-1]),
        },
        resource_estimate={},
        input_evidence_sha256="0" * 64,
        interval_semantic_sha256="1" * 64,
    )


def _region(region_id: str, cells: tuple[int, ...]) -> CoverageRegionMask:
    return CoverageRegionMask(
        region_id=region_id,
        mask_version="2026-08-19.v1",
        provenance="unit-test-declared-mask",
        cell_indices=cells,
    )


def _point_at_cell(result: GlobalCoverageResult, cell_index: int, point_id: str) -> CoveragePointQuery:
    return CoveragePointQuery(
        point_id=point_id,
        longitude_deg=float(result.cell_longitude_deg[cell_index]),
        geodetic_latitude_deg=float(result.cell_geodetic_latitude_deg[cell_index]),
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_query_validation_accepts_fractional_cadence_dwell_roundoff_only(backend: str) -> None:
    source = _synthetic_global_result()
    times = 0.1 + 0.1 * np.arange(10)
    mask = np.zeros((times.size, healpix_npix(5)), dtype=bool)
    mask[1:7, 10] = True
    metrics = summarize_sampled_coverage_mask(mask, times, numeric_backend=backend)
    counts = np.count_nonzero(mask, axis=1)
    result = replace(
        source, times_s=times, cell_metrics=metrics, covered_cell_count=counts,
        instantaneous_covered_fraction=counts / mask.shape[1],
        summary=dict(source.summary, sample_count=times.size, horizon_start_s=times[0], horizon_end_s=times[-1]),
    )
    assert validate_global_coverage_product(result) == mask.shape[1]
    assert metrics.dwell_s[10] == pytest.approx(0.6)
    metrics.dwell_s[10] += 1.0e-10
    with pytest.raises(ValueError, match="dwell_s"):
        validate_global_coverage_product(result)


def test_query_batches_keep_sparse_order_and_boundary_evidence() -> None:
    source = _synthetic_global_result()
    times = np.cumsum(np.linspace(0.01, 0.19, 49))
    mask = np.zeros((times.size, healpix_npix(5)), dtype=bool)
    mask[::2, 3] = True
    mask[:, 4] = True
    mask[1::2, 5] = True
    mask[::2, 6] = True
    mask[-1, 8] = True
    metrics = summarize_sampled_coverage_mask(mask, times)
    counts = np.count_nonzero(mask, axis=1)
    sparse = metrics.intervals
    # Query validation accepts unsigned, non-native-width sparse vectors.
    sparse = replace(
        sparse,
        interval_offset=sparse.interval_offset.astype(np.uint32),
        cell_index=sparse.cell_index.astype(np.uint32),
        start_sample_index=sparse.start_sample_index.astype(np.uint32),
        end_sample_index_exclusive=sparse.end_sample_index_exclusive.astype(np.uint32),
    )
    result = replace(
        source, times_s=times, cell_metrics=replace(metrics, intervals=sparse),
        covered_cell_count=counts, instantaneous_covered_fraction=counts / mask.shape[1],
        summary=dict(source.summary, sample_count=times.size, horizon_start_s=times[0], horizon_end_s=times[-1]),
    )
    cells = (3, 5, 6, 7, 8)
    region = evaluate_coverage_queries(result, region_masks=[_region("subset", cells)]).regions[0]
    expected = summarize_sampled_coverage_mask(mask[:, cells], times, cell_indices=np.asarray(cells))
    for field in ("cell_index", "interval_offset", "start_sample_index", "end_sample_index_exclusive"):
        actual = getattr(region.cell_metrics.intervals, field)
        assert actual.dtype == np.dtype("<i8")
        np.testing.assert_array_equal(actual, getattr(expected.intervals, field))
        assert not np.shares_memory(actual, getattr(sparse, field))
    np.testing.assert_array_equal(region.covered_cell_count, np.count_nonzero(mask[:, cells], axis=1))
    np.testing.assert_array_equal(region.cell_metrics.dwell_s, expected.dwell_s)
    metrics.max_complete_revisit_gap_s[6] += 1.0e-6
    with pytest.raises(ValueError, match="max_complete_revisit_gap_s"):
        validate_global_coverage_product(result)
    # Within-cell touching remains invalid and is checked before derived metrics.
    sparse.start_sample_index[1] = sparse.end_sample_index_exclusive[0]
    with pytest.raises(ValueError, match="disjoint and maximal"):
        validate_global_coverage_product(result)


def test_query_with_no_covered_cells_has_empty_sparse_arrays() -> None:
    source = _synthetic_global_result()
    mask = np.zeros((source.times_s.size, healpix_npix(5)), dtype=bool)
    result = replace(
        source, cell_metrics=summarize_sampled_coverage_mask(mask, source.times_s),
        covered_cell_count=np.zeros(mask.shape[0], dtype=np.int64),
        instantaneous_covered_fraction=np.zeros(mask.shape[0]),
    )
    region = evaluate_coverage_queries(result, region_masks=[_region("empty", (1, 3))]).regions[0]
    np.testing.assert_array_equal(region.cell_metrics.intervals.interval_offset, [0])
    assert region.cell_metrics.intervals.start_sample_index.size == 0


def test_wgs84_cell_center_round_trip_and_periodic_longitude() -> None:
    for order in (0, 5):
        centers = healpix_wgs84_centers(order)
        mapped = wgs84_points_to_healpix_nested(
            order,
            np.rad2deg(centers.geodetic_latitude_rad),
            np.rad2deg(centers.longitude_rad),
        )
        np.testing.assert_array_equal(mapped, centers.cell_index)

    for order in (6, 7, 8):
        sampled_cells = np.unique(np.linspace(0, healpix_npix(order) - 1, 257, dtype=np.int64))
        centers = healpix_wgs84_centers(order, sampled_cells)
        mapped = wgs84_points_to_healpix_nested(
            order,
            np.rad2deg(centers.geodetic_latitude_rad),
            np.rad2deg(centers.longitude_rad),
        )
        np.testing.assert_array_equal(mapped, sampled_cells)

    antimeridian = wgs84_points_to_healpix_nested(5, [0.0, 0.0], [180.0, -180.0])
    np.testing.assert_array_equal(antimeridian, [6912, 6912])
    periodic = wgs84_points_to_healpix_nested(5, [20.0, -20.0], [725.0, -715.0])
    canonical = wgs84_points_to_healpix_nested(5, [20.0, -20.0], [5.0, 5.0])
    np.testing.assert_array_equal(periodic, canonical)
    poles = wgs84_points_to_healpix_nested(5, [90.0, -90.0], [0.0, 0.0])
    assert np.all((poles >= 0) & (poles < healpix_npix(5)))


def test_high_order_nested_identity_matches_frozen_astropy_healpix_vectors() -> None:
    # Generated independently with Astropy HEALPix rather than either OEL
    # forward/inverse implementation.
    reference = {
        5: {
            "pixels": [0, 1023, 4096, 10581, 12287],
            "lon": [0.7853981633974483, 0.7853981633974482, 0.0, 4.6878452877785195, 5.497787143782138],
            "lat": [0.020834840668648383, 1.5452801164374776, -0.7021142756051658, -0.7297276562269663, -0.020834840668648383],
            "mapped": [6912, 2816, 3754, 4864, 8447, 6741, 1023, 8192],
        },
        6: {
            "pixels": [0, 4095, 16384, 42325, 49151],
            "lon": [0.7853981633974483, 0.7853981633974482, 0.0, 4.700117134081604, 5.497787143782138],
            "lat": [0.01041685505597739, 1.5580384811972257, -0.7158380602251112, -0.7297276562269663, -0.01041685505597739],
            "mapped": [27648, 11264, 15018, 19456, 33791, 26965, 4095, 32768],
        },
        7: {
            "pixels": [0, 16383, 65536, 169301, 196607],
            "lon": [0.7853981633974482, 0.7853981633974483, 0.0, 4.706253057233147, 5.497787143782138],
            "lat": [0.005208356881134768, 1.564417436441463, -0.7227615888992984, -0.7297276562269663, -0.005208356881134768],
            "mapped": [110592, 45056, 60074, 77824, 135167, 107861, 16383, 131072],
        },
        8: {
            "pixels": [0, 65535, 262144, 677205, 786431],
            "lon": [0.7853981633974483, 0.7853981633974483, 0.0, 4.709321018808918, 5.497787143782138],
            "lat": [0.0026041696101148973, 1.5676068856737853, -0.726239235110326, -0.7297276562269663, -0.0026041696101148973],
            "mapped": [442368, 180224, 240298, 311296, 540671, 431445, 65535, 524288],
        },
    }
    point_lon_deg = np.array([-180.0, -135.0, -90.0, 0.0, 45.0, 179.999, 0.0, 45.0])
    point_authalic_lat_deg = np.array([0.0, 41.8103149, 41.8103149, 0.0, -41.8103149, 0.0, 89.9, -89.9])
    for order, values in reference.items():
        pixels = np.asarray(values["pixels"], dtype=np.int64)
        latitude, longitude = healpix_nested_centers_authalic(order, pixels)
        # The independently generated Astropy values and OEL's closed-form
        # centers can differ by a few binary64 ulps near the poles.
        np.testing.assert_allclose(latitude, values["lat"], rtol=0.0, atol=2.0e-14)
        np.testing.assert_allclose(
            np.mod(longitude, 2.0 * np.pi), values["lon"], rtol=0.0, atol=2.0e-14
        )
        mapped = healpix_nested_cell_indices(
            order, np.deg2rad(point_authalic_lat_deg), np.deg2rad(point_lon_deg)
        )
        np.testing.assert_array_equal(mapped, values["mapped"])


def test_order_29_polar_centers_remain_distinct_and_round_trip() -> None:
    """The conditioned polar formulas must retain the first high-order rings."""

    order = 29
    nside = 1 << order
    face_size = nside * nside
    pixels = face_size - np.arange(8, 0, -1, dtype=np.int64)
    authalic_latitude, longitude = healpix_nested_centers_authalic(order, pixels)

    # Pixel face 0, local index nside**2 - 1 is the first north polar ring.
    expected_colatitude = 2.0 * np.arcsin(1.0 / (np.sqrt(6.0) * nside))
    actual_colatitude = abs(float(np.pi / 2.0 - authalic_latitude[-1]))
    assert actual_colatitude == pytest.approx(expected_colatitude, abs=1.0e-16)
    assert np.unique(np.round(np.pi / 2.0 - authalic_latitude, decimals=16)).size >= 4

    np.testing.assert_array_equal(
        healpix_nested_cell_indices(order, authalic_latitude, longitude), pixels
    )
    geodetic_latitude = geodetic_latitude_from_authalic_rad(authalic_latitude)
    np.testing.assert_allclose(
        authalic_latitude_rad(geodetic_latitude), authalic_latitude, rtol=0.0, atol=1.0e-13
    )
    np.testing.assert_allclose(
        geodetic_latitude_from_authalic_rad(-authalic_latitude),
        -geodetic_latitude,
        rtol=0.0,
        atol=1.0e-15,
    )


@pytest.mark.parametrize(
    ("order", "expected_count"),
    ((5, 12), (6, 38), (7, 156), (8, 620)),
)
def test_global_coverage_matches_frozen_astropy_healpix_geometry_counts(
    order: int,
    expected_count: int,
) -> None:
    """End-to-end oracle: 500 km equatorial nadir cone, 35 degree half angle.

    Counts were produced with Astropy HEALPix 1.0.3 plus an independent WGS84
    authalic-latitude inversion and convex-surface visibility calculation.
    """

    context = FrameContext(jd_utc_start=2451545.0)
    times = np.array([0.0, 1.0])
    observer_ecef = np.array([WGS84_A_KM + 500.0, 0.0, 0.0])
    boresight_ecef = np.array([-1.0, 0.0, 0.0])
    positions: list[np.ndarray] = []
    attitudes: list[np.ndarray] = []
    for time_s in times:
        ecef_from_eci = eci_to_ecef_rotation_context(float(time_s), context)
        positions.append(ecef_from_eci.T @ observer_ecef)
        boresight_eci = ecef_from_eci.T @ boresight_ecef
        body_y_eci = np.array([0.0, 0.0, 1.0])
        body_x_eci = np.cross(body_y_eci, boresight_eci)
        body_x_eci /= np.linalg.norm(body_x_eci)
        attitudes.append(
            dcm_to_quaternion_bn(
                np.vstack((body_x_eci, body_y_eci, boresight_eci))
            )
        )
    result = evaluate_global_coverage(
        GlobalCoverageConfig(
            analysis_id=f"astropy_reference_order_{order}",
            source_asset_id="spacecraft",
            state_provider_id="frozen_reference",
            attitude_source_kind="analytic_ideal",
            attitude_provider_id="frozen_reference_nadir",
            sensor_id="cone_35deg",
            order=order,
            half_angle_rad=np.deg2rad(35.0),
            quat_body_from_sensor=(1.0, 0.0, 0.0, 0.0),
        ),
        times_s=times,
        positions_eci_km=np.asarray(positions),
        attitudes_quat_bn=np.asarray(attitudes),
        frame_context=context,
    )
    np.testing.assert_array_equal(result.covered_cell_count, expected_count)


@pytest.mark.parametrize("order", [True, 5.5])
def test_all_direct_healpix_mapping_helpers_reject_noninteger_orders(order) -> None:
    with pytest.raises(ValueError, match="order must be an integer"):
        healpix_nested_centers_authalic(order)
    with pytest.raises(ValueError, match="order must be an integer"):
        healpix_nested_cell_indices(order, 0.0, 0.0)
    with pytest.raises(ValueError, match="order must be an integer"):
        wgs84_points_to_healpix_nested(order, 0.0, 0.0)


@pytest.mark.parametrize("order", [0, 4, 9])
def test_query_boundary_rejects_unqualified_healpix_orders(order) -> None:
    source = _synthetic_global_result()
    source = replace(source, config=SimpleNamespace(order=order))
    with pytest.raises(ValueError, match="qualified HEALPix orders"):
        evaluate_coverage_queries(source)


def test_region_metrics_use_equal_area_and_match_source_subset() -> None:
    source = _synthetic_global_result()
    result = evaluate_coverage_queries(
        source,
        region_masks=[_region("three_cells", (10, 20, 30))],
    )
    region = result.regions[0]
    np.testing.assert_array_equal(region.covered_cell_count, [1, 2, 1, 1])
    np.testing.assert_allclose(region.instantaneous_covered_fraction, [1 / 3, 2 / 3, 1 / 3, 1 / 3])
    cell_area = WGS84_SURFACE_AREA_KM2 / healpix_npix(5)
    np.testing.assert_allclose(region.covered_area_km2, region.covered_cell_count * cell_area)
    np.testing.assert_array_equal(region.cell_metrics.cell_index, [10, 20, 30])
    np.testing.assert_allclose(region.cell_metrics.dwell_s, [3.0, 2.0, 0.0])
    np.testing.assert_array_equal(region.cell_metrics.interval_count, [1, 2, 0])
    assert region.summary["domain_disposition"] == "region_query"
    assert region.summary["region_area_km2"] == pytest.approx(3.0 * cell_area)
    assert region.summary["ever_covered_fraction"] == pytest.approx(2.0 / 3.0)
    assert region.summary["max_complete_revisit_gap_s"]["maximum"] == pytest.approx(2.0)
    assert len(region.mask_semantic_sha256) == 64


def test_all_cell_region_aggregation_equals_global_product() -> None:
    source = _synthetic_global_result()
    all_cells = tuple(range(healpix_npix(source.config.order)))
    result = evaluate_coverage_queries(source, region_masks=[_region("whole_grid", all_cells)])
    region = result.regions[0]
    np.testing.assert_array_equal(region.covered_cell_count, source.covered_cell_count)
    np.testing.assert_allclose(
        region.instantaneous_covered_fraction,
        source.instantaneous_covered_fraction,
        rtol=0.0,
        atol=0.0,
    )
    assert region.summary["ever_covered_cell_count"] == 2
    assert region.summary["cell_count"] == healpix_npix(source.config.order)


def test_point_query_inherits_containing_cell_intervals_and_censoring() -> None:
    source = _synthetic_global_result()
    point = _point_at_cell(source, 20, "cell_20_center")
    result = evaluate_coverage_queries(source, points=[point])
    queried = result.points[0]
    assert queried.cell_index == 20
    np.testing.assert_array_equal(queried.covered_by_sample, [True, True, False, True])
    np.testing.assert_allclose(queried.cell_metrics.dwell_s, [2.0])
    assert queried.summary["domain_disposition"] == "point_cell_query"
    assert queried.summary["resolution_dependent_cell_result"] is True
    assert queried.summary["start_censored"] is True
    assert queried.summary["end_censored"] is True
    assert queried.summary["max_complete_revisit_gap_s"] == pytest.approx(2.0)


def test_query_identity_is_sorted_and_semantically_bound() -> None:
    source = _synthetic_global_result()
    region_a = _region("a", (10, 20))
    region_b = _region("b", (20, 30))
    point_a = _point_at_cell(source, 10, "point_a")
    point_b = _point_at_cell(source, 20, "point_b")
    first = evaluate_coverage_queries(
        source,
        region_masks=[region_b, region_a],
        points=[point_b, point_a],
    )
    second = evaluate_coverage_queries(
        source,
        region_masks=[region_a, region_b],
        points=[point_a, point_b],
    )
    assert [item.mask.region_id for item in first.regions] == ["a", "b"]
    assert [item.query.point_id for item in first.points] == ["point_a", "point_b"]
    assert first.query_semantic_sha256 == second.query_semantic_sha256

    changed = CoverageRegionMask(
        region_id="a",
        mask_version=region_a.mask_version,
        provenance="different-provenance",
        cell_indices=region_a.cell_indices,
    )
    third = evaluate_coverage_queries(source, region_masks=[changed, region_b], points=[point_a, point_b])
    assert third.query_semantic_sha256 != first.query_semantic_sha256


def test_query_validation_fails_closed() -> None:
    source = _synthetic_global_result()
    with pytest.raises(ValueError, match="At least one"):
        evaluate_coverage_queries(source)
    with pytest.raises(ValueError, match="strictly increasing"):
        _region("bad", (20, 10))
    with pytest.raises(ValueError, match="one-dimensional integer"):
        CoverageRegionMask(
            region_id="bad",
            mask_version="v1",
            provenance="test",
            cell_indices=(10.0, 20.0),
        )
    with pytest.raises(ValueError, match="outside"):
        evaluate_coverage_queries(
            source,
            region_masks=[_region("bad", (healpix_npix(5),))],
        )
    duplicate_id = _point_at_cell(source, 10, "same")
    with pytest.raises(ValueError, match="identifiers must be unique"):
        evaluate_coverage_queries(
            source,
            region_masks=[_region("same", (10,))],
            points=[duplicate_id],
        )
    with pytest.raises(ValueError, match=r"\[-90, 90\]"):
        CoveragePointQuery(point_id="bad", longitude_deg=0.0, geodetic_latitude_deg=91.0)
    normalized = CoveragePointQuery(point_id="normalized", longitude_deg=180.0, geodetic_latitude_deg=0.0)
    assert normalized.longitude_deg == -180.0

    with pytest.raises(ValueError, match="global-Earth source disposition"):
        evaluate_coverage_queries(
            replace(source, summary={"status": "complete", "domain_disposition": "region_query"}),
            points=[_point_at_cell(source, 10, "point")],
        )
    with pytest.raises(ValueError, match="sampled covered-cell counts"):
        evaluate_coverage_queries(
            replace(source, covered_cell_count=source.covered_cell_count + 1),
            points=[_point_at_cell(source, 10, "point")],
        )


def test_query_artifacts_are_deterministic_and_bind_source(tmp_path) -> None:
    source = _synthetic_global_result()
    query_result = evaluate_coverage_queries(
        source,
        region_masks=[_region("three_cells", (10, 20, 30))],
        points=[_point_at_cell(source, 20, "point")],
    )
    first = write_coverage_query_artifacts(query_result, tmp_path / "first")
    second = write_coverage_query_artifacts(query_result, tmp_path / "second")
    assert first.queries_json.read_bytes() == second.queries_json.read_bytes()
    assert first.region_samples_csv is not None and second.region_samples_csv is not None
    assert first.region_samples_csv.read_bytes() == second.region_samples_csv.read_bytes()
    assert first.point_samples_csv is not None and second.point_samples_csv is not None
    assert first.point_samples_csv.read_bytes() == second.point_samples_csv.read_bytes()

    manifest = json.loads(first.manifest_json.read_text(encoding="utf-8"))
    queries = json.loads(first.queries_json.read_text(encoding="utf-8"))
    assert manifest["query_schema_version"] == COVERAGE_QUERY_SCHEMA_VERSION
    assert manifest["source_interval_semantic_sha256"] == source.interval_semantic_sha256
    assert manifest["query_semantic_sha256"] == query_result.query_semantic_sha256
    assert queries["regions"][0]["cell_indices"] == [10, 20, 30]
    assert queries["points"][0]["cell_index"] == 20
    with pytest.raises(FileExistsError, match="already exists"):
        write_coverage_query_artifacts(query_result, first.output_dir)
