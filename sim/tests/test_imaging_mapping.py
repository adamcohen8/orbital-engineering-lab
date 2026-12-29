from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sim.analysis.healpix import cached_healpix_wgs84_centers
from sim.imaging.mapping import (
    ImagingMapConfig,
    ImagingPointObservation,
    ImagingPointQuery,
    ImagingWindow,
    aggregate_imaging_windows,
    evaluate_imaging_map,
    imaging_map_semantic_hash,
    query_literal_point,
    query_sqlite_observations,
    read_imaging_fleet_map,
    read_imaging_product_map,
)
from sim.imaging.store import ImagingReviewStore, write_imaging_product


def _row(
    identifier: str,
    *,
    acquisition: str | None = None,
    start: float = 0.0,
    end: float = 8.0,
    range_m: float = 1.0,
    azimuth_m: float = 1.0,
    snr_db: float = 12.0,
    lon: float = -105.0,
    lat: float = 40.0,
    disposition: str = "qualifying",
    resolution_criterion: str | None = None,
    ground_resolution_convention: str | None = None,
) -> ImagingPointObservation:
    return ImagingPointObservation(
        observation_id=identifier,
        acquisition_id=acquisition or identifier,
        longitude_deg=lon,
        latitude_deg=lat,
        start_s=start,
        end_s=end,
        metrics={
            "ground_range_resolution_m": range_m,
            "azimuth_resolution_m": azimuth_m,
            "snr_db": snr_db,
        },
        disposition=disposition,
        mode="spotlight",
        resolution_criterion=resolution_criterion,
        ground_resolution_convention=ground_resolution_convention,
    )


def test_map_thresholds_and_metrics_use_one_observation() -> None:
    rows = (
        _row("range_winner", acquisition="pass_a", range_m=0.5, azimuth_m=4.0, snr_db=5.0),
        _row("snr_winner", acquisition="pass_b", range_m=4.0, azimuth_m=4.0, snr_db=15.0),
    )
    result = evaluate_imaging_map(
        rows,
        ImagingMapConfig(
            analysis_id="same_collection",
            metric="coarser_axis_m",
            thresholds={"snr_db": 10.0},
        ),
    )
    assert result.covered.tolist() == [True]
    assert result.winner_observation_id == ("snr_winner",)
    assert result.best_metric.tolist() == [pytest.approx(4.0)]
    assert result.summary["same_collection_gate"] is True


def test_metric_defaults_maximize_quality_ratios_and_allow_explicit_override() -> None:
    rows = (
        _row("weak", snr_db=5.0, range_m=1.0, azimuth_m=1.0),
        _row("strong", snr_db=15.0, range_m=1.0, azimuth_m=1.0),
    )
    default = evaluate_imaging_map(rows, ImagingMapConfig("snr", metric="snr_db"))
    assert default.config.metric_direction == "max"
    assert default.winner_observation_id == ("strong",)
    explicit = evaluate_imaging_map(
        rows,
        ImagingMapConfig("snr-min", metric="snr_db", metric_direction="min"),
    )
    assert explicit.winner_observation_id == ("weak",)


def test_map_config_accepts_single_or_empty_mode_filters() -> None:
    assert ImagingMapConfig("single-mode", allowed_modes="spotlight").allowed_modes == ("spotlight",)
    assert ImagingMapConfig("empty-mode", allowed_modes=None).allowed_modes == ()


def test_map_statuses_preserve_query_time_evidence_classes() -> None:
    def evidence_row(identifier: str, cell: int, *, disposition: str, metrics: dict[str, float]) -> ImagingPointObservation:
        return ImagingPointObservation(
            observation_id=identifier,
            acquisition_id=f"pass-{identifier}",
            longitude_deg=0.0,
            latitude_deg=0.0,
            start_s=0.0,
            end_s=2.0,
            metrics=metrics,
            disposition=disposition,
            cell_index=cell,
        )

    result = evaluate_imaging_map(
        (
            evidence_row("winner", 0, disposition="qualifying", metrics={"snr_db": 12.0}),
            evidence_row("geometry", 1, disposition="no_observation", metrics={}),
            evidence_row("threshold", 2, disposition="quality_threshold_failed", metrics={"snr_db": 4.0}),
            evidence_row("source", 3, disposition="incomplete_history", metrics={}),
            # A row can be geometrically qualifying while the selected map
            # metric is absent; it is unavailable, not a rejected geometry.
            evidence_row("metric-missing", 4, disposition="qualifying", metrics={"cnr_db": 3.0}),
        ),
        ImagingMapConfig(
            "status-classes",
            order=0,
            metric="snr_db",
            cell_indices=(0, 1, 2, 3, 4, 5),
        ),
    )
    assert result.covered.tolist() == [True, False, False, False, False, False]
    assert result.cell_status == (
        "qualifying",
        "no_qualifying_geometry",
        "valid_below_threshold",
        "unavailable",
        "unavailable",
        "no_evidence",
    )
    assert result.summary["cell_status_counts"] == {
        "qualifying": 1,
        "no_qualifying_geometry": 1,
        "valid_below_threshold": 1,
        "unavailable": 2,
        "no_evidence": 1,
    }


def test_mixed_resolution_criteria_require_selector_before_ranking() -> None:
    rows = (
        _row("fwhm", range_m=1.0, azimuth_m=1.0, resolution_criterion="fwhm"),
        _row("sampling", range_m=0.5, azimuth_m=0.5, resolution_criterion="sampling"),
    )
    with pytest.raises(ValueError, match="incompatible resolution criteria"):
        evaluate_imaging_map(rows, ImagingMapConfig("mixed", metric="coarser_axis_m"))
    selected = evaluate_imaging_map(
        rows,
        ImagingMapConfig("fwhm-only", metric="coarser_axis_m", resolution_criterion="fwhm"),
    )
    assert selected.covered.tolist() == [True]
    assert selected.winner_observation_id == ("fwhm",)


def test_mixed_ground_resolution_conventions_require_a_separate_map() -> None:
    rows = (
        _row(
            "projection",
            range_m=4.0,
            azimuth_m=4.0,
            resolution_criterion="ideal",
            ground_resolution_convention="range_projection",
        ),
        _row(
            "half-power",
            range_m=1.0,
            azimuth_m=1.0,
            resolution_criterion="ideal",
            ground_resolution_convention="directional_half_power",
        ),
    )
    with pytest.raises(ValueError, match="incompatible ground-resolution conventions"):
        evaluate_imaging_map(rows, ImagingMapConfig("mixed-ground", metric="coarser_axis_m"))

    # A legacy pure untagged map remains rankable, as does a pure tagged map.
    legacy = evaluate_imaging_map(
        (_row("legacy-a", range_m=3.0), _row("legacy-b", range_m=2.0)),
        ImagingMapConfig("legacy-ground", metric="coarser_axis_m"),
    )
    assert legacy.winner_observation_id == ("legacy-b",)
    tagged = evaluate_imaging_map(
        (
            _row("tagged-a", range_m=3.0, ground_resolution_convention="range_projection"),
            _row("tagged-b", range_m=2.0, ground_resolution_convention="range_projection"),
        ),
        ImagingMapConfig("tagged-ground", metric="coarser_axis_m"),
    )
    assert tagged.winner_observation_id == ("tagged-b",)
    with pytest.raises(ValueError, match="incompatible ground-resolution conventions"):
        evaluate_imaging_map(
            (
                _row("tagged", ground_resolution_convention="range_projection"),
                _row("legacy"),
            ),
            ImagingMapConfig("tagged-plus-legacy", metric="coarser_axis_m"),
        )


def test_ground_convention_guard_does_not_affect_radiometry_or_slant_metrics() -> None:
    rows = (
        _row(
            "projection",
            snr_db=4.0,
            ground_resolution_convention="range_projection",
        ),
        _row(
            "half-power",
            snr_db=12.0,
            ground_resolution_convention="directional_half_power",
        ),
    )
    radiometry = evaluate_imaging_map(rows, ImagingMapConfig("snr", metric="snr_db"))
    assert radiometry.winner_observation_id == ("half-power",)

    slant_rows = tuple(
        ImagingPointObservation(
            observation_id=item.observation_id,
            acquisition_id=item.acquisition_id,
            longitude_deg=item.longitude_deg,
            latitude_deg=item.latitude_deg,
            start_s=item.start_s,
            end_s=item.end_s,
            metrics={"slant_azimuth_m": value},
            mode=item.mode,
            resolution_criterion="ideal",
            ground_resolution_convention=item.ground_resolution_convention,
        )
        for item, value in zip(rows, (4.0, 1.0), strict=True)
    )
    slant = evaluate_imaging_map(slant_rows, ImagingMapConfig("slant", metric="slant_azimuth_m"))
    assert slant.winner_observation_id == ("half-power",)


def test_map_tie_breaks_by_earliest_completion_then_observation_id() -> None:
    rows = (
        _row("later-id", start=0.0, end=10.0, range_m=1.0, azimuth_m=1.0),
        _row("earlier-completion", start=0.0, end=5.0, range_m=1.0, azimuth_m=1.0),
    )
    result = evaluate_imaging_map(rows, ImagingMapConfig("tie"))
    assert result.winner_observation_id == ("earlier-completion",)
    same_end = evaluate_imaging_map(
        (
            _row("z", start=0.0, end=5.0, range_m=1.0, azimuth_m=1.0),
            _row("a", start=0.0, end=5.0, range_m=1.0, azimuth_m=1.0),
        ),
        ImagingMapConfig("tie-id"),
    )
    assert same_end.winner_observation_id == ("a",)


def test_literal_point_half_open_time_and_completed_by() -> None:
    rows = (
        _row("a", start=0.0, end=8.0, range_m=0.5, azimuth_m=2.0),
        _row("b", start=10.0, end=18.0, range_m=1.0, azimuth_m=1.0),
    )
    at_end = query_literal_point(rows, ImagingPointQuery(-105.0, 40.0, selection="at", at_time_s=8.0))
    assert at_end.winner is None
    at_second = query_literal_point(rows, ImagingPointQuery(-105.0, 40.0, selection="at", at_time_s=10.0))
    assert at_second.winner is not None and at_second.winner.observation_id == "b"
    completed = query_literal_point(rows, ImagingPointQuery(-105.0, 40.0, selection="completed_by", completed_by_s=8.0))
    assert completed.winner is not None and completed.winner.observation_id == "a"
    contained = query_literal_point(rows, ImagingPointQuery(-105.0, 40.0, selection="range", start_s=8.0, end_s=10.0))
    assert contained.winner is None
    cell_center = ImagingPointObservation(
        "cell", "cell-pass", -105.0, 40.0, 0.0, 8.0,
        {"resolution_axis_1_m": 0.1, "resolution_axis_2_m": 0.1}, cell_index=0,
    )
    assert query_literal_point((cell_center,), ImagingPointQuery(-105.0, 40.0)).winner is None
    assert query_literal_point((cell_center,), ImagingPointQuery(-105.0, 40.0), allow_cell_center=True).winner is not None


def test_window_aggregation_counts_cell_once_and_preserves_winner() -> None:
    rows = (
        _row("a", acquisition="pass_a", start=1.0, end=4.0, range_m=2.0, azimuth_m=2.0),
        _row("b", acquisition="pass_b", start=5.0, end=8.0, range_m=0.5, azimuth_m=0.5),
    )
    result = aggregate_imaging_windows(rows, (ImagingWindow("w", 0.0, 10.0),), order=6)
    assert result[0].covered_count == 1
    cell = int(result[0].covered_cell_indices[0])
    assert result[0].winning_observation_ids[cell] == "a"
    assert result[0].winning_acquisition_ids[cell] == "pass_a"


def test_window_aggregation_keeps_input_order_and_full_exposure_boundaries() -> None:
    rows = [
        _row("tie", acquisition="first", start=4.0, end=5.0),
        _row("other", start=0.0, end=2.0, lat=5.0),
        _row("tie", acquisition="second", start=1.0, end=5.0),
        _row("straddle", start=4.0, end=5.01, lat=12.0),
        _row("low", start=3.0, end=4.0, lat=13.0, snr_db=9.0),
        _row("missing", start=2.0, end=3.0, lat=14.0, disposition="unavailable"),
    ]
    windows = [ImagingWindow("late", 4.0, 5.0), ImagingWindow("whole", 0.0, 5.0),
               ImagingWindow("early", 0.0, 4.0)]
    late, whole, early = aggregate_imaging_windows(
        iter(rows), iter(windows), thresholds={"snr_db": 10.0}, allowed_modes=("spotlight",)
    )
    first, other = rows[0].cell(6), rows[1].cell(6)
    assert list(whole.winning_acquisition_ids.items()) == [(first, "first"), (other, "other")]
    assert list(whole.winning_observation_ids.items()) == [(first, "tie"), (other, "other")]
    assert whole.covered_cell_indices.tolist() == sorted((first, other))
    assert whole.covered_fraction == 2 / 5
    assert late.winning_acquisition_ids == {first: "first"}
    assert early.winning_acquisition_ids == {other: "other"}
    assert rows[0].cell_index is None


def test_window_aggregation_checks_explicit_cells_even_without_windows() -> None:
    row = dict(observation_id="o", acquisition_id="a", longitude_deg=0.0, latitude_deg=0.0,
               start_s=0.0, end_s=1.0, cell_index=3, mode="framing")
    window = ImagingWindow("whole", 0.0, 1.0)
    result, = aggregate_imaging_windows((row,), (window,), order=0, cell_indices=(3, 4))
    assert result.winning_observation_ids == {3: "o"}
    assert result.covered_fraction == 0.5
    result, = aggregate_imaging_windows((row,), (window,), order=0, cell_indices=(4,))
    assert result.covered_count == 0
    with pytest.raises(ValueError, match="cell_index must be less than"):
        aggregate_imaging_windows(({**row, "cell_index": 12},), (), order=0, cell_indices=(4,))


def test_map_hash_is_stable_and_changes_with_winner() -> None:
    config = ImagingMapConfig(analysis_id="hash", order=5)
    first = evaluate_imaging_map((_row("a", range_m=1.0, azimuth_m=1.0),), config)
    second = evaluate_imaging_map((_row("a", range_m=1.0, azimuth_m=1.0),), config)
    changed = evaluate_imaging_map((_row("a", range_m=2.0, azimuth_m=1.0),), config)
    assert imaging_map_semantic_hash(first) == imaging_map_semantic_hash(second)
    assert imaging_map_semantic_hash(first) != imaging_map_semantic_hash(changed)


def test_sqlite_adapter_reads_metrics_json_and_rejects_mutation() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE imaging_point_observations (analysis_id TEXT, observation_id TEXT, acquisition_id TEXT, "
        "longitude_deg REAL, latitude_deg REAL, start_s REAL, end_s REAL, metrics_json TEXT, disposition TEXT)"
    )
    connection.execute(
        "INSERT INTO imaging_point_observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("a", "o", "p", -105.0, 40.0, 0.0, 2.0, '{"ground_range_resolution_m": 1.0}', "qualifying"),
    )
    rows = query_sqlite_observations(connection, analysis_id="a")
    assert len(rows) == 1
    assert rows[0].metrics["ground_range_resolution_m"] == 1.0
    with pytest.raises(ValueError, match="read-only"):
        query_sqlite_observations(connection, where_sql="1=1; DELETE FROM imaging_point_observations")


def _product(
    tmp_path: Path,
    name: str,
    *,
    epoch: float = 2451545.0,
    metric: float = 1.0,
    start: float = 0.0,
    end: float = 4.0,
    observation_id: str | None = None,
    point_product_id: str | None = None,
    evaluated_cells: tuple[int, ...] = (0,),
    snr_db: float | None = None,
    resolution_criterion: str | None = None,
    ground_resolution_convention: str | None = None,
) -> Path:
    path = tmp_path / name
    centers = cached_healpix_wgs84_centers(order=0, cell_indices=list(evaluated_cells))
    evaluated_points = [
        {
            "point_product_id": point_product_id or f"point-{name}-{cell}",
            "latitude_deg": float(centers.geodetic_latitude_rad[index] * 180.0 / 3.141592653589793),
            "longitude_deg": float(centers.longitude_rad[index] * 180.0 / 3.141592653589793),
        }
        for index, cell in enumerate(evaluated_cells)
    ]
    cell_metrics = {"coarser_axis_m": metric}
    if snr_db is not None:
        cell_metrics["snr_db"] = snr_db
    cell = {
        "cell_index": 0,
        "collection_id": "pass",
        "start_s": start,
        "end_s": end,
        "metrics": cell_metrics,
    }
    if observation_id is not None:
        point_id = point_product_id or f"point-{name}"
        cell.update({
            "observation_id": observation_id,
            "point_product_id": point_id,
            "reason_code": "accepted",
            "start_utc": "2000-01-01T00:00:00Z",
            "end_utc": "2000-01-01T00:00:04Z",
            "resolution_criterion": resolution_criterion or "fwhm",
        })
        point_observations = [{
            "observation_id": observation_id,
            "point_product_id": point_id,
            "acquisition_id": "pass",
            "point_lat_deg": 1.0,
            "point_lon_deg": 2.0,
            "start_s": start,
            "end_s": end,
            "coarser_axis_m": metric,
            "snr_db": snr_db,
            "disposition": "qualifying",
            "reason_code": "accepted",
            "start_utc": "2000-01-01T00:00:00Z",
            "end_utc": "2000-01-01T00:00:04Z",
            "resolution_criterion": resolution_criterion or "fwhm",
        }]
    else:
        point_observations = []
    if resolution_criterion is not None:
        cell["resolution_criterion"] = resolution_criterion
    if ground_resolution_convention is not None:
        cell["ground_resolution_convention"] = ground_resolution_convention
        if point_observations:
            point_observations[0]["ground_resolution_convention"] = ground_resolution_convention
    write_imaging_product(
        path,
        analysis={"analysis_id": name, "source_run_id": "run", "request": {}},
        collections=[{"collection_id": "pass", "spacecraft_id": name, "payload_id": "sar", "mode": "spotlight", "start_s": start, "end_s": end}],
        point_observations=point_observations,
        cell_observations=[cell],
        metadata={
            "epoch_jd_utc": epoch,
            "evaluated_points": evaluated_points,
            "ground_track": [{"time_s": 0.0, "latitude_deg": 1.0, "longitude_deg": 2.0}],
        },
    )
    return path


def test_product_map_reads_cell_table_and_mode_without_promoting_points(tmp_path: Path) -> None:
    path = _product(tmp_path, "one", observation_id="literal-point-observation", point_product_id="literal-point-product")
    config = ImagingMapConfig("one", order=0, allowed_modes=("spotlight",))
    result = read_imaging_product_map(path, config)
    assert result.result.covered.tolist() == [True]
    assert result.result.winner_acquisition_id == ("pass",)
    assert result.result.winner_observation_id == ("literal-point-observation",)
    assert result.ground_track_time_s.tolist() == [0.0]
    assert result.ground_track_latitude_deg.tolist() == [1.0]
    assert result.ground_track_longitude_deg.tolist() == [2.0]
    with ImagingReviewStore(path) as store:
        point_rows = query_sqlite_observations(
            store.connection,
            analysis_id="one",
            table="imaging_point_observations",
        )
    assert point_rows[0].observation_id == result.result.winner_observation_id[0]
    assert point_rows[0].point_product_id == "literal-point-product"
    with pytest.raises(ValueError, match="Literal point rows"):
        read_imaging_product_map(path, config, table="imaging_point_observations")


def test_product_map_rejects_a_configured_order_that_differs_from_product_grid(tmp_path: Path) -> None:
    path = tmp_path / "ordered"
    write_imaging_product(
        path,
        analysis={"analysis_id": "ordered", "source_run_id": "run", "request": {}},
        cell_observations=[
            {
                "cell_index": 0,
                "collection_id": "pass",
                "start_s": 0.0,
                "end_s": 1.0,
                "metrics": {"snr_db": 5.0},
                "disposition": "qualifying",
            }
        ],
        metadata={"grid": {"order": 0}},
    )
    with pytest.raises(ValueError, match="does not match the product grid order"):
        read_imaging_product_map(path, ImagingMapConfig("ordered", order=1, metric="snr_db"))


def test_product_map_retains_empty_evaluated_cells_for_area_denominator(tmp_path: Path) -> None:
    path = _product(tmp_path, "empty", evaluated_cells=(0, 1))
    config = ImagingMapConfig("empty", order=0)
    result = read_imaging_product_map(path, config)
    assert result.result.cell_indices.tolist() == [0, 1]
    assert result.result.covered.tolist() == [True, False]
    fleet = read_imaging_fleet_map((path,), config, region_cell_indices=(0, 1), denominator_cell_indices=(0, 1))
    assert fleet.covered_fraction == pytest.approx(0.5)


def test_fleet_supports_region_denominator_and_same_epoch_winner(tmp_path: Path) -> None:
    first = _product(tmp_path, "one", metric=2.0)
    second = _product(tmp_path, "two", metric=1.0)
    config = ImagingMapConfig("placeholder", order=0)
    result = read_imaging_fleet_map(
        (first, second), config, region_cell_indices=(0,), denominator_cell_indices=(0,)
    )
    assert result.covered_fraction == pytest.approx(1.0)
    assert result.winner_analysis_id == ("two",)


@pytest.mark.parametrize("direction", ["min", "max"])
@pytest.mark.parametrize("region", [None, (0, 1, 3, 4, 5, 7, 9)])
def test_fleet_unique_leaders_and_ties_match_scalar_order(direction, region) -> None:
    from dataclasses import replace

    import numpy as np

    from sim.imaging.mapping import ImagingProductMap, aggregate_imaging_products

    products = []
    sign = -1.0 if direction == "min" else 1.0
    for i, name in enumerate(("b", "a", "d", "c")):
        config = ImagingMapConfig(name, order=0, metric="snr_db", metric_direction=direction, include_empty_grid=True)
        rows = [
            replace(_row(f"obs-{i}-{cell}", end=10.0), cell_index=cell)
            for cell in (0, 1, 2, 3, 4, 5, 7)
        ]
        result = evaluate_imaging_map(rows, config)
        result.best_metric[0] = sign * i
        result.best_metric[1] = -0.0 if i == 1 else 0.0
        result.best_metric[2] = np.nan
        result.best_metric[3] = sign * (1.0 if i < 3 else 2.0)
        result.winner_end_s[4] = np.inf
        result.winner_end_s[5] = 1.0 if i == 3 else 10.0
        result.best_metric[7] = sign * i if i < 3 else np.inf
        products.append(ImagingProductMap(
            result, np.empty(0), np.empty(0), np.empty(0), {}, {},
            reference_epoch_jd_utc=2451545.0 + (1.0 if i == 0 else 0.0),
        ))
    # List-backed metrics use the original scalar compatibility route.
    scalar = [replace(p, result=replace(p.result, best_metric=p.result.best_metric.tolist())) for p in products]
    expected = aggregate_imaging_products(scalar, region_cell_indices=region)
    actual = aggregate_imaging_products(products, region_cell_indices=region)
    for field, reference in vars(expected).items():
        value = getattr(actual, field)
        if isinstance(reference, np.ndarray):
            assert value.dtype == reference.dtype and value.shape == reference.shape
            assert value.tobytes() == reference.tobytes()
        else:
            assert value == reference
    assert np.signbit(actual.best_metric[1])
    assert actual.winner_analysis_id[1] == "a"
    assert not np.shares_memory(actual.latitude_deg, products[0].result.latitude_deg)


@pytest.mark.parametrize("coordinate", ["latitude_deg", "longitude_deg"])
@pytest.mark.parametrize("region", [None, (0, 1, 3, 4, 5, 7, 9)])
def test_fleet_coordinate_metadata_matches_scalar_constructor(coordinate, region) -> None:
    from dataclasses import replace

    import numpy as np

    from sim.imaging.mapping import ImagingProductMap, aggregate_imaging_products

    config = ImagingMapConfig("fleet", order=0, metric="snr_db", include_empty_grid=True)
    result = evaluate_imaging_map((replace(_row("sample"), cell_index=0),), config)
    tagged = getattr(result, coordinate).view(np.dtype(float, metadata={"unit": "deg"}))
    product = ImagingProductMap(
        replace(result, **{coordinate: tagged}), np.empty(0), np.empty(0), np.empty(0), {}, {},
        reference_epoch_jd_utc=2451545.0,
    )
    fleet = aggregate_imaging_products((product,) * 4, region_cell_indices=region)
    values = getattr(fleet, coordinate)
    assert tagged.dtype.metadata == {"unit": "deg"}
    assert values.dtype.metadata is None
    assert values.tobytes() == tagged[fleet.cell_indices].tobytes()
    assert not np.shares_memory(values, tagged)


def test_fleet_defaults_to_maximum_for_snr_metric(tmp_path: Path) -> None:
    weak = _product(tmp_path, "weak-snr", metric=1.0, snr_db=5.0)
    strong = _product(tmp_path, "strong-snr", metric=1.0, snr_db=15.0)
    config = ImagingMapConfig("fleet", order=0, metric="snr_db")
    result = read_imaging_fleet_map(
        (weak, strong), config, region_cell_indices=(0,), denominator_cell_indices=(0,)
    )
    assert config.metric_direction == "max"
    assert result.metric_direction == "max"
    assert result.winner_analysis_id == ("strong-snr",)
    assert result.best_metric.tolist() == [pytest.approx(15.0)]


def test_fleet_rejects_mixed_resolution_criteria_and_accepts_selector(tmp_path: Path) -> None:
    fwhm = _product(tmp_path, "fwhm", metric=2.0, resolution_criterion="fwhm")
    sampling = _product(tmp_path, "sampling", metric=1.0, resolution_criterion="sampling")
    with pytest.raises(ValueError, match="incompatible resolution criteria"):
        read_imaging_fleet_map((fwhm, sampling), ImagingMapConfig("fleet", order=0))
    selected = read_imaging_fleet_map(
        (fwhm, sampling),
        ImagingMapConfig("fleet", order=0, resolution_criterion="fwhm"),
        region_cell_indices=(0,),
        denominator_cell_indices=(0,),
    )
    assert selected.winner_analysis_id == ("fwhm",)
    assert selected.summary["resolution_criterion"] == "fwhm"


def test_fleet_rejects_mixed_ground_resolution_conventions(tmp_path: Path) -> None:
    projection = _product(
        tmp_path,
        "projection",
        metric=2.0,
        ground_resolution_convention="range_projection",
    )
    half_power = _product(
        tmp_path,
        "half-power",
        metric=1.0,
        ground_resolution_convention="directional_half_power",
    )
    with pytest.raises(ValueError, match="incompatible ground-resolution conventions"):
        read_imaging_fleet_map(
            (projection, half_power),
            ImagingMapConfig("fleet", order=0),
            region_cell_indices=(0,),
            denominator_cell_indices=(0,),
        )

    # The cell relation carries the convention even though its compact row
    # has no quality dictionary; this is the production sparse-map path.
    with ImagingReviewStore(projection) as store:
        rows = query_sqlite_observations(
            store.connection,
            analysis_id="projection",
            table="imaging_cell_observations",
            order=0,
        )
    assert rows[0].ground_resolution_convention == "range_projection"


def test_fleet_tie_breaks_by_absolute_utc_completion_then_observation_id(tmp_path: Path) -> None:
    epoch = 2451545.0
    later_absolute = _product(tmp_path, "later", epoch=epoch + 100.0 / 86400.0, metric=1.0, end=1.0)
    earlier_absolute = _product(tmp_path, "earlier", epoch=epoch, metric=1.0, end=20.0)
    result = read_imaging_fleet_map(
        (later_absolute, earlier_absolute),
        ImagingMapConfig("fleet", order=0),
        region_cell_indices=(0,),
        denominator_cell_indices=(0,),
    )
    assert result.winner_analysis_id == ("earlier",)


def test_fleet_aligns_distinct_epochs_with_absolute_utc_and_preserves_denominator(tmp_path: Path) -> None:
    epoch_a = 2451545.0
    epoch_b = epoch_a + 100.0 / 86400.0
    first = _product(tmp_path, "first", epoch=epoch_a, metric=2.0, start=100.0, end=110.0)
    second = _product(tmp_path, "second", epoch=epoch_b, metric=1.0, start=0.0, end=10.0)
    config = ImagingMapConfig(
        "placeholder",
        order=0,
        window_start_jd_utc=epoch_b,
        window_end_jd_utc=epoch_b + 10.0 / 86400.0,
    )
    result = read_imaging_fleet_map(
        (first, second), config, region_cell_indices=(0,), denominator_cell_indices=(0,)
    )
    assert result.summary["time_basis"] == "absolute_utc"
    assert result.summary["member_reference_epochs_jd_utc"] == pytest.approx((epoch_a, epoch_b))
    assert result.covered.tolist() == [True]
    assert result.best_metric.tolist() == [pytest.approx(1.0)]
    assert result.winner_analysis_id == ("second",)
    assert result.covered_area_km2 == pytest.approx(result.denominator_area_km2)
    assert result.covered_fraction == pytest.approx(1.0)


def test_fleet_relative_elapsed_window_requires_matching_epoch_or_absolute_utc(tmp_path: Path) -> None:
    first = _product(tmp_path, "first", epoch=2451545.0)
    second = _product(tmp_path, "second", epoch=2451546.0)
    config = ImagingMapConfig("placeholder", order=0, window_start_s=0.0, window_end_s=4.0)
    with pytest.raises(ValueError, match="absolute UTC"):
        read_imaging_fleet_map((first, second), config)
