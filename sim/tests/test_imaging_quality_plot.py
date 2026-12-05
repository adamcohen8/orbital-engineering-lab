from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim.imaging.quality_plot import (
    _declared_grid_cell_rows,
    _grid_raster_assignments,
    _grid_rows,
    _map_evidence_values,
    _point_collection_intervals,
    write_quality_gap_map,
    write_quality_gap_point_plot,
)
from sim.imaging.quality_store import write_quality_product
from sim.review import imaging_cli


def _grid_result() -> dict:
    return {
        "schema": "oel.imaging-quality-intervals.v1",
        "summary": {"evidence_basis": "sampled_candidate_intervals"},
        "grid": {
            "cell_indices": [0, 1, 2, 3],
            "latitude_deg": [40.0, 41.0, -40.0, -41.0],
            "longitude_deg": [-110.0, -109.0, 110.0, 109.0],
            "longest_verified_gap_s": [20.0, None, None, 0.0],
            "status": ["verified", "unknown", "no_two_qualifying_looks", "complete"],
        },
    }


def test_quality_gap_map_preserves_evidence_classes(tmp_path: Path) -> None:
    output = write_quality_gap_map(_grid_result(), tmp_path / "gap.png", draw_earth_map=False)
    assert output.is_file()
    assert output.stat().st_size > 0
    quality = json.loads(output.with_suffix(".quality.json").read_text(encoding="utf-8"))
    assert quality["automated_status"] == "passed"


def test_quality_gap_map_accepts_row_oriented_cells(tmp_path: Path) -> None:
    result = _grid_result()
    result["grid"] = {
        "cells": [
            {"cell_index": 3, "latitude_deg": -41.0, "longitude_deg": 109.0, "status": "verified", "longest_gap_s": 0.0},
            {"cell_index": 4, "latitude_deg": 1.0, "longitude_deg": 2.0, "status": "unresolved", "longest_gap_s": None},
        ]
    }
    output = write_quality_gap_map(result, tmp_path / "rows.png", draw_earth_map=False)
    assert output.is_file()


def test_order_zero_map_renders_the_full_grid(tmp_path: Path) -> None:
    result = {
        "schema": "oel.imaging-quality-intervals.v1",
        "grid": {
            "order": 0,
            "cells": [
                {
                    "cell_index": index,
                    "point_lat_deg": 0.0,
                    "point_lon_deg": 0.0,
                    "status": "complete" if index == 0 else "no_qualifying_look",
                    "maximum_gap_status": "established" if index == 0 else "no_qualifying_look",
                    "verified_max_gap_s": 10.0 if index == 0 else None,
                    "qualifying_count": 2 if index == 0 else 0,
                    "evidence_basis": "declared_recorded_acquisitions",
                }
                for index in range(12)
            ],
        },
    }
    output = write_quality_gap_map(result, tmp_path / "order-zero.png", draw_earth_map=False)
    assert output.is_file()


def test_order_zero_raster_paints_polar_and_dateline_samples() -> None:
    rows = [{"cell_index": index} for index in range(12)]
    latitudes = np.asarray([-85.0, -85.0, -85.0, 85.0, 85.0, 85.0, 0.0])
    longitudes = np.asarray([-170.0, -90.0, 10.0, -170.0, -90.0, 10.0, 179.9])
    assigned = _declared_grid_cell_rows(rows, 0, latitudes, longitudes)
    assert np.all(assigned >= 0)
    _, _, raster_rows = _grid_raster_assignments(rows, 0, width=360, height=180)
    assert np.all(raster_rows >= 0)


def test_sampled_map_uses_explicit_estimate_not_reported_gap() -> None:
    result = {
        "grid": {
            "order": 0,
            "cells": [
                {
                    "cell_index": 0,
                    "point_lat_deg": 41.9,
                    "point_lon_deg": 45.0,
                    "status": "complete",
                    "maximum_gap_status": "established",
                    "verified_max_gap_s": 100.0,
                    "estimated_max_gap_s": 7.0,
                    "qualifying_count": 2,
                    "evidence_basis": {
                        "kind": "sampled_upper_bound",
                        "sampling_verified": False,
                    },
                }
            ],
        }
    }
    rows = _grid_rows(result)
    _, reported, sampled, verified, sampled_mask, _, _ = _map_evidence_values(rows)
    assert reported.tolist() == [100.0]
    assert sampled.tolist() == [7.0]
    assert not verified[0]
    assert sampled_mask[0]


def test_sampled_upper_bound_is_masked_from_verified_color_scale() -> None:
    result = _grid_result()
    result["grid"]["cells"] = [
        {
            "cell_index": 4,
            "point_lat_deg": 20.0,
            "point_lon_deg": -30.0,
            "status": "complete",
            "maximum_gap_status": "established",
            "verified_max_gap_s": 40.0,
            "qualifying_count": 2,
            "evidence_basis": {
                "kind": "sampled_upper_bound",
                "cadence_s": 5.0,
                "sampling_verified": False,
            },
        },
    ]
    rows = _grid_rows(result)
    assert rows[0]["status"] == "unknown"
    assert rows[0]["evidence_class"] == "sampled_upper_bound"


def test_quality_gap_point_plot_keeps_unknown_spans_separate(tmp_path: Path) -> None:
    result = {
        "schema": "oel.imaging-quality-intervals.v1",
        "qualifying_intervals": [{"start_s": 10.0, "end_s": 20.0}, {"start_s": 60.0, "end_s": 70.0}],
        "unknown_intervals": [{"start_s": 30.0, "end_s": 40.0, "reason": "trajectory_gap"}],
        "longest_verified_gap": {"start_s": 20.0, "end_s": 60.0, "duration_s": 40.0},
    }
    output = write_quality_gap_point_plot(result, tmp_path / "point.png")
    assert output.is_file()
    assert json.loads(output.with_suffix(".quality.json").read_text(encoding="utf-8"))["automated_status"] == "passed"


def test_quality_gap_point_plot_uses_durable_gap_witnesses(tmp_path: Path) -> None:
    payload = {
        "gaps": [
            {
                "before": {"start_s": 2350.0, "end_s": 2350.02},
                "after": {"start_s": 2380.0, "end_s": 2380.02},
                "duration_s": 29.98,
                "disposition": "verified",
            }
        ],
        "start_s": 2350.0,
        "end_s": 2380.02,
    }
    intervals = _point_collection_intervals(payload, [])
    assert [(row["start_s"], row["end_s"]) for row in intervals] == [
        (2350.0, 2350.02),
        (2380.0, 2380.02),
    ]
    output = write_quality_gap_point_plot(payload, tmp_path / "witness-point.png")
    assert output.is_file()


def test_quality_gap_map_requires_a_grid() -> None:
    try:
        write_quality_gap_map({"qualifying_intervals": []}, "/tmp/quality-gap-map.png", draw_earth_map=False)
    except ValueError as exc:
        assert "grid" in str(exc)
    else:
        raise AssertionError("literal point result must not be rendered as a map")


def test_quality_plot_cli_reads_native_persisted_store(tmp_path: Path, capsys) -> None:
    product = tmp_path / "quality-product"
    write_quality_product(
        product,
        {
            "analysis_id": "native-plot-fixture",
            "source_run_id": "trajectory-run",
            "source_database_sha256": "a" * 64,
            "source_config_sha256": "b" * 64,
            "model_version": "test-quality-v1",
            "request": {"thresholds": {"snr_db": 10.0}},
            "time_start_s": 0.0,
            "time_end_s": 100.0,
            "grid": {"order": 0, "cell_indices": [4, 5]},
        },
        [
            {
                "cell_index": 4,
                "latitude_deg": 20.0,
                "longitude_deg": -30.0,
                "result": {
                    "status": "qualifying",
                    "maximum_gap_status": "verified",
                    "qualifying_intervals": [
                        {"start_s": 10.0, "end_s": 20.0},
                        {"start_s": 60.0, "end_s": 70.0},
                    ],
                    "maximum_gap": {"start_s": 20.0, "end_s": 60.0, "duration_s": 40.0},
                    "evidence_basis": {"sample_cadence_s": 1.0, "upper_bound_s": 40.0},
                },
            },
            {
                "cell_index": 5,
                "latitude_deg": 21.0,
                "longitude_deg": -29.0,
                "result": {
                    "status": "no_qualifying_interval",
                    "completeness_disposition": "complete_no_qualifying_interval",
                    "qualifying_intervals": [],
                    "unknown_intervals": [{"start_s": 40.0, "end_s": 50.0, "reason": "trajectory_gap"}],
                    "evidence_basis": {"sample_cadence_s": 1.0, "upper_bound_s": 100.0},
                },
            },
        ],
    )
    map_path = tmp_path / "native-map.png"
    assert imaging_cli.main([
        "quality-plot", str(product), "--output", str(map_path), "--no-earth-map", "--json",
    ]) == 0
    mapped_receipt = json.loads(capsys.readouterr().out)
    assert mapped_receipt["kind"] == "map"
    assert map_path.is_file()
    assert mapped_receipt["plot_sha256"]

    point_path = tmp_path / "cell-5.png"
    assert imaging_cli.main([
        "quality-plot", str(product), "--cell-index", "5", "--output", str(point_path), "--json",
    ]) == 0
    point_receipt = json.loads(capsys.readouterr().out)
    assert point_receipt["kind"] == "point"
    assert point_path.is_file()
