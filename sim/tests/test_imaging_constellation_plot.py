from __future__ import annotations

from pathlib import Path

from sim.imaging.optimization_plot import (
    _metric_value,
    _observed_side_bound,
    write_constellation_cell_plot,
    write_constellation_evidence_html,
    write_constellation_fom_map,
)


def _score() -> dict:
    return {
        "status": "unresolved",
        "score": {"lower_fraction": 0.5, "upper_fraction": 0.75},
        "grid": {"order": 0},
        "cells": [
            {"cell_id": 0, "latitude_deg": 0.0, "longitude_deg": 0.0, "service_fraction": 1.0, "status": "pass"},
            {"cell_id": 1, "latitude_deg": 30.0, "longitude_deg": 45.0, "service_fraction": 0.0, "status": "fail"},
            {
                "cell_id": 2,
                "latitude_deg": -30.0,
                "longitude_deg": -45.0,
                "service_fraction": 0.5,
                "status": "unresolved",
            },
        ],
    }


def test_fom_map_writes_quality_sidecar(tmp_path: Path) -> None:
    output = tmp_path / "map.png"
    assert write_constellation_fom_map(_score(), output).exists()
    assert output.with_suffix(".quality.json").exists()


def test_gap_metric_uses_native_witness_fields_and_marks_side_bounds() -> None:
    row = {
        "worst_gap_s": 120.0,
        "maximum_gap": {"duration_s": 120.0, "kind": "observed_side_bound"},
        "status": "unresolved",
    }
    assert _metric_value(row, "gap_s") == 120.0
    assert _observed_side_bound(row, "gap_s")


def test_constant_gap_map_keeps_numeric_colorbar_and_evidence_overlays(tmp_path: Path) -> None:
    output = tmp_path / "constant-gap.png"
    result = {
        "grid": {"order": 0},
        "cells": [
            {
                "cell_id": 0,
                "latitude_deg": 19.5,
                "longitude_deg": 45.0,
                "status": "fail",
                "worst_gap_s": 120.0,
                "maximum_gap": {"duration_s": 120.0, "kind": "verified"},
            },
            {
                "cell_id": 1,
                "latitude_deg": 41.9,
                "longitude_deg": 67.5,
                "status": "unresolved",
                "worst_gap_s": 120.0,
                "maximum_gap": {"duration_s": 120.0, "kind": "observed_side_bound"},
            },
        ],
    }
    assert write_constellation_fom_map(result, output, metric="gap_s").exists()
    assert output.with_suffix(".quality.json").exists()


def test_fom_map_falls_back_to_coordinates_for_non_healpix_cell_labels(tmp_path: Path) -> None:
    output = tmp_path / "labelled-cells.png"
    result = {
        "grid": {"order": 0},
        "cells": [
            {"cell_id": "target-a", "latitude_deg": 10.0, "longitude_deg": 20.0, "service_fraction": 0.5},
            {"cell_id": "target-b", "latitude_deg": -10.0, "longitude_deg": -20.0, "service_fraction": 0.75},
        ],
    }
    assert write_constellation_fom_map(result, output).exists()
    assert output.with_suffix(".quality.json").exists()


def test_cell_plot_writes_quality_sidecar(tmp_path: Path) -> None:
    output = tmp_path / "cell.png"
    result = {
        "cell": {
            "qualifying": [{"start_s": 10.0, "end_s": 12.0}],
            "unknown": [{"start_s": 20.0, "end_s": 25.0}],
            "limiting_gap": {"start_s": 12.0, "end_s": 20.0},
        }
    }
    assert write_constellation_cell_plot(result, output).exists()
    assert output.with_suffix(".quality.json").exists()


def test_evidence_inspector_contains_clickable_cell_witnesses(tmp_path: Path) -> None:
    output = tmp_path / "evidence.html"
    result = {
        "candidate_id": "design-a",
        "cells": [
            {
                "cell_id": "cell-7",
                "latitude_deg": 12.0,
                "longitude_deg": -45.0,
                "status": "fail",
                "limiting_witnesses": [{"start_s": 0.0, "end_s": 30.0}],
                "qualifying_witnesses": [{"start_s": 40.0, "end_s": 50.0}],
            }
        ],
    }
    assert write_constellation_evidence_html(result, output).exists()
    contents = output.read_text(encoding="utf-8")
    assert 'data-cell="cell-7"' in contents
    assert '<svg class="map"' in contents
    assert 'class="marker"' in contents
    assert "limiting_witnesses" in contents
    assert "qualifying_witnesses" in contents
    assert "http://" not in contents
    assert "https://" not in contents
