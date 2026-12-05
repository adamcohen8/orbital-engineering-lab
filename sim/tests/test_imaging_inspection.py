from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim.imaging.inspection import write_imaging_inspection
from sim.imaging.store import write_imaging_product
from sim.review import imaging_cli


def _product(root: Path) -> Path:
    write_imaging_product(
        root,
        analysis={
            "analysis_id": "inspection-analysis",
            "source_run_id": "completed-run",
            "model_version": "inspection-model",
            "request": {"payload_id": "sensor", "mode": "spotlight", "grid": {"order": 0}},
            "time_start_s": 0.0,
            "time_end_s": 20.0,
        },
        collections=[
            {"collection_id": "pass-a", "spacecraft_id": "sat-a", "payload_id": "sensor-a", "mode": "spotlight", "start_s": 0.0, "end_s": 8.0},
            {"collection_id": "pass-b", "spacecraft_id": "sat-b", "payload_id": "sensor-b", "mode": "stripmap", "start_s": 10.0, "end_s": 18.0},
        ],
        cell_observations=[
            {
                "cell_index": 0,
                "collection_id": "pass-a",
                "start_s": 0.0,
                "end_s": 8.0,
                "metrics": {"resolution_axis_1_m": 4.0, "resolution_axis_2_m": 2.0, "snr_db": 10.0},
                "disposition": "qualifying",
                "observation_id": "obs-a",
                "resolution_criterion": "fwhm",
                "geometry_pass": True,
                "aperture_pass": True,
            },
            {
                "cell_index": 0,
                "collection_id": "pass-b",
                "start_s": 10.0,
                "end_s": 18.0,
                "metrics": {"resolution_axis_1_m": 1.0, "resolution_axis_2_m": 1.0, "snr_db": 15.0},
                "disposition": "qualifying",
                "observation_id": "obs-b",
                "resolution_criterion": "fwhm",
                "geometry_pass": True,
                "aperture_pass": True,
            },
            {
                "cell_index": 1,
                "collection_id": "pass-a",
                "start_s": 0.0,
                "end_s": 8.0,
                "metrics": {},
                "disposition": "no_observation",
                "reason_code": "<untrusted-label>",
            },
        ],
        metadata={
            "initial_jd_utc": 2461041.5,
            "grid": {"order": 0},
            "resource_estimate": {"assumptions": {"same_row": True}},
            "ground_track": [
                {"time_s": 0.0, "latitude_deg": 0.0, "longitude_deg": 0.0},
                {"time_s": 10.0, "latitude_deg": 1.0, "longitude_deg": 1.0},
                {"time_s": 20.0, "latitude_deg": 2.0, "longitude_deg": 2.0},
            ],
        },
    )
    return root


def test_offline_inspection_embeds_same_row_controls_and_escapes_labels(tmp_path: Path) -> None:
    product = _product(tmp_path / "product")
    destination = tmp_path / "inspection.html"
    result = write_imaging_inspection(
        product,
        destination,
        request={"metric": "snr_db", "time_selector": "whole_run"},
    )
    assert result["network_free"] is True
    assert result["physics_recomputed"] is False
    assert result["cell_count"] == 2
    document = destination.read_text(encoding="utf-8")
    assert "<script>alert" not in document
    assert "same-row evidence" in document
    assert "Support checks" in document
    assert "Collection interval" in document
    assert "Point support interval" in document
    assert "retained subsatellite track" in document
    assert "metricLegend" in document
    assert "grid-center preview" in document
    assert "row.start_s <= t && t < row.end_s" in document
    assert "candidates.sort" in document
    assert "<script src=" not in document
    embedded = document.split('<script id="oel-inspection-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    payload = json.loads(embedded)
    assert payload["schema"] == "oel.imaging.inspection.v1"
    assert len(payload["cells"][0]["polygon"]) == 4
    assert payload["cells"][0]["rows"][0]["support"]["aperture_pass"] is True
    assert payload["cells"][1]["rows"][0]["reason"] == "<untrusted-label>"


def test_inspection_rejects_unrepresented_initial_map_fields(tmp_path: Path) -> None:
    product = _product(tmp_path / "product")
    with pytest.raises(ValueError, match="does not support"):
        write_imaging_inspection(product, tmp_path / "inspection.html", request={"at_time_jd_utc": 2461041.5})


def test_inspection_requires_html_suffix_and_leaves_store_untouched(tmp_path: Path) -> None:
    product = _product(tmp_path / "product")
    scientific_store = product / "imaging_review.sqlite"
    original = scientific_store.read_bytes()
    with pytest.raises(ValueError, match="must end with .html"):
        write_imaging_inspection(product, scientific_store)
    assert scientific_store.read_bytes() == original


def test_cli_reports_unsupported_interactive_filter(tmp_path: Path, capsys) -> None:
    product = _product(tmp_path / "product")
    assert imaging_cli.main(
        [
            "map",
            str(product),
            "--request-json",
            '{"metric":"snr_db","where_sql":"1=1"}',
            "--interactive",
            str(tmp_path / "inspection.html"),
        ]
    ) == 2
    assert "does not support initial request field(s)" in capsys.readouterr().err


def test_map_cli_writes_offline_interactive_artifact(tmp_path: Path, capsys) -> None:
    product = _product(tmp_path / "product")
    destination = tmp_path / "cli-inspection.html"
    assert imaging_cli.main(
        [
            "map",
            str(product),
            "--request-json",
            '{"metric":"snr_db","time_selector":"whole_run"}',
            "--interactive",
            str(destination),
            "--json",
        ]
    ) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["interactive_path"] == str(destination.resolve())
    assert destination.is_file()
