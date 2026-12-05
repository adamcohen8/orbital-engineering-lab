from __future__ import annotations

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from sim.imaging.quality_store import (
    QualityStoreError,
    query_quality_product,
    validate_quality_product,
    write_quality_product,
)


def _metadata() -> dict[str, object]:
    return {
        "analysis_id": "quality-analysis",
        "source_run_id": "trajectory-run",
        "source_database_sha256": "a" * 64,
        "source_config_sha256": "b" * 64,
        "model_version": "test-quality-v1",
        "request": {"mode": "stripmap", "thresholds": {"coarser_axis_m": 1.0, "snr_db": 10.0}},
        "time_start_s": 0.0,
        "time_end_s": 100.0,
    }


def _targets():
    yield {
        "cell_index": 4,
        "latitude_deg": 20.0,
        "longitude_deg": -30.0,
        "result": {
            "status": "qualifying",
            "maximum_gap_status": "verified",
            "qualifying_intervals": [
                {"start_s": 10.0, "end_s": 20.0, "evidence": {"observation_id": "first"}},
                {"start_s": 60.0, "end_s": 70.0, "evidence": {"observation_id": "second"}},
            ],
            "maximum_gap": {
                "start_s": 20.0,
                "end_s": 60.0,
                "duration_s": 40.0,
                "start_witness": {"observation_id": "first"},
                "end_witness": {"observation_id": "second"},
            },
            "leading_gap_s": 10.0,
            "trailing_gap_s": 30.0,
            "evidence_basis": {"sample_cadence_s": 1.0},
            "search": {
                "evidence_basis": "sampled_collection_windows_with_unresolved_spans",
                "estimated_max_gap_s": 55.0,
                "cadence_s": 5.0,
                "tolerance_s": 0.1,
            },
        },
    }
    yield {
        "cell_index": 5,
        "latitude_deg": 21.0,
        "longitude_deg": -29.0,
        "result": {
            "status": "no_qualifying_interval",
            "completeness_disposition": "complete_no_qualifying_interval",
            "qualifying_intervals": [],
            "unknown_intervals": [{"start_s": 40.0, "end_s": 50.0, "reason": "trajectory_gap"}],
        },
    }
    yield {
        "latitude_deg": 10.0,
        "longitude_deg": 179.0,
        "altitude_km": 0.0,
        "result": None,
    }


def test_streaming_write_map_and_exact_point_read(tmp_path: Path):
    root = tmp_path / "quality"
    manifest = write_quality_product(root, _metadata(), _targets())
    assert manifest["counts"] == {"targets": 3, "intervals": 3}
    assert validate_quality_product(root)["manifest_sha256"] == manifest["manifest_sha256"]
    mapped = query_quality_product(root)
    # A map response contains canonical grid cells only; literal targets
    # remain available through exact coordinate queries.
    assert mapped["summary"]["target_count"] == 2
    assert mapped["summary"]["literal_target_count"] == 1
    assert mapped["summary"]["total_target_count"] == 3
    assert mapped["summary"]["qualifying_target_count"] == 1
    assert {row["cell_index"] for row in mapped["targets"]} == {4, 5}
    assert len(mapped["literal_targets"]) == 1
    assert mapped["targets"][0].get("result") is None
    assert mapped["targets"][0]["verified_max_gap_s"] == 40.0
    assert mapped["targets"][0]["estimated_max_gap_s"] == 55.0
    assert mapped["summary"]["estimated_max_gap_s_max"] == 55.0
    point = query_quality_product(root, cell_index=4)
    assert point["target"]["summary"]["verified_max_gap_s"] == 40.0
    assert point["target"]["summary"]["estimated_max_gap_s"] == 55.0
    assert point["target"]["result"]["maximum_gap"]["start_witness"]["observation_id"] == "first"
    assert [item["evidence"]["observation_id"] for item in point["target"]["intervals"] if item["kind"] == "qualifying"] == ["first", "second"]


def test_coordinate_lookup_is_exact_and_does_not_choose_nearest(tmp_path: Path):
    root = tmp_path / "quality"
    write_quality_product(root, _metadata(), _targets())
    exact = query_quality_product(root, latitude_deg=20.0, longitude_deg=-30.0, altitude_km=0.0)
    assert exact["status"] == "completed"
    assert exact["target"]["cell_index"] == 4
    near = query_quality_product(root, latitude_deg=20.000001, longitude_deg=-30.0, altitude_km=0.0)
    assert near["status"] == "point_not_found"
    with pytest.raises(QualityStoreError, match="longitude"):
        query_quality_product(root, latitude_deg=20.0, longitude_deg=330.0, altitude_km=0.0)

    legacy_root = tmp_path / "legacy-wrap"
    legacy_metadata = _metadata()
    legacy_metadata["legacy_longitude_wrap"] = True
    write_quality_product(legacy_root, legacy_metadata, _targets())
    assert query_quality_product(legacy_root, latitude_deg=20.0, longitude_deg=330.0)["status"] == "completed"


def test_no_result_and_unknown_span_are_distinct(tmp_path: Path):
    root = tmp_path / "quality"
    write_quality_product(root, _metadata(), _targets())
    no_result = query_quality_product(root, latitude_deg=10.0, longitude_deg=179.0)
    assert no_result["target"]["status"] == "no_evidence"
    assert no_result["target"]["qualifying_count"] == 0
    unknown = query_quality_product(root, cell_index=5)
    assert unknown["target"]["status"] == "no_qualifying_interval"
    assert unknown["target"]["unknown_count"] == 1
    assert unknown["target"]["completeness_disposition"] == "complete_no_qualifying_interval"


def test_product_is_immutable_and_tampering_is_detected(tmp_path: Path):
    root = tmp_path / "quality"
    first = write_quality_product(root, _metadata(), _targets())
    second = write_quality_product(root, _metadata(), _targets())
    assert second["product_content_sha256"] == first["product_content_sha256"]
    changed = _metadata()
    changed["request"] = {"mode": "spotlight"}
    with pytest.raises(QualityStoreError, match="different identity"):
        write_quality_product(root, changed, _targets())
    manifest_path = root / "quality_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["counts"]["targets"] = 12
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(QualityStoreError, match="manifest digest"):
        validate_quality_product(root)


def test_database_tamper_is_detected(tmp_path: Path):
    root = tmp_path / "quality"
    write_quality_product(root, _metadata(), _targets())
    with sqlite3.connect(root / "quality_review.sqlite") as connection:
        connection.execute("UPDATE quality_targets SET status='tampered'")
    with pytest.raises(QualityStoreError, match="database digest"):
        query_quality_product(root)


def test_live_sqlite_sidecar_and_root_symlink_are_rejected(tmp_path: Path):
    root = tmp_path / "quality"
    write_quality_product(root, _metadata(), _targets())
    (root / "quality_review.sqlite-wal").write_bytes(b"live")
    with pytest.raises(QualityStoreError, match="sidecar"):
        query_quality_product(root)

    link = tmp_path / "quality-link"
    link.symlink_to(root, target_is_directory=True)
    with pytest.raises(QualityStoreError, match="symbolic"):
        query_quality_product(link)


def test_snapshot_read_rejects_a_source_change_between_capture_and_validation(tmp_path: Path, monkeypatch):
    import sim.imaging.quality_store as quality_store

    root = tmp_path / "quality"
    write_quality_product(root, _metadata(), _targets())
    original = quality_store.sqlite_snapshot_bytes

    def capture_then_touch(reader, relative, *, max_bytes=None):
        payload = original(reader, relative, max_bytes=max_bytes)
        os.utime(root / "quality_review.sqlite", None)
        return payload

    monkeypatch.setattr(quality_store, "sqlite_snapshot_bytes", capture_then_touch)
    with pytest.raises(QualityStoreError, match="changed"):
        query_quality_product(root)


def test_legacy_reader_remains_available_when_descriptor_primitives_are_unavailable(tmp_path: Path, monkeypatch):
    import sim.imaging.quality_store as quality_store

    root = tmp_path / "quality"
    write_quality_product(root, _metadata(), _targets())
    monkeypatch.setattr(quality_store, "secure_read_primitives_available", lambda: False)
    assert query_quality_product(root)["summary"]["target_count"] == 2


def test_invalid_target_and_conflicting_selector_are_rejected(tmp_path: Path):
    with pytest.raises(QualityStoreError, match="latitude"):
        write_quality_product(tmp_path / "bad", _metadata(), [{"latitude_deg": 91, "longitude_deg": 0, "result": {}}])
    root = tmp_path / "quality"
    write_quality_product(root, _metadata(), _targets())
    with pytest.raises(QualityStoreError, match="cell_index or coordinates"):
        query_quality_product(root, cell_index=4, latitude_deg=20.0, longitude_deg=-30.0)


def test_zero_or_inconsistent_quality_intervals_are_rejected(tmp_path: Path):
    zero = next(_targets())
    zero["result"]["qualifying_intervals"] = [{"start_s": 10.0, "end_s": 10.0}]
    with pytest.raises(QualityStoreError, match="positive duration"):
        write_quality_product(tmp_path / "zero", _metadata(), [zero])

    inconsistent = next(_targets())
    inconsistent["result"]["qualifying_intervals"] = [
        {"start_s": 10.0, "end_s": 20.0, "duration_s": 9.0}
    ]
    with pytest.raises(QualityStoreError, match="match end_s - start_s"):
        write_quality_product(tmp_path / "inconsistent", _metadata(), [inconsistent])


def test_concurrent_identical_writers_converge_on_one_valid_product(tmp_path: Path):
    root = tmp_path / "quality"
    targets = list(_targets())
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(write_quality_product, root, _metadata(), iter(targets)) for _ in range(2)]
        results = [future.result() for future in futures]
    assert {result["product_content_sha256"] for result in results} == {results[0]["product_content_sha256"]}
    assert validate_quality_product(root)["product_content_sha256"] == results[0]["product_content_sha256"]


def test_concurrent_conflicting_writers_report_identity_conflict(tmp_path: Path):
    root = tmp_path / "quality"
    first = _metadata()
    second = _metadata()
    second["request"] = {"mode": "spotlight"}
    targets = list(_targets())
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(write_quality_product, root, first, iter(targets)),
            pool.submit(write_quality_product, root, second, iter(targets)),
        ]
        outcomes = []
        for future in futures:
            try:
                outcomes.append(("ok", future.result()))
            except QualityStoreError as exc:
                outcomes.append(("error", str(exc)))
    assert sum(kind == "ok" for kind, _ in outcomes) == 1
    assert sum(kind == "error" and "different" in value for kind, value in outcomes) == 1


def test_grid_map_denominator_excludes_literal_targets_and_preserves_witnesses(tmp_path: Path):
    root = tmp_path / "quality"
    metadata = _metadata()
    metadata["grid"] = {"order": 0, "cell_indices": [4, 5], "max_cells": 2}
    write_quality_product(root, metadata, _targets())

    mapped = query_quality_product(root)
    assert mapped["summary"]["target_count"] == 2
    assert mapped["summary"]["denominator_cell_count"] == 2
    assert mapped["summary"]["literal_target_count"] == 1
    assert [row["cell_index"] for row in mapped["grid"]["cells"]] == [4, 5]
    assert mapped["literal_targets"][0]["cell_index"] is None

    cell = next(row for row in mapped["grid"]["cells"] if row["cell_index"] == 4)
    assert cell["maximum_gap_before_id"] == "first"
    assert cell["maximum_gap_after_id"] == "second"
    assert cell["maximum_gap_left_witness_id"] == "first"
    assert cell["maximum_gap_right_witness_id"] == "second"

    point = query_quality_product(root, cell_index=4)
    assert point["target"]["summary"]["maximum_gap_before_id"] == cell["maximum_gap_before_id"]
    assert point["target"]["summary"]["maximum_gap_after_id"] == cell["maximum_gap_after_id"]
    assert point["target"]["result"]["maximum_gap"]["start_witness"]["observation_id"] == "first"


def test_nested_gap_witnesses_are_compactly_indexed(tmp_path: Path):
    root = tmp_path / "quality"
    target = {
        "cell_index": 0,
        "latitude_deg": 0.0,
        "longitude_deg": 0.0,
        "result": {
            "status": "complete",
            "qualifying_intervals": [],
            "maximum_gap": {
                "start_s": 1.0,
                "end_s": 2.0,
                "duration_s": 1.0,
                "before": {"end_witness": {"acquisition_id": "left-acq"}},
                "after": {"start_witness": {"record_id": "right-record"}},
            },
        },
    }
    write_quality_product(root, _metadata(), [target])
    mapped = query_quality_product(root)
    assert mapped["targets"][0]["maximum_gap_before_id"] == "left-acq"
    assert mapped["targets"][0]["maximum_gap_after_id"] == "right-record"


def test_literal_longitudes_preserve_nearby_values_and_both_endpoints(tmp_path: Path):
    root = tmp_path / "literal"
    targets = [
        {"latitude_deg": 0.0, "longitude_deg": -180.0, "result": None},
        {"latitude_deg": 0.0, "longitude_deg": 180.0, "result": None},
        {"latitude_deg": 0.0, "longitude_deg": 1.0e-9, "result": None},
        {"latitude_deg": 0.0, "longitude_deg": -1.0e-9, "result": None},
    ]
    write_quality_product(root, _metadata(), targets)
    for longitude in (-180.0, 180.0, 1.0e-9, -1.0e-9):
        answer = query_quality_product(root, latitude_deg=0.0, longitude_deg=longitude)
        assert answer["status"] == "completed"
        assert answer["target"]["point_lon_deg"] == longitude
    assert query_quality_product(root, latitude_deg=0.0, longitude_deg=0.0)["status"] == "point_not_found"
