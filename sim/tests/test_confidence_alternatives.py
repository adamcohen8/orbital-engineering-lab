from __future__ import annotations

import json
from pathlib import Path

from examples.engineering_confidence.alternatives import (
    ARRAY_AREAS_M2,
    MAX_SCREEN_BYTES,
    RADIATOR_AREA_M2,
    SCHEDULES,
    matched_cases,
    run_alternatives,
)


def test_matched_design_has_common_energy_and_explicit_axes() -> None:
    cases = matched_cases()
    assert len(cases) == len(ARRAY_AREAS_M2) * len(SCHEDULES) * 2
    assert {case["array_area_m2"] for case in cases} == set(ARRAY_AREAS_M2)
    assert {case["schedule_name"] for case in cases} == set(SCHEDULES)
    assert {case["thermal_response"] for case in cases} == {"monitor", "suspend"}
    assert {case["requested_energy_j"] for case in cases} == {150_000_000.0}
    assert all(len(case["case_digest"]) == 64 for case in cases)


def test_matched_alternatives_run_through_public_simulation(tmp_path: Path) -> None:
    summary = run_alternatives(tmp_path / "alternatives")
    assert summary["status"] == "verified"
    assert summary["case_count"] == 8
    assert summary["estimated_storage_bytes"] < MAX_SCREEN_BYTES
    assert all(item["status"] == "completed" for item in summary["alternatives"])
    assert all(item["integrity"]["covered_duration_s"] == 600.0 for item in summary["alternatives"])
    assert all(item["metrics"]["requested_energy_j"] == 150_000_000.0 for item in summary["alternatives"])
    assert all(Path(item["output_dir"]).is_dir() for item in summary["alternatives"])
    assert any(item["joint_pass"] for item in summary["alternatives"])
    continuous_monitor = next(
        item
        for item in summary["alternatives"]
        if item["schedule_name"] == "continuous" and item["thermal_response"] == "monitor" and item["array_area_m2"] == 500.0
    )
    front_monitor = next(
        item
        for item in summary["alternatives"]
        if item["schedule_name"] == "front_loaded" and item["thermal_response"] == "monitor" and item["array_area_m2"] == 500.0
    )
    front_suspend = next(
        item
        for item in summary["alternatives"]
        if item["schedule_name"] == "front_loaded" and item["thermal_response"] == "suspend" and item["array_area_m2"] == 500.0
    )
    assert continuous_monitor["metrics"]["peak_payload_temperature_k"] < 335.0
    assert front_monitor["metrics"]["peak_payload_temperature_k"] > 335.0
    assert front_suspend["metrics"]["peak_payload_temperature_k"] < front_monitor["metrics"]["peak_payload_temperature_k"]
    assert RADIATOR_AREA_M2 == 320.0
    saved = json.loads((tmp_path / "alternatives/summary.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == "oel.engineering_confidence_computing_alternatives.v1"
