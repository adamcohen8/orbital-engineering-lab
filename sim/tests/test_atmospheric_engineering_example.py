"""Acceptance checks for the public atmospheric-engineering example."""

from __future__ import annotations

import json
from pathlib import Path

from examples.coupled_engineering.atmospheric_flight import run_study


def _resolve_pointer(value: object, pointer: str) -> object:
    current = value
    for token in pointer.lstrip("/").split("/"):
        assert isinstance(current, dict)
        current = current[token]
    return current


def test_real_screen_preserves_unavailable_thermal_assertion_and_identity(tmp_path: Path) -> None:
    output = tmp_path / "atmospheric-screen"
    result = run_study(output, fidelity="screen")

    assert result["status"] == "inconclusive"
    assert result["baseline_unavailable"] is True
    assert result["cases"]["direct"]["thermal"]["status"] == "not_evaluated"
    assert result["cases"]["direct"]["thermal"]["value_k"] is None
    assert result["cases"]["direct"]["recovery"]["status"] == "not_evaluated"
    assert result["cases"]["aero"]["shortfall"]["status"] == "shortfall"
    assert result["cases"]["aero"]["shortfall"]["time_s"] > 0.0

    comparison_root = output / "comparison"
    comparison = json.loads(
        (comparison_root / "study/evidence/aero-comparison.json").read_text(encoding="utf-8")
    )
    baseline = json.loads(
        (comparison_root / "study/evidence/aero-pass.json").read_text(encoding="utf-8")
    )
    pointer = "/summary/peak_temp_k"
    assert _resolve_pointer(baseline, pointer) is not None
    assert baseline["metric_availability"]["peak_temp_k"]["status"] == "not_evaluated"
    assert comparison["comparison_schema_version"] == "oel.aero_comparison_result.v2"
    assert comparison["source_product_sha256s"] == [baseline["result_semantic_sha256"]]
    assert result["typed_comparison"]["verification_status"] == "verified"

    direct_case = json.loads((output / "direct.json").read_text(encoding="utf-8"))
    assert direct_case["metric_availability"]["peak_temp_k"]["status"] == "not_evaluated"
    assert direct_case["acceptance"]["acceptance_eligible"] is False


def test_full_evidence_requires_successful_refinement(tmp_path: Path, monkeypatch) -> None:
    from examples.coupled_engineering import atmospheric_flight

    monkeypatch.setattr(
        atmospheric_flight,
        "_refinement_exercise",
        lambda *_: {"status": "inconclusive", "passed": False},
    )
    result = run_study(tmp_path / "unresolved", fidelity="full")
    assert result["typed_comparison"]["verification_status"] == "verified"
    assert result["thermal_evidence_complete"] is True
    assert result["status"] == "inconclusive"
