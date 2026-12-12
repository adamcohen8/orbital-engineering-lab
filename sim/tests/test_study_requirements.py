from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim.analysis.study_lifecycle import build_study_bundle
from sim.study import main
from sim.tests.test_study_lifecycle import _build, _claims, _plan, _request, _write_sources


def test_margins_verifies_and_keeps_raw_signed_difference(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    capabilities = ("spacecraft_power",)
    claims = _claims(capabilities)
    claims["claims"][0]["assertions"] = [
        {
            "assertion_id": "charge",
            "evidence": {"step_id": "spacecraft-power", "json_pointer": "/battery/minimum_soc_fraction"},
            "operator": "greater_than_or_equal",
            "expected": 0.6,
            "units": "fraction",
            "scope": "retained_evidence",
        }
    ]
    root = tmp_path / "bundle"
    build_study_bundle(_request(capabilities), _plan(capabilities), claims,
                       _write_sources(tmp_path / "sources", capabilities), root)
    assert main(["margins", str(root)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["integrity"] == "verified"
    assert report["assessment"] == "failed"
    assert report["rows"][0]["margin"] == pytest.approx(-0.1)
    assert main(["margins", str(root), "--format", "markdown"]) == 0
    text = capsys.readouterr().out
    assert "-10 pp" in text and "spacecraft-power#/battery/minimum_soc_fraction" in text
    (root / "evidence" / "spacecraft-power.json").write_text("{}", encoding="utf-8")
    assert main(["margins", str(root)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_legacy_bundle_does_not_pass_without_assertions(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    bundle = _build(tmp_path / "legacy")
    assert main(["margins", str(bundle.output_dir)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["assessment"] == "not_evaluated"
    assert result["rows"] == []
