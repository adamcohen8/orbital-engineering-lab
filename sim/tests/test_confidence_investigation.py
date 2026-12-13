"""Exercise both numerical reversal and fresh confirmation reporting."""

import json

import pytest

from examples.engineering_confidence import investigation, mission_audit


def test_witness_reversal_reopens_boundary():
    rows = [
        dict(
            scale=scale,
            launch_step_s=a,
            recovery_step_s=b,
            status=status,
            separation_s=470.0,
        )
        for scale, status in zip(mission_audit.WITNESSES, ("passed", "violated"), strict=True)
        for a, b in mission_audit.STEPS
    ]
    assert mission_audit.classify(rows) == "stable_at_tested_resolutions"
    with pytest.raises(ValueError, match="Incomplete"):
        mission_audit.classify(rows[1:])
    rows[1]["separation_s"] = 467.0
    assert mission_audit.classify(rows) == "reopened"
    rows[1].update(separation_s=469.0, status="violated")
    assert mission_audit.classify(rows) == "reopened"


def test_computing_discovery_and_verify(tmp_path, monkeypatch):
    root = tmp_path / "design"
    result = investigation.investigate(root, run=True)
    assert result["selected"] == "battery-12500wh"
    assert result["added_wh"] == 500
    assert result["counts"]["passed"] == 2
    assert result["lower_bound"] == pytest.approx(0.05**0.5)
    assert result["decision"] == "not_demonstrated"
    assert json.loads((root / "energy.json").read_text())["valid"]
    monkeypatch.setattr(investigation.SimulationWorkspace, "run", lambda *_: pytest.fail("solver during verify"))
    monkeypatch.setattr(investigation.study, "run", lambda *_: pytest.fail("campaign during verify"))
    assert investigation.investigate(root, run=False) == result
    choice = root / "selection.json"
    choice.write_text("{}")
    with pytest.raises(ValueError, match="selection.json"):
        investigation.investigate(root, run=False)
