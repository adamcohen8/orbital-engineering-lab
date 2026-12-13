from __future__ import annotations

import json

import pytest

from examples.engineering_confidence.imaging_recovery import (
    make_plan_for_deadlines,
    run_example,
    verify_example,
)
from sim.analysis.confidence_recovery import confirm, screen, select


def _evidence(_config):
    return {
        "delivered_bytes": {"value": 92_681_884.765625, "units": "bytes"},
        "storage_margin_bytes": {"value": 0.0, "units": "bytes"},
    }


def test_public_imaging_recovery_runs_owner_and_replays(tmp_path):
    packet = run_example(tmp_path / "imaging-recovery")
    assert packet["selection"]["selected_id"] == "deadline-95_0"
    assert packet["confirmation"]["status"] == "passed"
    assert verify_example(tmp_path / "imaging-recovery")["selection"] == packet["selection"]


def test_imaging_recovery_rejects_nonvarying_case_substitution():
    plan = make_plan_for_deadlines()
    screened = screen(plan, _evidence)
    selection = select(plan, screened)
    selected = next(row for row in plan["candidates"] if row["id"] == selection["selected_id"])
    bad = dict(selected["config"], storage_limit_bytes=1_000_000.0)
    with pytest.raises(ValueError, match="non-varying"):
        confirm(plan, selection, [{"id": "bad", "config": bad, "seed": 12}], _evidence)


def test_imaging_recovery_detects_changed_owner_artifact(tmp_path):
    root = tmp_path / "imaging-recovery"
    run_example(root)
    evidence = json.loads((root / "recovery.json").read_text())
    artifact = root / evidence["screen"]["population"][0]["evidence"]["artifact_relative_path"]
    artifact.write_bytes(artifact.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="artifact changed"):
        verify_example(root)
