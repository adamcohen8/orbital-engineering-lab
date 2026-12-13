"""Integration checks for the development study and solver-free replay."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from examples.engineering_confidence import study
from examples.engineering_confidence.computing import extract_metrics
from sim.config import scenario_config_from_dict
from sim.execution.confidence_campaign import plan_campaign
from sim.execution.monte_carlo_preparation import prepare_monte_carlo_runs
from tools.audit_computing_confidence import audit_file


def test_preflight_matches_legacy_draws_and_rejects_campaign_edits(tmp_path, monkeypatch):
    def no_runner(*args, **kwargs):
        pytest.fail("unexpected execution")

    monkeypatch.setattr(study.subprocess, "run", no_runner)
    plan = study.prepare(tmp_path, n=4, seed=84, workers=1)
    campaign = tmp_path / "campaign.yaml"
    raw = yaml.safe_load(campaign.read_text())
    compiled = raw["analysis"]["monte_carlo"]["variations"]
    assert compiled == [
        dict(parameter_path="objects.spacecraft.specs.power.initial_soc", mode="uniform", low=0.85, high=0.95)
    ]
    cfg = scenario_config_from_dict(raw)
    expected = prepare_monte_carlo_runs(cfg=cfg, root=cfg.to_dict(), outdir=tmp_path / "runs")
    for row, trial in zip(expected, plan["trials"], strict=True):
        assert {k: row[k] for k in trial} == trial
    campaign.write_text(campaign.read_text().replace("low: 0.85", "low: 0.75"))
    with pytest.raises(ValueError, match="changed"):
        study.run(tmp_path)
    raw["analysis"]["monte_carlo"]["constraints"] = [
        {"left_path": compiled[0]["parameter_path"], "op": "<=", "right_value": 0.9}
    ]
    cfg = scenario_config_from_dict(raw)
    with pytest.raises(ValueError, match="independent"):
        plan_campaign(
            cfg,
            question=study.QUESTION,
            requirements=study.REQUIREMENTS,
            target=0.99,
            confidence=0.95,
            source={"name": "conditioned"},
        )


def test_real_campaign_replay_retrospective_margins_and_corruption(tmp_path, monkeypatch):
    root = tmp_path / "example"
    study.prepare(root, n=2, seed=3, workers=1)
    packet = study.run(root)
    assert packet["counts"]["eligible"] == 2
    assert packet["decision"] == "not_demonstrated"
    assert packet["counts"]["failed"] > 0
    audit = audit_file(root / "assessment.json")
    assert audit["valid"], audit["issues"]
    assert audit["lower_bound"] == pytest.approx(packet["lower_bound"], abs=1e-14)
    assert packet["lower_bound"] == pytest.approx(1 - 0.95**0.5)

    def no_runner(*args, **kwargs):
        pytest.fail("replay must not run a simulator")

    monkeypatch.setattr(study.subprocess, "run", no_runner)
    moved = root.rename(tmp_path / "moved")
    assert study.verify(moved) == packet
    run = moved / "runs/mc_run_0000"
    retrospective = study.reassess(run, tmp_path / "retained")
    assert retrospective["lower_bound"] is None
    assert retrospective["findings"][0]["results"][-1]["margin"] == -2250
    assert study.verify(tmp_path / "retained") == retrospective

    checkpoint = moved / "runs/mc_checkpoints/iteration_0000.json"
    original = checkpoint.read_bytes()
    checkpoint.write_text("{}")
    with pytest.raises(ValueError, match="evidence changed"):
        study.verify(moved)
    checkpoint.write_bytes(original)
    for name in ("effective_config.json", "spacecraft_resources.json", "review/run.sqlite"):
        file = run / name
        original = file.read_bytes()
        file.write_bytes(b"{}")
        with pytest.raises(ValueError, match="evidence changed"):
            study.verify(moved)
        file.write_bytes(original)

    records = run / "spacecraft_resource_records.json"
    changed = json.loads(records.read_text())
    changed["records"]["resource_loads"][0]["requested_w"] = 1000
    records.write_text(json.dumps(changed))
    assert extract_metrics(run)["compute"]["served_fraction"] is None
    history = run / "spacecraft_resources.json"
    changed = json.loads(history.read_text())
    changed["objects"]["spacecraft"][100]["battery_energy_wh"] += 0.01
    history.write_text(json.dumps(changed))
    assert any("battery energy residual" in issue for issue in audit_file(moved / "assessment.json")["issues"])
    changed["objects"]["spacecraft"].pop()
    history.write_text(json.dumps(changed))
    metrics = extract_metrics(run)
    assert metrics["battery"]["minimum_soc"] is None
    assert metrics["thermal"]["peak_temperature_k"] is None


def test_retained_substep_peak_and_late_charge_failure(tmp_path: Path):
    config = yaml.safe_load(study.computing.CONFIG.read_text())
    config["simulator"].update(duration_s=750, dt_s=375)
    (tmp_path / "effective_config.json").write_text(json.dumps(config))
    rows = [
        {
            "time_s": t,
            "battery_soc": soc,
            "thermal_node.payload.temperature_k": 334.9,
            "resource_control.compute_payload.peak_temperature_k": peak,
        }
        for t, soc, peak in [(0, 0.95, 334.9), (375, 0.4, 334.9), (750, 0.19, 335.1)]
    ]
    (tmp_path / "spacecraft_resources.json").write_text(json.dumps({"objects": {"spacecraft": rows}}))
    e = extract_metrics(tmp_path)
    assert e["battery"]["minimum_soc"] == 0.19
    assert e["thermal"]["peak_temperature_k"] == 335.1
    assert e["compute"]["served_fraction"] is None
