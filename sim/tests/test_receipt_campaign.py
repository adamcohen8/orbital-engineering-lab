"""Focused tests for the v1.6 campaign identity and evidence contract."""

from __future__ import annotations

import json
from pathlib import Path

from sim.config import scenario_config_from_dict
from sim.execution.monte_carlo_preparation import prepare_monte_carlo_runs
from sim.execution.sensitivity import prepare_sensitivity_runs
from sim.receipts import campaign
from sim.receipts.scenario import resolve


def _monte_carlo_study(tmp_path: Path) -> dict:
    return {
        "scenario_name": "receipt_mc",
        "simulator": {"duration_s": 1.0, "dt_s": 1.0},
        "outputs": {"mode": "save", "output_dir": str(tmp_path / "runs")},
        "analysis": {
            "enabled": True,
            "study_type": "monte_carlo",
            "monte_carlo": {
                "iterations": 3,
                "base_seed": 41,
                "max_attempts": 4,
                "variations": [
                    {
                        "parameter_path": "simulator.duration_s",
                        "mode": "choice",
                        "options": [1.0, 2.0],
                    }
                ],
            },
        },
    }


def test_prepare_is_loader_compatible_idempotent_and_nonmutating(tmp_path: Path) -> None:
    raw = _monte_carlo_study(tmp_path)
    before = json.loads(json.dumps(raw))
    frozen = campaign.prepare(raw)

    assert raw == before
    plan = frozen["metadata"][campaign.PREPARATION_KEY]
    assert plan["schema"] == campaign.PREPARATION_SCHEMA
    assert plan["case_count"] == 3
    assert len(plan["campaign_sha256"]) == 64
    assert campaign.prepare(frozen) == frozen

    cfg = scenario_config_from_dict(frozen)
    assert cfg.metadata[campaign.PREPARATION_KEY]["campaign_sha256"] == plan["campaign_sha256"]


def test_case_id_and_retry_seed_are_stable_across_mapping_order(tmp_path: Path) -> None:
    raw = _monte_carlo_study(tmp_path)
    reordered = {
        "analysis": raw["analysis"],
        "outputs": raw["outputs"],
        "simulator": raw["simulator"],
        "scenario_name": raw["scenario_name"],
    }
    first = campaign.prepare(raw)
    second = campaign.prepare(reordered)
    assert (
        first["metadata"][campaign.PREPARATION_KEY]["campaign_sha256"]
        == second["metadata"][campaign.PREPARATION_KEY]["campaign_sha256"]
    )
    assert campaign.case_id(first, 2) == campaign.case_id(second, 2)
    assert campaign.case_seed(first, 2) == 43
    assert campaign.case_seed(first, 2, attempt=1) == campaign.case_seed(second, 2, attempt=1)
    assert campaign.case_seed(first, 2, attempt=1) != campaign.case_seed(first, 2, attempt=2)


def test_authored_and_resolved_campaigns_share_identity(tmp_path: Path) -> None:
    """Defaults and output relocation must not fork a transferred campaign."""

    raw = {
        "scenario_name": "receipt_sens",
        "simulator": {"duration_s": 1.0, "dt_s": 1.0},
        "outputs": {"output_dir": str(tmp_path / "producer")},
        "analysis": {
            "enabled": True,
            "study_type": "sensitivity",
            "sensitivity": {
                "method": "one_at_a_time",
                "parameters": [{"parameter_path": "simulator.duration_s", "values": [1.0, 2.0]}],
            },
        },
    }
    cfg = scenario_config_from_dict(raw)
    resolved, _effective, _limitations = resolve(raw, cfg, tmp_path)
    resolved["outputs"]["output_dir"] = str(tmp_path / "recipient")

    authored_plan = campaign.prepare(raw)["metadata"][campaign.PREPARATION_KEY]
    resolved_plan = campaign.prepare(resolved)["metadata"][campaign.PREPARATION_KEY]
    assert authored_plan["study_sha256"] == resolved_plan["study_sha256"]
    assert authored_plan["campaign_sha256"] == resolved_plan["campaign_sha256"]
    assert [campaign.case_id(authored_plan, i) for i in range(2)] == [
        campaign.case_id(resolved_plan, i) for i in range(2)
    ]


def test_preparation_owners_attach_case_identity_and_regeneration(tmp_path: Path) -> None:
    raw = _monte_carlo_study(tmp_path)
    frozen = campaign.prepare(raw)
    cfg = scenario_config_from_dict(frozen)
    prepared = prepare_monte_carlo_runs(cfg=cfg, root=cfg.to_dict(), outdir=tmp_path / "runs")
    assert [item["case_id"] for item in prepared] == [campaign.case_id(frozen, i) for i in range(3)]
    selected = campaign.regenerate_case(frozen, 1, output_dir=tmp_path / "regenerated")
    assert selected["case_index"] == 1
    assert selected["case_id"] == prepared[1]["case_id"]
    assert selected["config_dict"]["outputs"]["output_dir"].endswith("mc_run_0001")


def test_sensitivity_preparation_attaches_case_identity(tmp_path: Path) -> None:
    raw = {
        "simulator": {"duration_s": 1.0, "dt_s": 1.0},
        "analysis": {
            "enabled": True,
            "study_type": "sensitivity",
            "sensitivity": {
                "method": "one_at_a_time",
                "parameters": [{"parameter_path": "simulator.duration_s", "values": [1.0, 2.0]}],
            },
        },
        "outputs": {"output_dir": str(tmp_path / "sensitivity")},
    }
    frozen = campaign.prepare(raw)
    cfg = scenario_config_from_dict(frozen)
    prepared = prepare_sensitivity_runs(
        cfg=cfg,
        root=cfg.to_dict(),
        outdir=tmp_path / "sensitivity",
        sensitivity_method="one_at_a_time",
    )
    assert len(prepared) == 2
    assert [item["case_id"] for item in prepared] == [campaign.case_id(frozen, i) for i in range(2)]
    assert all(item["case_seed"] is None for item in prepared)


def test_child_receipt_binds_retained_case_without_absolute_case_path(tmp_path: Path) -> None:
    frozen = campaign.prepare(_monte_carlo_study(tmp_path))
    child = campaign.child_receipt(
        frozen,
        {
            "iteration": 1,
            "seed": 42,
            "config_hash": "a" * 64,
            "status": "completed",
            "pass": False,
            "sampled_parameters": {"simulator.duration_s": 2.0},
            "failure_reasons": ["gate"],
            "full_review": "mc_run_0001/review/run.sqlite",
        },
        retained=True,
        output_dir=tmp_path,
    )
    assert child["schema"] == campaign.CHILD_SCHEMA
    assert child["case_id"] == campaign.case_id(frozen, 1)
    assert child["passed"] is False
    assert child["full_review"] == "mc_run_0001/review/run.sqlite"
    assert "output_root" not in child
    assert len(child["sha256"]) == 64


def test_evidence_reads_real_sensitivity_handoff_shape(tmp_path: Path) -> None:
    raw = _monte_carlo_study(tmp_path)
    raw["analysis"] = {
        "enabled": True,
        "study_type": "sensitivity",
        "sensitivity": {
            "method": "lhs",
            "samples": 6,
            "parameters": [{"parameter_path": "simulator.duration_s", "low": 1.0, "high": 10.0}],
        },
    }
    frozen = campaign.prepare(raw)
    cfg = scenario_config_from_dict(frozen)
    prepared = prepare_sensitivity_runs(
        cfg=cfg,
        root=cfg.to_dict(),
        outdir=tmp_path / "handoff",
        sensitivity_method="lhs",
    )
    assert len(prepared) == 6
    summary = {
        "scenario_name": cfg.scenario_name,
        "analysis": {"method": "lhs", "run_count": 6, "successful_run_count": 5, "failed_run_count": 1},
        "runs": [
            {"iteration": index, "status": "completed" if index < 5 else "failed", "seed": None} for index in range(6)
        ],
    }
    (tmp_path / "handoff").mkdir()
    (tmp_path / "handoff" / "master_analysis_sensitivity_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    observed = campaign.evidence(tmp_path / "handoff")
    assert observed["campaign_type"] == "sensitivity"
    assert observed["case_count_requested"] == 6
    assert observed["case_count_observed"] == 6
    assert observed["status_counts"] == {"completed": 5, "failed": 1}
    assert observed["artifacts"]["summary"]["path"] == "master_analysis_sensitivity_summary.json"
