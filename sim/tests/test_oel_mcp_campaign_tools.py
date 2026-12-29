from __future__ import annotations

import json
from pathlib import Path

import yaml

from integrations.oel_mcp import campaign_tools
from integrations.oel_mcp.campaign_tools import CAMPAIGN_TOOL_CONTRACTS
from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers


def test_campaign_registry_contains_bounded_campaign_and_bench_lifecycle() -> None:
    ids = {contract.tool_id for contract in CAMPAIGN_TOOL_CONTRACTS}
    assert ids == {
        "oel.plan_campaign.v1",
        "oel.validate_campaign.v1",
        "oel.run_campaign.v1",
        "oel.inspect_campaign.v1",
        "oel.plan_controller_bench.v1",
        "oel.validate_controller_bench.v1",
        "oel.run_controller_bench.v1",
        "oel.inspect_controller_bench.v1",
    }
    for contract in CAMPAIGN_TOOL_CONTRACTS:
        assert contract.deployment_profiles == ("public_local",)
        assert contract.input_schema["additionalProperties"] is False
        assert "handling" in contract.input_schema["required"]
        assert contract.result_schema["type"] == "object"


def test_campaign_effect_annotations_match_lifecycle() -> None:
    contracts = {contract.tool_id: contract for contract in CAMPAIGN_TOOL_CONTRACTS}
    for tool_id in (
        "oel.plan_campaign.v1",
        "oel.validate_campaign.v1",
        "oel.inspect_campaign.v1",
        "oel.plan_controller_bench.v1",
        "oel.validate_controller_bench.v1",
        "oel.inspect_controller_bench.v1",
    ):
        assert contracts[tool_id].writes is False
        assert contracts[tool_id].executes is False
    for tool_id in ("oel.run_campaign.v1", "oel.run_controller_bench.v1"):
        assert contracts[tool_id].writes is True
        assert contracts[tool_id].executes is True


def test_source_checkout_contains_campaign_inputs() -> None:
    root = Path(__file__).resolve().parents[2]
    # Use public-surface fixtures only.  The MCP adapter must not make a
    # private Pro sensitivity example part of the export's source contract.
    assert (root / "configs/automation_smoke.yaml").is_file()
    assert (root / "configs/controller_bench_attitude.yaml").is_file()


def _handler(root: Path, tmp_path: Path) -> PublicOELMCPHandlers:
    return PublicOELMCPHandlers(
        profile="public_local",
        read_roots=(root, tmp_path),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(
            trust_approval_ids=frozenset({"test-trust"}),
            execution_approval_ids=frozenset({"test-execute"}),
        ),
    )


def _handling() -> dict[str, str]:
    return {"marking": "public", "release_scope": "public", "owner": "pytest"}


def test_normal_registry_runs_tiny_monte_carlo_and_config_queue(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    source = yaml.safe_load((root / "configs/automation_smoke.yaml").read_text(encoding="utf-8"))
    source["scenario_name"] = "mcp_tiny_monte_carlo"
    mc_output = tmp_path / "mc"
    source["outputs"]["output_dir"] = str(mc_output)
    source["outputs"]["monte_carlo"] = {
        "save_iteration_summaries": False,
        "save_aggregate_summary": True,
        "save_histograms": False,
        "display_histograms": False,
        "save_raw_runs": False,
    }
    source["analysis"] = {
        "enabled": True,
        "study_type": "monte_carlo",
        "execution": {"parallel_enabled": False, "parallel_workers": 1},
        "monte_carlo": {
            "iterations": 1,
            "base_seed": 7,
            "variations": [{"parameter_path": "simulator.duration_s", "mode": "choice", "options": [1.0]}],
        },
    }
    mc_config = tmp_path / "tiny_mc.yaml"
    mc_config.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")
    handler = _handler(root, tmp_path)
    common = {
        "config_path": str(mc_config),
        "output_dir": str(mc_output),
        "resource_profile": "laptop-safe",
        "handling": _handling(),
    }
    validated = handler.call(
        "oel.validate_campaign.v1",
        {**common, "trust_plugins": True, "trust_approval": {"approval_id": "test-trust", "scope": "trust"}},
    )
    assert validated["status"] == "completed"
    assert validated["result"]["execution_ready"] is True
    executed = handler.call(
        "oel.run_campaign.v1",
        {
            **common,
            "validation_id": validated["result"]["identity"]["validation_id"],
            "trust_approval": {"approval_id": "test-trust", "scope": "trust"},
            "approval": {"approval_id": "test-execute", "scope": "execute"},
        },
    )
    assert executed["status"] == "completed"
    assert executed["result"]["workflow"] == "monte_carlo"
    assert (mc_output / "mcp_execution_manifest.json").is_file()

    queue_output = tmp_path / "queue"
    queue_config = tmp_path / "queue.yaml"
    queue_config.write_text(
        yaml.safe_dump(
            {
                "name": "mcp_tiny_queue",
                "execution": {"mode": "serial", "max_workers": 1, "validate_first": True},
                "outputs": {"root": str(queue_output), "include_payloads": False},
                "runs": [{"name": "smoke", "config": str(root / "configs/automation_smoke.yaml")}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    queue_common = {**common, "config_path": str(queue_config), "output_dir": str(queue_output)}
    queue_validation = handler.call(
        "oel.validate_campaign.v1",
        {**queue_common, "trust_plugins": True, "trust_approval": {"approval_id": "test-trust", "scope": "trust"}},
    )
    assert queue_validation["result"]["workflow"] == "config_queue"
    queue_result = handler.call(
        "oel.run_campaign.v1",
        {
            **queue_common,
            "validation_id": queue_validation["result"]["identity"]["validation_id"],
            "trust_approval": {"approval_id": "test-trust", "scope": "trust"},
            "approval": {"approval_id": "test-execute", "scope": "execute"},
        },
    )
    assert queue_result["status"] == "completed"
    assert queue_result["result"]["workflow"] == "config_queue"
    assert (queue_output / "campaign_summary.json").is_file()


def test_normal_registry_runs_staged_tiny_controller_bench(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    root = Path(__file__).resolve().parents[2]
    source = yaml.safe_load((root / "configs/controller_bench_attitude.yaml").read_text(encoding="utf-8"))
    output = tmp_path / "bench"
    source["output_dir"] = str(output)
    source["variants"] = list(source["variants"][:1])
    source["cases"] = list(source["cases"][:1])
    source["cases"][0]["config_path"] = str((root / "configs/controller_bench_attitude_case_nominal.yaml").resolve())
    source["engineering"] = {"enabled": False}
    source["save_run_payloads"] = False
    suite = tmp_path / "tiny_bench.yaml"
    suite.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")
    handler = _handler(root, tmp_path)
    common = {
        "suite_path": str(suite),
        "output_dir": str(output),
        "trust_plugins": True,
        "trust_approval": {"approval_id": "test-trust", "scope": "trust"},
        "handling": _handling(),
    }
    validation = handler.call("oel.validate_controller_bench.v1", common)
    assert validation["status"] == "completed"
    assert validation["result"]["execution_ready"] is True
    run_args = {key: value for key, value in common.items() if key != "trust_plugins"}
    run_args.update({
        "validation_id": validation["result"]["validation_id"],
        "approval": {"approval_id": "test-execute", "scope": "execute"},
    })
    result = handler.call("oel.run_controller_bench.v1", run_args)
    assert result["status"] == "completed"
    assert result["result"]["status"] == "completed"
    assert (output / "controller_bench_summary.json").is_file()
    assert (output / "mcp_execution_manifest.json").is_file()
    assert not (output / ".matplotlib").exists()
    packet_path = output / "agent_evidence_packet.json"
    packet_before = packet_path.read_bytes() if packet_path.is_file() else None
    inspected = handler.call(
        "oel.inspect_controller_bench.v1",
        {"output_dir": str(output), "handling": _handling()},
    )
    assert inspected["status"] == "completed"
    assert inspected["result"]["output_dir"] == str(output)
    assert (packet_path.read_bytes() if packet_path.is_file() else None) == packet_before


def test_campaign_resource_plan_and_partial_status_are_aggregate() -> None:
    estimate = {"risk": "safe", "action": "proceed", "steps_per_run": 11}
    plan = campaign_tools._scenario_resource_plan(
        estimate,
        {"scheduled_runs": 4, "total_steps": 44, "max_steps_per_run": 11},
    )
    assert plan["scheduled_runs"] == 4
    assert plan["total_steps"] == 44
    assert plan["max_steps_per_run"] == 11

    assert campaign_tools._campaign_result_status(
        {"summary": {"run_count": 3, "executed_count": 2, "failed_count": 1}},
        "config_queue",
        ["campaign_summary.json"],
    ) == "partial"
    assert campaign_tools._campaign_result_status(
        {"aggregate_stats": {"runs_requested": 3, "runs_executed": 3}},
        "monte_carlo",
        ["master_monte_carlo_summary.json"],
    ) == "completed"


def test_controller_bench_validation_binds_compare_selection(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    source = yaml.safe_load((root / "configs/controller_bench_attitude.yaml").read_text(encoding="utf-8"))
    output = tmp_path / "bench-selection"
    source["output_dir"] = str(output)
    source["variants"] = list(source["variants"][:2])
    source["cases"] = list(source["cases"][:1])
    source["cases"][0]["config_path"] = str((root / "configs/controller_bench_attitude_case_nominal.yaml").resolve())
    source["engineering"] = {"enabled": False}
    source["save_run_payloads"] = False
    suite = tmp_path / "bench-selection.yaml"
    suite.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")
    handler = _handler(root, tmp_path)
    common = {
        "suite_path": str(suite),
        "output_dir": str(output),
        "trust_plugins": True,
        "trust_approval": {"approval_id": "test-trust", "scope": "trust"},
        "handling": _handling(),
    }
    all_variants = handler.call("oel.validate_controller_bench.v1", common)
    selected_variant = str(source["variants"][0]["name"])
    one_variant = handler.call(
        "oel.validate_controller_bench.v1",
        {**common, "compare_names": [selected_variant]},
    )
    assert all_variants["status"] == one_variant["status"] == "completed"
    assert all_variants["result"]["validation_id"] != one_variant["result"]["validation_id"]
    assert all_variants["result"]["resource_estimate"]["scheduled_runs"] == 2
    assert one_variant["result"]["resource_estimate"]["scheduled_runs"] == 1


def test_campaign_inspect_reports_manifest_partial_status(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "partial-campaign"
    output.mkdir()
    (output / "mcp_execution_manifest.json").write_text(
        json.dumps({"status": "partial", "artifacts_complete": False}),
        encoding="utf-8",
    )
    inspected = _handler(root, tmp_path).call(
        "oel.inspect_campaign.v1",
        {"output_dir": str(output), "handling": _handling()},
    )
    assert inspected["status"] == "partial"
    assert inspected["result"]["status"] == "partial"
    assert inspected["evidence"]["complete"] is False


def test_controller_bench_inspect_uses_sealed_snapshot_without_packet_write(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "partial-bench"
    output.mkdir()
    (output / "mcp_execution_manifest.json").write_text(
        json.dumps({"status": "partial", "artifacts_complete": False}),
        encoding="utf-8",
    )
    inspected = _handler(root, tmp_path).call(
        "oel.inspect_controller_bench.v1",
        {"output_dir": str(output), "handling": _handling()},
    )
    assert inspected["status"] == "partial"
    assert inspected["result"]["status"] == "partial"
    assert inspected["evidence"]["complete"] is False
    assert not (output / "agent_evidence_packet.json").exists()


def test_cancelled_campaign_and_bench_use_partial_mcp_status(tmp_path: Path) -> None:
    from jsonschema import Draft202012Validator

    output = tmp_path / "cancelled"
    output.mkdir()
    (output / "mcp_execution_manifest.json").write_text(
        json.dumps({"status": "cancelled", "cancelled": True, "artifacts_complete": False}),
        encoding="utf-8",
    )
    handler = _handler(Path(__file__).resolve().parents[2], tmp_path)
    for tool_id in ("oel.inspect_campaign.v1", "oel.inspect_controller_bench.v1"):
        result = handler.call(tool_id, {"output_dir": str(output), "handling": _handling()})
        assert result["result"]["status"] == "cancelled"
        assert result["status"] == result["audit"]["status"] == "partial"
        assert result["evidence"]["complete"] is False
        Draft202012Validator(handler.contracts[tool_id].mcp_definition()["outputSchema"]).validate(result)
