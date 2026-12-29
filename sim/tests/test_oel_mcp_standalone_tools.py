from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from integrations.oel_mcp.standalone_tools import (
    STANDALONE_TOOL_CONTRACTS,
    STANDALONE_TOOL_IDS,
)
from sim.analysis.orbit_history_product import ORBIT_HISTORY_PRODUCT_SCHEMA, orbit_history_semantic_sha256
from sim.analysis.spacecraft_power import power_history_from_mapping, power_history_to_dict

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_HANDLING = {"marking": "PUBLIC_TEST", "release_scope": "public"}
EXECUTE_APPROVAL = {"approval_id": "standalone-execute", "scope": "execute"}


def _handlers(tmp_path: Path) -> PublicOELMCPHandlers:
    return PublicOELMCPHandlers(
        read_roots=(ROOT, tmp_path),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(
            write_approval_ids=frozenset({"standalone-write"}),
            execution_approval_ids=frozenset({"standalone-execute"}),
        ),
    )


def _history_payload() -> dict[str, object]:
    return {
        "schema_version": "oel.spacecraft_power_history.v1",
        "asset_id": "SAT-A",
        "epoch_jd_utc": 2461041.5,
        "frame": "ECI",
        "product_kind": "test_history",
        "state_provider_id": "test_provider",
        "attitude_source_kind": "not_required",
        "attitude_provider_id": None,
        "refinement_source": "test_fixture",
        "samples": [
            {
                "time_s": 0.0,
                "position_eci_km": [6878.0, 0.0, 0.0],
                "velocity_eci_km_s": [0.0, 7.6, 0.0],
                "attitude_quat_bn": None,
            },
            {
                "time_s": 6000.0,
                "position_eci_km": [6878.0, 0.0, 0.0],
                "velocity_eci_km_s": [0.0, 7.6, 0.0],
                "attitude_quat_bn": None,
            },
        ],
    }


@pytest.fixture
def generated_source_chain(tmp_path: Path) -> Path:
    root = tmp_path / "source-chain"
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples/python/mission_scheduling_source_chain.py"), "--output-root", str(root)],
        cwd=ROOT,
        env={
            **os.environ,
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(tmp_path / "matplotlib"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "NUMBA_CACHE_DIR": "/private/tmp/oel-mcp-standalone-numba",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return root


def test_standalone_contract_ids_are_unique_and_public_local() -> None:
    assert len(STANDALONE_TOOL_IDS) == len(set(STANDALONE_TOOL_IDS))
    assert len(STANDALONE_TOOL_CONTRACTS) == len(STANDALONE_TOOL_IDS)
    assert all(contract.deployment_profiles == ("public_local",) for contract in STANDALONE_TOOL_CONTRACTS)
    assert all(contract.install_profile == "mcp" for contract in STANDALONE_TOOL_CONTRACTS)


def test_effectful_standalone_contracts_require_operator_approval() -> None:
    for contract in STANDALONE_TOOL_CONTRACTS:
        required = set(contract.input_schema.get("required", ()))
        if contract.writes or contract.executes:
            assert "approval" in required
            assert contract.limits["operator_approval_required"] is True
        else:
            assert "approval" not in required


def test_standalone_input_defaults_satisfy_their_field_schemas() -> None:
    from jsonschema import Draft202012Validator

    for contract in STANDALONE_TOOL_CONTRACTS:
        for name, field in contract.input_schema["properties"].items():
            if "default" in field:
                assert Draft202012Validator(field).is_valid(field["default"]), (contract.tool_id, name)


def test_standalone_result_schemas_retain_status() -> None:
    for contract in STANDALONE_TOOL_CONTRACTS:
        assert "status" in contract.result_schema["required"]
        assert contract.result_schema["additionalProperties"] is True


def test_each_standalone_family_validates_through_the_public_handler(tmp_path: Path) -> None:
    history = tmp_path / "history.json"
    history.write_text(json.dumps(_history_payload()), encoding="utf-8")
    handler = _handlers(tmp_path)
    cases = (
        ("oel.validate_constellation_design.v1", ROOT / "examples/constellation_design/public_walker_ground_network_trade.json", "problem_path"),
        ("oel.validate_orbit_lifetime.v1", ROOT / "examples/orbit_lifetime/public_low_orbit_decay_problem.json", "problem_path"),
        ("oel.validate_orbit_lifetime_comparison.v1", ROOT / "examples/orbit_lifetime/public_atmosphere_comparison.json", "comparison_path"),
        ("oel.validate_spacecraft_power.v1", ROOT / "examples/spacecraft_power/public_schedule_power_problem.json", "problem_path"),
        ("oel.validate_mission_scheduling.v1", ROOT / "examples/mission_scheduling/public_two_asset_collection_problem.json", "problem_path"),
        ("oel.validate_conjunction_assessment.v1", ROOT / "examples/conjunction/synthetic_crossing.json", "problem_path"),
        ("oel.validate_collection_opportunities.v1", ROOT / "examples/collection/public_equatorial_optical_collection.json", "problem_path"),
    )
    for tool_id, path, argument_name in cases:
        arguments: dict[str, object] = {
            argument_name: str(path),
            "handling": PUBLIC_HANDLING,
        }
        if tool_id == "oel.validate_spacecraft_power.v1":
            arguments["history_path"] = str(history)
        response = handler.call(tool_id, arguments)
        assert response["status"] == "completed", (tool_id, response)
        assert response["result"]["status"] == "valid", (tool_id, response)


def test_constellation_optimizer_solves_and_replays_public_shipped_problem(tmp_path: Path) -> None:
    handler = _handlers(tmp_path)
    problem = ROOT / "examples/workflows/pro_constellation_optimization/problem.json"
    validated = handler.call(
        "oel.validate_constellation_optimization.v1",
        {"problem_path": str(problem), "handling": PUBLIC_HANDLING},
    )
    assert validated["status"] == "completed", validated
    assert validated["result"]["status"] == "valid", validated
    assert validated["result"]["resource_estimate"]["candidate_count"] == 8

    output = tmp_path / "constellation-optimization-evidence"
    solved = handler.call(
        "oel.run_constellation_optimization.v1",
        {
            "problem_path": str(problem),
            "output_dir": str(output),
            "handling": PUBLIC_HANDLING,
            "approval": EXECUTE_APPROVAL,
        },
    )
    assert solved["status"] == "completed", solved
    assert solved["result"]["status"] == "completed", solved
    assert solved["result"]["recommended_design_id"]
    assert (output / "constellation_optimization_manifest.json").is_file()

    replayed = handler.call(
        "oel.replay_constellation_optimization.v1",
        {
            "evidence_dir": str(output),
            "handling": PUBLIC_HANDLING,
            "approval": EXECUTE_APPROVAL,
        },
    )
    assert replayed["status"] == "completed", replayed
    assert replayed["result"]["status"] == "verified", replayed


def test_input_cap_is_enforced_before_family_validation(tmp_path: Path) -> None:
    handler = _handlers(tmp_path)
    response = handler.call(
        "oel.validate_constellation_design.v1",
        {
            "problem_path": str(ROOT / "examples/constellation_design/public_walker_ground_network_trade.json"),
            "max_file_bytes": 1,
            "handling": PUBLIC_HANDLING,
        },
    )
    assert response["status"] == "failed"
    assert response["result"] is None
    assert "exceed" in response["error"]["message"].lower()


def test_json_inputs_reject_duplicate_fields_before_normalization(tmp_path: Path) -> None:
    problem = tmp_path / "duplicate.json"
    problem.write_text(
        '{"schema_version":"oel.constellation_design_problem.v1",'
        '"schema_version":"oel.constellation_design_problem.v1"}',
        encoding="utf-8",
    )
    response = _handlers(tmp_path).call(
        "oel.validate_constellation_design.v1",
        {"problem_path": str(problem), "handling": PUBLIC_HANDLING},
    )
    assert response["status"] == "failed"
    assert response["result"] is None
    assert "finite utf-8 json object" in response["error"]["message"].lower()


def test_source_bound_schedule_uses_nested_authorized_inputs_and_rejects_escape(
    generated_source_chain: Path, tmp_path: Path
) -> None:
    handler = _handlers(tmp_path)
    plan_path = generated_source_chain / "source_plan.json"
    response = handler.call(
        "oel.run_mission_scheduling_from_sources.v1",
        {
            "source_plan_path": str(plan_path),
            "output_dir": str(tmp_path / "schedule-evidence"),
            "handling": PUBLIC_HANDLING,
            "approval": EXECUTE_APPROVAL,
        },
    )
    assert response["status"] == "completed", response
    assert response["result"]["status"] == "completed", response
    assert (tmp_path / "schedule-evidence").is_dir()

    tampered = json.loads(plan_path.read_text(encoding="utf-8"))
    tampered["collection_sources"][0]["path"] = "../outside.json"
    tampered_path = tmp_path / "tampered-source-plan.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    rejected = handler.call(
        "oel.run_mission_scheduling_from_sources.v1",
        {
            "source_plan_path": str(tampered_path),
            "output_dir": str(tmp_path / "rejected-evidence"),
            "handling": PUBLIC_HANDLING,
            "approval": EXECUTE_APPROVAL,
        },
    )
    assert rejected["status"] == "failed"
    assert "normalized relative" in rejected["error"]["message"]
    assert not (tmp_path / "rejected-evidence").exists()


def test_conjunction_and_collection_outputs_have_authoritative_replay(tmp_path: Path) -> None:
    handler = _handlers(tmp_path)
    for tool_id, replay_id, problem in (
        (
            "oel.assess_conjunction.v1",
            "oel.replay_conjunction.v1",
            ROOT / "examples/conjunction/synthetic_crossing.json",
        ),
        (
            "oel.assess_collection_opportunities.v1",
            "oel.replay_collection_opportunities.v1",
            ROOT / "examples/collection/public_equatorial_optical_collection.json",
        ),
    ):
        evidence_path = tmp_path / f"{tool_id.rsplit('.', 2)[1]}.json"
        assessed = handler.call(
            tool_id,
            {
                "problem_path": str(problem),
                "output_path": str(evidence_path),
                "handling": PUBLIC_HANDLING,
                "approval": EXECUTE_APPROVAL,
            },
        )
        assert assessed["status"] == "completed", assessed
        replayed = handler.call(
            replay_id,
            {
                "problem_path": str(problem),
                "evidence_path": str(evidence_path),
                "handling": PUBLIC_HANDLING,
                "approval": EXECUTE_APPROVAL,
            },
        )
        assert replayed["status"] == "completed", replayed
        assert replayed["result"]["status"] == "verified", replayed


def test_conjunction_incomplete_search_window_is_partial_evidence(tmp_path: Path) -> None:
    problem = json.loads((ROOT / "examples/conjunction/synthetic_crossing.json").read_text(encoding="utf-8"))
    problem["name"] = "boundary_window"
    problem["duration_s"] = 20.0
    problem["screening_objects"] = []
    problem["avoidance_candidates"] = []
    problem["primary"]["initial_state_eci_km_km_s"] = [7100.0, 0.0, 0.0, -1.0, 0.0, 0.0]
    problem["secondary"]["initial_state_eci_km_km_s"] = [7000.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    problem_path = tmp_path / "boundary-conjunction.json"
    problem_path.write_text(json.dumps(problem), encoding="utf-8")

    response = _handlers(tmp_path).call(
        "oel.assess_conjunction.v1",
        {
            "problem_path": str(problem_path),
            "output_path": str(tmp_path / "boundary-evidence.json"),
            "handling": PUBLIC_HANDLING,
            "approval": EXECUTE_APPROVAL,
        },
    )
    assert response["status"] == "partial", response
    assert response["result"]["status"] == "incomplete_search_window", response
    assert response["evidence"]["complete"] is False


def test_collection_replay_rejects_history_with_a_different_retained_digest(tmp_path: Path) -> None:
    problem = json.loads(
        (ROOT / "examples/collection/public_equatorial_optical_collection.json").read_text(encoding="utf-8")
    )
    problem["spacecraft"]["asset_id"] = "SAT-A"
    problem["spacecraft"]["initial_state_eci_km_km_s"] = [6878.0, 0.0, 0.0, 0.0, 7.6, 0.0]
    problem_path = tmp_path / "collection-problem.json"
    problem_path.write_text(json.dumps(problem), encoding="utf-8")

    history_payload = {
        "schema_version": "oel.spacecraft_power_history.v1",
        "asset_id": "SAT-A",
        "epoch_jd_utc": 2451545.0,
        "frame": "ECI",
        "product_kind": "test_history",
        "state_provider_id": "test_provider",
        "attitude_source_kind": "not_required",
        "attitude_provider_id": None,
        "refinement_source": "test_fixture",
        "samples": [
            {
                "time_s": 0.0,
                "position_eci_km": [6878.0, 0.0, 0.0],
                "velocity_eci_km_s": [0.0, 7.6, 0.0],
                "attitude_quat_bn": None,
            },
            {
                "time_s": 600.0,
                "position_eci_km": [6878.0, 0.0, 0.0],
                "velocity_eci_km_s": [0.0, 7.6, 0.0],
                "attitude_quat_bn": None,
            },
        ],
    }
    history = power_history_from_mapping(history_payload)
    normalized = power_history_to_dict(history)
    history_bytes = (json.dumps(normalized, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    history_dir = tmp_path / "orbit-history"
    history_dir.mkdir()
    (history_dir / "normalized_history.json").write_bytes(history_bytes)
    (history_dir / "orbit_history_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": ORBIT_HISTORY_PRODUCT_SCHEMA,
                "status": "verified",
                "asset_id": history.object_id,
                "epoch_jd_utc": history.initial_jd_utc,
                "frame": "eci",
                "sample_count": len(history.times_s),
                "history_semantic_sha256": orbit_history_semantic_sha256(history),
                "history_file_sha256": hashlib.sha256(history_bytes).hexdigest(),
                "source_review_sha256": "a" * 64,
                "source_config_sha256": "b" * 64,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    evidence_path = tmp_path / "collection-evidence.json"
    evidence_path.write_text(
        json.dumps(
            {
                "schema_version": "oel.collection_opportunity_evidence.v1",
                "orbit_history_semantic_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )

    response = _handlers(tmp_path).call(
        "oel.replay_collection_opportunities.v1",
        {
            "problem_path": str(problem_path),
            "evidence_path": str(evidence_path),
            "orbit_history_dir": str(history_dir),
            "handling": PUBLIC_HANDLING,
            "approval": EXECUTE_APPROVAL,
        },
    )
    assert response["status"] == "failed", response
    assert "semantic digest" in response["error"]["message"].lower()


def test_effectful_contracts_expose_bounded_input_and_output_policies() -> None:
    bounded_ids = {
        "oel.run_constellation_optimization.v1",
        "oel.replay_constellation_optimization.v1",
        "oel.run_constellation_design.v1",
        "oel.run_orbit_lifetime.v1",
        "oel.run_orbit_lifetime_comparison.v1",
        "oel.run_spacecraft_power.v1",
        "oel.run_mission_scheduling.v1",
        "oel.run_mission_scheduling_from_sources.v1",
        "oel.assess_conjunction.v1",
        "oel.assess_collection_opportunities.v1",
        "oel.replay_conjunction.v1",
        "oel.replay_collection_opportunities.v1",
    }
    by_id = {contract.tool_id: contract for contract in STANDALONE_TOOL_CONTRACTS}
    for tool_id in bounded_ids:
        contract = by_id[tool_id]
        assert contract.input_schema["properties"]["max_file_bytes"]["maximum"] == 128 * 1024 * 1024
        assert contract.limits["operator_approval_required"] is True
        assert contract.limits["external_communication"] is False
