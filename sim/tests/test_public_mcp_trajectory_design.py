from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers

HANDLING = {"marking": "PUBLIC", "release_scope": "public"}
PROBLEM = Path(__file__).resolve().parents[2] / "examples/trajectory_targeting/hohmann_apoapsis.json"


def test_public_transfer_can_validate_and_compute_without_a_write_root(tmp_path):
    policy = ExecutionApprovalPolicy(execution_approval_ids=frozenset({"orbital-transfer"}))
    engine = PublicOELMCPHandlers(read_roots=(PROBLEM.parent, tmp_path), write_roots=(), approval_policy=policy)
    args = {"problem_path": str(PROBLEM), "handling": HANDLING}
    validation = engine.call("oel.trajectory_design.validate.v1", args)
    assert validation["status"] == "completed", validation
    digest = validation["result"]["source_sha256"]
    run = {
        **args,
        "expected_source_sha256": digest,
        "numeric_backend": "python",
        "approval": {"scope": "execute", "approval_id": "orbital-transfer"},
    }
    propagated = engine.call("oel.trajectory_design.propagate.v1", run)
    assert propagated["status"] == "completed", propagated
    assert "final_state_eci_km_km_s" in propagated["result"]["evidence"]["execution"]
    assert engine._tool_readiness(engine.contracts["oel.trajectory_design.solve.v1"])["configuration_ready"]
    solved = engine.call("oel.trajectory_design.solve.v1", run)
    assert solved["status"] == "completed", solved
    assert solved["result"]["evidence"]["authoritative_repropagation"]["status"] == "verified"

    changed = engine.call("oel.trajectory_design.propagate.v1", {**run, "expected_source_sha256": "0" * 64})
    assert changed["status"] == "failed"
    with pytest.raises(PermissionError):
        engine.call("oel.trajectory_design.solve.v1", {**run, "approval": {"scope": "execute", "approval_id": "other"}})

    expensive = json.loads(PROBLEM.read_text())
    expensive["propagation"]["step_s"] = 1e-30
    path = tmp_path / "many-steps.json"
    path.write_text(json.dumps(expensive))
    rejected = engine.call("oel.trajectory_design.validate.v1", {**args, "problem_path": str(path)})
    assert rejected["status"] == "failed"
    assert "budget" in rejected["error"]["message"]


def test_public_config_field_lookup_and_profile():
    engine = PublicOELMCPHandlers()
    for args in ({}, {"query": "ephemeris model"}):
        response = engine.call("oel.scenario.config_help.v1", {"handling": HANDLING, **args})
        assert response["result"]["help"]
    restricted = PublicOELMCPHandlers(profile="direct_frontier_restricted")
    assert "oel.scenario.config_help.v1" not in restricted.contracts


def test_public_targeting_rejects_duplicate_json_fields(tmp_path):
    source = tmp_path / "duplicate.json"
    payload = PROBLEM.read_text(encoding="utf-8").replace(
        '"name": "public_hohmann_apoapsis_target",',
        '"name": "first", "name": "second",',
    )
    source.write_text(payload, encoding="utf-8")
    engine = PublicOELMCPHandlers(read_roots=(tmp_path,), write_roots=())

    response = engine.call(
        "oel.trajectory_design.validate.v1",
        {"problem_path": str(source), "handling": HANDLING},
    )

    assert response["status"] == "failed", response
    assert "finite utf-8 json object" in response["error"]["message"].lower()


@pytest.mark.parametrize("kind", ["apogee", "perigee", "two_burn"])
def test_public_impulsive_transfer_specs(kind, tmp_path):
    from math import sqrt

    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2

    inner, outer = 7200.0, 7800.0
    spec = {"schema_version": f"oel.trajectory_target.{kind}.v1", "max_coast_s": 7200}
    if kind == "two_burn":
        spec.update(initial_radius_km=inner, target_radius_km=outer)
    else:
        start, stop = (inner, outer) if kind == "apogee" else (outer, inner)
        spec.update(
            position_eci_km=[start, 0, 0],
            velocity_eci_km_s=[0, sqrt(EARTH_MU_KM3_S2 / start), 0],
            max_delta_v_m_s=300,
            coast_step_s=15,
            **{f"target_{kind}_radius_km": stop},
        )
    source = tmp_path / "transfer.json"
    source.write_text(json.dumps(spec))
    handler = PublicOELMCPHandlers(
        read_roots=(tmp_path,),
        write_roots=(),
        approval_policy=ExecutionApprovalPolicy(execution_approval_ids=frozenset({"orbit"})),
    )
    result = handler.call(
        "oel.trajectory_design.solve_impulsive_transfer.v1",
        {
            "spec_path": str(source),
            "approval": {"scope": "execute", "approval_id": "orbit"},
            "handling": HANDLING,
        },
    )
    assert result["status"] == "completed", result
    assert result["result"]["evidence"]["status"] == "converged"


def test_public_scalar_transfer_budget_includes_probes_and_verification(tmp_path):
    from math import sqrt

    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2

    radius = 7200.0
    spec = {
        "schema_version": "oel.trajectory_target.apogee.v1",
        "position_eci_km": [radius, 0.0, 0.0],
        "velocity_eci_km_s": [0.0, sqrt(EARTH_MU_KM3_S2 / radius), 0.0],
        "target_apogee_radius_km": 7800.0,
        "max_delta_v_m_s": 300.0,
        "coast_step_s": 30.0,
        "max_coast_s": 45_000.0,
        "max_iterations": 100,
    }
    source = tmp_path / "large-transfer.json"
    source.write_text(json.dumps(spec), encoding="utf-8")
    handler = PublicOELMCPHandlers(
        read_roots=(tmp_path,),
        write_roots=(),
        approval_policy=ExecutionApprovalPolicy(execution_approval_ids=frozenset({"orbit"})),
    )

    response = handler.call(
        "oel.trajectory_design.solve_impulsive_transfer.v1",
        {
            "spec_path": str(source),
            "approval": {"scope": "execute", "approval_id": "orbit"},
            "handling": HANDLING,
        },
    )

    assert response["status"] == "failed", response
    assert "step budget" in response["error"]["message"].lower()


@pytest.mark.parametrize("converges", [True, False])
def test_solve_to_file_saves_native_evidence(tmp_path, converges):
    problem = json.loads(PROBLEM.read_bytes())
    if not converges:
        problem["solver"].update(max_iterations=1, correction_limit=0.01)
    source = tmp_path / "transfer.json"
    source.write_text(json.dumps(problem))

    engine = PublicOELMCPHandlers(
        read_roots=(tmp_path,),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(execution_approval_ids=frozenset({"orbit"})),
    )
    args = {
        "problem_path": str(source),
        "expected_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "handling": HANDLING,
        "numeric_backend": "python",
        "approval": {"scope": "execute", "approval_id": "orbit"},
    }
    inline = engine.call("oel.trajectory_design.solve.v1", args)
    output = tmp_path / "evidence.json"
    saved = engine.call("oel.trajectory_design.solve_to_file.v1", {**args, "output_path": str(output)})
    assert saved["status"] == ("completed" if converges else "partial"), saved
    assert saved["result"]["evidence"]["converged"] is converges
    assert saved["evidence"]["complete"] is converges
    assert saved["result"]["evidence"]["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert json.loads(output.read_bytes()) == inline["result"]["evidence"]
    assert (
        engine.call("oel.trajectory_design.solve_to_file.v1", {**args, "output_path": str(output)})["status"]
        == "failed"
    )
