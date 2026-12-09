from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from integrations.oel_mcp.approval_grants import ApprovalGrant, ApprovalGrantStore, canonical_request_digest
from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from integrations.oel_mcp.public_registry import public_contract_map
from sim import SimulationConfig, SimulationSession
from sim.dynamics.orbit.ogp import ogp_propagator_name_for_elements, ogp_regime_for_elements
from sim.dynamics.orbit.tle import parse_tle_lines
from sim.interchange.adapters.ogp_od import build_ogp_mean_element_product
from sim.interchange.provenance import compute_product_id

HANDLING = {"marking": "PUBLIC", "release_scope": "public"}
WRITE = {"approval_id": "checkpoint-write", "scope": "write"}
TRUST = {"approval_id": "checkpoint-trust", "scope": "trust"}


def _handler(root: Path) -> PublicOELMCPHandlers:
    return PublicOELMCPHandlers(
        read_roots=(root,),
        write_roots=(root,),
        approval_policy=ExecutionApprovalPolicy(
            write_approval_ids=frozenset({"checkpoint-write"}),
            trust_approval_ids=frozenset({"checkpoint-trust"}),
        ),
    )


def _base() -> dict[str, object]:
    return {"handling": HANDLING, "approval": WRITE}


def _checkpoint_source_config(output_dir: Path) -> dict[str, object]:
    """Build a small public-safe run with a restorable FSW checkpoint."""

    return {
        "scenario_name": "mcp_checkpoint_source",
        "metadata": {
            "owner": "public",
            "public_surface": "public-agent-workflow",
            "export_review": {"approved_for_public_export": True},
        },
        "objects": {
            "sat": {
                "enabled": True,
                "role": "chaser",
                "kind": "satellite",
                "specs": {
                    "dry_mass_kg": 10.0,
                    "fuel_mass_kg": 1.0,
                    "mass_kg": 11.0,
                    "isp_s": 200.0,
                    "mass_properties": {
                        "inertia_reference_point": "center_of_mass",
                        "inertia_kg_m2": [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
                    },
                },
                "initial_state": {
                    "position_eci_km": [7000.0, 0.0, 0.0],
                    "velocity_eci_km_s": [0.0, 7.5, 0.0],
                    "attitude_quat_bn": [0.996194698, 0.0, 0.087155743, 0.0],
                    "angular_rate_body_rad_s": [0.001, -0.002, 0.0005],
                },
                "flight_software": {
                    "stack": "fsw.orbit_reference",
                    "hardware_profile": "hardware.ideal_wrench.v1",
                    "task_period_s": 1.0,
                    "params": {
                        "navigation_initialization": "ideal",
                        "assumed_mass_kg": 11.0,
                        "translation_mode": "scheduled_burn",
                        "max_acceleration_m_s2": 0.01,
                        "max_force_n": 0.1,
                        "scheduled_burns": [
                            {
                                "start_time_s": 0.0,
                                "duration_s": 2.0,
                                "delta_v_m_s": [0.02, 0.0, 0.0],
                                "frame": "eci",
                            }
                        ],
                    },
                },
            }
        },
        "simulator": {
            "initial_jd_utc": 2461254.5,
            "duration_s": 2.0,
            "dt_s": 1.0,
            "dynamics": {
                "orbit": {"model": "two_body", "orbit_substep_s": 1.0},
                "attitude": {"enabled": True, "attitude_substep_s": 0.25},
                "rocket": {"enabled": False},
            },
            "termination": {"earth_impact_enabled": False},
        },
        "outputs": {
            "output_dir": str(output_dir),
            "mode": "save",
            "stats": {"print_summary": False, "save_json": True, "save_full_log": False},
            "review": {"enabled": True, "detail": "standard"},
            "plots": {"enabled": False},
            "animations": {"enabled": False},
        },
    }


def _run_checkpoint_source(output_dir: Path) -> None:
    config = SimulationConfig.from_dict(_checkpoint_source_config(output_dir))
    SimulationSession.from_config(config).run()


def _make_ogp_product(root: Path) -> Path:
    line1 = "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
    line2 = "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"
    elements = parse_tle_lines(line1, line2)
    report = {
        "schema_version": 1,
        "kind": "oel.ogp_mean_element_od_result",
        "method": "ogp_mean_elements_least_squares",
        "ogp_regime": ogp_regime_for_elements(elements),
        "propagator_name": ogp_propagator_name_for_elements(elements),
        "parameterization": {"name": "classical", "estimated_parameter_names": ["mean_anomaly_deg"]},
        "estimated_elements": asdict(elements),
        "fit_sample_count": 8,
        "holdout_sample_count": 2,
        "state_space_metrics": {"fit_whitened_rms": 0.8, "holdout_whitened_rms": 1.1},
        "quality_gates": {
            "solver_success": True,
            "data_full_rank": True,
            "fit_improved": True,
            "holdout_evidence_status": "evaluated",
            "regime_stable": True,
            "warnings": [],
            "evidence_status": "ready_with_caveats",
        },
        "non_claims": ["Not operational TLE text."],
    }
    report_path = root / "ogp_od_report.json"
    report_path.write_text(json.dumps(report, default=str), encoding="utf-8")
    product_path = root / "ogp_product.json"
    product = build_ogp_mean_element_product(report_path, output_path=product_path)
    product_path.write_text(json.dumps(product, indent=2), encoding="utf-8")
    return product_path


def test_checkpoint_and_ogp_contracts_are_discoverable_and_distinct() -> None:
    contracts = public_contract_map("public_local")
    assert {
        "oel.export_satellite_checkpoint.v1",
        "oel.materialize_satellite_checkpoint.v1",
        "oel.materialize_ogp_handoff.v1",
    } <= set(contracts)
    assert contracts["oel.materialize_satellite_checkpoint.v1"].writes is True
    assert contracts["oel.materialize_ogp_handoff.v1"].writes is True
    assert contracts["oel.materialize_satellite_checkpoint.v1"].limits["continuation_posture"] == (
        "active_satellite_checkpoint"
    )
    assert contracts["oel.materialize_ogp_handoff.v1"].limits["continuation_posture"] == (
        "passive_ogp_mean_elements"
    )


def test_real_checkpoint_endpoints_export_and_materialize_active_continuation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _run_checkpoint_source(source)
    handler = _handler(tmp_path)
    product_path = tmp_path / "checkpoint.json"

    exported = handler.export_satellite_checkpoint(
        **_base(),
        completed_run=str(source),
        output_path=str(product_path),
        object_id="sat",
    )
    assert exported["status"] == "completed"
    assert exported["result"]["status"] == "exported"
    assert product_path.is_file()

    materialized = handler.materialize_satellite_checkpoint(
        **_base(),
        checkpoint_product=str(product_path),
        scenario_name="active_checkpoint",
        scenario_path=str(tmp_path / "active.yaml"),
        run_output_dir=str(tmp_path / "active-run"),
        duration_s=1.0,
        dt_s=1.0,
        trust_plugins=False,
    )
    assert materialized["status"] == "completed"
    result = materialized["result"]
    assert result["status"] == "materialized"
    assert result["continuation_posture"] == "active_satellite_checkpoint"
    assert result["source_product_id"].startswith("oel.satellite_checkpoint:")
    assert json.loads(product_path.read_text(encoding="utf-8"))["product_kind"] == "oel.satellite_checkpoint"


def test_plugin_imports_require_operator_source_trust(tmp_path: Path) -> None:
    product_path = _make_ogp_product(tmp_path)
    handler = _handler(tmp_path)
    arguments = {
        **_base(),
        "ogp_product": str(product_path),
        "scenario_name": "ogp",
        "scenario_path": str(tmp_path / "ogp.yaml"),
        "run_output_dir": str(tmp_path / "ogp-run"),
        "duration_s": 120.0,
        "dt_s": 20.0,
        "trust_plugins": True,
    }
    with pytest.raises(PermissionError, match="trust approval"):
        handler.materialize_ogp_handoff(**arguments)

    trusted = handler.materialize_ogp_handoff(**arguments, trust_approval=TRUST)
    assert trusted["status"] == "completed"
    assert trusted["result"]["status"] == "materialized"
    assert trusted["result"]["continuation_posture"] == "passive_ogp_mean_elements"


def test_active_checkpoint_endpoint_returns_structured_block_for_wrong_product_kind(tmp_path: Path) -> None:
    product_path = _make_ogp_product(tmp_path)
    handler = _handler(tmp_path)

    result = handler.materialize_satellite_checkpoint(
        **_base(),
        checkpoint_product=str(product_path),
        scenario_name="wrong-kind",
        scenario_path=str(tmp_path / "wrong-kind.yaml"),
        run_output_dir=str(tmp_path / "wrong-kind-run"),
        duration_s=10.0,
        dt_s=1.0,
        trust_plugins=False,
    )

    assert result["status"] == "partial"
    assert result["result"]["status"] == "blocked"
    assert result["result"]["failures"][0]["code"] == "compatibility.product_kind"
    assert not (tmp_path / "wrong-kind.yaml").exists()
    assert Path(result["result"]["manifest_path"]).is_file()


def test_active_checkpoint_endpoint_blocks_runtime_identity_drift(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _run_checkpoint_source(source)
    handler = _handler(tmp_path)
    product_path = tmp_path / "checkpoint.json"
    exported = handler.export_satellite_checkpoint(
        **_base(),
        completed_run=str(source),
        output_path=str(product_path),
        object_id="sat",
    )
    assert exported["status"] == "completed"

    product = json.loads(product_path.read_text(encoding="utf-8"))
    checkpoint = product["payload"]["checkpoint"]
    runtime_bytes = base64.b64decode(checkpoint["runtime_state_bytes_base64"])
    runtime_state = json.loads(runtime_bytes)
    runtime_state["profile_id"] = "drifted-profile"
    changed_bytes = json.dumps(
        runtime_state,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    checkpoint["runtime_state_bytes_base64"] = base64.b64encode(changed_bytes).decode("ascii")
    checkpoint["runtime_state_hash_sha256"] = hashlib.sha256(changed_bytes).hexdigest()
    product["product_id"] = compute_product_id(product)
    product_path.write_text(json.dumps(product), encoding="utf-8")

    result = handler.materialize_satellite_checkpoint(
        **_base(),
        checkpoint_product=str(product_path),
        scenario_name="drifted-checkpoint",
        scenario_path=str(tmp_path / "drifted.yaml"),
        run_output_dir=str(tmp_path / "drifted-run"),
        duration_s=1.0,
        dt_s=1.0,
        trust_plugins=False,
    )

    assert result["status"] == "partial"
    assert result["result"]["status"] == "blocked"
    assert result["result"]["failures"][0]["code"] == "compatibility.checkpoint_runtime"
    assert not (tmp_path / "drifted.yaml").exists()


def test_bounded_output_ceiling_is_checked_after_private_checkpoint_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    _run_checkpoint_source(source)
    product_path = tmp_path / "checkpoint.json"
    arguments = {
        **_base(),
        "approval": {"approval_id": "bounded-checkpoint-output", "scope": "write"},
        "completed_run": str(source),
        "output_path": str(product_path),
        "object_id": "sat",
        "context_object_ids": [],
    }
    grant = ApprovalGrant(
        grant_id="bounded-checkpoint-output",
        scopes=frozenset({"write"}),
        tool_ids=frozenset({"oel.export_satellite_checkpoint.v1"}),
        reviewed_arguments_sha256=canonical_request_digest(
            "oel.export_satellite_checkpoint.v1", arguments
        ),
        resource_ceiling={"output_bytes": 0},
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    monkeypatch.setenv("OEL_MCP_OPERATION_LEDGER_ROOT", str(tmp_path.parent / "checkpoint-ledger"))
    handler = PublicOELMCPHandlers(
        read_roots=(tmp_path,),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(
            grant_store=ApprovalGrantStore([grant]),
        ),
    )

    result = handler.export_satellite_checkpoint(**arguments)

    assert result["status"] == "failed"
    assert result["error"]["type"] == "ApprovalGrantMismatch"
    assert "output_bytes ceiling" in result["error"]["message"]
    assert not product_path.exists()
