from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.interchange_tools import (
    INTERCHANGE_CONTRACTS,
    InterchangeOperations,
    _bounded_measurement_count,
)
from integrations.oel_mcp.policy import MCPPathPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from sim.conjunction import assess_conjunction
from sim.data_io.common import json_bytes
from sim.tests.data_io_helpers import make_review

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "sim" / "interchange" / "examples" / "oel_earth_eme2000_utc_v3.oem"


class _Handler:
    def __init__(self, read_root: Path, write_root: Path):
        self.path_policy = MCPPathPolicy.configured(read_roots=(read_root,), write_roots=(write_root,))
        self.active_operation_id = None

    def _envelope(self, *, operation, **_kwargs):
        return operation()


def _contract(name: str):
    return next(item for item in INTERCHANGE_CONTRACTS if item.tool_id == name)


def _handling():
    return {"marking": "public", "release_scope": "public"}


def _public_handler(read_roots: tuple[Path, ...], write_root: Path) -> PublicOELMCPHandlers:
    return PublicOELMCPHandlers(
        read_roots=read_roots,
        write_roots=(write_root,),
        approval_policy=ExecutionApprovalPolicy(
            write_approval_ids=frozenset({"interchange-smoke-write"}),
            execution_approval_ids=frozenset({"interchange-smoke-execute"}),
        ),
    )


def _write_approval() -> dict[str, str]:
    return {"approval_id": "interchange-smoke-write", "scope": "write"}


def _execute_approval() -> dict[str, str]:
    return {"approval_id": "interchange-smoke-execute", "scope": "execute"}


def test_interchange_contracts_have_closed_inputs_and_write_approvals():
    ids = [item.tool_id for item in INTERCHANGE_CONTRACTS]
    assert len(ids) == len(set(ids))
    assert {
        "oel.io.formats.v1", "oel.io.inspect.v1", "oel.io.sample.v1", "oel.io.convert.v1",
        "oel.io.export_review.v1", "oel.io.export_table.v1", "oel.io.materialize.v1",
        "oel.io.fit_review.v1", "oel.io.export_assessment.v1", "oel.io.export_measurements.v1",
        "oel.io.export_maneuvers.v1", "oel.io.object_describe_import.v1", "oel.io.object_import.v1",
        "oel.io.object_describe_export.v1", "oel.io.object_export.v1",
        "oel.io.object_materialize_continuation.v1",
    } == set(ids)
    for contract in INTERCHANGE_CONTRACTS:
        schema = contract.input_schema
        assert schema["additionalProperties"] is False
        assert "handling" in schema["required"]
        if contract.writes:
            assert "approval" in schema["properties"]
            assert "approval" in schema["required"]
            assert isinstance(schema["properties"]["approval"]["required"], list)


def test_formats_and_inspect_reuse_data_io_owner(tmp_path):
    handler = _Handler(EXAMPLE.parent, tmp_path)
    formats = InterchangeOperations.call(handler, _contract("oel.io.formats.v1"), {"handling": _handling()})
    assert formats["schema"] == "oel.data-io-capabilities.v1"
    assert {"sample", "export-assessment", "export-measurements", "export-maneuvers"}.issubset(
        formats["operations"]
    )
    inspection = InterchangeOperations.call(
        handler,
        _contract("oel.io.inspect.v1"),
        {"path": str(EXAMPLE), "format": "oem-kvn", "handling": _handling()},
    )
    assert inspection["status"] == "inspected"
    assert inspection["summary"]["segment_count"] == 1
    assert inspection["simulation_executed"] is False


def test_convert_stages_output_and_publishes_receipt(tmp_path):
    handler = _Handler(EXAMPLE.parent, tmp_path)
    target = tmp_path / "trajectory.json"
    result = InterchangeOperations.call(
        handler,
        _contract("oel.io.convert.v1"),
        {
            "source": str(EXAMPLE),
            "output": str(target),
            "input_format": "oem-kvn",
            "output_format": "trajectory-json",
            "handling": _handling(),
            "approval": {"approval_id": "test", "scope": "write"},
        },
    )
    assert target.is_file()
    assert (tmp_path / "trajectory.json.receipt.json").is_file()
    assert result["output"]["path"] == str(target)


def test_external_option_path_must_be_authorized(tmp_path):
    handler = _Handler(EXAMPLE.parent, tmp_path)
    with pytest.raises(PermissionError):
        InterchangeOperations.call(
            handler,
            _contract("oel.io.inspect.v1"),
            {
                "path": str(EXAMPLE),
                "format": "oem-kvn",
                "options": {"eop_path": "/private/var/does-not-exist.eop"},
                "handling": _handling(),
            },
        )


def test_sample_reuses_bounded_trajectory_sampler(tmp_path):
    handler = _Handler(EXAMPLE.parent, tmp_path)
    result = InterchangeOperations.call(
        handler,
        _contract("oel.io.sample.v1"),
        {
            "source": str(EXAMPLE),
            "format": "oem-kvn",
            "time_s": 0.0,
            "max_gap_s": 1000.0,
            "handling": _handling(),
        },
    )
    assert result["method"] == "piecewise_cubic_Hermite"
    assert result["position_km"] == [7000.0, 0.0, 0.0]


def test_public_handler_smoke_covers_sample_and_materialize(tmp_path):
    output_root = tmp_path / "out"
    output_root.mkdir()
    handler = _public_handler((EXAMPLE.parent,), output_root)
    sample = handler.call(
        "oel.io.sample.v1",
        {
            "source": str(EXAMPLE),
            "format": "oem-kvn",
            "time_s": 0.0,
            "max_gap_s": 1000.0,
            "handling": _handling(),
        },
    )
    assert sample["status"] == "completed"
    assert sample["result"]["position_km"] == [7000.0, 0.0, 0.0]

    materialized = output_root / "materialized.yaml"
    result = handler.call(
        "oel.io.materialize.v1",
        {
            "source": str(ROOT / "sim/interchange/examples/oel_earth_eme2000_utc_v3.opm"),
            "output": str(materialized),
            "format": "opm-kvn",
            "scenario_name": "mcp-interchange-materialize",
            "run_output": str(output_root / "run"),
            "duration_s": 60.0,
            "step_s": 10.0,
            "options": {"sample_index": 0},
            "handling": _handling(),
            "approval": _write_approval(),
        },
    )
    assert result["status"] == "completed"
    assert result["result"]["simulation_executed"] is False
    assert materialized.is_file()


def test_public_handler_smoke_covers_fit_review(tmp_path):
    run = make_review(tmp_path / "run", times=list(range(0, 101, 10)))
    output_root = tmp_path / "out"
    output_root.mkdir()
    handler = _public_handler((tmp_path, EXAMPLE.parent), output_root)
    result = handler.call(
        "oel.io.fit_review.v1",
        {
            "completed_run": str(run),
            "output_dir": str(output_root / "fit"),
            "template": str(ROOT / "sim/interchange/examples/oel_sgp4_mean_elements_v3.omm"),
            "template_format": "omm-kvn",
            "fit_until_s": 60.0,
            "max_position_rms_m": 1.0e9,
            "max_velocity_rms_m_s": 1.0e9,
            "formats": ["omm-kvn"],
            "max_nfev": 1,
            "handling": _handling(),
            "approval": _execute_approval(),
        },
    )
    assert result["status"] == "completed"
    assert result["risk_class"] == "R2_execute"
    assert result["effects"]["executes"] is True
    assert result["result"]["status"] in {"accepted", "rejected"}
    assert result["result"]["fit_executed"] is True
    assert result["result"]["resource_plan"]["sample_count"] == 11
    assert result["result"]["resource_plan"]["fit_sample_count"] == 7
    assert result["result"]["resource_plan"]["holdout_sample_count"] == 4
    assert result["result"]["resource_plan"]["estimated_residual_evaluations"] == 7
    assert (output_root / "fit/fit-evidence.json").is_file()


def test_public_handler_smoke_covers_review_evidence_exports(tmp_path):
    review_run = make_review(tmp_path / "review-run")
    run = make_review(
        tmp_path / "run",
        states=[[7000, 0, 0, 0, 7.5, 0], [7000, 225, 0, 0.001, 7.502, 0.003], [7000, 450, 0, 0, 7.5, 0]],
    )
    with sqlite3.connect(run / "review/run.sqlite") as connection:
        connection.execute(
            "INSERT INTO impulsive_maneuvers (maneuver_id, object_id, sample_index, time_s, frame, "
            "dv_x_eci_m_s, dv_y_eci_m_s, dv_z_eci_m_s, pre_pos_x_eci_km, pre_pos_y_eci_km, "
            "pre_pos_z_eci_km, pre_vel_x_eci_km_s, pre_vel_y_eci_km_s, pre_vel_z_eci_km_s, "
            "post_pos_x_eci_km, post_pos_y_eci_km, post_pos_z_eci_km, post_vel_x_eci_km_s, "
            "post_vel_y_eci_km_s, post_vel_z_eci_km_s) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "impulse-1", "SAT", 1, 30.0, "eci", 1.0, 2.0, 3.0,
                7000.0, 225.0, 0.0, 0.0, 7.5, 0.0, 7000.0, 225.0, 0.0, 0.001, 7.502, 0.003,
            ),
        )
    output_root = tmp_path / "out"
    output_root.mkdir()
    handler = _public_handler((tmp_path,), output_root)
    common = {"completed_run": str(run), "handling": _handling(), "approval": _write_approval()}
    review = handler.call(
        "oel.io.export_review.v1",
        {
            **common,
            "completed_run": str(review_run),
            "output": str(output_root / "review.oem"),
            "format": "oem-kvn",
            "stop_s": 30.0,
        },
    )
    table = handler.call(
        "oel.io.export_table.v1",
        {
            **common,
            "output": str(output_root / "table.json"),
            "query": "SELECT scenario_name FROM run_metadata",
        },
    )
    maneuvers = handler.call(
        "oel.io.export_maneuvers.v1",
        {
            **common,
            "output": str(output_root / "maneuvers.opm"),
            "object_id": "SAT",
            "format": "opm-kvn",
        },
    )
    assert all(item["status"] == "completed" for item in (review, table, maneuvers))
    assert all(
        (output_root / name).is_file()
        for name in ("review.oem", "table.json", "maneuvers.opm")
    )


def test_public_handler_smoke_covers_assessment_and_measurement_exports(tmp_path):
    problem_path = ROOT / "examples/conjunction/synthetic_crossing.json"
    evidence_path = tmp_path / "assessment.json"
    evidence = assess_conjunction(
        json.loads(problem_path.read_text()),
        numeric_backend="python",
        probability_numeric_backend="python",
    )
    evidence_path.write_bytes(json_bytes(evidence))
    measurements_path = tmp_path / "measurements.json"
    measurements_path.write_text(
        json.dumps(
            {
                "rows": [
                    {"epoch_utc": "2025-01-01T00:00:00Z", "observable": "ANGLE_1", "value": 1.0, "measurement_semantics": "reduced_geometric"},
                    {"epoch_utc": "2025-01-01T00:00:01Z", "observable": "ANGLE_2", "value": 2.0, "measurement_semantics": "reduced_geometric"},
                    {"epoch_utc": "2025-01-01T00:00:02Z", "observable": "RANGE", "value": 7000.0, "measurement_semantics": "reduced_geometric"},
                ]
            }
        )
    )
    output_root = tmp_path / "out"
    output_root.mkdir()
    handler = _public_handler((tmp_path, ROOT / "examples"), output_root)
    assessment = handler.call(
        "oel.io.export_assessment.v1",
        {
            "evidence": str(evidence_path),
            "problem": str(problem_path),
            "output": str(output_root / "assessment.cdm"),
            "initial_epoch": "2024-01-01T00:00:00Z",
            "format": "cdm-kvn",
            "handling": _handling(),
            "approval": _write_approval(),
        },
    )
    measurements = handler.call(
        "oel.io.export_measurements.v1",
        {
            "source": str(measurements_path),
            "output": str(output_root / "measurements.tdm"),
            "station_id": "STA",
            "object_id": "OBJ",
            "format": "tdm-kvn",
            "handling": _handling(),
            "approval": _write_approval(),
        },
    )
    assert assessment["status"] == measurements["status"] == "completed"
    assert (output_root / "assessment.cdm").is_file()
    assert (output_root / "measurements.tdm").is_file()


def test_options_reject_arbitrary_driver_or_import_keys(tmp_path):
    handler = _Handler(EXAMPLE.parent, tmp_path)
    with pytest.raises(ValueError, match="(Unknown adapter options|cannot supply import)"):
        InterchangeOperations.call(
            handler,
            _contract("oel.io.inspect.v1"),
            {
                "path": str(EXAMPLE),
                "format": "oem-kvn",
                "options": {"driver_uri": "file:///tmp/foreign"},
                "handling": _handling(),
            },
        )


def test_measurement_export_bounds_emitted_rows_before_tdm_owner():
    assert _bounded_measurement_count(
        {
            "measurement_rows": [
                {"components": ["azimuth_deg", "elevation_deg"], "vector": [1.0, 2.0]},
                {"components": ["range_km"], "vector": [7000.0]},
            ]
        }
    ) == 3
    with pytest.raises(ValueError, match="limited to"):
        _bounded_measurement_count({"rows": [{}] * 200_001})
