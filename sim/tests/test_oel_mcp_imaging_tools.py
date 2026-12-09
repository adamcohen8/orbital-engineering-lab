from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.imaging_tools import (
    CONTRACT_MAP,
    CONTRACTS,
    _check_map_shape,
    _check_public_limits,
    _resolve_run,
    dispatch,
)
from integrations.oel_mcp.policy import MCPPathPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from sim.execution import run_simulation_config_file
from sim.imaging.quality_store import write_quality_product
from sim.imaging.store import write_imaging_product

HANDLING = {"marking": "PUBLIC", "release_scope": "public"}


class _ValidationHandler:
    active_operation_id = None

    def _envelope(self, *, contract, arguments, operation, **_kwargs):
        return {"tool_id": contract.tool_id, "result": operation()}


def test_imaging_contracts_have_unique_public_ids_and_closed_inputs() -> None:
    ids = [contract.tool_id for contract in CONTRACTS]
    assert len(ids) == len(set(ids))
    assert set(ids) == set(CONTRACT_MAP)
    assert all(contract.deployment_profiles == ("public_local",) for contract in CONTRACTS)
    assert all(contract.input_schema["additionalProperties"] is False for contract in CONTRACTS)
    assert all("handling" in contract.input_schema["required"] for contract in CONTRACTS)


def test_imaging_validation_dispatch_uses_engine_request_validator() -> None:
    contract = CONTRACT_MAP["oel.validate_imaging_request.v1"]
    handler = _ValidationHandler()
    result = dispatch(
        handler,
        contract,
        {
            "request": {
                "analysis_id": "map",
                "object_id": "satellite",
                "payload_id": "payload",
                "payload": {
                    "mode": "framing",
                    "sensor_id": "payload",
                    "wavelength_nm": 550.0,
                    "aperture_m": 0.20,
                    "focal_length_m": 0.50,
                    "detector_pitch_um": 5.0,
                    "nominal_exposure_s": 0.001,
                    "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 0.25},
                },
                "pointing": {"mode": "nadir"},
                "points": [{"latitude_deg": 0.0, "longitude_deg": 0.0}],
                "view_kind": "collection_opportunities",
                "grid": {"order": 1},
            },
            "handling": HANDLING,
        },
    )
    assert result["tool_id"] == contract.tool_id
    assert result["result"]["status"] == "completed"
    assert result["result"]["request"]["analysis_id"] == "map"


def test_dispatch_ignores_unknown_contract() -> None:
    unknown = replace(CONTRACTS[0], tool_id="oel.example.v1")
    assert dispatch(_ValidationHandler(), unknown, {"handling": HANDLING}) is None


def test_point_and_interval_contracts_require_bound_output_and_approval() -> None:
    for tool_id in (
        "oel.derive_imaging.v1",
        "oel.evaluate_imaging_point.v1",
        "oel.derive_imaging_intervals.v1",
    ):
        contract = CONTRACT_MAP[tool_id]
        assert contract.writes is True
        assert contract.executes is True
        assert "approval" in contract.input_schema["required"]
        assert contract.limits["new_or_empty_output_required"] is True


def test_imaging_contracts_publish_phase_and_aggregate_budgets() -> None:
    assert CONTRACT_MAP["oel.derive_imaging.v1"].limits["resource_plan_schema"] == "oel.imaging.resource-plan.v1"
    assert CONTRACT_MAP["oel.derive_imaging.v1"].limits["max_candidate_evaluations"] > 0
    assert CONTRACT_MAP["oel.query_imaging_fleet.v1"].limits["max_aggregate_work_units"] > 0
    assert CONTRACT_MAP["oel.analyze_imaging_fleet_windows.v1"].limits["max_aggregate_input_bytes"] > 0
    assert CONTRACT_MAP["oel.derive_imaging_intervals.v1"].limits["max_evaluations"] == 100_000


def test_public_imaging_limits_bound_native_preflight_and_nested_map_selectors() -> None:
    with pytest.raises(ValueError, match="public imaging limit"):
        _check_public_limits({"limits": {"max_candidate_evaluations": 50_000_001}})
    with pytest.raises(ValueError, match="cell_indices"):
        _check_map_shape({"selection": {"cell_indices": list(range(2_001))}})


def test_run_authorization_rejects_nested_symlink_before_sqlite_open(tmp_path: Path) -> None:
    real = tmp_path / "real"
    (real / "review").mkdir(parents=True)
    (real / "review" / "run.sqlite").write_bytes(b"not-a-database")
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)

    class Handler:
        path_policy = MCPPathPolicy.configured(read_roots=(tmp_path,), write_roots=(tmp_path,))

    with pytest.raises((OSError, PermissionError, ValueError)):
        _resolve_run(Handler(), link)


@pytest.mark.parametrize("path", [Path("/tmp/example"), "relative/output"])
def test_path_property_is_bounded(path: str | Path) -> None:
    # This intentionally checks the schema contract rather than touching a
    # host path.  Path authorization belongs to the active MCP handler.
    schema = CONTRACT_MAP["oel.derive_imaging.v1"].input_schema
    assert schema["properties"]["output_dir"]["maxLength"] == 2048


def _quality_member(path: Path, *, qualifying: bool = True) -> Path:
    events = (
        [
            {
                "start_s": 20.0,
                "end_s": 20.0,
                "completion_s": 20.0,
                "completion_source": "declared_event",
                "witness_id": "event-20",
                "metrics": {"coarser_axis_m": 0.5},
            },
            {
                "start_s": 70.0,
                "end_s": 70.0,
                "completion_s": 70.0,
                "completion_source": "declared_event",
                "witness_id": "event-70",
                "metrics": {"coarser_axis_m": 0.5},
            },
        ]
        if qualifying
        else []
    )
    write_quality_product(
        path,
        {
            "analysis_id": path.name,
            "source_run_id": "public-mcp-fixture",
            "initial_jd_utc": 2460000.5,
            "time_start_s": 0.0,
            "time_end_s": 100.0,
            "view_kind": "collection_opportunities",
            "grid": {"kind": "healpix", "order": 2, "cell_indices": [4], "cell_area_km2": 1.0},
            "request": {
                "view_kind": "collection_opportunities",
                "resolution_criterion": "coarser_axis_m",
                "ground_resolution_convention": "range_projection",
                "thresholds": {"max_resolution_m": 1.0},
            },
        },
        [
            {
                "cell_index": 4,
                "latitude_deg": 0.0,
                "longitude_deg": 0.0,
                "result": {
                    "status": "complete",
                    "completeness_disposition": "complete",
                    "completion_events": events,
                },
            }
        ],
    )
    return path


def test_public_imaging_constellation_fixed_catalog_run_query_and_replay(tmp_path: Path) -> None:
    member_a = _quality_member(tmp_path / "member-a")
    member_b = _quality_member(tmp_path / "member-b", qualifying=False)
    problem_path = tmp_path / "imaging-constellation.json"
    problem_path.write_text(
        json.dumps(
            {
                "schema_version": "oel.imaging_constellation_optimization.v1",
                "analysis_id": "public-mcp-imaging-constellation",
                "members": {"member-a": str(member_a), "member-b": str(member_b)},
                "service": {
                    "window_s": 50.0,
                    "required_fraction": 1.0,
                    "selector": "same_cells",
                    "semantics": "independent_opportunity",
                },
                "design_space": {"subset_sizes": [1, 2]},
                "search": {"method": "exhaustive", "max_evaluations": 3, "max_generated_candidates": 3},
                "cost_model": {"fixed_cost": 0.0, "satellite_unit_cost": 1.0},
            }
        ),
        encoding="utf-8",
    )
    handler = PublicOELMCPHandlers(
        read_roots=(tmp_path,),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(
            execution_approval_ids=frozenset({"imaging-execute"}),
        ),
    )

    validate = handler.call(
        "oel.validate_imaging_constellation.v1",
        {"problem_path": str(problem_path), "handling": HANDLING},
    )
    assert validate["status"] == "completed", validate
    assert validate["result"]["status"] == "valid", validate
    assert validate["result"]["resource_plan"]["candidate_evaluations"] == 3

    output = tmp_path / "imaging-constellation-evidence"
    run = handler.call(
        "oel.run_imaging_constellation.v1",
        {
            "problem_path": str(problem_path),
            "output_dir": str(output),
            "handling": HANDLING,
            "approval": {"approval_id": "imaging-execute", "scope": "execute"},
        },
    )
    assert run["status"] == "completed", run
    assert run["result"]["status"] == "completed", run
    assert (output / "imaging_constellation_manifest.json").is_file()
    assert str(member_a) in (output / "normalized_problem.json").read_text(encoding="utf-8")

    query = handler.call(
        "oel.query_imaging_constellation.v1",
        {
            "evidence_dir": str(output),
            "candidate_id": "",
            "cell_id": "4",
            "handling": HANDLING,
        },
    )
    assert query["status"] == "completed", query
    assert query["result"]["status"] in {"completed", "point_not_found"}, query
    assert query["result"]["resource_plan"]["phase"] == "query"

    replay = handler.call(
        "oel.replay_imaging_constellation.v1",
        {
            "evidence_dir": str(output),
            "handling": HANDLING,
            "approval": {"approval_id": "imaging-execute", "scope": "execute"},
        },
    )
    assert replay["status"] == "completed", replay
    assert replay["result"]["status"] == "completed", replay
    assert replay["result"]["resource_plan"]["phase"] == "replay"
    assert "oel-mcp-imaging-constellation" not in (output / "imaging_constellation_manifest.json").read_text(encoding="utf-8")


def test_public_imaging_constellation_rejects_generated_propagation_before_output(tmp_path: Path) -> None:
    problem_path = tmp_path / "generated.json"
    problem_path.write_text(
        json.dumps(
            {
                "schema_version": "oel.imaging_constellation_optimization.v1",
                "analysis_id": "generated-not-yet-sealed",
                "service": {"window_s": 50.0, "required_fraction": 1.0},
                "design_space": {"patterns": ["walker_delta"], "satellite_counts": [2]},
                "scenario_template": {"simulator": {"duration_s": 100.0, "dt_s": 10.0}},
                "search": {"max_evaluations": 1, "max_generated_candidates": 1},
            }
        ),
        encoding="utf-8",
    )
    handler = PublicOELMCPHandlers(
        read_roots=(tmp_path,),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(execution_approval_ids=frozenset({"imaging-execute"})),
    )
    output = tmp_path / "generated-output"
    response = handler.call(
        "oel.run_imaging_constellation.v1",
        {
            "problem_path": str(problem_path),
            "output_dir": str(output),
            "handling": HANDLING,
            "approval": {"approval_id": "imaging-execute", "scope": "execute"},
        },
    )
    assert response["status"] == "failed", response
    assert "fixed catalog" in response["error"]["message"]
    assert not output.exists()


def test_public_imaging_source_run_derivation_and_map_query(tmp_path: Path) -> None:
    """Exercise the public handler against a real completed trajectory."""

    root = Path(__file__).resolve().parents[2]
    scene = yaml.safe_load(
        (root / "examples" / "imaging" / "coastal_three_mode.yaml").read_text(encoding="utf-8")
    )
    # Keep this fixture small while retaining the checked-in public scenario
    # model and review-store producer.  The state and literal points mirror
    # the source-replay fixture's deterministic near-track case.
    scene["simulator"].update(duration_s=8.0, dt_s=2.0, initial_jd_utc=2461041.5)
    scene["objects"]["coastal_imager"]["initial_state"].update(
        position_eci_km=[6878.137, 0.0, 0.0],
        velocity_eci_km_s=[0.0, 7.612608, 0.0],
    )
    run_dir = tmp_path / "completed-public-run"
    scene["outputs"]["output_dir"] = str(run_dir)
    config_path = tmp_path / "scenario.yaml"
    config_path.write_text(yaml.safe_dump(scene, sort_keys=False), encoding="utf-8")
    run_simulation_config_file(config_path)
    assert (run_dir / "review" / "run.sqlite").is_file()

    request = {
        "analysis_id": "public_handler_eo",
        "object_id": "coastal_imager",
        "payload_id": "camera",
        "view_kind": "collection_opportunities",
        "pointing": {"mode": "nadir"},
        "payload": {
            "mode": "framing",
            "sensor_id": "camera",
            "wavelength_nm": 550.0,
            "aperture_m": 0.20,
            "focal_length_m": 0.50,
            "detector_pitch_um": 5.0,
            "nominal_exposure_s": 0.1,
            "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 0.05},
        },
        "acquisitions": [{"acquisition_id": "frame", "start_s": 1.0, "end_s": 6.0, "exposure_start_s": 3.0}],
        "points": [
            {"latitude_deg": 0.0, "longitude_deg": -100.5},
            {"latitude_deg": 0.0, "longitude_deg": -98.0},
        ],
    }
    output_dir = tmp_path / "published-eo"
    handler = PublicOELMCPHandlers(
        read_roots=(tmp_path,),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(
            execution_approval_ids=frozenset({"imaging-execute"}),
        ),
    )
    # Durable effect replay must bind to the published product and source
    # review bytes.  Keep the ledger outside the model-authorized roots, as a
    # host-owned ledger would in the public server.
    ledger_dir = Path(tempfile.mkdtemp(prefix="oel-imaging-ledger-", dir="/private/tmp"))
    handler.operation_ledger_root = ledger_dir
    operation_id = "imaging-derive-freshness"
    approval = {
        "approval_id": "imaging-execute",
        "scope": "execute",
        "operation_id": operation_id,
    }
    derived = handler.call(
        "oel.derive_imaging.v1",
        {
            "run_dir": str(run_dir),
            "output_dir": str(output_dir),
            "request": request,
            "handling": HANDLING,
            "approval": approval,
        },
    )
    assert derived["status"] == "completed", derived
    assert derived["result"]["status"] == "completed", derived
    assert (output_dir / "imaging_manifest.json").is_file()
    assert (output_dir / "imaging_review.sqlite").is_file()
    manifest = json.loads((output_dir / "imaging_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_run_id"]
    assert manifest["source_database_sha256"]
    assert derived["result"]["units"]["coarser_axis_m"] == "m"
    assert derived["result"]["request_sha256"] == manifest["request_sha256"]
    assert str(output_dir / "imaging_review.sqlite") in derived["result"]["artifacts"]

    queried = handler.call(
        "oel.query_imaging_map.v1",
        {
            "product_dir": str(output_dir),
            "request": {"metric": "coarser_axis_m", "time_selector": "whole_run"},
            "handling": HANDLING,
        },
    )
    assert queried["status"] == "completed", queried
    assert queried["result"]["status"] == "completed", queried
    assert queried["result"]["resource_plan"]["phase"] == "map"
    assert queried["result"]["manifest_sha256"] == manifest["manifest_sha256"]
    assert queried["result"]["units"]["coarser_axis_m"] == "m"

    # Remove one recorded artifact after the successful commit.  A second
    # normal-entry call with the same operation identity must return the
    # stale-evidence envelope instead of replaying a result whose product is
    # no longer present.
    (output_dir / "imaging_review.sqlite").unlink()
    stale = handler.call(
        "oel.derive_imaging.v1",
        {
            "run_dir": str(run_dir),
            "output_dir": str(output_dir),
            "request": request,
            "handling": HANDLING,
            "approval": approval,
        },
    )
    assert stale["status"] == "partial", stale
    assert stale["error"]["type"] == "StoredArtifactStale", stale
    assert stale["evidence"]["complete"] is False
    if handler.operation_ledger is not None:
        handler.operation_ledger.close()
    shutil.rmtree(ledger_dir, ignore_errors=True)


def _offline_imaging_map_product(path: Path, *, mode: str, metric: str, value: float) -> Path:
    """Create one tiny immutable EO/SAR map product through the public store."""

    request = {
        "view_kind": "simulated_acquisitions",
        "payload_id": "camera" if mode == "framing" else "sar",
        "mode": mode,
    }
    metrics = {metric: value, "coarser_axis_m": value}
    if mode == "sar":
        metrics["ground_resolution_convention"] = "range_projection"
    write_imaging_product(
        path,
        analysis={
            "analysis_id": f"offline-{mode}",
            "source_run_id": "public-mcp-offline-fixture",
            "source_database_sha256": "a" * 64,
            "source_config_sha256": "b" * 64,
            "model_version": "public-mcp-imaging-fixture-v1",
            "request": request,
            "time_start_s": 0.0,
            "time_end_s": 10.0,
        },
        collections=[
            {
                "collection_id": "collection-1",
                "spacecraft_id": "sat-1",
                "payload_id": request["payload_id"],
                "mode": mode,
                "view_kind": request["view_kind"],
                "start_s": 0.0,
                "end_s": 10.0,
            }
        ],
        cell_observations=[
            {
                "cell_index": 0,
                "collection_id": "collection-1",
                "view_kind": request["view_kind"],
                "start_s": 0.0,
                "end_s": 10.0,
                "point_lat_deg": 0.0,
                "point_lon_deg": 0.0,
                "metrics": metrics,
            }
        ],
        metadata={
            "initial_jd_utc": 2461041.5,
            "grid": {"order": 0, "cell_indices": [0]},
        },
    )
    return path


@pytest.mark.parametrize(
    ("mode", "metric", "value"),
    (("framing", "coarser_axis_m", 15.0), ("sar", "ground_range_m", 12.0)),
)
def test_public_imaging_offline_eo_sar_map_query_preserves_units_and_provenance(
    tmp_path: Path,
    mode: str,
    metric: str,
    value: float,
) -> None:
    product = _offline_imaging_map_product(
        tmp_path / f"{mode}-map",
        mode=mode,
        metric=metric,
        value=value,
    )
    handler = PublicOELMCPHandlers(read_roots=(tmp_path,), write_roots=(tmp_path,))
    response = handler.call(
        "oel.query_imaging_map.v1",
        {
            "product_dir": str(product),
            "request": {"metric": metric, "time_selector": "whole_run", "order": 0},
            "handling": HANDLING,
        },
    )
    assert response["status"] == "completed", response
    result = response["result"]
    assert result["status"] == "completed"
    assert result["grid"]["best_metric"] == [value]
    assert result["summary"]["qualifying_cell_count"] == 1
    assert result["units"][metric] == "m"
    assert result["model_version"] == "public-mcp-imaging-fixture-v1"
    assert result["source_run_id"] == "public-mcp-offline-fixture"
    if mode == "sar":
        assert result["summary"]["ground_resolution_convention"] == "range_projection"
        assert result["summary"]["ground_resolution_convention_state"] == "tagged"

    # Sparse products must not make an unbounded global grid look cheap: the
    # native reader can materialize every cell when this flag is enabled.
    oversized = handler.call(
        "oel.query_imaging_map.v1",
        {
            "product_dir": str(product),
            "request": {
                "metric": metric,
                "time_selector": "whole_run",
                "order": 6,
                "include_empty_grid": True,
            },
            "handling": HANDLING,
        },
    )
    assert oversized["status"] == "failed", oversized
    assert "public cell budget" in oversized["error"]["message"]
