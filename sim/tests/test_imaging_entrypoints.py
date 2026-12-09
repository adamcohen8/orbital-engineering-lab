from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from integrations.oel_mcp import PublicOELMCPHandlers
from sim.config.scenario.loader import scenario_config_from_dict
from sim.config.scenario.outputs import _parse_outputs_section
from sim.imaging.api import evaluate_imaging_point
from sim.imaging.store import write_imaging_product
from sim.reporting.single_run_artifacts import _run_scenario_imaging
from sim.review import imaging_cli, query_imaging_fleet, query_imaging_map
from sim.security import ConfigPathPolicy

PUBLIC_HANDLING = {"marking": "PUBLIC", "release_scope": "public"}


def test_imaging_scenario_output_is_typed_and_requires_review() -> None:
    output = _parse_outputs_section(
        {
            "review": {"enabled": True, "detail": "standard"},
            "orbital_analysis": {
                "enabled": True,
                "imaging": [
                    {
                        "analysis_id": "coast_eo",
                        "source_object_id": "satellite_a",
                        "request": {"payload": {"kind": "electro_optical"}},
                    }
                ],
            },
        }
    )
    assert output.orbital_analysis.imaging[0]["analysis_id"] == "coast_eo"


def test_imaging_request_file_and_inline_request_are_objects(tmp_path) -> None:
    path = tmp_path / "request.json"
    path.write_text(json.dumps({"analysis_id": "a", "object_id": "sat"}), encoding="utf-8")
    assert imaging_cli._request(None, str(path))["analysis_id"] == "a"
    assert imaging_cli._request('{"analysis_id":"b"}', None)["analysis_id"] == "b"


def test_imaging_request_requires_one_source() -> None:
    try:
        imaging_cli._request(None, None)
    except ValueError as exc:
        assert "exactly one" in str(exc)
    else:  # pragma: no cover - defensive test assertion
        raise AssertionError("missing imaging request source was accepted")


def test_scenario_imaging_request_uses_model_contract_and_scopes_nested_output(tmp_path: Path) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    raw = yaml.safe_load(Path("examples/imaging/coastal_three_mode.yaml").read_text(encoding="utf-8"))
    request = json.loads(Path("examples/imaging/coastal_eo_request.json").read_text(encoding="utf-8"))
    raw["outputs"]["output_dir"] = "outputs/imaging-run"
    raw["outputs"]["orbital_analysis"] = {
        "enabled": True,
        "imaging": [{
            "analysis_id": request["analysis_id"],
            "source_object_id": request["object_id"],
            "request": request,
            "output_dir": "derived/eo",
            "map_plot": {
                "request": {"metric": "coarser_axis_m", "time_selector": "whole_run"},
                "output_path": "maps/coastal.png",
            },
        }],
    }
    policy = ConfigPathPolicy.default(config_path=scenario_path, workspace_root=tmp_path)
    config = scenario_config_from_dict(raw, source_path=scenario_path, path_policy=policy)
    nested = config.outputs.orbital_analysis.imaging[0]["output_dir"]
    assert nested == str((tmp_path / "outputs" / "imaging-run" / "derived" / "eo").resolve())
    plot_path = config.outputs.orbital_analysis.imaging[0]["map_plot"]["output_path"]
    assert plot_path == str((Path(nested) / "maps" / "coastal.png").resolve())


def test_scenario_imaging_nested_output_cannot_escape_configured_output(tmp_path: Path) -> None:
    scenario_path = tmp_path / "scenario.yaml"
    raw = yaml.safe_load(Path("examples/imaging/coastal_three_mode.yaml").read_text(encoding="utf-8"))
    request = json.loads(Path("examples/imaging/coastal_eo_request.json").read_text(encoding="utf-8"))
    raw["outputs"]["output_dir"] = "outputs/imaging-run"
    raw["outputs"]["orbital_analysis"] = {
        "enabled": True,
        "imaging": [{
            "analysis_id": request["analysis_id"],
            "source_object_id": request["object_id"],
            "request": request,
            "output_dir": "../../outside",
        }],
    }
    policy = ConfigPathPolicy.default(config_path=scenario_path, workspace_root=tmp_path)
    with pytest.raises(ValueError, match="must remain under outputs.output_dir"):
        scenario_config_from_dict(raw, source_path=scenario_path, path_policy=policy)


def test_declared_imaging_does_not_silently_skip_a_missing_review_store() -> None:
    context = SimpleNamespace(
        cfg=SimpleNamespace(outputs=SimpleNamespace(
            orbital_analysis=SimpleNamespace(imaging=[{"analysis_id": "a"}]),
        )),
    )
    with pytest.raises(ValueError, match="complete source review store"):
        _run_scenario_imaging(context=context, review_outputs={})


def test_mcp_imaging_review_is_read_only_and_derivation_requires_local_execution_approval(tmp_path: Path) -> None:
    read_root = tmp_path / "read"
    write_root = tmp_path / "write"
    product = read_root / "derived" / "eo"
    write_imaging_product(
        product,
        analysis={
            "analysis_id": "analysis-1",
            "source_run_id": "run-1",
            "source_database_sha256": "a" * 64,
            "source_config_sha256": "b" * 64,
            "model_version": "test-model-1",
            "request": {"payload_id": "eo", "mode": "pushbroom"},
            "time_start_s": 0,
            "time_end_s": 100,
        },
        collections=[{
            "collection_id": "collection-1",
            "spacecraft_id": "sat",
            "payload_id": "eo",
            "mode": "pushbroom",
            "start_s": 0,
            "end_s": 10,
        }],
        point_observations=[{
            "observation_id": "observation-1",
            "acquisition_id": "collection-1",
            "spacecraft_id": "sat",
            "payload_id": "eo",
            "mode": "pushbroom",
            "point_lat_deg": 10,
            "point_lon_deg": 20,
            "start_s": 0,
            "end_s": 10,
            "resolution_axis_1_m": 2.0,
            "resolution_axis_2_m": 3.0,
        }],
        metadata={"initial_jd_utc": 2440587.5, "evaluated_points": [{"latitude_deg": 10, "longitude_deg": 20}]},
    )
    handlers = PublicOELMCPHandlers(read_roots=(read_root,), write_roots=(write_root,))
    result = handlers.review_imaging(
        output_dir=product,
        request={"latitude_deg": 10, "longitude_deg": 20},
        handling=PUBLIC_HANDLING,
    )
    assert result["status"] == "completed"
    assert result["result"]["winner"]["observation_id"] == "observation-1"
    assert result["evidence"]["empty"] is False
    assert not write_root.exists()

    outside = tmp_path / "outside"
    denied = handlers.review_imaging(
        output_dir=outside,
        request={"latitude_deg": 10, "longitude_deg": 20},
        handling=PUBLIC_HANDLING,
    )
    assert denied["status"] == "failed"
    assert denied["error"]["type"] in {"FileNotFoundError", "PermissionError"}
    derive_args = {
        "run_dir": str(read_root),
        "output_dir": str(write_root / "derived"),
        "request": {},
        "handling": PUBLIC_HANDLING,
        "approval": {"approval_id": "unconfigured", "scope": "execute"},
    }
    with pytest.raises(PermissionError):
        handlers.call("oel.derive_imaging.v1", derive_args)
    restricted = PublicOELMCPHandlers(
        profile="direct_frontier_restricted", read_roots=(read_root,), write_roots=(write_root,)
    )
    with pytest.raises(PermissionError, match="not available"):
        restricted.call("oel.derive_imaging.v1", derive_args)
    assert not write_root.exists()


def test_oel_review_imaging_query_cli_reads_the_same_product_contract(tmp_path: Path) -> None:
    product = tmp_path / "product"
    write_imaging_product(
        product,
        analysis={
            "analysis_id": "analysis-1",
            "source_run_id": "run-1",
            "source_database_sha256": "a" * 64,
            "source_config_sha256": "b" * 64,
            "model_version": "test-model-1",
            "request": {"payload_id": "eo", "mode": "pushbroom"},
            "time_start_s": 0,
            "time_end_s": 100,
        },
        collections=[{
            "collection_id": "collection-1", "spacecraft_id": "sat", "payload_id": "eo",
            "mode": "pushbroom", "start_s": 0, "end_s": 10,
        }],
        point_observations=[{
            "observation_id": "observation-1", "acquisition_id": "collection-1", "spacecraft_id": "sat",
            "payload_id": "eo", "mode": "pushbroom", "point_lat_deg": 10, "point_lon_deg": 20,
            "start_s": 0, "end_s": 10, "resolution_axis_1_m": 2.0, "resolution_axis_2_m": 3.0,
        }],
        metadata={"initial_jd_utc": 2440587.5, "evaluated_points": [{"latitude_deg": 10, "longitude_deg": 20}]},
    )
    completed = subprocess.run(
        [
            sys.executable, "-m", "sim.review", "imaging", "query", str(product),
            "--request-json", '{"latitude_deg": 10, "longitude_deg": 20}', "--json",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    assert result["winner"]["observation_id"] == "observation-1"


def _write_map_product(path: Path, *, analysis_id: str, metric: float) -> None:
    write_imaging_product(
        path,
        analysis={
            "analysis_id": analysis_id,
            "source_run_id": "run-1",
            "source_database_sha256": "a" * 64,
            "source_config_sha256": "b" * 64,
            "model_version": "test-model-1",
            "request": {"payload_id": "sar", "mode": "stripmap"},
            "time_start_s": 0,
            "time_end_s": 100,
        },
        collections=[{
            "collection_id": "collection-1", "spacecraft_id": "sat", "payload_id": "sar",
            "mode": "stripmap", "start_s": 0, "end_s": 10,
        }],
        cell_observations=[{
            "cell_index": 0, "collection_id": "collection-1", "view_kind": "simulated_acquisitions",
            "start_s": 0, "end_s": 10, "point_lat_deg": 0, "point_lon_deg": 0,
            "metrics": {"coarser_axis_m": metric},
        }],
        metadata={
            "initial_jd_utc": 2461041.5,
            "grid": {"order": 0, "cell_indices": [0]},
            "ground_track": [{"time_s": 0, "latitude_deg": 0, "longitude_deg": 0}],
        },
    )


def test_map_and_fleet_review_queries_share_metric_selection(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_map_product(first, analysis_id="first", metric=3.0)
    _write_map_product(second, analysis_id="second", metric=1.0)
    request = {"metric": "coarser_axis_m", "metric_direction": "min", "time_selector": "at_time", "time_s": 5}
    one = query_imaging_map(str(first), request)
    fleet = query_imaging_fleet([str(first), str(second)], request)
    assert one["status"] == fleet["status"] == "completed"
    assert one["grid"]["best_metric"] == [3.0]
    assert fleet["grid"]["best_metric"] == [1.0]
    assert fleet["grid"]["winner_analysis_id"] == ["second"]
    absolute = query_imaging_fleet(
        [str(first), str(second)],
        {"metric": "coarser_axis_m", "time_selector": "at_time", "time_jd_utc": 2461041.5},
    )
    assert absolute["status"] == "completed"


def test_normal_review_map_cli_renders_selected_layer_and_receipt(tmp_path: Path) -> None:
    product = tmp_path / "product"
    _write_map_product(product, analysis_id="plot-analysis", metric=3.0)
    destination = tmp_path / "rendered" / "coverage_map.png"
    completed = subprocess.run(
        [
            sys.executable, "-m", "sim.review", "imaging", "map", str(product),
            "--request-json", '{"metric":"coarser_axis_m","time_selector":"whole_run"}',
            "--plot", str(destination), "--json",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    assert result["plot_path"] == str(destination.resolve())
    assert result["plot"]["ground_track_included"] is True
    assert destination.is_file()
    assert destination.with_suffix(".quality.json").is_file()
    receipt = Path(result["plot_receipt"])
    assert receipt.is_file()
    receipt_payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert receipt_payload["request"]["metric"] == "coarser_axis_m"
    assert receipt_payload["ground_track_included"] is True


def test_fleet_windows_cli_dispatches_explicit_review_request(tmp_path: Path, capsys) -> None:
    product = tmp_path / "fleet-member"
    _write_map_product(product, analysis_id="member", metric=1.0)
    request = {
        "products": {"member": str(product)},
        "tested_subsets": [{"id": "one", "members": ["member"]}],
        "windows": [{"id": "w0", "start_s": 0.0, "end_s": 10.0}],
        "variant": {"id": "quality", "thresholds": {"coarser_axis_m": 0.0}},
        "order": 0,
        "region_cell_indices": [0],
        "denominator_cell_indices": [0],
        "target_area_fraction": 1.0,
    }
    assert imaging_cli.main([
        "fleet-windows", "--request-json", json.dumps(request), "--json",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "qualifying"
    assert result["smallest_tested_qualifying_fleet"]["subset_id"] == "one"


def test_point_route_can_query_existing_product_with_nested_selection(tmp_path: Path) -> None:
    product = tmp_path / "point-product"
    write_imaging_product(
        product,
        analysis={
            "analysis_id": "analysis-1", "source_run_id": "run-1",
            "source_database_sha256": "a" * 64, "source_config_sha256": "b" * 64,
            "model_version": "test-model-1", "request": {"payload_id": "eo", "mode": "framing"},
            "time_start_s": 0, "time_end_s": 100,
        },
        collections=[{"collection_id": "collection-1", "spacecraft_id": "sat", "payload_id": "eo", "mode": "framing", "start_s": 0, "end_s": 10}],
        point_observations=[{
            "observation_id": "observation-1", "point_product_id": "point-1", "acquisition_id": "collection-1", "spacecraft_id": "sat",
            "payload_id": "eo", "mode": "framing", "point_lat_deg": 10, "point_lon_deg": 20,
            "start_s": 0, "end_s": 10, "resolution_axis_1_m": 2.0, "resolution_axis_2_m": 3.0,
        }],
        metadata={"initial_jd_utc": 2461041.5, "evaluated_points": [{"latitude_deg": 10, "longitude_deg": 20, "point_product_id": "point-1"}]},
    )
    result = evaluate_imaging_point(
        "unused-run-dir", str(product), 10, 20,
        selection={"time_selector": "at_time", "time_s": 5},
    )
    assert result["answer"]["status"] == "available"
    assert result["answer"]["winner"]["observation_id"] == "observation-1"
    completed = subprocess.run(
        [
            sys.executable, "-m", "sim.review", "imaging", "point", "unused-run-dir", str(product),
            "10", "20", "--request-json", '{"selection":{"time_selector":"at_time","time_s":5}}', "--json",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(completed.stdout)["answer"]["winner"]["observation_id"] == "observation-1"
