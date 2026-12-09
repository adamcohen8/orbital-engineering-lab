from __future__ import annotations

import json
from pathlib import Path

import pytest

import integrations.oel_mcp.access_chain_tools as access_tools
from integrations.oel_mcp.access_chain_tools import CONTRACTS, dispatch
from integrations.oel_mcp.policy import MCPPathPolicy

HANDLING = {"marking": "PUBLIC", "release_scope": "public"}
REQUEST = {
    "analysis_id": "downlink",
    "service_rate_bps": 1_000_000,
    "paths": [{"path_id": "direct", "links": ["link_a"]}],
    "include_timeline": False,
}


class _Harness:
    def __init__(self, root: Path) -> None:
        self.path_policy = MCPPathPolicy(read_roots=(root,), write_roots=(root,))
        self.active_operation_id = None

    def _envelope(self, *, operation, **_kwargs):
        try:
            return {"status": "completed", "result": operation(), "error": None}
        except Exception as exc:  # pragma: no cover - mirrors BaseOELMCPHandlers
            return {"status": "failed", "result": None, "error": {"type": type(exc).__name__}}


def _source_run(root: Path) -> Path:
    run = root / "run" / "review"
    run.mkdir(parents=True)
    (run / "run.sqlite").write_bytes(b"fixture")
    return run.parent


def _raw_result() -> dict:
    return {
        "schema_version": "oel.access-chains.v1",
        "analysis_id": "downlink",
        "summary": {
            "horizon_start_s": 0.0,
            "horizon_end_s": 10.0,
            "available_duration_s": 5.0,
            "redundant_duration_s": 0.0,
            "lost_service_duration_s": 0.0,
            "available_fraction": 0.5,
            "path_count": 1,
        },
        "source_run": {"run_id": "run-1", "scenario_name": "fixture", "config_sha256": "a" * 64},
        "paths": [
            {
                "path_id": "direct",
                "links": ["link_a"],
                "endpoint_sequence": [["spacecraft", "sat"], ["fixed_wgs84_site", "site"]],
                "excluded_ground_stations": [],
                "windows": [{"start_s": 1.0, "end_s": 6.0}],
            }
        ],
        "service_windows": [{"start_s": 1.0, "end_s": 6.0}],
        "lost_service_segments": [],
        "ranked_samples": [{"time_s": 2.0}],
    }


def test_contracts_are_public_and_split_read_from_write() -> None:
    assert tuple(contract.tool_id for contract in CONTRACTS) == (
        "oel.derive_access_chain.v1",
        "oel.replay_access_chain.v1",
    )
    derive, replay = CONTRACTS
    assert derive.writes is True
    assert derive.risk_class == "R1_write"
    assert replay.writes is False
    assert replay.risk_class == "R0_read"
    assert derive.deployment_profiles == replay.deployment_profiles == ("public_local",)


def test_replay_returns_bounded_summary_without_artifact_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _source_run(tmp_path)
    monkeypatch.setattr(access_tools, "evaluate_completed_run", lambda *args, **kwargs: (object(), _raw_result()))
    handler = _Harness(tmp_path)

    envelope = dispatch(
        handler,
        CONTRACTS[1],
        {"run_dir": str(run), "request": REQUEST, "exclude_ground_stations": [], "handling": HANDLING},
    )
    result = envelope["result"]
    assert result["status"] == "completed"
    assert result["path_summaries"][0]["path_id"] == "direct"
    assert result["service_window_count"] == 1
    assert result["ranked_sample_count"] == 1
    assert result["artifacts"] == []
    assert result["output_dir"] == ""


def test_derivation_stages_and_publishes_new_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _source_run(tmp_path)
    raw = _raw_result()
    monkeypatch.setattr(
        access_tools,
        "evaluate_completed_run",
        lambda *args, **kwargs: (type("Chain", (), {"include_timeline": False})(), raw),
    )

    def fake_writer(result, output_dir, **_kwargs):
        output_dir.mkdir(parents=False, exist_ok=False)
        path = output_dir / "access_chain.json"
        path.write_text(json.dumps(result), encoding="utf-8")
        return {"evidence_json": str(path)}

    monkeypatch.setattr(access_tools, "write_access_chain_artifacts", fake_writer)
    target = tmp_path / "derived"
    handler = _Harness(tmp_path)
    envelope = dispatch(
        handler,
        CONTRACTS[0],
        {
            "run_dir": str(run),
            "request": REQUEST,
            "exclude_ground_stations": [],
            "output_dir": str(target),
            "approval": {"approval_id": "write", "scope": "write"},
            "handling": HANDLING,
        },
    )
    result = envelope["result"]
    assert target.is_dir()
    assert (target / "access_chain.json").is_file()
    assert result["output_dir"] == str(target)
    assert result["artifacts"] == [{"artifact_id": "evidence_json", "path": str(target / "access_chain.json")}]
    assert not any(path.name.startswith(".oel-") for path in tmp_path.iterdir())


def test_derivation_rejects_existing_target_before_evaluation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _source_run(tmp_path)
    target = tmp_path / "derived"
    target.mkdir()
    called = False

    def fail_evaluate(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("source evaluation should not run for an existing target")

    monkeypatch.setattr(access_tools, "evaluate_completed_run", fail_evaluate)
    handler = _Harness(tmp_path)
    envelope = dispatch(
        handler,
        CONTRACTS[0],
        {
            "run_dir": str(run),
            "request": REQUEST,
            "exclude_ground_stations": [],
            "output_dir": str(target),
            "approval": {"approval_id": "write", "scope": "write"},
            "handling": HANDLING,
        },
    )
    assert envelope["result"] is None
    assert envelope["error"]["type"] == "FileExistsError"
    assert called is False


def test_explicit_unrecognized_review_file_cannot_fall_back_to_sibling_store(tmp_path: Path) -> None:
    run = _source_run(tmp_path)
    alias = run / "review" / "alias.sqlite"
    alias.write_bytes(b"not the requested review store")
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    with pytest.raises(ValueError, match="run.sqlite or run.sqlite.gz"):
        with access_tools._source_store(MCPPathPolicy(read_roots=(tmp_path,), write_roots=(tmp_path,)), alias, scratch):
            pass


def test_real_link_evidence_and_verified_capsule_share_a_replay_identity(tmp_path):
    import yaml

    from integrations.oel_mcp.execution import ExecutionApprovalPolicy
    from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
    from sim.api import SimulationConfig, SimulationSession
    from sim.review.evidence_capsule import create_evidence_capsule

    fixture = Path(__file__).resolve().parents[2] / "examples/configs/public_access_chains.yaml"
    config = yaml.safe_load(fixture.read_text())
    run = tmp_path / "run"
    config["outputs"]["output_dir"] = str(run)
    request = config["outputs"]["orbital_analysis"].pop("access_chains")[0]
    request["include_timeline"] = False
    SimulationSession.from_config(SimulationConfig.from_dict(config)).run()
    handler = PublicOELMCPHandlers(
        read_roots=(tmp_path,),
        write_roots=(tmp_path,),
        approval_policy=ExecutionApprovalPolicy(write_approval_ids=frozenset({"derive"})),
    )
    args = {"run_dir": str(run), "request": request, "exclude_ground_stations": [], "handling": HANDLING}
    output = tmp_path / "chain"
    produced = handler.call(
        "oel.derive_access_chain.v1",
        {**args, "output_dir": str(output), "approval": {"scope": "write", "approval_id": "derive"}},
    )
    assert produced["status"] == "completed", produced
    assert (output / "access_chain.json").is_file()
    assert produced["result"]["summary"]["available_duration_s"] > 0

    db = run / "review/run.sqlite"
    create_evidence_capsule(db, remove_original=True)
    for location in (run, db.with_suffix(".sqlite.gz")):
        replay = handler.call("oel.replay_access_chain.v1", {**args, "run_dir": str(location)})
        assert replay["status"] == "completed", replay
        assert replay["result"]["result_sha256"] == produced["result"]["result_sha256"]
