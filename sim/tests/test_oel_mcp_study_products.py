"""Exercise public MCP study publication against real retained OEL products."""

from __future__ import annotations

import json

import pytest

from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from sim.tests import test_study_lifecycle as bundle_examples
from sim.tests.test_orbit_bound_source_study import bound_inputs as bound_inputs
from sim.tests.test_schedule_power_study import EPOCH_JD_UTC, _source_inputs
from sim.tests.test_schedule_power_study import inputs as inputs
from sim.tests.test_schedule_power_study import source_chain as source_chain

HANDLING = {"marking": "PUBLIC", "release_scope": "public"}
EXECUTE = {"scope": "execute", "approval_id": "study-build"}
WRITE = {"scope": "write", "approval_id": "study-write"}


def engine(root, *sources):
    return PublicOELMCPHandlers(
        read_roots=(root, *sources),
        write_roots=(root,),
        approval_policy=ExecutionApprovalPolicy(
            execution_approval_ids=frozenset({"study-build"}), write_approval_ids=frozenset({"study-write"})
        ),
    )


def write_json(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def test_study_bundle_product(tmp_path, monkeypatch):
    monkeypatch.setenv("OEL_MCP_OPERATION_LEDGER_ROOT", str(tmp_path / "private-ledger"))
    tmp_path = tmp_path / "workspace"
    tmp_path.mkdir()
    sources = bundle_examples._write_sources(tmp_path / "sources", ("trajectory_targeting",))
    args = {
        "request_path": write_json(tmp_path / "request.json", bundle_examples._request()),
        "plan_path": write_json(tmp_path / "plan.json", bundle_examples._plan()),
        "claims_path": write_json(tmp_path / "claims.json", bundle_examples._claims()),
        "evidence": [{"step_id": key, "path": str(path)} for key, path in sources.items()],
        "output_dir": str(tmp_path / "bundle"),
        "approval": {**WRITE, "operation_id": "bundle-fixture"},
        "handling": HANDLING,
    }
    api = engine(tmp_path)
    result = api.call("oel.study.build_bundle.v1", args)
    assert result["status"] == "completed", result
    plan_file = tmp_path / "bundle" / "study_plan.json"
    assert plan_file.is_file()
    assert api.call("oel.study.build_bundle.v1", args)["status"] == "completed"
    plan_file.write_text("{}")
    stale = api.call("oel.study.build_bundle.v1", args)
    assert stale["error"]["type"] == "StoredArtifactStale"


@pytest.mark.parametrize("kind", ["schedule", "source_schedule", "orbit_bound"])
def test_build_and_review_power_study(tmp_path, kind, request):
    roots = []
    if kind == "orbit_bound":
        root, _, problem = request.getfixturevalue("bound_inputs")
        roots.append(root)
        args = {"source_plan_path": str(root / "source_plan.json"), "orbit_history_dir": str(root / "orbit_history")}
    else:
        fixture = request.getfixturevalue("inputs")
        schedule, problem, history = fixture
        if kind == "source_schedule":
            root = request.getfixturevalue("source_chain")
            roots.append(root)
            problem, history = _source_inputs(fixture)
            args = {"source_plan_path": str(root / "source_plan.json")}
        else:
            args = {"schedule_dir": str(schedule), "schedule_epoch_jd_utc": EPOCH_JD_UTC}
        args["history_path"] = write_json(tmp_path / "history.json", history)
    api = engine(tmp_path, *roots)
    output = str(tmp_path / "study")
    result = api.call(
        "oel.study.build_schedule_power.v1",
        {
            **args,
            "kind": kind,
            "problem_path": write_json(tmp_path / "problem.json", problem),
            "output_dir": output,
            "observation_load_w": 180,
            "downlink_load_w": 120,
            "approval": EXECUTE,
            "handling": HANDLING,
        },
    )
    assert result["status"] == "completed", result
    retained = api.call(
        "oel.study.review_schedule_power.v1",
        {"kind": kind, "product_dir": output, "approval": EXECUTE, "handling": HANDLING},
    )
    assert retained["status"] == "completed", retained
    assert retained["result"]["verification"] == result["result"]["verification"]


def test_validate_study_documents_before_build(tmp_path):
    api = engine(tmp_path)
    args = {"request_path": write_json(tmp_path / "request.json", bundle_examples._request()), "handling": HANDLING}
    for label, path, data in (
        ("request", None, None),
        ("plan", "plan_path", bundle_examples._plan()),
        ("claims", "claims_path", bundle_examples._claims()),
    ):
        if path:
            args[path] = write_json(tmp_path / (label + ".json"), data)
        verified = api.call("oel.study.validate_documents.v1", args)
        assert verified["status"] == "completed", verified
        assert verified["result"][label]["study_id"] == "portable-study-v1"
    del args["plan_path"]
    assert api.call("oel.study.validate_documents.v1", args)["status"] == "failed"


def test_export_history_and_build_link_match_cli_products(tmp_path, bound_inputs):
    from sim.analysis.orbit_bound_sources import verify_orbit_bound_link
    from sim.analysis.orbit_history_product import verify_orbit_history_product

    root, _, _ = bound_inputs
    api = engine(tmp_path, root)
    orbit = tmp_path / "export"
    args = {
        "completed_run": str(root / "completed_run"),
        "object_id": "SAT-A",
        "output_dir": str(orbit),
        "handling": HANDLING,
        "approval": WRITE,
    }
    exported = api.call("oel.study.export_orbit_history.v1", args)
    assert exported["status"] == "completed", exported
    expected, _ = verify_orbit_history_product(root / "orbit_history")
    actual, history = verify_orbit_history_product(orbit)
    assert actual == expected == exported["result"]["verification"]
    native = json.loads((root / "link/link_analysis_manifest.json").read_text())
    link = tmp_path / "ground-link"
    args = {
        "config_path": write_json(tmp_path / "link.json", native["normalized_config"]),
        "orbit_history_dir": str(orbit),
        "output_dir": str(link),
        "first_sample_index": 90,
        "last_sample_index": 120,
        "station_latitude_deg": 0,
        "station_longitude_deg": 79.53938163,
        "station_height_km": 0,
        "approval": EXECUTE,
        "handling": HANDLING,
    }
    linked = api.call("oel.study.build_orbit_bound_link.v1", args)
    assert linked["status"] == "completed", linked
    assert linked["result"]["verification"]["parent_history_sha256"] == actual["history_semantic_sha256"]
    assert verify_orbit_bound_link(link, history) == verify_orbit_bound_link(root / "link", history)
    args.update(last_sample_index=100000, output_dir=str(tmp_path / "invalid"))
    assert api.call("oel.study.build_orbit_bound_link.v1", args)["status"] == "failed"
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("storage", ["wal", "capsule"])
def test_study_orbit_export_preserves_database_receipt(tmp_path, bound_inputs, storage):
    import shutil
    import sqlite3
    from contextlib import ExitStack, closing

    from sim.analysis.orbit_history_product import export_orbit_history_product
    from sim.review.evidence_capsule import create_evidence_capsule

    root, _, _ = bound_inputs
    run = tmp_path / "source"
    review = run / "review"
    review.mkdir(parents=True)
    db = review / "run.sqlite"
    shutil.copyfile(root / "completed_run/review/run.sqlite", db)
    shutil.copyfile(root / "completed_run/effective_config.json", run / "effective_config.json")
    with ExitStack() as stack:
        if storage == "wal":
            connection = stack.enter_context(closing(sqlite3.connect(db)))
            assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
            connection.execute("UPDATE run_metadata SET scenario_name='wal-example'")
            connection.commit()
        expected = export_orbit_history_product(run, object_id="SAT-A", output_dir=tmp_path / "native")
        if storage == "capsule":
            create_evidence_capsule(db, remove_original=True)
            # Capsule bytes are only the retained representation.  The MCP
            # hydrates them into the SQLite input consumed by the exporter;
            # both representations must count against its aggregate input
            # ceiling so compression cannot hide the effective input size.
            from integrations.oel_mcp.study_product_tools import _Inputs

            api = engine(tmp_path)
            source_bytes = sum(
                (run / "review" / name).stat().st_size
                for name in ("evidence_capsule.json", "run.sqlite.gz")
            ) + (run / "effective_config.json").stat().st_size
            inputs = _Inputs(api.path_policy, tmp_path / "capture-scratch")
            captured = inputs.capture_review_store(run)
            hydrated_bytes = (captured / "review/run.sqlite").stat().st_size
            assert inputs.size == source_bytes + hydrated_bytes
        result = engine(tmp_path).call(
            "oel.study.export_orbit_history.v1",
            {
                "completed_run": str(run),
                "object_id": "SAT-A",
                "output_dir": str(tmp_path / "export"),
                "handling": HANDLING,
                "approval": WRITE,
            },
        )
        assert result["status"] == "completed", result
        assert result["result"]["verification"] == expected
