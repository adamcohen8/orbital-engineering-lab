from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sim.agent_task.runner import inspect_output
from sim.imaging.store import write_imaging_product
from sim.review import ReviewWorkspace, discover_review_products
from sim.review.manifest import write_workflow_review


def _parent_run(tmp_path: Path) -> tuple[Path, str]:
    output = tmp_path / "run"
    review = output / "review"
    review.mkdir(parents=True)
    with sqlite3.connect(review / "run.sqlite") as connection:
        connection.execute(
            "CREATE TABLE run_metadata ("
            "run_id TEXT, scenario_name TEXT, config_sha256 TEXT, review_schema_version INTEGER)"
        )
        connection.execute(
            "INSERT INTO run_metadata VALUES (?, ?, ?, ?)",
            ("run-1", "discovery-fixture", "c" * 64, 1),
        )
        connection.commit()
    with ReviewWorkspace.open(output, protected=True) as workspace:
        parent_sha256 = str(workspace.evidence_identity()["sha256"])
    return output, parent_sha256


def test_discovery_routes_declared_imaging_product_without_rehashing_database(tmp_path: Path) -> None:
    output, parent_sha256 = _parent_run(tmp_path)
    product_dir = output / "orbital_analysis" / "imaging" / "image-1"
    write_imaging_product(
        product_dir,
        analysis={
            "analysis_id": "image-1",
            "source_run_id": "run-1",
            "source_database_sha256": parent_sha256,
            "source_config_sha256": "c" * 64,
            "model_version": "test-model",
            "request": {},
        },
    )
    (output / "master_run_summary.json").write_text(
        json.dumps({"imaging": [{"analysis_id": "image-1", "product_dir": str(product_dir)}]}),
        encoding="utf-8",
    )

    result = discover_review_products(output, protected=True)

    assert result["schema"] == "oel.review.product_discovery.v1"
    assert result["product_count"] == 1
    product = result["products"][0]
    assert product["product_kind"] == "imaging"
    assert product["product_dir"] == "orbital_analysis/imaging/image-1"
    assert product["source_identity"]["disposition"] == "matches"
    assert product["integrity_disposition"] == "declared"
    assert product["database_sha256"] == product["manifest_receipt"]["database_sha256"]
    assert product["query_route"]["mcp_tool"] == "oel.review_imaging.v1"
    assert str(output) not in json.dumps(product)


def test_discovery_marks_an_imaging_product_bound_to_other_parent(tmp_path: Path) -> None:
    output, _parent_sha256 = _parent_run(tmp_path)
    product_dir = output / "imaging" / "wrong-parent"
    write_imaging_product(
        product_dir,
        analysis={
            "analysis_id": "wrong-parent",
            "source_run_id": "other-run",
            "source_database_sha256": "d" * 64,
            "model_version": "test-model",
            "request": {},
        },
    )
    (output / "master_run_summary.json").write_text(
        json.dumps({"imaging": [{"product_dir": str(product_dir)}]}),
        encoding="utf-8",
    )

    result = discover_review_products(output, protected=True)

    assert result["products"][0]["source_identity"]["disposition"] == "mismatch"


def test_discovery_marks_conflicting_source_config_as_mismatch(tmp_path: Path) -> None:
    output, parent_sha256 = _parent_run(tmp_path)
    product_dir = output / "imaging" / "wrong-config"
    write_imaging_product(
        product_dir,
        analysis={
            "analysis_id": "wrong-config",
            "source_run_id": "run-1",
            "source_database_sha256": parent_sha256,
            "source_config_sha256": "d" * 64,
            "model_version": "test-model",
            "request": {},
        },
    )
    (output / "master_run_summary.json").write_text(
        json.dumps({"imaging": [{"analysis_id": "wrong-config", "product_dir": str(product_dir)}]}),
        encoding="utf-8",
    )

    result = discover_review_products(output, protected=True)

    assert result["products"][0]["source_identity"]["disposition"] == "mismatch"


def test_discovery_classifies_od_tables_in_the_parent_review_store(tmp_path: Path) -> None:
    output, _parent_sha256 = _parent_run(tmp_path)
    with sqlite3.connect(output / "review" / "run.sqlite") as connection:
        connection.execute("CREATE TABLE ogp_od_run (run_id TEXT)")
        connection.commit()

    result = discover_review_products(output, protected=True)

    assert result["product_count"] == 1
    product = result["products"][0]
    assert product["product_kind"] == "ogp_mean_element_od"
    assert product["database_sha256"] == result["source"]["identity"]["sha256"]
    assert len(product["database_sha256"]) == 64
    assert product["table_names"] == ["ogp_od_run"]
    assert product["query_route"]["python_api"] == "sim.review.ReviewWorkspace.query"


def test_discovery_rejects_symlinked_declared_product_in_protected_mode(tmp_path: Path) -> None:
    output, _parent_sha256 = _parent_run(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "imaging_manifest.json").write_text("{}", encoding="utf-8")
    (outside / "imaging_review.sqlite").write_bytes(b"not a product")
    product_dir = output / "imaging" / "escaped"
    product_dir.parent.mkdir()
    try:
        product_dir.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlinks are unavailable on this platform.")
    (output / "master_run_summary.json").write_text(
        json.dumps({"imaging": [{"product_dir": str(product_dir)}]}),
        encoding="utf-8",
    )

    result = discover_review_products(output, protected=True)

    assert result["products"] == []


def test_inspect_output_keeps_standalone_od_manifest_discoverable_without_parent_db(tmp_path: Path) -> None:
    output = tmp_path / "slr-evidence"
    output.mkdir()
    (output / "pro_slr_od_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "oel.pro_slr_od_manifest.v1",
                "status": "complete",
                "problem_sha256": "a" * 64,
                "result_sha256": "b" * 64,
                "files": [],
            }
        ),
        encoding="utf-8",
    )

    payload = inspect_output(output, write_packet=False, protected=True)

    assert payload["status"] == "partial"
    assert payload["review"]["products"]["product_count"] == 1
    product = payload["review"]["products"]["products"][0]
    assert product["product_kind"] == "slr_od_evidence"
    assert product["manifest_relative_path"] == "pro_slr_od_manifest.json"
    assert product["query_route"]["cli"] == "python -m sim.review --products <output-dir>"


def test_quality_product_directory_routes_to_typed_interval_query(tmp_path):
    from sim.imaging.quality_store import write_quality_product

    output = tmp_path / "intervals"
    write_quality_product(output, {"analysis_id": "intervals", "source_run_id": "parent", "request": {}}, [])
    result = discover_review_products(output)
    product, = result["products"]
    assert product["product_kind"] == "imaging_quality"
    assert product["product_dir"] == "."
    assert product["source_identity"]["disposition"] == "unavailable"
    assert product["query_route"]["mcp_tool"] == "oel.query_imaging_intervals.v1"


def test_parent_discovers_quality_intervals_derived_after_run(tmp_path):
    from sim.imaging.quality_store import write_quality_product

    output, parent_sha256 = _parent_run(tmp_path)
    directory = output / "orbital_analysis" / "imaging-intervals" / "intervals"
    write_quality_product(directory, {
        "analysis_id": "intervals", "source_run_id": "run-1",
        "source_database_sha256": parent_sha256, "source_config_sha256": "c" * 64, "request": {},
    }, [])
    result = discover_review_products(output)
    product, = result["products"]
    assert product["product_dir"] == directory.relative_to(output).as_posix()
    assert product["source_identity"]["disposition"] == "matches"


def test_discovery_rejects_workspace_bound_to_different_output_root(tmp_path: Path) -> None:
    first, _ = _parent_run(tmp_path / "first")
    second, _ = _parent_run(tmp_path / "second")
    with ReviewWorkspace.open(first, protected=True) as workspace:
        with pytest.raises(ValueError, match="different output directory"):
            discover_review_products(
                second,
                protected=True,
                workspace=workspace,
                reader=workspace.source_output_reader,
            )


def test_standalone_manifest_requires_producer_contract_and_reports_cap(tmp_path: Path) -> None:
    output = tmp_path / "od-evidence"
    output.mkdir()
    (output / "od_solution.json").write_text("{}", encoding="utf-8")
    (output / "pro_slr_od_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "oel.pro_slr_od_manifest.v1",
                "status": "complete",
                "problem_sha256": "a" * 64,
                "result_sha256": "b" * 64,
                "files": [],
            }
        ),
        encoding="utf-8",
    )
    (output / "od_dataset_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "oel.od_dataset_manifest",
                "dataset_id": "dataset-1",
                "manifest_fingerprint_sha256": "c" * 64,
                "sources": [],
            }
        ),
        encoding="utf-8",
    )

    result = discover_review_products(output, protected=False, max_products=1)

    assert result["product_count"] == 1
    assert result["products"][0]["product_kind"] == "slr_od_evidence"
    assert result["limit_reached"] is True
    assert result["truncated"] is True
    assert result["inventory_complete"] is False


def test_workflow_producer_manifest_exposes_and_executes_local_saved_query(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from integrations.oel_mcp import PublicOELMCPHandlers
    from sim.review.__main__ import main

    output = tmp_path / "workflow"
    output.mkdir()
    (output / "summary.txt").write_text("Bench summary", encoding="utf-8")
    write_workflow_review(
        output_dir=output,
        workflow_type="controller_bench",
        status="complete",
        artifacts={"summary": "summary.txt"},
        recommended_review_order=["local_bench_runs"],
        recommended_queries=[
            {
                "name": "local_bench_runs",
                "description": "Rows emitted by this workflow producer.",
                "sql": "SELECT variant_name, passed FROM bench_runs ORDER BY variant_name",
            },
            {"name": "unsafe_view", "sql": "UPDATE bench_runs SET passed = 1"},
            {"name": "ambiguous", "sql": "SELECT 1 AS n"},
            {"name": "ambiguous", "sql": "SELECT 2 AS n"},
        ],
        tables={
            "bench_runs": [
                {"variant_name": "a", "passed": True},
                {"variant_name": "b", "passed": False},
            ]
        },
    )

    discovered = discover_review_products(output, protected=True)
    workflow, = [item for item in discovered["products"] if item["product_kind"] == "workflow_review"]
    assert workflow["saved_query_names"] == ["local_bench_runs"]
    assert workflow["recommended_queries"] == ["local_bench_runs", "unsafe_view", "ambiguous", "ambiguous"]
    assert workflow["recommended_review_order"] == ["local_bench_runs"]
    assert workflow["artifacts"] == [{"artifact_key": "summary", "artifact_type": "report", "relative_path": "summary.txt"}]
    assert workflow["saved_views_path"] == "review/saved_views.json"
    assert workflow["saved_query_route"]["mcp_tool"] == "oel.inspect_run.v1"

    inspected = inspect_output(
        output,
        query_names=("local_bench_runs", "unsafe_view"),
        write_packet=False,
        protected=True,
    )
    query_rows = {row["name"]: row for row in inspected["review"]["queries"]}
    assert query_rows["local_bench_runs"]["status"] == "ok"
    assert query_rows["local_bench_runs"]["source"] == "workflow_saved_views"
    assert query_rows["local_bench_runs"]["rows"] == [
        {"variant_name": "a", "passed": 1},
        {"variant_name": "b", "passed": 0},
    ]
    assert query_rows["unsafe_view"]["status"] == "unknown_query"

    assert main([str(output), "--list-saved-queries", "--json"]) == 0
    names = {q["name"] for q in json.loads(capsys.readouterr().out)["queries"]}
    assert "local_bench_runs" in names
    assert {"unsafe_view", "ambiguous"}.isdisjoint(names)
    assert main([str(output), "--saved-query", "local_bench_runs", "--json"]) == 0
    cli_result = json.loads(capsys.readouterr().out)
    assert cli_result["rows"] == [
        {"variant_name": "a", "passed": 1},
        {"variant_name": "b", "passed": 0},
    ]
    handlers = PublicOELMCPHandlers(read_roots=(tmp_path,))
    reply = handlers.inspect_run(
        output_dir=output, query_names=["local_bench_runs"],
        handling={"marking": "PUBLIC", "release_scope": "local_only"},
    )
    assert reply["result"]["review"]["queries"][0]["rows"] == cli_result["rows"]


def test_parent_discovers_a_later_product_in_its_imaging_directory(tmp_path):
    output, digest = _parent_run(tmp_path)
    write_imaging_product(
        output / "imaging" / "late",
        analysis={"analysis_id": "late", "source_run_id": "run-1", "source_database_sha256": digest,
                  "source_config_sha256": "c" * 64, "model_version": "test-model", "request": {}},
    )
    product, = discover_review_products(output, protected=True)["products"]
    assert product["source_identity"]["disposition"] == "matches"
    assert product["product_dir"] == "imaging/late"
