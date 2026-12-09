"""Review rows must preserve every selected evidence value without ambiguity."""
import sqlite3
from pathlib import Path

import pytest

from sim.review import ReviewQueryError, ReviewWorkspace


@pytest.fixture
def workspace(tmp_path: Path):
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    with sqlite3.connect(review_dir / "run.sqlite") as conn:
        conn.execute("CREATE TABLE evidence (value REAL)")
        conn.execute("INSERT INTO evidence VALUES (2.0)")
    with ReviewWorkspace.open(tmp_path) as opened:
        yield opened


def test_case_distinct_aliases_preserve_their_own_values(workspace):
    result = workspace.query("SELECT value AS Range, value * 3 AS range FROM evidence")
    assert result.columns == ["Range", "range"]
    assert result.rows == [{"Range": 2.0, "range": 6.0}]


@pytest.mark.parametrize("where", ["", " WHERE 0"])
def test_duplicate_names_require_explicit_unique_aliases(workspace, where):
    with pytest.raises(ReviewQueryError, match="unique.*aliases"):
        workspace.query("SELECT a.value, b.value FROM evidence a JOIN evidence b" + where)


def test_display_truncation_preserves_float_extremes_and_column_identity(workspace):
    from sim.review.precision import format_query_rows

    raw = workspace.query("SELECT 1.7976931348623157e308 AS huge, 5e-324 AS tiny, "
                          "1e999 AS inf, -1.9999999999999998 AS X, 0.58 AS x, 9007199254740993 AS id")
    rows, _ = format_query_rows(raw, decimal_places=0, column_decimal_places={"tiny": 324, "x": 2})
    assert rows == [{**raw.rows[0], "X": -1.0}]
    assert type(rows[0]["id"]) is int
    assert raw.rows[0]["X"] == -1.9999999999999998
    assert format_query_rows(raw, decimal_places=323)[0][0]["tiny"] == 0.0


def test_named_query_catalog_can_be_scoped_to_present_source_tables(tmp_path, capsys):
    import json

    from sim.review.__main__ import main

    review = tmp_path / "review"
    review.mkdir()
    with sqlite3.connect(review / "run.sqlite") as connection:
        connection.execute("CREATE TABLE run_metadata (scenario_name TEXT)")

    assert main([str(tmp_path), "--list-saved-queries", "--json"]) == 0
    entries = json.loads(capsys.readouterr().out)["queries"]
    assert [entry["name"] for entry in entries] == ["run_metadata"]
    assert entries[0]["source_tables"] == ["run_metadata"]
    assert entries[0]["sql"] == "SELECT * FROM run_metadata"

    assert main(["--list-saved-queries", "--json"]) == 0
    assert "object_final_state" in {q["name"] for q in json.loads(capsys.readouterr().out)["queries"]}


def test_named_queries_execute_against_domain_writer_schemas(tmp_path):
    from sim.ground_segment.artifacts import insert_ground_review
    from sim.reporting.docking import insert_docking_samples
    from sim.reporting.review_store import _create_schema
    from sim.review.queries import list_saved_review_queries
    from sim.spacecraft_resources.artifacts import insert_resource_review

    review = tmp_path / "review"
    review.mkdir()
    with sqlite3.connect(review / "run.sqlite") as connection:
        _create_schema(connection)
        insert_docking_samples(connection, [])
        insert_ground_review(connection, [{"time_s": 0, "objects": {}, "contacts": {}, "packets": []}])
        insert_resource_review(connection, {"sat": [{"time_s": 0, "thermal_node.bus.temperature_k": 270.0}]})

    with ReviewWorkspace.open(tmp_path) as workspace:
        available = set(workspace.tables())
        for item in list_saved_review_queries():
            query = item.for_workspace(workspace)
            if available.issuperset(query.source_tables):
                try:
                    workspace.query(query.sql, max_rows=1)
                except ReviewQueryError as exc:
                    pytest.fail(f"{query.name} failed against its writer's schema: {exc}")


def test_product_cli_discovers_a_dedicated_od_database(tmp_path, capsys):
    import json

    from sim.review.__main__ import main

    review = tmp_path / "review"
    review.mkdir()
    with sqlite3.connect(review / "run.sqlite") as connection:
        connection.execute("CREATE TABLE iod_hypotheses (hypothesis_id TEXT)")
    assert main([str(tmp_path), "--products"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["product_count"] == 1
    assert receipt["products"][0]["product_kind"] == "initial_orbit_determination"
    assert receipt["products"][0]["database_path"] == "review/run.sqlite"


def test_navigation_comparison_requires_the_same_object_sample_time_and_frame(tmp_path):
    from sim.reporting.review_store import _create_schema
    from sim.review.queries import get_saved_review_query

    review = tmp_path / "review"
    review.mkdir()
    with sqlite3.connect(review / "run.sqlite") as conn:
        _create_schema(conn)
        for oid, frame in (("a", "eci"), ("b", "teme"), ("c", "cr3bp_rotating")):
            conn.execute("INSERT INTO object_state_frame VALUES (?, ?)", (oid, frame))
            conn.executemany(
                "INSERT INTO object_state (sample_index, time_s, object_id, pos_x_eci_km) VALUES (?, ?, ?, ?)",
                [(0, 0, oid, 7000), (1, 5, oid, 7010)],
            )
            conn.executemany(
                "INSERT INTO object_belief VALUES (?, ?, ?, 0, 'position_x', ?, 'km', ?)",
                [(0, 0, oid, 7002, frame if oid == "c" else "ECI"),
                 (1, 6, oid, 7012, frame if oid == "c" else "ECI")],
            )
    with ReviewWorkspace.open(tmp_path) as ws:
        rows = ws.query(get_saved_review_query("onboard_navigation_comparison", workspace=ws).sql).rows
    differences = {(r["object_id"], r["sample_index"]): r["belief_minus_truth"] for r in rows}
    assert differences == {
        ("a", 0): 2.0, ("a", 1): None, ("b", 0): None, ("b", 1): None, ("c", 0): 2.0, ("c", 1): None,
    }
