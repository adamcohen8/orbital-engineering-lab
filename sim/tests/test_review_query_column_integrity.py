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


@pytest.mark.parametrize("protected", [False, True])
def test_batch_table_names_follow_overlapping_snapshot_assignments(tmp_path, monkeypatch, protected):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from types import SimpleNamespace

    from sim.review import workspace as workspace_module
    from sim.security.input_reads import SecureReadChanged

    database = tmp_path / "run.sqlite"
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("CREATE TABLE first (x INTEGER)")
        conn.execute("INSERT INTO first VALUES (10)")

    # Pause one first-time reader before capture. The competing batch
    # freezes a snapshot and primes both metadata and query connections.
    owner = threading.get_ident()
    started = threading.Event()
    resume = threading.Event()

    def scheduled_ident():
        ident = threading.get_ident()
        if ident != owner and not started.is_set():
            started.set()
            assert resume.wait(5)
        return ident

    with ReviewWorkspace.open(database, protected=protected) as opened:
        monkeypatch.setattr(workspace_module, "threading", SimpleNamespace(get_ident=scheduled_ident))

        def evidence():
            return (
                opened.tables(), list(opened.table_columns()),
                opened.query("SELECT x FROM first").rows, opened.evidence_identity(),
            )

        def delayed():
            with opened.frozen_query_batch():
                return evidence()

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(delayed)
            try:
                assert started.wait(5)
                with opened.frozen_query_batch():
                    original = evidence()
                    assert original[:3] == (["first"], ["first"], [{"x": 10}])
                    with closing(sqlite3.connect(database)) as writer, writer:
                        writer.execute("CREATE TABLE second (y INTEGER)")
                        writer.execute("UPDATE first SET x = 20")
                    resume.set()
                    observed = future.result(timeout=5)
                    # Compare to discovery on the actual current bytes, independent
                    # of the lifetime of query connections and column metadata.
                    with closing(opened._connect()) as reader:
                        names = reader.execute("SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name")
                        expected = [row["name"] for row in names]
                    assert observed[0] == expected
                    assert opened.tables() == expected
                    assert observed == original
                    assert evidence() == original
                    with pytest.raises(SecureReadChanged):
                        opened.assert_source_unchanged()
            finally:
                resume.set()


def test_frozen_batch_shares_ordered_names_with_query_binding(workspace, monkeypatch):
    from sim.review.queries import get_saved_review_query
    from sim.security.input_reads import SecureReadChanged

    assert workspace.tables() == ["evidence"]
    with sqlite3.connect(workspace.db_path) as writer:
        writer.execute("CREATE TABLE object_state_frame (object_id TEXT, state_frame TEXT)")
        writer.execute('CREATE TABLE "Alpha" (value REAL)')
    expected = ["Alpha", "evidence", "object_state_frame"]
    assert workspace.tables() == expected

    reads = []
    original = workspace._connect

    def counted(**kwargs):
        reads.append(True)
        return original(**kwargs)

    monkeypatch.setattr(workspace, "_connect", counted)
    with workspace.frozen_query_batch():
        workspace.tables().clear()
        with workspace.frozen_query_batch():
            saved = get_saved_review_query("object_final_state", workspace=workspace)
            assert "frames.state_frame" in saved.sql
            workspace.tables().append("mutated")
        assert workspace.tables() == expected
        assert len(reads) == 1
        with sqlite3.connect(workspace.db_path) as writer:
            writer.execute("DROP TABLE object_state_frame")
        assert workspace.tables() == expected
        with pytest.raises(SecureReadChanged):
            workspace.assert_source_unchanged()

    with workspace.frozen_query_batch():
        assert workspace.tables() == expected
        assert len(reads) == 2
    with workspace.frozen_query_batch():
        workspace.table_columns().clear()
        assert workspace.tables() == expected
        assert len(reads) == 4
    assert workspace.tables() == expected
    assert len(reads) == 5
    with ReviewWorkspace.open(workspace.output_dir) as reopened:
        assert reopened.tables() == ["Alpha", "evidence"]


def test_frozen_batch_owns_column_inventory_but_never_caller_mutations(workspace, monkeypatch):
    original = workspace._connect
    reads = []

    def counted(**kwargs):
        if not kwargs.get("authorize"):
            reads.append(True)
        return original(**kwargs)

    monkeypatch.setattr(workspace, "_connect", counted)
    expected = workspace.table_columns()
    reads.clear()
    with workspace.frozen_query_batch():
        first = workspace.table_columns()
        first["evidence"][0]["name"] = "modified"
        first["evidence"].append({})
        first["extra"] = []
        with workspace.frozen_query_batch():
            assert workspace.table_columns() == expected
            with pytest.raises(ReviewQueryError):
                workspace.query("SELECT * FROM pragma_table_info('evidence')")
        assert workspace.table_columns() == expected
        assert reads == [True]
    with workspace.frozen_query_batch():
        assert workspace.table_columns() == expected
    assert reads == [True, True]


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize("sidecar", [False, True])
def test_live_schema_rejects_replacement_between_metadata_and_columns(tmp_path, monkeypatch, protected, sidecar):
    from contextlib import closing

    from sim.reporting.review_store import _local_review_stage, _publish_local_review
    from sim.review import ReviewStoreNotFoundError

    directory = tmp_path / "review"
    directory.mkdir()

    def publish(table):
        with _local_review_stage(directory) as staged:
            with closing(sqlite3.connect(staged)) as conn, conn:
                conn.execute(f"CREATE TABLE {table} (x INTEGER)")
            _publish_local_review(staged, directory / "run.sqlite", generated_utc="2026-01-01T00:00:00Z")

    publish("first")
    if not sidecar:
        (directory / "schema.json").unlink()
    with ReviewWorkspace.open(tmp_path, protected=protected) as opened:
        original = opened._schema_metadata

        def replace_after_metadata():
            metadata = original()
            publish("second")
            return metadata

        def unexpected_capture():
            pytest.fail("Live schema discovery should not hash or freeze the database")

        monkeypatch.setattr(opened, "_capture_source_records", unexpected_capture)
        with monkeypatch.context() as patch:
            patch.setattr(opened, "_schema_metadata", replace_after_metadata)
            with pytest.raises(ReviewStoreNotFoundError, match="changed"):
                opened.schema()
        current = opened.schema()
        assert "first" not in current["tables"]
        assert "second" in current["tables"]
        assert list(current["columns"]) == ["second"]
        assert not opened._source_frozen


@pytest.fixture
def publish_generation(tmp_path):
    from contextlib import closing

    from sim.reporting.review_store import _local_review_stage, _publish_local_review
    from sim.review.evidence_capsule import create_evidence_capsule

    directory = tmp_path / "review"
    directory.mkdir()
    database = directory / "run.sqlite"

    def publish(table, *, compress=True):
        with _local_review_stage(directory) as staged:
            with closing(sqlite3.connect(staged)) as conn, conn:
                conn.execute(f"CREATE TABLE {table} (x INTEGER)")
                conn.execute(f"INSERT INTO {table} VALUES (1)")
            _publish_local_review(staged, database, generated_utc="2026-01-01T00:00:00Z")
        if compress:
            return create_evidence_capsule(database, remove_original=True)

    return publish


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize("recompress", [False, True])
def test_live_schema_rejects_superseded_hydrated_database(tmp_path, protected, recompress, publish_generation):
    from sim.review import ReviewStoreNotFoundError

    publish_generation("first")
    with ReviewWorkspace.open(tmp_path, protected=protected) as opened:
        assert list(opened.schema()["columns"]) == ["first"]
        assert not opened._source_frozen
        publish_generation("second", compress=recompress)
        with pytest.raises(ReviewStoreNotFoundError, match="Reopen"):
            opened.schema()

    with ReviewWorkspace.open(tmp_path, protected=protected) as current:
        schema = current.schema()
        assert "second" in schema["tables"] and "first" not in schema["tables"]
        assert list(schema["columns"]) == ["second"]


@pytest.mark.parametrize("protected", [False, True])
def test_open_rejects_recompression_before_first_schema_identity(
    tmp_path, monkeypatch, protected, publish_generation,
):
    from sim.review import ReviewStoreNotFoundError

    publish_generation("first")
    original = ReviewWorkspace._live_schema_identity
    hydrated = []

    def replace_before_identity(self):
        if not hydrated:
            hydrated.append(self.db_path)
            publish_generation("second")
        return original(self)

    with monkeypatch.context() as patch:
        patch.setattr(ReviewWorkspace, "_live_schema_identity", replace_before_identity)
        with pytest.raises(ReviewStoreNotFoundError):
            with ReviewWorkspace.open(tmp_path, protected=protected) as opened:
                opened.schema()
    assert hydrated and not hydrated[0].exists()
    with ReviewWorkspace.open(tmp_path, protected=protected) as current:
        assert list(current.schema()["columns"]) == ["second"]


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize("operation", ["copy_schema", "identity"])
def test_hydrated_replacement_preserves_origin_across_logical_views(
    tmp_path, protected, operation, publish_generation,
):
    from dataclasses import replace

    from sim.review import ReviewStoreNotFoundError

    entry = publish_generation("first")
    if operation == "identity":
        # No schema identity change can reveal this capsule replacement.
        (tmp_path / "review/schema.json").unlink()
    with ReviewWorkspace.open(tmp_path, protected=protected, logical_output_dir=tmp_path / "view") as opened:
        identity = opened.evidence_identity()
        assert identity["sha256"] == entry["original_sha256"]
        assert identity["relative_path"] == "review/run.sqlite"
        assert replace(opened, output_dir=tmp_path).evidence_identity()["sha256"] == identity["sha256"]
        publish_generation("second")
        if operation == "identity":
            (tmp_path / "review/schema.json").unlink()
        assert opened.query("SELECT x FROM first").rows == [{"x": 1}]
        with pytest.raises(ReviewStoreNotFoundError):
            if operation == "copy_schema":
                replace(opened, output_dir=tmp_path / "logical").schema()
            else:
                opened.evidence_identity()


@pytest.mark.parametrize("protected", [False, True])
def test_freeze_rejects_recompression_after_capsule_verification(
    tmp_path, monkeypatch, protected, publish_generation,
):
    from sim.review import ReviewStoreNotFoundError

    publish_generation("first")
    with ReviewWorkspace.open(tmp_path, protected=protected) as opened:
        verify = opened._current_capsule_identity

        def replace_after_verification():
            original = verify()
            publish_generation("second")
            return original

        monkeypatch.setattr(opened, "_current_capsule_identity", replace_after_verification)
        with pytest.raises(ReviewStoreNotFoundError):
            opened.freeze_source()
        assert not opened._source_frozen


@pytest.mark.parametrize("protected", [False, True])
def test_live_schema_rejects_transition_to_an_earlier_snapshot(
    tmp_path, monkeypatch, protected, publish_generation,
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from sim.review import ReviewStoreNotFoundError

    publish_generation("first", compress=False)
    ready = threading.Event()
    resume = threading.Event()
    owner = threading.get_ident()
    with ReviewWorkspace.open(tmp_path, protected=protected) as opened:
        check = opened._check_publication
        read = opened._schema_metadata

        def pause_before_freeze_completes():
            check()
            if threading.get_ident() != owner and opened._frozen_db_snapshot is not None:
                ready.set()
                assert resume.wait(5)

        def complete_freeze_after_reading_live_metadata():
            result = read()
            assert "second" in result["tables"]
            resume.set()
            pending.result(timeout=5)
            return result

        with ThreadPoolExecutor(max_workers=1) as pool, monkeypatch.context() as patch:
            patch.setattr(opened, "_check_publication", pause_before_freeze_completes)
            patch.setattr(opened, "_schema_metadata", complete_freeze_after_reading_live_metadata)
            pending = pool.submit(opened.freeze_source)
            try:
                assert ready.wait(5)
                publish_generation("second", compress=False)
                with pytest.raises(ReviewStoreNotFoundError, match="changed"):
                    opened.schema()
            finally:
                resume.set()
        frozen = opened.schema()
        assert "first" in frozen["tables"] and "second" not in frozen["tables"]
        assert list(frozen["columns"]) == ["first"]


@pytest.mark.parametrize("protected", [False, True])
def test_hydrated_slice_ignores_unrelated_run_database(tmp_path, protected):
    from contextlib import closing

    from sim.review.evidence_capsule import create_evidence_capsule

    database = tmp_path / "slice.sqlite"
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.execute("CREATE TABLE subset (x INTEGER)")
    create_evidence_capsule(database, remove_original=True)
    with ReviewWorkspace.open(database, protected=protected) as opened:
        with closing(sqlite3.connect(tmp_path / "run.sqlite")) as conn, conn:
            conn.execute("CREATE TABLE unrelated (x INTEGER)")
        assert list(opened.schema()["columns"]) == ["subset"]
        opened.freeze_source()
        assert opened.tables() == ["subset"]


def test_frozen_column_inventory_does_not_mask_changed_source(workspace):
    from sim.security.input_reads import SecureReadChanged

    with workspace.frozen_query_batch():
        expected = workspace.table_columns()
        with sqlite3.connect(workspace.db_path) as writer:
            writer.execute("ALTER TABLE evidence ADD COLUMN detail TEXT")
        assert workspace.table_columns() == expected
        with pytest.raises(SecureReadChanged):
            workspace.assert_source_unchanged()
    with ReviewWorkspace.open(workspace.output_dir) as reopened:
        assert [c["name"] for c in reopened.table_columns()["evidence"]] == ["value", "detail"]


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


def test_precision_ignores_application_decimal_defaults(workspace, monkeypatch):
    from decimal import DefaultContext, Inexact, InvalidOperation

    from sim.review.precision import format_query_rows

    raw = workspace.query("SELECT 1783028520.125 AS time_s, -1.2345e-302 AS tiny, 1.239 AS range_km")
    monkeypatch.setattr(DefaultContext, "Emax", 6)
    monkeypatch.setattr(DefaultContext, "Emin", -6)
    monkeypatch.setitem(DefaultContext.traps, InvalidOperation, False)
    monkeypatch.setitem(DefaultContext.traps, Inexact, True)

    rows, _ = format_query_rows(raw, decimal_places=2, column_decimal_places={"tiny": 304})
    assert rows == [{"time_s": 1783028520.12, "tiny": -1.23e-302, "range_km": 1.23}]


@pytest.mark.parametrize("default", [None, 3])
def test_precision_overrides_preserve_alias_order_and_zero_signs(workspace, default):
    import math

    from sim.review.precision import format_query_rows

    raw = workspace.query("SELECT 1.239 AS X, -1.239 AS x, -0.0 AS kept, -0.009 AS cut, NULL AS missing")
    overrides = {"missing": 1, "x": 2, "X": 1, "kept": 2, "cut": 2}
    rows, metadata = format_query_rows(raw, decimal_places=default, column_decimal_places=overrides)
    assert list(rows[0]) == raw.columns
    assert list(metadata["precision"]["column_decimal_places"].items()) == list(overrides.items())
    assert rows == [{"X": 1.2, "x": -1.23, "kept": -0.0, "cut": 0.0, "missing": None}]
    assert math.copysign(1.0, rows[0]["kept"]) == -1.0
    assert math.copysign(1.0, rows[0]["cut"]) == 1.0
    assert raw.rows[0]["cut"] == -0.009


@pytest.mark.parametrize("invalid", [True, 1.0, [], 325])
def test_precision_override_errors_follow_input_order_and_strict_types(workspace, invalid):
    from sim.review.precision import format_query_rows

    raw = workspace.query("SELECT 1.23 AS x, 4.56 AS y WHERE 0")
    with pytest.raises(ReviewQueryError, match="Decimal places must be an integer"):
        format_query_rows(raw, column_decimal_places={"x": 1, "y": invalid, "unknown": 2})
    with pytest.raises(ReviewQueryError, match="Unknown precision override column 'X'"):
        format_query_rows(raw, decimal_places=1, column_decimal_places={"x": 1, "X": invalid})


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


def test_saved_query_listing_shares_only_the_current_schema(tmp_path, monkeypatch):
    from sim.reporting.review_store import _create_schema
    from sim.review.queries import list_saved_review_queries

    database = tmp_path / "sample.sqlite"
    with sqlite3.connect(database) as conn:
        _create_schema(conn)
    reads = []
    original = ReviewWorkspace._connect

    def counted(self, **kwargs):
        reads.append(self.db_path)
        return original(self, **kwargs)

    monkeypatch.setattr(ReviewWorkspace, "_connect", counted)
    with ReviewWorkspace.open(database) as workspace:
        queries = list_saved_review_queries(workspace=workspace)
        assert len(reads) == 1
        assert "frames.state_frame" in next(q.sql for q in queries if q.name == "object_final_state")

        with sqlite3.connect(database) as conn:
            conn.execute("CREATE TABLE spacecraft_resources (object_id TEXT, time_s REAL)")
            conn.execute("CREATE TABLE spacecraft_thermal_faces (object_id TEXT, time_s REAL, face_id TEXT)")
        reads.clear()
        queries = list_saved_review_queries(workspace=workspace)
        assert len(reads) == 2
        timeline = "spacecraft_atmospheric_heating_timeline"
        assert "NULL AS atmospheric_heat_w" in next(q.sql for q in queries if q.name == timeline)
        assert "spacecraft_thermal_face_extrema" in {q.name for q in queries}

        with sqlite3.connect(database) as conn:
            conn.execute("ALTER TABLE spacecraft_resources ADD COLUMN atmospheric_heat_w REAL")
        queries = list_saved_review_queries(workspace=workspace)
        assert "NULL AS atmospheric_heat_w" not in next(q.sql for q in queries if q.name == timeline)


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


def test_reentry_extrema_select_the_last_sample_at_tied_epochs(tmp_path):
    from sim.reporting.review_store import _create_schema
    from sim.review.queries import get_saved_review_query

    db = tmp_path / "reentry.sqlite"
    with sqlite3.connect(db) as conn:
        _create_schema(conn)
        conn.executemany(
            "INSERT INTO reentry_metrics VALUES (?, ?, 'SAT', ?, ?, ?)",
            [(0, 0, "altitude_km", 110, "km"), (1, 10, "altitude_km", 105, "km"),
             (2, 10, "altitude_km", 100, "km"), (1, 10, "custom", 1, None),
             (2, 10, "custom", None, None)],
        )
    query = get_saved_review_query("reentry_metric_extrema")
    with ReviewWorkspace.open(db) as workspace:
        rows = workspace.query(query.sql).rows
    assert [(r["metric_name"], r["minimum_value"], r["maximum_value"], r["final_value"]) for r in rows] == [
        ("altitude_km", 100, 110, 100),
        ("custom", 1, 1, None),
    ]
