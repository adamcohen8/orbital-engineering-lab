"""Focused regressions for bounded review evidence and artifact provenance."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import pytest

from sim.review import animation_rendering, evidence_capsule, plot_planning
from sim.review.animation_planning import ReviewAnimationSpec, plan_review_animation, render_review_animation
from sim.review.evidence_capsule import (
    EvidenceCapsuleError,
    create_evidence_capsule,
    restore_evidence_capsule,
)
from sim.review.manifest import write_workflow_review
from sim.review.workspace import ReviewQueryError, ReviewWorkspace, execute_bounded_review_query
from sim.security.input_reads import SecureReadChanged


def _review_fixture(root: Path) -> Path:
    review_dir = root / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    database = review_dir / "run.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE evidence (value BLOB)")
        connection.executemany("INSERT INTO evidence VALUES (?)", [(b"1234",), (b"5678",)])
    return database


def _make_symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("Symlinks are unavailable on this platform.")


@pytest.mark.parametrize("protected", [False, True])
def test_plot_plan_rejects_source_change_during_planning(tmp_path, monkeypatch, protected):
    database = _review_fixture(tmp_path)
    spec = plot_planning.plot_spec_from_mapping(
        {"sql": "SELECT rowid AS time_s, LENGTH(value) AS size FROM evidence",
         "x_column": "time_s", "y_columns": ["size"]},
        source="test",
    )
    original_dry_run = plot_planning._dry_run

    def update_source_after_read(workspace, spec):
        result = original_dry_run(workspace, spec)
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("INSERT INTO evidence VALUES (?)", (b"next",))
        return result

    monkeypatch.setattr(plot_planning, "_dry_run", update_source_after_read)
    with pytest.raises(ValueError, match="review store changed while the plot was being planned"):
        plot_planning.plan_review_plot(tmp_path, spec, protected=protected)


def test_plot_render_preserves_final_artifact_on_source_change(tmp_path, monkeypatch):
    database = _review_fixture(tmp_path)
    spec = plot_planning.plot_spec_from_mapping(
        {"sql": "SELECT rowid AS time_s, LENGTH(value) AS size FROM evidence",
         "x_column": "time_s", "y_columns": ["size"]},
        source="test",
    )
    plan = plot_planning.plan_review_plot(tmp_path, spec)
    target = tmp_path / "figure.png"
    target.write_bytes(b"previous valid artifact")

    def mutate_while_rendering(_workspace, _spec, *, path, **kwargs):
        path.write_bytes(b"stale render")
        assert target.read_bytes() == b"previous valid artifact"
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("INSERT INTO evidence VALUES (?)", (b"next",))

    monkeypatch.setattr(plot_planning, "_save_review_plot_from_result", mutate_while_rendering)
    with pytest.raises(ValueError, match="review store changed while the planned plot was rendering"):
        plot_planning.render_review_plot(tmp_path, spec, plot_plan_id=plan["plot_plan_id"], path=target)
    assert target.read_bytes() == b"previous valid artifact"
    assert not (tmp_path / "review/generated_artifacts.json").exists()


def test_animation_render_keeps_companions_private_on_source_change(tmp_path, monkeypatch):
    database = _review_fixture(tmp_path)
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.executescript(
            "CREATE TABLE relative_state (time_s REAL, deputy_id TEXT, chief_id TEXT, "
            "r_radial_km REAL, i_intrack_km REAL, c_crosstrack_km REAL);"
            "INSERT INTO relative_state VALUES (0, 'deputy', 'chief', 1, 2, 3), (1, 'deputy', 'chief', 4, 5, 6)"
        )
    spec = ReviewAnimationSpec(recipe_id="relative_position_ric_2d", artifact_id="movie", file_format="gif")
    plan = plan_review_animation(tmp_path, spec)
    target = tmp_path / "movie.gif"
    suffixes = (".gif", ".contact-sheet.png", ".quality.json")

    def mutate_while_rendering(_workspace, _recipe, _result, _spec, *, path, **kwargs):
        for suffix in suffixes:
            path.with_suffix(suffix).write_bytes(b"stale render")
            assert not target.with_suffix(suffix).exists()
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("UPDATE relative_state SET r_radial_km = 9")

    monkeypatch.setattr(animation_rendering, "render_review_animation_artifact", mutate_while_rendering)
    with pytest.raises(ValueError, match="review store changed while the planned animation was rendering"):
        render_review_animation(tmp_path, spec, animation_plan_id=plan["animation_plan_id"], path=target)
    assert all(not target.with_suffix(suffix).exists() for suffix in suffixes)


def test_frozen_local_workspace_queries_keep_the_captured_wal_state(tmp_path):
    database = _review_fixture(tmp_path)
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        with writer:
            writer.execute("INSERT INTO evidence VALUES (?)", (b"current WAL row",))
        with ReviewWorkspace.open(tmp_path, protected=False) as workspace:
            workspace.freeze_source()
            assert workspace.query("SELECT COUNT(*) AS count FROM evidence").rows == [{"count": 3}]
            with writer:
                writer.execute("INSERT INTO evidence VALUES (?)", (b"later WAL row",))
            assert workspace.query("SELECT COUNT(*) AS count FROM evidence").rows == [{"count": 3}]
            with pytest.raises(SecureReadChanged, match="changed after its source snapshot"):
                workspace.assert_source_unchanged()


def test_review_query_enforces_value_aggregate_row_and_vm_caps(tmp_path: Path) -> None:
    _review_fixture(tmp_path)

    with ReviewWorkspace.open(tmp_path) as workspace:
        with pytest.raises(ReviewQueryError, match="SQLite size budget"):
            workspace.query("SELECT value FROM evidence", max_value_bytes=3, max_result_bytes=100)

        with pytest.raises(ReviewQueryError, match="aggregate"):
            workspace.query("SELECT value FROM evidence ORDER BY rowid", max_value_bytes=128, max_result_bytes=16)

        with closing(workspace._connect(authorize=True)) as connection:
            with pytest.raises(ReviewQueryError, match="row limit"):
                execute_bounded_review_query(
                    connection,
                    "SELECT value FROM evidence",
                    max_rows=1,
                    max_value_bytes=128,
                    max_result_bytes=32,
                )

            with pytest.raises(ReviewQueryError, match="step budget"):
                execute_bounded_review_query(
                    connection,
                    "WITH RECURSIVE counter(value) AS ("
                    "SELECT 1 UNION ALL SELECT value + 1 FROM counter LIMIT 100000) "
                    "SELECT max(value) FROM counter",
                    max_vm_steps=1,
                    max_value_bytes=64,
                    max_result_bytes=128,
                )


def test_bounded_review_query_restores_connection_value_limit(tmp_path: Path) -> None:
    _review_fixture(tmp_path)

    with ReviewWorkspace.open(tmp_path) as workspace:
        with closing(workspace._connect(authorize=True)) as connection:
            original_limit = connection.getlimit(sqlite3.SQLITE_LIMIT_LENGTH)
            with pytest.raises(ReviewQueryError, match="size budget"):
                execute_bounded_review_query(
                    connection,
                    "SELECT value FROM evidence LIMIT 1",
                    max_value_bytes=3,
                    max_result_bytes=128,
                )
            assert connection.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) == original_limit
            rows = execute_bounded_review_query(
                connection,
                "SELECT value FROM evidence LIMIT 1",
                max_value_bytes=128,
                max_result_bytes=128,
            )
            assert rows[0][0] == b"1234"


def test_capsule_verification_query_count_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    database = _review_fixture(tmp_path)
    monkeypatch.setattr(evidence_capsule, "MAX_CAPSULE_VERIFICATION_QUERIES", 0)

    with pytest.raises(EvidenceCapsuleError, match="query count"):
        create_evidence_capsule(database, verification_queries=["SELECT value FROM evidence"])


def test_corrupt_sqlite_capsule_raises_typed_error(tmp_path: Path) -> None:
    database = tmp_path / "review" / "run.sqlite"
    database.parent.mkdir(parents=True)
    database.write_bytes(b"this is not a sqlite database\n")

    with pytest.raises(EvidenceCapsuleError, match="SQLite verification failed"):
        create_evidence_capsule(database)


def test_capsule_rejects_static_symlinks_for_source_provenance_and_restore(tmp_path: Path) -> None:
    database = _review_fixture(tmp_path)

    source_alias = tmp_path / "source-alias.sqlite"
    _make_symlink(source_alias, database)
    with pytest.raises(EvidenceCapsuleError, match="unsafe"):
        create_evidence_capsule(source_alias)

    provenance = tmp_path / "provenance.txt"
    provenance.write_text("public provenance\n", encoding="utf-8")
    provenance_alias = tmp_path / "provenance-alias.txt"
    _make_symlink(provenance_alias, provenance)
    with pytest.raises(EvidenceCapsuleError, match="symbolic link"):
        create_evidence_capsule(database, provenance_paths=[provenance_alias])

    create_evidence_capsule(database, remove_original=True)
    restore_target = tmp_path / "restore-target.sqlite"
    restore_target.write_bytes(b"outside restore target\n")
    _make_symlink(database, restore_target)
    with pytest.raises(EvidenceCapsuleError, match="symbolic link"):
        restore_evidence_capsule(database, overwrite=True)
    assert restore_target.read_bytes() == b"outside restore target\n"


def test_review_workspace_accepts_valid_macos_tmp_alias() -> None:
    if sys.platform == "darwin" and Path("/tmp").resolve() == Path("/private/tmp"):
        with tempfile.TemporaryDirectory(prefix="oel-review-alias-", dir="/private/tmp") as raw_root:
            physical_root = Path(raw_root)
            _review_fixture(physical_root)
            alias_root = Path("/tmp") / physical_root.relative_to(Path("/private/tmp"))
            with ReviewWorkspace.open(alias_root) as workspace:
                assert workspace.query("SELECT COUNT(*) AS count FROM evidence").rows == [{"count": 2}]
        return

    with tempfile.TemporaryDirectory(prefix="oel-review-alias-") as raw_root:
        root = Path(raw_root)
        _review_fixture(root)
        with ReviewWorkspace.open(root) as workspace:
            assert workspace.query("SELECT COUNT(*) AS count FROM evidence").rows == [{"count": 2}]


def test_workflow_artifacts_are_contained_and_hashed(tmp_path: Path) -> None:
    output_dir = tmp_path / "workflow"
    output_dir.mkdir()
    artifact = output_dir / "summary.json"
    artifact.write_text('{"status":"ok"}\n', encoding="utf-8")

    write_workflow_review(
        output_dir=output_dir,
        workflow_type="focused_regression",
        status="complete",
        artifacts={"summary_json": str(artifact)},
    )

    manifest = json.loads((output_dir / "review" / "workflow_manifest.json").read_text(encoding="utf-8"))
    row = manifest["artifacts"][0]
    assert row["path"] == "summary.json"
    assert row["path_exists"] is True
    assert row["size_bytes"] == artifact.stat().st_size
    assert row["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()

    external = tmp_path / "external.json"
    external.write_text('{"status":"outside"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="inside the output directory"):
        write_workflow_review(
            output_dir=tmp_path / "workflow-external",
            workflow_type="focused_regression",
            status="partial",
            artifacts={"external": str(external)},
        )

    symlinked = output_dir / "external-alias.json"
    _make_symlink(symlinked, external)
    with pytest.raises(ValueError, match="symbolic link"):
        write_workflow_review(
            output_dir=output_dir,
            workflow_type="focused_regression",
            status="partial",
            artifacts={"symlinked": str(symlinked)},
        )


def test_relative_plots_and_movies_separate_ambiguous_pair_names():
    from sim.review.animation_recipes import REVIEW_ANIMATION_RECIPES
    from sim.review.animation_rendering import _group_ric_evidence
    from sim.review.plotting import _grouped_plot_rows
    from sim.review.workspace import ReviewQueryResult

    with closing(sqlite3.connect(":memory:")) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute(
            "CREATE TABLE relative_state(time_s, deputy_id, chief_id, r_radial_km, i_intrack_km, c_crosstrack_km)"
        )
        connection.executemany("INSERT INTO relative_state VALUES (?, ?, ?, ?, 0, 0)", [
            (0, "a:b", "c", 1), (0, "a", "b:c", 100), (0, "a", "b", 20),
            (1, "a:b", "c", 2), (1, "a", "b:c", 101), (1, "a", "b", 21),
        ])
        sql = REVIEW_ANIMATION_RECIPES["relative_position_ric_2d"].sql
        rows = [dict(row) for row in connection.execute(sql)]
    result = ReviewQueryResult(columns=list(rows[0]), rows=rows, row_count=len(rows), truncated=False)
    movie = _group_ric_evidence(result)
    static = _grouped_plot_rows(rows, "pair_id")
    assert set(movie) == set(static)
    assert "a:b" in movie
    assert sorted(values[:, 1].tolist() for values in movie.values()) == [[1, 2], [20, 21], [100, 101]]
    for label, members in static.items():
        assert [row["r_radial_km"] for row in members] == movie[label][:, 1].tolist()
