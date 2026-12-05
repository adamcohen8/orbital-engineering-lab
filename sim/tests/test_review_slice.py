from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from sim.ground_segment.artifacts import insert_ground_review
from sim.reporting.additional_gravity import insert_review as insert_additional_gravity_review
from sim.reporting.review_store import _config_json_and_sha256, _create_schema, write_single_run_review_store
from sim.review.__main__ import main as review_main
from sim.review.slice import SLICE_DATABASE, create_review_slice, query_review_slice
from sim.review.workspace import ReviewStoreNotFoundError, ReviewWorkspace
from sim.security.output_writes import bind_output_writer, staged_output


def _run(tmp_path: Path) -> Path:
    run = tmp_path / "hosted-run"
    review = run / "review"
    review.mkdir(parents=True)
    with sqlite3.connect(review / "run.sqlite") as db:
        _create_schema(db)
        db.execute("INSERT INTO run_metadata (run_id, config_sha256, duration_s, samples, output_dir) VALUES (?, ?, ?, ?, ?)",
                   ("run-1", "a" * 64, 4.0, 5, "/internal/hosted/result"))
        db.executemany("INSERT INTO objects (object_id) VALUES (?)", [("chaser",), ("target",)])
        db.executemany("INSERT INTO time_samples VALUES (?, ?)", [(i, float(i)) for i in range(5)])
        db.executemany("INSERT INTO object_state (sample_index, time_s, object_id) VALUES (?, ?, ?)",
                       [(i, float(i), obj) for i in range(5) for obj in ("chaser", "target")])
        db.executemany(
            "INSERT INTO impulsive_maneuvers VALUES (" + ", ".join("?" for _ in range(20)) + ")",
            [(f"burn-{i}", "chaser", i, float(i), "eci", *([0.0] * 15)) for i in (0, 1, 4)],
        )
        db.executemany("INSERT INTO relative_state (sample_index, time_s, deputy_id, chief_id) VALUES (?, ?, ?, ?)",
                       [(i, float(i), "chaser", "target") for i in range(5)])
        db.executemany("INSERT INTO fsw_invocations (object_id, invocation_id, invocation_time_ns) VALUES (?, ?, ?)",
                       [("chaser", i, i * 1_000_000_000) for i in range(5)])
        db.executemany("INSERT INTO fsw_diagnostic_fields (object_id, invocation_id, generated_time_ns, field_name) VALUES (?, ?, ?, ?)",
                       [("chaser", i, i * 1_000_000_000, "mode") for i in range(5)])
        db.executemany(
            "INSERT INTO actuator_commands (object_id, invocation_id, command_source_id, command_boot_id, command_sequence) "
            "VALUES (?, ?, ?, ?, ?)",
            [("chaser", i, "fsw", "boot", i) for i in range(5)],
        )
        db.executemany(
            "INSERT INTO actuator_command_receipts (object_id, command_source_id, command_boot_id, command_sequence, received_time_ns) "
            "VALUES (?, ?, ?, ?, ?)",
            [("chaser", "fsw", "boot", i, i * 1_000_000_000 + 100) for i in range(5)],
        )
        db.execute(
            "INSERT INTO ground_access_windows (station_id, object_id, start_s, end_s) VALUES ('site', 'chaser', 0.5, 2.5)"
        )
        db.execute("INSERT INTO access_chain_summary (analysis_id) VALUES ('whole-run-chain')")
        db.execute("INSERT INTO access_chain_windows (analysis_id, path_id, start_s) VALUES ('whole-run-chain', 'path', 1)")
        db.execute("INSERT INTO access_chain_segments (analysis_id, start_s) VALUES ('whole-run-chain', 1)")
        db.execute("INSERT INTO access_chain_ranked_samples (analysis_id, time_s) VALUES ('whole-run-chain', 1)")
        db.executemany("INSERT INTO events (event_id, time_s, object_id) VALUES (?, ?, ?)",
                       [(f"event-{i}", float(i), "chaser") for i in range(5)])
        db.execute("INSERT INTO metrics (metric_id, metric_name, value) VALUES ('whole-run', 'final_range', 1)")
    return run


def test_slice_is_partial_queryable_and_source_unchanged(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run = _run(tmp_path)
    source = run / "review" / "run.sqlite"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    target = tmp_path / "slice"
    manifest = create_review_slice(
        run, target, start_s=1, end_s=2,
        object_ids=["chaser", "target"],
        families=["state", "relative", "fsw", "events", "access"],
    )
    assert manifest["partial"] is True
    assert manifest["continuation_eligible"] is False
    assert manifest["source"]["sha256"] == source_hash
    assert manifest["row_counts_after"]["object_state"] == 4
    assert manifest["row_counts_after"]["relative_state"] == 2
    assert manifest["row_counts_after"]["fsw_diagnostic_fields"] == 2
    assert manifest["row_counts_after"]["actuator_commands"] == 2
    assert manifest["row_counts_after"]["actuator_command_receipts"] == 2
    assert manifest["row_counts_after"]["ground_access_windows"] == 1
    for table in ("access_chain_summary", "access_chain_windows", "access_chain_segments", "access_chain_ranked_samples"):
        assert manifest["row_counts_before"][table] == 1
        assert manifest["row_counts_after"][table] == 0
    assert manifest["row_counts_after"]["metrics"] == 0
    assert manifest["row_counts_after"]["impulsive_maneuvers"] == 0
    assert query_review_slice(target, "SELECT output_dir FROM run_metadata").rows[0]["output_dir"] is None
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    result = query_review_slice(target, "SELECT sample_index FROM time_samples ORDER BY sample_index")
    assert [row["sample_index"] for row in result.rows] == [1, 2]
    assert review_main(["slice", "query", str(target), "--sql", "SELECT COUNT(*) AS n FROM object_state"]) == 0
    assert json.loads(capsys.readouterr().out)["rows"][0]["n"] == 4
    assert review_main(["slice", "query", str(target), "--sql", "SELECT -1.999 AS x", "--decimal-places", "1"]) == 0
    compact = json.loads(capsys.readouterr().out)
    assert compact["rows"] == [{"x": -1.9}]
    assert compact["precision"]["mode"] == "truncate_toward_zero"
    with pytest.raises(ReviewStoreNotFoundError):
        ReviewWorkspace.open(target)
    with pytest.raises(ValueError):
        create_review_slice(run, tmp_path / "bad", start_s=1, end_s=2, families=["unknown"])
    assert not (tmp_path / "bad").exists()
    (target / "review_slice.sqlite").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        query_review_slice(target, "SELECT * FROM time_samples")


def test_slice_selects_impulsive_maneuvers_by_control_family_and_time(tmp_path: Path) -> None:
    run = _run(tmp_path)
    target = tmp_path / "control-slice"
    manifest = create_review_slice(run, target, start_s=1, end_s=2, families=["control"])
    assert manifest["row_counts_after"]["impulsive_maneuvers"] == 1
    rows = query_review_slice(target, "SELECT maneuver_id FROM impulsive_maneuvers").rows
    assert [row["maneuver_id"] for row in rows] == ["burn-1"]


def test_slice_uses_fractional_nanosecond_bounds_for_points_and_intervals(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.executemany(
            "INSERT INTO fsw_invocations (object_id, invocation_id, invocation_time_ns) "
            "VALUES ('chaser', ?, ?)",
            [(10, 1_500_000_000), (11, 15)],
        )
        db.executemany(
            "INSERT INTO actuator_realization (object_id, actuator_id, interval_start_ns, interval_end_ns) "
            "VALUES ('chaser', ?, ?, ?)",
            [("before", 0, 10**9), ("overlap", 10**9, 2 * 10**9), ("after", 2 * 10**9, 3 * 10**9)],
        )
    target = tmp_path / "slice"
    create_review_slice(run, target, start_s=1.0000000004, end_s=1.9999999996, families=["fsw"])
    assert query_review_slice(target, "SELECT invocation_id FROM fsw_invocations").rows == [{"invocation_id": 10}]
    assert query_review_slice(target, "SELECT actuator_id FROM actuator_realization").rows == [{"actuator_id": "overlap"}]
    exact = tmp_path / "exact"
    create_review_slice(run, exact, start_s=1.5e-8, end_s=1.5e-8, families=["fsw"])
    assert query_review_slice(exact, "SELECT invocation_id FROM fsw_invocations").rows == [{"invocation_id": 11}]


def test_slice_rejects_manifest_scope_tampering(tmp_path: Path) -> None:
    run = _run(tmp_path)
    target = tmp_path / "slice"
    create_review_slice(run, target, start_s=1, end_s=2)
    manifest_path = target / "slice_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["selection"]["end_s"] = 4.0
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid review slice manifest"):
        query_review_slice(target, "SELECT COUNT(*) FROM object_state")


def test_slice_accepts_current_optional_resource_table(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.execute("CREATE TABLE spacecraft_resources (object_id TEXT, time_s REAL)")
        db.commit()
    target = tmp_path / "slice-with-current-resource-schema"
    manifest = create_review_slice(run, target, start_s=1, end_s=2)
    assert manifest["partial"] is True
    assert manifest["row_counts_before"]["spacecraft_resources"] == 0


def test_slice_filters_current_earth_diagnostics_by_family_time_and_object(tmp_path: Path) -> None:
    run = _run(tmp_path)
    model = {"origin_center_id": 399, "inertial_axes": "J2000", "environment_sha256": "model"}
    samples = [(time_s, oid) for time_s in (0, 1, 3) for oid in ("chaser", "target")]
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        insert_additional_gravity_review(
            db,
            {
                "additional_gravity": {oid: model for oid in ("chaser", "target")},
                "additional_gravity_samples": [
                    {
                        "object_id": oid, "sample_index": time_s, "time_s": time_s,
                        "force": "fixture", "acceleration_km_s2": [1e-8, 0.0, 0.0],
                    }
                    for time_s, oid in samples
                ],
            },
            include_samples=True,
        )
        insert_ground_review(
            db,
            [
                {
                    "time_s": time_s,
                    "objects": {oid: {"orbit": {}, "telemetry": {}, "tracking": {}}},
                    "contacts": {},
                    "packets": [],
                }
                for time_s, oid in samples
            ],
        )
        db.execute("CREATE TABLE docking_samples (time_s REAL PRIMARY KEY)")
        db.execute("INSERT INTO docking_samples VALUES (1.0)")

    target = tmp_path / "slice"
    manifest = create_review_slice(run, target, start_s=1, end_s=2, object_ids=["chaser"], families=["state", "access"])
    for table in ("additional_gravity_acceleration", "ground_segment_state"):
        assert query_review_slice(target, f"SELECT time_s, object_id FROM {table}").rows == [
            {"time_s": 1.0, "object_id": "chaser"}
        ]
    assert manifest["row_counts_after"]["additional_gravity_environment"] == 1
    assert manifest["row_counts_after"]["ground_segment_contacts"] == 0
    assert manifest["row_counts_after"]["ground_segment_packets"] == 0
    assert manifest["row_counts_before"]["docking_samples"] == 1
    assert manifest["row_counts_after"]["docking_samples"] == 0


def _planetary_review_inputs(outdir: Path, *, attitude: bool = False):
    cfg = SimpleNamespace(
        scenario_name="planetary-test",
        scenario_description="",
        objects={"probe": SimpleNamespace()},
        simulator=SimpleNamespace(central_body="mars"),
        outputs=SimpleNamespace(review=SimpleNamespace(enabled=True, detail="standard")),
        to_dict=lambda: {"outputs": {"output_dir": str(outdir)}},
    )
    state = [4200.0, 0.0, 0.0, 0.0, 3.0, 0.0, 1.0, *([0.0] * 6), 100.0]
    diagnostic = {
        "altitude_km": 800.0, "density_kg_m3": 0.0, "relative_speed_m_s": 3000.0,
        "within_atmosphere_domain": False, "forces_km_s2": {},
    }
    if attitude:
        diagnostic["disturbance_torques_body_nm"] = {}
    payload = {
        "summary": {
            "objects": ["probe"],
            "generated_utc": "2026-01-01T00:00:00Z",
            "passive_attitude_propagated": attitude,
        },
        "planetary_environment": {
            "origin_center_id": 499, "central_body": "mars", "environment_sha256": "model",
        },
        "planetary_diagnostics_by_object": {"probe": [diagnostic] * 3},
    }
    context = SimpleNamespace(cfg=cfg, outdir=outdir, t_s=[0.0, 1.0, 2.0], truth_hist={"probe": [state] * 3})
    return payload, context


@pytest.mark.parametrize("attitude", [False, True])
def test_slice_accepts_planetary_review_with_frame_metadata(tmp_path: Path, attitude: bool) -> None:
    run = tmp_path / "planetary-run"
    payload, context = _planetary_review_inputs(run, attitude=attitude)
    write_single_run_review_store(payload=payload, context=context, artifacts={})

    target = tmp_path / "slice"
    manifest = create_review_slice(run, target, start_s=1, end_s=1, object_ids=["probe"], families=["state"])
    assert manifest["row_counts_after"]["planetary_environment"] == 1
    assert query_review_slice(target, "SELECT time_s, origin_center_id, inertial_axes FROM planetary_state").rows == [
        {"time_s": 1.0, "origin_center_id": 499, "inertial_axes": "J2000"}
    ]
    if attitude:
        assert query_review_slice(target, "SELECT time_s, object_id, q0 FROM planetary_attitude").rows == [
            {"time_s": 1.0, "object_id": "probe", "q0": 1.0}
        ]


def test_slice_rejects_dangling_destination_symlink(tmp_path: Path) -> None:
    run = _run(tmp_path)
    missing = tmp_path / "missing"
    target = tmp_path / "linked-slice"
    target.symlink_to(missing, target_is_directory=True)

    with pytest.raises(FileExistsError, match="destination must be new"):
        create_review_slice(run, target, start_s=1, end_s=2)

    assert target.is_symlink()
    assert not missing.exists()


def test_slice_closes_database_before_publishing(tmp_path: Path, monkeypatch) -> None:
    run = _run(tmp_path)
    target = tmp_path / "slice"
    connect = sqlite3.connect
    rename = Path.rename
    closed = set()

    class TrackedConnection(sqlite3.Connection):
        def close(self):
            super().close()
            closed.add(self.path)

    def connect_tracked(path, *args, **kwargs):
        if isinstance(path, Path) and path.name == SLICE_DATABASE:
            connection = connect(path, *args, **kwargs, factory=TrackedConnection)
            connection.path = path
            return connection
        return connect(path, *args, **kwargs)

    def rename_after_close(path, destination):
        if destination == target:
            assert path / SLICE_DATABASE in closed
        return rename(path, destination)

    monkeypatch.setattr(sqlite3, "connect", connect_tracked)
    monkeypatch.setattr(Path, "rename", rename_after_close)
    create_review_slice(run, target, start_s=1, end_s=2)
    assert (target / SLICE_DATABASE).is_file()


def test_planetary_review_closes_sqlite_before_publishing(tmp_path: Path, monkeypatch) -> None:
    payload, context = _planetary_review_inputs(tmp_path / "planetary-run")
    connect = sqlite3.connect
    replace = Path.replace
    closed = set()

    class TrackedConnection(sqlite3.Connection):
        def close(self):
            super().close()
            closed.add(self.path)

    def connect_tracked(path, *args, **kwargs):
        connection = connect(path, *args, **kwargs, factory=TrackedConnection)
        connection.path = path
        return connection

    def replace_after_close(path, target):
        if path.name == "run.sqlite.tmp":
            assert path in closed
        return replace(path, target)

    monkeypatch.setattr(sqlite3, "connect", connect_tracked)
    monkeypatch.setattr(Path, "replace", replace_after_close)
    outputs = write_single_run_review_store(payload=payload, context=context, artifacts={})
    assert Path(outputs["sqlite"]).is_file()
    assert not (Path(outputs["sqlite"]).parent / "run.sqlite.tmp").exists()


def test_protected_planetary_review_publishes_logical_paths_and_digest(tmp_path: Path) -> None:
    run = tmp_path / "planetary-run"
    db = run / "review" / "run.sqlite"
    with staged_output(run, approved_roots=(tmp_path,), require_empty=True) as transaction:
        payload, context = _planetary_review_inputs(transaction.staging_path)
        config_json, config_digest = _config_json_and_sha256(context.cfg, logical_output_dir=run)
        with bind_output_writer(transaction.staging):
            outputs = write_single_run_review_store(
                payload=payload,
                context=context,
                artifacts={"review_store": {"sqlite": str(db)}},
                config_json=config_json,
                config_sha256=config_digest,
            )
        assert outputs == {"sqlite": str(db), "schema_json": str(db.with_name("schema.json"))}
        assert not db.exists()

    with ReviewWorkspace.open(run) as workspace:
        metadata = workspace.query("SELECT output_dir, config_json, config_sha256 FROM run_metadata").rows
        assert metadata == [{"output_dir": str(run), "config_json": config_json, "config_sha256": config_digest}]
        assert workspace.query("SELECT path FROM artifacts").rows == [{"path": "review/run.sqlite"}]
        assert "planetary_state" in workspace.schema()["tables"]


def test_slice_excludes_rows_whose_object_or_time_cannot_match_scope(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.execute(
            "INSERT INTO events (event_id, time_s, object_id) VALUES "
            "('global-timed', 1.5, NULL), ('chaser-untimed', NULL, 'chaser')"
        )

    scoped = tmp_path / "scoped"
    create_review_slice(run, scoped, start_s=1, end_s=2, object_ids=["chaser"], families=["events"])
    query = "SELECT event_id FROM events ORDER BY event_id"
    selected_events = [{"event_id": "event-1"}, {"event_id": "event-2"}]
    assert query_review_slice(scoped, query).rows == selected_events

    all_objects = tmp_path / "all-objects"
    create_review_slice(run, all_objects, start_s=1, end_s=2, families=["events"])
    assert query_review_slice(all_objects, query).rows == [*selected_events, {"event_id": "global-timed"}]
