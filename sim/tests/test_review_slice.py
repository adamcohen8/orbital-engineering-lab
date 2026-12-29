from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from sim.api import SimulationConfig, SimulationSession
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


def test_belief_and_torque_follow_object_time_and_family(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.execute(
            "INSERT INTO object_belief SELECT sample_index, time_s, object_id, 0, 'position_x', 7, 'km', 'ECI' "
            "FROM object_state"
        )
        db.execute("INSERT INTO torque SELECT sample_index, time_s, object_id, 0.1, NULL, -0.3 FROM object_state")
    for family, kept, dropped in (("state", "object_belief", "torque"), ("control", "torque", "object_belief")):
        output = tmp_path / family
        receipt = create_review_slice(run, output, start_s=1, end_s=2, object_ids=["chaser"], families=[family])
        assert receipt["row_counts_after"][dropped] == 0
        assert query_review_slice(output, f"SELECT object_id, time_s FROM {kept} ORDER BY time_s").rows == [
            {"object_id": "chaser", "time_s": 1.0}, {"object_id": "chaser", "time_s": 2.0},
        ]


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


def test_slice_keeps_device_fields_for_overlapping_realization_intervals(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.executemany(
            "INSERT INTO actuator_realization (object_id, actuator_id, interval_start_ns, interval_end_ns) "
            "VALUES (?, ?, ?, ?)",
            [
                ("chaser", "wheel", 10**9, 2 * 10**9),
                ("chaser", "wheel", 0, 10**9),
                ("chaser", "jet", 10**9, 1_500_000_000),
                ("target", "wheel", 10**9, 1_500_000_000),
            ],
        )
        db.execute(
            "INSERT INTO actuator_device_state (object_id, actuator_id, interval_start_ns, field_name) "
            "SELECT object_id, actuator_id, interval_start_ns, 'reading' FROM actuator_realization"
        )
    target = tmp_path / "slice"
    receipt = create_review_slice(run, target, start_s=1.5000000004, end_s=1.75, families=["fsw"])
    assert receipt["row_counts_after"]["actuator_realization"] == 1
    result = query_review_slice(target, "SELECT object_id, actuator_id, interval_start_ns FROM actuator_device_state")
    assert result.rows == [{"object_id": "chaser", "actuator_id": "wheel", "interval_start_ns": 10**9}]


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


def test_slice_scopes_bound_docking_pair_and_rejects_partial_pair(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.execute("INSERT INTO objects(object_id) VALUES ('other')")
        db.execute(
            "CREATE TABLE docking_samples (time_s REAL PRIMARY KEY, phase TEXT, probe_id TEXT, receiver_id TEXT)"
        )
        db.executemany(
            "INSERT INTO docking_samples VALUES (?, 'contact', ?, ?)",
            [(1.0, "chaser", "target"), (2.0, "chaser", "other")],
        )

    pair = tmp_path / "docking-pair"
    pair_manifest = create_review_slice(
        run, pair, start_s=1.0, end_s=2.0,
        object_ids=["chaser", "target"], families=["relative"],
    )
    assert pair_manifest["row_counts_after"]["docking_samples"] == 1
    assert query_review_slice(pair, "SELECT probe_id, receiver_id FROM docking_samples").rows == [
        {"probe_id": "chaser", "receiver_id": "target"}
    ]

    partial = tmp_path / "docking-partial"
    partial_manifest = create_review_slice(
        run, partial, start_s=1.0, end_s=2.0,
        object_ids=["chaser"], families=["relative"],
    )
    assert partial_manifest["row_counts_after"]["docking_samples"] == 0


@pytest.mark.parametrize("case", ("docking", "access", "discovered"))
def test_slice_recovers_legacy_bindings_from_real_store(tmp_path: Path, case: str) -> None:
    root = Path(__file__).resolve().parents[2]
    if case == "docking":
        config = yaml.safe_load((root / "examples/configs/public_docking_capture.yaml").read_text())
        selected, partial, families = ["chaser", "target"], ["chaser"], ["relative"]
    else:
        config = yaml.safe_load((root / "examples/configs/public_access_chains.yaml").read_text())
        selected, partial, families = (
            ["satellite_a", "satellite_b", "satellite_c"],
            ["satellite_a", "satellite_b"],
            ["access"],
        )
        if case == "discovered":
            analysis = config["outputs"]["orbital_analysis"]
            chain = analysis["access_chains"][0]
            chain.pop("paths")
            chain["discover"] = {
                "source_object_id": "satellite_a",
                "destination_ground_station_ids": ["north_site", "alternate_site"],
                "link_analysis_ids": [row["analysis_id"] for row in analysis["directed_links"]],
                "max_hops": 2,
            }
    config["outputs"]["output_dir"] = str(tmp_path / case)
    SimulationSession.from_config(SimulationConfig.from_dict(config)).run()
    run = Path(config["outputs"]["output_dir"])
    source = run / "review" / "run.sqlite"
    with sqlite3.connect(source) as db:
        start_s, end_s = db.execute("SELECT MIN(time_s), MAX(time_s) FROM time_samples").fetchone()
        if case == "docking":
            full_expected = db.execute("SELECT COUNT(*) FROM docking_samples").fetchone()[0]
            db.execute("ALTER TABLE docking_samples DROP COLUMN probe_id")
            db.execute("ALTER TABLE docking_samples DROP COLUMN receiver_id")
            partial_expected = 0
        else:
            def scopes(table: str) -> list[set[str]]:
                return [
                    set(json.loads(raw))
                    for raw, in db.execute(
                        f"SELECT participant_object_ids_json FROM {table} "
                        "WHERE analysis_id = 'live_downlink'"
                    ) if raw
                ]
            summary = json.loads(db.execute(
                "SELECT participant_object_ids_json FROM access_chain_summary "
                "WHERE analysis_id = 'live_downlink'"
            ).fetchone()[0])
            child_scopes = {
                table: scopes(table)
                for table in ("access_chain_windows", "access_chain_segments", "access_chain_ranked_samples")
            }
            full_expected = {table: len(rows) for table, rows in child_scopes.items()}
            partial_expected = {
                table: sum(set(partial) >= row for row in rows)
                for table, rows in child_scopes.items()
            }
            full_expected["summary"] = int(set(selected) >= set(summary))
            for table in (
                "access_chain_windows", "access_chain_segments",
                "access_chain_ranked_samples",
            ):
                db.execute(f"ALTER TABLE {table} DROP COLUMN participant_object_ids_json")
            db.execute("ALTER TABLE access_chain_summary DROP COLUMN participant_object_ids_json")
            db.execute("ALTER TABLE access_chain_summary DROP COLUMN source_object_id")
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()

    full = tmp_path / f"{case}-full"
    full_manifest = create_review_slice(
        run, full, start_s=start_s, end_s=end_s, object_ids=selected, families=families,
    )
    if case == "docking":
        assert full_manifest["row_counts_after"]["docking_samples"] == full_expected
        assert query_review_slice(full, "SELECT DISTINCT probe_id, receiver_id FROM docking_samples").rows == [
            {"probe_id": "chaser", "receiver_id": "target"}
        ]
    else:
        assert full_manifest["row_counts_after"]["access_chain_summary"] == full_expected["summary"]
        row, = query_review_slice(full, "SELECT source_object_id, participant_object_ids_json FROM access_chain_summary").rows
        assert row["source_object_id"] == "satellite_a"
        assert json.loads(row["participant_object_ids_json"]) == sorted(selected)
        for table, count in full_expected.items():
            if table != "summary":
                assert full_manifest["row_counts_after"][table] == count

    partial_slice = tmp_path / f"{case}-partial"
    partial_manifest = create_review_slice(
        run, partial_slice, start_s=start_s, end_s=end_s, object_ids=partial, families=families,
    )
    if case == "docking":
        assert partial_manifest["row_counts_after"]["docking_samples"] == partial_expected
    else:
        assert partial_manifest["row_counts_after"]["access_chain_summary"] == 0
        for table, count in partial_expected.items():
            assert partial_manifest["row_counts_after"][table] == count
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_digest

    if case == "docking":
        with sqlite3.connect(source) as db:
            db.execute("UPDATE run_metadata SET config_sha256 = ?", ("0" * 64,))
        unbound = create_review_slice(
            run, tmp_path / "unbound", start_s=start_s, end_s=end_s, object_ids=selected, families=families,
        )
        assert unbound["row_counts_after"]["docking_samples"] == 0

    if case == "discovered":
        with sqlite3.connect(source) as db:
            db.execute(
                "INSERT INTO access_chain_segments "
                "(analysis_id, start_s, end_s, path_count, path_ids_json) "
                "VALUES ('live_downlink', 1, 2, 1, '[\"path-999\"]')"
            )
        mismatch = tmp_path / "discovered-mismatch"
        mismatch_manifest = create_review_slice(
            run, mismatch, start_s=start_s, end_s=end_s, object_ids=selected, families=families,
        )
        assert mismatch_manifest["row_counts_after"]["access_chain_summary"] == 0
        assert mismatch_manifest["row_counts_after"]["access_chain_windows"] == 0
        assert mismatch_manifest["row_counts_after"]["access_chain_segments"] == 0
        assert mismatch_manifest["row_counts_after"]["access_chain_ranked_samples"] == 0


def test_slice_drops_legacy_rows_without_hash_checked_provenance(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.execute("CREATE TABLE docking_samples (time_s REAL PRIMARY KEY, phase TEXT)")
        db.execute("INSERT INTO docking_samples VALUES (1.0, 'contact')")
    target = tmp_path / "legacy-unbound"
    manifest = create_review_slice(
        run, target, start_s=1.0, end_s=2.0,
        object_ids=["chaser", "target"], families=["relative"],
    )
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


def test_local_planetary_review_keeps_previous_pair_on_schema_failure(tmp_path: Path) -> None:
    payload, context = _planetary_review_inputs(tmp_path)
    outputs = write_single_run_review_store(payload=payload, context=context, artifacts={})
    previous = {path: Path(path).read_bytes() for path in outputs.values()}
    (tmp_path / "review" / "schema.json.tmp").mkdir()
    payload["summary"]["generated_utc"] = "2026-01-02T00:00:00Z"
    with pytest.raises(OSError):
        write_single_run_review_store(payload=payload, context=context, artifacts={})
    assert {path: Path(path).read_bytes() for path in outputs.values()} == previous
    assert not (tmp_path / "review" / "run.sqlite.tmp").exists()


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


def test_slice_keeps_analysis_families_and_filters_their_time_rows(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.executescript(
            """
            CREATE TABLE covariance_state (sample_index INTEGER, time_s REAL, object_id TEXT);
            CREATE TABLE relative_covariance (sample_index INTEGER, time_s REAL, deputy_id TEXT, chief_id TEXT);
            CREATE TABLE conjunction_screening (deputy_id TEXT, chief_id TEXT, time_of_closest_approach_s REAL);
            CREATE TABLE docking_samples (time_s REAL, phase TEXT);
            """
        )
        db.executemany(
            "INSERT INTO covariance_state (sample_index, time_s, object_id) VALUES (?, ?, ?)",
            [(1, 1.0, "chaser"), (3, 3.0, "chaser")],
        )
        for table in ("rocket_metrics", "reentry_metrics", "aerodynamic_heating"):
            db.executemany(
                f"INSERT INTO {table} (sample_index, time_s, object_id, metric_name, value) "
                "VALUES (?, ?, ?, 'metric', ?)",
                [(1, 1.0, "chaser", 1.0), (3, 3.0, "chaser", 3.0)],
            )
        for table in ("knowledge_state", "knowledge_measurements"):
            db.executemany(
                f"INSERT INTO {table} "
                "(sample_index, time_s, observer_id, target_id, component_index, component_name, value) "
                "VALUES (?, ?, 'chaser', 'target', 0, 'position_x', ?)",
                [(1, 1.0, 1.0), (3, 3.0, 3.0)],
            )
        db.executemany(
            "INSERT INTO rocket_landing_contacts "
            "(object_id, event_index, event_kind, time_s, outcome) VALUES ('chaser', ?, 'touchdown', ?, 'landing')",
            [(0, 1.0), (1, 3.0)],
        )
        db.executemany(
            "INSERT INTO rocket_landing_limit_checks "
            "(object_id, event_index, event_kind, limit_name, value, passed) "
            "VALUES ('chaser', ?, 'touchdown', 'tilt', ?, 1)",
            [(0, 1.0), (1, 3.0)],
        )
        db.executemany(
            "INSERT INTO rocket_landing_legs "
            "(object_id, event_index, event_kind, time_s, leg_id, status) "
            "VALUES ('chaser', ?, 'touchdown', ?, 'leg-1', 'locked')",
            [(0, 1.0), (1, 3.0)],
        )
        db.executemany(
            "INSERT INTO relative_covariance (sample_index, time_s, deputy_id, chief_id) VALUES (?, ?, ?, ?)",
            [(1, 1.0, "chaser", "target"), (3, 3.0, "chaser", "target")],
        )
        db.execute(
            "INSERT INTO conjunction_screening (deputy_id, chief_id, time_of_closest_approach_s) "
            "VALUES ('chaser', 'target', 1.5)"
        )
        db.execute(
            "INSERT INTO conjunction_screening (deputy_id, chief_id, time_of_closest_approach_s) "
            "VALUES ('chaser', 'target', 3.0)"
        )
        db.execute(
            "INSERT INTO coverage_summary (analysis_id, source_object_id) VALUES ('cov-a', 'chaser')"
        )
        db.executemany(
            "INSERT INTO coverage_samples (analysis_id, sample_index, time_s) VALUES ('cov-a', ?, ?)",
            [(1, 1.0), (3, 3.0)],
        )
        db.execute(
            "INSERT INTO coverage_intervals (analysis_id, cell_index, interval_index, start_s, end_s) "
            "VALUES ('cov-a', 0, 0, 0.0, 1.5)"
        )
        db.executemany(
            "INSERT INTO coverage_transitions "
            "(analysis_id, cell_index, transition_kind, time_s, bracket_start_s, bracket_end_s) "
            "VALUES ('cov-a', 0, ?, ?, ?, ?)",
            [("acquisition", 1.0, 1.0, 1.0), ("loss", 3.0, 1.5, 2.5)],
        )
        db.execute(
            "INSERT INTO link_summary (analysis_id, tx_object_id, rx_object_id, tx_endpoint_kind, rx_endpoint_kind) "
            "VALUES ('link-a', 'chaser', 'target', 'spacecraft', 'spacecraft')"
        )
        db.execute(
            "INSERT INTO link_samples (analysis_id, sample_index, time_s) VALUES ('link-a', 1, 1.0)"
        )
        db.execute(
            "INSERT INTO link_windows (analysis_id, interval_index, start_s, end_s) "
            "VALUES ('link-a', 0, 0.5, 1.5)"
        )
        db.executemany(
            "INSERT INTO link_transitions "
            "(analysis_id, transition_kind, time_s, bracket_start_s, bracket_end_s) "
            "VALUES ('link-a', ?, ?, ?, ?)",
            [("acquisition", 1.0, 1.0, 1.0), ("loss", 3.0, 1.5, 2.5)],
        )
        db.executemany(
            "INSERT INTO docking_samples (time_s, phase) VALUES (?, 'contact')", [(1.0,), (3.0,)]
        )
        db.executemany(
            "INSERT INTO game_input_events (object_id, invocation_id) VALUES ('chaser', ?)", [(1,), (3,)]
        )
        db.executemany(
            "INSERT INTO game_observer_samples (object_id, time_ns) VALUES ('chaser', ?)",
            [(1000000000,), (3000000000,)],
        )
        db.executemany(
            "INSERT INTO game_scoring_events (object_id, time_ns) VALUES ('chaser', ?)",
            [(1000000000,), (3000000000,)],
        )
        db.executemany(
            "INSERT INTO mission_recovery_summary (object_id, assessment_time_s) VALUES ('chaser', ?)",
            [(1.0,), (3.0,)],
        )
        db.execute(
            "INSERT INTO mission_recovery_burns (candidate_id, burn_index, start_time_s, duration_s) "
            "VALUES ('candidate-a', 0, 0.5, 1.0)"
        )
        # The compact fixture above leaves interval end points null. Populate
        # the real interval columns so overlap filtering is exercised here.
        db.execute("UPDATE access_chain_windows SET end_s = 2.0")
        db.execute("UPDATE access_chain_segments SET end_s = 2.0")
        db.execute(
            "UPDATE access_chain_summary SET horizon_start_s = 0.0, horizon_end_s = 4.0, "
            "source_object_id = 'chaser', participant_object_ids_json = '[\"chaser\"]'"
        )
        db.execute("UPDATE access_chain_windows SET participant_object_ids_json = '[\"chaser\"]'")
        db.execute("UPDATE access_chain_segments SET participant_object_ids_json = '[\"chaser\"]'")
        db.execute("UPDATE access_chain_ranked_samples SET participant_object_ids_json = '[\"chaser\"]'")

    target = tmp_path / "analysis-slice"
    manifest = create_review_slice(
        run,
        target,
        start_s=1.0,
        end_s=2.0,
        families=["state", "relative", "access", "events", "fsw", "global_metrics"],
    )
    assert manifest["row_counts_after"]["covariance_state"] == 1
    assert manifest["row_counts_after"]["rocket_metrics"] == 1
    assert manifest["row_counts_after"]["reentry_metrics"] == 1
    assert manifest["row_counts_after"]["aerodynamic_heating"] == 1
    assert manifest["row_counts_after"]["knowledge_state"] == 1
    assert manifest["row_counts_after"]["knowledge_measurements"] == 1
    assert manifest["row_counts_after"]["rocket_landing_contacts"] == 1
    assert manifest["row_counts_after"]["rocket_landing_limit_checks"] == 1
    assert manifest["row_counts_after"]["rocket_landing_legs"] == 1
    assert manifest["row_counts_after"]["relative_covariance"] == 1
    assert manifest["row_counts_after"]["conjunction_screening"] == 1
    assert manifest["row_counts_after"]["coverage_summary"] == 1
    assert manifest["row_counts_after"]["coverage_samples"] == 1
    assert manifest["row_counts_after"]["coverage_intervals"] == 1
    assert manifest["row_counts_after"]["coverage_transitions"] == 2
    assert manifest["row_counts_after"]["link_summary"] == 1
    assert manifest["row_counts_after"]["link_samples"] == 1
    assert manifest["row_counts_after"]["link_windows"] == 1
    assert manifest["row_counts_after"]["link_transitions"] == 2
    assert manifest["row_counts_after"]["access_chain_summary"] == 1
    assert manifest["row_counts_after"]["access_chain_windows"] == 1
    assert manifest["row_counts_after"]["access_chain_segments"] == 1
    assert manifest["row_counts_after"]["access_chain_ranked_samples"] == 1
    # This is a full-run slice (no object selection), so legacy unbound rows
    # remain available for inspection rather than being guessed into a scope.
    assert manifest["row_counts_after"]["docking_samples"] == 1
    assert manifest["row_counts_after"]["game_input_events"] == 1
    assert manifest["row_counts_after"]["game_observer_samples"] == 1
    assert manifest["row_counts_after"]["game_scoring_events"] == 1
    assert manifest["row_counts_after"]["mission_recovery_summary"] == 1
    assert manifest["row_counts_after"]["mission_recovery_burns"] == 1


def test_slice_scopes_analysis_rows_to_selected_objects(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.executemany(
            "INSERT INTO coverage_summary (analysis_id, source_object_id) VALUES (?, ?)",
            [("cov-chaser", "chaser"), ("cov-target", "target")],
        )
        db.executemany(
            "INSERT INTO coverage_samples (analysis_id, sample_index, time_s) VALUES (?, 1, 1.0)",
            [("cov-chaser",), ("cov-target",)],
        )
        db.executemany(
            "INSERT INTO link_summary "
            "(analysis_id, tx_object_id, rx_object_id, tx_endpoint_kind, rx_endpoint_kind) "
            "VALUES (?, ?, ?, 'spacecraft', 'spacecraft')",
            [("link-chaser", "chaser", "target"), ("link-target", "target", "other")],
        )
        db.execute(
            "INSERT INTO link_summary "
            "(analysis_id, tx_object_id, rx_object_id, tx_endpoint_kind, rx_endpoint_kind) "
            "VALUES ('link-site', 'chaser', 'site-1', 'spacecraft', 'fixed_wgs84_site')"
        )
        db.executemany(
            "INSERT INTO link_samples (analysis_id, sample_index, time_s) VALUES (?, 1, 1.0)",
            [("link-chaser",), ("link-target",), ("link-site",)],
        )
        db.executemany(
            "INSERT INTO mission_recovery_candidates (candidate_id, object_id) VALUES (?, ?)",
            [("candidate-chaser", "chaser"), ("candidate-target", "target")],
        )
        db.executemany(
            "INSERT INTO mission_recovery_burns (candidate_id, burn_index, start_time_s, duration_s) "
            "VALUES (?, 0, 1.0, 0.1)",
            [("candidate-chaser",), ("candidate-target",)],
        )

    target = tmp_path / "object-scoped-analysis"
    manifest = create_review_slice(
        run,
        target,
        start_s=1.0,
        end_s=2.0,
        object_ids=["chaser"],
        families=["access", "global_metrics"],
    )
    assert manifest["row_counts_after"]["coverage_summary"] == 1
    assert manifest["row_counts_after"]["coverage_samples"] == 1
    assert manifest["row_counts_after"]["link_summary"] == 1
    assert manifest["row_counts_after"]["link_samples"] == 1
    assert manifest["row_counts_after"]["mission_recovery_candidates"] == 1
    assert manifest["row_counts_after"]["mission_recovery_burns"] == 1
    assert query_review_slice(target, "SELECT analysis_id FROM coverage_summary").rows == [
        {"analysis_id": "cov-chaser"}
    ]
    assert query_review_slice(target, "SELECT analysis_id FROM link_summary").rows == [
        {"analysis_id": "link-site"}
    ]
    assert query_review_slice(target, "SELECT candidate_id FROM mission_recovery_burns").rows == [
        {"candidate_id": "candidate-chaser"}
    ]


def test_slice_preserves_recovery_candidate_matching(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.execute("DROP TABLE mission_recovery_candidates")
        db.execute("CREATE TABLE mission_recovery_candidates (candidate_id TEXT COLLATE NOCASE, object_id TEXT)")
        db.executemany(
            "INSERT INTO mission_recovery_candidates VALUES (?, ?)",
            [("A", "target"), ("A", "chaser"), ("A", "chaser"), ("B", "target"), (None, "chaser")],
        )
        db.executemany(
            "INSERT INTO mission_recovery_burns (candidate_id, burn_index, start_time_s, duration_s) "
            "VALUES (?, ?, ?, 0.5)",
            [("a", 0, 0.5), ("A", 1, 2), ("A", 2, 3), ("b", 3, 1), ("orphan", 4, 1), (None, 5, 1)],
        )
    target = tmp_path / "recovery-slice"
    create_review_slice(run, target, start_s=1, end_s=2, object_ids=["chaser"], families=["global_metrics"])
    assert query_review_slice(target, "SELECT burn_index FROM mission_recovery_burns ORDER BY burn_index").rows == [
        {"burn_index": 0}, {"burn_index": 1},
    ]


def test_slice_scopes_access_chain_paths_and_whole_chain_aggregates(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.execute(
            "UPDATE access_chain_summary SET source_object_id = 'chaser', "
            "participant_object_ids_json = '[\"chaser\",\"target\"]' "
            "WHERE analysis_id = 'whole-run-chain'"
        )
        db.execute(
            "UPDATE access_chain_windows SET end_s = 2.0, participant_object_ids_json = '[\"chaser\"]' "
            "WHERE analysis_id = 'whole-run-chain'"
        )
        db.execute(
            "UPDATE access_chain_segments SET end_s = 2.0, path_ids_json = '[\"path-a\"]', "
            "participant_object_ids_json = '[\"chaser\"]' WHERE analysis_id = 'whole-run-chain'"
        )
        db.execute(
            "UPDATE access_chain_ranked_samples SET path_id = 'path', participant_object_ids_json = '[\"chaser\"]' "
            "WHERE analysis_id = 'whole-run-chain'"
        )
        db.execute(
            "INSERT INTO access_chain_windows "
            "(analysis_id, path_id, start_s, end_s, participant_object_ids_json) "
            "VALUES ('whole-run-chain', 'path-b', 1.0, 2.0, '[\"chaser\",\"target\"]')"
        )
        db.execute(
            "INSERT INTO access_chain_segments "
            "(analysis_id, start_s, end_s, path_count, path_ids_json, participant_object_ids_json) "
            "VALUES ('whole-run-chain', 2.0, 3.0, 1, '[\"path-b\"]', '[\"chaser\",\"target\"]')"
        )
        db.execute(
            "INSERT INTO access_chain_segments "
            "(analysis_id, start_s, end_s, path_count, path_ids_json, participant_object_ids_json) "
            "VALUES ('whole-run-chain', 1.5, 1.75, 0, '[]', '[\"chaser\",\"target\"]')"
        )
        db.execute(
            "INSERT INTO access_chain_ranked_samples "
            "(analysis_id, time_s, path_id, participant_object_ids_json) "
            "VALUES ('whole-run-chain', 2.0, 'path-b', '[\"chaser\",\"target\"]')"
        )

    chaser_only = tmp_path / "chain-chaser-only"
    manifest = create_review_slice(
        run, chaser_only, start_s=1.0, end_s=2.0,
        object_ids=["chaser"], families=["access"],
    )
    # The aggregate describes both alternate paths and therefore needs the
    # complete participant set. The path-a evidence remains portable alone.
    assert manifest["row_counts_after"]["access_chain_summary"] == 0
    assert query_review_slice(chaser_only, "SELECT path_id FROM access_chain_windows").rows == [
        {"path_id": "path"}
    ]
    assert query_review_slice(chaser_only, "SELECT path_ids_json FROM access_chain_segments").rows == [
        {"path_ids_json": '["path-a"]'}
    ]
    assert query_review_slice(chaser_only, "SELECT path_id FROM access_chain_ranked_samples").rows == [
        {"path_id": "path"}
    ]

    complete = tmp_path / "chain-complete"
    complete_manifest = create_review_slice(
        run, complete, start_s=1.0, end_s=2.0,
        object_ids=["chaser", "target"], families=["access"],
    )
    assert complete_manifest["row_counts_after"]["access_chain_summary"] == 1
    assert complete_manifest["row_counts_after"]["access_chain_windows"] == 2
    assert complete_manifest["row_counts_after"]["access_chain_segments"] == 3
    assert query_review_slice(complete, "SELECT path_ids_json FROM access_chain_segments WHERE path_count = 0").rows == [
        {"path_ids_json": "[]"}
    ]
    assert complete_manifest["row_counts_after"]["access_chain_ranked_samples"] == 2


def test_slice_handles_legacy_and_missing_link_parents(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.execute("DROP TABLE link_summary")
        db.execute(
            "CREATE TABLE link_summary (analysis_id TEXT, tx_object_id TEXT, rx_object_id TEXT)"
        )
        db.execute(
            "INSERT INTO link_summary VALUES ('legacy-link', 'chaser', 'target')"
        )
        db.execute(
            "INSERT INTO link_samples (analysis_id, sample_index, time_s) VALUES ('legacy-link', 1, 1.0)"
        )

    legacy = tmp_path / "legacy-link-slice"
    legacy_manifest = create_review_slice(
        run,
        legacy,
        start_s=1.0,
        end_s=2.0,
        object_ids=["chaser"],
        families=["access"],
    )
    assert legacy_manifest["row_counts_after"]["link_samples"] == 0

    with sqlite3.connect(run / "review" / "run.sqlite") as db:
        db.execute("DROP TABLE link_summary")

    missing = tmp_path / "missing-link-parent-slice"
    missing_manifest = create_review_slice(
        run,
        missing,
        start_s=1.0,
        end_s=2.0,
        object_ids=["chaser"],
        families=["access"],
    )
    assert missing_manifest["row_counts_after"]["link_samples"] == 0


@pytest.mark.parametrize("omit_invocations", [True, False])
def test_slice_handles_missing_fsw_parents_and_legacy_metadata(tmp_path: Path, omit_invocations: bool) -> None:
    run = _run(tmp_path)
    source = run / "review" / "run.sqlite"
    with sqlite3.connect(source) as db:
        db.execute("ALTER TABLE run_metadata DROP COLUMN run_log_json_path")
        db.execute("DROP TABLE actuator_commands")
        if omit_invocations:
            db.execute("DROP TABLE fsw_invocations")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()

    target = tmp_path / "legacy-slice"
    manifest = create_review_slice(
        run, target, start_s=1, end_s=2, families=["state", "fsw"], object_ids=["chaser"],
    )
    assert manifest["row_counts_after"]["object_state"] == 2
    assert manifest["row_counts_after"]["fsw_diagnostic_fields"] == (0 if omit_invocations else 2)
    assert manifest["row_counts_after"]["actuator_command_receipts"] == 0
    assert query_review_slice(target, "SELECT output_dir FROM run_metadata").rows == [{"output_dir": None}]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
