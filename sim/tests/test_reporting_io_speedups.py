from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sim.dynamics.orbit.elements import coe_to_rv_eci, rv_to_coe_eci
from sim.plotting.summary_outputs import render_summary_outputs
from sim.reporting.review_store import (
    _batched_orbital_elements,
    _create_schema,
    _insert_object_orbital_elements,
    _insert_object_state,
    _insert_run_metadata,
)
from sim.reporting.single_run_artifacts import _previous_owned_artifacts
from sim.review.plot_planning import review_plot_plan_id
from sim.review.plotting import EvidencePlotter, ReviewPlotSpec, save_review_plot
from sim.review.workspace import ReviewWorkspace
from sim.utils.io import json_safe, sha256_file, write_json


def test_streaming_json_matches_historical_sanitized_bytes(tmp_path: Path) -> None:
    payload = {
        "path": tmp_path / "evidence.json",
        "values": [np.int64(7), np.float32(1.25), np.nan, np.inf, -np.inf],
        "nested": {3: (True, None, "OEL \u2604")},
        "collision": {1: "integer", "1": "string", "tail": "preserved"},
    }
    expected = json.dumps(json_safe(payload), indent=2, allow_nan=False)
    output = tmp_path / "output.json"

    write_json(str(output), payload)

    assert output.read_text(encoding="utf-8") == expected
    assert output.read_text(encoding="utf-8").count('"1":') == 1


def test_public_plot_api_cannot_accept_unverified_query_results() -> None:
    assert "result" not in inspect.signature(save_review_plot).parameters
    assert "result" not in inspect.signature(EvidencePlotter.dry_run).parameters


def test_sha256_file_matches_whole_file_digest(tmp_path: Path) -> None:
    path = tmp_path / "evidence.bin"
    payload = bytes(range(251)) * 123
    path.write_bytes(payload)

    assert sha256_file(path, chunk_size=97) == hashlib.sha256(payload).hexdigest()


def test_review_identity_includes_uncheckpointed_wal_content(tmp_path: Path) -> None:
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    db_path = review_dir / "run.sqlite"
    with sqlite3.connect(db_path) as writer:
        assert writer.execute("PRAGMA journal_mode = WAL").fetchone()[0] == "wal"
        writer.execute("CREATE TABLE evidence(value TEXT)")
        writer.commit()
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        spec = ReviewPlotSpec(sql="SELECT rowid, value FROM evidence", x_column="rowid", y_columns=[])
        with ReviewWorkspace.open(tmp_path) as workspace:
            initial_raw_hash = sha256_file(db_path)
            initial_identity = workspace.evidence_identity()
            initial_plan_id = review_plot_plan_id(workspace, spec)

            writer.execute("INSERT INTO evidence VALUES ('new-wal-row')")
            writer.commit()
            wal_path = db_path.with_name(db_path.name + "-wal")
            wal_hash = sha256_file(wal_path)

            # A planned workspace is bound to its captured source.  Its
            # identity remains stable and subsequent planning rejects the
            # changed WAL rather than silently mixing evidence generations.
            assert sha256_file(db_path) == initial_raw_hash
            assert sha256_file(wal_path) == wal_hash
            assert workspace.evidence_identity() == initial_identity
            with pytest.raises(ValueError, match="review store changed while the plot was being planned"):
                review_plot_plan_id(workspace, spec)

        # A newly opened workspace must include committed rows that still
        # reside in the uncheckpointed WAL in both its identity and plan ID.
        with ReviewWorkspace.open(tmp_path) as updated_workspace:
            updated_identity = updated_workspace.evidence_identity()
            assert updated_identity["sha256"] != initial_identity["sha256"]
            assert review_plot_plan_id(updated_workspace, spec) != initial_plan_id
            assert updated_workspace.evidence_identity() == updated_identity
            assert updated_workspace.query("SELECT value FROM evidence").rows == [{"value": "new-wal-row"}]


def test_precomputed_config_identity_must_match_configuration(tmp_path: Path) -> None:
    cfg = SimpleNamespace(
        scenario_name="actual",
        scenario_description="",
        to_dict=lambda: {"scenario_name": "actual"},
    )
    forged_json = '{"scenario_name":"forged"}'
    forged_sha256 = hashlib.sha256(forged_json.encode("utf-8")).hexdigest()

    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        with pytest.raises(ValueError, match="config_json does not match"):
            _insert_run_metadata(
                conn,
                cfg=cfg,
                summary={"scenario_name": "actual"},
                outdir=tmp_path,
                generated_utc="2026-01-01T00:00:00Z",
                config_json=forged_json,
                config_sha256=forged_sha256,
            )

        canonical_json = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        with pytest.raises(ValueError, match="config_sha256 does not match"):
            _insert_run_metadata(
                conn,
                cfg=cfg,
                summary={"scenario_name": "actual"},
                outdir=tmp_path,
                generated_utc="2026-01-01T00:00:00Z",
                config_json=canonical_json,
                config_sha256="0" * 64,
            )


def test_batched_orbital_elements_are_scalar_exact_for_ordinary_states() -> None:
    coes = [
        (7000.0, 0.001, 51.6, 32.0, 18.0, 4.0),
        (42164.0, 0.15, 0.25, 241.0, 73.0, 215.0),
        (12000.0, 0.4, 89.0, 179.0, 301.0, 97.0),
        (7200.0, 0.0, 28.5, 80.0, 0.0, 190.0),
        (7000.0, 0.0, 0.0, 0.0, 0.0, 123.0),
        (9000.0, 0.2, 0.0, 0.0, 37.0, 100.0),
        (9000.0, 0.2, 180.0, 0.0, 37.0, 100.0),
        (7000.0, 0.0, 180.0, 0.0, 0.0, 123.0),
    ]
    states = []
    expected = []
    for a_km, ecc, inc_deg, raan_deg, argp_deg, true_anomaly_deg in coes:
        r, v = coe_to_rv_eci(
            a_km=a_km,
            ecc=ecc,
            inc_deg=inc_deg,
            raan_deg=raan_deg,
            argp_deg=argp_deg,
            true_anomaly_deg=true_anomaly_deg,
        )
        states.append(np.concatenate((r, v)))
        scalar = rv_to_coe_eci(r, v)
        expected.append(
            (
                scalar.a_km,
                scalar.ecc,
                scalar.inc_deg,
                scalar.raan_deg,
                scalar.argp_deg,
                scalar.true_anomaly_deg,
            )
        )

    assert _batched_orbital_elements(np.asarray(states)) == expected


def test_batched_orbital_elements_leave_edge_cases_for_scalar_fallback() -> None:
    states = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [7000.0, 0.0, 0.0, 12.0, 0.0, 0.0],
            [np.nan, 0.0, 0.0, 0.0, 7.5, 0.0],
        ]
    )

    assert _batched_orbital_elements(states) == [None, None, None]


def test_review_store_handles_equatorial_and_inclined_escape_states() -> None:
    from sim.orbital_calculator import escape_velocity_at_radius

    radius = 6578.137
    speed = escape_velocity_at_radius(radius).escape_velocity_km_s
    states = np.array([[radius, 0, 0, 0, speed, 0], [radius, 0, 0, 0, 0, speed]])
    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        _insert_object_orbital_elements(
            conn, t_s=np.arange(2.0), truth_hist={"probe": states}, object_state_frames={}
        )
        rows = conn.execute("SELECT a_km, conversion_status FROM object_orbital_elements").fetchall()
    assert rows == [(None, "unsupported:ValueError")] * 2


def test_object_state_insertion_keeps_conversion_batches_bounded() -> None:
    class TrackingConnection(sqlite3.Connection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.executemany_sizes: list[int] = []

        def executemany(self, sql, parameters=()):
            materialized = list(parameters)
            self.executemany_sizes.append(len(materialized))
            return super().executemany(sql, materialized)

    samples = 8_195
    time_s = np.arange(samples, dtype=np.float64)
    history = np.zeros((samples, 14), dtype=np.float64)
    history[:, 0] = 7_000.0
    history[:, 4] = 7.5
    with sqlite3.connect(":memory:", factory=TrackingConnection) as conn:
        _create_schema(conn)
        _insert_object_state(conn, t_s=time_s, truth_hist={"a": history, "b": history.copy()})
        assert conn.executemany_sizes == [8_192, 3, 8_192, 3]
        assert conn.execute("SELECT COUNT(*) FROM object_state").fetchone()[0] == samples * 2


def test_review_history_conversion_buffers_are_bounded_across_objects(monkeypatch) -> None:
    import sim.reporting.review_store as store

    class TrackingConnection(sqlite3.Connection):
        def executemany(self, sql, parameters=()):
            rows = list(parameters)
            assert len(rows) <= 3, sql
            return super().executemany(sql, rows)

    def check_conversion(states):
        assert len(states) <= 3
        return _batched_orbital_elements(states)

    monkeypatch.setattr(store, "_HISTORY_BATCH_SIZE", 3, raising=False)
    monkeypatch.setattr(store, "_batched_orbital_elements", check_conversion)
    times = np.arange(7, dtype=float)
    hist = np.tile([7000.0, 0.0, 0.0, 0.0, 7.5, 1.0], (7, 1))
    hist[2, 0] = np.nan
    cfg = SimpleNamespace(objects={name: SimpleNamespace(enabled=True) for name in ("chaser", "target")})
    with sqlite3.connect(":memory:", factory=TrackingConnection) as conn:
        _create_schema(conn)
        store._insert_time_samples(conn, t_s=times)
        store._insert_object_orbital_elements(conn, t_s=times, truth_hist={"target": hist}, object_state_frames={})
        store._insert_relative_state(
            conn, t_s=times, truth_hist={"chaser": hist, "target": hist}, cfg=cfg, summary={},
        )
        store._insert_thrust(conn, t_s=times, thrust_hist={"target": hist[:, :3], "chaser": np.zeros((7, 3))})
        for table in ("time_samples", "object_orbital_elements", "relative_state", "thrust"):
            rows = conn.execute(f"SELECT sample_index, time_s FROM {table} ORDER BY rowid").fetchall()
            assert rows == list(enumerate(times)) * (2 if table == "thrust" else 1)
        assert conn.execute(
            "SELECT range_km FROM relative_state WHERE sample_index IN (2, 3) ORDER BY rowid"
        ).fetchall() == [(None,), (0.0,)]

        truth = np.zeros((7, 14))
        truth[:, 6] = 1.0
        desired = truth[:, 6:10].tolist()
        telemetry = [{
            "invocation_id": i,
            "telemetry": [{
                "generated_at": {"ticks": i, "tick_period_ns": 1_000_000_000},
                "fields": [{"name": "attitude_error_rad", "value": 0.0}, {"name": "mode", "value": "hold"}],
            }],
        } for i in range(7)]
        evidence = {"outputs": telemetry, "invocations": [{"invocation_id": i} for i in range(7)]}
        station = {
            "access": [True, True, True, True, False, True, True],
            "range_km": [80.0, None, 40.0, 60.0, 5.0],
            "elevation_deg": [2.0, np.nan, 5.0, 12.0, 15.0, 7.0],
        }
        payload = {
            "desired_attitude_by_object": {"target": desired, "other": desired},
            "flight_software_evidence_by_object": {"target": evidence, "chaser": evidence},
            "ground_station_access": {"site": {"targets": {"target": station, "chaser": station}}},
        }
        histories = {key: truth for key in ("target", "other", "chaser")}
        store._insert_attitude_error(conn, t_s=times, truth_hist=histories, payload=payload)
        store._insert_flight_software_evidence(conn, t_s=times, truth_hist=histories, payload=payload)
        store._insert_ground_access(conn, t_s=times, payload=payload)
        # No duplicate FSW fallback for an object whose desired rows have already flushed.
        assert conn.execute("SELECT object_id, sample_index FROM attitude_error ORDER BY rowid").fetchall() == [
            (key, i) for key in ("target", "other", "chaser") for i in range(7)
        ]
        assert conn.execute(
            "SELECT object_id, invocation_id, field_index FROM fsw_diagnostic_fields ORDER BY rowid"
        ).fetchall() == [(key, i, j) for key in ("chaser", "target") for i in range(7) for j in range(2)]
        assert conn.execute(
            "SELECT object_id, sample_index FROM ground_access ORDER BY rowid"
        ).fetchall() == [(key, i) for key in ("target", "chaser") for i in range(7)]
        assert conn.execute(
            "SELECT object_id, window_index, start_s, end_s, credited_duration_s, minimum_range_km, "
            "maximum_elevation_deg, start_censored, end_censored FROM ground_access_windows ORDER BY rowid"
        ).fetchall() == [
            (key, *row) for key in ("target", "chaser")
            for row in [(0, 0.0, 3.0, 4.0, 40.0, 12.0, 1, 0), (1, 5.0, 6.0, 1.0, None, 7.0, 0, 1)]
        ]


def test_object_element_insertion_keeps_conversion_batches_bounded() -> None:
    class TrackingConnection(sqlite3.Connection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.executemany_sizes: list[int] = []

        def executemany(self, sql, parameters=()):
            materialized = list(parameters)
            self.executemany_sizes.append(len(materialized))
            return super().executemany(sql, materialized)

    samples = 8_195
    time_s = np.arange(samples, dtype=np.float64)
    history = np.zeros((samples, 14), dtype=np.float64)
    history[:, 0] = 7_000.0
    history[:, 4] = 7.5
    with sqlite3.connect(":memory:", factory=TrackingConnection) as conn:
        _create_schema(conn)
        _insert_object_orbital_elements(
            conn,
            t_s=time_s,
            truth_hist={"a": history},
            object_state_frames={"a": "eci"},
        )
        assert conn.executemany_sizes == [8_192, 3]
        assert conn.execute("SELECT COUNT(*) FROM object_orbital_elements").fetchone()[0] == samples


@pytest.mark.parametrize("ecc, inc_deg", [(0.05, 51.6), (0.2, 0.0), (0.2, 180.0), (0.0, 180.0)])
def test_batched_orbital_elements_preserve_sqlite_bytes(tmp_path: Path, monkeypatch, ecc: float, inc_deg: float) -> None:
    states = []
    for true_anomaly_deg in np.linspace(0.0, 359.0, 128):
        r, v = coe_to_rv_eci(
            a_km=7200.0,
            ecc=ecc,
            inc_deg=inc_deg,
            raan_deg=23.0,
            argp_deg=147.0,
            true_anomaly_deg=float(true_anomaly_deg),
        )
        states.append(np.concatenate((r, v)))
    truth_hist = {"satellite": np.asarray(states)}
    t_s = np.arange(len(states), dtype=float)
    baseline = tmp_path / "baseline.sqlite"
    optimized = tmp_path / "optimized.sqlite"

    with monkeypatch.context() as patcher:
        patcher.setattr(
            "sim.reporting.review_store._batched_orbital_elements",
            lambda values: [None] * len(values),
        )
        with sqlite3.connect(baseline) as conn:
            _create_schema(conn)
            _insert_object_orbital_elements(
                conn,
                t_s=t_s,
                truth_hist=truth_hist,
                object_state_frames={"satellite": "eci"},
            )
    with sqlite3.connect(optimized) as conn:
        _create_schema(conn)
        _insert_object_orbital_elements(
            conn,
            t_s=t_s,
            truth_hist=truth_hist,
            object_state_frames={"satellite": "eci"},
        )

    assert sha256_file(optimized) == sha256_file(baseline)


def test_previous_artifacts_skip_fixed_hash_but_verify_dynamic_hash(
    tmp_path: Path, monkeypatch
) -> None:
    fixed = tmp_path / "master_run_log.json"
    dynamic = tmp_path / "custom_plot.png"
    fixed.write_bytes(b"fixed")
    dynamic.write_bytes(b"dynamic")
    (tmp_path / ".oel_run_artifacts.json").write_text(
        json.dumps(
            {
                "version": 2,
                "paths": [
                    {"path": fixed.name, "sha256": hashlib.sha256(b"fixed").hexdigest()},
                    {"path": dynamic.name, "sha256": hashlib.sha256(b"dynamic").hexdigest()},
                ],
            }
        ),
        encoding="utf-8",
    )
    hashed: list[Path] = []

    def tracked_hash(path: str | Path) -> str:
        resolved = Path(path)
        hashed.append(resolved)
        return hashlib.sha256(resolved.read_bytes()).hexdigest()

    monkeypatch.setattr("sim.reporting.single_run_artifacts.sha256_file", tracked_hash)

    assert _previous_owned_artifacts(tmp_path) == {fixed, dynamic}
    assert hashed == [dynamic]


def test_summary_plot_reuses_payload_ground_access(tmp_path: Path, monkeypatch) -> None:
    access = {"station": {"object": {"access": np.array([True, False])}}}
    captured: dict[str, object] = {}

    def fail_recompute(**_kwargs):
        raise AssertionError("ground access should not be recomputed")

    def capture_plot(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("sim.plotting.summary_outputs.evaluate_ground_station_access", fail_recompute)
    monkeypatch.setattr("sim.plotting.plot_ground_station_access", capture_plot)
    context = SimpleNamespace(
        mode="save",
        cfg=SimpleNamespace(
            ground_stations=[],
            simulator=SimpleNamespace(initial_jd_utc=0.0, dynamics={}),
            outputs=SimpleNamespace(plots={}),
        ),
        t_s=np.array([0.0, 1.0]),
        truth_hist={"object": np.zeros((2, 6))},
        target_reference_orbit_truth=None,
        thrust_hist={},
        desired_attitude_hist=None,
        knowledge_hist={},
        outdir=tmp_path,
        belief_hist=None,
        knowledge_measurement_hist=None,
        bridge_hist=None,
        reentry_metrics=None,
        figure_ids=("ground_station_access",),
        frame_context=None,
        reference_object_id="object",
        reference_object_label=None,
        reference_truth=np.zeros((2, 6)),
        ric_truth_hist={},
        dpi=72,
        show=False,
        close=True,
        save_enabled=True,
        draw_ground_track_map=False,
        plot_fns={"plot_orbit_eci": None, "plot_attitude_tumble": None},
        object_state_frames={"object": "eci"},
        ground_station_access=access,
    )

    outputs = render_summary_outputs(context)

    assert captured["ground_station_access"] is access
    assert outputs == {"ground_station_access": str(tmp_path / "ground_station_access.png")}


def test_artifact_ownership_uses_same_root_as_resolved_run_paths(tmp_path: Path) -> None:
    from sim.reporting.single_run_artifacts import (
        _artifact_file_paths,
        _write_owned_artifact_inventory,
    )

    (tmp_path / "nested").mkdir()
    outdir = tmp_path / "nested" / ".."
    fixed = outdir / "master_run_log.json"
    dynamic = outdir / "master_run_history.csv"
    fixed.write_bytes(b"{}")
    dynamic.write_bytes(b"history")
    paths = _artifact_file_paths([fixed, dynamic])
    _write_owned_artifact_inventory(outdir, paths)
    assert _previous_owned_artifacts(outdir) == paths
