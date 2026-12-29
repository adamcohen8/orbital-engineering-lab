from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sim.reporting.review_store import (
    _create_schema,
    _review_column_metadata,
    refresh_review_schema,
    write_single_run_review_store,
)
from sim.review import ReviewWorkspace, read_scientific_evidence
from sim.review.queries import SAVED_REVIEW_QUERIES, list_saved_review_queries
from sim.review.slice import create_review_slice, query_review_slice


def _planetary_inputs(outdir: Path):
    cfg = SimpleNamespace(
        scenario_name="planetary-review-query-test",
        scenario_description="",
        objects={"probe": SimpleNamespace()},
        simulator=SimpleNamespace(central_body="mars"),
        outputs=SimpleNamespace(review=SimpleNamespace(enabled=True, detail="standard")),
        to_dict=lambda: {"outputs": {"output_dir": str(outdir)}},
    )
    state = [4200.0, 0.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0]
    diagnostic = {
        "altitude_km": 800.0,
        "density_kg_m3": 0.0,
        "relative_speed_m_s": 3000.0,
        "within_atmosphere_domain": False,
        "forces_km_s2": {},
    }
    payload = {
        "summary": {
            "scenario_name": cfg.scenario_name,
            "objects": ["probe"],
            "generated_utc": "2026-01-01T00:00:00Z",
            "passive_attitude_propagated": False,
            "thrust_stats": {
                "probe": {
                    "burn_samples": 1,
                    "max_accel_km_s2": 1.0e-4,
                    "total_dv_m_s": 4.0,
                }
            },
        },
        "planetary_environment": {
            "origin_center_id": 499,
            "central_body": "mars",
            "environment_sha256": "model",
        },
        "object_state_frames": {"probe": "planetary_inertial"},
        "planetary_diagnostics_by_object": {"probe": [diagnostic] * 3},
        "applied_thrust_by_object": {
            "probe": [[0.0, 0.0, 0.0], [1.0e-4, 0.0, 0.0], [0.0, 0.0, 0.0]],
        },
    }
    context = SimpleNamespace(
        cfg=cfg,
        outdir=outdir,
        t_s=np.asarray([0.0, 1.0, 2.0], dtype=float),
        truth_hist={"probe": np.asarray([state] * 3, dtype=float)},
    )
    return payload, context


def test_review_schema_reports_compound_physical_units() -> None:
    assert _review_column_metadata("speed_m_s")["unit"] == "m/s"
    assert _review_column_metadata("accel_km_s2")["unit"] == "km/s^2"
    assert _review_column_metadata("mass_kg")["unit"] == "kg"
    assert _review_column_metadata("temperature_k")["unit"] == "K"
    assert _review_column_metadata("normal_load_n")["unit"] == "N"
    assert _review_column_metadata("angular_rate_deg_s")["unit"] == "deg/s"
    assert _review_column_metadata("actual_quat_w")["unit"] == "1"
    assert _review_column_metadata("applied_torque_norm_nm")["unit"] == "N m"
    assert _review_column_metadata("orbital_period_min")["unit"] == "min"
    assert _review_column_metadata("max_tle_age_days_warning")["unit"] == "day"
    assert _review_column_metadata("heat_load_j_m2")["unit"] == "J/m^2"
    assert _review_column_metadata("xp_arcsec")["unit"] == "arcsec"


def test_planetary_review_keeps_elapsed_tai_through_a_leap_second(tmp_path: Path) -> None:
    from sim.data_io.review import read_review
    from sim.data_io.time import at, format_time

    run = tmp_path / "planetary-leap"
    payload, context = _planetary_inputs(run)
    context.cfg.to_dict = lambda: {
        "outputs": {"output_dir": str(run)},
        "simulator": {"initial_jd_utc": 2457753.5, "central_body": "mars"},
    }
    context.t_s[:] = [0, 86400, 86401]
    write_single_run_review_store(payload=payload, context=context, artifacts={})

    history = read_review(run).trajectory
    np.testing.assert_array_equal(history.times_s, context.t_s)
    assert [format_time(at(history.epoch, t)) for t in history.times_s] == [
        "2016-12-31T00:00:00", "2016-12-31T23:59:60", "2017-01-01T00:00:00",
    ]
    final = read_review(run, start_s=86401).trajectory
    assert final.times_s.tolist() == [86401]


def test_planetary_review_exposes_native_final_state_and_burn_evidence(tmp_path: Path) -> None:
    payload, context = _planetary_inputs(tmp_path / "planetary")
    outputs = write_single_run_review_store(payload=payload, context=context, artifacts={})
    assert Path(outputs["sqlite"]).is_file()

    with ReviewWorkspace.open(tmp_path / "planetary") as workspace:
        final_query = SAVED_REVIEW_QUERIES["object_final_state"].for_workspace(workspace)
        final = workspace.query(final_query.sql).rows
        assert len(final) == 1
        assert final[0]["central_body"] == "mars"
        assert final[0]["inertial_axes"] == "J2000"
        assert final[0]["x_inertial_km"] == 4200.0
        assert final[0]["state_frame"] == "planetary_inertial"
        assert "pos_x_eci_km" not in final[0]

        first_last_query = SAVED_REVIEW_QUERIES["object_state_first_last"].for_workspace(workspace)
        assert workspace.query(first_last_query.sql).row_count == 2

        burn = workspace.query(SAVED_REVIEW_QUERIES["planetary_burn_activity"].sql).rows
        assert burn == [{
            "object_id": "probe",
            "samples": 3,
            "active_samples": 1,
            "max_accel_km_s2": 1.0e-4,
            "realized_delta_v_m_s": 4.0,
            "sample_history_status": "recorded",
        }]
        events = workspace.query(SAVED_REVIEW_QUERIES["burn_events"].sql).rows
        assert [row["event_type"] for row in events] == ["burn_start", "burn_end"]


def test_planetary_thrust_history_preserves_frame_values_and_control_slice(tmp_path: Path) -> None:
    run = tmp_path / "mars"
    payload, context = _planetary_inputs(run)
    payload["applied_thrust_by_object"]["probe"] = [[np.nan] * 3, [0.0, -3e-4, 4e-4], [0.0] * 3]
    paths = write_single_run_review_store(payload=payload, context=context, artifacts={})
    query = SAVED_REVIEW_QUERIES["planetary_thrust_history"]
    with ReviewWorkspace.open(run) as workspace:
        assert query.name in {q.name for q in list_saved_review_queries(workspace=workspace)}
        current = workspace.query(query.for_workspace(workspace).sql).rows
    assert [r["burn_active"] for r in current] == [None, 1, 0]
    assert current[1] == {
        "object_id": "probe", "sample_index": 1, "time_s": 1.0, "central_body": "mars",
        "origin_center_id": 499, "inertial_axes": "J2000", "accel_norm_km_s2": 5e-4,
        "accel_x_inertial_km_s2": 0.0, "accel_y_inertial_km_s2": -3e-4,
        "accel_z_inertial_km_s2": 4e-4, "burn_active": 1,
    }
    assert current[0]["accel_x_inertial_km_s2"] is None
    receipt = read_scientific_evidence(run, {
        "operation": "exact", "object_id": "probe", "sample_index": 1,
        "quantity_ids": ["accel_y_inertial_km_s2"],
    })
    assert receipt["status"] == "available", receipt
    assert receipt["coordinate_context"]["origin_center_id"] == 499
    assert receipt["rows"][0]["accel_y_inertial_km_s2"] == -3e-4
    sliced = tmp_path / "control"
    create_review_slice(run, sliced, start_s=1, end_s=1, families=["control"], object_ids=["probe"])
    assert query_review_slice(sliced, query.sql).rows == current[1:2]

    # Reproduce the pre-0.17 schema and its historical flag for a missing initial vector.
    with sqlite3.connect(paths["sqlite"]) as conn:
        conn.execute("DROP TABLE planetary_thrust")
        conn.execute("UPDATE thrust SET burn_active = 0 WHERE sample_index = 0")
    with ReviewWorkspace.open(run) as workspace:
        assert query.name in {q.name for q in list_saved_review_queries(workspace=workspace)}
        legacy = query.for_workspace(workspace)
        assert workspace.query(legacy.sql).rows == current
    with sqlite3.connect(paths["sqlite"]) as conn:
        conn.execute("UPDATE planetary_state SET time_s = 2.5 WHERE sample_index = 2")
        conn.execute("UPDATE planetary_state SET origin_center_id = 301 WHERE sample_index = 1")
    with ReviewWorkspace.open(run) as workspace:
        assert workspace.query(legacy.sql).rows == current[:1]
    with sqlite3.connect(paths["sqlite"]) as conn:
        conn.execute("INSERT INTO planetary_environment SELECT * FROM planetary_environment")
    with ReviewWorkspace.open(run) as workspace:
        assert workspace.query(legacy.sql).rows == []


def test_planetary_compact_burn_activity_keeps_delta_v_and_marks_missing_samples(tmp_path: Path) -> None:
    payload, context = _planetary_inputs(tmp_path / "planetary-compact")
    context.cfg.outputs.review.detail = "compact"
    write_single_run_review_store(payload=payload, context=context, artifacts={})

    with ReviewWorkspace.open(tmp_path / "planetary-compact") as workspace:
        assert workspace.query(SAVED_REVIEW_QUERIES["planetary_thrust_history"].sql).rows == []
        query = SAVED_REVIEW_QUERIES["planetary_burn_activity"].for_workspace(workspace)
        assert "planetary_state" in query.source_tables
        assert workspace.query(query.sql).rows == [{
            "object_id": "probe",
            "samples": None,
            "active_samples": None,
            "max_accel_km_s2": None,
            "realized_delta_v_m_s": 4.0,
            "sample_history_status": "missing",
        }]


def test_planetary_burn_activity_is_not_advertised_for_earth_store(tmp_path: Path) -> None:
    review = tmp_path / "review"
    review.mkdir()
    with sqlite3.connect(review / "run.sqlite") as connection:
        _create_schema(connection)
    refresh_review_schema(review / "run.sqlite")

    with ReviewWorkspace.open(tmp_path) as workspace:
        assert "planetary_thrust_history" not in {q.name for q in list_saved_review_queries(workspace=workspace)}
        query = SAVED_REVIEW_QUERIES["planetary_burn_activity"].for_workspace(workspace)
        assert "planetary_state" in query.source_tables
        assert not set(query.source_tables).issubset(set(workspace.tables()))
        assert workspace.query(query.sql).rows == []


def _legacy_schema_payload() -> dict:
    """Minimal schema 0.14 sidecar with the historical writer units."""
    return {
        "database": "run.sqlite",
        "format": "sqlite",
        "schema_version": "0.14",
        "compatibility": {"policy": "stable_1_x_additive"},
        "tables": {
            "object_state": {"columns": [
                {"name": "mass_kg", "type": "REAL", "unit": None},
            ]},
            "object_orbital_elements": {"columns": [
                {"name": "speed_m_s", "type": "REAL", "unit": "s"},
            ]},
            "thrust": {"columns": [
                {"name": "accel_norm_km_s2", "type": "REAL", "unit": None},
            ]},
        },
    }


def test_real_legacy_sidecar_units_are_repaired_in_memory_with_provenance(tmp_path: Path) -> None:
    review = tmp_path / "review"
    review.mkdir()
    db_path = review / "run.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
    schema_path = review / "schema.json"
    schema_path.write_text(json.dumps(_legacy_schema_payload(), sort_keys=True), encoding="utf-8")
    original_bytes = schema_path.read_bytes()

    with ReviewWorkspace.open(tmp_path, protected=False) as workspace:
        schema = workspace.schema()
        assert schema["legacy_unit_correction"] == {
            "applied": True,
            "source_schema_version": "0.14",
            "source_unchanged": True,
        }
        mass = next(c for c in schema["tables"]["object_state"]["columns"] if c["name"] == "mass_kg")
        accel = next(c for c in schema["tables"]["thrust"]["columns"] if c["name"] == "accel_norm_km_s2")
        assert mass["unit"] == mass["effective_unit"] == "kg"
        assert mass["stored_unit"] is None and mass["unit_corrected"] is True
        assert accel["unit"] == accel["effective_unit"] == "km/s^2"
        assert accel["stored_unit"] is None and accel["unit_corrected"] is True
        assert workspace.source_schema_bytes() == original_bytes
    assert schema_path.read_bytes() == original_bytes


def test_legacy_sidecar_preserves_nonproducer_unit_conflicts(tmp_path: Path) -> None:
    review = tmp_path / "review"
    review.mkdir()
    db_path = review / "run.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
    schema = _legacy_schema_payload()
    schema["tables"] = {
        "object_orbital_elements": {"columns": [{"name": "speed_m_s", "type": "REAL", "unit": "furlong"}]}
    }
    schema_path = review / "schema.json"
    schema_path.write_text(json.dumps(schema, sort_keys=True), encoding="utf-8")

    with ReviewWorkspace.open(tmp_path, protected=False) as workspace:
        column = workspace.schema()["tables"]["object_orbital_elements"]["columns"][0]
        assert column["unit"] == "furlong"
        assert column["unit_corrected"] is False
        assert column["stored_unit"] == "furlong"


def test_planetary_rerun_retires_disabled_outputs_and_preserves_unowned_files(tmp_path: Path) -> None:
    from sim.reporting.planetary import write_artifacts

    payload, context = _planetary_inputs(tmp_path)
    context.extra_artifacts = {}
    context.cfg.outputs.stats = {
        "save_json": True, "save_full_log": True, "save_csv": True,
        "save_history_npz": True, "print_summary": False,
    }
    payload["summary"]["origin_center_id"] = 499
    payload["summary"]["planetary_environment"] = payload["planetary_environment"]
    payload["state_columns"] = ["x", "y", "z", "vx", "vy", "vz", "mass"]
    write_artifacts(payload, context)
    previous = {
        "master_run_summary.json", "master_run_log.json", "master_run_history.csv",
        "master_run_history.npz", "review/run.sqlite", "review/schema.json",
    }
    assert all((tmp_path / name).is_file() for name in previous)
    notes = tmp_path / "notes.txt"
    notes.write_text("keep", encoding="utf-8")

    payload, context = _planetary_inputs(tmp_path)
    context.extra_artifacts = {}
    context.cfg.outputs.stats = {"save_json": False, "print_summary": False}
    context.cfg.outputs.review.enabled = False
    write_artifacts(payload, context)

    assert not any((tmp_path / name).exists() for name in previous)
    assert notes.read_text(encoding="utf-8") == "keep"
    inventory = json.loads((tmp_path / ".oel_run_artifacts.json").read_text(encoding="utf-8"))
    assert {row["path"] for row in inventory["paths"]} == {"effective_config.json", "index.md"}
