"""Write planetary review evidence in the central body's inertial frame."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import numpy as np

from sim.reporting.runtime_telemetry import insert_applied_torque
from sim.review.generated_artifacts import clear_generated_review_artifacts
from sim.security.output_writes import staged_output_file


def write_review(
    *, payload, context, artifacts, config_json, config_sha256, writer=None, logical_output_dir=None,
):
    from sim.reporting import review_store as shared

    if not context.cfg.outputs.review.enabled:
        return {}
    outdir = Path(context.outdir)
    logical_outdir = shared._logical_output_dir(outdir, writer=writer, logical_output_dir=logical_output_dir)
    directory = outdir / "review"
    temporary = directory / "run.sqlite.tmp"
    if writer is None:
        directory.mkdir(parents=True, exist_ok=True)
        temporary.unlink(missing_ok=True)
        target = directory / "run.sqlite"
        db_context = nullcontext(temporary)
    else:
        logical_directory = logical_outdir / "review"
        shared._mkdir_output(logical_directory, physical_root=outdir, writer=writer)
        target = logical_directory / "run.sqlite"
        db_context = staged_output_file(target)
    schema = target.with_name("schema.json")
    stamp = payload["summary"]["generated_utc"]
    try:
        with db_context as db_path:
            _write_database(
                db_path,
                payload=payload,
                context=context,
                artifacts=artifacts,
                config_json=config_json,
                config_sha256=config_sha256,
                logical_outdir=logical_outdir,
                writer=writer,
            )
            if writer is None:
                clear_generated_review_artifacts(directory)
                db_path.replace(target)
                db_path = target
            with shared._schema_output_context(schema) as schema_path:
                shared._write_schema_json(schema_path, generated_utc=stamp, db_path=db_path)
    finally:
        if writer is None:
            temporary.unlink(missing_ok=True)
    return {"sqlite": str(target), "schema_json": str(schema)}


def _write_database(db_path, *, payload, context, artifacts, config_json, config_sha256, logical_outdir, writer):
    from sim.reporting import review_store as shared

    summary = payload["summary"]
    stamp = summary["generated_utc"]
    t_s = np.asarray(context.t_s, dtype=float).reshape(-1)
    thrust_hist = {
        str(object_id): np.asarray(history, dtype=float)
        for object_id, history in dict(payload.get("applied_thrust_by_object", {}) or {}).items()
    }
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys=ON")
        shared._create_schema(conn)
        conn.executescript("""
            CREATE TABLE planetary_environment (
              origin_center_id INTEGER NOT NULL, central_body TEXT NOT NULL,
              inertial_axes TEXT NOT NULL, environment_sha256 TEXT NOT NULL,
              provenance_json TEXT NOT NULL);
            CREATE TABLE planetary_state (
              object_id TEXT NOT NULL REFERENCES objects(object_id), sample_index INTEGER NOT NULL,
              time_s REAL NOT NULL, origin_center_id INTEGER NOT NULL, inertial_axes TEXT NOT NULL,
              x_inertial_km REAL NOT NULL,y_inertial_km REAL NOT NULL,z_inertial_km REAL NOT NULL,
              vx_inertial_km_s REAL NOT NULL,vy_inertial_km_s REAL NOT NULL,vz_inertial_km_s REAL NOT NULL,
              mass_kg REAL NOT NULL, altitude_km REAL NOT NULL,density_kg_m3 REAL NOT NULL,
              relative_speed_m_s REAL NOT NULL,within_atmosphere_domain INTEGER NOT NULL,
              forces_json TEXT NOT NULL, PRIMARY KEY(object_id,sample_index));
            CREATE TABLE planetary_thrust (
              object_id TEXT NOT NULL, sample_index INTEGER NOT NULL, time_s REAL NOT NULL,
              origin_center_id INTEGER NOT NULL, inertial_axes TEXT NOT NULL,
              accel_x_inertial_km_s2 REAL, accel_y_inertial_km_s2 REAL, accel_z_inertial_km_s2 REAL,
              accel_norm_km_s2 REAL, burn_active INTEGER, PRIMARY KEY(object_id,sample_index));
        """)
        if summary["passive_attitude_propagated"]:
            conn.execute("""CREATE TABLE planetary_attitude (
                object_id TEXT NOT NULL, sample_index INTEGER NOT NULL,
                time_s REAL NOT NULL, q0 REAL NOT NULL, q1 REAL NOT NULL, q2 REAL NOT NULL, q3 REAL NOT NULL,
                wx_body_rad_s REAL NOT NULL, wy_body_rad_s REAL NOT NULL, wz_body_rad_s REAL NOT NULL,
                disturbance_torques_body_nm_json TEXT NOT NULL, PRIMARY KEY(object_id,sample_index),
                FOREIGN KEY(object_id,sample_index) REFERENCES planetary_state(object_id,sample_index))""")
        shared._insert_run_metadata(
            conn,
            cfg=context.cfg,
            summary=summary,
            outdir=logical_outdir,
            generated_utc=stamp,
            config_json=config_json,
            config_sha256=config_sha256,
            logical_output_dir=logical_outdir if writer is not None else None,
        )
        shared._insert_objects(conn, cfg=context.cfg, summary=summary)
        shared._insert_object_initialization(conn, payload=payload)
        shared._insert_object_propagation(conn, payload=payload)
        shared._insert_object_state_frame(conn, payload=payload)
        model = payload["planetary_environment"]
        conn.execute(
            "INSERT INTO planetary_environment VALUES (?,?,?,?,?)",
            (
                model["origin_center_id"],
                model["central_body"],
                "J2000",
                model["environment_sha256"],
                json.dumps(model, sort_keys=True, allow_nan=False),
            ),
        )
        if str(context.cfg.outputs.review.detail) != "compact":
            shared._insert_time_samples(conn, t_s=t_s)
            for oid, history in context.truth_hist.items():
                rows = []
                for i, (t, row, d) in enumerate(
                    zip(
                        t_s,
                        history,
                        payload["planetary_diagnostics_by_object"][oid],
                    )
                ):
                    rows.append(
                        (
                            oid,
                            i,
                            float(t),
                            model["origin_center_id"],
                            "J2000",
                            *map(float, row[:6]),
                            float(row[13]),
                            d["altitude_km"],
                            d["density_kg_m3"],
                            d["relative_speed_m_s"],
                            int(d["within_atmosphere_domain"]),
                            json.dumps(
                                d["forces_km_s2"], sort_keys=True, allow_nan=False
                            ),
                        )
                    )
                conn.executemany(
                    "INSERT INTO planetary_state VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    rows,
                )
                if summary["passive_attitude_propagated"]:
                    conn.executemany("INSERT INTO planetary_attitude VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                        (oid, i, float(t), *map(float, row[6:13]),
                         json.dumps(diag["disturbance_torques_body_nm"], sort_keys=True, allow_nan=False))
                        for i, (t, row, diag) in enumerate(zip(
                            t_s, history, payload["planetary_diagnostics_by_object"][oid]
                        ))
                    ))
            # Preserve the common thrust contract and project those exact samples
            # into the native frame used by the planetary propagation history.
            shared._insert_thrust(conn, t_s=t_s, thrust_hist=thrust_hist)
            conn.execute("""
                INSERT INTO planetary_thrust
                SELECT t.object_id, t.sample_index, t.time_s, e.origin_center_id, e.inertial_axes,
                       t.accel_x_eci_km_s2, t.accel_y_eci_km_s2, t.accel_z_eci_km_s2,
                       t.accel_norm_km_s2, CASE WHEN t.accel_norm_km_s2 IS NOT NULL THEN t.burn_active END
                FROM thrust t CROSS JOIN planetary_environment e
            """)
            insert_applied_torque(conn, payload=payload, t_s=t_s)
        shared._insert_metrics(conn, summary=summary)
        shared._insert_events(conn, t_s=t_s, summary=summary, thrust_hist=thrust_hist)
        shared._insert_artifacts(
            conn, artifacts=artifacts, outdir=Path(context.outdir), generated_utc=stamp, writer=writer
        )
        conn.commit()
