from __future__ import annotations

import sqlite3

import numpy as np
import pytest

from sim.config import scenario_config_from_dict
from sim.reporting.review_store import _create_schema, refresh_review_schema
from sim.reporting.runtime_telemetry import (
    insert_belief_and_torque_histories,
    insert_landing_evidence,
    insert_runtime_histories,
)
from sim.review.queries import get_saved_review_query


def _cfg():
    return scenario_config_from_dict(
        {
            "scenario_name": "runtime_review_telemetry",
            "objects": {
                "launch_vehicle": {
                    "enabled": True,
                    "kind": "rocket",
                    "initial_state": {
                        "launch_lat_deg": 28.5,
                        "launch_lon_deg": -80.6,
                        "launch_alt_km": 0.1,
                        "launch_azimuth_deg": 90.0,
                    },
                }
            },
            "simulator": {"duration_s": 2.0, "dt_s": 1.0},
            "outputs": {"review": {"enabled": True, "detail": "standard"}},
        }
    )


def _non_cartesian_cfg(*, model="relative_angles_range_rate", estimator="ekf", ekf=None):
    return scenario_config_from_dict(
        {
            "scenario_name": "runtime_review_measurements",
            "objects": {
                "observer": {
                    "enabled": True,
                    "kind": "satellite",
                    "initial_state": {
                        "position_eci_km": [7000.0, 0.0, 0.0],
                        "velocity_eci_km_s": [0.0, 7.5, 0.0],
                    },
                    "knowledge": {
                        "refresh_rate_s": 1.0,
                        "targets": ["target"],
                        "estimation": {
                            "type": estimator,
                            "measurement_model": model,
                            **({"ekf": ekf} if ekf is not None else {}),
                        },
                    },
                },
                "target": {
                    "enabled": True,
                    "kind": "satellite",
                    "initial_state": {
                        "position_eci_km": [7000.0, 1.0, 0.0],
                        "velocity_eci_km_s": [0.0, 7.5, 0.0],
                    },
                },
            },
            "simulator": {"duration_s": 1.0, "dt_s": 1.0},
            "outputs": {"review": {"enabled": True, "detail": "standard"}},
        }
    )


def test_runtime_histories_are_typed_and_missing_samples_remain_null(tmp_path):
    db_path = tmp_path / "run.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
        insert_runtime_histories(
            connection,
            cfg=_cfg(),
            t_s=np.array([0.0, 1.0, 2.0]),
            payload={
                "rocket_metrics": {
                    "stage_index": [0.0, 1.0, np.nan],
                    "q_dyn_pa": [100.0, 200.0, 300.0],
                },
                "reentry_metrics_by_object": {
                    "capsule": {
                        "active": [0.0, 1.0, np.nan],
                        "heat_rate_w_m2": [10.0, np.nan, 30.0],
                    }
                },
                "aerodynamic_heating_by_object": {
                    "capsule": {"heat_load_j_m2": [1.0, 3.0, 6.0]}
                },
                "knowledge_by_observer": {
                    "observer": {
                        "target": np.array(
                            [[1.0, 2.0, 3.0, 0.1, 0.2, 0.3], [np.nan] * 6, [4.0] * 6]
                        )
                    }
                },
                "knowledge_measurements_by_observer": {
                    "observer": {"target": np.array([[5.0] * 6, [6.0] * 6, [7.0] * 6])}
                },
            },
        )
        assert connection.execute(
            "SELECT object_id, metric_name, units, value FROM rocket_metrics "
            "WHERE metric_name='q_dyn_pa' ORDER BY sample_index"
        ).fetchall() == [
            ("launch_vehicle", "q_dyn_pa", "Pa", 100.0),
            ("launch_vehicle", "q_dyn_pa", "Pa", 200.0),
            ("launch_vehicle", "q_dyn_pa", "Pa", 300.0),
        ]
        assert connection.execute(
            "SELECT value, units FROM reentry_metrics "
            "WHERE object_id='capsule' AND metric_name='heat_rate_w_m2' ORDER BY sample_index"
        ).fetchall() == [(10.0, "W/m^2"), (None, "W/m^2"), (30.0, "W/m^2")]
        assert connection.execute(
            "SELECT COUNT(*) FROM knowledge_state WHERE observer_id='observer' AND target_id='target'"
        ).fetchone() == (18,)
        assert connection.execute(
            "SELECT value, component_name, units FROM knowledge_state "
            "WHERE sample_index=1 AND component_index=0"
        ).fetchone() == (None, "position_x", "km")
        assert connection.execute(
            "SELECT COUNT(*) FROM knowledge_measurements"
        ).fetchone() == (18,)

    schema_path = refresh_review_schema(db_path)
    schema = schema_path.read_text(encoding="utf-8")
    assert "rocket_metrics" in schema
    assert "knowledge_measurements" in schema


def test_empty_histories_do_not_create_rows(tmp_path):
    db_path = tmp_path / "run.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
        insert_runtime_histories(
            connection,
            cfg=_cfg(),
            t_s=np.arange(100.0),
            payload={
                "rocket_metrics": {},
                "reentry_metrics_by_object": {},
                "aerodynamic_heating_by_object": {},
                "knowledge_by_observer": {},
                "knowledge_measurements_by_observer": {},
            },
        )
        for table in (
            "rocket_metrics",
            "reentry_metrics",
            "aerodynamic_heating",
            "knowledge_state",
            "knowledge_measurements",
        ):
            assert connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)


def test_onboard_belief_and_applied_torque_histories_are_typed(tmp_path):
    db_path = tmp_path / "belief-torque.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
        connection.execute("INSERT INTO object_state_frame VALUES ('quaternion_only', 'cr3bp_rotating')")
        insert_belief_and_torque_histories(
            connection,
            t_s=np.array([0.0, 1.0]),
            payload={
                "belief_by_object": {
                    "satellite": np.array(
                        [
                            [7000.0, 1.0, 2.0, 0.1, 7.5, 0.2],
                            [np.nan] * 6,
                        ]
                    ),
                    "attitude_satellite": np.array(
                        [
                            [7000.0, 1.0, 2.0, 0.1, 7.5, 0.2, 1.0, 0.0, 0.0, 0.0,
                             0.01, 0.02, 0.03],
                            [np.nan] * 13,
                        ]
                    ),
                    "quaternion_only": np.array([[7000, 0, 0, 0, 7.5, 0, 1, 0, 0, 0]]),
                    "unknown": np.array([[1.0, 2.0], [np.nan, np.nan]]),
                },
                "applied_torque_by_object": {
                    "satellite": np.array([[0.1, -0.2, 0.3], [np.nan, np.nan, np.nan]])
                },
            },
        )
        assert connection.execute("SELECT COUNT(*) FROM object_belief").fetchone() == (52,)
        assert connection.execute(
            "SELECT component_name, value, coordinate_frame FROM object_belief "
            "WHERE object_id='quaternion_only' AND component_index >= 6 ORDER BY component_index"
        ).fetchall() == [
            ("q_w", 1.0, "body_from_inertial"), ("q_x", 0.0, "body_from_inertial"),
            ("q_y", 0.0, "body_from_inertial"), ("q_z", 0.0, "body_from_inertial"),
        ]
        assert connection.execute(
            "SELECT DISTINCT coordinate_frame FROM object_belief WHERE object_id='quaternion_only' "
            "AND component_index < 6"
        ).fetchall() == [("cr3bp_rotating",)]
        assert connection.execute(
            "SELECT component_name, value, units, coordinate_frame "
            "FROM object_belief WHERE object_id='satellite' AND sample_index=0 "
            "ORDER BY component_index"
        ).fetchall() == [
            ("position_x", 7000.0, "km", "ECI"),
            ("position_y", 1.0, "km", "ECI"),
            ("position_z", 2.0, "km", "ECI"),
            ("velocity_x", 0.1, "km/s", "ECI"),
            ("velocity_y", 7.5, "km/s", "ECI"),
            ("velocity_z", 0.2, "km/s", "ECI"),
        ]
        assert connection.execute(
            "SELECT value, units, coordinate_frame FROM object_belief "
            "WHERE object_id='satellite' AND sample_index=1 AND component_index=0"
        ).fetchone() == (None, "km", "ECI")
        assert connection.execute(
            "SELECT component_name, units, coordinate_frame FROM object_belief "
            "WHERE object_id='attitude_satellite' AND sample_index=0 AND component_index IN (6, 10) "
            "ORDER BY component_index"
        ).fetchall() == [
            ("q_w", "1", "body_from_eci"),
            ("omega_x", "rad/s", "body"),
        ]
        assert connection.execute(
            "SELECT component_name, units, coordinate_frame FROM object_belief "
            "WHERE object_id='unknown' AND component_index=0"
        ).fetchone() == ("component_0", "unknown", None)
        assert connection.execute(
            "SELECT sample_index, time_s, object_id, torque_x_body_n_m, "
            "torque_y_body_n_m, torque_z_body_n_m FROM torque ORDER BY sample_index"
        ).fetchall() == [
            (0, 0.0, "satellite", 0.1, -0.2, 0.3),
            (1, 1.0, "satellite", None, None, None),
        ]


def test_belief_and_torque_empty_histories_do_not_multiply_rows(tmp_path):
    db_path = tmp_path / "empty-belief-torque.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
        insert_belief_and_torque_histories(
            connection,
            t_s=np.arange(100.0),
            payload={"belief_by_object": {}, "applied_torque_by_object": {}},
        )
        assert connection.execute("SELECT COUNT(*) FROM object_belief").fetchone() == (0,)
        assert connection.execute("SELECT COUNT(*) FROM torque").fetchone() == (0,)


def test_landing_contact_and_leg_evidence_is_typed(tmp_path):
    db_path = tmp_path / "landing.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
        insert_runtime_histories(
            connection,
            cfg=_cfg(),
            t_s=np.array([0.0, 1.0]),
            payload=(landing_payload := {
                "summary": {
                    "rocket_landing_gear_by_object": {
                        "launch_vehicle": {
                            "touchdown": {
                                "time_s": 0.25,
                                "contact_point_id": "foot_1",
                                "contact_point_status": "down_locked",
                                "outcome": "contact",
                                "normal_energy_j": 12.5,
                                "normal_closing_speed_m_s": 2.0,
                                "failed_limits": ["tilt_deg"],
                                "checks": {
                                    "normal_energy_j": {
                                        "value": 12.5,
                                        "limit": 20.0,
                                        "passed": True,
                                    },
                                    "tilt_deg": {"value": 4.0, "limit": 1.0, "passed": False},
                                },
                                "gear_status": {"foot_1": "down_locked"},
                            },
                            "terminal_event": {
                                "time_s": 0.75,
                                "outcome": "crash",
                                "reason": "tilt_deg",
                            },
                            "first_rebound_time_s": None,
                            "legs": {
                                "foot_1": {
                                    "status": "down_locked",
                                    "extension": 1.0,
                                    "compression_m": 0.1,
                                    "normal_load_n": 40.0,
                                    "peak_compression_m": 0.2,
                                    "peak_normal_load_n": 50.0,
                                }
                            },
                        }
                    }
                }
            }),
        )
        insert_landing_evidence(connection, summary=landing_payload["summary"])
        assert connection.execute(
            "SELECT event_kind, contact_point_id, outcome, normal_energy_j "
            "FROM rocket_landing_contacts ORDER BY event_index"
        ).fetchall() == [
            ("touchdown", "foot_1", "contact", 12.5),
            ("terminal", None, "crash", None),
        ]
        assert connection.execute(
            "SELECT limit_name, value, limit_value, passed FROM rocket_landing_limit_checks "
            "WHERE passed = 0"
        ).fetchall() == [("tilt_deg", 4.0, 1.0, 0)]
        assert connection.execute(
            "SELECT leg_id, normal_load_n, peak_normal_load_n FROM rocket_landing_legs "
            "WHERE event_kind = 'terminal'"
        ).fetchall() == [("foot_1", 40.0, 50.0)]


def test_non_cartesian_measurements_keep_their_model_label(tmp_path):
    db_path = tmp_path / "measurement.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
        insert_runtime_histories(
            connection,
            cfg=_non_cartesian_cfg(),
            t_s=np.array([0.0]),
            payload={
                "knowledge_by_observer": {
                    "observer": {"target": np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])}
                },
                "knowledge_measurements_by_observer": {
                    "observer": {"target": np.array([[0.1, 0.2, 10.0, 0.003]])}
                },
            },
        )
        assert connection.execute(
            "SELECT DISTINCT coordinate_frame FROM knowledge_state"
        ).fetchall() == [("ECI",)]
        assert connection.execute(
            "SELECT component_name, units, coordinate_frame FROM knowledge_measurements "
            "ORDER BY component_index"
        ).fetchall() == [
            ("azimuth", "rad", "MEASUREMENT:relative_angles_range_rate"),
            ("elevation", "rad", "MEASUREMENT:relative_angles_range_rate"),
            ("range", "km", "MEASUREMENT:relative_angles_range_rate"),
            ("range_rate", "km/s", "MEASUREMENT:relative_angles_range_rate"),
        ]


def test_measurement_buffer_padding_is_trimmed(tmp_path):
    scalar_db = tmp_path / "scalar.sqlite"
    with sqlite3.connect(scalar_db) as connection:
        _create_schema(connection)
        insert_runtime_histories(
            connection,
            cfg=_non_cartesian_cfg(model="relative_range"),
            t_s=np.array([0.0]),
            payload={
                "knowledge_measurements_by_observer": {
                    "observer": {"target": np.array([[12.0, np.nan, np.nan, np.nan, np.nan, np.nan]])}
                }
            },
        )
        assert connection.execute("SELECT COUNT(*) FROM knowledge_measurements").fetchone() == (1,)
        assert connection.execute(
            "SELECT component_name, units, coordinate_frame FROM knowledge_measurements"
        ).fetchone() == ("range", "km", "MEASUREMENT:relative_range")


@pytest.mark.parametrize("estimator", ["relative_hcw_ekf", "hcw"])
def test_relative_belief_stays_eci_and_measurements_use_ric(tmp_path, estimator):
    relative_db = tmp_path / "relative.sqlite"
    with sqlite3.connect(relative_db) as connection:
        _create_schema(connection)
        insert_runtime_histories(
            connection,
            cfg=_non_cartesian_cfg(
                model="state",
                estimator=estimator,
                ekf={"initial_state_ric": [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]},
            ),
            t_s=np.array([0.0]),
            payload={
                "knowledge_by_observer": {
                    "observer": {"target": np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])}
                },
                "knowledge_measurements_by_observer": {
                    "observer": {"target": np.array([[1.0, 2.0, 3.0, 4.0, np.nan, np.nan]])}
                },
            },
        )
        assert connection.execute(
            "SELECT DISTINCT coordinate_frame FROM knowledge_state"
        ).fetchone() == ("ECI",)
        assert connection.execute(
            "SELECT component_name, coordinate_frame FROM knowledge_measurements "
            "ORDER BY component_index"
        ).fetchall() == [
            ("relative_r", "RIC"),
            ("relative_i", "RIC"),
            ("relative_c", "RIC"),
            ("relative_r_dot", "RIC"),
            ("relative_i_dot", "RIC"),
            ("relative_c_dot", "RIC"),
        ]


def test_unknown_observer_does_not_infer_cartesian_frame(tmp_path):
    db_path = tmp_path / "unknown-observer.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
        insert_runtime_histories(
            connection,
            cfg=_cfg(),
            t_s=np.array([10.0, 20.0]),
            payload={
                "knowledge_by_observer": {
                    "unknown_observer": {
                        "target": np.array([[1.0] * 6, [np.nan] * 6])
                    }
                },
                "knowledge_measurements_by_observer": {
                    "unknown_observer": {
                        "target": np.array([[2.0] * 6, [np.nan] * 6])
                    }
                },
            },
        )
        assert connection.execute(
            "SELECT COUNT(*), COUNT(coordinate_frame) FROM knowledge_state"
        ).fetchone() == (12, 0)
        assert connection.execute(
            "SELECT component_name, units, coordinate_frame FROM knowledge_measurements "
            "WHERE component_index = 0"
        ).fetchall() == [("measurement_0", "unknown", None), ("measurement_0", "unknown", None)]


def test_knowledge_inventory_preserves_sample_bounds_for_all_null_grids(tmp_path):
    db_path = tmp_path / "null-grid.sqlite"
    with sqlite3.connect(db_path) as connection:
        _create_schema(connection)
        insert_runtime_histories(
            connection,
            cfg=_non_cartesian_cfg(),
            t_s=np.array([10.0, 20.0, 30.0]),
            payload={
                "knowledge_by_observer": {
                    "observer": {"target": np.full((3, 6), np.nan)}
                },
                "knowledge_measurements_by_observer": {
                    "observer": {"target": np.full((3, 6), np.nan)}
                },
            },
        )
        state_query = get_saved_review_query("knowledge_track_inventory")
        measurement_query = get_saved_review_query("knowledge_measurement_inventory")
        assert state_query is not None and measurement_query is not None
        connection.row_factory = sqlite3.Row
        for query, components in ((state_query, 6), (measurement_query, 4)):
            rows = connection.execute(query.sql).fetchall()
            assert len(rows) == components
            for row in rows:
                assert (row["samples"], row["first_time_s"], row["last_time_s"]) == (3, 10.0, 30.0)
                assert row["samples_with_value"] == 0
                assert row["first_value_time_s"] is None
                assert row["last_value_time_s"] is None

        connection.execute("UPDATE knowledge_measurements SET value = 1 WHERE sample_index = 1 AND component_index = 0")
        first = connection.execute(measurement_query.sql).fetchone()
        assert (first["samples_with_value"], first["first_value_time_s"], first["last_value_time_s"]) == (1, 20.0, 20.0)
