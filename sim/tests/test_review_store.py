from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import yaml

import sim.reporting.review_store as review_store_module
import sim.review.plotting as review_plotting_module
from sim import ReviewWorkspace as TopLevelReviewWorkspace
from sim import SimulationConfig, SimulationSession
from sim.config import scenario_config_from_dict
from sim.execution import run_simulation_config_file
from sim.interchange.completed_runs import build_completed_run_state_product
from sim.reporting.review_store import (
    REVIEW_SCHEMA_COMPATIBILITY_POLICY,
    REVIEW_SCHEMA_STABLE_TABLES,
    REVIEW_SCHEMA_VERSION,
    _assess_safety_requirement,
    _create_schema,
    _insert_events,
    _insert_flight_software_evidence,
    _insert_ground_access,
)
from sim.review import (
    EVIDENCE_PLOT_RECIPES,
    SAVED_QUERY_MATURITY_LEVELS,
    SAVED_REVIEW_QUERIES,
    EvidencePlotter,
    ReviewPlotSpec,
    ReviewQueryError,
    ReviewQueryResult,
    ReviewStoreNotFoundError,
    ReviewWorkspace,
    SavedReviewQuery,
    load_workflow_manifest,
    numeric_columns,
    plan_review_plot,
    plot_spec_from_mapping,
    render_review_plot,
    save_review_plot,
    write_workflow_review,
)
from sim.review.evidence_capsule import create_evidence_capsule

ISS_LINE1 = "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
ISS_LINE2 = "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"


def test_review_store_records_mission_recovery_candidate_rejections_as_warning_events() -> None:
    summary = {
        "mission_recovery": {
            "object_id": "target",
            "assessment_time_s": 45.0,
            "planner": {
                "candidate_rejections": {
                    "total": 3,
                    "by_reason": {
                        "lambert_solver": 1,
                        "unsupported_post_transfer_orbit": 2,
                    },
                }
            },
        }
    }
    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        _insert_events(
            conn,
            t_s=np.array([0.0, 45.0]),
            summary=summary,
            thrust_hist={},
        )
        row = conn.execute(
            "SELECT time_s, sample_index, object_id, event_type, severity, message, source FROM events"
        ).fetchone()

    assert row is not None
    assert row[:5] == (
        45.0,
        1,
        "target",
        "mission_recovery_candidate_rejection",
        "warning",
    )
    assert "rejected 3 sampled candidate grid points" in row[5]
    assert "unsupported_post_transfer_orbit=2" in row[5]
    assert row[6] == "mission_recovery_planner"


def test_safety_requirement_assessment_records_quantitative_violations_and_qualitative_review() -> None:
    time_s = np.array([0.0, 1.0, 2.0])
    truth = np.zeros((3, 14), dtype=float)
    truth[:, 13] = [10.0, 9.0, 8.0]
    quantitative = {
        "evaluation": "quantitative",
        "parameters": [
            {"name": "metric", "value": "mass_kg"},
            {"name": "operator", "value": ">="},
            {"name": "threshold", "value": 9.0},
        ],
    }

    satisfied, source, assessment = _assess_safety_requirement(
        "sat",
        quantitative,
        t_s=time_s,
        truth_hist={"sat": truth},
    )

    assert satisfied == 0
    assert source == "truth_evaluator"
    assert assessment["violation_count"] == 1
    assert assessment["first_violation_time_s"] == 2.0
    assert _assess_safety_requirement(
        "sat",
        {"evaluation": "qualitative"},
        t_s=time_s,
        truth_hist={"sat": truth},
    ) == (None, "qualitative_review_required", {"status": "not_machine_assessable"})


def test_safety_assessment_uses_finite_extrema_and_never_credits_missing_samples():
    requirement = {
        "evaluation": "quantitative", "evidence_topics": ["minimum_mass_kg"],
        "parameters": [{"name": "threshold", "value": 5.0}],
    }
    for masses in ([8., np.nan, 7.], [8., -np.inf, 7.], [8., 7.], [8., -np.inf, 4.]):
        truth = np.zeros((len(masses), 14))
        truth[:, 13] = masses
        satisfied, _, detail = _assess_safety_requirement(
            "sat", requirement, t_s=np.arange(3.), truth_hist={"sat": truth},
        )
        assert detail["sample_count"] == 2
        assert detail["worst_value"] == masses[-1]
        assert detail["worst_time_s"] == len(masses) - 1
        json.dumps(detail, allow_nan=False)
        if masses[-1] < 5.:
            assert satisfied == 0 and detail["status"] == "violated"
            assert detail["first_violation_time_s"] == 2.
        else:
            assert satisfied is None and detail["status"] == "incomplete_truth"


def test_range_safety_distinguishes_target_deployment_from_later_gaps():
    requirement = {
        "evaluation": "quantitative", "evidence_topics": ["maximum_range_m"],
        "parameters": [{"name": "threshold", "value": 500.}, {"name": "target_id", "value": "target"}],
    }
    target = np.zeros((4, 14))
    target[0] = np.nan
    target[1:, 0] = 0.4

    def assess():
        return _assess_safety_requirement(
            "sat", requirement, t_s=np.arange(4.), truth_hist={"sat": np.zeros_like(target), "target": target},
        )

    assert assess()[0] == 1
    target[2] = np.nan
    assert assess()[0] is None
    target[3, 0] = 0.6
    satisfied, _, detail = assess()
    assert satisfied == 0 and detail["worst_time_s"] == 3.


def test_range_safety_tracks_deployment_across_load_windows():
    packet = {"source_id": "loader", "boot_id": "boot", "sequence": 0}
    clock = {"ticks": 1, "tick_period_ns": 1_000_000_000}
    evidence = {
        "input_events": [{
            "kind": "mission_load", "packet_id": packet, "delivery_time": clock,
            "payload": {
                "manifest": {"load_id": "flight", "revision": 1},
                "safety_requirements": [{
                    "requirement_id": "range", "evaluation": "quantitative",
                    "evidence_topics": ["maximum_range_m"],
                    "parameters": [{"name": "threshold", "value": 500.}, {"name": "target_id", "value": "target"}],
                }],
            },
        }],
        "invocations": [{"invocation_id": 1, "invocation_time_ns": 1_000_000_000, "input_packet_ids": [packet]}],
        "outputs": [{"invocation_id": 1, "telemetry": [{"generated_at": clock, "fields": [
            {"name": "mission_load_id", "value": "flight"},
            {"name": "mission_load_revision", "value": 1},
            {"name": "mission_load_disposition", "value": "accepted"},
        ]}]}],
    }

    def assess(first_active):
        target = np.zeros((3, 14))
        target[:, 0] = 0.4
        target[1] = np.nan
        if not first_active:
            target[0] = np.nan
        with sqlite3.connect(":memory:") as conn:
            _create_schema(conn)
            _insert_flight_software_evidence(
                conn, payload={"flight_software_evidence_by_object": {"sat": evidence}},
                t_s=np.arange(3.), truth_hist={"sat": np.zeros_like(target), "target": target},
            )
            satisfied, detail = conn.execute("SELECT satisfied, detail_json FROM safety_requirement_evidence").fetchone()
        return satisfied, json.loads(detail)["assessment"]["status"]

    assert assess(False) == (1, "satisfied")  # First deployment at t=2.
    assert assess(True) == (None, "incomplete_truth")  # Missing sample at load activation.


def test_safety_requirement_nonfinite_text_threshold_never_passes() -> None:
    from sim.flight_software import TelemetryField

    for value in ("inf", "1e999", "NaN"):
        field = TelemetryField("threshold", value)
        requirement = {
            "evaluation": "quantitative",
            "parameters": [
                {"name": "metric", "value": "maximum_speed_m_s"},
                {"name": field.name, "value": field.value},
            ],
        }
        satisfied, source, assessment = _assess_safety_requirement(
            "sat", requirement, t_s=np.array([0.0]), truth_hist={"sat": np.zeros((1, 14))},
        )
        assert satisfied is None
        assert source == "quantitative_configuration_error"
        assert assessment["status"] == "invalid_threshold"
        json.dumps(assessment, allow_nan=False)


@pytest.mark.parametrize("typed", [False, True])
def test_safety_review_checks_units_on_the_selected_threshold(typed: bool) -> None:
    from dataclasses import asdict

    from sim.flight_software import InputKind, RequirementEvaluation, SafetyRequirement, TelemetryField

    requirements = []
    expected = []
    for metric, unit, wrong_unit in (
        ("minimum_range_m", "m", "km"),
        ("minimum_mass_kg", "kg", "g"),
        ("maximum_angular_rate_rad_s", "rad/s", "deg/s"),
        ("maximum_speed_m_s", "m/s", "km/s"),
    ):
        for named, generic in ((wrong_unit, None), (unit, wrong_unit), (wrong_unit, unit), (unit, None)):
            fields = [TelemetryField("target_id", "other"), TelemetryField(metric, 1.0, named)]
            if generic is not None:
                fields.append(TelemetryField("threshold", 1.0, generic))
            requirements.append(asdict(SafetyRequirement(
                f"req-{len(requirements)}", "Check threshold", RequirementEvaluation.QUANTITATIVE,
                evidence_topics=(metric,), parameters=tuple(fields),
            )))
            expected.append((unit, generic or named))

    packet = {"source_id": "loader", "boot_id": "boot", "sequence": 1}
    evidence = {
        "input_events": [{
            "kind": InputKind.MISSION_LOAD, "packet_id": packet,
            "payload": {"manifest": {"load_id": "flight", "revision": 1}, "safety_requirements": requirements},
        }],
        "invocations": [{"invocation_id": 1, "invocation_time_ns": 0, "input_packet_ids": [packet]}],
        "outputs": [{"invocation_id": 1, "telemetry": [{"fields": [
            {"name": "mission_load_id", "value": "flight"},
            {"name": "mission_load_revision", "value": 1},
            {"name": "mission_load_disposition", "value": "accepted"},
        ]}]}],
    }
    own = np.zeros((1, 14))
    own[0, 13] = 2.0
    other = own.copy()
    other[0, 0] = 0.5
    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        _insert_flight_software_evidence(
            conn, payload={"flight_software_evidence_by_object": {
                "sat": evidence if typed else json.loads(json.dumps(evidence)),
            }},
            t_s=np.array([0.0]), truth_hist={"sat": own, "other": other},
        )
        rows = conn.execute(
            "SELECT satisfied, source, detail_json FROM safety_requirement_evidence ORDER BY rowid"
        ).fetchall()
    assert len(rows) == len(expected)
    for (satisfied, source, detail), (unit, selected) in zip(rows, expected):
        if selected == unit:
            assert (satisfied, source) == (1, "truth_evaluator")
        else:
            assert (satisfied, source) == (None, "quantitative_configuration_error")
            assessment = json.loads(detail)["assessment"]
            assert assessment["status"] == "invalid_threshold_unit"
            assert (assessment["unit"], assessment["expected_unit"]) == (selected, unit)


def test_safety_review_uses_only_accepted_load_activation_interval() -> None:
    def packet(sequence: int) -> dict[str, object]:
        return {"source_id": "loader", "boot_id": "boot", "sequence": sequence}

    def clock(ticks: int) -> dict[str, object]:
        return {"clock_id": "clock", "ticks": ticks, "tick_period_ns": 1_000_000_000}

    def mission_event(sequence: int, ticks: int, load_id: str, requirement_id: str) -> dict[str, object]:
        return {
            "packet_id": packet(sequence),
            "kind": "mission_load",
            "source_time": clock(ticks),
            "delivery_time": clock(ticks),
            "payload": {
                "manifest": {"load_id": load_id, "revision": 1},
                "safety_requirements": [
                    {
                        "requirement_id": requirement_id,
                        "evaluation": "quantitative",
                        "parameters": [
                            {"name": "metric", "value": "mass_kg"},
                            {"name": "operator", "value": ">="},
                            {"name": "threshold", "value": 5.0},
                        ],
                    }
                ],
            },
        }

    def output(invocation_id: int, load_id: str, disposition: str) -> dict[str, object]:
        return {
            "invocation_id": invocation_id,
            "commands": [],
            "telemetry": [
                {
                    "topic": "fsw.status",
                    "generated_at": clock(invocation_id),
                    "fields": [
                        {"name": "mission_load_id", "value": load_id},
                        {"name": "mission_load_revision", "value": 1},
                        {"name": "mission_load_disposition", "value": disposition},
                    ],
                }
            ],
        }

    truth = np.zeros((4, 14), dtype=float)
    truth[:, 13] = [1.0, 10.0, 10.0, 10.0]
    evidence = {
        "invocations": [
            {"invocation_id": 1, "input_packet_ids": [packet(0)]},
            {"invocation_id": 2, "input_packet_ids": [packet(1)]},
        ],
        "input_events": [
            mission_event(0, 1, "accepted", "active-window"),
            mission_event(1, 2, "rejected", "rejected-load"),
        ],
        "outputs": [output(1, "accepted", "accepted"), output(2, "rejected", "rejected_by_stack")],
    }
    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        _insert_flight_software_evidence(
            conn,
            payload={"flight_software_evidence_by_object": {"sat": evidence}},
            t_s=np.array([0.0, 1.0, 2.0, 3.0]),
            truth_hist={"sat": truth},
        )
        load_rows = conn.execute(
            "SELECT load_id, disposition FROM fsw_load_events ORDER BY invocation_id"
        ).fetchall()
        safety_rows = conn.execute(
            "SELECT requirement_id, satisfied, source, detail_json "
            "FROM safety_requirement_evidence ORDER BY requirement_id"
        ).fetchall()

    assert load_rows == [("accepted", "accepted"), ("rejected", "rejected_by_stack")]
    by_id = {row[0]: row[1:] for row in safety_rows}
    assert by_id["active-window"][0:2] == (1, "truth_evaluator")
    active_detail = json.loads(by_id["active-window"][2])
    assert active_detail["assessment"]["sample_count"] == 3
    assert active_detail["assessment"]["activation_start_s"] == 1.0
    assert by_id["rejected-load"][0:2] == (None, "load_not_accepted")


@pytest.mark.parametrize("offset_ns", [0, 100_000_000_000])
def test_safety_review_uses_accepting_run_clock_at_fractional_boundaries(offset_ns: int) -> None:
    evidence = {"invocations": [], "input_events": [], "outputs": []}
    for index, time_ns in enumerate((300_000_000, 600_000_000), 1):
        packet = {"source_id": "loader", "boot_id": "boot", "sequence": index}
        clock = {"ticks": offset_ns + time_ns, "tick_period_ns": 1}
        load_id = f"load-{index}"
        evidence["invocations"].append({
            "invocation_id": index, "invocation_time_ns": time_ns, "input_packet_ids": [packet],
        })
        evidence["input_events"].append({
            "packet_id": packet, "kind": "mission_load", "source_time": clock, "delivery_time": clock,
            "payload": {
                "manifest": {"load_id": load_id, "revision": 1},
                "safety_requirements": [{
                    "requirement_id": load_id, "evaluation": "quantitative",
                    "parameters": [
                        {"name": "metric", "value": "minimum_mass_kg"},
                        {"name": "threshold", "value": 5.0},
                    ],
                }],
            },
        })
        evidence["outputs"].append({"invocation_id": index, "telemetry": [{
            "generated_at": clock, "topic": "fsw.status", "fields": [
                {"name": "mission_load_id", "value": load_id},
                {"name": "mission_load_revision", "value": 1},
                {"name": "mission_load_disposition", "value": "accepted"},
            ],
        }]})
    truth = np.zeros((3, 14))
    truth[:, 13] = [10.0, 1.0, 10.0]
    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        _insert_flight_software_evidence(
            conn, payload={"flight_software_evidence_by_object": {"sat": evidence}},
            t_s=np.arange(3) * 0.3, truth_hist={"sat": truth},
        )
        rows = conn.execute(
            "SELECT satisfied, detail_json FROM safety_requirement_evidence ORDER BY invocation_id"
        ).fetchall()
    assert [row[0] for row in rows] == [0, 1]
    first, second = [json.loads(row[1])["assessment"] for row in rows]
    assert first["first_violation_time_s"] == first["activation_start_s"] == 0.3
    assert first["activation_end_s"] == second["activation_start_s"] == 0.6
    assert first["sample_count"] == second["sample_count"] == 1


@pytest.mark.parametrize("times", [
    np.array([0.0, 0.2999999999, 0.3, 0.45, 0.5999999999, 0.6, 0.75]),
    np.array([0.45, 0.3, 0.6, 0.0, 0.75, np.nan, 0.3]),
    np.empty(0),
])
def test_safety_windows_preserve_mask_order_and_truncate_truth(times) -> None:
    timeline = review_store_module._SafetyReviewTimeline(times)
    truth = np.arange(14 * 10, dtype=float).reshape(14, 10).T
    histories = {"long": truth, "short": truth[:3]}
    ticks = np.rint(times * 1.0e9)
    for start, stop in (
        (300_000_000, 600_000_000),
        (300_000_000, 300_000_000),
        (600_000_000, None),
        (0, 2**53 + 1),
    ):
        mask = ticks >= start
        if stop is not None:
            mask &= ticks < stop
        observed_times, observed = timeline.window(histories, start, stop)
        np.testing.assert_array_equal(observed_times, times[mask])
        assert list(observed) == list(histories)
        for key, values in histories.items():
            expected = values[:len(mask)][mask[:len(values)]]
            np.testing.assert_array_equal(observed[key], expected)


@pytest.mark.parametrize("typed", [False, True])
def test_review_preserves_each_load_disposition_in_one_invocation(typed: bool) -> None:
    from sim.flight_software import InputKind, RequirementEvaluation

    packets = [{"source_id": "loader", "boot_id": "boot", "sequence": i} for i in range(4)]
    clock = {"ticks": 0, "tick_period_ns": 1}
    fields, inputs = [], []
    for i, (revision, disposition) in enumerate([(1, "accepted"), (2, "accepted"), (2, "rejected_revision")]):
        fields.extend([
            {"name": "mission_load_id", "value": "flight"},
            {"name": "mission_load_revision", "value": revision},
            {"name": "mission_load_disposition", "value": disposition},
        ])
        inputs.append({
            "kind": InputKind.MISSION_LOAD if typed else "mission_load",
            "packet_id": packets[i], "delivery_time": clock,
            "payload": {
                "manifest": {"load_id": "flight", "revision": revision},
                "safety_requirements": [{
                    "requirement_id": f"test-{i}",
                    "evaluation": RequirementEvaluation.QUANTITATIVE if typed else "quantitative",
                    "parameters": [
                        {"name": "metric", "value": "minimum_mass_kg"},
                        {"name": "threshold", "value": 5.0},
                    ],
                }],
            },
        })
    inputs.append({
        "kind": InputKind.PILOT_INPUT if typed else "pilot_input",
        "packet_id": packets[3], "delivery_time": clock,
        "payload": {"input_profile_id": "pilot"},
    })
    evidence = {
        "input_events": inputs,
        "invocations": [{"invocation_id": 1, "invocation_time_ns": 0, "input_packet_ids": packets}],
        "outputs": [{"invocation_id": 1, "telemetry": [{"generated_at": clock, "fields": fields}]}],
    }
    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        _insert_flight_software_evidence(
            conn, payload={"flight_software_evidence_by_object": {"sat": evidence}},
            t_s=np.array([0.0]), truth_hist={"sat": np.zeros((1, 14))},
        )
        assert conn.execute("SELECT invocation_id, input_profile FROM game_input_events").fetchall() == [(1, "pilot")]
        assert conn.execute("SELECT revision, disposition FROM fsw_load_events ORDER BY rowid").fetchall() == [
            (1, "accepted"), (2, "accepted"), (2, "rejected_revision"),
        ]
        assert conn.execute(
            "SELECT satisfied, source FROM safety_requirement_evidence ORDER BY rowid"
        ).fetchall() == [(None, "truth_evaluator"), (0, "truth_evaluator"), (None, "load_not_accepted")]


def _review_store_config(output_dir: Path) -> dict:
    return {
        "scenario_name": "review_store_smoke",
        "scenario_description": "Review store smoke test",
        "objects": {
            "target": {
                "enabled": True,
                "specs": {"mass_kg": 100.0},
                "initial_state": {
                    "position_eci_km": [7000.0, 0.0, 0.0],
                    "velocity_eci_km_s": [0.0, 7.5, 0.0],
                },
            },
            "chaser": {
                "enabled": True,
                "specs": {"mass_kg": 100.0},
                "initial_state": {
                    "relative_to": "target",
                    "relative_ric_rect": [1.0, 0.0, 0.0, -0.001, 0.0, 0.0],
                },
                "flight_software": {
                    "profile": "fsw.profile.coast_monitor.v1",
                },
            },
        },
        "simulator": {
            "duration_s": 2.0,
            "dt_s": 1.0,
            "termination": {"earth_impact_enabled": False},
            "dynamics": {"attitude": {"enabled": False}},
        },
        "outputs": {
            "output_dir": str(output_dir),
            "mode": "save",
            "stats": {
                "print_summary": False,
                "save_json": True,
                "save_full_log": True,
            },
            "plots": {"enabled": False, "figure_ids": []},
            "animations": {"enabled": False, "types": []},
            "review": {"enabled": True, "detail": "standard"},
        },
    }


def test_long_history_final_export_uses_sample_index(tmp_path: Path) -> None:
    config = _review_store_config(tmp_path)
    config["simulator"]["initial_jd_utc"] = 2461254.5
    SimulationSession.from_config(SimulationConfig.from_dict(config)).run()
    # Expand this temporary fixture without requiring a 40,000-step simulation.
    with sqlite3.connect(tmp_path / "review" / "run.sqlite") as db:
        db.executemany(
            "INSERT INTO object_state (sample_index, time_s, object_id, pos_x_eci_km, pos_y_eci_km, "
            "pos_z_eci_km, vel_x_eci_km_s, vel_y_eci_km_s, vel_z_eci_km_s, mass_kg) "
            "VALUES (?, ?, 'target', 7000, 0, 0, 0, 7.5, 0, 100)",
            ((i, float(i)) for i in range(3, 40001)),
        )
    product = build_completed_run_state_product(
        tmp_path, output_path=tmp_path / "state.json", object_id="target", selector="final"
    )
    assert product["payload"]["selection"]["sample_index"] == 40000


def test_single_run_review_store_writes_queryable_sqlite(tmp_path: Path) -> None:
    result = SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()

    review_outputs = dict(result.summary.get("review_outputs", {}) or {})
    db_path = Path(review_outputs["sqlite"])
    schema_path = Path(review_outputs["schema_json"])

    assert db_path.is_file()
    assert schema_path.is_file()
    assert db_path.parent == tmp_path / "review"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["schema_version"] == REVIEW_SCHEMA_VERSION
    assert schema["compatibility"]["policy"] == REVIEW_SCHEMA_COMPATIBILITY_POLICY == "stable_1_x_additive"
    assert schema["compatibility"]["breaking_change_requires_schema_version_bump"] is True
    assert tuple(schema["compatibility"]["stable_tables"]) == REVIEW_SCHEMA_STABLE_TABLES
    assert set(REVIEW_SCHEMA_STABLE_TABLES).issubset(schema["tables"])

    with sqlite3.connect(db_path) as conn:
        scenario_name, config_sha256, config_json = conn.execute(
            "SELECT scenario_name, config_sha256, config_json FROM run_metadata"
        ).fetchone()
        table_names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        object_count = conn.execute("SELECT COUNT(*) FROM objects").fetchone()[0]
        sample_count = conn.execute("SELECT COUNT(*) FROM time_samples").fetchone()[0]
        state_count = conn.execute("SELECT COUNT(*) FROM object_state").fetchone()[0]
        relative_count = conn.execute("SELECT COUNT(*) FROM relative_state").fetchone()[0]
        element_count = conn.execute("SELECT COUNT(*) FROM object_orbital_elements").fetchone()[0]
        decision_count = conn.execute("SELECT COUNT(*) FROM controller_decisions").fetchone()[0]
        mission_mode_count = conn.execute("SELECT COUNT(*) FROM mission_modes").fetchone()[0]
        command_gate_count = conn.execute("SELECT COUNT(*) FROM command_gates").fetchone()[0]
        fsw_invocation_count = conn.execute("SELECT COUNT(*) FROM fsw_invocations").fetchone()[0]
        fsw_identities = conn.execute(
            "SELECT DISTINCT stack_id, stack_version, profile_id FROM fsw_invocations WHERE object_id = 'chaser'"
        ).fetchall()
        standard_debug_detail = conn.execute(
            "SELECT detail_json FROM fsw_invocations ORDER BY object_id, invocation_id LIMIT 1"
        ).fetchone()[0]
        min_range = conn.execute("SELECT MIN(range_km) FROM relative_state").fetchone()[0]
        artifact_paths = [row[0] for row in conn.execute("SELECT path FROM artifacts ORDER BY artifact_id")]

    assert scenario_name == "review_store_smoke"
    assert set(REVIEW_SCHEMA_STABLE_TABLES).issubset(table_names)
    assert config_sha256 == hashlib.sha256(config_json.encode("utf-8")).hexdigest()
    assert json.loads(config_json)["objects"]["target"]["enabled"] is True
    assert object_count == 2
    assert sample_count == 3
    assert state_count == 6
    assert relative_count == 3
    assert element_count == state_count
    assert decision_count == 0
    assert mission_mode_count == 0
    assert command_gate_count == 0
    assert fsw_invocation_count == 6
    assert fsw_identities == [("fsw.passive", "2.0.0", "fsw.profile.coast_monitor.v1")]
    assert standard_debug_detail is None
    assert min_range == pytest.approx(result.min_range("chaser", "target"))
    assert {
        "index.md",
        "master_run_log.json",
        "master_run_summary.json",
        "review/run.sqlite",
        "review/schema.json",
    }.issubset(set(artifact_paths))


def test_full_review_store_retains_fsw_debug_detail(tmp_path: Path) -> None:
    raw = _review_store_config(tmp_path)
    raw["outputs"]["review"]["detail"] = "full"

    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    db_path = Path(result.summary["review_outputs"]["sqlite"])

    with sqlite3.connect(db_path) as conn:
        detail_json = conn.execute(
            "SELECT detail_json FROM fsw_invocations ORDER BY object_id, invocation_id LIMIT 1"
        ).fetchone()[0]

    detail = json.loads(detail_json)
    assert detail["invocation_id"] >= 1
    assert "input_packet_ids" in detail


def test_v2_review_store_links_invocation_command_receipt_and_realization(tmp_path: Path) -> None:
    raw = SimulationConfig.from_yaml("sim/game/configs/game_mode_basic.yaml").scenario.to_dict()
    raw["scenario_name"] = "v2_review_linkage"
    raw["simulator"]["duration_s"] = raw["simulator"]["dt_s"]
    raw["outputs"]["output_dir"] = str(tmp_path)
    raw["outputs"]["mode"] = "save"
    raw["outputs"]["review"] = {"enabled": True, "detail": "standard"}
    raw["outputs"]["plots"] = {"enabled": False, "figure_ids": []}
    raw["outputs"]["animations"] = {"enabled": False, "types": []}

    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    db_path = Path(result.summary["review_outputs"]["sqlite"])

    with sqlite3.connect(db_path) as conn:
        command_links = conn.execute(
            """
            SELECT COUNT(*)
            FROM actuator_commands AS command
            JOIN fsw_invocations AS invocation
              ON invocation.object_id = command.object_id
             AND invocation.invocation_id = command.invocation_id
            JOIN actuator_command_receipts AS receipt
              ON receipt.object_id = command.object_id
             AND receipt.command_source_id = command.command_source_id
             AND receipt.command_boot_id = command.command_boot_id
             AND receipt.command_sequence = command.command_sequence
            """
        ).fetchone()[0]
        realization_links = conn.execute(
            """
            SELECT COUNT(*)
            FROM actuator_realization AS realization
            JOIN actuator_commands AS command
              ON command.object_id = realization.object_id
             AND command.command_source_id = realization.command_source_id
             AND command.command_boot_id = realization.command_boot_id
             AND command.command_sequence = realization.command_sequence
            """
        ).fetchone()[0]
        input_links = conn.execute(
            """
            SELECT COUNT(*)
            FROM fsw_input_events AS input
            JOIN fsw_invocations AS invocation
              ON invocation.object_id = input.object_id
             AND invocation.invocation_id = input.invocation_id
            """
        ).fetchone()[0]
        normalized_diagnostic_fields = conn.execute(
            "SELECT COUNT(*) FROM fsw_diagnostic_fields"
        ).fetchone()[0]
        standard_diagnostic_detail = conn.execute(
            "SELECT COUNT(*) FROM fsw_diagnostics WHERE detail_json IS NOT NULL"
        ).fetchone()[0]
        standard_realization_detail = conn.execute(
            "SELECT COUNT(*) FROM actuator_realization WHERE detail_json IS NOT NULL"
        ).fetchone()[0]
        standard_snapshot_detail = conn.execute(
            "SELECT COUNT(*) FROM fsw_snapshots WHERE detail_json IS NOT NULL"
        ).fetchone()[0]
        compressed_snapshot_detail = conn.execute(
            "SELECT COUNT(*) FROM fsw_snapshots WHERE detail_gzip IS NOT NULL"
        ).fetchone()[0]
        normalized_realization_count = conn.execute(
            "SELECT COUNT(*) FROM actuator_realization "
            "WHERE realized_force_x_n IS NOT NULL AND mass_flow_kg_s IS NOT NULL"
        ).fetchone()[0]

    assert command_links > 0
    assert realization_links > 0
    assert input_links > 0
    assert normalized_diagnostic_fields > 0
    assert normalized_realization_count > 0
    assert standard_diagnostic_detail == 0
    assert standard_realization_detail == 0
    assert standard_snapshot_detail == 0
    assert compressed_snapshot_detail > 0
def test_review_store_closes_sqlite_before_atomic_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_connect = sqlite3.connect
    real_replace = Path.replace
    state = {"closed": False, "replace_observed": False}

    class TrackedConnection:
        def __init__(self, path: Path, **kwargs) -> None:
            self.connection = real_connect(path, **kwargs)

        def __getattr__(self, name: str):
            return getattr(self.connection, name)

        def close(self) -> None:
            self.connection.close()
            state["closed"] = True

    def tracked_connect(path: Path, **kwargs) -> TrackedConnection:
        return TrackedConnection(path, **kwargs)

    def checked_replace(path: Path, target: Path) -> Path:
        if path.name == "run.sqlite.tmp":
            assert state["closed"], "Windows cannot replace an open SQLite file"
            state["replace_observed"] = True
        return real_replace(path, target)

    monkeypatch.setattr(review_store_module.sqlite3, "connect", tracked_connect)
    monkeypatch.setattr(Path, "replace", checked_replace)

    result = SimulationSession.from_config(
        SimulationConfig.from_dict(_review_store_config(tmp_path))
    ).run()

    assert state["replace_observed"]
    assert Path(result.summary["review_outputs"]["sqlite"]).is_file()


def test_local_review_excludes_overlapping_writers_and_recovers(tmp_path, monkeypatch):
    from types import SimpleNamespace

    cfg = scenario_config_from_dict(_review_store_config(tmp_path))
    context = SimpleNamespace(cfg=cfg, outdir=tmp_path, t_s=[0.0], truth_hist={}, thrust_hist={})
    paused = threading.Event()
    release = threading.Event()
    publish = review_store_module._publish_local_review

    def before_publish(staged, database, *, generated_utc):
        if generated_utc == "2026-01-01T00:00:00Z":
            paused.set()
            assert release.wait(10)
        return publish(staged, database, generated_utc=generated_utc)

    def write(day):
        summary = {"scenario_name": f"run-{day}", "generated_utc": f"2026-01-0{day}T00:00:00Z"}
        return review_store_module.write_single_run_review_store(
            payload={"summary": summary}, context=context, artifacts={},
        )

    monkeypatch.setattr(review_store_module, "_publish_local_review", before_publish)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(write, 1)
        try:
            assert paused.wait(10)
            with pytest.raises(BlockingIOError):
                write(2)
        finally:
            release.set()
        database = first.result(timeout=10)["sqlite"]
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT scenario_name FROM run_metadata").fetchone() == ("run-1",)
    assert write(3)
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT scenario_name FROM run_metadata").fetchone() == ("run-3",)


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize("rollback_fails", [False, True])
def test_readers_reject_unsettled_publication_including_rollback(tmp_path, monkeypatch, protected, rollback_fails):
    from types import SimpleNamespace

    from sim.review import read_scientific_evidence

    cfg = scenario_config_from_dict(_review_store_config(tmp_path))
    context = SimpleNamespace(cfg=cfg, outdir=tmp_path, t_s=[0.0], truth_hist={}, thrust_hist={})

    def write(name):
        return review_store_module.write_single_run_review_store(
            payload={"summary": {"scenario_name": name}}, context=context, artifacts={},
        )

    outputs = write("first")
    schema_path = Path(outputs["schema_json"])
    old_schema = b'{"tables":{"object_state":{"columns":[{"name":"pos_x_eci_km","unit":"m"}]}}}'
    schema_path.write_bytes(old_schema)
    replace = Path.replace
    observed = []

    def inspect_between_replacements(path, destination):
        if destination == Path(outputs["sqlite"]):
            assert schema_path.read_bytes() != old_schema
            result = read_scientific_evidence(
                tmp_path, {"operation": "describe", "quantity_ids": ["pos_x_eci_km"]}, protected=protected,
            )
            observed.append(result["blocker"]["code"] if result["status"] == "unavailable" else "available")
            with pytest.raises(ReviewStoreNotFoundError):
                earlier.freeze_source()
            raise OSError("database publication failed")
        if rollback_fails and destination == schema_path and path.name == "schema.json":
            raise OSError("schema rollback failed")
        return replace(path, destination)

    with ReviewWorkspace.open(tmp_path, protected=protected) as earlier:
        monkeypatch.setattr(Path, "replace", inspect_between_replacements)
        with pytest.raises(OSError, match="rollback failed" if rollback_fails else "publication failed"):
            write("second")
    assert observed == ["review_store_missing"]
    if rollback_fails:
        with pytest.raises(ReviewStoreNotFoundError):
            ReviewWorkspace.open(tmp_path, protected=protected)
        assert any(p.read_bytes() == old_schema for p in tmp_path.rglob("schema.json"))
    else:
        assert schema_path.read_bytes() == old_schema
        with ReviewWorkspace.open(tmp_path, protected=protected) as workspace:
            workspace.freeze_source()
            assert workspace.query("SELECT scenario_name FROM run_metadata").rows == [{"scenario_name": "first"}]


@pytest.mark.parametrize("protected", [False, True])
def test_hydrated_workspace_cannot_pair_a_superseded_capsule_with_a_new_schema(tmp_path, protected):
    from types import SimpleNamespace

    cfg = scenario_config_from_dict(_review_store_config(tmp_path))
    context = SimpleNamespace(cfg=cfg, outdir=tmp_path, t_s=[0.0], truth_hist={}, thrust_hist={})

    def write(name):
        return review_store_module.write_single_run_review_store(
            payload={"summary": {"scenario_name": name}}, context=context, artifacts={},
        )

    first = write("first")
    create_evidence_capsule(Path(first["sqlite"]), remove_original=True)
    with ReviewWorkspace.open(tmp_path, protected=protected) as hydrated:
        write("second")  # The old capsule still exists until its owner retires it.
        with pytest.raises(ReviewStoreNotFoundError):
            hydrated.freeze_source()
    with ReviewWorkspace.open(tmp_path, protected=protected) as current:
        current.freeze_source()
        assert current.query("SELECT scenario_name FROM run_metadata").rows == [{"scenario_name": "second"}]


def test_review_schema_inspection_cannot_recreate_missing_staged_database(tmp_path):
    missing = tmp_path / "run.sqlite.tmp"
    with pytest.raises(sqlite3.OperationalError):
        review_store_module._write_schema_json(
            tmp_path / "schema.json.tmp", generated_utc="2026-01-01T00:00:00Z", db_path=missing, staged=True,
        )
    assert not missing.exists()


def test_review_store_supports_workspace_paths_with_spaces(tmp_path: Path) -> None:
    output_dir = tmp_path / "Orbital Engineering Lab" / "Windows Review Output"
    SimulationSession.from_config(
        SimulationConfig.from_dict(_review_store_config(output_dir))
    ).run()

    workspace = ReviewWorkspace.open(output_dir)
    result = workspace.query("SELECT scenario_name FROM run_metadata")

    assert result.rows == [{"scenario_name": "review_store_smoke"}]
    with pytest.raises(ReviewQueryError, match="read-only"):
        workspace.query("UPDATE run_metadata SET scenario_name = 'changed'")


def test_frozen_workspace_reuses_query_snapshot_and_recovers_after_failure(tmp_path: Path) -> None:
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    with sqlite3.connect(review_dir / "run.sqlite") as connection:
        connection.execute("CREATE TABLE run_metadata (scenario_name TEXT, detail TEXT)")
        connection.execute("INSERT INTO run_metadata VALUES ('frozen-query', 'long-review-value')")
    (review_dir / "schema.json").write_text("{}", encoding="utf-8")

    with ReviewWorkspace.open(tmp_path, protected=False) as workspace:
        workspace.freeze_source()
        owner_result = workspace.query("SELECT scenario_name FROM run_metadata")
        owner_connection = workspace._frozen_query_connections.get(threading.get_ident())
        assert owner_connection is not None
        with workspace.frozen_query_batch():
            first = workspace.query("SELECT scenario_name FROM run_metadata")
            connection = workspace._frozen_query_connections.get(threading.get_ident())
            second = workspace.query("SELECT scenario_name FROM run_metadata")

            assert connection is not None
            assert workspace._frozen_query_connections[threading.get_ident()] is connection
            assert first == second
            assert first.rows == owner_result.rows
            with pytest.raises(ReviewQueryError):
                workspace.query("SELECT detail FROM run_metadata", max_value_bytes=4)
            assert workspace.query("SELECT detail FROM run_metadata").rows == [
                {"detail": "long-review-value"}
            ]
            with pytest.raises(ReviewQueryError):
                workspace.query(
                    "WITH RECURSIVE loop(value) AS (SELECT 1 UNION ALL SELECT value + 1 FROM loop) "
                    "SELECT value FROM loop",
                    max_vm_steps=1_000,
                )
            assert workspace.query("SELECT scenario_name FROM run_metadata").rows == first.rows

        assert not workspace._frozen_query_connections

        assert connection is not None
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")


def test_frozen_query_batch_owns_connections_for_concurrent_readers(tmp_path: Path) -> None:
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    with sqlite3.connect(review_dir / "run.sqlite") as connection:
        connection.execute("CREATE TABLE run_metadata (scenario_name TEXT)")
        connection.execute("INSERT INTO run_metadata VALUES ('threaded-frozen-query')")
    (review_dir / "schema.json").write_text("{}\n", encoding="utf-8")
    barrier = threading.Barrier(2)

    with ReviewWorkspace.open(tmp_path, protected=False) as workspace:
        with workspace.frozen_query_batch():
            def read() -> list[dict[str, object]]:
                barrier.wait(timeout=2.0)
                return workspace.query("SELECT scenario_name FROM run_metadata").rows

            with ThreadPoolExecutor(max_workers=2) as pool:
                rows = list(pool.map(lambda _: read(), range(2)))

            assert rows == [[{"scenario_name": "threaded-frozen-query"}]] * 2
            assert len(workspace._frozen_query_connections) == 2
        assert not workspace._frozen_query_connections


def test_workspace_close_waits_for_active_frozen_query(tmp_path: Path) -> None:
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    with sqlite3.connect(review_dir / "run.sqlite") as connection:
        connection.execute("CREATE TABLE run_metadata (scenario_name TEXT)")
        connection.execute("INSERT INTO run_metadata VALUES ('active-frozen-query')")
    (review_dir / "schema.json").write_text("{}\n", encoding="utf-8")
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    workspace = ReviewWorkspace.open(tmp_path, protected=False)
    def hold_query() -> None:
        with workspace.frozen_query_batch():
            with workspace._query_connection() as _connection:
                entered.set()
                release.wait(timeout=2.0)

    reader = threading.Thread(target=hold_query)
    reader.start()
    assert entered.wait(timeout=2.0)
    closer = threading.Thread(target=lambda: (workspace.close(), closed.set()))
    closer.start()
    assert not closed.wait(timeout=0.05)
    release.set()
    reader.join(timeout=2.0)
    closer.join(timeout=2.0)
    assert not reader.is_alive()
    assert not closer.is_alive()
    assert closed.is_set()


def test_single_run_review_store_writes_all_configured_relative_pairs(tmp_path: Path) -> None:
    raw = _review_store_config(tmp_path)
    raw["scenario_name"] = "review_store_multi_pair"
    raw["simulator"]["duration_s"] = 1.0
    raw["objects"]["chaser_a"] = raw["objects"].pop("chaser")
    raw["objects"]["chaser_b"] = {
        "enabled": True,
        "specs": {"mass_kg": 100.0},
        "initial_state": {
            "relative_to": "target",
            "relative_ric_rect": [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
    }

    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    db_path = Path(result.summary["review_outputs"]["sqlite"])

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT deputy_id, chief_id, COUNT(*)
            FROM relative_state
            GROUP BY deputy_id, chief_id
            ORDER BY deputy_id, chief_id
            """
        ).fetchall()
        final_rows = conn.execute(SAVED_REVIEW_QUERIES["relative_final_state"].sql).fetchall()

    assert rows == [
        ("chaser_a", "target", 2),
        ("chaser_b", "target", 2),
    ]
    assert [(row[1], row[2]) for row in final_rows] == [
        ("chaser_a", "target"),
        ("chaser_b", "target"),
    ]


def test_saved_final_queries_bound_each_object_and_relative_pair() -> None:
    with sqlite3.connect(":memory:") as conn:
        conn.executescript(
            """
            CREATE TABLE object_state (
                sample_index INTEGER, time_s REAL, object_id TEXT,
                pos_x_eci_km REAL, pos_y_eci_km REAL, pos_z_eci_km REAL,
                vel_x_eci_km_s REAL, vel_y_eci_km_s REAL, vel_z_eci_km_s REAL
            );
            CREATE TABLE object_orbital_elements (
                sample_index INTEGER, time_s REAL, object_id TEXT,
                radius_km REAL, speed_km_s REAL
            );
            CREATE TABLE relative_state (
                sample_index INTEGER, time_s REAL, deputy_id TEXT, chief_id TEXT,
                r_radial_km REAL, i_intrack_km REAL, c_crosstrack_km REAL,
                range_km REAL, range_rate_km_s REAL
            );
            """
        )
        conn.executemany(
            "INSERT INTO object_state VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (0, 0.0, "a", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (2, 2.0, "a", 2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (0, 0.0, "b", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (1, 1.0, "b", 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            ],
        )
        conn.executemany(
            "INSERT INTO object_orbital_elements VALUES (?, ?, ?, ?, ?)",
            [(2, 2.0, "a", 2.0, 2.0), (1, 1.0, "b", 1.0, 1.0)],
        )
        conn.executemany(
            "INSERT INTO relative_state VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (0, 0.0, "a", "chief", 0.0, 0.0, 0.0, 4.0, 0.0),
                (2, 2.0, "a", "chief", 2.0, 0.0, 0.0, 2.0, 0.0),
                (0, 0.0, "b", "chief", 0.0, 0.0, 0.0, 5.0, 0.0),
                (1, 1.0, "b", "chief", 1.0, 0.0, 0.0, 1.0, 0.0),
            ],
        )

        passive_rows = conn.execute(SAVED_REVIEW_QUERIES["passive_final_state"].sql).fetchall()
        object_rows = conn.execute(SAVED_REVIEW_QUERIES["object_final_state"].sql).fetchall()
        relative_rows = conn.execute(SAVED_REVIEW_QUERIES["relative_final_state"].sql).fetchall()

    assert [(row[0], row[1]) for row in passive_rows] == [("a", 2.0), ("b", 1.0)]
    assert [(row[0], row[1], row[8]) for row in object_rows] == [("a", 2.0, 2.0), ("b", 1.0, 1.0)]
    assert [(row[1], row[0], row[6]) for row in relative_rows] == [
        ("a", 2.0, 2.0),
        ("b", 1.0, 1.0),
    ]


def test_saved_review_queries_have_machine_readable_contract() -> None:
    assert SAVED_REVIEW_QUERIES
    for key, query in SAVED_REVIEW_QUERIES.items():
        assert key == query.name
        assert query.description
        assert query.sql.lstrip().upper().startswith(("SELECT", "WITH"))
        assert query.source_tables, key
        assert query.maturity in SAVED_QUERY_MATURITY_LEVELS
        assert query.max_vm_steps > 0

    assert SAVED_REVIEW_QUERIES["burn_events"].allow_empty is True
    try:
        SavedReviewQuery(name="bad", description="bad", sql="DELETE FROM metrics")
    except ValueError as exc:
        assert "read-only SELECT/WITH" in str(exc)
    else:  # pragma: no cover - defensive assertion branch
        raise AssertionError("SavedReviewQuery accepted mutating SQL")


@pytest.mark.parametrize("frame_source", ["recorded", "missing_row", "legacy"])
def test_saved_state_queries_bind_recorded_frame_and_preserve_legacy_columns(tmp_path, capsys, frame_source):
    from sim.review.__main__ import main
    from sim.tests.data_io_helpers import make_review

    run = make_review(tmp_path / "run", frame="cr3bp_rotating")
    if frame_source != "recorded":
        with sqlite3.connect(run / "review" / "run.sqlite") as conn:
            if frame_source == "legacy":
                conn.execute("DROP TABLE object_state_frame")
            else:
                conn.execute("DELETE FROM object_state_frame")

    with ReviewWorkspace.open(run) as workspace:
        for name in ("object_final_state", "passive_final_state", "object_state_first_last"):
            query = SAVED_REVIEW_QUERIES[name]
            original = workspace.query(query.sql)
            qualified = query.for_workspace(workspace)
            assert main([str(run), "--saved-query", name, "--json"]) == 0
            result = json.loads(capsys.readouterr().out)
            if frame_source == "legacy":
                assert qualified == query
                assert result["columns"] == original.columns
                assert result["rows"] == original.rows
            else:
                frame = "cr3bp_rotating" if frame_source == "recorded" else None
                assert result["columns"] == [*original.columns, "state_frame"]
                assert result["rows"] == [{**row, "state_frame": frame} for row in original.rows]
                assert "object_state_frame" in qualified.source_tables


def test_review_burn_events_use_applied_interval_boundaries() -> None:
    with sqlite3.connect(":memory:") as conn:
        conn.execute(
            """
            CREATE TABLE events (
                event_id TEXT PRIMARY KEY,
                time_s REAL,
                sample_index INTEGER,
                object_id TEXT,
                event_type TEXT,
                severity TEXT,
                message TEXT,
                source TEXT
            )
            """
        )
        _insert_events(
            conn,
            t_s=np.array([0.0, 1.0, 2.0, 3.0], dtype=float),
            summary={},
            thrust_hist={
                "chaser": np.array(
                    [
                        [np.nan, np.nan, np.nan],
                        [1.0e-6, 0.0, 0.0],
                        [1.0e-6, 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                    ],
                    dtype=float,
                )
            },
        )
        rows = conn.execute(
            "SELECT event_type, time_s, sample_index FROM events ORDER BY time_s, event_type"
        ).fetchall()

    assert rows == [("burn_start", 0.0, 0), ("burn_end", 2.0, 2)]


def test_review_burn_events_preserve_initial_final_gaps_and_truncation() -> None:
    def vectors(values):
        result = np.zeros((len(values), 3))
        result[:, 1] = values
        return result

    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        _insert_events(
            conn, t_s=np.arange(8, dtype=float), summary={}, thrust_hist={
                "empty": vectors([]),
                "passive": vectors([np.nan, 0., -0.]),
                "initial": vectors([-1., 0., 0.]),
                "single": vectors([1.]),
                "tiny": vectors([1e-300, 0.]),
                "sparse": vectors([np.nan, 1., 1., 0., np.inf, np.nan, 0., 1., 0.]),
            },
        )
        assert conn.execute(
            "SELECT event_id, time_s, sample_index FROM events ORDER BY rowid"
        ).fetchall() == [
            ("burn_start:initial:0", 0., 0),
            ("burn_end:initial:1", 0., 0),
            ("burn_start:single:0", 0., 0),
            ("burn_end:single:0:final", 0., 0),
            ("burn_start:sparse:1", 0., 0),
            ("burn_end:sparse:3", 2., 2),
            ("burn_start:sparse:4", 3., 3),
            ("burn_end:sparse:5", 4., 4),
            ("burn_start:sparse:7", 6., 6),
            ("burn_end:sparse:7:final", 7., 7),
        ]


@pytest.mark.parametrize("bits", [
    0x8000_0000_0000_0000,  # negative zero
    0x7FF0_0000_0000_0001, 0xFFF0_0000_0000_0001,  # signaling NaNs
    0x7FF8_0000_0000_0001, 0xFFF8_0000_0000_0001,  # quiet NaNs
])
def test_review_burn_events_preserve_norm_warnings(bits) -> None:
    import warnings

    vectors = np.zeros((8, 3), dtype=np.float64)
    vectors.view(np.uint64)[1, 0] = bits

    def capture(operation):
        with warnings.catch_warnings(record=True) as seen, np.errstate(invalid="warn"):
            warnings.simplefilter("always")
            operation()
        return [(warning.category, str(warning.message)) for warning in seen]

    expected = capture(lambda: np.linalg.norm(vectors, axis=1) > 0.0)
    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        observed = capture(lambda: _insert_events(
            conn, t_s=np.arange(8, dtype=float), summary={}, thrust_hist={"sat": vectors},
        ))
        assert observed == expected
        assert conn.execute("SELECT * FROM events").fetchall() == []


@pytest.mark.parametrize("times", [
    np.array([0., 1., 1., 3., 5.]),
    np.array([5., 3., 1., 0.]),
    np.empty(0),
])
def test_repeated_event_times_match_first_nearest_sample(times) -> None:
    queries = [3., 1., 2., 0.75, -1., 6., 1e30]
    docking = {
        "summary": {"probe_id": "A", "receiver_id": "B"},
        "events": [{"time_s": value, "event": "contact", "phase": "approach"} for value in queries],
    }
    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        _insert_events(conn, t_s=times, summary={}, thrust_hist={}, docking=docking)
        assert conn.execute(
            "SELECT time_s, sample_index FROM events ORDER BY rowid"
        ).fetchall() == [
            (value, int(np.argmin(np.abs(times - value))) if times.size else None)
            for value in queries
        ]


def test_flagship_scale_burn_activity_uses_vetted_saved_query_budget(tmp_path: Path, monkeypatch, capsys) -> None:
    from sim.review.plot import main as plot_main

    review_dir = tmp_path / "review"
    review_dir.mkdir()
    db_path = review_dir / "run.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE thrust (
                sample_index INTEGER,
                time_s REAL,
                object_id TEXT,
                accel_x_eci_km_s2 REAL,
                accel_y_eci_km_s2 REAL,
                accel_z_eci_km_s2 REAL,
                accel_norm_km_s2 REAL,
                burn_active INTEGER
            );
            CREATE INDEX idx_thrust_object_time ON thrust(object_id, time_s);
            """
        )
        rows = (
            (index, float(index), object_id, 0.0, 0.0, 0.0, 1.0e-6 if object_id == "chaser" else 0.0, int(object_id == "chaser"))
            for object_id in ("chaser", "target")
            for index in range(12_001)
        )
        conn.executemany("INSERT INTO thrust VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    workspace = ReviewWorkspace.open(tmp_path)
    saved = SAVED_REVIEW_QUERIES["burn_activity"]
    with pytest.raises(ReviewQueryError, match="step budget"):
        workspace.query(saved.sql)

    result = workspace.query(saved.sql, max_vm_steps=saved.max_vm_steps)

    assert result.row_count == 2
    assert result.rows[0]["object_id"] == "chaser"
    assert result.rows[0]["samples"] == 12_001

    def capture(workspace, spec, *, result, path):
        assert spec.sql == saved.sql
        return result.rows

    monkeypatch.setattr(review_plotting_module, "_save_review_plot_from_result", capture)
    plotter = EvidencePlotter(workspace)
    options = dict(x="object_id", y="active_samples", plot_type="bar")
    with pytest.raises(ReviewQueryError, match="step budget"):
        plotter.auto(sql=saved.sql, **options)
    assert plotter.saved_query("burn_activity", **options) == result.rows
    workspace.close()

    args = [str(tmp_path), "--x", "object_id", "--y", "active_samples", "--type", "bar", "--dry-run", "--json"]
    assert plot_main([*args, "--sql", saved.sql]) == 2
    assert "step budget" in capsys.readouterr().err
    assert plot_main([*args, "--saved-query", "burn_activity"]) == 0
    assert json.loads(capsys.readouterr().out)["row_count"] == 2


def test_review_events_include_confirmed_maneuver_detection() -> None:
    with sqlite3.connect(":memory:") as conn:
        conn.execute(
            """
            CREATE TABLE events (
                event_id TEXT PRIMARY KEY,
                time_s REAL,
                sample_index INTEGER,
                object_id TEXT,
                event_type TEXT,
                severity TEXT,
                message TEXT,
                source TEXT
            )
            """
        )
        _insert_events(
            conn,
            t_s=np.array([0.0, 1.0, 2.0, 3.0], dtype=float),
            summary={
                "knowledge_consistency_by_observer": {
                    "chaser": {
                        "target": {
                            "maneuver_confirmed_event_count": 1,
                            "maneuver_first_confirmed_t_s": 2.0,
                            "maneuver_max_nis": 42.0,
                        }
                    }
                }
            },
            thrust_hist={},
        )
        row = conn.execute(
            "SELECT event_id, time_s, sample_index, object_id, event_type, severity, source "
            "FROM events"
        ).fetchone()

    assert row == (
        "maneuver_detection_confirmed:chaser:target:2",
        2.0,
        2,
        "target",
        "maneuver_detection_confirmed",
        "warning",
        "knowledge_maneuver_detector",
    )


def test_relative_evidence_plot_recipes_group_by_pair_id() -> None:
    for recipe_id in ("relative_range", "relative_range_rate"):
        recipe = EVIDENCE_PLOT_RECIPES[recipe_id]
        assert recipe.group_column == "pair_id"
        assert "pair_id" in recipe.sql


def test_saved_review_query_source_tables_match_review_schema(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()
    workspace = ReviewWorkspace.open(tmp_path)
    available_tables = set(workspace.tables())
    single_run_queries = [
        "run_metadata",
        "objects",
        "artifacts",
        "passive_final_state",
        "rendezvous_metrics",
        "rendezvous_closest_approach",
        "relative_final_state",
        "burn_activity",
        "burn_events",
        "attitude_rates_first_last",
        "attitude_state_first_last",
    ]

    for query_name in single_run_queries:
        query = SAVED_REVIEW_QUERIES[query_name]
        assert set(query.source_tables).issubset(available_tables), query_name


def test_review_store_writes_object_propagation_metadata_for_sgp4(tmp_path: Path) -> None:
    raw = _review_store_config(tmp_path)
    raw["objects"]["chaser"]["enabled"] = False
    raw["objects"]["target"]["propagation_method"] = "general"
    raw["objects"]["target"]["general"] = {"model": "sgp4", "output_frame": "eci", "frame_transform": "teme_as_eci"}
    raw["objects"]["target"]["initial_state"] = {"tle": {"line1": ISS_LINE1, "line2": ISS_LINE2}}
    raw["simulator"]["initial_jd_utc"] = 2460310.5
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()

    db_path = Path(dict(result.summary.get("review_outputs", {}) or {})["sqlite"])
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT object_id, propagation_method, general_model, native_frame, output_frame, frame_transform
            FROM object_propagation
            """
        ).fetchone()

    assert row == ("target", "general", "sgp4", "teme", "eci", "teme_as_eci")


def test_review_store_writes_attitude_error_history_and_saved_query(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "examples/configs/public_attitude_hold_disturbance.yaml").read_text(encoding="utf-8"))
    raw["scenario_name"] = "attitude_error_review_smoke"
    raw["simulator"]["duration_s"] = 2.0
    raw["outputs"]["output_dir"] = str(tmp_path)
    raw["outputs"]["plots"] = {"enabled": False, "figure_ids": []}
    raw["outputs"]["animations"] = {"enabled": False, "types": []}
    raw["outputs"]["review"] = {"enabled": True, "detail": "standard"}

    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    workspace = ReviewWorkspace.open(result.summary["review_outputs"]["sqlite"])
    rows = workspace.query(SAVED_REVIEW_QUERIES["attitude_error_first_last"].sql).rows

    assert len(rows) == 2
    assert rows[0]["quat_error_angle_deg"] is not None
    assert rows[-1]["time_s"] == pytest.approx(2.0)
    with sqlite3.connect(result.summary["review_outputs"]["sqlite"]) as conn:
        desired = conn.execute(
            "SELECT desired_quat_w, desired_quat_x, desired_quat_y, desired_quat_z "
            "FROM attitude_error ORDER BY time_s LIMIT 1"
        ).fetchone()
    assert desired == pytest.approx((1.0, 0.0, 0.0, 0.0))


@pytest.mark.parametrize("times", [
    np.array([0., 1., 1., 2., 5.]),
    np.arange(12, dtype=float)[::2],
    np.array([0., 1., 2., 3., 4.]),
    np.array([3., 2., 1., 4.]),
    np.array([0., np.nan, 1.]),
    np.array([2.]),
    np.arange(5, dtype=np.float32),
])
def test_review_telemetry_sample_lookup_matches_first_argmin(times) -> None:
    lookup = review_store_module._telemetry_sample_lookup(times)
    # The final query makes several distinct sample times tie after rounding.
    for query in (-2., 0., 0.75, 1., 1.25, 1.5, 2.5, 3.75, 5., 6., 20., 1e30):
        assert lookup(query) == int(np.argmin(np.abs(times - query)))


def test_attitude_telemetry_matches_run_time_after_checkpoint_restore() -> None:
    truth = np.zeros((3, 14))
    truth[:, 6:10] = np.eye(4)[:3]
    evidence = {
        "snapshots": [{"checkpoint_time_ns": 102_000_000_000, "run_time_ns": 2_000_000_000}],
        "outputs": [{"telemetry": [{
            "generated_at": {"ticks": 101, "tick_period_ns": 1_000_000_000},
            "fields": [{"name": "attitude_error_rad", "value": 0.0}],
        }]}],
    }
    with sqlite3.connect(":memory:") as conn:
        _create_schema(conn)
        review_store_module._insert_attitude_error(
            conn, t_s=np.arange(3, dtype=float), truth_hist={"sat": truth},
            payload={"flight_software_evidence_by_object": {"sat": evidence}},
        )
        assert conn.execute(
            "SELECT sample_index, time_s, actual_quat_x, actual_quat_y FROM attitude_error"
        ).fetchall() == [(1, 1.0, 1.0, 0.0)]


def test_attitude_error_first_last_orders_by_time_with_sample_tiebreaker() -> None:
    with sqlite3.connect(":memory:") as connection:
        _create_schema(connection)
        connection.executemany(
            "INSERT INTO attitude_error VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (2, 2.0, "sat", 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 20.0, 20.0),
                (0, 0.0, "sat", 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (1, 1.0, "sat", 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 10.0, 10.0),
            ],
        )
        rows = connection.execute(SAVED_REVIEW_QUERIES["attitude_error_first_last"].sql).fetchall()

    assert [(row[1], row[2], row[3]) for row in rows] == [(0, 0.0, 0.0), (2, 2.0, 20.0)]


def test_review_store_writes_frame_provenance(tmp_path: Path) -> None:
    raw = _review_store_config(tmp_path)
    raw["simulator"]["frames"] = {"model": "simple_gmst"}
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()

    db_path = Path(dict(result.summary.get("review_outputs", {}) or {})["sqlite"])
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT scope, model, legacy_frame_model, time_scale_model,
                   polar_motion_applied, nutation_corrections_applied
            FROM frame_provenance
            """
        ).fetchone()

    assert row == ("scenario", "simple_gmst", "simple", "utc_only", 0, 0)
    assert result.payload["frame_provenance"]["model"] == "simple_gmst"


def test_review_store_writes_tle_initialization_metadata_for_special_propagation(tmp_path: Path) -> None:
    raw = _review_store_config(tmp_path)
    raw["objects"]["chaser"]["enabled"] = False
    raw["objects"]["target"]["initial_state"] = {"tle": {"line1": ISS_LINE1, "line2": ISS_LINE2}}
    raw["simulator"]["initial_jd_utc"] = 2460310.75
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()

    db_path = Path(dict(result.summary.get("review_outputs", {}) or {})["sqlite"])
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT object_id, source, initialization_model, initialization_propagator_name,
                   handoff_propagation_method, native_frame, output_frame, frame_transform,
                   tle_age_initialization_days
            FROM object_initialization
            """
        ).fetchone()

    assert row[:8] == (
        "target",
        "tle",
        "ogp",
        "OGP-SGP4",
        "special",
        "teme",
        "eci",
        "teme_to_eci_iau80",
    )
    assert row[8] == pytest.approx(0.25)


def test_review_store_records_canonical_eci_state_frame_for_sgp4(tmp_path: Path) -> None:
    raw = _review_store_config(tmp_path)
    raw["objects"]["chaser"]["enabled"] = False
    raw["objects"]["target"]["propagation_method"] = "general"
    raw["objects"]["target"]["general"] = {"model": "sgp4", "output_frame": "teme"}
    raw["objects"]["target"]["initial_state"] = {"tle": {"line1": ISS_LINE1, "line2": ISS_LINE2}}
    raw["simulator"]["initial_jd_utc"] = 2460310.5
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()

    assert result.payload["object_state_frames"]["target"] == "eci"
    db_path = Path(dict(result.summary.get("review_outputs", {}) or {})["sqlite"])
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT p.output_frame, p.frame_transform, f.state_frame
            FROM object_propagation p
            JOIN object_state_frame f USING (object_id)
            """
        ).fetchone()

    assert row == ("teme", "native", "eci")


def test_review_store_config_defaults_disabled_and_validates_detail(tmp_path: Path) -> None:
    cfg = scenario_config_from_dict(_review_store_config(tmp_path))

    assert cfg.outputs.review.enabled is True
    assert cfg.outputs.review.detail == "standard"
    assert cfg.outputs.review.strict is False

    raw = _review_store_config(tmp_path)
    raw["outputs"]["review"]["detail"] = "dense"
    with pytest.raises(ValueError, match="outputs.review.detail"):
        scenario_config_from_dict(raw)


def test_review_store_writes_mission_recovery_tables(tmp_path: Path) -> None:
    raw = _review_store_config(tmp_path)
    raw["objects"]["target"]["specs"]["isp_s"] = 220.0
    raw["analysis"] = {
        "mission_recovery": {
            "enabled": True,
            "object_id": "target",
            "goal": "orbit_shape",
            "element_tolerances": {"a_km": 1.0, "ecc": 0.01},
            "planner": {
                "enabled": True,
                "modes": ["min_delta_v", "min_time", "constrained"],
                "candidate_count": 4,
                "max_recovery_time_s": 7200.0,
                "max_recovery_delta_v_m_s": 20.0,
            },
        }
    }
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    db_path = Path(result.summary["review_outputs"]["sqlite"])

    with sqlite3.connect(db_path) as conn:
        summary_rows = conn.execute(
            "SELECT object_id, goal, method, recovery_delta_v_m_s FROM mission_recovery_summary"
        ).fetchall()
        element_rows = conn.execute(
            "SELECT state_label, a_km, ecc FROM mission_recovery_elements ORDER BY state_label"
        ).fetchall()
        metric_rows = conn.execute(
            "SELECT metric_name, units FROM metrics WHERE metric_name = 'recovery_delta_v_m_s'"
        ).fetchall()
        candidate_rows = conn.execute(
            "SELECT candidate_id, source, source_family, target_basis, feasible, verified "
            "FROM mission_recovery_candidates"
        ).fetchall()
        burn_rows = conn.execute(
            "SELECT candidate_id, burn_index, delta_v_m_s FROM mission_recovery_burns"
        ).fetchall()
        candidate_element_rows = conn.execute(
            "SELECT candidate_id, a_km, ecc FROM mission_recovery_candidate_elements"
        ).fetchall()

    assert len(summary_rows) == 1
    assert summary_rows[0][0] == "target"
    assert summary_rows[0][1] == "orbit_shape"
    assert summary_rows[0][2] in {"sim_state_inferred_intrack_impulse", "local_orbit_shape_velocity_match"}
    assert summary_rows[0][3] is not None
    assert [row[0] for row in element_rows] == ["final", "initial", "target"]
    assert metric_rows == [("recovery_delta_v_m_s", "m/s")]
    assert candidate_rows
    assert burn_rows
    assert candidate_element_rows
    assert all(row[2] == "analytic_reconstitution" for row in candidate_rows)
    assert all(row[3] == "initial_orbit" for row in candidate_rows)
    assert all(row[4] in (0, 1) for row in candidate_rows)
    assert all(row[5] in (0, 1) for row in candidate_rows)


@pytest.mark.parametrize("policy", ["pre_1_0_additive", "stable_1_x_additive"])
def test_review_workspace_reads_policy_metadata_without_rewriting(tmp_path: Path, policy: str) -> None:
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    db_path = review_dir / "run.sqlite"
    connection = sqlite3.connect(db_path)
    try:
        connection.execute("CREATE TABLE run_metadata (scenario_name TEXT, review_schema_version TEXT)")
        connection.execute("INSERT INTO run_metadata VALUES ('saved_run', '0.13')")
        connection.commit()
    finally:
        connection.close()
    schema_path = review_dir / "schema.json"
    schema_path.write_text(json.dumps({
        "schema_version": "0.13",
        "compatibility": {"policy": policy, "stable_tables": ["run_metadata"]},
    }), encoding="utf-8")
    original_bytes = {path: path.read_bytes() for path in (db_path, schema_path)}

    workspace = ReviewWorkspace.open(tmp_path)
    try:
        assert workspace.schema()["compatibility"]["policy"] == policy
        rows = workspace.query("SELECT scenario_name, review_schema_version FROM run_metadata").rows
        assert rows == [{"scenario_name": "saved_run", "review_schema_version": "0.13"}]
    finally:
        workspace.close()
    assert {path: path.read_bytes() for path in original_bytes} == original_bytes


def test_review_workspace_query_api_allows_safe_selects(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()

    workspace = ReviewWorkspace.open(tmp_path)
    top_level_workspace = TopLevelReviewWorkspace.open(tmp_path / "review" / "run.sqlite")

    assert workspace.db_path == tmp_path / "review" / "run.sqlite"
    assert top_level_workspace.output_dir == tmp_path
    assert "relative_state" in workspace.tables()
    assert "object_state" in workspace.schema()["columns"]
    assert workspace.saved_views() == []

    result = workspace.query(
        """
        -- safe review query
        SELECT time_s, range_km
        FROM relative_state
        WHERE deputy_id = ?
        ORDER BY time_s;
        """,
        ("chaser",),
        max_rows=2,
    )

    assert result.columns == ["time_s", "range_km"]
    assert result.row_count == 2
    assert result.truncated is True
    assert result.rows[0]["time_s"] == 0.0

    aggregate = workspace.query(
        "WITH ranges AS (SELECT range_km FROM relative_state) SELECT MIN(range_km) AS min_range FROM ranges"
    )
    assert 0.9 < float(aggregate.rows[0]["min_range"]) < 1.0


def test_review_workspace_rejects_unsafe_queries(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()
    workspace = ReviewWorkspace.open(tmp_path)

    unsafe_queries = [
        "",
        "DELETE FROM metrics",
        "DROP TABLE metrics",
        "PRAGMA table_info(metrics)",
        "SELECT 1; SELECT 2",
        "WITH selected AS (SELECT 1) DELETE FROM metrics",
    ]

    for sql in unsafe_queries:
        with pytest.raises(ReviewQueryError):
            workspace.query(sql)


def test_review_workspace_rejects_expensive_queries(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()
    workspace = ReviewWorkspace.open(tmp_path)

    with pytest.raises(ReviewQueryError, match="step budget"):
        workspace.query(
            "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt LIMIT 1000000) SELECT max(x) FROM cnt",
            max_vm_steps=1,
        )


def test_review_plot_creator_saves_styled_figure_with_provenance(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()
    workspace = ReviewWorkspace.open(tmp_path)
    result = workspace.query("SELECT time_s, range_km FROM relative_state ORDER BY time_s")

    assert numeric_columns(result) == ["time_s", "range_km"]

    artifact = save_review_plot(
        workspace,
        ReviewPlotSpec(
            sql="SELECT time_s, range_km FROM relative_state ORDER BY time_s",
            x_column="time_s",
            y_columns=["range_km"],
            plot_type="line",
            style_name="oel_light",
            title="Range Over Time",
            x_label="Time (s)",
            y_label="Range (km)",
            artifact_id="range_over_time",
        ),
    )

    assert artifact.path.is_file()
    assert artifact.relative_path == "review/figures/range_over_time.png"

    manifest = json.loads((tmp_path / "review" / "generated_artifacts.json").read_text(encoding="utf-8"))
    row = manifest["artifacts"][-1]
    assert row["artifact_id"] == "range_over_time"
    assert row["source"] == "oel_review_plot_api"
    assert row["plot_type"] == "line"
    assert row["style_name"] == "oel_light"
    assert row["x_column"] == "time_s"
    assert row["y_columns"] == ["range_km"]
    assert "FROM relative_state" in row["source_query"]
    output_index = (tmp_path / "index.md").read_text(encoding="utf-8")
    assert "OEL_REVIEW_GENERATED_ARTIFACTS_START" in output_index
    assert "[`review/figures/range_over_time.png`](review/figures/range_over_time.png)" in output_index


def test_evidence_plotter_api_creates_multi_series_recipe_and_custom_plots(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()
    workspace = ReviewWorkspace.open(tmp_path)
    plotter = EvidencePlotter(workspace)

    range_artifact = plotter.line(
        sql="SELECT time_s, range_km, range_rate_km_s FROM relative_state ORDER BY time_s",
        x="time_s",
        y=["range_km", "range_rate_km_s"],
        title="Range and rate",
        y_label="Value",
        artifact_id="api_range_and_rate",
        style="light",
    )

    assert range_artifact.relative_path == "review/figures/api_range_and_rate.png"
    assert range_artifact.path.is_file()

    recipe_artifact = plotter.relative_range_rate(artifact_id="api_range_rate_recipe")
    assert recipe_artifact.relative_path == "review/figures/api_range_rate_recipe.png"

    manifest = json.loads((tmp_path / "review" / "generated_artifacts.json").read_text(encoding="utf-8"))
    assert manifest["artifacts"][-2]["source"] == "oel_review_plot_api"
    assert manifest["artifacts"][-2]["style_name"] == "oel_light"
    assert manifest["artifacts"][-2]["y_columns"] == ["range_km", "range_rate_km_s"]
    assert manifest["artifacts"][-1]["extra"]["recipe_id"] == "relative_range_rate"


def test_review_plotter_creates_professional_rectangular_ric_recipe(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()

    artifact = EvidencePlotter(tmp_path).relative_position_ric_2d(style="light")

    assert artifact.path.is_file()
    assert artifact.spec.renderer_id == "ric_rectangular_2d"
    assert artifact.qa["automated_status"] == "passed"
    assert artifact.qa["visual_qa_status"] == "pending_agent_review"
    assert artifact.qa["presentation_quality"]["policy_id"] == "oel.agent_strict"
    assert artifact.qa["presentation_quality"]["policy_version"] == 1
    manifest = json.loads((tmp_path / "review" / "generated_artifacts.json").read_text(encoding="utf-8"))
    row = manifest["artifacts"][-1]
    assert row["extra"] == {"source": "oel_review_plot_api", "recipe_id": "relative_position_ric_2d", "recipe_version": 1}
    assert row["renderer_id"] == "ric_rectangular_2d"
    assert len(row["query_sha256"]) == 64
    assert row["qa"]["automated_status"] == "passed"
    assert row["qa"]["presentation_quality"]["numeric_formatting"]


def test_typed_review_plot_plan_is_content_bound_before_render(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()
    arguments = {
        "sql": "SELECT time_s, range_km FROM relative_state ORDER BY time_s",
        "x_column": "time_s",
        "y_columns": ["range_km"],
        "plot_type": "line",
        "artifact_id": "typed_range",
        "style": "oel_light",
        "format": "png",
    }
    spec = plot_spec_from_mapping(arguments, source="test_typed_review_plot_v2")
    plan = plan_review_plot(tmp_path, spec)

    assert plan["status"] == "planned"
    assert plan["render_authorized"] is False
    assert plan["columns"] == ["time_s", "range_km"]
    artifact = render_review_plot(
        tmp_path,
        spec,
        plot_plan_id=plan["plot_plan_id"],
        path=tmp_path / "review" / "figures" / "typed_range.png",
    )
    assert artifact.path.is_file()
    assert artifact.qa["automated_status"] == "passed"
    assert artifact.qa["presentation_quality"]["automated_status"] == "passed"

    changed = plot_spec_from_mapping({**arguments, "title": "Changed"}, source="test_typed_review_plot_v2")
    with pytest.raises(ValueError, match="stale or does not match"):
        render_review_plot(
            tmp_path,
            changed,
            plot_plan_id=plan["plot_plan_id"],
            path=tmp_path / "review" / "figures" / "changed.png",
        )


def test_capsule_only_plot_plan_and_evidence_manifest_use_logical_identity(tmp_path: Path) -> None:
    result = SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()
    database = tmp_path / "review" / "run.sqlite"
    create_evidence_capsule(database, remove_original=True)
    spec = plot_spec_from_mapping(
        {
            "sql": "SELECT time_s, range_km FROM relative_state ORDER BY time_s",
            "x_column": "time_s",
            "y_columns": ["range_km"],
            "plot_type": "line",
            "artifact_id": "capsule_range",
        },
        source="test_capsule_plot",
    )

    first = plan_review_plot(tmp_path, spec)
    second = plan_review_plot(tmp_path, spec)
    assert first["plot_plan_id"] == second["plot_plan_id"]
    artifact = render_review_plot(
        tmp_path,
        spec,
        plot_plan_id=first["plot_plan_id"],
        path=tmp_path / "review" / "figures" / "capsule_range.png",
    )
    assert artifact.path.is_file()
    generated = json.loads((tmp_path / "review" / "generated_artifacts.json").read_text(encoding="utf-8"))
    assert generated["artifacts"][-1]["review_store"]["relative_path"] == "review/run.sqlite"
    assert generated["artifacts"][-1]["review_store"]["storage"] == "sqlite_gzip_capsule"

    manifest = result.evidence_manifest()["review"]
    assert manifest["db_exists"] is False
    assert manifest["evidence_exists"] is True
    assert manifest["compressed_exists"] is True
    assert manifest["capsule_manifest_exists"] is True
    assert len(manifest["logical_sha256"]) == 64


@pytest.mark.parametrize("compressed", [False, True])
def test_failed_review_rerun_keeps_owned_evidence_until_success(tmp_path: Path, compressed: bool) -> None:
    cfg = _review_store_config(tmp_path)
    cfg["outputs"]["review"]["strict"] = False
    SimulationSession.from_config(SimulationConfig.from_dict(cfg)).run()
    directory = tmp_path / "review"
    db = directory / "run.sqlite"
    if compressed:
        create_evidence_capsule(db, remove_original=True)
        note = directory / "independent.txt"
        note.write_text("other evidence")
        create_evidence_capsule(note, remove_original=True)
    before = {p: p.read_bytes() for p in directory.iterdir() if p.is_file()}
    cfg["scenario_name"] = "second"
    obstruction = directory / "schema.json.tmp"
    obstruction.mkdir()
    failed = SimulationSession.from_config(SimulationConfig.from_dict(cfg)).run()
    assert failed.summary["review_store_status"].startswith("failed:")
    assert "review_outputs" not in failed.summary
    with pytest.raises(ReviewStoreNotFoundError):
        failed.review()
    review = failed.evidence_manifest()["review"]
    assert review["storage"] == "missing"
    assert review["logical_sha256"] is None
    assert not any(value for key, value in review.items() if key.endswith("_exists"))
    assert {p: p.read_bytes() for p in directory.iterdir() if p.is_file()} == before
    with ReviewWorkspace.open(tmp_path) as workspace:
        assert workspace.query("SELECT scenario_name FROM run_metadata").rows == [
            {"scenario_name": "review_store_smoke"}
        ]
    obstruction.rmdir()
    successful = SimulationSession.from_config(SimulationConfig.from_dict(cfg)).run()
    assert successful.summary["review_store_status"] == "complete"
    with successful.review() as workspace:
        assert workspace.query("SELECT scenario_name FROM run_metadata").rows == [{"scenario_name": "second"}]
    with pytest.raises(ReviewStoreNotFoundError):
        failed.review()
    assert failed.evidence_manifest()["review"]["evidence_exists"] is False
    assert not (directory / "run.sqlite.gz").exists()
    if compressed:
        manifest = json.loads((directory / "evidence_capsule.json").read_text())
        assert [entry["logical_path"] for entry in manifest["artifacts"]] == ["independent.txt"]
        assert (directory / "independent.txt.gz").read_bytes() == before[directory / "independent.txt.gz"]


def test_result_distinguishes_missing_review_from_legacy_summary(tmp_path: Path):
    from sim import SimulationResult

    config = SimulationConfig.from_dict(_review_store_config(tmp_path))
    directory = tmp_path / "review"
    directory.mkdir()
    with sqlite3.connect(directory / "run.sqlite") as conn:
        _create_schema(conn)
    missing = SimulationResult(config=config, payload={"summary": {"review_store_status": "missing"}})
    assert missing.evidence_manifest()["review"]["evidence_exists"] is False
    with pytest.raises(ReviewStoreNotFoundError):
        missing.review()
    for summary in ({}, {"review_store_status": "available"}):
        result = SimulationResult(config=config, payload={"summary": summary})
        assert result.evidence_manifest()["review"]["evidence_exists"] is True
        with result.review() as workspace:
            assert "run_metadata" in workspace.tables()


def test_rerun_without_review_retires_only_the_prior_owned_review_capsule(tmp_path: Path) -> None:
    from sim.review.workspace import ReviewStoreNotFoundError

    cfg = _review_store_config(tmp_path)
    SimulationSession.from_config(SimulationConfig.from_dict(cfg)).run()
    review_dir = tmp_path / "review"
    database = review_dir / "run.sqlite"
    create_evidence_capsule(database, remove_original=True)
    note = review_dir / "independent.txt"
    note.write_text("separately archived evidence")
    create_evidence_capsule(note, remove_original=True)

    cfg["scenario_name"] = "rerun_without_review"
    cfg["outputs"]["review"]["enabled"] = False
    result = SimulationSession.from_config(SimulationConfig.from_dict(cfg)).run()

    assert result.summary["scenario_name"] == "rerun_without_review"
    with pytest.raises(ReviewStoreNotFoundError):
        ReviewWorkspace.open(tmp_path)
    assert not (review_dir / "run.sqlite.gz").exists()
    manifest = json.loads((review_dir / "evidence_capsule.json").read_text())
    assert [entry["logical_path"] for entry in manifest["artifacts"]] == ["independent.txt"]
    assert (review_dir / "independent.txt.gz").is_file()


def test_evidence_plotter_histogram_heatmap_and_helpful_errors(tmp_path: Path) -> None:
    review_dir = tmp_path / "review"
    review_dir.mkdir(parents=True)
    with sqlite3.connect(review_dir / "run.sqlite") as conn:
        conn.execute(
            "CREATE TABLE sample_grid (region TEXT, bucket TEXT, value REAL, label TEXT)"
        )
        conn.executemany(
            "INSERT INTO sample_grid VALUES (?, ?, ?, ?)",
            [
                ("A", "early", 1.0, "one"),
                ("A", "late", 2.0, "two"),
                ("B", "early", 3.0, "three"),
                ("B", "late", 4.0, "four"),
                ("C", "invalid", float("inf"), "infinite"),
            ],
        )

    plotter = EvidencePlotter(tmp_path)
    hist = plotter.histogram(
        sql="SELECT value FROM sample_grid",
        y="value",
        artifact_id="api_value_hist",
    )
    heatmap = plotter.heatmap(
        sql="SELECT bucket, region, value FROM sample_grid ORDER BY region, bucket",
        x="bucket",
        y="region",
        value="value",
        artifact_id="api_value_heatmap",
    )

    assert hist.path.is_file()
    assert heatmap.path.is_file()
    with pytest.raises(ValueError, match="Available columns"):
        plotter.line(sql="SELECT value FROM sample_grid", x="time_s", y="value")
    with pytest.raises(ValueError, match="Numeric columns"):
        plotter.line(sql="SELECT bucket, label FROM sample_grid", x="bucket", y="label")


def test_review_plot_preview_can_skip_provenance_manifest(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()
    workspace = ReviewWorkspace.open(tmp_path)
    preview_path = tmp_path / "preview.png"

    artifact = save_review_plot(
        workspace,
        ReviewPlotSpec(
            sql="SELECT time_s, range_km FROM relative_state ORDER BY time_s",
            x_column="time_s",
            y_columns=["range_km"],
            plot_type="scatter",
            style_name="oel_dark",
        ),
        path=preview_path,
        record=False,
    )

    assert artifact.path == preview_path
    assert preview_path.is_file()
    assert not (tmp_path / "review" / "generated_artifacts.json").exists()


def test_review_cli_queries_output_folder(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.review",
            str(tmp_path),
            "--query",
            "SELECT scenario_name FROM run_metadata",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["rows"][0]["scenario_name"] == "review_store_smoke"

    unsafe = subprocess.run(
        [sys.executable, "-m", "sim.review", str(tmp_path), "--query", "DELETE FROM metrics"],
        text=True,
        capture_output=True,
        check=False,
    )

    assert unsafe.returncode == 2
    assert "must start with SELECT or WITH" in unsafe.stderr


def test_review_cli_json_represents_blob_metadata_without_exposing_content(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()
    database = tmp_path / "review" / "run.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE opaque_test (payload BLOB)")
        connection.execute("INSERT INTO opaque_test VALUES (?)", (b"opaque-review-payload",))

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.review",
            str(tmp_path),
            "--query",
            "SELECT payload FROM opaque_test",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)["rows"][0]["payload"]
    assert payload == {
        "type": "sqlite_blob",
        "byte_count": 21,
        "sha256": hashlib.sha256(b"opaque-review-payload").hexdigest(),
    }


def test_review_plot_cli_dry_run_and_creates_artifact(tmp_path: Path) -> None:
    SimulationSession.from_config(SimulationConfig.from_dict(_review_store_config(tmp_path))).run()

    dry_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.review.plot",
            str(tmp_path),
            "--sql",
            "SELECT time_s, range_km FROM relative_state ORDER BY time_s",
            "--x",
            "time_s",
            "--y",
            "range_km",
            "--title",
            "CLI range",
            "--artifact-id",
            "cli_range",
            "--dry-run",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert dry_run.returncode == 0, dry_run.stderr
    dry_payload = json.loads(dry_run.stdout)
    assert dry_payload["spec"]["artifact_id"] == "cli_range"
    assert dry_payload["row_count"] == 3
    assert not (tmp_path / "review" / "figures" / "cli_range.png").exists()

    created = subprocess.run(
        [
            sys.executable,
            "-m",
            "sim.review",
            "plot",
            str(tmp_path),
            "--recipe",
            "relative_range",
            "--artifact-id",
            "cli_recipe_range",
            "--style",
            "light",
            "--json",
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert created.returncode == 0, created.stderr
    payload = json.loads(created.stdout)
    assert payload["relative_path"] == "review/figures/cli_recipe_range.png"
    assert Path(payload["path"]).is_file()
    manifest = json.loads((tmp_path / "review" / "generated_artifacts.json").read_text(encoding="utf-8"))
    row = manifest["artifacts"][-1]
    assert row["source"] == "oel_review_plot_cli"
    assert row["extra"]["recipe_id"] == "relative_range"


def test_workflow_review_manifest_writes_queryable_tables_and_cli_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OEL_GENERATED_UTC", raising=False)
    (tmp_path / "controller_bench_summary.json").write_text("{}\n", encoding="utf-8")
    outputs = write_workflow_review(
        output_dir=tmp_path,
        workflow_type="controller_bench",
        title="Demo Bench",
        scenario_name="demo_bench",
        status="complete",
        summary={"run_count": 2, "passed_runs": 1},
        artifacts={"summary_json": str(tmp_path / "controller_bench_summary.json")},
        recommended_queries=[
            {
                "name": "controller_bench_runs",
                "description": "Run rows.",
                "sql": "SELECT variant_name, case_name, passed FROM bench_runs",
            }
        ],
        recommended_review_order=["Query bench_runs."],
        source_config="bench.yaml",
        tables={
            "bench_runs": [
                {"variant_name": "a", "case_name": "nominal", "passed": True, "failure_count": 0},
                {"variant_name": "b", "case_name": "nominal", "passed": False, "failure_count": 1},
            ]
        },
    )

    assert Path(outputs["workflow_manifest_json"]).is_file()
    assert Path(outputs["sqlite"]).is_file()
    manifest = load_workflow_manifest(tmp_path)
    assert manifest["workflow_type"] == "controller_bench"
    assert manifest["generated_utc"] == ""

    workspace = ReviewWorkspace.open(tmp_path)
    assert "bench_runs" in workspace.tables()
    query = workspace.query("SELECT variant_name, passed FROM bench_runs ORDER BY variant_name")
    assert query.rows == [{"variant_name": "a", "passed": 1}, {"variant_name": "b", "passed": 0}]

    proc = subprocess.run(
        [sys.executable, "-m", "sim.review", str(tmp_path), "--manifest"],
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert "workflow_type: controller_bench" in proc.stdout


def test_workflow_repeated_sparse_columns_keep_order_affinity_and_values(tmp_path: Path) -> None:
    rows = [
        {"Station ID": "alpha", "1st sample": None},
        {"late value": True, "Station ID": "beta"},
        {"1st sample": 1.25, "Station ID": "gamma", "late value": False},
        {"late value": None, "1st sample": -0.5},
    ]
    outputs = write_workflow_review(
        output_dir=tmp_path, workflow_type="validation", tables={"Sample rows": rows},
    )
    schema = json.loads(Path(outputs["schema_json"]).read_text(encoding="utf-8"))
    assert [(c["name"], c["type"]) for c in schema["columns"]["sample_rows"]] == [
        ("station_id", "TEXT"), ("t_1st_sample", "REAL"), ("late_value", "INTEGER"),
    ]
    with ReviewWorkspace.open(tmp_path) as workspace:
        result = workspace.query("SELECT * FROM sample_rows ORDER BY rowid")
    assert [tuple(row.values()) for row in result.rows] == [
        ("alpha", None, None), ("beta", None, 1), ("gamma", 1.25, 0), (None, -0.5, None),
    ]


def test_workflow_rejects_distinct_sparse_columns_with_the_same_sql_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="row 1 has colliding columns"):
        write_workflow_review(
            output_dir=tmp_path, workflow_type="validation",
            tables={"samples": [{"face +x": 10.0}, {"face -x": 20.0}]},
        )
    assert not (tmp_path / "review" / "run.sqlite").exists()


def test_workflow_review_manifest_removes_stale_store_when_tables_are_absent(tmp_path: Path) -> None:
    write_workflow_review(
        output_dir=tmp_path,
        workflow_type="validation",
        tables={
            "validation_benchmarks": [
                {
                    "benchmark_name": "old",
                    "kind": "smoke",
                    "passed": True,
                    "duration_s": 1.0,
                    "output_dir": "old",
                }
            ]
        },
        recommended_queries=[{"name": "old", "sql": "SELECT benchmark_name FROM validation_benchmarks"}],
    )

    (tmp_path / "summary.json").write_text("{}\n", encoding="utf-8")
    outputs = write_workflow_review(
        output_dir=tmp_path,
        workflow_type="validation",
        artifacts={"summary_json": str(tmp_path / "summary.json")},
        tables={},
        recommended_queries=[],
    )
    manifest = load_workflow_manifest(tmp_path)

    assert "sqlite" not in outputs
    assert manifest["sqlite"] == ""
    assert manifest["schema_json"] == ""
    assert manifest["saved_views_json"] == ""
    assert not (tmp_path / "review" / "run.sqlite").exists()
    assert not (tmp_path / "review" / "schema.json").exists()
    assert not (tmp_path / "review" / "saved_views.json").exists()
    with pytest.raises(ReviewStoreNotFoundError):
        ReviewWorkspace.open(tmp_path)


def test_quickstart_config_can_emit_review_store_tables(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "configs" / "quickstart_5min.yaml").read_text(encoding="utf-8"))
    outdir = tmp_path / "quickstart_review"
    config["outputs"]["output_dir"] = str(outdir)
    config["outputs"]["stats"]["print_summary"] = False
    config["simulator"]["duration_s"] = 5.0
    config["outputs"].setdefault("review", {})
    config["outputs"]["review"] = {"enabled": True, "detail": "standard"}

    cfg_path = tmp_path / "quickstart_review.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    run_simulation_config_file(cfg_path)

    summary = json.loads((outdir / "master_run_summary.json").read_text(encoding="utf-8"))
    db_path = outdir / "review" / "run.sqlite"
    assert db_path.is_file()
    assert Path(summary["review_outputs"]["sqlite"]) == db_path

    counts = _review_table_counts(db_path)
    assert counts["time_samples"] == summary["samples"]
    assert counts["objects"] == 2
    assert counts["object_state"] == summary["samples"] * 2
    assert counts["relative_state"] == summary["samples"]
    assert counts["thrust"] == summary["samples"] * 2
    assert counts["metrics"] >= 4
    assert counts["artifacts"] >= 1
    with sqlite3.connect(db_path) as conn:
        artifact_paths = [row[0] for row in conn.execute("SELECT path FROM artifacts ORDER BY artifact_id")]
        config_path = conn.execute("SELECT config_path FROM run_metadata").fetchone()[0]
    assert {
        "index.md",
        "master_run_summary.json",
        "review/run.sqlite",
        "review/schema.json",
    }.issubset(set(artifact_paths))
    assert config_path == str(cfg_path.resolve())


def test_plotting_config_review_store_indexes_plot_artifacts(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "configs" / "plotting_rendezvous_demo.yaml").read_text(encoding="utf-8"))
    outdir = tmp_path / "plotting_review"
    config["outputs"]["output_dir"] = str(outdir)
    config["outputs"]["stats"]["print_summary"] = False
    config["simulator"]["duration_s"] = 5.0
    config["outputs"]["plots"]["enabled"] = True
    config["outputs"]["plots"]["preset"] = []
    config["outputs"]["plots"]["figure_ids"] = ["relative_range"]
    config["outputs"]["animations"]["enabled"] = False
    config["outputs"].setdefault("review", {})
    config["outputs"]["review"] = {"enabled": True, "detail": "standard"}

    cfg_path = tmp_path / "plotting_review.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    run_simulation_config_file(cfg_path)

    summary = json.loads((outdir / "master_run_summary.json").read_text(encoding="utf-8"))
    db_path = outdir / "review" / "run.sqlite"
    assert db_path.is_file()
    assert (outdir / "relative_ranges.png").is_file()
    assert "relative_ranges" in dict(summary.get("plot_outputs", {}) or {})

    with sqlite3.connect(db_path) as conn:
        scenario_name = conn.execute("SELECT scenario_name FROM run_metadata").fetchone()[0]
        artifact_rows = conn.execute(
            "SELECT artifact_id, artifact_type, path FROM artifacts ORDER BY artifact_id"
        ).fetchall()
        relative_rows = conn.execute("SELECT COUNT(*) FROM relative_state").fetchone()[0]
        ground_access_rows = conn.execute("SELECT COUNT(*) FROM ground_access").fetchone()[0]

    assert scenario_name == "plotting_rendezvous_demo"
    assert relative_rows == int(summary["samples"])
    assert ground_access_rows > 0
    assert ("plots:relative_ranges", "plots", "relative_ranges.png") in artifact_rows


def test_ground_access_windows_distinguish_sample_span_and_credited_duration() -> None:
    payload = {
        "ground_station_access": {
            "station-a": {
                "targets": {
                    "sat-a": {
                        "access": [False, True, True, False],
                        "line_of_sight": [False, True, True, True],
                        "range_km": [1200.0, 900.0, 800.0, 1000.0],
                        "elevation_deg": [0.0, 30.0, 40.0, 10.0],
                        "reason": ["below_horizon", "available", "available", "below_mask"],
                    }
                }
            }
        }
    }
    with sqlite3.connect(":memory:") as connection:
        _create_schema(connection)
        _insert_ground_access(connection, t_s=np.array([0.0, 10.0, 20.0, 30.0]), payload=payload)
        row = connection.execute(
            "SELECT start_s, end_s, duration_s, last_access_sample_s, first_no_access_sample_s, "
            "sample_span_s, credited_duration_s, refinement_status FROM ground_access_windows"
        ).fetchone()

    assert row[:-1] == pytest.approx((10.0, 20.0, 20.0, 20.0, 30.0, 10.0, 20.0))
    assert row[-1] == "sampled_no_interpolation"


def test_auto_plot_reuses_its_bounded_query_result(tmp_path: Path, monkeypatch) -> None:
    calls: list[str] = []

    class FakeWorkspace:
        output_dir = tmp_path

        def query(self, sql: str, *, max_rows: int) -> ReviewQueryResult:
            calls.append(sql)
            assert max_rows == 5000
            return ReviewQueryResult(
                columns=["time_s", "range_km"],
                rows=[{"time_s": 0.0, "range_km": 1.0}],
                row_count=1,
            )

    captured: dict[str, object] = {}

    def capture(workspace, spec, *, result, path=None, record=True):
        captured["result"] = result
        captured["path"] = path
        return "plot"

    monkeypatch.setattr(review_plotting_module, "_save_review_plot_from_result", capture)
    plotter = EvidencePlotter.__new__(EvidencePlotter)
    plotter.workspace = FakeWorkspace()

    assert plotter.auto(sql="SELECT time_s, range_km FROM relative_state") == "plot"
    assert calls == ["SELECT time_s, range_km FROM relative_state"]
    assert captured["result"].row_count == 1


def _review_table_counts(db_path: Path) -> dict[str, int]:
    tables = [
        "run_metadata",
        "objects",
        "time_samples",
        "object_state",
        "relative_state",
        "thrust",
        "ground_access",
        "events",
        "metrics",
        "artifacts",
    ]
    with sqlite3.connect(db_path) as conn:
        return {table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]) for table in tables}


@pytest.fixture
def column_integrity_workspace(tmp_path: Path):
    review_dir = tmp_path / "review"
    review_dir.mkdir()
    with sqlite3.connect(review_dir / "run.sqlite") as conn:
        conn.execute("CREATE TABLE evidence (value REAL)")
        conn.execute("INSERT INTO evidence VALUES (2.0)")
    with ReviewWorkspace.open(tmp_path) as opened:
        yield opened


def test_case_distinct_aliases_preserve_their_own_values(column_integrity_workspace):
    result = column_integrity_workspace.query("SELECT value AS Range, value * 3 AS range FROM evidence")
    assert result.columns == ["Range", "range"]
    assert result.rows == [{"Range": 2.0, "range": 6.0}]


@pytest.mark.parametrize("where", ["", " WHERE 0"])
def test_duplicate_names_require_explicit_unique_aliases(column_integrity_workspace, where):
    with pytest.raises(ReviewQueryError, match="unique.*aliases"):
        column_integrity_workspace.query("SELECT a.value, b.value FROM evidence a JOIN evidence b" + where)


def test_review_line_keeps_gaps_for_nonfinite_measurements_and_abscissas() -> None:
    from matplotlib import pyplot as plt
    from matplotlib.path import Path as FigurePath

    figure, axis = plt.subplots()
    try:
        review_plotting_module._draw_series(
            axis,
            [{"t": 0.0, "y": 0.0}, {"t": 1.0, "y": float("inf")},
             {"t": 2.0, "y": 2.0}, {"t": 3.0, "y": 3.0},
             {"t": float("inf"), "y": 4.0}, {"t": 5.0, "y": 5.0}],
            "t", "y", "line",
        )
        codes = [code for _, code in axis.lines[0].get_path().iter_segments()]
        assert codes.count(FigurePath.MOVETO) == 3
        assert codes.count(FigurePath.LINETO) == 1
    finally:
        plt.close(figure)
