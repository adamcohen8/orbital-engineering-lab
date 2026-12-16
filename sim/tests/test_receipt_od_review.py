"""Tests for the standalone OD review receipt writer."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sim.receipts import od_covariance, od_laser
from sim.receipts.od_review import OD_REVIEW_SCHEMA, write_review
from sim.review.queries import get_saved_review_query
from sim.review.workspace import ReviewWorkspace


def _manifest() -> dict:
    return {
        "study_id": "synthetic-gnss-001",
        "sources": [
            {
                "source_id": "synthetic-observations",
                "role": "observations",
                "kind": "synthetic_gnss",
                "format": "oel_observation_packet",
                "bytes": 1234,
                "sha256": "a" * 64,
            },
            {
                "source_id": "earth-force-model-v1",
                "role": "dynamics",
                "kind": "onp_two_body",
                "format": "logical_model",
                "sha256": "b" * 64,
            },
        ],
    }


def _results() -> dict:
    return {
        "status": "complete_with_caveats",
        "quality_gates": {"holdout_available": True, "covariance_psd": True},
        "observations": {
            "fit": [
                {
                    "observation_id": "obs-001",
                    "object_id": "sat-1",
                    "time_s": 0.0,
                    "measurement_type": "range",
                    "observed": 7000.2,
                    "units": "km",
                    "accepted": True,
                }
            ],
            "holdout": [
                {
                    "observation_id": "obs-002",
                    "object_id": "sat-1",
                    "time_s": 60.0,
                    "measurement_type": "range",
                    "observed": 7000.3,
                    "units": "km",
                    "accepted": False,
                }
            ],
        },
        "arcs": [{"arc_id": "arc-1", "object_id": "sat-1", "start_time_s": 0.0, "end_time_s": 60.0}],
        "solutions": [
            {
                "solution_id": "sol-1",
                "object_id": "sat-1",
                "method": "batch_least_squares",
                "state": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
                "frame": "EME2000",
                "epoch": "2026-01-01T00:00:00Z",
                "covariance_id": "cov-1",
                "fit_count": 1,
                "holdout_count": 1,
            }
        ],
        "parameters": [{"solution_id": "sol-1", "name": "cd", "value": 0.0, "units": "1"}],
        "residuals": [
            {
                "residual_id": "res-1",
                "observation_id": "obs-001",
                "solution_id": "sol-1",
                "time_s": 0.0,
                "component": "range",
                "residual": 0.2,
                "normalized_residual": 0.4,
                "units": "km",
            }
        ],
        "covariance": [
            {
                "covariance_id": "cov-1",
                "solution_id": "sol-1",
                "dimension": 6,
                "ordering": ["x", "y", "z", "vx", "vy", "vz"],
                "matrix": [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)],
                "units": "km^2,km^2/s,km^2/s^2",
                "positive_semidefinite": True,
            }
        ],
        "forecasts": [
            {
                "forecast_id": "fc-1",
                "solution_id": "sol-1",
                "object_id": "sat-1",
                "horizon_s": 3600.0,
                "state": [6990.0, 100.0, 0.0, -0.1, 7.5, 0.0],
                "covariance_id": "cov-1",
                "reference_id": "truth-1",
            }
        ],
        "decisions": [
            {
                "decision_id": "dec-1",
                "observation_id": "obs-002",
                "decision": "withheld",
                "accepted": False,
                "reason": "holdout",
            }
        ],
        "omissions": [
            {"omission_id": "omit-1", "source_id": "synthetic-observations", "reason": "none", "kind": "none"}
        ],
    }


def test_write_review_publishes_stable_queryable_od_store(tmp_path: Path) -> None:
    output = tmp_path / "od"
    assert write_review(output, "gnss_batch", _results(), _manifest()) is None
    review = output / "review"
    assert (review / "run.sqlite").is_file()
    assert (review / "schema.json").is_file()
    assert (review / "workflow_manifest.json").is_file()
    assert (review / "saved_views.json").is_file()

    with sqlite3.connect(review / "run.sqlite") as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert {
            "workflow_metadata",
            "od_manifest",
            "od_result_metadata",
            "od_sources",
            "od_observations",
            "od_solutions",
            "od_residuals",
            "od_covariance",
            "od_forecasts",
            "od_decisions",
            "od_omissions",
        } <= tables
        assert connection.execute("SELECT COUNT(*) FROM od_observations").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM od_sources").fetchone()[0] == 2
        residual = connection.execute(
            "SELECT observation_id, residual, normalized_residual FROM od_residuals"
        ).fetchone()
        assert residual == ("obs-001", 0.2, 0.4)
        metadata = connection.execute("SELECT schema, method, status FROM workflow_metadata").fetchone()
        assert metadata == (OD_REVIEW_SCHEMA, "gnss_batch", "complete_with_caveats")

    with ReviewWorkspace.open(output, protected=False) as workspace:
        query = workspace.query(
            "SELECT observation_id, partition, accepted FROM od_observations ORDER BY row_index",
            max_rows=10,
        )
        assert query.rows == [
            {"observation_id": "obs-001", "partition": "fit", "accepted": 1},
            {"observation_id": "obs-002", "partition": "holdout", "accepted": 0},
        ]
        saved = get_saved_review_query("od_covariance", workspace=workspace)
        assert saved is not None
        covariance_query = workspace.query(saved.sql, max_rows=10)
        assert covariance_query.row_count == 1

    schema = json.loads((review / "schema.json").read_text(encoding="utf-8"))
    workflow = json.loads((review / "workflow_manifest.json").read_text(encoding="utf-8"))
    assert schema["od_review_schema"] == OD_REVIEW_SCHEMA
    assert workflow["sections"]["covariance"] == {"present": True, "row_count": 1, "table": "od_covariance"}
    assert workflow["sources"][0]["source_id"] == "synthetic-observations"
    assert "/" not in json.dumps(workflow["sources"], sort_keys=True)


def test_write_review_never_overwrites_a_prior_review_db(tmp_path: Path) -> None:
    output = tmp_path / "od"
    write_review(output, "gnss_batch", _results(), _manifest())
    before = (output / "review" / "run.sqlite").read_bytes()
    with pytest.raises(FileExistsError):
        write_review(output, "gnss_batch", _results(), _manifest())
    assert (output / "review" / "run.sqlite").read_bytes() == before


def test_adapter_envelope_normalization_retains_direct_solver_evidence(tmp_path: Path) -> None:
    output = tmp_path / "adapter"
    results = {
        "schema_version": "oel.receipt.od_batch.v1",
        "method": "onp_batch",
        "status": "complete",
        "observations": [
            {
                "sample_id": "sample-0",
                "source_index": 0,
                "partition": "fit",
                "time": 0.0,
                "disposition": "used_for_fit",
            },
            {
                "sample_id": "sample-1",
                "source_index": 1,
                "partition": "holdout",
                "time": 60.0,
                "disposition": "scored_holdout",
            },
        ],
        "parameters": {
            "names": ["x_km", "vy_km_s"],
            "values": [7000.0, 7.5],
            "units": ["km", "km/s"],
        },
        "covariance": [[1.0, 0.0], [0.0, 2.0]],
        "residuals": {"fit": [{"measurement_id": "sample-0", "residual": 0.1}]},
        "fit": {"metrics": {"weighted_rms": 0.1}},
        "holdout": {"metrics": {"weighted_rms": 0.2}},
        "direct_report": {
            "fitted_state_eci_km_s": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
            "state_covariance_eci_km_s": [[1.0, 0.0], [0.0, 1.0]],
            "solver": {"decision_records": [{"decision_id": "gate-0", "decision": "accepted"}]},
        },
    }
    manifest = {
        "sources": {
            "obs-packet": {"sha256": "c" * 64, "bytes": 44, "role": "observations"},
        }
    }
    write_review(output, "onp_batch", results, manifest)
    with sqlite3.connect(output / "review" / "run.sqlite") as connection:
        assert connection.execute("SELECT COUNT(*) FROM od_observations").fetchone()[0] == 2
        assert connection.execute("SELECT accepted FROM od_observations ORDER BY row_index").fetchall() == [(1,), (0,)]
        assert connection.execute("SELECT COUNT(*) FROM od_parameters").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM od_residuals").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM od_solutions").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM od_covariance").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM od_decisions").fetchone()[0] == 1


def test_sequential_phase_envelopes_become_common_od_rows(tmp_path: Path) -> None:
    results = {
        "status": "complete",
        "fit": {"records": [{"time_s": 0.0, "filtered_state": [1.0, 2.0], "innovation": 0.1}]},
        "holdout": {"records": [{"time_s": 60.0, "filtered_state": [1.1, 2.1], "innovation": 0.2}]},
        "covariance": {"fit": [{"time_s": 0.0, "filtered": [[1.0, 0.0], [0.0, 1.0]]}]},
        "solver_report": {"estimated_initial_state_ric": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    }
    write_review(tmp_path / "sequential", "sequential_ekf", results, _manifest())
    with sqlite3.connect(tmp_path / "sequential" / "review" / "run.sqlite") as connection:
        assert connection.execute("SELECT COUNT(*) FROM od_observations").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM od_residuals").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM od_forecasts").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM od_solutions").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM od_covariance").fetchone()[0] == 1


def test_covariance_adapter_records_and_diagnostic_blocks_are_normalized(tmp_path: Path) -> None:
    propagation = {
        "schema": "oel.od_covariance.v1",
        "method": "propagate",
        "status": "complete",
        "evidence": {
            "status": "formal_linearized_forecast",
            "frame": "ECI",
            "records": [
                {
                    "time_s": 0.0,
                    "state_eci_km_km_s": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
                    "covariance_eci_km_km_s": [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)],
                },
                {
                    "time_s": 60.0,
                    "state_eci_km_km_s": [6999.0, 1.0, 0.0, -0.1, 7.5, 0.0],
                    "covariance_eci_km_km_s": [[2.0 if i == j else 0.0 for j in range(6)] for i in range(6)],
                },
            ],
        },
    }
    diagnostics = {
        "schema": "oel.od_covariance_report.v1",
        "method": "diagnostics",
        "status": "complete",
        "evidence": {
            "innovations": [
                {
                    "arc_id": "arc-1",
                    "sample_ids": ["s-1", "s-2"],
                    "joint_covariance": [[1.0, 0.1], [0.1, 2.0]],
                    "joint_nis": 2.0,
                    "nis_per_dof": 1.0,
                }
            ],
            "growth": [{"horizon_s": 60.0, "position_rss_m": 2.0}],
        },
    }
    manifest = {"sources": {"packet": {"sha256": "f" * 64}}}
    write_review(tmp_path / "propagation", "propagate", propagation, manifest)
    write_review(tmp_path / "diagnostics", "diagnostics", diagnostics, manifest)

    with sqlite3.connect(tmp_path / "propagation" / "review" / "run.sqlite") as connection:
        assert connection.execute("SELECT COUNT(*) FROM od_covariance").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM od_forecasts").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM od_solutions").fetchone()[0] == 1

    with sqlite3.connect(tmp_path / "diagnostics" / "review" / "run.sqlite") as connection:
        assert connection.execute("SELECT COUNT(*) FROM od_covariance").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM od_residuals").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM od_forecasts").fetchone()[0] == 1


def test_native_covariance_adapter_result_writes_through_review_contract(tmp_path: Path) -> None:
    result = od_covariance.run(
        "propagate",
        {
            "epoch_utc": "2026-01-01T00:00:00",
            "duration_s": 60.0,
            "step_s": 10.0,
            "initial_state": [7000.0, 0.0, 0.0, 0.0, 7.54605329, 0.0],
            "parameter_names": ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"],
            "parameter_covariance": [[1.0e-8 if i == j else 0.0 for j in range(6)] for i in range(6)],
            "parameter_steps": [1.0e-3] * 3 + [1.0e-6] * 3,
            "times_s": [0.0, 60.0],
        },
        {},
        tmp_path / "native-solver",
    )
    write_review(
        tmp_path / "native-review",
        "propagate",
        result,
        {"sources": {"synthetic-state": {"sha256": "d" * 64, "role": "initial_state"}}},
    )
    with sqlite3.connect(tmp_path / "native-review" / "review" / "run.sqlite") as connection:
        assert connection.execute("SELECT COUNT(*) FROM od_covariance").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM od_forecasts").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM od_solutions").fetchone()[0] == 1
        covariance = connection.execute(
            "SELECT covariance_id, dimension, frame, ordering_json FROM od_covariance ORDER BY row_index"
        ).fetchall()
        assert [row[0] for row in covariance] == ["covariance:000000", "covariance:000001"]
        assert all(row[1:] == (6, "ECI", '["x_km","y_km","z_km","vx_km_s","vy_km_s","vz_km_s"]') for row in covariance)


def test_native_covariance_diagnostic_result_writes_through_review_contract(tmp_path: Path) -> None:
    packet = tmp_path / "diagnostics.json"
    packet.write_text(
        json.dumps(
            {
                "schema": "oel.od_covariance.v1",
                "object_id": "review-test",
                "innovations": [
                    {
                        "arc_id": "arc-0",
                        "day": "2026-01-01",
                        "horizon_s": 60.0,
                        "sample_ids": ["r", "v"],
                        "innovations": [0.1, -0.2],
                        "joint_covariance": [[1.0, 0.1], [0.1, 2.0]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    result = od_covariance.run("diagnostics", {}, {"packet": packet}, tmp_path / "diagnostic-solver")
    write_review(
        tmp_path / "diagnostic-review",
        "diagnostics",
        result,
        {"sources": {"diagnostic-packet": {"sha256": "e" * 64, "role": "covariance_diagnostics"}}},
    )
    with sqlite3.connect(tmp_path / "diagnostic-review" / "review" / "run.sqlite") as connection:
        # Keep the exact declared matrix and ordering alongside the scores.
        rows = connection.execute("SELECT ordering_json, matrix_json FROM od_covariance").fetchall()
        assert len(rows) == 1
        assert json.loads(rows[0][0]) == ["r", "v"]
        assert json.loads(rows[0][1]) == [[1.0, 0.1], [0.1, 2.0]]
        assert connection.execute("SELECT COUNT(*) FROM od_residuals").fetchone()[0] == 1


def test_laser_adapter_result_writes_through_the_same_review_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "arc.np2"
    source.write_text("synthetic", encoding="utf-8")

    def fake_tracking(_method, _settings, _sources, _output):
        return {
            "records": [{"filtered_covariance": [[1.0, 0.0], [0.0, 2.0]]}],
            "measurement_evidence": {
                "fit": [{"measurement_id": "fit-0", "innovation": 0.1}],
                "holdout": [{"measurement_id": "holdout-0", "innovation": 0.3}],
            },
            "holdout": [{"measurement_id": "holdout-0", "innovation": 0.3}],
        }

    monkeypatch.setattr(od_laser, "_run_tracking", fake_tracking)
    result = od_laser.run("radiometric", {}, {"radiometric": source}, tmp_path / "solver")
    write_review(
        tmp_path / "review",
        "radiometric",
        result,
        {"sources": {"radiometric": {"sha256": "e" * 64, "role": "observations"}}},
    )
    with sqlite3.connect(tmp_path / "review" / "review" / "run.sqlite") as connection:
        assert connection.execute("SELECT COUNT(*) FROM od_residuals").fetchone()[0] == 2
        assert connection.execute("SELECT COUNT(*) FROM od_forecasts").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM od_covariance").fetchone()[0] == 1


@pytest.mark.parametrize(
    "manifest",
    [
        {"sources": [{"source_id": "obs", "sha256": "not-a-digest"}]},
        {"sources": [{"source_id": "obs", "sha256": "a" * 64, "path": "inputs/obs.json"}]},
        {"sources": [{"source_id": "obs", "sha256": "a" * 64}, {"source_id": "obs", "sha256": "b" * 64}]},
        {"sources": [{"source_id": "obs", "sha256": "a" * 64}], "output_dir": "/tmp/unsafe"},
    ],
)
def test_manifest_requires_immutable_logical_sources_without_paths(tmp_path: Path, manifest: dict) -> None:
    with pytest.raises(ValueError):
        write_review(tmp_path / "od", "gnss_batch", _results(), manifest)
