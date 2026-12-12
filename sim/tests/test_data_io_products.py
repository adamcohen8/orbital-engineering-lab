from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from sim.ccsds import compare_cdm
from sim.conjunction import assess_conjunction
from sim.data_io.api import encode_data
from sim.data_io.common import json_bytes
from sim.data_io.contracts import DataIOError
from sim.data_io.navigation import parse_navigation
from sim.data_io.products import cdm_from_assessment

ROOT = Path(__file__).resolve().parents[2]


def test_completed_assessment_generates_cdm_without_another_propagation(tmp_path, monkeypatch):
    problem_path = ROOT / "examples/conjunction/synthetic_crossing.json"
    problem = json.loads(problem_path.read_text())
    evidence = assess_conjunction(problem, numeric_backend="python", probability_numeric_backend="python")
    path = tmp_path / "assessment.json"
    path.write_bytes(json_bytes(evidence))

    def forbidden(*args, **kwargs):
        raise AssertionError("An IO post-processor must not rerun propagation.")

    monkeypatch.setattr("sim.analysis.conjunction_workflow.propagate_history", forbidden)
    message = cdm_from_assessment(path, problem_path, initial_epoch="2024-01-01T00:00:00")
    for format in ("cdm-kvn", "cdm-xml"):
        raw, _ = encode_data(message, format=format)
        recovered = parse_navigation(raw.decode(), format=format)
        assert compare_cdm(message, recovered)["equivalent"]
    assert message.relative.miss_distance_m == pytest.approx(
        evidence["baseline"]["closest_approach"]["miss_distance_km"] * 1000
    )
    assert message.relative.collision_probability == evidence["baseline"]["probability"]["collision_probability"]
    evidence["problem_sha256"] = "0" * 64
    path.write_bytes(json_bytes(evidence))
    with pytest.raises(DataIOError, match="bound"):
        cdm_from_assessment(path, problem_path, initial_epoch="2024-01-01T00:00:00")


def test_opm_maneuvers_normalize_to_a_plan_and_roundtrip_without_execution(tmp_path):
    from sim.data_io.api import convert, read_data
    from sim.data_io.products import maneuver_plan_from_opm
    from sim.data_io.tabular import trajectory_document

    opm = next((ROOT / "sim/interchange/examples").glob("*.opm"))
    message = read_data(opm, format="opm-kvn")
    plan = maneuver_plan_from_opm(message)
    assert plan["execution_authorized"] is False
    for native, normalized in zip(message.maneuvers, plan["maneuvers"]):
        assert normalized["delta_v_m_s"][0] == float(native["MAN_DV_1"]) * 1000
    source_state = read_data(opm, format="opm-kvn")
    from sim.data_io.api import as_trajectory

    state = as_trajectory(source_state)
    path = tmp_path / "state.json"
    path.write_bytes(json_bytes(trajectory_document(state)))
    plan_path = tmp_path / "plan.json"
    plan_path.write_bytes(json_bytes(plan))
    target = tmp_path / "planned.opm"
    result = convert(
        plan_path,
        target,
        input_format="maneuver-plan-json",
        output_format="opm-kvn",
        options={"reference_trajectory": str(path), "reference_format": "trajectory-json", "sample_index": 0},
    )
    recovered = read_data(target, format="opm-kvn")
    assert len(recovered.maneuvers) == len(message.maneuvers)
    assert result["simulation_executed"] is False


def test_historical_review_impulses_become_a_new_opm(tmp_path):
    import sqlite3

    from sim.data_io.products import opm_from_review_maneuvers
    from sim.tests.data_io_helpers import make_review

    run = make_review(
        tmp_path / "run",
        states=[[7000, 0, 0, 0, 7.5, 0], [7000, 225, 0, 0.001, 7.502, 0.003], [7000, 450, 0, 0, 7.5, 0]],
    )
    with sqlite3.connect(run / "review/run.sqlite") as conn:
        conn.execute(
            "INSERT INTO impulsive_maneuvers (maneuver_id, object_id, sample_index, time_s, frame, dv_x_eci_m_s, dv_y_eci_m_s, dv_z_eci_m_s, pre_pos_x_eci_km,pre_pos_y_eci_km,pre_pos_z_eci_km,pre_vel_x_eci_km_s,pre_vel_y_eci_km_s,pre_vel_z_eci_km_s,post_pos_x_eci_km,post_pos_y_eci_km,post_pos_z_eci_km,post_vel_x_eci_km_s,post_vel_y_eci_km_s,post_vel_z_eci_km_s) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "impulse-1",
                "SAT",
                1,
                30.0,
                "eci",
                1.0,
                2.0,
                3.0,
                7000.0,
                225.0,
                0.0,
                0.0,
                7.5,
                0.0,
                7000.0,
                225.0,
                0.0,
                0.001,
                7.502,
                0.003,
            ),
        )
    message, receipt = opm_from_review_maneuvers(run, object_id="SAT")
    assert float(message.maneuvers[0]["MAN_DV_1"]) == 0.001
    assert receipt["maneuver_ids"] == ["impulse-1"]


def _civil_review_engine(run, *, initial_jd_utc=2460310.5, duration_s=40):
    from sim.config import scenario_config_from_dict
    from sim.single_run import _SingleRunEngine

    config = scenario_config_from_dict(
        {
            "scenario_name": "civil_oem_review",
            "objects": {
                "satellite": {
                    "kind": "satellite",
                    "runtime_profile": "trajectory_only",
                    "initial_state": {"position_eci_km": [7000, 0, 0], "velocity_eci_km_s": [0, 7.5, 0]},
                }
            },
            "simulator": {
                "initial_jd_utc": initial_jd_utc,
                "duration_s": duration_s,
                "dt_s": 10,
                "dynamics": {"orbit": {"numeric_backend": "python"}, "attitude": {"enabled": False}},
            },
            "outputs": {
                "output_dir": str(run),
                "review": {"enabled": True, "detail": "standard"},
                "plots": {"enabled": False},
                "stats": {"save_full_log": False, "print_summary": False},
            },
        }
    )
    return _SingleRunEngine(config)


def test_review_oem_export_requires_a_single_continuous_orbit_arc(tmp_path):
    from sim.ccsds import CcsdsOemError, export_completed_run_oem
    from sim.data_io.api import export_review, read_data
    from sim.data_io.review import read_review
    from sim.data_io.trajectory import TrajectorySampler

    run = tmp_path / "run"
    engine = _civil_review_engine(run)
    engine.step()
    engine.step()
    impulse = engine.apply_impulse("satellite", [0, 2, 0], maneuver_id="test-impulse")
    engine.run()

    trajectory = read_review(run).trajectory
    assert trajectory.metadata["discontinuity_sample_indices"] == [2]
    sampler = TrajectorySampler(trajectory, max_gap_s=10)
    assert sampler.state_at(20) == pytest.approx(impulse["post_state_eci"])
    with pytest.raises(DataIOError, match="declared trajectory discontinuity"):
        sampler.state_at(19)
    with pytest.raises(CcsdsOemError, match="cannot span an impulsive maneuver"):
        export_completed_run_oem(run, output_path=tmp_path / "legacy.oem")
    assert not (tmp_path / "legacy.oem").exists()

    for format in ("oem-kvn", "oem-xml"):
        target = tmp_path / f"{format}.oem"
        with pytest.raises(DataIOError, match="continuous trajectory segments"):
            export_review(run, target, format=format, start_s=10, stop_s=20)
        assert not target.exists()
        before = tmp_path / f"{format}-before.oem"
        export_review(run, before, format=format, stop_s=10)
        assert len(read_data(before, format=format).segments[0].states) == 2
        after = tmp_path / f"{format}-after.oem"
        export_review(run, after, format=format, start_s=20)
        assert read_data(after, format=format).segments[0].states[0].velocity_km_s == pytest.approx(
            impulse["post_state_eci"][3:]
        )
        export_review(run, target, format=format, sample_index=2)
        selected = read_data(target, format=format).segments[0].states
        assert len(selected) == 1
        assert selected[0].velocity_km_s == pytest.approx(impulse["post_state_eci"][3:])


def test_review_oem_preserves_scalar_utc_on_either_side_of_a_leap_second(tmp_path):
    from sim.ccsds import CcsdsOemError, export_completed_run_oem, read_oem_kvn
    from sim.data_io.api import export_review, read_data
    from sim.data_io.time import parse_time
    from sim.dynamics.orbit.epoch import datetime_to_julian_date

    initial_jd_utc = datetime_to_julian_date(datetime(2016, 12, 31, 23, 59, 45, tzinfo=timezone.utc))
    after_jd_utc = datetime_to_julian_date(datetime(2017, 1, 1, 0, 0, 5, tzinfo=timezone.utc))
    across = tmp_path / "across"
    _civil_review_engine(across, initial_jd_utc=initial_jd_utc).run()
    legacy = tmp_path / "legacy.oem"
    with pytest.raises(CcsdsOemError, match="cannot span a UTC leap second"):
        export_completed_run_oem(across, output_path=legacy)
    assert not legacy.exists()

    before = tmp_path / "before"
    after = tmp_path / "after"
    _civil_review_engine(before, initial_jd_utc=initial_jd_utc, duration_s=10).run()
    _civil_review_engine(after, initial_jd_utc=after_jd_utc, duration_s=20).run()
    legacy_before = tmp_path / "legacy-before.oem"
    legacy_after = tmp_path / "legacy-after.oem"
    export_completed_run_oem(before, output_path=legacy_before)
    export_completed_run_oem(after, output_path=legacy_after)
    before_epochs = [parse_time(row.epoch).tai_seconds for row in read_oem_kvn(legacy_before).segments[0].states]
    after_epochs = [parse_time(row.epoch).tai_seconds for row in read_oem_kvn(legacy_after).segments[0].states]
    assert before_epochs[-1] - before_epochs[0] == 10
    assert after_epochs[-1] - after_epochs[0] == 20

    for format in ("oem-kvn", "oem-xml"):
        output = tmp_path / f"{format}.oem"
        with pytest.raises(DataIOError, match="cannot span a UTC leap second"):
            export_review(across, output, format=format, start_s=10, stop_s=20)
        assert not output.exists()
        export_review(across, output, format=format, stop_s=10)
        rows = read_data(output, format=format).segments[0].states
        assert [parse_time(row.epoch).tai_seconds for row in rows] == before_epochs
        output = tmp_path / f"{format}-after.oem"
        export_review(across, output, format=format, start_s=20)
        rows = read_data(output, format=format).segments[0].states
        assert [parse_time(row.epoch).tai_seconds for row in rows] == pytest.approx(after_epochs, rel=0, abs=5e-5)
        output = tmp_path / f"{format}-singleton.oem"
        export_review(across, output, format=format, sample_index=2)
        rows = read_data(output, format=format).segments[0].states
        assert [parse_time(row.epoch).tai_seconds for row in rows] == pytest.approx(after_epochs[:1], rel=0, abs=5e-5)
