"""Synthetic tracking vintages, command mapping and reconstruction controls."""

from __future__ import annotations

import copy
import json
import runpy
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import block_diag

from sim.estimation import orbit_od_maneuvers, sequential_od
from sim.estimation.maneuver_detection import score_tracking_event
from sim.estimation.orbit_od_maneuvers import compare_tracking_events
from sim.estimation.tracking_events import CommandSchedule
from sim.pro_tracking_od.batch import fit_tracking_batch
from sim.pro_tracking_od.continuous import (
    replay_continuous_tracking_od,
    revise_continuous_tracking_od,
    run_continuous_tracking_od,
    validate_problem,
)
from sim.pro_tracking_od.revisions import issued_solution

demo = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/maneuver_tracking.py"))
problem = demo["maneuver_problem"]
errors = demo["ERRORS"].ravel()


def test_execution_and_cross_covariance(tmp_path):
    raw = problem()
    fit = fit_tracking_batch(raw)
    assert fit["success"] and fit["observability"]["data_rank"] == 15
    np.testing.assert_allclose(fit["values"][6:], errors, atol=1e-8)
    r = run_continuous_tracking_od(raw, tmp_path)
    database = tmp_path / "revision-000000" / r["review_store"]
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as conn:
        pointer = conn.execute("SELECT report_json FROM sequential_od_run").fetchone()[0]
    assert not Path(pointer).is_absolute()
    assert r["process_noise"]["spectral_density"] == raw["acceleration_spectral_density"]
    assert json.loads((database.parent / pointer).read_text()) == json.loads(json.dumps(r))
    assert r["accepted_count"] == 17 and r["identifiability"]["data_rank"] == 15
    last = r["records"][-1]
    sigma = np.sqrt(np.diag(last["filtered_covariance"]))[6:]
    assert np.all(np.abs(last["filtered_state"][6:] - errors) < 3 * sigma)
    assert len(r["holdout"]) == 4 and not r["maneuver_control"]["anomalies"]
    assert set(r["maneuver_control"]["corrections"]) == {"first", "finite", "second"}
    by_time = {s["time_s"]: s for s in r["records"]}
    assert not any(s["smoothing_boundary"] for s in by_time.values())
    assert not any(by_time[45]["update_mask"][6:])
    assert all(by_time[60]["update_mask"][6:9])
    for t, i in ((60, 6), (150, 9), (180, 12)):
        phi = np.array(by_time[t]["transition_from_previous"])
        np.testing.assert_allclose(phi[3:6, i : i + 3], np.eye(3), atol=0.004)
        assert np.linalg.norm(np.asarray(by_time[t]["filtered_covariance"])[:6, i : i + 3]) > 0.0
    # Position and velocity are last in sorted [A, B, position] order at the jump.
    assert by_time[60]["predicted_state"][4] - by_time[60]["observed_measurement"][-2] == pytest.approx(
        -errors[1], abs=1e-5
    )
    assert not np.array_equal(by_time[45]["filtered_state"], by_time[45]["smoothed_state"])


def test_impulse_noise_and_close_events():
    raw = problem(fault="quiet")
    q = np.array([[4, 1, 0], [1, 2, 0], [0, 0, 3]]) * 1e-9
    raw["maneuver_control"]["commands"] = [
        dict(id="one", time_s=60.0, delta_v_eci_km_s=[0.001, 0.0, 0.0], disturbance_covariance_km2_s2=q.tolist()),
        dict(id="two", time_s=60.01, delta_v_eci_km_s=[0.0, 0.001, 0.0]),
    ]
    _, _, d, _, _ = validate_problem(raw)
    x, _, noise = d.predict(raw["initial_state"], 0.0, 60.0)
    np.testing.assert_allclose(noise, block_diag(np.zeros((3, 3)), q), atol=1e-20)
    y, _, zero = d.predict(x, 60.0, 0.01)
    assert not np.any(zero)
    np.testing.assert_allclose(y, d.propagate_mean(raw["initial_state"], 0.0, 60.01), atol=1e-11)
    np.testing.assert_allclose(d.at_offset(y, 60.01, -0.01), x, atol=1e-11)
    with pytest.raises(ValueError, match="disturbance"):
        fit_tracking_batch(raw)


def test_command_jump_rejects_invalid_direction_and_partial_covariance_state():
    raw = problem(fault="quiet")
    _, _, dynamics, _, _ = validate_problem(raw)
    assert isinstance(dynamics.schedule, CommandSchedule)
    state = np.asarray(raw["initial_state"], dtype=float)
    transition = np.eye(state.size)
    noise = np.zeros((state.size, state.size))
    with pytest.raises(ValueError, match="direction"):
        dynamics.schedule.jump(state.copy(), 60.0, 0.0, transition, noise)
    with pytest.raises(ValueError, match="epoch"):
        dynamics.schedule.jump(state.copy(), np.nan, 1.0, transition, noise)
    with pytest.raises(ValueError, match="supplied together"):
        dynamics.schedule.jump(state.copy(), 60.0, 1.0, transition)


def test_tracking_event_comparison_is_exported_by_its_module():
    assert "compare_tracking_events" in orbit_od_maneuvers.__all__


def test_late_observation_edit_and_forecast_vintages(tmp_path):
    raw = problem()
    early = copy.deepcopy(raw)
    early["measurements"] = [r for r in early["measurements"] if r["measurement_id"] != "A-150"]
    root = tmp_path / "issued"
    run_continuous_tracking_od(early, root)
    parent = issued_solution(root)
    saved = {p: p.read_bytes() for p in (root / "revision-000000").rglob("*") if p.is_file()}
    updated = revise_continuous_tracking_od(
        raw, root, parent_sha256=parent["manifest_sha256"], reason="late range and rate"
    )
    assert updated == run_continuous_tracking_od(raw, tmp_path / "clean")
    plan = issued_solution(root)["manifest"]["revision_plan"]
    assert (plan["restart_time_s"], plan["first_effect_s"], plan["reused_epochs"]) == (75, 150, 6)
    assert parent["result"]["holdout"] != updated["holdout"]
    assert parent["result"]["records"][0]["smoothed_state"] != updated["records"][0]["smoothed_state"]
    assert parent["result"]["records"][0]["filtered_state"] == updated["records"][0]["filtered_state"]
    edited = copy.deepcopy(raw)
    edited["editing"] = dict(
        rules=[dict(id="flag", action="reject", reason="quality", match=dict(measurement_id="B-60"))]
    )
    with pytest.raises(ValueError, match="parent digest"):
        revise_continuous_tracking_od(edited, root, parent_sha256=parent["manifest_sha256"], reason="stale edit")
    head = issued_solution(root)
    r = revise_continuous_tracking_od(edited, root, parent_sha256=head["manifest_sha256"], reason="operator review")
    assert issued_solution(root)["manifest"]["revision_plan"]["restart_time_s"] == 45
    assert r == run_continuous_tracking_od(edited, tmp_path / "clean-edit")
    assert issued_solution(root, 0) == parent
    assert all(p.read_bytes() == v for p, v in saved.items())
    replay_continuous_tracking_od(root, tmp_path / "replay")
    with pytest.raises(ValueError, match="No effective"):
        revise_continuous_tracking_od(
            edited, root, parent_sha256=issued_solution(root)["manifest_sha256"], reason="repeat"
        )


def test_chunked_duplicate_delivery_and_interruption(tmp_path, monkeypatch):
    raw = problem()
    expected = run_continuous_tracking_od(raw, tmp_path / "one")
    prefix = dict(raw, measurements=[r for r in raw["measurements"] if r["time_s"] <= 75], closed_through_s=75.0)
    root = tmp_path / "chunks"
    run_continuous_tracking_od(prefix, root)
    report = run_continuous_tracking_od(raw, root, append=True)
    assert report["duplicate_rows_ignored"] == 18
    for key in ("records", "measurement_evidence", "tracking_audit", "holdout", "maneuver_control"):
        assert report[key] == expected[key]
    original = sequential_od._write_checkpoint

    def interrupt(*args, **kwargs):
        original(*args, **kwargs)
        raise InterruptedError("injected")

    monkeypatch.setattr(sequential_od, "_write_checkpoint", interrupt)
    for directory in ("restart", "tamper"):
        with pytest.raises(InterruptedError):
            run_continuous_tracking_od(raw, tmp_path / directory)
    monkeypatch.setattr(sequential_od, "_write_checkpoint", original)
    assert run_continuous_tracking_od(raw, tmp_path / "restart") == expected
    path = tmp_path / "tamper/revision-000000.building/filter_checkpoint.json"
    checkpoint = json.loads(path.read_text())
    assert checkpoint["next_index"] == 8 and checkpoint["command_status"]["second"] == "pending"
    checkpoint["state"]["maneuver_nis"][0] = 10.0
    path.write_text(json.dumps(checkpoint))
    with pytest.raises(ValueError, match="checkpoint content"):
        run_continuous_tracking_od(raw, tmp_path / "tamper")
    changed = copy.deepcopy(raw)
    changed["maneuver_control"]["commands"][0]["time_s"] += 1.0
    with pytest.raises(ValueError, match="source drift"):
        run_continuous_tracking_od(changed, tmp_path / "tamper")


def test_lag_is_causal_and_matches_truncated_interval(tmp_path):
    raw = problem(lag=2)
    early = run_continuous_tracking_od(raw, tmp_path / "lag")
    changed = copy.deepcopy(raw)
    next(r for r in changed["measurements"] if r["measurement_id"] == "position-180")["vector"][0] += 0.001
    later = run_continuous_tracking_od(changed, tmp_path / "changed")
    assert early["smoother"] == "bounded_lag_RTS"
    for a, b in zip(early["records"], later["records"], strict=True):
        if a["time_s"] < 180:
            assert a["filtered_state"] == b["filtered_state"] and a["filtered_covariance"] == b["filtered_covariance"]
        if a["smoothed_through_s"] < 180:
            assert a["smoothed_state"] == b["smoothed_state"] and a["smoothed_covariance"] == b["smoothed_covariance"]
    assert early["records"][6]["smoothed_state"] != later["records"][6]["smoothed_state"]
    raw["maneuver_control"]["lag_epochs"] = None
    raw["fit_through_s"] = 150.0
    interval = run_continuous_tracking_od(raw, tmp_path / "truncated")
    for k in ("smoothed_state", "smoothed_covariance"):
        assert early["records"][4][k] == interval["records"][4][k]


def test_arc_slots_and_segment_break(tmp_path):
    raw = problem(fault="quiet")
    raw.update(
        parameters=[
            dict(
                kind="range_bias",
                name=name,
                unit="km",
                step=1e-5,
                station_id="A",
                active_from_s=start,
                retire_s=stop,
                signal_id="S",
            )
            for name, start, stop in (("old", 30.0, 60.0), ("new", 60.0, 200.0))
        ],
        events=[dict(time_s=150.0, parameters={"new": {"estimate": False}})],
        initial_state=raw["initial_state"] + [0.0, 0.0],
        initial_covariance=block_diag(raw["initial_covariance"], np.eye(2) * 0.001).tolist(),
    )
    for row in raw["measurements"]:
        if row["kind"] == "ground":
            row["signal_id"] = "S" if row["time_s"] != 75 else "other"
    r = run_continuous_tracking_od(raw, tmp_path)
    assert r["maneuver_control"]["segment_breaks"] == [150.0]
    assert r["records"][5]["smoothed_through_s"] == 75.0
    for v in r["measurement_evidence"]["prior"]:
        t = v["records"][0]["epoch"]["time_s"]
        a = v["jacobian"][0][-2:]
        assert a == pytest.approx([float(30 <= t < 60), float(60 <= t < 200 and t != 75)])
    assert r["records"][4]["update_mask"][-2:] == [False, True]


@pytest.mark.parametrize("fault", ["impulse", "range_bias", "clock_offset", "quiet", "weak"])
def test_hypotheses_and_missed_burn(fault, tmp_path):
    raw = problem(fault=fault)
    trial = compare_tracking_events(raw, times_s=[165, 180, 195], station_id="A")
    assert trial["decision"] == ("none" if fault in {"quiet", "weak"} else fault)
    if fault not in {"quiet", "weak"}:
        assert trial["estimate"]["time_s"] == 180
    if fault == "impulse":
        first = run_continuous_tracking_od(raw, tmp_path)
        assert first["maneuver_control"]["anomalies"]
        truth = dict(truth_time_s=180.0, truth_delta_v_km_s=[-0.002, 0.001, 0.001])
        score = score_tracking_event(trial, first["records"], **truth)
        assert score["timing_error_s"] == 0 and np.linalg.norm(score["vector_error_m_s"]) < 1e-6
        assert score["recovery_s"] is None
        raw["maneuver_control"]["commands"].append(
            dict(id="reviewed", origin="inferred", time_s=180.0, delta_v_eci_km_s=trial["estimate"]["values"])
        )
        revised = revise_continuous_tracking_od(
            raw,
            tmp_path,
            parent_sha256=issued_solution(tmp_path)["manifest_sha256"],
            reason="accepted event hypothesis",
        )
        assert score_tracking_event(trial, revised["records"], **truth)["recovery_s"] == 30
        assert issued_solution(tmp_path)["manifest"]["revision_plan"]["restart_time_s"] == 165.0
        assert revised["records"] == run_continuous_tracking_od(raw, tmp_path / "check")["records"]
    else:
        assert not score_tracking_event(trial, [])["false_alarm"]
        if fault == "weak":
            assert score_tracking_event(trial, [], truth_time_s=180.0, truth_delta_v_km_s=[1e-8] * 3)["missed"]


def test_ambiguous_grid_and_invalid_commands():
    raw = problem(fault="range_bias")
    trial = compare_tracking_events(raw, times_s=[176, 179], station_id="A")
    assert trial["decision"] == "unresolved" and trial["estimate"] is None
    with pytest.raises(ValueError, match="bounded"):
        compare_tracking_events(raw, times_s=[180, 180], station_id="A")
    raw = problem()
    raw["maneuver_control"]["commands"][2]["time_s"] = 110.0
    with pytest.raises(ValueError, match="nonoverlapping"):
        validate_problem(raw)
    del raw["maneuver_control"]
    with pytest.raises(ValueError, match="explicit maneuver mode"):
        validate_problem(raw)


def test_reverse_impulse_undoes_execution_error_sensitivity():
    raw = problem()
    _, _, dynamics, _, _ = validate_problem(raw)
    initial = np.asarray(raw["initial_state"], dtype=float)
    state = initial.copy()
    transition = np.eye(state.size)
    noise = np.zeros_like(transition)
    dynamics.schedule.jump(state, 60.0, 1, transition, noise)
    np.testing.assert_array_equal(transition[3:6, 6:9], np.eye(3))
    dynamics.schedule.jump(state, 60.0, -1, transition, noise)
    np.testing.assert_allclose(state, initial, atol=1e-14)
    np.testing.assert_array_equal(transition, np.eye(state.size))
