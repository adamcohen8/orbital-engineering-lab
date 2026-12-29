"""Check separation-based planning, two-sided witnesses and frozen confirmation."""

import json

import pytest

from examples.engineering_confidence import launch_resolution as flight
from examples.engineering_confidence import launch_window as window


def test_fractional_delay_starts_guidance_at_release(tmp_path):
    cfg = flight.launch(1.0, 0.0625, 2.0, delay_s=10.5625)
    baseline = flight.launch(1.0, 0.0625, 2.0)
    assert cfg["objects"]["target"] == baseline["objects"]["target"]
    assert cfg["analysis"] == baseline["analysis"]
    cfg["simulator"]["duration_s"] = 16.0
    producer = window.phase(tmp_path / "launch", cfg, run=True)
    assert flight.verify_attitude_updates(producer, 2.0, delay_s=10.5625) == 3
    with pytest.raises(ValueError, match="Unexpected launch time"):
        flight.verify_attitude_updates(producer, 2.0, delay_s=10.5)


@pytest.mark.parametrize("delay", [-1, True, 0.11, float("inf"), float("nan")])
def test_reject_invalid_delays(delay):
    with pytest.raises(ValueError, match="launch grid"):
        flight.launch(1.0, 0.125, 2.0, delay_s=delay)
    with pytest.raises(ValueError, match="one launch delay"):
        flight.launch(1.0, 0.125, 2.0, delay_s=delay, hold=True)


def test_prediction_uses_only_along_track_and_breaks_ties_by_time():
    rows = [
        dict(delay_s=t, status=status, diagnostics=dict(delivery_error_ric_km=ric))
        for t, status, ric in [
            (11, "passed", [0, -1, 0]),
            (9, "passed", [0, 3, 0]),
            (10, "violated", [4, 1, 4]),
        ]
    ]
    assert window.choose_delay(rows) == 10
    rows[0]["diagnostics"]["delivery_error_ric_km"] = None
    with pytest.raises(ValueError, match="Missing separation"):
        window.choose_delay(rows)


def test_disjoint_pass_islands_and_unresolved_edges():
    rows = [dict(x=i, status="violated" if i in (1, 5) else "passed") for i in range(7)]
    assert window.edges(rows[::-1], "x", 3) == [[2, 1], [4, 5]]
    with pytest.raises(ValueError, match="No observed"):
        window.edges(rows[2:], "x", 3)
    with pytest.raises(ValueError, match="distinct"):
        window.edges(rows + rows[:1], "x", 3)
    rows[1]["status"] = "not_evaluated"
    with pytest.raises(ValueError, match="Unresolved"):
        window.edges(rows, "x", 3)


def test_refinement_checks_every_decision_and_adjacent_delta():
    rows = [
        dict(
            launch_step_s=a,
            recovery_step_s=b,
            metrics={flight.PERIGEE: 348.0, "range_km": 3.9, "speed_m_s": 1.9, "fuel_used_kg": 1.2},
            separation_s=480.0,
            status="passed",
        )
        for a, b in window.CLOCKS
    ]
    assert window.differences(rows)["stable"]
    rows[1]["status"] = "violated"
    assert not window.differences(rows)["stable"]
    rows[1]["status"] = "passed"
    rows[3]["metrics"]["range_km"] = 3.5
    assert not window.differences(rows)["stable"]
    with pytest.raises(ValueError, match="Incomplete"):
        window.differences(rows[:-1])


def test_staged_replay_binds_design_and_holdouts(tmp_path, monkeypatch):
    def fake(root, spec, *, run):
        assert (root.parent / "plan.json").is_file()
        t, p = spec["delay_s"], spec["thrust_ppm"]
        status = "passed" if abs(t - 10.5) <= 0.5 and abs(p) <= 1550 else "violated"
        if spec["sensor_seed"] == 71101:
            status = "violated"
        return [
            dict(
                **spec,
                status=status,
                metrics={k: 1.0 for k in window.TOLERANCES if k != "separation_s"},
                separation_s=480.0,
                recovery_step_s=step,
                diagnostics=dict(delivery_error_ric_km=[0, 10.5 - t, 0]),
            )
            for step in spec["recovery_steps_s"]
        ]

    monkeypatch.setattr(window, "evaluate", fake)
    root = tmp_path / "study"
    result = window.study(root, run=True, workers=2)
    assert result["brackets"] == dict(delay_s=[[10, 9.875], [11, 11.125]], thrust_ppm=[[-1500, -1625], [1500, 1625]])
    assert result["mismatches"] == [71101]
    assert window.study(root, run=False, workers=1) == result
    path = root / "confirmation" / "plan.json"
    plan = json.loads(path.read_text())
    trials = plan["trials"]
    assert len({r["sensor_seed"] for r in trials} - {window.SEED}) == len(trials) == 21
    assert all(r["delay_s"] % window.STEP == 0 for r in trials)
    trials[0]["expected"] = "violated"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Evidence mismatch"):
        window.study(root, run=False, workers=1)


def test_upper_reversal_and_sensor_matching():
    from examples.engineering_confidence import launch_upper as upper

    specs = upper.design()
    assert len(specs) == 21
    assert len({s["sensor_seed"] for s in specs}) == 7
    assert {s["sensor_seed"] for s in specs}.isdisjoint({window.SEED, *range(71101, 71122)})
    group = [
        dict(
            **spec,
            metrics={flight.PERIGEE: 338.0, "speed_m_s": 1.7, "range_km": 3.95, "fuel_used_kg": 1.2},
            separation_s=479.9,
            status="passed",
        )
        for spec in specs
        if spec["thrust_ppm"] == 1750
    ]
    assert upper.compare(group)["stable"]
    group[-1]["metrics"]["range_km"] = 4.05
    group[-1]["status"] = "violated"
    assert not upper.compare(group)["stable"]
    group[-1]["sensor_seed"] += 1
    with pytest.raises(ValueError, match="matched thrust"):
        upper.compare(group)
