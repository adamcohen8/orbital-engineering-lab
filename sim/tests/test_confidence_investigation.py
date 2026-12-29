"""Exercise both numerical reversal and fresh confirmation reporting."""

import json
import math
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from examples.engineering_confidence import investigation, launch_guidance, launch_resolution, mission_audit
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2, EARTH_RADIUS_KM


def test_recovery_clock_requires_one_second_control_and_actuation():
    ticks = [i * 10**9 for i in range(901)]
    commands = [{"invocation_time_ns": t} for t in ticks]
    intervals = [dict(interval_start_ns=t, interval_end_ns=t + 10**9) for t in ticks[:-1]]

    class Consumer:
        def rows(self, query):
            return commands if "fsw_invocations" in query else intervals

    mission_audit.cases.verify_recovery_clock(Consumer())
    intervals[1]["interval_end_ns"] += 1
    with pytest.raises(ValueError, match="control cadence"):
        mission_audit.cases.verify_recovery_clock(Consumer())
    intervals[1]["interval_end_ns"] -= 1
    commands.pop(1)
    with pytest.raises(ValueError, match="control cadence"):
        mission_audit.cases.verify_recovery_clock(Consumer())


@pytest.mark.parametrize("step", [0.5, 0.25])
def test_subsecond_actuation_keeps_one_second_control(step):
    ticks = range(0, 901 * 10**9, 10**9)
    dt = int(step * 10**9)
    intervals = [dict(interval_start_ns=t, interval_end_ns=t + dt) for t in range(0, ticks[-1], dt)]

    class Consumer:
        def rows(self, query):
            return [{"invocation_time_ns": t} for t in ticks] if "fsw_invocations" in query else intervals

    verify = mission_audit.cases.verify_recovery_clock
    assert verify(Consumer(), orbit_step=step) == 900 / step
    with pytest.raises(ValueError, match="control cadence"):
        verify(Consumer(), orbit_step=1.0)
    intervals.pop()
    with pytest.raises(ValueError, match="control cadence"):
        verify(Consumer(), orbit_step=step)


def test_refined_launch_keeps_the_fixed_reference_and_requires_the_full_grid():
    launch = mission_audit.cases.launch
    target = launch(1.0)["objects"]["target"]
    rows = []
    for scale in (1.0, *mission_audit.WITNESSES):
        for a, b in mission_audit.REFINED_STEPS:
            config = launch(scale, step=a)
            assert config["objects"]["target"] == target
            for kind in ("orbit", "attitude"):
                assert config["simulator"]["dynamics"][kind][f"{kind}_substep_s"] <= a
            status = "passed" if scale == mission_audit.WITNESSES[0] else "violated"
            rows.append(dict(scale=scale, launch_step_s=a, recovery_step_s=b, status=status, separation_s=470))
    assert len(rows) == 24
    assert mission_audit.classify(rows, refine=True) == "stable_at_tested_resolutions"
    with pytest.raises(ValueError, match="Incomplete"):
        mission_audit.classify(rows[1:], refine=True)
    rows[-1]["status"] = "passed"
    assert mission_audit.classify(rows, refine=True) == "reopened"


def test_deployment_checks_samples_after_activation_across_pages(tmp_path, monkeypatch):
    cases = mission_audit.cases
    summary = dict(orbital_delivery=dict(scored=False), rocket_insertion_time_s=500)
    (tmp_path / "master_run_summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(cases, "select_states", lambda producer, pair, index: {"selected": index})
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.execute(f"CREATE TABLE object_state (object_id, sample_index, time_s, {', '.join(cases.COLUMNS)})")
        db.executemany(
            "INSERT INTO object_state VALUES ('payload', ?, ?, ?, ?, ?, ?, ?, ?)",
            ((i, i * 0.5, *([None if i < 1000 else 1.0] * 6)) for i in range(1201)),
        )
        producer = SimpleNamespace(
            directory=tmp_path,
            config=dict(simulator=dict(duration_s=600, dt_s=0.5)),
            rows=lambda query: db.execute(query).fetchall(),
        )
        assert cases.separation(producer)[0] == {"selected": 1000}
        for value in (None, math.inf):
            db.execute("UPDATE object_state SET vel_z_eci_km_s = ? WHERE sample_index = 1200", (value,))
            with pytest.raises(ValueError, match="Incomplete deployment"):
                cases.separation(producer)
        db.execute("UPDATE object_state SET vel_z_eci_km_s = 1 WHERE sample_index = 1200")
        missing = ", ".join(f"{k} = NULL" for k in cases.COLUMNS)
        db.execute(f"UPDATE object_state SET {missing} WHERE sample_index = 1001")
        with pytest.raises(ValueError, match="Incomplete deployment"):
            cases.separation(producer)


def test_refinement_verifier_rejects_changed_diagnostics(tmp_path, monkeypatch):
    cases = mission_audit.cases
    root = tmp_path / "refined"
    missing = cases.evidence(cases.requirements(), dict(deployed=0), {}) | dict(delivery={})
    producer = SimpleNamespace(rows=lambda query: [])
    monkeypatch.setattr(mission_audit, "phase", lambda *args, **kwargs: producer)
    monkeypatch.setattr(cases, "recover", lambda *args, **kwargs: missing)
    result = mission_audit.audit(root, run=True, refine=True)
    assert result["status"] == "reopened"
    assert mission_audit.audit(root, run=False, refine=True) == result
    result["rows"][0]["diagnostics"]["payload_perigee_altitude_km"] = 300
    (root / "refinement.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Refinement evidence changed"):
        mission_audit.audit(root, run=False, refine=True)


def test_circular_reference_and_independent_launch_clocks(monkeypatch):
    study = launch_resolution
    monkeypatch.setattr(study.cases, "_development_reference", lambda: pytest.fail("legacy reference used"))
    target = study.reference()
    r, v = target["position_eci_km"], target["velocity_eci_km_s"]
    assert math.hypot(*r) == pytest.approx(EARTH_RADIUS_KM + 350, abs=1e-9)
    assert np.dot(r, v) == pytest.approx(0, abs=1e-10)
    assert math.hypot(*v) ** 2 == pytest.approx(EARTH_MU_KM3_S2 / math.hypot(*r), abs=1e-11)
    grid = study.design()
    assert len(grid) == 42
    assert len({tuple(case.items()) for case in grid}) == len(grid)
    for scale in study.SCALES:
        clocks = {(c["launch_step_s"], c["guidance_period_s"]) for c in grid if c["scale"] == scale}
        assert clocks == {(s, 2.0) for s in study.STEPS} | {(0.0625, s) for s in study.STEPS}
        for step, period in clocks:
            data = study.launch(scale, step, period)
            assert data["objects"]["target"]["initial_state"] == target
            assert data["simulator"]["dt_s"] == step
            sampled, limiter = data["objects"]["rocket"]["guidance_modifiers"]
            assert sampled["params"] == {"period_s": period}
            assert limiter["class_name"] == "MaxQThrottleLimiterGuidance"


def test_perigee_can_reject_otherwise_successful_delivery():
    study = launch_resolution
    values = dict(deployed=1, range_km=2.0, speed_m_s=1.0, fuel_used_kg=1.0, delivery=dict(scored=True))
    for altitude, status in ((299.0, "violated"), (350.0, "passed")):
        radius = EARTH_RADIUS_KM + altitude
        state = [radius, 0, 0, 0, math.sqrt(EARTH_MU_KM3_S2 / radius), 0]
        values["states"] = dict(payload=dict(state=dict(values=state)))
        assert study.assess(values, {study.PERIGEE: altitude})["status"] == status
        with pytest.raises(ValueError, match="Perigee disagrees"):
            study.assess(values, {study.PERIGEE: altitude + 0.5})


def test_failed_launch_is_decisive_even_with_no_recovery_metrics():
    study = launch_resolution
    failed = study.assess(dict(deployed=0, delivery={}), {})
    assert failed["status"] == "violated"
    assert failed["margins"]["status_counts"] == {"violated": 1, "not_evaluated": 4}
    assert failed["metrics"]["fuel_used_kg"] is None
    unscored = study.assess(dict(deployed=1, delivery=dict(scored=False)), {})
    assert unscored["status"] == "not_evaluated"


def test_short_launch_holds_attitude_between_releases(tmp_path):
    study = launch_resolution
    data = study.launch(1.0, 0.25, 1.0)
    data["simulator"]["duration_s"] = 12.0
    producer = study.phase(tmp_path / "launch", data, run=True)
    assert study.verify_attitude_updates(producer, 1.0) == 12
    with pytest.raises(ValueError, match="attitude cadence"):
        study.verify_attitude_updates(producer, 0.5)


def test_pad_hold_preserves_reference_and_starts_pitch_clock_at_release(tmp_path):
    study = launch_resolution
    # A four-second clock starting on the pad would release at 12 s, not 14 s.
    data = study.launch(1.0, 0.25, 4.0, hold=True)
    control = study.launch(1.0, 0.25, 4.0)
    assert data["objects"]["target"] == control["objects"]["target"]
    assert data["simulator"] == control["simulator"]
    assert data["analysis"] == control["analysis"]
    data["simulator"]["duration_s"] = 16.0
    producer = study.phase(tmp_path / "held", data, run=True)
    assert study.verify_attitude_updates(producer, 4.0, hold=True) == 2
    with pytest.raises(ValueError, match="Unexpected launch time"):
        study.verify_attitude_updates(producer, 4.0, hold=False)


def test_guidance_objectives_and_floor_are_independent_of_mission_limits():
    law = launch_guidance.EnergyPerigeeGuidance(2.0, 300.0, [1.0, 0.0, 0.0])
    target = -EARTH_MU_KM3_S2 / (2.0 * (EARTH_RADIUS_KM + 350))

    def score(perigee, energy):
        orbit = SimpleNamespace(perigee_altitude_km=perigee, specific_energy_km2_s2=energy)
        return law._score(orbit, 350)

    assert score(350, target) == (0.0, 0.0)
    assert score(350, target) < score(350, target + 0.01)
    assert score(350, target) < score(349, target)
    assert score(300, target + 1.0) < score(299, target)
    with pytest.raises(ValueError, match="deployment impulse"):
        launch_guidance.EnergyPerigeeGuidance(2.0, 300.0, [0.0, math.nan, 0.0])


def test_guidance_changes_only_the_base_law_across_the_study():
    for row in launch_resolution.design():
        args = row["scale"], row["launch_step_s"], row["guidance_period_s"]
        baseline = launch_resolution.launch(*args, guided=False)
        guided = launch_resolution.launch(*args)
        pointer = guided["objects"]["rocket"].pop("base_guidance")
        baseline["objects"]["rocket"].pop("base_guidance")
        assert baseline == guided
        assert pointer["params"]["period_s"] == row["guidance_period_s"]
        assert pointer["params"]["minimum_perigee_km"] == 300.0
        assert pointer["params"]["deploy_dv_body_m_s"] == guided["objects"]["payload"]["initial_state"]["deploy_dv_body_m_s"]


def test_terminal_predictions_use_actual_stage_state_without_advancing_it(monkeypatch):
    from sim.config import scenario_config_from_dict
    from sim.orbital_calculator import rv_to_robust_elements
    from sim.runtime_support import _create_rocket_runtime
    from sim.utils.quaternion import quaternion_to_dcm_bn

    cfg = scenario_config_from_dict(launch_resolution.launch(1.0, 2.0, 2.0))
    rocket = _create_rocket_runtime(cfg, agent_cfg=cfg.objects["rocket"])
    law = rocket.rocket_guidance.base_guidance.base_guidance.base_guidance
    predict = law._forecast
    predictions = []
    forecasts = {}

    def record(engine, state, offset):
        before = state.copy()
        orbit = predict(engine, state, offset)
        np.testing.assert_array_equal(before.position_eci_km, state.position_eci_km)
        np.testing.assert_array_equal(before.velocity_eci_km_s, state.velocity_eci_km_s)
        np.testing.assert_array_equal(before.stage_prop_remaining_kg, state.stage_prop_remaining_kg)
        assert (before.t_s, before.mass_kg, before.active_stage_index) == (state.t_s, state.mass_kg, state.active_stage_index)
        forecasts[state.t_s, offset] = orbit
        predictions.append((state.t_s, offset, law._score(orbit, 350)))
        return orbit

    monkeypatch.setattr(law, "_forecast", record)
    result = rocket.rocket_sim.run()
    assert result.inserted
    assert {t for t, _, _ in predictions} == {450.0, 460.0}
    final = [(score, angle) for t, angle, score in predictions if t == 460]
    assert min(score for score, angle in final if angle == law._offset_deg) == min(score for score, _ in final)
    assert any(score < predictions[0][2] for t, _, score in predictions if t == 450)

    # The last chosen prediction must match the actual coast to insertion,
    # including the body-frame separation impulse at the observed attitude.
    k = np.flatnonzero(result.time_s == result.insertion_time_s).item()
    dv = quaternion_to_dcm_bn(result.attitude_quat_bn[k]).T @ np.asarray(law.deploy_dv_body_m_s)
    actual = rv_to_robust_elements(*result.position_eci_km[k], *(result.velocity_eci_km_s[k] + dv / 1000))
    forecast = forecasts[460, law._offset_deg]
    assert actual.specific_energy_km2_s2 == pytest.approx(forecast.specific_energy_km2_s2, abs=1e-10)
    assert actual.perigee_altitude_km == pytest.approx(forecast.perigee_altitude_km, abs=1e-7)


@pytest.mark.parametrize("guided", [False, True])
def test_launch_resolution_replays_verified_inputs_and_rejects_changed_results(tmp_path, monkeypatch, guided):
    study = launch_resolution
    root = tmp_path / "audit"
    first = study.design()[:1]
    monkeypatch.setattr(study, "design", lambda: first)
    result = study.audit(root, run=True, guided=guided)
    row, = result["rows"]
    assert row["attitude_updates"] == 300
    assert row["metrics"]["deployed"] == 1
    if guided:
        assert 340 < row["metrics"][study.PERIGEE] < 355
        assert abs(row["diagnostics"]["energy_error_km2_s2"]) < 0.05
        assert math.hypot(*row["diagnostics"]["delivery_error_ric_km"]) == pytest.approx(
            row["diagnostics"]["position_error_km"]
        )
    else:
        assert row["metrics"][study.PERIGEE] < 300
    with pytest.raises(ValueError, match="Launch plan changed"):
        study.audit(root, run=False, guided=not guided)
    assert row["status"] == "violated"
    assert study.audit(root, run=False, guided=guided) == result
    row["status"] = "passed"
    (root / "results.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Launch results changed"):
        study.audit(root, run=False, guided=guided)


def test_witness_reversal_reopens_boundary():
    rows = [
        dict(
            scale=scale,
            launch_step_s=a,
            recovery_step_s=b,
            status=status,
            separation_s=470.0,
        )
        for scale, status in zip(mission_audit.WITNESSES, ("passed", "violated"), strict=True)
        for a, b in mission_audit.STEPS
    ]
    assert mission_audit.classify(rows) == "stable_at_tested_resolutions"
    with pytest.raises(ValueError, match="Incomplete"):
        mission_audit.classify(rows[1:])
    rows[1]["separation_s"] = 467.0
    assert mission_audit.classify(rows) == "reopened"
    rows[1].update(separation_s=469.0, status="violated")
    assert mission_audit.classify(rows) == "reopened"


def test_computing_discovery_and_verify(tmp_path, monkeypatch):
    root = tmp_path / "design"
    result = investigation.investigate(root, run=True)
    assert result["selected"] == "battery-12500wh"
    assert result["added_wh"] == 500
    assert result["counts"]["passed"] == 2
    assert result["lower_bound"] == pytest.approx(0.05**0.5)
    assert result["decision"] == "not_demonstrated"
    assert json.loads((root / "energy.json").read_text())["valid"]
    monkeypatch.setattr(investigation.SimulationWorkspace, "run", lambda *_: pytest.fail("solver during verify"))
    monkeypatch.setattr(investigation.study, "run", lambda *_: pytest.fail("campaign during verify"))
    assert investigation.investigate(root, run=False) == result
    choice = root / "selection.json"
    choice.write_text("{}")
    with pytest.raises(ValueError, match="selection.json"):
        investigation.investigate(root, run=False)
