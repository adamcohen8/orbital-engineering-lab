from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from sim.api import SimulationConfig, SimulationSession
from sim.config import scenario_config_from_dict


def _scenario(output_dir, *, z_offset_km=0.0, collide=True, numeric_backend=None):
    raw = {
        "scenario_name": "spherical_collision_test",
        "objects": {
            "a": {
                "kind": "satellite", "runtime_profile": "trajectory_only",
                "specs": {"mass_kg": 100.0},
                "initial_state": {
                    "position_eci_km": [7000.0, 0.0, 0.0],
                    "velocity_eci_km_s": [0.01, 7.5, 0.0],
                },
            },
            "b": {
                "kind": "satellite", "runtime_profile": "trajectory_only",
                "specs": {"mass_kg": 200.0},
                "initial_state": {
                    "position_eci_km": [7000.01, 0.0, z_offset_km],
                    "velocity_eci_km_s": [-0.01, 7.5, 0.0],
                },
            },
        },
        "simulator": {
            "duration_s": 1.0, "dt_s": 1.0,
            "dynamics": {"attitude": {"enabled": False}},
        },
        "outputs": {
            "mode": "save", "output_dir": str(output_dir),
            "stats": {"print_summary": False, "save_full_log": True},
            "plots": {"enabled": False},
            "review": {"enabled": True, "detail": "standard"},
        },
    }
    if collide:
        collision_config = {"enabled": True, "radii_m": {"a": 2.0, "b": 2.0}}
        if numeric_backend is not None:
            collision_config["numeric_backend"] = numeric_backend
        raw["simulator"]["collisions"] = collision_config
    return raw


@pytest.mark.parametrize("z_offset_km", [0.0, 0.001])
def test_crossing_between_samples_records_elastic_impact(tmp_path, z_offset_km):
    raw = _scenario(tmp_path, z_offset_km=z_offset_km)
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    payload = json.loads((tmp_path / "master_run_log.json").read_text())
    events = payload["collision_events"]
    assert len(events) == 1
    event = events[0]
    assert 0.25 < event["time_s"] < 0.35
    positions = np.asarray(event["position_eci_km"])
    assert np.linalg.norm(positions[1] - positions[0]) == pytest.approx(0.004, abs=1e-8)
    masses = np.array([100.0, 200.0])
    before = np.asarray(event["pre_velocity_eci_km_s"])
    after = np.asarray(event["post_velocity_eci_km_s"])
    np.testing.assert_allclose(masses @ before, masses @ after, rtol=0, atol=1e-10)
    assert np.sum(masses[:, None] * before**2) == pytest.approx(
        np.sum(masses[:, None] * after**2), abs=1e-9
    )
    normal = np.asarray(event["normal_eci"])
    assert np.dot(after[1] - after[0], normal) == pytest.approx(
        -np.dot(before[1] - before[0], normal), abs=1e-12
    )
    tangential_before = (before[1] - before[0]) - np.dot(before[1] - before[0], normal) * normal
    tangential_after = (after[1] - after[0]) - np.dot(after[1] - after[0], normal) * normal
    np.testing.assert_allclose(tangential_after, tangential_before, rtol=0, atol=1e-12)
    if z_offset_km:
        assert abs(after[0, 2]) > 1e-4
    final_range = np.linalg.norm(result.truth["b"][-1, :3] - result.truth["a"][-1, :3])
    assert final_range > 0.004
    assert result.summary["collisions"]["count"] == 1
    with sqlite3.connect(tmp_path / "review" / "run.sqlite") as conn:
        rows = conn.execute(
            "SELECT time_s, event_type, object_id FROM events WHERE event_type='spherical_collision'"
        ).fetchall()
    assert rows == [(pytest.approx(event["time_s"]), "spherical_collision", "a,b")]


def test_collision_later_than_earth_impact_is_not_reported(tmp_path):
    raw = _scenario(tmp_path)
    raw["simulator"]["termination"] = {"earth_impact_enabled": True, "earth_radius_km": 6999.95}
    for obj in raw["objects"].values():
        obj["initial_state"]["velocity_eci_km_s"][0] -= 1.0
    result = SimulationSession.from_config(raw).run()
    assert result.summary["termination_reason"] == "earth_impact"
    assert 0.0 < result.time_s[-1] < 0.1
    assert result.payload["collision_events"] == []
    assert "collisions" not in result.summary
    with sqlite3.connect(tmp_path / "review" / "run.sqlite") as conn:
        assert not conn.execute("SELECT 1 FROM events WHERE event_type='spherical_collision'").fetchall()


def _descending_pair(output_dir, *, collide=True):
    raw = _scenario(output_dir, collide=collide)
    for oid, x, vx in (("a", 6478.187, -0.99), ("b", 6478.197, -1.01)):
        raw["objects"][oid]["initial_state"].update(
            position_eci_km=[x, 0.0, 0.0], velocity_eci_km_s=[vx, 0.0, 0.0],
        )
    raw["simulator"]["environment"] = {"density_kg_m3": 1e-6}
    raw["simulator"]["dynamics"].update(
        orbit={"drag": True},
        reentry={"enabled": True, "object_ids": ["a"], "begin_altitude_km": 130.0},
        aerodynamic_heating={"enabled": True, "object_ids": ["a"]},
    )
    return raw


@pytest.mark.parametrize("reason", ["earth_impact", "reentry_min_altitude"])
def test_termination_before_contact_matches_collision_free_arc(tmp_path, reason):
    trial = SimulationSession.from_config(_descending_pair(tmp_path / "trial")).run()
    contact, = trial.payload["collision_events"]
    stop = float(np.nextafter(contact["time_s"], 0.0))
    reference = _descending_pair(tmp_path / "reference", collide=False)
    reference["simulator"].update(duration_s=stop, dt_s=stop)
    paired = _descending_pair(tmp_path / "pair")
    for raw in (reference, paired):
        if reason == "earth_impact":
            raw["simulator"]["termination"] = {"earth_radius_km": 6478.137}
        else:
            raw["simulator"]["dynamics"]["reentry"]["termination"] = {
                "enabled": True, "min_altitude_km": 100.0,
            }
    expected = SimulationSession.from_config(reference).run()
    result = SimulationSession.from_config(paired).run()
    assert expected.summary["termination_reason"] == result.summary["termination_reason"] == reason
    assert result.payload["collision_events"] == []
    np.testing.assert_allclose(result.time_s, expected.time_s, rtol=0, atol=1e-9)
    for oid in ("a", "b"):
        np.testing.assert_allclose(result.truth[oid], expected.truth[oid], rtol=0, atol=1e-9)
    for key in ("reentry_metrics_by_object", "aerodynamic_heating_by_object"):
        for metric, series in expected.payload[key]["a"].items():
            np.testing.assert_allclose(result.payload[key]["a"][metric], series, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("initial", [False, True])
def test_post_contact_pressure_limit_is_not_backdated(tmp_path, initial):
    raw = _descending_pair(tmp_path)
    raw["objects"]["a"]["initial_state"]["velocity_eci_km_s"][0] = -0.1
    raw["objects"]["b"]["initial_state"].update(
        position_eci_km=[6478.191 if initial else 6478.491, 0.0, 0.0], velocity_eci_km_s=[-1.1, 0.0, 0.0],
    )
    raw["simulator"]["dynamics"]["reentry"]["termination"] = {
        "enabled": True, "max_dynamic_pressure_pa": 0.2,
    }
    result = SimulationSession.from_config(raw).run()
    assert result.summary["termination_reason"] == "reentry_dynamic_pressure"
    event, = result.payload["collision_events"]
    assert result.time_s.tolist() == ([0.0] if initial else [0.0, event["time_s"]])
    assert result.time_s[-1] == event["time_s"]
    np.testing.assert_array_equal(result.truth["a"][-1, 3:6], event["post_velocity_eci_km_s"][0])
    pressure = result.payload["reentry_metrics_by_object"]["a"]["dynamic_pressure_pa"]
    assert pressure[-1] > 0.2
    if not initial:
        assert pressure[0] < 0.2


def test_earth_impact_after_contact_uses_the_outgoing_arc(tmp_path):
    raw = _descending_pair(tmp_path / "pair")
    raw["simulator"]["termination"] = {"earth_radius_km": 6477.6}
    result = SimulationSession.from_config(raw).run()
    event, = result.payload["collision_events"]
    reference = _descending_pair(tmp_path / "reference", collide=False)
    width = 1.0 - event["time_s"]
    reference["simulator"].update(duration_s=width, dt_s=width, termination=raw["simulator"]["termination"])
    for i, oid in enumerate(event["object_ids"]):
        reference["objects"][oid]["initial_state"].update(
            position_eci_km=event["position_eci_km"][i],
            velocity_eci_km_s=event["post_velocity_eci_km_s"][i],
        )
    expected = SimulationSession.from_config(reference).run()
    assert result.summary["termination_reason"] == expected.summary["termination_reason"] == "earth_impact"
    assert result.time_s[-1] == pytest.approx(event["time_s"] + expected.time_s[-1], abs=1e-9)
    for oid in ("a", "b"):
        np.testing.assert_allclose(result.truth[oid][-1, :6], expected.truth[oid][-1, :6], rtol=0, atol=1e-9)


def test_no_contact_matches_existing_passive_path(tmp_path):
    enabled = _scenario(tmp_path / "enabled", z_offset_km=0.02)
    ordinary = _scenario(tmp_path / "ordinary", z_offset_km=0.02, collide=False)
    with_collision_model = SimulationSession.from_config(SimulationConfig.from_dict(enabled)).run()
    baseline = SimulationSession.from_config(SimulationConfig.from_dict(ordinary)).run()
    for object_id in ("a", "b"):
        np.testing.assert_allclose(with_collision_model.truth[object_id], baseline.truth[object_id], rtol=0, atol=1e-11)
    payload = json.loads((tmp_path / "enabled" / "master_run_log.json").read_text())
    assert payload["collision_events"] == []


def test_unobstructed_sweep_reuses_full_segment_endpoint(tmp_path, monkeypatch):
    from sim.execution.collisions import SphericalCollisionStepper

    calls = []
    original = SphericalCollisionStepper._propagate

    def trace(self, states, dt_s):
        calls.append((states["a"].t_s, dt_s))
        return original(self, states, dt_s)

    monkeypatch.setattr(SphericalCollisionStepper, "_propagate", trace)
    raw = _scenario(tmp_path, z_offset_km=0.02)
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    assert result.payload["collision_events"] == []
    assert sorted(calls) == [(0., 0.5), (0., 1.)]


def test_rust_collision_backend_matches_python_event_and_state(tmp_path):
    python_raw = _scenario(tmp_path / "python", z_offset_km=0.001, numeric_backend="python")
    rust_raw = _scenario(tmp_path / "rust", z_offset_km=0.001, numeric_backend="rust")
    python_result = SimulationSession.from_config(SimulationConfig.from_dict(python_raw)).run()
    rust_result = SimulationSession.from_config(SimulationConfig.from_dict(rust_raw)).run()
    python_event = json.loads((tmp_path / "python" / "master_run_log.json").read_text())["collision_events"][0]
    rust_event = json.loads((tmp_path / "rust" / "master_run_log.json").read_text())["collision_events"][0]
    assert rust_event["object_ids"] == python_event["object_ids"]
    assert rust_event["time_s"] == pytest.approx(python_event["time_s"], rel=0.0, abs=2e-12)
    for key in (
        "position_eci_km",
        "normal_eci",
        "pre_velocity_eci_km_s",
        "post_velocity_eci_km_s",
    ):
        np.testing.assert_allclose(rust_event[key], python_event[key], rtol=0.0, atol=2e-12)
    assert rust_event["closing_speed_m_s"] == pytest.approx(
        python_event["closing_speed_m_s"], rel=0.0, abs=2e-12
    )
    for object_id in ("a", "b"):
        np.testing.assert_allclose(
            rust_result.truth[object_id], python_result.truth[object_id], rtol=0.0, atol=2e-12
        )
    assert rust_result.summary["collisions"]["count"] == 1


def test_fast_pass_detects_contact_despite_disjoint_sample_endpoints(tmp_path):
    raw = _scenario(tmp_path)
    raw["objects"]["a"]["initial_state"]["velocity_eci_km_s"][0] = 5.0
    raw["objects"]["b"]["initial_state"]["velocity_eci_km_s"][0] = -5.0
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    events = json.loads((tmp_path / "master_run_log.json").read_text())["collision_events"]
    assert len(events) == 1
    assert events[0]["time_s"] == pytest.approx(0.0006, abs=1e-7)
    initial_range = np.linalg.norm(result.truth["b"][0, :3] - result.truth["a"][0, :3])
    final_range = np.linalg.norm(result.truth["b"][-1, :3] - result.truth["a"][-1, :3])
    assert initial_range > 0.004 and final_range > 0.004


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_initial_closing_contact_is_resolved_at_the_boundary(tmp_path, backend):
    raw = _scenario(tmp_path, numeric_backend=backend)
    for oid, sign in (("a", -1), ("b", 1)):
        raw["objects"][oid]["initial_state"].update(
            position_eci_km=[7000.0, 0.0, sign * 0.002],
            velocity_eci_km_s=[0.0, 7.5, -sign * 5.0],
        )
    result = SimulationSession.from_config(raw).run()
    event, = result.payload["collision_events"]
    assert event["time_s"] == 0.0
    assert event["closing_speed_m_s"] == 10_000.0
    assert result.truth["a"][-1, 2] < result.truth["b"][-1, 2]


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_fast_contact_just_before_sample_does_not_overlap_next_step(tmp_path, backend):
    raw = _scenario(tmp_path, numeric_backend=backend)
    # A 6 m gap closes at 10 km/s about 40 ps before the first sample.
    step = 0.00060000004
    raw["simulator"].update(duration_s=2 * step, dt_s=step)
    for oid, sign in (("a", -1), ("b", 1)):
        raw["objects"][oid]["initial_state"].update(
            position_eci_km=[7000.0, 0.0, sign * 0.005],
            velocity_eci_km_s=[0.0, 7.5, -sign * 5.0],
        )
    result = SimulationSession.from_config(raw).run()
    event, = result.payload["collision_events"]
    assert event["time_s"] == pytest.approx(0.0006, abs=1e-11)
    assert result.truth["b"][1, 2] - result.truth["a"][1, 2] > 0.004
    assert result.truth["b"][-1, 2] - result.truth["a"][-1, 2] == pytest.approx(0.010, abs=1e-9)


def test_equal_mass_head_on_contact_exchanges_normal_speeds(tmp_path):
    raw = _scenario(tmp_path)
    raw["objects"]["b"]["specs"]["mass_kg"] = 100.0
    SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    event = json.loads((tmp_path / "master_run_log.json").read_text())["collision_events"][0]
    before = np.asarray(event["pre_velocity_eci_km_s"])
    after = np.asarray(event["post_velocity_eci_km_s"])
    assert after[0, 0] == pytest.approx(before[1, 0], abs=1e-9)
    assert after[1, 0] == pytest.approx(before[0, 0], abs=1e-9)


@pytest.mark.parametrize("change, message", [
    (lambda raw: raw["objects"]["b"].update(runtime_profile="flight_software"), "trajectory_only"),
    (lambda raw: raw["simulator"]["dynamics"]["attitude"].update(enabled=True), "attitude.enabled=false"),
    (lambda raw: raw["simulator"]["execution"].update(policy="parallel"), "serial object execution"),
    (lambda raw: raw["simulator"]["collisions"]["radii_m"].update(b=-1.0), "positive radii"),
])
def test_unsupported_collision_envelopes_fail_validation(tmp_path, change, message):
    raw = _scenario(tmp_path)
    raw["simulator"]["execution"] = {"policy": "serial"}
    change(raw)
    with pytest.raises(ValueError, match=message):
        scenario_config_from_dict(raw)


def test_collision_step_advances_short_owner_interval(tmp_path):
    raw = _scenario(tmp_path, z_offset_km=0.02)
    duration = 5e-13
    raw["simulator"].update(duration_s=duration, dt_s=duration)
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    assert result.truth["a"][-1, 1] == pytest.approx(7.5 * duration, abs=1e-22)
