from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.api import SimulationConfig, SimulationSession
from sim.flight_software import DockingMechanismCommand, DockingPortMeasurement
from sim.flight_software.schemas import from_primitive, to_primitive


def run_example(output, configure=None):
    root = Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((root / "examples/configs/public_docking_flight_software.yaml").read_text())
    raw["outputs"]["output_dir"] = str(output)
    if configure is not None:
        configure(raw)
    result = SimulationSession.from_config(SimulationConfig.from_dict(raw)).run()
    evidence = json.loads((output / "docking.json").read_text())
    return result, evidence


def test_two_stacks_dock_through_typed_sensors_and_hardware(tmp_path):
    result, dock = run_example(tmp_path)
    assert dock["summary"]["phase"] == "mated"
    assert [row["event"] for row in dock["events"]] == ["first_contact", "soft_capture", "hard_mate"]
    first, capture, mate = dock["events"]
    assert capture["capture_armed"] and mate["hard_mate_requested"]
    assert dock["samples"][0]["lateral_m"] > .05
    assert first["lateral_m"] < .002
    assert dock["samples"][0]["angle_rad"] > .09
    assert first["angle_rad"] < .001
    assert mate["time_s"] < 19.
    joined = [row["offset_receiver_m"] for row in dock["samples"] if row["phase"] == "mated"]
    np.testing.assert_allclose(joined, np.broadcast_to(joined[0], (len(joined), 3)), atol=1e-8, rtol=0)
    assert result.summary["thrust_stats"]["chaser"]["total_dv_m_s"] > 0.
    with sqlite3.connect(tmp_path / "review/run.sqlite") as conn:
        assert conn.execute("""
            SELECT DISTINCT object_id FROM fsw_input_events
            WHERE json_extract(detail_json, '$.payload.measurement_type') = 'docking_port.v1'
            ORDER BY object_id
        """).fetchall() == [("chaser",), ("target",)]
        assert conn.execute("""
            SELECT DISTINCT object_id FROM actuator_realization
            WHERE actuator_id = 'wrench' AND (
                abs(realized_torque_x_n_m) + abs(realized_torque_y_n_m) + abs(realized_torque_z_n_m) > 0
            ) ORDER BY object_id
        """).fetchall() == [("chaser",), ("target",)]
        assert conn.execute("""
            SELECT DISTINCT object_id FROM actuator_device_state
            WHERE actuator_id = 'docking' AND field_name = 'request_hard_mate' AND value_integer = 1
            ORDER BY object_id
        """).fetchall() == [("chaser",), ("target",)]
        assert conn.execute("""
            SELECT DISTINCT object_id FROM fsw_diagnostic_fields
            WHERE topic = 'oel.example.docking.v1' AND field_name = 'mode' AND value_text = 'docked'
            ORDER BY object_id
        """).fetchall() == [("chaser",), ("target",)]
        assert conn.execute("""
            SELECT DISTINCT lower(disposition) FROM actuator_command_receipts
        """).fetchall() in [[("accepted",)], [("commanddisposition.accepted",)]]


@pytest.mark.parametrize("object_id", ["chaser", "target"])
def test_hard_mate_requires_both_stack_requests(tmp_path, object_id):
    def withhold_request(raw):
        raw["objects"][object_id]["flight_software"]["params"]["request_hard_mate"] = False

    _, dock = run_example(tmp_path, withhold_request)
    assert dock["summary"]["phase"] == "captured"
    assert [row["event"] for row in dock["events"]] == ["first_contact", "soft_capture"]


def test_receiver_without_arm_prevents_closing(tmp_path):
    def withhold_arm(raw):
        raw["objects"]["target"]["flight_software"]["params"]["arm_capture"] = False
        raw["simulator"]["duration_s"] = 6.

    _, dock = run_example(tmp_path, withhold_arm)
    assert not dock["events"]
    assert dock["samples"][-1]["gap_m"] > .3


def test_docking_packets_round_trip():
    port = DockingPortMeasurement(
        (.1, .2, .3), (0., 0., -.04), (0., 0., 0.), (0., 0., 0.),
        ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), "approach", True,
    )
    command = DockingMechanismCommand(request_hard_mate=True)
    for packet in (port, command):
        assert from_primitive(type(packet), to_primitive(packet)) == packet


@pytest.mark.parametrize("duration_s", [0.4e-9, 1.6e-9])
def test_commanded_docking_consumes_exact_owner_duration(tmp_path, duration_s):
    def short_interval(raw):
        raw["simulator"].update(duration_s=duration_s, dt_s=duration_s)

    result, _ = run_example(tmp_path, short_interval)
    # The receiver coasts from y=0 at 7.5 km/s. Neither rounding to zero
    # nor advancing for two nanoseconds is the requested physical interval.
    assert result.truth["target"][-1, 1] == pytest.approx(7.5 * duration_s, abs=1e-19)


def test_commanded_contact_samples_stop_at_owner_endpoint(tmp_path):
    def early_contact(raw):
        raw["simulator"].update(duration_s=1/60, dt_s=1/60)
        raw["objects"]["target"]["initial_state"]["angular_rate_body_rad_s"] = [0, 0, 0]
        raw["objects"]["chaser"]["initial_state"].update(
            position_eci_km=[7000, 0, 0.0010005], velocity_eci_km_s=[0, 7.5, -0.0001],
            attitude_quat_bn=[0, 1, 0, 0],
        )

    _, evidence = run_example(tmp_path, early_contact)
    assert evidence["events"][0]["event"] == "first_contact"
    times = [row["time_s"] for row in evidence["samples"]]
    assert times[-1] == 1/60
    assert np.all(np.diff(times) > 0)


def test_commanded_docking_honors_probe_startup_delay(tmp_path):
    def delayed_probe(raw):
        raw["simulator"].update(duration_s=0.1, dt_s=0.1)
        raw["objects"]["chaser"]["initial_state"]["initialization_delay_s"] = 0.075

    result, _ = run_example(tmp_path, delayed_probe)
    # The task at 50 ms queues a command. Physical realization must wait
    # until 75 ms, while the receiver can actuate from the initial tick.
    with sqlite3.connect(tmp_path / "review/run.sqlite") as conn:
        starts = dict(conn.execute(
            "SELECT object_id, MIN(interval_start_ns) FROM actuator_realization GROUP BY object_id"
        ))
    assert starts == {"chaser": 75_000_000, "target": 0}
    assert result.summary["thrust_stats"]["chaser"]["total_dv_m_s"] > 0.


def _centered_approach(raw, duration_s, max_step_s=0.005):
    raw["simulator"]["docking"]["max_step_s"] = max_step_s
    raw["simulator"].update(duration_s=duration_s, dt_s=duration_s)
    raw["objects"]["target"]["initial_state"]["angular_rate_body_rad_s"] = [0, 0, 0]
    raw["objects"]["chaser"]["initial_state"].update(
        position_eci_km=[7000, 0, 0.0010005], velocity_eci_km_s=[0, 7.5, -0.0001],
        attitude_quat_bn=[0, 1, 0, 0],
    )


@pytest.mark.parametrize("max_step_s", [0.005, 0.0002])
@pytest.mark.parametrize("arm_starts", [False, True])
def test_capture_uses_commands_valid_at_contact_boundary(tmp_path, monkeypatch, arm_starts, max_step_s):
    from dataclasses import replace

    from sim.flight_software.contracts import ValidityInterval
    from sim.flight_software.docking_example import CooperativeDockingStack

    step = CooperativeDockingStack.step

    def scheduled_arm(self, batch):
        output = step(self, batch)
        command = next(item for item in output.commands if item.actuator_id == "docking")
        if self.role == "receiver":
            now = batch.invocation_time
            hit = replace(now, ticks=5_000_000 // now.tick_period_ns)
            window = ValidityInterval(hit, command.validity.expires_at) if arm_starts else ValidityInterval(now, hit)
            command = replace(command, validity=window)
        # Coast so the 0.5 mm gap closes at 0.1 m/s at the 5 ms boundary.
        return replace(output, commands=(command,))

    monkeypatch.setattr(CooperativeDockingStack, "step", scheduled_arm)
    _, dock = run_example(tmp_path, lambda raw: _centered_approach(raw, 0.005, max_step_s))
    first = dock["events"][0]
    assert first["time_s"] == 0.005
    assert first["capture_armed"] is arm_starts
    assert [row["event"] for row in dock["events"]] == ["first_contact"] + (["soft_capture"] if arm_starts else [])


@pytest.mark.parametrize(("valid_ms", "dwell_ms", "mate_ms"), [
    (2, 2, None),   # Ten 0.2 ms steps reach expiry despite floating-point drift.
    (5, 5, None),   # Expires exactly when the lock would otherwise occur.
    (10, 5, 55),    # Both requests remain active.
    (50, 50, 100),  # Receiver renews without an interruption at 100 ms.
    (45, 50, None), # A gap before renewal resets the dwell.
])
def test_hard_mate_uses_current_requests_at_both_dwell_boundaries(tmp_path, monkeypatch, valid_ms, dwell_ms, mate_ms):
    from dataclasses import replace

    from sim.flight_software.contracts import ValidityInterval
    from sim.flight_software.docking_example import CooperativeDockingStack

    step = CooperativeDockingStack.step

    def scheduled_request(self, batch):
        output = step(self, batch)
        command = next(item for item in output.commands if item.actuator_id == "docking")
        if self.role == "receiver" and command.payload.request_hard_mate:
            now = batch.invocation_time
            expiry = replace(now, ticks=now.ticks + valid_ms * 1_000_000 // now.tick_period_ns)
            command = replace(command, validity=ValidityInterval(now, expiry))
        return replace(output, commands=(command,))

    def centered(raw):
        _centered_approach(raw, 0.06 if dwell_ms <= 5 else 0.11, 0.0002 if dwell_ms == 2 else 0.005)
        raw["simulator"]["docking"]["hard_mate"].update(position_m=0.02, speed_m_s=0.14, dwell_s=dwell_ms / 1000)

    monkeypatch.setattr(CooperativeDockingStack, "step", scheduled_request)
    _, dock = run_example(tmp_path, centered)
    # Both stacks request at 50 ms. The command bus excludes the expiry tick.
    assert [row["event"] for row in dock["events"][:2]] == ["first_contact", "soft_capture"]
    if mate_ms is None:
        assert dock["summary"]["phase"] == "captured"
    else:
        mate = dock["events"][-1]
        assert mate["event"] == "hard_mate"
        assert mate["time_s"] == pytest.approx(mate_ms / 1000, abs=1e-12)
        assert mate["hard_mate_requested"]
