"""Analytical checks for the generic four-site port, independent of hardware."""

import json
from math import cos, sin
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.api import SimulationConfig, SimulationSession
from sim.config.scenario.docking import normalize_docking
from sim.dynamics.docking import DockingInterface


def _interface(*, receiver_radius_m=0.2):
    return DockingInterface(normalize_docking({
        "enabled": True,
        "probe": {"object_id": "probe", "offset_body_m": [0, 0, 0.5], "radius_m": 0.2},
        "receiver": {"object_id": "receiver", "offset_body_m": [0, 0, 0.5], "radius_m": receiver_radius_m},
        "contact_stiffness_n_m": 1500,
        "contact_damping_n_s_m": 25,
        "max_compression_m": 0.025,
        "max_step_s": 0.005,
    }))


def _opposed_pair(twist_rad=0.0):
    pair = np.zeros((2, 13))
    pair[1, 6] = 1.0
    # Rotate the opposed probe about the receiver normal. The ring remains
    # centered at a compression of 10 mm for every twist.
    pair[0, 6:10] = [0, cos(twist_rad / 2), sin(twist_rad / 2), 0]
    pair[0, 2] = 0.00099
    return pair


@pytest.mark.parametrize("twist_rad", [0.0, 0.03, 0.05, 0.4])
def test_equal_radius_ring_retains_all_four_rim_contacts(twist_rad):
    interface = _interface()
    pair = _opposed_pair(twist_rad)
    geometry = interface.geometry(pair)
    forces, torques, loads, *_ = interface.wrenches(pair, geometry, captured=False)

    # Symmetry gives 1500 N/m * 0.01 m at each site and zero net moment.
    # Contact search and the force law both need to include the closed rim.
    assert geometry.clearance_m <= 0
    np.testing.assert_allclose(loads, [15] * 4, atol=1e-11, rtol=0)
    np.testing.assert_allclose(forces, [[0, 0, 60], [0, 0, -60]], atol=1e-11, rtol=0)
    np.testing.assert_allclose(torques, 0, atol=1e-12, rtol=0)


def test_tilted_rim_retains_symmetric_load_at_orbital_radius():
    interface = _interface()
    pair = _opposed_pair()
    # Rotate the centered pair together about +Y, then translate to orbit.
    angle = 0.6
    c, s = cos(angle / 2), sin(angle / 2)
    pair[1, 6:10] = [c, 0, s, 0]
    pair[0, 6:10] = [0, c, 0, -s]
    pair[0, :3] = 0.00099 * np.array([sin(angle), 0., cos(angle)])
    pair[:, 0] += 7000.
    geometry = interface.geometry(pair)
    forces, torques, loads, *_ = interface.wrenches(pair, geometry, captured=False)
    np.testing.assert_allclose(loads, [15.] * 4, atol=2e-6, rtol=0)
    assert np.linalg.norm(forces[0]) == pytest.approx(60., abs=8e-6)
    np.testing.assert_allclose(torques, 0., atol=1e-7, rtol=0)

    # The translation along X must not hide a resolvable Y miss.
    pair[0, 1] = (0.4 + 1e-12) / 1000
    assert interface.geometry(pair).clearance_m > 0.


def test_ring_beyond_receiver_edge_has_no_contact():
    interface = _interface()
    pair = _opposed_pair()
    # The closest site is outside by 1 pm, well above transformation roundoff.
    pair[0, 0] = (0.4 + 1e-12) / 1000
    geometry = interface.geometry(pair)
    forces, torques, loads, *_ = interface.wrenches(pair, geometry, captured=False)
    assert geometry.clearance_m > 0
    for value in (forces, torques, loads):
        np.testing.assert_array_equal(value, 0)


@pytest.mark.parametrize(("speed_m_s", "expected_load_n"), [(-0.1, 21.25), (0.8, 0.0)])
def test_rotating_single_rim_contact_and_unilateral_unloading(speed_m_s, expected_load_n):
    interface = _interface(receiver_radius_m=0.25)
    pair = _opposed_pair()
    pair[0, 0] = 0.45 / 1000
    pair[0, 5] = speed_m_s / 1000
    pair[:, 11] = [0.25, -0.4]

    # Only probe -X reaches the disk, at receiver +X. Both angular velocities
    # point along inertial -Y, so the probe site moves down at 0.25*0.2 m/s
    # and the receiving plane moves up there at 0.4*0.25 m/s. Thus the gap
    # rate is -0.25 or +0.65 m/s. The damper cannot pull on the departing site.
    geometry = interface.geometry(pair)
    forces, torques, loads, *_ = interface.wrenches(pair, geometry, captured=False)
    assert geometry.gap_rates_m_s[2] == pytest.approx(speed_m_s - 0.15, abs=1e-14)
    np.testing.assert_allclose(loads, [0, 0, expected_load_n, 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(forces[:, 2], [expected_load_n, -expected_load_n], atol=1e-12, rtol=0)
    # Opposite normals acting on opposite sides of the two centers give
    # moments of the same sign, with different lever arms.
    moments = expected_load_n * np.array([[0, 0.2, 0], [0, 0.25, 0]])
    np.testing.assert_allclose(torques, moments, atol=1e-12, rtol=0)


def _torsional_capture(output_dir):
    example = Path(__file__).resolve().parents[2] / "examples/configs/public_docking_capture.yaml"
    case = yaml.safe_load(example.read_text())
    case["scenario_name"] = "torsional_capture_reference"
    case["outputs"]["output_dir"] = str(output_dir)
    case["simulator"].update(duration_s=0.8, dt_s=0.05)
    docking = case["simulator"]["docking"]
    docking.update(max_step_s=0.0025, numeric_backend="rust")
    docking["latch"].update(angular_stiffness_n_m_rad=250, angular_damping_n_m_s_rad=20)
    for body, inertia in (("chaser", 15), ("target", 30)):
        case["objects"][body]["specs"]["mass_properties"]["inertia_kg_m2"][2][2] = inertia
    probe = case["objects"]["chaser"]["initial_state"]
    probe["attitude_quat_bn"] = [0, cos(0.02), sin(0.02), 0]
    probe["position_eci_km"][2] = 0.00101
    return case


def test_soft_capture_follows_free_torsional_oscillation(tmp_path):
    case = _torsional_capture(tmp_path)
    result = SimulationSession.from_config(SimulationConfig.from_dict(case)).run()
    evidence = json.loads((tmp_path / "docking.json").read_text())
    assert [event["event"] for event in evidence["events"]] == ["first_contact", "soft_capture"]
    capture_s = evidence["events"][1]["time_s"]

    # Neither central gravity nor the frictionless ring transmits a twisting
    # moment. The relative twist has reduced inertia 15*30/(15+30) = 10,
    # hence theta'' + 2 theta' + 25 theta = 0, from 0.04 rad at rest.
    def oscillator(elapsed_s):
        frequency = np.sqrt(24)
        phase = frequency * elapsed_s
        envelope = 0.04 * np.exp(-elapsed_s)
        return (envelope * (np.cos(phase) + np.sin(phase) / frequency),
                -25 * envelope * np.sin(phase) / frequency)

    rows = [row for row in evidence["samples"] if row["phase"] == "captured"]
    elapsed = np.array([row["time_s"] for row in rows]) - capture_s
    assert elapsed[-1] > np.pi / np.sqrt(24)  # Include reversal of the twist rate.
    angle, rate = oscillator(elapsed)
    probe_moment = -250 * angle - 20 * rate
    # At h=2.5 ms, RK4's accumulated modal truncation scale is
    # 0.04 * (5*t) * (5*h)^4 / 120 < 4e-11 rad over this interval.
    np.testing.assert_allclose([row["rotation_error_eci_rad"][2] for row in rows], angle, atol=2e-10, rtol=0)
    for body, sign in (("probe", 1), ("receiver", -1)):
        actual = [row[f"{body}_torque_about_com_eci_n_m"][2] for row in rows]
        np.testing.assert_allclose(actual, sign * probe_moment, atol=1e-7, rtol=0)

    # Zero total angular momentum partitions relative rate in inverse
    # proportion to inertia. Probe body +Z is opposite inertial +Z.
    _, relative_rate = oscillator(np.maximum(result.time_s - capture_s, 0))
    for body, fraction in (("chaser", 2 / 3), ("target", 1 / 3)):
        np.testing.assert_allclose(result.truth[body][:, 12], -fraction * relative_rate, atol=2e-9, rtol=0)
