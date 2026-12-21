"""Strict extraction of native U1 prediction components for ORBINT scoring."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.measurement_prediction import predict_measurements
from sim.estimation.measurement_signals import (
    predict_gnss_code,
    predict_laser_signal,
    predict_radio_signal,
    predict_signal,
)
from sim.estimation.tracking_measurements import TrackingMeasurementModel
from sim.orbint.comparison_observables import extract_observable
from sim.pro_tracking_od.continuous import validate_problem
from sim.tests.test_continuous_tracking_od import dynamics
from sim.tests.test_tracking_measurement_evidence import STATE, migrated

ROOT = Path(__file__).resolve().parents[2]
RADIO = runpy.run_path(str(ROOT / "examples/tracking_od/radio_pass.py"))
GNSS = runpy.run_path(str(ROOT / "examples/tracking_od/spaceborne_gnss.py"))


def _trajectory(state=STATE):
    return {
        "object_id": "OEL-SAT",
        "center": "EARTH",
        "frame": "EME2000",
        "times_s": [0.0],
        "states": [np.asarray(state, dtype=float).tolist()],
    }


def _ground_packet():
    raw = migrated("ground")
    _, groups, _, model, _ = validate_problem(raw)
    row = copy.deepcopy(groups[0]["epoch_rows"][0])
    row.update(available_s=0.0, partition="fit")
    return predict_measurements(model, _trajectory(raw["initial_state"]), [row], issue_cutoff_s=0.0)


def _signal_packet(packet):
    assert packet["sha256"] == canonical_digest({k: v for k, v in packet.items() if k != "sha256"})
    return packet


def _fixed_spacecraft(_time_s):
    return np.array([7000.0, 0.0, 0.0])


def test_ground_component_uses_owner_value_units_period_and_provenance():
    packet = _ground_packet()
    result = extract_observable(
        packet, measurement_id=packet["rows"][0]["measurement_id"], component="azimuth_deg", profile="ground"
    )
    row = packet["rows"][0]
    assert result["schema"] == "oel.orbint.comparison_observable.v1"
    assert result["profile"] == "ground"
    assert result["value"] == row["predicted"][0]
    assert result["units"] == "deg"
    assert result["period"] == 360.0
    assert result["epoch_s"] == row["time_s"]
    assert result["request_sha256"] == row["provenance"]["request_sha256"]
    assert result["corrections"] == row["corrections"]
    assert result["packet_sha256"] == packet["sha256"]


def test_native_pv_and_optical_components_are_strictly_named():
    model = TrackingMeasurementModel(dynamics(), inertial_frame="EME2000", target="OEL-SAT")
    pv = {
        "kind": "pv",
        "measurement_id": "pv-0",
        "time_s": 0.0,
        "vector": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
        "covariance": (np.eye(6) * 1.0e-6).tolist(),
        "available_s": 0.0,
    }
    optical = {
        "kind": "optical",
        "measurement_id": "optical-0",
        "measurement_semantics": "reduced_geometric",
        "time_s": 0.0,
        "time_jd_utc": 2459580.5,
        "time_system": "UTC",
        "inertial_frame": "EME2000",
        "observer_id": "CAM-1",
        "observer_eci_km": [6378.137, 0.0, 0.0],
        "ra_deg": 12.0,
        "dec_deg": -3.0,
        "angular_covariance_deg2": (np.eye(2) * 1.0e-8).tolist(),
        "available_s": 0.0,
    }
    packet = predict_measurements(model, _trajectory([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]), [pv, optical])
    x = extract_observable(packet, measurement_id="pv-0", component="vx_km_s", profile="pv")
    ra = extract_observable(packet, measurement_id="optical-0", component="ra_deg", profile="optical")
    assert x["units"] == "km/s" and x["period"] is None
    assert ra["units"] == "deg" and ra["period"] == 360.0
    with pytest.raises(ValueError, match="unsupported pv component"):
        extract_observable(packet, measurement_id="pv-0", component="range_km", profile="pv")


def test_radio_and_laser_signal_components_use_real_owner_packets():
    receiver = RADIO["station"]("A", [1.0, 0.16, 0.0])
    radio_row = RADIO["observation"](0.0, receiver)
    radio = _signal_packet(predict_radio_signal(radio_row, _fixed_spacecraft, epoch_jd_utc=RADIO["JD"]))
    result = extract_observable(radio, measurement_id="radio-0", component="range", profile="radio")
    assert result["units"] == "km" and result["period"] is None
    request = {
        "profile": "laser",
        "epoch_jd_utc": 2460000.5,
        "epoch_event": 1,
        "station_ecef_km": [6378.0, 0.0, 0.0],
    }
    laser = _signal_packet(
        predict_laser_signal(request, state_at_jd_utc=lambda _jd: np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]))
    )
    one_way = extract_observable(laser, measurement_id="laser-0", component="one_way_range", profile="laser")
    two_way = extract_observable(laser, measurement_id="laser-0", component="two_way_range", profile="laser")
    assert one_way["value"] == pytest.approx(299792.458 * laser["values"][0]["value"] / 2.0)
    assert two_way["value"] == pytest.approx(one_way["value"])
    assert one_way["units"] == "km" and one_way["provenance"]["derived_one_way"] is True


def test_camera_and_gnss_signal_components_have_expected_identity_and_period():
    from sim.estimation.deep_space_tracking import endpoint_from_callable

    observer = endpoint_from_callable("receiver", lambda t: [t, 0, 0, 1, 0, 0], coverage_s=(-10, 50))
    target = endpoint_from_callable("beacon", lambda t: [100, 0, 1000, 0, 0, 0], coverage_s=(-10, 50))
    camera = predict_signal(
        dict(profile="camera", receive_s=40, rotation=np.eye(3).tolist(), available_s=1, issue_cutoff_s=1),
        target=target,
        observer=observer,
    )
    azimuth = extract_observable(camera, measurement_id="camera-0", component="azimuth", profile="camera")
    assert azimuth["units"] == "rad" and azimuth["period"] == pytest.approx(2.0 * np.pi)
    epochs, product, _, truth = GNSS["fixture"](("G",))
    gnss = _signal_packet(predict_gnss_code(epochs[0], product, truth[0, :3] * 1000.0, 120.0))
    sv = gnss["values"][0]["sv"]
    code = extract_observable(gnss, measurement_id="gnss-0", component=f"{sv}_code_m", profile="gnss_code")
    assert code["units"] == "m" and code["period"] is None and code["provenance"]["sv"] == sv


def test_extractor_rejects_digest_changes_simulation_missing_and_invalid_rows():
    packet = _ground_packet()
    altered = copy.deepcopy(packet)
    altered["rows"][0]["predicted"][0] += 1.0
    with pytest.raises(ValueError, match="digest mismatch"):
        extract_observable(
            altered, measurement_id=packet["rows"][0]["measurement_id"], component="azimuth_deg", profile="ground"
        )
    simulated = copy.deepcopy(packet)
    simulated["sensor_simulation"]["enabled"] = True
    simulated["sha256"] = canonical_digest({k: v for k, v in simulated.items() if k != "sha256"})
    with pytest.raises(ValueError, match="simulated"):
        extract_observable(
            simulated, measurement_id=packet["rows"][0]["measurement_id"], component="azimuth_deg", profile="ground"
        )
    unavailable = copy.deepcopy(packet)
    unavailable["rows"][0].update(status="unavailable", mask=False, valid=None)
    unavailable["sha256"] = canonical_digest({k: v for k, v in unavailable.items() if k != "sha256"})
    with pytest.raises(ValueError, match="unavailable"):
        extract_observable(
            unavailable, measurement_id=packet["rows"][0]["measurement_id"], component="azimuth_deg", profile="ground"
        )
