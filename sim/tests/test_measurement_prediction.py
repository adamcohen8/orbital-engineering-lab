"""Checks for as-issued native measurement prediction used by ORBINT."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from sim.data_io.contracts import Trajectory
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.measurement_prediction import (
    MeasurementPredictionRequest,
    predict_measurements,
    validate_prediction_request,
)
from sim.estimation.tracking_measurements import TrackingMeasurementModel
from sim.frame_time import parse_epoch
from sim.pro_tracking_od.continuous import validate_problem
from sim.tests.test_continuous_tracking_od import dynamics
from sim.tests.test_tracking_measurement_evidence import STATE, migrated


def _trajectory(state=STATE, *, frame="EME2000", time_s=0.0):
    return {
        "object_id": "OEL-SAT",
        "center": "EARTH",
        "frame": frame,
        "times_s": [time_s],
        "states": [np.asarray(state, dtype=float).tolist()],
    }


def _ground_request():
    raw = migrated("ground")
    _, groups, _, model, _ = validate_problem(raw)
    row = copy.deepcopy(groups[0]["epoch_rows"][0])
    return model, row, raw["initial_state"]


def test_ground_prediction_uses_owner_and_preserves_units_without_observation():
    model, row, state = _ground_request()
    expected = model.simulate(row, np.asarray(state, dtype=float))
    request = copy.deepcopy(row)
    request.update(available_s=0.0, partition="fit")

    result = predict_measurements(model, _trajectory(state), [request], issue_cutoff_s=0.0, include_jacobian=True)

    assert result["schema"] == "oel.measurement_prediction.v1"
    out = result["rows"][0]
    assert out["status"] == "predicted"
    assert out["valid"] is True
    np.testing.assert_allclose(out["predicted"], expected, rtol=0, atol=1e-12)
    assert out["components"] == ["azimuth_deg", "elevation_deg", "range_km"]
    assert out["units"] == ["deg", "deg", "km"]
    assert out["corrections"][0]["name"] == "reduced_geometry"
    assert "source" not in out["corrections"][0]
    assert out["partition"] == "fit" and out["available_s"] == 0.0
    assert len(out["jacobian"]) == 3 and len(out["jacobian"][0]) == 6
    assert "source_sha256" not in out["provenance"]
    assert "record_sha256" not in out["provenance"]
    serialized = json.dumps(result, allow_nan=False)
    assert "native_observed" not in serialized and "source_record" not in serialized
    packet_without_digest = {key: value for key, value in result.items() if key != "sha256"}
    assert result["sha256"] == canonical_digest(packet_without_digest)


def test_changed_observation_cannot_change_prediction_or_packet():
    model, row, state = _ground_request()
    first = copy.deepcopy(row)
    second = copy.deepcopy(row)
    # Alter both measured values and their file and record digests.
    from sim.observation_contracts import tracking_record_digest

    second["source_sha256"] = "a" * 64
    second["values"] = {name: 1.0e9 for name in second["components"]}
    second["vector"] = [1.0e9] * len(second["components"])
    first["available_s"] = second["available_s"] = 0.0
    second["record_sha256"] = tracking_record_digest(second)
    one = predict_measurements(model, _trajectory(state), [first], issue_cutoff_s=0.0)
    two = predict_measurements(model, _trajectory(state), [second], issue_cutoff_s=0.0)
    assert one["sha256"] == two["sha256"]
    assert one["rows"] == two["rows"]
    assert one["rows"][0]["provenance"]["request_sha256"] == two["rows"][0]["provenance"]["request_sha256"]
    assert two["sha256"] == canonical_digest({key: value for key, value in two.items() if key != "sha256"})


def test_forecast_request_can_omit_ground_observed_values():
    model, row, state = _ground_request()
    request = copy.deepcopy(row)
    request.pop("values")
    request.pop("vector")
    request.update(available_s=0.0)
    result = predict_measurements(model, _trajectory(state), [request], issue_cutoff_s=0.0)
    assert result["rows"][0]["status"] == "predicted"


def test_seeded_sensor_simulation_is_separate_and_reproducible():
    model, row, state = _ground_request()
    request = copy.deepcopy(row)
    request.update(available_s=0.0)
    first = predict_measurements(
        model, _trajectory(state), [request], issue_cutoff_s=0.0, simulate_sensor=True, sensor_seed=42
    )
    second = predict_measurements(
        model, _trajectory(state), [request], issue_cutoff_s=0.0, simulate_sensor=True, sensor_seed=42
    )
    other = predict_measurements(
        model, _trajectory(state), [request], issue_cutoff_s=0.0, simulate_sensor=True, sensor_seed=43
    )
    assert first["rows"][0]["predicted"] == second["rows"][0]["predicted"]
    assert first["rows"][0]["simulated"] == second["rows"][0]["simulated"]
    assert first["rows"][0]["simulated"] != other["rows"][0]["simulated"]
    assert first["rows"][0]["simulation"]["kind"] == "synthetic_native_gaussian"
    assert "simulated" not in predict_measurements(model, _trajectory(state), [request])["rows"][0]
    with pytest.raises(ValueError, match="requires an explicit sensor_seed"):
        predict_measurements(model, _trajectory(state), [request], simulate_sensor=True)


def test_as_of_and_masks_never_call_physics_for_unavailable_rows():
    model, row, state = _ground_request()
    early = copy.deepcopy(row)
    early.update(measurement_id="early", available_s=0.0, partition="fit")
    late = copy.deepcopy(row)
    late.update(measurement_id="late", available_s=10.0, partition="holdout")
    masked = copy.deepcopy(row)
    masked.update(measurement_id="masked", available_s=0.0, mask=False, partition="excluded")
    unknown = copy.deepcopy(row)
    unknown.update(measurement_id="unknown", partition="unassigned")

    result = predict_measurements(model, _trajectory(state), [unknown, masked, late, early], issue_cutoff_s=0.0)

    assert [r["measurement_id"] for r in result["rows"]] == ["early", "late", "masked", "unknown"]
    assert [r["status"] for r in result["rows"]] == ["predicted", "unavailable", "masked", "unavailable"]
    assert result["rows"][1]["valid"] is None and result["rows"][2]["valid"] is None
    assert "predicted" not in result["rows"][1] and "predicted" not in result["rows"][3]
    assert result["summary"] == {"requested": 4, "predicted": 1, "masked": 1, "unavailable": 2}


def test_missed_pass_is_a_declared_mask_not_a_physical_prediction():
    model, row, state = _ground_request()
    row.update(mask=False, mask_reason="missed_pass", partition="excluded")
    result = predict_measurements(model, _trajectory(state), [row], issue_cutoff_s=0.0)
    assert result["rows"][0]["status"] == "masked"
    assert result["rows"][0]["reason"] == "missed_pass"
    assert "predicted" not in result["rows"][0]


def test_optical_moving_observer_and_cartesian_control_prediction():
    model = TrackingMeasurementModel(dynamics(), inertial_frame="EME2000", target="OEL-SAT")
    control_state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    optical = {
        "kind": "optical",
        "measurement_id": "camera-0",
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
    pv = {
        "kind": "pv",
        "measurement_id": "control-0",
        "time_s": 0.0,
        "vector": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
        "covariance": (np.eye(6) * 1.0e-6).tolist(),
        "available_s": 0.0,
    }
    result = predict_measurements(model, _trajectory(control_state), [optical, pv], issue_cutoff_s=0.0)
    camera, control = result["rows"]
    assert camera["components"] == ["ra_deg", "dec_deg"]
    assert camera["units"] == ["deg", "deg"]
    assert control["components"] == ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"]
    np.testing.assert_allclose(control["predicted"], pv["vector"], rtol=0, atol=0.0)


def test_validation_requires_named_frame_exact_state_and_boolean_mask():
    model, row, state = _ground_request()
    with pytest.raises(ValueError, match="named physical frame"):
        predict_measurements(model, _trajectory(state, frame="ECI"), [row])
    missing = copy.deepcopy(row)
    missing["time_s"] = 1.0
    with pytest.raises(ValueError, match="no retained state"):
        predict_measurements(model, _trajectory(state), [missing])
    bad_mask = copy.deepcopy(row)
    bad_mask["mask"] = [True, False]
    with pytest.raises(ValueError, match="mask must be boolean"):
        validate_prediction_request([bad_mask])


def test_validated_trajectory_object_is_accepted_without_interpolation():
    model, row, state = _ground_request()
    trajectory = Trajectory(
        object_id="OEL-SAT",
        center="EARTH",
        frame="EME2000",
        epoch=parse_epoch("2000-01-01T12:00:00Z", "UTC"),
        times_s=np.array([0.0]),
        states=np.asarray([state], dtype=float),
    )
    request = copy.deepcopy(row)
    request.pop("values")
    request.pop("vector")
    result = predict_measurements(model, trajectory, [request])
    assert result["rows"][0]["status"] == "predicted"


def test_typed_request_helper_and_frame_mismatch():
    model, row, state = _ground_request()
    helper = MeasurementPredictionRequest("ground-0", 0.0, "ground", available_s=0.0, partition="fit")
    mapping = helper.to_mapping()
    assert mapping["measurement_id"] == "ground-0" and mapping["kind"] == "ground"
    bad = copy.deepcopy(row)
    bad["inertial_frame"] = "GCRF"
    with pytest.raises(ValueError, match="does not match trajectory frame"):
        predict_measurements(model, _trajectory(state), [bad])
    wrong_object = _trajectory(state)
    wrong_object["object_id"] = "OTHER"
    with pytest.raises(ValueError, match="does not match measurement model target"):
        predict_measurements(model, wrong_object, [row])


@pytest.mark.parametrize(
    "near",
    [
        [-1.0e-9, -0.5e-9],
        [0.5e-9, 1.0e-9],
        [-1.0e-9, 1.0e-9],
        [0.0, 0.5e-9],
    ],
)
def test_prediction_detects_multiple_retained_epochs_on_either_side(near):
    model, row, state = _ground_request()
    times = np.array([-10.0, -2.0, *near, 2.0, 10.0])
    history = Trajectory(
        "OEL-SAT", "EARTH", "EME2000", parse_epoch("2000-01-01T12:00:00Z", "UTC"),
        times, np.repeat([state], len(times), axis=0),
    )
    with pytest.raises(ValueError, match="Ambiguous trajectory sample"):
        predict_measurements(model, history, [row])


def test_prediction_private_schedule_conversion_preserves_caller_buffers():
    from sim.estimation.measurement_prediction import _trajectory_values

    owned = np.arange(9.0)
    trajectory = dict(_trajectory(), times_s=owned, states=np.repeat([STATE], 9, axis=0))
    _, _, times, _, digest = _trajectory_values(trajectory)
    assert times is owned and owned.flags.writeable
    for schedule in (owned.tolist(), tuple(owned.tolist())):
        trajectory["times_s"] = schedule
        _, _, times, _, converted_digest = _trajectory_values(trajectory)
        assert not times.flags.writeable and type(times.base) is bytes
        assert converted_digest == digest
        assert list(schedule) == owned.tolist()


def test_prediction_retained_epoch_boundaries_and_provider():
    from sim.estimation.measurement_prediction import _state_at

    times = np.arange(-5.0, 6.0)
    times.flags.writeable = False
    states = np.arange(66.0).reshape(11, 6)
    calls = []

    def provide(t):
        calls.append(t)
        return np.full(6, -1.0)

    outside = float(np.nextafter(1e-9, np.inf))
    for epoch in (-5.0, -1e-9, 0.0, 1e-9, 5.0, -outside, outside):
        actual = _state_at({"state_at": provide}, times, states, epoch)
        indices = np.flatnonzero(np.isclose(times, epoch, atol=1e-9, rtol=0.0))
        expected = states[indices[0]] if indices.size else np.full(6, -1.0)
        assert actual.tobytes() == expected.tobytes()
        assert actual.flags.writeable and not np.shares_memory(actual, states)
    assert calls == [-outside, outside]


def test_prediction_preserves_provider_edits_to_mutable_epochs():
    from sim.estimation.measurement_prediction import _state_at

    times = np.arange(10.0)
    states = np.arange(60.0).reshape(10, 6)

    def provide(t):
        times[0] = 8.0
        return states[1]

    _state_at({"state_at": provide}, times, states, -1.0)
    with pytest.raises(ValueError, match="Ambiguous trajectory sample"):
        _state_at({}, times, states, 8.0)


def test_prediction_rechecks_read_only_epochs_with_a_writable_alias():
    model = TrackingMeasurementModel(dynamics(), inertial_frame="EME2000", target="OEL-SAT")
    times = np.arange(10.0)
    alias = times.view()
    times.flags.writeable = False
    states = np.repeat([STATE], 10, axis=0)
    calls = []

    def provide(epoch):
        calls.append(epoch)
        alias[0] = 8.0
        return states[1]

    history = dict(_trajectory(), times_s=times, states=states, state_at=provide)
    requests = [
        dict(kind="pv", measurement_id=str(t), time_s=t, vector=list(STATE), covariance=np.eye(6).tolist())
        for t in (-1.0, 8.0)
    ]
    with pytest.raises(ValueError, match="Ambiguous trajectory sample"):
        predict_measurements(model, history, requests)
    assert calls == [-1.0]


def test_prediction_preserves_overflow_from_distant_time():
    from sim.estimation.measurement_prediction import _state_at

    limit = float(np.finfo(float).max)
    times = np.array([-limit, -1.0, 0.0, 1.0, limit])
    times.flags.writeable = False
    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow"):
        _state_at({}, times, np.zeros((5, 6)), limit)
