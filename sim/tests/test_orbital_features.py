"""Contract and numerical guards for :mod:`sim.orbint.orbital_features`."""

from __future__ import annotations

import numpy as np
import pytest

from sim.dynamics.orbit.elements import coe_to_rv_eci
from sim.orbint.orbital_features import SCHEMA, orbital_features


def _request(*, eccentricity: float = 0.02, inclination: float = 51.6, times: list[float] | None = None) -> dict:
    r, v = coe_to_rv_eci(
        a_km=7000.0,
        ecc=eccentricity,
        inc_deg=inclination,
        raan_deg=35.0,
        argp_deg=12.0,
        true_anomaly_deg=48.0,
    )
    sample_times = times or [0.0, 60.0, 120.0, 180.0]
    return {
        "epoch_utc": "2024-01-01T00:00:00Z",
        "times_s": sample_times,
        "states": [np.r_[r, v].tolist() for _ in sample_times],
        "frame": "EME2000",
    }


def test_orbital_features_returns_explicit_auditable_schema() -> None:
    result = orbital_features(_request())
    assert result["schema"] == SCHEMA
    assert result["frame"] == "EME2000"
    assert result["state_units"] == {"position": "km", "velocity": "km/s"}
    assert result["times_s"] == [0.0, 60.0, 120.0, 180.0]
    assert len(result["states"]) == 4
    assert result["features"]["semi_major_axis_km"] == pytest.approx([7000.0] * 4)
    assert result["features"]["period_s"][0] == pytest.approx(5828.5166, rel=1e-6)
    assert result["metadata"]["element_convention"].startswith("osculating")
    assert len(result["digest_sha256"]) == 64


def test_near_circular_and_equatorial_elements_are_masked_with_nonsingular_angles() -> None:
    result = orbital_features(_request(eccentricity=0.0, inclination=0.0))
    features = result["features"]
    assert features["raan_deg"] == [None] * 4
    assert features["argument_of_periapsis_deg"] == [None] * 4
    assert features["true_anomaly_deg"] == [None] * 4
    assert all(value is not None for value in features["true_longitude_deg"])
    assert result["validity"]["near_circular"] == [True] * 4
    assert result["validity"]["near_equatorial"] == [True] * 4


def test_reference_departures_wrap_angles_and_report_ground_track_change() -> None:
    request = _request()
    request["reference_states"] = request["states"]
    result = orbital_features(request)
    departure = result["reference_signed_departures"]
    assert departure["semi_major_axis_km"] == pytest.approx([0.0] * 4)
    assert departure["ground_longitude_deg"] == pytest.approx([0.0] * 4)
    assert departure["inclination_deg"] == pytest.approx([0.0] * 4)


def test_covariance_is_propagated_to_core_features() -> None:
    request = _request()
    request["covariances"] = (np.repeat(np.eye(6)[None, :, :], 4, axis=0) * 1e-6).tolist()
    result = orbital_features(request)
    uncertainty = result["uncertainty"]
    assert uncertainty["feature_names"] == [
        "semi_major_axis_km",
        "eccentricity",
        "inclination_deg",
        "period_s",
        "altitude_km",
    ]
    assert np.asarray(uncertainty["covariance"]).shape == (4, 5, 5)
    assert np.all(np.isfinite(np.asarray(uncertainty["sigma"])))


def test_gaps_are_reported_and_repeat_error_is_masked_without_target() -> None:
    request = _request(times=[0.0, 60.0, 120.0, 1000.0])
    result = orbital_features(request)
    assert result["validity"]["gaps"] == [{"after_index": 2, "duration_s": 880.0}]
    assert result["metadata"]["repeat_error"]["reason"] == "repeat_target_not_supplied"
    assert all(value is None for value in result["features"]["ground_track_repeat_error_deg"])


def test_repeat_error_requires_an_observable_phase_pair() -> None:
    request = _request(times=[0.0, 60.0, 120.0, 1000.0])
    request["options"] = {"repeat_target": {"orbits": 1, "longitude_shift_deg": 0.0}}
    result = orbital_features(request)
    assert result["validity"]["ground_track_repeat_error"][:2] == [False, False]
    assert result["features"]["ground_track_repeat_error_deg"][:2] == [None, None]


@pytest.mark.parametrize("key", ["epoch_utc", "times_s", "states"])
def test_required_input_is_explicit(key: str) -> None:
    request = _request()
    del request[key]
    with pytest.raises(ValueError, match=key):
        orbital_features(request)


def test_non_eme2000_input_is_rejected() -> None:
    request = _request()
    request["frame"] = "TEME"
    with pytest.raises(ValueError, match="EME2000"):
        orbital_features(request)


def test_unknown_fields_and_numeric_strings_are_rejected() -> None:
    request = _request()
    request["unexpected"] = 1
    with pytest.raises(ValueError, match="unsupported field"):
        orbital_features(request)
    request = _request()
    request["times_s"] = ["0", 60.0, 120.0, 180.0]
    with pytest.raises(ValueError, match="finite numeric"):
        orbital_features(request)


def test_crossing_is_a_bracketed_event_and_never_interpolated_in_a_gap():
    request = _request()
    request["states"] = [
        np.concatenate(
            coe_to_rv_eci(a_km=7000.0, ecc=0.02, inc_deg=51.6, raan_deg=35.0, argp_deg=0.0, true_anomaly_deg=anomaly)
        ).tolist()
        for anomaly in (355.0, 359.0, 1.0, 4.0)
    ]
    packet = orbital_features(request)
    assert packet["ascending_crossing_times_s"] == pytest.approx([None, None, 90.0, None])
    assert [v is not None for v in packet["features"]["node_crossing_longitude_deg"]] == [False, False, True, False]
    request.update(times_s=[0.0, 60.0, 960.0, 1020.0], options={"repeat_target": {"orbits": 0.1}})
    packet = orbital_features(request)
    assert packet["ascending_crossing_times_s"] == [None] * 4
    assert packet["features"]["ground_track_repeat_error_deg"] == [None] * 4
    assert packet["sample_altitude_km"]["median"] == pytest.approx(np.median(packet["features"]["altitude_km"]))


@pytest.mark.parametrize("inc,reference_inc,longitude", [(0.0, 1e-5, 47.0), (180.0, 179.99999, 23.0)])
def test_eccentric_equatorial_periapsis_uses_longitude_without_node(inc, reference_inc, longitude):
    request = _request(inclination=inc)
    request["reference_states"] = _request(inclination=reference_inc)["states"]
    result = orbital_features(request)
    features = result["features"]
    assert features["argument_of_periapsis_deg"] == [None] * 4
    assert features["longitude_of_periapsis_deg"] == pytest.approx([longitude] * 4)
    assert features["true_anomaly_deg"] == pytest.approx([48.0] * 4)
    departures = result["reference_signed_departures"]
    assert departures["argument_of_periapsis_deg"] == [None] * 4
    assert departures["longitude_of_periapsis_deg"] == pytest.approx([0.0] * 4, abs=1e-9)
