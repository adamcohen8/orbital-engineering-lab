"""Focused contracts for Earth-observation ORBINT structures."""

from __future__ import annotations

import numpy as np
import pytest

from sim.dynamics.orbit.elements import coe_to_rv_eci
from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.ground_structure import (
    COMPARISON,
    FIT,
    LIBRARY,
    REQUEST,
    compare_ground_structure,
    fit_ground_structure,
    library,
)


def _history(times: list[float] | None = None, *, frame: str = "EME2000") -> dict:
    sample_times = times or np.linspace(0.0, 18000.0, 19).tolist()
    states = []
    for time_s in sample_times:
        r, v = coe_to_rv_eci(
            a_km=7000.0,
            ecc=0.02,
            inc_deg=51.6,
            raan_deg=35.0 + 0.02 * time_s / 86400.0,
            argp_deg=12.0,
            true_anomaly_deg=48.0 + 360.0 * time_s / 5828.5166,
        )
        states.append(np.r_[r, v].tolist())
    return {
        "schema": "oel.orbint.history.v1",
        "epoch_utc": "2024-01-01T00:00:00Z",
        "times_s": sample_times,
        "states": states,
        "frame": frame,
    }


def _request(history: dict | None = None) -> dict:
    return {
        "schema": REQUEST,
        "history": history or _history(),
        "candidate": {
            "repeat_ground_track": {"orbits": 1, "longitude_shift_deg": 0.0},
            "nodal_behavior": {"target_rate_deg_day": 0.02, "tolerance_deg_day": 0.1},
            "local_solar_time": {"target_h": 10.0, "tolerance_h": 2.0},
        },
    }


def test_library_is_a_catalogue_without_support_claims() -> None:
    result = library()
    assert result["schema"] == LIBRARY
    assert result["status"] == "available"
    assert {family["id"] for family in result["families"]} == {
        "repeat_ground_track",
        "nodal_behavior",
        "local_solar_time",
    }
    assert "supported" not in result
    assert library("cislunar")["status"] == "unsupported"


def test_fit_returns_linked_structure_and_feature_receipts() -> None:
    packet = fit_ground_structure(_request())
    assert packet["data"]["schema"] == FIT
    assert packet["data"]["structure"]["domain"] == "earth_observation"
    assert packet["data"]["source"]["history_sha256"] == canonical_digest(_request()["history"])
    assert len(packet["data"]["features"]["digest_sha256"]) == 64
    models = {model["id"]: model for model in packet["data"]["models"]}
    assert {"repeat_ground_track", "nodal_behavior", "local_solar_time"} == set(models)
    assert models["nodal_behavior"]["status"] == "fitted"
    assert models["local_solar_time"]["status"] == "fitted"
    assert packet["data"]["intent_established"] is False
    assert len(packet["sha256"]) == 64


def test_independent_later_history_can_be_checked_without_intent_claim() -> None:
    discovery = _history(np.linspace(0.0, 9000.0, 10).tolist())
    later = _history(np.linspace(10000.0, 19000.0, 10).tolist())
    packet = fit_ground_structure(_request(discovery))
    confirmation = compare_ground_structure(
        packet,
        later,
        packet["sha256"],
        canonical_digest(later),
    )
    assert confirmation["data"]["schema"] == COMPARISON
    assert confirmation["data"]["status"] == "complete"
    assert confirmation["data"]["intent_established"] is False
    assert {row["id"] for row in confirmation["data"]["scores"]} == {
        "repeat_ground_track",
        "nodal_behavior",
        "local_solar_time",
    }


def test_history_frame_and_request_fields_are_strict() -> None:
    with pytest.raises(ValueError, match="EME2000"):
        fit_ground_structure(_request(_history(frame="TEME")))
    request = _request()
    request["unexpected"] = 1
    with pytest.raises(ValueError, match="unsupported field"):
        fit_ground_structure(request)
    request = _request()
    request["candidate"]["nodal_behavior"]["model"] = "custom_python"
    with pytest.raises(ValueError, match="j2_secular"):
        fit_ground_structure(request)


def test_confirmation_must_be_after_discovery_and_digest_bound() -> None:
    packet = fit_ground_structure(_request())
    history = _history()
    with pytest.raises(ValueError, match="Changed confirmation"):
        compare_ground_structure(packet, history, packet["sha256"], "0" * 64)
    with pytest.raises(ValueError, match="begin after"):
        compare_ground_structure(packet, history, packet["sha256"], canonical_digest(history))
