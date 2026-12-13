"""Commissioning and first-contact evidence tests."""

import pytest

from examples.engineering_confidence.commissioning import assess_commissioning


def _samples():
    return [
        {"time_s": 0, "access": 0, "station_id": "colorado_springs"},
        {"time_s": 60, "access": 1, "station_id": "colorado_springs"},
        {"time_s": 120, "access": 1, "station_id": "colorado_springs"},
        {"time_s": 180, "access": 0, "station_id": "colorado_springs"},
        {"time_s": 240, "access": 0, "station_id": "colorado_springs"},
        {"time_s": 300, "access": 1, "station_id": "colorado_springs"},
        {"time_s": 360, "access": 1, "station_id": "colorado_springs"},
        {"time_s": 420, "access": 0, "station_id": "colorado_springs"},
    ]


def _recovered():
    return {"deployed": 1, "mission_feasible": 1, "range_km": 1.0, "speed_m_s": 0.5, "fuel_used_kg": 1.0}


def test_contact_variants_distinguish_geometry_link_and_delivery():
    report = assess_commissioning(_recovered(), _samples(), data_bytes=100_000, rate_bps=128_000)
    assert report["geometry_window_count"] == 2
    assert report["outcomes"]["pass"]["geometry"] == "available"
    assert report["outcomes"]["pass"]["usable_link"] == "estimated"
    assert report["outcomes"]["pass"]["data_delivery"] == "delivered"
    assert report["outcomes"]["missed"]["geometry"] == "missed"
    assert report["outcomes"]["missed"]["data_delivery"] == "not_evaluated"
    assert report["outcomes"]["delayed"]["data_delivery"] == "delivered"
    assert report["outcomes"]["recovered_next_opportunity"]["data_delivery"] == "delivered"


def test_resource_depletion_is_a_scheduler_failure():
    report = assess_commissioning(_recovered(), _samples(), data_bytes=100_000, storage_bytes=100_001)
    assert report["outcomes"]["resource_depletion"]["geometry"] == "available"
    assert report["outcomes"]["resource_depletion"]["data_delivery"] == "not_delivered"
    assert report["outcomes"]["resource_depletion"]["schedule"]["status"] == "infeasible"


@pytest.mark.parametrize("recovery, disposition", [({"deployed": 0}, "no_deployment"), ({"deployed": 1, "mission_feasible": 0}, "recovery_failed")])
def test_missing_or_failed_recovery_withholds_downstream_claims(recovery, disposition):
    report = assess_commissioning(recovery, _samples())
    outcome = report["outcomes"]["pass"]
    assert outcome["disposition"] == disposition
    assert outcome["geometry"] == "not_evaluated"
    assert outcome["data_delivery"] == "not_evaluated"


def test_invalid_contact_sampling_is_rejected():
    with pytest.raises(ValueError, match="uniform"):
        assess_commissioning(_recovered(), [{"time_s": 0, "access": 1}, {"time_s": 61, "access": 0}, {"time_s": 180, "access": 1}])


def test_missing_geometry_cannot_claim_success_or_recovery():
    report = assess_commissioning(_recovered(), [])
    assert all(row["disposition"] == "missed_contact" for row in report["outcomes"].values())
    samples = [{"time_s": 0, "access": 0}, {"time_s": 60, "access": 1}]
    assert assess_commissioning(_recovered(), samples)["geometry_window_count"] == 0


def test_missing_or_excess_propellant_cannot_pass():
    for recovery in ({"deployed": 1}, {"deployed": 1, "range_km": 1, "speed_m_s": 1, "fuel_used_kg": 2}):
        assert assess_commissioning(recovery, [])["outcomes"]["pass"]["disposition"] == "recovery_failed"
