"""Regression checks for the E/P05 propulsion-property evidence surface."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import pytest

from sim.estimation.uncertainty_propagation import uncertainty_packet_digest
from sim.orbint.propulsion_properties import infer_propulsion, verify_propulsion

_EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/propulsion_properties.py"))
generate = _EXAMPLE["generate"]
verify_example = _EXAMPLE["verify"]


@pytest.fixture(scope="module")
def packets():
    return {case: generate(case) for case in ("sparse", "resolved")}


def test_sparse_releases_only_integrated_velocity_change(packets):
    packet = packets["sparse"]
    result = packet["result"]

    assert result["fit_integrated_delta_v_status"] == "released"
    assert result["fit_integrated_delta_v_km_s"] == pytest.approx(2.5e-4, rel=2.0e-4)
    assert result["mass_model"]["status"] == "verified"
    assert result["mass_thrust_separate"] is False
    assert result["estimates"][1]["withheld"] is True
    assert result["estimates"][2]["withheld"] is True
    assert result["claims"][0]["status"] == "released"
    assert result["claims"][1]["status"] == "withheld"
    assert verify_example(packet)


def test_resolved_case_binds_constraint_but_does_not_claim_without_refitting_telemetry(packets):
    packet = packets["resolved"]
    request = packet["request"]
    result = packet["result"]

    assert request["constraints"][0]["id"] == "mass-telemetry"
    assert request["u3_request"]["constraints"] == request["constraints"]
    assert request["u3_result"]["constrained_data"]["present"] is True
    assert result["mass_model"]["owner"].endswith("OrbitContext")
    # A constraint in U3 is evidence of observability, not a fitted telemetry row.
    # Until the measurement value is included in the fit, the separate scale claim stays withheld.
    assert result["mass_thrust_separate"] is False
    assert result["claims"][1]["status"] == "withheld"
    assert verify_propulsion(request, result, expected_sha256=result["sha256"])


def test_u3_result_is_replayed_as_a_whole(packets):
    request = packets["sparse"]["request"]
    altered = copy.deepcopy(request)
    altered["u3_result"]["data_only"]["conclusion"] = "locally_identifiable_after_nuisance_projection"
    with pytest.raises(ValueError, match="U3 result replay digest mismatch"):
        infer_propulsion(altered)

    altered = copy.deepcopy(request)
    altered["u3_request"]["design"][0][0] = 123.0
    with pytest.raises(ValueError, match="U3 design"):
        infer_propulsion(altered)


def test_measurement_mask_constraints_and_u2_order_are_bound(packets):
    request = packets["resolved"]["request"]

    altered = copy.deepcopy(request)
    altered["observations"][2]["state"][0] += 1.0e-4
    with pytest.raises(ValueError, match="source_digest"):
        infer_propulsion(altered)

    altered = copy.deepcopy(request)
    altered["constraints"][0]["measurement_covariance"] = [[0.04**2]]
    with pytest.raises(ValueError, match="constraints"):
        infer_propulsion(altered)

    altered = copy.deepcopy(request)
    altered["u2_packet"]["metadata"]["order"] = ["tampered:x_km", *altered["u2_packet"]["metadata"]["order"][1:]]
    altered["u2_packet"]["digest"] = uncertainty_packet_digest(altered["u2_packet"])
    with pytest.raises(ValueError, match="U2 order"):
        infer_propulsion(altered)


def test_empty_claim_and_mass_model_tampering_fail_closed(packets):
    request = packets["sparse"]["request"]

    altered = copy.deepcopy(request)
    altered["claims"][0]["parameter_names"] = []
    with pytest.raises(ValueError, match="at least one"):
        infer_propulsion(altered)

    altered = copy.deepcopy(request)
    altered["mass_model"]["specific_acceleration_km_s2"] *= 2.0
    with pytest.raises(ValueError, match="specific acceleration"):
        infer_propulsion(altered)

    receipt = copy.deepcopy(packets["sparse"]["result"])
    receipt["fit_integrated_delta_v_km_s"] += 1.0e-9
    with pytest.raises(ValueError, match="receipt replay mismatch"):
        verify_propulsion(request, receipt, expected_sha256=packets["sparse"]["result"]["sha256"])


def test_generated_packets_are_json_ready_and_replay_deterministically(packets):
    for packet in packets.values():
        assert verify_example(packet)
        assert infer_propulsion(packet["request"]) == packet["result"]


def test_delayed_row_and_coherent_mass_model_changes_rejected(packets):
    request = copy.deepcopy(packets["sparse"]["request"])
    request["observations"][-1]["available_s"] += 1
    with pytest.raises(ValueError, match="cutoff"):
        infer_propulsion(request)
    request = copy.deepcopy(packets["sparse"]["request"])
    request["mass_model"]["initial_mass_kg"] *= 2
    request["mass_model"]["force_N"] *= 2
    with pytest.raises(ValueError, match="source_digest"):
        infer_propulsion(request)


def test_exact_receipt_types_and_native_units(packets):
    packet = packets["sparse"]
    receipt = copy.deepcopy(packet["result"])
    receipt["intent_established"] = 0
    with pytest.raises(ValueError, match="replay mismatch"):
        verify_propulsion(packet["request"], receipt, expected_sha256=receipt["sha256"])

    request = copy.deepcopy(packet["request"])
    request["parameter_units"][0] = "m/s"
    with pytest.raises(ValueError, match="units"):
        infer_propulsion(request)

    request = copy.deepcopy(packet["request"])
    request["u2_packet"]["metadata"]["units"][-1] = "m/s"
    request["u2_packet"]["digest"] = uncertainty_packet_digest(request["u2_packet"])
    with pytest.raises(ValueError, match="U2 units"):
        infer_propulsion(request)
