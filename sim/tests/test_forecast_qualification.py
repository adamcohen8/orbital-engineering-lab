import json

import numpy as np
import pytest

from sim.estimation.forecast_qualification import (
    ForecastProtocol,
    ForecastRequirement,
    qualify_forecast_records,
    qualify_innovation_records,
    reconstruct_forecast_report,
    records_from_error_members,
    simulate_gaussian_forecasts,
)


def make_protocol(
    *, modes=("predicted",), references=False, requirements=(), minimum=100, horizons=(60.0, 600.0), alpha=0.01
):
    return ForecastProtocol(
        regime="LEO/GNSS synthetic control",
        arc_duration_s=3600.0,
        sensor_mix=("GNSS",),
        force_products=("two_body",),
        noise_sources=("white_receiver",),
        prior="declared six-state Gaussian prior",
        issue_time_policy="causal cutoff; no future observations",
        horizons_s=tuple(horizons),
        sampling_unit="one independent simulated arc per member",
        minimum_independent_members=minimum,
        alpha_family=alpha,
        family_test_count=8,
        reference_uncertainty_required=references,
        modes=tuple(modes),
        coordinate_labels=("x", "y", "z"),
        coordinate_units=("km", "km", "km"),
        requirements=tuple(requirements),
    )


def test_nominal_population_scores_each_declared_horizon():
    protocol = make_protocol(
        horizons=(60.0, 600.0),
        requirements=tuple(
            ForecastRequirement(mode="predicted", horizon_s=h, vector_rms_max=2.2, coverage_min=0.85)
            for h in (60.0, 600.0)
        ),
    )
    records = simulate_gaussian_forecasts(protocol, np.eye(3), members=500, seed=17)
    report = qualify_forecast_records(records, protocol)

    assert report["verdict"] == "passed"
    assert report["last_tested_passing_predicted_horizon_s"] == 600.0
    assert all(group["status"] == "passed" for group in report["groups"])
    assert all(group["eligibility"]["independent_member_count"] == 500 for group in report["groups"])


def test_protocol_rejects_horizon_labels_that_are_ambiguous_at_tolerance():
    with pytest.raises(ValueError, match="separated"):
        make_protocol(horizons=(60.0, 60.0 + 1.0e-9))


def test_protocol_rejects_requirements_that_collapse_to_one_horizon():
    with pytest.raises(ValueError, match="only one requirement"):
        make_protocol(
            horizons=(60.0, 600.0),
            requirements=(
                ForecastRequirement(mode="predicted", horizon_s=60.0),
                ForecastRequirement(mode="predicted", horizon_s=60.0 + 1.0e-9),
            ),
        )


@pytest.mark.parametrize("scale", [0.25, 4.0])
def test_covariance_scale_controls_are_visible(scale):
    protocol = make_protocol(horizons=(600.0,))
    records = simulate_gaussian_forecasts(protocol, np.eye(3), members=500, seed=18, reported_covariance_scale=scale)
    report = qualify_forecast_records(records, protocol)

    assert report["verdict"] == "failed"
    assert report["groups"][0]["status"] == "failed"
    assert not report["groups"][0]["covariance"]["passed"]


def test_fit_can_pass_while_prediction_fails_and_unavailable_modes_stay_explicit():
    protocol = make_protocol(modes=("filtered", "predicted"), horizons=(600.0,))
    filtered = simulate_gaussian_forecasts(protocol, np.eye(3), members=500, seed=22, mode="filtered")
    predicted = simulate_gaussian_forecasts(
        protocol, np.eye(3), members=500, seed=23, mode="predicted", reported_covariance_scale=0.25
    )
    report = qualify_forecast_records(filtered + predicted, protocol)

    by_mode = {group["mode"]: group for group in report["groups"]}
    assert report["verdict"] == "failed"
    assert by_mode["filtered"]["status"] == "passed"
    assert by_mode["predicted"]["status"] == "failed"
    assert by_mode["predicted"]["eligibility"]["sufficient_independent_members"]


def test_reference_covariance_and_cross_terms_are_used_for_empirical_claim():
    protocol = make_protocol(references=True, horizons=(600.0,))
    rng = np.random.default_rng(31)
    records = []
    estimate_covariance = np.eye(3)
    reference_covariance = np.eye(3)
    cross_covariance = np.eye(3) * 0.5
    for member in range(500):
        error = rng.multivariate_normal(np.zeros(3), np.eye(3))
        records.append(
            {
                "member_id": f"reference:{member}",
                "mode": "predicted",
                "horizon_s": 600.0,
                "estimate": error.tolist(),
                "truth": [0.0, 0.0, 0.0],
                "estimate_covariance": estimate_covariance.tolist(),
                "reference_covariance": reference_covariance.tolist(),
                "estimate_reference_cross_covariance": cross_covariance.tolist(),
            }
        )
    report = qualify_forecast_records(records, protocol, evidence_class="independent_state_reference")
    group = report["groups"][0]

    assert report["verdict"] == "passed"
    assert group["eligibility"]["reference_uncertainty_included"]
    assert group["covariance"]["reference_uncertainty_included"]

    missing = [dict(row, reference_covariance=None, estimate_reference_cross_covariance=None) for row in records]
    unavailable = qualify_forecast_records(missing, protocol, evidence_class="independent_state_reference")
    assert unavailable["verdict"] == "unavailable"
    assert unavailable["groups"][0]["status"] == "unavailable"


def test_reconstruction_from_json_packet_reproduces_verdict_and_digest():
    protocol = make_protocol(horizons=(600.0,))
    records = simulate_gaussian_forecasts(protocol, np.eye(3), members=300, seed=41)
    original = qualify_forecast_records(records, protocol)
    packet = {
        "records": json.loads(json.dumps(records)),
        "protocol": protocol.to_dict(),
        "protocol_sha256": protocol.digest,
    }
    reconstructed = reconstruct_forecast_report(packet)

    assert reconstructed["reconstructed_from_saved_records"]
    assert reconstructed["verdict"] == original["verdict"]
    assert reconstructed["record_sha256"] == original["record_sha256"]
    assert reconstructed["groups"] == original["groups"]

    packet["protocol_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="protocol digest"):
        reconstruct_forecast_report(packet, protocol)


def test_insufficient_independent_members_are_not_hidden_by_many_horizons():
    protocol = make_protocol(minimum=100, horizons=(60.0, 600.0))
    records = simulate_gaussian_forecasts(protocol, np.eye(3), members=20, seed=52)
    report = qualify_forecast_records(records, protocol)

    assert report["verdict"] == "failed"
    assert all(not group["eligibility"]["sufficient_independent_members"] for group in report["groups"])


def test_unknown_reference_dependence_blocks_empirical_state_claim():
    protocol = make_protocol(references=False, horizons=(600.0,))
    records = [
        {
            "member_id": f"reference:{index}",
            "mode": "predicted",
            "horizon_s": 600.0,
            "estimate": [0.0, 0.0, 0.0],
            "truth": [0.0, 0.0, 0.0],
            "estimate_covariance": np.eye(3).tolist(),
            "reference_covariance": np.eye(3).tolist(),
        }
        for index in range(100)
    ]
    report = qualify_forecast_records(records, protocol, evidence_class="independent_state_reference")

    assert report["verdict"] == "unavailable"
    assert report["groups"][0]["eligibility"]["reason"] == "estimate_reference_dependence_is_unknown"


def test_existing_error_covariance_members_can_be_reconstructed_without_estimator():
    protocol = make_protocol(minimum=100, horizons=(600.0,))
    source = [
        {
            "trial_id": f"campaign:{index}",
            "forecast_error": error.tolist(),
            "forecast_covariance": np.eye(3).tolist(),
        }
        for index, error in enumerate(np.random.default_rng(53).normal(size=(300, 3)))
    ]
    records = records_from_error_members(source, horizon_s=600.0)
    report = qualify_forecast_records(records, protocol)

    assert report["verdict"] == "passed"
    assert report["record_count"] == 300


def test_power_plan_raises_required_member_gate_above_floor():
    protocol = make_protocol(minimum=100, horizons=(600.0,))
    powered = ForecastProtocol.from_mapping(
        {
            **protocol.to_dict(),
            "power_target": 0.8,
            "power_effect_size": 0.25,
        }
    )
    assert powered.required_independent_members > powered.minimum_independent_members
    records = simulate_gaussian_forecasts(powered, np.eye(3), members=powered.minimum_independent_members, seed=54)
    report = qualify_forecast_records(records, powered)

    group = report["groups"][0]
    assert not group["eligibility"]["sufficient_independent_members"]
    assert group["eligibility"]["required_independent_members"] == powered.required_independent_members


def test_innovation_records_use_independent_arcs_and_retain_incomplete_members():
    protocol = make_protocol(minimum=100, horizons=(600.0,))
    rng = np.random.default_rng(61)
    records = []
    for member in range(120):
        for sample in range(100):
            records.append(
                {
                    "member_id": f"arc:{member}",
                    "horizon_s": 600.0,
                    "sequence_index": sample,
                    "innovation": [float(rng.normal())],
                    "innovation_covariance": [[1.0]],
                }
            )
    records.extend(
        {
            "member_id": "incomplete",
            "horizon_s": 600.0,
            "sequence_index": sample,
            "innovation": [0.0],
            "innovation_covariance": [[1.0]],
        }
        for sample in range(2)
    )
    report = qualify_innovation_records(records, protocol)

    assert report["verdict"] == "passed"
    horizon = report["horizons"][0]
    assert horizon["eligibility"]["independent_member_count"] == 120
    assert horizon["eligibility"]["incomplete_members"] == [
        {"member_id": "incomplete", "reason": "fewer than three innovation samples"}
    ]


def test_replay_binds_evidence_sampling_and_arrays():
    protocol = make_protocol(horizons=(60.0,))
    rows = simulate_gaussian_forecasts(protocol, np.eye(3), members=100, seed=17)
    report = qualify_forecast_records(rows, protocol)
    packet = json.loads(json.dumps(dict(report, records=rows)))
    assert reconstruct_forecast_report(packet)["record_sha256"] == report["record_sha256"]
    for edited in (
        dict(protocol=dict(packet["protocol"], regime="other")),
        dict(evidence_class="separately_generated_orbit_product"),
        dict(records=[dict(rows[0], arc_id="renamed")] + rows[1:]),
        dict(records=rows[1:]),
    ):
        with pytest.raises(ValueError, match="digest|sha256"):
            reconstruct_forecast_report(packet | edited)


def test_member_conversion_retains_dependency_information():
    rows = records_from_error_members(
        [
            dict(
                member_id=i,
                arc_id="shared",
                independent_unit_id=i,
                forecast_error=[0] * 3,
                forecast_covariance=np.eye(3),
            )
            for i in range(2)
        ],
        horizon_s=60.0,
    )
    with pytest.raises(ValueError, match="repeated arc_id"):
        qualify_forecast_records(rows, make_protocol())


@pytest.mark.parametrize("field", ["independent_unit_id", "arc_id"])
def test_innovation_screen_rejects_relabelled_and_inconsistent_arcs(field):
    protocol = make_protocol(horizons=(60.0,))
    row = dict(
        member_id="one",
        horizon_s=60.0,
        sequence_index=0,
        innovation=[1.0],
        innovation_covariance=[[1.0]],
        **{field: "day"},
    )
    with pytest.raises(ValueError, match=f"repeated {field}"):
        qualify_innovation_records([row, dict(row, member_id="two", **{field: "day "})], protocol)
    with pytest.raises(ValueError, match=f"changed {field}"):
        qualify_innovation_records([row, dict(row, sequence_index=1, **{field: "other"})], protocol)
    with pytest.raises(ValueError, match=f"non-empty {field}"):
        qualify_innovation_records([dict(row, **{field: None})], protocol)


def test_innovation_population_floor_is_per_horizon():
    protocol = make_protocol(horizons=(60.0, 600.0), minimum=2)
    rng = np.random.default_rng(1607)
    records = [
        dict(
            member_id=str(day),
            independent_unit_id=f"unit-{day}",
            horizon_s=horizon,
            sequence_index=i,
            innovation=[float(rng.normal())],
            innovation_covariance=[[1.0]],
        )
        for day in range(60)
        for horizon in protocol.horizons_s
        for i in range(10)
    ]
    report = qualify_innovation_records(records, protocol)
    assert report["verdict"] == "failed"
    for item in report["horizons"]:
        assert item["eligibility"]["independent_member_count"] == 60
        assert item["eligibility"]["required_independent_members"] == 100
        assert not item["eligibility"]["sufficient_independent_members"]
