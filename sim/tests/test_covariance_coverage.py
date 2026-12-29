import json

import numpy as np
import pytest

from sim.estimation.covariance_coverage import (
    CoverageGate,
    CoverageProtocol,
    assess_coverage,
    covariance_scale_controls,
    reconstruct_coverage_report,
    simulate_covariance_population,
)


def protocol(*, dimension=3, minimum=100, sigma_levels=(1.0, 2.0, 3.0), gates=(), power=None):
    kwargs = {}
    if power is not None:
        kwargs.update(power_target=power[0], power_effect=power[1])
    return CoverageProtocol(
        regime="LEO synthetic covariance control",
        dimension=dimension,
        sigma_levels=tuple(sigma_levels),
        minimum_independent_members=minimum,
        alpha_family=0.01,
        family_test_count=6,
        sampling_unit="one independent simulated arc",
        gates=tuple(gates),
        **kwargs,
    )


def test_nominal_coverage_separates_marginal_and_simultaneous_ellipsoid():
    frozen = protocol()
    packet = simulate_covariance_population(frozen, np.eye(3), members=1000, seed=7)
    report = assess_coverage(packet["errors"], packet["covariances"], protocol=frozen, unit_ids=packet["unit_ids"])

    assert report["verdict"] == "passed"
    assert report["nominal_coverage_consistent"]
    marginal = {row["sigma"]: row for row in report["marginal"]}
    ellipsoid = {row["sigma"]: row for row in report["simultaneous_ellipsoid"]}
    assert marginal[1.0]["sample_count_per_coordinate"] == 1000
    assert marginal[1.0]["sample_count"] == 3000
    assert marginal[1.0]["nominal_probability"] == pytest.approx(0.682689, abs=1e-5)
    assert ellipsoid[1.0]["sample_count"] == 1000
    assert ellipsoid[1.0]["nominal_probability"] == pytest.approx(0.198748, abs=1e-5)
    assert ellipsoid[1.0]["nominal_probability"] != marginal[1.0]["nominal_probability"]


def test_marginal_gates_are_applied_per_coordinate_with_confidence_margins():
    frozen = protocol(
        dimension=2,
        sigma_levels=(1.0,),
        gates=(CoverageGate(1.0, "marginal", 0.55, 0.82), CoverageGate(1.0, "ellipsoid", 0.1, 0.5)),
    )
    packet = simulate_covariance_population(frozen, np.eye(2), members=1000, seed=8)
    report = assess_coverage(packet["errors"], packet["covariances"], protocol=frozen, unit_ids=packet["unit_ids"])

    assert report["verdict"] == "passed"
    assert report["marginal"][0]["gate"]["passed"]
    assert len(report["marginal"][0]["gate"]["by_coordinate"]) == 2
    assert "lower_margin" in report["marginal"][0]["gate"]["by_coordinate"][0]


def test_two_sided_covariance_scale_controls_fail_both_directions():
    frozen = protocol()
    packet = simulate_covariance_population(frozen, np.eye(3), members=1000, seed=9)
    controls = covariance_scale_controls(
        packet["errors"], packet["covariances"], protocol=frozen, unit_ids=packet["unit_ids"]
    )

    assert controls["controls"]["1.0"]["verdict"] == "passed"
    assert controls["controls"]["0.25"]["verdict"] == "failed"
    assert controls["controls"]["4.0"]["verdict"] == "failed"
    assert controls["negative_controls_failed"]


def test_independent_reference_requires_dependence_and_uses_cross_terms():
    frozen = protocol(dimension=2)
    rng = np.random.default_rng(10)
    errors = rng.multivariate_normal(np.zeros(2), np.eye(2), size=500)
    estimate = np.repeat(np.eye(2)[None], 500, axis=0)
    reference = np.repeat(np.eye(2)[None], 500, axis=0)
    cross = np.repeat((0.5 * np.eye(2))[None], 500, axis=0)
    ids = [f"arc:{index}" for index in range(500)]
    report = assess_coverage(
        errors,
        estimate,
        protocol=frozen,
        unit_ids=ids,
        evidence_class="independent_state_reference",
        reference_covariances=reference,
        cross_covariances=cross,
        reference_dependence="known_cross_covariance",
    )
    assert report["verdict"] == "passed"
    assert report["reference_uncertainty_included"]

    unknown = assess_coverage(
        errors,
        estimate,
        protocol=frozen,
        unit_ids=ids,
        evidence_class="independent_state_reference",
        reference_covariances=reference,
        reference_dependence="unknown",
    )
    assert unknown["verdict"] == "unavailable"
    with pytest.raises(ValueError, match="joint covariance"):
        assess_coverage(
            errors,
            estimate,
            protocol=frozen,
            unit_ids=ids,
            reference_covariances=reference,
            cross_covariances=np.repeat((2.0 * np.eye(2))[None], 500, axis=0),
            reference_dependence="known_cross_covariance",
        )


def test_replay_rejects_mutated_protocol_ids_arrays_and_evidence_metadata():
    frozen = protocol(dimension=2)
    packet = simulate_covariance_population(frozen, np.eye(2), members=300, seed=11)
    report = reconstruct_coverage_report(packet)
    assert report["reconstructed_from_saved_arrays"]
    assert report["replay_arrays_digest_checked"]
    assert report["compatibility_verdict"] == "compatible_input_contract"
    assert report["calibration_verdict"] == report["verdict"]

    mutated = json.loads(json.dumps(packet))
    mutated["unit_ids"][0] = "changed"
    with pytest.raises(ValueError, match="arrays"):
        reconstruct_coverage_report(mutated)
    mutated = json.loads(json.dumps(packet))
    mutated["errors"][0][0] += 0.1
    with pytest.raises(ValueError, match="arrays"):
        reconstruct_coverage_report(mutated)
    mutated = json.loads(json.dumps(packet))
    mutated["evidence_class"] = "separately_generated_orbit_product"
    with pytest.raises(ValueError, match="arrays"):
        reconstruct_coverage_report(mutated)
    mutated = json.loads(json.dumps(packet))
    mutated["protocol"]["regime"] = "changed"
    with pytest.raises(ValueError, match="protocol"):
        reconstruct_coverage_report(mutated)


def test_power_planning_uses_exact_two_sided_binomial_search():
    frozen = protocol(dimension=1, minimum=20, sigma_levels=(1.0,), power=(0.8, 0.15))

    assert frozen.required_independent_members > frozen.minimum_independent_members
    assert frozen.power_plan["method"].startswith("exact")
    packet = simulate_covariance_population(frozen, np.eye(1), members=frozen.minimum_independent_members, seed=12)
    report = assess_coverage(packet["errors"], packet["covariances"], protocol=frozen, unit_ids=packet["unit_ids"])
    assert not report["sufficient_independent_members"]
    assert report["verdict"] == "unavailable"


def test_many_timestamps_in_one_arc_do_not_satisfy_independent_member_gate():
    frozen = protocol(dimension=1, minimum=100)
    errors = np.zeros((1, 1))
    covariances = np.ones((1, 1, 1))
    report = assess_coverage(errors, covariances, protocol=frozen, unit_ids=["one_arc"])

    assert report["independent_member_count"] == 1
    assert not report["sufficient_independent_members"]
    assert report["verdict"] == "unavailable"


def test_full_state_probability_matched_coverage_and_exact_observed_power(tmp_path, capsys):
    from scipy.stats import binom

    from sim.review.od import main
    from sim.review.od_covariance import compare_state_uncertainty

    frozen = CoverageProtocol(
        regime="matched",
        dimension=6,
        ellipsoid_mode="marginal_probability",
        family_test_count=480,
        power_effect=0.05,
        power_target=0.90,
    )
    packet = simulate_covariance_population(frozen, np.eye(6) * 1e-6, members=4096, seed=221)
    path = tmp_path / "pop.json"
    path.write_text(json.dumps(packet))
    assert main(["score-coverage", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "passed"
    assert report["required_independent_members"] <= 4096
    exact = []
    for marginal, joint in zip(report["marginal"], report["simultaneous_ellipsoid"], strict=True):
        p = marginal["nominal_probability"]
        assert joint["nominal_probability"] == pytest.approx(p)
        assert joint["threshold_nees"] > joint["sigma"] ** 2
        counts = np.arange(4097)
        mask = np.minimum(binom.cdf(counts, 4096, p), binom.sf(counts - 1, 4096, p)) <= 0.01 / 960
        for q in (p - 0.05, p + 0.05):
            if 0 < q < 1:
                exact.append(binom.pmf(counts[mask], 4096, q).sum())
    assert report["power"]["minimum_at_observed_count"] == pytest.approx(min(exact))
    assert min(exact) > 0.90
    state = compare_state_uncertainty(
        packet["errors"],
        packet["covariances"],
        protocol=frozen,
        unit_ids=packet["unit_ids"],
        evidence_class="known_synthetic_truth",
    )
    assert state["position"]["predicted_rms"] == pytest.approx(np.sqrt(3))
    del packet["evidence_class"]
    path.write_text(json.dumps(packet))
    with pytest.raises(SystemExit):
        main(["score-coverage", str(path)])


def test_covariance_replay_checks_original_error_sources_even_if_same_net_covariance():
    p = protocol(dimension=1, minimum=2)
    packet = dict(
        protocol=p.to_dict(),
        errors=[[1.0], [1.0]],
        unit_ids=["a", "b"],
        covariances=[[[2.0]]] * 2,
        reference_covariances=[[[1.0]]] * 2,
        reference_dependence="independent",
        evidence_class="independent_state_reference",
    )
    score = reconstruct_coverage_report(packet)
    assert score["verdict"] == "unavailable"
    assert score["required_independent_members"] >= 100
    packet.update(arrays_sha256=score["arrays_sha256"], covariances=[[[1.0]]] * 2, reference_covariances=[[[2.0]]] * 2)
    with pytest.raises(ValueError, match="arrays"):
        reconstruct_coverage_report(packet)
    with pytest.raises(ValueError, match="positive definite"):
        assess_coverage([[1.0]], [[[0.0]]], protocol=p, unit_ids=["a"])
    with pytest.raises(ValueError, match="unit_ids"):
        assess_coverage([[1.0]], [[[1.0]]], protocol=p, unit_ids=[None])


def test_large_tail_miss_is_visible_even_when_all_interval_counts_agree():
    frozen = protocol(dimension=1)
    packet = simulate_covariance_population(frozen, np.eye(1), members=1000, seed=4)
    packet["errors"][7] = [200.0]
    result = assess_coverage(packet["errors"], packet["covariances"], unit_ids=packet["unit_ids"], protocol=frozen)
    assert result["nominal_coverage_consistent"]
    assert not result["mean_nees_test"]["consistent"]
    assert result["largest_nees"]["unit_id"] == packet["unit_ids"][7]
    assert result["verdict"] == "failed"


def test_reference_covariance_preparation_preserves_strides_cross_terms_and_member_errors():
    from sim.estimation.covariance_coverage import _arrays

    n = 259
    ids = [f"arc-{i}" for i in range(n)]
    forecast = np.broadcast_to(np.diag([1.0, 2.0]), (n, 2, 2))
    reference = np.repeat(np.eye(2)[None], n, axis=0)
    cross = np.zeros((n, 2, 4))[:, :, ::2]
    cross[:, 0, 1] = np.linspace(0.01, 0.1, n)
    cross[:, 1, 0] = -0.03

    def prepare():
        return _arrays(
            np.zeros((n, 2)), forecast, protocol(dimension=2), ids, reference, cross, "known_cross_covariance", ()
        )

    _, effective, _, retained, shared, _ = prepare()
    expected = np.stack([a + b - c - c.T for a, b, c in zip(forecast, reference, cross, strict=True)])
    assert effective.tobytes() == expected.tobytes()
    assert retained is reference and shared is cross

    # A zero-variance coordinate can be valid and must retain the scalar checks.
    reference[1, 1, 1] = 0.0
    cross[1, :, 1] = 0.0
    assert prepare()[1][1, 1, 1] == 2.0
    cross[142, 0, 0] = 2.0
    cross[148, 1, 1] = 3.0
    with pytest.raises(ValueError, match="joint covariance member arc-142 must be symmetric positive semidefinite"):
        prepare()
    reference[250, 0, 0] = -1.0
    with pytest.raises(ValueError, match="reference covariance must have nonnegative diagonal"):
        prepare()


def test_coverage_validation_preserves_per_matrix_normalization_and_zero_variance_rules():
    frozen = protocol(dimension=2)
    matrices = np.repeat(np.diag([1e12, 1e-20])[None], 130, axis=0)
    ids = [str(i) for i in range(len(matrices))]
    errors = np.zeros((len(matrices), 2))
    matrices[128, 0, 1] = matrices[128, 1, 0] = 2e-4
    with pytest.raises(ValueError, match="forecast covariance must be symmetric positive semidefinite"):
        assess_coverage(errors, matrices, protocol=frozen, unit_ids=ids)
    matrices[128, 1, 1] = 0.0
    with pytest.raises(ValueError, match="forecast covariance has a nonzero covariance with a zero-variance coordinate"):
        assess_coverage(errors, matrices, protocol=frozen, unit_ids=ids)


def test_coverage_digest_preserves_strided_float_arrays_and_rejects_nonfinite_entries():
    from sim.estimation.covariance_coverage import _digest

    values = np.array([[0.125, 3.5, -0.0], [1e-250, 1e250, 0.0]]).T
    assert _digest(values) == _digest(values.tolist())
    assert _digest(values) != _digest(np.abs(values))
    values[1, 1] = np.inf
    with pytest.raises(ValueError, match="coverage evidence cannot contain non-finite values"):
        _digest(values)
