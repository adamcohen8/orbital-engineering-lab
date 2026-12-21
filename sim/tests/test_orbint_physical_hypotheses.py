"""Synthetic qualification controls for the ORBINT physical alternatives."""

import numpy as np
import pytest

from sim.orbint.physical_hypotheses import (
    HYPOTHESIS_IDS,
    compare_hypotheses,
    hypothesis_library,
    library_digest,
    qualify_synthetic,
    score_external_predictions,
    simulate_hypothesis,
    synthetic_case,
)


def test_library_is_explicit_and_stable():
    declarations = hypothesis_library()
    assert tuple(item["hypothesis_id"] for item in declarations) == HYPOTHESIS_IDS
    assert {item["classification"] for item in declarations} == {
        "control",
        "environment",
        "vehicle_property",
        "maneuver_effect",
    }
    assert library_digest() == library_digest()
    assert all(item["non_claims"] for item in declarations)


def test_each_trajectory_uses_finite_oel_state_history():
    times = np.arange(0.0, 7_201.0, 600.0)
    initial = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 1.0])
    trajectories = {name: simulate_hypothesis(name, times, initial_state=initial) for name in HYPOTHESIS_IDS}
    assert all(value.shape == (len(times), 6) and np.isfinite(value).all() for value in trajectories.values())
    assert not np.array_equal(trajectories["passive"], trajectories["impulsive"])
    assert not np.array_equal(trajectories["passive"], trajectories["sustained_thrust"])
    with pytest.raises(ValueError, match="exactly"):
        simulate_hypothesis("passive", times, {"impulse": 1}, initial_state=initial)
    # Zero-event controls must use exactly the same nominal drag, SRP and
    # integration grid as the passive trajectory.
    from sim.orbint.physical_hypotheses import _impulse_trajectory, _shared_thrust_trajectory

    np.testing.assert_array_equal(
        trajectories["passive"],
        _impulse_trajectory(initial, times, {"event_time_s": 3000.0, "delta_v_km_s": [0.0, 0.0, 0.0]}),
    )
    np.testing.assert_array_equal(
        trajectories["passive"],
        _shared_thrust_trajectory(initial, times, {"start_time_s": 2400.0, "end_time_s": 3600.0, "acceleration_m_s2": 0.0}),
    )


def test_known_synthetic_effects_are_recovered_and_passive_is_ambiguous():
    initial = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 1.0])
    for truth in HYPOTHESIS_IDS:
        case = synthetic_case(truth, seed=0)
        result = compare_hypotheses(
            case["times_s"],
            case["states"],
            case["covariance"],
            fit_count=case["fit_count"],
            initial_state=initial,
        )
        counts = {row["hypothesis_id"]: row["parameter_count"] for row in result["scores"]}
        assert counts["impulsive"] == counts["sustained_thrust"] == 2
        if truth == "passive":
            assert result["selected_hypothesis"] is None
            assert result["ambiguous"]
        else:
            assert result["selected_hypothesis"] == truth
            assert result["fit_margin_bic"] >= 6.0


def test_external_predictions_keep_holdout_out_of_selection():
    case = synthetic_case("impulsive", seed=2)
    truth = np.asarray(case["truth_states"])
    passive = simulate_hypothesis("passive", case["times_s"], initial_state=np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 1.0]))
    split = case["fit_count"]
    result = score_external_predictions(
        {
            "passive": {"fit": passive[:split], "holdout": passive[split:], "parameter_count": 0},
            "impulsive": {
                "fit": truth[:split],
                "holdout": truth[split:],
                "parameter_count": 2,
                "metadata": {"source": "synthetic ONP trajectory"},
            },
        },
        fit_observations=case["states"][:split],
        fit_covariance=np.asarray(case["covariance"])[0 : split * 6, 0 : split * 6],
        holdout_observations=case["states"][split:],
        holdout_covariance=np.asarray(case["covariance"])[split * 6 :, split * 6 :],
        fit_times_s=case["times_s"][:split],
        holdout_times_s=case["times_s"][split:],
    )
    assert result["selected_hypothesis"] == "impulsive"
    assert result["holdout_ranking"][0] == "impulsive"
    assert result["intent_established"] is False


def test_external_inadequacy_and_ties_do_not_force_a_verdict():
    case = synthetic_case("passive", seed=3)
    split = case["fit_count"]
    covariance = np.asarray(case["covariance"])
    prediction = np.asarray(case["states"])
    result = score_external_predictions(
        {
            "model_a": {"fit": prediction[:split], "holdout": prediction[split:]},
            "model_b": {"fit": prediction[:split], "holdout": prediction[split:]},
        },
        fit_observations=case["states"][:split],
        fit_covariance=covariance[: split * 6, : split * 6],
        holdout_observations=case["states"][split:],
        holdout_covariance=covariance[split * 6 :, split * 6 :],
    )
    assert result["outcome"] == "ambiguous"
    assert result["selected_hypothesis"] is None
    bad = score_external_predictions(
        {
            "bad_a": {"fit": prediction[:split] + 100.0, "holdout": prediction[split:] + 100.0},
            "bad_b": {"fit": prediction[:split] - 100.0, "holdout": prediction[split:] - 100.0},
        },
        fit_observations=case["states"][:split],
        fit_covariance=covariance[: split * 6, : split * 6],
        holdout_observations=case["states"][split:],
        holdout_covariance=covariance[split * 6 :, split * 6 :],
    )
    assert bad["outcome"] == "no_supported_hypothesis"
    assert bad["unknown_required"]
    with pytest.raises(ValueError, match="disjoint"):
        score_external_predictions(
            {
                "model_a": {"fit": prediction[:split], "holdout": prediction[split:]},
                "model_b": {"fit": prediction[:split], "holdout": prediction[split:]},
            },
            fit_observations=case["states"][:split],
            fit_covariance=covariance[: split * 6, : split * 6],
            holdout_observations=case["states"][split:],
            holdout_covariance=covariance[split * 6 :, split * 6 :],
            fit_times_s=case["times_s"][:split],
            holdout_times_s=case["times_s"][split - 1 : -1],
        )


def test_synthetic_qualification_null_has_no_false_alarm():
    report = qualify_synthetic(seeds=[0, 1])
    assert report["trial_count"] == len(HYPOTHESIS_IDS) * 2
    assert report["null_false_alarm_count"] == 0
    assert report["null_false_alarm_rate"] == 0.0
    assert report["non_maneuver_maneuver_selection_count"] == 0
    assert report["non_maneuver_maneuver_selection_rate"] == 0.0
    assert report["non_null_recovery_rate"] == 1.0
    assert report["intent_established"] is False


def test_close_runner_up_and_zero_margin_ties_are_not_decisive():
    import json

    origin = np.zeros((1, 6))
    args = dict(
        fit_observations=origin,
        fit_covariance=np.ones(6),
        holdout_observations=origin,
        holdout_covariance=np.eye(6),
    )
    # The 0.001 upper-tail threshold lies between 22 and 23 for 6 degrees of freedom.
    close = score_external_predictions(
        {"a": (origin + np.sqrt(22 / 6), origin), "b": (origin + np.sqrt(23 / 6), origin + 100)},
        **args,
    )
    assert close["outcome"] == "ambiguous"
    assert close["fit_margin_bic"] == pytest.approx(1.0)
    json.dumps(close, allow_nan=False)
    tied = {"a": (origin, origin), "b": (origin, origin + 100)}
    assert score_external_predictions(tied, min_bic_margin=0.0, **args)["selected_hypothesis"] is None
    with pytest.raises(ValueError, match="both"):
        score_external_predictions(tied, fit_times_s=[0], **args)
    with pytest.raises(ValueError, match="finite"):
        score_external_predictions(tied, **{**args, "holdout_observations": origin + np.nan})


def test_synthetic_inadequate_fit_is_rejected_even_with_large_margin():
    case = synthetic_case("passive")
    result = compare_hypotheses(
        case["times_s"],
        np.asarray(case["states"]) + 1,
        case["covariance"],
        fit_count=case["fit_count"],
        hypotheses=("passive", "impulsive"),
        initial_state=case["truth_states"][0],
    )
    assert result["unknown_required"]
    assert result["selected_hypothesis"] is None
    with pytest.raises(ValueError, match="unique"):
        qualify_synthetic(seeds=[1, 1])
