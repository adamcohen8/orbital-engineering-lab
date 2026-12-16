"""Tests for causal receiver-history forecast calibration."""

from datetime import date, timedelta

import numpy as np
import pytest

from sim.estimation.receiver_calibration import (
    CausalReceiverCalibrationModel,
    build_matured_receiver_proxies,
    fit_causal_receiver_calibration,
    predict_causal_receiver_calibration,
)


def _records(count=64, *, target=True):
    rng = np.random.default_rng(1606)
    rows = []
    for index in range(count):
        state = np.array([100.0 + index, -20.0 + index * 0.2, 4.0])
        forecasts = {
            str(h): state + rng.normal(0.0, 0.1, 3) + np.array([0.2 * h, -0.1 * h, 0.03 * h]) for h in (1, 2, 3)
        }
        row = {
            "issue_id": f"issue-{index}",
            "issue_time": date(2026, 1, 1) + timedelta(days=index),
            "state": state,
            "forecasts": forecasts,
        }
        if target:
            row["target_error"] = rng.normal(0.0, 0.2, 3) + np.array([0.01, -0.02, 0.03])
        rows.append(row)
    return rows


def test_matured_proxy_uses_only_past_forecasts_and_preserves_target_error():
    rows = _records(10)
    proxies = build_matured_receiver_proxies(rows)
    assert len(proxies) == 7
    assert proxies[0]["issue_id"] == "issue-3"
    assert proxies[0]["proxy_source_issue_ids"] == ["issue-2", "issue-1", "issue-0"]
    assert proxies[0]["proxy"].shape == (9,)
    np.testing.assert_allclose(proxies[0]["target_error"], rows[3]["target_error"])
    with pytest.raises(ValueError, match="no complete"):
        build_matured_receiver_proxies(rows[:3])
    sequence = build_matured_receiver_proxies(rows, include_incomplete=True)
    assert sequence[0]["proxy"] is None
    assert sequence[3]["proxy"].shape == (9,)


def test_fit_predict_and_round_trip_reject_training_overlap():
    proxies = build_matured_receiver_proxies(_records())
    training = proxies[:40]
    evaluation = proxies[43:]
    model = fit_causal_receiver_calibration(training, minimum_records=20, source="synthetic")
    assert model.digest == CausalReceiverCalibrationModel.from_mapping(model.to_mapping()).digest
    result = predict_causal_receiver_calibration(model.to_mapping(), evaluation)
    assert result["model_sha256"] == model.digest
    assert len(result["forecasts"]) == len(evaluation)
    assert np.asarray(result["forecasts"][0]["covariance"]).shape == (3, 3)
    with pytest.raises(ValueError, match="source"):
        model.predict(evaluation, source="different-source")
    with pytest.raises(ValueError, match="overlap"):
        model.predict([evaluation[0], training[-1]])


def test_crossfit_and_purged_estimators_are_frozen_and_positive():
    proxies = build_matured_receiver_proxies(_records())
    for estimator in ("leave_one_issue_out", "purged"):
        model = fit_causal_receiver_calibration(
            proxies[:55], residual_estimator=estimator, minimum_records=20, source="synthetic"
        )
        assert model.residual_estimator == estimator
        assert np.linalg.eigvalsh(model.residual_covariance).min() > 0.0
        assert model.to_mapping()["sha256"] == model.digest


def test_causal_model_rejects_unknown_fields_and_future_training_records():
    proxies = build_matured_receiver_proxies(_records())
    model = fit_causal_receiver_calibration(proxies[:40], minimum_records=20)
    with pytest.raises(ValueError, match="unknown"):
        CausalReceiverCalibrationModel.from_mapping({"unexpected": 1})
    with pytest.raises(ValueError, match="overlap"):
        model.predict(proxies[40:43])
    bad = dict(proxies[43], issue_id="issue-40")
    with pytest.raises(ValueError, match="overlap"):
        model.predict([bad])


def test_input_validation_rejects_duplicate_issue_times_and_rank_deficiency():
    proxies = build_matured_receiver_proxies(_records())
    duplicate = dict(proxies[0], issue_id="different")
    duplicate["issue_time_s"] = proxies[0]["issue_time_s"]
    with pytest.raises(ValueError, match="unique"):
        fit_causal_receiver_calibration([proxies[0], duplicate], minimum_records=2)
    singular = [dict(row, proxy=np.zeros_like(row["proxy"])) for row in proxies[:20]]
    with pytest.raises(ValueError, match="rank deficient"):
        fit_causal_receiver_calibration(singular, minimum_records=10)
