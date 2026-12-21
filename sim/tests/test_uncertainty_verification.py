"""Independent uncertainty calibration, coverage and width controls."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from sim.estimation.uncertainty_verification import (
    UNCERTAINTY_VERIFICATION_SCHEMA_VERSION,
    calibrate_uncertainty_profile,
    interval_widths,
    replay_uncertainty_verification,
    validate_independent_split,
    verify_uncertainty_profile,
)


def _population(*, seed: int = 1607, development: int = 30, verification: int = 120, dimension: int = 2):
    rng = np.random.default_rng(seed)
    count = development + verification
    covariances = np.repeat(np.eye(dimension)[None], count, axis=0)
    errors = rng.multivariate_normal(np.zeros(dimension), np.eye(dimension) * 1.7, size=count)
    ids = [f"arc-{index:03d}" for index in range(count)]
    return errors, covariances, ids, ids[:development], ids[development:]


def _calibrate(*, maximum_interval_width: float | None = 20.0, **kwargs):
    errors, covariances, ids, development, _verification = _population()
    return calibrate_uncertainty_profile(
        errors,
        covariances,
        unit_ids=ids,
        development_ids=development,
        envelope={"regime": "synthetic-leo", "horizon_s": 600.0},
        minimum_verification_members=100,
        maximum_interval_width=maximum_interval_width,
        **kwargs,
    )


def test_split_requires_named_disjoint_independent_units():
    result = validate_independent_split([f"train-{i}" for i in range(20)], ["confirm-0"])
    assert result["development_count"] == 20
    assert result["verification_count"] == 1
    assert "adjacent timestamp" in result["independent_unit"]

    with pytest.raises(ValueError, match="overlap"):
        validate_independent_split([f"train-{i}" for i in range(20)], ["train-4"])
    with pytest.raises(ValueError, match="at least 20"):
        validate_independent_split([f"train-{i}" for i in range(19)], ["confirm-0"])


def test_interval_widths_use_declared_covariance_and_increase_with_probability():
    result = interval_widths(np.asarray([[[4.0, 0.0], [0.0, 9.0]]]))
    assert result["dimension"] == 2
    widths = result["widths"]
    assert widths["0.5"]["mean"][0] == pytest.approx(2.0 * np.sqrt(4.0 * 1.38629436112), rel=1.0e-9)
    assert widths["0.9"]["mean"][0] > widths["0.5"]["mean"][0]
    assert widths["0.99"]["mean"][1] > widths["0.95"]["mean"][1]


def test_calibration_freezes_policy_and_replays_held_out_evidence():
    packet = _calibrate()
    verification = packet["verification"]

    assert packet["schema"] == UNCERTAINTY_VERIFICATION_SCHEMA_VERSION
    assert packet["status"] in {"verified_consistent", "verified_inconsistent"}
    assert len(packet["split"]["development_ids"]) == 30
    assert len(packet["split"]["verification_ids"]) == 120
    assert packet["policy"]["coverage_acceptance_at_minimum"]
    assert verification["qualification_performed"]
    assert verification["summary"]["assessment"]["member_count"] == 120
    assert verification["summary"]["width_check"]["declared"]
    assert verification["summary"]["width_check"]["maximum"] == 20.0
    json.dumps(packet, allow_nan=False)

    replayed = replay_uncertainty_verification(packet)
    assert replayed["replayed_without_fit_or_propagation"]
    assert replayed["status"] == verification["status"]
    assert replayed["summary"]["assessment"]["coverage"] == verification["summary"]["assessment"]["coverage"]


def test_frozen_profile_rejects_development_reuse_and_profile_mutation():
    packet = _calibrate()
    errors, covariances, ids, _development, verification_ids = _population()

    with pytest.raises(ValueError, match="overlap"):
        verify_uncertainty_profile(
            packet,
            errors[:2],
            covariances[:2],
            unit_ids=ids[:2],
            envelope=packet["envelope"],
            minimum_members=100,
        )

    changed = copy.deepcopy(packet)
    changed["profile"]["scale"] *= 2.0
    with pytest.raises(ValueError, match="checksum"):
        verify_uncertainty_profile(
            changed,
            errors[30:],
            covariances[30:],
            unit_ids=verification_ids,
            envelope=packet["envelope"],
            minimum_members=100,
        )


def test_undercovering_negative_control_fails_on_independent_units():
    packet = _calibrate()
    errors, covariances, _ids, _development, verification_ids = _population(seed=1608)
    # Keep the frozen profile but make the held-out forecast errors four times
    # wider. A successful fit-side calibration must not hide this control.
    result = verify_uncertainty_profile(
        packet,
        errors[30:] * 4.0,
        covariances[30:],
        unit_ids=verification_ids,
        envelope=packet["envelope"],
        minimum_members=100,
    )
    assert result["status"] == "verified_inconsistent"
    assert not result["summary"]["assessment"]["passed"]


def test_width_gate_rejects_a_useful_interval_that_is_too_wide():
    packet = _calibrate(maximum_interval_width=1.0)
    errors, covariances, _ids, _development, verification_ids = _population()
    result = verify_uncertainty_profile(
        packet,
        errors[30:],
        covariances[30:],
        unit_ids=verification_ids,
        envelope=packet["envelope"],
        minimum_members=100,
    )
    assert result["status"] == "verified_inconsistent"
    assert result["summary"]["width_check"]["passed"] is False
    assert not result["qualification_ready"]


def test_verification_cannot_change_frozen_policy():
    packet = _calibrate()
    errors, covariances, _ids, _development, verification_ids = _population()
    for kwargs, message in (
        ({"minimum_members": 99}, "minimum_members"),
        ({"alpha": 0.02}, "alpha"),
        ({"family_test_count": 2}, "family_test_count"),
        ({"maximum_interval_width": 19.0}, "maximum_interval_width"),
    ):
        with pytest.raises(ValueError, match=message):
            verify_uncertainty_profile(
                packet,
                errors[30:],
                covariances[30:],
                unit_ids=verification_ids,
                envelope=packet["envelope"],
                **kwargs,
            )


def test_missing_width_limit_is_explicitly_unqualified():
    errors, covariances, ids, development, _verification = _population()
    packet = calibrate_uncertainty_profile(
        errors,
        covariances,
        unit_ids=ids,
        development_ids=development,
        envelope={"regime": "no-width-policy"},
        minimum_verification_members=100,
    )
    assert packet["status"] == "verified_unqualified_no_width_limit"
    assert packet["verification"]["qualification_ready"] is False


def test_reference_covariance_and_cross_terms_are_preserved():
    errors, covariances, ids, development, _verification = _population(seed=1609)
    reference = covariances.copy()
    cross = covariances * 0.5
    packet = calibrate_uncertainty_profile(
        errors,
        covariances,
        unit_ids=ids,
        development_ids=development,
        envelope={"regime": "deep-space", "horizon_s": 3600.0},
        minimum_verification_members=100,
        maximum_interval_width=20.0,
        reference_covariances=reference,
        estimate_reference_cross_covariances=cross,
        source_digest="source-v1",
        model_digest="model-v1",
    )
    assert packet["source_digest"] == "source-v1"
    assert packet["model_digest"] == "model-v1"
    assert packet["verification"]["summary"]["assessment"]["reference_uncertainty_included"]
    replayed = replay_uncertainty_verification(packet)
    assert replayed["summary"]["assessment"]["reference_uncertainty_included"]


def test_insufficient_verification_is_descriptive_not_a_probability_claim():
    errors, covariances, ids, development, _verification = _population(verification=10)
    packet = calibrate_uncertainty_profile(
        errors,
        covariances,
        unit_ids=ids,
        development_ids=development,
        envelope={"regime": "sparse", "horizon_s": 60.0},
        minimum_verification_members=100,
        maximum_interval_width=20.0,
    )
    assert packet["status"] == "descriptive_insufficient_independent_units"
    assert packet["verification"]["qualification_performed"] is False
    assert packet["verification"]["coverage_claim"].startswith("empirical_only")


@pytest.mark.parametrize(
    "errors,covariances",
    [
        (np.ones((2, 2)), np.ones((2, 2, 2))),
        (np.ones((2, 2)), np.repeat(np.eye(2)[None], 2, axis=0) * np.nan),
        (np.ones((2, 2)), np.asarray([[[1.0, 2.0], [0.0, 1.0]]] * 2)),
    ],
)
def test_invalid_uncertainty_inputs_fail_closed(errors, covariances):
    with pytest.raises(ValueError):
        calibrate_uncertainty_profile(
            errors,
            covariances,
            unit_ids=["a", "b"],
            development_ids=["a", "b"],
            envelope={"regime": "invalid"},
        )


def test_freeze_before_independent_drift_change_and_noise_shift(tmp_path, capsys):
    """A training-only CLI packet is fixed before any held-out draws exist."""
    from sim.estimation.forecast_tools import main

    def call(action, **data):
        file = tmp_path / (action + ".json")
        file.write_text(json.dumps(data))
        main([action, str(file)])
        return json.loads(capsys.readouterr().out)

    n = 500
    training = [f"development-{i}" for i in range(n)]
    rng = np.random.default_rng(9620)
    envelope = dict(regime="synthetic residual drift", units=["km"], horizon_s=300)
    packet = call(
        "calibrate",
        errors=rng.normal(size=(n, 1)).tolist(),
        covariances=[[[1.0]]] * n,
        unit_ids=training,
        development_ids=training,
        envelope=envelope,
        maximum_interval_width=5.0,
        minimum_verification_members=400,
        probabilities=[0.95],
    )
    assert packet["verification"]["status"] == "unavailable_no_verification_units"
    for name, sigma, shift in [("drift", 1, 0), ("change", 1, 2), ("variable", 3, 0), ("quiet", 0.15, 0)]:
        errors = shift + sigma * rng.normal(size=(n, 1))
        result = call(
            "verify",
            packet=packet,
            errors=errors.tolist(),
            covariances=[[[1.0]]] * n,
            unit_ids=[f"{name}-{i}" for i in range(n)],
            envelope=envelope,
        )
        assert result["qualification_ready"] == (name == "drift")
        assert result["summary"]["error_mean"][0] == pytest.approx(shift, abs=0.35)
        assert result["profile_sha256"] == packet["profile"]["sha256"]
