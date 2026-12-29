"""Independent checks for fixed-size exact reliability calculations."""

from __future__ import annotations

import math

import pytest
from scipy.optimize import brentq

from sim.analysis.confidence_statistics import demonstration_power, lower_bound, minimum_trials


def _success_tail(successes, trials, probability):
    """Independent binomial upper tail using only finite integer arithmetic."""

    return sum(
        math.comb(trials, count)
        * probability**count
        * (1.0 - probability) ** (trials - count)
        for count in range(successes, trials + 1)
    )


def _reference_lower_bound(successes, trials, confidence):
    """Invert the binomial tail directly, without a beta quantile call."""

    if successes == 0:
        return 0.0
    if successes == trials:
        return math.exp(math.log1p(-confidence) / trials)
    alpha = 1.0 - confidence
    return brentq(
        lambda probability: _success_tail(successes, trials, probability) - alpha,
        0.0,
        1.0,
        xtol=1e-14,
    )


def test_lower_bound_matches_independent_combinatorial_inversion():
    # Enumerating every observed count at small n exercises both interior and
    # boundary cases. The reference uses math.comb and a root of the defining
    # binomial tail, rather than the implementation's beta quantile.
    for trials in range(1, 15):
        for successes in range(trials + 1):
            expected = _reference_lower_bound(successes, trials, 0.95)
            assert lower_bound(successes, trials, 0.95) == pytest.approx(expected, rel=1e-11, abs=1e-13)


def test_lower_bound_handles_zero_and_all_successes_with_stable_edges():
    assert lower_bound(0, 100, 0.95) == 0.0
    assert lower_bound(0, 0, 0.95) is None
    expected = math.exp(math.log(0.05) / 299)
    assert lower_bound(299, 299, 0.95) == pytest.approx(expected, rel=1e-14)
    assert lower_bound(299, 299, 0.95) > 0.99


@pytest.mark.parametrize(
    ("target", "confidence", "expected"),
    ((0.99, 0.95, 299), (0.999, 0.95, 2995), (0.99, 0.90, 230)),
)
def test_minimum_trials_all_successes_has_adjacent_count_regression(target, confidence, expected):
    actual = minimum_trials(target, confidence)
    assert actual == expected
    assert lower_bound(actual, actual, confidence) >= target
    assert lower_bound(actual - 1, actual - 1, confidence) < target


@pytest.mark.parametrize(
    ("allowed_failures", "expected"),
    ((1, 473), (2, 628), (5, 1049)),
)
def test_minimum_trials_accounts_for_allowed_failures(allowed_failures, expected):
    actual = minimum_trials(0.99, 0.95, allowed_failures)
    assert actual == expected
    assert lower_bound(actual - allowed_failures, actual, 0.95) >= 0.99
    assert lower_bound(actual - 1 - allowed_failures, actual - 1, 0.95) < 0.99


def test_power_matches_independent_binomial_upper_tail_reference():
    # At 299 trials, the 99 percent claim at 95 percent confidence requires
    # all 299 trials to succeed.
    expected = _success_tail(299, 299, 0.995)
    assert demonstration_power(0.995, 299, 0.99, 0.95) == pytest.approx(expected, rel=1e-13)


def test_power_matches_combinatorial_enumeration_for_small_plans():
    for trials in range(1, 13):
        for allowed_failures in (0, 1):
            if allowed_failures >= trials:
                continue
            for probability in (0.0, 0.2, 0.5, 0.95, 1.0):
                eligible = [
                    successes
                    for successes in range(trials + 1)
                    if successes >= trials - allowed_failures
                    and _reference_lower_bound(successes, trials, 0.9) >= 0.6
                ]
                expected = 0.0 if not eligible else _success_tail(min(eligible), trials, probability)
                actual = demonstration_power(
                    probability,
                    trials,
                    0.6,
                    0.9,
                    allowed_failures=allowed_failures,
                )
                assert actual == pytest.approx(expected, rel=1e-11, abs=1e-13)


def test_power_respects_allowed_failures_and_impossible_plans():
    no_failures = demonstration_power(0.995, 473, 0.99, 0.95)
    one_failure = demonstration_power(0.995, 473, 0.99, 0.95, allowed_failures=1)
    assert no_failures < one_failure
    assert demonstration_power(0.995, 1, 0.99, 0.95) == 0.0
    assert demonstration_power(0.0, 299, 0.99, 0.95) == 0.0
    assert demonstration_power(1.0, 299, 0.99, 0.95) == 1.0


@pytest.mark.parametrize(
    "call",
    (
        lambda: lower_bound(1, 0, 0.95),
        lambda: lower_bound(2, 1, 0.95),
        lambda: lower_bound(1, 2, 1.0),
        lambda: minimum_trials(1.0, 0.95),
        lambda: minimum_trials(0.99, 0.95, -1),
        lambda: demonstration_power(0.5, 10, 0.99, 0.95, allowed_failures=10),
        lambda: minimum_trials(math.nextafter(1.0, 0.0), 0.95),
    ),
)
def test_invalid_counts_and_probabilities_are_rejected(call):
    with pytest.raises(ValueError):
        call()


def test_planning_range_error_is_explicit_for_unresolvable_target():
    with pytest.raises(ValueError, match="supported trial-count range"):
        minimum_trials(math.nextafter(1.0, 0.0), 0.95)


def test_small_positive_confidence_preserves_the_failure_tail():
    # With one success the complementary tail is (1 - p)**20.
    confidence = 1e-20
    assert lower_bound(1, 20, confidence) == pytest.approx(0.9, abs=1e-15)
    assert minimum_trials(0.95, confidence, 19) > 20
    # At target reliability, the chance of 18+ failures is below the
    # confidence level, but 17+ reaches it. Four successes are required.
    assert _success_tail(18, 20, 0.05) < confidence < _success_tail(17, 20, 0.05)
    assert demonstration_power(0.2, 20, 0.95, confidence, 19) == pytest.approx(_success_tail(4, 20, 0.2))


def test_exact_half_probability_includes_the_boundary_outcome():
    # At p=1/2, P(X>=4) = (15 + 6 + 1) / 64 for six trials.
    confidence = 42 / 64
    assert lower_bound(4, 6, confidence) == 0.5
    assert minimum_trials(0.5, confidence, 2) == 6
    assert demonstration_power(0.5, 6, 0.5, confidence, 2) == pytest.approx(22 / 64)


@pytest.mark.parametrize("allowed_failures", [0, 1])
def test_high_reliability_plan_meets_the_defining_tail_at_adjacent_counts(allowed_failures):
    target = 0.9999999999999921
    confidence = 0.95

    def tail(n):
        # Exact all-success term plus, when allowed, exactly one failure.
        return target**n + allowed_failures * n * (1 - target) * target ** (n - 1)

    count = minimum_trials(target, confidence, allowed_failures)
    assert tail(count) <= 1 - confidence < tail(count - 1)
    assert lower_bound(count - allowed_failures, count, confidence) >= target
    assert lower_bound(count - 1 - allowed_failures, count - 1, confidence) < target


@pytest.mark.parametrize(
    ("trials", "failures", "target"),
    [(3, 0, 9 / 16), (14, 2, 5 / 8)],
)
def test_exact_dyadic_threshold_is_eligible(trials, failures, target):
    # Each term and the sum are exactly representable for these inputs.
    successes = trials - failures
    confidence = 1 - _success_tail(successes, trials, target)
    assert lower_bound(successes, trials, confidence) == target
    assert minimum_trials(target, confidence, failures) == trials
    assert demonstration_power(0.5, trials, target, confidence, failures) == pytest.approx(
        _success_tail(successes, trials, 0.5)
    )


def test_resolvable_all_success_bound_preserves_retained_assessment_precision():
    # A one-bit change here invalidates the digest of a retained assessment.
    assert lower_bound(59, 59, 0.95) == math.exp(math.log1p(-0.95) / 59)
