"""Exact, sampling-aware statistics for fixed-size reliability studies.

The functions in this module deliberately operate on a declared independent
Bernoulli trial unit.  They do not infer independence from a seed, a grid,
or a collection of time samples.  Campaign owners are responsible for
establishing that the records they pass here satisfy that contract.

The lower confidence bound uses the one-sided exact Clopper--Pearson
construction.  ``confidence`` is the requested coverage, so a 95 percent
bound evaluates the lower beta quantile at ``alpha = 0.05``.  A finite
sample bound is conditional on the declared population and model.
"""

from __future__ import annotations

import math
from numbers import Integral, Real

from scipy.stats import beta, binom

# Beyond this count, a double-precision probability cannot resolve the
# distinction between adjacent all-success bounds for many targets.  Refuse
# such a plan explicitly instead of entering an unbounded doubling loop.
_MAX_PLANNING_TRIALS = 10**15


def _validate_count(value: int, field: str, *, minimum: int = 0) -> int:
    """Validate an integer count without accepting booleans or integer-like floats."""

    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{field} must be an integer.")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{field} must be at least {minimum}.")
    return value


def _validate_probability(
    value: float,
    field: str,
    *,
    allow_zero: bool = False,
    allow_one: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number.")
    value = float(value)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"{field} must lie within [0, 1].")
    if value == 0.0 and not allow_zero:
        raise ValueError(f"{field} must lie within (0, 1].")
    if value == 1.0 and not allow_one:
        raise ValueError(f"{field} must lie within [0, 1).")
    return value


def _validate_confidence(confidence: float) -> float:
    return _validate_probability(confidence, "confidence")


def lower_bound(successes: int, trials: int, confidence: float) -> float | None:
    """Return an exact one-sided lower confidence bound for success probability.

    ``successes`` and ``trials`` describe one fixed, independently sampled
    Bernoulli population.  ``confidence`` is the coverage, for example
    ``0.95``.  With no completed trials there is no statistical evidence and
    ``None`` is returned.  With completed trials and no successes, the bound
    is the observed lower endpoint, zero.

    For an all-success result the beta quantile has a closed form,
    ``alpha ** (1 / trials)``.  Evaluating that form explicitly avoids the
    loss of precision that can occur in a beta-quantile implementation at the
    boundary and gives a stable calculation for large trial counts. Near
    unit reliability, use the complementary bound when adjacent counts
    risk rounding to the same success probability.
    """

    trials = _validate_count(trials, "trials")
    successes = _validate_count(successes, "successes")
    if successes > trials:
        raise ValueError("successes must not exceed trials.")
    confidence = _validate_confidence(confidence)
    if trials == 0:
        return None
    if successes == 0:
        return 0.0

    failures = trials - successes
    if failures == 0:
        log_bound = math.log1p(-confidence) / trials
        bound = math.exp(log_bound)
    else:
        # Use confidence directly. Converting through exp(log(1 - c))
        # can shift an exact threshold or lose a small positive c entirely.
        bound = float(beta.isf(confidence, successes, failures + 1))
    if not 0.0 <= bound <= 1.0:
        raise ArithmeticError("The exact confidence-bound calculation was invalid.")

    # At fixed failure count near unit reliability, the change per trial
    # is about (1 - bound) / trials. Only resolve the complementary tail
    # when that scale approaches the spacing of representable bounds.
    # Otherwise a second, independently rounded quantile can spuriously
    # demote a result that lands exactly on the target.
    if bound >= 0.5 and 1.0 - bound <= trials * math.ulp(bound):
        if failures == 0:
            failure_bound = -math.expm1(log_bound)
        else:
            failure_bound = float(beta.ppf(confidence, failures + 1, successes))
        if not 0.0 <= failure_bound <= 1.0:
            raise ArithmeticError("The exact confidence-bound calculation was invalid.")
        bound = 1.0 - failure_bound
        if bound == 1.0 or 1.0 - bound < failure_bound:
            bound = math.nextafter(bound, 0.0)
    return bound


def _minimum_successes_for_target(trials: int, target: float, confidence: float) -> int | None:
    """Find the smallest success count whose exact bound reaches ``target``."""

    if lower_bound(trials, trials, confidence) < target:
        return None
    low, high = 1, trials
    while low < high:
        middle = (low + high) // 2
        bound = lower_bound(middle, trials, confidence)
        if bound is not None and bound >= target:
            high = middle
        else:
            low = middle + 1
    return low


def minimum_trials(
    target: float,
    confidence: float,
    allowed_failures: int = 0,
) -> int:
    """Return the smallest fixed trial count supporting a reliability claim.

    The planned result permits at most ``allowed_failures`` failures.  The
    returned count is the smallest ``n`` for which the exact lower bound after
    ``n - allowed_failures`` successes reaches ``target``.  Thus a plan with
    ``allowed_failures=0`` is the familiar all-success demonstration count.

    This is a planning calculation.  It does not claim that a future campaign
    will succeed, and it does not make a correlated, adaptive, or grid sample
    eligible for the independent-trial bound.
    """

    target = _validate_probability(target, "target")
    confidence = _validate_confidence(confidence)
    allowed_failures = _validate_count(allowed_failures, "allowed_failures")

    # A fixed number of allowed failures requires at least one success.  The
    # lower bound is monotonic in n when the failure count stays fixed, so a
    # doubling bracket followed by binary search is exact and bounded.
    low = allowed_failures + 1
    if low > _MAX_PLANNING_TRIALS:
        raise ValueError("The requested reliability plan exceeds the supported trial-count range.")
    if allowed_failures == 0:
        # The closed form is both fast and stable near one.  Correct the
        # rounded estimate against the exact implementation at both edges.
        estimate = math.ceil(math.log1p(-confidence) / math.log(target))
        high = max(1, estimate)
    else:
        high = low
    if high > _MAX_PLANNING_TRIALS:
        raise ValueError("The requested reliability plan exceeds the supported trial-count range.")
    while lower_bound(high - allowed_failures, high, confidence) < target:
        if high == _MAX_PLANNING_TRIALS:
            raise ValueError("The requested reliability plan exceeds the supported trial-count range.")
        high = min(2 * high, _MAX_PLANNING_TRIALS)

    while low < high:
        middle = (low + high) // 2
        if lower_bound(middle - allowed_failures, middle, confidence) >= target:
            high = middle
        else:
            low = middle + 1

    # The binary search starts at a valid lower bracket, but keep a small
    # correction loop for floating-point boundary cases in the closed-form
    # estimate and exact beta quantile.
    while low > allowed_failures + 1 and lower_bound(low - 1 - allowed_failures, low - 1, confidence) >= target:
        low -= 1
    while lower_bound(low - allowed_failures, low, confidence) < target:
        if low >= _MAX_PLANNING_TRIALS:
            raise ValueError("The requested reliability plan exceeds the supported trial-count range.")
        low += 1
    return low


def demonstration_power(
    success_probability: float,
    trials: int,
    target: float,
    confidence: float,
    allowed_failures: int = 0,
) -> float:
    """Return the exact probability that a fixed plan will pass.

    ``success_probability`` is an assumed true per-trial success probability.
    The result is the binomial probability of observing enough successes for
    the declared lower bound to reach ``target`` while allowing the declared
    number of failures.  It is a prospective planning quantity, distinct from
    confidence in an observed campaign.
    """

    success_probability = _validate_probability(
        success_probability,
        "success_probability",
        allow_zero=True,
        allow_one=True,
    )
    trials = _validate_count(trials, "trials")
    target = _validate_probability(target, "target")
    confidence = _validate_confidence(confidence)
    allowed_failures = _validate_count(allowed_failures, "allowed_failures")
    if allowed_failures >= trials and trials > 0:
        raise ValueError("allowed_failures must be smaller than trials.")
    if trials == 0:
        return 0.0
    minimum_successes = _minimum_successes_for_target(trials, target, confidence)
    if minimum_successes is None:
        return 0.0
    minimum_successes = max(minimum_successes, trials - allowed_failures)
    if minimum_successes > trials:
        return 0.0
    # sf(k - 1) is the stable upper tail P[X >= k], including at p=0 and p=1.
    return float(binom.sf(minimum_successes - 1, trials, success_probability))


__all__ = ["demonstration_power", "lower_bound", "minimum_trials"]
