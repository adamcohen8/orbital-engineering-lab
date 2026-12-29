from __future__ import annotations

import pytest

from sim.flight_software.clocks import AffineClockModel, IdealClockModel, compare_clock_tags
from sim.flight_software.contracts import ClockScale, ClockTag, TimeValidity, ValidityInterval


def test_ideal_clock_quantizes_and_round_trips_elapsed_ticks() -> None:
    clock = IdealClockModel("clock", tick_period_ns=1_000)
    tag = clock.tag_from_sim_time_ns(12_345)
    assert tag.ticks == 12
    assert clock.sim_time_ns_from_tag(tag) == 12_000


def test_affine_clock_models_bias_drift_and_invalid_negative_epoch() -> None:
    clock = AffineClockModel("clock", tick_period_ns=100, bias_ns=10, drift_fraction=0.1)
    assert clock.tag_from_sim_time_ns(1_000).ticks == 11
    invalid = AffineClockModel("clock", bias_ns=-100).tag_from_sim_time_ns(0)
    assert invalid.validity is TimeValidity.INVALID
    assert invalid.ticks == 0


@pytest.mark.parametrize("bias_ns", [0, 13, -13])
def test_zero_drift_preserves_exact_ticks_at_long_elapsed_times(bias_ns: int) -> None:
    clock = AffineClockModel("clock", tick_period_ns=1, bias_ns=bias_ns)
    elapsed_ns = 2**53 + 1

    tag = clock.tag_from_sim_time_ns(elapsed_ns)

    assert tag.ticks == elapsed_ns + bias_ns
    assert clock.sim_time_ns_from_tag(tag) == elapsed_ns


@pytest.mark.parametrize("sign", [-1, 1])
def test_affine_clock_preserves_adjacent_long_elapsed_ticks_with_drift(sign: int) -> None:
    clock = AffineClockModel("clock", tick_period_ns=1, drift_fraction=sign * 2**-20)
    base_ns = 2**53
    # The drift contributes exactly +/- 2**33 ns at the base, then less than half a ns.
    first = clock.tag_from_sim_time_ns(base_ns)
    second = clock.tag_from_sim_time_ns(base_ns + 1)
    assert first.ticks == base_ns + sign * 2**33
    assert second.ticks == first.ticks + 1
    assert compare_clock_tags(first, second) == -1


@pytest.mark.parametrize("sign", [-1, 1])
def test_affine_clock_inverts_long_elapsed_ticks_with_drift(sign: int) -> None:
    clock = AffineClockModel("clock", tick_period_ns=1, drift_fraction=sign * 2**-20)
    tag = ClockTag("clock", 2**53 + sign * 2**33 + 1, 1, ClockScale.ONBOARD)
    assert clock.sim_time_ns_from_tag(tag) == 2**53 + 1


def test_affine_clock_rounds_half_ticks_to_even_before_applying_bias() -> None:
    clock = AffineClockModel("clock", tick_period_ns=1, drift_fraction=0.5, bias_ns=1)
    assert clock.tag_from_sim_time_ns(1).ticks == 3
    assert clock.tag_from_sim_time_ns(3).ticks == 5


def test_clock_comparison_and_validity_require_one_domain() -> None:
    first = ClockTag("clock", 1, 1_000, ClockScale.ONBOARD)
    second = ClockTag("clock", 2, 1_000, ClockScale.ONBOARD)
    assert compare_clock_tags(first, second) == -1
    with pytest.raises(ValueError, match="not directly comparable"):
        compare_clock_tags(first, ClockTag("other", 2, 1_000, ClockScale.ONBOARD))
    with pytest.raises(ValueError, match="same clock domain"):
        ValidityInterval(first, ClockTag("other", 2, 1_000, ClockScale.ONBOARD))
