"""Analytic TCA references for multiple and closely spaced stationary roots."""

import pytest

from sim.analysis.conjunction_geometry import ConjunctionGeometryError, StateHistory, refine_time_of_closest_approach


def _closest(backend, state):
    times = [0.0, 1.0]
    primary = StateHistory.from_arrays(times, [state(t) for t in times])
    secondary = StateHistory.from_arrays(times, [[0, 0, 7000, 0, 0, 0]] * 2)
    return refine_time_of_closest_approach(primary, secondary, numeric_backend=backend)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("epoch", [0.375, 0.5, 1.0])
@pytest.mark.parametrize("degree", [2, 3])
def test_flat_minimum_has_zero_relative_speed(backend, epoch, degree):
    # Squared distance = 0.01² + (t - epoch)^(2*degree). Its derivative
    # has one distinct root, of multiplicity three or five.
    def state(t):
        x = t - epoch
        return [x**degree, 0.01, 7000, degree * x ** (degree - 1), 0, 0]

    result = _closest(backend, state)
    assert result["time_s"] == epoch
    assert result["at_search_boundary"] is (epoch == 1.0)
    assert result["relative_speed_km_s"] == 0.0
    assert result["miss_distance_km"] == pytest.approx(0.01, abs=1e-15)
    assert result["resources"]["winning_interval_stationary_roots"] == int(epoch < 1.0)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("epoch", [1.0, 1.0 - 2**-12])
def test_nonzero_speed_quartic_miss_preserves_boundary_disposition(backend, epoch):
    # x² + (1/2 - x²)² = 1/4 + x⁴. The speed at the minimum is 1 km/s.
    def state(t):
        x = t - epoch
        return [x, 0.5 - x**2, 7000, 1, -2 * x, 0]

    result = _closest(backend, state)
    assert result["time_s"] == epoch
    assert result["at_search_boundary"] is (epoch == 1.0)
    assert result["relative_speed_km_s"] == 1.0
    assert result["miss_distance_km"] == 0.5


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_clustered_crossings_keep_all_five_stationary_points(backend):
    # Three equal minima at x = 0, ±delta, separated by the maxima
    # at x = ±delta/sqrt(3). The earliest minimum must win the tie.
    delta = 2**-14

    def state(t):
        x = t - 0.5
        return [x * (x**2 - delta**2), 0.01, 7000, 3 * x**2 - delta**2, 0, 0]

    result = _closest(backend, state)
    assert result["resources"]["winning_interval_stationary_roots"] == 5
    assert result["time_s"] == 0.5 - delta
    assert result["miss_distance_km"] == pytest.approx(0.01, abs=1e-15)
    assert result["relative_speed_km_s"] == pytest.approx(2 * delta**2, abs=1e-15)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_irrational_crossing_after_stationary_start(backend):
    result = _closest(backend, lambda t: [t**3 - 0.5, 0.01, 7000, 3 * t**2, 0, 0])
    assert result["time_s"] == pytest.approx(0.5 ** (1 / 3), abs=1e-15)
    assert result["resources"]["winning_interval_stationary_roots"] == 1


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_repeated_root_at_non_dyadic_fraction_of_offset_window(backend):
    # x = (t - 16)² / 4096 km, so TCA is one third of the way from 8 to 32 s.
    times = [8, 32]
    primary = StateHistory.from_arrays(
        times, [[(t - 16)**2 / 4096, 0.01, 7000, (t - 16) / 2048, 0, 0] for t in times]
    )
    secondary = StateHistory.from_arrays(times, [[0, 0, 7000, 0, 0, 0]] * 2)
    result = refine_time_of_closest_approach(primary, secondary, numeric_backend=backend)
    assert result["time_s"] == pytest.approx(16.0, abs=1e-13)
    assert result["relative_speed_km_s"] == pytest.approx(0, abs=1e-15)
    assert result["resources"]["winning_interval_stationary_roots"] == 1


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_unrepresentable_scaled_velocities_still_rejected(backend):
    primary = StateHistory.from_arrays([0, 2], [[0, 0, 7000, 1e308, 0, 0], [0, 0, 7000, -1e308, 0, 0]])
    secondary = StateHistory.from_arrays([0, 2], [[0, 0, 7000, 0, 0, 0]] * 2)
    with pytest.raises(ConjunctionGeometryError, match="Relative history scale overflowed"):
        refine_time_of_closest_approach(primary, secondary, numeric_backend=backend)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("times", [[0, 4096], [-4096, 0, 4096]])
def test_quartic_minimum_distinguished_from_knot_with_identical_rounded_range(backend, times):
    # Squared range = 1/4 + x⁴. At t=0 the excess is exactly 2^-56 km²,
    # preserved by the input coordinates but lost by rounding the norm.
    def state(t):
        x = (t - 0.25) / 4096
        return [x, 0.5 - x**2, 7000, 1 / 4096, -2 * x / 4096, 0]

    primary = StateHistory.from_arrays(times, [state(t) for t in times])
    secondary = StateHistory.from_arrays(times, [[0, 0, 7000, 0, 0, 0]] * len(times))
    result = refine_time_of_closest_approach(primary, secondary, numeric_backend=backend)
    assert result["time_s"] == 0.25
    assert not result["at_search_boundary"]
    assert result["miss_distance_km"] == 0.5
    assert result["relative_position_dot_velocity_km2_s"] == 0.0


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("first", [0.0, 0.25])
def test_earliest_true_minimum_wins_when_all_norms_round_identically(backend, first):
    # The only minima are the two zeros of the quadratic x coordinate.
    def state(t):
        return [(t - first) * (t - 0.75) * 2**-30, 0.5, 7000, (2 * t - first - 0.75) * 2**-30, 0, 0]

    result = _closest(backend, state)
    assert result["time_s"] == first
    assert result["at_search_boundary"] is (first == 0.0)
    assert result["miss_distance_km"] == 0.5


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_stationary_endpoint_maximum_cannot_win_rounded_tie(backend):
    result = _closest(backend, lambda t: [(t**2 - 0.25) * 2**-30, 0.5, 7000, t * 2**-29, 0, 0])
    assert result["time_s"] == 0.5
    assert not result["at_search_boundary"]


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_interior_maximum_rounding_below_boundary_minimum_is_excluded(backend):
    # x = t(2-t) * 2^-33 has zeros at t=0 and t=2 and a local range
    # maximum at t=1. Interpolation at 1/3 rounds the constant y
    # down by one ulp, making the maximum appear closer than either minimum.
    times = [0, 3]
    primary = StateHistory.from_arrays(
        times, [[t * (2 - t) * 2**-33, 0.1, 7000, (2 - 2 * t) * 2**-33, 0, 0] for t in times]
    )
    secondary = StateHistory.from_arrays(times, [[0, 0, 7000, 0, 0, 0]] * 2)
    result = refine_time_of_closest_approach(primary, secondary, numeric_backend=backend)
    assert result["time_s"] == 0.0
    assert result["at_search_boundary"]
    assert result["relative_speed_km_s"] == 2**-32


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_interior_minimum_rounding_above_decreasing_endpoint_is_retained(backend):
    # Exact squared range is 1/4 + x^4. The Hermite evaluation at the
    # non-dyadic fraction 1/4800 can round the minimum up by one ulp.
    times = [0, 300]

    def state(t):
        x = (t - 0.0625) / 4096
        return [x, 0.5 - x**2, 7000, 1 / 4096, -2 * x / 4096, 0]

    primary = StateHistory.from_arrays(times, [state(t) for t in times])
    secondary = StateHistory.from_arrays(times, [[0, 0, 7000, 0, 0, 0]] * 2)
    result = refine_time_of_closest_approach(primary, secondary, numeric_backend=backend)
    assert result["time_s"] == pytest.approx(0.0625, rel=0, abs=2e-13)
    assert not result["at_search_boundary"]


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize(
    "start, stop, winner",
    [(0.0, 2.0**-1074, 0.0), (2.0**-1074, 0.0, 1.0), (2.0**-1074, 2.0**-1074, 0.0)],
)
def test_single_sign_controls_keep_stationary_ends_and_rounded_ties(backend, start, stop, winner):
    # Both endpoint derivatives vanish and the ranges round to 1 throughout.
    # Only the exact interior trend distinguishes descent from a constant arc.
    result = _closest(backend, lambda t: [start if t == 0.0 else stop, 1, 7000, 0, 0, 0])
    assert result["time_s"] == winner
    assert result["miss_distance_km"] == 1.0
    assert result["at_search_boundary"]
    assert result["resources"] == {
        "intervals": 1, "distance_evaluations": 2, "winning_interval_stationary_roots": 0,
    }
