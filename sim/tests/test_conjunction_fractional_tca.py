"""Independent linear TCA and Gaussian disk references on fractional time grids."""

import numpy as np
import pytest
from scipy.stats import ncx2

from sim.analysis.conjunction_geometry import StateHistory, refine_time_of_closest_approach
from sim.analysis.conjunction_workflow import ConjunctionAssessmentError, ConjunctionObject, assess_histories


def _assess(primary, secondary, position_covariance, backend):
    def participant(name, history, fraction):
        covariance = np.zeros((6, 6))
        covariance[:3, :3] = fraction * position_covariance
        return ConjunctionObject.from_mapping(
            {
                "object_id": name,
                "initial_state_eci_km_km_s": history.states_eci_km_km_s[0],
                "covariance_eci_km_at_tca": covariance,
                "hard_body_radius_m": 5.0,
            }
        )

    return assess_histories(
        participant("primary", primary, 0.25),
        participant("secondary", secondary, 0.75),
        primary,
        secondary,
        numeric_backend=backend,
        probability_numeric_backend=backend,
    )


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("start", [0.2, 0.3])
def test_approach_through_fractional_endpoint_withholds_pc(backend, start):
    # start + (stop - start) rounds below stop for 0.2 and above for 0.3.
    # The actual crossing at t=1 lies beyond the common observation window.
    times = [start, 0.9]
    primary = StateHistory.from_arrays(times, [[1.0 - t, 0, 7000, -1, 0, 0] for t in times])
    secondary = StateHistory.from_arrays([0, 1], [[0, 0, 7000, 0, 0, 0]] * 2)

    result = _assess(primary, secondary, np.eye(3) * 1e-4, backend)

    closest = result["closest_approach"]
    assert closest["time_s"] == times[-1]
    assert closest["at_search_boundary"]
    assert closest["miss_distance_km"] == pytest.approx(0.1, abs=1e-15)
    assert result["status"] == "incomplete_search_window"
    assert result["probability"] is None


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("miss_km", [0.005, 0.01, 0.05])
def test_interior_oblique_crossing_matches_noncentral_chi_squared(backend, miss_km):
    # Orthogonal unit vectors give an exact linear TCA at 0.625 s. The
    # velocity direction has 64 times the variance of either plane axis.
    direction = np.array([1, 2, 2]) / 3.0
    offset = np.array([2, 1, -2]) / 3.0
    velocity = 3.0 * direction
    center = np.array([0.0, 0.0, 1.0])
    times = [0.2, 0.9]
    primary = StateHistory.from_arrays(
        times, [np.r_[center + miss_km * offset + (t - 0.625) * velocity, velocity] for t in times]
    )
    secondary = StateHistory.from_arrays([0, 0.4, 1], [np.r_[center, np.zeros(3)]] * 3)
    sigma = 0.01
    combined = sigma**2 * (np.eye(3) + 63.0 * np.outer(direction, direction))

    result = _assess(primary, secondary, combined, backend)

    closest = result["closest_approach"]
    assert closest["time_s"] == pytest.approx(0.625, abs=1e-13)
    assert closest["miss_distance_km"] == pytest.approx(miss_km, abs=1e-13)
    assert not closest["at_search_boundary"]
    assert result["status"] == "completed"
    # Standardized squared distance has two normal components and
    # noncentrality (miss/sigma)^2. SciPy's Boost CDF is independent of
    # OEL's conditional integration. Require the fine quadrature tolerances.
    radius_km = 0.01
    expected = ncx2.cdf((radius_km / sigma) ** 2, df=2, nc=(miss_km / sigma) ** 2)
    assert result["probability"]["collision_probability"] == pytest.approx(expected, rel=1e-10, abs=1e-13)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_no_representable_interior_epoch_withholds_pc(backend):
    # A mathematical root halfway between adjacent floats rounds to the
    # window boundary. The returned epoch must govern the Pc decision.
    times = [1.0, np.nextafter(1.0, 2.0)]
    half = (times[1] - times[0]) / 2
    primary = StateHistory.from_arrays(times, [[half, 0, 7000, -1, 0, 0], [-half, 0, 7000, -1, 0, 0]])
    secondary = StateHistory.from_arrays(times, [[0, 0, 7000, 0, 0, 0]] * 2)

    result = _assess(primary, secondary, np.eye(3) * 1e-4, backend)

    assert result["closest_approach"]["time_s"] in times
    assert result["closest_approach"]["at_search_boundary"]
    assert result["probability"] is None


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("swap", [False, True])
def test_reversal_at_tca_cannot_project_an_unflown_crossing(backend, swap):
    # x(t) = 0.1 + 0.01 |t - 0.9| km never drops below 100 m. Overlap
    # would require at least a 9-sigma error along x. Extending either
    # segment through the reversal instead gives a zero plane miss.
    times = [0.2, 0.9, 1.8]
    turning = StateHistory.from_arrays(
        times,
        [[0.107, 0, 7000, -0.01, 0, 0], [0.1, 0, 7000, 0.01, 0, 0], [0.109, 0, 7000, 0.01, 0, 0]],
        incoming_velocities_eci_km_s=[[-0.01, 0, 0], [-0.01, 0, 0], [0.01, 0, 0]],
    )
    stationary = StateHistory.from_arrays([0, 2], [[0, 0, 7000, 0, 0, 0]] * 2)
    primary, secondary = (stationary, turning) if swap else (turning, stationary)

    closest = refine_time_of_closest_approach(primary, secondary, numeric_backend=backend)
    assert closest["time_s"] == times[1]
    assert closest["miss_distance_km"] == pytest.approx(0.1, abs=1e-15)
    assert abs(closest["relative_range_rate_km_s"]) == pytest.approx(0.01, abs=1e-15)
    with pytest.raises(ConjunctionAssessmentError, match="relative velocity is discontinuous"):
        _assess(primary, secondary, np.eye(3) * 1e-4, backend)


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_common_impulse_at_tca_preserves_linear_relative_motion(backend):
    def history(speed, y):
        return StateHistory.from_arrays(
            [0, 1, 2],
            [[-speed, y, 7000, speed, 0, 0], [0, y, 7000, speed, 1, 0], [speed, y + 1, 7000, speed, 1, 0]],
            incoming_velocities_eci_km_s=[[speed, 0, 0], [speed, 0, 0], [speed, 1, 0]],
        )

    result = _assess(history(1, 0.01), history(0, 0), np.eye(3) * 1e-4, backend)

    assert result["closest_approach"]["time_s"] == 1.0
    assert result["probability"]["collision_probability"] == pytest.approx(ncx2.cdf(1, 2, 1), rel=1e-10)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("drop", [0.0, 2.0**-59])
def test_equal_boundary_and_interior_misses_keep_earliest_tca(backend, drop):
    # x = t(1-t)/256 vanishes at 0 and 1. A constant y = 0.01 must
    # not round down at u = 1/3. With y += drop*t*(3-t)*(0.5-t)
    # both endpoints still match, but y at t = 1 is genuinely one ulp lower.
    times = [0.0, 3.0]
    k = 1 / 256
    primary = StateHistory.from_arrays(
        times, [[0, 0.01, 7000, k, 1.5 * drop, 0], [-6 * k, 0.01, 7000, -5 * k, 7.5 * drop, 0]]
    )
    secondary = StateHistory.from_arrays(times, [[0, 0, 7000, 0, 0, 0]] * 2)

    result = _assess(primary, secondary, np.eye(3) * 1e-4, backend)

    if drop == 0:
        assert result["closest_approach"]["time_s"] == 0.0
        assert result["status"] == "incomplete_search_window"
        assert result["probability"] is None
    else:
        assert result["closest_approach"]["time_s"] == pytest.approx(1.0, abs=1e-13)
        assert result["status"] == "completed"
