import math

import numpy as np
import pytest

from sim.dynamics.orbit import solve_multi_revolution_lambert
from sim.dynamics.orbit.two_body import propagate_two_body_rk4


@pytest.mark.parametrize("turns,short", [(1, True), (1, False), (3, True), (3, False)])
def test_each_branch_arrives_with_requested_winding(turns, short):
    start = np.array([1.0, 0.0, 0.0])
    end = np.array([0.0, 0.8, 0.6])
    duration = math.tau * (turns + (0.25 if short else 0.75))
    result = solve_multi_revolution_lambert(
        start, end, duration, revolutions=turns, short_way=short, mu_km3_s2=1.0, tolerance_s=1e-12
    )
    left, right = result.branches
    assert (left.branch, right.branch) == ("lower_phase", "higher_phase")
    assert left.phase_rad < right.phase_rad and result.minimum_time_s < duration
    expected_circular_velocity = end if short else -end
    assert min(np.linalg.norm(b.v1_km_s - expected_circular_velocity) for b in result.branches) < 1e-12
    for branch in result.branches:
        state = np.r_[start, branch.v1_km_s]
        angles = [0.0]
        steps = 8192 * turns
        for _ in range(steps):
            state = propagate_two_body_rk4(state, duration / steps, 1.0, np.zeros(3))
            angles.append(math.atan2(state[:3] @ end, state[0]))
        np.testing.assert_allclose(state[:3], end, rtol=0, atol=2e-7)
        np.testing.assert_allclose(state[3:], branch.v2_km_s, rtol=0, atol=2e-7)
        winding = np.unwrap(angles)[-1] / math.tau
        assert winding == pytest.approx(turns + 0.25 if short else -turns - 0.75, abs=2e-7)


def test_minimum_and_coalescence_band():
    def solve(time):
        return solve_multi_revolution_lambert(
            [3, 1, 2], [0, 2, -1], time, revolutions=2, mu_km3_s2=2.0, tolerance_s=1e-9
        )

    lower = solve(1)
    assert lower.branches == ()
    minimum = lower.minimum_time_s
    for delta in (-0.5e-9, 0, 0.5e-9):
        (tangent,) = solve(minimum + delta).branches
        assert tangent.branch == "minimum" and abs(tangent.residual_s) <= 1e-9
    assert not solve(minimum - 1e-7).branches
    a, b = solve(minimum + 1e-7).branches
    assert a.phase_rad < tangent.phase_rad < b.phase_rad


def test_native_multirevolution_matches_explicit_python_branches() -> None:
    args = dict(
        r1_km=[1.0, 0.0, 0.0],
        r2_km=[0.0, 0.8, 0.6],
        time_of_flight_s=math.tau * 2.25,
        revolutions=2,
        mu_km3_s2=1.0,
        short_way=True,
        tolerance_s=1.0e-12,
    )
    native = solve_multi_revolution_lambert(**args, backend="rust")
    reference = solve_multi_revolution_lambert(**args, backend="python")

    assert native.minimum_time_s == pytest.approx(reference.minimum_time_s, rel=0.0, abs=2.0e-11)
    assert [branch.branch for branch in native.branches] == [branch.branch for branch in reference.branches]
    for actual, expected in zip(native.branches, reference.branches, strict=True):
        np.testing.assert_allclose(actual.v1_km_s, expected.v1_km_s, rtol=0.0, atol=2.0e-11)
        np.testing.assert_allclose(actual.v2_km_s, expected.v2_km_s, rtol=0.0, atol=2.0e-11)
        assert actual.phase_rad == pytest.approx(expected.phase_rad, rel=0.0, abs=2.0e-11)
        assert actual.residual_s == pytest.approx(expected.residual_s, rel=0.0, abs=2.0e-11)


def test_explicit_python_multirevolution_does_not_probe_native(monkeypatch: pytest.MonkeyPatch) -> None:
    import sim.rust_lambert_backend as native_control

    monkeypatch.setattr(native_control, "_extension", lambda: pytest.fail("explicit Python branch probed Rust"))
    result = solve_multi_revolution_lambert(
        [1.0, 0.0, 0.0], [0.0, 0.8, 0.6], math.tau * 1.25,
        revolutions=1, mu_km3_s2=1.0, backend="python",
    )
    assert result.branches


def test_native_multirevolution_missing_symbol_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    import sim.rust_lambert_backend as native_control

    monkeypatch.setattr(native_control, "_extension", lambda: object())
    with pytest.raises(RuntimeError, match="targeting_multi_lambert"):
        solve_multi_revolution_lambert(
            [1.0, 0.0, 0.0], [0.0, 0.8, 0.6], math.tau * 1.25,
            revolutions=1, mu_km3_s2=1.0, backend="rust",
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"revolutions": 0},
        {"revolutions": True},
        {"revolutions": 1.5},
        {"r2_km": [-2, 0, 0]},
        {"r1_km": [0, 0, 0]},
        {"time_of_flight_s": float("nan")},
        {"short_way": "false"},
        {"tolerance_s": 0},
        {"mu_km3_s2": -1},
    ],
)
def test_invalid_inputs(changes):
    args = dict(r1_km=[1, 0, 0], r2_km=[0, 1, 0], time_of_flight_s=12, revolutions=1, mu_km3_s2=1)
    with pytest.raises(ValueError):
        solve_multi_revolution_lambert(**{**args, **changes})
