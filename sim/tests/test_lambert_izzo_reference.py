"""Independent Lambert checks for inclined, unequal-radius Molniya endpoints.

Endpoint data and 10 h short-way case from the Der examples in
https://github.com/poliastro/poliastro/blob/main/tests/test_iod.py
The long-way and seven-turn cases reuse only the endpoints.

Reference numbers recomputed at 70 decimal digits using Izzo, Revisiting
Lambert's Problem, https://arxiv.org/abs/1403.2705v2. Use signed lambda
(negative for long-way) and solve Eq. 22 for the stationary x in (0, .999).
Bisect Eq. 18 on either side in (-.999, .999), using Eq. 17 for psi.
The larger x gives the lower phase (2 psi). Compute both velocities with
Algorithm 1, using the signed unit plane normal crossed with each radial
unit vector for the two tangents. This avoids OEL's phase-based time
equation as well as reliance on rounded published velocity components.
"""

import numpy as np
import pytest

from sim.dynamics.orbit import solve_multi_revolution_lambert
from sim.dynamics.orbit.lambert import solve_lambert_universal_variable

START = [22592.145603, -1599.915239, -19783.950506]
END = [1922.067697, 4054.157051, -8925.727465]
MU = 398600.4418


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_molniya_zero_turn(backend):
    solution = solve_lambert_universal_variable(START, END, 36000, mu_km3_s2=MU, backend=backend)
    assert solution.converged and abs(solution.residual_s) <= 1e-7
    np.testing.assert_allclose(
        [solution.v1_km_s, solution.v2_km_s],
        [[2.000652697025627, 0.387688615292766, -2.666947759755725],
         [-3.792466188510445, -1.777076406269444, 6.856814394777260]],
        rtol=0, atol=2e-11,
    )


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize(
    "turns, short, duration, minimum, expected",
    [
        # Each row contains phase (rad), departure and arrival velocities (km/s).
        # Rows correspond to the tangent at the minimum, then both roots at duration.
        (1, True, 36000, 28755.159124782843, [
            [1.81341768103943, -1.05894712026091, 0.89398224745124, -0.48824314956835,
             -4.80343564275320, -0.50525328306255, 5.66761499579668],
            [1.21555466590272, -2.45759553398725, 1.16945800690871, 0.43161257678650,
             -5.53841318079492, 0.01822213355693, 5.49641015636683],
            [2.62059192228713, 0.50335769910259, 0.61869408242796, -1.57176903682700,
             -4.18334625928470, -1.13262726898862, 6.13307090696063],
        ]),
        (1, False, 36000, 29918.786493291896, [
            [3.88367080897527, -0.11459729723914, -0.68387836134396, 1.29641232378135,
             4.31709006812107, 0.97214872606548, -5.98918585655599],
            [3.08657215115512, -1.38861608152459, -0.47836610913481, 2.21280154031133,
             3.92901545007870, 1.50871942537962, -6.52926968817311],
            [4.59476799665530, 1.33645655227717, -0.94654565308624, 0.30211210932410,
             4.93628677723840, 0.39863415567189, -5.61593092356235],
        ]),
        (7, False, 172800, 151766.65062551232, [
            [4.13229059204619, 0.35738075539817, -0.76597877915362, 0.96723411677568,
             4.49782144538749, 0.78121563488133, -5.83956082832060],
            [3.49280598269319, -0.78295868836148, -0.57316735415118, 1.77215003511518,
             4.09554930916282, 1.24982707753910, -6.24801160068543],
            [4.68074807890591, 1.53257369755959, -0.98433588370190, 0.17168461434705,
             5.03416014714289, 0.32413232069828, -5.58484777662961],
        ]),
    ],
)
def test_molniya_multirevolution_minimum_and_both_branches(backend, turns, short, duration, minimum, expected):
    def solve(seconds):
        return solve_multi_revolution_lambert(
            START, END, seconds, mu_km3_s2=MU, revolutions=turns, short_way=short, backend=backend,
        )

    assert not solve(minimum - 1e-6).branches
    (tangent,) = solve(minimum).branches
    assert len(solve(minimum + 1e-6).branches) == 2
    solution = solve(duration)
    assert solution.minimum_time_s == pytest.approx(minimum, rel=0, abs=1e-9)
    lower, higher = solution.branches
    branches = tangent, lower, higher
    assert [b.branch for b in branches] == ["minimum", "lower_phase", "higher_phase"]
    for branch, row in zip(branches, expected, strict=True):
        assert branch.converged and abs(branch.residual_s) <= 1e-7
        assert branch.phase_rad == pytest.approx(row[0], rel=0, abs=1e-11)
        np.testing.assert_allclose(np.r_[branch.v1_km_s, branch.v2_km_s], row[1:], rtol=0, atol=2e-11)
