"""Check brief interior threshold crossings against a closed-form Kepler ellipse."""

import math

import pytest

from sim.analysis.orbit_lifetime import OrbitLifetimeError, assess_orbit_lifetime
from sim.tests.test_orbit_lifetime import _problem


def _grazing_case(perigee_offset_km, tolerance_s, altitude_km=120.0):
    # The orbital plane is the xy plane. Parameterize the initial state by
    # eccentric anomaly E so no OEL state conversion or propagation is used
    # for the reference. The chosen span brackets an off-center perigee.
    radius = 6378.137 + altitude_km
    e, initial = 0.04, -0.0073
    a = (radius + perigee_offset_km) / (1.0 - e)
    b = a * math.sqrt(1.0 - e**2)
    n = math.sqrt(398600.4415 / a**3)
    rate = n / (1.0 - e * math.cos(initial))
    problem = _problem(duration_s=20.0, integration_step_s=20.0)
    problem.update(
        initial_position_eci_km=[a * (math.cos(initial) - e), b * math.sin(initial), 0.0],
        initial_velocity_eci_km_s=[-rate * a * math.sin(initial), rate * b * math.cos(initial), 0.0],
        drag_enabled=False,
        transition_time_tolerance_s=tolerance_s,
    )
    if perigee_offset_km > 0:
        return problem, None

    # r = a (1 - e cos E), M = n (t - t_perigee) = E - e sin E.
    crossing = -math.acos((1.0 - radius / a) / e)
    perigee_s = (e * math.sin(initial) - initial) / n
    half_width_s = (e * math.sin(crossing) - crossing) / n
    assert 0.0 < perigee_s - half_width_s < perigee_s + half_width_s < problem["duration_s"]
    return problem, perigee_s - half_width_s


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("tolerance_s", [3.0, 1.0e-6])
def test_brief_reentry_between_step_endpoints(backend, tolerance_s):
    # Both step endpoints are above 120 km. The 1.456 s excursion is shorter
    # than the coarse timing tolerance, but still constitutes a crossing.
    problem, expected = _grazing_case(-0.0001, tolerance_s)
    result = assess_orbit_lifetime({**problem, "numeric_backend": backend})
    assert result.summary["outcome"] == "reentry_threshold_reached"
    event = result.events[-1]
    assert event.threshold_kind == "reentry"
    assert event.bracket_start_s <= expected <= event.bracket_end_s
    assert event.bracket_end_s - event.bracket_start_s <= tolerance_s
    assert result.samples[-1].time_s == event.time_s
    assert event.time_s == pytest.approx(expected, abs=tolerance_s, rel=0)


@pytest.mark.parametrize("backend", ["rust", "python"])
def test_grazing_perigee_above_threshold_is_not_reentry(backend):
    problem, _ = _grazing_case(0.0001, 3.0)
    result = assess_orbit_lifetime({**problem, "numeric_backend": backend})
    assert result.summary["outcome"] == "horizon_complete"
    assert not result.summary["thresholds"]["reentry"]["reached"]


def test_unresolved_grazing_perigee_respects_refinement_budget():
    problem, _ = _grazing_case(-0.0001, 3.0)
    # Three bisections satisfy the time tolerance but cannot settle the dip.
    with pytest.raises(OrbitLifetimeError, match="radial-minimum refinement exceeded"):
        assess_orbit_lifetime({**problem, "transition_max_iterations": 3})


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("duration_s", [6.0, 20.0], ids=["threshold", "radial-minimum"])
def test_lifetime_refinement_stops_when_midpoint_rounds_to_endpoint(backend, duration_s):
    # At six seconds the orbit is below the threshold and still descending.
    # The longer step instead requires an interior minimum before the crossing.
    problem, _ = _grazing_case(-0.0001, 1.0e-20)
    problem.update(numeric_backend=backend, duration_s=duration_s, transition_max_iterations=120)
    with pytest.raises(OrbitLifetimeError, match="floating-point precision"):
        assess_orbit_lifetime(problem)


def test_adjacent_grazing_thresholds_share_a_descending_bracket():
    problem, _ = _grazing_case(-0.0001, 10.0)
    problem["thresholds"].update(warning_altitude_km=120.003, disposal_altitude_km=120.0003)
    result = assess_orbit_lifetime(problem)
    assert [event.threshold_kind for event in result.events] == ["warning", "disposal", "reentry"]
    assert all(event.time_s <= result.samples[-1].time_s for event in result.events)


@pytest.mark.parametrize("backend", ["rust", "python"])
@pytest.mark.parametrize("tolerance_s", [3.0, 10.0])
@pytest.mark.parametrize("stop_at_reentry", [False, True])
def test_close_thresholds_respect_exclusive_atmosphere_floor(backend, tolerance_s, stop_at_reentry):
    problem, floor_time = _grazing_case(-0.0001, tolerance_s, altitude_km=110.0)
    problem.update(
        numeric_backend=backend,
        atmosphere={"model": "harris_priester", "parameters": {"f107": 150.0}},
        thresholds={"warning_altitude_km": 110.003, "disposal_altitude_km": 110.0003, "reentry_altitude_km": 110.00005},
        stop_at_reentry=stop_at_reentry,
    )
    result = assess_orbit_lifetime(problem)
    kinds = ["warning", "disposal", "reentry"]
    if not stop_at_reentry:
        kinds.append("atmosphere_domain_limit")
        terminal = result.events[-1]
        assert terminal.bracket_start_s <= floor_time <= terminal.bracket_end_s
    assert [event.threshold_kind for event in result.events] == kinds
    assert all(event.time_s <= result.samples[-1].time_s for event in result.events)
    assert all(event.altitude_km > 110.0 for event in result.events)
    assert all(event.bracket_end_s - event.bracket_start_s <= tolerance_s for event in result.events)
