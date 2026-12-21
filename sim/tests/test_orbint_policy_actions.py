"""Boundary tests for onboard information, phases, and finite objective domains."""

import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sim.orbint.hypotheses import inspect_models
from sim.orbint.policy_actions import PolicyFailure, choose_action, decide
from sim.orbint.policy_navigation import Belief, Onboard
from sim.orbital_calculator.core import EARTH_RADIUS_KM, rocket_equation_mass_ratio, rv_to_robust_elements

EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/policy_study.py"))


@pytest.fixture(scope="module")
def study():
    return EXAMPLE["generate"]("altitude", expanded=True)[:2]


def test_navigation_access_clock_and_updated_held_stale(study):
    q, snapshot = study
    problem = snapshot["data"]["problem"]
    x = np.asarray(problem["initial_state"])
    c = dict(q["navigation"]["nominal"], latency_s=30, max_age_s=700, drop_s=[600])
    nav = Onboard(c, problem)
    nav.acquire(x, 0)
    nav.acquire(x + 2, 600)
    nav.acquire(x + 1, 1200)
    assert nav.estimate(29).state is None
    assert nav.estimate(30).delivery_s == 30
    assert nav.estimate(630).state == pytest.approx(x)
    assert nav.estimate(700).status == "held"
    assert nav.estimate(701).status == "stale"
    assert nav.estimate(1229).state is None
    assert nav.estimate(1230).state == pytest.approx(x + 1)
    immediate = Onboard(dict(c, latency_s=0), problem)
    immediate.acquire(x, 0)
    assert immediate.estimate(0).status == "updated"


def test_estimator_and_hidden_packet_isolation(study):
    q, snapshot = study
    p = snapshot["data"]["problem"]
    x = np.asarray(p["initial_state"])
    c = dict(q["navigation"]["nominal"], latency_s=30, estimator="onp_prediction")
    normal, other, shifted = [Onboard(config, p) for config in (c, c, dict(c, internal_density_factor=5.0))]
    for i, stack in enumerate((normal, other, shifted)):
        stack.acquire(x, 0)
        stack.acquire(x + i, 600)
    at = normal.estimate(600)
    assert at.status == "propagated"
    assert at.estimate_s == 600 and at.acquisition_s == 0
    assert at == other.estimate(600)
    assert at.state != shifted.estimate(600).state
    assert at.state == pytest.approx(normal.dynamics.propagate_mean(x, 0.0, 600.0), abs=1e-9)


def _objective(study):
    q, snapshot = study
    candidate = next(m for m in inspect_models(snapshot, q)["models"] if m["mechanism"] == "minimum_propellant")
    candidate["parameters"].update(tolerance_km=0.0, budget=9)
    spec = dict(q["plan"]["behavior"], max_pulses=8, altitude="mean")
    x = np.asarray(snapshot["data"]["problem"]["initial_state"])
    return candidate, spec, x


def test_exhaustive_reference_and_objective_reversal(study):
    candidate, spec, x = _objective(study)
    # Independent enumeration from native orbital elements, without the policy scheduler.
    outcomes = []
    for n in range(9):
        v = x[3:] + x[3:] / np.linalg.norm(x[3:]) * n * spec["pulse_m_s"] * 0.001
        h = rv_to_robust_elements(*x[:3], *v).semi_major_axis_km - EARTH_RADIUS_KM
        fuel = rocket_equation_mass_ratio(n * spec["pulse_m_s"], 240.0).propellant_fraction * 300.0
        outcomes.append((h, fuel, n))
    target = (outcomes[3][0] + outcomes[4][0]) / 2
    reference = min((f, n) for h, f, n in outcomes if h >= target)
    n, receipt = choose_action(x, 600, spec, target, candidate, 0.0)
    assert n == reference[1] == 4
    assert len(receipt["trials"]) == 9 and not receipt["global_mission_optimum"]
    assert receipt["trials"][n]["propellant_kg"] == pytest.approx(reference[0])
    candidate["parameters"]["tolerance_km"] = 1.0
    assert choose_action(x, 600, spec, target, candidate, 0.0)[0] == 0
    candidate["parameters"].update(tolerance_km=0.0, fuel_weight=1.0)
    assert choose_action(x, 600, spec, target, candidate, 0.0)[0] == 0
    candidate["parameters"]["fuel_weight"] = 0.0
    assert choose_action(x, 600, spec, target, candidate, 0.0)[1]["minimizing_pulses"] == list(range(4, 9))
    candidate["vehicle"]["max_pulses"] = 2
    assert choose_action(x, 600, spec, target, candidate, 0.0)[0] == 2
    candidate["parameters"]["budget"] = 8
    with pytest.raises(PolicyFailure, match="incomplete_search"):
        choose_action(x, 600, spec, target, candidate, 0.0)


@pytest.mark.parametrize(
    "limit",
    [dict(serviceable=False), dict(propellant_kg=0.0), dict(available_w=0.0), dict(limit_k=280.0), dict(max_pulses=0)],
)
def test_infeasible_resources(limit, study):
    candidate, spec, x = _objective(study)
    candidate["vehicle"].update(limit)
    target = rv_to_robust_elements(*x).semi_major_axis_km - EARTH_RADIUS_KM + 0.0001
    with pytest.raises(PolicyFailure, match="no_feasible_action"):
        choose_action(x, 600, spec, target, candidate, 0.0)


def test_science_composition_and_transitions(study):
    q, snapshot = deepcopy(study)
    phases = [
        dict(mode="commissioning", opportunities=1),
        dict(mode="altitude_transition", target_km=500.0, opportunities=1),
        dict(mode="observation", latitude_deg=[65, 90], opportunities=1),
        dict(mode="routine", opportunities=1),
    ]
    candidate = next(m for m in q["models"] if m["mechanism"] == "science_sequence")
    candidate["parameters"]["phases"] = phases
    policy = next(m for m in inspect_models(snapshot, q)["models"] if m["mechanism"] == "science_sequence")
    p = snapshot["data"]["problem"]
    x = tuple(p["initial_state"])

    def run(i):
        t = (i + 1) * 6000
        belief = Belief(x, t, t, t, t, "updated", "survey-v1")
        return decide(
            policy,
            dict(gain=0.3, trigger=401.0),
            q["plan"]["behavior"],
            t=t,
            belief=belief,
            nodes=[],
            epoch=p["epoch_jd_utc"],
            opportunity=i,
            used=0.0,
            executed=False,
        )

    results = [run(i) for i in range(5)]
    assert [r[2]["mode"] for r in results] == [p["mode"] for p in phases] + ["complete"]
    assert results[1][0] == 60
    assert not results[2][2]["observation_enabled"]
    phases[0]["opportunities"] = 0
    with pytest.raises(ValueError):
        inspect_models(snapshot, q)
