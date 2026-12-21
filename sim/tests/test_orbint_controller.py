"""Frozen controller distributions, shared paths and correlated mixture scores."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from sim.orbint.behavior import _node
from sim.orbint.controller import _crossing, _triggers
from sim.orbint.delivery import select_snapshot
from sim.orbint.discovery import confirm, discover, rank
from sim.orbint.mixture import check_paths, evaluate_mixture
from sim.pro_tracking_od.continuous import validate_problem

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
PLAN = json.loads((EXAMPLES / "controller.json").read_bytes())
generate = runpy.run_path(str(EXAMPLES / "stationkeeping.py"))["generate"]


def replay(archive, plan):
    early = select_snapshot(archive, cutoff_s=19200)
    search = discover(early, plan, expected_sha256=early["sha256"])
    middle = select_snapshot(archive, cutoff_s=26400)
    ranking = rank(search, middle, expected_sha256=search["sha256"])
    end = select_snapshot(archive, cutoff_s=32400)
    result = confirm(search, ranking, end, expected_sha256=ranking["sha256"])
    return search, ranking, result


@pytest.fixture(scope="module")
def track():
    archive, _ = generate("ground_track", 932)
    return archive, *replay(archive, PLAN)


def test_ground_track_recovery_and_digest(track):
    archive, search, ranking, result = track
    summary = result["summary"]
    assert summary["confirmed_ids"] == ["ground_track"]
    policy = summary["supported_policy"]
    assert 0.01 <= policy["common_adequate_weight"] < 1
    assert [20, 19] in [p["pulses"] for p in policy["paths"] if p["passes_all"]]
    assert 0 < policy["calibration"]["compatible_fraction"] < 1
    for decision in policy["decisions"]:
        assert len(decision["alternatives"]) > 1
        assert sum(c["weight"] for c in decision["alternatives"]) == 1
    for model in search["data"]["issued"]["data"]["forecasts"]:
        assert sum(c["weight"] for c in model["components"]) == 1
        assert len({tuple(c["pulses"]) for c in model["components"]}) == len(model["components"])
    altered = deepcopy(search)
    altered["data"]["issued"]["data"]["forecasts"][0]["components"][0]["weight"] = 1.0
    with pytest.raises(ValueError, match="digest"):
        confirm(altered, ranking, select_snapshot(archive, cutoff_s=32400), expected_sha256=ranking["sha256"])
    incomplete = confirm(search, ranking, select_snapshot(archive, cutoff_s=31800), expected_sha256=ranking["sha256"])
    assert incomplete["summary"]["status"] == "not_ready"
    assert incomplete["summary"]["supported_policy"] is None


def test_period_recovery_and_ambiguous_alias():
    archive, _ = generate("period", 181)
    _, _, result = replay(archive, PLAN)
    assert result["summary"]["confirmed_ids"] == ["period"]
    plan = deepcopy(PLAN)
    plan["behavior"].update(altitude="mean", altitude_gain_m_s_per_km=0.922)
    archive, _ = generate("equivalent", 170)
    _, _, result = replay(archive, plan)
    assert result["summary"]["outcome"] == "ambiguous"
    assert result["summary"]["supported_policy"] is None


def test_shared_history_passive_vs_unexpected():
    archive, _ = generate("fixed_schedule", 170)
    search, _, result = replay(archive, PLAN)
    assert result["summary"]["confirmed_ids"] == ["fixed_schedule"]
    for name in ("passive_drift", "unexpected"):
        alternate, _ = generate(name, 170)
        ranked = rank(search, select_snapshot(alternate, cutoff_s=26400), expected_sha256=search["sha256"])
        verdict = confirm(search, ranked, select_snapshot(alternate, cutoff_s=32400), expected_sha256=ranked["sha256"])[
            "summary"
        ]
        if name == "passive_drift":
            assert verdict["confirmed_ids"] == [name]
            assert verdict["supported_policy"]["paths"] == [dict(pulses=[0, 0], passes_all=True, weight=1)]
        else:
            assert verdict["outcome"] == "no_supported_hypothesis"
            assert verdict["supported_policy"] is None


def test_disjoint_paths_do_not_confirm():
    def window(ok):
        scores = [dict(pulses=[1, n], weight=0.5, adequate=n in ok) for n in [1, 2]]
        return dict(
            status="complete",
            evidence=[dict(ids=["period"], component_scores=scores)],
            behavior=dict(settings=PLAN["behavior"]),
            preferred_ids=["period"],
        )

    joint = window([1, 2])
    check_paths(window([1]), window([2]), joint)
    assert joint["outcome"] == "no_supported_hypothesis"
    assert joint["evidence"][0]["common_adequate_weight"] == 0


def test_weighted_density_and_tail_floor():
    rows = [dict(vector=[0.0] * 6, measurement_id=str(i), covariance=np.eye(6)) for i in range(2)]
    root = np.ones((12, 1)) * 0.25
    components = [
        dict(pulses=[n, n], predictions=np.full((2, 6), n * 10.0).tolist(), weight=w, state_root=root.tolist())
        for n, w in enumerate([0.005, 0.995])
    ]
    model = dict(ids=["example"], fit_log_score=0, variant={}, components=components)
    score = evaluate_mixture(model, rows, 0.001, 0.01)
    expected = multivariate_normal.logpdf(np.zeros(12), cov=np.eye(12) + root @ root.T) + np.log(0.005)
    assert score["log_score"] == pytest.approx(expected)
    assert not score["adequate"]
    assert score["adequate_weight"] == 0.005


def test_trigger_interval_and_minimax():
    features = [dict(period=np.array([5.0, 5.0])), dict(period=np.array([5.0, 6.0]))]
    spec = dict(period_gain_m_s_per_s=1.0, max_pulses=10, pulse_m_s=0.1)
    triggers, stats = _triggers("period", features, np.ones((2, 2)), np.array([0.25, 0.5]), spec)
    np.testing.assert_allclose(triggers, [5.075, 5.6])
    assert stats["compatible_fraction"] == 0.5


def test_node_sensitivity_against_relocated_crossings(track):
    p = track[0]["data"]["problem"]
    model = validate_problem(p)[2]
    x = np.array(p["measurements"][9]["vector"])
    epoch = p["epoch_jd_utc"]

    def cross(state):
        return _node(model, epoch, state, 5400, 6000)

    grad = _crossing(model, epoch, x, 5400, cross(x), np.eye(6))
    delta = np.array([0, 0, 0.01, 0, 0, 0])
    actual = (cross(x + delta)["longitude_deg"] - cross(x - delta)["longitude_deg"]) / 2
    assert grad @ delta == pytest.approx(actual, abs=3e-7)


@pytest.mark.parametrize(
    "override", [dict(samples=True), dict(samples=65), dict(seed=-1), dict(min_adequate_weight=0), dict(after=1)]
)
def test_invalid_settings(track, override):
    plan = deepcopy(PLAN)
    plan["behavior"]["uncertainty"].update(override)
    with pytest.raises(ValueError):
        discover(select_snapshot(track[0], cutoff_s=19200), plan)
