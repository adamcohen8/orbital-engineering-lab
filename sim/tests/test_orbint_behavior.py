"""Stationkeeping policies must forecast hidden observations from one shared early arc."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sim.orbint.behavior import RULES, _calibrate, _decide
from sim.orbint.delivery import select_snapshot
from sim.orbint.discovery import confirm, discover, rank

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"
PLAN = json.loads((EXAMPLES / "behavior.json").read_bytes())
generate = runpy.run_path(str(EXAMPLES / "stationkeeping.py"))["generate"]


def replay(search, archive):
    middle = select_snapshot(archive, cutoff_s=26400)
    ranking = rank(search, middle, expected_sha256=search["sha256"])
    end = select_snapshot(archive, cutoff_s=32400)
    return confirm(search, ranking, end, expected_sha256=ranking["sha256"])["summary"]


@pytest.fixture(scope="module")
def clock():
    archive, _ = generate("fixed_schedule")
    early = select_snapshot(archive, cutoff_s=19200)
    return early, discover(early, PLAN), archive


def test_common_history_and_counterfactuals(clock):
    early, search, archive = clock
    frozen = search["data"]["issued"]["data"]
    assert frozen["behavior"]["status"] == "issued"
    assert [h["at_s"] for h in frozen["behavior"]["history"]] == [6000, 12000, 18000]
    models = frozen["forecasts"]
    assert [m["ids"][0] for m in models] == list(RULES)
    for m in models:
        for k in ("fit_log_score", "filtered_state", "filtered_covariance", "impulse_uncertainty"):
            assert m[k] == models[0][k]
        assert [c["at_s"] for c in m["variant"]["decisions"]] == [24000, 30000]
        assert len(m["joint_covariance"]) == 72
    assert replay(search, archive)["confirmed_ids"] == ["fixed_schedule"]
    for name in ("passive_drift", "unexpected"):
        other, _ = generate(name)
        assert select_snapshot(other, cutoff_s=19200) == early
        verdict = replay(search, other)
        if name == "unexpected":
            assert verdict["outcome"] == "no_supported_hypothesis"
            assert verdict["supported_policy"] is None
        else:
            assert verdict["confirmed_ids"] == ["passive_drift"]
            assert all(c["pulses"] == 0 for c in verdict["supported_policy"]["decisions"])


def test_pins_and_missing_arc(clock):
    _, search, archive = clock
    changed = deepcopy(search)
    changed["data"]["issued"]["data"]["forecasts"][0]["variant"]["decisions"][0]["pulses"] = 99
    with pytest.raises(ValueError, match="digest"):
        rank(changed, select_snapshot(archive, cutoff_s=26400), expected_sha256=search["sha256"])
    with pytest.raises(ValueError, match="before confirmation"):
        rank(search, select_snapshot(archive, cutoff_s=30000), expected_sha256=search["sha256"])
    r = rank(search, select_snapshot(archive, cutoff_s=26400), expected_sha256=search["sha256"])
    result = confirm(search, r, select_snapshot(archive, cutoff_s=31800), expected_sha256=r["sha256"])
    assert result["summary"]["status"] == "not_ready"
    assert result["summary"]["supported_policy"] is None


@pytest.mark.parametrize(
    "case,rule", [("altitude", "altitude"), ("period", "period"), ("precise_track", "ground_track")]
)
def test_feedback_against_separate_truth(case, rule):
    archive, key = generate(case)
    search = discover(select_snapshot(archive, cutoff_s=19200), PLAN)
    summary = replay(search, archive)
    assert summary["confirmed_ids"] == [rule]
    policy = summary["supported_policy"]
    assert policy["calibration"]["compatible_interval"]
    for decision, cmd, node in zip(policy["decisions"], key["commands"][-2:], key["nodes"][-2:], strict=True):
        assert decision["at_s"] == cmd["time_s"]
        assert decision["delta_v_m_s"] == pytest.approx(np.linalg.norm(cmd["delta_v_eci_km_s"]) * 1000)
        assert abs(decision["node"]["longitude_deg"] - node["longitude_deg"]) < 0.0002
        assert abs(decision["node"]["time_s"] - node["time_s"]) < 0.01


def test_equivalent_rules_withhold_a_winner():
    archive, _ = generate("equivalent")
    plan = deepcopy(PLAN)
    plan["behavior"].update(altitude="mean", altitude_gain_m_s_per_km=0.922)
    summary = replay(discover(select_snapshot(archive, cutoff_s=19200), plan), archive)
    for window in ("selection", "confirmation"):
        assert ["altitude", "period"] in summary[window]["equivalent_predictions"]
        assert summary[window]["margin_nats"] == 0
    assert summary["outcome"] == "ambiguous"
    assert summary["supported_policy"] is None


def test_missing_opportunities_withhold_issue():
    archive, _ = generate("sparse")
    search = discover(select_snapshot(archive, cutoff_s=19200), PLAN)
    frozen = search["data"]["issued"]["data"]
    assert not frozen["forecasts"]
    assert frozen["behavior"]["status"] == "sparse_coverage"
    ranking = rank(search, select_snapshot(archive, cutoff_s=26400), expected_sha256=search["sha256"])
    assert ranking["data"]["report"]["summary"]["status"] == "insufficient_history"


@pytest.mark.parametrize(
    "override",
    [dict(max_pulses=True), dict(pulse_m_s=-1), dict(opportunity_s=5900), dict(repeat_days=665), dict(trigger=0)],
)
def test_rule_contract(clock, override):
    plan = deepcopy(PLAN)
    plan["behavior"].update(override)
    with pytest.raises(ValueError):
        discover(clock[0], plan)


def test_trigger_coast_and_saturation():
    spec = PLAN["behavior"]
    history = [dict(pulses=n, features=dict(period=5500 - n * 0.002 / 0.75)) for n in (0, 10, 60)]
    calibration = _calibrate("period", history, spec)
    assert _decide("period", calibration, 24000, dict(period=5501), spec) == 0
    assert _decide("period", calibration, 30000, dict(period=5499), spec) == 60
