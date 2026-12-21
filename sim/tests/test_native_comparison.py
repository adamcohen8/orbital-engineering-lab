"""Pinned, common-source policy and signal comparisons, including failed attempts."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.__main__ import main
from sim.orbint.comparison import (
    challenge_comparison,
    compare_observations,
    issue_comparison,
    verify_comparison,
)
from sim.orbint.comparison_contract import observation_packet
from sim.orbint.delivery import _seal

ROOT = Path(__file__).resolve().parents[2] / "examples/tracking_od"
DEMO = runpy.run_path(str(ROOT / "native_comparison.py"))


@pytest.fixture(scope="module")
def signals():
    return runpy.run_path(str(ROOT / "comparison_signals.py"))["generate"]()


@pytest.fixture
def radio(signals):
    return deepcopy(DEMO["documents"](signals[:2], calibration_count=24))


def issue(inputs):
    plan, candidates, calibration, _ = inputs
    return issue_comparison(plan, candidates, calibration, calibration_sha256=calibration["sha256"])


def assess(inputs):
    forecast = issue(inputs)
    data = inputs[-1]
    return compare_observations(forecast, data, expected_sha256=forecast["sha256"], observations_sha256=data["sha256"])


def test_deliveries_and_forecasts_are_independently_bound(radio):
    plan, candidates, calibration, observed = radio
    original = issue(radio)
    result = assess(radio)
    assert result["data"]["preferred"] == "baseline"
    assert verify_comparison(
        original,
        observed,
        result,
        expected_sha256=original["sha256"],
        observations_sha256=observed["sha256"],
        result_sha256=result["sha256"],
    )["verified"]
    altered = deepcopy(observed["data"])
    altered["values"][plan["rows"][0]["row_id"]] += 50.0
    radio2 = plan, candidates, calibration, _seal(altered)
    assert original == issue(radio2)
    assert assess(radio2)["data"]["outcome"] == "no_supported_hypothesis"
    with pytest.raises(ValueError, match="digest"):
        compare_observations(
            original, radio2[-1], expected_sha256=original["sha256"], observations_sha256=observed["sha256"]
        )
    with pytest.raises(ValueError, match="replay"):
        verify_comparison(
            original,
            radio2[-1],
            result,
            expected_sha256=original["sha256"],
            observations_sha256=radio2[-1]["sha256"],
            result_sha256=result["sha256"],
        )
    assert assess((*radio[:3], observation_packet(plan["arc_id"], plan["rows"], {})))["data"]["status"] == "not_ready"
    candidates.reverse()
    assert assess(radio)["data"]["scores"] == result["data"]["scores"]


def test_failed_run_never_promotes_survivor(radio):
    _, candidates, _, _ = radio
    for i, c in enumerate(candidates):
        c["runs"]["fixed"] = dict(status="failed", error="integration stopped")
        data = assess(radio)["data"]
        assert data["status"] == "review_required" and data["outcome"] is None
        assert data["planned"] == data["attempted"] == 2 and data["completed"] == 1 - i
    candidates[0]["runs"]["fixed"] = dict(status="not_evaluated", error="missing clock context")
    assert assess(radio)["data"]["execution"][0]["status"] == "not_evaluated"
    for c in candidates:
        c["runs"].clear()
    data = assess(radio)["data"]
    assert data["status"] == "not_ready" and data["attempted"] == 0


def test_native_profile_and_missing_pass(radio):
    plan, _, _, _ = radio
    plan["rows"][0]["profile"] = "unsupported_carrier"
    assert issue(radio)["data"]["unsupported_profiles"] == ["unsupported_carrier"]
    for row in plan["rows"]:
        row.update(mask=False, reason="missed pass")
    assert issue(radio)["data"]["status"] == "not_ready"


def test_no_dropped_rows_or_operator_substitution(radio):
    plan, candidates, _, _ = radio
    measurements = candidates[1]["runs"]["fixed"]["packets"]
    key = plan["rows"][1]["measurement_id"]
    packet = measurements.pop(key)
    with pytest.raises(ValueError, match="same observation"):
        issue(radio)
    measurements[key] = packet
    packet["schedule_sha256"] = "d" * 64
    packet["sha256"] = canonical_digest({k: v for k, v in packet.items() if k != "sha256"})
    with pytest.raises(ValueError, match="operator"):
        issue(radio)


def test_invalid_uncertainty_inputs(radio):
    plan, candidates, _, _ = radio
    block = plan["noise"][0]
    block["order"].reverse()
    with pytest.raises(ValueError, match="order"):
        issue(radio)
    block["order"].reverse()
    plan["draws"][0]["parameters"] = {"receiver": 3.0}
    with pytest.raises(ValueError, match="Sampled"):
        issue(radio)
    plan["draws"][0]["parameters"] = {}
    candidates[0]["runs"]["fixed"]["draw_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="draw"):
        issue(radio)
    block["covariance"][0][0] = 0
    with pytest.raises(ValueError, match="positive definite"):
        issue(radio)


def test_same_laser_observation_cannot_be_counted_twice(signals):
    laser = [r for r in signals if r["profile"] == "laser"]
    with pytest.raises(ValueError, match="source"):
        DEMO["documents"](laser)
    assert assess(DEMO["documents"](laser[:1]))["data"]["outcome"] == "ambiguous"


def test_clock_control_and_numerical_reversal(radio):
    a = assess(radio)
    plan, candidates, cal, observed = radio
    larger = deepcopy(plan)
    for i in range(2):
        larger["noise"][0]["covariance"][i][i] *= 1e14
    broad = assess((larger, candidates, cal, observed))
    assert broad["data"]["outcome"] == "ambiguous"
    trial = dict(kind="numerical", axis="precision", units="factor", delta=1.0, result=broad, sha256=broad["sha256"])
    assert challenge_comparison(a, [trial], expected_sha256=a["sha256"])["data"]["status"] == "review_required"
    other = assess((larger, candidates, cal, observation_packet(plan["arc_id"], plan["rows"], {})))
    with pytest.raises(ValueError, match="changed observations"):
        challenge_comparison(a, [dict(trial, result=other, sha256=other["sha256"])], expected_sha256=a["sha256"])


def test_cli_readonly_replay(radio, tmp_path, capsys):
    def save(name, data):
        (tmp_path / name).write_text(json.dumps(data))
        return str(tmp_path / name)

    def call(*args):
        main(list(args))
        return json.loads(capsys.readouterr().out)

    plan, candidates, cal, observed = radio
    frozen = call(
        "issue-comparison",
        save("plan", plan),
        save("candidates", candidates),
        save("cal", cal),
        "--calibration-sha256",
        cal["sha256"],
    )
    docs = [save("issue", frozen), save("obs", observed)]
    pins = ["--sha256", frozen["sha256"], "--observations-sha256", observed["sha256"]]
    report = call("compare-observations", *docs, *pins)
    assert report == assess(radio)
    assert call("verify-comparison", *docs, save("result", report), *pins, "--result-sha256", report["sha256"])[
        "verified"
    ]


def test_visible_ground_and_bidirectional_truth():
    for truth in ("baseline", "alternate"):
        forecast, observations, result = DEMO["run"]("ground", truth=truth)
        assert result["data"]["preferred"] == truth
        assert result["data"]["completed"] == 32
        if truth == "baseline":
            first = forecast["sha256"], observations["sha256"]
        else:
            assert forecast["sha256"] == first[0] and observations["sha256"] != first[1]


def test_scarce_samples_and_uncertain_margin_reopen_decisions():
    for factor, reason in ((1.0, "concentrated_draw_weights"), (1.6, "numerical_uncertainty")):
        _, _, report = DEMO["run"]("ground", draws=4 if factor == 1 else 16, sigma_scale=factor)
        assert report["data"]["status"] == "review_required"
        assert report["data"]["reason"] == reason
        assert report["data"]["preferred"] is None


def test_shared_draw_cannot_switch_trajectory_mid_arc():
    rows = runpy.run_path(str(ROOT / "comparison_orbit.py"))["generate"](draws=2)
    plan, candidates, cal, obs = DEMO["documents"](rows, calibration_count=20)
    runs = candidates[0]["runs"]
    key = rows[0]["measurement_id"]
    runs["d0"]["packets"][key] = runs["d1"]["packets"][key]
    with pytest.raises(ValueError, match="trajectory|trajectories"):
        issue((plan, candidates, cal, obs))


@pytest.mark.parametrize("partition", ["fit", "excluded"])
def test_in_sample_and_edited_rows_are_not_holdout_evidence(partition, monkeypatch):
    generate = runpy.run_path(str(ROOT / "comparison_orbit.py"))["generate"]
    row = generate.__globals__["_row"]
    monkeypatch.setitem(generate.__globals__, "_row", lambda t, s: dict(row(t, s), partition=partition))
    with pytest.raises(ValueError, match="holdout"):
        issue(DEMO["documents"](generate(draws=2), calibration_count=20))


@pytest.mark.parametrize(("field", "wrong"), [("time_system", "UTC"), ("frame", "EME2000")])
def test_gnss_requires_earth_fixed_gps_tags(signals, field, wrong):
    codes = [dict(r, **{field: wrong}) for r in signals if r["profile"] == "gnss_code"]
    with pytest.raises(ValueError, match="GPS time"):
        issue(DEMO["documents"](codes, calibration_count=20))


def test_laser_equivalent_units_under_new_ids_are_still_one_datum(signals):
    laser = [dict(r, source_id=r["measurement_id"]) for r in signals if r["profile"] == "laser"]
    with pytest.raises(ValueError, match="Duplicate laser schedule"):
        issue(DEMO["documents"](laser, calibration_count=20))
