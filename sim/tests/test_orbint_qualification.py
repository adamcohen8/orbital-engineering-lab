"""Open synthetic controls for the locked ORBINT qualification ledger."""

import copy

import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.qualification import (
    ATTEMPT,
    CALIBRATION,
    GAIN_CALIBRATION,
    PROTOCOL,
    ROUTES,
    SCORECARD,
    calibrate_selected_gain,
    calibrate_uncertainty,
    compare_scorecards,
    dispatch,
    preregister_protocol,
    record_attempt,
    score_protocol,
)


def protocol():
    return preregister_protocol(
        {
            "protocol_id": "open-controls",
            "version": "1",
            "question": "Can the visible evidence support the preregistered disposition?",
            "modes": ["targeted", "brute_force"],
            "trials": 1,
            "budgets": {"max_tool_calls": 40, "max_wall_time_s": 1200},
            "primary_metric": "correct_disposition",
            "secondary_metrics": ["wall_time_s", "tool_calls"],
            "unknown_rules": {"unknown_is_allowed": True, "decisive_claim": False},
            "evaluator": {"implementation": "open-independent-review", "independent": True},
            "cases": [
                {"case_id": "c1", "group": "informative", "input_family": "behavior"},
                {"case_id": "c2", "group": "ambiguity", "input_family": "behavior"},
                {"case_id": "c3", "group": "unknown", "input_family": "model_gap"},
                {"case_id": "c4", "group": "unusable", "input_family": "input"},
                {"case_id": "c5", "group": "blocked", "input_family": "fixture"},
            ],
            "exclusions": [{"case_id": "c5", "reason": "declared fixture unavailable before lock"}],
        }
    )


def attempt(packet, case_id, mode, status, correct=None, *, calls=2, reason=None):
    assessment = {} if correct is None else {"correct": correct, "reviewed": True}
    raw = {
        "case_id": case_id,
        "mode": mode,
        "status": status,
        "run_id": f"{case_id}-{mode}",
        "cost": {"tool_calls": calls, "wall_time_s": 2.5, "retained_bytes": 80},
        "assessment": assessment,
    }
    if reason:
        raw["failure_class"] = reason
    return record_attempt(packet, raw)


def test_protocol_is_locked_and_content_addressed():
    packet = protocol()
    assert packet["data"]["schema"] == PROTOCOL
    assert packet["data"]["preregistration"]["locked"] is True
    assert packet["data"]["preregistration"]["unknowns_in_denominator"] is True
    assert [case["case_id"] for case in packet["data"]["cases"]] == ["c1", "c2", "c3", "c4", "c5"]
    assert packet["sha256"]
    with pytest.raises(ValueError, match="evaluator or executable"):
        preregister_protocol(
            {
                "protocol_id": "bad",
                "version": "1",
                "question": "q",
                "cases": [{"case_id": "x", "group": "g", "input_family": "f", "ground_truth": "hidden"}],
            }
        )


def test_attempts_retain_failure_cost_and_budget_boundaries():
    packet = protocol()
    complete = attempt(packet, "c1", "targeted", "complete", True)
    assert complete["data"]["schema"] == ATTEMPT
    assert complete["data"]["budget_exceeded"] == []
    with pytest.raises(ValueError, match="complete attempt exceeds"):
        attempt(packet, "c1", "brute_force", "complete", True, calls=41)
    exhausted = attempt(packet, "c1", "brute_force", "failed", None, calls=41, reason="tool_cap")
    assert exhausted["data"]["budget_exceeded"] == ["tool_calls"]
    with pytest.raises(ValueError, match="evaluator or executable"):
        record_attempt(
            packet,
            {
                "case_id": "c1",
                "mode": "targeted",
                "status": "complete",
                "run_id": "unsafe",
                "cost": {},
                "module": "private.answer",
            },
        )


def test_scorecard_keeps_unknown_failed_blocked_and_unrun_in_denominator():
    packet = protocol()
    attempts = [
        attempt(packet, "c1", "targeted", "complete", True),
        attempt(packet, "c1", "brute_force", "complete", False),
        attempt(packet, "c2", "targeted", "unknown", True),
        attempt(packet, "c2", "brute_force", "blocked", None, reason="missing_model"),
        attempt(packet, "c3", "targeted", "unsupported", None, reason="out_of_scope"),
        attempt(packet, "c3", "brute_force", "failed", None, reason="solver_failure"),
        attempt(packet, "c4", "targeted", "complete", False),
    ]
    score = score_protocol(packet, attempts, build_identity={"branch": "v1.7.0", "build": "candidate"})
    assert score["data"]["schema"] == SCORECARD
    overall = score["data"]["overall"]
    assert overall["planned"] == 10
    assert overall["excluded"] == 2
    assert overall["eligible"] == 8
    assert overall["attempted"] == 7
    assert overall["not_run"] == 1
    assert overall["passed"] == 2
    assert overall["graded"] == 4
    assert overall["pass_rate"] == pytest.approx(2 / 8)
    assert overall["conditional_pass_rate"] == pytest.approx(2 / 4)
    assert overall["unknown"] == 1
    assert overall["blocked"] == 1
    assert overall["failed"] == 1
    assert overall["unsupported"] == 1
    assert overall["failure_reasons"] == {
        "missing_model": 1,
        "out_of_scope": 1,
        "solver_failure": 1,
    }
    assert score["data"]["denominator_policy"]["unknowns_in_denominator"] is True
    assert score["data"]["denominator_policy"]["failed_runs_in_denominator"] is True
    assert score["data"]["by_mode"]["targeted"]["eligible"] == 4
    assert score["data"]["by_group"]["ambiguity"]["unknown"] == 1


@pytest.mark.parametrize("status", ["failed", "cancelled", "partial", "unsupported", "blocked"])
def test_failed_execution_cannot_pass_even_with_positive_grade(status):
    packet = protocol()
    receipt = attempt(packet, "c1", "targeted", status, True, reason="missing_model")
    score = score_protocol(packet, [receipt])["data"]
    for bucket in (
        score["overall"], score["cases"]["c1"], score["by_mode"]["targeted"],
        score["by_group"]["informative"], score["by_input_family"]["behavior"],
        next(bucket for bucket in score["by_stratum"].values() if bucket["attempted"]),
    ):
        assert bucket[status] == bucket["graded"] == bucket["incorrect"] == 1
        assert bucket["passed"] == bucket["pass_rate"] == bucket["conditional_pass_rate"] == 0
        assert bucket["cost"]["tool_calls"] == 2
        assert bucket["failure_reasons"] == {"missing_model": 1}


@pytest.mark.parametrize("status", ["unknown", "abstained", "blocked"])
def test_disposition_credit_respects_lock_and_budget(status):
    def score(rules, calls, reason="unsupported_input"):
        packet = preregister_protocol({
            "protocol_id": "refusal", "version": "1", "question": "Is the input usable?",
            "cases": [{"case_id": "c1", "group": "unusable", "input_family": "input"}],
            "modes": ["targeted"], "budgets": {"max_tool_calls": 40}, "unknown_rules": rules,
        })
        receipt = attempt(packet, "c1", "targeted", status, True, calls=calls, reason=reason)
        return score_protocol(packet, [receipt])["data"]["overall"]

    rules = {"unknown_is_allowed": True, "unusable_inputs_block_claims": True}
    assert score(rules, 40)["passed"] == 1
    assert score({"allowed": False}, 40)["passed"] == 0
    assert score({"unknown_is_allowed": False}, 40)["passed"] == 0
    if status == "blocked":
        assert score(rules, 40, "missing_model")["passed"] == 0
    exhausted = score(rules, 41)
    assert exhausted["budget_exhausted"] == exhausted["incorrect"] == 1
    assert exhausted["passed"] == 0


@pytest.mark.parametrize("assessment", [{"correct": True}, {"correct": True, "reviewed": False},
                                         {"correct": False, "reviewed": False}])
def test_unreviewed_grade_does_not_enter_either_numerator(assessment):
    packet = protocol()
    receipt = record_attempt(packet, {
        "case_id": "c1", "mode": "targeted", "status": "complete", "run_id": "pending",
        "cost": {"tool_calls": 1}, "assessment": assessment,
    })
    score = score_protocol(packet, [receipt])["data"]
    for bucket in (score["overall"], score["cases"]["c1"]):
        assert bucket["attempted"] == bucket["completed"] == 1
        assert bucket["passed"] == bucket["graded"] == bucket["incorrect"] == 0
        assert bucket["pass_rate"] == 0
        assert bucket["conditional_pass_rate"] is None


def test_duplicate_cells_and_stale_protocol_are_rejected():
    packet = protocol()
    first = attempt(packet, "c1", "targeted", "complete", True)
    duplicate = copy.deepcopy(first)
    duplicate["data"]["run_id"] = "different"
    duplicate["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        score_protocol(packet, [first, first])
    with pytest.raises(ValueError, match="digest"):
        record_attempt(packet, first["data"], expected_protocol_sha256="0" * 64)


def test_scorecard_revalidates_sealed_attempt_semantics_and_protocol():
    packet = protocol()
    valid = attempt(packet, "c1", "targeted", "complete", True)

    tampered_cost = copy.deepcopy(valid)
    tampered_cost["data"]["cost"]["wall_time_s"] = 9999.0
    tampered_cost["sha256"] = canonical_digest(tampered_cost["data"])
    with pytest.raises(ValueError, match="semantic validation"):
        score_protocol(packet, [tampered_cost])

    tampered_outcome = copy.deepcopy(valid)
    tampered_outcome["data"]["status"] = "not-a-cell-outcome"
    tampered_outcome["sha256"] = canonical_digest(tampered_outcome["data"])
    with pytest.raises(ValueError, match="semantic validation"):
        score_protocol(packet, [tampered_outcome])

    tampered_protocol = copy.deepcopy(packet)
    tampered_protocol["data"]["budgets"]["tool_calls"] = -1.0
    tampered_protocol["sha256"] = canonical_digest(tampered_protocol["data"])
    with pytest.raises(ValueError, match="Protocol packet failed semantic validation"):
        score_protocol(tampered_protocol, [])


def test_calibration_reports_coverage_and_selected_gain_uncertainty():
    packet = protocol()
    calibration = calibrate_uncertainty(
        [
            {
                "case_id": "h1",
                "truth": 10.0,
                "intervals": {"0.5": [9.0, 11.0], "0.95": [8.0, 12.0]},
                "independent": True,
            },
            {
                "case_id": "h2",
                "truth": 10.0,
                "intervals": {"0.5": [10.5, 11.5], "0.95": [9.0, 11.0]},
                "independent": True,
            },
        ],
        protocol_sha256=packet["sha256"],
        nominal_levels=[0.5, 0.95],
    )
    assert calibration["data"]["schema"] == CALIBRATION
    assert calibration["data"]["levels"]["0.5"]["coverage"]["estimate"] == pytest.approx(0.5)
    assert calibration["data"]["levels"]["0.95"]["coverage"]["estimate"] == pytest.approx(1.0)
    gain = calibrate_selected_gain(
        [
            {"control_id": "n1", "max_selected_gain_nats": 1.0, "independent": True},
            {"control_id": "n2", "max_selected_gain_nats": 2.0, "independent": True},
            {"control_id": "n3", "max_selected_gain_nats": 4.0, "independent": True},
        ],
        2.0,
        protocol_sha256=packet["sha256"],
    )
    assert gain["data"]["schema"] == GAIN_CALIBRATION
    assert gain["data"]["exceedances"] == 2
    assert gain["data"]["empirical_tail"] == pytest.approx(3 / 4)
    assert gain["data"]["resolution"] == pytest.approx(1 / 4)
    with pytest.raises(ValueError, match="independent"):
        calibrate_uncertainty(
            [{"case_id": "h1", "truth": 1, "lower": 0, "upper": 2, "independent": False}],
            nominal_levels=[0.95],
        )


def test_scorecard_comparison_requires_same_locked_cells():
    packet = protocol()
    left = score_protocol(packet, [attempt(packet, "c1", "targeted", "complete", True)])
    right = score_protocol(packet, [attempt(packet, "c1", "targeted", "complete", False)])
    comparison = compare_scorecards(left, right)
    assert comparison["data"]["schema"] == "oel.orbint.qualification_comparison.v1"
    assert comparison["data"]["delta"]["pass_rate"] == pytest.approx(-1 / 8)
    assert comparison["data"]["denominator_changed"] is False
    other = preregister_protocol(
        {
            "protocol_id": "other",
            "version": "1",
            "question": "q",
            "cases": [{"case_id": "c1", "group": "g", "input_family": "f"}],
        }
    )
    other_score = score_protocol(other, [])
    with pytest.raises(ValueError, match="different locked protocols"):
        compare_scorecards(left, other_score)


def test_routes_and_dispatch_are_data_only():
    assert set(ROUTES) >= {
        "preregister_qualification",
        "record_qualification_attempt",
        "score_qualification",
        "calibrate_uncertainty",
        "calibrate_selected_gain",
    }
    packet = dispatch("preregister_qualification", {"protocol": {
        "protocol_id": "dispatch",
        "version": "1",
        "question": "q",
        "cases": [{"case_id": "one", "group": "g", "input_family": "f"}],
    }})
    assert packet["data"]["schema"] == PROTOCOL
    assert dispatch("not-a-route", {})["status"] == "unsupported"
