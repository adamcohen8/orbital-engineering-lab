from copy import deepcopy

import pytest

from sim.analysis.confidence import assess, make_plan, verify_assessment
from sim.analysis.convergence import run_convergence
from sim.tests.test_confidence import observation, plan_for
from sim.tests.test_convergence import _plan, _runner


def _checked(checks, *, n=10, paired=False, operator="less_than_or_equal"):
    base = plan_for(n, iid=not paired)
    if paired:
        for row in base["trials"]:
            row.update(seed=None, sampled_parameters={"window": row["iteration"] // 2})
    return make_plan(
        question="How warm?",
        source=base["source"],
        trials=base["trials"],
        requirements=[dict(base["requirements"][0], operator=operator)],
        sampling=base["sampling"],
        checks=checks,
    )


def _cases(plan):
    return [observation(plan, i, peak_temp_k=330 + i) for i in range(len(plan["trials"]))]


PERCENT = dict(id="median", kind="percentile", requirement="heat", quantile=0.5, method="one_sided")
ROBUST = dict(id="set", kind="robust", requirement="heat", domain="four corners", iterations=[0, 2, 6, 7])
PAIRS = dict(
    id="difference",
    kind="comparative",
    requirement="heat",
    aggregation="mean",
    pairs=[dict(key="A", candidate=0, reference=1), dict(key="B", candidate=3, reference=2)],
    difference=dict(operator="less_than", limit=0),
)


def test_checks_keep_requirements_and_trial_availability_separate():
    base = plan_for(4, iid=False)
    checks = [
        dict(id="mass-observation", kind="deterministic", iteration=1, requirement="mass"),
        dict(ROBUST, id="heat-group", iterations=[3, 1, 2, 0]),
        dict(ROBUST, id="mass-group", requirement="mass", iterations=[2, 1, 0, 3]),
        dict(PERCENT, method="nearest_rank"),
        dict(id="missing", kind="deterministic", iteration=3, requirement="mass"),
    ]
    plan = make_plan(
        question=base["question"], source=base["source"], trials=base["trials"],
        requirements=base["requirements"], checks=checks,
    )
    cases = [
        observation(plan, 0, peak_temp_k=340, mass_kg=249),
        observation(plan, 1, peak_temp_k=330, mass_kg=251),
        observation(plan, 2, mass_kg=252),
    ]
    packet = assess(plan, cases[::-1])
    assert [row["id"] for row in packet["checks"]] == [check["id"] for check in checks]
    mass, heat_group, mass_group, percentile, missing = packet["checks"]
    assert mass["observed"] == 251
    assert heat_group["counterexamples"] == [0] and heat_group["unresolved"] == [3, 2]
    assert mass_group["counterexamples"] == [2, 1] and mass_group["unresolved"] == [3]
    assert percentile["reason"] == "incomplete_metric_population"
    assert missing["reason"] == "trial_unavailable"
    completed = assess(plan, cases + [observation(plan, 3, peak_temp_k=325, mass_kg=248)])
    assert completed["checks"][-1]["observed"] == 248
    assert completed["checks"][1]["unresolved"] == [2]


def test_direct_checks_preserve_duplicate_and_unhashable_requirement_behavior():
    from sim.analysis.confidence_requirements import evaluate_checks

    check = dict(id="one", kind="deterministic", requirement="heat", iteration=0)
    plan = dict(checks=[check, dict(check, id="two")], requirements=[dict(requirement_id="heat")])
    results = [dict(requirement_id="heat", status="passed"), dict(requirement_id="heat", status="violated")]
    packet = dict(plan=plan, findings=[dict(iteration=0, results=results)])
    expected = [dict(id=name, kind="deterministic", **results[-1]) for name in ("one", "two")]
    assert evaluate_checks(packet, {}) == expected
    results.append(dict(requirement_id=[]))
    assert evaluate_checks(packet, {}) == expected
    results.pop()
    packet["findings"][0]["results"] = iter(results)
    first, second = evaluate_checks(packet, {})
    assert first == expected[0] and second["reason"] == "trial_unavailable"
    packet["findings"][0]["results"] = results
    plan["checks"][-1]["requirement"] = []
    with pytest.raises(StopIteration):
        evaluate_checks(packet, {})


def test_direct_checks_report_first_failure_before_later_malformed_findings():
    from sim.analysis.confidence_requirements import evaluate_checks

    plan = dict(
        requirements=[dict(requirement_id="heat"), dict(requirement_id="mass")],
        checks=[
            dict(id="first", kind="robust", requirement="heat"),
            dict(id="later", kind="deterministic", requirement="mass", iteration=0),
        ],
    )
    packet = dict(plan=plan, findings=[dict(results=[dict(requirement_id="mass")])])
    with pytest.raises(KeyError, match="iterations"):
        evaluate_checks(packet, {})


def test_requirements_replay_and_scope():
    plan = _checked(
        [
            dict(id="one", kind="deterministic", iteration=5, requirement="heat"),
            dict(id="joint", kind="statistical"),
            dict(PERCENT, method="nearest_rank"),
            ROBUST,
        ]
    )
    cases = _cases(plan)
    result = assess(plan, cases)
    one, joint, median, robust = result["checks"]
    assert one["margin"] == 0 and one["status"] == "passed"
    assert joint["observed"] == result["lower_bound"] and joint["status"] == "not_demonstrated"
    assert median["rank"] == 5 and median["observed"] == 334
    assert robust["counterexamples"] == [6, 7] and robust["outside_set"] == "untested"
    assert verify_assessment(result, expected_plan_sha256=plan["plan_sha256"]) == result
    result["checks"][0]["observed"] += 1
    with pytest.raises(ValueError):
        verify_assessment(result, expected_plan_sha256=plan["plan_sha256"])
    incomplete = assess(plan, cases[:3])["checks"]
    assert all(r["status"] == "inconclusive" for r in incomplete)
    assert incomplete[-1]["unresolved"] == [6, 7]
    assert assess(plan, cases[:7])["checks"][-1]["status"] == "violated"


@pytest.mark.parametrize("op,rank,side", [("less_than", 9, "upper"), ("greater_than_or_equal", 2, "lower")])
def test_exact_order_statistic_bounds(op, rank, side):
    # At p=1/2 the one-sided coverage at rank 9 (or 2) is 1013/1024.
    # Moving one step inward gives 968/1024, below 95%.
    plan = _checked([PERCENT], operator=op)
    result = assess(plan, _cases(plan))["checks"][0]
    assert result["rank"] == rank and result["bound"] == side and result["confidence"] == 0.95
    assert result["status"] == "not_demonstrated"
    plan = _checked([dict(PERCENT, quantile=0.99 if side == "upper" else 0.01)], operator=op)
    assert assess(plan, _cases(plan))["checks"][0]["reason"] == "insufficient_order_statistics"


def test_nearest_rank_decimal_and_ties():
    plan = _checked([dict(PERCENT, method="nearest_rank", quantile=0.07)], n=100)
    result = assess(plan, [observation(plan, i, peak_temp_k=335) for i in range(100)])["checks"][0]
    assert result["rank"] == 7 and result["witness"] == 6 and result["status"] == "passed"


def test_comparison_requires_matching_and_complete_pairs():
    plan = _checked([PAIRS, PERCENT], paired=True, n=4)
    cases = _cases(plan)
    comparison, unsupported = assess(plan, cases)["checks"]
    assert comparison["candidate_minus_reference"] == {"A": -1, "B": 1}
    assert comparison["margin"] == 0 and comparison["status"] == "violated"
    assert unsupported["status"] == "inconclusive"
    assert assess(plan, cases[:3])["checks"][0]["reason"] == "incomplete_pair"
    with pytest.raises(ValueError, match="must match"):
        _checked([PAIRS])


@pytest.mark.parametrize(
    "check",
    [
        dict(ROBUST, iterations=[0, 0]),
        dict(ROBUST, iterations=[False]),
        dict(ROBUST, iterations=[10]),
        dict(PERCENT, method="interpolated"),
        dict(PERCENT, quantile=1),
        dict(PERCENT, requirement="missing"),
        dict(PERCENT, kind="other"),
        dict(PAIRS, pairs=PAIRS["pairs"] * 2),
        dict(PAIRS, pairs=[dict(key="X", candidate=1, reference=2)]),
    ],
)
def test_invalid_scopes(check):
    with pytest.raises(ValueError):
        _checked([check], paired=True)


def test_numerical_evidence_bound_to_plan_and_trial():
    refine = _plan(base_problem={"config_hash": "0" * 64})
    check = dict(id="refine", kind="numerical", iteration=0, plan_semantic_sha256=refine.semantic_sha256)
    plan = _checked([check])

    def evaluate(evidence):
        return assess(plan, [observation(plan, 0, peak_temp_k=330, convergence=evidence)])["checks"][0]

    result = run_convergence(refine, _runner).to_mapping()
    assert evaluate(result)["status"] == "passed"
    assert evaluate(None)["reason"] == "refinement_missing"
    changed = deepcopy(result)
    changed["passed"] = False
    with pytest.raises(ValueError):
        evaluate(changed)
    with pytest.raises(ValueError, match="different trial"):
        evaluate(run_convergence(_plan(base_problem={"config_hash": "1" * 64}), _runner).to_mapping())
    with pytest.raises(ValueError, match="plan mismatch"):
        evaluate(run_convergence(_plan(study_id="other", base_problem={"config_hash": "0" * 64}), _runner).to_mapping())

    def divergent(level):
        row = _runner(level)
        if level["value"] == 0.5:
            row["events"] = []
        return row

    assert evaluate(run_convergence(refine, divergent).to_mapping())["status"] == "inconclusive"


def test_numerical_missing_event_checks_cannot_pass():
    refine = _plan(base_problem={"config_hash": "0" * 64}, require_event_sequence=False)
    check = dict(id="refine", kind="numerical", iteration=0, plan_semantic_sha256=refine.semantic_sha256)
    plan = _checked([check])
    result = run_convergence(refine, _runner).to_mapping()
    assert result["passed"]
    packet = assess(plan, [observation(plan, 0, peak_temp_k=330, convergence=result)])
    assert packet["checks"][0]["status"] == "inconclusive"


def test_order_statistic_ranks_against_direct_binomial_sums():
    from math import comb

    from sim.analysis.confidence_requirements import _rank

    for n in (1, 5, 10, 20, 50):
        for q in (0.01, 0.25, 0.5, 0.8, 0.99):
            probabilities = [comb(n, k) * q**k * (1 - q) ** (n - k) for k in range(n + 1)]
            lower = [k for k in range(1, n + 1) if sum(probabilities[k:]) >= 0.95]
            upper = [k for k in range(1, n + 1) if sum(probabilities[:k]) >= 0.95]
            assert _rank(n, q, 0.95, True) == min(upper, default=None)
            assert _rank(n, q, 0.95, False) == max(lower, default=None)
