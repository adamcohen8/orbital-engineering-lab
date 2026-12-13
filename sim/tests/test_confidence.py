"""Adversarial and hand-counted fixtures for the retained evidence layer."""

from copy import deepcopy

import pytest

from sim.analysis.confidence import IID, assess, make_plan, record_case, verify_assessment

LIMITS = [
    dict(id="heat", metric="peak_temp_k", operator="less_than_or_equal", units="K", limit=335),
    dict(id="mass", metric="mass_kg", operator="less_than", units="kg", limit=250),
]


def plan_for(n, *, iid=True):
    design = dict(
        method=IID,
        independent_unit="trial",
        iterations=n,
        base_seed=800,
        stopping_rule="fixed_n",
        variations=[dict(parameter_path="x", mode="uniform", low=0, high=1)],
    )
    return make_plan(
        question="Do both pass?",
        requirements=LIMITS,
        source={"study": "hand-counted"},
        trials=[
            dict(iteration=i, config_hash=f"{i:064x}", seed=800 + i, sampled_parameters={"x": (i + 0.5) / n})
            for i in range(n)
        ],
        sampling=design if iid else None,
    )


def observation(plan, i, **values):
    return record_case(plan, i, config_hash=f"{i:064x}", evidence=values)


def test_joint_count_is_not_the_product_of_marginals():
    plan = plan_for(10)
    for start, expected in [(0, 8), (1, 7), (2, 6)]:
        cases = [
            observation(plan, i, peak_temp_k=336 if i < 2 else 335, mass_kg=250 if start <= i < start + 2 else 249)
            for i in range(10)
        ]
        report = assess(plan, cases)
        assert report["violations"] == {"heat": 2, "mass": 2}
        assert report["counts"]["passed"] == expected
        assert report["decision"] == "not_demonstrated"
        assert assess(plan, cases[::-1]) == report
        assert verify_assessment(report, expected_plan_sha256=plan["plan_sha256"]) == report
        assert report["findings"][start]["results"][1]["margin"] == 0


def test_incomplete_ledger_has_no_selective_denominator():
    plan = plan_for(5)
    cases = [
        observation(plan, 0, peak_temp_k=335, mass_kg=240),
        observation(plan, 1, peak_temp_k=0, mass_kg=240, metric_availability={"peak_temp_k": {"status": "disabled"}}),
        observation(plan, 2, mass_kg=2500),
        record_case(plan, 3, config_hash=f"{3:064x}", error="solver error"),
    ]
    report = assess(plan, cases)
    assert [r["status"] for r in report["findings"]] == ["passed", "unknown", "failed", "error", "unattempted"]
    assert report["findings"][2]["results"][0]["status"] == "not_evaluated"
    assert report["findings"][2]["results"][1]["margin"] == -2250
    assert report["counts"] == dict(
        planned=5, attempted=4, completed=3, eligible=2, passed=1, failed=1, unknown=1, errored=1, unattempted=1
    )
    assert report["possible_successes"] == [1, 4]
    assert report["lower_bound"] is report["observed_fraction"] is None
    assert report["decision"] == "inconclusive"


def test_retained_evidence_cannot_be_promoted_to_confirmation():
    plan = plan_for(1, iid=False)
    cases = [observation(plan, 0, peak_temp_k=300, mass_kg=200)]
    report = assess(plan, cases)
    assert report["decision"] == "descriptive" and report["lower_bound"] is None
    with pytest.raises(ValueError, match="identity"):
        assess(plan_for(1), cases)
    with pytest.raises(ValueError, match="Duplicate"):
        assess(plan, cases * 2)


@pytest.mark.parametrize(
    "field,value",
    [
        ("method", "lhs"),
        ("method", "adaptive"),
        ("method", "paired"),
        ("iterations", 10),
        ("stopping_rule", "stop_when_passed"),
        ("independent_unit", "timestamp"),
        ("comparison", {}),
        ("base_seed", 1),
        ("variations", []),
    ],
)
def test_ineligible_sampling_is_rejected(field, value):
    plan = plan_for(2)
    plan["sampling"][field] = value
    with pytest.raises(ValueError):
        assess(plan, [])


def test_immutable_ledger_and_replay():
    plan = plan_for(2)
    cases = [observation(plan, i, peak_temp_k=335, mass_kg=249) for i in range(2)]
    packet = assess(plan, cases)
    for key in ("counts", "findings", "cases", "plan"):
        tampered = deepcopy(packet)
        if key == "counts":
            tampered[key]["passed"] = 0
        elif key == "findings":
            tampered[key][0]["results"][0]["observed"] = 334
        elif key == "cases":
            tampered[key].pop()
        else:
            tampered[key]["target"] = 0.1
        with pytest.raises(ValueError):
            verify_assessment(tampered, expected_plan_sha256=plan["plan_sha256"])
    with pytest.raises(ValueError, match="Unexpected plan"):
        verify_assessment(packet, expected_plan_sha256="1" * 64)
    cases[0]["evidence"]["mass_kg"] = 300
    with pytest.raises(ValueError, match="changed"):
        assess(plan, cases)
    with pytest.raises(ValueError, match="configuration"):
        record_case(plan, 0, config_hash="4" * 64, evidence={})


def test_exact_all_success_decision_and_finite_inputs():
    plan = plan_for(299)
    cases = [observation(plan, i, peak_temp_k=334, mass_kg=249) for i in range(299)]
    report = assess(plan, cases)
    assert report["decision"] == "demonstrated"
    assert report["lower_bound"] == pytest.approx(0.05 ** (1 / 299))
    with pytest.raises(ValueError):
        observation(plan, 1, peak_temp_k=float("nan"))
