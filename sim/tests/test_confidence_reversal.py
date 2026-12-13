import pytest

from sim.analysis.confidence_reversal import explore, reversal_plan, verify_reversal

REQ = [dict(id="valid", metric="valid", units="fraction", operator="greater_than", limit=0.0)]


def _plan(values=(0.0, 1.0), **kw):
    return reversal_plan(
        axes=[dict(parameter_path="x", units="unitless", values=list(values), width=0.125)],
        alternatives=[dict(id="a"), dict(id="b")],
        requirements=REQ,
        objective=dict(metric="cost", units="kg", sense="minimize"),
        source=dict(case="known-crossing"),
        max_calls=kw.pop("max_calls", 64),
        max_depth=kw.pop("max_depth", 4),
        practical_tie=kw.pop("practical_tie", 0.02),
        holdouts=kw.pop("holdouts", []),
        **kw,
    )


def runner(name, point):
    x = point["x"]
    if x == 0.5:
        return dict(
            status="completed",
            regime="tie",
            evidence={
                "valid": {"value": 1.0, "units": "fraction"},
                "cost": {"value": 1.0 if name == "a" else 1.01, "units": "kg"},
            },
        )
    value = (1.0 + x) if name == "a" else (2.0 - x)
    return dict(
        status="completed",
        regime="smooth",
        evidence={"valid": {"value": 1.0, "units": "fraction"}, "cost": {"value": value, "units": "kg"}},
    )


def test_known_crossing_and_tie_are_retained():
    plan = _plan(values=(0.0, 1.0), holdouts=[{"x": 0.5}])
    packet = explore(plan, runner)
    assert all(row["role"] == "discovery" for row in packet["cases"])
    assert all(row["role"] == "holdout" for row in packet["holdouts"])
    assert {r["classification"] for r in packet["cases"]} >= {"a_preferred", "b_preferred"}
    assert packet["holdouts"][0]["classification"] == "equivalent"
    assert any(cell["transition"] for cell in packet["cells"])
    assert packet["coverage"]["unobserved_interiors"] == "untested"
    assert verify_reversal(packet, expected_plan_sha256=plan["plan_sha256"]) == packet


def test_unresolved_pair_is_not_ranked():
    plan = _plan(values=(0.0, 1.0))

    def missing(name, point):
        if name == "b" and point["x"] == 1.0:
            return dict(status="uncertain", reason="outside model")
        return runner(name, point)

    packet = explore(plan, missing)
    row = next(r for r in packet["cases"] if r["point"] == {"x": 1.0})
    assert row["classification"] == "unresolved"
    assert row["alternatives"][1]["status"] == "unresolved"


def test_infeasible_categories_and_bad_plan_inputs():
    plan = _plan(values=(0.0, 1.0))

    def feasible(name, point):
        if name == "a":
            return dict(
                status="completed",
                regime="failure",
                evidence={"valid": {"value": -1.0, "units": "fraction"}, "cost": {"value": 1.0, "units": "kg"}},
            )
        return dict(
            status="completed",
            regime="pass",
            evidence={"valid": {"value": 1.0, "units": "fraction"}, "cost": {"value": 2.0, "units": "kg"}},
        )

    packet = explore(plan, feasible)
    assert {r["classification"] for r in packet["cases"]} == {"b_only_feasible"}
    with pytest.raises(ValueError, match="exactly two"):
        reversal_plan(
            axes=plan["axes"],
            alternatives=[{"id": "a"}],
            requirements=REQ,
            objective=plan["objective"],
            source={"x": 1},
            max_calls=4,
            max_depth=1,
        )


def test_changed_packet_and_out_of_domain_are_rejected():
    plan = _plan(values=(0.0, 1.0))
    packet = explore(plan, runner)
    packet["cases"][0]["classification"] = "b_preferred"
    with pytest.raises(ValueError, match="does not reproduce"):
        verify_reversal(packet, expected_plan_sha256=plan["plan_sha256"])
    with pytest.raises(ValueError, match="in-domain"):
        reversal_plan(
            axes=plan["axes"],
            alternatives=plan["alternatives"],
            requirements=REQ,
            objective=plan["objective"],
            source={"x": 1},
            max_calls=4,
            max_depth=1,
            holdouts=[{"x": 2.0}],
        )


def test_two_axis_slice_and_paired_numerical_levels_can_block_a_nominal_preference():
    plan = reversal_plan(
        axes=[
            dict(parameter_path="mass", units="kg", values=[1.0, 2.0], width=0.25),
            dict(parameter_path="angle", units="deg", values=[0.0, 1.0], width=0.25),
        ],
        alternatives=[dict(id="a"), dict(id="b")],
        requirements=REQ,
        objective=dict(metric="cost", units="kg", sense="minimize"),
        source=dict(case="two-axis-numerical"),
        max_calls=64,
        max_depth=2,
        practical_tie=0.01,
        numerical=dict(
            levels=[dict(label="base", value=1.0), dict(label="fine", value=0.5), dict(label="finer", value=0.25)],
            objective_tolerance=0.05,
        ),
        holdouts=[{"mass": 1.5, "angle": 0.5}],
    )

    def base(name, point):
        cost = point["mass"] + point["angle"] + (0.0 if name == "a" else 0.2)
        return dict(
            status="completed",
            regime="coupled",
            evidence={"valid": {"value": 1.0, "units": "fraction"}, "cost": {"value": cost, "units": "kg"}},
        )

    def levels(name, point, level):
        raw = base(name, point)
        # One close pair is numerically unstable. The classification must be
        # unresolved even though the nominal result prefers alternative A.
        if name == "a" and point == {"mass": 2.0, "angle": 1.0} and level["label"] == "finer":
            raw["evidence"]["cost"]["value"] += 0.2
        return raw

    packet = explore(plan, base, levels)
    assert {len(r["point"]) for r in packet["cases"]} == {2}
    unstable = next(r for r in packet["cases"] if r["point"] == {"mass": 2.0, "angle": 1.0})
    assert unstable["nominal_classification"] == "a_preferred"
    assert unstable["classification"] == "unresolved"
    assert unstable["numerical_status"] == "blocked"
    assert any(cell["transition"] for cell in packet["cells"])
    assert verify_reversal(packet, expected_plan_sha256=plan["plan_sha256"]) == packet


def test_stress_eligibility_keeps_only_complete_matched_pairs():
    plan = _plan(values=(0.0, 1.0), practical_tie=0.0)

    def stress(name, point):
        if point["x"] == 1.0 and name == "a":
            return dict(status="out_of_domain", reason="thermal validity envelope")
        if point["x"] == 0.0 and name == "b":
            return dict(status="error", reason="solver failure")
        return runner(name, point)

    packet = explore(plan, stress)
    by_point = {tuple(row["point"].values()): row for row in packet["cases"]}
    assert by_point[(1.0,)]["classification"] == "unresolved"
    assert by_point[(0.0,)]["classification"] == "unresolved"
    assert packet["coverage"]["statuses"]["unresolved"] == 2
