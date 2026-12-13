"""Audited solver calls may block a conclusion. They never change its population."""

import math
from copy import deepcopy

import pytest

from sim.analysis.confidence import assess, make_plan
from sim.analysis.confidence_audit import audit_policy, run_audit, select_audit, verify_audit
from sim.analysis.confidence_boundary import boundary_plan, explore
from sim.execution.confidence_refinement import bind_runner
from sim.tests.test_confidence import observation, plan_for

STEP = "objects.spacecraft.specs.thermal.max_step_s"


def _policy(**overrides):
    refinement = dict(
        study_id="audit",
        parameter=STEP,
        direction="decreasing",
        levels=[dict(label=k, value=h) for k, h in zip(("a", "b", "c"), (1, 0.5, 0.25), strict=True)],
        metrics=[dict(name="temperature", units="K", absolute_tolerance=1)],
        decision_fields=["below"],
    )
    return audit_policy(
        **(
            dict(
                refinement=refinement,
                max_cases=4,
                max_calls=12,
                seed=14,
                random_cases=1,
                near={"heat": 0.1},
                event_tolerance_s=0.01,
                ranking=dict(requirement="heat", sense="minimize", gap=1),
            )
            | overrides
        )
    )


def _source(policy=None):
    base = plan_for(8)
    plan = make_plan(
        question="Joint?",
        requirements=base["requirements"],
        sampling=base["sampling"],
        source=dict(audit=policy or _policy()),
        trials=base["trials"],
    )
    cases = [
        observation(plan, i, peak_temp_k=x, mass_kg=200)
        for i, x in enumerate([329, 330, 334.98, 336, 331, 332, 333, 334])
    ]
    return plan, cases


def _build(change=""):
    def factory(plan, case):
        def run(request):
            h = request["value"]
            fine = h == 0.25
            if change == "missing" and fine:
                raise ValueError("level missing")
            # Explicit Euler on dT/dt=-(T-300)/10 for t in [0,10].
            value = 300 + 10 * (1 - h / 10) ** int(10 / h)
            if change == "flip":
                value = 335.12 if fine else 334.98
            meta = dict(
                physical_base_sha256="f" * 64 if change == "inputs" and fine else case["config_hash"],
                solver_owner="analytic",
            )
            if change == "realization" and fine:
                meta["realization_sha256"] = "f" * 64
            events = [dict(id="edge", time_s=1.5 if change == "timing" and fine else 1.0)]
            return dict(
                status="completed",
                metadata=meta,
                metrics=dict(temperature=dict(value=value, units="K")),
                effective_resolution=1 if change == "cadence" else h,
                decision=dict(below=value <= 335),
                events=[] if change == "event" and fine else events,
            )

        return bind_runner(plan, case, run, config_hash=case["config_hash"])

    return factory


def test_selection_population_and_oracle():
    plan, cases = _source()
    packet = assess(plan, cases)
    original = deepcopy(packet)
    kwargs = dict(expected_plan_sha256=plan["plan_sha256"])
    selected = select_audit(packet, **kwargs)
    assert selected == select_audit(assess(plan, cases[::-1]), **kwargs)
    assert len(selected["unexamined"]) == 4 and selected["calls"] == 12
    tags = {tag for tags in selected["reasons"].values() for tag in tags}
    assert {"random", "winner", "failure", "close_alternative", "near:heat", "minimum:heat", "maximum:heat"} <= tags
    result = run_audit(packet, _build(), **kwargs)
    assert result["status"] == "stable_on_selected_cases" and result["added_trials"] == 0
    for row in result["results"].values():
        levels = row["evidence"]["records"]
        errors = [abs(r["metrics"]["temperature"]["value"] - (300 + 10 / math.e)) for r in levels]
        assert errors[0] > errors[1] > errors[2] and errors[2] < 0.05
    assert packet == original and packet["counts"]["planned"] == 8
    assert verify_audit(packet, result, **kwargs) == result
    assert run_audit(packet, _build(), **kwargs) == result
    result["results"].popitem()
    with pytest.raises(ValueError):
        verify_audit(packet, result, **kwargs)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("flip", "decision_changed"),
        ("event", "event_sequence_changed"),
        ("missing", "level_incomplete"),
        ("inputs", "incompatible_models"),
        ("realization", "unmatched_realization"),
        ("cadence", "effective_step_not_refined"),
        ("timing", "event_time_changed"),
    ],
)
def test_consequential_discrepancies_block_even_with_loose_tolerance(change, reason):
    plan, cases = _source()
    packet = assess(plan, cases)
    original = deepcopy(packet)
    result = run_audit(packet, _build(change), expected_plan_sha256=plan["plan_sha256"])
    assert result["status"] == "blocked" and len(result["blocked"]) == 4
    assert all(reason in r["reasons"] for r in result["results"].values())
    assert packet == original and packet["counts"]["passed"] == 7
    if change == "flip":
        for r in result["results"].values():
            assert r["evidence"]["pairs"][-1]["metrics"][0]["passed"]


def test_preflight_reserves_all_calls_and_rejects_unrelated_axis_or_problem():
    policy = _policy()
    for args in [
        dict(max_calls=11),
        dict(random_cases=5),
        dict(refinement=dict(policy["refinement"], parameter="simulator.dt_s")),
        dict(refinement=dict(policy["refinement"], minimum_successive_pairs=1)),
    ]:
        with pytest.raises(ValueError):
            _policy(**args)
    plan, cases = _source()
    calls = []

    def wrong(plan, case):
        return bind_runner(plan, case, lambda request: calls.append(request), config_hash="e" * 64)

    with pytest.raises(ValueError, match="physical input"):
        run_audit(assess(plan, cases), wrong, expected_plan_sha256=plan["plan_sha256"])
    assert not calls


def test_holdout_never_enters_selection_or_ranking():
    base, _ = _source()
    plan = boundary_plan(
        axes=[dict(parameter_path="x", units="m", values=[0, 1], width=0.1)],
        requirements=base["requirements"],
        source=base["source"],
        holdouts=[{"x": 0.123}],
        max_calls=12,
        max_depth=5,
    )
    packet = explore(
        plan,
        lambda p: dict(
            status="completed",
            regime="one",
            config_hash="a" * 64,
            evidence=dict(peak_temp_k=290 if p["x"] == 0.123 else 334 + 2 * p["x"], mass_kg=200),
        ),
    )
    selection = select_audit(packet, expected_plan_sha256=plan["plan_sha256"])
    assert selection["population"] == len(packet["cases"])
    assert packet["holdouts"][0]["case_id"] not in selection["reasons"]
    assert sum("boundary" in r for r in selection["reasons"].values()) == 2


@pytest.mark.parametrize("domain", ["onp", "atmospheric"])
def test_native_audit_uses_one_numerical_axis(domain, tmp_path):
    from examples.engineering_confidence.computing import load_variant_config
    from sim.analysis.study_lifecycle import _semantic_sha256
    from sim.execution.confidence_refinement import build_solver_audit, scenario_identity

    if domain == "onp":
        problem = load_variant_config().with_value("simulator.duration_s", 10.0)
        identity = scenario_identity(problem)
        parameter = "simulator.dynamics.orbit.orbit_substep_s"
        metric, units, decision, mass = "final_altitude_km", "km", "status", 2500
    else:
        problem = dict(mode="direct", fidelity="full", mass_kg=250.0, target_deg=0.0, thermal=False)
        identity = _semantic_sha256(problem)
        parameter = "step_scale"
        metric, units, decision, mass = "duration_s", "s", "status", 250.0
    levels = (2.0, 1.0, 0.5) if domain == "onp" else (2.0, 1.5, 1.0)
    policy = _policy(
        random_cases=1,
        near={},
        ranking=None,
        max_cases=1,
        max_calls=3,
        refinement=dict(
            study_id=domain,
            parameter=parameter,
            direction="decreasing",
            levels=[dict(label=k, value=h) for k, h in zip(("a", "b", "c"), levels, strict=True)],
            metrics=[dict(name=metric, units=units, absolute_tolerance=100)],
            decision_fields=[decision],
        ),
    )
    plan = make_plan(
        question="Audit one owner",
        requirements=[dict(id="mass", metric="mass_kg", units="kg", operator="less_than", limit=3000)],
        source=dict(audit=policy),
        trials=[dict(iteration=0, config_hash=identity, seed=None, sampled_parameters={})],
    )
    from sim.analysis.confidence import record_case

    source = assess(plan, [record_case(plan, 0, config_hash=identity, evidence={"mass_kg": mass})])
    report = run_audit(
        source,
        lambda p, c: build_solver_audit(p, c, problem, output_root=tmp_path),
        expected_plan_sha256=plan["plan_sha256"],
    )
    (result,) = report["results"].values()
    records = result["evidence"]["records"]
    assert all(r["status"] == "completed" for r in records)
    assert all(r["metadata"]["domain"] == domain for r in records)
    assert len({r["metadata"]["physical_base_sha256"] for r in records}) == 1
    assert len({r["effective_resolution"]["effective_step_s"] for r in records}) == 3
    assert report["added_trials"] == 0
