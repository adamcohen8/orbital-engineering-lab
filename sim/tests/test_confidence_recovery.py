from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from sim.analysis.confidence_recovery import (
    CONFIRMATION,
    SCREEN,
    SELECTION,
    confirm,
    make_plan,
    screen,
    select,
    validate_plan,
    verify_confirmation,
    verify_screen,
    verify_selection,
)
from sim.execution.confidence_recovery import replay_recovery, run_recovery

REQUIREMENTS = [
    dict(id="reserve", metric="reserve.value", operator="greater_than_or_equal", limit=0.2, units="fraction")
]


def _evidence(value):
    return {"reserve": {"value": {"value": value, "units": "fraction"}}}


def _plan():
    return make_plan(
        question="Which redesign retains the most reserve?",
        requirements=REQUIREMENTS,
        baseline={"capacity": 1.0, "load": 0.0},
        candidates=[
            {"id": "small", "config": {"capacity": 1.1, "load": 0.0}, "cost": 1.0},
            {"id": "large", "config": {"capacity": 1.4, "load": 0.0}, "cost": 3.0},
            {"id": "failed", "config": {"capacity": 0.9, "load": 0.0}, "cost": 0.5},
        ],
        objective={"metric": "reserve.value", "sense": "maximize", "units": "fraction"},
        source={"fixture": "known-answer-recovery", "version": 1},
        confirmation={"method": "fixed_independent_cases", "varying_paths": ["load"]},
    )


def _runner(config):
    value = {0.9: 0.1, 1.0: 0.25, 1.1: 0.35, 1.4: 0.7}[config["capacity"]] - config.get("load", 0)
    return {"evidence": _evidence(value)}


def test_screen_selects_feasible_candidate_and_replays():
    plan = _plan()
    validate_plan(plan)
    packet = run_recovery(
        plan,
        _runner,
        confirmation_cases=[
            {"id": "draw-1", "config": {"capacity": 1.4, "load": 0.1}, "seed": 101},
            {"id": "draw-2", "config": {"capacity": 1.4, "load": 0.2}, "seed": 102},
        ],
    )
    assert packet["screen"]["schema_version"] == SCREEN
    assert packet["selection"]["selected_id"] == "large"
    assert packet["confirmation"]["schema_version"] == CONFIRMATION
    assert packet["confirmation"]["status"] == "passed"
    assert replay_recovery(packet) == packet


def test_failed_confirmation_is_kept_separate_from_screening():
    plan = _plan()
    screened = screen(plan, _runner)
    selection = select(plan, screened)
    assert selection["schema_version"] == SELECTION
    packet = confirm(
        plan,
        selection,
        [{"id": "bad-draw", "config": {"capacity": 1.4, "load": 0.8}, "seed": 7}],
        _runner,
    )
    assert packet["status"] == "failed"
    assert packet["counts"] == {"planned": 1, "passed": 0, "failed": 1, "inconclusive": 0}
    verify_confirmation(plan, packet)


def test_recovery_rejects_reused_screen_config_and_tampering():
    plan = _plan()
    selection = select(plan, screen(plan, _runner))
    with pytest.raises(ValueError, match="reuses"):
        confirm(plan, selection, [{"id": "same", "config": {"capacity": 1.4, "load": 0.0}}], _runner)
    packet = run_recovery(plan, _runner, confirmation_cases=[{"id": "new", "config": {"capacity": 1.4, "load": 0.5}}])
    changed = deepcopy(packet)
    changed["selection"]["selected_id"] = "small"
    with pytest.raises(ValueError):
        replay_recovery(changed)


def test_no_feasible_candidate_and_ties_are_explicit():
    plan = make_plan(
        question="Can any candidate pass?",
        requirements=REQUIREMENTS,
        baseline={"capacity": 0.9},
        candidates=[{"id": "bad", "config": {"capacity": 0.9}}],
        objective={"metric": "reserve.value", "sense": "maximize", "units": "fraction", "tie_tolerance": 0.01},
        source={"fixture": "known-answer"},
    )
    packet = screen(plan, _runner)
    assert select(plan, packet)["status"] == "no_feasible_candidate"
    tie_plan = _plan()
    tie_plan["objective"]["tie_tolerance"] = 0.4
    tie_plan["plan_sha256"] = __import__(
        "sim.analysis.study_lifecycle", fromlist=["_semantic_sha256"]
    )._semantic_sha256({key: value for key, value in tie_plan.items() if key != "plan_sha256"})
    result = select(tie_plan, screen(tie_plan, _runner))
    assert result["selected_id"] == "large"
    assert result["ties"] == ["large", "small"]


def test_plan_rejects_duplicate_candidate_ids():
    with pytest.raises(ValueError, match="unique"):
        make_plan(
            question="duplicate",
            requirements=REQUIREMENTS,
            baseline={"capacity": 1.0},
            candidates=[
                {"id": "same", "config": {"capacity": 1.1}},
                {"id": "same", "config": {"capacity": 1.2}},
            ],
            objective={"metric": "reserve.value", "sense": "maximize"},
            source={"fixture": "duplicate"},
        )


def test_analysis_recovery_does_not_depend_on_execution_package():
    source = Path(__file__).parents[1].joinpath("analysis", "confidence_recovery.py").read_text(encoding="utf-8")
    assert "sim.execution" not in source


def test_screen_and_selection_reject_digest_recomputed_tampering():
    plan = _plan()
    screened = screen(plan, _runner)
    changed_screen = deepcopy(screened)
    changed_screen["population"][1]["evidence"]["reserve"]["value"]["value"] = 999.0
    changed_screen["screen_sha256"] = __import__("sim.analysis.study_lifecycle", fromlist=["_semantic_sha256"])._semantic_sha256(
        {key: changed_screen[key] for key in ("schema_version", "plan_sha256", "population")}
    )
    with pytest.raises(ValueError, match="finding"):
        verify_screen(plan, changed_screen)

    selection = select(plan, screened)
    changed_selection = deepcopy(selection)
    changed_selection["selected_id"] = "small"
    changed_selection["selection_sha256"] = __import__("sim.analysis.study_lifecycle", fromlist=["_semantic_sha256"])._semantic_sha256(
        {key: value for key, value in changed_selection.items() if key != "selection_sha256"}
    )
    with pytest.raises(ValueError, match="selection"):
        verify_selection(plan, screened, changed_selection)


def test_plan_rejects_digest_recomputed_config_tampering():
    plan = _plan()
    changed = deepcopy(plan)
    changed["candidates"][0]["config"]["capacity"] = 999.0
    changed["plan_sha256"] = __import__("sim.analysis.study_lifecycle", fromlist=["_semantic_sha256"])._semantic_sha256(
        {key: value for key, value in changed.items() if key != "plan_sha256"}
    )
    with pytest.raises(ValueError, match="changed"):
        validate_plan(changed)


def test_objective_requires_available_compatible_units():
    plan = make_plan(
        question="Which candidate has the smallest objective?",
        requirements=REQUIREMENTS,
        baseline={"capacity": 1.0, "load": 0.0},
        candidates=[{"id": "candidate", "config": {"capacity": 1.1, "load": 0.0}}],
        objective={"metric": "capacity_wh", "sense": "minimize", "units": "Wh"},
        source={"fixture": "unit-check"},
    )

    def runner(config):
        return {
            "evidence": {
                "reserve": {"value": {"value": 0.4, "units": "fraction"}},
                "capacity_wh": config["capacity"],
                "metric_availability": {"capacity_wh": {"status": "evaluated", "units": "m"}},
            }
        }

    result = select(plan, screen(plan, runner))
    assert result["status"] == "no_feasible_candidate"


def test_confirmation_prevalidates_all_cases_before_running_any():
    plan = _plan()
    selection = select(plan, screen(plan, _runner))
    calls = []

    def runner(config):
        calls.append(config)
        return _runner(config)

    with pytest.raises(ValueError, match="non-varying"):
        confirm(
            plan,
            selection,
            [
                {"id": "valid", "config": {"capacity": 1.4, "load": 0.4}, "seed": 1},
                {"id": "invalid", "config": {"capacity": 1.1, "load": 0.4}, "seed": 2},
            ],
            runner,
        )
    assert calls == []


def test_solver_free_replay_keeps_unresolved_and_error_cases():
    plan = _plan()

    def runner(config):
        if config.get("load", 0.0):
            return {"status": "uncertain", "evidence": _evidence(0.25), "reason": "unresolved"}
        return _runner(config)

    packet = run_recovery(
        plan,
        runner,
        confirmation_cases=[{"id": "unresolved", "config": {"capacity": 1.4, "load": 0.5}, "seed": 8}],
    )
    assert packet["confirmation"]["status"] == "inconclusive"
    assert packet["confirmation"]["cases"][0]["status"] == "uncertain"
    verify_confirmation(plan, packet["confirmation"])
    assert replay_recovery(packet) == packet


def test_confirmation_rejects_digest_recomputed_finding_tampering():
    plan = _plan()
    packet = run_recovery(
        plan,
        _runner,
        confirmation_cases=[{"id": "fresh", "config": {"capacity": 1.4, "load": 0.5}, "seed": 8}],
    )
    changed = deepcopy(packet["confirmation"])
    changed["cases"][0]["status"] = "passed"
    changed["confirmation_sha256"] = __import__("sim.analysis.study_lifecycle", fromlist=["_semantic_sha256"])._semantic_sha256(
        {key: value for key, value in changed.items() if key != "confirmation_sha256"}
    )
    with pytest.raises(ValueError, match="finding"):
        verify_confirmation(plan, changed)
