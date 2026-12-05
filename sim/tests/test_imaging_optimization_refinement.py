from __future__ import annotations

import pytest

from sim.imaging.optimization_refinement import (
    RefinementError,
    RefinementStage,
    compare_refinement_runs,
    refine_candidates,
)


def _stages() -> tuple[RefinementStage, RefinementStage]:
    return (
        RefinementStage(
            stage_id="coarse",
            grid_order=3,
            cadence_s=60.0,
            duration_s=86400.0,
            epoch_jd_utc=2460000.5,
            propagator="OGP-SGP4",
            physics_model="catalog-v1",
            mode="stripmap",
        ),
        RefinementStage(
            stage_id="fine",
            grid_order=5,
            cadence_s=10.0,
            duration_s=86400.0,
            epoch_jd_utc=2460000.5,
            propagator="OGP-SGP4",
            physics_model="catalog-v1",
            mode="stripmap",
        ),
    )


def test_refines_unresolved_and_keeps_explicit_provenance() -> None:
    calls: list[tuple[str, str]] = []
    stages = _stages()
    candidates = [{"design_id": "a", "member_count": 2}, {"design_id": "b", "member_count": 3}]
    initial = {
        "a": {"lower_fraction": 0.90, "upper_fraction": 0.99, "member_count": 2},
        "b": {"lower_fraction": 0.70, "upper_fraction": 0.70, "status": "fail", "member_count": 3},
    }

    def evaluate(candidate, stage):
        calls.append((candidate["design_id"], stage.stage_id))
        return {"lower_fraction": 0.97, "upper_fraction": 0.97, "member_count": candidate["member_count"]}

    result = refine_candidates(candidates, initial, stages=stages, evaluator=evaluate)
    assert calls == [("a", "fine")]
    assert result["status"] == "unresolved"
    assert result["comparable"] is False
    assert result["scores"]["a"]["stage_id"] == "fine"
    assert result["scores"]["b"]["stage_id"] == "coarse"
    assert result["minimum_proven"] is False
    assert result["refinement_history"][0]["candidate_ids"] == ["a"]


def test_coarse_decisive_scores_are_complete_without_unnecessary_work() -> None:
    stages = _stages()
    calls: list[str] = []

    def evaluate(candidate, stage):
        calls.append(candidate["design_id"])
        return {"status": "pass", "lower_fraction": 1.0, "upper_fraction": 1.0}

    result = refine_candidates(
        [{"design_id": "a"}],
        {"a": {"status": "fail", "lower_fraction": 0.0, "upper_fraction": 0.0}},
        stages=stages,
        evaluator=evaluate,
    )
    assert calls == []
    assert result["status"] == "complete"
    assert result["comparable"] is True
    assert result["minimum_proven"] is False


def test_minimum_proof_requires_smaller_candidates_to_fail() -> None:
    stage = _stages()[0]
    result = refine_candidates(
        [{"id": "small", "member_count": 1}, {"id": "large", "member_count": 2}],
        {
            "small": {"status": "pass", "lower_fraction": 1.0, "upper_fraction": 1.0, "member_count": 1},
            "large": {"status": "pass", "lower_fraction": 1.0, "upper_fraction": 1.0, "member_count": 2},
        },
        stages=[stage],
        evaluator=lambda *_: pytest.fail("no refinement required"),
    )
    assert result["status"] == "complete"
    assert result["minimum_proven"] is True
    assert result["minimum_count"] == 1
    assert result["smaller_candidate_ids"] == []

    unresolved_smaller = refine_candidates(
        [{"id": "small", "member_count": 1}, {"id": "large", "member_count": 2}],
        {
            "small": {"status": "unresolved", "lower_fraction": 0.0, "upper_fraction": 1.0, "member_count": 1},
            "large": {"status": "pass", "lower_fraction": 1.0, "upper_fraction": 1.0, "member_count": 2},
        },
        stages=[stage],
        evaluator=lambda *_: pytest.fail("no refinement required"),
    )
    assert unresolved_smaller["minimum_proven"] is False
    assert unresolved_smaller["minimum_count"] is None


def test_refinement_proves_minimum_while_larger_design_is_unresolved() -> None:
    result = refine_candidates(
        [{"id": "small", "count": 2}, {"id": "large", "count": 4}],
        {"small": {"lower_fraction": 1.0, "upper_fraction": 1.0},
         "large": {"lower_fraction": 0.1, "upper_fraction": 1.0}},
        stages=_stages()[:1], evaluator=lambda *_: pytest.fail("single stage"),
    )
    assert result["unresolved_candidate_ids"] == ["large"]
    assert result["minimum_count"] == 2


def test_refinement_uses_exact_area_when_displayed_fraction_rounds_up() -> None:
    total = 2**60
    result = refine_candidates(
        [{"id": "a", "count": 1}],
        {"a": {"lower_fraction": 1.0, "upper_fraction": 1.0, "area_ratio": [total - 1, total - 1, total]}},
        stages=_stages()[:1], target_fraction=1.0, evaluator=lambda *_: pytest.fail("single stage"),
    )
    assert result["scores"]["a"]["status"] == "fail"


def test_refinement_respects_declared_threshold_at_adjacent_floats() -> None:
    from math import nextafter

    below = nextafter(0.95, 0.0)
    result = refine_candidates(
        [{"id": "a", "count": 1}],
        {"a": {"lower_fraction": below, "upper_fraction": below}},
        stages=_stages()[:1], target_fraction=0.95, evaluator=lambda *_: pytest.fail("single stage"),
    )
    assert result["scores"]["a"]["status"] == "fail"
    assert result["minimum_proven"] is False


def test_minimum_proof_rejects_unknown_counts_and_shortlist_scope() -> None:
    stage = _stages()[0]
    unknown_count = refine_candidates(
        [{"id": "small", "member_count": 1}, {"id": "large"}],
        {
            "small": {"status": "fail", "lower_fraction": 0.0, "upper_fraction": 0.0, "member_count": 1},
            "large": {"status": "pass", "lower_fraction": 1.0, "upper_fraction": 1.0},
        },
        stages=[stage],
        evaluator=lambda *_: pytest.fail("no refinement required"),
    )
    assert unknown_count["minimum_proven"] is False
    assert unknown_count["proof_scope"]["unknown_count_candidate_ids"] == ["large"]

    shortlist = refine_candidates(
        [{"id": "small", "member_count": 1}, {"id": "large", "member_count": 2}],
        {
            "small": {"status": "fail", "lower_fraction": 0.0, "upper_fraction": 0.0, "member_count": 1},
            "large": {"status": "pass", "lower_fraction": 1.0, "upper_fraction": 1.0, "member_count": 2},
        },
        stages=[stage],
        proof_scope={"kind": "declared_design_family", "declared_by_count": {"1": 2, "2": 2}, "complete": False},
        evaluator=lambda *_: pytest.fail("no refinement required"),
    )
    assert shortlist["minimum_proven"] is False
    assert shortlist["untested_smaller_by_count"] == {"1": 1}

    malformed_scope = refine_candidates(
        [{"id": "only", "member_count": 1}],
        {"only": {"status": "pass", "lower_fraction": 1.0, "upper_fraction": 1.0, "member_count": 1}},
        stages=[stage],
        proof_scope={"declared_by_count": {"1": 0}, "complete": True},
        evaluator=lambda *_: pytest.fail("no refinement required"),
    )
    assert malformed_scope["proof_scope"]["valid"] is False
    assert malformed_scope["minimum_proven"] is False


def test_exact_target_is_pass_and_upper_bound_below_target_is_fail() -> None:
    stage = _stages()[0]
    values = {
        "equal": {"lower_fraction": 0.95, "upper_fraction": 0.95},
        "below": {"lower_fraction": 0.94, "upper_fraction": 0.949999},
    }
    result = refine_candidates(
        [{"id": "equal"}, {"id": "below"}],
        values,
        stages=[stage],
        evaluator=lambda *_: pytest.fail("no refinement required"),
    )
    assert result["scores"]["equal"]["status"] == "pass"
    assert result["scores"]["below"]["status"] == "fail"
    assert result["status"] == "complete"


def test_best_pass_ranking_uses_the_declared_target_fraction() -> None:
    stages = _stages()
    calls: list[str] = []

    def evaluate(candidate, stage):
        calls.append(candidate["id"])
        return {"lower_fraction": 0.96, "upper_fraction": 0.96, "member_count": candidate["member_count"]}

    result = refine_candidates(
        [{"id": "a", "member_count": 2}, {"id": "b", "member_count": 3}],
        {
            "a": {"lower_fraction": 0.96, "upper_fraction": 0.96, "member_count": 2},
            "b": {"status": "pass", "lower_fraction": 0.95, "upper_fraction": 0.95, "member_count": 3},
        },
        stages=stages,
        evaluator=evaluate,
        target_fraction=0.95,
    )
    assert calls == ["a"]
    assert result["scores"]["a"]["stage_id"] == "fine"
    assert result["scores"]["b"]["stage_id"] == "coarse"


def test_explicit_final_stage_stops_before_later_diagnostic_stages() -> None:
    coarse, fine = _stages()
    diagnostic = RefinementStage(
        stage_id="diagnostic",
        grid_order=6,
        cadence_s=5.0,
        duration_s=86400.0,
        epoch_jd_utc=2460000.5,
        propagator="OGP-SGP4",
        physics_model="catalog-v1",
        mode="stripmap",
    )
    calls: list[str] = []

    def evaluate(candidate, stage):
        calls.append(stage.stage_id)
        return {"lower_fraction": 1.0, "upper_fraction": 1.0}

    result = refine_candidates(
        [{"id": "a"}],
        {"a": {"lower_fraction": 0.0, "upper_fraction": 0.99}},
        stages=[coarse, fine, diagnostic],
        final_stage_id="fine",
        evaluator=evaluate,
    )
    assert calls == ["fine"]
    assert result["final_stage_id"] == "fine"
    assert result["scores"]["a"]["stage_id"] == "fine"


def test_stage_controls_are_finite_and_unique() -> None:
    stage = _stages()[0]
    with pytest.raises(RefinementError, match="positive"):
        RefinementStage(
            stage_id="bad",
            grid_order=1,
            cadence_s=0,
            duration_s=10,
            epoch_jd_utc=2460000.5,
            propagator="ONP",
            physics_model="two-body",
            mode="spotlight",
        )
    with pytest.raises(RefinementError, match="unique"):
        refine_candidates(
            ["a"],
            {"a": {"status": "fail"}},
            stages=[stage, stage],
            evaluator=lambda *_: {},
        )


def test_comparison_reports_pairwise_rank_reversal() -> None:
    baseline = {
        "final_stage_id": "coarse",
        "comparable": True,
        "scores": {
            "a": {"status": "pass", "lower_fraction": 0.98, "cost": 10, "count": 2},
            "b": {"status": "pass", "lower_fraction": 0.96, "cost": 10, "count": 2},
        },
    }
    refined = {
        "final_stage_id": "fine",
        "comparable": True,
        "scores": {
            "a": {"status": "pass", "lower_fraction": 0.95, "cost": 10, "count": 2},
            "b": {"status": "pass", "lower_fraction": 0.99, "cost": 10, "count": 2},
        },
    }
    result = compare_refinement_runs(baseline, refined)
    assert result["winner_changed"] is True
    assert result["rank_reversal_count"] == 1
    assert result["status"] == "changed"


def test_comparison_honors_a_caller_selected_score_field() -> None:
    baseline = {
        "target_fraction": 0.95,
        "scores": {
            "a": {"status": "pass", "lower_fraction": 0.98, "holdout_fraction": 0.70, "count": 2},
            "b": {"status": "pass", "lower_fraction": 0.96, "holdout_fraction": 0.80, "count": 2},
        },
    }
    refined = {
        "target_fraction": 0.95,
        "scores": {
            "a": {"status": "pass", "lower_fraction": 0.98, "holdout_fraction": 0.90, "count": 2},
            "b": {"status": "pass", "lower_fraction": 0.96, "holdout_fraction": 0.85, "count": 2},
        },
    }
    result = compare_refinement_runs(baseline, refined, score_field="holdout_fraction")
    assert result["score_field"] == "holdout_fraction"
    assert result["baseline_winner"] == "b"
    assert result["refined_winner"] == "a"
    assert result["winner_changed"] is True


def test_comparison_requires_a_common_candidate() -> None:
    with pytest.raises(RefinementError, match="no common"):
        compare_refinement_runs({"scores": {"a": {"status": "pass"}}}, {"scores": {"b": {"status": "pass"}}})
