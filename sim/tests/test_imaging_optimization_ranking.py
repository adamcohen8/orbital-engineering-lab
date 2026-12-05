from __future__ import annotations

import pytest

from sim.imaging.optimization_ranking import rank_candidates


def _row(design_id: str, *, lower: int, total: int, gap: float = 100.0) -> dict[str, object]:
    return {
        "id": design_id,
        "count": 5,
        "cost": 5.0,
        "status": "pass",
        # These two values intentionally collide at float precision in the
        # exact-area test below.  Production rows should carry area_ratio too.
        "lower_fraction": lower / total,
        "upper_fraction": 1.0,
        "area_ratio": [lower, total, total],
        "worst_gap_s": gap,
    }


def test_fixed_count_ranking_uses_exact_area_ratio_before_design_id() -> None:
    total = 2**55
    lower_a = 2**54
    lower_b = lower_a + 1
    assert float(lower_a / total) == float(lower_b / total)

    result = rank_candidates(
        [_row("lower", lower=lower_a, total=total), _row("higher", lower=lower_b, total=total)],
        {"5": 2},
    )

    assert [row["id"] for row in result["candidates"]] == ["higher", "lower"]
    assert result["recommended_design_id"] == "higher"
    assert result["best_service_by_count"][0]["best_service_design_id"] == "higher"
    assert result["best_service_by_count"][0]["area_ratio"] == [lower_b, total, total]
    assert result["tied_design_ids"] == ["higher"]


def test_missing_gap_is_not_treated_as_a_verified_zero_for_possible_pareto() -> None:
    left = _row("known", lower=3, total=4, gap=10.0)
    right = _row("unknown", lower=3, total=4, gap=0.0)
    left["worst_gap_s"] = None
    left["worst_gap_is_observed_side_bound"] = False
    right["worst_gap_s"] = None
    right["worst_gap_is_observed_side_bound"] = False

    result = rank_candidates([left, right], {"5": 2})

    # The malformed/incomplete revisit values must not make either design look
    # like a verified zero-gap design or crash conservative Pareto analysis.
    assert set(result["possible_pareto_design_ids"]) == {"known", "unknown"}


def test_malformed_area_ratio_is_rejected() -> None:
    row = _row("bad", lower=1, total=2)
    row["area_ratio"] = [1, 3, 2]
    with pytest.raises(ValueError, match="area_ratio"):
        rank_candidates([row], {"5": 1})


def test_empty_evaluation_is_not_reported_as_excluding_the_family() -> None:
    result = rank_candidates([], {})
    assert result["search_claim"] == "best_evaluated"
    assert result["excluded_entire_family"] is False
