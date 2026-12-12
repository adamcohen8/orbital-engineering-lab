from __future__ import annotations

import json

import pytest

from sim.imaging.quality_intervals import _within, reduce_quality_intervals


def q(start, end, identifier):
    return {"start_s": start, "end_s": end, "evidence": {"candidate_id": identifier}}


def u(start, end, reason):
    return {"start_s": start, "end_s": end, "reason": reason}


def test_gap_lookup_uses_precomputed_starts_without_scanning() -> None:
    class IndexedStarts(list):
        def __iter__(self):
            pytest.fail("gap lookup should bisect the existing starts index")

    items = [u(2 * i, 2 * i + 1, "history_gap") for i in range(32)]
    starts = IndexedStarts(item["start_s"] for item in items)
    for left, right in ((0, 1), (1, 2), (3, 8), (6.5, 7.5), (62, 66), (64, 66)):
        expected = [item for item in items if item["start_s"] < right and item["end_s"] > left]
        assert _within(items, left, right, starts) == expected


def test_merges_overlapping_qualifying_intervals_and_finds_bounding_gap() -> None:
    result = reduce_quality_intervals(
        [q(10, 20, "a"), q(18, 25, "b"), q(60, 70, "c")],
        [],
        0,
        100,
    )

    assert [(row["start_s"], row["end_s"]) for row in result["qualifying_intervals"]] == [(10.0, 25.0), (60.0, 70.0)]
    assert result["gaps"][0]["start_s"] == 25.0
    assert result["gaps"][0]["end_s"] == 60.0
    assert result["gaps"][0]["duration_s"] == 35.0
    assert result["gaps"][0]["before"]["end_witness"]["candidate_id"] == "b"
    assert result["gaps"][0]["after"]["start_witness"]["candidate_id"] == "c"
    assert result["longest_verified_gap"]["duration_s"] == 35.0
    assert result["maximum_gap"] == result["longest_verified_gap"]


def test_boundary_gaps_are_censored_and_excluded_by_default() -> None:
    result = reduce_quality_intervals([q(10, 20, "a"), q(60, 70, "b")], [], 0, 100)
    assert result["boundary_gaps"]["leading"]["start_censored"] is True
    assert result["boundary_gaps"]["trailing"]["end_censored"] is True
    assert result["boundary_gaps"]["leading"]["duration_s"] == 10.0
    assert result["boundary_gaps"]["trailing"]["duration_s"] == 30.0
    assert result["longest_verified_gap"]["duration_s"] == 40.0

    included = reduce_quality_intervals([q(10, 20, "a"), q(60, 70, "b")], [], 0, 100, include_end_gaps=True)
    assert included["longest_verified_gap"]["duration_s"] == 40.0
    assert included["maximum_gap"]["duration_s"] == 40.0


def test_unknown_span_never_bridges_qualifying_intervals() -> None:
    result = reduce_quality_intervals(
        [q(10, 25, "a"), q(60, 70, "b")],
        [u(35, 45, "history_gap")],
        0,
        100,
    )
    gap = result["gaps"][0]
    assert gap["disposition"] == "unresolved"
    assert gap["duration_s"] == 35.0
    assert [(item["start_s"], item["end_s"]) for item in gap["known_nonqualifying_intervals"]] == [
        (25.0, 35.0),
        (45.0, 60.0),
    ]
    assert result["maximum_gap"] is None
    assert result["largest_unresolved_gap"]["unknown_intervals"][0]["reasons"] == ["history_gap"]


def test_qualifying_evidence_wins_over_an_overlapping_alternative_unknown() -> None:
    result = reduce_quality_intervals([q(-5, 20, "pass")], [u(5, 10, "missing_snr")], 0, 20)
    assert [(item["start_s"], item["end_s"]) for item in result["qualifying_intervals"]] == [(0.0, 20.0)]
    assert result["unknown_intervals"] == []
    assert result["qualifying_intervals"][0]["start_censored"] is True
    assert json.loads(json.dumps(result, sort_keys=True))["status"] == "continuous_coverage"


def test_no_look_is_distinct_from_unknown_and_continuous_coverage() -> None:
    none = reduce_quality_intervals([], [], 0, 100)
    assert none["status"] == "no_qualifying_look"
    assert none["maximum_gap"] is None
    included_none = reduce_quality_intervals([], [], 0, 100, include_end_gaps=True)
    assert included_none["status"] == "no_qualifying_look"
    assert included_none["longest_verified_gap"] is None
    assert included_none["maximum_gap"] is None
    assert none["known_nonqualifying_intervals"][0]["duration_s"] == 100.0

    uncertain = reduce_quality_intervals([], [u(20, 30, "search_truncated")], 0, 100, include_end_gaps=True)
    assert uncertain["status"] == "undetermined"
    assert uncertain["largest_unresolved_gap"]["duration_s"] == 100.0

    continuous = reduce_quality_intervals([q(0, 40, "a"), q(40, 100, "b")], [], 0, 100)
    assert continuous["status"] == "continuous_coverage"
    assert continuous["gaps"] == []
    assert continuous["maximum_gap"] is None


def test_smaller_unresolved_gap_does_not_hide_a_proven_larger_gap() -> None:
    result = reduce_quality_intervals(
        [q(0, 10, "a"), q(30, 40, "b"), q(80, 90, "c")],
        [u(15, 16, "search_truncated")],
        0,
        90,
    )
    assert result["gaps"][0]["disposition"] == "unresolved"
    assert result["gaps"][0]["duration_s"] == 20.0
    assert result["gaps"][1]["disposition"] == "verified"
    assert result["gaps"][1]["duration_s"] == 40.0
    assert result["largest_unresolved_gap"]["duration_s"] == 20.0
    assert result["maximum_gap"]["duration_s"] == 40.0
    assert result["status"] == "complete"


def test_touching_intervals_merge_and_ties_choose_earliest_gap() -> None:
    result = reduce_quality_intervals(
        [q(0, 10, "a"), q(10, 20, "b"), q(30, 40, "c"), q(50, 60, "d")],
        [],
        0,
        60,
    )
    assert [(row["start_s"], row["end_s"]) for row in result["qualifying_intervals"]] == [
        (0.0, 20.0),
        (30.0, 40.0),
        (50.0, 60.0),
    ]
    assert result["gaps"][0]["duration_s"] == result["gaps"][1]["duration_s"] == 10.0
    assert result["maximum_gap"]["start_s"] == 20.0


def test_boundary_unknown_is_considered_for_maximum_but_not_reported_as_end_gap() -> None:
    result = reduce_quality_intervals(
        [q(50, 60, "a"), q(90, 100, "b")],
        [u(0, 50, "history_gap")],
        0,
        100,
        include_end_gaps=False,
    )
    assert result["boundary_gaps"]["leading"]["disposition"] == "unresolved"
    assert result["gaps"][0]["duration_s"] == 30.0
    assert result["longest_verified_gap"]["duration_s"] == 30.0
    assert result["largest_unresolved_gap"]["duration_s"] == 50.0
    assert result["maximum_gap"] is None
    assert result["status"] == "undetermined"


def test_unknown_touching_looks_stays_an_unresolved_gap_and_tiny_gaps_are_real() -> None:
    touching = reduce_quality_intervals(
        [q(0, 10, "a"), q(20, 30, "b")],
        [u(10, 20, "unsearched")],
        0,
        30,
    )
    assert [(item["start_s"], item["end_s"]) for item in touching["qualifying_intervals"]] == [
        (0.0, 10.0),
        (20.0, 30.0),
    ]
    assert touching["gaps"][0]["disposition"] == "unresolved"

    tiny = reduce_quality_intervals(
        [q(0.0, 1.0, "a"), q(1.0 + 1.0e-15, 2.0, "b")],
        [],
        0.0,
        2.0,
    )
    assert tiny["gaps"][0]["duration_s"] == pytest.approx((1.0 + 1.0e-15) - 1.0)


def test_invalid_span_and_invalid_window_fail() -> None:
    with pytest.raises(ValueError, match="end_s must be greater"):
        reduce_quality_intervals([], [], 2, 2)
    with pytest.raises(ValueError, match="end_s must be greater"):
        reduce_quality_intervals([q(1, 1, "bad")], [], 0, 2)
