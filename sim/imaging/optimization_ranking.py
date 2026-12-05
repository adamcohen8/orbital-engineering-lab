"""Deterministic service, cost, and revisit rankings over a declared finite family.

The scorer's ``area_ratio`` is an integer ``[lower, upper, total]`` triple.
When that triple is present on a candidate row it is the ordering authority for
service fractions.  The display fractions are IEEE-754 values and can collapse
two distinct weighted results to the same float; using them as a tie-breaker
would make a fixed-count maximum-coverage result depend on candidate ID.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction


def _service_fraction(row, numerator_index):
    """Return an exact service fraction when the score carries ``area_ratio``.

    ``area_ratio`` is optional for compatibility with older cached result
    packets.  In that case the stored display fraction is converted to its
    exact binary value, preserving the historical float ordering while making
    comparisons with exact rows well-defined.
    """

    ratio = row.get("area_ratio")
    if ratio is not None:
        if (
            not isinstance(ratio, (list, tuple))
            or len(ratio) != 3
            or any(isinstance(value, bool) or not isinstance(value, int) for value in ratio)
        ):
            raise ValueError("candidate area_ratio must be three integer values")
        lower, upper, total = (int(value) for value in ratio)
        if total <= 0 or lower < 0 or upper < lower or upper > total:
            raise ValueError("candidate area_ratio must satisfy 0 <= lower <= upper <= total")
        return Fraction((lower, upper)[numerator_index], total)
    value = row["lower_fraction"] if numerator_index == 0 else row["upper_fraction"]
    return Fraction.from_float(float(value))


def _lower_fraction(row):
    return _service_fraction(row, 0)


def _upper_fraction(row):
    return _service_fraction(row, 1)


def disposition(lower, upper, required):
    if lower >= required:
        return "pass"
    if upper < required:
        return "fail"
    return "unresolved"


def _tradeoff(row):
    gap = row["worst_gap_s"]
    return row["count"], row["cost"], -_lower_fraction(row), gap if gap is not None else float("inf")


def _dominates(left, right):
    a, b = _tradeoff(left), _tradeoff(right)
    return all(x <= y for x, y in zip(a, b)) and a != b


def _certainly_dominates(left, right):
    # A single verified completion caps a wait. Missing evidence could shorten
    # the right-hand wait all the way to zero unless a lower bound is available.
    if right.get("worst_gap_is_observed_side_bound"):
        right_gap = 0.0
    else:
        right_gap = right.get("worst_gap_s")
        # A missing gap with no observed-side bound could be arbitrarily good.
        # Use its best possible value rather than making an unsupported Pareto
        # claim for the left-hand candidate (and avoid ``None`` arithmetic).
        right_gap = 0.0 if right_gap is None else right_gap
    right_best = (right["count"], right["cost"], -_upper_fraction(right), right_gap)
    left_worst = _tradeoff(left)
    return all(x <= y for x, y in zip(left_worst, right_best)) and left_worst != right_best


def rank_candidates(rows, generated_by_count):
    """A minimum-count proof requires a pass and exclusion of every smaller fleet."""
    priority = {"pass": 0, "unresolved": 1, "fail": 2}
    ranked = sorted((dict(r) for r in rows), key=lambda r: (priority[r["status"]], *_tradeoff(r), r["id"]))
    for i, row in enumerate(ranked, start=1):
        row["rank"] = i
    best = next((r for r in ranked if r["status"] == "pass"), None)
    counts = Counter(row["count"] for row in ranked)
    missing = {int(n): total - counts[int(n)] for n, total in generated_by_count.items() if total > counts[int(n)]}
    smaller = [r for r in ranked if best is None or r["count"] < best["count"]]
    missing_smaller = {str(n): v for n, v in sorted(missing.items()) if best is None or n < best["count"]}
    proven = best is not None and not missing_smaller and all(r["status"] == "fail" for r in smaller)
    frontier = [r["id"] for r in ranked if not any(_dominates(other, r) for other in ranked)]
    per_size = []
    previous = None
    for n in sorted(counts):
        at_size = [r for r in ranked if r["count"] == n]
        strongest = min(at_size, key=lambda r: (-_lower_fraction(r), -_upper_fraction(r), r["cost"], r["id"]))
        strongest_lower = _lower_fraction(strongest)
        per_size_row = {
            "count": n,
            "best_service_design_id": strongest["id"],
            "lower_fraction": strongest["lower_fraction"],
            "upper_fraction": strongest["upper_fraction"],
            "change_in_verified_fraction_from_previous_size": float(strongest_lower - previous)
            if previous is not None
            else None,
        }
        # Keep exact score evidence available to fixed-count consumers.  This
        # is deliberately additive so older packets without area_ratio remain
        # byte-compatible apart from the ranking order where exact evidence is
        # supplied.
        if strongest.get("area_ratio") is not None:
            per_size_row["area_ratio"] = list(strongest["area_ratio"])
        per_size.append(per_size_row)
        previous = strongest_lower
    return {
        "candidates": ranked,
        "best_service_by_count": per_size,
        "frontier_basis": "evaluated_count_cost_verified_service_and_observed_side_revisit",
        "search_claim": (
            "minimum_within_declared_family"
            if proven
            else "no_passing_design_within_declared_family"
            if ranked and best is None and not missing and all(r["status"] == "fail" for r in ranked)
            else "best_evaluated"
        ),
        "pareto_design_ids": frontier,
        "possible_pareto_design_ids": [
            r["id"]
            for r in ranked
            if not any(other["id"] != r["id"] and _certainly_dominates(other, r) for other in ranked)
        ],
        "recommended_design_id": best["id"] if best else None,
        "best_evaluated_design_id": ranked[0]["id"] if ranked else None,
        "tied_design_ids": [
            r["id"] for r in ranked if best and r["status"] == "pass" and _tradeoff(r) == _tradeoff(best)
        ],
        "minimum_proven": proven,
        "minimum_count": best["count"] if proven else None,
        "best_passing_count": best["count"] if best else None,
        "excluded_entire_family": bool(ranked) and best is None and not missing and all(r["status"] == "fail" for r in ranked),
        "untested_by_count": {str(n): v for n, v in sorted(missing.items())},
        "untested_smaller_by_count": missing_smaller,
        "smaller_candidates": [
            {
                "id": r["id"],
                "count": r["count"],
                "status": r["status"],
                "lower_fraction": r["lower_fraction"],
                "upper_fraction": r["upper_fraction"],
            }
            for r in smaller
        ],
    }
