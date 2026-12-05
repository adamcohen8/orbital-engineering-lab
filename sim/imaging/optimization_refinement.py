"""Deterministic refinement and robustness checks for imaging optimization.

The optimizer may use a coarse spatial or temporal pass to decide which
designs deserve an authoritative evaluation.  This module owns that policy.
It deliberately does not extrapolate a coarse score.  A candidate that could
change feasibility, the minimum fleet size, or the Pareto frontier is sent to
the next declared stage and remains unresolved until that evaluation returns.

The evaluator supplied by the caller is expected to invoke the normal native
trajectory and imaging path.  It receives a candidate mapping and a
``RefinementStage`` and returns one normalized score mapping.  The module only
decides what to evaluate and checks that results are comparable.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from sim.imaging.optimization_score import status_for_area_ratio

REFINEMENT_CONTRACT = "oel.imaging.constellation-refinement.v1"


class RefinementError(ValueError):
    """Raised when refinement input or evidence cannot support comparison."""


def _text(value: Any, name: str) -> str:
    result = str(value or "").strip()
    if not result:
        raise RefinementError(f"{name} must be a non-empty string.")
    return result


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise RefinementError(f"{name} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RefinementError(f"{name} must be finite.") from exc
    if not math.isfinite(result):
        raise RefinementError(f"{name} must be finite.")
    return result


def _candidate_id(value: Any, name: str = "candidate") -> str:
    if isinstance(value, Mapping):
        for key in ("candidate_id", "design_id", "id"):
            if key in value:
                return _text(value[key], f"{name}.{key}")
    return _text(value, f"{name}_id")


def _json_digest(value: Any) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise RefinementError(f"value is not finite JSON: {exc}") from exc
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class RefinementStage:
    """One common authoritative evaluation contract.

    ``stage_id`` is part of the provenance and must change when any numerical
    discretization or physical assumption changes.  The remaining fields are
    intentionally descriptive, so the native evaluator can carry additional
    implementation controls in ``options``.
    """

    stage_id: str
    grid_order: int
    cadence_s: float
    duration_s: float
    epoch_jd_utc: float
    propagator: str
    physics_model: str
    mode: str
    options: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "stage_id", _text(self.stage_id, "stage_id"))
        grid = int(self.grid_order)
        if grid < 0:
            raise RefinementError("grid_order must be non-negative.")
        object.__setattr__(self, "grid_order", grid)
        for field in ("cadence_s", "duration_s", "epoch_jd_utc"):
            value = _finite(getattr(self, field), field)
            if field in {"cadence_s", "duration_s"} and value <= 0.0:
                raise RefinementError(f"{field} must be positive.")
            object.__setattr__(self, field, value)
        object.__setattr__(self, "propagator", _text(self.propagator, "propagator"))
        object.__setattr__(self, "physics_model", _text(self.physics_model, "physics_model"))
        object.__setattr__(self, "mode", _text(self.mode, "mode"))
        options = self.options if self.options is not None else {}
        if not isinstance(options, Mapping):
            raise RefinementError("stage options must be a mapping.")
        # Freeze the public representation and catch non-JSON controls early.
        normalized = json.loads(json.dumps(dict(options), sort_keys=True, allow_nan=False))
        object.__setattr__(self, "options", normalized)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> RefinementStage:
        if not isinstance(value, Mapping):
            raise RefinementError("refinement stages must be mappings or RefinementStage values.")
        required = {
            "stage_id",
            "grid_order",
            "cadence_s",
            "duration_s",
            "epoch_jd_utc",
            "propagator",
            "physics_model",
            "mode",
        }
        missing = sorted(required.difference(value))
        if missing:
            raise RefinementError(f"stage is missing required fields: {', '.join(missing)}.")
        return cls(**{key: value[key] for key in required} | {"options": value.get("options")})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def comparison_key(self) -> tuple[Any, ...]:
        return (
            self.grid_order,
            self.cadence_s,
            self.duration_s,
            self.epoch_jd_utc,
            self.propagator,
            self.physics_model,
            self.mode,
            _json_digest(self.options),
        )


def _stages(value: Sequence[RefinementStage | Mapping[str, Any]]) -> tuple[RefinementStage, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise RefinementError("stages must contain at least one stage.")
    result = tuple(item if isinstance(item, RefinementStage) else RefinementStage.from_mapping(item) for item in value)
    if len({stage.stage_id for stage in result}) != len(result):
        raise RefinementError("stage_id values must be unique.")
    return result


def _score_map(value: Mapping[str, Any], *, name: str = "scores") -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        raise RefinementError(f"{name} must be a mapping keyed by candidate ID.")
    result: dict[str, dict[str, Any]] = {}
    for raw_id, raw_score in value.items():
        candidate_id = _text(raw_id, "candidate id")
        if not isinstance(raw_score, Mapping):
            raise RefinementError(f"{name}[{candidate_id!r}] must be a mapping.")
        score = dict(raw_score)
        status = str(score.get("status", "")).strip().lower()
        if status and status not in {"pass", "fail", "unresolved", "unknown"}:
            raise RefinementError(f"{name}[{candidate_id!r}].status is invalid.")
        if "lower_fraction" in score:
            lower = _finite(score["lower_fraction"], f"{name}[{candidate_id!r}].lower_fraction")
            if not 0.0 <= lower <= 1.0:
                raise RefinementError("lower_fraction must lie in [0, 1].")
            score["lower_fraction"] = lower
        if "upper_fraction" in score:
            upper = _finite(score["upper_fraction"], f"{name}[{candidate_id!r}].upper_fraction")
            if not 0.0 <= upper <= 1.0:
                raise RefinementError("upper_fraction must lie in [0, 1].")
            score["upper_fraction"] = upper
        if "lower_fraction" in score and "upper_fraction" in score and score["upper_fraction"] < score["lower_fraction"]:
            raise RefinementError(f"{name}[{candidate_id!r}] has upper_fraction below lower_fraction.")
        result[candidate_id] = score
    return result


def _score_status(score: Mapping[str, Any], target_fraction: float) -> str:
    explicit = str(score.get("status", "")).strip().lower()
    if explicit in {"pass", "fail", "unresolved"}:
        return explicit
    if score.get("area_ratio") is not None:
        return status_for_area_ratio(score["area_ratio"], target_fraction)
    lower = score.get("lower_fraction")
    upper = score.get("upper_fraction")
    if lower is None or upper is None:
        return "unresolved"
    lower = float(lower)
    upper = float(upper)
    if lower >= target_fraction:
        return "pass"
    if upper < target_fraction:
        return "fail"
    return "unresolved"


def _candidate_records(candidates: Sequence[Mapping[str, Any] | str]) -> dict[str, Mapping[str, Any]]:
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise RefinementError("candidates must be a sequence.")
    result: dict[str, Mapping[str, Any]] = {}
    for item in candidates:
        candidate_id = _candidate_id(item)
        if candidate_id in result:
            raise RefinementError(f"duplicate candidate ID {candidate_id!r}.")
        result[candidate_id] = item if isinstance(item, Mapping) else {"candidate_id": candidate_id}
    if not result:
        raise RefinementError("candidates must contain at least one candidate.")
    return result


def _candidate_count(candidate: Mapping[str, Any], score: Mapping[str, Any]) -> int | None:
    """Return a declared fleet size for minimum-count proof checks."""

    for source in (candidate, score):
        for key in ("count", "member_count", "satellite_count"):
            if key not in source:
                continue
            value = source[key]
            if isinstance(value, bool):
                return None
            if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
                return None
            try:
                count = int(value)
            except (TypeError, ValueError, OverflowError):
                return None
            return count if count >= 0 else None
    return None


def _proof_scope(
    scope: Mapping[str, Any] | None,
    counts: Mapping[str, int | None],
) -> dict[str, Any]:
    """Normalize the declared family scope used by a minimum proof."""

    evaluated: Counter[int] = Counter(count for count in counts.values() if count is not None)
    unknown_ids = sorted(candidate_id for candidate_id, count in counts.items() if count is None)
    if scope is None:
        declared = {str(count): total for count, total in sorted(evaluated.items())}
        complete = not unknown_ids
        kind = "evaluated_candidates"
        valid = True
    else:
        raw = scope.get("declared_by_count", scope.get("generated_by_count"))
        declared = {}
        valid = isinstance(raw, Mapping) and bool(raw)
        if valid:
            for key, total in raw.items():
                try:
                    count = int(key)
                except (TypeError, ValueError, OverflowError):
                    valid = False
                    break
                if (
                    isinstance(key, bool) or str(count) != str(key) or count <= 0
                    or isinstance(total, bool) or not isinstance(total, int) or total < 0
                    or str(count) in declared
                ):
                    valid = False
                    break
                declared[str(count)] = total
        valid = valid and all(declared.get(str(n), -1) >= evaluated[n] for n in evaluated)
        complete = valid and not unknown_ids and all(evaluated[int(key)] == total for key, total in declared.items())
        kind = str(scope.get("kind", "declared_design_family"))
    untested = {
        key: total - evaluated.get(int(key), 0)
        for key, total in declared.items()
        if total > evaluated.get(int(key), 0)
    }
    return {
        "kind": kind,
        "declared_by_count": declared,
        "evaluated_by_count": {str(count): total for count, total in sorted(evaluated.items())},
        "complete": complete,
        "valid": valid,
        "untested_by_count": untested,
        "unknown_count_candidate_ids": unknown_ids,
    }


def _rank(scores: Mapping[str, Mapping[str, Any]], target_fraction: float = 1.0) -> list[str]:
    """Return deterministic score order, with larger service ranked first."""
    def key(item: tuple[str, Mapping[str, Any]]) -> tuple[Any, ...]:
        candidate_id, score = item
        status = _score_status(score, target_fraction)
        feasible = status == "pass"
        service = score.get("lower_fraction", float("-inf"))
        cost = score.get("cost", float("inf"))
        count = score.get("satellite_count", score.get("member_count", float("inf")))
        try:
            service = -float(service)
        except (TypeError, ValueError):
            service = float("inf")
        try:
            cost = float(cost)
        except (TypeError, ValueError):
            cost = float("inf")
        try:
            count = int(count) if math.isfinite(float(count)) else 2**63 - 1
        except (TypeError, ValueError):
            count = 2**63 - 1
        return (not feasible, service, count, cost, candidate_id)
    return [candidate_id for candidate_id, _ in sorted(scores.items(), key=key)]


def _requires_refinement(score: Mapping[str, Any], target_fraction: float, *, pareto: bool) -> tuple[bool, str]:
    status = _score_status(score, target_fraction)
    if status == "unresolved":
        return True, "feasibility interval straddles target or evidence is incomplete"
    if pareto and bool(score.get("pareto_possible", False)):
        return True, "coarse score can change Pareto membership"
    return False, "coarse result is decisive under declared bounds"


def refine_candidates(
    candidates: Sequence[Mapping[str, Any] | str],
    initial_scores: Mapping[str, Any],
    *,
    stages: Sequence[RefinementStage | Mapping[str, Any]],
    evaluator: Callable[[Mapping[str, Any], RefinementStage], Mapping[str, Any]],
    target_fraction: float = 0.95,
    refine_pareto: bool = True,
    final_stage_id: str | None = None,
    proof_scope: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Refine only candidates whose coarse result can change the decision.

    Every returned score carries its stage provenance.  A final decision is
    comparable only when all candidates considered in that decision have the
    same ``comparison_key``.  A candidate omitted by the evaluator remains
    ``unresolved`` and cannot be used to claim a proven minimum.
    """
    target = _finite(target_fraction, "target_fraction")
    if not 0.0 <= target <= 1.0:
        raise RefinementError("target_fraction must lie in [0, 1].")
    if not callable(evaluator):
        raise RefinementError("evaluator must be callable.")
    candidate_map = _candidate_records(candidates)
    scores = _score_map(initial_scores, name="initial_scores")
    unknown_ids = sorted(set(candidate_map).difference(scores))
    if unknown_ids:
        raise RefinementError(f"initial_scores is missing candidates: {', '.join(unknown_ids)}.")
    stage_list = _stages(stages)
    final_id = _text(final_stage_id, "final_stage_id") if final_stage_id is not None else stage_list[-1].stage_id
    stage_by_id = {stage.stage_id: stage for stage in stage_list}
    if final_id not in stage_by_id:
        raise RefinementError(f"final_stage_id {final_id!r} is not declared.")
    final_stage_index = next(index for index, stage in enumerate(stage_list) if stage.stage_id == final_id)
    history: list[dict[str, Any]] = []
    current_stage_index = 0
    # The first stage is the authoritative coarse contract.  Caller-provided
    # scores may carry a stage_id, but it cannot silently override this stage.
    current_stage = stage_list[0]
    for candidate_id in sorted(candidate_map):
        score = dict(scores[candidate_id])
        score.setdefault("status", _score_status(score, target))
        score.setdefault("stage_id", current_stage.stage_id)
        scores[candidate_id] = score
    while current_stage_index + 1 <= final_stage_index:
        next_stage = stage_list[current_stage_index + 1]
        ranked = _rank(scores, target)
        pass_ids = [candidate_id for candidate_id in ranked if _score_status(scores[candidate_id], target) == "pass"]
        # A candidate that is currently the best pass or has an unresolved
        # service bound is always eligible for refinement.  This preserves the
        # possibility that a minimum-count or Pareto decision changes.
        selected: list[tuple[str, str]] = []
        selected_ids: set[str] = set()
        for candidate_id in sorted(candidate_map):
            needed, reason = _requires_refinement(scores[candidate_id], target, pareto=refine_pareto)
            if needed:
                selected.append((candidate_id, reason))
                selected_ids.add(candidate_id)
        if pass_ids:
            best_pass = pass_ids[0]
            if best_pass not in selected_ids:
                selected.append((best_pass, "current best feasible design needs final verification"))
        # No candidate can change the answer at this stage.  Stop with a
        # complete coarse result rather than performing needless evaluations.
        if not selected:
            break
        selected.sort(key=lambda item: item[0])
        evaluated: list[str] = []
        for candidate_id, _reason in selected:
            raw = evaluator(candidate_map[candidate_id], next_stage)
            if not isinstance(raw, Mapping):
                raise RefinementError(f"evaluator result for {candidate_id!r} must be a mapping.")
            refined = dict(raw)
            refined["candidate_id"] = candidate_id
            refined["stage_id"] = next_stage.stage_id
            # A native evaluator may return status or bounds.  Recompute status
            # from the bounds whenever it did not provide a certified value.
            refined["status"] = _score_status(refined, target)
            if "comparison_key" not in refined:
                refined["comparison_key"] = list(next_stage.comparison_key)
            scores[candidate_id] = refined
            evaluated.append(candidate_id)
        history.append(
            {
                "from_stage_id": current_stage.stage_id,
                "to_stage_id": next_stage.stage_id,
                "candidate_ids": evaluated,
                "reasons": {candidate_id: reason for candidate_id, reason in selected},
            }
        )
        current_stage_index += 1
        current_stage = next_stage
    final_stage = current_stage
    final_scores = {candidate_id: dict(scores[candidate_id]) for candidate_id in sorted(scores)}
    # Fill a stable comparison key for scores supplied by a caller.  A score
    # with another stage remains explicit and cannot be ranked as a final score.
    for _candidate_id, score in final_scores.items():
        score.setdefault("stage_id", final_stage.stage_id)
        score.setdefault("comparison_key", list(stage_by_id.get(score["stage_id"], final_stage).comparison_key))
        score["status"] = _score_status(score, target)
    stage_keys = {tuple(score["comparison_key"]) for score in final_scores.values() if score.get("status") != "unresolved"}
    comparable = len(stage_keys) <= 1 and all(score.get("stage_id") == final_stage.stage_id for score in final_scores.values())
    statuses = {candidate_id: _score_status(score, target) for candidate_id, score in final_scores.items()}
    unresolved_ids = sorted(candidate_id for candidate_id, status in statuses.items() if status == "unresolved")
    pass_ids = sorted(candidate_id for candidate_id, status in statuses.items() if status == "pass")
    counts = {
        candidate_id: _candidate_count(candidate_map[candidate_id], final_scores[candidate_id])
        for candidate_id in final_scores
    }
    proof_scope = _proof_scope(proof_scope, counts)
    passing_counts = [counts[candidate_id] for candidate_id in pass_ids if counts[candidate_id] is not None]
    minimum_count = min(passing_counts) if passing_counts and len(passing_counts) == len(pass_ids) else None
    smaller_ids = [
        candidate_id
        for candidate_id, count in counts.items()
        if minimum_count is not None and count is not None and count < minimum_count
    ]
    untested_smaller = {
        key: value
        for key, value in proof_scope["untested_by_count"].items()
        if minimum_count is not None and int(key) < minimum_count
    }
    minimum_proven = (
        comparable
        and bool(pass_ids)
        and minimum_count is not None
        and proof_scope["valid"]
        and not proof_scope["unknown_count_candidate_ids"]
        and not untested_smaller
        and all(statuses[candidate_id] == "fail" for candidate_id in smaller_ids)
    )
    return {
        "contract": REFINEMENT_CONTRACT,
        "status": "complete" if comparable and not unresolved_ids else "unresolved",
        "comparable": comparable,
        "target_fraction": target,
        "initial_stage_id": stage_list[0].stage_id,
        "final_stage_id": final_stage.stage_id,
        "stages": [stage.to_dict() for stage in stage_list],
        "scores": final_scores,
        "pass_candidate_ids": pass_ids,
        "unresolved_candidate_ids": unresolved_ids,
        "refinement_history": history,
        "minimum_proven": minimum_proven,
        "minimum_count": minimum_count if minimum_proven else None,
        "smaller_candidate_ids": sorted(smaller_ids),
        "proof_scope": proof_scope,
        "untested_smaller_by_count": untested_smaller,
        "result_semantic_sha256": _json_digest(
            {
                "scores": final_scores,
                "history": history,
                "final_stage_id": final_stage.stage_id,
                "minimum_proven": minimum_proven,
                "minimum_count": minimum_count if minimum_proven else None,
                "smaller_candidate_ids": sorted(smaller_ids),
                "proof_scope": proof_scope,
                "untested_smaller_by_count": untested_smaller,
            }
        ),
    }


def compare_refinement_runs(
    baseline: Mapping[str, Any],
    refined: Mapping[str, Any],
    *,
    score_field: str = "lower_fraction",
) -> dict[str, Any]:
    """Compare independent coarse/fine runs and report rank reversals.

    The comparison is diagnostic.  A changed winner is reported even if one
    run is unresolved, and no global optimum claim is synthesized.
    """
    if not isinstance(baseline, Mapping) or not isinstance(refined, Mapping):
        raise RefinementError("baseline and refined runs must be mappings.")
    score_field = _text(score_field, "score_field")
    left = _score_map(baseline.get("scores", baseline), name="baseline scores")
    right = _score_map(refined.get("scores", refined), name="refined scores")
    common = sorted(set(left).intersection(right))
    if not common:
        raise RefinementError("runs have no common candidates.")
    def order(scores: Mapping[str, Mapping[str, Any]], run: Mapping[str, Any]) -> list[str]:
        # Keep the optimizer's production ordering as the single source of
        # truth.  This diagnostic deliberately does not invent a second tie
        # breaker that could disagree with ``rank_candidates``.
        from .optimization_ranking import rank_candidates

        target = _finite(run.get("target_fraction", 0.95), "target_fraction")
        rows: list[dict[str, Any]] = []
        generated: dict[int, int] = {}
        for candidate_id in common:
            score = scores[candidate_id]
            if score_field not in score and score_field != "lower_fraction":
                raise RefinementError(f"score for {candidate_id!r} is missing {score_field!r}.")
            count_raw = score.get("count", score.get("member_count", score.get("satellite_count", 2**31 - 1)))
            try:
                count = int(count_raw)
            except (TypeError, ValueError, OverflowError):
                count = 2**31 - 1
            selected = _finite(score.get(score_field, 0.0), f"{score_field} score for {candidate_id!r}")
            if score_field == "lower_fraction":
                lower = float(score.get("lower_fraction", 0.0))
                upper = float(score.get("upper_fraction", lower))
                status = _score_status(score, target)
            else:
                # A holdout or caller-defined metric is a diagnostic ranking
                # axis, not the production exact-area fraction.  Remove an
                # unrelated area_ratio so rank_candidates cannot override the
                # requested field with the normal service metric.
                lower = selected
                upper = selected
                status = _score_status({"lower_fraction": lower, "upper_fraction": upper}, target)
            row = dict(score)
            if score_field != "lower_fraction":
                row.pop("area_ratio", None)
            row.update({
                "id": candidate_id,
                "count": count,
                "cost": float(score.get("cost", float("inf"))),
                "lower_fraction": lower,
                "upper_fraction": upper,
                "worst_gap_s": score.get("worst_gap_s", score.get("maximum_gap_s")),
                "status": status,
            })
            rows.append(row)
            generated[count] = generated.get(count, 0) + 1
        ranked = rank_candidates(rows, generated)
        return [str(row["id"]) for row in ranked["candidates"]]
    left_order = order(left, baseline)
    right_order = order(right, refined)
    left_rank = {candidate_id: rank for rank, candidate_id in enumerate(left_order)}
    right_rank = {candidate_id: rank for rank, candidate_id in enumerate(right_order)}
    reversals: list[dict[str, Any]] = []
    for index, first in enumerate(common):
        for second in common[index + 1 :]:
            before = left_rank[first] - left_rank[second]
            after = right_rank[first] - right_rank[second]
            if before * after < 0:
                reversals.append({"first": first, "second": second, "baseline_order": [first, second] if before < 0 else [second, first], "refined_order": [first, second] if after < 0 else [second, first]})
    baseline_winner = left_order[0] if left_order else None
    refined_winner = right_order[0] if right_order else None
    # Different stages or a holdout are useful for diagnostics, but cannot
    # support a proof that one design dominates another.
    baseline_keys = {tuple(item.get("comparison_key", ())) for item in left.values()}
    refined_keys = {tuple(item.get("comparison_key", ())) for item in right.values()}
    comparable = bool(baseline.get("comparable", True)) and bool(refined.get("comparable", True))
    if baseline_keys and refined_keys and baseline_keys != refined_keys:
        comparable = False
    return {
        "contract": REFINEMENT_CONTRACT,
        "common_candidate_ids": common,
        "baseline_stage_id": baseline.get("final_stage_id"),
        "refined_stage_id": refined.get("final_stage_id"),
        "baseline_order": left_order,
        "refined_order": right_order,
        "baseline_winner": baseline_winner,
        "refined_winner": refined_winner,
        "winner_changed": baseline_winner != refined_winner,
        "rank_reversals": reversals,
        "rank_reversal_count": len(reversals),
        "baseline_comparable": bool(baseline.get("comparable", True)),
        "refined_comparable": bool(refined.get("comparable", True)),
        "comparable": comparable,
        "proof_status": "verified" if comparable else "unresolved",
        "status": "changed" if reversals or baseline_winner != refined_winner else "stable",
        "score_field": score_field,
    }


__all__ = [
    "REFINEMENT_CONTRACT",
    "RefinementError",
    "RefinementStage",
    "compare_refinement_runs",
    "refine_candidates",
]
