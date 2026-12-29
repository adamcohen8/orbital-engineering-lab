"""Stage plans for native constellation figure-of-merit refinement.

This is the small orchestration boundary between an optimization problem and
the native propagation/quality evaluator.  A stage describes concrete inputs,
not merely a label.  It may point at immutable member quality products or
carry per-candidate propagation overrides used by the ONP/OGP preparation
path.  The objective is anchored once for the whole study, so a finer grid
cannot accidentally become a different service requirement.

``run_refinement`` intentionally accepts an evaluator callback.  The callback
is where a caller invokes :func:`sim.imaging.optimization_propagation.prepare_members`
and :func:`sim.imaging.optimization_score.score_fleet`.  This keeps the stage
contract usable by both native execution paths and by an offline replay of
completed products while retaining one deterministic refinement policy.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .optimization_refinement import (
    REFINEMENT_CONTRACT,
    RefinementError,
    RefinementStage,
    compare_refinement_runs,
    refine_candidates,
)

STAGES_CONTRACT = "oel.imaging.constellation-optimization-stages.v1"
_EPS = 1.0e-12


class OptimizationStagesError(RefinementError):
    """Raised when stage inputs cannot support an authoritative comparison."""


def _json(value: Any, name: str = "value") -> Any:
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise OptimizationStagesError(f"{name} must be finite JSON: {exc}") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _source_digest(value: Any, base_dir: Path) -> Any:
    """Bind product inputs to bytes so a changed file cannot hit an old stage cache."""
    if isinstance(value, Mapping):
        return {str(key): _source_digest(item, base_dir) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_source_digest(item, base_dir) for item in value]
    if not isinstance(value, (str, os.PathLike)):
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    try:
        path = path.resolve()
    except OSError:
        return str(value)
    if path.is_file() and not path.is_symlink():
        try:
            return {"path": str(value), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        except OSError as exc:
            raise OptimizationStagesError(f"Unable to fingerprint stage input {path}") from exc
    if path.is_dir() and not path.is_symlink():
        records = []
        try:
            for child in sorted(path.rglob("*")):
                if child.is_file() and not child.is_symlink():
                    records.append({"name": str(child.relative_to(path)), "sha256": hashlib.sha256(child.read_bytes()).hexdigest(), "bytes": child.stat().st_size})
        except OSError as exc:
            raise OptimizationStagesError(f"Unable to fingerprint stage input directory {path}") from exc
        return {"path": str(value), "files": records}
    return {"path": str(value), "missing": True}


def _text(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise OptimizationStagesError(f"{name} must be a non-empty string.")
    return text


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise OptimizationStagesError(f"{name} must be finite.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OptimizationStagesError(f"{name} must be finite.") from exc
    if not math.isfinite(number):
        raise OptimizationStagesError(f"{name} must be finite.")
    return number


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise OptimizationStagesError(f"{name} must be a mapping.")
    return value


def _candidate_id(value: Any, name: str = "candidate") -> str:
    if isinstance(value, Mapping):
        for key in ("id", "design_id", "candidate_id"):
            if key in value:
                return _text(value[key], f"{name}.{key}")
    return _text(value, f"{name}_id")


def _extract_candidates(initial_summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = initial_summary.get("candidates", initial_summary.get("designs"))
    if raw is None:
        scores = initial_summary.get("scores")
        if isinstance(scores, Mapping):
            raw = [{"id": candidate_id} for candidate_id in scores]
    if isinstance(raw, Mapping) or isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise OptimizationStagesError("initial_summary.candidates must be an array.")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        candidate_id = _candidate_id(item, f"candidates[{index}]")
        if candidate_id in seen:
            raise OptimizationStagesError(f"duplicate candidate {candidate_id!r}.")
        seen.add(candidate_id)
        result.append(dict(item) if isinstance(item, Mapping) else {"id": candidate_id})
    if not result:
        raise OptimizationStagesError("initial_summary.candidates must not be empty.")
    return sorted(result, key=lambda item: _candidate_id(item))


def _extract_scores(initial_summary: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    raw = initial_summary.get("scores")
    if raw is None:
        raw_rows = initial_summary.get("candidates")
        if isinstance(raw_rows, Sequence) and not isinstance(raw_rows, (str, bytes)):
            raw = {_candidate_id(item): item for item in raw_rows if isinstance(item, Mapping)}
    if not isinstance(raw, Mapping):
        raise OptimizationStagesError("initial_summary.scores must be a mapping or candidate rows must carry scores.")
    result: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        candidate_id = _candidate_id(candidate)
        item = raw.get(candidate_id)
        if item is None:
            raise OptimizationStagesError(f"initial_summary.scores is missing {candidate_id!r}.")
        if not isinstance(item, Mapping):
            raise OptimizationStagesError(f"initial_summary.scores[{candidate_id!r}] must be a mapping.")
        result[candidate_id] = _json(dict(item), f"score {candidate_id}")
    return result


def _objective(problem: Mapping[str, Any], initial_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize the objective fields that every stage must preserve."""
    sources: list[Mapping[str, Any]] = []
    for source in (problem.get("objective"), problem.get("coverage"), problem.get("service"), initial_summary.get("objective")):
        if isinstance(source, Mapping):
            sources.append(source)
    objective: dict[str, Any] = {}
    for source in sources:
        objective.update(_json(dict(source), "objective"))
    # These names are aliases used by the fleet scorer and problem schemas.
    if "target_fraction" not in objective:
        for source in sources:
            if "required_fraction" in source:
                objective["target_fraction"] = source["required_fraction"]
                break
    objective.setdefault("target_fraction", initial_summary.get("target_fraction", 0.95))
    objective["target_fraction"] = _finite(objective["target_fraction"], "objective.target_fraction")
    if not 0.0 <= objective["target_fraction"] <= 1.0:
        raise OptimizationStagesError("objective.target_fraction must lie in [0, 1].")
    if "window_s" not in objective:
        for key in ("window_duration_s", "rolling_window_s"):
            if key in objective:
                objective["window_s"] = objective[key]
                break
    if "window_s" in objective:
        objective["window_s"] = _finite(objective["window_s"], "objective.window_s")
        if objective["window_s"] <= 0.0:
            raise OptimizationStagesError("objective.window_s must be positive.")
    objective.setdefault("selector", "same_cells")
    objective["selector"] = _text(objective["selector"], "objective.selector").lower()
    if objective["selector"] not in {"same_cells", "every_window"}:
        raise OptimizationStagesError("objective.selector must be same_cells or every_window.")
    objective.setdefault("time_semantics", "completion")
    objective["time_semantics"] = _text(objective["time_semantics"], "objective.time_semantics").lower()
    objective.setdefault("area_denominator", "declared_grid")
    for source in sources:
        if "semantics" in source and "semantics" not in objective:
            objective["semantics"] = source["semantics"]
            break
    # A declared grid/region and a gate are part of the anchored objective.
    for key in ("grid", "region", "quality_gate", "thresholds", "mode", "metric_convention"):
        if key in problem and key not in objective:
            objective[key] = _json(problem[key], f"objective.{key}")
    return objective


def _stage_input(value: Any, name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return _json(dict(value), name)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return _json(list(value), name)
    return _text(value, name)


def _stage_mapping(raw: Mapping[str, Any], *, problem: Mapping[str, Any], objective: Mapping[str, Any], index: int) -> tuple[RefinementStage, dict[str, Any]]:
    item = dict(_mapping(raw, f"refinement.stages[{index}]"))
    stage_id = _text(item.get("stage_id", item.get("id")), f"refinement.stages[{index}].stage_id")
    propagation = problem.get("propagation", problem.get("public_evaluation", {}))
    propagation = propagation if isinstance(propagation, Mapping) else {}
    raw_overrides = item.get("propagation_overrides", item.get("propagation", {}))
    if not isinstance(raw_overrides, Mapping):
        raw_overrides = {}
    epoch_override = raw_overrides.get("initial_jd_utc", raw_overrides.get("epoch_jd_utc"))
    if epoch_override is None and isinstance(raw_overrides.get("settings"), Mapping):
        epoch_override = raw_overrides["settings"].get("initial_jd_utc", raw_overrides["settings"].get("epoch_jd_utc"))
    raw_trajectory = item.get("trajectory_overrides", {})
    if epoch_override is None and isinstance(raw_trajectory, Mapping):
        propagation_override = raw_trajectory.get("propagation")
        if isinstance(propagation_override, Mapping):
            epoch_override = propagation_override.get("initial_jd_utc", propagation_override.get("epoch_jd_utc"))
        if epoch_override is None:
            epoch_override = raw_trajectory.get("initial_jd_utc", raw_trajectory.get("epoch_jd_utc"))
    declared_epoch = item.get("epoch_jd_utc", objective.get("epoch_jd_utc", propagation.get("initial_jd_utc", 2451545.0)))
    if epoch_override is not None:
        if "epoch_jd_utc" in item and abs(float(declared_epoch) - float(epoch_override)) > 1.0e-10:
            raise OptimizationStagesError(f"stage {stage_id!r} epoch_jd_utc disagrees with propagation initial_jd_utc override")
        declared_epoch = epoch_override
    defaults = {
        "grid_order": item.get("grid_order", item.get("order", objective.get("grid_order", 0))),
        "cadence_s": item.get("cadence_s", item.get("sample_step_s", objective.get("cadence_s", 1.0))),
        "duration_s": item.get("duration_s", objective.get("duration_s", propagation.get("duration_s", 1.0))),
        "epoch_jd_utc": declared_epoch,
        "propagator": item.get("propagator", propagation.get("mode", propagation.get("family", "onp"))),
        "physics_model": item.get("physics_model", propagation.get("physics_model", "declared")),
        "mode": item.get("mode", objective.get("mode", "eo")),
    }
    stage = RefinementStage(stage_id=stage_id, **defaults, options=item.get("options", {}))
    stage_objective = item.get("objective", objective)
    stage_objective = _json(dict(_mapping(stage_objective, f"stage {stage_id}.objective")), f"stage {stage_id}.objective")
    # Stage objectives are complete overlays.  Missing fields inherit the
    # anchored problem objective, but a supplied value must match exactly.
    anchored = dict(objective)
    anchored.update(stage_objective)
    if _digest({key: anchored.get(key) for key in sorted(objective)}) != _digest({key: objective.get(key) for key in sorted(objective)}):
        raise OptimizationStagesError(f"stage {stage_id!r} changes the anchored objective.")
    plan = {
        **stage.to_dict(),
        "objective": dict(objective),
        "objective_sha256": _digest(objective),
        "member_products": _stage_input(item.get("member_products", item.get("products")), f"stage {stage_id}.member_products"),
        "propagation_overrides": _stage_input(item.get("propagation_overrides", item.get("propagation")), f"stage {stage_id}.propagation_overrides"),
        "trajectory_overrides": _stage_input(item.get("trajectory_overrides"), f"stage {stage_id}.trajectory_overrides"),
        "raw_stage": _json(item, f"stage {stage_id}"),
    }
    # Keep concrete inputs in the comparison identity.  A product path or an
    # orbit override changing beneath the same stage_id invalidates the cache.
    plan["input_sha256"] = _digest({key: plan[key] for key in ("objective_sha256", "member_products", "propagation_overrides", "trajectory_overrides", "raw_stage")})
    return stage, plan


def _plans(problem: Mapping[str, Any], initial_summary: Mapping[str, Any]) -> tuple[dict[str, Any], list[RefinementStage], list[dict[str, Any]], Mapping[str, Any] | None]:
    refinement = problem.get("refinement")
    if not isinstance(refinement, Mapping):
        raise OptimizationStagesError("problem.refinement must be a mapping.")
    raw_stages = refinement.get("stages")
    if isinstance(raw_stages, (str, bytes)) or not isinstance(raw_stages, Sequence) or not raw_stages:
        raise OptimizationStagesError("problem.refinement.stages must be a non-empty array.")
    objective = _objective(problem, initial_summary)
    stage_objects: list[RefinementStage] = []
    plans: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_stages):
        stage, plan = _stage_mapping(_mapping(raw, f"refinement.stages[{index}]"), problem=problem, objective=objective, index=index)
        if stage.stage_id in {item.stage_id for item in stage_objects}:
            raise OptimizationStagesError(f"duplicate refinement stage_id {stage.stage_id!r}.")
        stage_objects.append(stage)
        plans.append(plan)
    holdout = refinement.get("holdout")
    if holdout is not None and not isinstance(holdout, Mapping):
        raise OptimizationStagesError("refinement.holdout must be a mapping.")
    return objective, stage_objects, plans, holdout


def validate_refinement(problem: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a problem's optional refinement section.

    Validation is intentionally side-effect free.  It checks stage identity,
    anchored objective fields, and concrete input shape, but does not execute
    a trajectory or open a product.  Native execution is performed by
    :func:`run_refinement` through the caller's evaluator.
    """
    if not isinstance(problem, Mapping):
        raise OptimizationStagesError("problem must be a mapping.")
    objective, stages, plans, holdout = _plans(problem, {})
    return {
        "contract": STAGES_CONTRACT,
        "objective": objective,
        "objective_sha256": _digest(objective),
        "stages": plans,
        "holdout": _json(dict(holdout), "refinement.holdout") if holdout is not None else None,
    }


def _candidate_stage_plan(plan: Mapping[str, Any], candidate: Mapping[str, Any], *, base_dir: Path, cache_dir: Path, holdout: bool = False) -> dict[str, Any]:
    candidate_id = _candidate_id(candidate)
    result = dict(plan)
    for key in ("member_products", "propagation_overrides", "trajectory_overrides"):
        value = result.get(key)
        if isinstance(value, Mapping) and candidate_id in value:
            value = value[candidate_id]
        elif isinstance(value, Mapping) and "default" in value:
            value = value["default"]
        result[key] = _json(value, f"{plan['stage_id']}.{key}") if value is not None else None
    # Candidate-defined references are allowed as a stage input, which is
    # useful for fixed catalogs and never changes the optimization meaning.
    for key in ("member_products", "propagation_overrides", "trajectory_overrides"):
        if key in candidate and result.get(key) is None:
            result[key] = _json(candidate[key], f"candidate {candidate_id}.{key}")
    result.update({"candidate_id": candidate_id, "base_dir": str(base_dir), "cache_dir": str(cache_dir), "holdout": holdout})
    result["member_products_sha256"] = _digest(_source_digest(result.get("member_products"), base_dir))
    result["candidate_input_sha256"] = _digest({
        "candidate": candidate,
        **{key: result.get(key) for key in (
            "stage_id", "input_sha256", "candidate_id", "propagation_overrides", "trajectory_overrides",
            "objective_sha256", "holdout", "member_products_sha256", "parent_input_sha256",
        )},
    })
    return result


def _invoke(evaluate_stage: Callable[..., Mapping[str, Any]], candidate: Mapping[str, Any], plan: Mapping[str, Any], context: Mapping[str, Any]) -> Mapping[str, Any]:
    try:
        signature = inspect.signature(evaluate_stage)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        positional = [parameter for parameter in signature.parameters.values() if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)]
        has_varargs = any(parameter.kind == parameter.VAR_POSITIONAL for parameter in signature.parameters.values())
        if not has_varargs:
            if len(positional) <= 2:
                result = evaluate_stage(candidate, plan)
            else:
                result = evaluate_stage(candidate, plan, context)
        else:
            result = evaluate_stage(candidate, plan, context)
    else:
        result = evaluate_stage(candidate, plan, context)
    if not isinstance(result, Mapping):
        raise OptimizationStagesError(f"evaluator result for {_candidate_id(candidate)!r} must be a mapping.")
    return dict(result)


def _cache_eval(evaluate_stage: Callable[..., Mapping[str, Any]], candidate: Mapping[str, Any], plan: Mapping[str, Any], context: Mapping[str, Any], cache_root: Path) -> dict[str, Any]:
    cache_root.mkdir(parents=True, exist_ok=True)
    key = str(plan["candidate_input_sha256"])
    cache_file = cache_root / f"{key}.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise OptimizationStagesError(f"Unable to read refinement cache {cache_file}.") from exc
        if (
            not isinstance(cached, Mapping)
            or cached.get("contract") != STAGES_CONTRACT
            or cached.get("cache_key") != key
            or not isinstance(cached.get("score"), Mapping)
        ):
            raise OptimizationStagesError(f"Refinement cache identity mismatch: {cache_file}")
        return dict(cached["score"])
    score = dict(_invoke(evaluate_stage, candidate, plan, context))
    payload = {"contract": STAGES_CONTRACT, "cache_key": key, "score": _json(score, "evaluator score")}
    # Each writer gets its own temporary inode.  Two independent optimizers
    # may finish the same content-addressed stage at once, and sharing a fixed
    # ``.tmp`` name lets one writer truncate the other's payload before the
    # atomic replace.
    with tempfile.NamedTemporaryFile(
        dir=cache_root,
        prefix=f".{cache_file.name}.",
        suffix=".tmp",
        mode="w",
        encoding="utf-8",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, cache_file)
    finally:
        temporary.unlink(missing_ok=True)
    return score


def _holdout_plan(holdout: Mapping[str, Any], *, problem: Mapping[str, Any], objective: Mapping[str, Any], base_dir: Path) -> tuple[RefinementStage, dict[str, Any]]:
    raw = holdout.get("stage", holdout)
    stage, plan = _stage_mapping(_mapping(raw, "refinement.holdout"), problem=problem, objective=objective, index=0)
    plan = dict(plan)
    plan["holdout"] = True
    plan["base_dir"] = str(base_dir)
    plan["holdout_sha256"] = _digest(plan)
    return stage, plan


def run_refinement(
    problem: Mapping[str, Any],
    initial_summary: Mapping[str, Any],
    *,
    base_dir: str | Path,
    cache_dir: str | Path,
    evaluate_stage: Callable[..., Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate a versioned refinement schedule and optional holdout.

    ``evaluate_stage`` is called as ``(candidate, stage_plan, context)`` when
    it accepts three positional arguments, or ``(candidate, stage_plan)`` for
    a two-argument callback.  ``stage_plan`` includes concrete per-candidate
    products/overrides, the anchored objective, and cache identity.  The
    callback must return a score mapping with ``lower_fraction`` and
    ``upper_fraction`` (or a certified ``status``), plus any rank fields used
    by the optimizer.
    """
    if not isinstance(problem, Mapping) or not isinstance(initial_summary, Mapping):
        raise OptimizationStagesError("problem and initial_summary must be mappings.")
    if not callable(evaluate_stage):
        raise OptimizationStagesError("evaluate_stage must be callable.")
    base = Path(base_dir).expanduser().resolve()
    cache = Path(cache_dir).expanduser().resolve()
    if base.is_symlink() or cache.is_symlink():
        raise OptimizationStagesError("base_dir and cache_dir must not be symbolic links.")
    candidates = _extract_candidates(initial_summary)
    initial_scores = _extract_scores(initial_summary, candidates)
    objective, stages, plans, holdout = _plans(problem, initial_summary)
    target = float(objective["target_fraction"])
    plan_by_id = {str(plan["stage_id"]): plan for plan in plans}
    # If grids/cadence differ, a coarse failure is not a proof at the final
    # discretization.  Mark it unresolved before selecting candidates.  This
    # prevents a coarse map's missing cells from eliminating a design.
    differing = any(stage.comparison_key != stages[-1].comparison_key for stage in stages[:-1])
    adjusted_scores: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        candidate_id = _candidate_id(candidate)
        score = dict(initial_scores[candidate_id])
        if differing and len(stages) > 1 and str(score.get("stage_id", stages[0].stage_id)) != stages[-1].stage_id:
            score["status"] = "unresolved"
            score["refinement_reason"] = "coarse stage differs from final grid/cadence and cannot certify exclusion"
        adjusted_scores[candidate_id] = score
    context = {
        "contract": STAGES_CONTRACT,
        "refinement_contract": REFINEMENT_CONTRACT,
        "objective": dict(objective),
        "objective_sha256": _digest(objective),
        "base_dir": str(base),
        "cache_dir": str(cache),
    }
    # The same design ID can be reused with different pricing, spacecraft or
    # sensor settings. Bind the parent inputs for both ordinary and holdout scores.
    parent_digest = _digest({"problem": problem, "coarse_result": initial_summary.get("result_semantic_sha256")})

    def bound_plan(plan, candidate, *, holdout):
        return _candidate_stage_plan(
            {**plan, "parent_input_sha256": parent_digest}, candidate,
            base_dir=base, cache_dir=cache, holdout=holdout,
        )

    def evaluate(candidate: Mapping[str, Any], stage: RefinementStage) -> Mapping[str, Any]:
        plan = bound_plan(plan_by_id[stage.stage_id], candidate, holdout=False)
        return _cache_eval(evaluate_stage, candidate, plan, context, cache / "stages")
    result = refine_candidates(
        candidates,
        adjusted_scores,
        stages=stages,
        evaluator=evaluate,
        target_fraction=target,
        refine_pareto=bool(problem.get("refine_pareto", True)),
        proof_scope=initial_summary.get("proof_scope")
        if isinstance(initial_summary.get("proof_scope"), Mapping)
        else (
            {
                "kind": "declared_design_family",
                "declared_by_count": initial_summary.get("generated_by_count"),
                "complete": not any(int(value) > 0 for value in (initial_summary.get("untested_by_count") or {}).values()),
            }
            if isinstance(initial_summary.get("generated_by_count"), Mapping)
            else None
        ),
    )
    # Evaluators may attach an internal map/replay handle for the caller to
    # promote into the final packet.  Keep only content-addressed provenance in
    # the persisted summary.  Absolute scratch paths would make cold replay
    # appear different even when the scientific evidence is identical.
    stage_evidence: list[dict[str, Any]] = []
    for candidate_id, score in result["scores"].items():
        private = score.pop("_stage_evidence", None)
        if isinstance(private, Mapping):
            stage_evidence.append(
                {
                    "candidate_id": candidate_id,
                    "stage_id": score.get("stage_id"),
                    "cache_key": private.get("cache_key"),
                    "map_detail": _json(private.get("map_detail", {}), "stage map detail"),
                    "domain": _json(private.get("domain", {}), "stage domain"),
                    "physical": _json(private.get("physical", {}), "stage physical evidence"),
                }
            )
    stage_evidence.sort(key=lambda item: (str(item.get("stage_id")), str(item.get("candidate_id"))))
    result["contract"] = STAGES_CONTRACT
    result["objective"] = dict(objective)
    result["objective_sha256"] = _digest(objective)
    result["stage_plans"] = plans
    result["stage_evidence"] = stage_evidence
    result["cache_policy"] = "content_addressed_stage_and_candidate_inputs"
    # A final proof requires a common final stage for every candidate.  The
    # lower/upper score bounds remain useful diagnostics when that is false.
    result["proof_status"] = "verified" if result.get("comparable") and result.get("minimum_proven") else "unresolved"
    result["result_semantic_sha256"] = _digest(
        {
            "scores": result.get("scores"),
            "history": result.get("refinement_history"),
            "final_stage_id": result.get("final_stage_id"),
            "minimum_proven": result.get("minimum_proven"),
            "minimum_count": result.get("minimum_count"),
            "smaller_candidate_ids": result.get("smaller_candidate_ids"),
            "proof_scope": result.get("proof_scope"),
            "untested_smaller_by_count": result.get("untested_smaller_by_count"),
            "objective_sha256": result.get("objective_sha256"),
            "stage_evidence": stage_evidence,
        }
    )
    if holdout is not None:
        holdout_stage, holdout_plan = _holdout_plan(holdout, problem=problem, objective=objective, base_dir=base)
        holdout_scores: dict[str, dict[str, Any]] = {}
        holdout_context = {**context, "holdout": True}
        # This is deliberately a one-pass loop.  It never calls
        # ``run_refinement`` or the refinement selector recursively.
        for candidate in candidates:
            candidate_id = _candidate_id(candidate)
            candidate_plan = bound_plan(holdout_plan, candidate, holdout=True)
            holdout_scores[candidate_id] = _cache_eval(evaluate_stage, candidate, candidate_plan, holdout_context, cache / "holdout")
        holdout_evidence: list[dict[str, Any]] = []
        for candidate_id, score in holdout_scores.items():
            private = score.pop("_stage_evidence", None)
            if isinstance(private, Mapping):
                holdout_evidence.append(
                    {
                        "candidate_id": candidate_id,
                        "stage_id": holdout_stage.stage_id,
                        "cache_key": private.get("cache_key"),
                        "map_detail": _json(private.get("map_detail", {}), "holdout map detail"),
                        "domain": _json(private.get("domain", {}), "holdout domain"),
                        "physical": _json(private.get("physical", {}), "holdout physical evidence"),
                    }
                )
        holdout_summary = {
            "contract": STAGES_CONTRACT,
            "target_fraction": target,
            "final_stage_id": holdout_stage.stage_id,
            "comparable": True,
            "scores": holdout_scores,
            "stage_evidence": sorted(holdout_evidence, key=lambda item: str(item["candidate_id"])),
        }
        result["holdout"] = {
            "stage": holdout_plan,
            "summary": holdout_summary,
            "comparison": compare_refinement_runs(result, holdout_summary),
            "recursive_refinement": False,
        }
    return result


__all__ = ["STAGES_CONTRACT", "OptimizationStagesError", "run_refinement", "validate_refinement"]
