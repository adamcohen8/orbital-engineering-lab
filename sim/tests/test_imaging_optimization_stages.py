from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from sim.imaging.optimization_stages import OptimizationStagesError, run_refinement


def _problem(*, holdout=None, objective_override=None):
    objective = {"target_fraction": 0.95, "window_s": 21600.0, "selector": "same_cells", "time_semantics": "completion"}
    refinement = {
        "stages": [
            {
                "stage_id": "coarse",
                "grid_order": 2,
                "cadence_s": 60.0,
                "duration_s": 86400.0,
                "epoch_jd_utc": 2460000.5,
                "propagator": "OGP-SGP4",
                "physics_model": "catalog-v1",
                "mode": "stripmap",
                "member_products": {"a": ["coarse-a.sqlite"], "b": ["coarse-b.sqlite"]},
                "propagation_overrides": {"a": {"raan_deg": 2.0}},
            },
            {
                "stage_id": "fine",
                "grid_order": 4,
                "cadence_s": 10.0,
                "duration_s": 86400.0,
                "epoch_jd_utc": 2460000.5,
                "propagator": "OGP-SGP4",
                "physics_model": "catalog-v1",
                "mode": "stripmap",
                "member_products": {"a": ["fine-a.sqlite"], "b": ["fine-b.sqlite"]},
            },
        ],
    }
    if holdout is not None:
        refinement["holdout"] = holdout
    return {"objective": objective_override or objective, "refinement": refinement}


def _summary():
    return {
        "target_fraction": 0.95,
        "candidates": [{"id": "a", "count": 2}, {"id": "b", "count": 3}],
        "scores": {
            "a": {"status": "pass", "lower_fraction": 0.96, "upper_fraction": 0.96, "count": 2},
            "b": {"status": "fail", "lower_fraction": 0.80, "upper_fraction": 0.90, "count": 3},
        },
    }


def test_coarse_failure_is_reopened_when_grid_changes_and_inputs_are_concrete(tmp_path: Path):
    calls = []

    def evaluate(candidate, stage_plan, context):
        calls.append((candidate["id"], stage_plan["stage_id"], stage_plan["member_products"], stage_plan["propagation_overrides"]))
        assert stage_plan["objective"]["window_s"] == 21600.0
        return {"lower_fraction": 0.97 if stage_plan["stage_id"] == "fine" else 0.96, "upper_fraction": 0.97, "count": candidate["count"]}

    result = run_refinement(_problem(), _summary(), base_dir=tmp_path, cache_dir=tmp_path / "cache", evaluate_stage=evaluate)
    assert {(candidate, stage) for candidate, stage, *_ in calls} == {("a", "fine"), ("b", "fine")}
    assert result["proof_status"] == "verified"
    assert result["minimum_proven"] is True
    assert calls[0][2] in (["fine-a.sqlite"], ["fine-b.sqlite"])


def test_cache_replay_does_not_evaluate_again(tmp_path: Path):
    calls = []

    def evaluate(candidate, stage_plan):
        calls.append((candidate["id"], stage_plan["stage_id"]))
        return {"status": "pass", "lower_fraction": 0.96, "upper_fraction": 0.96, "count": candidate["count"]}

    first = run_refinement(_problem(), _summary(), base_dir=tmp_path, cache_dir=tmp_path / "cache", evaluate_stage=evaluate)
    first_calls = len(calls)
    second = run_refinement(_problem(), _summary(), base_dir=tmp_path, cache_dir=tmp_path / "cache", evaluate_stage=evaluate)
    assert first_calls == 2
    assert len(calls) == first_calls
    assert second["result_semantic_sha256"] == first["result_semantic_sha256"]


def test_cache_replay_rejects_a_different_stage_contract(tmp_path: Path):
    run_refinement(
        _problem(),
        _summary(),
        base_dir=tmp_path,
        cache_dir=tmp_path / "cache",
        evaluate_stage=lambda *_: {"status": "pass", "lower_fraction": 0.96, "upper_fraction": 0.96, "count": 2},
    )
    cache_file = next((tmp_path / "cache" / "stages").glob("*.json"))
    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    payload["contract"] = "different-stage-contract"
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(OptimizationStagesError, match="identity mismatch"):
        run_refinement(
            _problem(),
            _summary(),
            base_dir=tmp_path,
            cache_dir=tmp_path / "cache",
            evaluate_stage=lambda *_: {"status": "pass", "lower_fraction": 0.96, "upper_fraction": 0.96, "count": 2},
        )


def test_concurrent_stage_writers_publish_complete_cache_records(tmp_path: Path):
    def evaluate(candidate, stage_plan):
        # Force both callers to observe a cache miss before either publishes.
        time.sleep(0.01)
        return {"status": "pass", "lower_fraction": 0.96, "upper_fraction": 0.96, "count": candidate["count"]}

    def solve():
        return run_refinement(
            _problem(),
            _summary(),
            base_dir=tmp_path,
            cache_dir=tmp_path / "cache",
            evaluate_stage=evaluate,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = executor.map(lambda _: solve(), range(2))
    assert first["result_semantic_sha256"] == second["result_semantic_sha256"]
    cache_files = list((tmp_path / "cache" / "stages").glob("*.json"))
    assert len(cache_files) == 2
    for path in cache_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["cache_key"] == path.stem
        assert payload["score"]["status"] == "pass"


def test_holdout_runs_once_without_recursive_refinement(tmp_path: Path):
    calls = []
    holdout = {
        "stage_id": "held-out",
        "grid_order": 5,
        "cadence_s": 5.0,
        "duration_s": 86400.0,
        "epoch_jd_utc": 2460000.5,
        "propagator": "OGP-SGP4",
        "physics_model": "catalog-v1",
        "mode": "stripmap",
    }

    def evaluate(candidate, stage_plan, context):
        calls.append((candidate["id"], stage_plan["stage_id"], bool(context.get("holdout"))))
        if context.get("holdout"):
            value = 0.90 if candidate["id"] == "a" else 0.99
        else:
            value = 0.96
        return {"status": "pass", "lower_fraction": value, "upper_fraction": value, "count": 2}

    result = run_refinement(_problem(holdout=holdout), _summary(), base_dir=tmp_path, cache_dir=tmp_path / "cache", evaluate_stage=evaluate)
    assert sorted(calls) == [("a", "fine", False), ("a", "held-out", True), ("b", "fine", False), ("b", "held-out", True)]
    assert result["holdout"]["recursive_refinement"] is False
    assert result["holdout"]["comparison"]["winner_changed"] is True
    assert result["holdout"]["comparison"]["proof_status"] == "unresolved"


def test_stage_cannot_change_objective(tmp_path: Path):
    problem = _problem()
    problem["refinement"]["stages"][0]["objective"] = {"target_fraction": 0.90}
    with pytest.raises(OptimizationStagesError, match="anchored objective"):
        run_refinement(problem, _summary(), base_dir=tmp_path, cache_dir=tmp_path / "cache", evaluate_stage=lambda *_: {})


def test_invalid_refinement_is_rejected(tmp_path: Path):
    problem = {"refinement": {"stages": []}}
    with pytest.raises(OptimizationStagesError, match="non-empty"):
        run_refinement(problem, _summary(), base_dir=tmp_path, cache_dir=tmp_path / "cache", evaluate_stage=lambda *_: {})


def test_stage_cache_rechecks_candidate_and_inherited_inputs(tmp_path: Path):
    problem, summary = _problem(), _summary()

    def evaluate(candidate, stage_plan):
        return {
            "lower_fraction": 0.97, "upper_fraction": 0.97, "count": candidate["count"],
            "cost": candidate["cost"] + problem["cost_model"]["fixed_cost"],
        }

    for cost, fixed in [(1, 0), (2, 0), (2, 3)]:
        problem["cost_model"] = {"fixed_cost": fixed}
        for candidate in summary["candidates"]:
            candidate["cost"] = cost
        result = run_refinement(
            problem, summary, base_dir=tmp_path, cache_dir=tmp_path / "cache", evaluate_stage=evaluate,
        )
        assert result["scores"]["a"]["cost"] == cost + fixed
