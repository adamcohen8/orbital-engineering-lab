"""Explicit bounded state at the complete object-worker boundary."""

from __future__ import annotations

import pickle
from pathlib import Path

from sim.single_run import _SingleRunEngine
from sim.tests.test_data_io_products import _civil_review_engine


def _first_input(engine: _SingleRunEngine):
    world_truth = {
        object_id: agent.truth.copy()
        for object_id, agent in engine.agents.items()
        if agent.active and agent.truth is not None
    }
    return engine._build_object_step_inputs(
        world_truth_start=world_truth,
        t_s=0.0,
        t_next=engine.dt,
        sample_index=0,
    )[0]


def test_worker_initialization_does_not_capture_owner_timeline(tmp_path: Path) -> None:
    owner = _civil_review_engine(tmp_path / "long-run", duration_s=100_000.0)
    worker = owner._process_worker_engine_snapshot(_first_input(owner))

    # The worker receives the bounded object-step model surface.  Owner
    # timeline arrays, history writers, and output state are intentionally
    # absent even when the owner has a very long requested duration.
    assert not hasattr(worker, "t_s")
    assert not hasattr(worker, "n")
    assert not hasattr(worker, "timeline")
    assert not hasattr(worker, "truth_hist") or worker.truth_hist == {}
    assert not hasattr(worker, "history_memory_estimate")
    assert worker._object_worker_compact_buffers is True
    assert tuple(worker.agents) == ("satellite",)
    assert worker.sim_substep_s == owner.sim_substep_s
    assert worker.cfg is owner.cfg


def test_worker_initialization_keeps_step_model_state_explicit(tmp_path: Path) -> None:
    owner = _civil_review_engine(tmp_path / "model-state", duration_s=40.0)
    item = _first_input(owner)
    worker = owner._process_worker_engine_snapshot(item)

    assert worker.base_environment == owner.base_environment
    assert worker.general_propagation == {}
    assert worker._forecast_dynamics_by_object
    assert worker.controller_debug_hist == {"satellite": []}
    assert worker.command_decision_hist == {"satellite": []}
    assert worker._last_orbital_command_eval_t_s == {"satellite": None}
    assert worker._latched_orbital_thrust_cmd_by_object["satellite"].shape == (3,)


def test_worker_serialization_size_is_independent_of_requested_duration(tmp_path: Path) -> None:
    sizes: list[int] = []
    for duration_s in (40.0, 10_000.0, 100_000.0):
        owner = _civil_review_engine(tmp_path / f"duration-{int(duration_s)}", duration_s=duration_s)
        worker = owner._process_worker_engine_snapshot(_first_input(owner))
        sizes.append(len(pickle.dumps(worker, protocol=pickle.HIGHEST_PROTOCOL)))

    # Configuration and model objects may vary by interpreter details, but the
    # owner duration must not allocate or serialize a history-sized payload.
    assert max(sizes) - min(sizes) < 1024
