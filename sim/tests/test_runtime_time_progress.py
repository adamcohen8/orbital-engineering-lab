from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim import SimulationConfig, SimulationSession
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM
from sim.resource_limits import SimulationMemoryBudgetError, estimate_history_memory_from_config


def _config(tmp_path: Path, *, duration_s: float, dt_s: float) -> SimulationConfig:
    return SimulationConfig.from_dict(
        {
            "scenario_name": "runtime_time_progress_regression",
            "metadata": {"seed": 7},
            "objects": {
                "probe": {
                    "enabled": True,
                    "role": "target",
                    "kind": "satellite",
                    "specs": {"mass_kg": 100.0},
                    "initial_state": {
                        "position_eci_km": [7000.0, 0.0, 0.0],
                        "velocity_eci_km_s": [0.0, 7.5, 0.0],
                    },
                }
            },
            "simulator": {
                "initial_jd_utc": 2461254.5,
                "duration_s": duration_s,
                "dt_s": dt_s,
                "dynamics": {
                    "orbit": {"model": "two_body", "orbit_substep_s": dt_s},
                    "attitude": {"enabled": False, "attitude_substep_s": dt_s},
                    "rocket": {"enabled": False},
                },
                "execution": {
                    "runtime_profiler": {"enabled": False},
                    "object_parallelism": {"enabled": False, "backend": "serial"},
                },
                "termination": {"earth_impact_enabled": False},
            },
            "outputs": {
                "output_dir": str(tmp_path),
                "mode": "save",
                "stats": {"print_summary": False, "save_json": False, "save_full_log": False},
                "plots": {"enabled": False},
                "animations": {"enabled": False},
            },
        }
    )


@pytest.mark.parametrize(
    ("dt_s", "message"),
    [(float(np.nextafter(0.0, 1.0)), "too small to advance"), (0.0, "must be positive"), ("invalid", "could not convert")],
)
def test_invalid_step_rejected_before_history_mutation(
    tmp_path: Path, dt_s: float | str, message: str,
) -> None:
    session = SimulationSession.from_config(_config(tmp_path, duration_s=2.0, dt_s=1.0))
    first = session.step()
    assert first.time_s == pytest.approx(1.0)
    assert session._engine is not None
    engine = session._engine
    before_index = int(engine.current_index)
    before_times = engine.t_s.copy()
    before_sample_offset = int(engine.sample_offset)
    before_capacity = int(engine.n)

    with pytest.raises(ValueError, match=message):
        session.step(dt_s=dt_s)

    assert int(engine.current_index) == before_index
    assert int(engine.sample_offset) == before_sample_offset
    assert int(engine.n) == before_capacity
    np.testing.assert_array_equal(engine.t_s, before_times)
    assert session._step_index == before_index
    assert session.done is False
    assert session.step().time_s == 2.0


def test_reference_snapshot_uses_mass_of_named_source(tmp_path: Path) -> None:
    root = _config(tmp_path, duration_s=1.0, dt_s=1.0).to_dict()
    root["objects"]["probe"]["reference_orbit"] = {"enabled": True}
    session = SimulationSession.from_config(root)
    try:
        snapshot = session.reset()
        assert snapshot.truth["target_reference"][13] == snapshot.truth["probe"][13] == 100.0
    finally:
        session.close()


def test_positive_subnanosecond_duration_executes_a_step(tmp_path: Path) -> None:
    duration_s = 1.0e-10
    session = SimulationSession.from_config(_config(tmp_path, duration_s=duration_s, dt_s=duration_s))

    result = session.run()

    np.testing.assert_array_equal(result.time_s, np.array([0.0, duration_s]))
    assert result.num_steps == 2
    # The flight-software adapter uses integer nanosecond ticks, but the
    # owner timeline still accepts a positive sub-nanosecond interval.  The
    # physical truth must reach the owner endpoint instead of remaining at
    # the pre-step timestamp when both runtime ticks round to zero.
    assert session._engine is not None
    assert session._engine.agents["probe"].truth.t_s == duration_s
    assert session.done is True


def test_nonintegral_nanosecond_endpoint_does_not_round_physics_time(tmp_path: Path) -> None:
    duration_s = 1.6e-9
    session = SimulationSession.from_config(_config(tmp_path, duration_s=duration_s, dt_s=duration_s))

    result = session.run()

    np.testing.assert_array_equal(result.time_s, np.array([0.0, duration_s]))
    assert session._engine is not None
    # Runtime release boundaries are integer nanoseconds, but the dynamics
    # owner must consume the exact final owner interval rather than the rounded
    # two-nanosecond runtime span.
    assert session._engine.agents["probe"].truth.t_s == duration_s


def test_owner_preserves_cadence_and_shortens_nonintegral_final_step(tmp_path: Path) -> None:
    config = _config(tmp_path, duration_s=2.0, dt_s=1.0)
    # Public config validation currently requires an integral duration/dt
    # ratio.  Exercise the owner clock directly with a validated config whose
    # duration is shortened after construction, as can occur at a lifecycle
    # stop boundary.
    config = replace(
        config,
        scenario=replace(
            config.scenario,
            simulator=replace(config.scenario.simulator, duration_s=2.5),
        ),
    )
    session = SimulationSession.from_config(config)

    result = session.run()

    np.testing.assert_array_equal(result.time_s, np.array([0.0, 1.0, 2.0, 2.5]))
    assert result.num_steps == 4
    assert session.done is True


@pytest.mark.parametrize("shape", [(8,), (8, 0), (8, 14), (8, 2, 3)])
@pytest.mark.parametrize(("start", "count", "fill"), [(2, 6, np.nan), (5, 2, -0.0), (0, 7, 1.5)])
def test_history_compaction_preserves_float_bits_and_aliases(shape, start, count, fill) -> None:
    from sim.execution.single_run_history import SingleRunHistoryStore

    # Offset contiguous view with guards on both sides, including a NaN
    # payload and signed zero in the source rows.
    backing = np.arange(10 * int(np.prod(shape[1:])), dtype=float).reshape(10, *shape[1:])
    arr = backing[1:-1]
    if arr.size:
        arr.view(np.uint64)[start] = 0x7FF8000000000123
        arr[start + 1] = -0.0
    expected = backing.copy()
    expected[1:-1] = fill
    expected[1 : 1 + count] = arr[start : start + count]
    result = SingleRunHistoryStore.compact_axis0_latest(arr, start=start, count=count, fill=fill)

    assert result is arr
    assert backing.tobytes() == expected.tobytes()


def test_dynamic_history_compaction_refreshes_retained_write_index(tmp_path: Path) -> None:
    session = SimulationSession.from_config(
        _config(tmp_path, duration_s=6.0, dt_s=1.0),
        history_mode="dynamic",
        initial_history_capacity=4,
        max_history_samples=4,
    )

    for _ in range(6):
        snapshot = session.step()

    assert snapshot.step_index == 6
    assert snapshot.time_s == pytest.approx(6.0)
    assert session._engine is not None
    engine = session._engine
    assert engine.allocated_history_samples == 4
    assert engine.sample_offset > 0
    assert engine.retained_end_step == 6
    assert engine.current_index < engine.n


def test_dynamic_history_growth_checks_budget_before_allocation_and_on_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path, duration_s=4.0, dt_s=1.0).to_dict()
    session = SimulationSession.from_config(
        config,
        history_mode="dynamic",
        initial_history_capacity=2,
        max_history_samples=4,
    )
    assert session.step().time_s == 1.0
    engine = session._engine
    assert engine is not None
    engine._ensure_belief_hist_width("probe", engine.belief_hist["probe"].shape[1] + 20)
    estimate = engine.history_memory_estimate
    original_times = engine.t_s
    original_beliefs = engine.belief_hist["probe"]
    projected_peak = estimate.estimated_peak_bytes * 2
    config_peak = estimate_history_memory_from_config(engine.cfg, samples=4).estimated_peak_bytes
    limit_mb = ((config_peak + projected_peak) // 2) / (1024 ** 2)
    monkeypatch.setenv("OEL_MAX_HISTORY_MEMORY_MB", str(limit_mb))

    for _ in range(2):
        with pytest.raises(SimulationMemoryBudgetError, match="Estimated simulation history memory"):
            session.step()
        assert engine.allocated_history_samples == 2
        assert engine.retained_end_step == 1
        assert engine.t_s is original_times
        assert engine.belief_hist["probe"] is original_beliefs
        assert engine.history_memory_estimate == estimate

    monkeypatch.setenv("OEL_MAX_HISTORY_MEMORY_MB", str(projected_peak / (1024 ** 2)))
    assert session.step().time_s == 2.0
    assert engine.allocated_history_samples == 4
    assert engine.belief_hist["probe"].shape == (4, original_beliefs.shape[1])
    assert engine.history_memory_estimate.estimated_peak_bytes == projected_peak


@pytest.mark.parametrize("object_ids", [("far_probe", "near_probe"), ("near_probe", "far_probe")])
def test_earth_impact_terminates_at_earliest_localized_crossing(
    tmp_path: Path, object_ids: tuple[str, str],
) -> None:
    root = _config(tmp_path, duration_s=1.0, dt_s=1.0).to_dict()
    probe = root["objects"]["probe"]
    heights_km = {"near_probe": 0.5, "far_probe": 1.5}
    root["objects"] = {
        object_id: {
            **probe,
            "object_id": object_id,
            "initial_state": {
                "position_eci_km": [EARTH_RADIUS_KM + heights_km[object_id], 0.0, 0.0],
                "velocity_eci_km_s": [-2.0, 0.0, 0.0],
            },
        }
        for object_id in object_ids
    }
    root["simulator"]["termination"] = {"earth_impact_enabled": True}

    result = SimulationSession.from_config(root).run()

    assert result.summary["termination_reason"] == "earth_impact"
    assert result.summary["termination_object_id"] == "near_probe"
    assert 0.0 < result.time_s[-1] < 0.5
    assert result.time_s[-1] == pytest.approx(result.summary["termination_time_s"])
    assert result.truth["near_probe"][-1, 0] == pytest.approx(EARTH_RADIUS_KM)
    assert result.truth["far_probe"][-1, 0] > EARTH_RADIUS_KM

    session = SimulationSession.from_config(root)
    final = session.step()
    assert session.done
    for snapshot in (final, session.current_snapshot(), session.step()):
        assert snapshot.time_s == result.time_s[-1]
        for object_id in object_ids:
            np.testing.assert_array_equal(snapshot.truth[object_id], result.truth[object_id][-1])
            np.testing.assert_array_equal(snapshot.belief[object_id], result.belief[object_id][-1])
