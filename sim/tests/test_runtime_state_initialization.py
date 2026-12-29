from __future__ import annotations

import pytest

from sim import SimulationConfig, SimulationSession
from sim.runtime.state_initialization import _rv_from_initial_state


def test_cr3bp_halo_initialization_rejects_unbounded_phase_work() -> None:
    with pytest.raises(ValueError, match="exceeding the limit"):
        _rv_from_initial_state(
            {
                "cr3bp_halo": {
                    "system": "earth_moon",
                    "family": "l1_northern",
                    "phase_time_s": 1.0e308,
                    "phase_substep_s": 120.0,
                }
            }
        )


@pytest.mark.parametrize(
    "initial_state",
    [
        {"relative_ric_curv": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]},
        {"relative_to_target_cislunar": {"state": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]}},
        {"relative_cislunar": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    ],
)
def test_all_relative_initial_state_forms_defer_to_reference_resolution(initial_state: dict) -> None:
    position, velocity = _rv_from_initial_state(initial_state)

    assert position.tolist() == [7000.0, 0.0, 0.0]
    assert velocity.shape == (3,)


def test_cr3bp_run_evidence_labels_rotating_state_and_command_frames() -> None:
    config = SimulationConfig.from_dict(
        {
            "scenario_name": "cr3bp_frame_metadata",
            "simulator": {
                "duration_s": 1.0,
                "dt_s": 1.0,
                "termination": {"earth_impact_enabled": False},
                "dynamics": {
                    "orbit": {"model": "cr3bp", "cr3bp_system": "earth_moon"},
                    "attitude": {"enabled": False},
                },
            },
            "objects": {
                "target": {
                    "enabled": True,
                    "kind": "satellite",
                    "initial_state": {
                        "cr3bp_halo": {
                            "system": "earth_moon",
                            "family": "l1_northern",
                        }
                    },
                }
            },
            "outputs": {
                "mode": "save",
                "stats": {"print_summary": False, "save_json": False, "save_full_log": False},
                "plots": {"enabled": False, "figure_ids": []},
                "animations": {"enabled": False, "types": []},
            },
        }
    )

    result = SimulationSession.from_config(config).run()

    metadata = result.payload["object_propagation"]["target"]
    assert result.payload["object_state_frames"]["target"] == "cr3bp_rotating"
    assert metadata["state_history_frame"] == "cr3bp_rotating"
    assert metadata["command_acceleration_frame"] == "cr3bp_rotating"


def test_relative_initialization_sorts_each_generation_across_parents() -> None:
    from sim.single_run import _relative_initialization_order

    # Processing a parent must not release its children into the current
    # generation, even when a child sorts ahead of the next parent.
    refs = {"z": "root", "c": "m", "b": "z", "a": "z", "m": "root", "d": "a"}
    pending = {oid: (None, {}, parent) for oid, parent in refs.items()}
    order = []
    for oid in _relative_initialization_order(pending):
        order.append(oid)
        pending.pop(oid)
    assert order == ["m", "z", "a", "b", "c", "d"]
    assert not pending


def test_relative_initialization_reports_cycle_after_available_references() -> None:
    from sim.single_run import _relative_initialization_order

    refs = {"a": "b", "b": "a", "z": "root", "y": "z"}
    pending = {oid: (None, {}, parent) for oid, parent in refs.items()}
    order = _relative_initialization_order(pending)
    assert next(order) == "z"
    assert next(order) == "y"
    with pytest.raises(ValueError, match="Relative initial-state references contain an unresolved cycle"):
        next(order)
