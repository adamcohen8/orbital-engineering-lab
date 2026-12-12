from __future__ import annotations

import json

import pytest

from sim.analysis.study_graph import (
    CapabilityGraphError,
    capability_catalog,
    capability_outcome_class,
    validate_capability_graph,
    validate_semantic_dependencies,
)
from sim.analysis.study_lifecycle import CAPABILITY_CONTRACTS


def _steps(*, depends: tuple[str, ...] = ("schedule",)) -> list[dict[str, object]]:
    return [
        {"step_id": "schedule", "capability": "mission_scheduling", "depends_on": []},
        {"step_id": "power", "capability": "spacecraft_power", "depends_on": list(depends)},
    ]


def test_graph_orders_steps_and_accepts_declared_schedule_power_edge() -> None:
    assert validate_capability_graph(_steps()) == ("schedule", "power")
    catalog = capability_catalog()
    assert catalog["spacecraft_power"]["output_product_kinds"] == ["spacecraft_power"]
    assert catalog["mission_scheduling"]["output_product_kinds"] == ["mission_schedule"]


def test_graph_orders_scheduled_resources_after_mission_schedule() -> None:
    steps = [
        {"step_id": "schedule", "capability": "mission_scheduling", "depends_on": []},
        {"step_id": "resources", "capability": "scheduled_resources", "depends_on": ["schedule"]},
    ]
    assert validate_capability_graph(steps) == ("schedule", "resources")
    catalog = capability_catalog()
    assert catalog["scheduled_resources"]["output_product_kinds"] == ["scheduled_resources"]
    digest = "a" * 64
    validate_semantic_dependencies(
        steps,
        {
            "schedule": {"schedule_semantic_sha256": digest},
            "resources": {"source_product_sha256s": [digest]},
        },
    )


def test_public_lifecycle_capability_contracts_are_json_serializable() -> None:
    json.dumps(CAPABILITY_CONTRACTS, sort_keys=True)
    assert isinstance(CAPABILITY_CONTRACTS["spacecraft_power"]["dependency_rules"], list)


def test_graph_rejects_untyped_dependency_and_cycles() -> None:
    with pytest.raises(CapabilityGraphError, match="does not declare"):
        validate_capability_graph(
            [
                {"step_id": "target", "capability": "trajectory_targeting", "depends_on": []},
                {"step_id": "lifetime", "capability": "orbit_lifetime", "depends_on": ["target"]},
            ]
        )
    cyclic = _steps()
    cyclic[0]["depends_on"] = ["power"]
    with pytest.raises(CapabilityGraphError, match="cycle"):
        validate_capability_graph(cyclic)


def test_semantic_dependency_requires_upstream_schedule_digest() -> None:
    digest = "a" * 64
    evidence = {
        "schedule": {"schedule_semantic_sha256": digest},
        "power": {"source_product_sha256s": [digest]},
    }
    validate_semantic_dependencies(_steps(), evidence)
    evidence["power"]["source_product_sha256s"] = []
    with pytest.raises(CapabilityGraphError, match="does not bind"):
        validate_semantic_dependencies(_steps(), evidence)


def test_outcome_class_keeps_infeasible_and_inconclusive_distinct() -> None:
    assert capability_outcome_class("mission_scheduling", {"status": "infeasible"}) == "negative_result"
    assert capability_outcome_class("trajectory_targeting", {"status": "non_convergent"}) == "inconclusive"
    assert capability_outcome_class("spacecraft_power", {"status": "completed", "feasibility": "infeasible"}) == "negative_result"
    assert capability_outcome_class("mission_scheduling", {"status": "complete"}) == "workflow_success"
