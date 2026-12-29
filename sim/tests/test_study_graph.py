from __future__ import annotations

import json

import pytest

from sim.analysis.study_graph import (
    CapabilityGraphError,
    DependencyRule,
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


def test_metric_graph_keeps_sorted_layers_with_shared_dependencies() -> None:
    catalog = {"metric": {"dependency_rules": [DependencyRule("metric", "metric", "/digest", "/sources")]}}
    parents = {
        "a": ["c", "b"],
        "c": ["y", "z"],
        "b": ["z"],
        "z": [],
        "d": ["y"],
        "y": [],
    }
    steps = [{"step_id": name, "capability": "metric", "depends_on": deps} for name, deps in parents.items()]
    for sequence in (steps, steps[::-1]):
        assert validate_capability_graph(sequence, contract_catalog=catalog) == ("y", "z", "b", "c", "d", "a")


def test_graph_preserves_input_order_for_tied_custom_step_ids() -> None:
    class Label(str):
        def __lt__(self, other):
            return self.casefold() < other.casefold()

    catalog = {"metric": {"dependency_rules": [DependencyRule("metric", "metric", "/digest", "/sources")]}}
    # Parent a unlocks z before parent b unlocks Z, opposite to their input order.
    steps = [
        {"step_id": Label(name), "capability": "metric", "depends_on": deps}
        for name, deps in (("a", []), ("b", []), ("Z", ["b"]), ("z", ["a"]))
    ]
    assert validate_capability_graph(steps, contract_catalog=catalog) == ("a", "b", "Z", "z")


def test_graph_reports_sorted_missing_ids_and_cycles_after_ready_steps() -> None:
    with pytest.raises(CapabilityGraphError, match="unknown dependencies: alpha, zulu"):
        validate_capability_graph(_steps(depends=("zulu", "schedule", "alpha")))
    steps = _steps()
    steps.append({"step_id": "extra", "capability": "mission_scheduling", "depends_on": []})
    steps[0]["depends_on"] = ["power", "extra"]
    with pytest.raises(CapabilityGraphError, match="dependencies contain a cycle"):
        validate_capability_graph(steps)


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
