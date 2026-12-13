"""Recover a scheduled imaging design using the real resource owner.

The example varies delivery deadline and an explicit residual-storage limit.
It evaluates each candidate with ``assess_scheduled_resources`` and retains
the owner-generated evidence before the recovery layer ranks or confirms it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from examples.engineering_confidence import imaging
from sim.analysis.confidence_recovery import make_plan
from sim.analysis.mission_scheduling import verify_mission_scheduling_artifacts
from sim.analysis.scheduled_resources import (
    assess_scheduled_resources,
    inspect_scheduled_resource_artifacts,
    write_scheduled_resource_artifacts,
)
from sim.execution.confidence_recovery import replay_recovery, run_recovery

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = [
    dict(id="deliver", metric="delivered_bytes", operator="greater_than_or_equal", limit=90_000_000, units="bytes"),
    dict(
        id="storage",
        metric="storage_margin_bytes",
        operator="greater_than_or_equal",
        limit=0,
        units="bytes",
    ),
]


def _source_context(source_root: Path) -> dict[str, Any]:
    """Load the schedule and history through the existing public owners."""

    from examples.coupled_engineering.earth_observation import _orbit_history, _resource_specs
    from sim.analysis.spacecraft_power import SpacecraftPowerProblem

    schedule = verify_mission_scheduling_artifacts(source_root / "sources" / "evidence" / "schedule")
    base_problem = SpacecraftPowerProblem.from_mapping(
        json.loads((ROOT / "examples/spacecraft_power/public_schedule_power_problem.json").read_text())
    )
    return {
        "schedule": schedule,
        "history": _orbit_history(base_problem),
        "resource_specs": _resource_specs(),
    }


def make_plan_for_deadlines(
    *,
    deadlines_s: tuple[float, ...] = (90.0, 95.0, 100.0),
    storage_limit_bytes: float = 0.0,
) -> dict[str, Any]:
    """Freeze a bounded SAT-A deadline and storage redesign population."""

    if not deadlines_s or any(float(value) <= 0 for value in deadlines_s):
        raise ValueError("deadlines_s must contain positive values")
    baseline = {"deadline_s": 100.0, "storage_limit_bytes": float(storage_limit_bytes)}
    candidates = [
        {
            "id": f"deadline-{str(float(deadline)).replace('.', '_')}",
            "config": {"deadline_s": float(deadline), "storage_limit_bytes": float(storage_limit_bytes)},
            "cost": max(0.0, 100.0 - float(deadline)),
            "metadata": {"deadline_s": float(deadline), "storage_limit_bytes": float(storage_limit_bytes)},
        }
        for deadline in deadlines_s
        if float(deadline) != 100.0
    ]
    return make_plan(
        question="Which SAT-A deadline design delivers the image within its residual-storage limit?",
        requirements=REQUIREMENTS,
        baseline=baseline,
        candidates=candidates,
        objective={"metric": "delivered_bytes", "sense": "maximize", "units": "bytes"},
        source={
            "fixture": "examples/coupled_engineering/earth_observation.py",
            "asset_id": "SAT-A",
            "owner": "sim.analysis.scheduled_resources.assess_scheduled_resources",
        },
        confirmation={
            "method": "fresh_scheduled_resource_cases",
            "independent_stream": True,
            "requires_screen_exclusion": True,
            "varying_paths": ["deadline_s"],
        },
    )


def _runner(context: Mapping[str, Any], evidence_root: Path):
    from examples.coupled_engineering.earth_observation import _case_schedule, _case_specs

    schedule = context["schedule"]
    history = context["history"]
    base_specs = context["resource_specs"]
    counter = {"value": 0}

    def run(config: dict[str, Any]) -> dict[str, Any]:
        if set(config) != {"deadline_s", "storage_limit_bytes"}:
            raise ValueError("Imaging candidates must declare deadline_s and storage_limit_bytes")
        deadline = float(config["deadline_s"])
        limit = float(config["storage_limit_bytes"])
        if deadline <= 0 or limit < 0:
            raise ValueError("Invalid imaging deadline or storage limit")
        deadline_map = {
            item["opportunity_id"]: deadline
            for item in schedule["activities"]
            if item["asset_id"] == "SAT-A" and item["kind"] == "observation"
        }
        result = assess_scheduled_resources(
            schedule=_case_schedule(schedule, "unconstrained"),
            history=history,
            resource_specs=_case_specs(base_specs, "unconstrained"),
            activity_power_w={"observation": 180.0, "downlink": 120.0},
            asset_id="SAT-A",
            attitude_mode="identity",
            delivery_deadlines_s=deadline_map,
        )
        case_root = evidence_root / f"case-{counter['value']:03d}"
        counter["value"] += 1
        artifact_dir = write_scheduled_resource_artifacts(result, case_root)
        packet = inspect_scheduled_resource_artifacts(artifact_dir)
        extracted = imaging.extract(packet)
        final_storage = float(extracted["final_storage_bytes"])
        artifact = artifact_dir / "scheduled_resources_evidence.json"
        return {
            "delivered_bytes": {"value": float(extracted["delivered_bytes"]), "units": "bytes"},
            "storage_margin_bytes": {"value": limit - final_storage, "units": "bytes"},
            "final_storage_bytes": {"value": final_storage, "units": "bytes"},
            "deadline_s": {"value": deadline, "units": "s"},
            "source_result_sha256": extracted["result_sha256"],
            "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "artifact_relative_path": str(artifact.relative_to(evidence_root.parent)),
        }

    return run


def run_example(output_root: str | Path) -> dict[str, Any]:
    """Run the public source chain, recovery screen and fresh confirmation."""

    from examples.coupled_engineering.earth_observation import run_study

    root = Path(output_root).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("output_root must be empty")
    root.mkdir(parents=True, exist_ok=True)
    source_root = root / "source"
    run_study(source_root)
    context = _source_context(source_root)
    plan = make_plan_for_deadlines()
    runner = _runner(context, root / "evidence")
    confirmation_config = {"deadline_s": 95.01, "storage_limit_bytes": 0.0}
    packet = run_recovery(
        plan,
        runner,
        confirmation_cases=[{"id": "fresh-95_01", "config": confirmation_config, "seed": 2401}],
    )
    (root / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    (root / "recovery.json").write_text(json.dumps(packet, indent=2, sort_keys=True) + "\n")
    (root / "source_schedule_sha256").write_text(context["schedule"]["schedule_semantic_sha256"] + "\n")
    verify_example(root)
    return packet


def verify_example(output_root: str | Path) -> dict[str, Any]:
    """Replay the retained recovery packet without running the resource owner."""

    root = Path(output_root).resolve()
    plan = json.loads((root / "plan.json").read_text())
    packet = json.loads((root / "recovery.json").read_text())
    replay_recovery(packet)
    if packet["plan"] != plan:
        raise ValueError("Recovery plan differs from retained packet")
    for row in packet["screen"]["population"] + packet["confirmation"]["cases"]:
        evidence = row["evidence"]
        relative = evidence.get("artifact_relative_path")
        if not relative:
            raise ValueError("Missing imaging artifact pointer")
        artifact = root / relative
        if not artifact.is_file():
            raise ValueError("Imaging artifact is missing")
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        if digest != evidence.get("artifact_sha256"):
            raise ValueError("Imaging artifact changed")
    return packet


__all__ = ["REQUIREMENTS", "make_plan_for_deadlines", "run_example", "verify_example"]
