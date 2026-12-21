"""Synthetic civilian resource-history requests for ORBINT E.

The fixture uses the maintained OEL resource-history shape: scalar object rows
plus sparse ``resource_activities`` records.  It intentionally exposes no
hidden generating label.  ``generate`` returns only the request consumed by
``sim.orbint.resource_properties.infer_resources``.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from sim.estimation.physical_observability import analyze_physical_observability
from sim.estimation.uncertainty_propagation import JointUncertaintyForecast, build_uncertainty_packet
from sim.orbint.resource_properties import (
    REQUEST_SCHEMA,
    _source_digest,
    infer_resources,
    resource_rule_design,
    verify_resources,
)

SCHEMA = "oel.orbint.resource_properties.example.v1"
OBJECT_ID = "civilian-observation-vehicle"
METRIC = "thermal_node.payload.temperature_k"
METRIC_UNIT = "K"
OPERATION_TIMES = (0.0, 600.0, 1200.0, 1800.0, 2400.0, 3000.0)
TEMPERATURES = (300.0, 325.0, 301.0, 326.0, 302.0, 327.0)


def _rules(case: str) -> list[dict[str, Any]]:
    threshold = {
        "id": "thermal_limit",
        "kind": "threshold",
        "metric": METRIC,
        "threshold": 320.0,
        "direction": "above",
        "action": "suspend",
        "claim_parameter": "threshold_response",
        "model": {"owner": "sim.spacecraft_resources.model", "family": "threshold-controller"},
    }
    if case == "ambiguous":
        phase = 0.0
    else:
        phase = 300.0
    schedule = {
        "id": "periodic_window",
        "kind": "schedule",
        "period_s": 1200.0,
        "phase_s": phase,
        "window_s": 300.0,
        "action": "suspend",
        "claim_parameter": "schedule_response",
        "model": {"owner": "sim.spacecraft_resources.model", "family": "periodic-window-controller"},
    }
    return [threshold, schedule]


def generate(case: str = "threshold") -> dict[str, Any]:
    """Return a truth-free threshold or competing-model resource request.

    ``threshold`` alternates operations above and below the thermal limit, so
    the threshold rule is preferred over a phase-shifted schedule.  In
    ``ambiguous`` the schedule is phase-aligned with the same rows; the
    competing models therefore remain observationally equivalent and the
    downstream claim must be withheld.
    """

    if case not in {"threshold", "ambiguous"}:
        raise ValueError("case must be threshold or ambiguous")
    suspended_at = {0, 2, 4} if case == "ambiguous" else {1, 3, 5}
    objects = []
    activities = []
    operations = []
    temperatures = TEMPERATURES if case == "threshold" else (325.0, 300.0, 326.0, 301.0, 327.0, 302.0)
    for index, (time_s, temperature) in enumerate(zip(OPERATION_TIMES, temperatures, strict=True)):
        operation_id = f"measurement-{index:02d}"
        activity_id = f"activity-{index:02d}"
        status = "suspended" if index in suspended_at else "completed"
        objects.append({"time_s": time_s, METRIC: temperature, "battery_soc": 0.82 - 0.01 * index})
        activities.append(
            {
                "object_id": OBJECT_ID,
                "time_s": time_s,
                "activity_id": activity_id,
                "kind": "civilian-observation",
                "status": status,
                "reason": "resource-owner status record",
            }
        )
        operations.append(
            {
                "operation_id": operation_id,
                "activity_id": activity_id,
                "cycle_id": f"pass-{index // 2 + 1}",
                "time_s": time_s,
                "status": status,
                "metric": METRIC,
                "metric_value": temperature,
                "metric_unit": METRIC_UNIT,
            }
        )
    histories = {"objects": {OBJECT_ID: objects}, "resource_activities": activities}
    dynamics = {
        "owner": "sim.spacecraft_resources.model",
        "family": "deterministic-resource-controller",
        "revision": "synthetic-civilian-v1",
    }
    constraints: list[dict[str, Any]] = []
    source_digest = _source_digest(
        dict(
            object_id=OBJECT_ID,
            histories=histories,
            operations=operations,
            dynamics=dynamics,
            constraints=constraints,
            rules=_rules(case),
        )
    )
    operation_ids = [row["operation_id"] for row in operations]
    activity_ids = [row["activity_id"] for row in operations]
    covariance = np.eye(len(operations), dtype=float) * 0.04**2
    metadata = {
        "order": operation_ids,
        "measurement_ids": operation_ids,
        "activity_ids": activity_ids,
        "units": ["1"] * len(operations),
        "source_digest": source_digest,
        "semantics": "binary resource-outcome uncertainty",
    }
    packet = build_uncertainty_packet(
        forecast=JointUncertaintyForecast(covariance, "resource_outcome", metadata=metadata),
        metadata=metadata,
    )
    u3_request = {
        "schema": "oel.physical_observability.request.v1",
        **resource_rule_design(_rules(case), operations),
        "row_ids": operation_ids,
        "u2_packet": packet,
        "model": dynamics,
        "source_digest": source_digest,
        "constraints": constraints,
    }
    u3_result = analyze_physical_observability(u3_request)
    return {
        "schema": REQUEST_SCHEMA,
        "object_id": OBJECT_ID,
        "histories": histories,
        "operations": operations,
        "rules": _rules(case),
        "u2_packet": packet,
        "u3_request": u3_request,
        "u3_result": u3_result,
        "dynamics": dynamics,
        "constraints": constraints,
        "claim_policy": {"min_margin_nats": 2.0, "min_upper_tail": 0.001, "min_accuracy": 0.75},
    }


def run(case: str = "threshold") -> dict[str, Any]:
    """Generate and execute one fixture through the resource-property owner."""

    return infer_resources(generate(case))


def verify(request: dict[str, Any], receipt: dict[str, Any]) -> bool:
    """Verify one generated request and receipt using the owner replay path."""

    return verify_resources(request, receipt, expected_sha256=receipt["sha256"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("threshold", "ambiguous"), default="threshold")
    args = parser.parse_args()
    print(json.dumps(generate(args.case), indent=2, allow_nan=False))


__all__ = ["SCHEMA", "generate", "run", "verify"]
