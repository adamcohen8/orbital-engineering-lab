"""Assess the four fixed SAT-A schedule cases, or replay without a simulator."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from sim.analysis.confidence import assess, make_plan, record_case, verify_assessment
from sim.analysis.mission_scheduling import verify_mission_scheduling_artifacts
from sim.analysis.scheduled_resources import AU_KM, _digest, inspect_scheduled_resource_artifacts
from sim.analysis.study_lifecycle import _semantic_sha256

NAMES = ("unconstrained", "power_limited", "thermal_stress", "deadline_limited")
REQUIREMENTS = [
    dict(id="deliver", metric="delivered_bytes", operator="greater_than_or_equal", limit=90_000_000, units="bytes"),
    dict(id="storage", metric="residual_bytes", operator="equals", limit=0, units="bytes", tolerance=1e-6),
]
CHECKS = [
    dict(id="ample", kind="deterministic", requirement="deliver", iteration=0),
    dict(
        id="all-windows",
        kind="robust",
        domain="SAT-A fixed schedule stress cases",
        iterations=[0, 1, 2, 3],
        requirement="deliver",
    ),
    dict(
        id="accounting", kind="robust", domain="SAT-A byte conservation", iterations=[0, 1, 2, 3], requirement="storage"
    ),
    dict(id="median", kind="percentile", method="nearest_rank", quantile=0.5, requirement="deliver"),
    dict(
        id="power-delta",
        kind="comparative",
        requirement="deliver",
        aggregation="mean",
        pairs=[dict(key="matched-windows", candidate=0, reference=1)],
        difference=dict(operator="greater_than", limit=0),
    ),
    dict(id="reliability", kind="statistical"),
]


def _bytes(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Missing or invalid storage quantity.")
    return value


def _match(a, b):
    if not math.isclose(a, b, abs_tol=1e-6, rel_tol=0):
        raise ValueError("Activity, delivery and storage totals disagree.")


def extract(packet):
    """Cross-check per-opportunity disposition against the zero-initial-storage fixture."""
    summary = packet["summary"]
    activities = packet["activities"]
    if packet["asset_id"] != "SAT-A" or any(a["asset_id"] != "SAT-A" for a in activities):
        raise ValueError("Expected the SAT-A resource owner.")
    if _bytes(summary.get("initial_storage_bytes")) != 0 or _bytes(summary.get("initial_storage_delivered_bytes")) != 0:
        raise ValueError("This fixture requires empty initial storage.")
    if len({a["activity_id"] for a in activities}) != len(activities):
        raise ValueError("Duplicate activity.")
    for activity in activities:
        duration = _bytes(activity["end_s"]) - _bytes(activity["start_s"])
        _match(duration, _bytes(activity["requested_duration_s"]))
        served = _bytes(activity["served_duration_s"])
        if not 0 < duration or served > duration + 1e-6:
            raise ValueError("Invalid activity interval.")
        _match(served / duration, _bytes(activity["service_fraction"]))
    observations = [a for a in activities if a["kind"] == "observation"]
    deliveries = packet["deliveries"]
    by_id = {r["opportunity_id"]: r for r in deliveries}
    if (
        not observations
        or len(observations) != len(by_id)
        or len(by_id) != len(deliveries)
        or {a["opportunity_id"] for a in observations} != set(by_id)
    ):
        raise ValueError("Every observation requires exactly one delivery record.")
    for observation in observations:
        delivery = by_id[observation["opportunity_id"]]
        if delivery["asset_id"] != packet["asset_id"]:
            raise ValueError("Mismatched delivery owner.")
        produced = _bytes(delivery["produced_bytes"])
        _match(produced, _bytes(observation["data_realized_bytes"]))
        if observation["disposition"] == "interrupted" and produced:
            raise ValueError("Interrupted collection credited with bytes.")
        if produced:
            _match(produced, _bytes(observation["data_planned_bytes"]))
            _match(observation["served_duration_s"], observation["requested_duration_s"])
        deadline = observation["delivery_deadline_s"]
        if delivery["delivery_deadline_s"] != deadline:
            raise ValueError("Mismatched deadline.")
        if delivery["delivered_bytes"]:
            t = _bytes(delivery["delivery_time_s"])
            if (deadline is not None and t > _bytes(deadline)) or not any(
                a["kind"] == "downlink"
                and a["start_s"] >= observation["end_s"]
                and a["end_s"] == t
                and a["served_duration_s"] > 0
                for a in activities
            ):
                raise ValueError("No matching on-time downlink.")
        _match(produced, _bytes(delivery["delivered_bytes"]) + _bytes(delivery["undelivered_bytes"]))
    totals = {
        k: math.fsum(d[k] for d in deliveries) for k in ("produced_bytes", "delivered_bytes", "undelivered_bytes")
    }
    for name, total in totals.items():
        _match(total, _bytes(summary["data_" + name]))
    final = _bytes(summary["final_storage_bytes"])
    _match(totals["undelivered_bytes"], final)
    return {
        **totals,
        "final_storage_bytes": final,
        "residual_bytes": totals["produced_bytes"] - totals["delivered_bytes"] - final,
        "activities": activities,
        "deliveries": deliveries,
        "outcome": summary["feasibility"],
        "result_sha256": packet["result_semantic_sha256"],
    }


def _verify_case(schedule, packet, name, specs):
    """Bind each label to the fixture inputs even if the output index is also changed."""
    from examples.coupled_engineering.earth_observation import _case_schedule, _case_specs

    if _digest(_case_schedule(schedule, name)) != packet["schedule_semantic_sha256"]:
        raise ValueError("Schedule differs from the expected source variant.")
    deadline = 90.0 if name == "deadline_limited" else None
    if any(d["delivery_deadline_s"] != deadline for d in packet["deliveries"]):
        raise ValueError("Unexpected case deadline.")
    deadlines = {d["opportunity_id"]: deadline for d in packet["deliveries"]} if deadline else None
    expected = dict(
        asset_id="SAT-A",
        activity_power_w={"observation": 180.0, "downlink": 120.0},
        resource_specs=_case_specs(specs, name),
        history_semantic_sha256=packet["history_semantic_sha256"],
        attitude_mode="identity",
        environment={"sun_pos_eci_km": [AU_KM, 0.0, 0.0], "srp_shadow_model": "none", "srp": False},
        initial_storage_bytes=0.0,
        delivery_deadlines_s=deadlines,
        default_delivery_deadline_s=None,
    )
    if _digest(expected) != packet["resource_problem_sha256"]:
        raise ValueError("Resource configuration differs from the expected case.")


def from_retained(root: Path):
    from examples.coupled_engineering.earth_observation import _resource_specs

    specs = _resource_specs()
    index = json.loads((root / "summary.json").read_text())
    schedule = verify_mission_scheduling_artifacts(root / "sources" / "evidence" / "schedule")
    if index["schedule_semantic_sha256"] != schedule["schedule_semantic_sha256"]:
        raise ValueError("Source schedule identity changed.")
    trials, values = [], []
    for i, name in enumerate(NAMES):
        packet = inspect_scheduled_resource_artifacts(root / "scheduled_resources" / name)
        if packet["result_semantic_sha256"] != index["resource_assessments"][name]["result_semantic_sha256"]:
            raise ValueError("Resource evidence belongs to a different case.")
        _verify_case(schedule, packet, name, specs)
        windows = [
            [a[k] for k in ("activity_id", "kind", "start_s", "end_s", "source_product_sha256")]
            for a in packet["activities"]
        ]
        shared = dict(history=packet["history_semantic_sha256"], windows=_semantic_sha256(windows))
        if trials and trials[0]["sampled_parameters"] != shared:
            raise ValueError("Fixed activity windows or history changed.")
        trials.append(
            dict(iteration=i, config_hash=packet["problem_semantic_sha256"], seed=None, sampled_parameters=shared)
        )
        values.append(extract(packet))
    plan = make_plan(
        question="Does SAT-A deliver at least 90 MB on the fixed schedule?",
        requirements=REQUIREMENTS,
        trials=trials,
        checks=CHECKS,
        source=dict(schedule_sha256=index["schedule_semantic_sha256"], cases=list(NAMES)),
    )
    return assess(
        plan, [record_case(plan, i, config_hash=t["config_hash"], evidence=values[i]) for i, t in enumerate(trials)]
    )


def render(packet):
    lines = [
        "# SAT-A scheduled imaging",
        "",
        packet["plan"]["question"],
        "",
        "| Case | Produced (bytes) | Delivered (bytes) | Stored (bytes) | Joint result |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name, case, finding in zip(NAMES, packet["cases"], packet["findings"], strict=True):
        e = case["evidence"]
        lines.append(
            f"| {name} | {e['produced_bytes']:,} | {e['delivered_bytes']:,} | {e['final_storage_bytes']:,} | {finding['status']} |"
        )
    lines.extend(["", "Each row represents a selected stress case. No reliability estimate is available.", ""])
    for result in packet["checks"]:
        lines.append(f"- {result['id']} — {result['status']}")
    return "\n".join(lines) + "\n"


def study(action, directory):
    root = Path(directory)
    if action == "run":
        from examples.coupled_engineering.earth_observation import run_study

        run_study(root)
    packet = from_retained(root)
    if action == "verify":
        recorded = json.loads((root / "assessment.json").read_text())
        verify_assessment(recorded, expected_plan_sha256=packet["plan"]["plan_sha256"])
        if recorded["assessment_sha256"] != packet["assessment_sha256"] or (
            root / "assessment.md"
        ).read_text() != render(packet):
            raise ValueError("Imaging assessment changed.")
    elif action in ("run", "assess"):
        with (root / "assessment.json").open("x") as f:
            json.dump(packet, f, indent=2, allow_nan=False, sort_keys=True)
        with (root / "assessment.md").open("x") as f:
            f.write(render(packet))
    else:
        raise ValueError("Unsupported study action.")
    return packet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "assess", "verify"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(render(study(args.action, args.directory)))
