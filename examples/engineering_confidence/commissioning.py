"""Assess deployment, recovery and first-contact outcomes from public evidence.

The producer and recovery phases remain owned by ``mission_cases`` and the
phase runner. This adapter consumes their retained end state, turns sampled
ground-access intervals into declared downlink opportunities, and delegates
storage and delivery accounting to the public mission-scheduling owner.
"""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Sequence

from sim.analysis.mission_scheduling import (
    AssetScheduleConstraints,
    MissionOpportunity,
    MissionSchedulingProblem,
    solve_mission_schedule,
)
from sim.analysis.study_lifecycle import _semantic_sha256

SCHEMA = "oel.confidence.commissioning.v1"
DEFAULT_DATA_BYTES = 100_000.0
DEFAULT_RATE_BPS = 128_000.0
DEFAULT_STORAGE_BYTES = 100_000.0


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _windows(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert sampled access rows into non-overlapping geometry windows."""
    ordered = sorted((dict(row) for row in samples), key=lambda row: _finite(row.get("time_s"), "time_s"))
    if not ordered:
        return []
    if any(row.get("access") not in (0, 1, False, True) for row in ordered):
        raise ValueError("contact samples must contain binary access values")
    times = [_finite(row.get("time_s"), "time_s") for row in ordered]
    if len(set(times)) != len(times):
        raise ValueError("contact samples must have unique times")
    steps = [right - left for left, right in zip(times, times[1:])]
    step = min(steps, default=60.0)
    if step <= 0.0 or any(abs(item - step) > max(1e-9, step * 1e-9) for item in steps):
        raise ValueError("contact samples must have a uniform positive cadence")
    result: list[dict[str, Any]] = []
    start = None
    station = None
    for row, time_s in zip(ordered, times, strict=True):
        access = bool(row["access"])
        if access and start is None:
            start = time_s
            station = row.get("station_id", "ground_station")
        if not access and start is not None:
            result.append(dict(start_s=start, end_s=time_s, station_id=station))
            start = None
    if start is not None and start < times[-1]:
        result.append(dict(start_s=start, end_s=times[-1], station_id=station))
    return result


def _recovery_ok(recovery: Mapping[str, Any]) -> bool:
    deployed = recovery.get("deployed")
    if not bool(deployed):
        return False
    if "mission_feasible" in recovery:
        return bool(recovery["mission_feasible"])
    if not all(k in recovery for k in ("range_km", "speed_m_s", "fuel_used_kg")):
        return False
    return (
        0 <= _finite(recovery["range_km"], "range_km") <= 4.0
        and 0 <= _finite(recovery["speed_m_s"], "speed_m_s") <= 2.0
        and 0 <= _finite(recovery["fuel_used_kg"], "fuel_used_kg") <= 1.75
    )


def _schedule(
    windows: Sequence[Mapping[str, Any]],
    *,
    data_bytes: float,
    rate_bps: float,
    storage_bytes: float,
    source_hash: str,
) -> dict[str, Any] | None:
    if not windows:
        return None
    data_bytes = _finite(data_bytes, "data_bytes")
    rate_bps = _finite(rate_bps, "rate_bps")
    storage_bytes = _finite(storage_bytes, "storage_bytes")
    if min(data_bytes, rate_bps, storage_bytes) <= 0.0:
        raise ValueError("data_bytes, rate_bps and storage_bytes must be positive")
    opportunities = [
        MissionOpportunity(
            opportunity_id="commissioning:observation",
            source_product_sha256=source_hash,
            asset_id="payload",
            kind="observation",
            start_s=-60.0,
            end_s=0.0,
            objective_value=data_bytes,
            energy_cost_wh=0.0,
            data_volume_bytes=data_bytes,
        )
    ]
    for index, window in enumerate(windows):
        start, end = _finite(window["start_s"], "window.start_s"), _finite(window["end_s"], "window.end_s")
        capacity = (end - start) * rate_bps / 8.0
        if end <= start or capacity <= 0.0:
            continue
        opportunities.append(
            MissionOpportunity(
                opportunity_id=f"commissioning:downlink:{index:03d}",
                source_product_sha256=source_hash,
                asset_id="payload",
                kind="downlink",
                start_s=start,
                end_s=end,
                objective_value=0.0,
                energy_cost_wh=0.0,
                downlink_capacity_bytes=capacity,
                station_id=str(window.get("station_id") or "ground_station"),
            )
        )
    if len(opportunities) == 1:
        return None
    horizon_end = max(item.end_s for item in opportunities) + 1.0
    problem = MissionSchedulingProblem(
        analysis_id="commissioning-first-contact",
        horizon_start_s=-60.0,
        horizon_end_s=horizon_end,
        assets=(
            AssetScheduleConstraints(
                asset_id="payload",
                storage_capacity_bytes=storage_bytes,
                initial_storage_bytes=0.0,
                energy_budget_wh=100.0,
            ),
        ),
        opportunities=tuple(opportunities),
        require_observation_delivery_by_horizon=True,
        minimum_selected_observations=1,
        maximum_candidates=len(opportunities),
    )
    # Mission scheduling is a qualified Rust-primary owner.  Keep the
    # commissioning adapter explicit so its evidence records the selected
    # engine rather than inheriting a caller-specific comparison override.
    result = solve_mission_schedule(problem, numeric_backend="rust")
    deliveries = [
        {
            "opportunity_id": item.opportunity_id,
            "produced_bytes": item.produced_bytes,
            "delivered_bytes": item.delivered_bytes,
            "undelivered_bytes": item.undelivered_bytes,
            "fully_delivered": item.fully_delivered,
        }
        for item in result.deliveries
    ]
    return {
        "status": result.status,
        "reason": None if result.status == "complete" else "no_feasible_schedule",
        "selected_opportunity_ids": list(result.selected_opportunity_ids),
        "rejected_opportunity_reasons": dict(result.rejected_opportunity_reasons),
        "deliveries": deliveries,
        "data_delivered_bytes": sum(item["delivered_bytes"] for item in deliveries),
        "data_produced_bytes": sum(item["produced_bytes"] for item in deliveries),
        "input_semantic_sha256": result.input_semantic_sha256,
        "schedule_semantic_sha256": result.schedule_semantic_sha256,
        "summary": result.summary,
    }


def assess_commissioning(
    recovery: Mapping[str, Any],
    contact_samples: Sequence[Mapping[str, Any]],
    *,
    data_bytes: float = DEFAULT_DATA_BYTES,
    rate_bps: float = DEFAULT_RATE_BPS,
    storage_bytes: float = DEFAULT_STORAGE_BYTES,
) -> dict[str, Any]:
    """Produce pass, delayed, missed, recovery and depletion dispositions."""
    geometry = _windows(contact_samples)
    source_hash = _semantic_sha256({"recovery": recovery, "samples": list(contact_samples)})
    variants = {
        "pass": geometry,
        "delayed": geometry[1:],
        "missed": [],
        "recovered_next_opportunity": geometry[1:],
        "resource_depletion": geometry,
    }
    outcomes: dict[str, Any] = {}
    for name, selected in variants.items():
        if not _recovery_ok(recovery):
            outcomes[name] = dict(
                disposition="no_deployment" if not recovery.get("deployed") else "recovery_failed",
                geometry="not_evaluated",
                usable_link="not_evaluated",
                data_delivery="not_evaluated",
            )
            continue
        capacity = storage_bytes * 0.5 if name == "resource_depletion" else storage_bytes
        schedule = _schedule(
            selected,
            data_bytes=data_bytes,
            rate_bps=rate_bps,
            storage_bytes=capacity,
            source_hash=source_hash,
        )
        delivered = bool(
            schedule
            and schedule["status"] == "complete"
            and all(item["fully_delivered"] for item in schedule["deliveries"])
        )
        if not selected:
            disposition = "missed_contact"
        elif not delivered:
            disposition = "resource_depletion" if name == "resource_depletion" else "delivery_failed"
        else:
            disposition = name if name != "resource_depletion" else "pass"
        outcomes[name] = dict(
            disposition=disposition,
            geometry="available" if selected else "missed",
            usable_link="estimated" if schedule else "unavailable",
            data_delivery=(
                "delivered" if delivered else "not_evaluated" if not selected else "not_delivered"
            ),
            contact_windows=[dict(item) for item in selected],
            schedule=schedule,
        )
    return {
        "schema": SCHEMA,
        "recovery": deepcopy(dict(recovery)),
        "geometry_window_count": len(geometry),
        "source_product_sha256": source_hash,
        "outcomes": outcomes,
        "claim_limits": [
            "Ground-access rows establish sampled geometry only.",
            "Usable-link results use the declared fixed data rate and omit RF margin, packet loss, routing and acknowledgements.",
            "Data delivery uses the bounded public mission-scheduling owner and its storage accounting.",
            "A missing deployment or recovery state keeps downstream metrics unavailable.",
        ],
    }


def run_from_json(recovery_path: Path, contact_path: Path, output_path: Path) -> dict[str, Any]:
    recovery = json.loads(recovery_path.read_text(encoding="utf-8"))
    if isinstance(recovery, Mapping) and isinstance(recovery.get("cases"), list):
        candidates = [item.get("evidence", {}) for item in recovery["cases"] if item.get("status") == "passed"]
        if not candidates:
            candidates = [item.get("evidence", {}) for item in recovery["cases"] if item.get("evidence")]
        if not candidates:
            raise ValueError("recovery assessment has no retained case evidence")
        recovery = candidates[0]
    raw = json.loads(contact_path.read_text(encoding="utf-8"))
    if isinstance(raw, Mapping) and isinstance(raw.get("cases"), list):
        candidates = [item.get("evidence", {}) for item in raw["cases"] if item.get("evidence")]
        if not candidates:
            raise ValueError("contact assessment has no retained case evidence")
        raw = candidates[0].get("samples", candidates[0])
    samples = raw.get("samples", raw) if isinstance(raw, Mapping) else raw
    report = assess_commissioning(recovery, samples)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def run_integrated(
    root: Path,
    *,
    thrust_scale: float = 1.0,
    recovery_limit_m_s2: float = 0.02,
    sensor_seed: int = 2501,
    deployment_duration_s: float = 600.0,
) -> dict[str, Any]:
    """Run deployment, physical recovery, and a first-contact propagation.

    The deployment and recovery remain in ``mission_cases``. This function
    only constructs the public contact consumer from the recovered chaser end
    state, so the contact geometry is seeded by the actual recovered state.
    """
    from examples.engineering_confidence import mission_cases
    from sim.execution.confidence_phases import initialize, phase, verify_link

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    deployment = phase(
        root / "deployment",
        mission_cases.launch(thrust_scale, deployment_duration_s),
        run=True,
    )
    recovery = mission_cases.recover(
        deployment,
        root / "recovery",
        recovery_limit_m_s2,
        sensor_seed,
        run=True,
        export_terminal=True,
    )
    if not recovery.get("deployed") or not recovery.get("consumer"):
        report = assess_commissioning(recovery, [])
        report["integration"] = dict(deployment=deployment.receipt, recovery=recovery)
        (root / "commissioning.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return report
    terminal = next((row for row in recovery.get("terminal", []) if row.get("object_id") == "chaser"), None)
    if terminal is None:
        raise ValueError("recovery evidence lacks a chaser terminal state")
    data = mission_cases.scenario(mission_cases.ACCESS, "first-contact")
    data["objects"] = {"observer": data["objects"]["iss"]}
    data["ground_stations"].append(
        dict(data["ground_stations"][0], id="illustrative", lat_deg=24.0, lon_deg=0.0, alt_km=0.0)
    )
    mapping = {"chaser": "observer"}
    states = recovery["next_states"]
    data["simulator"]["duration_s"] = 86400.0
    contact = phase(root / "contact", initialize(data, states, mapping), run=True)
    verify_link(contact, states, mapping)
    rows = contact.rows(
        "SELECT time_s,access,station_id FROM ground_access "
        "WHERE object_id='observer' ORDER BY station_id,sample_index"
    )
    stations = {}
    for name in ("colorado_springs", "illustrative"):
        samples = [r for r in rows if r["station_id"] == name]
        if [r["time_s"] for r in samples] != list(range(0, 86401, 60)):
            raise ValueError("Incomplete contact sample sequence")
        stations[name] = assess_commissioning(recovery, samples)
    report = dict(stations["colorado_springs"], stations=stations)
    report["integration"] = dict(
        deployment=deployment.receipt,
        recovery=recovery.get("consumer"),
        contact=contact.receipt,
        recovered_terminal=terminal,
        contact_sample_count=len(rows),
    )
    (root / "commissioning.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    json_parser = sub.add_parser("from-json", help="assess retained recovery and contact evidence")
    json_parser.add_argument("recovery_json", type=Path)
    json_parser.add_argument("contact_json", type=Path)
    json_parser.add_argument("output_json", type=Path)
    integrated = sub.add_parser("integrated", help="run public deployment, recovery and first contact")
    integrated.add_argument("root", type=Path)
    integrated.add_argument("--thrust-scale", type=float, default=1.0)
    integrated.add_argument("--recovery-limit-m-s2", type=float, default=0.02)
    args = parser.parse_args()
    report = (
        run_from_json(args.recovery_json, args.contact_json, args.output_json)
        if args.command == "from-json"
        else run_integrated(args.root, thrust_scale=args.thrust_scale, recovery_limit_m_s2=args.recovery_limit_m_s2)
    )
    for station, assessment in report.get("stations", {"input": report}).items():
        for name, outcome in assessment["outcomes"].items():
            print(station, name, outcome["disposition"], outcome["geometry"], outcome["data_delivery"])


if __name__ == "__main__":
    main()
