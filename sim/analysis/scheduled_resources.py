"""Evaluate a fixed mission schedule against spacecraft power and thermal state.

The mission scheduler answers which activities are desirable under its bounded
horizon model.  This module consumes that retained schedule and evaluates the
same activity windows with the deterministic :class:`SpacecraftResources`
owner.  It deliberately does not reschedule work or change the schedule
objective.  Planned and realized activity records remain separate so an
interrupted observation cannot receive credit for a complete product.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
import shutil
import tempfile
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np

from sim.analysis.history_adapters import AnalysisHistory
from sim.analysis.mission_scheduling import verify_mission_scheduling_artifacts
from sim.analysis.spacecraft_power import power_history_from_mapping
from sim.core.models import StateTruth
from sim.dynamics.orbit.epoch import AU_KM
from sim.spacecraft_resources import SpacecraftResources, validate_resource_specs
from sim.utils.io import read_regular_file_nofollow

SCHEDULED_RESOURCE_EVIDENCE_SCHEMA = "oel.scheduled_resources_evidence.v1"
SCHEDULED_RESOURCE_MANIFEST_SCHEMA = "oel.scheduled_resources_manifest.v1"
_MAX_JSON_BYTES = 128 * 1024 * 1024
_EPS = 1.0e-12


class ScheduledResourceError(ValueError):
    """Raised when a scheduled resource assessment is invalid."""


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _history_payload(history: AnalysisHistory) -> dict[str, Any]:
    """Return the canonical identity-bearing portion of a retained history."""

    return {
        "object_id": history.object_id,
        "product_kind": history.product_kind,
        "state_provider_id": history.state_provider_id,
        "frame": history.frame,
        "initial_jd_utc": float(history.initial_jd_utc),
        "times_s": np.asarray(history.times_s, dtype=float).tolist(),
        "position_eci_km": np.asarray(history.position_eci_km, dtype=float).tolist(),
        "velocity_eci_km_s": np.asarray(history.velocity_eci_km_s, dtype=float).tolist(),
        "attitude_quat_bn": (
            None
            if history.attitude_quat_bn is None
            else np.asarray(history.attitude_quat_bn, dtype=float).tolist()
        ),
        "attitude_source_kind": history.attitude_source_kind,
        "attitude_provider_id": history.attitude_provider_id,
        "refinement_source": history.refinement_source,
        "events": [event.to_mapping() for event in history.events],
        "frame_model": history.frame_model,
        "time_scale_model": history.time_scale_model,
        "max_gap_s": history.max_gap_s,
    }


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ScheduledResourceError(f"{field} must be finite.")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ScheduledResourceError(f"{field} must be finite.") from exc
    if not math.isfinite(result):
        raise ScheduledResourceError(f"{field} must be finite.")
    return result


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ScheduledResourceError(f"{field} must be a non-empty string.")
    return value.strip()


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ScheduledResourceError(f"{field} must be an object.")
    return value


@dataclass(frozen=True)
class ScheduledActivityResult:
    """Planned and realized service for one scheduled activity."""

    activity_id: str
    opportunity_id: str
    asset_id: str
    kind: str
    start_s: float
    end_s: float
    requested_load_w: float
    requested_energy_wh: float
    served_energy_wh: float
    unmet_energy_wh: float
    served_duration_s: float
    requested_duration_s: float
    service_fraction: float
    data_planned_bytes: float
    data_realized_bytes: float
    disposition: str
    limiting_reason: str | None = None
    delivery_deadline_s: float | None = None
    station_id: str | None = None
    target_id: str | None = None
    source_product_sha256: str | None = None
    limiting_event: str | None = None
    limiting_time_s: float | None = None


@dataclass(frozen=True)
class ScheduledDeliveryResult:
    """Data produced and delivered after applying realized activity service."""

    opportunity_id: str
    asset_id: str
    produced_bytes: float
    delivered_bytes: float
    undelivered_bytes: float
    fully_delivered: bool
    delivery_deadline_s: float | None = None
    delivery_time_s: float | None = None


@dataclass(frozen=True)
class ScheduledResourceResult:
    """Content-addressed result of one fixed-schedule resource assessment."""

    schedule_semantic_sha256: str
    resource_specs_sha256: str
    asset_id: str
    history: tuple[dict[str, Any], ...]
    activities: tuple[ScheduledActivityResult, ...]
    deliveries: tuple[ScheduledDeliveryResult, ...]
    summary: dict[str, Any]
    schema_version: str = SCHEDULED_RESOURCE_EVIDENCE_SCHEMA
    problem_semantic_sha256: str | None = None
    history_semantic_sha256: str = ""
    resource_problem_sha256: str = ""

    @property
    def result_semantic_sha256(self) -> str:
        return _digest(
            {
                "schedule_semantic_sha256": self.schedule_semantic_sha256,
                "resource_specs_sha256": self.resource_specs_sha256,
                "asset_id": self.asset_id,
                "history_semantic_sha256": self.history_semantic_sha256,
                "resource_problem_sha256": self.resource_problem_sha256,
                "history": list(self.history),
                "activities": [asdict(item) for item in self.activities],
                "deliveries": [asdict(item) for item in self.deliveries],
                "summary": self.summary,
                "problem_semantic_sha256": self.problem_semantic_sha256,
            }
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "schedule_semantic_sha256": self.schedule_semantic_sha256,
            "resource_specs_sha256": self.resource_specs_sha256,
            "asset_id": self.asset_id,
            "history_semantic_sha256": self.history_semantic_sha256,
            "resource_problem_sha256": self.resource_problem_sha256,
            "delivery_deadlines_s": self.summary.get("delivery_deadlines_s"),
            "default_delivery_deadline_s": self.summary.get("default_delivery_deadline_s"),
            "result_semantic_sha256": self.result_semantic_sha256,
            "problem_semantic_sha256": self.problem_semantic_sha256,
            "history": list(self.history),
            "activities": [asdict(item) for item in self.activities],
            "deliveries": [asdict(item) for item in self.deliveries],
            "summary": self.summary,
        }

    def to_evidence(self) -> dict[str, Any]:
        """Return the narrow lifecycle envelope consumed by study verification."""

        summary = self.summary
        activities = [
            {
                "activity_id": item.activity_id,
                "opportunity_id": item.opportunity_id,
                "asset_id": item.asset_id,
                "kind": item.kind,
                "start_s": item.start_s,
                "end_s": item.end_s,
                "status": item.disposition,
                "delivery_deadline_s": item.delivery_deadline_s,
                "data_planned_bytes": item.data_planned_bytes,
                "data_realized_bytes": item.data_realized_bytes,
                "requested_energy_wh": item.requested_energy_wh,
                "served_energy_wh": item.served_energy_wh,
                "unmet_energy_wh": item.unmet_energy_wh,
                "limiting_reason": item.limiting_reason,
                "limiting_event": item.limiting_event,
                "limiting_time_s": item.limiting_time_s,
            }
            for item in self.activities
        ]
        return {
            "schema_version": SCHEDULED_RESOURCE_EVIDENCE_SCHEMA,
            "status": "completed",
            "analysis_id": "scheduled_resources_v1",
            "asset_id": self.asset_id,
            "schedule_semantic_sha256": self.schedule_semantic_sha256,
            "resource_specs_sha256": self.resource_specs_sha256,
            "problem_semantic_sha256": self.problem_semantic_sha256 or _digest(
                {
                    "schedule_semantic_sha256": self.schedule_semantic_sha256,
                    "resource_specs_sha256": self.resource_specs_sha256,
                    "asset_id": self.asset_id,
                    "history_semantic_sha256": self.history_semantic_sha256,
                    "resource_problem_sha256": self.resource_problem_sha256,
                }
            ),
            "result_semantic_sha256": self.result_semantic_sha256,
            "history_semantic_sha256": self.history_semantic_sha256,
            "resource_problem_sha256": self.resource_problem_sha256,
            "delivery_deadlines_s": summary.get("delivery_deadlines_s"),
            "default_delivery_deadline_s": summary.get("default_delivery_deadline_s"),
            "sample_count": len(self.history),
            "event_count": int(summary.get("event_count", 0)),
            "activity_count": len(activities),
            "completed_activity_count": sum(item["status"] == "completed" for item in activities),
            "interrupted_activity_count": sum(item["status"] == "interrupted" for item in activities),
            "missed_activity_count": sum(item["status"] == "missed" for item in activities),
            "activities": activities,
            "resource_summary": {
                "requested_energy_wh": float(summary["total_requested_energy_wh"]),
                "served_energy_wh": float(summary["total_served_energy_wh"]),
                "unmet_energy_wh": float(summary["total_unmet_energy_wh"]),
                "minimum_soc_fraction": (
                    None if summary.get("minimum_battery_soc_fraction") is None
                    else float(summary["minimum_battery_soc_fraction"])
                ),
                "peak_temperature_k": (
                    None if summary["peak_temperature_k"] is None
                    else float(summary["peak_temperature_k"])
                ),
                "initial_storage_bytes": float(summary["initial_storage_bytes"]),
                "initial_storage_delivered_bytes": float(summary["initial_storage_delivered_bytes"]),
                "data_produced_bytes": float(summary["data_produced_bytes"]),
                "data_delivered_bytes": float(summary["data_delivered_bytes"]),
                "data_undelivered_bytes": float(summary["data_undelivered_bytes"]),
                "final_storage_bytes": float(summary["final_storage_bytes"]),
                "delivery_deadline_miss_count": int(summary["delivery_deadline_miss_count"]),
                "storage_peak_bytes": (
                    None if summary["storage_peak_bytes"] is None
                    else float(summary["storage_peak_bytes"])
                ),
            },
            "source_product_sha256s": [self.schedule_semantic_sha256],
            "claim_limits": list(summary["claim_limits"]),
        }


def _read_json(path: Path, field: str) -> Any:
    try:
        value = json.loads(read_regular_file_nofollow(path, min_bytes=1, max_bytes=_MAX_JSON_BYTES))
    except (OSError, ValueError) as exc:
        raise ScheduledResourceError(f"Could not read {field}: {exc}") from exc
    return value


def _schedule_payload(schedule: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(schedule, (str, Path)):
        root = Path(schedule).expanduser().resolve()
        verified = verify_mission_scheduling_artifacts(root)
        return dict(verified)
    value = dict(_mapping(schedule, "schedule"))
    if "activities" not in value:
        raise ScheduledResourceError("schedule.activities is required.")
    if "schedule_semantic_sha256" not in value:
        value["schedule_semantic_sha256"] = _digest(value)
    elif (
        not isinstance(value["schedule_semantic_sha256"], str)
        or len(value["schedule_semantic_sha256"]) != 64
        or any(character not in "0123456789abcdef" for character in value["schedule_semantic_sha256"])
    ):
        raise ScheduledResourceError("schedule_semantic_sha256 must be a lowercase SHA-256 digest.")
    return value


def _initial_storage_id(opportunity_ids: set[str]) -> str:
    """Keep the synthetic FIFO source distinct from all supplied opportunities."""
    candidate = "__initial_storage__"
    suffix = 0
    while candidate in opportunity_ids:
        suffix += 1
        candidate = f"__initial_storage__{suffix}"
    return candidate


def _activity_rows(
    schedule: Mapping[str, Any],
    *,
    asset_id: str | None = None,
    delivery_deadlines_s: Mapping[str, float] | None = None,
    default_delivery_deadline_s: float | None = None,
) -> list[dict[str, Any]]:
    rows = schedule.get("activities")
    if not isinstance(rows, list):
        raise ScheduledResourceError("schedule.activities must be an array.")
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(rows):
        item = dict(_mapping(raw, f"schedule.activities[{index}]"))
        item_asset = _text(item.get("asset_id"), f"schedule.activities[{index}].asset_id")
        if asset_id is not None and item_asset != asset_id:
            continue
        opportunity_id = _text(item.get("opportunity_id"), f"schedule.activities[{index}].opportunity_id")
        activity_id = _text(item.get("activity_id", opportunity_id), f"schedule.activities[{index}].activity_id")
        kind = _text(item.get("kind"), f"schedule.activities[{index}].kind").lower()
        if kind not in {"observation", "downlink"}:
            raise ScheduledResourceError(f"Unsupported activity kind {kind!r}.")
        start = _finite(item.get("start_s"), f"schedule.activities[{index}].start_s")
        end = _finite(item.get("end_s"), f"schedule.activities[{index}].end_s")
        if end <= start:
            raise ScheduledResourceError(f"Activity {activity_id!r} must have positive duration.")
        data = _finite(item.get("data_produced_bytes", item.get("data_volume_bytes", 0.0)), f"{activity_id}.data_produced_bytes")
        capacity = _finite(item.get("data_downlinked_bytes", item.get("downlink_capacity_bytes", 0.0)), f"{activity_id}.data_downlinked_bytes")
        if data < 0.0 or capacity < 0.0:
            raise ScheduledResourceError(f"Activity {activity_id!r} data values must be nonnegative.")
        raw_deadline = item.get("delivery_deadline_s")
        if delivery_deadlines_s is not None and opportunity_id in delivery_deadlines_s:
            mapped_deadline = _finite(
                delivery_deadlines_s[opportunity_id],
                f"delivery_deadlines_s.{opportunity_id}",
            )
            if raw_deadline is not None and not math.isclose(
                _finite(raw_deadline, f"{activity_id}.delivery_deadline_s"),
                mapped_deadline,
                abs_tol=_EPS,
                rel_tol=0.0,
            ):
                raise ScheduledResourceError(
                    f"Activity {activity_id!r} delivery deadline disagrees with its typed override."
                )
            raw_deadline = mapped_deadline
        elif raw_deadline is None and default_delivery_deadline_s is not None and kind == "observation":
            raw_deadline = default_delivery_deadline_s
        deadline = None if raw_deadline is None else _finite(raw_deadline, f"{activity_id}.delivery_deadline_s")
        # Compare elapsed times. Adding 1 ps to a large timestamp can round
        # the allowed slack up to a whole representable step larger than 1 ps.
        if deadline is not None and end - deadline > _EPS:
            raise ScheduledResourceError(
                f"Activity {activity_id!r} delivery_deadline_s must not precede its end_s."
            )
        station_id = item.get("station_id")
        if station_id is not None:
            station_id = _text(station_id, f"{activity_id}.station_id")
        target_id = item.get("target_id")
        if target_id is not None:
            target_id = _text(target_id, f"{activity_id}.target_id")
        source_product_sha256 = item.get("source_product_sha256")
        if source_product_sha256 is not None and (
            not isinstance(source_product_sha256, str)
            or len(source_product_sha256) != 64
            or any(character not in "0123456789abcdef" for character in source_product_sha256)
        ):
            raise ScheduledResourceError(
                f"{activity_id}.source_product_sha256 must be a lowercase SHA-256 digest."
            )
        normalized.append(
            {
                "activity_id": activity_id,
                "opportunity_id": opportunity_id,
                "asset_id": item_asset,
                "kind": kind,
                "start_s": start,
                "end_s": end,
                "data_produced_bytes": data if kind == "observation" else 0.0,
                "data_downlinked_bytes": capacity if kind == "downlink" else 0.0,
                "source_product_sha256": source_product_sha256,
                "station_id": station_id,
                "target_id": target_id,
                "delivery_deadline_s": deadline,
                # A schedule may explicitly bind an activity to a named
                # controlled load.  Without this field the activity uses the
                # aggregate scheduled-load path; guessing a load from a kind
                # or activity ID would make thermal-control credit ambiguous.
                "resource_load_id": item.get(
                    "resource_load_id",
                    item.get("controlled_load_id", item.get("load_id")),
                ),
            }
        )
    for item in normalized:
        if item["resource_load_id"] is not None:
            item["resource_load_id"] = _text(
                item["resource_load_id"], f"{item['activity_id']}.resource_load_id"
            )
    normalized.sort(key=lambda item: (item["start_s"], item["end_s"], item["activity_id"]))
    if len({item["activity_id"] for item in normalized}) != len(normalized):
        raise ScheduledResourceError("Activity IDs must be unique for one asset.")
    if len({item["opportunity_id"] for item in normalized}) != len(normalized):
        raise ScheduledResourceError("Opportunity IDs must be unique for one asset.")
    for previous, following in zip(normalized, normalized[1:]):
        if previous["end_s"] - following["start_s"] > _EPS:
            raise ScheduledResourceError(
                f"Activities {previous['activity_id']!r} and {following['activity_id']!r} overlap."
            )
    return normalized


def _state(
    history: AnalysisHistory,
    time_s: float,
    *,
    attitude_mode: str,
    side: str = "right",
) -> StateTruth:
    """Return one-sided trajectory truth at a resource interval endpoint.

    ``AnalysisHistory`` retains the pre- and post-event states at an impulse.
    Resource integration must use the pre-event state to close the interval on
    the left side of a discontinuity and the post-event state to open the next
    interval.  Interpolating across the event would silently smear a burn into
    both adjacent resource intervals.
    """

    sampled = history.state_at(time_s, side=side)
    attitude = sampled.attitude_quat_bn
    if attitude is None:
        if attitude_mode != "identity":
            raise ScheduledResourceError(
                "Scheduled resources require explicit attitude evidence or attitude_mode='identity'."
            )
        attitude = np.array([1.0, 0.0, 0.0, 0.0])
    return StateTruth(
        np.asarray(sampled.position_eci_km, dtype=float).copy(),
        np.asarray(sampled.velocity_eci_km_s, dtype=float).copy(),
        np.asarray(attitude, dtype=float).copy(),
        np.zeros(3),
        1.0,
        float(time_s),
    )


def _events(activities: list[dict[str, Any]], start: float, end: float) -> list[float]:
    values = {float(start), float(end)}
    for item in activities:
        values.add(item["start_s"])
        values.add(item["end_s"])
    return sorted(value for value in values if start <= value <= end)


def _resource_timeline(
    activities: list[dict[str, Any]],
    history: AnalysisHistory,
    model: SpacecraftResources,
    start: float,
    end: float,
) -> list[float]:
    """Return every accepted outer interval boundary for one assessment.

    The resource owner has additional discontinuities beyond the activity
    windows: retained trajectory samples/events, named-load changes, thermal
    control ticks, and its accepted integration step.  Keeping those points in
    the retained history means a row's rate is never expanded over a later
    change or a final-state rate is attributed to an entire larger interval.
    ``SpacecraftResources.advance`` still owns any final model-specific
    subdivision, but the public assessment exposes all boundaries known by the
    owner before it is called.
    """

    values = set(_events(activities, start, end))
    values.update(
        float(item["delivery_deadline_s"])
        for item in activities
        if item.get("delivery_deadline_s") is not None and start < float(item["delivery_deadline_s"]) < end
    )
    values.update(
        float(time_s)
        for time_s in history.times_s
        if start < float(time_s) < end
    )
    # Every event is attached to one retained sample. Its reported time
    # can differ by up to 1 ns, but state_at switches sides at the sample.
    values.update(
        float(time_s)
        for time_s in model.change_times
        if start < float(time_s) < end
    )
    values.update(model.control_set.tick_boundaries(start, end))

    max_step = float(model.max_step_s)
    if not math.isfinite(max_step) or max_step <= 0.0:
        raise ScheduledResourceError("resource model max_step_s must be finite and positive.")
    span = end - start
    ratio = span / max_step
    if not math.isfinite(ratio) or start + max_step <= start or end - max_step >= end:
        raise ScheduledResourceError("resource model max_step_s is too small to advance the assessment clock.")
    count = max(1, math.ceil(ratio))
    while span / count > max_step:
        # Guard the rare upward rounding case where an exactly-on-limit
        # fractional step compares just above max_step_s.
        count += 1
    if count > 1:
        # Fractional placement preserves the exact endpoint span and avoids
        # accumulating binary rounding from repeated additions of max_step_s.
        values.update(start + span * index / count for index in range(1, count))
    return sorted(value for value in values if start <= value <= end)


def _temperature_values(state: Mapping[str, Any]) -> dict[str, float]:
    """Extract scalar and network node temperatures from one accepted state."""

    values: dict[str, float] = {}
    for key, value in state.items():
        key = str(key)
        if key == "temperature_k":
            name = "__scalar__"
        elif key.startswith("thermal_node.") and key.endswith(".temperature_k"):
            name = key[len("thermal_node.") : -len(".temperature_k")]
        elif key.startswith("thermal_node.") and key.endswith(".peak_temperature_k"):
            # Thermal-network rows retain cumulative node peaks even when a
            # later accepted substep cools the node before the outer endpoint.
            # Use that owner-provided extrema ledger rather than only the
            # final endpoint temperature.
            name = key[len("thermal_node.") : -len(".peak_temperature_k")]
        else:
            continue
        if isinstance(value, (int, float, np.number)) and math.isfinite(float(value)):
            values[name] = max(float(value), values.get(name, float(value)))
    return values


def _active_at_boundaries(
    activities: list[dict[str, Any]], times: Iterable[float],
) -> Iterator[list[dict[str, Any]]]:
    """Sweep sorted half-open activity windows over increasing boundaries."""
    index = 0
    active: list[dict[str, Any]] = []
    for time_s in times:
        active = [item for item in active if item["end_s"] > time_s]
        while index < len(activities) and activities[index]["start_s"] <= time_s:
            if activities[index]["end_s"] > time_s:
                active.append(activities[index])
            index += 1
        yield active


def _activity_load_schedule(
    power: dict[str, Any],
    activities: list[dict[str, Any]],
    loads: Mapping[str, float],
    history_start_s: float,
) -> tuple[set[str], set[str]]:
    """Install aggregate and explicitly named activity load schedules.

    Top-level ``power.load_schedule`` is the legacy aggregate path and has
    replacement semantics in :meth:`SpacecraftResources.demand_at`: after its
    first point it replaces, rather than adds to, ``baseline_load_w``.  Every
    generated point therefore includes baseline.  A mapped controlled load is
    instead scheduled under its stable name and may be thermal-controlled by
    the resource owner.  Its baseline must be zero in this adapter so the
    activity's incremental demand and the named-load ledger remain
    unambiguous.
    """

    controlled_rows = power.get("controlled_loads", ())
    controlled_by_id = {
        str(row["id"]): row for row in controlled_rows if isinstance(row, Mapping) and "id" in row
    }
    mapped_ids = {
        str(item["resource_load_id"])
        for item in activities
        if item.get("resource_load_id") is not None
    }
    unknown = sorted(mapped_ids - set(controlled_by_id))
    if unknown:
        raise ScheduledResourceError(
            "Scheduled activities reference undeclared controlled loads: " + ", ".join(unknown)
        )

    unmapped = [item for item in activities if item.get("resource_load_id") is None]

    def make_points(items: list[dict[str, Any]], baseline_w: float) -> list[dict[str, float]]:
        # Use current demand directly. Signed updates can lose a fractional
        # load or leave a negative residual after shutdown. Two adjacent
        # windows can also overlap by a rounding error within the tolerance.
        changes = {time_s for item in items for time_s in (item["start_s"], item["end_s"])}
        times = sorted(changes | {float(history_start_s)})
        return [
            {"time_s": time_s, "load_w": baseline_w + sum(loads[item["kind"]] for item in active)}
            for time_s, active in zip(times, _active_at_boundaries(items, times), strict=True)
        ]

    baseline = _finite(power.get("baseline_load_w", 0.0), "resource_specs.power.baseline_load_w")
    if baseline < 0.0:
        raise ScheduledResourceError("resource_specs.power.baseline_load_w must be nonnegative.")
    power["load_schedule"] = make_points(unmapped, baseline)

    for load_id in sorted(mapped_ids):
        row = controlled_by_id[load_id]
        row_baseline = _finite(row.get("baseline_load_w", 0.0), f"controlled_loads.{load_id}.baseline_load_w")
        if row_baseline < 0.0:
            raise ScheduledResourceError(f"controlled_loads.{load_id}.baseline_load_w must be nonnegative.")
        if abs(row_baseline) > _EPS:
            raise ScheduledResourceError(
                f"controlled_loads.{load_id}.baseline_load_w must be zero when mapped to a scheduled activity."
            )
        if row.get("load_schedule") or row.get("schedule"):
            raise ScheduledResourceError(
                f"controlled_loads.{load_id}.load_schedule cannot be combined with a scheduled activity binding."
            )
        named = [item for item in activities if item.get("resource_load_id") == load_id]
        row["load_schedule"] = make_points(named, row_baseline)
    return mapped_ids, {item["activity_id"] for item in unmapped}


def validate_scheduled_resource_inputs(
    schedule: Mapping[str, Any] | str | Path,
    history: AnalysisHistory,
    resource_specs: Mapping[str, Any],
    *,
    activity_power_w: Mapping[str, float],
    asset_id: str | None = None,
    attitude_mode: str = "history",
    delivery_deadlines_s: Mapping[str, float] | None = None,
    default_delivery_deadline_s: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Validate a fixed schedule, state history, and resource model inputs."""

    if not isinstance(history, AnalysisHistory):
        raise ScheduledResourceError("history must be an AnalysisHistory.")
    if attitude_mode not in {"history", "identity"}:
        raise ScheduledResourceError("attitude_mode must be history or identity.")
    if delivery_deadlines_s is not None and not isinstance(delivery_deadlines_s, Mapping):
        raise ScheduledResourceError("delivery_deadlines_s must be an object when supplied.")
    if default_delivery_deadline_s is not None:
        default_delivery_deadline_s = _finite(
            default_delivery_deadline_s, "default_delivery_deadline_s"
        )
    payload = _schedule_payload(schedule)
    selected_asset = _text(asset_id or payload.get("asset_id", history.object_id), "asset_id")
    if selected_asset != history.object_id:
        raise ScheduledResourceError("Schedule asset_id must match the supplied history object_id.")
    activities = _activity_rows(
        payload,
        asset_id=selected_asset,
        delivery_deadlines_s=delivery_deadlines_s,
        default_delivery_deadline_s=default_delivery_deadline_s,
    )
    if not activities:
        raise ScheduledResourceError(f"Schedule has no activities for asset {selected_asset!r}.")
    if delivery_deadlines_s is not None:
        activity_opportunity_ids = {item["opportunity_id"] for item in activities}
        unknown_deadlines = sorted(set(delivery_deadlines_s) - activity_opportunity_ids)
        if unknown_deadlines:
            raise ScheduledResourceError(
                "delivery_deadlines_s names unknown or unselected opportunities: "
                + ", ".join(str(item) for item in unknown_deadlines)
            )
    loads = dict(_mapping(activity_power_w, "activity_power_w"))
    if set(loads) != {"observation", "downlink"}:
        raise ScheduledResourceError("activity_power_w must contain observation and downlink.")
    for key, value in loads.items():
        loads[key] = _finite(value, f"activity_power_w.{key}")
        if loads[key] < 0.0:
            raise ScheduledResourceError(f"activity_power_w.{key} must be nonnegative.")
    specs = copy.deepcopy(dict(_mapping(resource_specs, "resource_specs")))
    try:
        _, power = validate_resource_specs(specs)
    except (ValueError, TypeError) as exc:
        raise ScheduledResourceError(f"Invalid resource_specs: {exc}") from exc
    if not power.get("enabled", False):
        raise ScheduledResourceError("resource_specs.power.enabled must be true for scheduled resources.")
    # The evaluator owns the schedule-driven load.  Retaining another
    # top-level load_schedule would make demand_at ambiguous once the first
    # scheduled point replaces baseline demand.  Named controlled-load
    # schedules remain supported because they have their own explicit IDs and
    # thermal policy.
    if power.get("load_schedule"):
        raise ScheduledResourceError(
            "resource_specs.power.load_schedule cannot be supplied to scheduled resources; "
            "activity windows own the aggregate schedule."
        )
    start = float(history.times_s[0])
    # A deadline is an assessment boundary even when no downlink activity is
    # scheduled at that exact time.  Extending the retained horizon to the
    # latest declared deadline makes an undelivered packet an explicit miss;
    # otherwise a deadline after the final activity could be silently omitted
    # from the feasibility result.
    end = max(
        [item["end_s"] for item in activities]
        + [
            item["delivery_deadline_s"]
            for item in activities
            if item.get("delivery_deadline_s") is not None
        ]
    )
    history_start = float(history.times_s[0])
    history_end = float(history.times_s[-1])
    if (
        any(
            history_start - item["start_s"] > _EPS or item["end_s"] - history_end > _EPS
            for item in activities
        )
        or end - history_end > _EPS
    ):
        raise ScheduledResourceError("Schedule activities lie outside the retained history.")
    return payload, activities, {
        "resource_specs": specs,
        "activity_power_w": loads,
        "asset_id": selected_asset,
        "start_s": start,
        "end_s": end,
        "attitude_mode": attitude_mode,
        "delivery_deadlines_s": None if delivery_deadlines_s is None else dict(delivery_deadlines_s),
        "default_delivery_deadline_s": default_delivery_deadline_s,
    }


def assess_scheduled_resources(
    schedule: Mapping[str, Any] | str | Path | None = None,
    history: AnalysisHistory | Mapping[str, Any] | None = None,
    resource_specs: Mapping[str, Any] | None = None,
    *,
    activity_power_w: Mapping[str, float] | None = None,
    asset_id: str | None = None,
    attitude_mode: str = "history",
    sun_pos_eci_km: tuple[float, float, float] | list[float] | None = None,
    environment: Mapping[str, Any] | None = None,
    initial_storage_bytes: float = 0.0,
    delivery_deadlines_s: Mapping[str, float] | None = None,
    default_delivery_deadline_s: float | None = None,
    problem: Mapping[str, Any] | None = None,
    schedule_product: str | Path | None = None,
) -> ScheduledResourceResult:
    """Advance the OEL resource owner across one immutable schedule.

    Resource history rows are interval-end samples.  Activity service is
    allocated after the declared baseline load, then in deterministic temporal
    order.  A complete observation receives its declared data volume.  A
    downlink can deliver only data already produced by completed observations.
    """

    # The lifecycle adapter supplies a single ``problem`` object and a retained
    # schedule product.  Keep that bridge here so direct Python callers can use
    # the explicit typed arguments above without depending on the adapter.
    if problem is not None:
        problem_value = dict(_mapping(problem, "problem"))
        if history is None:
            history = problem_value.get("history")
        if resource_specs is None:
            resource_specs = problem_value.get("resource_specs")
        if activity_power_w is None:
            activity_power_w = problem_value.get("activity_power_w")
        asset_id = asset_id or problem_value.get("asset_id")
        attitude_mode = str(problem_value.get("attitude_mode", attitude_mode))
        if sun_pos_eci_km is None:
            sun_pos_eci_km = problem_value.get("sun_pos_eci_km")
        environment = environment or problem_value.get("environment")
        initial_storage_bytes = problem_value.get("initial_storage_bytes", initial_storage_bytes)
        delivery_deadlines_s = delivery_deadlines_s or problem_value.get("delivery_deadlines_s")
        if default_delivery_deadline_s is None:
            default_delivery_deadline_s = problem_value.get("default_delivery_deadline_s")
    if schedule is None:
        schedule = schedule_product
    if schedule is None or history is None or resource_specs is None or activity_power_w is None:
        raise ScheduledResourceError(
            "scheduled resources require schedule, history, resource_specs, and activity_power_w."
        )
    if not isinstance(history, AnalysisHistory):
        try:
            history = power_history_from_mapping(history)
        except Exception as exc:
            raise ScheduledResourceError(f"Invalid resource history: {exc}") from exc
    payload, activities, options = validate_scheduled_resource_inputs(
        schedule, history, resource_specs, activity_power_w=activity_power_w,
        asset_id=asset_id, attitude_mode=attitude_mode,
        delivery_deadlines_s=delivery_deadlines_s,
        default_delivery_deadline_s=default_delivery_deadline_s,
    )
    start, end = options["start_s"], options["end_s"]
    specs = copy.deepcopy(options["resource_specs"])
    power = specs.setdefault("power", {})
    if "loads" in power:
        power["controlled_loads"] = power.pop("loads")
    loads = options["activity_power_w"]
    # ``load_schedule`` points replace baseline demand, so generated points
    # carry baseline explicitly.  Activity rows may opt into a named
    # controlled load to receive the real thermal-control state machine.
    mapped_load_ids, _aggregate_activity_ids = _activity_load_schedule(
        power, activities, loads, float(history.times_s[0])
    )
    baseline = _finite(power.get("baseline_load_w", 0.0), "resource_specs.power.baseline_load_w")
    specs["power"] = power
    try:
        model = SpacecraftResources.from_specs(specs)
    except (ValueError, TypeError) as exc:
        raise ScheduledResourceError(f"Could not construct resource model: {exc}") from exc
    if model is None:
        raise ScheduledResourceError("resource_specs must enable a spacecraft resource model.")
    history_semantic_sha256 = _digest(_history_payload(history))
    state = _state(history, start, attitude_mode=options["attitude_mode"], side="right")
    state.resource_state = model.initial_state(start)
    initial_resource_state = dict(state.resource_state)
    if environment is not None and not isinstance(environment, Mapping):
        raise ScheduledResourceError("environment must be an object when supplied.")
    environment_value = copy.deepcopy(dict(environment or {}))
    # A fixed position overrides both the epoch provider and a declared
    # direction in the shared Sun resolver. Retain the legacy default (and
    # evidence identity) only when neither input has been supplied.
    if not {"jd_utc", "jd_utc_start", "sun_dir_eci", "sun_dir_eci_unit"}.intersection(environment_value):
        environment_value.setdefault("sun_pos_eci_km", [AU_KM, 0.0, 0.0])
    if sun_pos_eci_km is not None:
        environment_value["sun_pos_eci_km"] = list(sun_pos_eci_km)
    environment_value.setdefault("srp_shadow_model", "none")
    environment_value.setdefault("srp", False)
    initial_storage = _finite(initial_storage_bytes, "initial_storage_bytes")
    if initial_storage < 0.0:
        raise ScheduledResourceError("initial_storage_bytes must be nonnegative.")
    schedule_capacity = math.inf
    schedule_resources = payload.get("resource_summary")
    if isinstance(schedule_resources, Mapping):
        schedule_asset_resources = schedule_resources.get(options["asset_id"])
        if isinstance(schedule_asset_resources, Mapping):
            schedule_initial = _finite(
                schedule_asset_resources.get("initial_storage_bytes"),
                "schedule.resource_summary.initial_storage_bytes",
            )
            schedule_capacity = _finite(
                schedule_asset_resources.get("storage_capacity_bytes"),
                "schedule.resource_summary.storage_capacity_bytes",
            )
            if not math.isclose(initial_storage, schedule_initial, abs_tol=1.0e-12, rel_tol=0.0):
                raise ScheduledResourceError(
                    "initial_storage_bytes must match the retained mission-schedule asset ledger."
                )
            if initial_storage > schedule_capacity + _EPS:
                raise ScheduledResourceError("initial_storage_bytes exceeds the retained storage capacity.")
    resource_problem_sha256 = _digest(
        {
            "asset_id": options["asset_id"],
            "activity_power_w": dict(loads),
            "resource_specs": options["resource_specs"],
            "history_semantic_sha256": history_semantic_sha256,
            "attitude_mode": options["attitude_mode"],
            "environment": environment_value,
            "initial_storage_bytes": initial_storage,
            "delivery_deadlines_s": options["delivery_deadlines_s"],
            "default_delivery_deadline_s": options["default_delivery_deadline_s"],
        }
    )
    problem_semantic_sha256 = _digest(
        {
            "schedule_semantic_sha256": str(payload["schedule_semantic_sha256"]),
            "resource_specs_sha256": _digest(specs),
            "history_semantic_sha256": history_semantic_sha256,
            "resource_problem_sha256": resource_problem_sha256,
            "asset_id": options["asset_id"],
            "delivery_deadlines_s": options["delivery_deadlines_s"],
            "default_delivery_deadline_s": options["default_delivery_deadline_s"],
        }
    )
    rows: list[dict[str, Any]] = []
    timeline = _resource_timeline(activities, history, model, start, end)
    windows = _active_at_boundaries(activities, timeline)
    for left, right, active in zip(timeline, timeline[1:], windows):
        if right <= left:
            continue
        following = _state(
            history,
            right,
            attitude_mode=options["attitude_mode"],
            side="left",
        )
        following.resource_state = None
        # The outer grid already contains every owner-known accepted boundary;
        # disabling a second opaque regular subdivision keeps one retained row
        # per actual assessment interval.  Model-specific discontinuities are
        # still split by SpacecraftResources.advance itself.
        try:
            row = model.advance(state, following, environment_value, right - left, subdivide=False)
        except (ArithmeticError, RuntimeError, TypeError, ValueError) as exc:
            raise ScheduledResourceError(
                f"SpacecraftResources could not advance interval [{left}, {right}]: {exc}"
            ) from exc
        row = {str(key): float(value) if isinstance(value, (int, float, np.number)) else value for key, value in row.items()}
        row["time_s"] = float(right)
        row["interval_start_s"] = float(left)
        row["active_activity_ids"] = [item["activity_id"] for item in active]
        rows.append(row)
        # Re-query the post-event trajectory side at the next interval start,
        # while carrying only the accepted resource state across the event.
        state = _state(
            history,
            right,
            attitude_mode=options["attitude_mode"],
            side="right",
        )
        state.resource_state = row
    if not rows:
        raise ScheduledResourceError("Schedule produced no resource intervals.")

    aggregate: dict[str, dict[str, float]] = {}
    records: list[ScheduledActivityResult] = []
    for item in activities:
        aggregate[item["activity_id"]] = {
            "requested_energy_wh": 0.0, "served_energy_wh": 0.0,
            "unmet_energy_wh": 0.0, "served_duration_s": 0.0,
            "limiting_reason": None, "limiting_event": None, "limiting_time_s": None,
        }
    by_id = {item["activity_id"]: item for item in activities}
    for row in rows:
        if not row["active_activity_ids"]:
            continue
        left, right = float(row["interval_start_s"]), float(row["time_s"])
        duration = right - left
        total_served = max(0.0, float(row.get("load_served_w", 0.0)))
        housekeeping_served = max(0.0, float(row.get("housekeeping_served_w", 0.0)))
        named_served = {
            load_id: max(
                0.0,
                float(row.get(f"resource_load.{load_id}.load_served_w", 0.0)),
            )
            for load_id in mapped_load_ids
        }
        # Only the baseline row can serve an unmapped activity. Explicit
        # heaters are separately allocated loads, including when they have
        # higher priority than the baseline.
        all_named_served = sum(
            max(0.0, float(row.get(f"resource_load.{load.identifier}.load_served_w", 0.0)))
            + max(0.0, float(row.get(f"resource_control.heater.{load.identifier}.served_w", 0.0)))
            for load in model.control_set.loads
        )
        aggregate_served = max(0.0, total_served - housekeeping_served - all_named_served)
        remaining = max(0.0, aggregate_served - min(baseline, aggregate_served))
        for activity_id in row["active_activity_ids"]:
            item = by_id[activity_id]
            requested = loads[item["kind"]]
            load_id = item.get("resource_load_id")
            if load_id is not None:
                # The named-load row already includes actual electrical and
                # thermal withholding.  It is the only source allowed to
                # credit an explicitly bound activity.
                provided = min(requested, named_served.get(str(load_id), 0.0))
            else:
                provided = min(requested, remaining)
                remaining -= provided
            # Allocating a fractional load after a large baseline can lose
            # a bus-scale rounding bit on either the named or aggregate path.
            # Preserve genuine bus shortfalls and thermal withholding.
            if (
                0.0 < provided < requested
                and requested - provided <= math.ulp(total_served)
                and row["unmet_load_w"] == 0.0
                and (load_id is None or row[f"resource_load.{load_id}.withheld_load_w"] == 0.0)
            ):
                provided = requested
            value = aggregate[item["activity_id"]]
            value["requested_energy_wh"] += requested * duration / 3600.0
            value["served_energy_wh"] += provided * duration / 3600.0
            value["unmet_energy_wh"] += max(0.0, requested - provided) * duration / 3600.0
            if provided >= requested - _EPS:
                value["served_duration_s"] += duration
            elif value["limiting_reason"] is None:
                if load_id is not None:
                    control_prefix = f"resource_control.{load_id}."
                    withheld = float(row.get(f"resource_load.{load_id}.withheld_load_w", 0.0))
                    if withheld > _EPS:
                        control = next(
                            (
                                control_row.get("thermal_control", {})
                                for control_row in power.get("controlled_loads", ())
                                if isinstance(control_row, Mapping) and control_row.get("id") == load_id
                            ),
                            {},
                        )
                        response = str(control.get("response", "suspend"))
                        event_code = float(row.get(control_prefix + "last_event_code", 0.0))
                        event = "thermal_trip" if event_code == 1.0 else (
                            "thermal_restart" if event_code == 2.0 else f"thermal_{response}"
                        )
                        value["limiting_reason"] = f"thermal_{response}"
                        value["limiting_event"] = event
                        # The observed threshold crossing can precede the
                        # controller action, or refer to a pending restart.
                        value["limiting_time_s"] = float(row.get(control_prefix + "last_event_time_s", left))
                if value["limiting_reason"] is None:
                    value["limiting_reason"] = "unmet_power"
                    value["limiting_event"] = "electrical_shortfall"
                    value["limiting_time_s"] = float(left)
    for item in activities:
        value = aggregate[item["activity_id"]]
        duration = item["end_s"] - item["start_s"]
        requested_energy = value["requested_energy_wh"]
        # The timeline covers every in-bounds activity window. If all of its
        # intervals received full service, use the original endpoints. Summing
        # rounded subintervals can otherwise strand a fraction of a byte in
        # the recorder and block a later product at exact capacity.
        if value["limiting_reason"] is None and start <= item["start_s"] and item["end_s"] <= end:
            value["served_duration_s"] = duration
        fraction = 1.0 if duration <= 0 else min(1.0, max(0.0, value["served_duration_s"] / duration))
        complete = fraction >= 1.0 - 1.0e-10 and value["unmet_energy_wh"] <= 1.0e-9
        data_planned = item["data_produced_bytes"] if item["kind"] == "observation" else 0.0
        records.append(
            ScheduledActivityResult(
                activity_id=item["activity_id"], opportunity_id=item["opportunity_id"], asset_id=item["asset_id"],
                kind=item["kind"], start_s=item["start_s"], end_s=item["end_s"],
                requested_load_w=loads[item["kind"]], requested_energy_wh=requested_energy,
                served_energy_wh=value["served_energy_wh"], unmet_energy_wh=value["unmet_energy_wh"],
                served_duration_s=value["served_duration_s"], requested_duration_s=duration,
                service_fraction=fraction, data_planned_bytes=data_planned,
                data_realized_bytes=data_planned if complete and item["kind"] == "observation" else 0.0,
                disposition="completed" if complete else "interrupted",
                limiting_reason=None if complete else (
                    value["limiting_reason"]
                    or ("unmet_power" if value["unmet_energy_wh"] > 1.0e-9 else "partial_service")
                ),
                limiting_event=None if complete else value["limiting_event"],
                limiting_time_s=None if complete else value["limiting_time_s"],
                delivery_deadline_s=item.get("delivery_deadline_s"),
                station_id=item.get("station_id"),
                target_id=item.get("target_id"),
                source_product_sha256=item.get("source_product_sha256"),
            )
        )
    records.sort(key=lambda item: (item.start_s, item.end_s, item.activity_id))

    # Recompute delivery from realized activity outcomes in time order.  A
    # partial observation never enters the packet ledger.  Initial storage is
    # an explicit FIFO source so an early downlink cannot accidentally credit a
    # later observation.
    initial_storage_id = _initial_storage_id({item["opportunity_id"] for item in activities})
    storage_peak = initial_storage
    packets: list[dict[str, Any]] = []
    # The evidence ledger is append-only. Storage includes even expired
    # packets, whereas a future link need only visit the transferable suffix.
    stored: OrderedDict[int, dict[str, Any]] = OrderedDict()
    first_transferable = 0
    whole_bytes: float | None = 0.0

    def enqueue(packet: dict[str, Any]) -> None:
        nonlocal whole_bytes
        size = packet["remaining_bytes"]
        if size != 0.0:
            stored[len(packets)] = packet
            # Incremental accounting is exact for bounded whole bytes only.
            # On any fraction or large total, fall back until the next drain.
            if whole_bytes is not None:
                total = whole_bytes + size
                whole_bytes = total if size.is_integer() and total < 2.0**53 else None
        packets.append(packet)

    if initial_storage > _EPS:
        enqueue({
            "opportunity_id": initial_storage_id,
            "produced_bytes": initial_storage,
            "remaining_bytes": initial_storage,
            "delivered_bytes": 0.0,
            "delivery_deadline_s": None,
            "delivery_time_s": None,
        })
    for index, (record, item) in enumerate(zip(records, activities, strict=True)):
        if record.kind == "observation":
            if record.data_realized_bytes > _EPS:
                # Planned downlinks can fail or expire. Check actual FIFO occupancy
                # at observation completion before admitting a whole product.
                occupied = whole_bytes
                if occupied is None:
                    # Keep the original order and every nonzero balance, even
                    # those smaller than the delivery reporting tolerance.
                    occupied = sum(float(packet["remaining_bytes"]) for packet in stored.values())
                after = occupied + record.data_realized_bytes
                if after > schedule_capacity + _EPS:
                    record = replace(
                        record, data_realized_bytes=0.0, disposition="interrupted",
                        limiting_reason="storage_capacity", limiting_event="storage_capacity",
                        limiting_time_s=record.end_s,
                    )
                    records[index] = record
                else:
                    storage_peak = max(storage_peak, after)
            enqueue({
                "opportunity_id": record.opportunity_id,
                "produced_bytes": record.data_realized_bytes,
                "remaining_bytes": record.data_realized_bytes,
                "delivered_bytes": 0.0,
                "delivery_deadline_s": record.delivery_deadline_s,
                "delivery_time_s": None,
            })
            continue
        available = max(0.0, item["data_downlinked_bytes"] * record.service_fraction)
        allocated = 0.0
        for slot in range(first_transferable, len(packets)):
            if available - allocated <= _EPS:
                break
            packet = packets[slot]
            deadline = packet.get("delivery_deadline_s")
            if deadline is not None and record.end_s - float(deadline) > _EPS:
                # This packet has missed its declared deadline.  Retaining it
                # as undelivered prevents a later downlink from laundering the
                # miss into a successful delivery. Only starts are guaranteed
                # monotone when adjacent windows overlap within tolerance.
                if slot == first_transferable and record.start_s - float(deadline) > _EPS:
                    first_transferable += 1
                continue
            # Compare packet boundaries on the original link scale. Deducting
            # a large initial fill first can strand a fractional byte even
            # when the retained transfer exactly matches the queued volume.
            remaining = float(packet["remaining_bytes"])
            amount = remaining if allocated + remaining <= available else available - allocated
            packet["remaining_bytes"] = remaining - amount
            packet["delivered_bytes"] = float(packet["delivered_bytes"]) + amount
            if amount > _EPS:
                packet["delivery_time_s"] = float(record.end_s)
            allocated += amount
            if whole_bytes is not None:
                whole_bytes = whole_bytes - amount if amount.is_integer() else None
            if packet["remaining_bytes"] == 0.0:
                stored.pop(slot, None)
                if slot == first_transferable:
                    first_transferable += 1
        if not stored:
            whole_bytes = 0.0
    final_deliveries = tuple(
        ScheduledDeliveryResult(
            opportunity_id=str(packet["opportunity_id"]), asset_id=options["asset_id"],
            produced_bytes=float(packet["produced_bytes"]),
            delivered_bytes=float(packet["delivered_bytes"]),
            undelivered_bytes=max(0.0, float(packet["remaining_bytes"])),
            fully_delivered=(
                float(packet["produced_bytes"]) > _EPS
                and float(packet["remaining_bytes"]) <= _EPS
            ),
            delivery_deadline_s=(
                None
                if packet.get("delivery_deadline_s") is None
                else float(packet["delivery_deadline_s"])
            ),
            delivery_time_s=(
                None
                if packet.get("delivery_time_s") is None
                else float(packet["delivery_time_s"])
            ),
        )
        for packet in packets
    )
    initial_storage_delivered = sum(
        item.delivered_bytes for item in final_deliveries if item.opportunity_id == initial_storage_id
    )
    data_produced = sum(
        item.produced_bytes for item in final_deliveries if item.opportunity_id != initial_storage_id
    )
    data_delivered = sum(item.delivered_bytes for item in final_deliveries)
    data_undelivered = sum(item.undelivered_bytes for item in final_deliveries)
    delivery_deadline_misses = sum(
        item.produced_bytes > _EPS
        and item.delivery_deadline_s is not None
        and float(item.delivery_deadline_s) - end <= _EPS
        and item.undelivered_bytes > _EPS
        for item in final_deliveries
    )
    missed_opportunity_ids = {
        item.opportunity_id
        for item in final_deliveries
        if (
            item.opportunity_id != initial_storage_id
            and item.produced_bytes > _EPS
            and item.delivery_deadline_s is not None
            and float(item.delivery_deadline_s) - end <= _EPS
            and item.undelivered_bytes > _EPS
        )
    }
    if missed_opportunity_ids:
        records = [
            replace(
                item,
                disposition="missed",
                limiting_reason="delivery_deadline",
                limiting_event="delivery_deadline",
                limiting_time_s=item.delivery_deadline_s,
            )
            if item.opportunity_id in missed_opportunity_ids and item.disposition == "completed"
            else item
            for item in records
        ]
    temperature_peaks: dict[str, float] = {}
    for name, value in _temperature_values(initial_resource_state).items():
        temperature_peaks[name] = value
    for row in rows:
        for name, value in _temperature_values(row).items():
            temperature_peaks[name] = max(value, temperature_peaks.get(name, value))
    temperatures = list(temperature_peaks.values())
    battery = [
        float(initial_resource_state[key])
        for key in ("battery_soc_fraction", "battery_soc")
        if key in initial_resource_state
    ]
    for row in rows:
        for key in ("battery_soc_fraction", "battery_soc"):
            if key in row:
                battery.append(float(row[key]))
                break
    unmet = sum(item.unmet_energy_wh for item in records)
    all_complete = all(item.disposition == "completed" for item in records)
    event_times = {
        float(value)
        for item in activities
        for value in (item["start_s"], item["end_s"])
    }
    event_times.update(
        float(item["delivery_deadline_s"])
        for item in activities
        if item.get("delivery_deadline_s") is not None
    )
    for event in history.events:
        sample_time = float(history.times_s[event.sample_index])
        if start <= sample_time <= end:
            event_times.add(sample_time)
    event_times.update(
        float(value) for value in model.change_times
        if start <= float(value) <= end
    )
    for row in rows:
        for key, value in row.items():
            if str(key).endswith(".last_event_time_s") and isinstance(value, (int, float, np.number)):
                if start <= float(value) <= end:
                    event_times.add(float(value))
        for event in row.get("resource_events", ()):
            if isinstance(event, Mapping) and isinstance(event.get("time_s"), (int, float, np.number)):
                event_time = float(event["time_s"])
                if start <= event_time <= end:
                    event_times.add(event_time)
    summary = {
        "status": "completed",
        "feasibility": (
            "feasible"
            if all_complete and unmet <= 1.0e-9 and delivery_deadline_misses == 0
            else "infeasible"
        ),
        "asset_id": options["asset_id"],
        "schedule_semantic_sha256": str(payload["schedule_semantic_sha256"]),
        "resource_specs_sha256": _digest(specs),
        "history_semantic_sha256": history_semantic_sha256,
        "resource_problem_sha256": resource_problem_sha256,
        "problem_semantic_sha256": problem_semantic_sha256,
        "delivery_deadlines_s": options["delivery_deadlines_s"],
        "default_delivery_deadline_s": options["default_delivery_deadline_s"],
        "planned_activity_count": len(records),
        "completed_activity_count": sum(item.disposition == "completed" for item in records),
        "interrupted_activity_count": sum(item.disposition == "interrupted" for item in records),
        "missed_activity_count": sum(item.disposition == "missed" for item in records),
        "total_requested_energy_wh": sum(item.requested_energy_wh for item in records),
        "total_served_energy_wh": sum(item.served_energy_wh for item in records),
        "total_unmet_energy_wh": unmet,
        "data_produced_bytes": data_produced,
        "data_delivered_bytes": data_delivered,
        "data_undelivered_bytes": data_undelivered,
        "initial_storage_bytes": initial_storage,
        "initial_storage_delivered_bytes": initial_storage_delivered,
        "final_storage_bytes": data_undelivered,
        "delivery_deadline_miss_count": int(delivery_deadline_misses),
        "storage_peak_bytes": storage_peak,
        "minimum_battery_soc": min(battery) if battery else None,
        "minimum_battery_soc_fraction": min(battery) if battery else None,
        "peak_temperature_k": max(temperatures) if temperatures else None,
        "peak_temperature_by_node_k": temperature_peaks,
        "resource_sample_count": len(rows),
        "event_count": len(event_times),
        "claim_limits": [
            "Fixed schedule assessment does not reschedule or optimize activities.",
            "Resource and thermal results are model-dependent and use the supplied state history and resource specifications.",
            "A completed activity is evidence of modeled service, not payload quality or operational authorization.",
        ],
    }
    return ScheduledResourceResult(
        schedule_semantic_sha256=str(payload["schedule_semantic_sha256"]),
        resource_specs_sha256=_digest(specs), asset_id=options["asset_id"], history=tuple(rows),
        activities=tuple(records), deliveries=final_deliveries, summary=summary,
        problem_semantic_sha256=problem_semantic_sha256,
        history_semantic_sha256=history_semantic_sha256,
        resource_problem_sha256=resource_problem_sha256,
    )


def write_scheduled_resource_artifacts(result: ScheduledResourceResult, output_dir: str | Path) -> Path:
    """Write a small atomic evidence packet for one scheduled assessment."""

    requested_destination = Path(output_dir).expanduser()
    if requested_destination.exists() or requested_destination.is_symlink():
        raise ScheduledResourceError("output_dir must be absent and must not be a symbolic link.")
    destination = requested_destination.resolve()
    if destination.exists() or destination.is_symlink():
        raise ScheduledResourceError("output_dir must be absent and must not be a symbolic link.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.building-", dir=destination.parent))
    try:
        (staging / "scheduled_resources_evidence.json").write_text(
            json.dumps(result.to_mapping(), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        (staging / "scheduled_resources_history.json").write_text(
            json.dumps(list(result.history), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        with (staging / "scheduled_resources_activities.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(asdict(result.activities[0])) if result.activities else ("activity_id",))
            writer.writeheader()
            writer.writerows(asdict(item) for item in result.activities)
        artifact_receipts = []
        for artifact in sorted(staging.iterdir(), key=lambda path: path.name):
            content = artifact.read_bytes()
            artifact_receipts.append({
                "path": artifact.name,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            })
        manifest = {
            "schema_version": SCHEDULED_RESOURCE_MANIFEST_SCHEMA,
            "result_semantic_sha256": result.result_semantic_sha256,
            "problem_semantic_sha256": result.problem_semantic_sha256,
            "schedule_semantic_sha256": result.schedule_semantic_sha256,
            "resource_specs_sha256": result.resource_specs_sha256,
            "history_semantic_sha256": result.history_semantic_sha256,
            "resource_problem_sha256": result.resource_problem_sha256,
            "asset_id": result.asset_id,
            "artifacts": artifact_receipts,
            "files": sorted(
                [item.name for item in staging.iterdir()]
                + ["scheduled_resources_manifest.json"]
            ),
        }
        (staging / "scheduled_resources_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        os.rename(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def _check_delivery_deadlines(evidence: Mapping[str, Any], by_opportunity: dict[str, dict[str, Any]]) -> None:
    """Check explicit overrides without substituting defaults for inline deadlines."""
    for key in ("delivery_deadlines_s", "default_delivery_deadline_s"):
        if evidence.get(key) != evidence["summary"].get(key):
            raise ScheduledResourceError(f"Scheduled-resource summary {key} disagrees with the problem.")
    overrides = evidence.get("delivery_deadlines_s")
    if overrides is None:
        return
    for opportunity_id, value in _mapping(overrides, "delivery_deadlines_s").items():
        activity = by_opportunity.get(opportunity_id)
        if activity is None or activity["delivery_deadline_s"] is None or not math.isclose(
            _finite(activity["delivery_deadline_s"], "delivery_deadline_s"),
            _finite(value, f"delivery_deadlines_s.{opportunity_id}"),
            abs_tol=_EPS,
            rel_tol=0.0,
        ):
            raise ScheduledResourceError(
                f"Scheduled-resource deadline override for {opportunity_id!r} disagrees with the activity."
            )


def inspect_scheduled_resource_artifacts(output_dir: str | Path) -> dict[str, Any]:
    """Verify an evidence packet without rerunning the resource model."""

    root = Path(output_dir).expanduser().resolve()
    expected = {
        "scheduled_resources_activities.csv",
        "scheduled_resources_evidence.json",
        "scheduled_resources_history.json",
        "scheduled_resources_manifest.json",
    }
    if not root.is_dir() or {item.name for item in root.iterdir()} != expected:
        raise ScheduledResourceError("Scheduled-resource artifact inventory is incomplete.")
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        if path.is_symlink() or not path.is_file():
            raise ScheduledResourceError(f"Scheduled-resource artifact {path.name} must be a regular file.")
        if path.stat().st_size > _MAX_JSON_BYTES:
            raise ScheduledResourceError(f"Scheduled-resource artifact {path.name} exceeds the size bound.")
    evidence = _read_json(root / "scheduled_resources_evidence.json", "scheduled resource evidence")
    manifest = _read_json(root / "scheduled_resources_manifest.json", "scheduled resource manifest")
    if not isinstance(evidence, dict) or not isinstance(manifest, dict):
        raise ScheduledResourceError("Scheduled-resource evidence and manifest must be objects.")
    if evidence.get("schema_version") != SCHEDULED_RESOURCE_EVIDENCE_SCHEMA:
        raise ScheduledResourceError("Unsupported scheduled-resource evidence schema.")
    if manifest.get("schema_version") != SCHEDULED_RESOURCE_MANIFEST_SCHEMA:
        raise ScheduledResourceError("Unsupported scheduled-resource manifest schema.")
    if manifest.get("files") != sorted(expected):
        raise ScheduledResourceError("Scheduled-resource manifest file inventory differs.")
    receipts = manifest.get("artifacts")
    if not isinstance(receipts, list):
        raise ScheduledResourceError("Scheduled-resource manifest requires artifact receipts.")
    receipt_paths: set[str] = set()
    for receipt in receipts:
        if not isinstance(receipt, dict) or set(receipt) != {"path", "bytes", "sha256"}:
            raise ScheduledResourceError("Scheduled-resource artifact receipts are malformed.")
        relative = Path(str(receipt["path"]))
        if relative.is_absolute() or len(relative.parts) != 1 or relative.name in {"", ".", ".."}:
            raise ScheduledResourceError("Scheduled-resource receipt paths must be simple filenames.")
        if relative.name == "scheduled_resources_manifest.json" or relative.name in receipt_paths:
            raise ScheduledResourceError("Scheduled-resource manifest receipt inventory is invalid.")
        receipt_paths.add(relative.name)
        expected_bytes = receipt["bytes"]
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            raise ScheduledResourceError(f"Scheduled-resource receipt size for {relative.name} is invalid.")
        try:
            content = read_regular_file_nofollow(root / relative, max_bytes=_MAX_JSON_BYTES)
        except OSError as exc:
            raise ScheduledResourceError(f"Could not read scheduled-resource artifact {relative.name}: {exc}") from exc
        digest = str(receipt["sha256"])
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ScheduledResourceError(f"Scheduled-resource receipt digest for {relative.name} is invalid.")
        if len(content) != expected_bytes or hashlib.sha256(content).hexdigest() != digest:
            raise ScheduledResourceError(f"Scheduled-resource artifact receipt mismatch for {relative.name}.")
    if receipt_paths != expected - {"scheduled_resources_manifest.json"}:
        raise ScheduledResourceError("Scheduled-resource manifest receipts do not cover the artifact inventory.")
    if evidence.get("result_semantic_sha256") != manifest.get("result_semantic_sha256"):
        raise ScheduledResourceError("Scheduled-resource result digest differs from manifest.")
    for field in (
        "schedule_semantic_sha256",
        "resource_specs_sha256",
        "problem_semantic_sha256",
        "history_semantic_sha256",
        "resource_problem_sha256",
        "asset_id",
    ):
        if evidence.get(field) != manifest.get(field):
            raise ScheduledResourceError(f"Scheduled-resource {field} differs from manifest.")
    history = _read_json(root / "scheduled_resources_history.json", "scheduled resource history")
    if not isinstance(history, list):
        raise ScheduledResourceError("Scheduled-resource history must be an array.")
    if evidence.get("history") != history:
        raise ScheduledResourceError("Retained scheduled-resource history differs from evidence.")

    # Recompute the semantic identities and deterministic derived files from
    # the retained packet.  A tampered manifest or matching hash receipt is not
    # sufficient: the evidence itself must still agree with its activities,
    # deliveries, history and summary.
    try:
        expected_problem_digest = _digest({
            "schedule_semantic_sha256": evidence["schedule_semantic_sha256"],
            "resource_specs_sha256": evidence["resource_specs_sha256"],
            "history_semantic_sha256": evidence["history_semantic_sha256"],
            "resource_problem_sha256": evidence["resource_problem_sha256"],
            "asset_id": evidence["asset_id"],
            "delivery_deadlines_s": evidence.get("delivery_deadlines_s"),
            "default_delivery_deadline_s": evidence.get("default_delivery_deadline_s"),
        })
        expected_result_digest = _digest({
            "schedule_semantic_sha256": evidence["schedule_semantic_sha256"],
            "resource_specs_sha256": evidence["resource_specs_sha256"],
            "asset_id": evidence["asset_id"],
            "history_semantic_sha256": evidence["history_semantic_sha256"],
            "resource_problem_sha256": evidence["resource_problem_sha256"],
            "history": evidence["history"],
            "activities": evidence["activities"],
            "deliveries": evidence["deliveries"],
            "summary": evidence["summary"],
            "problem_semantic_sha256": evidence.get("problem_semantic_sha256"),
        })
    except (KeyError, TypeError, ValueError) as exc:
        raise ScheduledResourceError(f"Scheduled-resource evidence identity fields are incomplete: {exc}") from exc
    if evidence.get("problem_semantic_sha256") != expected_problem_digest:
        raise ScheduledResourceError("Scheduled-resource problem digest does not recompute.")
    if evidence.get("result_semantic_sha256") != expected_result_digest:
        raise ScheduledResourceError("Scheduled-resource result digest does not recompute.")

    activities = evidence.get("activities")
    deliveries = evidence.get("deliveries")
    summary = evidence.get("summary")
    if not isinstance(activities, list) or not isinstance(deliveries, list) or not isinstance(summary, dict):
        raise ScheduledResourceError("Scheduled-resource evidence derived sections are malformed.")
    activity_fields = set(ScheduledActivityResult.__dataclass_fields__)
    delivery_fields = set(ScheduledDeliveryResult.__dataclass_fields__)
    summary_fields = {
        "planned_activity_count", "total_requested_energy_wh", "total_served_energy_wh",
        "total_unmet_energy_wh", "data_produced_bytes", "data_delivered_bytes",
        "data_undelivered_bytes",
    }
    try:
        planned = summary.get("planned_activity_count")
        if type(planned) is not int or planned != len(activities):
            raise ScheduledResourceError("Scheduled-resource summary activity count disagrees with evidence.")
        if not summary_fields.issubset(summary):
            missing = ", ".join(sorted(summary_fields - set(summary)))
            raise ScheduledResourceError(f"Scheduled-resource summary is missing: {missing}.")
        for index, item in enumerate(activities):
            if not isinstance(item, dict) or set(item) != activity_fields:
                raise ScheduledResourceError(
                    f"Scheduled-resource activity {index} does not match its declared fields."
                )
        for index, item in enumerate(deliveries):
            if not isinstance(item, dict) or set(item) != delivery_fields:
                raise ScheduledResourceError(
                    f"Scheduled-resource delivery {index} does not match its declared fields."
                )
        for name in ("requested_energy_wh", "served_energy_wh", "unmet_energy_wh"):
            actual = sum(float(item[name]) for item in activities)
            if not math.isclose(actual, float(summary[f"total_{name}"]), rel_tol=1.0e-10, abs_tol=1.0e-10):
                raise ScheduledResourceError(f"Scheduled-resource summary {name} does not reconcile.")
        by_opportunity = {item["opportunity_id"]: item for item in activities}
        if len(by_opportunity) != len(activities):
            raise ScheduledResourceError("Scheduled-resource delivery source IDs must be unique.")
        _check_delivery_deadlines(evidence, by_opportunity)
        initial_storage_id = _initial_storage_id(set(by_opportunity))
        # The FIFO ledger credits a transfer at the served link's exact endpoint.
        served_links = [
            item["end_s"] for item in activities
            if item["kind"] == "downlink" and float(item["service_fraction"]) > 0.0
        ]
        link_ends = set(served_links)
        sources = {
            item["opportunity_id"]: (item["data_realized_bytes"], item["delivery_deadline_s"])
            for item in activities if item["kind"] == "observation"
        }
        initial_storage = _finite(summary["initial_storage_bytes"], "initial_storage_bytes")
        if initial_storage < 0.0:
            raise ScheduledResourceError("Scheduled-resource initial_storage_bytes must be nonnegative.")
        if initial_storage > _EPS:
            sources[initial_storage_id] = (initial_storage, None)
        missed_packets = set()
        for packet in deliveries:
            source = sources.pop(packet["opportunity_id"], None)
            deadline = packet["delivery_deadline_s"]
            if source != (packet["produced_bytes"], deadline) or packet["asset_id"] != evidence["asset_id"]:
                raise ScheduledResourceError("Scheduled-resource delivery disagrees with its source.")
            produced = _finite(packet["produced_bytes"], "produced_bytes")
            delivered = _finite(packet["delivered_bytes"], "delivered_bytes")
            remaining = _finite(packet["undelivered_bytes"], "undelivered_bytes")
            if min(produced, delivered, remaining) < 0.0:
                raise ScheduledResourceError("Scheduled-resource packet balance must be nonnegative.")
            # Each served link can add to delivered and subtract from remaining
            # once. Allow a combined unit of rounding at packet scale per link.
            tolerance = len(served_links) * math.ulp(max(produced, delivered, remaining))
            if abs(math.fsum((-produced, delivered, remaining))) > tolerance:
                raise ScheduledResourceError("Scheduled-resource packet balance does not reconcile.")
            time_s = packet["delivery_time_s"]
            transferred = delivered > _EPS
            if (time_s is not None) != transferred:
                raise ScheduledResourceError("Scheduled-resource delivery time disagrees with transferred bytes.")
            if time_s is not None:
                time_s = _finite(time_s, "delivery_time_s")
                if deadline is not None and time_s - _finite(deadline, "delivery_deadline_s") > _EPS:
                    raise ScheduledResourceError("Scheduled-resource packet was delivered after its deadline.")
                observation = by_opportunity.get(packet["opportunity_id"])
                if observation is not None and float(observation["end_s"]) - time_s > _EPS:
                    raise ScheduledResourceError("Scheduled-resource packet was delivered before production.")
                if time_s not in link_ends:
                    raise ScheduledResourceError("Scheduled-resource delivery time must match a served downlink end.")
            if packet["fully_delivered"] is not (produced > _EPS and remaining <= _EPS):
                raise ScheduledResourceError("Scheduled-resource fully_delivered disagrees with packet balance.")
            # Every declared deadline is included in the assessment horizon.
            if deadline is not None and produced > _EPS and remaining > _EPS:
                missed_packets.add(packet["opportunity_id"])
        if sources:
            raise ScheduledResourceError("Scheduled-resource delivery records are missing for packet sources.")
        missed_activities = {
            item["opportunity_id"] for item in activities
            if item["kind"] == "observation" and item["disposition"] == "missed"
        }
        dispositions = [item["disposition"] for item in activities]
        if not activities or not history or set(dispositions) - {"completed", "interrupted", "missed"}:
            raise ScheduledResourceError("Scheduled-resource assessment has missing or invalid outcomes.")
        if missed_packets != missed_activities or len(missed_packets) != dispositions.count("missed"):
            raise ScheduledResourceError("Scheduled-resource missed opportunities disagree with deliveries.")
        counts = {
            "completed_activity_count": dispositions.count("completed"),
            "interrupted_activity_count": dispositions.count("interrupted"),
            "missed_activity_count": dispositions.count("missed"),
            "delivery_deadline_miss_count": len(missed_packets),
            "resource_sample_count": len(history),
        }
        for name, expected_count in counts.items():
            count = summary.get(name)
            if type(count) is not int or count != expected_count:
                raise ScheduledResourceError(f"Scheduled-resource summary {name} does not reconcile.")
        feasible = (
            counts["completed_activity_count"] == len(activities)
            and sum(float(item["unmet_energy_wh"]) for item in activities) <= 1.0e-9
        )
        if summary.get("feasibility") != ("feasible" if feasible else "infeasible"):
            raise ScheduledResourceError("Scheduled-resource summary feasibility does not reconcile.")
        delivery_totals = {
            "data_produced_bytes": sum(
                float(item["produced_bytes"])
                for item in deliveries
                if item["opportunity_id"] != initial_storage_id
            ),
            "data_delivered_bytes": sum(float(item["delivered_bytes"]) for item in deliveries),
            "data_undelivered_bytes": sum(float(item["undelivered_bytes"]) for item in deliveries),
        }
        delivery_totals["final_storage_bytes"] = delivery_totals["data_undelivered_bytes"]
        delivery_totals["initial_storage_delivered_bytes"] = sum(
            float(item["delivered_bytes"]) for item in deliveries
            if item["opportunity_id"] == initial_storage_id
        )
        for name, actual in delivery_totals.items():
            reported = _finite(summary[name], name)
            if reported < 0.0 or not math.isclose(actual, reported, rel_tol=1.0e-10, abs_tol=1.0e-10):
                raise ScheduledResourceError(f"Scheduled-resource summary {name} does not reconcile.")
    except ScheduledResourceError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ScheduledResourceError(f"Scheduled-resource evidence derived sections are invalid: {exc}") from exc

    expected_evidence_bytes = (
        json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    if read_regular_file_nofollow(root / "scheduled_resources_evidence.json", max_bytes=_MAX_JSON_BYTES) != expected_evidence_bytes:
        raise ScheduledResourceError("Scheduled-resource evidence serialization is not canonical.")
    expected_history_bytes = (
        json.dumps(evidence["history"], indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    if read_regular_file_nofollow(root / "scheduled_resources_history.json", max_bytes=_MAX_JSON_BYTES) != expected_history_bytes:
        raise ScheduledResourceError("Scheduled-resource history serialization is not canonical.")
    fields = tuple(ScheduledActivityResult.__dataclass_fields__) if activities else ("activity_id",)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(activities)
    if read_regular_file_nofollow(root / "scheduled_resources_activities.csv", max_bytes=_MAX_JSON_BYTES) != stream.getvalue().encode("utf-8"):
        raise ScheduledResourceError("Scheduled-resource activity CSV does not match evidence.")
    return manifest | {"summary": evidence.get("summary"), "activities": evidence.get("activities", []), "deliveries": evidence.get("deliveries", [])}


__all__ = [
    "SCHEDULED_RESOURCE_EVIDENCE_SCHEMA",
    "SCHEDULED_RESOURCE_MANIFEST_SCHEMA",
    "ScheduledActivityResult",
    "ScheduledDeliveryResult",
    "ScheduledResourceError",
    "ScheduledResourceResult",
    "assess_scheduled_resources",
    "inspect_scheduled_resource_artifacts",
    "validate_scheduled_resource_inputs",
    "write_scheduled_resource_artifacts",
]
