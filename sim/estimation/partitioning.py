from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from heapq import merge as _merge
from typing import Any

import numpy as np

# Scalar Julian dates lose a few tens of microseconds when converted to
# relative seconds through binary64 arithmetic at modern epochs.  Callers that
# derive their partition times from scalar JDs should use this accommodation;
# exact TAI-second workflows may continue to request zero tolerance.
JULIAN_DATE_BOUNDARY_TOLERANCE_S = 1.0e-4


@dataclass(frozen=True)
class ObservationPartition:
    fit_mask: np.ndarray
    holdout_mask: np.ndarray
    excluded_mask: np.ndarray
    fit_duration_s: float
    holdout_duration_s: float
    summary: dict[str, Any]


def validate_selected_observations(rows: Iterable[Mapping[str, Any]], *, fitting: bool) -> None:
    """Time and station windows may withhold more rows, never promote reserved ones."""
    for row in rows:
        declared = str(row.get("partition") or "unassigned").strip().lower()
        if declared in {"fit", "unassigned"} or (not fitting and declared == "holdout"):
            continue
        identifier = row.get("observation_id", row.get("measurement_id", "unknown"))
        selected = "fit" if fitting else "holdout"
        raise ValueError(
            f"observation {identifier!r} partition {declared!r} conflicts with the selected {selected} rows."
        )


def partition_time_arc(
    times_s: np.ndarray,
    *,
    fit_duration_s: float | None,
    holdout_duration_s: float | None,
    minimum_fit_count: int = 2,
    allow_repeated_epochs: bool = False,
    boundary_tolerance_s: float = 1.0e-9,
) -> ObservationPartition:
    """Apply the common OD fit/holdout boundary contract to a relative time arc."""

    times = np.asarray(times_s, dtype=float).reshape(-1)
    if times.size == 0 or not np.all(np.isfinite(times)):
        raise ValueError("observation times must be a non-empty finite array.")
    differences = np.diff(times)
    if np.any(differences < 0.0) or (not allow_repeated_epochs and np.any(differences == 0.0)):
        ordering = "nondecreasing" if allow_repeated_epochs else "strictly increasing"
        raise ValueError(f"observation times must be {ordering}.")
    fit_duration = float(fit_duration_s) if fit_duration_s is not None else float(times[-1])
    holdout_duration = (
        float(holdout_duration_s) if holdout_duration_s is not None else max(0.0, float(times[-1]) - fit_duration)
    )
    if (
        not np.isfinite(fit_duration)
        or not np.isfinite(holdout_duration)
        or not np.isfinite(fit_duration + holdout_duration)
    ):
        raise ValueError("fit and holdout durations and their sum must be finite.")
    if fit_duration <= 0.0:
        raise ValueError("fit_duration_s must be positive.")
    if holdout_duration < 0.0:
        raise ValueError("holdout_duration_s must be non-negative.")
    tolerance = float(boundary_tolerance_s)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("boundary_tolerance_s must be finite and non-negative.")
    holdout_end = fit_duration + holdout_duration
    fit_mask = times <= fit_duration + tolerance
    holdout_mask = (times > fit_duration + tolerance) & (times <= holdout_end + tolerance)
    excluded_mask = ~(fit_mask | holdout_mask)
    fit_count = int(np.count_nonzero(fit_mask))
    holdout_count = int(np.count_nonzero(holdout_mask))
    if fit_count < int(minimum_fit_count):
        raise ValueError(f"fit window must contain at least {int(minimum_fit_count)} observations.")
    summary = {
        "schema_version": 1,
        "strategy": "time_window",
        "time_origin": "first_observation",
        "fit_boundary": "time_s <= fit_duration_s",
        "holdout_boundary": "fit_duration_s < time_s <= fit_duration_s + holdout_duration_s",
        "fit_duration_s": fit_duration,
        "holdout_duration_s": holdout_duration,
        "boundary_tolerance_s": tolerance,
        "fit_observation_count": fit_count,
        "holdout_observation_count": holdout_count,
        "excluded_observation_count": int(np.count_nonzero(excluded_mask)),
        "holdout_status": "evaluated" if holdout_count else "not_evaluated",
    }
    return ObservationPartition(
        fit_mask=fit_mask,
        holdout_mask=holdout_mask,
        excluded_mask=excluded_mask,
        fit_duration_s=fit_duration,
        holdout_duration_s=holdout_duration,
        summary=summary,
    )


def tracking_rules(rules):
    """Compile an ordered first-match policy without looking at any residual."""
    fields = {"station_id", "kind", "signal_id", "pass_id", "measurement_id", "quality", "start_s", "stop_s"}
    result = {}
    if not isinstance(rules, list):
        raise ValueError("Expected ordered tracking rules")
    for rule in rules:
        if (
            not isinstance(rule, dict)
            or set(rule) - {"id", "match", "action", "reason", "weight"}
            or not all(isinstance(rule.get(k), str) and rule[k].strip() for k in ("id", "reason", "action"))
        ):
            raise ValueError("Each tracking rule needs an id, action and reason")
        action, match = rule["action"], rule.get("match")
        if (
            rule["id"] in result
            or rule["id"] == "default"
            or action not in {"keep", "downweight", "exclude", "predict_only", "reject"}
        ):
            raise ValueError("Invalid action or duplicate tracking rule")
        if not isinstance(match, dict) or not match or set(match) - fields:
            raise ValueError("Invalid tracking rule selector")
        for k, v in match.items():
            if k in ("start_s", "stop_s"):
                if type(v) not in (int, float) or not np.isfinite(v) or v < 0:
                    raise ValueError("Invalid tracking time")
            elif not isinstance(v, str) or not v.strip():
                raise ValueError("Expected a named tracking selector")
        if match.get("start_s", 0) > match.get("stop_s", np.inf):
            raise ValueError("Reversed tracking interval")
        w = rule.get("weight", 1.0)
        if (
            ("weight" in rule) != (action == "downweight")
            or type(w) not in (int, float)
            or not 0 < w <= 1
            or (action == "downweight" and w == 1)
        ):
            raise ValueError("Only downweight requires a weight strictly between zero and one")
        result[rule["id"]] = rule
    return list(result.values())


@dataclass(frozen=True)
class _TrackingRuleIndex:
    """A single preparation's ordered lists of (policy position, rule)."""

    rules: list[dict]
    indexed: dict[str, dict[str, list[tuple[int, dict]]]]
    time_only: list[tuple[int, dict]]

    def candidates(self, tags, time):
        # Preserve ordinary comparisons, including custom comparison errors,
        # for inputs outside the normalized tracking tag contract.
        if type(time) not in (int, float) or any(v is not None and type(v) is not str for v in tags.values()):
            return self.rules
        matches = [self.time_only] if self.time_only else []
        for field, values in self.indexed.items():
            bucket = values.get(tags[field])
            if bucket:
                matches.append(bucket)
        # A rule occurs in exactly one bucket. Policy positions are unique,
        # so merge never compares rule dictionaries.
        if not matches:
            return ()
        if sum(map(len, matches)) * 2 >= len(self.rules):
            return self.rules
        if len(matches) == 1:
            return (rule for _, rule in matches[0])
        return (rule for _, rule in _merge(*matches))


def _index_tracking_rules(rules):
    """Index one necessary tag per rule, retaining first-match precedence."""
    indexed, time_only = {}, []
    for position, rule in enumerate(rules):
        match = rule["match"]
        for field in ("measurement_id", "pass_id", "station_id", "quality", "signal_id", "kind"):
            if field in match:
                indexed.setdefault(field, {}).setdefault(match[field], []).append((position, rule))
                break
        else:
            time_only.append((position, rule))
    if not indexed:
        return rules
    return _TrackingRuleIndex(rules, indexed, time_only)


def tracking_decision(row, rules, fit_stop):
    t = row["time_s"]
    tags = {k: row.get(k) for k in ("station_id", "pass_id", "kind", "quality", "measurement_id")}
    tags["signal_id"] = row.get("signal_id", row.get("observable", row["kind"]))
    if row["kind"] == "gnss" and "signal_id" not in row:
        tags["signal_id"] = (
            row["mode"] + "/" + ",".join(sorted({"+".join(m["code_ids"]) for m in row["receiver_epoch"]["signals"]}))
        )
    if type(rules) is _TrackingRuleIndex:
        rules = rules.candidates(tags, t)
    for rule in rules:
        match = rule["match"]
        if match.get("start_s", 0) <= t <= match.get("stop_s", np.inf) and all(
            tags[k] == match[k] for k in tags.keys() & match.keys()
        ):
            break
    else:
        rule = dict(id="default", action="keep", reason="No matching rule")
    return dict(
        **tags,
        time_s=t,
        partition="fit" if t <= fit_stop else "holdout",
        rule=rule["id"],
        reason=rule["reason"],
        prefit=rule["action"],
        weight=rule.get("weight", 1.0),
    )
