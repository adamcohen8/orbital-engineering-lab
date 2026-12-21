"""Small, evidence-bound investigation reports for people and agents.

The report builder is deliberately downstream of the H forecast owner.  It
does not accept a free-form conclusion or recalculate a score itself.  A
caller supplies both sealed H receipts and both source digests.  The owner
replays the assessment first, then this module projects the verified result
into a compact report with row links, units, assumptions, alternatives and
limitations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from sim.estimation.augmented_dynamics import canonical_digest

from .comparison_contract import OBSERVATIONS, digest, schedule
from .delivery import _open, _seal
from .forecast import ASSESSMENT, FORECAST, verify_forecast

REPORT = "oel.orbint.investigation_report.v1"

# Each entry is ``mode, required argument names, optional argument names,
# description``.  The small table is also the discovery surface used by the
# CLI adapter in the parent integration.
ROUTES = {
    "produce_report": (
        "compute",
        "issued assessment expected_sha256 assessment_sha256",
        "title suggestions",
        "Build an evidence-bound executive investigation report from a frozen forecast and assessment.",
    ),
    "audit_report": (
        "compute",
        "report issued assessment expected_sha256 assessment_sha256 report_sha256",
        "",
        "Replay the scientific findings. Pin report, issue and assessment with their respective /sha256 values. Analyst text remains untested.",
    ),
}


def _required_text(value: Any, field: str, *, maximum: int = 4096) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > maximum:
        raise ValueError(f"{field} must be trimmed bounded text")
    if not value.isprintable():
        raise ValueError(f"{field} must be printable text")
    return value


def _finite_number(value: Any, field: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"{field} must be a finite number")
    return result


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _suggestions(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError("suggestions must be a list of strings")
    if len(value) > 16:
        raise ValueError("suggestions is limited to 16 entries")
    result = []
    for index, item in enumerate(value):
        result.append(
            {
                "id": f"suggestion-{index + 1}",
                "text": _required_text(item, f"suggestions[{index}]"),
                "status": "untested_suggestion",
                "evidence": [],
            }
        )
    return result


def _check_pin(packet, pin, field):
    if isinstance(packet, Mapping) and packet.get("sha256") != pin and canonical_digest(packet) == pin:
        raise ValueError(
            f"{field} requires the sealed /sha256 digest. Use the whole-document digest only for $file or inspect_evidence."
        )


def _source_data(packet: Mapping[str, Any], schema: str, pin: str, field: str) -> dict[str, Any]:
    if not isinstance(packet, Mapping):
        raise ValueError(f"{field} must be a sealed document")
    return _open(packet, schema, digest(pin))


def _row_links(
    issue: Mapping[str, Any], observations: Mapping[str, Any], uncertainty_ids: Sequence[str]
) -> list[dict[str, Any]]:
    plan = _mapping(issue.get("plan"), "issue.plan")
    rows = schedule(plan.get("rows"))
    values = _mapping(observations.get("values"), "observations.values")
    links = []
    for row in rows:
        row_id = _required_text(row["row_id"], "row_id")
        links.append(
            {
                "row_id": row_id,
                "measurement_id": row["measurement_id"],
                "source_id": row["source_id"],
                "profile": row["profile"],
                "component": row["component"],
                "epoch_s": _finite_number(row["epoch_s"], f"{row_id}.epoch_s"),
                "frame": row["frame"],
                "time_system": row["time_system"],
                "units": row["units"],
                "available": row_id in values,
                "value": _finite_number(values[row_id], f"{row_id}.value") if row_id in values else None,
                "uncertainty_ids": list(uncertainty_ids),
            }
        )
    return links


def _score_alternatives(
    result: Mapping[str, Any], row_ids: Sequence[str], uncertainty_ids: Sequence[str]
) -> list[dict[str, Any]]:
    scores = result.get("scores")
    if not isinstance(scores, list) or not scores:
        return []
    alternatives = []
    for score in scores:
        item = _mapping(score, "result score")
        identifier = _required_text(item.get("id"), "score.id")
        row = {
            "id": identifier,
            "adequate": bool(item.get("adequate")),
            "log_score": _finite_number(item.get("log_score"), f"{identifier}.log_score"),
            "nis_per_component": _finite_number(item.get("nis_per_component"), f"{identifier}.nis_per_component"),
            "units": {"log_score": "nats", "nis_per_component": "dimensionless"},
        }
        score_packet = item.get("score")
        if isinstance(score_packet, Mapping):
            for key in ("effective_sample_size", "dimension", "draw_count"):
                if key in score_packet:
                    value = score_packet[key]
                    row[key] = _finite_number(value, f"{identifier}.{key}")
            row["units"].update({"effective_sample_size": "count", "dimension": "count", "draw_count": "count"})
            sample_ids = score_packet.get("sample_ids", row_ids)
        else:
            sample_ids = row_ids
        if not isinstance(sample_ids, list) or any(not isinstance(item_id, str) for item_id in sample_ids):
            raise ValueError(f"{identifier}.score.sample_ids must be a list of row IDs")
        if set(sample_ids) - set(row_ids):
            raise ValueError(f"{identifier}.score.sample_ids contain unknown rows")
        row["evidence"] = {
            "row_ids": list(sample_ids),
            "uncertainty_ids": list(uncertainty_ids),
        }
        alternatives.append(row)
    return alternatives


def _signed_margins(
    result: Mapping[str, Any],
    alternatives: Sequence[Mapping[str, Any]],
    row_ids: Sequence[str],
    uncertainty_ids: Sequence[str],
) -> list[dict[str, Any]]:
    by_id = {item["id"]: item for item in alternatives}
    margins = []
    for first in alternatives:
        for second in alternatives:
            if first["id"] == second["id"]:
                continue
            margins.append(
                {
                    "candidate": first["id"],
                    "against": second["id"],
                    "margin_nats": first["log_score"] - second["log_score"],
                    "standard_error": None,
                    "source": "native_whole_arc_scores",
                    "units": "nats",
                    "evidence": {
                        "row_ids": list(row_ids),
                        "uncertainty_ids": list(uncertainty_ids),
                    },
                }
            )
    for item in result.get("margins", []):
        if not isinstance(item, Mapping):
            raise ValueError("result margins must be objects")
        against = _required_text(item.get("against"), "result margin.against")
        preferred = result.get("preferred") or (alternatives[0]["id"] if alternatives else None)
        if preferred in by_id and against in by_id:
            signed = next(row for row in margins if row["candidate"] == preferred and row["against"] == against)
            signed["standard_error"] = (
                _finite_number(item["standard_error"], "result margin.standard_error")
                if item.get("standard_error") is not None
                else None
            )
            signed["margin_nats"] = _finite_number(item["margin_nats"], "result margin.margin_nats")
            signed["source"] = "native_paired_margin"
    return margins


def _uncertainty(issue: Mapping[str, Any]) -> list[dict[str, Any]]:
    plan = _mapping(issue.get("plan"), "issue.plan")
    blocks = plan.get("noise")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("issue.plan.noise must contain native uncertainty blocks")
    result = []
    for block in blocks:
        item = _mapping(block, "uncertainty block")
        order = item.get("order")
        units = item.get("units")
        if not isinstance(order, list) or not isinstance(units, list) or len(order) != len(units):
            raise ValueError("uncertainty order and units must align")
        covariance = item.get("covariance")
        result.append(
            {
                "id": _required_text(item.get("source_id"), "uncertainty.source_id"),
                "source_id": _required_text(item.get("source_id"), "uncertainty.source_id"),
                "provenance": _required_text(item.get("provenance"), "uncertainty.provenance"),
                "dimension": len(order),
                "order": list(order),
                "units": list(units),
                "covariance_sha256": canonical_digest(covariance),
            }
        )
    return result


def _timeline(
    issue: Mapping[str, Any], assessment: Mapping[str, Any], row_ids: Sequence[str], uncertainty_ids: Sequence[str]
) -> dict[str, Any]:
    plan = _mapping(issue["plan"], "issue.plan")
    delivery = _mapping(assessment["delivery"], "assessment.delivery")
    delivery_data = _mapping(delivery["data"], "assessment.delivery.data")
    horizons = []
    for horizon in assessment.get("horizons", []):
        item = _mapping(horizon, "assessment horizon")
        coverage = _mapping(item.get("coverage"), "horizon.coverage")
        horizon_rows = item.get("row_ids", [])
        if not isinstance(horizon_rows, list) or any(item_id not in row_ids for item_id in horizon_rows):
            raise ValueError("assessment horizon contains an unknown evidence row")
        horizons.append(
            {
                "id": _required_text(item.get("id"), "horizon.id"),
                "start_s": _finite_number(item.get("start_s"), "horizon.start_s"),
                "end_s": _finite_number(item.get("end_s"), "horizon.end_s"),
                "status": _required_text(item.get("status"), "horizon.status"),
                "units": {"start_s": "s", "end_s": "s"},
                "row_ids": list(horizon_rows),
                "coverage": {
                    "requested_count": coverage.get("requested_count"),
                    "available_count": coverage.get("available_count"),
                    "fraction": coverage.get("fraction"),
                    "complete": coverage.get("complete"),
                    "units": {
                        "requested_count": "count",
                        "available_count": "count",
                        "fraction": "dimensionless",
                    },
                },
                "evidence": {
                    "row_ids": list(horizon_rows),
                    "uncertainty_ids": list(uncertainty_ids),
                },
            }
        )
    events = []
    for event in assessment.get("events", []):
        item = _mapping(event, "assessment event")
        events.append(deepcopy(dict(item)))
    return {
        "issue_cutoff_s": _finite_number(issue["vintage"]["data"]["cutoff_s"], "vintage.cutoff_s"),
        "issued_s": _finite_number(plan["issued_s"], "plan.issued_s"),
        "delivered_s": _finite_number(delivery_data["delivered_s"], "delivery.delivered_s"),
        "selection_available_s": (
            _finite_number(issue["lineage"]["selection_available_s"], "lineage.selection_available_s")
            if issue.get("lineage", {}).get("selection_available_s") is not None
            else None
        ),
        "units": {"issue_cutoff_s": "s", "issued_s": "s", "delivered_s": "s", "selection_available_s": "s"},
        "horizons": horizons,
        "events": events,
        "evidence": {"row_ids": list(row_ids), "uncertainty_ids": list(uncertainty_ids)},
    }


def _source_quality(
    issue: Mapping[str, Any],
    assessment: Mapping[str, Any],
    comparison: Mapping[str, Any],
    observations_packet: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_sha256: str,
    assessment_sha256: str,
) -> dict[str, Any]:
    vintage = _mapping(issue.get("vintage"), "issue.vintage")
    comparison_packet = _mapping(issue.get("comparison"), "issue.comparison")
    delivery = _mapping(assessment.get("delivery"), "assessment.delivery")
    return {
        "status": "verified_sealed_sources",
        "summary": (
            "The H issue, native comparison, delivered observations and assessment were sealed and replayed "
            "with the supplied external pins. This is provenance evidence, not independent physical validation."
        ),
        "sources": [
            {
                "id": "forecast_issue",
                "role": "as_of_forecast_and_claim",
                "schema": FORECAST,
                "sha256": expected_sha256,
                "quality": "owner_replayed",
                "cutoff_s": _finite_number(vintage["data"]["cutoff_s"], "vintage.cutoff_s"),
                "units": {"cutoff_s": "s"},
            },
            {
                "id": "native_comparison",
                "role": "candidate_predictions_and_uncertainty",
                "schema": comparison.get("schema"),
                "sha256": digest(comparison_packet["sha256"]),
                "quality": "sealed_native_product",
                "candidate_count": len(comparison.get("candidates", [])),
                "row_count": len(rows),
                "units": {"row_count": "count", "candidate_count": "count"},
            },
            {
                "id": "observation_delivery",
                "role": "confirmation_measurements",
                "schema": OBSERVATIONS,
                "sha256": digest(observations_packet["sha256"]),
                "quality": "sealed_delivery",
                "available_row_count": sum(row["available"] for row in rows),
                "missing_row_count": sum(not row["available"] for row in rows),
                "units": {"available_row_count": "count", "missing_row_count": "count"},
            },
            {
                "id": "forecast_assessment",
                "role": "confirmation_disposition",
                "schema": ASSESSMENT,
                "sha256": assessment_sha256,
                "quality": "original_owner_replayed",
                "delivered_s": _finite_number(delivery["data"]["delivered_s"], "assessment.delivery.delivered_s"),
                "units": {"delivered_s": "s"},
            },
        ],
        "external_pins": {"issued_sha256": expected_sha256, "assessment_sha256": assessment_sha256},
    }


def _missing_evidence(
    claim: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], timeline: Mapping[str, Any]
) -> dict[str, Any]:
    missing_rows = [row["row_id"] for row in rows if not row["available"]]
    declared = claim.get("missing_information")
    if declared is not None:
        declared = _required_text(declared, "claim.missing_information")
    gaps = [
        {
            "id": horizon["id"],
            "status": horizon["status"],
            "row_ids": list(horizon["row_ids"]),
            "coverage": deepcopy(horizon["coverage"]),
            "evidence": deepcopy(horizon["evidence"]),
        }
        for horizon in timeline["horizons"]
        if horizon["status"] != "complete" or not horizon["coverage"].get("complete", False)
    ]
    return {
        "status": "present" if declared or missing_rows or gaps else "none_declared",
        "declared": declared,
        "row_ids": missing_rows,
        "horizons": gaps,
        "units": {"row_count": "count"},
    }


def _contradictions(
    claim: Mapping[str, Any],
    assessment: Mapping[str, Any],
    result: Mapping[str, Any],
    row_ids: Sequence[str],
    uncertainty_ids: Sequence[str],
) -> dict[str, Any]:
    status = _required_text(assessment.get("status"), "assessment.status")
    return {
        "status": "claim_contradicted" if status == "contradicted" else "none_observed",
        "claim": deepcopy(claim.get("contrary")),
        "assessment": deepcopy(assessment.get("contrary")),
        "falsifier": deepcopy(claim.get("falsifier")),
        "outcome": result.get("outcome"),
        "evidence": {"row_ids": list(row_ids), "uncertainty_ids": list(uncertainty_ids)},
    }


def _reproduction(replay: Mapping[str, Any], *, expected_sha256: str, assessment_sha256: str) -> dict[str, Any]:
    return {
        "status": "verified",
        "owner": "sim.orbint.forecast.verify_forecast",
        "operation": "produce_report",
        "inputs": {"issued_sha256": expected_sha256, "assessment_sha256": assessment_sha256},
        "invocation": (
            "dispatch('produce_report', {issued, assessment, expected_sha256, assessment_sha256, title?, suggestions?})"
        ),
        "replay": deepcopy(dict(replay)),
        "physical_accuracy_established": False,
    }


def _build(
    issued: Mapping[str, Any],
    assessment: Mapping[str, Any],
    *,
    expected_sha256: str,
    assessment_sha256: str,
    title: str | None = None,
    suggestions: Any = None,
) -> dict[str, Any]:
    _check_pin(issued, expected_sha256, "expected_sha256")
    _check_pin(assessment, assessment_sha256, "assessment_sha256")
    replay = verify_forecast(
        issued,
        assessment,
        expected_sha256=digest(expected_sha256),
        assessment_sha256=digest(assessment_sha256),
    )
    issue = _source_data(issued, FORECAST, expected_sha256, "issued")
    assessed = _source_data(assessment, ASSESSMENT, assessment_sha256, "assessment")
    comparison = _mapping(issue.get("comparison"), "issue.comparison")
    comparison_data = _mapping(comparison.get("data"), "issue.comparison.data")
    result_packet = _mapping(assessed.get("result"), "assessment.result")
    result = _mapping(result_packet.get("data"), "assessment.result.data")
    observations_packet = _mapping(assessed["delivery"]["data"]["observations"], "observations")
    observations = _mapping(observations_packet.get("data"), "observations.data")
    uncertainty = _uncertainty(comparison_data)
    uncertainty_ids = [item["id"] for item in uncertainty]
    rows = _row_links(comparison_data, observations, uncertainty_ids)
    row_ids = [row["row_id"] for row in rows]
    alternatives = _score_alternatives(result, row_ids, uncertainty_ids)
    preferred = result.get("preferred")
    status = _required_text(assessed.get("status"), "assessment.status")
    claim = _mapping(issue.get("claim"), "issue.claim")
    claim_model = _required_text(claim.get("model"), "claim.model")
    if preferred is not None:
        preferred = _required_text(preferred, "result.preferred")
        if preferred not in {item["id"] for item in alternatives}:
            raise ValueError("result.preferred is not one of the scored alternatives")
    if status == "confirmed_within_model_set":
        finding = f"{claim_model} is supported within the declared model set on the complete confirmation interval."
    elif status == "contradicted":
        finding = f"The frozen {claim_model} claim is contradicted by the complete confirmation interval."
        if preferred:
            finding += f" {preferred} is preferred within the declared model set."
    elif status in {"not_ready", "review_required"}:
        finding = f"The forecast remains {status.replace('_', ' ')} because the confirmation evidence is incomplete or requires review."
    else:
        finding = f"The forecast remains {status.replace('_', ' ')} within the declared model set."
    policy_plan = _mapping(issue["plan"], "issue.plan")
    policies = policy_plan.get("policies")
    if not isinstance(policies, Mapping):
        raise ValueError("issue.plan.policies is required for a review report")
    assumptions = {
        "scope": _required_text(claim["scope"], "claim.scope"),
        "object_id": _required_text(issue["vintage"]["data"]["object_id"], "vintage.object_id"),
        "frame": _required_text(issue["vintage"]["data"]["frame"], "vintage.frame"),
        "epoch_jd_utc": _finite_number(issue["vintage"]["data"]["epoch_jd_utc"], "vintage.epoch_jd_utc"),
        "units": {
            "epoch_jd_utc": "JD",
            "thresholds.max_nis_per_component": "dimensionless",
            "thresholds.margin_nats": "nats",
        },
        "regime": _required_text(comparison_data["plan"]["regime"], "comparison.regime"),
        "control": _required_text(comparison_data["plan"]["control"], "comparison.control"),
        "policies": deepcopy(dict(policies)),
        "calibration_sha256": digest(comparison_data["calibration_sha256"]),
        "thresholds": deepcopy(result.get("thresholds")),
        "uncertainty": uncertainty,
    }
    timeline = _timeline(issue, assessed, row_ids, uncertainty_ids)
    source_quality = _source_quality(
        issue,
        assessed,
        comparison_data,
        observations_packet,
        rows,
        expected_sha256=expected_sha256,
        assessment_sha256=assessment_sha256,
    )
    missing_evidence = _missing_evidence(claim, rows, timeline)
    contradictions = _contradictions(claim, assessed, result, row_ids, uncertainty_ids)
    reproduction = _reproduction(replay, expected_sha256=expected_sha256, assessment_sha256=assessment_sha256)
    limitations = [
        "The result is conditional on the declared model set, native measurement operators and uncertainty blocks.",
        "This report does not establish satellite operator intent.",
        "Forecast replay does not establish physical accuracy.",
        "Probability calibration is not established by this receipt.",
    ]
    missing = claim.get("missing_information")
    if missing:
        limitations.append(f"Missing information: {_required_text(missing, 'claim.missing_information')}.")
    unsupported = result.get("unsupported_profiles") or []
    if unsupported:
        limitations.append(f"Unsupported profiles were withheld: {', '.join(map(str, unsupported))}.")
    return _seal(
        {
            "schema": REPORT,
            "title": _required_text(title, "title") if title is not None else "ORBINT investigation report",
            "source": {
                "issued_sha256": expected_sha256,
                "assessment_sha256": assessment_sha256,
                "issue_schema": FORECAST,
                "assessment_schema": ASSESSMENT,
                "replay": deepcopy(replay),
            },
            "finding": {
                "status": status,
                "outcome": result.get("outcome"),
                "claim_id": _required_text(claim["id"], "claim.id"),
                "claim_model": claim_model,
                "preferred": preferred,
                "text": finding,
                "evidence": {"row_ids": row_ids, "uncertainty_ids": uncertainty_ids},
            },
            "timeline": timeline,
            "source_quality": source_quality,
            "assumptions": assumptions,
            "alternatives": alternatives,
            "signed_margins": _signed_margins(result, alternatives, row_ids, uncertainty_ids),
            "contradictions": contradictions,
            "contrary_evidence": {
                "status": contradictions["status"],
                "claim": deepcopy(claim.get("contrary")),
                "assessment": deepcopy(assessed.get("contrary")),
                "falsifier": deepcopy(claim.get("falsifier")),
                "evidence": deepcopy(contradictions["evidence"]),
            },
            "evidence": {
                "rows": rows,
                "row_ids": row_ids,
                "uncertainty_ids": uncertainty_ids,
            },
            "missing_evidence": missing_evidence,
            "limitations": limitations,
            "suggestions": _suggestions(suggestions),
            "reproduction": reproduction,
        }
    )


def produce_report(
    issued: Mapping[str, Any],
    assessment: Mapping[str, Any],
    *,
    expected_sha256: str,
    assessment_sha256: str,
    title: str | None = None,
    suggestions: Any = None,
) -> dict[str, Any]:
    """Build a compact report from a replayed, sealed H issue and assessment."""

    return _build(
        issued,
        assessment,
        expected_sha256=expected_sha256,
        assessment_sha256=assessment_sha256,
        title=title,
        suggestions=suggestions,
    )


def audit_report(
    report: Mapping[str, Any],
    issued: Mapping[str, Any],
    assessment: Mapping[str, Any],
    *,
    expected_sha256: str,
    assessment_sha256: str,
    report_sha256: str,
) -> dict[str, Any]:
    """Replay H and compare a report to a newly derived canonical projection."""

    _check_pin(report, report_sha256, "report_sha256")
    _check_pin(issued, expected_sha256, "expected_sha256")
    _check_pin(assessment, assessment_sha256, "assessment_sha256")
    packet = _open(report, REPORT, digest(report_sha256))
    source = _mapping(packet.get("source"), "report.source")
    if source.get("issued_sha256") != expected_sha256 or source.get("assessment_sha256") != assessment_sha256:
        raise ValueError("Report source pins do not match the supplied H documents")
    suggestions = [item["text"] for item in packet.get("suggestions", [])]
    rebuilt = _build(
        issued,
        assessment,
        expected_sha256=expected_sha256,
        assessment_sha256=assessment_sha256,
        title=packet.get("title"),
        suggestions=suggestions,
    )
    if rebuilt["sha256"] != report_sha256:
        raise ValueError("Report content does not match the replayed H evidence")
    return {
        "verified": True,
        "untested_analyst_text": ["/data/title", "/data/suggestions"],
        "report_sha256": report_sha256,
        "issued_sha256": expected_sha256,
        "assessment_sha256": assessment_sha256,
        "physical_accuracy_established": False,
        "intent_established": False,
    }


def dispatch(action: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch one discovered report action without executing input code."""

    if action not in ROUTES:
        raise ValueError(f"Unsupported report action: {action}")
    if not isinstance(args, Mapping):
        raise ValueError("Report action arguments must be an object")
    _mode, required_text, optional_text, _description = ROUTES[action]
    required = required_text.split()
    optional = optional_text.split()
    missing = [name for name in required if name not in args]
    unknown = sorted(set(args) - set(required) - set(optional))
    if missing:
        raise ValueError(f"Missing report action arguments: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"Unsupported report action arguments: {', '.join(unknown)}")
    selected = {name: args[name] for name in required + optional if name in args}
    if action == "produce_report":
        return produce_report(**selected)
    return audit_report(**selected)


__all__ = ["REPORT", "ROUTES", "audit_report", "dispatch", "produce_report"]
