"""Locked ORBINT qualification protocols and scorecards.

This module is the accounting boundary for the v1.7 evaluation plan.  It does
not run a simulator, call a model, or inspect an evaluator.  A protocol is a
data-only, content-addressed specification; attempts carry only the visible
result and an observed cost receipt; scorecards retain every planned cell,
including failures, unknowns, exclusions, and cells that were not run.

The separation is intentional.  A caller may use these helpers around a
deterministic proposal script or a live agent, but the evaluator and any
reference answer remain outside the attempt payload.  ``calibrate_uncertainty``
and ``calibrate_selected_gain`` likewise consume an independently prepared
calibration set and report finite-sample uncertainty rather than silently
turning a pilot into a probability claim.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import NormalDist
from typing import Any

from sim.estimation.augmented_dynamics import canonical_digest

from .delivery import _seal

PROTOCOL = "oel.orbint.qualification_protocol.v1"
ATTEMPT = "oel.orbint.qualification_attempt.v1"
SCORECARD = "oel.orbint.qualification_scorecard.v1"
CALIBRATION = "oel.orbint.qualification_calibration.v1"
GAIN_CALIBRATION = "oel.orbint.qualification_gain_calibration.v1"
COMPARISON = "oel.orbint.qualification_comparison.v1"

# Short aliases make the contract easy to discover from a Python shell.
PROTOCOL_SCHEMA = PROTOCOL
ATTEMPT_SCHEMA = ATTEMPT
SCORECARD_SCHEMA = SCORECARD

STATUSES = (
    "complete",
    "partial",
    "unsupported",
    "failed",
    "blocked",
    "unknown",
    "abstained",
    "cancelled",
)
_STATUS_SET = set(STATUSES)
_MODES = {"deterministic", "targeted", "brute_force", "live_agent", "baseline"}
_FORBIDDEN_KEYS = {
    "answer",
    "answers",
    "code",
    "eval",
    "exec",
    "factory",
    "ground_truth",
    "import",
    "imports",
    "module",
    "modules",
    "plugin",
    "plugins",
    "python",
    "truth",
}
_COST_FIELDS = (
    "tool_calls",
    "simulation_calls",
    "wall_time_s",
    "compute_time_s",
    "model_tokens",
    "human_interventions",
    "bytes_read",
    "bytes_written",
    "retained_bytes",
    "peak_memory_bytes",
)
_BUDGET_ALIASES = {
    "max_tool_calls": "tool_calls",
    "max_simulation_calls": "simulation_calls",
    "max_wall_time_s": "wall_time_s",
    "max_compute_time_s": "compute_time_s",
    "max_model_tokens": "model_tokens",
    "max_human_interventions": "human_interventions",
    "max_retained_bytes": "retained_bytes",
    "max_peak_memory_bytes": "peak_memory_bytes",
}

ROUTES = {
    "preregister_qualification": (
        "read",
        "protocol",
        "",
        "Validate and content-address a data-only locked qualification protocol.",
    ),
    "record_qualification_attempt": (
        "write",
        "protocol attempt",
        "expected_protocol_sha256",
        "Validate one deterministic or live-agent attempt and retain its observed resource receipt.",
    ),
    "score_qualification": (
        "compute",
        "protocol attempts",
        "expected_protocol_sha256 calibration build_identity",
        "Score every planned cell with explicit denominators, exclusions, unknowns, failures, and costs.",
    ),
    "calibrate_uncertainty": (
        "compute",
        "samples",
        "protocol_sha256 nominal_levels",
        "Estimate empirical interval coverage on independent open calibration histories.",
    ),
    "calibrate_selected_gain": (
        "compute",
        "controls observed_gain_nats",
        "protocol_sha256",
        "Calibrate a selected search gain against independent full-search null controls.",
    ),
    "compare_qualification": (
        "read",
        "left right",
        "",
        "Compare two scorecards only when their locked protocol and planned cells match.",
    ),
}


def _text(value: Any, name: str = "value") -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a nonempty trimmed string")
    return value


def _number(value: Any, name: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _integer(value: Any, name: str, *, minimum: int = 0, maximum: int = 1_000_000) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _digest(value: Any, name: str = "digest") -> str:
    value = _text(value, name)
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _json_value(value: Any, path: str = "value", *, allow_forbidden: set[str] | None = None) -> Any:
    """Copy JSON-compatible values and reject executable or nonfinite input."""

    allow_forbidden = allow_forbidden or set()
    if isinstance(value, Mapping):
        output = {}
        for raw_key, item in value.items():
            key = _text(raw_key, f"{path} key")
            if (key.lower() in _FORBIDDEN_KEYS and key.lower() not in allow_forbidden) or key.startswith("__"):
                raise ValueError(f"{path}.{key} cannot contain evaluator or executable input")
            output[key] = _json_value(item, f"{path}.{key}", allow_forbidden=allow_forbidden)
        return output
    if isinstance(value, (list, tuple)):
        return [
            _json_value(item, f"{path}[{index}]", allow_forbidden=allow_forbidden)
            for index, item in enumerate(value)
        ]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must not contain NaN or infinity")
        return value
    raise ValueError(f"{path} must contain JSON values only")


def _unique(values: Sequence[Any], name: str) -> list[str]:
    result = [_text(value, name) for value in values]
    if not result or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique nonempty identifiers")
    return result


def _wilson(successes: int, total: int, confidence: float = 0.95) -> dict[str, Any]:
    """Return a Wilson interval without treating repeated model calls as new histories."""

    successes = _integer(successes, "successes", maximum=max(total, 0))
    total = _integer(total, "total")
    confidence = _number(confidence, "confidence")
    if total == 0:
        return dict(n=0, successes=0, estimate=None, lower=None, upper=None, confidence=confidence, method="wilson")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return dict(
        n=total,
        successes=successes,
        estimate=p,
        lower=max(0.0, centre - radius),
        upper=min(1.0, centre + radius),
        confidence=confidence,
        method="wilson",
    )


def _open_packet(packet: Mapping[str, Any], schema: str, expected_sha256: str | None = None) -> dict[str, Any]:
    if not isinstance(packet, Mapping) or set(packet) != {"data", "sha256"} or not isinstance(packet["data"], Mapping):
        raise ValueError(f"Expected a sealed {schema} packet")
    data = dict(packet["data"])
    digest = _digest(packet["sha256"], "packet sha256")
    if data.get("schema") != schema or canonical_digest(data) != digest:
        raise ValueError("Packet schema or digest mismatch")
    if expected_sha256 is not None and digest != _digest(expected_sha256, "expected sha256"):
        raise ValueError("Packet digest does not match the expected identity")
    return data


def _protocol_data(protocol: Mapping[str, Any], expected_sha256: str | None = None) -> tuple[dict[str, Any], str]:
    if isinstance(protocol, Mapping) and set(protocol) == {"data", "sha256"}:
        data = _open_packet(protocol, PROTOCOL, expected_sha256)
        # A content digest proves only that the packet is self-consistent.  A
        # caller can recompute it after changing a normalized field, so replay
        # the public normalizer and require the locked representation itself to
        # be unchanged before accepting the packet as a protocol.
        candidate = dict(data)
        candidate.pop("preregistration", None)
        try:
            rebuilt = preregister_protocol(candidate)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"Protocol packet failed semantic validation: {exc}") from exc
        if rebuilt["data"] != data or rebuilt["sha256"] != protocol["sha256"]:
            raise ValueError("Protocol packet failed semantic validation")
        return data, protocol["sha256"]
    packet = preregister_protocol(protocol)
    if expected_sha256 is not None and packet["sha256"] != _digest(expected_sha256, "expected sha256"):
        raise ValueError("Protocol digest does not match the expected identity")
    return packet["data"], packet["sha256"]


def _normalise_budget(raw: Any) -> dict[str, float | None]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError("budgets and agent_cap must be objects")
    result: dict[str, float | None] = {key: None for key in _COST_FIELDS}
    for key, value in raw.items():
        key = _text(key, "budget key")
        target = _BUDGET_ALIASES.get(key, key)
        if target not in _COST_FIELDS:
            raise ValueError(f"Unknown budget field {key!r}")
        if value is None:
            result[target] = None
        else:
            value = _number(value, f"budget {key}")
            if value < 0:
                raise ValueError("budgets cannot be negative")
            result[target] = value
    return result


def _normalise_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(protocol, Mapping):
        raise ValueError("protocol must be an object")
    raw = _json_value(protocol, "protocol")
    if raw.get("schema", PROTOCOL) != PROTOCOL:
        raise ValueError(f"Expected {PROTOCOL}")
    for required in ("protocol_id", "version", "question", "cases"):
        if required not in raw:
            raise ValueError(f"protocol requires {required}")
    protocol_id = _text(raw["protocol_id"], "protocol_id")
    version = _text(str(raw["version"]), "version")
    question = _text(raw["question"], "question")
    cases_raw = raw["cases"]
    if not isinstance(cases_raw, list) or not 1 <= len(cases_raw) <= 10_000:
        raise ValueError("protocol cases must contain between 1 and 10,000 cases")
    case_fields = {
        "case_id",
        "group",
        "input_family",
        "stratum",
        "profile",
        "units",
        "horizon_s",
        "reference_sha256",
        "evidence_sha256",
        "modes",
        "trials",
        "notes",
    }
    cases = []
    seen = set()
    for index, item in enumerate(cases_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"case {index} must be an object")
        case = dict(item)
        unknown = set(case) - case_fields
        if unknown:
            raise ValueError(f"case {index} has unsupported fields: {sorted(unknown)}")
        for required in ("case_id", "group", "input_family"):
            if required not in case:
                raise ValueError(f"case {index} requires {required}")
        case_id = _text(case["case_id"], "case_id")
        if case_id in seen:
            raise ValueError(f"duplicate case_id {case_id!r}")
        seen.add(case_id)
        case["case_id"] = case_id
        case["group"] = _text(case["group"], f"{case_id}.group")
        case["input_family"] = _text(case["input_family"], f"{case_id}.input_family")
        case["stratum"] = _text(case.get("stratum", case["group"]), f"{case_id}.stratum")
        if "profile" in case:
            case["profile"] = _text(case["profile"], f"{case_id}.profile")
        if "units" in case:
            case["units"] = _text(case["units"], f"{case_id}.units")
        if "horizon_s" in case:
            case["horizon_s"] = _number(case["horizon_s"], f"{case_id}.horizon_s")
            if case["horizon_s"] < 0:
                raise ValueError("horizon_s cannot be negative")
        for key in ("reference_sha256", "evidence_sha256"):
            if key in case:
                case[key] = _digest(case[key], f"{case_id}.{key}")
        if "modes" in case:
            if not isinstance(case["modes"], list):
                raise ValueError(f"{case_id}.modes must be a list")
            case["modes"] = _unique(case["modes"], f"{case_id}.modes")
        if "trials" in case:
            case["trials"] = _integer(case["trials"], f"{case_id}.trials", minimum=1, maximum=10_000)
        if "notes" in case:
            case["notes"] = _text(case["notes"], f"{case_id}.notes")
        cases.append(case)
    cases.sort(key=lambda item: item["case_id"])

    modes = raw.get("modes", ["deterministic"])
    if not isinstance(modes, list):
        raise ValueError("modes must be a list")
    modes = _unique(modes, "modes")
    if any(mode not in _MODES for mode in modes):
        raise ValueError(f"unsupported mode; use one of {sorted(_MODES)}")
    for case in cases:
        if "modes" in case and not set(case["modes"]) <= set(modes):
            raise ValueError(f"{case['case_id']} names a mode not in protocol modes")

    trials = _integer(raw.get("trials", 1), "trials", minimum=1, maximum=10_000)
    budgets = _normalise_budget(raw.get("budgets"))
    agent_cap = _normalise_budget(raw.get("agent_cap"))
    for key, value in agent_cap.items():
        if value is not None:
            if budgets[key] is None:
                budgets[key] = value
            elif budgets[key] != value:
                raise ValueError(f"agent_cap and budgets disagree for {key}")

    exclusions_raw = raw.get("exclusions", [])
    if not isinstance(exclusions_raw, list):
        raise ValueError("exclusions must be a list")
    case_ids = {case["case_id"] for case in cases}
    exclusions = []
    excluded_ids = set()
    for item in exclusions_raw:
        if not isinstance(item, Mapping) or set(item) - {"case_id", "reason"} or set(item) != {"case_id", "reason"}:
            raise ValueError("each exclusion must contain only case_id and reason")
        case_id = _text(item["case_id"], "exclusion.case_id")
        if case_id not in case_ids or case_id in excluded_ids:
            raise ValueError("exclusions must name each known case at most once")
        excluded_ids.add(case_id)
        exclusions.append(dict(case_id=case_id, reason=_text(item["reason"], "exclusion.reason")))
    exclusions.sort(key=lambda item: item["case_id"])

    secondary = raw.get("secondary_metrics", [])
    if not isinstance(secondary, list):
        raise ValueError("secondary_metrics must be a list")
    secondary = [_text(item, "secondary metric") for item in secondary]
    evaluator = raw.get("evaluator", {})
    if isinstance(evaluator, str):
        evaluator = {"name": _text(evaluator, "evaluator")}
    if not isinstance(evaluator, Mapping):
        raise ValueError("evaluator must be an object")
    evaluator = _json_value(evaluator, "evaluator")
    if evaluator.get("independent", True) is not True:
        raise ValueError("the evaluator must be declared independent")
    evaluator.setdefault("independent", True)
    evaluator.setdefault("truth_visibility", "external")
    evaluator.setdefault("implementation", "declarative")
    if evaluator["truth_visibility"] != "external":
        raise ValueError("reference truth must remain external to attempt execution")

    supported = {
        "schema",
        "protocol_id",
        "version",
        "question",
        "cases",
        "modes",
        "trials",
        "budgets",
        "agent_cap",
        "primary_metric",
        "secondary_metrics",
        "exclusions",
        "unknown_rules",
        "evaluator",
        "randomization",
        "seed",
        "controls",
        "build",
        "notes",
    }
    unknown = set(raw) - supported
    if unknown:
        raise ValueError(f"protocol has unsupported fields: {sorted(unknown)}")

    result = {
        "schema": PROTOCOL,
        "protocol_id": protocol_id,
        "version": version,
        "question": question,
        "cases": cases,
        "modes": modes,
        "trials": trials,
        "budgets": budgets,
        "agent_cap": agent_cap,
        "primary_metric": _json_value(raw.get("primary_metric", "correct_disposition"), "primary_metric"),
        "secondary_metrics": secondary,
        "exclusions": exclusions,
        "unknown_rules": _json_value(
            raw.get("unknown_rules", {"allowed": True, "decisive_claim": False}), "unknown_rules"
        ),
        "evaluator": evaluator,
        "randomization": _json_value(raw.get("randomization", {"identifiers": "randomized", "balanced": True})),
        "seed": _json_value(raw.get("seed"), "seed"),
        "controls": _json_value(raw.get("controls", "open_synthetic")),
        "build": _json_value(raw.get("build", {"identity": "candidate"})),
        "notes": _text(raw.get("notes", "Locked before result inspection"), "notes"),
        "preregistration": {
            "locked": True,
            "case_order": "case_id",
            "truth_visibility": "external",
            "unknowns_in_denominator": True,
            "failed_runs_in_denominator": True,
            "exclusions_explicit": True,
        },
    }
    return result


def preregister_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and seal a protocol without executing or revealing its evaluator."""

    return _seal(_normalise_protocol(protocol))


compile_protocol = preregister_protocol
preregister = preregister_protocol


def _cost(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError("attempt.cost must be an object")
    allowed = set(_COST_FIELDS) | {"elapsed_time_s", "disk_bytes", "bytes"}
    if set(value) - allowed:
        raise ValueError(f"unknown cost fields: {sorted(set(value) - allowed)}")
    result = {field: 0.0 for field in _COST_FIELDS}
    for key, item in value.items():
        target = {"elapsed_time_s": "wall_time_s", "disk_bytes": "retained_bytes", "bytes": "retained_bytes"}.get(
            key, key
        )
        number = _number(item, f"cost.{key}")
        if number < 0:
            raise ValueError("cost fields cannot be negative")
        result[target] += number
    return result


def _grade(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError("assessment must be an object")
    allowed = {"correct", "disposition", "primary_value", "reference_value", "reviewed", "reason"}
    if set(value) - allowed:
        raise ValueError(f"unsupported assessment fields: {sorted(set(value) - allowed)}")
    result = _json_value(value, "assessment")
    if "correct" in result and not isinstance(result["correct"], bool):
        raise ValueError("assessment.correct must be boolean")
    if "reviewed" in result and not isinstance(result["reviewed"], bool):
        raise ValueError("assessment.reviewed must be boolean")
    if "disposition" in result:
        result["disposition"] = _text(result["disposition"], "assessment.disposition")
    if "reason" in result:
        result["reason"] = _text(result["reason"], "assessment.reason")
    return result


def _budget_exceeded(protocol: Mapping[str, Any], cost: Mapping[str, float]) -> list[str]:
    return [
        key
        for key, limit in protocol["budgets"].items()
        if limit is not None and cost[key] > limit + max(1.0e-12, abs(limit) * 1.0e-12)
    ]


def _attempt_semantics(data: Mapping[str, Any]) -> dict[str, Any]:
    """Select the normalized attempt fields covered by the semantic receipt."""

    return {
        key: data[key]
        for key in (
            "protocol_sha256",
            "case_id",
            "mode",
            "status",
            "run_id",
            "trial",
            "cost",
            "budget_exceeded",
            "metrics",
            "assessment",
            "claims",
            "evidence",
            "reason",
            "failure_class",
            "model",
            "build_identity",
            "outputs_sha256",
            "trace_sha256",
        )
    }


def record_attempt(
    protocol: Mapping[str, Any],
    attempt: Mapping[str, Any] | None = None,
    *,
    expected_protocol_sha256: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    """Validate one visible attempt and attach a deterministic identity.

    A budget overrun is retained as an exhausted failure.  Only an attempt
    labelled ``complete`` is rejected for exceeding a locked resource cap;
    this prevents a successful-looking result from bypassing the declared
    evaluation ceiling while preserving the failure in the denominator.
    """

    protocol_data, protocol_sha256 = _protocol_data(protocol, expected_protocol_sha256)
    if attempt is None:
        attempt = fields
    elif fields:
        raise ValueError("provide attempt either as a mapping or keyword fields, not both")
    if not isinstance(attempt, Mapping):
        raise ValueError("attempt must be an object")
    raw = _json_value(attempt, "attempt")
    required = {"case_id", "mode", "status", "run_id", "cost"}
    if not required <= set(raw):
        raise ValueError(f"attempt requires {sorted(required)}")
    allowed = {
        "case_id",
        "mode",
        "status",
        "run_id",
        "trial",
        "cost",
        "metrics",
        "assessment",
        "claims",
        "evidence",
        "reason",
        "failure_class",
        "model",
        "build_identity",
        "outputs_sha256",
        "trace_sha256",
        "attempt_id",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"attempt has unsupported fields: {sorted(unknown)}")
    case_id = _text(raw["case_id"], "attempt.case_id")
    cases = {case["case_id"]: case for case in protocol_data["cases"]}
    if case_id not in cases:
        raise ValueError(f"attempt names unknown case {case_id!r}")
    mode = _text(raw["mode"], "attempt.mode")
    if mode not in protocol_data["modes"] or ("modes" in cases[case_id] and mode not in cases[case_id]["modes"]):
        raise ValueError(f"mode {mode!r} is not scheduled for {case_id!r}")
    status = _text(raw["status"], "attempt.status")
    if status not in _STATUS_SET:
        raise ValueError(f"unsupported attempt status {status!r}")
    run_id = _text(raw["run_id"], "attempt.run_id")
    trial = _integer(raw.get("trial", 1), "attempt.trial", minimum=1, maximum=10_000)
    max_trials = cases[case_id].get("trials", protocol_data["trials"])
    if trial > max_trials:
        raise ValueError(f"attempt.trial exceeds the locked repetition count for {case_id!r}")
    cost = _cost(raw["cost"])
    exceeded = _budget_exceeded(protocol_data, cost)
    if status == "complete" and exceeded:
        raise ValueError(f"complete attempt exceeds locked budget: {', '.join(exceeded)}")
    metrics = raw.get("metrics", {})
    if not isinstance(metrics, Mapping):
        raise ValueError("attempt.metrics must be an object")
    metrics = _json_value(metrics, "attempt.metrics")
    assessment = _grade(raw.get("assessment"))
    evidence = raw.get("evidence", [])
    if not isinstance(evidence, list):
        raise ValueError("attempt.evidence must be a list")
    evidence = _json_value(evidence, "attempt.evidence")
    for item in evidence:
        if isinstance(item, str):
            _digest(item, "attempt evidence digest")
        elif isinstance(item, Mapping) and "sha256" in item:
            _digest(item["sha256"], "attempt evidence digest")
    for key in ("outputs_sha256", "trace_sha256"):
        if key in raw:
            raw[key] = _digest(raw[key], f"attempt.{key}")
    if "reason" in raw:
        raw["reason"] = _text(raw["reason"], "attempt.reason")
    if "failure_class" in raw:
        raw["failure_class"] = _text(raw["failure_class"], "attempt.failure_class")
    attempt_id = canonical_digest([protocol_sha256, case_id, mode, trial, run_id])
    if "attempt_id" in raw and _digest(raw["attempt_id"], "attempt_id") != attempt_id:
        raise ValueError("attempt_id does not match the locked case, mode, trial and run")
    data = {
        "schema": ATTEMPT,
        "protocol_sha256": protocol_sha256,
        "attempt_id": attempt_id,
        "case_id": case_id,
        "mode": mode,
        "status": status,
        "run_id": run_id,
        "trial": trial,
        "cost": cost,
        "budget_exceeded": exceeded,
        "metrics": metrics,
        "assessment": assessment,
        "claims": _json_value(raw.get("claims", []), "attempt.claims"),
        "evidence": evidence,
        "reason": raw.get("reason"),
        "failure_class": raw.get("failure_class"),
        "model": _json_value(raw.get("model", {"id": "unspecified"}), "attempt.model"),
        "build_identity": _json_value(raw.get("build_identity", {"id": "unspecified"}), "attempt.build_identity"),
        "outputs_sha256": raw.get("outputs_sha256"),
        "trace_sha256": raw.get("trace_sha256"),
        "limitations": [
            "Attempt payload contains no evaluator truth or executable import pointer.",
            "A non-complete status remains in the qualification denominator.",
        ],
    }
    data["semantics_sha256"] = canonical_digest(_attempt_semantics(data))
    return _seal(data)


def _revalidate_attempt_packet(
    packet: Mapping[str, Any], protocol_data: Mapping[str, Any], protocol_sha256: str
) -> dict[str, Any]:
    """Re-run ``record_attempt`` on a sealed packet before scoring it.

    The outer packet digest is not an authenticity mechanism: a caller can
    modify a normalized cost or outcome and recompute that digest.  Rebuilding
    the packet through the same semantic owner catches unsupported fields,
    invalid cells, normalization drift, and a stale semantic receipt.
    """

    data = _open_packet(packet, ATTEMPT)
    if data.get("protocol_sha256") != protocol_sha256:
        raise ValueError("Attempt packet belongs to a different protocol")
    raw = {
        key: data[key]
        for key in (
            "case_id",
            "mode",
            "status",
            "run_id",
            "trial",
            "cost",
            "metrics",
            "assessment",
            "claims",
            "evidence",
            "reason",
            "failure_class",
            "model",
            "build_identity",
            "outputs_sha256",
            "trace_sha256",
            "attempt_id",
        )
        if key in data and data[key] is not None
    }
    try:
        rebuilt = record_attempt(
            {"data": protocol_data, "sha256": protocol_sha256},
            raw,
            expected_protocol_sha256=protocol_sha256,
        )
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"Attempt packet failed semantic validation: {exc}") from exc
    if rebuilt["data"] != data:
        raise ValueError("Attempt packet failed semantic validation: normalized fields changed")
    if data.get("semantics_sha256") != canonical_digest(_attempt_semantics(data)):
        raise ValueError("Attempt packet failed semantic validation: semantic receipt mismatch")
    return data


def _normalise_attempts(
    protocol_data: Mapping[str, Any], protocol_sha256: str, attempts: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes)):
        raise ValueError("attempts must be a sequence")
    packets = []
    ids = set()
    cells = set()
    for item in attempts:
        if isinstance(item, Mapping) and set(item) == {"data", "sha256"}:
            data = _revalidate_attempt_packet(item, protocol_data, protocol_sha256)
        else:
            packet = record_attempt({"data": protocol_data, "sha256": protocol_sha256}, item)
            data = packet["data"]
        if data["attempt_id"] in ids:
            raise ValueError("duplicate attempt identity")
        ids.add(data["attempt_id"])
        cell = (data["case_id"], data["mode"], data["trial"])
        if cell in cells:
            raise ValueError("duplicate scheduled case/mode/trial cell")
        cells.add(cell)
        packets.append(data)
    return sorted(packets, key=lambda data: data["attempt_id"])


def _empty_bucket(planned: int = 0) -> dict[str, Any]:
    return {
        "planned": planned,
        "attempted": 0,
        "not_run": planned,
        "excluded": 0,
        "eligible": planned,
        "completed": 0,
        "passed": 0,
        "incorrect": 0,
        "graded": 0,
        "partial": 0,
        "unsupported": 0,
        "failed": 0,
        "blocked": 0,
        "unknown": 0,
        "abstained": 0,
        "cancelled": 0,
        "budget_exhausted": 0,
        "cost": {field: 0.0 for field in _COST_FIELDS},
        "failure_reasons": {},
    }


def _finish_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    eligible = bucket["eligible"]
    attempted = bucket["attempted"]
    graded = bucket["graded"]
    passed = bucket["passed"]
    bucket["not_run"] = max(0, eligible - attempted)
    bucket["coverage"] = attempted / eligible if eligible else None
    bucket["completion_rate"] = bucket["completed"] / eligible if eligible else None
    # This is deliberately the release-facing rate: all non-excluded planned
    # cells, including unknown, blocked, failed and not-run cells, are in the
    # denominator.  ``conditional_pass_rate`` is provided for diagnostics.
    bucket["pass_rate"] = passed / eligible if eligible else None
    bucket["conditional_pass_rate"] = passed / graded if graded else None
    bucket["failure_rate"] = (eligible - passed) / eligible if eligible else None
    bucket["pass_rate_denominator"] = eligible
    bucket["failure_denominator"] = eligible
    bucket["conditional_pass_rate_denominator"] = graded
    bucket["uncertainty"] = {
        "pass_rate": _wilson(passed, eligible),
        "conditional_pass_rate": _wilson(passed, graded),
    }
    bucket["mean_cost_per_attempt"] = (
        {key: value / attempted for key, value in bucket["cost"].items()} if attempted else None
    )
    bucket["failure_reasons"] = dict(sorted(bucket["failure_reasons"].items()))
    return bucket


def _attach_budget(bucket: dict[str, Any], budgets: Mapping[str, float | None]) -> None:
    bucket["budget_per_attempt"] = dict(budgets)
    bucket["reserved_budget"] = {
        key: (limit * bucket["eligible"] if limit is not None else None) for key, limit in budgets.items()
    }
    bucket["cost_scope"] = "observed attempt costs; reserved budget is a ceiling, not a monetary estimate"


def _add_cost(bucket: dict[str, Any], cost: Mapping[str, float]) -> None:
    for key in _COST_FIELDS:
        bucket["cost"][key] += float(cost[key])


def _planned_slots(protocol_data: Mapping[str, Any]):
    exclusions = {item["case_id"]: item["reason"] for item in protocol_data["exclusions"]}
    for case in protocol_data["cases"]:
        modes = case.get("modes", protocol_data["modes"])
        trials = case.get("trials", protocol_data["trials"])
        for mode in modes:
            for trial in range(1, trials + 1):
                yield case, mode, trial, exclusions.get(case["case_id"])


def _can_pass(item: Mapping[str, Any], rules: Any) -> bool:
    if item["budget_exceeded"]:
        return False
    status = item["status"]
    if status == "complete":
        return True
    if not isinstance(rules, Mapping):
        return False
    if status in {"unknown", "abstained"}:
        return rules.get("allowed", True) is True and rules.get("unknown_is_allowed", True) is True
    # A required refusal of unusable inputs differs from an execution blocker.
    return (
        status == "blocked"
        and item.get("failure_class") == "unsupported_input"
        and rules.get("unusable_inputs_block_claims") is True
    )


def _count_attempt(bucket: dict[str, Any], item: Mapping[str, Any], rules: Any) -> None:
    bucket["attempted"] += 1
    bucket["not_run"] -= 1
    status = item["status"]
    bucket["completed" if status == "complete" else status] += 1
    if item["budget_exceeded"]:
        bucket["budget_exhausted"] += 1
    assessment = item["assessment"]
    if assessment.get("reviewed") is True and "correct" in assessment:
        bucket["graded"] += 1
        passed = assessment["correct"] and _can_pass(item, rules)
        bucket["passed" if passed else "incorrect"] += 1
    _add_cost(bucket, item["cost"])
    reason = item.get("failure_class") or item.get("reason")
    if reason:
        reasons = bucket["failure_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1


def _score_bucket_map(protocol_data: Mapping[str, Any], attempts: Sequence[Mapping[str, Any]]):
    buckets: dict[str, dict[str, Any]] = {"overall": _empty_bucket()}
    for mode in protocol_data["modes"]:
        buckets[f"mode:{mode}"] = _empty_bucket()
    for case in protocol_data["cases"]:
        buckets.setdefault(f"group:{case['group']}", _empty_bucket())
        buckets.setdefault(f"input_family:{case['input_family']}", _empty_bucket())
        buckets.setdefault(f"stratum:{case['stratum']}", _empty_bucket())
    by_cell = {(item["case_id"], item["mode"], item["trial"]): item for item in attempts}
    for case, mode, trial, exclusion_reason in _planned_slots(protocol_data):
        keys = [
            "overall",
            f"mode:{mode}",
            f"group:{case['group']}",
            f"input_family:{case['input_family']}",
            f"stratum:{case['stratum']}",
        ]
        for key in keys:
            buckets[key]["planned"] += 1
            buckets[key]["not_run"] += 1
            buckets[key]["eligible"] += 1
        if exclusion_reason is not None:
            for key in keys:
                bucket = buckets[key]
                bucket["excluded"] += 1
                bucket["eligible"] -= 1
                bucket["not_run"] -= 1
            continue
        item = by_cell.get((case["case_id"], mode, trial))
        if item is None:
            continue
        for key in keys:
            _count_attempt(buckets[key], item, protocol_data["unknown_rules"])
    for bucket in buckets.values():
        _finish_bucket(bucket)
        _attach_budget(bucket, protocol_data["budgets"])
    return buckets, by_cell


def score_protocol(
    protocol: Mapping[str, Any],
    attempts: Sequence[Mapping[str, Any]],
    *,
    expected_protocol_sha256: str | None = None,
    calibration: Mapping[str, Any] | None = None,
    build_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a scorecard whose primary denominator is every non-excluded cell."""

    protocol_data, protocol_sha256 = _protocol_data(protocol, expected_protocol_sha256)
    normalised = _normalise_attempts(protocol_data, protocol_sha256, attempts)
    buckets, by_cell = _score_bucket_map(protocol_data, normalised)
    exclusions = {item["case_id"]: item["reason"] for item in protocol_data["exclusions"]}
    cases = {case["case_id"]: case for case in protocol_data["cases"]}
    case_reports = {}
    for case_id, case in cases.items():
        case_attempts = [
            item
            for item in normalised
            if item["case_id"] == case_id and case_id not in exclusions
        ]
        case_bucket = _empty_bucket(
            len(case.get("modes", protocol_data["modes"])) * case.get("trials", protocol_data["trials"])
        )
        if case_id in exclusions:
            case_bucket["excluded"] = case_bucket["planned"]
            case_bucket["eligible"] = 0
            case_bucket["not_run"] = 0
        else:
            for item in case_attempts:
                _count_attempt(case_bucket, item, protocol_data["unknown_rules"])
        _finish_bucket(case_bucket)
        _attach_budget(case_bucket, protocol_data["budgets"])
        case_reports[case_id] = case_bucket
    calibration_sha256 = None
    if calibration is not None:
        calibration_data = _open_packet(calibration, CALIBRATION)
        if calibration_data.get("protocol_sha256") not in (None, protocol_sha256):
            raise ValueError("calibration belongs to a different protocol")
        calibration_sha256 = calibration["sha256"]
    identity = _json_value(build_identity or {"id": "unspecified"}, "build_identity")
    if not isinstance(identity, Mapping):
        raise ValueError("build_identity must be an object")
    overall = buckets["overall"]
    independent_case_ids = [case_id for case_id in cases if case_id not in exclusions]
    attempted_case_ids = sorted({item["case_id"] for item in normalised if item["case_id"] in independent_case_ids})
    data = {
        "schema": SCORECARD,
        "protocol_sha256": protocol_sha256,
        "protocol_id": protocol_data["protocol_id"],
        "protocol_version": protocol_data["version"],
        "build_identity": identity,
        "primary_metric": protocol_data["primary_metric"],
        "overall": overall,
        "by_mode": {key.removeprefix("mode:"): buckets[key] for key in buckets if key.startswith("mode:")},
        "by_group": {key.removeprefix("group:"): buckets[key] for key in buckets if key.startswith("group:")},
        "by_input_family": {
            key.removeprefix("input_family:"): buckets[key] for key in buckets if key.startswith("input_family:")
        },
        "by_stratum": {key.removeprefix("stratum:"): buckets[key] for key in buckets if key.startswith("stratum:")},
        "cases": case_reports,
        "independent_history_count": len(independent_case_ids),
        "attempted_history_count": len(attempted_case_ids),
        "attempted_history_ids": attempted_case_ids,
        "exclusions": protocol_data["exclusions"],
        "attempt_ids": [item["attempt_id"] for item in normalised],
        "calibration_sha256": calibration_sha256,
        "denominator_policy": {
            "primary": "planned_non_excluded",
            "eligible": overall["eligible"],
            "unknowns_in_denominator": True,
            "failed_runs_in_denominator": True,
            "not_run_in_denominator": True,
            "exclusions_removed_only_when_preregistered": True,
            "conditional_accuracy_requires_independent_grade": True,
        },
        "limitations": [
            "Synthetic qualification does not establish an operational error rate.",
            "Repeated trials share a history and do not increase the independent-history denominator.",
            "A scorecard does not validate a simulator, model, or physical reference by itself.",
        ],
    }
    return _seal(data)


def _vector(value: Any, name: str) -> list[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [_number(value, name)]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError(f"{name} must be a finite scalar or vector")
    return [_number(item, name) for item in value]


def calibrate_uncertainty(
    samples: Sequence[Mapping[str, Any]],
    *,
    protocol_sha256: str | None = None,
    nominal_levels: Sequence[float] = (0.5, 0.8, 0.95),
) -> dict[str, Any]:
    """Calibrate intervals on independent histories, counting one history once."""

    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)) or not samples:
        raise ValueError("samples must be a nonempty sequence")
    levels = [_number(level, "nominal level") for level in nominal_levels]
    if not levels or any(not 0 < level < 1 for level in levels) or len(set(levels)) != len(levels):
        raise ValueError("nominal_levels must be unique values strictly between zero and one")
    ids = set()
    rows = []
    for index, item in enumerate(samples):
        if not isinstance(item, Mapping):
            raise ValueError(f"calibration sample {index} must be an object")
        sample = _json_value(item, f"sample[{index}]", allow_forbidden={"truth"})
        case_id = _text(sample.get("case_id", sample.get("history_id")), "calibration case_id")
        if case_id in ids:
            raise ValueError("calibration samples must be independent and have unique case IDs")
        ids.add(case_id)
        provenance = sample.get("provenance", {})
        if not isinstance(provenance, Mapping):
            raise ValueError(f"calibration sample {case_id!r} provenance must be an object")
        if sample.get("independent", provenance.get("independent")) is not True:
            raise ValueError(f"calibration sample {case_id!r} must declare independent=true")
        truth = _vector(sample.get("truth"), f"{case_id}.truth")
        intervals = sample.get("intervals")
        if intervals is None:
            level = _number(sample.get("nominal_level", levels[-1]), f"{case_id}.nominal_level")
            intervals = {str(level): [sample.get("lower"), sample.get("upper")]}
        if not isinstance(intervals, Mapping):
            raise ValueError(f"{case_id}.intervals must be an object")
        parsed = {}
        for raw_level, bounds in intervals.items():
            level = _number(float(raw_level), f"{case_id}.interval level")
            if level not in levels:
                raise ValueError(f"{case_id} supplies an unregistered nominal level {level}")
            if not isinstance(bounds, Sequence) or isinstance(bounds, (str, bytes)) or len(bounds) != 2:
                raise ValueError(f"{case_id} interval must be [lower, upper]")
            lower, upper = _vector(bounds[0], f"{case_id}.lower"), _vector(bounds[1], f"{case_id}.upper")
            if len(lower) != len(truth) or len(upper) != len(truth) or any(a > b for a, b in zip(lower, upper)):
                raise ValueError(f"{case_id} interval shape or ordering mismatch")
            parsed[level] = (lower, upper)
        rows.append((case_id, truth, parsed))
    by_level = {}
    for level in levels:
        covered = 0
        widths = []
        for _, truth, intervals in rows:
            if level not in intervals:
                continue
            lower, upper = intervals[level]
            covered += int(all(a <= x <= b for x, a, b in zip(truth, lower, upper)))
            widths.append(sum(b - a for a, b in zip(lower, upper)) / len(lower))
        if not widths:
            raise ValueError(f"no calibration intervals supplied at nominal level {level}")
        interval = _wilson(covered, len(widths))
        by_level[str(level)] = {
            "nominal": level,
            "coverage": interval,
            "mean_interval_width": sum(widths) / len(widths),
            "n_histories": len(widths),
            "independence_unit": "history",
        }
    data = {
        "schema": CALIBRATION,
        "protocol_sha256": _digest(protocol_sha256) if protocol_sha256 is not None else None,
        "sample_ids": sorted(ids),
        "n_histories": len(rows),
        "levels": by_level,
        "assumptions": [
            "Each history is independently generated and counted once.",
            "A vector interval is covered only when all components are covered; components are not treated as independent draws.",
            "Wilson bounds describe finite-sample binomial uncertainty, not physical model validity.",
        ],
        "limitations": ["Calibration does not qualify a probability claim outside the declared regime and history population."],
    }
    return _seal(data)


def calibrate_selected_gain(
    controls: Sequence[Mapping[str, Any]],
    observed_gain_nats: float,
    *,
    protocol_sha256: str | None = None,
) -> dict[str, Any]:
    """Calibrate a selected gain against complete independent null searches."""

    if not isinstance(controls, Sequence) or isinstance(controls, (str, bytes)) or not controls:
        raise ValueError("controls must be a nonempty sequence")
    observed = _number(observed_gain_nats, "observed_gain_nats")
    ids = set()
    gains = []
    for index, item in enumerate(controls):
        if not isinstance(item, Mapping):
            raise ValueError(f"control {index} must be an object")
        control_id = _text(item.get("control_id", item.get("case_id")), "control_id")
        if control_id in ids:
            raise ValueError("null controls must have unique IDs")
        ids.add(control_id)
        provenance = item.get("provenance", {})
        if not isinstance(provenance, Mapping):
            raise ValueError(f"null control {control_id!r} provenance must be an object")
        if item.get("independent", provenance.get("independent")) is not True:
            raise ValueError(f"null control {control_id!r} must declare independent=true")
        gain = item.get("max_selected_gain_nats", item.get("gain_nats"))
        gains.append(_number(gain, f"{control_id}.gain_nats"))
    exceedances = sum(gain >= observed for gain in gains)
    total = len(gains)
    tail = (1 + exceedances) / (1 + total)
    interval = _wilson(exceedances, total)
    data = {
        "schema": GAIN_CALIBRATION,
        "protocol_sha256": _digest(protocol_sha256) if protocol_sha256 is not None else None,
        "observed_gain_nats": observed,
        "null_control_ids": sorted(ids),
        "n_independent_null_histories": total,
        "exceedances": exceedances,
        "empirical_tail": tail,
        "tail_uncertainty": interval,
        "resolution": 1 / (1 + total),
        "method": "plus-one empirical tail",
        "assumptions": [
            "Null controls are complete independent full-search runs and exchangeable with the observed search.",
            "A selected-gain calibration is not a posterior probability or a real-world false-positive rate.",
        ],
        "limitations": ["The finite control set limits tail resolution; claims below that resolution are withheld."],
    }
    return _seal(data)


def compare_scorecards(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    """Compare scorecards only when their locked protocol and planned cells agree."""

    left_data = _open_packet(left, SCORECARD)
    right_data = _open_packet(right, SCORECARD)
    if left_data["protocol_sha256"] != right_data["protocol_sha256"]:
        raise ValueError("scorecards use different locked protocols")
    if left_data["overall"]["planned"] != right_data["overall"]["planned"]:
        raise ValueError("scorecards have different planned denominators")
    if set(left_data["cases"]) != set(right_data["cases"]):
        raise ValueError("scorecards have different case sets")
    left_overall, right_overall = left_data["overall"], right_data["overall"]
    cost_delta = {
        key: right_overall["cost"][key] - left_overall["cost"][key] for key in _COST_FIELDS
    }
    status_delta = {
        key: right_overall.get(key, 0) - left_overall.get(key, 0)
        for key in (
            "passed",
            "incorrect",
            "completed",
            "partial",
            "unsupported",
            "failed",
            "blocked",
            "unknown",
            "abstained",
            "cancelled",
            "not_run",
        )
    }
    data = {
        "schema": COMPARISON,
        "protocol_sha256": left_data["protocol_sha256"],
        "left": {"scorecard_sha256": left["sha256"], "build_identity": left_data["build_identity"]},
        "right": {"scorecard_sha256": right["sha256"], "build_identity": right_data["build_identity"]},
        "delta": {
            "pass_rate": right_overall["pass_rate"] - left_overall["pass_rate"]
            if left_overall["pass_rate"] is not None and right_overall["pass_rate"] is not None
            else None,
            "conditional_pass_rate": right_overall["conditional_pass_rate"] - left_overall["conditional_pass_rate"]
            if left_overall["conditional_pass_rate"] is not None and right_overall["conditional_pass_rate"] is not None
            else None,
            "completion_rate": right_overall["completion_rate"] - left_overall["completion_rate"]
            if left_overall["completion_rate"] is not None and right_overall["completion_rate"] is not None
            else None,
            "cost": cost_delta,
            "statuses": status_delta,
        },
        "denominator_changed": left_overall["eligible"] != right_overall["eligible"],
        "uncertainty": {
            "method": "independent Wilson intervals are retained on each scorecard",
            "paired_comparison": "not available from scorecards alone; use history-level paired records",
        },
        "limitations": [
            "A scorecard comparison does not support a superiority claim without preregistered paired histories and a comparison interval.",
            "Cost differences are observed resource deltas, not monetary prices.",
        ],
    }
    return _seal(data)


def dispatch(action: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch the data-only qualification operations."""

    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must be a nonempty string")
    if not isinstance(args, Mapping):
        raise ValueError("args must be an object")
    action = action.strip()
    if action not in ROUTES:
        return {"status": "unsupported", "reason": f"Unknown operation {action!r}", "available_actions": sorted(ROUTES)}
    if action == "preregister_qualification":
        return preregister_protocol(args["protocol"])
    if action == "record_qualification_attempt":
        return record_attempt(
            args["protocol"], args["attempt"], expected_protocol_sha256=args.get("expected_protocol_sha256")
        )
    if action == "score_qualification":
        return score_protocol(
            args["protocol"],
            args["attempts"],
            expected_protocol_sha256=args.get("expected_protocol_sha256"),
            calibration=args.get("calibration"),
            build_identity=args.get("build_identity"),
        )
    if action == "calibrate_uncertainty":
        return calibrate_uncertainty(
            args["samples"], protocol_sha256=args.get("protocol_sha256"), nominal_levels=args.get("nominal_levels", (0.5, 0.8, 0.95))
        )
    if action == "calibrate_selected_gain":
        return calibrate_selected_gain(
            args["controls"], args["observed_gain_nats"], protocol_sha256=args.get("protocol_sha256")
        )
    if action == "compare_qualification":
        return compare_scorecards(args["left"], args["right"])
    raise AssertionError(f"Unhandled qualification action {action}")


__all__ = [
    "ATTEMPT",
    "ATTEMPT_SCHEMA",
    "CALIBRATION",
    "COMPARISON",
    "GAIN_CALIBRATION",
    "PROTOCOL",
    "PROTOCOL_SCHEMA",
    "ROUTES",
    "SCORECARD",
    "SCORECARD_SCHEMA",
    "calibrate_selected_gain",
    "calibrate_uncertainty",
    "compare_scorecards",
    "compile_protocol",
    "dispatch",
    "preregister",
    "preregister_protocol",
    "record_attempt",
    "score_protocol",
]
