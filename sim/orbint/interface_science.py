"""Composable JSON adapters for the ORBINT science operations.

This module is deliberately thin.  The ORBINT interface already supplies the
versioned response envelope, input guard, read-only profile and file binding;
this module only advertises routes and delegates each supported operation to
the existing numerical owner.  It never constructs a model from input text or
implements a second propagation path.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from sim.estimation.forecast_tools import predict as _predict_measurements
from sim.estimation.forecast_tools import propagate as _propagate_uncertainty
from sim.estimation.formation_arcs import inspect_joint_arcs
from sim.estimation.physical_observability import analyze_physical_observability
from sim.estimation.uncertainty_propagation import verify_uncertainty_packet
from sim.estimation.uncertainty_verification import verify_uncertainty_profile

from .burn_histories import infer_burns, verify_burns
from .change_timeline import detect_changes, score_changes
from .comparison_contract import digest
from .force_properties import infer_forces, verify_forces
from .hypotheses import _ready
from .propulsion_properties import infer_propulsion, verify_propulsion
from .resource_properties import infer_resources, verify_resources

# The four tuple fields are part of the installed capability contract:
# mode, required names, optional names, description.  ``interface.py`` turns
# these into the common agent/CLI discovery response.
ROUTES: dict[str, tuple[str, str, str, str]] = {
    "characterize_behavior": (
        "compute",
        "request",
        "score_request",
        "Detect causal behavior changes and optionally score them against separate truth windows.",
    ),
    "estimate_properties": (
        "compute",
        "kind request",
        "receipt expected_sha256",
        "Estimate model-conditional force, burn, propulsion, or resource properties and replay a receipt.",
    ),
    "assess_identifiability": (
        "compute",
        "request",
        "",
        "Assess physical parameter combinations supported by a supplied design and covariance.",
    ),
    "predict_measurements": (
        "compute",
        "request",
        "",
        "Predict the supported native measurement schedule using the maintained forecast owner.",
    ),
    "propagate_uncertainty": (
        "compute",
        "prediction request",
        "",
        "Propagate the retained native prediction uncertainty through the maintained joint owner.",
    ),
    "verify_uncertainty": (
        "compute",
        "request",
        "",
        "Verify a frozen uncertainty calibration profile on independent units.",
    ),
    "inspect_knowledge": (
        "read",
        "issue expected_sha256 model_id decision_index",
        "role",
        "Inspect one permitted simulated-policy knowledge record from a pinned F issue.",
    ),
    "inspect_joint_arcs": (
        "read",
        "request",
        "",
        "Project pinned EME2000 chief and deputy arcs with full joint covariance.",
    ),
}


_PROPERTY_OWNERS = {
    "forces": (infer_forces, verify_forces),
    "burns": (infer_burns, verify_burns),
    "propulsion": (infer_propulsion, verify_propulsion),
    "resources": (infer_resources, verify_resources),
}

# Keep this local guard as a second boundary for direct Python callers.  The
# common interface has the same policy, but dispatch is intentionally useful
# on its own in tests and in small local tools.
_FORBIDDEN_KEY = re.compile(
    r"^(?:__.*|module|modules|import|imports|callable|factory|plugin|plugins|python|code|eval|exec|class)$",
    re.IGNORECASE,
)


def _guard(value: Any, path: str = "inputs") -> None:
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key)
            if _FORBIDDEN_KEY.fullmatch(key) or key.startswith("__"):
                raise ValueError(f"{path}.{key} cannot contain executable input")
            _guard(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _guard(item, f"{path}[{index}]")
        return
    if value is None or isinstance(value, (str, int, float, bool)):
        return
    raise ValueError(f"{path} must contain JSON values only")


def _json_request(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    _guard(value, name)
    try:
        # The operation boundary is JSON-shaped even when called from Python.
        # This also rejects NaN/Infinity before an owner can interpret them.
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be strict JSON") from exc
    return dict(value)


def _characterize_behavior(args: Mapping[str, Any]) -> dict[str, Any]:
    request = _json_request(args["request"], "request")
    detection = detect_changes(request)
    score_request = args.get("score_request")
    if score_request is None:
        return detection
    score = score_changes(_json_request(score_request, "score_request"))
    # Preserve both owner products without inventing an interpretation layer.
    return {"detection": detection, "score": score}


def _estimate_properties(args: Mapping[str, Any]) -> dict[str, Any]:
    kind = args.get("kind")
    if not isinstance(kind, str) or kind.strip().lower() not in _PROPERTY_OWNERS:
        raise ValueError(f"kind must be one of {sorted(_PROPERTY_OWNERS)}")
    request = _json_request(args["request"], "request")
    infer, verify = _PROPERTY_OWNERS[kind.strip().lower()]
    receipt = args.get("receipt")
    if receipt is None:
        return infer(request)
    receipt = _json_request(receipt, "receipt")
    expected = args.get("expected_sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError("expected_sha256 must be a SHA-256 digest")
    verified = verify(request, receipt, expected_sha256=expected.lower())
    return {"verified": bool(verified), "sha256": expected.lower(), "kind": kind.strip().lower()}


def _assess_identifiability(args: Mapping[str, Any]) -> dict[str, Any]:
    return analyze_physical_observability(_json_request(args["request"], "request"))


def _verify_uncertainty(args: Mapping[str, Any]) -> dict[str, Any]:
    request = _json_request(args["request"], "request")
    packet = request.get("packet")
    if not isinstance(packet, Mapping):
        raise ValueError("request.packet is required")
    if packet.get("schema") == "oel.uncertainty_propagation.v1" and set(request) == {"packet"}:
        return {
            "schema": "oel.uncertainty_propagation.v1",
            "verified": bool(verify_uncertainty_packet(packet)),
        }
    # The U2 verification owner has the frozen policy, split and envelope
    # contract.  Pass its declared request through unchanged.
    return verify_uncertainty_profile(**request)


def _inspect_knowledge(args: Mapping[str, Any]) -> dict[str, Any]:
    """Project one simulated F decision's delivered belief without truth.

    F's forecasts retain the actual belief supplied to each policy decision.
    This route exposes only that record, selected by the exact canonical
    forecast ID and decision index; it does not expose the Cartesian truth used
    to grade the synthetic study.
    """

    role = args.get("role", "simulated_policy")
    if role != "simulated_policy":
        raise ValueError("inspect_knowledge only permits the simulated_policy role")
    if type(args.get("decision_index")) is not int or args["decision_index"] < 0:
        raise ValueError("decision_index must be a nonnegative integer")
    model_id = args.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty exact forecast ID")
    expected = args.get("expected_sha256")
    if not isinstance(expected, str):
        raise ValueError("expected_sha256 is required")
    pin = digest(expected)
    issue = args.get("issue")
    if not isinstance(issue, Mapping):
        raise ValueError("issue must be a pinned F issue object")
    ready = _ready(issue, pin)
    forecasts = ready["search"]["data"]["issued"]["data"].get("forecasts", [])
    forecast = next((item for item in forecasts if item.get("ids") == [model_id]), None)
    if forecast is None:
        raise ValueError("model_id does not exactly match a frozen F forecast")
    decisions = forecast.get("variant", {}).get("decisions", [])
    index = args["decision_index"]
    if index >= len(decisions):
        raise ValueError("decision_index is outside the frozen forecast")
    decision = decisions[index]
    belief = decision.get("belief")
    return {
        "schema": "oel.orbint.knowledge_record.v1",
        "status": "ready" if belief is not None else "unavailable",
        "role": "simulated_policy",
        "source": "frozen_F_policy_issue",
        "issue_sha256": pin,
        "model_id": model_id,
        "decision_index": index,
        "decision_s": decision.get("at_s"),
        "belief": belief,
        "truth_excluded": True,
        "limitations": [
            "This is simulated onboard knowledge retained by the F policy forecast, not authorized telemetry.",
            "A belief record does not establish operator intent or physical accuracy.",
        ],
    }


def dispatch(action: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatch one operation to its authoritative owner and return its dict."""

    if not isinstance(action, str) or not action.strip():
        raise ValueError("action must be a non-empty string")
    if not isinstance(args, Mapping):
        raise ValueError("args must be an object")
    _guard(args)
    action = action.strip()
    if action not in ROUTES:
        return {
            "status": "unsupported",
            "reason": f"Unknown operation {action!r}",
            "available_actions": sorted(ROUTES),
        }
    if ROUTES[action][0] == "unsupported":
        return {
            "status": "unsupported",
            "missing_capability": {
                "operation": action,
                "reason": ROUTES[action][3],
                "required": ROUTES[action][1].split(),
            },
        }
    if action == "characterize_behavior":
        return _characterize_behavior(args)
    if action == "estimate_properties":
        return _estimate_properties(args)
    if action == "assess_identifiability":
        return _assess_identifiability(args)
    if action == "predict_measurements":
        return _predict_measurements(_json_request(args["request"], "request"))
    if action == "propagate_uncertainty":
        prediction = _json_request(args["prediction"], "prediction")
        request = _json_request(args["request"], "request")
        return _propagate_uncertainty(prediction, request)
    if action == "verify_uncertainty":
        return _verify_uncertainty(args)
    if action == "inspect_joint_arcs":
        return inspect_joint_arcs(args["request"])
    if action == "inspect_knowledge":
        return _inspect_knowledge(args)
    raise AssertionError(f"Unhandled ORBINT science action {action}")


__all__ = ["ROUTES", "dispatch"]
