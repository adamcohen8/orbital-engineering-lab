"""Public ORBINT routes for engineering decisions and studies.

This owner is an adapter only.  The numerical and evidence semantics live in
``sim.estimation.engineering_decisions`` and the existing forecast, knowledge,
uncertainty, observability and joint-arc owners.  The parent ORBINT interface
may register this module in its owner tuple when the release surface is ready.
"""

from __future__ import annotations

from collections.abc import Mapping

from .engineering_decisions import (
    assess_engineering_observation,
    compare_navigation_histories,
    generalization_client,
    generalization_matrix,
    inspect_engineering_knowledge,
    plan_engineering_observation,
    study_next_observation,
    study_unnecessary_maneuver,
)

ROUTES = {
    "engineering_observation_plan": (
        "compute",
        "request",
        "issue expected_sha256",
        "Freeze a discrimination, state-accuracy, or parameter-information comparison before reading future values; no scheduling.",
    ),
    "engineering_observation_assessment": (
        "compute",
        "proposal issue observations expected_sha256 observations_sha256",
        "",
        "Score a revealed observation packet and preserve missing counterfactuals.",
    ),
    "engineering_knowledge": (
        "read",
        "issue expected_sha256 model_id decision_index",
        "",
        "Project one simulated spacecraft knowledge record with packet and state ages.",
    ),
    "engineering_navigation_cross": (
        "read",
        "issue expected_sha256",
        "model_ids",
        "Compare visible decision traces across navigation histories without asserting intent.",
    ),
    "study_unnecessary_maneuver": (
        "compute",
        "issue expected_sha256",
        "later_issue later_expected_sha256",
        "Run a policy/navigation cross and optionally compare a separately pinned child issue.",
    ),
    "study_next_observation": (
        "compute",
        "proposal issue expected_sha256",
        "observations observations_sha256",
        "Run a frozen observation recommendation with an optional independent reveal.",
    ),
    "study_generalization": (
        "compute",
        "client request",
        "",
        "Run one of five direct public engineering clients without search or private orchestration.",
    ),
    "study_generalization_matrix": (
        "compute",
        "cases",
        "",
        "Run all five direct engineering clients and preserve independent results.",
    ),
}


def dispatch(action: str, args: Mapping[str, object]) -> dict:
    if action not in ROUTES:
        return {"status": "unsupported", "available_actions": sorted(ROUTES), "reason": f"Unknown operation {action!r}"}
    if not isinstance(args, Mapping):
        raise ValueError("args must be an object")
    if action == "engineering_observation_plan":
        return plan_engineering_observation(
            args.get("issue"), args["request"], expected_sha256=args.get("expected_sha256")
        )
    if action == "engineering_observation_assessment":
        return assess_engineering_observation(
            args["proposal"],
            args["issue"],
            args["observations"],
            expected_sha256=args["expected_sha256"],
            observations_sha256=args["observations_sha256"],
        )
    if action == "engineering_knowledge":
        return inspect_engineering_knowledge(
            args["issue"],
            expected_sha256=args["expected_sha256"],
            model_id=args["model_id"],
            decision_index=args["decision_index"],
        )
    if action == "engineering_navigation_cross":
        return compare_navigation_histories(
            args["issue"], expected_sha256=args["expected_sha256"], model_ids=args.get("model_ids")
        )
    if action == "study_unnecessary_maneuver":
        return study_unnecessary_maneuver(
            args["issue"],
            expected_sha256=args["expected_sha256"],
            later_issue=args.get("later_issue"),
            later_expected_sha256=args.get("later_expected_sha256"),
        )
    if action == "study_next_observation":
        return study_next_observation(
            args["proposal"],
            args["issue"],
            expected_sha256=args["expected_sha256"],
            observations=args.get("observations"),
            observations_sha256=args.get("observations_sha256"),
        )
    if action == "study_generalization":
        return generalization_client(args["client"], args["request"])
    if action == "study_generalization_matrix":
        return generalization_matrix(args["cases"])
    raise AssertionError(f"Unhandled engineering study action {action}")


__all__ = ["ROUTES", "dispatch"]
