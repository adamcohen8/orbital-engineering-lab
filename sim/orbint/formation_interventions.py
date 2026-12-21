"""Installed ORBINT route for relative-formation intervention assessment."""

from __future__ import annotations

from typing import Any, Mapping

from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.formation_interventions import _jsonable, evaluate_formation_interventions

from .comparison_contract import digest

ROUTES = {
    "evaluate_formation_interventions": (
        "compute",
        "request expected_sha256",
        "",
        "Compare passive, acquisition and maintenance explanations on an independent relative confirmation arc.",
    ),
}


def dispatch(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    if name != "evaluate_formation_interventions":
        raise ValueError(f"Unknown formation intervention action {name!r}")
    request = args["request"]
    expected = digest(args["expected_sha256"])
    if canonical_digest(_jsonable(request)) != expected:
        raise ValueError("Changed formation intervention request")
    return evaluate_formation_interventions(request, expected_sha256=expected)


__all__ = ["ROUTES", "dispatch"]
