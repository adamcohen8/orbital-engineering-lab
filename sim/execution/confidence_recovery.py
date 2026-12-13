"""Execution adapter for bounded design-recovery studies.

The adapter owns orchestration and provenance.  The numerical runner remains
owned by the selected simulator or study adapter.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

from sim.analysis.confidence_recovery import (
    confirm,
    screen,
    select,
    verify_confirmation,
    verify_screen,
    verify_selection,
)


def run_recovery(
    plan: Mapping[str, Any],
    runner: Callable[[dict[str, Any]], Mapping[str, Any]],
    *,
    confirmation_cases: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Screen a frozen population and optionally run fresh confirmation cases."""

    screened = screen(plan, runner)
    selection = select(plan, screened)
    verify_selection(plan, screened, selection)
    confirmation = None
    if confirmation_cases is not None:
        confirmation = confirm(plan, selection, confirmation_cases, runner)
        verify_confirmation(plan, confirmation)
    result = {
        "schema_version": "oel.confidence.recovery_run.v1",
        "plan": plan,
        "screen": screened,
        "selection": selection,
        "confirmation": confirmation,
    }
    return result


def replay_recovery(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the content identities of a retained recovery packet."""

    if not isinstance(packet, Mapping) or set(packet) != {"schema_version", "plan", "screen", "selection", "confirmation"}:
        raise ValueError("Expected a recovery run packet")
    if packet.get("schema_version") != "oel.confidence.recovery_run.v1":
        raise ValueError("Expected a recovery run packet")
    from sim.analysis.confidence_recovery import validate_plan

    plan = packet.get("plan")
    validate_plan(plan)
    screened = packet.get("screen")
    selection = packet.get("selection")
    verify_screen(plan, screened)
    verify_selection(plan, screened, selection)
    confirmation = packet.get("confirmation")
    if confirmation is not None:
        if confirmation.get("selection_sha256") != selection.get("selection_sha256"):
            raise ValueError("Confirmation does not belong to the retained selection")
        verify_confirmation(plan, confirmation)
    return dict(packet)


__all__ = ["run_recovery", "replay_recovery"]
