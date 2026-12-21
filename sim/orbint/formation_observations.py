"""ORBINT route for native cooperative relative-observation fitting."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sim.estimation.formation_observations import solve_native_relative_od

ROUTES = {
    "fit_native_relative_od": (
        "compute",
        "observations chief_id deputy_id measurement_model dynamics_model initial_guess_ric",
        "frame measurement_origin issue_cutoff_s fit_cutoff_s fit_duration_s holdout_duration_s mean_motion_rad_s",
        "Fit a declared native cooperative relative-observation mask with the maintained relative-OD owner.",
    ),
}


def dispatch(action: str, args: Mapping[str, Any]) -> dict[str, Any]:
    if action != "fit_native_relative_od":
        raise ValueError(f"Unknown formation-observation action {action!r}")
    if not isinstance(args, Mapping):
        raise ValueError("args must be an object")
    values = dict(args)
    observations = values.pop("observations", None)
    chief_id = values.pop("chief_id", None)
    deputy_id = values.pop("deputy_id", None)
    measurement_model = values.pop("measurement_model", None)
    frame = values.pop("frame", "RIC")
    measurement_origin = values.pop("measurement_origin", None)
    issue_cutoff_s = values.pop("issue_cutoff_s", None)
    if observations is None or chief_id is None or deputy_id is None or measurement_model is None:
        raise ValueError("observations, chief_id, deputy_id, and measurement_model are required")
    return solve_native_relative_od(
        observations,
        chief_id=str(chief_id),
        deputy_id=str(deputy_id),
        measurement_model=str(measurement_model),
        frame=str(frame),
        measurement_origin=measurement_origin,
        issue_cutoff_s=issue_cutoff_s,
        **values,
    )


__all__ = ["ROUTES", "dispatch"]
