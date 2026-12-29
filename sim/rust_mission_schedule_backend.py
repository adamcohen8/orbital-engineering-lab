"""Optional exact native subset search for validated mission schedules."""

from __future__ import annotations

from sim.rust_orbit_backend import _extension


def search(problem, candidates, transition_required, *, epsilon: float) -> tuple[int | None, int]:
    from sim.analysis.mission_scheduling import _transition_shortfall_s

    native = getattr(_extension(), "mission_schedule_search", None)
    if native is None:
        raise RuntimeError("Rust mission schedule backend requires mission_schedule_search")
    assets = sorted(problem.assets, key=lambda item: item.asset_id)
    asset_index = {item.asset_id: index for index, item in enumerate(assets)}
    asset_rows = [
        [item.storage_capacity_bytes, item.initial_storage_bytes, item.energy_budget_wh,
         item.maximum_payload_duty_cycle]
        for item in assets
    ]
    kind_code = {"observation": 0, "downlink": 1, "other": 2}
    opportunity_rows = [
        [asset_index[item.asset_id], kind_code[item.kind], item.start_s, item.end_s,
         item.objective_value, item.energy_cost_wh, item.data_volume_bytes,
         item.downlink_capacity_bytes]
        for item in candidates
    ]
    chronological = sorted(
        range(len(candidates)),
        key=lambda index: (
            candidates[index].start_s, candidates[index].end_s, candidates[index].opportunity_id,
        ),
    )
    orders = [
        [index for index in chronological if candidates[index].asset_id == asset.asset_id]
        for asset in assets
    ]
    station_conflicts = [0] * len(candidates)
    transition_conflicts = [0] * len(candidates)
    for first_offset, first_index in enumerate(chronological):
        first = candidates[first_index]
        for second_index in chronological[first_offset + 1 :]:
            second = candidates[second_index]
            overlap = first.end_s - second.start_s > epsilon
            if overlap and first.kind == second.kind == "downlink" and first.station_id == second.station_id:
                station_conflicts[first_index] |= 1 << second_index
            if first.asset_id != second.asset_id:
                continue
            asset = assets[asset_index[first.asset_id]]
            if overlap or _transition_shortfall_s(first, second, transition_required(first, second, asset)) > epsilon:
                transition_conflicts[first_index] |= 1 << second_index
    # A larger minimum is equally infeasible and need not fit a Rust usize.
    minimum_observations = min(problem.minimum_selected_observations, len(candidates) + 1)
    return native(
        asset_rows, opportunity_rows, orders, station_conflicts, transition_conflicts,
        minimum_observations, problem.require_observation_delivery_by_horizon,
        problem.horizon_end_s - problem.horizon_start_s,
    )
