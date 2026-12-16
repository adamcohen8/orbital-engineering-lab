"""Public-safe v1.6 tracking-network design fixture.

Run from the repository root with ``python examples/tracking_od/tracking_network_design.py``.
The fixture is synthetic and intentionally small enough for exact enumeration.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np

from sim.analysis.tracking_network import (
    NetworkConstraints,
    TrackingPass,
    compare_network_strategies,
    marginal_values,
    network_digest,
    paired_confirmation,
    search_tracking_network,
    station_position_eci_km,
    stress_scenarios,
)
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.frames import frame_context_from_mapping
from sim.dynamics.orbit.two_body import propagate_two_body_rk4
from sim.estimation.batch_least_squares import solve_batch_least_squares
from sim.estimation.ground_station_od import predict_ground_station_measurement
from sim.estimation.od_dynamics import EarthONP
from sim.estimation.parameters import EstimatedParameter, ParameterSet

_NOMINAL = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 1.0])
_SIGMA = np.array([1.0] * 3 + [0.001] * 3)
_STATIONS = {
    "north": {"lat_deg": 4.0, "lon_deg": -98.0, "alt_km": 0.0},
    "east": {"lat_deg": 0.0, "lon_deg": -91.0, "alt_km": 0.0},
    "south": {"lat_deg": -3.0, "lon_deg": -96.0, "alt_km": 0.0},
}
_EPOCH_JD_UTC = 2459945.5
_END = 301.0
_FRAME = frame_context_from_mapping({}, jd_utc_start=_EPOCH_JD_UTC, source="network")
_MODEL = EarthONP("2023-01-01T00:00:00Z", _END, step_s=15)
_LIMIT = 1.5


def _observe(x, name, time):
    return predict_ground_station_measurement(
        target_state_eci=x, station=_STATIONS[name], t_s=time, jd_utc_start=_EPOCH_JD_UTC, frame_context=_FRAME
    )


@lru_cache(maxsize=2)
def _passes(count=12):
    result = []
    for i in range(count):
        name = tuple(_STATIONS)[i % 3]
        t = float((i + 1) * 10)
        step = _MODEL.transition(_NOMINAL, 0, t)
        obs = _observe(step.state, name, t)
        if obs["elevation_deg"] < 10:
            raise ValueError("Forecast slot below the station mask")
        site = station_position_eci_km(dict(_STATIONS[name], station_id=name), t, frame_context=_FRAME)
        los = (step.state[:3] - site) / obs["range_km"]
        if not np.isclose(np.linalg.norm(los), 1.0, rtol=1e-7):
            raise ValueError("Screen and confirmation range conventions disagree")
        partial = los @ step.stm[:3]
        result.append(
            TrackingPass(
                f"pass-{i:02d}",
                name,
                t,
                t + 5.0,
                5.0,
                1.0,
                0.01,
                (tuple(partial),),
                geometry_score=obs["elevation_deg"],
                metadata={"geometry_source": "ONP range at slot start", "elevation_min_deg": obs["elevation_deg"]},
            )
        )
    return tuple(result)


def _constraints(*, budget=4.0):
    return NetworkConstraints(
        horizon_start_s=0.0,
        horizon_end_s=_END,
        station_minutes_budget=budget,
        minimum_pass_duration_s=1.0,
        maximum_simultaneous_passes=1,
        position_requirement_km=_LIMIT,
        prior_covariance=np.diag(_SIGMA**2),
        forecast_matrix=_MODEL.transition(_NOMINAL, 0, _END).stm,
    )


def _propagate(state: np.ndarray, time_s: float, *, mu: float = EARTH_MU_KM3_S2, maneuver: bool = False) -> np.ndarray:
    """Use the OEL native two-body RK4 owner for the truth and holdout path."""

    target = float(time_s)
    if target < 0.0:
        raise ValueError("The fixture only propagates forward from its declared epoch.")
    current = np.asarray(state, dtype=float).reshape(6).copy()
    elapsed = 0.0
    if maneuver and target > 30.0:
        while elapsed < 30.0:
            step = min(15.0, 30.0 - elapsed)
            current = propagate_two_body_rk4(current, step, mu, np.zeros(3))
            elapsed += step
        current[3] += 0.002
        current[4] -= 0.001
    while elapsed < target:
        step = min(15.0, target - elapsed)
        current = propagate_two_body_rk4(current, step, mu, np.zeros(3))
        elapsed += step
    return current


def _noise(seed: int, pass_id: str, component: int) -> float:
    digest = hashlib.sha256(f"{seed}:{pass_id}:{component}".encode()).digest()
    return float(np.random.default_rng(int.from_bytes(digest[:8], "big")).normal())


def _nonlinear_od_confirmation(schedule_ids, seed: int, stress):
    """Run a native OEL OD fit and score an independently propagated holdout."""

    selected = [item for item in _passes() if item.pass_id in set(schedule_ids)]
    stress_kind = str(stress["kind"])
    if stress_kind == "missed_pass" and selected:
        selected = selected[:-1]
    if stress_kind == "station_removal":
        selected = [item for item in selected if item.station_id != "north"]
    truth = _NOMINAL + _SIGMA * np.random.default_rng(seed).normal(size=6)
    mu = EARTH_MU_KM3_S2 * (1.0001 if stress_kind == "model_error" else 1.0)
    offset = 0.25 if stress_kind == "clock_degradation" else 0.0

    def state_at(t):
        return _propagate(truth, t, mu=mu, maneuver=stress_kind == "maneuver")

    measurements = []
    for item in selected:
        t = item.start_s + offset
        observation = _observe(state_at(t), item.station_id, t)
        if observation["elevation_deg"] < 10:
            return {"status": "unresolved", "reason": "realized pass unavailable"}
        measurements.append(observation["range_km"] + item.quality_sigma_km * _noise(seed, item.pass_id, 0))

    def residual(x):
        return np.array(
            [
                (_observe(_propagate(x, p.start_s), p.station_id, p.start_s)["range_km"] - y) / p.quality_sigma_km
                for p, y in zip(selected, measurements, strict=True)
            ]
        )

    posterior = _NOMINAL
    cov = np.diag(_SIGMA**2)
    if selected:
        result = solve_batch_least_squares(
            ParameterSet(EstimatedParameter(str(i), v, scale=_SIGMA[i]) for i, v in enumerate(_NOMINAL)),
            residual,
            prior_mean_native=_NOMINAL,
            prior_covariance_native=cov,
            covariance_scale_policy="absolute",
            jacobian_step_native=[1e-4] * 3 + [1e-6] * 3,
        )
        if not result.success or result.covariance_native is None:
            return {"status": "unresolved", "reason": "nonlinear fit failed"}
        posterior, cov = result.x_native, result.covariance_native
    forecast = _MODEL.transition(posterior, 0, _END)
    position_cov = forecast.stm[:3] @ cov @ forecast.stm[:3].T
    error = float(np.linalg.norm(forecast.state[:3] - state_at(_END)[:3]))
    return dict(
        status="completed",
        actual_error_km=error,
        predicted_3sigma_km=3 * float(np.sqrt(np.linalg.eigvalsh(position_cov)[-1])),
        holdout_epoch_s=_END,
        qualifies=error <= _LIMIT,
        assimilated=[p.pass_id for p in selected],
    )


def main() -> None:
    candidates = _passes()
    constraints = _constraints()
    exact = search_tracking_network(candidates, constraints, retain_all_feasible=True)
    strategies = compare_network_strategies(candidates, constraints, search_result=exact)
    larger = search_tracking_network(
        _passes(20),
        _constraints(budget=6.0),
        max_evaluations=64,
    )
    conditional = marginal_values(candidates, constraints, conditioned_on=tuple(candidates[:2]))

    outage = []
    # All cutoffs are sampled. Do not infer unsampled outage limits.
    for slots in range(len(candidates)):
        live = candidates[: len(candidates) - slots]
        choice = search_tracking_network(live, constraints).selected_schedule
        outage.append(
            dict(
                unavailable_tail_slots=slots,
                last_slot_s=live[-1].start_s,
                qualifies=choice.qualifies,
                margin_km=choice.margin_km,
                selected=list(choice.schedule_ids),
            )
        )
    lost = exact.selected_schedule.schedule_ids[-1]
    remaining = tuple(p for p in candidates if p.pass_id != lost)
    redesigned = search_tracking_network(remaining, constraints).selected_schedule
    fresh = paired_confirmation(
        {"redesigned": redesigned, "remaining": exact.selected_schedule.schedule_ids[:-1]},
        remaining,
        evaluator=_nonlinear_od_confirmation,
        seeds=(2021, 2022, 2023),
        stress=({"id": "nominal", "kind": "nominal"},),
        frozen_design="redesigned",
        fresh_confirmation=True,
    )
    confirmation = paired_confirmation(
        {"selected": exact.selected_schedule, "no_tracking": ()},
        candidates,
        evaluator=_nonlinear_od_confirmation,
        seeds=(1001, 1002, 1003),
        stress=stress_scenarios(),
        frozen_design="selected",
        fresh_confirmation=True,
    )
    print(
        json.dumps(
            {
                "network_sha256": network_digest(candidates, constraints),
                "outage_screen": outage,
                "lost_slot": lost,
                "replacement": redesigned.to_dict(),
                "outage_confirmation": fresh.to_dict(),
                "exact": exact.to_dict(),
                "strategies": {key: value.to_dict() for key, value in strategies.items()},
                "larger_budgeted": larger.to_dict(),
                "conditional_marginal_information": conditional,
                "confirmation": confirmation.to_dict(),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
