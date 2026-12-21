"""Fast H-stage forecast/confirmation fixture for native range-only passes.

The fixture deliberately keeps the scientific question small: an analyst has a
filtered state at ``t=0`` and must choose between passive ONP propagation, a
persistence control, and a declared stationkeeping correction.  The three
returned cases are independent sealed G issues and observation packets.  The
future range values are created only after all candidate U1 packets have been
issued, so the issue receipt contains no future observations.

``generate`` is an example/test fixture, not a production estimator.  It uses
the maintained ONP dynamics and tracking measurement owner for every physical
prediction and leaves the G comparison contract responsible for scoring.
"""

from __future__ import annotations

from copy import deepcopy
from math import atan2, degrees, hypot
from typing import Any, Mapping, Sequence

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.frames import eci_to_ecef_rotation
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.augmented_dynamics import AugmentedONPDynamics, canonical_digest
from sim.estimation.measurement_prediction import predict_measurements
from sim.estimation.tracking_measurements import TrackingMeasurementModel
from sim.orbint.comparison import compare_observations, issue_comparison
from sim.orbint.comparison_calibration import synthetic_calibration
from sim.orbint.comparison_contract import calibration_domain, observation_packet, schedule
from sim.orbint.forecast_contract import forecast_origin

EPOCH_JD_UTC = 2451545.0
FRAME = "EME2000"
OBJECT_ID = "OEL-SAT"
SOURCE_VINTAGE = "synthetic-civilian-mapping-v1"
ISSUE_CUTOFF_S = 0.0
INITIAL_STATE = np.asarray(
    (6878.137, 0.0, 0.0, 0.0, 6.592712067068919, 3.806304086611934),
    dtype=float,
)
INITIAL_COVARIANCE = np.diag((0.04, 0.04, 0.04, 4.0e-5, 4.0e-5, 4.0e-5))
RANGE_SIGMA_KM = 0.02
STEP_S = 10.0
HORIZON_LOCAL_TIMES_S = {
    # Each group is one visible pass at one fixed site.  The gaps are longer
    # than a pass and span separate orbital cycles, rather than reusing one
    # short pass under three labels.
    "pass": (60.0, 120.0, 180.0),
    "cycle": (5400.0, 5460.0, 5520.0),
    "long": (10800.0, 10860.0),
}
LOCAL_TIMES_S = tuple(time_s for group in HORIZON_LOCAL_TIMES_S.values() for time_s in group)
PHASE_STARTS_S = {"selection": 0.0, "confirmation": 18000.0, "fresh": 36000.0}
PHASE_ORDER = ("selection", "confirmation", "fresh")
HORIZON_SLICES = {
    "pass": slice(0, 3),
    "cycle": slice(3, 6),
    "long": slice(6, 8),
}
DEFAULT_TRUTHS = ("active", "active", "active")
TRUTHS = {"passive", "active", "tie", "unknown"}


def _dynamics(events: Sequence[tuple[float, Sequence[float]]] = ()) -> AugmentedONPDynamics:
    """Construct the maintained, deterministic Python ONP owner."""

    return AugmentedONPDynamics(
        propagator=OrbitPropagator(numeric_backend="python"),
        context=OrbitContext(EARTH_MU_KM3_S2, 100.0),
        environment={},
        step_s=STEP_S,
        events=[
            {
                "time_s": float(time_s),
                "parameters": {},
                "delta_v_eci_km_s": [float(value) for value in delta_v],
            }
            for time_s, delta_v in events
        ],
    )


def _all_times() -> list[float]:
    values = {0.0}
    for start in PHASE_STARTS_S.values():
        values.update(float(start + local) for group in HORIZON_LOCAL_TIMES_S.values() for local in group)
    return sorted(values)


def _trajectory(
    dynamics: AugmentedONPDynamics,
    *,
    policy: str,
    persistence: bool = False,
    vintage=None,
) -> dict[str, Any]:
    start = vintage["data"]["state_epoch_s"] if vintage else ISSUE_CUTOFF_S
    initial = np.asarray(vintage["data"]["state"]) if vintage else INITIAL_STATE
    times = [start] + [t for t in _all_times() if t > start]
    states = [initial.tolist()]
    for previous, end in zip(times[:-1], times[1:], strict=True):
        state = initial if persistence else dynamics.propagate_mean(np.asarray(states[-1]), previous, end - previous)
        states.append(state.tolist())
    return {
        "object_id": OBJECT_ID,
        "center": "EARTH",
        "frame": FRAME,
        "epoch": EPOCH_JD_UTC,
        "times_s": times,
        "states": states,
        "metadata": {
            "source": "forecast_passes",
            "policy": policy,
            "dynamics": dynamics.identity(),
            "issue_cutoff_s": ISSUE_CUTOFF_S,
        },
    }


def _station_for_state(time_s: float, state: np.ndarray) -> dict[str, Any]:
    """Return a predeclared civilian site under the nominal passive subpoint.

    The caller passes the passive nominal state, never the selected truth.  A
    small network of these sites gives every future scalar an above-horizon,
    reduced ground-range opportunity without using future measured values.
    """

    ecef = eci_to_ecef_rotation(time_s, jd_utc_start=EPOCH_JD_UTC) @ np.asarray(state[:3], dtype=float)
    latitude = degrees(atan2(float(ecef[2]), float(hypot(ecef[0], ecef[1]))))
    longitude = degrees(atan2(float(ecef[1]), float(ecef[0])))
    return {
        "id": f"CIV-{int(round(time_s)):05d}",
        "lat_deg": float(latitude),
        "lon_deg": float(longitude),
        "alt_km": 0.0,
    }


def _request(phase: str, time_s: float, station: Mapping[str, Any]) -> dict[str, Any]:
    measurement_id = f"{phase}-range-{int(round(time_s)):05d}"
    return {
        "kind": "ground",
        "measurement_id": measurement_id,
        "measurement_semantics": "reduced_geometric",
        "time_s": float(time_s),
        "time_jd_utc": EPOCH_JD_UTC + float(time_s) / 86400.0,
        "time_system": "UTC",
        "inertial_frame": FRAME,
        "station_id": station["id"],
        "station": deepcopy(dict(station)),
        "components": ["range_km"],
        "units": ["km"],
        "values": {"range_km": 0.0},
        "vector": [0.0],
        "uncertainty": {"matrix": [[RANGE_SIGMA_KM**2]]},
        # The site/request is known at issue; the measurement value is still
        # held out in the separately sealed observation packet.
        "available_s": ISSUE_CUTOFF_S,
        "partition": "holdout",
    }


def _g_rows(phase: str, passive_dynamics: AugmentedONPDynamics) -> list[dict[str, Any]]:
    rows = []
    phase_start = PHASE_STARTS_S[phase]
    # Pick one fixed site at the nominal pass midpoint and reuse it for every
    # scalar in that pass. The site is chosen from the passive forecast, so it
    # is part of the issue-time opportunity request and does not use hidden
    # future truth.
    for _horizon_id, local_times in HORIZON_LOCAL_TIMES_S.items():
        midpoint = phase_start + float(local_times[len(local_times) // 2])
        midpoint_state = passive_dynamics.propagate_mean(INITIAL_STATE, ISSUE_CUTOFF_S, midpoint)
        station = _station_for_state(midpoint, midpoint_state)
        for local_time in local_times:
            time_s = phase_start + float(local_time)
            rows.append(_request(phase, time_s, station))
    return rows


def _predict(
    dynamics: AugmentedONPDynamics,
    model: TrackingMeasurementModel,
    trajectory: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Issue an as-of U1 packet; no row value is read by this call."""

    return predict_measurements(
        model,
        trajectory,
        rows,
        issue_cutoff_s=ISSUE_CUTOFF_S,
        include_jacobian=True,
    )


def _candidate_documents(
    phase: str,
    rows: list[dict[str, Any]],
    passive_packet: dict[str, Any],
    persistence_packet: dict[str, Any],
    active_packet: dict[str, Any],
    *,
    calibration_seed: int,
    origins=None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    g_rows = []
    for row in rows:
        g_rows.append(
            {
                "row_id": f"{row['measurement_id']}/range_km",
                "measurement_id": row["measurement_id"],
                "source_id": row["measurement_id"],
                "profile": "ground",
                "component": "range_km",
                "epoch_s": row["time_s"],
                "frame": FRAME,
                "time_system": "UTC",
                "units": "km",
                "mask": True,
                "reason": None,
            }
        )

    arc_id = f"forecast-passes-{phase}"
    plan = {
        "arc_id": arc_id,
        "regime": "synthetic-Earth-civilian-mapping",
        "rows": g_rows,
        "noise": [
            {
                "source_id": "civilian-range-receiver",
                "order": [row["row_id"] for row in g_rows],
                "units": [row["units"] for row in g_rows],
                "covariance": np.diag([RANGE_SIGMA_KM**2] * len(g_rows)).tolist(),
                "provenance": "synthetic independent range receiver calibration",
            }
        ],
        "draws": [{"id": "fixed", "parameters": {}, "weight": 1.0}],
        "method": "finite",
        "control": "passive",
    }

    packet_by_policy = {
        "passive": passive_packet,
        "persistence": persistence_packet,
        "active": active_packet,
    }
    candidates = []
    for policy in ("passive", "persistence", "active"):
        packet = packet_by_policy[policy]
        candidates.append(
            {
                "id": policy,
                "origin_sha256": origins[policy]
                if origins
                else canonical_digest(
                    {
                        "fixture": SOURCE_VINTAGE,
                        "phase": phase,
                        "policy": policy,
                        "trajectory_sha256": packet["trajectory_sha256"],
                    }
                ),
                "runs": {
                    "fixed": {
                        "draw_sha256": canonical_digest(plan["draws"][0]),
                        "packets": {row["measurement_id"]: packet for row in rows},
                        "additional": [],
                    }
                },
            }
        )

    covariance = np.diag([RANGE_SIGMA_KM**2] * len(g_rows))
    calibration = synthetic_calibration(
        calibration_domain(g_rows, plan["regime"]),
        covariance,
        seed=calibration_seed,
        count=20,
    )
    issue = issue_comparison(plan, candidates, calibration, calibration_sha256=calibration["sha256"])
    return issue, calibration, {"rows": g_rows, "arc_id": arc_id}


def _packet_values(packet: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    by_id = {item["measurement_id"]: item for item in packet["rows"]}
    return {f"{row['measurement_id']}/range_km": float(by_id[row["measurement_id"]]["predicted"][0]) for row in rows}


def _truth_values(
    truth: str,
    phase: str,
    rows: Sequence[Mapping[str, Any]],
    passive_packet: Mapping[str, Any],
    active_packet: Mapping[str, Any],
    passive_dynamics: AugmentedONPDynamics,
    active_dynamics: AugmentedONPDynamics,
    *,
    seed: int,
) -> dict[str, float]:
    passive = _packet_values(passive_packet, rows)
    active = _packet_values(active_packet, rows)
    if truth == "tie":
        nominal = {key: 0.5 * (passive[key] + active[key]) for key in passive}
    elif truth in {"passive", "active"}:
        nominal = passive if truth == "passive" else active
    elif truth == "unknown":
        # A distinct, stronger correction is intentionally outside the frozen
        # candidate set.  It is used only to exercise an honest unknown result.
        start = PHASE_STARTS_S[phase] + 30.0
        unknown_dynamics = _dynamics(((start, (0.0, -0.004, 0.0)),))
        unknown_model = TrackingMeasurementModel(unknown_dynamics, inertial_frame=FRAME, target=OBJECT_ID)
        unknown_trajectory = _trajectory(unknown_dynamics, policy="unknown-truth")
        unknown_packet = _predict(unknown_dynamics, unknown_model, unknown_trajectory, rows)
        nominal = _packet_values(unknown_packet, rows)
    else:  # pragma: no cover - normalized by generate
        raise ValueError(f"unsupported truth mode: {truth}")

    rng = np.random.default_rng(seed)
    return {key: float(value + rng.normal(0.0, RANGE_SIGMA_KM)) for key, value in nominal.items()}


def _horizons(phase: str, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for horizon_id, span in HORIZON_SLICES.items():
        selected = list(rows[span])
        result.append(
            {
                "id": horizon_id,
                "start_s": float(selected[0]["time_s"]),
                "end_s": float(selected[-1]["time_s"]),
                "row_ids": [f"{row['measurement_id']}/range_km" for row in selected],
            }
        )
    return result


def _issue_context(phase: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "schema": "oel.orbint.forecast_issue_context.v1",
        "source_vintage": SOURCE_VINTAGE,
        "issue_cutoff_s": ISSUE_CUTOFF_S,
        "last_available_auxiliary_inputs": {
            "weather": "not-used",
            "station_network": "predeclared-civilian-subpoint-v1",
        },
        "filtered_state_source": "synthetic-filtered-od-at-cutoff",
        "future_observations_hidden": True,
        "future_weather_hidden": True,
        "phase": phase,
        "forecast_candidates": ["passive", "persistence", "active"],
        "observation_request": {
            "schema": "oel.orbint.observation_opportunity.v1",
            "objective": "model_discrimination",
            "observable": "ground_range_km",
            "profile": "ground",
            "frame": FRAME,
            "time_system": "UTC",
            "cutoff_s": ISSUE_CUTOFF_S,
            "candidate_set": ["passive", "persistence", "active"],
            "horizon_ids": ["pass", "cycle", "long"],
            "row_ids": [f"{row['measurement_id']}/range_km" for row in rows],
            "selection_role": "selection" if phase == "selection" else "independent_confirmation",
            "independence_key": f"{SOURCE_VINTAGE}:{phase}",
            "constraints": {"maximum_rows": len(rows), "range_sigma_km": RANGE_SIGMA_KM},
        },
    }


def generate(
    *,
    seed: int = 1709,
    vintage=None,
    phases=PHASE_ORDER,
    truths: Sequence[str] = DEFAULT_TRUTHS,
) -> dict[str, Any]:
    """Return three independent, sealed native forecast/observation cases.

    ``truths`` controls the hidden synthetic mechanism for the three cases in
    selection/confirmation/fresh order.  ``active`` is the default.  ``tie``
    averages passive and active observations; ``unknown`` uses an unlisted
    stronger correction; those controls are useful for revision/abstention
    tests.  This parameter changes only generated observations, never issued
    packets, rows, policies, calibration, or horizon definitions.
    """

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if isinstance(truths, (str, bytes)) or not isinstance(truths, Sequence) or len(truths) != 3:
        raise ValueError("truths must contain selection, confirmation and fresh modes")
    normalized_truths = tuple(str(value) for value in truths)
    if any(value not in TRUTHS for value in normalized_truths):
        raise ValueError(f"truths must be drawn from {sorted(TRUTHS)}")

    passive_events: tuple[tuple[float, Sequence[float]], ...] = ()
    active_events = tuple(
        (PHASE_STARTS_S[phase] + local_time - 30.0, (0.0, 0.001, 0.0))
        for phase in PHASE_ORDER
        for local_time in (
            HORIZON_LOCAL_TIMES_S["pass"][0],
            HORIZON_LOCAL_TIMES_S["cycle"][0],
            HORIZON_LOCAL_TIMES_S["long"][0],
        )
    )
    policies = dict(
        passive=dict(kind="passive_onp", description="Two-body propagation", parameters={}),
        persistence=dict(kind="persistence", description="Hold the Cartesian state constant", parameters={}),
        active=dict(
            kind="impulses",
            description="Predeclared mapping corrections",
            parameters=dict(events=[dict(epoch_s=t, delta_v_eci_km_s=list(v)) for t, v in active_events]),
        ),
    )
    origins = None
    if vintage:
        if (
            vintage["data"]["object_id"] != OBJECT_ID
            or vintage["data"]["epoch_jd_utc"] != EPOCH_JD_UTC
            or vintage["data"]["frame"] != FRAME
        ):
            raise ValueError("Different mapping history")
        origins = {model: forecast_origin(vintage["sha256"], model, policy) for model, policy in policies.items()}
    passive_dynamics = _dynamics(passive_events)
    active_dynamics = _dynamics(active_events)
    passive_model = TrackingMeasurementModel(passive_dynamics, inertial_frame=FRAME, target=OBJECT_ID)
    active_model = TrackingMeasurementModel(active_dynamics, inertial_frame=FRAME, target=OBJECT_ID)
    persistence_model = TrackingMeasurementModel(passive_dynamics, inertial_frame=FRAME, target=OBJECT_ID)
    passive_trajectory = _trajectory(passive_dynamics, policy="passive-onp", vintage=vintage)
    active_trajectory = _trajectory(active_dynamics, policy="stationkeeping-correction", vintage=vintage)
    persistence_trajectory = _trajectory(
        passive_dynamics, policy="persistence-control", persistence=True, vintage=vintage
    )

    state = {
        "epoch_s": ISSUE_CUTOFF_S,
        "frame": FRAME,
        "object_id": OBJECT_ID,
        "filtered_state": INITIAL_STATE.tolist(),
        "filtered_covariance": INITIAL_COVARIANCE.tolist(),
        "source": "synthetic-filtered-od-at-cutoff",
    }
    if vintage:
        state.update(
            epoch_s=vintage["data"]["state_epoch_s"],
            filtered_state=vintage["data"]["state"],
            filtered_covariance=vintage["data"]["covariance"],
            source=vintage["sha256"],
        )
    state["source_sha256"] = canonical_digest(state)

    result: dict[str, Any] = {
        "schema": "oel.orbint.forecast_passes.v1",
        "source_vintage": SOURCE_VINTAGE,
        "issue_cutoff_s": ISSUE_CUTOFF_S,
        "state": state,
        "calendar": {
            "epoch_jd_utc": EPOCH_JD_UTC,
            "phase_order": list(PHASE_ORDER),
            "phase_start_s": {key: value for key, value in PHASE_STARTS_S.items()},
            "local_times_s": list(LOCAL_TIMES_S),
            "horizons": {
                key: {"first_index": span.start, "last_index": span.stop - 1} for key, span in HORIZON_SLICES.items()
            },
        },
        "candidate_set": [
            {"id": "passive", "kind": "passive_onp", "control": True},
            {"id": "persistence", "kind": "persistence_control", "control": True},
            {
                "id": "active",
                "kind": "stationkeeping_correction",
                "delta_v_eci_km_s": [0.0, 0.001, 0.0],
                "local_event_s": {"pass": 30.0, "cycle": 5370.0, "long": 10770.0},
                "control": False,
            },
        ],
    }

    for phase_index, phase in enumerate(PHASE_ORDER):
        if phase not in phases:
            continue
        rows = _g_rows(phase, passive_dynamics)
        passive_packet = _predict(passive_dynamics, passive_model, passive_trajectory, rows)
        persistence_packet = _predict(passive_dynamics, persistence_model, persistence_trajectory, rows)
        active_packet = _predict(active_dynamics, active_model, active_trajectory, rows)
        issue, calibration, _ = _candidate_documents(
            phase,
            rows,
            passive_packet,
            persistence_packet,
            active_packet,
            calibration_seed=int(seed) + phase_index,
            origins=origins,
        )
        values = _truth_values(
            normalized_truths[phase_index],
            phase,
            rows,
            passive_packet,
            active_packet,
            passive_dynamics,
            active_dynamics,
            seed=int(seed) + 100 + phase_index,
        )
        observation_rows = schedule(issue["data"]["plan"]["rows"])
        observations = observation_packet(issue["data"]["plan"]["arc_id"], observation_rows, values)
        result[phase] = {
            "issue": issue,
            "policies": policies,
            "geometry": {r["measurement_id"]: r["jacobian"][0][:6] for r in passive_packet["rows"]},
            "observations": observations,
            "horizons": _horizons(phase, rows),
            "state": deepcopy(state),
            "issue_context": _issue_context(phase, rows),
            "truth_mode": normalized_truths[phase_index],
            "calibration": calibration,
        }
    return result


def score(case: Mapping[str, Any]) -> dict[str, Any]:
    """Score one generated phase without changing its sealed issue receipt."""

    issue = case["issue"]
    observations = case["observations"]
    return compare_observations(
        issue,
        observations,
        expected_sha256=issue["sha256"],
        observations_sha256=observations["sha256"],
    )


if __name__ == "__main__":
    import json
    import sys

    json.dump(generate(), sys.stdout, indent=2, allow_nan=False)
    sys.stdout.write("\n")
