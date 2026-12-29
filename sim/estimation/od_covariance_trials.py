"""Independent synthetic OD trials for bounded covariance evidence.

The runner uses OEL's Cartesian sequential EKF and native orbit propagator.  A
member is one independently seeded arc with its own initial-estimate error and
measurement draw.  Epochs from one member are never pooled as independent
members.  The packet retains the complete error and covariance arrays so an
auditor can reproduce the coverage calculations without running an estimator.

The five included Earth regimes are LEO circular two-body, LEO inclined with
J2, MEO with J2, GEO with a force-model mismatch, and Molniya with a single
measurement outlier.  The last two are deliberately realistic stress cases and
are reported as characterization evidence, not as calibrated covariance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.elements import coe_to_rv_eci
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator, j2_plugin
from sim.estimation.covariance import validate_covariance
from sim.estimation.covariance_calibration import assess_covariance
from sim.estimation.sequential_od import (
    SequentialODConfig,
    SequentialProcessNoise,
    run_sequential_orbit_od,
)
from sim.observations import ingest_observations

SCHEMA = "oel.od_covariance_trials.v1"
STATE_UNITS = ["km", "km", "km", "km/s", "km/s", "km/s"]
STATE_COMPONENTS = ["x", "y", "z", "vx", "vy", "vz"]
DEFAULT_MEMBER_COUNT = 100
DEFAULT_HORIZONS_S = (1800.0, 3600.0)
DEFAULT_ARC_TIMES_S = (0.0, 300.0, 600.0)
_POSITION_SIGMA_KM = 0.005
_VELOCITY_SIGMA_KM_S = 5.0e-6
_INITIAL_SIGMA = np.array([0.05, 0.05, 0.05, 5.0e-5, 5.0e-5, 5.0e-5], dtype=float)
_CONTEXT = OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=100.0)
_INTEGRATION_STEP_S = 10.0


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class Regime:
    """A declared physical and statistical envelope for one trial family."""

    identifier: str
    label: str
    initial_state_km_s: tuple[float, ...]
    truth_force_model: str
    estimator_force_model: str
    measurement_fault: str
    outlier_epoch_index: int | None = None


def _state_from_elements(
    *, a_km: float, ecc: float, inc_deg: float, raan_deg: float, argp_deg: float, ta_deg: float
) -> tuple[float, ...]:
    position, velocity = coe_to_rv_eci(
        a_km=a_km,
        ecc=ecc,
        inc_deg=inc_deg,
        raan_deg=raan_deg,
        argp_deg=argp_deg,
        true_anomaly_deg=ta_deg,
    )
    return tuple(np.hstack((position, velocity)).tolist())


REGIMES: tuple[Regime, ...] = (
    Regime(
        "leo_circular",
        "LEO circular, two-body matched",
        _state_from_elements(a_km=6878.137, ecc=0.001, inc_deg=28.5, raan_deg=15.0, argp_deg=25.0, ta_deg=10.0),
        "two_body",
        "two_body",
        "none",
    ),
    Regime(
        "leo_j2_inclined",
        "LEO inclined, J2 matched",
        _state_from_elements(a_km=7050.0, ecc=0.02, inc_deg=63.4, raan_deg=115.0, argp_deg=40.0, ta_deg=20.0),
        "j2",
        "j2",
        "none",
    ),
    Regime(
        "meo_j2",
        "MEO, J2 matched",
        _state_from_elements(a_km=26560.0, ecc=0.01, inc_deg=55.0, raan_deg=42.0, argp_deg=15.0, ta_deg=75.0),
        "j2",
        "j2",
        "none",
    ),
    Regime(
        "geo_force_mismatch",
        "GEO, J2 truth against two-body estimator",
        _state_from_elements(a_km=42164.0, ecc=0.001, inc_deg=2.0, raan_deg=80.0, argp_deg=5.0, ta_deg=120.0),
        "j2",
        "two_body",
        "force_model_mismatch",
    ),
    Regime(
        "molniya_outlier",
        "Molniya, one biased observation",
        _state_from_elements(a_km=26600.0, ecc=0.72, inc_deg=63.4, raan_deg=10.0, argp_deg=270.0, ta_deg=5.0),
        "j2",
        "j2",
        "position_outlier",
        outlier_epoch_index=2,
    ),
)


def _finite_state(value: Sequence[float], name: str = "state") -> np.ndarray:
    state = np.asarray(value, dtype=float).reshape(-1)
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError(f"{name} must be a finite six-component Cartesian state")
    return state


def _propagator(model: str) -> OrbitPropagator:
    if model == "two_body":
        return OrbitPropagator(integrator="rk4")
    if model == "j2":
        return OrbitPropagator(integrator="rk4", plugins=[j2_plugin])
    raise ValueError(f"unknown Earth force model {model!r}")


def _propagate(propagator: OrbitPropagator, state: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    if end_s < start_s:
        raise ValueError("propagation end precedes start")
    current = np.asarray(state, dtype=float).copy()
    elapsed = 0.0
    duration = float(end_s - start_s)
    while elapsed < duration - 1.0e-12:
        step = min(_INTEGRATION_STEP_S, duration - elapsed)
        current = np.asarray(
            propagator.propagate(
                x_eci=current,
                dt_s=step,
                t_s=float(start_s) + elapsed,
                command_accel_eci_km_s2=np.zeros(3),
                env={},
                ctx=_CONTEXT,
            ),
            dtype=float,
        )
        elapsed += step
        # Let the first ordinary step validate inputs and record dispatch. For
        # these autonomous trials the native history uses the identical Rust
        # rk4_step_validated loop. Batch only whole, exactly counted steps and
        # leave any fractional last step to the ordinary clock above.
        if (
            elapsed == _INTEGRATION_STEP_S
            and 3 * _INTEGRATION_STEP_S <= duration <= 2**53
            and float(_INTEGRATION_STEP_S).is_integer()
            and type(propagator) is OrbitPropagator
            and propagator.integrator == "rk4"
            and propagator.last_numeric_path == "rust_native_zonal"
            and (not propagator.plugins or (len(propagator.plugins) == 1 and propagator.plugins[0] is j2_plugin))
        ):
            from sim.rust_orbit_backend import propagate_history_eci

            remaining = int(duration // _INTEGRATION_STEP_S) - 1
            while remaining:
                count = min(remaining, 4096)  # Bound temporary history even for long forecasts.
                current = propagate_history_eci(
                    current,
                    _INTEGRATION_STEP_S,
                    count,
                    _CONTEXT.mu_km3_s2,
                    include_j2=bool(propagator.plugins),
                    command_accel_eci_km_s2=np.zeros(3),
                )[-1].copy()
                elapsed += count * _INTEGRATION_STEP_S
                remaining -= count
    return current


def _truth_arc(regime: Regime, initial: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    propagator = _propagator(regime.truth_force_model)
    states = [initial.copy()]
    for start, end in zip(times_s[:-1], times_s[1:], strict=True):
        states.append(_propagate(propagator, states[-1], float(start), float(end)))
    return np.asarray(states)


def _observations(
    truth_states: np.ndarray,
    times_s: np.ndarray,
    rng: np.random.Generator,
    regime: Regime,
) -> list[dict[str, Any]]:
    rows = []
    for index, (time_s, state) in enumerate(zip(times_s, truth_states, strict=True)):
        measured = np.asarray(state, dtype=float).copy()
        measured[:3] += rng.normal(0.0, _POSITION_SIGMA_KM, 3)
        measured[3:] += rng.normal(0.0, _VELOCITY_SIGMA_KM_S, 3)
        if regime.measurement_fault == "position_outlier" and index == regime.outlier_epoch_index:
            measured[:3] += np.array([0.25, -0.20, 0.15])
        rows.append(
            {
                "time_s": float(time_s),
                "time_system": "relative_seconds",
                "position_eci_km": measured[:3].tolist(),
                "velocity_eci_km_s": measured[3:].tolist(),
                "position_sigma_km": _POSITION_SIGMA_KM,
                "velocity_sigma_km_s": _VELOCITY_SIGMA_KM_S,
            }
        )
    return rows


def _transition_covariance(
    propagator: OrbitPropagator,
    state: np.ndarray,
    covariance: np.ndarray,
    start_s: float,
    end_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    state = _finite_state(state)
    covariance = validate_covariance(covariance, 6)
    steps = np.array([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6], dtype=float)
    base = _propagate(propagator, state, start_s, end_s)
    transition = np.empty((6, 6), dtype=float)
    for axis, step in enumerate(steps):
        perturbed = state.copy()
        perturbed[axis] += step
        transition[:, axis] = (_propagate(propagator, perturbed, start_s, end_s) - base) / step
    propagated_covariance = transition @ covariance @ transition.T
    propagated_covariance = 0.5 * (propagated_covariance + propagated_covariance.T)
    validate_covariance(propagated_covariance, 6)
    return base, propagated_covariance


def _member(
    regime: Regime,
    *,
    member_index: int,
    seed: int,
    times_s: np.ndarray,
    horizons_s: np.ndarray,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    nominal = _finite_state(regime.initial_state_km_s)
    truth_initial = nominal + rng.multivariate_normal(np.zeros(6), np.diag(_INITIAL_SIGMA**2))
    truth_states = _truth_arc(regime, truth_initial, times_s)
    observation_rows = _observations(truth_states, times_s, rng, regime)
    packet = ingest_observations(object_id=regime.identifier, observations=observation_rows)
    estimator = _propagator(regime.estimator_force_model)
    prior = np.diag(_INITIAL_SIGMA**2)
    initial_estimate = truth_initial + rng.multivariate_normal(np.zeros(6), prior)
    report = run_sequential_orbit_od(
        packet,
        initial_state_eci_km_s=initial_estimate,
        initial_covariance=prior,
        config=SequentialODConfig(
            estimator="ekf",
            numeric_backend="rust",
            process_noise=SequentialProcessNoise(model="white_acceleration", spectral_density=(0.0, 0.0, 0.0)),
        ),
        propagator=estimator,
        orbit_context=_CONTEXT,
        truth_states_eci_km_s=truth_states,
    )
    records = report["records"]
    terminal = records[-1]
    filtered_arc_errors = np.asarray(
        [
            np.asarray(record["filtered_state"], dtype=float) - truth
            for record, truth in zip(records, truth_states, strict=True)
        ]
    )
    smoothed_arc_errors = np.asarray(
        [
            np.asarray(record["smoothed_state"], dtype=float) - truth
            for record, truth in zip(records, truth_states, strict=True)
        ]
    )
    filtered_arc_covariances = np.asarray([record["filtered_covariance"] for record in records], dtype=float)
    smoothed_arc_covariances = np.asarray([record["smoothed_covariance"] for record in records], dtype=float)
    filtered_error = np.asarray(terminal["filtered_state"], dtype=float) - truth_states[-1]
    smoothed_error = np.asarray(terminal["smoothed_state"], dtype=float) - truth_states[-1]
    filtered_state = np.asarray(terminal["filtered_state"], dtype=float)
    smoothed_state = np.asarray(terminal["smoothed_state"], dtype=float)
    filtered_covariance = np.asarray(terminal["filtered_covariance"], dtype=float)
    smoothed_covariance = np.asarray(terminal["smoothed_covariance"], dtype=float)
    filtered_forecast_errors, smoothed_forecast_errors = [], []
    filtered_forecast_covariances, smoothed_forecast_covariances = [], []
    for horizon_s in horizons_s:
        forecast_epoch_s = float(times_s[-1] + horizon_s)
        truth = _propagate(_propagator(regime.truth_force_model), truth_states[-1], times_s[-1], forecast_epoch_s)
        predicted, predicted_covariance = _transition_covariance(
            estimator, filtered_state, filtered_covariance, times_s[-1], forecast_epoch_s
        )
        smoothed_predicted, smoothed_predicted_covariance = _transition_covariance(
            estimator, smoothed_state, smoothed_covariance, times_s[-1], forecast_epoch_s
        )
        filtered_forecast_errors.append(predicted - truth)
        smoothed_forecast_errors.append(smoothed_predicted - truth)
        filtered_forecast_covariances.append(predicted_covariance)
        smoothed_forecast_covariances.append(smoothed_predicted_covariance)
    return {
        "member_id": f"{regime.identifier}-m{member_index:04d}",
        "seed": int(seed),
        "truth_initial_state": truth_initial.tolist(),
        "truth_arc_states": truth_states.tolist(),
        "observed_measurements": [row["position_eci_km"] + row["velocity_eci_km_s"] for row in observation_rows],
        "measurement_errors": (
            np.asarray([row["position_eci_km"] + row["velocity_eci_km_s"] for row in observation_rows], dtype=float)
            - truth_states
        ).tolist(),
        "filtered_arc_errors": filtered_arc_errors.tolist(),
        "smoothed_arc_errors": smoothed_arc_errors.tolist(),
        "filtered_arc_covariances": filtered_arc_covariances.tolist(),
        "smoothed_arc_covariances": smoothed_arc_covariances.tolist(),
        "initial_estimate_error": (initial_estimate - truth_initial).tolist(),
        "terminal_filtered_error": filtered_error.tolist(),
        "terminal_smoothed_error": smoothed_error.tolist(),
        "forecast_epochs_s": (times_s[-1] + horizons_s).tolist(),
        "terminal_filtered_covariance": filtered_covariance.tolist(),
        "terminal_smoothed_covariance": smoothed_covariance.tolist(),
        "filtered_forecast_errors": np.asarray(filtered_forecast_errors).tolist(),
        "smoothed_forecast_errors": np.asarray(smoothed_forecast_errors).tolist(),
        "filtered_forecast_covariances": np.asarray(filtered_forecast_covariances).tolist(),
        "smoothed_forecast_covariances": np.asarray(smoothed_forecast_covariances).tolist(),
        "accepted_count": int(report["accepted_count"]),
        "rejected_count": int(report["rejected_count"]),
        "terminal_filtered_nees": float(terminal["filtered_nees"]),
        "terminal_smoothed_nees": float(terminal["smoothed_nees"]),
    }


def _arrays(members: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    return np.asarray([member[key] for member in members], dtype=float)


def _regime_packet(
    regime: Regime,
    *,
    member_count: int,
    base_seed: int,
    times_s: np.ndarray,
    horizons_s: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    started = time.monotonic()
    members = [
        _member(
            regime,
            member_index=index,
            seed=base_seed + index,
            times_s=times_s,
            horizons_s=horizons_s,
        )
        for index in range(member_count)
    ]
    member_ids = [member["member_id"] for member in members]
    filtered_errors = _arrays(members, "filtered_forecast_errors")
    filtered_covariances = _arrays(members, "filtered_forecast_covariances")
    smoothed_errors = _arrays(members, "smoothed_forecast_errors")
    smoothed_covariances = _arrays(members, "smoothed_forecast_covariances")
    filtered_coverage = []
    smoothed_coverage = []
    for horizon_index, _horizon_s in enumerate(horizons_s):
        filtered_coverage.append(
            assess_covariance(
                filtered_errors[:, horizon_index, :],
                filtered_covariances[:, horizon_index, :, :],
                trial_ids=member_ids,
                alpha=alpha,
                family_test_count=len(horizons_s) * 2,
                minimum_members=100,
            )
        )
        smoothed_coverage.append(
            assess_covariance(
                smoothed_errors[:, horizon_index, :],
                smoothed_covariances[:, horizon_index, :, :],
                trial_ids=member_ids,
                alpha=alpha,
                family_test_count=len(horizons_s) * 2,
                minimum_members=100,
            )
        )
    filtered_arc_coverage = []
    smoothed_arc_coverage = []
    filtered_arc_errors = _arrays(members, "filtered_arc_errors")
    filtered_arc_covariances = _arrays(members, "filtered_arc_covariances")
    smoothed_arc_errors = _arrays(members, "smoothed_arc_errors")
    smoothed_arc_covariances = _arrays(members, "smoothed_arc_covariances")
    for epoch_index, _epoch_s in enumerate(times_s):
        filtered_arc_coverage.append(
            assess_covariance(
                filtered_arc_errors[:, epoch_index, :],
                filtered_arc_covariances[:, epoch_index, :, :],
                trial_ids=member_ids,
                alpha=alpha,
                family_test_count=len(times_s) * 2,
                minimum_members=100,
            )
        )
        smoothed_arc_coverage.append(
            assess_covariance(
                smoothed_arc_errors[:, epoch_index, :],
                smoothed_arc_covariances[:, epoch_index, :, :],
                trial_ids=member_ids,
                alpha=alpha,
                family_test_count=len(times_s) * 2,
                minimum_members=100,
            )
        )
    return {
        "regime": {
            "id": regime.identifier,
            "label": regime.label,
            "initial_state_km_s": list(regime.initial_state_km_s),
            "truth_force_model": regime.truth_force_model,
            "estimator_force_model": regime.estimator_force_model,
            "measurement_fault": regime.measurement_fault,
            "outlier_epoch_index": regime.outlier_epoch_index,
        },
        "member_count": member_count,
        "member_ids": member_ids,
        "truth_arc_states": _arrays(members, "truth_arc_states").tolist(),
        "observed_measurements": _arrays(members, "observed_measurements").tolist(),
        "measurement_errors": _arrays(members, "measurement_errors").tolist(),
        "initial_estimate_errors": _arrays(members, "initial_estimate_error").tolist(),
        "seeds": [member["seed"] for member in members],
        "arc_times_s": times_s.tolist(),
        "issue_time_s": float(times_s[-1]),
        "forecast_horizons_s": horizons_s.tolist(),
        "forecast_epochs_s": (times_s[-1] + horizons_s).tolist(),
        "state_components": STATE_COMPONENTS.copy(),
        "state_units": STATE_UNITS.copy(),
        "filtered_forecast_errors": filtered_errors.tolist(),
        "filtered_forecast_covariances": filtered_covariances.tolist(),
        "smoothed_forecast_errors": smoothed_errors.tolist(),
        "smoothed_forecast_covariances": smoothed_covariances.tolist(),
        "filtered_arc_errors": filtered_arc_errors.tolist(),
        "filtered_arc_covariances": filtered_arc_covariances.tolist(),
        "smoothed_arc_errors": smoothed_arc_errors.tolist(),
        "smoothed_arc_covariances": smoothed_arc_covariances.tolist(),
        "terminal_filtered_errors": _arrays(members, "terminal_filtered_error").tolist(),
        "terminal_smoothed_errors": _arrays(members, "terminal_smoothed_error").tolist(),
        "terminal_filtered_covariances": _arrays(members, "terminal_filtered_covariance").tolist(),
        "terminal_smoothed_covariances": _arrays(members, "terminal_smoothed_covariance").tolist(),
        "accepted_count": [member["accepted_count"] for member in members],
        "rejected_count": [member["rejected_count"] for member in members],
        "terminal_filtered_nees": [member["terminal_filtered_nees"] for member in members],
        "terminal_smoothed_nees": [member["terminal_smoothed_nees"] for member in members],
        "filtered_coverage": filtered_coverage,
        "smoothed_coverage": smoothed_coverage,
        "filtered_arc_coverage": filtered_arc_coverage,
        "smoothed_arc_coverage": smoothed_arc_coverage,
        "elapsed_s": time.monotonic() - started,
        "claim_status": "consistency_evidence"
        if regime.measurement_fault == "none" and regime.truth_force_model == regime.estimator_force_model
        else "characterization_only",
    }


def run_trials(
    *,
    output_dir: str | Path,
    member_count: int = DEFAULT_MEMBER_COUNT,
    base_seed: int = 160000,
    arc_times_s: Sequence[float] = DEFAULT_ARC_TIMES_S,
    horizons_s: Sequence[float] = DEFAULT_HORIZONS_S,
    alpha: float = 0.01,
    regimes: Iterable[Regime] = REGIMES,
) -> dict[str, Any]:
    """Run and persist the declared independent-member Earth trial packet."""

    root = Path(output_dir).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"output directory must be new and empty: {root}")
    regimes = tuple(regimes)
    if not regimes or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", r.identifier) for r in regimes):
        raise ValueError("one or more regimes with safe identifiers required")
    identifiers = {r.identifier.casefold() for r in regimes}
    if len(identifiers) != len(regimes) or "od_covariance_trials" in identifiers:
        raise ValueError("regimes require distinct nonreserved identifiers")
    if type(base_seed) is not int or base_seed < 0:
        raise ValueError("base_seed must be a nonnegative integer")
    if type(member_count) is not int or member_count < 100:
        raise ValueError("member_count must be at least 100 for this protocol")
    times_s = np.asarray(tuple(arc_times_s), dtype=float)
    horizons = np.asarray(tuple(horizons_s), dtype=float)
    if times_s.ndim != 1 or len(times_s) < 3 or not np.all(np.isfinite(times_s)) or not np.all(np.diff(times_s) > 0):
        raise ValueError("arc_times_s must contain at least three increasing epochs")
    if (
        horizons.ndim != 1
        or len(horizons) < 2
        or not np.all(np.isfinite(horizons))
        or not np.all(np.diff(horizons) > 0)
        or horizons[0] <= 0
    ):
        raise ValueError("horizons_s must contain at least two increasing positive elapsed horizons")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one")
    root.mkdir(parents=True, exist_ok=True)
    regime_packets = []
    for index, regime in enumerate(regimes):
        packet = _regime_packet(
            regime,
            member_count=member_count,
            base_seed=base_seed + index * max(100000, member_count),
            times_s=times_s,
            horizons_s=horizons,
            alpha=alpha,
        )
        path = root / f"{regime.identifier}.json"
        packet["packet_sha256"] = _json_sha256(packet)
        path.write_text(json.dumps(packet, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
        regime_packets.append(packet)
    protocol = {
        "schema": SCHEMA,
        "protocol": {
            "unit": "one independently seeded spacecraft arc per member",
            "minimum_members": 100,
            "member_count": member_count,
            "alpha": alpha,
            "family_test_count": len(horizons) * 2,
            "arc_times_s": times_s.tolist(),
            "issue_time_s": float(times_s[-1]),
            "forecast_horizons_s": horizons.tolist(),
            "forecast_epochs_s": (times_s[-1] + horizons).tolist(),
            "position_noise_sigma_m": _POSITION_SIGMA_KM * 1000.0,
            "velocity_noise_sigma_m_s": _VELOCITY_SIGMA_KM_S * 1000.0,
            "initial_estimate_sigma": _INITIAL_SIGMA.tolist(),
            "coverage_method": "sim.estimation.covariance_calibration.assess_covariance",
            "assumptions": [
                "Cartesian ECI state, km and km/s, with one issue-time forecast per independent arc.",
                "Gaussian initial-estimate and measurement draws are independently seeded per member.",
                "Covariance coverage uses the supplied estimate covariance and does not pool epochs as members.",
                "Matched regimes are consistency evidence for their declared propagator and noise envelope.",
                "Force-model mismatch and outlier regimes are stress characterization, not calibration.",
            ],
        },
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "regimes": regime_packets,
    }
    protocol["packet_sha256"] = _json_sha256(protocol)
    (root / "od_covariance_trials.json").write_text(
        json.dumps(protocol, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return protocol


def read_trial_packet(path: str | Path) -> dict[str, Any]:
    """Read and validate a solver-free trial packet, including its seal."""

    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise ValueError("unsupported covariance trial schema")
    claimed_digest = payload.get("packet_sha256")
    unsigned = dict(payload)
    unsigned.pop("packet_sha256", None)
    if claimed_digest != _json_sha256(unsigned):
        raise ValueError("covariance trial packet digest mismatch")
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict) or int(protocol.get("member_count", 0)) < 100:
        raise ValueError("packet does not satisfy the independent-member floor")
    required = {
        "member_ids",
        "seeds",
        "filtered_forecast_errors",
        "filtered_forecast_covariances",
        "smoothed_forecast_errors",
        "smoothed_forecast_covariances",
        "filtered_arc_errors",
        "filtered_arc_covariances",
        "smoothed_arc_errors",
        "smoothed_arc_covariances",
        "filtered_coverage",
        "smoothed_coverage",
        "filtered_arc_coverage",
        "smoothed_arc_coverage",
    }
    all_seeds = set()
    regime_ids = []
    for regime in payload.get("regimes", []):
        if not required.issubset(regime):
            raise ValueError(f"regime {regime.get('regime', {}).get('id')} is missing retained arrays")
        identifier = regime.get("regime", {}).get("id")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in regime_ids:
            raise ValueError("regime IDs must be distinct nonempty strings")
        regime_ids.append(identifier)
        if regime.get("packet_sha256") != _json_sha256({k: v for k, v in regime.items() if k != "packet_sha256"}):
            raise ValueError("regime digest mismatch")
        if all_seeds.intersection(regime["seeds"]):
            raise ValueError("seeds must be disjoint across regimes")
        all_seeds.update(regime["seeds"])
        if len(regime["member_ids"]) != protocol["member_count"] or len(regime["seeds"]) != protocol["member_count"]:
            raise ValueError("member ID count does not match protocol")
        if len(set(regime["member_ids"])) != protocol["member_count"]:
            raise ValueError(f"regime {identifier} has duplicate member IDs")
        if len(set(regime["seeds"])) != protocol["member_count"]:
            raise ValueError(f"regime {identifier} has duplicate seeds")
        for key in (
            "filtered_forecast_errors",
            "smoothed_forecast_errors",
            "filtered_arc_errors",
            "smoothed_arc_errors",
        ):
            values = np.asarray(regime[key], dtype=float)
            epochs = protocol["arc_times_s" if "_arc_" in key else "forecast_horizons_s"]
            if values.shape != (protocol["member_count"], len(epochs), 6) or not np.all(np.isfinite(values)):
                raise ValueError(f"regime {identifier} has invalid {key} shape")
        for key in (
            "filtered_forecast_covariances",
            "smoothed_forecast_covariances",
            "filtered_arc_covariances",
            "smoothed_arc_covariances",
        ):
            values = np.asarray(regime[key], dtype=float)
            epochs = protocol["arc_times_s" if "_arc_" in key else "forecast_horizons_s"]
            if values.shape != (protocol["member_count"], len(epochs), 6, 6) or not np.all(np.isfinite(values)):
                raise ValueError(f"regime {identifier} has invalid {key} shape")
        if len(regime["filtered_coverage"]) != len(protocol["forecast_horizons_s"]):
            raise ValueError(f"regime {identifier} has incomplete forecast coverage")
        if len(regime["filtered_arc_coverage"]) != len(regime["arc_times_s"]):
            raise ValueError(f"regime {identifier} has incomplete arc coverage")
    if not regime_ids:
        raise ValueError("trial packet has no regimes")
    return payload


def inspect_packet(path: str | Path) -> dict[str, Any]:
    payload = read_trial_packet(path)
    protocol = payload["protocol"]
    return {
        "schema": payload["schema"],
        "member_count": protocol["member_count"],
        "regime_ids": [regime["regime"]["id"] for regime in payload["regimes"]],
        "forecast_horizons_s": protocol["forecast_horizons_s"],
        "claim_statuses": {regime["regime"]["id"]: regime["claim_status"] for regime in payload["regimes"]},
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--output-dir", required=True, type=Path)
    run_parser.add_argument("--members", type=int, default=DEFAULT_MEMBER_COUNT)
    run_parser.add_argument("--base-seed", type=int, default=160000)
    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("packet", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        result = run_trials(output_dir=args.output_dir, member_count=args.members, base_seed=args.base_seed)
        print(
            json.dumps(
                {"path": str(args.output_dir / "od_covariance_trials.json"), "regimes": len(result["regimes"])},
                indent=2,
            )
        )
    else:
        print(json.dumps(inspect_packet(args.packet), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
