"""Evidence checks for acquisition and maintenance of a relative formation.

This module deliberately keeps the question at the level supported by the
measurements.  It compares a small, declared set of relative-motion models
against an untouched confirmation arc.  A preferred model is evidence for a
predictive relationship, while the returned acquisition and maintenance
fields keep the stronger operational interpretations separate.

The propagators used here are the checked-in HCW dynamics and the sampled
``HCWPDController`` through :func:`structure_fits.predict_formation_policy`.
The module does not infer operator motivation or silently turn a geometry fit
into a control claim.
"""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.linalg import block_diag

from sim.dynamics.orbit.relative_linear import RelativeLinearDynamics
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.forecast_verification import score_correlated_innovations

from .formation_arcs import array, covariance

SCHEMA_REQUEST = "oel.orbint.formation_intervention_request.v1"
SCHEMA_REPORT = "oel.orbint.formation_intervention_report.v1"
SCHEMA_EVENT = "oel.orbint.formation_event_attribution.v1"

SUPPORTED_CANDIDATES = (
    "natural_motion",
    "apparent_change",
    "unrelated_correction",
    "acquisition",
    "maintenance",
    "reconfiguration",
)


def _jsonable(value: Any) -> Any:
    """Convert notebook-friendly NumPy inputs to canonical JSON values."""
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _number(value: Any, name: str) -> float:
    if not isinstance(value, (int, float, np.integer, np.floating)) or not isfinite(float(value)):
        raise ValueError(f"{name} must be a finite JSON number")
    return float(value)


def _state(value: Any, name: str = "state") -> np.ndarray:
    return array(value, (6,))


def _times(value: Any, name: str = "times_s") -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or result.size < 2 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain at least two finite epochs")
    if np.any(np.diff(result) <= 0):
        raise ValueError(f"{name} must increase strictly")
    return result


def _observations(value: Mapping[str, Any], name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(value, Mapping) or set(value) - {"times_s", "states", "covariance", "ids"}:
        raise ValueError(f"{name} has unsupported fields")
    times = _times(value.get("times_s"), f"{name}.times_s")
    states = np.asarray(value.get("states"), dtype=float)
    if states.shape != (times.size, 6) or not np.all(np.isfinite(states)):
        raise ValueError(f"{name}.states must have shape (epochs, 6)")
    raw_cov = value.get("covariance")
    if raw_cov is None:
        raise ValueError(f"{name}.covariance is required")
    cov_array = np.asarray(raw_cov, dtype=float)
    if cov_array.shape == (6, 6):
        block = covariance(cov_array, 6)
        joint = block_diag(*([block] * times.size))
    elif cov_array.shape == (times.size, 6, 6):
        blocks = [covariance(item, 6) for item in cov_array]
        joint = block_diag(*blocks)
    elif cov_array.shape == (6 * times.size, 6 * times.size):
        joint = covariance(cov_array, 6 * times.size)
    else:
        raise ValueError("covariance must be 6x6, one 6x6 block per epoch or a joint matrix")
    return times, states, joint


def _propagate_passive(
    state: np.ndarray,
    times: np.ndarray,
    mean_motion_rad_s: float,
    *,
    origin_s: float | None = None,
) -> np.ndarray:
    dynamics = RelativeLinearDynamics.hcw(mean_motion_rad_s, numeric_backend="python")
    origin = float(times[0]) if origin_s is None else _number(origin_s, "origin_s")
    if np.any(times < origin):
        raise ValueError("Forecast precedes its state epoch")
    return np.asarray([dynamics.state_transition_matrix(float(t - origin)) @ state for t in times])


def _event_delta(event: Mapping[str, Any]) -> np.ndarray:
    if not isinstance(event, Mapping):
        raise ValueError("Every event must be a mapping")
    participant = event.get("participant", "deputy")
    if participant not in {"chief", "deputy", "both", "unknown"}:
        raise ValueError("participant must be chief, deputy, both or unknown")
    if "relative_delta_v_ric" in event:
        relative = np.asarray(event["relative_delta_v_ric"], dtype=float)
        if relative.shape == (6,):
            relative = relative[3:]
        if relative.shape != (3,) or not np.all(np.isfinite(relative)):
            raise ValueError("relative_delta_v_ric must be a finite length-3 vector or length-6 state")
        return relative
    if "delta_v_ric" in event:
        single = np.asarray(event["delta_v_ric"], dtype=float)
        if single.shape == (6,):
            single = single[3:]
        if single.shape != (3,) or not np.all(np.isfinite(single)):
            raise ValueError("delta_v_ric must be a finite length-3 vector or length-6 state")
        if participant == "chief":
            return -single
        if participant == "both":
            return np.zeros(3)
        return single
    deputy = np.asarray(event.get("deputy_delta_v_ric", [0.0, 0.0, 0.0]), dtype=float)
    chief = np.asarray(event.get("chief_delta_v_ric", [0.0, 0.0, 0.0]), dtype=float)
    if deputy.shape != (3,) or chief.shape != (3,) or not np.all(np.isfinite(np.r_[deputy, chief])):
        raise ValueError("chief_delta_v_ric and deputy_delta_v_ric must be finite length-3 vectors")
    if participant == "deputy":
        if np.any(chief):
            raise ValueError("deputy event cannot include a chief delta")
        return deputy
    if participant == "chief":
        if np.any(deputy):
            raise ValueError("chief event cannot include a deputy delta")
        return -chief
    if participant == "both":
        return deputy - chief
    return deputy - chief


def _propagate_events(
    state: np.ndarray,
    times: np.ndarray,
    mean_motion_rad_s: float,
    events: Iterable[Mapping[str, Any]],
    *,
    origin_s: float | None = None,
) -> np.ndarray:
    """Propagate a relative state through declared instantaneous impulses."""
    dynamics = RelativeLinearDynamics.hcw(mean_motion_rad_s, numeric_backend="python")
    origin = float(times[0]) if origin_s is None else _number(origin_s, "origin_s")
    if np.any(times < origin):
        raise ValueError("Forecast precedes its state epoch")
    ordered = sorted((dict(event) for event in events), key=lambda item: _number(item.get("time_s"), "event.time_s"))
    if any(_number(event["time_s"], "event.time_s") < origin for event in ordered):
        raise ValueError("Event precedes the forecast interval")
    current = np.asarray(state, dtype=float).copy()
    epoch = origin
    output: list[np.ndarray] = []
    event_index = 0
    for target in times:
        target = float(target)
        while event_index < len(ordered) and _number(ordered[event_index]["time_s"], "event.time_s") <= target:
            event = ordered[event_index]
            event_epoch = _number(event["time_s"], "event.time_s")
            current = dynamics.state_transition_matrix(event_epoch - epoch) @ current
            current[3:] += _event_delta(event)
            epoch = event_epoch
            event_index += 1
        current = dynamics.state_transition_matrix(target - epoch) @ current
        epoch = target
        output.append(current.copy())
    return np.asarray(output)


def _feedback(
    state: np.ndarray,
    times: np.ndarray,
    mean_motion_rad_s: float,
    target_state_ric: np.ndarray,
    *,
    max_accel_km_s2: float,
    navigation_bias: np.ndarray | None = None,
    origin_s: float | None = None,
    control_times_s: Sequence[float] | None = None,
) -> np.ndarray:
    """Run the public sampled PD controller over the supplied relative arc."""
    if navigation_bias is None:
        navigation_bias = np.zeros(6)
    origin = float(times[0]) if origin_s is None else _number(origin_s, "origin_s")
    relative_times = times - origin
    if np.any(relative_times < 0):
        raise ValueError("Forecast precedes its state epoch")
    # Use the checked-in controller and dynamics directly.  Keeping this
    # small adapter local avoids importing the optional periodic-family fit
    # when an RPO-only installation asks for O3.
    from sim.control.orbit.hcw_pd import HCWPDController
    from sim.core.models import StateBelief
    from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
    from sim.utils.frames import ric_rect_to_curv

    dynamics = RelativeLinearDynamics.hcw(mean_motion_rad_s, numeric_backend="python")
    radius = (EARTH_MU_KM3_S2 / mean_motion_rad_s**2) ** (1.0 / 3.0)
    chief = np.array([radius, 0.0, 0.0, 0.0, mean_motion_rad_s * radius, 0.0])
    controller = HCWPDController(max_accel_km_s2=max_accel_km_s2, mean_motion_rad_s=mean_motion_rad_s)
    current = np.asarray(state, dtype=float).copy()
    # Issue the first command at the seed epoch. By default the policy
    # updates at every observation. Explicit updates can also occur in gaps.
    if control_times_s is None:
        updates = relative_times[(relative_times > 0) & (relative_times < relative_times[-1])]
    else:
        raw = np.asarray(control_times_s, dtype=object)
        if raw.ndim != 1 or any(isinstance(t, (bool, np.bool_)) for t in raw):
            raise ValueError("control_times_s must be a list of finite epochs")
        updates = np.array([_number(t, "control_times_s") for t in raw]) - origin
        if np.any(np.diff(updates) <= 0) or np.any(updates <= 0) or np.any(updates >= relative_times[-1]):
            raise ValueError("control_times_s must increase strictly inside the feedback interval")

    result = np.empty((len(times), 6))
    observation = 0
    if relative_times[0] == 0:
        result[0] = current
        observation += 1
    previous = 0.0
    for end in np.append(updates, relative_times[-1]):
        if end == 0:
            break
        belief = current + navigation_bias
        controller.desired_state_ric = dynamics.state_transition_matrix(previous) @ target_state_ric
        packet = StateBelief(
            np.r_[ric_rect_to_curv(belief, radius), chief],
            np.zeros((12, 12)),
            previous,
        )
        command = controller.act(packet, previous, 0.0)
        acceleration = command.mode_flags["accel_ric_km_s2"]
        # Read intermediate observations from the held command without
        # feeding the observation grid back into the control trajectory.
        while observation < len(times) and relative_times[observation] < end:
            phi, gain = dynamics.discrete_matrices(float(relative_times[observation] - previous))
            result[observation] = phi @ current + gain @ acceleration
            observation += 1
        phi, gain = dynamics.discrete_matrices(float(end - previous))
        current = phi @ current + gain @ acceleration
        if observation < len(times) and relative_times[observation] == end:
            result[observation] = current
            observation += 1
        previous = float(end)
    return result


def geometry_metrics(states: Sequence[Sequence[float]], reference: Sequence[float] | None = None) -> dict[str, Any]:
    """Return relative geometry errors in the native RIC state units."""
    values = np.asarray(states, dtype=float)
    if values.ndim != 2 or values.shape[1] != 6 or not np.all(np.isfinite(values)):
        raise ValueError("states must be a finite (epochs, 6) array")
    target = np.zeros(6) if reference is None else _state(reference, "reference")
    return _geometry_errors(values - target, target)


def _geometry_errors(delta, target):
    position = np.linalg.norm(delta[:, :3], axis=1)
    velocity = np.linalg.norm(delta[:, 3:], axis=1)
    return {
        "position_error_km": position.tolist(),
        "velocity_error_km_s": velocity.tolist(),
        "position_rms_km": float(np.sqrt(np.mean(position**2))),
        "velocity_rms_km_s": float(np.sqrt(np.mean(velocity**2))),
        "initial_position_error_km": float(position[0]),
        "final_position_error_km": float(position[-1]),
        "minimum_position_error_km": float(np.min(position)),
        "reference_state_ric": target.tolist(),
    }


def simulate_feedback(
    initial_state: Sequence[float],
    times_s: Sequence[float],
    mean_motion_rad_s: float,
    target_state_ric: Sequence[float] | None = None,
    *,
    max_accel_km_s2: float,
    navigation_bias: Sequence[float] | None = None,
    origin_s: float | None = None,
    control_times_s: Sequence[float] | None = None,
) -> np.ndarray:
    """Propagate a declared HCW-PD feedback policy for an RPO arc."""
    times = _times(times_s)
    return _feedback(
        _state(initial_state, "initial_state"),
        times,
        _number(mean_motion_rad_s, "mean_motion_rad_s"),
        np.zeros(6) if target_state_ric is None else _state(target_state_ric, "target_state_ric"),
        max_accel_km_s2=_number(max_accel_km_s2, "max_accel_km_s2"),
        navigation_bias=None if navigation_bias is None else _state(navigation_bias, "navigation_bias"),
        origin_s=origin_s,
        control_times_s=control_times_s,
    )


def _model_predictions(
    candidate: str,
    state: np.ndarray,
    times: np.ndarray,
    n: float,
    target: np.ndarray,
    settings: Mapping[str, Any],
    *,
    origin_s: float,
) -> np.ndarray:
    if candidate == "natural_motion":
        return _propagate_passive(state, times, n, origin_s=origin_s)
    if candidate == "apparent_change":
        changed = _state(settings.get("changed_state", state), "changed_state")
        return _propagate_passive(changed, times, n, origin_s=origin_s)
    if candidate == "unrelated_correction":
        events = settings.get("events", [])
        return _propagate_events(state, times, n, events, origin_s=origin_s)
    if candidate in {"acquisition", "maintenance"}:
        return _feedback(
            state,
            times,
            n,
            target,
            max_accel_km_s2=_number(settings.get("max_accel_km_s2", 1.0e-7), "max_accel_km_s2"),
            control_times_s=settings.get("control_times_s"),
            navigation_bias=_state(settings.get("navigation_bias", np.zeros(6)), "navigation_bias"),
            origin_s=origin_s,
        )
    if candidate == "reconfiguration":
        switch = _number(settings.get("switch_time_s", times[0]), "switch_time_s")
        if not times[0] <= switch <= times[-1]:
            raise ValueError("switch_time_s must lie inside the forecast arc")
        before = _propagate_passive(state, times, n, origin_s=origin_s)
        post_index = int(np.searchsorted(times, switch, side="left"))
        if post_index >= times.size:
            return before
        switched_target = _state(settings.get("switched_target_state_ric", target), "switched_target_state_ric")
        seed = _propagate_passive(state, np.asarray([switch]), n, origin_s=origin_s)[0]
        post_times = times[post_index:]
        post = _feedback(
            seed,
            post_times,
            n,
            switched_target,
            max_accel_km_s2=_number(settings.get("max_accel_km_s2", 1.0e-7), "max_accel_km_s2"),
            control_times_s=settings.get("control_times_s"),
            navigation_bias=_state(settings.get("navigation_bias", np.zeros(6)), "navigation_bias"),
            origin_s=switch,
        )
        result = before.copy()
        result[post_index:] = post
        return result
    raise ValueError(f"Unsupported candidate {candidate!r}")


def _score_predictions(observed: np.ndarray, predictions: np.ndarray, joint_covariance: np.ndarray) -> dict[str, Any]:
    residual = (observed - predictions).ravel()
    ids = [f"epoch-{i}/{component}" for i in range(observed.shape[0]) for component in range(6)]
    checks = score_correlated_innovations(residual, joint_covariance, sample_ids=ids, arc_id="formation-confirmation")
    root = np.linalg.cholesky(joint_covariance)
    logdet = 2.0 * float(np.log(root.diagonal()).sum())
    score = -0.5 * (checks["joint_nis"] + residual.size * np.log(2.0 * np.pi) + logdet)
    return {
        "log_score": float(score),
        "joint_nis": float(checks["joint_nis"]),
        "upper_tail": float(checks["upper_tail_probability"]),
        "adequate": bool(checks["upper_tail_probability"] >= 0.01),
        "residuals": residual.reshape(observed.shape).tolist(),
        "dof": int(checks["dof"]),
    }


def _seed_prediction_covariance(
    candidate: str,
    state: np.ndarray,
    times: np.ndarray,
    n: float,
    target: np.ndarray,
    settings: Mapping[str, Any],
    *,
    origin_s: float,
    seed_covariance: np.ndarray,
) -> np.ndarray:
    """Transport discovery-state covariance through the frozen predictor.

    A candidate's confirmation score must include uncertainty in the state
    used to seed it.  The controller is piecewise smooth, so finite
    differences are retained as an explicit local approximation and exposed
    in the report rather than silently omitted.
    """
    if not np.any(seed_covariance):
        return np.zeros((times.size * 6, times.size * 6))
    steps = np.asarray([1.0e-6] * 3 + [1.0e-9] * 3)
    jacobian = np.empty((times.size * 6, 6))
    for index, step in enumerate(steps):
        plus = state.copy()
        minus = state.copy()
        plus[index] += step
        minus[index] -= step
        pred_plus = _model_predictions(candidate, plus, times, n, target, settings, origin_s=origin_s)
        pred_minus = _model_predictions(candidate, minus, times, n, target, settings, origin_s=origin_s)
        jacobian[:, index] = ((pred_plus - pred_minus) / (2.0 * step)).ravel()
    return jacobian @ seed_covariance @ jacobian.T


def compare_intervention_hypotheses(
    discovery: Mapping[str, Any],
    confirmation: Mapping[str, Any],
    *,
    mean_motion_rad_s: float,
    target_state_ric: Sequence[float] | None = None,
    candidates: Sequence[str] = SUPPORTED_CANDIDATES,
    settings: Mapping[str, Any] | None = None,
    min_margin_nats: float = 2.0,
    min_upper_tail: float = 0.01,
) -> dict[str, Any]:
    """Fit no confirmation data and compare declared intervention models.

    ``discovery`` and ``confirmation`` each contain ``times_s``, ``states``
    and ``covariance``.  Only the final discovery state seeds the predictions.
    The confirmation observations therefore remain independent evidence.
    """
    n = _number(mean_motion_rad_s, "mean_motion_rad_s")
    if n <= 0:
        raise ValueError("mean_motion_rad_s must be positive")
    d_times, d_states, d_covariance = _observations(discovery, "discovery")
    c_times, c_states, joint_covariance = _observations(confirmation, "confirmation")
    if c_times[0] <= d_times[-1]:
        raise ValueError("confirmation must begin after the discovery cutoff")
    target = np.zeros(6) if target_state_ric is None else _state(target_state_ric, "target_state_ric")
    if not isinstance(candidates, Sequence) or not candidates:
        raise ValueError("Declare at least two candidate models")
    unique = list(dict.fromkeys(candidates))
    if len(unique) < 2 or any(item not in SUPPORTED_CANDIDATES for item in unique):
        raise ValueError(f"Use at least two supported candidates from {SUPPORTED_CANDIDATES}")
    if _number(min_margin_nats, "min_margin_nats") <= 0 or not 0 < _number(min_upper_tail, "min_upper_tail") < 1:
        raise ValueError("Require positive margin and an upper-tail probability between zero and one")
    local_settings = dict(settings or {})
    rows = []
    seed = d_states[-1]
    origin_s = float(d_times[-1])
    seed_covariance = d_covariance[-6:, -6:]
    for candidate in unique:
        candidate_settings = local_settings.get(
            candidate, local_settings if candidate == "unrelated_correction" else {}
        )
        predictions = _model_predictions(candidate, seed, c_times, n, target, candidate_settings, origin_s=origin_s)
        score_covariance = joint_covariance + _seed_prediction_covariance(
            candidate,
            seed,
            c_times,
            n,
            target,
            candidate_settings,
            origin_s=origin_s,
            seed_covariance=seed_covariance,
        )
        score = _score_predictions(c_states, predictions, score_covariance)
        score["adequate"] = bool(score["upper_tail"] >= float(min_upper_tail))
        if candidate in {"acquisition", "maintenance", "reconfiguration"}:
            if candidate_settings.get("control_times_s") is not None:
                score["control_times_s"] = _jsonable(candidate_settings["control_times_s"])
        rows.append(dict(id=candidate, predictions=predictions.tolist(), **score))
    rows.sort(key=lambda item: (-item["log_score"], item["id"]))
    gap = rows[0]["log_score"] - rows[1]["log_score"]
    adequate = [row for row in rows if row["adequate"]]
    if not adequate:
        outcome = "no_supported_hypothesis"
    elif not rows[0]["adequate"] or gap < min_margin_nats:
        outcome = "ambiguous"
    else:
        outcome = "supported_within_model_set"
    # Feedback advances the target from the discovery cutoff. All geometry
    # decisions must use the same reference at each actual observation time.
    reference = _propagate_passive(target, c_times, n, origin_s=origin_s)
    observed_metrics = _geometry_errors(c_states - reference, target)
    observed_metrics["reference_history_ric"] = reference.tolist()
    passive = next((row for row in rows if row["id"] == "natural_motion"), None)
    passive_metrics = _geometry_errors(np.asarray(passive["predictions"]) - reference, target) if passive else None
    active = [row for row in rows if row["id"] in {"acquisition", "maintenance"}]
    active_best = max(active, key=lambda row: row["log_score"], default=None)
    reduction = None
    if passive_metrics:
        reduction = float(passive_metrics["final_position_error_km"] - observed_metrics["final_position_error_km"])
    acquisition_supported = bool(
        active_best
        and active_best["id"] == "acquisition"
        and rows[0]["id"] == "acquisition"
        and active_best["adequate"]
        and gap >= min_margin_nats
        and passive is not None
        and reduction is not None
        and reduction > 0
    )
    acquisition_status = (
        "supported" if acquisition_supported else "compatible" if reduction and reduction > 0 else "unsupported"
    )
    maintenance_settings = local_settings.get("maintenance", {})
    events = maintenance_settings.get("events", local_settings.get("events", []))
    predictive_maintenance = bool(rows[0]["id"] == "maintenance" and rows[0]["adequate"] and gap >= min_margin_nats)
    maintenance = _maintenance_evidence(
        c_times,
        observed_metrics,
        events,
        max_gap_s=maintenance_settings.get("max_event_gap_s"),
        predictive_support=predictive_maintenance,
        min_delta_v_km_s=_number(
            maintenance_settings.get("min_event_delta_v_km_s", local_settings.get("min_event_delta_v_km_s", 1.0e-9)),
            "min_event_delta_v_km_s",
        ),
    )
    return {
        "schema": SCHEMA_REPORT,
        "status": "complete",
        "discovery_sha256": canonical_digest(_jsonable(dict(discovery))),
        "confirmation_sha256": canonical_digest(_jsonable(dict(confirmation))),
        "cutoff_s": float(d_times[-1]),
        "outcome": outcome,
        "margin_nats": float(gap),
        "ranking": [row["id"] for row in rows],
        "scores": rows,
        "geometry": observed_metrics,
        "acquisition": {
            "status": acquisition_status,
            "best_policy": active_best["id"] if active_best else None,
            "predicted_final_improvement_km": reduction,
            "claim": "A bounded policy predicts the independent transition arc."
            if acquisition_supported
            else "Geometry alone does not establish acquisition.",
        },
        "maintenance": maintenance,
        "achieved": {
            "status": "within_tolerance"
            if observed_metrics["final_position_error_km"]
            <= _number(local_settings.get("geometry_tolerance_km", 1.0), "geometry_tolerance_km")
            else "outside_tolerance",
            "position_tolerance_km": _number(local_settings.get("geometry_tolerance_km", 1.0), "geometry_tolerance_km"),
            "metrics": observed_metrics,
        },
        "limitations": "Conditional HCW relative-PV comparison. No operator intent, long-term stability, or maneuver identity claim.",
        "intent_established": False,
        "seed_covariance_included": bool(np.any(seed_covariance)),
        "seed_covariance_trace": float(np.trace(seed_covariance)),
    }


def _maintenance_evidence(
    times,
    metrics,
    events,
    *,
    predictive_support: bool,
    min_delta_v_km_s: float,
    max_gap_s: float | None,
) -> dict[str, Any]:
    """Count material events only where measurements resolve distinct transitions."""
    if not isinstance(events, list):
        raise ValueError("maintenance events must be a list")
    if min_delta_v_km_s < 0:
        raise ValueError("min_event_delta_v_km_s must be nonnegative")
    intervals = np.diff(times)
    if max_gap_s is None:
        # Lower median keeps one long outage from setting the cadence when
        # the record contains only two intervals.
        max_gap_s = 1.5 * float(np.sort(intervals)[(len(intervals) - 1) // 2])
    else:
        max_gap_s = _number(max_gap_s, "max_event_gap_s")
        if max_gap_s <= 0:
            raise ValueError("max_event_gap_s must be positive")

    material, matches = [], []
    previous_time = -np.inf
    previous_window = None
    for event in events:
        t = _number(event.get("time_s"), "event.time_s")
        if t <= previous_time:
            raise ValueError("maintenance event times must increase strictly")
        previous_time = t
        magnitude = float(np.linalg.norm(_event_delta(event)))
        if not magnitude or magnitude < min_delta_v_km_s:
            continue
        material.append(dict(time_s=t, delta_v_km_s=magnitude))
        match = dict(time_s=t, status="unbracketed")
        matches.append(match)
        # Position is continuous at an impulse. An observation at the event
        # cannot itself measure the subsequent effect.
        left = int(np.searchsorted(times, t, side="left")) - 1
        right = int(np.searchsorted(times, t, side="right"))
        if left < 0 or right >= len(times):
            continue
        match["bracket_s"] = [float(times[left]), float(times[right])]
        if np.any(intervals[left:right] > max_gap_s):
            match["status"] = "gap"
            continue
        nearest = left + int(np.argmin(np.abs(times[left : right + 1] - t)))
        match.update(status="matched", before_index=left, after_index=right, nearest_index=nearest)
        # Ordered epochs imply ordered brackets. Exclude both ambiguous
        # events rather than choosing a favorable one from the pair.
        if previous_window is not None and (
            left < previous_window["after_index"] or nearest == previous_window["nearest_index"]
        ):
            previous_window["status"] = match["status"] = "unresolved_overlap"
        previous_window = match

    errors = metrics["position_error_km"]
    resolved = [m for m in matches if m["status"] == "matched"]
    before = [errors[m["before_index"]] for m in resolved]
    after = [errors[m["after_index"]] for m in resolved]
    improvements = [a - b for a, b in zip(before, after, strict=True)]
    repeatable = (
        len(material) >= 2
        and len(improvements) >= 2
        and float(np.mean(improvements)) > 0
        and sum(x > 0 for x in improvements) >= 2
        and predictive_support
    )
    if repeatable:
        status = "supported"
    elif len(material) < 2 or len(improvements) < 2:
        status = "insufficient_evidence"
    elif predictive_support:
        status = "compatible"
    else:
        status = "ambiguous"
    if repeatable:
        claim = "Reference error fell across repeated event windows and the maintenance predictor won the independent arc."
    elif events:
        claim = "The supplied history does not establish predictive maintenance."
    else:
        claim = "No independent correction events were supplied."
    return {
        "status": status,
        "correction_count": len(improvements),
        "material_event_count": len(material),
        "matched_event_count": len(improvements),
        "material_events": material,
        "event_matches": matches,
        "max_event_gap_s": max_gap_s,
        "repeatable_correction": repeatable,
        "pre_error_km": before,
        "post_error_km": after,
        "improvement_km": improvements,
        "claim": claim,
        "metrics": metrics,
    }


def attribute_event(
    pre_state: Sequence[float],
    post_state: Sequence[float],
    *,
    event: Mapping[str, Any],
    mean_motion_rad_s: float,
    elapsed_s: float = 0.0,
    covariance_matrix: Sequence[Sequence[float]] | None = None,
    min_margin_nats: float = 2.0,
    min_upper_tail: float = 0.01,
) -> dict[str, Any]:
    """Apply the impulse at pre_state and coast to the observation elapsed_s later.

    covariance_matrix is the full residual covariance at the observation epoch.
    A relative delta alone has no participant information.
    """
    n = _number(mean_motion_rad_s, "mean_motion_rad_s")
    if n <= 0:
        raise ValueError("mean_motion_rad_s must be positive")
    pre = _state(pre_state, "pre_state")
    post = _state(post_state, "post_state")
    dt = _number(elapsed_s, "elapsed_s")
    if dt < 0:
        raise ValueError("elapsed_s must be nonnegative")
    margin = _number(min_margin_nats, "min_margin_nats")
    tail = _number(min_upper_tail, "min_upper_tail")
    if margin <= 0 or not 0 < tail < 1:
        raise ValueError("Require positive margin and an upper-tail probability between zero and one")
    transition = RelativeLinearDynamics.hcw(n, numeric_backend="python").state_transition_matrix(dt)
    if not isinstance(event, Mapping):
        raise ValueError("Expected a formation event")
    individual = "chief_delta_v_ric" in event or "deputy_delta_v_ric" in event
    if sum([individual, "delta_v_ric" in event, "relative_delta_v_ric" in event]) > 1:
        raise ValueError("Use one impulse convention per event")
    if individual:
        chief = np.asarray(event.get("chief_delta_v_ric", [0.0] * 3), dtype=float)
        deputy = np.asarray(event.get("deputy_delta_v_ric", [0.0] * 3), dtype=float)
        if chief.shape != (3,) or deputy.shape != (3,) or not np.all(np.isfinite(np.r_[chief, deputy])):
            raise ValueError("chief_delta_v_ric and deputy_delta_v_ric must be finite length-3 vectors")
        effects = {"chief": -chief, "deputy": deputy, "both": deputy - chief, "unknown": np.zeros(3)}
    else:
        supplied_raw = np.asarray(event.get("delta_v_ric", event.get("relative_delta_v_ric", [0.0] * 3)), dtype=float)
        if supplied_raw.shape == (6,) and np.all(np.isfinite(supplied_raw)):
            supplied = supplied_raw[3:]
        elif supplied_raw.shape == (3,) and np.all(np.isfinite(supplied_raw)):
            supplied = supplied_raw
        else:
            raise ValueError("delta_v_ric must be a finite length-3 vector or length-6 state")
        # A single supplied burn is a per-spacecraft magnitude.  A simultaneous
        # equal burn on both vehicles cancels in the relative state, which is
        # retained as an explicit equivalent-effect control.
        if "relative_delta_v_ric" in event:
            effects = {"chief": supplied, "deputy": supplied, "both": supplied, "unknown": np.zeros(3)}
        else:
            effects = {"chief": -supplied, "deputy": supplied, "both": np.zeros(3), "unknown": np.zeros(3)}
    candidates = {}
    for name, effect in effects.items():
        trial = pre.copy()
        trial[3:] += effect
        candidates[name] = transition @ trial
    if covariance_matrix is None:
        cov = np.eye(6) * 1e-8
    else:
        cov = covariance(covariance_matrix, 6)
    root = np.linalg.cholesky(cov)
    scored = []
    for name, trial in candidates.items():
        residual = post - trial
        checks = score_correlated_innovations(
            residual, cov, sample_ids=["R", "I", "C", "vR", "vI", "vC"], arc_id="formation-event"
        )
        nis = float(checks["joint_nis"])
        probability = float(checks["upper_tail_probability"])
        scored.append(
            {
                "id": name,
                "joint_nis": nis,
                "upper_tail": probability,
                "adequate": probability >= tail,
                "residual": residual.tolist(),
                "log_score": -0.5 * (nis + 2 * np.log(root.diagonal()).sum()),
            }
        )
    scored.sort(key=lambda row: (row["joint_nis"], row["id"]))
    gap = scored[0]["log_score"] - scored[1]["log_score"]
    tied_best = [row for row in scored if abs(row["log_score"] - scored[0]["log_score"]) <= 1.0e-9]
    best = scored[0]
    resolved = best["adequate"] and best["id"] != "unknown" and len(tied_best) == 1 and gap >= margin
    if resolved:
        outcome = "attributed_within_model_set"
        claim = "The supplied participant hypotheses separate at the declared uncertainty."
    elif not best["adequate"]:
        outcome = "no_supported_hypothesis"
        claim = "No supplied event prediction fits the measured relative state."
    else:
        outcome = "relative_only"
        claim = "The relative states do not distinguish a participant at the declared uncertainty."
    return {
        "schema": SCHEMA_EVENT,
        "status": "complete",
        "best_tested": scored[0]["id"] if resolved else None,
        "outcome": outcome,
        "min_upper_tail": tail,
        "min_margin_nats": margin,
        "elapsed_s": dt,
        "margin_nats": float(gap),
        "scores": scored,
        "claim": claim,
        "intent_established": False,
    }


def evaluate_formation_interventions(
    request: Mapping[str, Any], *, expected_sha256: str | None = None
) -> dict[str, Any]:
    """Validate a portable request and produce an O3 assessment."""
    if not isinstance(request, Mapping) or request.get("schema") != SCHEMA_REQUEST:
        raise ValueError(f"Require {SCHEMA_REQUEST}")
    if expected_sha256 is not None and expected_sha256 != canonical_digest(_jsonable(dict(request))):
        raise ValueError("Changed formation intervention request")
    required = {"schema", "epoch_utc", "objects", "discovery", "confirmation", "settings"}
    if set(request) != required:
        raise ValueError("Formation intervention request has unexpected or missing fields")
    objects = request["objects"]
    if (
        not isinstance(objects, list)
        or len(objects) != 2
        or not all(isinstance(item, str) and item.strip() for item in objects)
        or objects[0] == objects[1]
    ):
        raise ValueError("Declare distinct chief and deputy in that order")
    settings = request["settings"]
    if not isinstance(settings, Mapping):
        raise ValueError("settings must be a mapping")
    result = compare_intervention_hypotheses(
        request["discovery"],
        request["confirmation"],
        mean_motion_rad_s=_number(settings.get("mean_motion_rad_s"), "mean_motion_rad_s"),
        target_state_ric=settings.get("target_state_ric"),
        candidates=settings.get("candidates", SUPPORTED_CANDIDATES),
        settings=settings,
        min_margin_nats=settings.get("min_margin_nats", 2.0),
        min_upper_tail=settings.get("min_upper_tail", 0.01),
    )
    return dict(
        result,
        request_sha256=canonical_digest(_jsonable(dict(request))),
        objects=deepcopy(objects),
        epoch_utc=request["epoch_utc"],
    )


# Short aliases keep the scientific API discoverable for notebooks and tests.
compare_formation_interventions = compare_intervention_hypotheses
formation_intervention_report = evaluate_formation_interventions


__all__ = [
    "SCHEMA_REQUEST",
    "SCHEMA_REPORT",
    "SCHEMA_EVENT",
    "SUPPORTED_CANDIDATES",
    "attribute_event",
    "compare_formation_interventions",
    "compare_intervention_hypotheses",
    "evaluate_formation_interventions",
    "formation_intervention_report",
    "geometry_metrics",
    "simulate_feedback",
]
