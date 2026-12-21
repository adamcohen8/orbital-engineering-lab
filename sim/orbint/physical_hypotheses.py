"""Bounded physical alternatives for ORBINT model comparison.

This module is a small, deterministic qualification owner for explanations that
can be confused with a maneuver in an orbital residual history.  Every
trajectory is produced by an existing OEL propagator.  The module supplies the
declarations, a finite parameter grid, observation-space scoring and synthetic
null controls.  It deliberately does not infer an operator's intent.

The six built-in alternatives are:

``passive``
    The declared force model is adequate and no behavioral change occurred.
``density_error``
    A constant effective density scale is wrong.
``geomagnetic_history``
    A linear density ramp represents an unmodeled geomagnetic episode.
``area_attitude``
    The effective projected drag area changes after an attitude transition.
``impulsive``
    One instantaneous velocity change occurs at the declared event epoch.
``sustained_thrust``
    A low continuous thrust arc occurs over a bounded window.

The synthetic runner is a qualification control.  It is not a replacement for
OD, maneuver fitting or a real observation operator.  Real studies should use
the existing ORBINT policy, force-property and maneuver workflows and bind
their own observation packet.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import chi2

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator, drag_plugin, srp_plugin
from sim.estimation.arc_maneuvers import ManeuverEvent, ManeuverSchedule, propagate_with_maneuvers
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.property_dynamics import PropertyArc
from sim.estimation.weighting import prepare_covariance_whitener, whiten_residual_with_factor

SCHEMA = "oel.orbint.physical_hypotheses.v1"
VERSION = 1
HYPOTHESIS_IDS = (
    "passive",
    "density_error",
    "geomagnetic_history",
    "area_attitude",
    "impulsive",
    "sustained_thrust",
)
MANEUVER_IDS = frozenset(HYPOTHESIS_IDS[4:])

_INITIAL_STATE = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 1.0], dtype=float)
_SUN = np.array([149_597_870.7, 0.0, 0.0], dtype=float)
_MASS_KG = 500.0
_DENSITY_KG_M3 = 3.0e-12
_CD = 2.2
_CR = 1.2
_EVENT_TIME_S = 3_000.0
_PROFILE_TIME_S = 3_000.0
_AREA_STEP = 0.55
_DENSITY_STEP = 2.0
_IMPULSE_KM_S = 1.0e-5  # 10 mm/s
_THRUST_ACCEL_M_S2 = 1.0e-6
_THRUST_WINDOW = (2_400.0, 3_600.0)


@dataclass(frozen=True)
class PhysicalHypothesis:
    """A public-safe physical alternative declaration."""

    hypothesis_id: str
    title: str
    mechanism: str
    classification: str
    parameters: tuple[str, ...]
    non_claims: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "version": VERSION,
            "hypothesis_id": self.hypothesis_id,
            "title": self.title,
            "mechanism": self.mechanism,
            "classification": self.classification,
            "parameters": list(self.parameters),
            "non_claims": list(self.non_claims),
        }


_LIBRARY = (
    PhysicalHypothesis(
        "passive",
        "Passive force model",
        "nominal forces with no change",
        "control",
        (),
        ("does not prove that no maneuver occurred", "does not identify operator intent"),
    ),
    PhysicalHypothesis(
        "density_error",
        "Constant atmospheric-density error",
        "constant drag-density scale",
        "environment",
        ("density_multiplier",),
        ("does not separate density from ballistic coefficient", "does not identify operator intent"),
    ),
    PhysicalHypothesis(
        "geomagnetic_history",
        "Geomagnetic-density ramp",
        "linear density ramp ending at the declared change time",
        "environment",
        ("density_multiplier", "change_time_s"),
        ("requires space-weather context for attribution", "does not identify operator intent"),
    ),
    PhysicalHypothesis(
        "area_attitude",
        "Effective projected-area transition",
        "linear change in drag area ending at the declared change time",
        "vehicle_property",
        ("area_multiplier", "change_time_s"),
        ("does not recover a physical attitude quaternion", "does not identify operator intent"),
    ),
    PhysicalHypothesis(
        "impulsive",
        "Impulsive maneuver",
        "one instantaneous velocity change",
        "maneuver_effect",
        ("delta_v_km_s", "event_time_s"),
        ("does not identify the commanded objective", "does not establish a propulsion system diagnosis"),
    ),
    PhysicalHypothesis(
        "sustained_thrust",
        "Sustained low thrust",
        "continuous thrust over a finite window",
        "maneuver_effect",
        ("acceleration_m_s2", "start_time_s", "end_time_s"),
        ("does not identify the commanded objective", "does not establish a propulsion system diagnosis"),
    ),
)


def hypothesis_library() -> tuple[dict[str, Any], ...]:
    """Return immutable-by-convention declarations for the six alternatives."""

    return tuple(deepcopy(h.as_dict()) for h in _LIBRARY)


def library_digest() -> str:
    """Return the canonical identity of the built-in library."""

    return canonical_digest(hypothesis_library())


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite numeric data")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite numeric data") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite numeric data")
    return result


def _vector(value: Any, name: str, length: int) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite vector") from exc
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must have shape ({length},) and finite values")
    return result


def validate_hypothesis(hypothesis_id: str) -> str:
    """Validate and normalize one built-in hypothesis identifier."""

    if not isinstance(hypothesis_id, str) or hypothesis_id not in HYPOTHESIS_IDS:
        raise ValueError(f"Unknown physical hypothesis {hypothesis_id!r}")
    return hypothesis_id


def default_parameters(hypothesis_id: str, *, horizon_s: float = 7_200.0) -> dict[str, Any]:
    """Return a deterministic, physically bounded synthetic parameter set."""

    validate_hypothesis(hypothesis_id)
    horizon = _finite(horizon_s, "horizon_s")
    if horizon <= _EVENT_TIME_S:
        raise ValueError("horizon_s must extend beyond the event time")
    if hypothesis_id == "passive":
        return {}
    if hypothesis_id == "density_error":
        return {"density_multiplier": _DENSITY_STEP}
    if hypothesis_id == "geomagnetic_history":
        return {"density_multiplier": _DENSITY_STEP, "change_time_s": _PROFILE_TIME_S}
    if hypothesis_id == "area_attitude":
        return {"area_multiplier": _AREA_STEP, "change_time_s": _PROFILE_TIME_S}
    if hypothesis_id == "impulsive":
        return {"delta_v_km_s": [0.0, _IMPULSE_KM_S, 0.0], "event_time_s": _EVENT_TIME_S}
    if horizon < _THRUST_WINDOW[1]:
        raise ValueError("horizon_s must cover the default thrust window")
    return {
        "acceleration_m_s2": _THRUST_ACCEL_M_S2,
        "start_time_s": _THRUST_WINDOW[0],
        "end_time_s": _THRUST_WINDOW[1],
    }


def parameter_grid(hypothesis_id: str, *, horizon_s: float = 7_200.0) -> tuple[dict[str, Any], ...]:
    """Return a small predeclared search grid used by the qualification runner."""

    validate_hypothesis(hypothesis_id)
    horizon = _finite(horizon_s, "horizon_s")
    if horizon <= _EVENT_TIME_S:
        raise ValueError("horizon_s must extend beyond the event time")
    if hypothesis_id == "passive":
        return ({},)
    if hypothesis_id == "density_error":
        return tuple({"density_multiplier": value} for value in (0.5, 1.0, 2.0, 4.0))
    if hypothesis_id == "geomagnetic_history":
        return tuple(
            {"density_multiplier": value, "change_time_s": time}
            for value in (1.5, 2.0, 3.0)
            for time in (1_800.0, 3_000.0, 3_600.0)
            if time < horizon
        )
    if hypothesis_id == "area_attitude":
        return tuple(
            {"area_multiplier": value, "change_time_s": time}
            for value in (0.5, _AREA_STEP, 0.75, 1.25, 1.5)
            for time in (1_800.0, 3_000.0, 3_600.0)
            if time < horizon
        )
    if hypothesis_id == "impulsive":
        return tuple(
            {"delta_v_km_s": [0.0, value, 0.0], "event_time_s": time}
            for value in (-_IMPULSE_KM_S, _IMPULSE_KM_S, 2.0 * _IMPULSE_KM_S)
            for time in (2_400.0, _EVENT_TIME_S, 3_600.0, 4_800.0)
            if time < horizon
        )
    return tuple(
        {"acceleration_m_s2": value, "start_time_s": start, "end_time_s": end}
        for value in (0.5 * _THRUST_ACCEL_M_S2, _THRUST_ACCEL_M_S2, 2.0 * _THRUST_ACCEL_M_S2)
        for start, end in ((_THRUST_WINDOW[0], _THRUST_WINDOW[1]), (1_800.0, 3_000.0))
        if end <= horizon
    )


def _validate_times(times_s: Sequence[Any]) -> np.ndarray:
    if isinstance(times_s, (str, bytes)) or not isinstance(times_s, (Sequence, np.ndarray)):
        raise ValueError("times_s must be an ordered sequence")
    times = np.asarray([_finite(item, "time") for item in times_s], dtype=float)
    if len(times) < 4 or times[0] < 0.0 or np.any(np.diff(times) <= 0.0):
        raise ValueError("times_s must contain at least four increasing nonnegative epochs")
    if times[-1] > 86_400.0:
        raise ValueError("synthetic physical qualification is limited to one day")
    return times


def _property_model(initial_state: np.ndarray, parameters: Mapping[str, Any], hypothesis_id: str, horizon: float) -> dict:
    model = {
        "schema": "oel.property_arc.model.v1",
        "initial_state": initial_state.tolist(),
        "mass_kg": _MASS_KG,
        "drag_coefficient": _CD,
        "reflectivity_coefficient": _CR,
        "density_kg_m3": _DENSITY_KG_M3,
        "sun_pos_eci_km": _SUN.tolist(),
        "shadow_model": "none",
    }
    if hypothesis_id == "density_error":
        factor = _finite(parameters.get("density_multiplier"), "density_multiplier")
        if factor <= 0.0:
            raise ValueError("density_multiplier must be positive")
        model["density_profile"] = [{"time_s": 0.0, "multiplier": factor}]
    elif hypothesis_id == "geomagnetic_history":
        factor = _finite(parameters.get("density_multiplier"), "density_multiplier")
        change = _finite(parameters.get("change_time_s"), "change_time_s")
        if factor <= 0.0 or not 0.0 < change < horizon:
            raise ValueError("geomagnetic history requires positive factor and an interior change time")
        model["density_profile"] = [
            {"time_s": 0.0, "multiplier": 1.0},
            {"time_s": change, "multiplier": factor},
            {"time_s": horizon, "multiplier": factor},
        ]
    elif hypothesis_id == "area_attitude":
        factor = _finite(parameters.get("area_multiplier"), "area_multiplier")
        change = _finite(parameters.get("change_time_s"), "change_time_s")
        if factor <= 0.0 or not 0.0 < change < horizon:
            raise ValueError("area transition requires positive factor and an interior change time")
        model["area_profile"] = [
            {"time_s": 0.0, "multiplier": 1.0},
            {"time_s": change, "multiplier": factor},
            {"time_s": horizon, "multiplier": factor},
        ]
    return model


def _impulse_trajectory(initial_state: np.ndarray, times: np.ndarray, parameters: Mapping[str, Any]) -> np.ndarray:
    event_time = _finite(parameters.get("event_time_s"), "event_time_s")
    delta_v = _vector(parameters.get("delta_v_km_s"), "delta_v_km_s", 3)
    if not 0.0 < event_time <= times[-1]:
        raise ValueError("event_time_s must lie inside the sampled interval")
    event = ManeuverEvent(event_time, delta_v, identifier="synthetic_impulse")
    schedule = ManeuverSchedule((event,))
    propagator, env, context = _shared_propagator()

    def propagate(state: np.ndarray, duration: float, start: float) -> np.ndarray:
        # The public propagator accepts a single step.  Keep this adapter's
        # steps short enough for RK4 orbital stability, while preserving the
        # existing OEL propagator as the authoritative dynamics owner.
        count = max(1, int(np.ceil(float(duration) / 10.0)))
        width = float(duration) / count
        current = float(start)
        result = np.asarray(state, dtype=float)
        for _ in range(count):
            result = propagator.propagate(result, width, current, np.zeros(3), env, context)
            current += width
        return result

    state, current = initial_state, 0.0
    samples = []
    for target in times:
        if current < event_time <= target:
            state = propagate_with_maneuvers(state, current, float(target), schedule, propagate)
        elif target > current:
            state = propagate(state, float(target - current), current)
        current = float(target)
        samples.append(state.copy())
    return np.asarray(samples)


def _shared_propagator():
    """Construct the common ONP drag/SRP owner used by every alternative."""

    propagator = OrbitPropagator(
        model="two_body",
        integrator="rk4",
        numeric_backend="python",
        plugins=[drag_plugin, srp_plugin],
    )
    env = {
        "density_kg_m3": _DENSITY_KG_M3,
        "drag_area_m2": 2.5,
        "drag_coefficient": _CD,
        "drag_frame_model": "simple",
        "srp_area_m2": 2.5,
        "srp_shadow_model": "none",
        "sun_pos_eci_km": _SUN.tolist(),
    }
    context = OrbitContext(EARTH_MU_KM3_S2, _MASS_KG, 2.5, _CD, _CR)
    return propagator, env, context


def _shared_thrust_trajectory(
    initial_state: np.ndarray, times: np.ndarray, parameters: Mapping[str, Any]
) -> np.ndarray:
    """Integrate an effective command acceleration through the common ONP."""

    acceleration = _finite(parameters.get("acceleration_m_s2"), "acceleration_m_s2")
    start = _finite(parameters.get("start_time_s"), "start_time_s")
    end = _finite(parameters.get("end_time_s"), "end_time_s")
    if acceleration < 0.0 or not 0.0 <= start < end <= times[-1]:
        raise ValueError("sustained thrust requires a nonnegative acceleration window inside the arc")
    propagator, env, context = _shared_propagator()
    state = np.array(initial_state, dtype=float, copy=True)
    current = 0.0
    result = []

    def advance(target: float, command: np.ndarray):
        nonlocal state, current
        duration = float(target - current)
        if duration <= 0.0:
            return
        count = max(1, int(np.ceil(duration / 10.0)))
        width = duration / count
        for _ in range(count):
            state = propagator.propagate(state, width, current, command, env, context)
            current += width
        current = target

    for target in times:
        target = float(target)
        if current < start < target:
            advance(start, np.zeros(3))
        if current < end < target:
            advance(end, np.array([0.0, acceleration * 1.0e-3, 0.0]))
        command = np.array([0.0, acceleration * 1.0e-3, 0.0]) if start <= current < end else np.zeros(3)
        advance(target, command)
        result.append(state.copy())
    return np.asarray(result)


def _simulate_one(
    hypothesis_id: str,
    times: np.ndarray,
    parameters: Mapping[str, Any],
    initial_state: np.ndarray,
) -> np.ndarray:
    horizon = float(times[-1])
    if hypothesis_id in {"passive", "density_error", "geomagnetic_history", "area_attitude"}:
        arc = PropertyArc(_property_model(initial_state, parameters, hypothesis_id, horizon), times.tolist())
        return arc.predict(_CD * 2.5 / _MASS_KG, _CR * 2.5 / _MASS_KG)
    if hypothesis_id == "impulsive":
        return _impulse_trajectory(initial_state, times, parameters)
    return _shared_thrust_trajectory(initial_state, times, parameters)


def simulate_hypothesis(
    hypothesis_id: str,
    times_s: Sequence[Any],
    parameters: Mapping[str, Any] | None = None,
    *,
    initial_state: Sequence[Any],
) -> np.ndarray:
    """Generate one candidate trajectory through an existing OEL owner."""

    hypothesis_id = validate_hypothesis(hypothesis_id)
    times = _validate_times(times_s)
    initial = _vector(initial_state, "initial_state", 6)
    if np.linalg.norm(initial[:3]) <= 6_378.137:
        raise ValueError("initial_state must be above Earth")
    params = default_parameters(hypothesis_id, horizon_s=float(times[-1])) if parameters is None else dict(parameters)
    fields = _LIBRARY[HYPOTHESIS_IDS.index(hypothesis_id)].parameters
    if set(params) != set(fields):
        raise ValueError(f"{hypothesis_id} requires exactly the parameters {fields}")
    states = _simulate_one(hypothesis_id, times, params, initial)
    if states.shape != (len(times), 6) or not np.all(np.isfinite(states)):
        raise ValueError("physical hypothesis produced invalid states")
    return states


def _validate_observations(times_s, observations, covariance, fit_count):
    times = _validate_times(times_s)
    values = np.asarray(observations, dtype=float)
    if values.shape != (len(times), 6) or not np.all(np.isfinite(values)):
        raise ValueError("observations must be a finite (len(times_s), 6) array")
    if type(fit_count) is not int or not 3 <= fit_count < len(times):
        raise ValueError("fit_count must leave at least one held-out epoch")
    raw = np.asarray(covariance, dtype=float)
    dimension = 6 * len(times)
    cov = np.diag(raw) if raw.ndim == 1 else raw
    if cov.shape != (dimension, dimension) or not np.all(np.isfinite(cov)):
        raise ValueError("covariance must be a finite square matrix matching observations")
    prepare_covariance_whitener(cov, dimension=dimension)
    return times, values, cov


def _factor(covariance, dimension):
    raw = np.asarray(covariance, dtype=float)
    matrix = np.diag(raw) if raw.ndim == 1 else raw
    return prepare_covariance_whitener(matrix, dimension=dimension)


def _score_block(predicted, observations, factor):
    residual = (observations - predicted).ravel()
    whitened = whiten_residual_with_factor(residual, factor)
    statistic = float(whitened @ whitened)
    if not np.isfinite(statistic):
        raise ValueError("nonfinite fit statistic")
    return statistic, float(chi2.sf(statistic, residual.size))


def score_external_predictions(
    predictions: Mapping[str, Any],
    *,
    fit_observations: Sequence[Sequence[Any]],
    fit_covariance: Sequence[Any],
    holdout_observations: Sequence[Sequence[Any]],
    holdout_covariance: Sequence[Any],
    fit_times_s: Sequence[Any] | None = None,
    holdout_times_s: Sequence[Any] | None = None,
    parameter_counts: Mapping[str, int] | None = None,
    min_bic_margin: float = 6.0,
    minimum_fit_tail: float = 0.001,
) -> dict[str, Any]:
    """Score externally supplied OEL predictions without running physics.

    ``predictions`` maps each hypothesis ID to either ``{"fit": ...,
    "holdout": ...}`` or to a two-item tuple of those arrays.  The caller
    supplies both observation arcs and their full covariance matrices.  The
    fit arc alone determines the ranking.  Holdout scores are returned as an
    untouched check and cannot promote an inadequate or tied fit.  This is the
    handoff used by real ONP/OD studies when their trajectories have already
    been generated by the authoritative physics owner.
    """

    if not isinstance(predictions, Mapping) or len(predictions) < 2:
        raise ValueError("predictions must contain at least two hypotheses")
    fit_values = np.asarray(fit_observations, dtype=float)
    hold_values = np.asarray(holdout_observations, dtype=float)
    if fit_values.ndim != 2 or hold_values.ndim != 2 or fit_values.shape[1:] != (6,) or hold_values.shape[1:] != (6,):
        raise ValueError("fit and holdout observations must be two-dimensional six-state arrays")
    if not len(fit_values) or not len(hold_values):
        raise ValueError("fit and holdout observations must be nonempty")
    if not np.isfinite(fit_values).all() or not np.isfinite(hold_values).all():
        raise ValueError("observations must be finite")
    if (fit_times_s is None) != (holdout_times_s is None):
        raise ValueError("supply both fit and holdout times or neither")
    fit_factor = _factor(fit_covariance, fit_values.size)
    holdout_factor = _factor(holdout_covariance, hold_values.size)
    for label, times, count in (("fit", fit_times_s, len(fit_values)), ("holdout", holdout_times_s, len(hold_values))):
        if times is not None:
            array = np.asarray(times, dtype=float)
            if array.shape != (count,) or not np.all(np.isfinite(array)) or np.any(np.diff(array) <= 0.0):
                raise ValueError(f"{label}_times_s must match its arc and be increasing")
    if fit_times_s is not None and holdout_times_s is not None:
        fit_clock = np.asarray(fit_times_s, dtype=float)
        holdout_clock = np.asarray(holdout_times_s, dtype=float)
        if float(fit_clock[-1]) >= float(holdout_clock[0]):
            raise ValueError("fit and holdout epochs must be disjoint and chronological")
    if not np.isfinite(min_bic_margin) or min_bic_margin < 0.0:
        raise ValueError("min_bic_margin must be finite and nonnegative")
    if not np.isfinite(minimum_fit_tail) or not 0.0 <= minimum_fit_tail <= 1.0:
        raise ValueError("minimum_fit_tail must lie between zero and one")
    counts = {} if parameter_counts is None else dict(parameter_counts)
    rows = []
    for hypothesis_id, raw in predictions.items():
        if not isinstance(hypothesis_id, str) or not hypothesis_id.strip():
            raise ValueError("prediction IDs must be nonempty strings")
        if isinstance(raw, Mapping):
            if set(raw) - {"fit", "holdout", "parameter_count", "metadata"} or "fit" not in raw or "holdout" not in raw:
                raise ValueError("prediction mappings require fit and holdout arrays")
            fit_prediction, holdout_prediction = raw["fit"], raw["holdout"]
            parameter_count = raw.get("parameter_count", counts.get(hypothesis_id, 0))
            metadata = deepcopy(raw.get("metadata", {}))
        elif isinstance(raw, (tuple, list)) and len(raw) == 2:
            fit_prediction, holdout_prediction = raw
            parameter_count = counts.get(hypothesis_id, 0)
            metadata = {}
        else:
            raise ValueError("each prediction must provide fit and holdout arcs")
        if type(parameter_count) is not int or parameter_count < 0:
            raise ValueError("parameter_count must be a nonnegative integer")
        fit_prediction = np.asarray(fit_prediction, dtype=float)
        holdout_prediction = np.asarray(holdout_prediction, dtype=float)
        if fit_prediction.shape != fit_values.shape or holdout_prediction.shape != hold_values.shape:
            raise ValueError(f"prediction dimensions for {hypothesis_id!r} do not match the supplied arcs")
        if not np.all(np.isfinite(fit_prediction)) or not np.all(np.isfinite(holdout_prediction)):
            raise ValueError(f"prediction values for {hypothesis_id!r} must be finite")
        fit_chi2, fit_tail = _score_block(fit_prediction, fit_values, fit_factor)
        holdout_chi2, holdout_tail = _score_block(holdout_prediction, hold_values, holdout_factor)
        bic = fit_chi2 + parameter_count * np.log(max(1, fit_values.size))
        rows.append(
            dict(
                hypothesis_id=hypothesis_id,
                parameter_count=parameter_count,
                fit_chi2=fit_chi2,
                fit_upper_tail=fit_tail,
                holdout_chi2=holdout_chi2,
                holdout_upper_tail=holdout_tail,
                bic=float(bic),
                metadata=metadata,
                fit_prediction_sha256=canonical_digest(fit_prediction.tolist()),
                holdout_prediction_sha256=canonical_digest(holdout_prediction.tolist()),
            )
        )
    ranked = sorted(rows, key=lambda row: (row["bic"], row["hypothesis_id"]))
    # Both criteria apply to the fit winner. Removing a close runner-up
    # for failing adequacy must not manufacture a decisive BIC margin.
    margin = float(ranked[1]["bic"] - ranked[0]["bic"])
    selected = None
    if ranked[0]["fit_upper_tail"] < minimum_fit_tail:
        outcome = "no_supported_hypothesis"
    elif margin == 0 or margin < min_bic_margin:
        outcome = "ambiguous"
    else:
        selected = ranked[0]["hypothesis_id"]
        outcome = "resolved_within_model_set"
    holdout_ranked = sorted(rows, key=lambda row: (row["holdout_chi2"], row["hypothesis_id"]))
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "hypotheses": [str(key) for key in predictions],
        "fit_epoch_count": len(fit_values),
        "holdout_epoch_count": len(hold_values),
        "fit_times_s": None if fit_times_s is None else [float(value) for value in fit_times_s],
        "holdout_times_s": None if holdout_times_s is None else [float(value) for value in holdout_times_s],
        "fit_ranking": [row["hypothesis_id"] for row in ranked],
        "holdout_ranking": [row["hypothesis_id"] for row in holdout_ranked],
        "fit_margin_bic": margin,
        "selected_hypothesis": selected,
        "outcome": outcome,
        "ambiguous": outcome == "ambiguous",
        "unknown_required": outcome == "no_supported_hypothesis",
        "scores": rows,
        "minimum_fit_tail": minimum_fit_tail,
        "min_bic_margin": min_bic_margin,
        "intent_established": False,
        "scope": "Externally supplied predictions scored in the declared observation space. Fit ranking is sealed from holdout evidence.",
    }


def compare_hypotheses(
    times_s: Sequence[Any],
    observations: Sequence[Sequence[Any]],
    covariance: Sequence[Any],
    *,
    fit_count: int,
    hypotheses: Sequence[str] = HYPOTHESIS_IDS,
    initial_state: Sequence[Any],
    min_bic_margin: float = 6.0,
) -> dict[str, Any]:
    """Compare a finite physical library on fit and untouched holdout epochs.

    The fit winner is chosen only from the fit epochs.  Holdout scores are
    reported separately and never alter the selection.  Each family searches
    its predeclared grid, so the result records the look space explicitly.
    """

    times, values, cov = _validate_observations(times_s, observations, covariance, fit_count)
    names = tuple(validate_hypothesis(item) for item in hypotheses)
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("hypotheses must contain at least two distinct built-in alternatives")
    if not np.isfinite(min_bic_margin) or min_bic_margin < 0.0:
        raise ValueError("min_bic_margin must be finite and nonnegative")
    initial = _vector(initial_state, "initial_state", 6)
    split = 6 * fit_count
    if np.any(cov[:split, split:]):
        raise ValueError("fit and holdout covariance blocks must be independent")
    fit_factor = _factor(cov[:split, :split], split)
    winners = {}
    for name in names:
        grid = parameter_grid(name, horizon_s=float(times[-1]))
        # Count only varied quantities. The impulse varies signed Y and
        # epoch. Thrust varies positive Y and start at fixed duration.
        parameter_count = 2 if name in MANEUVER_IDS else len(grid[0])
        variants = []
        for parameters in grid:
            predicted = simulate_hypothesis(name, times, parameters, initial_state=initial)
            statistic, _ = _score_block(predicted[:fit_count], values[:fit_count], fit_factor)
            variants.append((statistic + parameter_count * np.log(split), parameters, predicted))
        # Stable grid order breaks within-family ties without looking at
        # future trajectories. Each family contributes one fixed forecast.
        _, params, prediction = min(variants, key=lambda variant: variant[0])
        winners[name] = dict(
            fit=prediction[:fit_count],
            holdout=prediction[fit_count:],
            parameter_count=parameter_count,
            metadata=dict(parameters=params, grid_size=len(grid), prediction_digest=canonical_digest(prediction.tolist())),
        )
    result = score_external_predictions(
        winners,
        fit_observations=values[:fit_count],
        fit_covariance=cov[:split, :split],
        holdout_observations=values[fit_count:],
        holdout_covariance=cov[split:, split:],
        fit_times_s=times[:fit_count],
        holdout_times_s=times[fit_count:],
        min_bic_margin=min_bic_margin,
    )
    for row in result["scores"]:
        winner = winners[row["hypothesis_id"]]
        row.update(row["metadata"])
        for label, obs in (("fit", values[:fit_count]), ("holdout", values[fit_count:])):
            errors = obs - winner[label]
            row[label + "_rms_km"] = float(np.sqrt(np.mean(errors[:, :3] ** 2)))
            row[label + "_velocity_rms_km_s"] = float(np.sqrt(np.mean(errors[:, 3:] ** 2)))
    result.update(library_sha256=library_digest(), times_s=times.tolist(), fit_count=fit_count)
    result["scope"] = "Synthetic Cartesian family comparison. Fit epochs alone determine the grid and family winners."
    return result


def synthetic_case(
    truth: str,
    *,
    seed: int = 0,
    times_s: Sequence[Any] = tuple(float(value) for value in range(0, 7_201, 600)),
    fit_count: int = 7,
    sigma_position_km: float = 5.0e-5,
    sigma_velocity_km_s: float = 5.0e-8,
) -> dict[str, Any]:
    """Create a deterministic synthetic Cartesian tracking case."""

    truth = validate_hypothesis(truth)
    times = _validate_times(times_s)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(fit_count) is not int or not 3 <= fit_count < len(times):
        raise ValueError("fit_count leaves an empty fit or holdout arc")
    position_sigma = _finite(sigma_position_km, "sigma_position_km")
    velocity_sigma = _finite(sigma_velocity_km_s, "sigma_velocity_km_s")
    if position_sigma <= 0.0 or velocity_sigma <= 0.0:
        raise ValueError("observation sigmas must be positive")
    clean = simulate_hypothesis(
        truth,
        times,
        default_parameters(truth, horizon_s=float(times[-1])),
        initial_state=_INITIAL_STATE,
    )
    rng = np.random.default_rng(seed)
    noise = np.column_stack(
        (rng.normal(0.0, position_sigma, size=(len(times), 3)), rng.normal(0.0, velocity_sigma, size=(len(times), 3)))
    )
    observations = clean + noise
    variances = np.tile([position_sigma**2] * 3 + [velocity_sigma**2] * 3, len(times))
    return {
        "schema": SCHEMA,
        "truth": truth,
        "seed": seed,
        "times_s": times.tolist(),
        "states": observations.tolist(),
        "truth_states": clean.tolist(),
        "covariance": np.diag(variances).tolist(),
        "fit_count": fit_count,
        "truth_parameters": default_parameters(truth, horizon_s=float(times[-1])),
        "observation_space": "cartesian_eci",
        "source_digest": canonical_digest(observations.tolist()),
    }


def qualify_synthetic(*, seeds: Sequence[int] = tuple(range(8)), min_bic_margin: float = 6.0) -> dict[str, Any]:
    """Run paired synthetic histories and report recovery and false alarms."""

    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("seeds must be a nonempty sequence of nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    trials = []
    for truth in HYPOTHESIS_IDS:
        for seed in seeds:
            case = synthetic_case(truth, seed=seed)
            result = compare_hypotheses(
                case["times_s"],
                case["states"],
                case["covariance"],
                fit_count=case["fit_count"],
                initial_state=_INITIAL_STATE,
                min_bic_margin=min_bic_margin,
            )
            trials.append(
                {
                    "truth": truth,
                    "seed": seed,
                    "selected": result["selected_hypothesis"],
                    "outcome": result["outcome"],
                    "ambiguous": result["ambiguous"],
                    "fit_margin_bic": result["fit_margin_bic"],
                    "holdout_winner": result["holdout_ranking"][0],
                    "result_sha256": canonical_digest(result),
                }
            )
    non_null = [row for row in trials if row["truth"] != "passive"]
    null = [row for row in trials if row["truth"] == "passive"]
    non_maneuver = [row for row in trials if row["truth"] in HYPOTHESIS_IDS[:4]]
    recovered = sum(row["selected"] == row["truth"] for row in non_null)
    false_alarms = sum(row["selected"] not in (None, "passive") for row in null)
    false_maneuver = sum(row["selected"] in MANEUVER_IDS for row in non_maneuver)
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "library_sha256": library_digest(),
        "seeds": list(seeds),
        "min_bic_margin": min_bic_margin,
        "trials": trials,
        "trial_count": len(trials),
        "non_null_recovery_rate": recovered / len(non_null) if non_null else None,
        "null_false_alarm_rate": false_alarms / len(null) if null else None,
        "null_false_alarm_count": false_alarms,
        "non_maneuver_maneuver_selection_count": false_maneuver,
        "non_maneuver_maneuver_selection_rate": false_maneuver / len(non_maneuver) if non_maneuver else None,
        "intent_established": False,
        "scope": "Paired synthetic Cartesian state histories generated and scored by OEL physics. This is a qualification control, not flight evidence.",
    }


__all__ = [
    "SCHEMA",
    "VERSION",
    "HYPOTHESIS_IDS",
    "PhysicalHypothesis",
    "hypothesis_library",
    "library_digest",
    "validate_hypothesis",
    "default_parameters",
    "parameter_grid",
    "simulate_hypothesis",
    "score_external_predictions",
    "compare_hypotheses",
    "synthetic_case",
    "qualify_synthetic",
]
