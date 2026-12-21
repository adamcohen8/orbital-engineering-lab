"""Fit bounded stationkeeping rules to discovery only, then freeze two Cartesian arcs."""

from copy import deepcopy

import numpy as np
from scipy.optimize import brentq

from sim.dynamics.orbit.frames import eci_to_ecef
from sim.estimation.tracking_events import SCHEMA as CONTROL
from sim.estimation.tracking_events import CommandSchedule
from sim.orbital_calculator.core import EARTH_RADIUS_KM, rv_to_robust_elements
from sim.pro_tracking_od.continuous import validate_problem

from .competition import _fields, _number
from .delivery import _seal
from .prediction import fit_variant

GAINS = {
    "altitude": "altitude_gain_m_s_per_km",
    "period": "period_gain_m_s_per_s",
    "ground_track": "ground_track_gain_m_s_per_deg",
}
RULES = (*GAINS, "fixed_schedule", "passive_drift")


def validate_rules(plan, data, *, multiple=False):
    spec = plan["behavior"]
    fields = "opportunity_s pulse_m_s max_pulses altitude repeat_days repeat_revolutions " + " ".join(GAINS.values())
    if isinstance(spec, dict) and "uncertainty" in spec:
        from .controller import validate_uncertainty

        validate_uncertainty(spec["uncertainty"], data["problem"])
        fields += " uncertainty"
    _fields(spec, fields)
    if plan.get("sequence", {}).get("max_events", 0) < 3 or "impulse_refinement" in plan:
        raise ValueError("Behavior requires grid discovery with at least three possible corrections")
    for key in ("opportunity_s", "max_pulses", "repeat_days", "repeat_revolutions"):
        if type(spec[key]) is not int or not 1 <= spec[key] <= 100000:
            raise ValueError("Expected positive bounded integer rule settings")
    if not 0 < _number(spec["pulse_m_s"]) * spec["max_pulses"] <= 1 or any(
        not 0 < _number(spec[k]) <= 1e6 for k in GAINS.values()
    ):
        raise ValueError("Use positive gains and a pulse budget up to 1 m/s per opportunity")
    if spec["altitude"] not in ("perigee", "mean") or spec["repeat_days"] >= spec["repeat_revolutions"]:
        raise ValueError("Use perigee or mean altitude and a low Earth repeat grid")
    step = spec["opportunity_s"]
    # Forecast decisions and the subsequent covariance replay must share
    # the ONP integration grid, including intermediate sample boundaries.
    dt = data["problem"]["step_s"]
    grid = [step, 600, data["cutoff_s"], *plan["selection_s"], *plan["confirmation_s"]]
    if any(abs(t / dt - round(t / dt)) > 1e-8 for t in grid):
        raise ValueError("Align controller and forecast epochs to the ONP step")
    first = (data["cutoff_s"] // step + 1) * step
    if multiple:
        if first >= plan["selection_s"][-1] or step < 600:
            raise ValueError("Need an opportunity and later samples in selection, with at least 600 s between actions")
        return
    for window in (plan["selection_s"], plan["confirmation_s"]):
        if (
            not isinstance(window, list)
            or not window
            or not _number(window[0]) <= first < _number(window[-1]) < first + step
        ):
            raise ValueError("Each window must cover one successive opportunity and a later measurement")
        first += step


def _node(model, epoch, state, t, end):
    """Locate an ascending equator crossing on a short ONP arc, before any endpoint pulse."""

    def at(s):
        return model.propagate_mean(state, t, s - t)

    crossing = brentq(lambda s: at(s)[2], t, end)
    x, y, _ = eci_to_ecef(at(crossing)[:3], crossing, epoch)
    return dict(time_s=crossing, longitude_deg=float(np.degrees(np.arctan2(y, x))))


def _orbit_features(state, spec):
    elements = rv_to_robust_elements(*state)
    if elements.period_s is None or not 4000 <= elements.period_s <= 8000 or not 0.1 < elements.inclination_deg < 179.9:
        raise ValueError("Behavior requires an inclined low Earth orbit")
    height = (
        elements.perigee_altitude_km if spec["altitude"] == "perigee" else elements.semi_major_axis_km - EARTH_RADIUS_KM
    )
    return dict(altitude=float(height), period=float(elements.period_s))


def _features(state, node, index, spec, reference):
    features = _orbit_features(state, spec)
    nominal = reference - index * 360 * spec["repeat_days"] / spec["repeat_revolutions"]
    # Eastward drift calls for an increase in period. Reverse its sign so
    # all three controllers apply positive thrust below their threshold.
    west = (nominal - node["longitude_deg"] + 180) % 360 - 180
    return dict(**features, ground_track=west)


def _pulses(request, spec):
    return round(min(spec["max_pulses"], max(0.0, request / spec["pulse_m_s"])))


def _calibrate(rule, history, spec):
    active = [h for h in history if h["pulses"]]
    if rule == "passive_drift":
        return {}
    if rule == "fixed_schedule":
        spacing = round((active[-1]["at_s"] - active[0]["at_s"]) / ((len(active) - 1) * spec["opportunity_s"]))
        return dict(
            interval_s=spacing * spec["opportunity_s"],
            phase_s=active[-1]["at_s"],
            pulses=round(sum(h["pulses"] for h in active) / len(active)),
        )
    # Invert rounding. A coast or saturation gives only a one-sided bound.
    # Minimize the largest violation if no single threshold fits all observations.
    width = spec["pulse_m_s"] / spec[GAINS[rule]]
    centers = [(h["features"][rule] + h["pulses"] * width, h["pulses"]) for h in history]
    low = max(c - width / 2 for c, n in centers if n)
    high = min(c + width / 2 for c, n in centers if n < spec["max_pulses"])
    return dict(
        trigger=(low + high) / 2,
        compatible_interval=[low, high] if low <= high else None,
        gain=spec[GAINS[rule]],
        unit={"period": "s", "altitude": "km", "ground_track": "deg west"}[rule],
    )


def _decide(rule, calibration, t, features, spec):
    if rule == "passive_drift":
        return 0
    if rule == "fixed_schedule":
        return calibration["pulses"] if (t - calibration["phase_s"]) % calibration["interval_s"] == 0 else 0
    return _pulses((calibration["trigger"] - features[rule]) * calibration["gain"], spec)


def _training_history(problem, spec, fitted, times):
    rows, _, model, _, _ = validate_problem(problem)
    epoch = problem["epoch_jd_utc"]
    step = spec["opportunity_s"]
    history = []
    events = {e["at_s"]: np.asarray(e["delta_v_km_s"]) * 1000 for e in fitted["variant"]["events"]}
    if any(t % step for t in events):
        return None, "off_grid_history"
    for previous, row in zip(rows, rows[1:]):
        t, end = previous["time_s"], row["time_s"]
        if end - t > 900 or (t // step + 1) * step < end:
            return None, "sparse_coverage"
    states = np.asarray(fit_variant(problem, fitted["variant"], times, smooth=True)["history_states"])
    nodes = []
    for i, row in enumerate(rows[1:], 1):
        t, end = rows[i - 1]["time_s"], row["time_s"]
        if states[i - 1, 2] < 0 <= states[i, 2]:
            nodes.append(_node(model, epoch, states[i - 1], t, end))
        if end % step:
            continue
        if not nodes:
            return None, "missing_crossing"
        state = states[i].copy()
        change = events.get(end, np.zeros(3))
        state[3:] -= change / 1000
        direction = state[3:] / np.linalg.norm(state[3:])
        n = _pulses(float(change @ direction), spec)
        if end in events and (not n or np.linalg.norm(change - n * spec["pulse_m_s"] * direction) > spec["pulse_m_s"]):
            return None, "incompatible_actuator"
        features = _features(state, nodes[-1], len(nodes) - 1, spec, nodes[0]["longitude_deg"])
        history.append(dict(at_s=end, pulses=n, features=features, node=nodes[-1]))
    if not any(0 < h["pulses"] < spec["max_pulses"] for h in history):
        return None, "unbounded_trigger"
    return (rows, model, states, history, nodes), "issued"


def _replay(problem, spec, fitted, times):
    training, status = _training_history(problem, spec, fitted, times)
    if training is None:
        return None, status
    rows, model, states, history, nodes = training
    epoch = problem["epoch_jd_utc"]
    step = spec["opportunity_s"]
    if "uncertainty" in spec:
        from .controller import forecast

        return (history, forecast(problem, model, rows, states, fitted, history, times, spec)), "issued"
    forecasts = []
    for rule in RULES:
        calibration = _calibrate(rule, history, spec)
        calibration["history_pulse_errors"] = (
            []
            if rule == "passive_drift"
            else [_decide(rule, calibration, h["at_s"], h["features"], spec) - h["pulses"] for h in history]
        )
        state, t = states[-1].copy(), rows[-1]["time_s"]
        crossings = nodes.copy()
        future, decisions = [], []
        while t < times[-1]:
            end = min(t + 600, (t // step + 1) * step, times[-1])
            x = model.propagate_mean(state, t, end - t)
            if state[2] < 0 <= x[2]:
                crossings.append(_node(model, epoch, state, t, end))
            state, t = x, end
            if t % step:
                continue
            features = _features(state, crossings[-1], len(crossings) - 1, spec, crossings[0]["longitude_deg"])
            pulses = _decide(rule, calibration, t, features, spec)
            magnitude = pulses * spec["pulse_m_s"]
            decisions.append(dict(at_s=t, delta_v_m_s=magnitude, pulses=pulses, features=features, node=crossings[-1]))
            if pulses:
                delta = (state[3:] / np.linalg.norm(state[3:]) * magnitude / 1000).tolist()
                future.append(dict(at_s=t, delta_v_km_s=delta))
                command = dict(id="forecast", time_s=t, delta_v_eci_km_s=delta, origin="inferred")
                CommandSchedule(dict(schema=CONTROL, commands=[command]), ()).jump(state, t, 1)
        fit = fit_variant(problem, fitted["variant"], times, future=future)
        if not np.allclose(state, fit["predictions"][-1], rtol=1e-11, atol=1e-10):
            raise ValueError("Controller and frozen ONP replay disagree")
        fit["variant"] = dict(kind=rule, calibration=calibration, decisions=decisions, events=future)
        forecasts.append(dict(ids=[rule], **fit))
    return (history, forecasts), "issued"


def issue_rules(problem, issued, spec):
    frozen = deepcopy(issued["data"])
    pattern = frozen.pop("pattern")
    design = frozen["design"]
    status = pattern["status"]
    result = None
    if pattern.get("history_supported") and status not in ("weak_event", "too_few_intervals"):
        if frozen["fit_end_s"] != frozen["cutoff_s"]:
            status = "sparse_coverage"
        else:
            fitted = next(f for f in frozen["forecasts"] if f["ids"] == ["sequence"])
            result, status = _replay(problem, spec, fitted, design["times_s"])
    frozen["history_search"] = dict(
        pattern=pattern,
        design=deepcopy(design),
        trials=[dict(ids=f["ids"], trials=f["trials"]) for f in frozen["forecasts"]],
    )
    history, forecasts = result or ([], [])
    frozen["behavior"] = dict(
        status=status,
        settings=deepcopy(spec),
        history=history,
        scope="Prograde pulses at declared opportunities. Conditional on the fitted history and fixed controller forecasts. No telemetry or operator intent.",
    )
    if "uncertainty" in spec:
        frozen["behavior"]["scope"] = (
            "Joint discovery draws and quantized feedback. Fixed opportunity grid and gains. Weights describe forecasts only. No operator intent."
        )
    design["hypotheses"] = [dict(id=f["ids"][0], variants=[f["variant"]]) for f in forecasts]
    frozen["forecasts"] = forecasts
    return _seal(frozen)
