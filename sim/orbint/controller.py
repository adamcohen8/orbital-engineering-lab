"""Joint discovery uncertainty and conditional ONP forecasts for discrete controller actions."""

from collections import Counter

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from sim.dynamics.orbit.frames import eci_to_ecef
from sim.estimation.tracking_events import SCHEMA as CONTROL
from sim.estimation.tracking_events import CommandSchedule

from .behavior import GAINS, RULES, _calibrate, _features, _node
from .competition import _fields, _number
from .refinement import _parameter_root


def validate_uncertainty(options, problem):
    _fields(options, "samples seed min_adequate_weight")
    if type(options["samples"]) is not int or options["samples"] not in (256, 512, 1024, 2048, 4096, 8192):
        raise ValueError("Use a power of two from 256 to 8192 controller samples")
    if type(options["seed"]) is not int or not 0 <= options["seed"] < 2**32:
        raise ValueError("Use an unsigned 32-bit seed")
    if not 0 < _number(options["min_adequate_weight"]) <= 1:
        raise ValueError("Require a minimum adequate weight in (0,1]")
    if any(problem["acceleration_spectral_density"]):
        raise ValueError("Controller sampling requires deterministic ONP between impulses")


def _discovery(model, rows, prior, states, events, options):
    """Whiten the prior and all rows in common initial-state and impulse coordinates."""
    width = 6 + 3 * len(events)
    basis = np.eye(width)
    h = basis[:6].copy()
    try:
        design = [np.linalg.solve(np.linalg.cholesky(prior), h)]
    except np.linalg.LinAlgError as exc:
        raise ValueError("Controller sampling requires a positive definite state prior") from exc
    maps = []
    for i, row in enumerate(rows):
        t = row["time_s"]
        if i:
            start = rows[i - 1]["time_s"]
            h = model.predict(states[i - 1], start, t - start)[1] @ h
        before = h.copy()
        if t in events:
            j = 6 + 3 * events[t]
            h[3:] += basis[j : j + 3]
        maps.append((before, h))
        design.append(np.linalg.solve(np.linalg.cholesky(row["covariance"]), h))
    root = _parameter_root(np.vstack(design))
    # A single draw identifies the initial state, all past impulses, and
    # one quantization percentile shared by both future decisions.
    u = qmc.Sobol(width + 1, seed=options["seed"]).random_base2(options["samples"].bit_length() - 1)
    draws = ndtri(np.clip(u[:, :-1], 1e-14, 1 - 1e-14)) @ root.T
    return maps, draws, u[:, -1]


def _crossing(model, epoch, x, start, node, transform):
    """Linearize the implicit ascending crossing z=0 and Earth rotation at that time."""
    t = node["time_s"]
    state, phi, _ = model.predict(x, start, t - start)
    if abs(state[5]) < 1e-6:
        raise ValueError("Ill-conditioned ascending crossing")
    r, v = state[:3], state[3:]
    a, b, _ = eci_to_ecef(r, t, epoch)
    # Express displacement in Earth-fixed axes, including the time shift.
    gradient = np.degrees(np.array([-b, a, 0.0]) / (a * a + b * b))
    direct = gradient @ np.column_stack([eci_to_ecef(axis, t, epoch) for axis in np.eye(3)])
    rotation = gradient @ (eci_to_ecef(r, t + 0.5, epoch) - eci_to_ecef(r, t - 0.5, epoch))
    direct[2] -= (direct @ v + rotation) / v[2]
    return direct @ phi[:3] @ transform


def _feature_draws(x, deviations, node, index, spec, reference, west_error):
    base = _features(x, node, index, spec, reference)
    result = {"ground_track": base["ground_track"] + west_error}
    if np.any(np.abs(result["ground_track"]) >= 180):
        raise ValueError("Ground-track uncertainty spans the wrap boundary")
    # Centered local differences of OEL's element conversion. Keep the
    # discontinuous actuator itself outside the linearization.
    grads = {"period": [], "altitude": []}
    for offset in np.diag([1e-5] * 3 + [1e-8] * 3):
        plus, minus = (_features(x + d, node, index, spec, reference) for d in (offset, -offset))
        for key in grads:
            grads[key].append((plus[key] - minus[key]) / (2 * np.linalg.norm(offset)))
    for key, g in grads.items():
        result[key] = base[key] + deviations @ np.asarray(g)
    return result


def _training(model, epoch, states, rows, maps, draws, events, history, spec):
    nodes = []
    features = []
    pulses = []
    by_time = {h["at_s"]: h for h in history}
    for i in range(1, len(rows)):
        t = rows[i]["time_s"]
        if states[i - 1, 2] < 0 <= states[i, 2]:
            start = rows[i - 1]["time_s"]
            node = _node(model, epoch, states[i - 1], start, t)
            g = _crossing(model, epoch, states[i - 1], start, node, maps[i - 1][1])
            nodes.append((node, g))
        if t not in by_time:
            continue
        x = states[i].copy()
        dv = np.zeros((len(draws), 3))
        if t in events:
            j, event = events[t]
            x[3:] -= event
            dv = draws[:, 6 + 3 * j : 9 + 3 * j] + event
        pulses.append(_quantize(1000 * (dv @ (x[3:] / np.linalg.norm(x[3:]))), spec))
        features.append(
            _feature_draws(
                x,
                draws @ maps[i][0].T,
                nodes[-1][0],
                len(nodes) - 1,
                spec,
                nodes[0][0]["longitude_deg"],
                draws @ (nodes[0][1] - nodes[-1][1]),
            )
        )
    return nodes, features, np.array(pulses)


def _quantize(request, spec):
    return np.rint(np.clip(request / spec["pulse_m_s"], 0, spec["max_pulses"])).astype(int)


def _triggers(rule, features, pulses, percentile, spec):
    width = spec["pulse_m_s"] / spec[GAINS[rule]]
    centers = np.array([f[rule] for f in features]) + pulses * width
    low = np.max(np.where(pulses > 0, centers - width / 2, -np.inf), axis=0)
    high = np.min(np.where(pulses < spec["max_pulses"], centers + width / 2, np.inf), axis=0)
    if not np.all(np.isfinite([low, high])):
        raise ValueError("Controller samples include unbounded triggers")
    trigger = np.where(high >= low, low + percentile * (high - low), (low + high) / 2)
    return trigger, dict(
        compatible_fraction=float(np.mean(high >= low)),
        trigger_p05_p50_p95=np.quantile(trigger, [0.05, 0.5, 0.95]).tolist(),
    )


def _apply(x, transform, t, n, spec):
    x = x.copy()
    transform = transform.copy()
    if n:
        speed = np.linalg.norm(x[3:])
        axis = x[3:] / speed
        dv = n * spec["pulse_m_s"] / 1000
        cmd = dict(id="forecast", origin="inferred", time_s=t, delta_v_eci_km_s=(axis * dv).tolist())
        CommandSchedule(dict(schema=CONTROL, commands=[cmd]), ()).jump(x, t, 1)
        transform[3:] += (dv / speed) * (np.eye(3) - np.outer(axis, axis)) @ transform[3:]
    return x, transform


def _advance(model, epoch, start, stop, initial, measurements, track):
    x, h, nodes, obs = initial
    nodes, obs = list(nodes), list(obs)
    t = start
    while t < stop:
        end = min(t + 600, stop, *[u for u in measurements if u > t])
        y, phi, _ = model.predict(x, t, end - t)
        if track and x[2] < 0 <= y[2]:
            node = _node(model, epoch, x, t, end)
            nodes.append((node, _crossing(model, epoch, x, t, node, h)))
        x, h, t = y, phi @ h, end
        if end in measurements:
            obs.append((x, h))
    return x, h, nodes, obs


def _component(path, obs, errors, count):
    # Conditional moment matching inside ONE discrete command path. The
    # state and historical impulses are already represented by these draws.
    # Only observation noise is added at scoring time.
    mean = errors.mean(axis=0)
    _, s, vt = np.linalg.svd(errors - mean, full_matrices=False)
    root = (vt.T * s) / np.sqrt(len(errors))
    return dict(
        pulses=list(path),
        weight=len(errors) / count,
        predictions=[(x + h @ mean).tolist() for x, h in obs],
        state_root=(np.vstack([h for _, h in obs]) @ root).tolist(),
    )


def _distribution(paths, count, at, spec):
    decisions = []
    for j, t in enumerate(at):
        masses = Counter(int(n) for n in paths[:, j])
        decisions.append(
            dict(
                at_s=t,
                alternatives=[
                    dict(pulses=n, delta_v_m_s=n * spec["pulse_m_s"], weight=m / count)
                    for n, m in sorted(masses.items())
                ],
            )
        )
    return decisions


def forecast(problem, model, rows, states, fitted, history, times, spec):
    options = spec["uncertainty"]
    epoch = problem["epoch_jd_utc"]
    events = {e["at_s"]: (j, np.asarray(e["delta_v_km_s"])) for j, e in enumerate(fitted["variant"]["events"])}
    maps, draws, u = _discovery(
        model, rows, problem["initial_covariance"], states, {t: j for t, (j, _) in events.items()}, options
    )
    nodes, features, pulses = _training(model, epoch, states, rows, maps, draws, events, history, spec)
    errors = draws @ maps[-1][1].T
    step = spec["opportunity_s"]
    start = rows[-1]["time_s"]
    first = (start // step + 1) * step
    second = first + step
    initial = (states[-1], np.eye(6), [], [])
    before = _advance(model, epoch, start, first, initial, times, True)
    reference = nodes[0][0]["longitude_deg"]

    def read(arc):
        x, h, new, _ = arc
        if new:
            node, g = new[-1]
            west = draws @ nodes[0][1] - errors @ g
        else:
            node, g = nodes[-1]
            west = draws @ (nodes[0][1] - g)
        return _feature_draws(x, errors @ h.T, node, len(nodes) + len(new) - 1, spec, reference, west)

    def jump(arc, t, n):
        x, h, new, obs = arc
        y, f = _apply(x, h, t, n, spec)
        obs = list(obs)
        if t in times:
            obs[-1] = (y, f)
        return y, f, new, obs

    ahead = read(before)
    middle = {}
    complete = {}
    forecasts = []
    for rule in RULES:
        calibration = _calibrate(rule, history, spec)
        if rule in GAINS:
            triggers, stats = _triggers(rule, features, pulses, u, spec)
            calibration.update(stats)
        else:
            triggers = None

        def decide(t, values, rule=rule, triggers=triggers, calibration=calibration):
            if rule in GAINS:
                return _quantize((triggers - values[rule]) * spec[GAINS[rule]], spec)
            if rule == "fixed_schedule" and (t - calibration["phase_s"]) % calibration["interval_s"] == 0:
                return np.rint(pulses[[i for i, h in enumerate(history) if h["pulses"]]].mean(axis=0)).astype(int)
            return np.zeros(len(u), dtype=int)

        a = decide(first, ahead)
        b = np.zeros_like(a)
        for n in sorted(set(a.tolist())):
            if n not in middle:
                if len(middle) >= 64:
                    raise ValueError("Controller spread exceeds 64 first actions")
                arc = _advance(model, epoch, first, second, jump(before, first, n), times, True)
                middle[n] = arc, read(arc)
            b[a == n] = decide(second, middle[n][1])[a == n]
        paths = np.column_stack((a, b))
        components = []
        for n, m in sorted(set(zip(a.tolist(), b.tolist(), strict=True))):
            if (n, m) not in complete:
                if len(complete) >= 256:
                    raise ValueError("Controller spread exceeds 256 action paths")
                arc = jump(middle[n][0], second, m)
                complete[n, m] = _advance(model, epoch, second, times[-1], arc, times, False)[3]
            components.append(_component((n, m), complete[n, m], errors[(a == n) & (b == m)], len(u)))
        variant = dict(
            kind=rule, calibration=calibration, decisions=_distribution(paths, len(u), (first, second), spec)
        )
        forecasts.append(
            dict(
                ids=[rule],
                variant=variant,
                components=components,
                fit_log_score=fitted["fit_log_score"],
                dynamics_sha256=fitted["dynamics_sha256"],
            )
        )
    return forecasts
