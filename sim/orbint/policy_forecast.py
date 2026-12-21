"""Forecast each declared rule from one frozen discovery fit."""

from dataclasses import asdict
from itertools import combinations

import numpy as np

from sim.pro_tracking_od.continuous import validate_problem

from .behavior import _node, _training_history
from .policy_actions import PolicyFailure, _consumption, _direction, apply_command, calibrate, decide
from .policy_navigation import Onboard
from .prediction import fit_variant


def training(problem, base, times, spec):
    """A missing maneuver history cannot supply a schedule or feedback threshold."""
    rows, _, dynamics, _, _ = validate_problem(problem)
    cutoff = base["cutoff_s"]
    if rows[-1]["time_s"] != cutoff:
        raise PolicyFailure("sparse_coverage")
    pattern = base["pattern"]
    repeated = pattern.get("history_supported") and pattern["status"] not in ("weak_event", "too_few_intervals")
    source = "sequence" if repeated else "passive"
    fitted = next((f for f in base["forecasts"] if f["ids"] == [source]), None)
    if not fitted or "error" in fitted:
        raise PolicyFailure("discovery_failed")
    history, nodes = [], []
    if repeated:
        trained, status = _training_history(problem, spec, fitted, times)
        if trained is None:
            raise PolicyFailure(status)
        _, _, _, history, nodes = trained
    return dict(fitted=fitted, history=history, nodes=nodes, dynamics=dynamics, cutoff=cutoff)


def _commands(policy, problem, context, spec, times, calibration):
    epoch = problem["epoch_jd_utc"]
    state = np.asarray(context["fitted"]["filtered_state"], float).copy()
    start = context["cutoff"]
    nodes = list(context["nodes"])
    step = spec["opportunity_s"]
    nav = Onboard(policy["navigation"], problem) if policy["navigation"] else None
    ticks = set(range(int(start // step + 1) * step, int(times[-1]) + 1, step))
    clock = {start, *ticks, *times}
    if nav:
        cadence = nav.config["cadence_s"]
        clock.update(range(int(-(-start // cadence)) * cadence, int(times[-1]) + 1, cadence))
    decisions, events = [], []
    t = start
    previous = None
    used = 0.0
    for end in sorted(clock):
        if end > t:
            state = context["dynamics"].propagate_mean(state, t, end - t)
        t = end
        belief = None
        if nav:
            nav.acquire(state, t)
            belief = nav.estimate(t)
            if policy["mechanism"] == "ground_track" and belief.state is not None:
                if previous is None and belief.estimate_s - start > 900:
                    raise PolicyFailure("missing_crossing_coverage")
                if previous and belief.estimate_s > previous.estimate_s:
                    if belief.estimate_s - previous.estimate_s > 900:
                        raise PolicyFailure("missing_crossing_coverage")
                    if previous.state[2] < 0 <= belief.state[2]:
                        nodes.append(
                            _node(
                                nav.dynamics, epoch, np.asarray(previous.state), previous.estimate_s, belief.estimate_s
                            )
                        )
                previous = belief
        if end not in ticks:
            continue
        n, delta, detail = decide(
            policy,
            calibration,
            spec,
            t=t,
            belief=belief,
            nodes=nodes,
            epoch=epoch,
            opportunity=len(decisions),
            used=used,
            executed=bool(events),
        )
        fuel = _consumption(policy["vehicle"], used, n, spec["pulse_m_s"])
        if fuel is None:
            raise PolicyFailure("resource_limit")
        used += fuel
        if n:
            if delta is None:
                # The open-loop schedule requests a scalar prograde impulse.
                # Its ideal actuator resolves that direction, after the decision.
                delta = (_direction(state) * n * spec["pulse_m_s"] / 1000).tolist()
            events.append(dict(at_s=t, delta_v_km_s=delta))
            apply_command(state, t, delta)
        decisions.append(
            dict(
                at_s=t,
                execution_s=t if n else None,
                pulses=n,
                delta_v_m_s=n * spec["pulse_m_s"],
                belief=asdict(belief) if nav else None,
                propellant_used_kg=used if policy["vehicle"] else None,
                **detail,
            )
        )
    return decisions, events, state


def forecast(policy, problem, context, spec, times, cache):
    kind = policy["mechanism"]
    params = policy["parameters"]
    fitted = context["fitted"]
    calibration = calibrate(policy, context["history"], spec)
    decisions, events = [], []
    final = None
    density = None
    if kind == "density_change":
        simulator = problem["scenario"]["simulator"]
        if not simulator["dynamics"]["orbit"].get("drag") or "density_kg_m3" not in simulator["environment"]:
            raise PolicyFailure("missing_density_model")
        density = params["factor"]
    elif policy["claim_level"] != "control":
        decisions, events, final = _commands(policy, problem, context, spec, times, calibration)
    key = (density, tuple((e["at_s"], tuple(e["delta_v_km_s"])) for e in events))
    if key not in cache:
        cache[key] = (
            fit_variant(problem, fitted["variant"], times, future=events, forecast_density=density)
            if events or density
            else fitted
        )
    fit = cache[key]
    if final is not None and not np.allclose(final, fit["predictions"][-1], rtol=1.0e-11, atol=1.0e-10):
        raise PolicyFailure("controller_replay_mismatch")
    if fit["filtered_state"] != fitted["filtered_state"] or fit["filtered_covariance"] != fitted["filtered_covariance"]:
        raise PolicyFailure("discovery_changed")
    predictions = np.asarray(fit["predictions"])
    if "offset_km_km_s" in params:
        predictions = predictions + params["offset_km_km_s"]
    return dict(
        ids=[policy["id"]],
        variant=dict(kind=kind, calibration=calibration, decisions=decisions, events=events),
        predictions=predictions.tolist(),
        joint_covariance=fit["joint_covariance"],
        fit_log_score=fit["fit_log_score"],
        dynamics_sha256=fit["dynamics_sha256"],
    )


def discrimination(forecasts, times):
    """Report pairwise resolution under the declared measurement errors, without inventing independent epochs."""
    pairs = []
    for a, b in combinations(forecasts, 2):
        difference = (np.asarray(a["predictions"]) - b["predictions"]).ravel()
        covariance = np.asarray(a["joint_covariance"]) + np.asarray(b["joint_covariance"])
        squared = float(difference @ np.linalg.solve(covariance, difference))

        distinct = []
        for i, t in enumerate(times):
            block = slice(i * 6, i * 6 + 6)
            v = difference[block]
            if v @ np.linalg.solve(covariance[block, block], v) > 1.0:
                distinct.append(t)
        same = a["predictions"] == b["predictions"] and a["joint_covariance"] == b["joint_covariance"]
        pairs.append(
            dict(
                ids=[a["ids"][0], b["ids"][0]],
                joint_distance_sigma=float(np.sqrt(max(0.0, squared))),
                identical=same,
                distinct_epochs_s=distinct,
                fraction=len(distinct) / len(times),
            )
        )
    return pairs
