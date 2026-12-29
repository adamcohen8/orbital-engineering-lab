"""Separate launch propagation, guidance sampling and recovery on a fixed circular reference."""

import argparse
import math
from pathlib import Path

import numpy as np

from sim.analysis.confidence_evidence import read_object
from sim.analysis.engineering_margins import evaluate_margin_matrix
from sim.analysis.study_lifecycle import _canonical_bytes, _semantic_sha256
from sim.dynamics.orbit.elements import coe_to_rv_eci, rv_to_coe_eci
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM
from sim.execution.confidence_campaign import file_digest
from sim.execution.confidence_phases import phase
from sim.orbital_calculator import apogee_perigee_from_elements, rv_to_robust_elements
from sim.utils.frames import eci_relative_to_ric_rect

from . import launch_guidance, mission_audit
from . import mission_cases as cases
from .mission import LIMITS, SEED, source

ALTITUDE_KM = 350.0
MIN_PERIGEE_KM = 300.0
SCALES = (mission_audit.NOMINAL, *mission_audit.WITNESSES)
STEPS = mission_audit.LAUNCH_STEPS
PERIGEE = "payload_perigee_altitude_km"
PAD_HOLD_S = 10.0


def reference():
    # Prescribed Earth-centered inertial geometry at scenario start. With zero
    # eccentricity and zero argument of periapsis, the last angle is u.
    r, v = coe_to_rv_eci(
        a_km=EARTH_RADIUS_KM + ALTITUDE_KM,
        ecc=0.0,
        inc_deg=28.33,
        raan_deg=20.82,
        argp_deg=0.0,
        true_anomaly_deg=71.0,
    )
    return dict(position_eci_km=r.tolist(), velocity_eci_km_s=v.tolist())


class DelayedLaunch:
    """The reference propagates throughout the delay before liftoff."""

    def __init__(self, delay_s=PAD_HOLD_S):
        self.delay_s = delay_s

    def update(self, *, t_s, **kwargs):
        return {"launch_authorized": t_s >= self.delay_s}


def _delay(hold, delay_s, step):
    if delay_s is None:
        delay_s = PAD_HOLD_S if hold else 0.0
    elif hold:
        raise ValueError("Select one launch delay")
    if isinstance(delay_s, bool) or not math.isfinite(delay_s) or delay_s < 0 or round(delay_s / step) * step != delay_s:
        raise ValueError("Expected a nonnegative delay on the launch grid")
    return delay_s


def launch(scale, step, period, *, guided=True, hold=False, delay_s=None):
    delay = _delay(hold, delay_s, step)
    data = cases.launch(scale, step=step, reference=reference())
    if delay:
        execution = dict(
            kind="python", module="examples.engineering_confidence.launch_resolution", class_name="DelayedLaunch"
        )
        if delay_s is not None:
            execution["params"] = dict(delay_s=delay)
        data["objects"]["rocket"]["mission_execution"] = execution
    if guided:
        rocket = data["objects"]["rocket"]
        rocket["base_guidance"] = dict(
            kind="python",
            module=launch_guidance.__name__,
            class_name="EnergyPerigeeGuidance",
            params=dict(
                period_s=period,
                minimum_perigee_km=MIN_PERIGEE_KM,
                deploy_dv_body_m_s=data["objects"]["payload"]["initial_state"]["deploy_dv_body_m_s"].copy(),
            ),
        )
    # Sample the pitch law. The existing pressure limiter and steering
    # remain outside the hold and can respond on each propagation step.
    data["objects"]["rocket"]["guidance_modifiers"].insert(
        0, dict(kind="python", module="sim.rocket.guidance", class_name="SampledGuidance", params=dict(period_s=period))
    )
    return data


def verify_attitude_updates(producer, period, *, hold=False, delay_s=None):
    """Check applied attitude changes for this continuously turning, ideal-attitude study."""
    cfg = producer.config["simulator"]
    dt = cfg["dt_s"]
    count = round(cfg["duration_s"] / dt)
    stride = round(period / dt)
    if stride < 1 or stride * dt != period:
        raise ValueError("Invalid guidance grid")
    start_time = _delay(hold, delay_s, dt)
    first = round(start_time / dt)
    powered = producer.rows(
        "SELECT time_s FROM rocket_metrics WHERE object_id='rocket' AND metric_name='throttle_cmd' "
        "AND value>0 ORDER BY time_s LIMIT 1"
    )
    if first * dt != start_time or not powered or powered[0]["time_s"] != start_time:
        raise ValueError("Unexpected launch time")
    previous = None
    changes = 0
    for start in range(0, count + 1, 1000):
        stop = min(start + 1000, count + 1)
        rows = producer.rows(
            "SELECT sample_index,time_s,quat_w,quat_x,quat_y,quat_z FROM object_state "
            f"WHERE object_id='rocket' AND sample_index >= {start} AND sample_index < {stop} ORDER BY sample_index"
        )
        if len(rows) != stop - start:
            raise ValueError("Incomplete rocket history")
        for i, row in enumerate(rows, start):
            q = tuple(row["quat_" + axis] for axis in "wxyz")
            if (row["sample_index"], row["time_s"]) != (i, i * dt) or not math.isclose(math.hypot(*q), 1.0):
                raise ValueError("Invalid rocket attitude sample")
            if previous is not None and i > first:
                # q and -q represent the same orientation. Interval commands
                # at k*dt first appear in the state at (k+1)*dt.
                changed = min(math.dist(previous, q), math.dist(previous, [-x for x in q])) > 1e-12
                if changed != ((i - 1 - first) % stride == 0):
                    raise ValueError(f"Unexpected applied attitude cadence at sample {i}")
                changes += changed
            previous = q
    return changes


def design():
    # A shared corner connects the two sweeps. Repeat recovery only from
    # the finest propagation with the original 2 s guidance clock.
    launches = [(step, STEPS[0]) for step in STEPS] + [(STEPS[-1], period) for period in STEPS[1:]]
    grid = []
    for scale in SCALES:
        for step, period in launches:
            recoveries = [(1.0, LIMITS[0])]
            if step == STEPS[-1] and period == STEPS[0]:
                recoveries.extend([(0.5, LIMITS[0]), (0.25, LIMITS[0]), (1.0, LIMITS[1])])
            for recovery_step, limit in recoveries:
                grid.append(
                    dict(
                        scale=scale,
                        launch_step_s=step,
                        guidance_period_s=period,
                        recovery_step_s=recovery_step,
                        acceleration_m_s2=limit,
                    )
                )
    return grid


def requirements():
    return cases.requirements() + [
        dict(id=PERIGEE, metric=PERIGEE, operator="greater_than_or_equal", units="km", limit=MIN_PERIGEE_KM)
    ]


def assess(evidence, diagnostics):
    values = {r["metric"]: evidence.get(r["metric"]) for r in cases.requirements()}
    if values["deployed"] and evidence["delivery"].get("scored", True):
        state = evidence["states"]["payload"]["state"]["values"]
        coe = rv_to_coe_eci(state[:3], state[3:])
        if not 0 <= coe.ecc < 1:
            raise ValueError("Expected a bound delivery in the launch audit")
        altitude = apogee_perigee_from_elements(coe.a_km, coe.ecc).perigee_altitude_km
        if not math.isclose(altitude, diagnostics[PERIGEE], abs_tol=1e-8, rel_tol=0):
            raise ValueError("Perigee disagrees with the exported payload state")
        values[PERIGEE] = altitude
    matrix = evaluate_margin_matrix(requirements(), cases.evidence(requirements(), values, {}))
    # Like the mission assessment, keep a known failure decisive when
    # downstream quantities cannot be observed (e.g. no deployment).
    status = matrix["status"]
    if status != "error" and matrix["status_counts"].get("violated"):
        status = "violated"
    return dict(metrics=values, margins=matrix, status=status)


def assessment(producer, evidence, changes):
    diagnostics = mission_audit._diagnostics(producer, evidence)
    energy = None
    diagnostics["delivery_error_ric_km"] = None
    if evidence["deployed"]:
        state = evidence["states"]["payload"]["state"]["values"]
        energy = rv_to_robust_elements(*state).specific_energy_km2_s2
        if evidence["delivery"].get("scored", True):
            target = evidence["states"]["target"]["state"]["values"]
            offset = producer.config["analysis"]["orbital_delivery"]["target"]["state"]
            relative = eci_relative_to_ric_rect(np.asarray(state), np.asarray(target))
            diagnostics["delivery_error_ric_km"] = (relative[:3] - offset[:3]).tolist()
    diagnostics["specific_energy_km2_s2"] = energy
    diagnostics["energy_error_km2_s2"] = None if energy is None else energy - launch_guidance.circular_energy(ALTITUDE_KM)
    return dict(
        **assess(evidence, diagnostics),
        attitude_updates=changes,
        separation_s=evidence["delivery"].get("delivery_time_s"),
        diagnostics=diagnostics,
        evidence_sha256=_semantic_sha256(evidence),
    )


def audit(root, *, run, guided=True, hold=False):
    root = Path(root).resolve()
    plan = dict(
        source=source("boundary"),
        pad_hold_s=PAD_HOLD_S if hold else 0.0,
        guidance="energy_perigee" if guided else "open_loop",
        guidance_sha256=file_digest(Path(launch_guidance.__file__)) if guided else None,
        target_specific_energy_km2_s2=launch_guidance.circular_energy(ALTITUDE_KM),
        audit_sha256=file_digest(Path(__file__)),
        diagnostics_sha256=file_digest(Path(mission_audit.__file__)),
        grid=design(),
        reference=reference(),
        epoch_jd_utc=cases.EPOCH,
        requirements=requirements(),
        sensor_seed=SEED,
    )
    if run:
        root.mkdir(parents=True, exist_ok=False)
        (root / "plan.json").write_bytes(_canonical_bytes(plan))
    if read_object(root / "plan.json") != plan:
        raise ValueError("Launch plan changed")
    rows = []
    launches = {}
    for case in plan["grid"]:
        scale, step, period = case["scale"], case["launch_step_s"], case["guidance_period_s"]
        name = f"{scale}-{step}-{period}"
        if name not in launches:
            producer = phase(root / name, launch(scale, step, period, guided=guided, hold=hold), run=run)
            launches[name] = producer, verify_attitude_updates(producer, period, hold=hold)
        producer, changes = launches[name]
        limit, substep = case["acceleration_m_s2"], case["recovery_step_s"]
        recovery = root / f"{name}-{limit}-{substep}"
        evidence = cases.recover(producer, recovery, limit, SEED, run=run, orbit_step=substep)
        rows.append(dict(**case, **assessment(producer, evidence, changes)))
    result = dict(plan_sha256=_semantic_sha256(plan), rows=rows, launches=len(launches), added_trials=0)
    if run:
        (root / "results.json").write_bytes(_canonical_bytes(result))
    if read_object(root / "results.json") != result:
        raise ValueError("Launch results changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--open-loop", action="store_true", help="Retain the original pitch program for comparison")
    parser.add_argument("--hold-10s", action="store_true", help="Separate exploratory 10 s pad hold before liftoff")
    args = parser.parse_args()
    result = audit(args.root, run=args.action == "run", guided=not args.open_loop, hold=args.hold_10s)
    print(result["launches"], "launches,", len(result["rows"]), "cases,", _semantic_sha256(result))
