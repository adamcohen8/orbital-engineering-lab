"""Synthetic separation-to-waypoint and coast-to-contact investigations."""

import json
import math
from itertools import zip_longest
from pathlib import Path

import numpy as np
import yaml

from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.two_body import propagate_two_body_rk4
from sim.execution.confidence_phases import COLUMNS, initialize, phase, select_states, verify_link
from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_state_to_eci

from .transfer_contracts import ceiling, evidence, required

LAUNCH = Path("examples/configs/public_orbital_delivery.yaml")
HOLD = Path("examples/configs/public_rendezvous_closed_loop.yaml")
ACCESS = Path("examples/configs/public_ground_station_access_from_tle.yaml")
SCALE = "objects.rocket.specs.thrust_scale"
LIMIT = "objects.chaser.flight_software.params.max_acceleration_m_s2"
EPOCH = 2460310.75
PAIR = {"payload": "chaser", "target": "target"}


def scenario(path, name):
    data = yaml.safe_load(path.read_text())
    data.pop("analysis", None)
    if path == HOLD:
        # A passive reference and translation-only recovery, with fixed sensor cadence.
        objects = data["objects"]
        objects.pop("rocket", None)
        target = objects["target"]
        target.pop("knowledge", None)
        target["flight_software"] = dict(stack="fsw.passive")
        chaser = objects["chaser"]
        chaser["knowledge"]["refresh_rate_s"] = 5
        chaser["specs"].update(dry_mass_kg=180, fuel_mass_kg=8)
        data["simulator"]["duration_s"] = 900
        data["simulator"]["dynamics"]["attitude"]["enabled"] = False
    if path == LAUNCH:
        data["objects"]["payload"]["specs"].update(dry_mass_kg=180, fuel_mass_kg=8)
        data["simulator"]["dt_s"] = 2.0
    data["metadata"] = {"seed": 4200}
    data["scenario_name"] = name
    data["scenario_description"] = "Synthetic two-phase engineering confidence demonstration"
    data["outputs"] = dict(
        mode="save",
        stats=dict(print_summary=False, save_json=True, save_full_log=False),
        plots=dict(enabled=False),
        animations=dict(enabled=False),
        review=dict(enabled=True, detail="standard", strict=True),
    )
    data["simulator"]["initial_jd_utc"] = EPOCH
    return data


def _development_reference():
    # Fixed design reference from the nominal 2 s development run.
    # Initialize the same passive target at liftoff for every realization.
    nominal_separation_s = 474
    nominal = np.array(
        [
            -3407.5445214637352,
            4877.048487457709,
            3110.779879564483,
            -6.650095346531359,
            -3.7918031627196864,
            -0.6368522582578598,
        ]
    )
    target = ric_rect_state_to_eci(np.array([0.0, 2.0, 0.0, 0.0, 0.0, 0.0]), nominal[:3], nominal[3:])
    for _ in range(nominal_separation_s // 2):
        target = propagate_two_body_rk4(target, -2.0, EARTH_MU_KM3_S2, np.zeros(3))
    return dict(position_eci_km=target[:3].tolist(), velocity_eci_km_s=target[3:].tolist())


def launch(scale, duration=600, *, step=2.0, reference=None):
    data = scenario(LAUNCH, "deployment")
    data["simulator"]["dt_s"] = step
    # The satellite substeps must fit inside the launch sample interval.
    # The rocket calls the guidance stack once per launch step.
    dynamics = data["simulator"]["dynamics"]
    for kind in ("orbit", "attitude"):
        key = f"{kind}_substep_s"
        dynamics[kind][key] = min(step, dynamics[kind][key])
    obj = scenario(HOLD, "hold")["objects"]["target"]
    obj["initial_state"] = _development_reference() if reference is None else reference
    data["objects"]["target"] = obj
    data["objects"]["rocket"]["specs"]["thrust_scale"] = scale
    data["simulator"]["duration_s"] = duration
    data["analysis"] = dict(
        enabled=False,
        orbital_delivery=dict(
            enabled=True,
            deployed_object_id="payload",
            reference_object_id="target",
            target=dict(frame="relative_ric", state=[0.0, -2.0, 0.0, 0.0, 0.0, 0.0]),
        ),
    )
    return data


def recovery(limit, seed):
    data = scenario(HOLD, "recovery")
    data["outputs"]["review"]["detail"] = "full"
    chaser = data["objects"]["chaser"]
    chaser["flight_software"]["params"]["max_acceleration_m_s2"] = limit
    chaser["knowledge"]["sensor_error"]["seed"] = seed
    return data


def requirements():
    return [
        required("deployed"),
        ceiling("range_km", "km", 4.0),
        ceiling("speed_m_s", "m/s", 2.0),
        ceiling("fuel_used_kg", "kg", 1.75),
    ]


def separation(producer):
    summary = json.loads((producer.directory / "master_run_summary.json").read_text())
    score = summary["orbital_delivery"]
    dt = producer.config["simulator"]["dt_s"]
    samples = round(producer.config["simulator"]["duration_s"] / dt) + 1
    # Read the full history in bounded, indexed pages. A fine launch grid
    # exceeds the review API's instruction budget in one wide query.
    first = None
    for start in range(0, samples, 1000):
        stop = min(start + 1000, samples)
        rows = producer.rows(
            f"SELECT sample_index, time_s, {', '.join(COLUMNS)} FROM object_state "
            f"WHERE object_id='payload' AND sample_index >= {start} AND sample_index < {stop} "
            "ORDER BY sample_index"
        )
        if len(rows) != stop - start:
            raise ValueError("Incomplete deployment history")
        for i, row in enumerate(rows, start):
            if (row["sample_index"], row["time_s"]) != (i, i * dt):
                raise ValueError("Incomplete deployment history")
            if first is None and all(row[k] is None for k in COLUMNS):
                continue
            if any(row[k] is None or not math.isfinite(row[k]) for k in COLUMNS):
                raise ValueError("Incomplete deployment history")
            if first is None:
                first = row
    if producer.rows(
        "SELECT sample_index FROM object_state WHERE object_id='payload' "
        f"AND (sample_index < 0 OR sample_index >= {samples}) LIMIT 1"
    ):
        raise ValueError("Unexpected deployment samples")
    if first is None:
        if summary["rocket_insertion_time_s"] is not None or score.get("failure_reasons") != ["payload_not_delivered"]:
            raise ValueError("Unresolved delivery")
        return {}, score
    if summary["rocket_insertion_time_s"] != first["time_s"]:
        raise ValueError("Insertion and payload activation are not simultaneous")
    states = select_states(producer, PAIR, first["sample_index"])
    if score.get("scored") is False:
        return states, score
    if (
        not score.get("deployed")
        or score["sample_index"] != first["sample_index"]
        or score["delivery_time_s"] != first["time_s"]
        or score["actual_state_eci_km_km_s"] != states["payload"]["state"]["values"]
    ):
        raise ValueError("Delivery does not match the first payload sample")
    target = np.array(states["target"]["state"]["values"])
    offset = producer.config["analysis"]["orbital_delivery"]["target"]["state"]
    expected = ric_rect_state_to_eci(np.array(offset), target[:3], target[3:])
    residual = np.array(states["payload"]["state"]["values"]) - expected
    if (
        not np.allclose(expected, score["target_state_eci_km_km_s"], rtol=0, atol=1e-12)
        or abs(math.hypot(*residual[:3]) - score["position_error_km"]) > 1e-9
        or abs(math.hypot(*residual[3:]) * 1000 - score["velocity_error_m_s"]) > 1e-9
    ):
        raise ValueError("Delivery score disagrees with synchronized states")
    return states, score


def waypoint(consumer):
    (last,) = consumer.rows(
        "SELECT * FROM relative_state WHERE deputy_id='chaser' AND chief_id='target' AND time_s=900"
    )
    rows = consumer.rows("SELECT * FROM object_state WHERE time_s=900 ORDER BY object_id")
    if [r["object_id"] for r in rows] != ["chaser", "target"] or any(
        r["sample_index"] != last["sample_index"] for r in rows
    ):
        raise ValueError("Missing or unsynchronized terminal states")
    actual, target = [np.array([r[k] for k in COLUMNS]) for r in rows]
    ric = eci_relative_to_ric_rect(actual, target)
    speed = math.hypot(*(last[f"v_{a}_km_s"] for a in ("radial", "intrack", "crosstrack")))
    if abs(math.hypot(*ric[:3]) - last["range_km"]) > 1e-8 or abs(math.hypot(*ric[3:]) - speed) > 1e-10:
        raise ValueError("Terminal review disagrees with inertial states")
    return last["range_km"], speed * 1000, rows


def verify_recovery_clock(consumer, *, orbit_step=1.0):
    invocations = consumer.rows("""SELECT invocation_time_ns FROM fsw_invocations
        WHERE object_id='chaser' ORDER BY invocation_time_ns""")
    intervals = consumer.rows("""SELECT interval_start_ns, interval_end_ns FROM actuator_realization
        WHERE object_id='chaser' ORDER BY interval_start_ns""")
    ticks = list(range(0, 901 * 10**9, 10**9))
    # Each controller release terminates the current propagation interval.
    # A smaller orbit substep can split the interval without adding commands.
    step_ns = max(1, round(orbit_step * 10**9))
    expected = (
        (start, min(start + step_ns, end))
        for tick, end in zip(ticks[:-1], ticks[1:], strict=True)
        for start in range(tick, end, step_ns)
    )
    actual = ((r["interval_start_ns"], r["interval_end_ns"]) for r in intervals)
    if [r["invocation_time_ns"] for r in invocations] != ticks or any(
        a != b for a, b in zip_longest(actual, expected)
    ):
        raise ValueError("Unexpected recovery control cadence")
    return len(intervals)


def recover(producer, root, limit, seed, *, run, orbit_step=5.0, export_terminal=False):
    states, score = separation(producer)
    trace = dict(producer=producer.receipt, states=states, delivery=score)
    if not states:
        return evidence(requirements(), dict(deployed=0), {}) | trace
    if score.get("scored") is False:
        return evidence(requirements(), dict(deployed=1), {}) | trace
    data = initialize(recovery(limit, seed), states, PAIR)
    # The 1 s controller splits propagation inside each 5 s simulator and measurement interval.
    data["simulator"]["dynamics"]["orbit"]["orbit_substep_s"] = orbit_step
    consumer = phase(root, data, run=run)
    verify_link(consumer, states, PAIR)
    intervals = verify_recovery_clock(consumer, orbit_step=orbit_step)
    distance, speed, rows = waypoint(consumer)
    if export_terminal:
        trace["next_states"] = select_states(consumer, ["chaser"], rows[0]["sample_index"])
    used = states["payload"]["specs"]["mass_kg"] - rows[0]["mass_kg"]
    if not 0 <= used <= states["payload"]["specs"]["fuel_mass_kg"]:
        raise ValueError("Invalid propellant history")
    values = dict(deployed=1, range_km=distance, speed_m_s=speed, fuel_used_kg=used)
    measured = consumer.rows("""SELECT source_time_ns,detail_json FROM fsw_input_events
        WHERE packet_source_id='chaser/relative/target' AND kind='InputKind.MEASUREMENT' ORDER BY source_time_ns""")
    if [m["source_time_ns"] for m in measured] != list(range(0, 901 * 10**9, 5 * 10**9)):
        raise ValueError("Incomplete recovery sensor stream")
    first_range = json.loads(measured[0]["detail_json"])["payload"]["payload"]["range_m"]
    return (
        evidence(requirements(), values, {})
        | trace
        | dict(
            consumer=consumer.receipt,
            terminal=rows,
            initial_measured_range_m=first_range,
            measurement_count=len(measured),
            actuator_interval_count=intervals,
        )
    )


def coast(anomaly):
    data = scenario(ACCESS, "coast")
    data["objects"] = {"target": scenario(HOLD, "orbit")["objects"]["target"]}
    data["objects"]["target"]["initial_state"]["coes"]["true_anomaly_deg"] = anomaly
    data.pop("ground_stations")
    data["simulator"]["duration_s"] = 600
    return data


def contact_requirements():
    return [dict(id="access_s", metric="access_s", units="s", operator="greater_than_or_equal", limit=1200)]


def contact(producer, root, *, run):
    (last,) = producer.rows(
        "SELECT sample_index,time_s FROM object_state WHERE object_id='target' ORDER BY sample_index DESC LIMIT 1"
    )
    if last["time_s"] != 600:
        raise ValueError("Coast did not reach the planned handoff")
    states = select_states(producer, ["target"], last["sample_index"])
    data = scenario(ACCESS, "ground_contact")
    data["objects"] = {"observer": data["objects"].pop("iss")}
    mapping = {"target": "observer"}
    consumer = phase(root, initialize(data, states, mapping), run=run)
    verify_link(consumer, states, mapping)
    samples = consumer.rows(
        "SELECT time_s,access FROM ground_access WHERE object_id='observer' AND station_id='colorado_springs' ORDER BY sample_index"
    )
    if [row["time_s"] for row in samples] != list(range(0, 21601, 60)) or any(
        row["access"] not in (0, 1) for row in samples
    ):
        raise ValueError("Incomplete ground-access history")
    access = sum(r["access"] for r in samples[:-1]) * 60
    return evidence(contact_requirements(), dict(access_s=access), {}) | dict(
        states=states, producer=producer.receipt, consumer=consumer.receipt, samples=samples
    )
