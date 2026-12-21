"""Freeze competing geometric range forecasts before opening later observations."""

from __future__ import annotations

from copy import deepcopy
from itertools import groupby

import numpy as np

from sim.dynamics.orbit.epoch import julian_date_to_datetime
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.forecast_tools import _id, predict
from sim.estimation.partitioning import validate_selected_observations
from sim.estimation.tracking_events import SCHEMA as CONTROL
from sim.estimation.uncertainty_propagation import propagate_linear_uncertainty
from sim.pro_tracking_od.continuous import validate_problem

from .change_timeline import _policy
from .competition import _fields, _number, _variant
from .delivery import _seal, verify_snapshot
from .prediction import _transition, fit_variant

ISSUE = "oel.orbint.range_change_forecasts.v1"


def range_metadata(row, problem):
    if (
        row["kind"] != "ground"
        or row.get("measurement_semantics") != "reduced_geometric"
        or "range_km" not in row["components"]
        or row.get("mask")
        or row.get("time_system", "UTC") != "UTC"
        or row.get("inertial_frame", problem["inertial_frame"]) != problem["inertial_frame"]
        or abs(_number(row.get("time_jd_utc")) - problem["epoch_jd_utc"] - row["time_s"] / 86400) > 5e-10
        or row["station"]["id"] != row["station_id"]
    ):
        raise ValueError("Expected unmasked reduced UTC station range")
    i = row["components"].index("range_km")
    variance = _number(row["uncertainty"]["matrix"][i][i])
    if variance <= 0 or ("units" in row and row["units"][i] != "km"):
        raise ValueError("Expected positive variance for kilometre range")
    return dict(station=row["station"], variance_km2=variance)


def _plan(design, data):
    _fields(
        design,
        "stations schedule hypotheses min_margin_nats min_upper_tail"
        + (" timeline_policy" if "timeline_policy" in design else ""),
    )
    if _number(design["min_margin_nats"]) <= 0 or not 0 < _number(design["min_upper_tail"]) < 1:
        raise ValueError("Invalid score gates")
    for key, bound, lower in [("schedule", 128, 1), ("stations", 16, 1), ("hypotheses", 16, 2)]:
        if not isinstance(design[key], list) or not lower <= len(design[key]) <= bound:
            raise ValueError(f"Invalid {key} count")
    p, cutoff = data["problem"], data["cutoff_s"]
    limit = min(p["scenario"]["simulator"]["duration_s"], 30 * 86400)
    stations = {}
    for s in design["stations"]:
        _fields(s, "station_id group shared_sigma_km")
        _id(s["station_id"])
        _id(s["group"])
        if s["station_id"] in stations or _number(s["shared_sigma_km"]) < 0:
            raise ValueError("Repeated station or invalid shared sigma")
        stations[s["station_id"]] = dict(s)
    for row in p["measurements"]:
        if row.get("station_id") in stations:
            s = stations[row["station_id"]]
            meta = range_metadata(row, p)
            if s.setdefault("metadata", meta) != meta:
                raise ValueError("Station metadata changed during discovery")
            s.update(last_id=row["measurement_id"], last_range_km=_number(row["values"]["range_km"]))
    if any("metadata" not in s for s in stations.values()):
        raise ValueError("Require a discovery range per station")
    ids = {row["measurement_id"] for row in p["measurements"]}
    seen = set()
    for r in design["schedule"]:
        _fields(r, "measurement_id time_s station_id")
        key, t, sid = r["measurement_id"], _number(r["time_s"]), r["station_id"]
        _id(key)
        _id(sid)
        if key in ids or not cutoff < t <= limit or sid not in stations or (t, sid) in seen:
            raise ValueError("Invalid or repeated scheduled range")
        ids.add(key)
        seen.add((t, sid))
    if {sid for t, sid in seen} != set(stations):
        raise ValueError("Every station needs a scheduled row")
    variants = {}
    for spec in design["hypotheses"]:
        if not isinstance(spec, dict):
            raise ValueError("Expected a fixed hypothesis")
        name = spec.get("id")
        _id(name)
        if name in variants:
            raise ValueError("Repeated hypothesis")
        v = {k: x for k, x in spec.items() if k != "id"}
        kind = v.get("kind")
        if kind in ("clock", "calibration"):
            key = "offset_s" if kind == "clock" else "offset_km"
            _fields(v, "kind at_s station_id " + key)
            if v["station_id"] not in stations or not _number(v[key]):
                raise ValueError("Invalid station change")
        elif kind in ("passive", "impulse", "density"):
            # Reuse the fixed variant contract with the planned observation horizon.
            v = _variant(v, dict(p, fit_through_s=max(t for t, sid in seen)))
        else:
            raise ValueError("Unknown range hypothesis")
        if kind != "passive" and not cutoff < _number(v["at_s"]) <= max(t for t, sid in seen):
            raise ValueError("Change must start after issue within the schedule")
        variants[name] = v
    if sum(v["kind"] == "passive" for v in variants.values()) != 1:
        raise ValueError("Require one passive baseline")
    return stations, variants


def _forecast(p, fit, stations, schedule, cutoff, v):
    kind = v["kind"]
    start, stop = v.get("at_s"), v.get("until_s")
    if kind == "impulse":
        command = dict(id="trial", origin="inferred", time_s=start, delta_v_eci_km_s=v["delta_v_km_s"])
        p = dict(p, maneuver_control=dict(schema=CONTROL, commands=[command]))
    model = validate_problem(p)[2]
    changed = None
    if kind == "density":
        q = deepcopy(p)
        q["scenario"]["simulator"]["environment"]["density_kg_m3"] *= v["factor"]
        changed = validate_problem(q)[2]
    requests, offsets = [], []
    for row in schedule:
        sid = row["station_id"]
        meta = stations[sid]["metadata"]
        active = sid == v.get("station_id") and row["time_s"] >= start
        t = row["time_s"] + (v["offset_s"] if active and kind == "clock" else 0)
        if not cutoff < t <= p["scenario"]["simulator"]["duration_s"]:
            raise ValueError("Effective time outside the forecast arc")
        offsets.append(v["offset_km"] if active and kind == "calibration" else 0.0)
        # Elevation is a geometry diagnostic only. Its unit weight never enters R.
        requests.append(
            dict(
                row,
                time_s=t,
                kind="ground",
                available_s=cutoff,
                station=meta["station"],
                components=["range_km", "elevation_deg"],
                units=["km", "deg"],
                uncertainty=dict(matrix=[[meta["variance_km2"], 0.0], [0.0, 1.0]]),
                measurement_semantics="reduced_geometric",
            )
        )
    epochs = sorted({r["time_s"] for r in requests})
    t, state = p["fit_through_s"], np.asarray(fit["filtered_state"])
    states, transitions, noise = [], [], []
    for end in epochs:
        step = _transition(model, changed, start, stop, state, t, end)
        state, t = step.state, end
        states.append(state.tolist())
        transitions.append(step.transition)
        noise.append(step.process_noise)
    packet = predict(
        dict(
            epoch_utc=julian_date_to_datetime(p["epoch_jd_utc"]).isoformat().replace("+00:00", "Z"),
            trajectory=dict(object_id=p["object_id"], frame=p["inertial_frame"], times_s=epochs, states=states),
            requests=requests,
            issue_cutoff_s=cutoff,
            include_jacobian=True,
        )
    )
    by_id = {r["measurement_id"]: r for r in packet["rows"]}
    rows = [by_id[r["measurement_id"]] for r in schedule]
    if any(r["status"] != "predicted" for r in rows):
        raise ValueError("Incomplete prediction")

    def epoch(i):
        return requests[i]["time_s"]

    order = sorted(range(len(rows)), key=epoch)
    partials = [[rows[i]["jacobian"][0] for i in group] for _, group in groupby(order, epoch)]
    sensors = [stations[schedule[i]["station_id"]] for i in order]
    R = np.diag([s["metadata"]["variance_km2"] for s in sensors])
    for group in sorted({s["group"] for s in sensors}):
        shared = [s["shared_sigma_km"] if s["group"] == group else 0.0 for s in sensors]
        R += np.outer(shared, shared)
    result = propagate_linear_uncertainty(fit["filtered_covariance"], transitions, noise, partials, R)
    back = np.argsort(order)
    return dict(
        kind=kind,
        prediction_sha256=packet["sha256"],
        dynamics_sha256=[canonical_digest(m.identity()) for m in (model, changed) if m is not None],
        effective_times_s=[r["time_s"] for r in requests],
        elevation_deg=[r["predicted"][1] for r in rows],
        ranges_km=[r["predicted"][0] + offset for r, offset in zip(rows, offsets, strict=True)],
        covariance_km2=result.covariance[np.ix_(back, back)].tolist(),
    )


def issue_changes(snapshot, design, *, expected_sha256):
    """Freeze fixed alternatives, clocks, common row mask and errors before scoring."""
    _id(expected_sha256)
    data = verify_snapshot(snapshot, expected_sha256=expected_sha256)
    stations, variants = _plan(design, data)
    raw = data["problem"]
    validate_selected_observations(raw["measurements"], fitting=True)
    pv = [r for r in raw["measurements"] if r["kind"] == "pv"]
    times = [r["time_s"] for r in pv]
    if (
        not data["independent_epochs"]
        or raw.get("parameters")
        or len(times) < 3
        or times[0] != 0
        or times != sorted(set(times))
        or any(len(r["vector"]) != 6 for r in pv)
    ):
        raise ValueError("Fit requires independent six-state PV epochs starting at zero")
    p = dict(raw, measurements=pv, fit_through_s=times[-1], closed_through_s=times[-1])
    schedule = sorted(design["schedule"], key=lambda r: (r["time_s"], r["station_id"]))
    scheduled_epochs = sorted({r["time_s"] for r in schedule})
    default_gap = 2 * float(np.median(np.diff(scheduled_epochs))) if len(scheduled_epochs) > 1 else 3600.0
    policy = _policy(dict({"max_gap_s": default_gap}, **design.get("timeline_policy", {})))
    if "extra" in policy:
        raise ValueError("Unknown timeline policy field")
    fit = fit_variant(p, {"kind": "passive"}, [schedule[0]["time_s"]])
    forecasts = {name: _forecast(p, fit, stations, schedule, data["cutoff_s"], v) for name, v in variants.items()}
    return _seal(
        deepcopy(
            dict(
                schema=ISSUE,
                discovery_sha256=expected_sha256,
                cutoff_s=data["cutoff_s"],
                object_id=p["object_id"],
                epoch_jd_utc=p["epoch_jd_utc"],
                frame=p["inertial_frame"],
                fit_ids=[r["measurement_id"] for r in pv],
                fit_through_s=p["fit_through_s"],
                timeline_policy=policy,
                design=design,
                schedule=schedule,
                stations=stations,
                forecasts=forecasts,
                visible=[all(f["elevation_deg"][i] >= 0 for f in forecasts.values()) for i in range(len(schedule))],
                covariance_qualified=False,
            )
        )
    )
