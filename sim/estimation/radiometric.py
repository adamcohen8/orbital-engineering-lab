"""Receive-tagged one-way and coherent radio tracking in elapsed SI seconds."""

from __future__ import annotations

import math

import numpy as np

from sim.dynamics.orbit.frames import FRAME_MODEL_SIMPLE_GMST, eci_to_ecef_rotation, simple_gmst_offset_rotation
from sim.estimation.measurement_evidence import correction
from sim.estimation.od_geometry import C, solve_retarded_leg
from sim.numeric_backend import normalize_numeric_backend

CONTRACT = "oel.radio.v1"


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError("Expected finite radio metadata")
    return float(value)


def _site(site):
    if set(site) != {"id", "frame", "position_km", "velocity_km_s", "clock_correction_s"}:
        raise ValueError("Declare radio station identity, motion, frame and clock")
    if not isinstance(site["id"], str) or not site["id"] or site["frame"] not in ("ECEF", "inertial"):
        raise ValueError("Invalid radio station identity or frame")
    for key in ("position_km", "velocity_km_s"):
        if len(site[key]) != 3:
            raise ValueError("Expected radio station three-vector")
        for x in site[key]:
            _number(x)
    _number(site["clock_correction_s"])
    if np.linalg.norm(site["velocity_km_s"]) >= C:
        raise ValueError("Invalid station speed")


def validate_radio(row, target=None):
    """Validate the physical convention separately from the common source seal."""
    if row.get("measurement_contract") != CONTRACT or row["epoch_event"] != "receive":
        raise ValueError("Expected receive-tagged radio observation")
    _number(row["time_s"])
    link = row["link"]
    if set(link) != {
        "receiver",
        "uplink",
        "spacecraft_clock_correction_s",
        "transponder_delay_s",
        "turnaround_ratio",
        "downlink_delay",
        "uplink_delay",
    }:
        raise ValueError("Incomplete or unsupported radio link")
    rx, tx = link["receiver"], link["uplink"]
    _site(rx)
    if rx["id"] != row["station_id"]:
        raise ValueError("Radio receiver identity mismatch")
    ids = row["participants"]
    if (
        not isinstance(ids, list)
        or len(ids) != (2 if tx is None else 3)
        or ids[-1] != rx["id"]
        or not ids[-2]
        or (target and ids[-2] != target)
    ):
        raise ValueError("Inconsistent radio participants")
    delay = _number(link["transponder_delay_s"])
    ratio = _number(link["turnaround_ratio"])
    if tx is None:
        _number(link["spacecraft_clock_correction_s"])
        if delay or ratio != 1 or link["uplink_delay"] is not None:
            raise ValueError("One-way radio has no turnaround or uplink")
    else:
        _site(tx)
        if tx["id"] != ids[0] or (tx["id"] == rx["id"] and tx != rx):
            raise ValueError("Conflicting uplink station")
        if delay < 0 or ratio <= 0 or link["spacecraft_clock_correction_s"] is not None:
            raise ValueError("Coherent link requires a turnaround and no independent spacecraft clock")
    if not isinstance(ids[-2], str) or ids[-2] in (ids[0] if tx else None, ids[-1]):
        raise ValueError("Spacecraft and station identities must differ")
    for leg in ["downlink", "uplink"] if tx else ["downlink"]:
        fields = link[leg + "_delay"]
        if (
            not isinstance(fields, dict)
            or set(fields) != {"hardware_s", "media_s"}
            or any(_number(v) < 0 for v in fields.values())
        ):
            raise ValueError("Declare nonnegative media and hardware delays once per leg")
    _number(row["observed"])
    if _number(row["sigma"]) <= 0:
        raise ValueError("Radio sigma must be positive")
    units = row["units"]
    if row["observable"] == "range":
        if units not in (["km"], ["s"]) or _number(row["path_scale"]) not in ((1.0, 0.5) if tx else (1.0,)):
            raise ValueError("Invalid range units or path scale")
        if any(k in row for k in ("integration_interval_s", "signal", "reference_frequency_hz")):
            raise ValueError("Range cannot be a carrier count")
    elif row["observable"] == "doppler":
        if units not in (["cycles"], ["Hz"]) or "path_scale" in row:
            raise ValueError("Integrated Doppler requires cycles or Hz without path scaling")
        signal = row["signal"]
        if (
            set(signal) != {"sign", "ramps"}
            or signal["sign"] not in ("received_minus_reference", "reference_minus_received")
            or _number(row["reference_frequency_hz"]) <= 0
            or not 0 < _number(row["integration_interval_s"]) <= 86400
        ):
            raise ValueError("Declare Doppler sign, positive reference and count duration")
        if not signal["ramps"]:
            raise ValueError("Missing frequency history")
        previous = None
        for ramp in signal["ramps"]:
            if set(ramp) != {"start_s", "stop_s", "start_hz", "rate_hz_s"}:
                raise ValueError("Invalid frequency ramp fields")
            a, b, f, s = (_number(ramp[k]) for k in ("start_s", "stop_s", "start_hz", "rate_hz_s"))
            if b <= a or min(f, f + s * (b - a)) <= 0 or (previous is not None and previous != a):
                raise ValueError("Unordered, overlapping, nonpositive or gapped frequency ramps")
            previous = b
    else:
        raise ValueError("Unsupported radio observable")


def _station(site, t, epoch):
    p = np.asarray(site["position_km"]) + t * np.asarray(site["velocity_km_s"])
    if site["frame"] == "inertial":
        return p
    if epoch is None:
        raise ValueError("ECEF radio stations require an absolute UTC epoch")
    return eci_to_ecef_rotation(0.0, epoch).T @ simple_gmst_offset_rotation(0.0, epoch, t).T @ p


def _leg(receiver, emitter, arrival, delays):
    """Solve a retarded transmit event with delays inside the timing equation."""
    fixed = math.fsum(delays.values())
    _, source, _, length = solve_retarded_leg(receiver, emitter, arrival, delay_s=fixed, tolerance_s=2e-15)
    duration = length / C + fixed
    return dict(
        receive_s=arrival,
        transmit_s=arrival - duration,
        duration_s=duration,
        geometric_km=length,
        transmitter_eci_km=source.tolist(),
        receiver_eci_km=receiver.tolist(),
        **delays,
    )


def _endpoint(link, tag, spacecraft, station, rx_clock, tx_clock):
    receive = tag + rx_clock
    down = _leg(station(link["receiver"], receive), spacecraft, receive, link["downlink_delay"])
    legs = {"downlink": down}
    delay = link["transponder_delay_s"]
    if link["uplink"] is not None:
        turnaround = down["transmit_s"] - delay
        legs["uplink"] = _leg(
            spacecraft(turnaround), lambda t: station(link["uplink"], t), turnaround, link["uplink_delay"]
        )
    for name, leg in legs.items():
        site = link["receiver"] if name == "downlink" else link["uplink"]
        if site["frame"] == "ECEF":
            ground, other = leg["receiver_eci_km"], leg["transmitter_eci_km"]
            if name == "uplink":
                ground, other = other, ground
            radial = np.linalg.norm(ground)
            if radial == 0:
                raise ValueError("Missing ECEF station radius")
            sine = np.dot(ground, np.subtract(other, ground)) / (radial * leg["geometric_km"])
            if sine < 0:
                raise ValueError("Radio leg below the geocentric horizon")
            leg["station_elevation_deg"] = math.degrees(math.asin(np.clip(sine, -1.0, 1.0)))
    duration = math.fsum([delay, *(leg["duration_s"] for leg in legs.values())])
    elapsed = math.fsum([duration, tx_clock, -rx_clock])
    return dict(
        receiver_tag_s=tag,
        transmitter_tag_s=tag - elapsed,
        indicated_elapsed_s=elapsed,
        propagation_s=duration,
        transponder_delay_s=delay,
        legs=legs,
    )


def _count(row, start, end, *, numeric_backend="rust"):
    """Integrate phase analytically in transmit clock time, removing the large carrier first."""
    ratio = row["link"]["turnaround_ratio"]
    reference = row["reference_frequency_hz"]
    dt = row["integration_interval_s"]
    lo, hi = start["transmitter_tag_s"], end["transmitter_tag_s"]
    ramps = row["signal"]["ramps"]
    if lo >= hi or ramps[0]["start_s"] > lo or ramps[-1]["stop_s"] < hi:
        raise ValueError("Frequency history does not span the transmitted interval")
    pieces = []
    for i, r in enumerate(ramps):
        a, b = max(lo, r["start_s"]), min(hi, r["stop_s"])
        if b <= a:
            continue
        mid = (a - r["start_s"]) + (b - a) / 2
        excess = math.fsum([ratio * r["start_hz"], -reference, ratio * r["rate_hz_s"] * mid])
        pieces.append(dict(ramp_index=i, start_s=a, stop_s=b, excess_cycles=excess * (b - a)))
    # Constant clock corrections cancel from the difference of spans. Subtract
    # path durations, not two large absolute timestamps or carrier phases.
    motion = reference * (start["indicated_elapsed_s"] - end["indicated_elapsed_s"])
    backend = normalize_numeric_backend(numeric_backend)
    if backend == "rust":
        from sim.rust_radio_backend import doppler_count

        metadata = np.asarray(
            [
                ratio,
                reference,
                dt,
                lo,
                hi,
                start["indicated_elapsed_s"],
                end["indicated_elapsed_s"],
                1.0 if row["signal"]["sign"] == "received_minus_reference" else -1.0,
            ],
            dtype=np.dtype("<f8"),
        )
        ramp_values = np.asarray(
            [value for ramp in ramps for value in (
                ramp["start_s"], ramp["stop_s"], ramp["start_hz"], ramp["rate_hz_s"]
            )],
            dtype=np.dtype("<f8"),
        )
        cycles, average_hz, reference_cycles, motion_cycles = doppler_count(metadata, ramp_values)
    else:
        cycles = math.fsum([motion, *(p["excess_cycles"] for p in pieces)])
        if row["signal"]["sign"] == "reference_minus_received":
            cycles = -cycles
        average_hz = cycles / dt
        reference_cycles = reference * dt
        motion_cycles = motion
    return dict(
        cycles=cycles,
        average_hz=average_hz,
        reference_cycles=reference_cycles,
        motion_cycles=motion_cycles,
        ramp_intervals=pieces,
        sign=row["signal"]["sign"],
    )


def predict_radio(
    row,
    spacecraft,
    *,
    epoch_jd_utc=None,
    clock_adjustments=None,
    clock_drifts=None,
    range_bias_km=0.0,
    events=(),
    numeric_backend="rust",
):
    """Predict native values given an inertial position evaluator at elapsed times."""
    validate_radio(row)
    numeric_backend = normalize_numeric_backend(numeric_backend)
    link = row["link"]
    rx, tx = link["receiver"], link["uplink"]
    clocks = clock_adjustments or {}

    def clock(site):
        return site["clock_correction_s"] + clocks.get(site["id"], 0.0)

    rc = clock(rx)
    tc = clock(tx) if tx else link["spacecraft_clock_correction_s"] + clocks.get(row["participants"][0], 0.0)

    def at(t):
        # Corrections map indicated time to physical time. Invert the
        # transmitter clock at emission, including the downlink-only case.
        drift = clock_drifts or {}
        rrate = drift.get(rx["id"], 0.0)
        trate = drift.get(row["participants"][0], 0.0)
        if not np.isfinite([rrate, trate]).all() or min(rrate, trate) <= -1:
            raise ValueError("Non-monotonic station clock")
        endpoint = _endpoint(
            link, t, spacecraft, lambda site, epoch: _station(site, epoch, epoch_jd_utc), rc + rrate * (t - tag), tc
        )
        if trate:
            elapsed = (endpoint["indicated_elapsed_s"] + trate * (t - tag)) / (1 + trate)
            endpoint.update(indicated_elapsed_s=elapsed, transmitter_tag_s=t - elapsed)
        return endpoint

    tag = row["time_s"]
    end = at(tag)
    timeline = dict(end=end, receiver_clock_correction_s=rc, transmitter_clock_correction_s=tc)
    if clock_drifts:
        timeline["clock_drifts_s_per_s"] = dict(clock_drifts)
    if row["observable"] == "range":
        value = row["path_scale"] * C * end["indicated_elapsed_s"] + range_bias_km
        if row["units"] == ["s"]:
            value /= C
    else:
        start = at(tag - row["integration_interval_s"])
        count = _count(row, start, end, numeric_backend=numeric_backend)
        timeline.update(start=start, count=count)
        value = count["cycles" if row["units"] == ["cycles"] else "average_hz"]
    first = timeline.get("start", end)
    earliest = min(leg["transmit_s"] for leg in first["legs"].values())
    latest = end["legs"]["downlink"]["receive_s"]
    timeline["dynamics_events"] = [e for e in events if min(earliest, tag) < e["time_s"] <= max(tag, latest)]
    if any(e["parameters"] for e in timeline["dynamics_events"]):
        raise ValueError("Radio path crosses a parameter change")
    if not math.isfinite(value):
        raise ValueError("Nonfinite radio prediction")
    return value, timeline


def radio_vectors(model, row, state):
    validate_radio(row, model.target)
    if (
        model.eop_path
        or model.frame_model not in ("simple", FRAME_MODEL_SIMPLE_GMST)
        or (model.frame_context is not None and model.frame_context.model != FRAME_MODEL_SIMPLE_GMST)
    ):
        raise ValueError("Radio ground tracking currently requires simple GMST")
    dynamics = model.dynamics
    numeric_backend = getattr(dynamics.propagator, "numeric_backend", "rust")
    clocks, drifts = {}, {}
    bias = 0.0
    ledger = []
    for i, p in enumerate(dynamics.parameters, 6):
        if not p.applies(row):
            continue
        if p.model != "constant" and p.kind in {"clock_drift", "clock_offset", "cd_scale", "srp_scale"}:
            raise ValueError("Radio intervals require deterministic constant parameters")
        if p.kind == "clock_drift" and p.station_id in (row["participants"][0], row["station_id"]):
            drifts[p.station_id] = state[i]
            ledger.append(
                correction(p.kind, "model", p.name, state[i], p.unit, "advance station clock correction", CONTRACT)
            )
        if p.kind == "clock_offset" and p.station_id in (row["participants"][0], row["station_id"]):
            clocks[p.station_id] = state[i]
            ledger.append(
                correction("clock_offset", "model", p.name, state[i], "s", "add to station clock correction", CONTRACT)
            )
        if p.kind == "range_bias" and p.station_id == row["station_id"] and row["observable"] == "range":
            bias += state[i]
            ledger.append(correction("range_bias", "model", p.name, state[i], "km", "add after path scaling", CONTRACT))
    epoch = getattr(model.frame_context, "jd_utc_start", None)
    if epoch is None and "time_jd_utc" in row:
        epoch = row["time_jd_utc"] - row["time_s"] / 86400

    def position(t):
        if abs(t - row["time_s"]) > 86400:
            raise ValueError("Radio event outside the one-day trajectory window")
        return dynamics.at_offset(state, row["time_s"], t - row["time_s"])[:3]

    value, timeline = predict_radio(
        row,
        position,
        epoch_jd_utc=epoch,
        clock_adjustments=clocks,
        clock_drifts=drifts,
        range_bias_km=bias,
        events=dynamics.events,
        numeric_backend=numeric_backend,
    )
    if dynamics.schedule:
        earliest = min(leg["transmit_s"] for leg in timeline.get("start", timeline["end"])["legs"].values())
        timeline["command_boundaries_s"] = [
            t for t in sorted(dynamics.schedule.breakpoints) if earliest < t <= row["time_s"]
        ]
        for p in dynamics.parameters:
            if (
                p.kind in ("clock_offset", "clock_drift")
                and p.station_id in (row["participants"][0], row["station_id"])
                and (not p.signal_id or p.signal_id == row.get("signal_id"))
                and any(earliest < t <= row["time_s"] for t in (p.active_from_s, p.retire_s) if t)
            ):
                raise ValueError("Radio interval straddles a clock arc boundary")
    for leg in timeline["end"]["legs"]:
        for k in ("media_s", "hardware_s"):
            ledger.append(
                correction(
                    leg + "_" + k, "model", "link", row["link"][leg + "_delay"][k], "s", "add to path time", CONTRACT
                )
            )
    ledger.append(
        correction(
            "transponder_delay", "model", "link", row["link"]["transponder_delay_s"], "s", "between legs", CONTRACT
        )
    )
    timeline["path_scale"] = row.get("path_scale")
    audit = dict(ledger=ledger, events=timeline, dependencies=[row["link"]])
    return np.array([row["observed"]]), np.array([value]), np.array([[row["sigma"] ** 2]]), set(), audit
