"""Preserve native records and clocks. Observable reduction belongs to the OD adapters."""

from __future__ import annotations

from dataclasses import asdict

from sim.data_io.attitude import parse_adm
from sim.data_io.catalog import parse_catalog
from sim.data_io.common import decode_text, strict_json
from sim.data_io.navigation import parse_navigation
from sim.data_io.precise import read_sp3
from sim.data_io.rinex import parse_rinex
from sim.data_io.tabular import trajectory_from_document
from sim.data_io.time import at, format_time, parse_time
from sim.data_io.tracking import parse_tracking
from sim.dynamics.orbit.ogp import ogp_propagate_teme_batch_reference, ogp_propagator_name_for_elements
from sim.slr_tracking import _epoch_from_session, parse_ilrs_crd_v2_normal_points

from .intake import seconds

CATALOG = {"tle", "omm-kvn", "omm-xml", "gp-csv", "gp-json"}
STATE_UNITS = ["km"] * 3 + ["km/s"] * 3


def _identity(spec, obj, frame, instrument=None):
    if (
        str(obj) != spec["native_id"]
        or frame != spec["frame"]
        or (instrument is not None and instrument != spec["instrument"])
    ):
        raise ValueError("Native object, frame or instrument mismatch")


def _sample(epoch, scale, stream, value, units, **extra):
    return dict(epoch=epoch, time_system=scale, stream=stream, value=value, units=units, **extra)


def _tracking(spec, text):
    doc = parse_tracking(text)
    records = []
    for i, seg in enumerate(doc.segments):
        meta = seg["metadata"]
        frame = meta.get("REFERENCE_FRAME") or meta.get("ANGLE_TYPE") or "station"
        if any(k.startswith("PARTICIPANT_") and k not in ("PARTICIPANT_1", "PARTICIPANT_2") for k in meta):
            raise ValueError("Expected one station and one tracked object")
        _identity(spec, meta["PARTICIPANT_2"], frame, meta["PARTICIPANT_1"])
        for j, r in enumerate(seg["observations"]):
            key = r["keyword"]
            if key.startswith("ANGLE_"):
                if meta.get("ANGLE_TYPE") not in ("AZEL", "RADEC") or (
                    meta["ANGLE_TYPE"] == "RADEC" and not meta.get("REFERENCE_FRAME")
                ):
                    raise ValueError("Unsupported TDM angle convention")
                unit = "deg"
            elif key == "RANGE":
                unit = meta.get("RANGE_UNITS")
            else:
                unit = spec.get("radio_units", {}).get(key)
            if not isinstance(unit, str) or not unit.strip():
                raise ValueError("Missing native TDM units")
            records.append(_sample(r["epoch"], meta["TIME_SYSTEM"], key, r["value"], unit, block=i, index=j))
    return (
        "observation",
        dict(
            header=doc.header, created_utc=doc.header["CREATION_DATE"], segments=[s["metadata"] for s in doc.segments]
        ),
        records,
    )


def _laser(spec, path):
    parsed = parse_ilrs_crd_v2_normal_points(path)
    if parsed["source_sha256"] != spec["sha256"]:
        raise ValueError("SLR digest changed")
    records = []
    sessions = []
    for i, s in enumerate(parsed["sessions"]):
        _identity(spec, s["target"]["name"], "station", s["station"]["code"])
        sessions.append({k: v for k, v in s.items() if k != "normal_points"})
        for j, p in enumerate(s["normal_points"]):
            epoch = _epoch_from_session(p["seconds_of_day"], s).isoformat().replace("+00:00", "Z")
            records.append(_sample(epoch, "UTC", "flight_time", p["time_of_flight_s"], "s", block=i, index=j, point=p))
    return "observation", dict(sessions=sessions), records


def _receiver(spec, raw):
    doc = parse_rinex(decode_text(raw))
    markers = [h[:60].strip() for h in doc.header if h[60:].strip() == "MARKER NAME"]
    if doc.kind != "observation" or len(markers) != 1:
        raise ValueError("Expected a single marked RINEX observation file")
    _identity(spec, markers[0], "receiver")
    units = {"C": "m", "L": "cycles", "D": "Hz", "S": "receiver signal strength"}
    types = {system: {code: units[code[0]] for code in codes} for system, codes in doc.observation_types.items()}
    records = []
    for i, r in enumerate(doc.records):
        for j, sat in enumerate(r["satellites"]):
            name = sat["satellite"]
            records.append(
                _sample(
                    r["epoch"],
                    r["time_system"],
                    name,
                    sat["observations"],
                    types[name[0]],
                    block=i,
                    index=j,
                    flag=r["flag"],
                    receiver_clock_offset_s=r["receiver_clock_offset_s"],
                )
            )
    return "observation", dict(header=doc.header, epochs=len(doc.records)), records


def _catalog(spec, text):
    fmt = spec["format"]
    items = parse_catalog(text, format=fmt, provider_profile="celestrak-gp" if fmt.startswith("gp-") else None)
    records = []
    for item in items:
        f = item.fields
        _identity(spec, item.object_id, f["REF_FRAME"])
        result = ogp_propagate_teme_batch_reference([item.elements], [0.0])
        if not result.success.all():
            raise ValueError("Catalog propagation at epoch failed")
        records.append(
            _sample(
                f["EPOCH"],
                f["TIME_SYSTEM"],
                "mean_elements",
                f,
                "native GP fields",
                propagator=ogp_propagator_name_for_elements(item.elements),
                teme_at_epoch=result.position_teme_km[0, 0].tolist() + result.velocity_teme_km_s[0, 0].tolist(),
                state_units=STATE_UNITS,
            )
        )
    return (
        "catalog",
        dict(
            created_utc=max(
                (r["value"]["CREATION_DATE"] for r in records if "CREATION_DATE" in r["value"]),
                key=lambda stamp: parse_time(stamp).tai_seconds,
                default=None,
            ),
            limit="Trend only. No sensor accuracy, physical drag or intent inference.",
        ),
        records,
    )


def _oem(spec, text):
    records = []
    segments = []
    doc = parse_navigation(text, format=spec["format"])
    for i, a in enumerate(doc.segments):
        m = a.metadata
        _identity(spec, m.object_id, m.ref_frame)
        if segments and m.center_name != segments[0]["metadata"]["center_name"]:
            raise ValueError("OEM center changed")
        clock = m.time_system
        start = parse_time(m.usable_start_time or m.start_time, clock).tai_seconds
        stop = parse_time(m.usable_stop_time or m.stop_time, clock).tai_seconds
        segments.append(dict(metadata=asdict(m), covariances=[asdict(c) for c in a.covariances]))
        for j, s in enumerate(a.states):
            t = parse_time(s.epoch, clock).tai_seconds
            records.append(
                _sample(
                    s.epoch,
                    clock,
                    "state",
                    list(s.position_km) + list(s.velocity_km_s),
                    STATE_UNITS,
                    block=i,
                    index=j,
                    acceleration_km_s2=s.acceleration_km_s2,
                    usable=start <= t <= stop,
                )
            )
    return "ephemeris", dict(segments=segments, created_utc=doc.header.creation_date), records


def _arc(spec, path, text):
    if spec["format"] == "sp3":
        if text.splitlines()[0].split()[-3] != spec["frame"] or any(
            line[1:4] != spec["native_id"] for line in text.splitlines() if line.startswith(("P", "V"))
        ):
            raise ValueError("Expected a single SP3 object and matching frame")
        arc = read_sp3(path, object_id=spec["native_id"], frame=spec["frame"])
        clock = arc.metadata["sp3_time_system"]
    else:
        data = strict_json(text)
        arc = trajectory_from_document(data)
        clock = data["time_system"]
    _identity(spec, arc.object_id, arc.frame)
    breaks = set(arc.metadata.get("discontinuity_sample_indices", []))
    breaks.update(e["sample_index"] for e in arc.metadata.get("trajectory_events", []))
    meta = dict(origin=arc.center, metadata=arc.metadata, epoch=format_time(arc.epoch, clock), time_system=clock)
    if arc.covariances is not None:
        meta.update(covariance_times_s=arc.covariance_times_s.tolist(), covariances=arc.covariances.tolist())
    return (
        "ephemeris",
        meta,
        [
            _sample(
                format_time(at(arc.epoch, t), clock),
                clock,
                "state",
                arc.states[i].tolist(),
                STATE_UNITS,
                offset_s=float(t),
                boundary=i in breaks,
            )
            for i, t in enumerate(arc.times_s)
        ],
    )


def _attitude(spec, text):
    a = parse_adm(text, kind="aem")
    _identity(spec, a.object_id, a.reference_frame)
    fields = a.metadata["adm_metadata"]
    clock = fields["TIME_SYSTEM"]
    return (
        "attitude",
        dict(body_frame=a.body_frame, metadata=a.metadata, created_utc=fields["CREATION_DATE"]),
        [
            _sample(
                format_time(at(a.epoch, t), clock),
                clock,
                "reference_to_body",
                a.quaternions[i].tolist(),
                "Hamilton scalar first",
                rate_rad_s=None if a.rates_rad_s is None else a.rates_rad_s[i].tolist(),
            )
            for i, t in enumerate(a.times_s)
        ],
    )


def _context(spec, text):
    doc = strict_json(text)
    _identity(spec, doc["object_id"], doc["frame"], doc["instrument"])
    if set(doc) != {"schema", "object_id", "frame", "instrument", "time_system", "field", "unit", "records"} or (
        doc["schema"] != "oel.orbint.context.v1"
        or not all(isinstance(doc[k], str) and doc[k].strip() for k in ("unit", "field", "time_system"))
    ):
        raise ValueError("Expected a mapped context series")
    rows = []
    for r in doc["records"]:
        if set(r) != {"epoch", "valid_until", "value"}:
            raise ValueError("Expected a value and validity interval")
        clock = doc["time_system"]
        if parse_time(r["valid_until"], clock).tai_seconds < parse_time(r["epoch"], clock).tai_seconds:
            raise ValueError("Reversed validity interval")
        rows.append(
            _sample(r["epoch"], clock, doc["field"], seconds(r["value"]), doc["unit"], valid_until=r["valid_until"])
        )
    return "context", {}, rows


def decode(spec, path, raw):
    fmt = spec["format"]
    if fmt == "rinex":
        return _receiver(spec, raw)
    if fmt == "crd":
        return _laser(spec, path)
    text = decode_text(raw)
    if fmt == "tdm":
        return _tracking(spec, text)
    if fmt in CATALOG:
        return _catalog(spec, text)
    if fmt in ("oem-xml", "oem-kvn"):
        return _oem(spec, text)
    if fmt in ("sp3", "trajectory-json"):
        return _arc(spec, path, text)
    if fmt == "aem":
        return _attitude(spec, text)
    if fmt == "context":
        return _context(spec, text)
    raise ValueError("Unsupported history format")
