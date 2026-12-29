"""Opt-in export from a completed review. No renderer, simulator, or user callbacks."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from sim.security.output_writes import write_output_bytes

from .codec import _bytes, _digest
from .records import MAX_ROWS
from .replay import MAX_BYTES, MAX_RECORDS, VERSION, Replay
from .source import _one, _rows, _units, snapshot


class _Writer:
    def __init__(self, source, interval, context, selection=None):
        self.selection = selection
        self.context = context
        self.records = []
        self.missing = {}
        self.interval = interval
        self.source = source

    def add(self, name, t, data, *, key=None, epoch=None, end=None):
        if len(self.records) >= MAX_RECORDS:
            raise ValueError("Replay record budget exceeded. Narrow the selection")
        self.records.append(
            [name, str(len(self.records) if key is None else key), t if epoch is None else epoch, t, end, data]
        )

    def save(self, path, required=()):
        path = Path(path)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        raw = _bytes(
            dict(
                schema=VERSION,
                source_sha256=self.source,
                manifest_sha256=self.selection.verified_digest() if self.selection else None,
                interval_s=self.interval,
                context=self.context,
                records=self.records,
                missing=self.missing,
            )
        )
        digest = _digest(raw)
        review = Replay(raw, digest, self.selection)
        for name in required:
            review.require(name)
        write_output_bytes(path, raw)
        return digest


# The allowlist owns SQL identifiers. Each source retains its original clock fields.
_GROUPS = {
    "flight": (
        "object_state",
        "fsw_input_events",
        "fsw_diagnostic_fields",
        "controller_decisions",
        "actuator_commands",
        "actuator_command_receipts",
        "actuator_realization",
        "knowledge_state",
    ),
    "devices": ("actuator_commands", "actuator_realization", "actuator_device_state", "actuator_command_receipts"),
    "docking": ("object_state", "docking_samples", "events"),
    "resources": (
        "spacecraft_resources",
        "spacecraft_thermal_faces",
        "spacecraft_thermal_nodes",
        "resource_events",
        "resource_limits",
        "resource_loads",
    ),
    "communications": (
        "object_state",
        "coverage_samples",
        "coverage_intervals",
        "coverage_transitions",
        "link_samples",
        "link_windows",
        "link_transitions",
        "ground_access",
        "ground_segment_contacts",
        "ground_segment_packets",
    ),
    "planetary": ("planetary_state", "planetary_thrust"),
}
_CLOCKS = {
    "fsw_input_events": "delivery_time_ns",
    "fsw_diagnostic_fields": "generated_time_ns",
    "actuator_commands": "issued_time_ns",
    "actuator_command_receipts": "received_time_ns",
    "actuator_realization": "interval_start_ns",
    "actuator_device_state": "interval_start_ns",
    "link_windows": "start_s",
    "coverage_intervals": "start_s",
}


def _value(r):
    for key in ("value_real", "value_integer", "value_text", "value_json"):
        if r[key] is not None:
            return r[key]
    return None


def _boundary_ns(seconds):
    # A fixed step accumulated in binary64 can land one representable value
    # either side of a nanosecond stamp. Leave true fractional bounds alone.
    ns = seconds * 1e9
    nearest = round(ns)
    if abs(ns) < 2**53 and abs(nearest / 1e9 - seconds) <= math.ulp(seconds):
        return nearest
    return ns


def _seconds(ns, interval):
    # Retain the original integer in the row and use the selection's exact
    # endpoint for playback when the two clocks denote the same instant.
    for endpoint in interval:
        if ns == _boundary_ns(endpoint):
            return endpoint
    return ns / 1e9


def _navigation(rows, out):
    estimates = {}
    for r in rows:
        ident = (r["object_id"], r["invocation_id"], r["generated_time_ns"])
        row = estimates.setdefault(ident, dict(zip(("object_id", "invocation_id", "generated_time_ns"), ident)))
        name = r["field_name"]
        if name in row:
            raise ValueError("Duplicate navigation field")
        row[name] = _value(r)
    for row in estimates.values():
        t = _seconds(row["generated_time_ns"], out.interval)
        age = row.get("state_age_s")
        epoch = row.get("state_epoch_ticks")
        if epoch is None:
            out.missing["navigation"] = "No state epoch"
            continue
        if age is not None and not math.isclose(t - epoch / 1e9, age, abs_tol=1e-8):
            raise ValueError("Navigation age mismatch")
        if row.get("position_available") and row.get("frame_id") == "OEL/ECI/J2000":
            row["position_eci_km"] = [row[f"position_{i}_m"] / 1000 for i in "xyz"]
        out.add("navigation", t, row, epoch=_seconds(epoch, out.interval))


def _mounts(config, objects):
    result = {}
    for oid in objects:
        orbital = config.get("objects", {}).get(oid, {}).get("specs", {}).get("actuators", {}).get("orbital", {})
        mounts = {}
        for device in orbital.get("rcs_cluster", {}).get("thrusters", []):
            mounts[device["name"]] = dict(
                kind="rcs", position_body_m=device["position_body_m"], direction_body=device["force_direction_body"]
            )
        gimbal = orbital.get("gimbaled_thruster")
        if gimbal:
            mounts["translation"] = dict(
                kind="gimbal",
                position_body_m=gimbal["position_body_m"],
                direction_body=gimbal["neutral_direction_body"],
                max_rate_deg_s=gimbal.get("max_gimbal_rate_deg_s"),
            )
        if mounts:
            result[oid] = mounts
    return result


def _suppress_mated(row):
    for key in row:
        if "force" in key or "load" in key or "torque" in key:
            row[key] = None
    row["unavailable"] = "Hard-mate reactions unmodeled"
    return row


def _docking(root, out, cfg, objects):
    path = root / "docking.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Missing or oversized docking report")
    raw = path.read_bytes()
    d = json.loads(raw)
    summary = d["summary"]
    ports = {k: cfg["simulator"]["docking"][k] for k in ("probe", "receiver")}
    if d["schema_version"] != 1 or any(
        ports[k]["object_id"] != summary[k + "_id"] or summary[k + "_id"] not in objects for k in ports
    ):
        raise ValueError("Docking port mismatch")
    samples = [r for r in d["samples"] if out.interval[0] <= r["time_s"] <= out.interval[1]]
    # The report follows the solver's append order. Substep and grid clocks
    # can differ by one ULP at a boundary. Compare in the same order as SQL.
    samples.sort(key=lambda row: row["time_s"])
    review = [v[-1] for v in out.records if v[0] == "docking_samples"]
    if not samples or len(samples) != len(review):
        raise ValueError("Docking sample mismatch")
    for a, b in zip(samples, review):
        if any(
            a[k] != b[k]
            for k in ("time_s", "phase", "gap_m", "angle_rad", "lateral_m", "interface_force_n", "normal_load_n")
        ):
            raise ValueError("Stale docking report")
        if b["phase"] == "mated":
            _suppress_mated(b)
    peak = max(r["interface_force_n"] for r in d["samples"])
    if peak != summary["peak_sampled_force_n"]:
        raise ValueError("Wrong contact peak")
    if any(not math.isfinite(port["radius_m"]) or port["radius_m"] <= 0 for port in ports.values()):
        raise ValueError("Invalid port radius")
    out.context.update(ports=ports, docking_sha256=_digest(raw), model=summary["model"])
    events = [v[-1] for v in out.records if v[0] == "events"]
    # Multiple report events can match the same review row.
    # Index ordinary SQL rows once. Preserve the original short-circuit
    # behavior on missing or malformed fields and empty event selections.
    event_keys = None
    if events and all(
        type(row) is dict and type(row.get("event_type")) is str
        and type(row.get("time_s")) in (float, int) for row in events
    ):
        event_keys = {(row["event_type"], row["time_s"]) for row in events}
    for i, event in enumerate(d["events"]):
        t = event["time_s"]
        if out.interval[0] <= t <= out.interval[1]:
            if event_keys is None:
                matched = any(r["event_type"] == "docking_" + event["event"] and r["time_s"] == t for r in events)
            else:
                matched = ("docking_" + event["event"], t) in event_keys
            if not matched:
                raise ValueError("Unmatched docking event")
            if event["phase"] == "mated":
                event = _suppress_mated(event)
            out.add("contact", t, event, key=i)


def _links(cfg, out, objects):
    analysis = cfg["outputs"].get("orbital_analysis", {})
    stations = {
        r["id"]: {k: r[k] for k in ("lat_deg", "lon_deg", "alt_km")}
        for r in cfg.get("ground_stations", [])
        if r.get("enabled", True)
    }
    out.context.update(stations=stations, links={}, coverage={})
    for x in analysis.get("directed_links", []):
        ends = []
        for side in ("tx", "rx"):
            oid = x.get(side + "_object_id")
            sid = x.get(side + "_ground_station_id")
            if oid in objects and not sid:
                ends.append(["object", oid])
            elif sid and sid in stations and not oid:
                ends.append(["station", sid])
            else:
                break
        if len(ends) == 2:
            out.context["links"][x["analysis_id"]] = ends
    for x in analysis.get("coverage", []):
        if x["source_object_id"] in objects:
            out.context["coverage"][x["analysis_id"]] = x


def _orientations(cfg, out):
    stations = out.context["stations"]
    frames = cfg["simulator"].get("frames", {})
    if (
        stations
        and frames.get("model") == "simple_gmst"
        and frames.get("time_scale_model") == "utc_only"
        and out.context["initial_jd_utc"] is not None
    ):
        from sim.dynamics.orbit.frames import eci_to_ecef_rotation
        from sim.imaging.geometry import EarthPoint

        for station in stations.values():
            station["position_ecef_km"] = EarthPoint(
                station["lat_deg"], station["lon_deg"], station["alt_km"]
            ).ecef_km.tolist()
        times = sorted(
            {t for n, _, _, t, _, _ in out.records if n in ("object_state", "ground_segment_contacts", "link_samples")}
        )
        for t in times:
            out.add(
                "earth_orientation",
                t,
                dict(ecef_to_eci=eci_to_ecef_rotation(t, out.context["initial_jd_utc"]).T.tolist()),
            )


def _read(w, table, out, objects, *, schema=None):
    if schema is None:
        schema = w.schema()
    definition = schema["tables"].get(table)
    if not definition:
        out.missing[table] = "Table unavailable in this review"
        return []
    cols = definition["columns"]
    names = {c["name"] for c in cols}
    clock = _CLOCKS.get(table, "time_s")
    scale = 10**9 if clock.endswith("_ns") else 1
    if clock not in names:
        raise ValueError(f"Unsupported clock for {table}")
    _units(schema, table, **{clock: "ns" if scale != 1 else "s"})
    left, right = out.interval
    params = [_boundary_ns(left), _boundary_ns(right)] if scale != 1 else [left, right]
    where = f"{clock} BETWEEN ? AND ?"
    if table in ("link_windows", "coverage_intervals", "actuator_realization"):
        finish = "interval_end_ns" if scale != 1 else "end_s"
        where = f"{finish}>? AND {clock}<=?"
        if table == "actuator_realization":
            where += f" AND {clock}<?"
            params.append(params[1])
    elif table == "actuator_device_state" and "actuator_realization" in schema["tables"]:
        # Match the parent interval's strict overlap even if its recorded
        # start precedes the first selected sample.
        where = (
            "(object_id, actuator_id, interval_start_ns) IN ("
            "SELECT object_id, actuator_id, interval_start_ns FROM actuator_realization "
            "WHERE interval_end_ns > ? AND interval_start_ns < ?)"
        )
    if table == "fsw_diagnostic_fields":
        where += " AND topic='oel.navigation_state.v1'"
    if table == "events":
        where += " AND source='docking_dynamics'"
    if "object_id" in names and table != "events":
        where += " AND object_id IN (" + ",".join("?" for _ in objects) + ")"
        params.extend(objects)
    order = [clock] + [
        c["name"] for c in cols if c.get("primary_key") and c["name"].isidentifier() and c["name"] != clock
    ]
    query = f"SELECT * FROM {table} WHERE {where} ORDER BY {','.join(order)}"
    if table == "fsw_input_events":
        # A short high-rate docking run can exceed the per-response byte budget.
        # Delivery time plus the packet primary key is a total order in this frozen store.
        rows = []
        while True:
            page = _rows(w, query + " LIMIT 1000 OFFSET ?", (*params, len(rows)))
            rows.extend(page)
            if len(rows) > MAX_ROWS:
                raise ValueError(f"Incomplete retrieval. Limit is {MAX_ROWS} rows per query")
            if len(page) < 1000:
                break
    else:
        rows = _rows(w, query, tuple(params))
    if not rows:
        out.missing[table] = "No recorded rows in this selection"
    else:
        out.context["units"][table] = {c["name"]: c["unit"] for c in cols if c.get("unit")}
    return rows


def _export_tables(w, out, groups, objects):
    states = defaultdict(dict)
    # snapshot() pins both SQLite and the sidecar for this whole export.
    # Resolve column metadata once and still check each table's clock unit.
    schema = w.schema()
    for table in dict.fromkeys(t for g in groups for t in _GROUPS[g]):
        rows = _read(w, table, out, objects, schema=schema)
        if table == "fsw_diagnostic_fields":
            _navigation(rows, out)
            continue
        clock = _CLOCKS.get(table, "time_s")
        for r in rows:
            t = _seconds(r[clock], out.interval) if clock.endswith("_ns") else r[clock] / 1
            epoch = t
            end = None
            if table == "knowledge_state" and (r["target_id"] not in objects or r["observer_id"] not in objects):
                continue
            if table == "fsw_input_events":
                epoch = _seconds(r["source_time_ns"], out.interval) if r["source_time_ns"] is not None else t
                if r["detail_json"] is None:
                    out.missing["measurement_payload"] = "Only packet headers recorded"
            if table == "ground_segment_packets":
                epoch = r["measurement_time_s"]
                if r["received_time_s"] is not None:
                    t = max(t, r["received_time_s"])
                if t > out.interval[1]:
                    continue
            if table == "actuator_device_state":
                states[(r["object_id"], r["actuator_id"], r["interval_start_ns"])][r["field_name"]] = dict(
                    value=_value(r), unit=r["unit"]
                )
            if table == "actuator_realization":
                end = _seconds(r["interval_end_ns"], out.interval)
                r["force_frame"] = "unknown"
                for prefix in ("requested", "realized"):
                    f = [r[f"{prefix}_force_{i}_n"] for i in "xyz"]
                    r[prefix + "_norm_n"] = None if None in f else math.hypot(*f)
            if table in ("coverage_intervals", "link_windows"):
                end = r["end_s"]
                if end == t:
                    end = None
            if table.startswith("link_") or table.startswith("coverage_"):
                field = "links" if table.startswith("link_") else "coverage"
                if r["analysis_id"] not in out.context[field]:
                    continue
            if table.startswith("planetary_"):
                env = out.context["environment"]
                if r["origin_center_id"] != env["origin_center_id"] or r["inertial_axes"] != "J2000":
                    raise ValueError("Mixed planetary centers or axes")
            out.add(table, max(t, out.interval[0]), r, epoch=epoch, end=end)
    if "flight" in groups and not any(r[0] == "navigation" for r in out.records):
        out.missing["navigation"] = "No onboard navigation estimates in this window"
    for name, _, _, _, _, row in out.records:
        if name == "actuator_realization":
            key = row["object_id"], row["actuator_id"], row["interval_start_ns"]
            if key in states:
                row["device"] = states[key]
                mount = out.context["mounts"].get(key[0], {}).get(key[1])
                if mount and ("valve_open" if mount["kind"] == "rcs" else "gimbal_pitch") in states[key]:
                    row["force_frame"] = "body"


def export_replay(run, destination, *, groups, selection=None, required=()):
    """Pin named groups from a completed run, optionally bound to an Earth scene."""
    groups = tuple(groups)
    root = Path(run).absolute()
    if Path(destination).resolve().is_relative_to(root.resolve()) or not groups or set(groups) - _GROUPS.keys():
        raise ValueError("Choose supported groups and a fresh output outside the run")
    if selection is not None and selection._root != root:
        raise ValueError("Use the original run selection")
    with snapshot(root, selection.source if selection else None) as (w, identity):
        meta = _one(w, "SELECT config_json,config_sha256 FROM run_metadata")
        if _digest(meta["config_json"].encode()) != meta["config_sha256"]:
            raise ValueError("Configuration identity mismatch")
        cfg = json.loads(meta["config_json"])
        objects = (
            selection.objects
            if selection
            else tuple(
                r["object_id"] for r in _rows(w, "SELECT object_id FROM objects WHERE enabled=1 ORDER BY object_id")
            )
        )
        times = _one(w, "SELECT min(time_s) AS first,max(time_s) AS last FROM time_samples")
        interval = selection.interval_s if selection else (times["first"], times["last"])
        sim = cfg["simulator"]
        context = dict(
            clock="UTC elapsed"
            if sim.get("initial_jd_utc") and sim.get("frames", {}).get("time_scale_model") == "utc_only"
            else "simulation seconds",
            initial_jd_utc=sim.get("initial_jd_utc"),
            schema_sha256=identity[1],
            config_sha256=meta["config_sha256"],
            objects=objects,
            groups=list(groups),
            units={},
            calibration="simulation",
            mounts={},
            role="recorded review",
        )
        out = _Writer(identity[0], interval, context, selection)
        if "devices" in groups:
            context["mounts"] = _mounts(cfg, objects)
        if "planetary" in groups:
            env = _one(w, "SELECT * FROM planetary_environment")
            prov = json.loads(env.pop("provenance_json"))
            if prov["environment_sha256"] != env["environment_sha256"] or env["inertial_axes"] != "J2000":
                raise ValueError("Planetary environment mismatch")
            if selection is not None or any("object_state" in _GROUPS[k] for k in groups):
                raise ValueError("Keep planetary trajectories separate from Earth ECI selections")
            context.update(
                clock=prov["elapsed_time_scale"],
                axes="J2000",
                origin_center_id=env["origin_center_id"],
                environment=env,
                provenance=prov,
            )
        if any("object_state" in _GROUPS[k] for k in groups):
            frames = {r["object_id"]: r["state_frame"] for r in _rows(w, "SELECT * FROM object_state_frame")}
            if any(frames.get(oid) != "eci" for oid in objects):
                raise ValueError("Earth replay requires ECI states")
            context.update(axes="ECI", origin="Earth", attitude_enabled=sim["dynamics"]["attitude"]["enabled"])
        if "communications" in groups:
            _links(cfg, out, objects)
        _export_tables(w, out, groups, objects)
        if "docking" in groups:
            _docking(root, out, cfg, objects)
        if "communications" in groups and context["stations"]:
            _orientations(cfg, out)
        if "planetary" in groups:
            _planetary_rotation(out)
    return out.save(destination, required)


def _planetary_rotation(out):
    from sim.dynamics.planetary.frames import PreparedRotation

    p = out.context["provenance"]
    model = p["gravity_frame"]
    if (
        model["body_id"] != p["body"]["body_id"]
        or model["time_scale"] != "TDB"
        or p["elapsed_time_scale"] != "TAI_seconds"
    ):
        raise ValueError("Incompatible planetary clock or body")
    rotation = PreparedRotation(
        model["frame_id"],
        model["body_id"],
        model["definition"],
        p["initial_jd_utc"],
        assumed_tai_minus_utc_s=model.get("assumed_tai_minus_utc_s"),
    )
    for t in sorted({t for name, _, _, t, _, _ in out.records if name == "planetary_state"}):
        matrix, _ = rotation.evaluate(t)
        out.add(
            "body_orientation",
            t,
            dict(j2000_to_body=matrix.tolist(), tdb_s=rotation.elapsed_tdb_s(t), frame_id=model["frame_id"]),
        )


def export_actuator_bench(realizations, destination, *, object_id):
    """Export OEL hardware bench intervals without inventing model registration."""
    from sim.actuators.physical import ActuatorRealization

    rows = []
    latest = {}
    for item in realizations:
        if not isinstance(item, ActuatorRealization) or item.interval_start_ns < latest.get(item.actuator_id, 0):
            raise ValueError("Use ordered OEL hardware realizations")
        latest[item.actuator_id] = item.interval_end_ns
        row = dict(
            object_id=object_id,
            actuator_id=item.actuator_id,
            interval_start_ns=item.interval_start_ns,
            interval_end_ns=item.interval_end_ns,
            force_frame="unknown",
            saturated=bool(item.saturated),
            mass_flow_kg_s=item.mass_flow_kg_s,
            demand_mode=item.demand_mode.value,
            device={v.name: dict(value=v.value, unit=v.unit) for v in item.device_state},
        )
        command = item.source_command_id
        if command is not None:
            row.update(
                command_source_id=command.source_id, command_boot_id=command.boot_id, command_sequence=command.sequence
            )
        for kind in ("realized", "requested"):
            f = getattr(item, kind + "_force_n")
            torque = getattr(item, kind + "_torque_n_m")
            row.update({f"{kind}_force_{i}_n": v for i, v in zip("xyz", f, strict=True)})
            row.update({f"{kind}_torque_{i}_n_m": v for i, v in zip("xyz", torque, strict=True)})
            row[kind + "_norm_n"] = math.hypot(*f)
        rows.append(row)
    if not rows:
        raise ValueError("Empty actuator bench")
    out = _Writer(
        _digest(_bytes(rows)),
        (0.0, max(latest.values()) / 1e9),
        dict(
            role="OEL hardware bench",
            clock="simulation seconds",
            mounts={},
            objects=[object_id],
            calibration="simulation",
        ),
    )
    for row in rows:
        out.add("actuator_realization", row["interval_start_ns"] / 1e9, row, end=row["interval_end_ns"] / 1e9)
    return out.save(destination)
