"""Compile discrete, source-bound views. Only the current projection reaches the renderer."""

from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path

from sim.plotting.animation_quality import animation_time_decimal_places, fixed_time_text_width, format_animation_time
from sim.review.od import _digest, _number
from sim.review.playback_timing import HISTORY, read_history, schedule, select_revision
from sim.review.spatial_camera import project
from sim.review.spatial_geometry import check_frame_labels, compile_spatial
from sim.review.visual_evidence import MAX_BYTES, MAX_LAYERS, MAX_SOURCES, Table
from sim.review.visual_presentation import caption, validate_style
from sim.review.visual_science import check_claims, compile_layer
from sim.review.visual_snapshot import SCHEMA
from sim.review.visual_transforms import _column, _filters, identifier, shape

PLAN = "oel.visualization.playback.v1"


def _history(packet):
    return isinstance(packet, dict) and isinstance(packet.get("data"), dict) and packet["data"].get("schema") == HISTORY


def _sources(spec, packets):
    from sim.review.visualization import _bind

    declared = spec["sources"]
    if not isinstance(declared, dict) or not 1 <= len(declared) <= MAX_SOURCES or declared.keys() != packets.keys():
        raise ValueError("Bind exactly the declared playback sources")
    spatial = {layer["source"] for panel in spec["panels"] if panel["type"] != "cartesian" for layer in panel["layers"]}
    sources = {}
    for name, packet in packets.items():
        identifier(name)
        if isinstance(packet, Path):
            spatial.add(name)  # Read event boundaries for time series as well as trajectories.
        if _history(packet):
            shape(declared[name], "table sha256")
            history = read_history(packet)
            if declared[name] != dict(table=history[0][0]["product"], sha256=packet["sha256"]):
                raise ValueError("Use the bound branch digest and product table")
            sources[name] = history
        else:
            bound, tables = _bind({name: declared[name]}, {name: packet}, spatial)
            sources[name] = [(bound[name], tables[name])]
    return sources


def _check_clock(meta, table, clock, branch):
    field = clock["field"]
    if "mode" in meta and meta["mode"] != clock["mode"]:
        raise ValueError("Preserve the recorded vintage mode")
    if branch:
        if field not in ("investigation_time", "hypothesis_revision", "computational_budget"):
            raise ValueError("Select a revision, receipt or budget clock for a history")
        return
    if field in ("investigation_time", "hypothesis_revision", "computational_budget"):
        raise ValueError("Supply a verified revision_history with completion receipts")
    if field == "forecast_horizon":
        if meta.get("product") != "forecast_comparison":
            raise ValueError("A forecast requires one issued comparison with horizon_s")
        return
    if field == "simulation_time":
        if clock["mode"] == "as_issued" and meta["schema"] != SCHEMA:
            raise ValueError("Completed histories are retrospective. Use observation_cutoff for late data")
        if not {"simulation_time", "time_s"}.intersection(table.fields):
            raise ValueError("No recorded simulation time")
        return
    if meta["schema"] == SCHEMA:
        raise ValueError("Use acquisition and availability evidence for cutoff playback, not a single issued forecast")
    for key in ("time_s", "available_s"):
        if key not in table.fields or table.fields[key]["unit"] != "s":
            raise ValueError("Observation cutoff requires acquisition time_s and available_s in seconds")
    for r in table.rows:
        _number(r["time_s"], r["available_s"])
        if r["available_s"] < r["time_s"]:
            raise ValueError("Availability cannot precede acquisition")


def _check_spec(spec, packets):
    shape(spec, "schema sources clock playback layout outputs panels", "title style camera")
    if spec["schema"] != "oel.visualization.v1" or spec["outputs"] != ["mp4"]:
        raise ValueError("Use oel.visualization.v1 and outputs [mp4]. Use seek for PNG stills")
    if "title" in spec:
        caption(spec["title"])
    shape(spec.get("style", {}), "", "theme")
    if spec.get("style", {}).get("theme", "light") not in ("light", "dark"):
        raise ValueError("Use a light or dark theme")
    shape(spec["layout"], "columns")
    panels = spec["panels"]
    columns = spec["layout"]["columns"]
    if (
        not isinstance(panels, list)
        or type(columns) is not int
        or not 1 <= columns <= 2
        or not columns <= len(panels) <= 2 * columns
    ):
        raise ValueError("Use a playback grid of at most two columns by two rows")
    ids = set()
    used = set()
    count = 0
    for panel in panels:
        spatial = panel.get("type") in ("spatial_2d", "spatial_3d")
        shape(
            panel,
            "type id layers sync" + (" aspect frame" if spatial else ""),
            "title " + ("camera plane" if spatial else "x_label y_label"),
        )
        if not spatial and panel["type"] != "cartesian" or identifier(panel["id"]) in ids:
            raise ValueError("Use unique Cartesian or spatial panels")
        ids.add(panel["id"])
        for k in ("title", "x_label", "y_label"):
            if k in panel:
                caption(panel[k])
        sync = panel["sync"]
        shape(sync, "show xlim ylim", "trail_s")
        if sync["show"] not in ("history", "current", "trail") or ("trail_s" in sync) != (sync["show"] == "trail"):
            raise ValueError("Use history, current, or trail with trail_s")
        if "trail_s" in sync:
            _number(sync["trail_s"])
            if sync["trail_s"] <= 0 or spec["clock"]["field"] not in (
                "simulation_time",
                "observation_cutoff",
                "forecast_horizon",
            ):
                raise ValueError("Trails require a positive window on a physical seconds clock")
        for key in ("xlim", "ylim"):
            pair = sync[key]
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("Declare fixed xlim and ylim pairs")
            _number(*pair)
            if pair[0] >= pair[1]:
                raise ValueError("Use increasing fixed bounds")
        if not isinstance(panel["layers"], list) or not panel["layers"]:
            raise ValueError("Supply nonempty layers")
        for layer in panel["layers"]:
            count += 1
            used.add(identifier(layer["source"]))
            if layer["source"] != panel["layers"][0]["source"]:
                raise ValueError("Use separate synchronized panels for distinct sources")
            if spatial:
                if layer["mark"] not in (
                    "trajectory",
                    "point",
                    "body",
                    "vector",
                    "ellipsoid",
                    "plane",
                    "surface",
                    "mesh",
                    "volume",
                ):
                    raise ValueError("Unsupported spatial playback mark")
                if set(layer).intersection(("group", "color", "highlight")):
                    raise ValueError("Select each object with where and use separate labeled layers")
            else:
                shape(layer, "source mark x y", "label where window_s style max_gap_s wrap units")
                if layer["mark"] not in ("line", "point"):
                    raise ValueError("Use point or line for Cartesian playback")
            validate_style(layer)
    if count > MAX_LAYERS or used != set(packets):
        raise ValueError("Use each playback source and at most 16 layers")
    if "camera" in spec and not any(p["type"] == "spatial_3d" and "camera" not in p for p in panels):
        raise ValueError("Unused shared camera")


def _tick_format(ticks, prepared):
    # Freeze precision from the declared clock, never from visible data.
    # A caller may edit the tick list between yields. Validated numbers
    # are immutable, so reuse only while the same entries remain in order.
    if prepared is not None and "tick_format" in prepared:
        previous, formatting = prepared["tick_format"]
        if len(previous) == len(ticks) and all(a is b for a, b in zip(previous, ticks)):
            return formatting
    formatting = None
    if any(isinstance(t, float) for t in ticks):
        places = animation_time_decimal_places(ticks)
        formatting = places, fixed_time_text_width(ticks, decimal_places=places)
    if prepared is not None:
        prepared["tick_format"] = (tuple(ticks), formatting)
    return formatting


def _tick_field(table, field):
    if field == "forecast_horizon":
        return "horizon_s"
    if field == "observation_cutoff":
        return "available_s"
    return "simulation_time" if "simulation_time" in table.fields else "time_s"


def _rows_by_tick(table, field):
    """Index exact clock matches in source order, validating even unrequested epochs."""
    axis = _tick_field(table, field)
    by_tick = {}
    for row in table.rows:
        value = row[axis]
        _number(value)
        by_tick.setdefault(value, []).append(row)
    return by_tick


def _subset(table, field, tick, sync, secondary, branch):
    axis = _tick_field(table, field)
    selected = []
    active = []
    for r in table.rows:
        value = tick if branch else r[axis]
        if not branch:
            _number(value)
            if value > tick or sync["show"] == "current" and value != tick:
                continue
            if sync["show"] == "trail" and value < tick - sync["trail_s"]:
                continue
        if secondary and r.get(secondary["field"]) != secondary["value"]:
            continue
        if value == tick:
            active.append(len(selected))
        selected.append(r)
    return Table(table.fields, selected, table.paired), active


def _layer(layer, meta, table, active, spatial):
    name = layer["source"]
    axis = "simulation_time" if "simulation_time" in table.fields else "time_s"
    check = dict(layer, x=axis) if spatial else layer
    rows = _filters(check, table)
    if spatial:
        for k in layer["xyz"]:
            _column(table, k, "number")
        units = ["km"] * 3
    else:
        units = [layer.get("units", {}).get(k, _column(table, layer[k], "number")["unit"]) for k in ("x", "y")]
    if not rows:
        return dict(rows=[], units=units, active=[], keys=[], visible=0, missing=0, pending=0)
    if (
        not spatial
        and all(r.get(layer["y"]) is None for _, r in rows)
        and not all(r.get("status") == "pending" for _, r in rows)
    ):
        from sim.review.visual_transforms import _display

        values = dict(
            rows=[[i, _display(r[layer["x"]], table.fields[layer["x"]], units[0]), None] for i, r in rows],
            indices=[i for i, _ in rows],
            units=units,
            visible=0,
            missing=len(rows),
        )
    else:
        values = compile_spatial(layer, {name: table}, {name: meta}) if spatial else compile_layer(layer, {name: table})
    if "segments" in values:
        breaks = meta.get("breaks_s", [])
        time_key = axis if spatial else layer["x"]
        parts = []
        for segment in values["segments"]:
            last = None
            for i in segment:
                epoch = table.rows[i][time_key]
                if last is None or epoch <= last or bisect_right(breaks, epoch) != bisect_right(breaks, last):
                    parts.append([])
                parts[-1].append(i)
                last = epoch
        values["segments"] = parts
    if spatial and len(set(values["objects"])) > 1:
        raise ValueError("Use one spatial object per layer. Filter with where")
    chosen = set(active)
    values["active"] = [r[0] for r in values["rows"] if r[0] in chosen and None not in r]
    values["pending"] = sum(r.get("status") == "pending" for _, r in rows)
    values["keys"] = [
        {
            k: table.rows[i][k]
            for k in (
                "candidate_id",
                "object_id",
                "measurement_id",
                "node_id",
                "status",
                "time_s",
                "simulation_time",
                "horizon_s",
                "available_s",
                "chief_id",
                "deputy_id",
                "segment",
            )
            if k in table.rows[i]
        }
        for i in values["indices"]
    ]
    return values


def _spatial(panel, items, default, tick, field):
    # Fit and clipping must never depend on an unseen extent. A tracked pose
    # is resolved only at an actual sample and never carried across a gap.
    if panel["type"] == "spatial_3d":
        camera = panel.get("camera", default)
        if (
            not isinstance(camera, dict)
            or "distance_km" not in camera
            or not ("focus_km" in camera or "track" in camera)
        ):
            raise ValueError("Declare camera distance_km and either focus_km or track for playback")
        _number(camera["distance_km"])
        if "track" in camera:
            track = camera["track"]
            shape(track, "layer object_id")
            if field != "simulation_time":
                raise ValueError("Camera tracking requires simulation_time")
            camera = dict(camera, track=dict(track, time_s=tick))
        camera = dict(camera, far_km=camera.get("far_km", 2 * camera["distance_km"]))
        panel = dict(panel, camera=camera)
    present = [item for item in items if item["rows"]]
    if "track" in panel.get("camera", {}) and len(present) != len(items):
        raise ValueError("A tracked pose requires all selected layers at this tick")
    if not present:
        return None
    camera = project(panel, present)
    for item in present:
        points = [xy for _, xy in item["projected"]]
        for key in ("corners", "tips", "silhouette"):
            points.extend(item.get(key, []))
        for ring in item.get("sections", []):
            points.extend(ring)
        _bounds(panel, points)
    return camera


def _bounds(panel, points):
    for point in points:
        if point is None:
            continue
        for value, axis in zip(point, ("xlim", "ylim"), strict=True):
            lo, hi = panel["sync"][axis]
            if value is not None and not lo <= value <= hi:
                raise ValueError(f"Visible value outside {axis}. Declare wider fixed bounds")


def _state(spec, sources, tick, event, *, visible_tables=None, prepared=None):
    clock = spec["clock"]
    field = clock["field"]
    playback = spec["playback"]
    secondary = playback.get("secondary")
    info = dict(
        clock=clock, tick=tick, event=event, secondary=secondary, unit="s", panels={}, cameras={}, vintage={}, roles={}
    )
    if isinstance(tick, (float, int)):
        formatting = _tick_format(playback["ticks"], prepared)
        if formatting is not None:
            places, width = formatting
            info["tick_text"] = format_animation_time(tick, decimal_places=places, width=width)
    if field == "hypothesis_revision":
        info["unit"] = "revision"
    if field == "computational_budget":
        info["unit"] = dict(
            attempts="attempts", wall_s="s", cost=sources[next(iter(sources))][0][0]["resource"]["cost_unit"]
        )[clock["resource"]]
    for panel in spec["panels"]:
        name = panel["layers"][0]["source"]
        history = sources[name]
        branch = "resource" in history[0][0]
        record = select_revision(history, clock, playback["ticks"], tick) if branch else history[0]
        meta, table = record or history[0]
        if record:
            info["roles"][name] = meta["role"]
        if record and meta["schema"] == SCHEMA:
            info["vintage"][name] = {
                k: meta[k] for k in ("revision", "parent", "issued_s", "cutoff_s", "receipt_s", "resource") if k in meta
            }
        if not record:
            table = Table(table.fields, [])
        if not branch and panel["sync"]["show"] == "current" and prepared is not None and "current" in prepared:
            current = prepared["current"]
            if name not in current:
                current[name] = _rows_by_tick(table, field)
            table = Table(table.fields, current[name].get(tick, []), table.paired)
        sub, active = _subset(table, field, tick, panel["sync"], secondary, branch)
        spatial = panel["type"] != "cartesian"
        if visible_tables is not None:
            visible_tables[panel["id"]] = sub
        items = [_layer(layer, meta, sub, active, spatial) for layer in panel["layers"]]
        key = panel["id"]
        if any(item["units"] != items[0]["units"] for item in items):
            raise ValueError("Use matching units within synchronized panels")
        if spatial:
            camera = _spatial(panel, items, spec.get("camera"), tick, field)
            if camera:
                info["cameras"][key] = camera
        else:
            for item in items:
                _bounds(panel, (r[1:] for r in item["rows"]))
        info["panels"][key] = items
    if field == "observation_cutoff":
        # A release may refer to an older epoch. Absence here is only a
        # statement about the visible selection, never a prediction of loss.
        records = [key for items in info["panels"].values() for item in items for key in item["keys"]]
        arrivals = sorted({r["time_s"] for r in records if r["available_s"] == tick})
        info["observation"] = dict(
            acquisition_at_tick_visible=any(r["time_s"] == tick for r in records),
            released_acquisition_s=arrivals[:8],
            released_epoch_count=len(arrivals),
        )
    check_frame_labels(spec, info["cameras"])
    # Keep aliases, projection and presentation. Whole-movie hashes, later
    # event labels and the frame count must not enter an individual state.
    info["view"] = {k: spec[k] for k in ("title", "style", "panels", "layout") if k in spec}
    return dict(state_id=_digest(info), **info)


def _prepare(spec, packets):
    frames = schedule(spec.get("clock"), spec["playback"])
    _check_spec(spec, packets)
    sources = _sources(spec, packets)
    secondary = spec["playback"].get("secondary")
    if secondary is not None:
        shape(secondary, "field value")
        if secondary["field"] not in (
            "object_id",
            "candidate_id",
            "node_id",
            "time_s",
            "simulation_time",
            "horizon_s",
            "deputy_id",
        ):
            raise ValueError("Use an exact secondary identity or epoch filter")
    for name, history in sources.items():
        for meta, table in history:
            _check_clock(meta, table, spec["clock"], _history(packets[name]))
            if secondary:
                _filters({"where": {secondary["field"]: secondary["value"]}}, table)
            for panel in spec["panels"]:
                for layer in panel["layers"]:
                    if layer["source"] == name:
                        check_claims(
                            layer,
                            table,
                            [
                                spec.get("title"),
                                panel.get("title"),
                                layer.get("label"),
                                panel.get("x_label"),
                                panel.get("y_label"),
                            ],
                        )
    if len(sources) > 1:
        if len({packets[k]["sha256"] if _history(packets[k]) else h[0][0]["sha256"] for k, h in sources.items()}) != 1:
            raise ValueError("Synchronize tables from the same evidence or use one source")
    costs = sum(max(len(t.rows) for _, t in sources[layer["source"]]) for p in spec["panels"] for layer in p["layers"])
    if costs * len(frames) > 2_000_000:
        raise ValueError("Narrow playback to at most two million source row visits")
    return frames, sources


def compile_playback(spec, packets):
    frames, sources = _prepare(spec, packets)
    fps = spec["playback"]["fps"]
    present = set()
    # Reuse exact-time buckets only during this synchronous compilation. Replay
    # may yield to a caller with access to mutable packet rows between frames.
    prepared = {"current": {}}
    for frame in frames:
        if frame["hold"]:
            frame["state_id"] = frames[frame["index"] - 1]["state_id"]
            continue
        state = _state(spec, sources, frame["tick"], frame["event"], prepared=prepared)
        frame["state_id"] = state["state_id"]
        if "observation" in state:
            frame["observation"] = state["observation"]
        for name, items in state["panels"].items():
            present.update((name, j) for j, s in enumerate(items) if s["visible"] or s["pending"])
    if len(present) != sum(len(p["layers"]) for p in spec["panels"]):
        raise ValueError("A layer is unavailable throughout playback. Check the window, filters and clock")
    data = dict(
        schema=PLAN,
        compiler="1.7-dev.4",
        spec=spec,
        bindings={
            k: dict(sha256=packets[k]["sha256"] if _history(packets[k]) else h[0][0]["sha256"])
            for k, h in sources.items()
        },
        frames=frames,
        frame_count=len(frames),
        duration_s=len(frames) / fps,
        seek="exact",
    )
    raw = json.dumps(data, allow_nan=False, sort_keys=True, indent=2)
    if len(raw.encode()) + 1 > MAX_BYTES:
        raise ValueError("Playback exceeds plan size")
    frozen = json.loads(raw)
    return dict(data=frozen, sha256=_digest(frozen))


def states(checked, packets, *, index=None):
    """Iterate bounded frames or seek directly. Check each against its planned visible identity."""
    data = checked["data"]
    spec = data["spec"]
    frames, sources = _prepare(spec, packets)
    if index is not None and (type(index) is not int or not 0 <= index < len(frames)):
        raise ValueError("Choose an exact zero-based frame index")
    previous = None
    prepared = {}
    for frame in frames if index is None else [frames[index]]:
        if not frame["hold"] or previous is None:
            event = next(f["event"] for f in frames if f["tick"] == frame["tick"])
            previous = _state(spec, sources, frame["tick"], event, prepared=prepared)
        if previous["state_id"] != data["frames"][frame["index"]]["state_id"]:
            raise ValueError("Playback state no longer reproduces")
        yield previous


def seek(saved, packets, *, expected_sha256, index=None, tick=None):
    """Select one exact clock value or encoded index, without nearest-frame substitution."""
    from sim.review.visualization import verify_plan

    checked = verify_plan(saved, packets, expected_sha256=expected_sha256)
    if checked["data"]["schema"] != PLAN:
        raise ValueError("Seek requires a playback plan")
    if (tick is None) == (index is None):
        raise ValueError("Choose exactly one playback tick or frame index")
    if tick is not None:
        if checked["data"]["spec"]["clock"]["field"] == "hypothesis_revision":
            caption(tick)
        else:
            _number(tick)
        index = next((f["index"] for f in checked["data"]["frames"] if f["tick"] == tick), None)
        if index is None:
            raise ValueError("No exact tick in this plan. Inspect the frame map")
    return next(states(checked, packets, index=index))
