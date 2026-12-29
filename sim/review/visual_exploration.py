"""Compile linked views from existing static and playback projections, with a field allowlist."""

from __future__ import annotations

import json
from copy import deepcopy

from sim.plotting.playback_view import _headings, _labels
from sim.plotting.scientific_marks import COLORS
from sim.review.linked_state import selection
from sim.review.od import _digest, _number
from sim.review.spatial_camera import project
from sim.review.visual_evidence import MAX_BYTES
from sim.review.visual_transforms import UNITS, _column, identifier, shape

SCHEMA = "oel.visualization.linked.v1"
CAPABILITIES = dict(
    schema=SCHEMA,
    offline=["html", "embed"],
    frozen=["png", "svg", "mp4"],
    static=["point", "line", "errorbar", "trajectory"],
    playback=["point", "line", "trajectory"],
    actions="select brush filter mode summary legend camera zoom note reason seek reset".split(),
    max_projected_rows=50000,
    max_actions=256,
    guidance="Add explore with key (array of identity fields), optional row_key, filters and actions. See docs/agent-custom-plots.md.",
)
_EPOCH = ("time_s", "simulation_time", "horizon_s")


def _columns(names):
    if (
        not isinstance(names, list)
        or len(names) > 8
        or not all(isinstance(k, str) for k in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Use a list of up to eight distinct field names")
    for k in names:
        if identifier(k) in ("__proto__", "prototype", "constructor"):
            raise ValueError("Reserved field name")


def _validate(spec, packets):
    if set(spec.get("sources", {})) != set(packets) or any(
        set(v) != {"table", "sha256"} and "product" not in v for v in spec.get("sources", {}).values()
    ):
        raise ValueError(
            f"Copy sources from example_spec with the bound aliases {list(packets)}, table and sha256. Use the alias for layer.source"
        )
    if not isinstance(spec.get("layout"), dict) or set(spec["layout"]) != {"columns"}:
        raise ValueError(
            'A linked layout needs exactly {"columns": 1} or {"columns": 2}. Use explicit panel id, type and layers'
        )
    options = spec["explore"]
    shape(options, "key", "row_key filters weight actions include through")
    for field in ("key", "row_key", "filters"):
        _columns(options.get(field, []))
    if not options["key"]:
        raise ValueError("Specify at least one scientific identity field")
    outputs = spec["outputs"]
    if (
        not isinstance(outputs, list)
        or not outputs
        or len(set(outputs)) != len(outputs)
        or not set(outputs) <= set(CAPABILITIES["offline"] + CAPABILITIES["frozen"])
    ):
        raise ValueError("Choose distinct html, embed, png, svg or mp4 outputs")
    movie = "playback" in spec
    if "mp4" in outputs and not movie:
        raise ValueError("MP4 needs a V4 playback schedule and synchronized panels")
    if "through" in options and not movie:
        raise ValueError("Use through only with playback")
    base = {k: v for k, v in spec.items() if k != "explore"}
    shape(base, "schema sources layout outputs panels", "title style clock playback camera")
    shape(base.get("style", {}), "", "theme")
    cols = base["layout"]["columns"]
    if type(cols) is not int or not 1 <= cols <= 2 or not cols <= len(base["panels"]) <= 2 * cols:
        raise ValueError("Use a linked grid of at most two rows by two columns")
    if (
        movie
        and base["clock"]["mode"] == "as_issued"
        and base["clock"]["field"]
        in ("observation_cutoff", "investigation_time", "hypothesis_revision", "computational_budget")
    ):
        if "through" not in options:
            raise ValueError("Declare explore.through as the last authorized tick. Never distribute future data")
    if "through" in options and (
        isinstance(options["through"], bool) or options["through"] != base["playback"]["ticks"][-1]
    ):
        raise ValueError("End playback ticks at the declared through boundary")
    for panel in base["panels"]:
        if not isinstance(panel, dict) or not {"type", "id", "layers"} <= panel.keys():
            raise ValueError("Each linked panel needs id, type (e.g. cartesian) and layers")
        _columns([panel["id"]])
        spatial = panel["type"] != "cartesian"
        shape(
            panel,
            "id type layers" + (" sync" if movie else "") + (" frame aspect" if spatial else ""),
            "title " + ("plane camera" if spatial else "x_label y_label"),
        )
        for layer in panel["layers"]:
            if layer["mark"] not in CAPABILITIES["playback" if movie else "static"]:
                raise ValueError("Linked views support raw points, lines, trajectories and static error bars")
            shape(
                layer,
                "source mark " + ("xyz" if spatial else "x y"),
                "label style where window_s max_gap_s"
                + ("" if spatial else " units wrap")
                + (" interval lower upper" if layer["mark"] == "errorbar" else ""),
            )
            shape(layer.get("style", {}), "", "color size width")
    return dict(base, outputs=["mp4"] if movie else ["png"])


def _projections(base, packets):
    from sim.review.visual_playback import _prepare, _state
    from sim.review.visualization import _bind, plan

    if "playback" in base:
        schedule, sources = _prepare(base, packets)
        bindings = {
            k: dict(
                sha256=base["sources"][k].get("sha256", h[0][0]["sha256"]),
                table=base["sources"][k].get("table", base["sources"][k].get("product")),
            )
            for k, h in sources.items()
        }
        prepared = {}
        for frame in schedule:
            if frame["hold"]:
                continue
            tables = {}
            state = _state(
                base, sources, frame["tick"], frame["event"], visible_tables=tables, prepared=prepared
            )
            yield state, tables, bindings, schedule
    else:
        data = plan(base, packets)["data"]
        spatial = {layer["source"] for p in base["panels"] if p["type"] != "cartesian" for layer in p["layers"]}
        meta, tables = _bind(base["sources"], packets, spatial)
        if len({v["sha256"] for v in meta.values()}) > 1 and "timeline" not in data:
            raise ValueError("Link tables from one verified source or compatible issued products")
        if len({p["layers"][0]["source"] for p in base["panels"]}) > 1 and "timeline" in data:
            from sim.review.visualization import _context

            _context(dict(base, selection=dict(name="members", key="candidate_id")), meta, tables)
        bindings = {
            k: dict(sha256=m["sha256"], table=base["sources"][k].get("table", base["sources"][k].get("product")))
            for k, m in meta.items()
        }
        visible = {p["id"]: tables[p["layers"][0]["source"]] for p in base["panels"]}
        state = dict(
            tick=None,
            event=None,
            panels=data["panels"],
            cameras=data.get("cameras", {}),
            roles={k: m["role"] for k, m in meta.items()},
            vintage={k: data["timeline"] for k in meta if "timeline" in data},
        )
        state["state_id"] = _digest(state)
        yield state, visible, bindings, []


def _scalar(value):
    if isinstance(value, str):
        if not value.strip() or len(value) > 160 or not value.isprintable():
            raise ValueError("Use short, nonempty printable identities")
    else:
        _number(value)
        if abs(value) > 2**53 - 1:
            raise ValueError("Use strings for large identifiers")
    return value


def _identity(table, opts):
    keys = opts["key"]
    for k in keys + opts.get("row_key", []):
        if (
            _column(table, k)["role"]
            not in ("identity", "trial", "category", "epoch", "simulation_time", "forecast_horizon")
            and k not in _EPOCH
        ):
            raise ValueError("Choose an identity, category, trial or epoch key")
    for k in opts.get("filters", []):
        _column(table, k)
    if "weight" in opts and _column(table, opts["weight"])["role"] != "weight":
        raise ValueError("Use an explicit weight field")
    return list(dict.fromkeys([*keys, *opts.get("row_key", []), *(k for k in _EPOCH if k in table.fields)]))


def _poses(panel, items, state):
    name = panel["id"]
    if name not in state["cameras"]:
        return [], []
    camera = state["cameras"][name]
    matrices = [camera]
    projections = [[dict(item.get("projected", [])) for item in items]]
    if panel["type"] == "spatial_3d":
        for angle in (90, 180, 270):
            other = deepcopy(items)
            controls = {
                k: camera[k]
                for k in ("projection", "distance_km", "focus_km", "near_km", "far_km", "roll_deg", "elevation_deg")
            }
            if "half_span_km" in camera:
                controls["fov_deg"] = camera["fov_deg"]
            controls["azimuth_deg"] = camera["azimuth_deg"] + angle
            matrices.append(project(dict(panel, camera=controls), [s for s in other if s["rows"]]))
            projections.append([dict(s.get("projected", [])) for s in other])
    return matrices, projections


def _rows(items, table, options, projections, j, weights, *, included_ids=None):
    row_key = _identity(table, options)
    seen = set()
    active = set(items.get("active", []))
    prev = {b: a for line in items.get("segments", []) for a, b in zip(line, line[1:])}
    result = []
    previous = None
    omitted = 0
    for pos, (index, *coords) in enumerate(items["rows"]):
        r = table.rows[index]
        key = tuple(_scalar(r[k]) for k in row_key)
        if key in seen:
            raise ValueError("Duplicate scientific row key. Add the independent trial or station to key or row_key")
        seen.add(key)
        identity = key[: len(options["key"])]
        if "include" in options:
            # Preserve source order, using the validated subset only for lookup.
            included = identity in included_ids if included_ids is not None else list(identity) in options["include"]
            if not included:
                omitted += 1
                previous = None
                continue
        line_key = tuple(r[k] for k in row_key if k not in _EPOCH)
        attrs = {k: _scalar(r[k]) for k in options.get("filters", [])}
        point = dict(
            id=list(identity),
            key=list(key),
            attrs=attrs,
            active=index in active,
            join=previous is not None and prev.get(index) == previous[0] and previous[1] == line_key,
        )
        previous = (index, line_key)
        if "weight" in options:
            w = r[options["weight"]]
            _number(w)
            if w < 0 or weights.setdefault(identity, w) != w:
                raise ValueError("Require one consistent nonnegative weight per linked identity")
            point["weight"] = w
        if "status" in r:
            point["status"] = r["status"]
        if "available_s" in r:
            point["available_s"] = r["available_s"]
        if projections:
            point["xyz"] = coords
            point["poses"] = [pose[j][index] for pose in projections]
            point["xy"] = point["poses"][0]
        else:
            point["xy"] = coords if None not in coords else None
            if "limits" in items:
                point["bounds"] = items["limits"][pos]
                if not point["bounds"]:
                    point["xy"] = None
        result.append(point)
    return row_key, result, omitted


def _extent(values):
    if not values:
        return [0, 1]
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.08 or max(0.01, abs(lo) * 0.05)
    return [lo - pad, hi + pad]


def compile_exploration(spec, packets):
    base = _validate(spec, packets)
    opts = spec["explore"]
    include = opts.get("include")
    keep = None
    if include is not None and (
        not isinstance(include, list)
        or not 1 <= len(include) <= 1000
        or any(not isinstance(v, list) or len(v) != len(opts["key"]) for v in include)
    ):
        raise ValueError("Use an explicit subset of 1 to 1000 ID arrays")
    if include is not None:
        keep = {tuple(_scalar(k) for k in value) for value in include}
        if len(keep) != len(include):
            raise ValueError("Duplicate subset ID")
    model = dict(
        schema=SCHEMA,
        title=spec.get("title", "Scientific evidence"),
        columns=spec["layout"]["columns"],
        theme=spec.get("style", {}).get("theme", "light"),
        key=opts["key"],
        filters=opts.get("filters", []),
        weight=opts.get("weight"),
        panels={},
        layers=[],
        frames=[],
    )
    total = 0
    populated = set()
    for state, tables, bindings, schedule in _projections(base, packets):
        first = not model["frames"]
        if first:
            model["sources"] = bindings
        heading = list(_headings(state)) if schedule else ["Completed evidence", "Retrospective"]
        if not schedule and state["vintage"]:
            v = next(iter(state["vintage"].values()))
            heading = [v["revision"], f"{v['mode'].replace('_', ' ')} · cutoff {v['cutoff_s']} s"]
        elif not schedule and any("smooth" in r.lower() for r in state["roles"].values()):
            heading[1] += " · smoothed"
        frame = dict(
            tick=state["tick"],
            event=state["event"],
            state_id=state["state_id"],
            heading=heading,
            revision=state["vintage"],
            series=[],
            cameras={},
            omitted=0,
        )
        weights = {}
        for panel in base["panels"]:
            name = panel["id"]
            items = state["panels"][name]
            cameras, projections = _poses(panel, items, state)
            if cameras:
                frame["cameras"][name] = cameras
            axes = [[], []]
            if first:
                model["panels"][name] = dict(
                    type=panel["type"],
                    title=panel.get("title", name),
                    labels=_labels(panel, items),
                    frame=panel.get("frame"),
                    poses=4 if panel["type"] == "spatial_3d" else 0,
                )
            for j, (layer, item) in enumerate(zip(panel["layers"], items, strict=True)):
                key, points, omitted = _rows(
                    item, tables[name], opts, projections, j, weights, included_ids=keep
                )
                frame["omitted"] += omitted
                total += len(points)
                if total > 50000:
                    raise ValueError(
                        "Limit the offline view to 50000 projected rows. Use explore.include or fewer ticks"
                    )
                i = len(frame["series"])
                if first:
                    label = layer.get("label", layer.get("y", layer["mark"]).replace("_", " "))
                    clock = base.get("clock", {}).get("field")
                    axes_by_clock = {
                        "observation_cutoff": ("time_s", "available_s"),
                        "simulation_time": ("time_s", "simulation_time"),
                        "forecast_horizon": ("horizon_s",),
                    }
                    cursor = (
                        UNITS.get(("s", item["units"][0]), (1, 0))[0]
                        if schedule and layer.get("x") in axes_by_clock.get(clock, ())
                        else None
                    )
                    model["layers"].append(
                        dict(
                            cursor=cursor,
                            size=layer.get("style", {}).get("size", 4.3),
                            width=layer.get("style", {}).get("width", 1.4),
                            id=f"{name}.{j}",
                            source=layer["source"],
                            panel=name,
                            label=label,
                            mark=layer["mark"],
                            row_key=key,
                            units=item["units"],
                            interval=layer.get("interval"),
                            color=layer.get("style", {}).get("color", COLORS[model["theme"]][i % 8]),
                        )
                    )
                elif model["layers"][i]["row_key"] != key or model["layers"][i]["units"] != item["units"]:
                    raise ValueError("Keep linked row keys and units stable across ticks")
                for point in points:
                    for xy in point.get("poses", [point["xy"]]):
                        if xy:
                            populated.add(i)
                            for axis, v in zip(axes, xy, strict=True):
                                _number(v)
                                axis.append(v)
                    if point.get("bounds"):
                        axes[1].extend(point["bounds"])
                frame["series"].append(points)
            if first:
                model["panels"][name]["bounds"] = (
                    [panel["sync"][k] for k in ("xlim", "ylim")] if schedule else [_extent(a) for a in axes]
                )
        model["frames"].append(frame)
    if include is not None and keep != {tuple(p["id"]) for f in model["frames"] for rows in f["series"] for p in rows}:
        raise ValueError("Unknown ID in authorized subset")
    if len(populated) != len(model["layers"]):
        raise ValueError("No visible data for a linked layer. Check bindings, filters and authorized subset")
    model["view_sha256"] = _digest(
        dict(base=base, options={k: v for k, v in opts.items() if k != "actions"}, sources=bindings)
    )
    model["initial"] = selection(model, opts.get("actions", []))
    if schedule:
        states = {f["tick"]: f["state_id"] for f in model["frames"]}
        for frame in schedule:
            frame["state_id"] = states[frame["tick"]]
    data = dict(
        schema=SCHEMA,
        compiler="1.7-dev.5",
        spec=spec,
        model=model,
        bindings=bindings,
        frames=schedule,
        projected_rows=total,
    )
    raw = json.dumps(data, indent=2, allow_nan=False)
    if len(raw.encode()) > MAX_BYTES - 1024:
        raise ValueError("Linked plan exceeds 16 MiB. Use fewer ticks or an explicit subset")
    data = json.loads(raw)
    return dict(data=data, sha256=_digest(data))


def replay(saved, packets, record, *, expected_sha256, outputs=None):
    """Rebind the source and reconstruct the selection. Never trust imported display counts or row indices."""
    from sim.review.visualization import plan, verify_plan

    data = verify_plan(saved, packets, expected_sha256=expected_sha256)["data"]
    if (
        data["schema"] != SCHEMA
        or not isinstance(record, dict)
        or selection(data["model"], record.get("actions")) != record
    ):
        raise ValueError("Stale or inconsistent linked selection. Reopen the original evidence")
    spec = deepcopy(data["spec"])
    spec["explore"]["actions"] = record["actions"]
    if outputs is not None:
        spec["outputs"] = outputs
    return plan(spec, packets)
