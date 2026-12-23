"""Causal engineering data on the exact recorded frame and evaluated camera."""

from __future__ import annotations

import math
from dataclasses import asdict

from . import camera_geometry as cg
from . import geometry


def _direction(point, vector, eye, basis, optics):
    # Differential of the pinhole map. Arrows show direction, not a finite displacement.
    x, y, z = (cg.dot(a, cg.difference(point, eye)) for a in basis)
    u, v, w = (cg.dot(a, vector) for a in basis)
    if optics["type"] == "PERSP":
        if z >= 0:
            return None
        u -= x * w / z
        v -= y * w / z
    a, b = u * optics["fx"], -v * optics["fy"]
    n = math.hypot(a, b)
    if n <= 1e-6 * math.hypot(*vector) * max(optics["fx"], optics["fy"]):
        return None
    return a / n, b / n


def _vectors(state, point, eye, basis, optics):
    arrows = {}
    omitted = {}

    def insert(name, vector, unit):
        if vector is None:
            omitted[name] = "no recorded value"
            return
        direction = _direction(point, vector, eye, basis, optics)
        if direction is None:
            omitted[name] = "recorded zero" if not any(vector) else "no resolved screen direction"
            return
        arrows[name] = dict(eci=vector, unit=unit, screen_direction=direction)

    insert("velocity", cg.scale(state.velocity_km_s, 1000), "m/s")
    acc = state.thrust_km_s2
    insert("acceleration", None if acc is None else cg.scale(acc, 1000), "m/s²")
    try:
        axes = cg.ric(state)
    except ValueError:
        omitted["ric"] = "undefined orbital frame"
    else:
        for key, axis in zip("RIC", axes, strict=True):
            insert(key, axis, "unit")
    if state.q_bn is None:
        omitted["body"] = "no recorded attitude"
    else:
        from mathutils import Quaternion

        axes = Quaternion(geometry.attitude(state.q_bn)).to_matrix().transposed()
        for key, axis in zip("XYZ", axes, strict=True):
            insert(key, tuple(axis), "unit")
    return arrows, omitted


def _events(clock, frame):
    # Do not move an off-grid occurrence to a time earlier than the event.
    t = frame.time_s
    first = clock.sample(frame.sample_index).index
    prior = clock.at(first - 1).time_s if first else -math.inf
    current = []
    burning = {}
    for event in sorted(clock.evidence.events, key=lambda e: e.time_s):
        if event.time_s > t:
            break
        if event.time_s > prior:
            current.append(asdict(event))
        if event.event_type == "burn_start":
            burning[event.object_id] = event.time_s
        elif event.event_type == "burn_end":
            burning.pop(event.object_id, None)
    return current, burning


def _history(clock, frame, count):
    rows = []
    for i in range(frame.index, -1, -1):
        f = clock.at(i)
        if frame.segment != f.segment or len(rows) == count:
            break
        if not f.hold:
            rows.append(f)
    return rows[::-1]


def _path(history, positions, reference, project):
    points = []
    for f in history:
        key = f.sample_index
        if key not in positions:
            continue
        local = geometry.local_m(positions[key], reference(f))
        item = project(local)
        points.append(dict(sample_index=key, pixel=item["pixel"] if item["status"] == "in_frame" else None))
    return points


def _tracks(tracks, history, reference, project, frame):
    result = []
    for track in tracks:
        if not isinstance(track, dict) or set(track) != {
            "name",
            "role",
            "source",
            "available_from",
            "positions_eci_km",
        }:
            raise ValueError("Declare track name, role, source, available_from and positions_eci_km")
        name, role, source = track["name"], track["role"], track["source"]
        start = track["available_from"]
        positions = track["positions_eci_km"]
        if (
            role not in ("observation", "fit")
            or type(start) is not int
            or start < 0
            or not all(isinstance(s, str) and s.strip() for s in (name, source))
            or not isinstance(positions, dict)
            or any(type(i) is not int or i < 0 for i in positions)
        ):
            raise ValueError("Expected sourced observations or a fit keyed by integer sample IDs")
        if start > frame.sample_index:
            continue
        known = {f.sample_index: cg.vector(positions[f.sample_index]) for f in history if f.sample_index in positions}
        if known:
            result.append(
                dict(
                    name=name,
                    role=role,
                    source=source,
                    available_from=start,
                    points=_path(history, known, reference, project),
                )
            )
    return result


def for_shot(shot, index, *, report=None, **options):
    import bpy

    if report is None:
        report = shot.camera_report()
    frame = shot.playback.at(index)
    scene = bpy.context.scene
    original = scene.frame_current, scene.frame_subframe
    try:
        scene.frame_set(frame.number)
        graph = bpy.context.evaluated_depsgraph_get()
        row = report["frames"][index]
        report = dict(report, frames={index: dict(row, points={k: dict(v) for k, v in row["points"].items()})})
        for oid, obj in shot._markers.items():
            evaluated = obj.evaluated_get(graph)
            if evaluated.hide_render or not evaluated.visible_camera or shot.collection.hide_render:
                report["frames"][index]["points"][oid]["status"] = "hidden"
        return frame_data(shot.playback, report, index, **options)
    finally:
        scene.frame_set(original[0], subframe=original[1])


def frame_data(clock, report, index, *, trail_samples=120, path_reference=None, tracks=()):
    """Derive one compositor record. All screen coordinates use the B6 pixel convention."""
    frame = clock.at(index)
    evidence = clock.evidence
    sample = evidence.at(frame.sample_index)
    row = report["frames"][index]
    optics = row["optics"]
    if (
        "unsupported" in optics
        or report["manifest_sha256"] != clock.digest
        or row["frame"] != frame.number
        or row["sample_index"] != frame.sample_index
        or row["time_s"] != frame.time_s
        or report["occlusion"] == "unchecked"
    ):
        raise ValueError("A matching verified camera with supported projection and occlusion is required")
    if path_reference is not None and path_reference not in evidence.objects:
        raise ValueError("Choose a selected object as the path reference")
    if type(trail_samples) is not int or not 1 <= trail_samples <= 10000:
        raise ValueError("Choose 1 to 10000 path samples")
    eye = row["eye_m"]
    basis = [r[:3] for r in row["world_to_camera"]]
    history = _history(clock, frame, trail_samples)

    def reference(f):
        return frame.origin_km if path_reference is None else clock.state(path_reference, f.index).position_km

    offset = (0, 0, 0) if path_reference is None else geometry.local_m(reference(frame), frame.origin_km)

    def project(p):
        return cg.project(cg.add(p, offset), eye, basis, optics)

    policy = report["policy"]
    chief = None
    if policy["mode"] == "ric":
        chief = policy["chief"]
    elif policy["mode"] == "chase" and policy["offset_frame"] in ("follow_ric", "target_ric"):
        chief = policy["follow"] if policy["offset_frame"] == "follow_ric" else policy["look_at"]
    objects = {}
    for state in sample.states:
        oid = state.object_id
        point = row["points"].get(oid)
        if point is None:
            objects[oid] = dict(status="no display")
            continue
        vectors, omitted = _vectors(state, point["local_m"], eye, basis, optics)
        positions = {f.sample_index: clock.state(oid, f.index).position_km for f in history}
        objects[oid] = dict(
            status=point["status"],
            pixel=point["pixel"],
            vectors=vectors,
            omitted=omitted,
            path=_path(history, positions, reference, project),
        )
        if chief is not None:
            convention = policy.get("ric_convention", "rectangular")
            try:
                position = cg.ric_position(clock, index, chief, oid, convention)
            except ValueError as exc:
                omitted["ric_position"] = str(exc)
            else:
                objects[oid]["ric_position"] = dict(chief=chief, convention=convention, position_m=position)
    metrics = dict(time_s=sample.time_s)
    if len(sample.states) == 2:
        a, b = sample.states
        metrics.update(range_m=sample.range_m, relative_speed_m_s=math.dist(a.velocity_km_s, b.velocity_km_s) * 1000)
        if sample.range_rate_km_s is not None:
            metrics["range_rate_m_s"] = sample.range_rate_km_s * 1000
    events, burning = _events(clock, frame)
    return dict(
        schema="oel.scene.overlay.v1",
        manifest_sha256=clock.digest,
        source_status=evidence.source.status,
        limitation=evidence.prefix_reason or evidence.source.reason,
        frame=dict(asdict(frame), event_ids=[e["event_id"] for e in events] if not frame.hold else []),
        pts=[frame.pts.numerator, frame.pts.denominator],
        camera=report["camera"],
        policy=report["policy"],
        projection=row,
        metrics=metrics,
        events=events,
        burning_since_s=burning,
        objects=objects,
        path_reference=path_reference,
        tracks=_tracks(tracks, history, reference, project, frame),
        guides="projected ECI directions and paths, drawn over geometry",
    )
