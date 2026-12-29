"""Right-handed, reproducible view transforms shared by planning and static views."""

from __future__ import annotations

import math

import numpy as np

from sim.review.od import _number
from sim.review.spatial_evidence import triple
from sim.review.visual_transforms import shape


def _vertices(series):
    for item in series:
        for row in item["rows"]:
            if None not in row:
                yield row[1:]
        for key in ("endpoints", "vertices"):
            yield from item.get(key, [])
        for ring in item.get("rings", []):
            yield from ring
        if "display_radius_km" in item:
            for sign in [-1, 1]:
                yield np.array(item["rows"][0][1:]) + sign * item["display_radius_km"]


def _basis(camera):
    az, el, roll = [math.radians(camera.get(k, 0)) for k in ("azimuth_deg", "elevation_deg", "roll_deg")]
    if abs(el) > math.pi / 2:
        raise ValueError("Use a camera elevation within 90 degrees")
    outward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = np.array([-math.sin(az), math.cos(az), 0])
    up = np.cross(outward, right)
    return np.array(
        [right * math.cos(roll) + up * math.sin(roll), up * math.cos(roll) - right * math.sin(roll), outward]
    )


def _focus(camera, series, centre):
    if "track" not in camera:
        return triple(camera["focus_km"]) if "focus_km" in camera else centre
    track = camera["track"]
    shape(track, "layer object_id time_s")
    i = track["layer"]
    _number(track["time_s"])
    if "focus_km" in camera or type(i) is not int or not 0 <= i < len(series):
        raise ValueError("Select one tracked layer instead of fixed focus")
    item = series[i]
    matches = [
        r[1:]
        for r, t, name in zip(item["rows"], item["times_s"], item["objects"], strict=True)
        if t == track["time_s"] and name == track["object_id"] and None not in r
    ]
    if len(matches) != 1:
        raise ValueError("Track one selected object at an exact available epoch")
    return triple(matches[0])


def resolve(panel, series, default):
    frame = series[0]["frame"]
    if panel["aspect"] != "equal" or any(s["frame"] != frame or s["frame"]["axes"] != panel["frame"] for s in series):
        raise ValueError(
            "Use equal spatial scale and a single recorded frame and reference. No implicit transformation"
        )
    points = np.array(list(_vertices(series)), float)
    if not np.all(np.isfinite(points)):
        raise ValueError("Nonfinite geometry")
    centre = (points.max(axis=0) + points.min(axis=0)) / 2
    if panel["type"] == "spatial_2d":
        plane = panel.get("plane")
        if plane not in ("xy", "xz", "yz", "yx", "zx", "zy") or "camera" in panel:
            raise ValueError("Select a 2D plane xy, xz, yz, yx, zx or zy without a camera")
        right, up = np.eye(3)[["xyz".index(a) for a in plane]]
        basis = np.array([right, up, np.cross(right, up)])
        projection = "orthographic"
        focus = np.zeros(3)
        camera = {}
    else:
        if "plane" in panel:
            raise ValueError("Use plane only with spatial_2d")
        camera = panel.get(
            "camera",
            default if default is not None else dict(projection="orthographic", azimuth_deg=-60, elevation_deg=25),
        )
        shape(
            camera, "projection azimuth_deg elevation_deg", "roll_deg focus_km distance_km fov_deg near_km far_km track"
        )
        projection = camera["projection"]
        if projection not in ("orthographic", "perspective"):
            raise ValueError("Use orthographic or perspective")
        _number(*(v for k, v in camera.items() if k not in ("projection", "focus_km", "track")))
        basis = _basis(camera)
        focus = _focus(camera, series, centre)
    fov = camera.get("fov_deg", 45)
    if not 0 < fov < 179:
        raise ValueError("Use a field of view between zero and 179 degrees")
    radius = max(float(np.linalg.norm(points - focus, axis=1).max()), 1e-6)
    distance = camera.get("distance_km", 1.15 * radius / math.sin(math.radians(fov) / 2))
    near = camera.get("near_km", distance * 1e-6)
    far = camera.get("far_km", distance + 2 * radius)
    if not 0 < near < distance < far:
        raise ValueError("Require 0 < near_km < distance_km < far_km")
    state = dict(
        frame=frame,
        projection=projection,
        basis=basis.tolist(),
        focus_km=focus.tolist(),
        eye_km=(focus + distance * basis[2]).tolist(),
        distance_km=distance,
        near_km=near,
        far_km=far,
        unit="km",
        fov_deg=fov,
        track=camera.get("track"),
    )
    if camera:
        state.update(
            azimuth_deg=camera["azimuth_deg"], elevation_deg=camera["elevation_deg"], roll_deg=camera.get("roll_deg", 0)
        )
    if projection == "perspective" or "fov_deg" in camera:
        state["half_span_km"] = distance * math.tan(math.radians(fov) / 2)
    return state


def _view(state, points):
    local = (np.array(points, dtype=float) - state["focus_km"]) @ np.array(state["basis"]).T
    local[..., 2] = state["distance_km"] - local[..., 2]
    return local


def _screen(state, local):
    if state["projection"] == "perspective":
        return local[:2] * (state["distance_km"] / local[2])
    return local[:2]


def _visible(state, p):
    if not state["near_km"] <= p[2] <= state["far_km"]:
        return False
    return np.max(np.abs(_screen(state, p))) <= state.get("half_span_km", np.inf)


def _blocked(state, point, bodies, own):
    # Exact segment/sphere test, including off-axis perspective rays.
    start = np.zeros(3) if state["projection"] == "perspective" else np.array([*point[:2], 0.0])
    ray = point - start
    for layer, (centre, radius) in bodies.items():
        if layer == own:
            continue
        frac = np.clip((centre - start) @ ray / (ray @ ray), 0, 1)
        if np.linalg.norm(start + frac * ray - centre) < radius:
            return True
    return False


def _silhouette(state, centre, radius):
    if centre[2] - radius <= state["near_km"] or centre[2] + radius >= state["far_km"]:
        raise ValueError("Body intersects clipping range. Move the camera or change the clip planes")
    normal = np.array([0.0, 0.0, 1.0])
    if state["projection"] == "perspective":
        length = np.linalg.norm(centre)
        normal = centre / length
        factor = 1 - (radius / length) ** 2
        centre = centre * factor
        radius *= math.sqrt(factor)
    u = np.cross([0, 1, 0], normal)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return [
        _screen(state, centre + radius * (u * math.cos(t) + v * math.sin(t))).tolist()
        for t in np.linspace(0, 2 * np.pi, 97)
    ]


def _visible_batch(state, points, bodies):
    """Project complete, unobstructed layers. Replay ambiguous cases sample by sample."""
    if bodies or len(points) < 16 or np.geterr()["under"] != "ignore":
        return None
    # Source rows end with xyz, while geometry (tips, corners, rings) is xyz only.
    xyz = np.asarray(points, dtype=float)[:, -3:]
    if not np.isfinite(xyz).all():
        return None
    try:
        with np.errstate(all="raise"):
            # Keep each vector-matrix product separate. A single N×3 by 3×3
            # product can change rounding, and thus clipping and evidence digests.
            local = _view(state, xyz[:, None, :])[:, 0, :]
            depth = local[:, 2]
            if not np.isfinite(local).all() or depth.min() < state["near_km"] or depth.max() > state["far_km"]:
                return None
            # _screen expects components first. Only project depths within the clip planes.
            xy = _screen(state, local.T).T
            if not np.isfinite(xy).all() or np.max(np.abs(xy)) > state.get("half_span_km", np.inf):
                return None
    except FloatingPointError:
        # Restore the caller's error policy before replaying in original order.
        return None
    return xy.tolist(), depth


def project(panel, series, default=None):
    state = resolve(panel, series, default)
    bodies = {
        i: (_view(state, s["rows"][0][1:]), s["display_radius_km"])
        for i, s in enumerate(series)
        if "display_radius_km" in s
    }
    origin = _view(state, [0, 0, 0])
    state["origin_xy"] = (
        _screen(state, origin).tolist()
        if _visible(state, origin) and not _blocked(state, origin, bodies, None)
        else None
    )
    for index, item in enumerate(series):

        def sample(xyz, own=index):
            if None in xyz:
                return None, "missing", None
            p = _view(state, xyz)
            if not _visible(state, p):
                return None, "clipped", float(p[2])
            if _blocked(state, p, bodies, own):
                return None, "occluded", float(p[2])
            return _screen(state, p).tolist(), "visible", float(p[2])

        def projected_points(points, fallback=sample):
            batch = _visible_batch(state, points, bodies)
            return batch[0] if batch is not None else [fallback(p)[0] for p in points]

        batch = _visible_batch(state, item["rows"], bodies)
        if batch is None:
            samples = [sample(r[1:]) for r in item["rows"]]
            points = [s[0] for s in samples]
            visibility = [s[1] for s in samples]
            depths = [s[2] for s in samples]
            visible = sum(p is not None for p in points)
        else:
            points, depth = batch
            visible = len(points)
            visibility = ["visible"] * visible
            depths = depth.tolist()
        item.update(
            projected=[[row[0], xy] for row, xy in zip(item["rows"], points, strict=True)],
            visibility=visibility,
            depth_km=depths,
            visible=visible,
        )
        if "segments" in item:
            # Keep the original continuity evidence separate from what can be drawn.
            paths = []
            lookup = {i: j for j, (i, _) in enumerate(item["projected"])}
            channels = [item[k] for k in ("objects", "groups", "color", "highlight") if k in item]
            for segment in item["segments"]:
                previous = None
                for i in segment:
                    j = lookup[i]
                    if points[j] is None:
                        previous = None
                        continue
                    key = (channels[0][j],) if len(channels) == 1 else tuple(c[j] for c in channels)
                    if previous != key:
                        paths.append([])
                    paths[-1].append(i)
                    previous = key
            item["drawn_paths"] = [path for path in paths if len(path) > 1]
            item["drawing"] = (
                "markers and line segments" if item["drawn_paths"] else "isolated markers only, no connecting lines"
            )
        if index in bodies:
            item["silhouette"] = _silhouette(state, *bodies[index])
        if "endpoints" in item:
            item["tips"] = projected_points(item["endpoints"])
            if any(
                tip is None and start is not None
                for (_, start), tip in zip(item["projected"], item["tips"], strict=True)
            ):
                raise ValueError("Vector tip clipped or occluded. Change the camera or scale")
        if "vertices" in item:
            item["corners"] = projected_points(item["vertices"])
            if None in item["corners"]:
                raise ValueError("Surface clipped or occluded. Change the camera")
        if "rings" in item:
            item["sections"] = [projected_points(ring) for ring in item.pop("rings")]
            if any(None in line for line in item["sections"]):
                raise ValueError("Covariance contour clipped or occluded. Change the camera")
    if not any(s["visible"] for s in series):
        raise ValueError("All samples clipped or occluded. Change the camera")
    return state
