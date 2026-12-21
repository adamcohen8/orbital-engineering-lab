"""Compile source-indexed spatial marks. Geometry is always in the source basis, in km."""

from __future__ import annotations

import re
from bisect import bisect_right
from itertools import product

import numpy as np

from sim.review.od import _number
from sim.review.spatial_evidence import COV, ECI, OFFSET, RIC, VELOCITY, XYZ, triple
from sim.review.visual_transforms import identifier, layer_values, shape

MARKS = ("point", "trajectory", "vector", "body", "plane", "mesh", "surface", "volume", "ellipsoid")


def reference(meta, layer, table, indices):
    frame = meta.get("frame", {})
    axes = layer["xyz"]
    if "objects" in frame:
        if axes == RIC:
            chiefs = {table.rows[i]["chief_id"] for i in indices}
            if len(chiefs) != 1:
                raise ValueError("Reference change. Select one chief_id per panel")
            origin = next(iter(chiefs))
            name = "chief RIC"
            orientation = "R radial, I in-track, C cross-track"
        elif axes == ECI:
            names = {frame["objects"].get(table.rows[i]["object_id"]) for i in indices}
            if names == {"cr3bp_rotating"}:
                systems = {frame.get("systems", {}).get(table.rows[i]["object_id"]) for i in indices}
                if systems != {"earth_moon CR3BP"}:
                    raise ValueError("Require explicit Earth–Moon CR3BP system identity")
                origin, name, orientation = (
                    "Earth–Moon barycenter",
                    "cr3bp_rotating",
                    "X toward Moon, Z normal to orbital plane, Y completes right-handed basis",
                )
            elif names != {"eci"}:
                raise ValueError("Require recorded eci states")
            else:
                origin, name, orientation = "Earth", "eci", "recorded ECI axes"
        else:
            raise ValueError("Choose the recorded state triplet")
        return dict(
            axes=name, origin=origin, orientation=orientation, epoch="scenario start", time_scale=frame["clock"]
        )
    if axes != XYZ or not frame.get("axes") or not frame.get("origin"):
        raise ValueError("Require recorded Cartesian positions or a labeled reconstruction, never raw range or bearing")
    return dict(frame, orientation=frame.get("orientation", "recorded right-handed axes"))


def _positive(value):
    _number(value)
    if value <= 0:
        raise ValueError("Use a positive physical size or scale")
    return value


def _shape(layer, points):
    mark = layer["mark"]
    if mark == "volume":
        half = triple(layer["size_km"]) / 2
        if min(half) <= 0 or len(points) != 1:
            raise ValueError("Supply one centre and three positive box lengths")
        vertices = points[0] + np.array(list(product((-1, 1), repeat=3))) * half
        faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    elif mark == "plane":
        if len(points) != 1:
            raise ValueError("Anchor a plane at one sample")
        u, v = triple(layer["u_km"]), triple(layer["v_km"])
        vertices = points[0] + np.array([-u - v, u - v, u + v, v - u])
        faces = [[0, 1, 2, 3]]
    else:
        vertices = points
        faces = layer["faces"]
        if not isinstance(faces, list) or not 1 <= len(faces) <= 2048:
            raise ValueError("Provide up to 2048 triangular faces")
        for face in faces:
            if (
                not isinstance(face, list)
                or len(face) != 3
                or any(type(i) is not int or not 0 <= i < len(vertices) for i in face)
            ):
                raise ValueError("Use three selected vertex offsets per triangle")
    for face in faces:
        a, b, c = vertices[face[:3]]
        if np.linalg.norm(np.cross(b - a, c - a)) == 0:
            raise ValueError("Degenerate plane or face")
    return dict(vertices=vertices.tolist(), faces=faces)


def _ellipsoid(layer, row, centre):
    if layer["interpretation"] != "position_covariance" or not all(k in row for k in COV):
        raise ValueError("Require recorded 3D position_covariance and a Mahalanobis radius")
    radius = _positive(layer["radius"])
    matrix = np.array([row[k] for k in COV]).reshape(3, 3)
    values, basis = np.linalg.eigh(matrix)
    if values[0] <= 0:
        raise ValueError("Degenerate covariance. Cannot draw a 3D ellipsoid")
    lengths = radius * np.sqrt(values)
    # Principal sections and intermediate latitude rings. Never infer probability from a radius.
    t = np.linspace(0, 2 * np.pi, 65)
    rings = []
    for j in range(3):
        for level in (-0.6, 0, 0.6):
            r = np.sqrt(1 - level**2)
            circle = np.array([r * np.cos(t), r * np.sin(t), np.full_like(t, level)])
            rings.append((centre + (basis @ np.diag(lengths) @ np.roll(circle, j, axis=0)).T).tolist())
    return dict(principal_axes=basis.T.tolist(), semiaxes_km=lengths.tolist(), rings=rings, radius=radius)


def _coordinate_summary(values):
    """Distinguish position, signed endpoint change and sampled extent in one basis."""
    rows = values["rows"]
    times = values["times_s"]
    if (
        len(rows) < 2
        or values["missing"]
        or len(set(values["objects"])) != 1
        or any(b <= a for a, b in zip(times, times[1:]))
    ):
        return
    axes = values["frame"]["axes"]
    keys = "RIC" if axes == "chief RIC" else "XYZ"
    columns = np.array([r[1:] for r in rows], float)
    summary = dict(
        coordinate_names=list(keys),
        source_indices=[rows[0][0], rows[-1][0]],
        endpoint_times_s=[times[0], times[-1]],
        last_minus_first_km=dict(zip(keys, (columns[-1] - columns[0]).tolist(), strict=True)),
        sampled_max_minus_min_km=dict(zip(keys, np.ptp(columns, axis=0).tolist(), strict=True)),
        scope="Selected source samples in the recorded basis, before camera clipping. Neither quantity measures path length.",
    )
    if axes in ("rotating", "cr3bp_rotating", "earth_moon_rotating"):
        summary["convention"] = (
            "Rotating Cartesian X, Y, Z. In-track and cross-track components are unavailable. Use only X, Y, Z for these axes."
        )
    values["coordinate_summary"] = summary


def compile_spatial(layer, tables, bindings):
    if not isinstance(layer, dict) or layer.get("mark") not in MARKS:
        raise ValueError(f"Use a spatial mark from {MARKS}")
    mark = layer["mark"]
    extra = {
        "vector": "components scale",
        "body": "radius_km label",
        "plane": "u_km v_km",
        "volume": "size_km",
        "mesh": "faces",
        "surface": "faces",
        "ellipsoid": "radius interpretation",
    }.get(mark, "")
    shape(
        layer,
        "source mark xyz " + extra,
        "where window_s style label group color highlight max_gap_s" + (" exaggeration" if mark == "body" else ""),
    )
    if mark not in ("trajectory", "point") and set(layer).intersection(("group", "color", "highlight")):
        raise ValueError("Group or map colors on spatial points and trajectories only")
    name = identifier(layer["source"])
    if name not in tables:
        raise ValueError("Select an inspected spatial source")
    table, meta = tables[name], bindings[name]
    if not meta.get("frame"):
        raise ValueError(
            "Raw measurements are not positions. Supply recorded states or a separately labeled reconstruction"
        )
    base = {
        k: v
        for k, v in layer.items()
        if k in ("source", "xyz", "where", "window_s", "group", "color", "highlight", "max_gap_s")
    }
    values = layer_values(dict(base, mark="trajectory" if mark == "trajectory" else "point"), tables, True)
    rows = values["rows"]
    sources = [table.rows[i] for i in values["indices"]]
    values["frame"] = reference(meta, layer, table, values["indices"])
    values["role"] = meta["role"]
    values["times_s"] = [r.get("time_s", r.get("simulation_time")) for r in sources]
    values["objects"] = [r.get("object_id", r.get("deputy_id", r.get("candidate_id"))) for r in sources]
    if mark == "trajectory":
        epochs = dict(zip(values["indices"], values["times_s"], strict=True))
        breaks = meta.get("breaks_s", [])
        parts = []
        for segment in values["segments"]:
            for j, i in enumerate(segment):
                if not j or bisect_right(breaks, epochs[i]) != bisect_right(breaks, epochs[segment[j - 1]]):
                    parts.append([])
                parts[-1].append(i)
        values["segments"] = parts
    if mark in ("trajectory", "point"):
        _coordinate_summary(values)
        return values
    if values["missing"]:
        raise ValueError("Require complete coordinates for spatial geometry")
    points = np.array([r[1:] for r in rows], float)
    if mark == "vector":
        fields = layer["components"]
        allowed = (
            [OFFSET, VELOCITY]
            if layer["xyz"] == XYZ
            else [["vel_" + a + "_eci_km_s" for a in "xyz"]]
            if layer["xyz"] == ECI
            else []
        )
        if fields not in allowed or any(r.get(k) is None for r in sources for k in fields):
            raise ValueError("Use complete same-basis displacement or velocity components")
        vectors = np.array([[r[k] for k in fields] for r in sources])
        values.update(
            endpoints=(points + _positive(layer["scale"]) * vectors).tolist(),
            basis=values["frame"]["axes"],
            scale_unit="1" if fields == OFFSET else "s",
            zero=[r[0] for r, v in zip(rows, vectors, strict=True) if not v.any()],
        )
    elif mark in ("body", "ellipsoid"):
        if len(points) != 1:
            raise ValueError("Select one centre with where or window_s")
        if mark == "body":
            values["display_radius_km"] = _positive(layer["radius_km"]) * _positive(layer.get("exaggeration", 1))
        else:
            values.update(_ellipsoid(layer, sources[0], points[0]))
    else:
        values.update(_shape(layer, points))
    return values


def check_frame_labels(spec, cameras):
    """Catch the common misinterpretation of rotating XYZ as a local orbital frame."""
    for panel in spec["panels"]:
        if panel["id"] not in cameras:
            continue
        frame = cameras[panel["id"]]["frame"]
        captions = [panel.get("title", ""), *(item.get("label", "") for item in panel["layers"])]
        if len({c["frame"]["axes"] for c in cameras.values()}) == 1:
            captions.append(spec.get("title", ""))
        if frame["axes"] != "chief RIC" and any(
            re.search(r"\b(RIC|in[- ]track|cross[- ]track)\b", s, re.I) for s in captions if isinstance(s, str)
        ):
            raise ValueError(
                f"Frame mismatch. {frame['axes']} uses X, Y, Z about {frame['origin']}. Remove RIC and along-track or cross-track terminology."
            )
