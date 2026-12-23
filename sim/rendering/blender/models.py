"""Original synthetic rigid spacecraft. Both go through the external GLB reader."""

from __future__ import annotations

import json
import math
import struct

from . import glb
from .assets import register_asset

# Linear RGB, metallic fraction and roughness.
_PALETTE = {
    "foil": ((0.83, 0.39, 0.055), 0.62, 0.32),
    "ceramic": ((0.78, 0.86, 0.93), 0.18, 0.39),
    "graphite": ((0.048, 0.068, 0.095), 0.52, 0.28),
    "cell": ((0.026, 0.079, 0.32), 0.28, 0.42),
    "glass": ((0.01, 0.24, 0.37), 0.56, 0.09),
}


class _Builder:
    def __init__(self):
        self.groups = {}

    def face(self, material, points):
        a, b, c = points[:3]
        x, y, z = (v - u for u, v in zip(a, b))
        i, j, k = (v - u for u, v in zip(a, c))
        n = (y * k - z * j, z * i - x * k, x * j - y * i)
        normal = tuple(v / math.hypot(*n) for v in n)
        vertices, normals, indices = self.groups.setdefault(material, ([], [], []))
        start = len(vertices)
        vertices.extend(points)
        normals.extend([normal] * len(points))
        for index in range(2, len(points)):
            indices.extend((start, start + index - 1, start + index))

    def box(self, material, center, size):
        for axis in range(3):
            for sign in (-1, 1):
                points = []
                for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    corner = [sign, u, sign * v]
                    points.append(
                        tuple(x + 0.5 * d * corner[(i - axis) % 3] for i, (x, d) in enumerate(zip(center, size)))
                    )
                self.face(material, points)

    def barrel(self, material, x0, x1, radius):
        ring = [(radius * math.cos(i * math.tau / 32), radius * math.sin(i * math.tau / 32)) for i in range(32)]
        near = [(x0, *p) for p in ring]
        far = [(x1, *p) for p in ring]
        self.face(material, near[::-1])
        self.face(material, far)
        for i in range(32):
            self.face(material, [near[i - 1], near[i], far[i], far[i - 1]])

    def encode(self, rotation, pivot):
        blob = bytearray()
        views, accessors, materials, primitives = [], [], [], []

        def table(values, kind):
            scalar = kind == "indices"
            data = b"".join(struct.pack("<H", v) if scalar else struct.pack("<3f", *v) for v in values)
            views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data), target=34963 if scalar else 34962))
            blob.extend(data)
            blob.extend(bytes(-len(blob) % 4))
            row = dict(
                bufferView=len(views) - 1,
                componentType=5123 if scalar else 5126,
                type="SCALAR" if scalar else "VEC3",
                count=len(values),
            )
            if kind == "POSITION":
                row["min"], row["max"] = glb.bounds(tuple(struct.iter_unpack("<3f", data)))
            accessors.append(row)
            return len(accessors) - 1

        def mesh_axes(p, offset):
            return tuple(t + sum(x * r for x, r in zip(p, column)) for t, column in zip(offset, zip(*rotation)))

        for name, (points, normals, indices) in self.groups.items():
            rgb, metal, rough = _PALETTE[name]
            materials.append(
                dict(
                    name=name,
                    pbrMetallicRoughness=dict(baseColorFactor=[*rgb, 1], metallicFactor=metal, roughnessFactor=rough),
                )
            )
            attributes = dict(
                POSITION=table([mesh_axes(p, pivot) for p in points], "POSITION"),
                NORMAL=table([mesh_axes(n, (0, 0, 0)) for n in normals], "NORMAL"),
            )
            primitives.append(
                dict(attributes=attributes, indices=table(indices, "indices"), material=len(materials) - 1)
            )
        doc = dict(
            asset=dict(version="2.0", generator="OEL"),
            scene=0,
            scenes=[dict(nodes=[0])],
            nodes=[dict(mesh=0)],
            meshes=[dict(primitives=primitives)],
            accessors=accessors,
            bufferViews=views,
            buffers=[dict(byteLength=len(blob))],
            materials=materials,
        )
        header = json.dumps(doc, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 4)
        return (
            struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(blob), len(header), b"JSON")
            + header
            + struct.pack("<I4s", len(blob), b"BIN\x00")
            + blob
        )


def builtin_asset(name):
    """Return a registered, editable reference design with no flight hardware claim."""
    import hashlib

    model = _Builder()
    if name == "panel_bus":
        rotation = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        pivot = [0, 0, 0.12]
        dimensions = [1.38, 4.4, 0.8]
        model.box("foil", (-0.04, 0, 0), (1.08, 0.92, 0.78))
        model.box("ceramic", (-0.04, 0, 0), (1, 0.94, 0.79))
        for x in (-0.48, 0.43):
            model.box("graphite", (x, 0, 0), (0.048, 0.975, 0.8))
        model.box("graphite", (0, 0, 0), (0.096, 1.45, 0.112))
        for side in (-1, 1):
            model.box("foil", (0, side * 1.45, 0), (0.91, 1.5, 0.05))
            for j in range(8):
                for k in range(5):
                    model.box("cell", ((k - 2) * 0.174, side * (0.82 + j * 0.18), 0), (0.166, 0.171, 0.059))
    elif name == "survey_bus":
        rotation = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]
        pivot = [-0.16, 0.08, 0]
        dimensions = [1.55, 1.3, 1.0]
        model.box("graphite", (-0.125, 0, 0), (1.25, 1.18, 0.86))
        model.box("foil", (-0.14, 0, 0), (1.16, 1.2, 0.88))
        model.box("ceramic", (-0.22, 0, 0), (0.93, 1.08, 0.99))
        for side in (-1, 1):
            for k in range(9):
                model.box("graphite", (-0.61 + k * 0.114, side * 0.62, 0), (0.069, 0.06, 0.74))
            for k in range(6):
                model.box("cell", (-0.57 + k * 0.142, 0, side * 0.496), (0.13, 0.92, 0.008))
    else:
        raise KeyError(name)
    model.barrel("graphite", 0.499, 0.72, 0.29)
    model.barrel("foil", 0.71, 0.755, 0.30)
    model.barrel("graphite", 0.75, 0.79, 0.25)
    model.barrel("glass", 0.785, 0.80, 0.2)
    raw = model.encode(rotation, pivot)
    return register_asset(
        dict(
            schema="oel.spacecraft_asset.v1",
            id=name,
            revision="1",
            sha256=hashlib.sha256(raw).hexdigest(),
            source="OEL synthetic reference design",
            rights="Apache-2.0",
            credit="Orbital Engineering Lab",
            units="m",
            pivot=pivot,
            body_from_mesh=rotation,
            dimensions_m=dimensions,
            nose_mesh=rotation[0],
            attachments={"sensor": dict(position_body_m=[0.8, 0, 0], axis_body=[1, 0, 0])},
            materials=["opaque_metallic_roughness"],
        ),
        raw,
    )
