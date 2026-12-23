"""Bounded, static GLB 2.0 subset. Decode in memory without resolving resources."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass

MAX_BYTES = 16 * 1024 * 1024


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def document(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (RecursionError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid asset JSON") from exc


def fields(row, required, optional=""):
    if not isinstance(row, dict) or not set(required.split()) <= row.keys() <= set((required + " " + optional).split()):
        raise ValueError(f"Missing or unsupported asset fields. Expected {required} with optional {optional}")


def sequence(items, limit):
    if not isinstance(items, list) or not 1 <= len(items) <= limit:
        raise ValueError("Invalid or excessive GLB array")
    return items


def number(x, lo=0, hi=1):
    if type(x) not in (float, int) or not lo <= x <= hi:
        raise ValueError("Invalid asset numeric value")
    return float(x)


def vector(values, size=3, lo=-1e6, hi=1e6):
    if not isinstance(values, list) or len(values) != size:
        raise ValueError("Invalid asset vector")
    return tuple(number(x, lo, hi) for x in values)


def _index(value, limit):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError("Invalid GLB index or byte range")
    return value


def _chunks(raw):
    if len(raw) > MAX_BYTES or len(raw) < 28 or struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
        raise ValueError("Expected a bounded GLB 2.0 file")
    offset = 12
    chunks = []
    for kind, limit in ((b"JSON", 512 * 1024), (b"BIN\x00", MAX_BYTES)):
        if offset + 8 > len(raw):
            raise ValueError("Missing GLB chunk")
        size, tag = struct.unpack_from("<I4s", raw, offset)
        offset += 8
        if kind != tag or size % 4 or not 0 < size <= limit or offset + size > len(raw):
            raise ValueError("Invalid GLB chunk")
        chunks.append(raw[offset : offset + size])
        offset += size
    if offset != len(raw):
        raise ValueError("Unexpected GLB data")
    return document(chunks[0]), chunks[1]


def _table(doc, binary, index, kind):
    accessors = doc["accessors"]
    row = accessors[_index(index, len(accessors))]
    fields(row, "bufferView componentType count type", "byteOffset min max name")
    views = doc["bufferViews"]
    view = views[_index(row["bufferView"], len(views))]
    fields(view, "buffer byteLength", "byteOffset target name")
    _index(view["buffer"], 1)
    component = row["componentType"]
    formats = {5121: "B", 5123: "H", 5125: "I"} if kind == "indices" else {5126: "3f"}
    if (
        type(component) is not int
        or component not in formats
        or row["type"] != ("SCALAR" if kind == "indices" else "VEC3")
    ):
        raise ValueError(f"Unsupported GLB {kind} accessor")
    record = struct.Struct("<" + formats[component])
    count = _index(row["count"], 300001 if kind == "indices" else 100001)
    start = _index(view.get("byteOffset", 0), len(binary))
    length = _index(view["byteLength"], len(binary) + 1)
    skip = _index(row.get("byteOffset", 0), length)
    if (
        not count
        or start + length > len(binary)
        or skip + record.size * count > length
        or (start + skip) % min(4, record.size)
    ):
        raise ValueError("Invalid GLB buffer bounds or alignment")
    data = memoryview(binary)[start + skip : start + skip + record.size * count]
    return tuple(record.iter_unpack(data))


def bounds(points):
    return tuple(map(min, zip(*points))), tuple(map(max, zip(*points)))


def _material(row):
    fields(row, "pbrMetallicRoughness", "name")
    pbr = row["pbrMetallicRoughness"]
    fields(pbr, "", "baseColorFactor metallicFactor roughnessFactor")
    color = vector(pbr.get("baseColorFactor", [1] * 4), 4, 0, 1)
    if color[3] != 1:
        raise ValueError("Only opaque materials are supported")
    return color, number(pbr.get("metallicFactor", 1)), number(pbr.get("roughnessFactor", 1))


@dataclass(frozen=True)
class Mesh:
    points: tuple
    normals: tuple
    triangles: tuple
    slots: tuple
    materials: tuple


def _check_face(points, normals, face):
    if max(face) >= len(points):
        raise ValueError("GLB vertex index outside mesh")
    a, b, c = (points[i] for i in face)
    x, y, z = (v - u for u, v in zip(a, b))
    i, j, k = (v - u for u, v in zip(a, c))
    cross = (y * k - z * j, z * i - x * k, x * j - y * i)
    area = math.hypot(*cross)
    if area <= 1e-14:
        raise ValueError("Degenerate GLB triangle")
    if any(sum(u * v for u, v in zip(cross, normals[n])) <= 1e-6 * area for n in face):
        raise ValueError("Suspicious GLB normals disagree with winding")


def decode(raw):
    doc, binary = _chunks(raw)
    fields(doc, "asset scenes nodes meshes buffers bufferViews accessors materials", "scene")
    fields(doc["asset"], "version", "generator copyright")
    if doc["asset"]["version"] != "2.0":
        raise ValueError("Unsupported GLB version")
    _index(doc.get("scene", 0), 1)
    scene = sequence(doc["scenes"], 1)[0]
    fields(scene, "nodes", "name")
    _index(sequence(scene["nodes"], 1)[0], 1)
    node = sequence(doc["nodes"], 1)[0]
    fields(node, "mesh", "name")
    _index(node["mesh"], 1)
    mesh = sequence(doc["meshes"], 1)[0]
    fields(mesh, "primitives", "name")
    buffer = sequence(doc["buffers"], 1)[0]
    fields(buffer, "byteLength", "name")
    n = _index(buffer["byteLength"], len(binary) + 1)
    if len(binary) - n > 3 or any(binary[n:]):
        raise ValueError("Missing or mismatched GLB buffer")
    binary = memoryview(binary)[:n]
    sequence(doc["bufferViews"], 512)
    sequence(doc["accessors"], 512)
    for view in doc["bufferViews"]:
        fields(view, "buffer byteLength", "byteOffset target name")
    for row in doc["accessors"]:
        fields(row, "bufferView componentType count type", "byteOffset min max name")
    materials = tuple(_material(m) for m in sequence(doc["materials"], 64))
    points, normals, faces, slots = [], [], [], []
    for primitive in sequence(mesh["primitives"], 64):
        fields(primitive, "attributes indices material", "mode")
        if primitive.get("mode", 4) != 4:
            raise ValueError("Only triangles are supported")
        attrs = primitive["attributes"]
        fields(attrs, "POSITION NORMAL")
        slot = _index(primitive["material"], len(materials))
        start = len(points)
        pos = _table(doc, binary, attrs["POSITION"], "POSITION")
        normal = _table(doc, binary, attrs["NORMAL"], "NORMAL")
        indices = _table(doc, binary, primitive["indices"], "indices")
        if (
            len(pos) != len(normal)
            or len(indices) % 3
            or start + len(pos) > 100000
            or len(faces) + len(indices) // 3 > 100000
        ):
            raise ValueError("Invalid or excessive GLB mesh")
        if any(not all(abs(v) <= 1e6 for v in p) for p in pos):
            raise ValueError("Invalid GLB vertex")
        if any(not math.isclose(math.hypot(*v), 1, abs_tol=1e-5) for v in normal):
            raise ValueError("Suspicious GLB normal length")
        declared = doc["accessors"][attrs["POSITION"]]
        for key, actual in zip(("min", "max"), bounds(pos)):
            if math.dist(vector(declared.get(key)), actual) > 1e-6 * max(1, math.hypot(*actual)):
                raise ValueError("GLB position bounds mismatch")
        for i in range(0, len(indices), 3):
            face = tuple(v[0] for v in indices[i : i + 3])
            _check_face(pos, normal, face)
            faces.append(tuple(start + k for k in face))
            slots.append(slot)
        points.extend(pos)
        normals.extend(normal)
    return Mesh(tuple(points), tuple(normals), tuple(faces), tuple(slots), materials)
