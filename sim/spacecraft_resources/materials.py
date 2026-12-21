"""Material properties for lumped, fixed-mass thermal components (SI)."""

from __future__ import annotations

import math
from bisect import bisect_right

import numpy as np

from sim.spacecraft_resources.fields import _mapping, _number


def validate_materials(raw, path):
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a mapping of named materials")
    materials = {}
    for name, definition in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path} requires nonempty material names")
        p = f"{path}.{name}"
        spec = _mapping(definition, p, {"density_kg_m3", "specific_heat_j_kg_k", "conductivity_w_m_k", "source"})
        if "density_kg_m3" in spec:
            _number(spec, "density_kg_m3", p, positive=True)
        if "source" in spec and not isinstance(spec["source"], str):
            raise ValueError(f"{p}.source must be text")
        for key in ("specific_heat_j_kg_k", "conductivity_w_m_k"):
            if not isinstance(spec.get(key), list):
                _number(spec, key, p, positive=True)
                continue
            points = []
            for i, item in enumerate(spec[key]):
                pp = f"{p}.{key}[{i}]"
                point = _mapping(item, pp, {"temperature_k", "value"})
                _number(point, "temperature_k", pp, positive=True)
                _number(point, "value", pp, positive=True)
                if points and point["temperature_k"] <= points[-1]["temperature_k"]:
                    raise ValueError(f"{pp}.temperature_k must increase strictly")
                points.append(point)
            if len(points) < 2:
                raise ValueError(f"{p}.{key} needs at least two table points")
            spec[key] = points
        materials[name] = spec
    return materials


def validate_node_material(node, materials, path):
    if "material" not in node:
        if "mass_kg" in node or "volume_m3" in node:
            raise ValueError(f"{path}: thermal mass or volume requires material")
        _number(node, "heat_capacity_j_k", path, positive=True)
        return
    name = node["material"]
    if not isinstance(name, str) or name not in materials:
        raise ValueError(f"{path}.material must reference a declared material")
    if "heat_capacity_j_k" in node or ("mass_kg" in node) == ("volume_m3" in node):
        raise ValueError(f"{path}: material requires exactly one of mass_kg or volume_m3 and omits heat_capacity_j_k")
    if "mass_kg" in node:
        mass = _number(node, "mass_kg", path, positive=True)
    else:
        volume = _number(node, "volume_m3", path, positive=True)
        density = materials[name].get("density_kg_m3")
        if density is None:
            raise ValueError(f"{path}.volume_m3 requires material density_kg_m3")
        mass = volume * density
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError(f"{path}: invalid derived thermal mass")
    cp = materials[name]["specific_heat_j_kg_k"]
    values = [point["value"] for point in cp] if isinstance(cp, list) else [cp]
    if any(not (0 < mass * value < math.inf) for value in values):
        raise ValueError(f"{path}: invalid derived thermal capacity")
    for key in ("specific_heat_j_kg_k", "conductivity_w_m_k"):
        prop = materials[name][key]
        if (
            isinstance(prop, list)
            and not prop[0]["temperature_k"] <= node["initial_temperature_k"] <= prop[-1]["temperature_k"]
        ):
            raise ValueError(f"{path}.initial_temperature_k is outside material {name} {key} table")


class Property:
    """Linear interpolation with exact integration across each crossed table segment."""

    def __init__(self, data):
        self.constant = None if isinstance(data, list) else float(data)
        if self.constant is None:
            self.temperatures = np.array([p["temperature_k"] for p in data])
            self.values = np.array([p["value"] for p in data])

    def at(self, temperature):
        if self.constant is not None:
            return self.constant
        return float(np.interp(temperature, self.temperatures, self.values))

    def mean(self, start, end):
        if self.constant is not None or start == end:
            return self.at(start)
        low, high = sorted((start, end))
        # In one segment the only trapezoid has weight (high-low)/(high-low)
        # exactly one for the solver's positive finite binary64 temperatures.
        # Retain endpoint interpolation and the order of both half-products.
        if (
            type(low) in (float, np.float64)
            and type(high) in (float, np.float64)
            and self.temperatures[0] <= low < high <= self.temperatures[-1]
            and high <= self.temperatures[bisect_right(self.temperatures, low)]
        ):
            values = np.interp((low, high), self.temperatures, self.values)
            return float(0.5 * values[0] + 0.5 * values[1])
        inside = self.temperatures[(self.temperatures > low) & (self.temperatures < high)]
        points = np.r_[low, inside, high]
        values = np.interp(points, self.temperatures, self.values)
        return float(np.dot(np.diff(points) / (high - low), 0.5 * values[:-1] + 0.5 * values[1:]))

    def contains(self, temperature):
        return self.constant is not None or self.temperatures[0] <= temperature <= self.temperatures[-1]


class MaterialResponse:
    def __init__(self, spec):
        self.components = []
        self.interfaces = []
        nodes = spec["nodes"]
        indices = {node["id"]: i for i, node in enumerate(nodes)}
        conductivity = {}
        for i, node in enumerate(nodes):
            if "material" in node:
                material = spec["materials"][node["material"]]
                mass = node["mass_kg"] if "mass_kg" in node else node["volume_m3"] * material["density_kg_m3"]
                cp = Property(material["specific_heat_j_kg_k"])
                k = Property(material["conductivity_w_m_k"])
                conductivity[i] = k
                self.components.append((i, node["id"], node["material"], mass, cp, k))
        self.variable = any(cp.constant is None or k.constant is None for _, _, _, _, cp, k in self.components)
        for link in spec["links"]:
            if "area_m2" in link:
                a, b = indices[link["from"]], indices[link["to"]]
                self.interfaces.append((a, b, conductivity[a], conductivity[b], link))

    def capacity(self, base, start, end, *, cache=None):
        capacity = base.copy()
        for i, _, _, mass, cp, _ in self.components:
            before, after = start[i], end[i]
            matched = None if cache is None else cache.get(i)
            if matched is not None and before == matched[0] and after == matched[1]:
                capacity[i] = matched[2]
            else:
                capacity[i] = mass * cp.mean(before, after)
                if cache is not None:
                    cache[i] = (before, after, capacity[i])
        return capacity

    def laplacian(self, base, temperature):
        matrix = base.copy()
        for a, b, ka, kb, link in self.interfaces:
            resistance = (
                link["from_distance_m"] / ka.at(temperature[a]) + link["to_distance_m"] / kb.at(temperature[b])
            ) / link["area_m2"]
            g = 1 / (resistance + link["contact_resistance_k_w"])
            matrix[a, a] += g
            matrix[b, b] += g
            matrix[a, b] -= g
            matrix[b, a] -= g
        return matrix

    def check_range(self, temperature, time):
        for i, node, material, _, cp, k in self.components:
            if not cp.contains(temperature[i]) or not k.contains(temperature[i]):
                raise ValueError(
                    f"node {node} material {material} outside property table at {temperature[i]:g} K, t={time:g} s"
                )
