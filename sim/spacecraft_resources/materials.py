"""Material properties for lumped, fixed-mass thermal components (SI)."""

from __future__ import annotations

import math
from bisect import bisect_right
from operator import is_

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


def _conductivity(prop, temperature, index, cache):
    if cache is None:
        return prop.at(temperature[index])
    if cache[index] is None:
        cache[index] = prop.at(temperature[index])
    return cache[index]


def _conductance(interface, temperature, cache=None):
    a, b, ka, kb, link = interface
    resistance = (
        link["from_distance_m"] / _conductivity(ka, temperature, a, cache)
        + link["to_distance_m"] / _conductivity(kb, temperature, b, cache)
    ) / link["area_m2"]
    return 1 / (resistance + link["contact_resistance_k_w"])


def _fill_capacity(capacity, components, start, end, cache):
    for i, _, _, mass, cp, _ in components:
        before, after = start[i], end[i]
        matched = None if cache is None else cache.get(i)
        if matched is not None and before == matched[0] and after == matched[1]:
            capacity[i] = matched[2]
        else:
            capacity[i] = mass * cp.mean(before, after)
            if cache is not None:
                cache[i] = (before, after, capacity[i])
    return capacity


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
        return _fill_capacity(base.copy(), self.components, start, end, cache)

    def laplacian(self, base, temperature):
        return self._assemble(base, temperature)

    def _assemble(self, base, temperature, conductances=None, conductivities=None):
        matrix = base.copy()
        for interface in self.interfaces:
            a, b = interface[:2]
            g = _conductance(interface, temperature, conductivities)
            if conductances is not None:
                conductances.append(g)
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


_FULL_CAPACITY = MaterialResponse.capacity
_FULL_LAPLACIAN = MaterialResponse.laplacian
_FULL_ASSEMBLY = MaterialResponse._assemble
_PROPERTY_AT = Property.at
_PROPERTY_MEAN = Property.mean


def _standard_material_callbacks(materials):
    # Either callback can change data used by the other between probes.
    # Only reuse assembled capacities or interfaces when both are standard.
    return (
        type(materials) is MaterialResponse
        and MaterialResponse.capacity is _FULL_CAPACITY
        and MaterialResponse.laplacian is _FULL_LAPLACIAN
        and MaterialResponse._assemble is _FULL_ASSEMBLY
        and "capacity" not in vars(materials)
        and "laplacian" not in vars(materials)
        and "_assemble" not in vars(materials)
        and Property.at is _PROPERTY_AT
        and Property.mean is _PROPERTY_MEAN
        and all(
            type(cp) is Property and "at" not in vars(cp) and "mean" not in vars(cp)
            and type(k) is Property and "at" not in vars(k)
            for _, _, _, _, cp, k in materials.components
        )
    )


def _constant_heat_capacity(materials):
    """Skip repeated assembly only for unmodified, constant specific heats."""
    return _standard_material_callbacks(materials) and all(
        cp.constant is not None for _, _, _, _, cp, _ in materials.components
    )


def _capacity_probes(materials, previous, initial, cache):
    """Limit the existing pair-cache loop to changed nodes within one solve."""
    # Array comparisons pay off on larger networks. A dense row mapping
    # means there are no explicit, nonmaterial capacities to copy from base.
    if (
        type(initial) is not np.ndarray or initial.dtype != np.float64 or initial.ndim != 1
        or type(previous) is not np.ndarray or previous.dtype != np.float64 or previous.shape != initial.shape
        or initial.size < 32 or not _standard_material_callbacks(materials)
        or type(materials.components) is not list or len(materials.components) != initial.size
        or any(
            type(row) is not tuple or type(row[0]) is not int or row[0] != i
            for i, row in enumerate(materials.components)
        )
    ):
        return None

    # MINPACK reuses its trial buffer, and the balance consumer can retain
    # or change the array it received. Store private copies for this solve.
    shape = initial.shape
    rows = tuple(materials.components)
    before, after, values = previous.copy(), previous.copy(), initial.copy()

    def evaluate(response, base, start, end):
        nonlocal before, after, values
        if (
            values is None or response is not materials
            # Balance callbacks can replace or reorder rows in place.
            or type(response.components) is not list or len(response.components) != shape[0]
            or not all(map(is_, rows, response.components))
            or MaterialResponse.capacity is not _FULL_CAPACITY or "capacity" in vars(response)
            or type(base) is not np.ndarray or base.dtype != np.float64 or base.shape != shape
            or type(start) is not np.ndarray or start.dtype != np.float64 or start.shape != shape
            or type(end) is not np.ndarray or end.dtype != np.float64 or end.shape != shape
            or not np.isfinite(start).all() or not np.isfinite(end).all()
        ):
            values = None
            return response.capacity(base, start, end, cache=cache)

        changed = ((before != start) | (after != end)).nonzero()[0]
        if changed.size == 0:
            return values.copy()
        components = (rows[i] for i in changed)
        # Keep the ordinary dictionary current. If a probe raises, a retry
        # uses the full loop so it can recover from partially updated rows.
        result, values = values, None
        _fill_capacity(result, components, start, end, cache)
        before, after, values = start.copy(), end.copy(), result.copy()
        return result

    return evaluate


def _private_laplacian(materials, base):
    """The default assembly starts from a fresh private copy of the base."""
    return type(base) is np.ndarray and _standard_material_callbacks(materials)


def _laplacian_probes(materials, base):
    """Reuse unchanged interfaces while differencing one thermal solve."""

    def full(temperature):
        return materials.laplacian(base, temperature)

    # On tiny networks the cost of indexing outweighs the saved work.
    if (
        not _private_laplacian(materials, base)
        or len(materials.interfaces) < 8
        or base.dtype != np.float64
    ):
        return full

    incident = [[] for _ in base]
    variable = np.zeros(len(base), dtype=bool)
    properties = [None] * len(base)
    pairs = set()
    for index, (a, b, ka, kb, _) in enumerate(materials.interfaces):
        # Direct callers may bypass validate_network or supply custom properties.
        if a == b or (a, b) in pairs or (b, a) in pairs:
            return full
        pairs.add((a, b))
        for row, prop in ((a, ka), (b, kb)):
            if type(prop) is not Property or "at" in vars(prop):
                return full
            if properties[row] is not None and properties[row] is not prop:
                return full
            properties[row] = prop
            variable[row] = prop.constant is None
            incident[row].append(index)
    links = np.asarray([edge[:2] for edge in materials.interfaces])
    left, right = links.T
    endpoints = links.ravel()
    anchor = None

    def update(temperature, changed, matrix, conductances, conductivities):
        result = matrix.copy()
        values = conductances.copy()
        cache = conductivities.copy()
        for row in changed:
            cache[row] = None
        rows = set()
        if changed.size == 1:
            indices = incident[changed[0]]
        else:
            indices = sorted({*incident[changed[0]], *incident[changed[1]]})
        for index in indices:
            interface = materials.interfaces[index]
            a, b = interface[:2]
            g = values[index] = _conductance(interface, temperature, cache)
            # Validated links have unique unordered pairs, so each affected
            # off-diagonal gets exactly one subtraction from its base value.
            result[a, b] = base[a, b] - g
            result[b, a] = base[b, a] - g
            rows.add(a)
            rows.add(b)
        # Replay each touched diagonal in original link order. Subtracting
        # old contributions from a rounded diagonal would lose bits.
        for row in sorted(rows):
            diagonal = base[row, row]
            for index in incident[row]:
                diagonal += values[index]
            result[row, row] = diagonal
        return result

    def evaluate(temperature):
        nonlocal anchor
        if (
            type(temperature) is not np.ndarray
            or temperature.dtype != np.float64
            or temperature.shape != (len(base),)
            or not np.isfinite(temperature).all()
        ):
            return full(temperature)
        bits = temperature.view(np.uint64)
        if anchor is not None:
            previous, matrix, conductances, conductivities = anchor
            # Heat capacity can vary even when conductivity is fixed.
            changed = ((bits != previous) & variable).nonzero()[0]
            if changed.size == 0:
                return matrix.copy()
            # A Jacobian column can differ from the anchor by both the
            # current perturbation and removal of an earlier one.
            if changed.size <= 2:
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        return update(temperature, changed, matrix, conductances, conductivities)
                except ArithmeticError:
                    # Preserve original warning/error order for extreme data.
                    return full(temperature)

        cache = [None] * len(base)
        try:
            with np.errstate(over="raise", invalid="raise"):
                values = [_conductance(edge, temperature, cache) for edge in materials.interfaces]
                result = base.copy()
                weights = np.asarray(values)
                # Pairs are unique. Apply repeated diagonal additions
                # unbuffered, in the same a, b order as the scalar loop.
                result[left, right] -= weights
                result[right, left] -= weights
                np.add.at(result, (endpoints, endpoints), weights.repeat(2))
        except ArithmeticError:
            return full(temperature)
        # MINPACK can mutate its argument between probes. Keep private copies.
        anchor = (bits.copy(), result.copy(), values, cache) if np.isfinite(result).all() else None
        return result

    return evaluate
