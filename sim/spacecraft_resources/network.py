"""Lumped, conductive thermal network with one-sided gray radiating faces."""

from __future__ import annotations

import re

import numpy as np

from sim.spacecraft_resources.fields import _mapping, _normal_body, _number

SIGMA = 5.670374419e-8
NODE_PREFIX = "thermal_node."
NODE_FIELDS = ("temperature_k", "internal_heat_w", "absorbed_heat_w", "conducted_heat_w", "radiated_heat_w")


def _rows(data, key, path):
    rows = data.get(key, [])
    if not isinstance(rows, list):
        raise ValueError(f"{path}.{key} must be a list")
    return rows


def validate_network(value, path, powered):
    spec = _mapping(value, path, {"nodes", "links", "surfaces", "load_node", "loss_node"})
    nodes = {}
    rows = _rows(spec, "nodes", path)
    if not 1 <= len(rows) <= 128:
        raise ValueError(f"{path}.nodes must contain 1 to 128 nodes")
    for i, row in enumerate(rows):
        p = f"{path}.nodes[{i}]"
        node = _mapping(row, p, {"id", "heat_capacity_j_k", "initial_temperature_k", "internal_heat_w"})
        name = node.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) or name in nodes:
            raise ValueError(f"{p}.id must be a unique node identifier")
        _number(node, "heat_capacity_j_k", p, positive=True)
        _number(node, "initial_temperature_k", p, positive=True)
        _number(node, "internal_heat_w", p, 0.0)
        nodes[name] = node

    def check_ref(item, key, p):
        if not isinstance(item.get(key), str) or item[key] not in nodes:
            raise ValueError(f"{p}.{key} must reference a declared thermal node")

    if powered:
        check_ref(spec, "load_node", path)
        spec.setdefault("loss_node", spec["load_node"])
        check_ref(spec, "loss_node", path)
    elif "load_node" in spec or "loss_node" in spec:
        raise ValueError(f"{path}: electrical heat routing requires enabled power")

    links = []
    seen = set()
    for i, row in enumerate(_rows(spec, "links", path)):
        p = f"{path}.links[{i}]"
        link = _mapping(row, p, {"from", "to", "conductance_w_k"})
        check_ref(link, "from", p)
        check_ref(link, "to", p)
        pair = frozenset((link["from"], link["to"]))
        if len(pair) != 2 or pair in seen:
            raise ValueError(f"{p}: self-links and duplicate conductive links are invalid")
        seen.add(pair)
        _number(link, "conductance_w_k", p, positive=True)
        links.append(link)

    surfaces = []
    for i, row in enumerate(_rows(spec, "surfaces", path)):
        p = f"{path}.surfaces[{i}]"
        face = _mapping(row, p, {"node", "area_m2", "normal_body", "solar_absorptivity", "infrared_emissivity"})
        check_ref(face, "node", p)
        _number(face, "area_m2", p, positive=True)
        _number(face, "solar_absorptivity", p, high=1.0)
        _number(face, "infrared_emissivity", p, high=1.0)
        face["normal_body"] = _normal_body(face.get("normal_body"), f"{p}.normal_body")
        surfaces.append(face)
    return dict(spec, nodes=list(nodes.values()), links=links, surfaces=surfaces)


class ThermalNetwork:
    def __init__(self, spec):
        nodes = spec["nodes"]
        names = [n["id"] for n in nodes]
        self.prefixes = [f"{NODE_PREFIX}{name}." for name in names]
        self.node_keys = [tuple(prefix + field for field in NODE_FIELDS) for prefix in self.prefixes]
        self.temperature_keys = [keys[0] for keys in self.node_keys]
        self.capacity = np.array([n["heat_capacity_j_k"] for n in nodes])
        self.initial = np.array([n["initial_temperature_k"] for n in nodes])
        self.internal = np.array([n["internal_heat_w"] for n in nodes])
        self.load = names.index(spec["load_node"]) if "load_node" in spec else None
        self.loss = names.index(spec["loss_node"]) if "loss_node" in spec else None
        self.laplacian = np.zeros((len(nodes), len(nodes)))
        for link in spec["links"]:
            a, b = names.index(link["from"]), names.index(link["to"])
            conductance = link["conductance_w_k"]
            self.laplacian[a, a] += conductance
            self.laplacian[b, b] += conductance
            self.laplacian[a, b] -= conductance
            self.laplacian[b, a] -= conductance
        faces = spec["surfaces"]
        self.face_nodes = np.array([names.index(f["node"]) for f in faces], dtype=int)
        self.normals = np.array([f["normal_body"] for f in faces]).reshape(-1, 3)
        self.shortwave_area = np.array([f["area_m2"] * f["solar_absorptivity"] for f in faces])
        self.longwave_area = np.array([f["area_m2"] * f["infrared_emissivity"] for f in faces])
        self.emission = self._sum_by_node(self.longwave_area) * SIGMA

    def _sum_by_node(self, values):
        return np.bincount(self.face_nodes, weights=values, minlength=len(self.capacity))

    def initial_state(self):
        return {
            "temperature_k": float(np.average(self.initial, weights=self.capacity)),
            **dict(zip(self.temperature_keys, self.initial.tolist())),
        }

    def _solve(self, previous, incoming, h):
        # Backward Euler. Internal conduction cancels pairwise. The Jacobian
        # is positive definite (C/h, conductance Laplacian, radiation slope).
        rate = self.capacity / h
        temperature = previous.copy()
        linear = self.laplacian + np.diag(rate)
        for _ in range(100):
            emitted = self.emission * temperature**4
            residual = rate * (temperature - previous) + self.laplacian @ temperature + emitted - incoming
            jacobian = linear + np.diag(4 * self.emission * temperature**3)
            delta = np.linalg.solve(jacobian, residual)
            temperature -= delta
            if np.all(np.abs(delta) <= 2e-13 * np.maximum(1.0, temperature)):
                if np.all(np.isfinite(temperature)) and np.all(temperature >= 0):
                    return temperature
                break
        raise ArithmeticError("implicit thermal network temperature solve failed to converge")

    def advance(self, result, old, thermal, power, sun_body, earth_dirs, weights, surface_sun, h):
        direct = self.shortwave_area * np.maximum(0.0, self.normals @ sun_body) * result["solar_irradiance_w_m2"]
        # Bound scratch at high Earth quadrature orders, independent of face count.
        albedo = np.empty(len(self.normals))
        earth_ir = np.empty(len(self.normals))
        sunlit_weights = weights * surface_sun
        for first in range(0, len(self.normals), 32):
            batch = slice(first, first + 32)
            incident = np.maximum(0.0, earth_dirs @ self.normals[batch].T)
            albedo[batch] = self.shortwave_area[batch] * (sunlit_weights @ incident)
            earth_ir[batch] = self.longwave_area[batch] * (weights @ incident)
        albedo *= thermal["earth_albedo"] * thermal["solar_irradiance_w_m2"]
        earth_ir *= thermal["earth_ir_w_m2"]
        absorbed = self._sum_by_node(direct + albedo + earth_ir)
        internal = self.internal.copy()
        if self.load is not None:
            housekeeping = result.get("housekeeping_served_w", 0.0)
            internal[self.load] += (result["load_served_w"] - housekeeping) * power["load_heat_fraction"]
            internal[self.loss] += housekeeping * power["load_heat_fraction"]
            internal[self.loss] += result["conversion_loss_w"] + result["battery_loss_w"]
        previous = np.array([old[key] for key in self.temperature_keys])
        temperature = self._solve(previous, absorbed + internal, h)
        radiated = self.emission * temperature**4
        conducted = -(self.laplacian @ temperature)
        stored = self.capacity @ (temperature - previous) / h
        for i, keys in enumerate(self.node_keys):
            terms = temperature[i], internal[i], absorbed[i], conducted[i], radiated[i]
            result.update(zip(keys, map(float, terms)))
        result.update(
            temperature_k=float(np.average(temperature, weights=self.capacity)),
            solar_heat_w=float(sum(direct)),
            albedo_heat_w=float(sum(albedo)),
            earth_ir_heat_w=float(sum(earth_ir)),
            internal_heat_w=float(sum(internal)),
            radiated_heat_w=float(sum(radiated)),
            stored_heat_w=float(stored),
            thermal_balance_residual_w=float(sum(absorbed + internal - radiated) - stored),
        )
