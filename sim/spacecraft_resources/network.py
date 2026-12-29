"""Lumped, conductive thermal network with one-sided gray radiating faces."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from sim.spacecraft_resources.fields import _mapping, _normal_body, _number
from sim.spacecraft_resources.materials import (
    MaterialResponse,
    _capacity_probes,
    _constant_heat_capacity,
    _laplacian_probes,
    _private_laplacian,
    validate_materials,
    validate_node_material,
)

SIGMA = 5.670374419e-8
NODE_PREFIX = "thermal_node."
NODE_FIELDS = ("temperature_k", "internal_heat_w", "absorbed_heat_w", "conducted_heat_w", "radiated_heat_w")


def _rows(data, key, path):
    rows = data.get(key, [])
    if not isinstance(rows, list):
        raise ValueError(f"{path}.{key} must be a list")
    return rows


def validate_network(value, path, powered):
    spec = _mapping(value, path, {"nodes", "links", "surfaces", "load_node", "loss_node", "materials"})
    materials = validate_materials(spec.get("materials", {}), path + ".materials")
    nodes = {}
    rows = _rows(spec, "nodes", path)
    if not 1 <= len(rows) <= 128:
        raise ValueError(f"{path}.nodes must contain 1 to 128 nodes")
    for i, row in enumerate(rows):
        p = f"{path}.nodes[{i}]"
        node = _mapping(
            row,
            p,
            {"id", "material", "mass_kg", "volume_m3", "heat_capacity_j_k", "initial_temperature_k", "internal_heat_w"},
        )
        name = node.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) or name in nodes:
            raise ValueError(f"{p}.id must be a unique node identifier")
        _number(node, "initial_temperature_k", p, positive=True)
        validate_node_material(node, materials, p)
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
        link = _mapping(
            row,
            p,
            {"from", "to", "conductance_w_k", "area_m2", "from_distance_m", "to_distance_m", "contact_resistance_k_w"},
        )
        check_ref(link, "from", p)
        check_ref(link, "to", p)
        pair = frozenset((link["from"], link["to"]))
        if len(pair) != 2 or pair in seen:
            raise ValueError(f"{p}: self-links and duplicate conductive links are invalid")
        seen.add(pair)
        if "conductance_w_k" in link:
            if set(link) != {"from", "to", "conductance_w_k"}:
                raise ValueError(f"{p}: explicit conductance conflicts with interface geometry")
            _number(link, "conductance_w_k", p, positive=True)
        else:
            for side in ("from", "to"):
                if "material" not in nodes[link[side]]:
                    raise ValueError(f"{p}: geometry requires material on both nodes")
                _number(link, side + "_distance_m", p, positive=True)
            _number(link, "area_m2", p, positive=True)
            _number(link, "contact_resistance_k_w", p, 0.0)
        links.append(link)

    surfaces = []
    face_ids = set()
    for i, row in enumerate(_rows(spec, "surfaces", path)):
        p = f"{path}.surfaces[{i}]"
        face = _mapping(
            row,
            p,
            {
                "id",
                "node",
                "area_m2",
                "normal_body",
                "solar_absorptivity",
                "infrared_emissivity",
                "applied_flux_schedule",
            },
        )
        check_ref(face, "node", p)
        _number(face, "area_m2", p, positive=True)
        _number(face, "solar_absorptivity", p, high=1.0)
        _number(face, "infrared_emissivity", p, high=1.0)
        face["normal_body"] = _normal_body(face.get("normal_body"), f"{p}.normal_body")
        if "id" in face or "applied_flux_schedule" in face:
            name = face.get("id")
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", name) or name in face_ids:
                raise ValueError(f"{p}.id must be a unique face identifier")
            face_ids.add(name)
        if "applied_flux_schedule" in face:
            points = []
            for j, item in enumerate(_rows(face, "applied_flux_schedule", p)):
                pp = f"{p}.applied_flux_schedule[{j}]"
                point = _mapping(item, pp, {"time_s", "flux_w_m2"})
                _number(point, "time_s", pp)
                _number(point, "flux_w_m2", pp)
                if points and point["time_s"] <= points[-1]["time_s"]:
                    raise ValueError(f"{pp}.time_s must increase strictly")
                points.append(point)
            if not points:
                raise ValueError(f"{p}.applied_flux_schedule needs at least one entry")
            face["applied_flux_schedule"] = points
        surfaces.append(face)
    if materials:
        spec["materials"] = materials
    return dict(spec, nodes=list(nodes.values()), links=links, surfaces=surfaces)


class ThermalNetwork:
    def __init__(self, spec, *, coupled=False, numeric_backend="rust"):
        self.thermal_spec = spec
        if numeric_backend not in {"python", "rust"}:
            raise ValueError("spacecraft resource numeric_backend must be python or rust")
        self.numeric_backend = numeric_backend
        nodes = spec["nodes"]
        names = [n["id"] for n in nodes]
        self.prefixes = [f"{NODE_PREFIX}{name}." for name in names]
        self.node_keys = [tuple(prefix + field for field in NODE_FIELDS) for prefix in self.prefixes]
        self.temperature_keys = [keys[0] for keys in self.node_keys]
        self.capacity = np.array([n.get("heat_capacity_j_k", 0.0) for n in nodes], dtype=float)
        self.materials = MaterialResponse(spec) if spec.get("materials") else None
        self.initial = np.array([n["initial_temperature_k"] for n in nodes])
        if self.materials:
            self.capacity = self.materials.capacity(self.capacity, self.initial, self.initial)
        self.internal = np.array([n["internal_heat_w"] for n in nodes])
        self.load = names.index(spec["load_node"]) if "load_node" in spec else None
        self.loss = names.index(spec["loss_node"]) if "loss_node" in spec else None
        # Node names can contain "__". Only disambiguate colliding pairs,
        # using a separator outside the node identifier alphabet.
        link_ids = [str(link.get("id", f"{link['from']}__{link['to']}")) for link in spec["links"]]
        counts = Counter(link_ids)
        self.link_ids = [
            name if counts[name] == 1 else f"{link['from']}:{link['to']}"
            for name, link in zip(link_ids, spec["links"])
        ]
        self.laplacian = np.zeros((len(nodes), len(nodes)))
        for link in spec["links"]:
            if "conductance_w_k" not in link:
                continue
            a, b = names.index(link["from"]), names.index(link["to"])
            conductance = link["conductance_w_k"]
            self.laplacian[a, a] += conductance
            self.laplacian[b, b] += conductance
            self.laplacian[a, b] -= conductance
            self.laplacian[b, a] -= conductance
        if self.materials and not self.materials.variable:
            self.laplacian = self.materials.laplacian(self.laplacian, self.initial)
        faces = spec["surfaces"]
        self.applied_faces = []
        for face in faces:
            if "applied_flux_schedule" in face:
                schedule = face["applied_flux_schedule"]
                times = np.array([point["time_s"] for point in schedule])
                fluxes = np.array([0.0, *(point["flux_w_m2"] for point in schedule)])
                self.applied_faces.append((face["id"], names.index(face["node"]), face["area_m2"], times, fluxes))
        self.face_area_by_id = {
            str(face["id"]): float(face["area_m2"])
            for face in faces
            if face.get("id") is not None
        }
        self.face_normal_by_id = {
            str(face["id"]): face["normal_body"] for face in faces if face.get("id") is not None
        }
        self.face_node_by_id = {
            str(face["id"]): int(names.index(face["node"]))
            for face in faces
            if face.get("id") is not None
        }
        self.node_index_by_id = {str(name): int(index) for index, name in enumerate(names)}
        self.flux_change_times = tuple(sorted({t for _, _, _, times, _ in self.applied_faces for t in times}))
        self.extended = coupled or self.materials is not None or bool(self.applied_faces)
        self.face_nodes = np.array([names.index(f["node"]) for f in faces], dtype=int)
        self.normals = np.array([f["normal_body"] for f in faces]).reshape(-1, 3)
        self.shortwave_area = np.array([f["area_m2"] * f["solar_absorptivity"] for f in faces])
        self.longwave_area = np.array([f["area_m2"] * f["infrared_emissivity"] for f in faces])
        self.emission = self._sum_by_node(self.longwave_area) * SIGMA
        self._last_native_terms = None

    def _sum_by_node(self, values):
        return np.bincount(self.face_nodes, weights=values, minlength=len(self.capacity))

    def initial_state(self, time_s=0.0):
        state = {
            "temperature_k": float(np.average(self.initial, weights=self.capacity)),
            **dict(zip(self.temperature_keys, self.initial.tolist())),
        }

        if self.extended:
            for prefix, temperature in zip(self.prefixes, self.initial):
                state[prefix + "peak_temperature_k"] = float(temperature)
                state[prefix + "peak_time_s"] = float(time_s)
        if self.applied_faces:
            state["applied_heat_energy_j"] = 0.0
            for name, _, area, _, _ in self.applied_faces:
                state[f"thermal_face.{name}.area_m2"] = area
                state[f"thermal_face.{name}.applied_heat_energy_j"] = 0.0
        # A face may be a destination for an external coupled heat port even
        # when it has no scheduled surface flux. Keep its identity and area in
        # the initial state so resource artifact writers can discover it before
        # the first coupled interval.
        for name, area in self.face_area_by_id.items():
            state.setdefault(f"thermal_face.{name}.area_m2", area)
        return state

    def _solve(self, previous, incoming, h, capacity, laplacian):
        # Backward Euler. Internal conduction cancels pairwise. The Jacobian
        # is positive definite (C/h, conductance Laplacian, radiation slope).
        rate = capacity / h
        temperature = previous.copy()
        linear = laplacian + np.diag(rate)
        for _ in range(100):
            emitted = self.emission * temperature**4
            residual = rate * (temperature - previous) + laplacian @ temperature + emitted - incoming
            jacobian = linear + np.diag(4 * self.emission * temperature**3)
            delta = np.linalg.solve(jacobian, residual)
            temperature -= delta
            if np.all(np.abs(delta) <= 2e-13 * np.maximum(1.0, temperature)):
                if np.all(np.isfinite(temperature)) and np.all(temperature >= 0):
                    return temperature
                break
        raise ArithmeticError("implicit thermal network temperature solve failed to converge")

    def _advance_temperatures(self, previous, incoming, h, time_s):
        if self.materials is None or not self.materials.variable:
            if self.numeric_backend == "rust":
                from sim.rust_spacecraft_backend import thermal_network_step

                temperature, conducted, radiated, stored, residual = thermal_network_step(
                    previous, incoming, self.capacity, self.laplacian, self.emission, h,
                )
                self._last_native_terms = (conducted, radiated, stored, residual)
                return temperature, self.capacity, self.laplacian
            self._last_native_terms = None
            temperature = self._solve(previous, incoming, h, self.capacity, self.laplacian)
            return temperature, self.capacity, self.laplacian
        # Conservative storage uses the interval-mean heat capacity. Conductive
        # resistance and radiative emission use the end-of-step temperatures.
        from scipy.optimize import root

        # Finite-difference probes change one node at a time. Keep only the
        # last exact pair of temperatures per node for this nonlinear solve.
        capacities = {}
        self._last_native_terms = None
        initial_capacity = self.materials.capacity(self.capacity, previous, previous, cache=capacities)
        # Variable conductivity alone still enters this nonlinear branch.
        fixed_capacity = initial_capacity.copy() if _constant_heat_capacity(self.materials) else None
        private_matrix = _private_laplacian(self.materials, self.laplacian)
        evaluate_laplacian = _laplacian_probes(self.materials, self.laplacian)
        initial_laplacian = evaluate_laplacian(previous)
        evaluate_capacity = None
        if fixed_capacity is None:
            evaluate_capacity = _capacity_probes(self.materials, previous, initial_capacity, capacities)

        # Scale by the initial W/K slope so that a small node is resolved
        # even when its neighbor has a much larger thermal mass.
        native_terms = None
        if self.numeric_backend == "rust":
            from sim.rust_spacecraft_backend import _thermal_material_probes

            initial_terms, evaluate_terms = _thermal_material_probes(
                previous, incoming, self.emission, initial_capacity, initial_laplacian, h,
                private_matrix=private_matrix,
            )

            def native_terms(temperature, capacity, laplacian):
                return evaluate_terms(temperature, capacity, laplacian, self.emission)

            slope = initial_terms[4]
            last_key = (previous.dtype, previous.tobytes())
            last_probe = (initial_capacity, initial_laplacian, initial_terms)
        else:
            slope = initial_capacity / h
            slope += initial_laplacian.diagonal() + 4 * self.emission * previous**3

        def probe(temperature):
            # MINPACK can repeat the initial probe and the accepted endpoint.
            # The solver reuses its array, so retain its exact bytes, never a
            # mutable reference. Only this solve has the same load and history.
            nonlocal last_key, last_probe
            if native_terms is not None:
                key = (temperature.dtype, temperature.tobytes())
                if key == last_key:
                    return last_probe
            if (
                fixed_capacity is not None
                and type(temperature) is np.ndarray
                and temperature.dtype == np.float64
                and temperature.shape == fixed_capacity.shape
            ):
                capacity = fixed_capacity.copy()
            elif evaluate_capacity is not None:
                capacity = evaluate_capacity(self.materials, self.capacity, previous, temperature)
            else:
                capacity = self.materials.capacity(self.capacity, previous, temperature, cache=capacities)
            laplacian = evaluate_laplacian(temperature)
            if native_terms is None:
                return capacity, laplacian, None
            last_probe = (capacity, laplacian, native_terms(temperature, capacity, laplacian))
            last_key = key
            return last_probe

        def balance(temperature):
            capacity, laplacian, terms = probe(temperature)
            if terms is not None:
                return terms[0]
            storage = capacity * (temperature - previous) / h
            return storage + laplacian @ temperature + self.emission * temperature**4 - incoming

        solution = root(lambda temperature: balance(temperature) / slope, previous, tol=1e-12)
        temperature = solution.x
        if not (
            np.all(np.isfinite(temperature))
            and np.all(temperature >= 0)
            and np.all(np.abs(solution.fun) <= 2e-12 * np.maximum(1.0, temperature))
        ):
            raise ArithmeticError(f"material thermal network solve failed at t={time_s:g} s")
        self.materials.check_range(temperature, time_s)
        capacity, laplacian, terms = probe(temperature)
        if terms is not None:
            _, conducted, radiated, stored, _, residual = terms
            self._last_native_terms = (conducted, radiated, stored, residual)
        return temperature, capacity, laplacian

    def face_area(self, face_id):
        try:
            return float(self.face_area_by_id[str(face_id)])
        except KeyError as exc:
            raise ValueError(f"Unknown atmospheric-heating face {face_id!r}") from exc

    def advance(
        self, result, old, thermal, power, sun_body, earth_dirs, weights, surface_sun, h,
        *, atmospheric_heat_w=0.0, atmospheric_heat_id=None, atmospheric_node_id=None,
        atmospheric_heat_by_face=None, atmospheric_heat_by_node=None,
    ):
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
            controlled_heat = result.get("resource_load_heat_w")
            if controlled_heat is None:
                internal[self.load] += (result["load_served_w"] - housekeeping) * power["load_heat_fraction"]
            else:
                internal[self.load] += float(controlled_heat)
                for load in power.get("controlled_loads", ()):
                    identifier = str(load.get("id", ""))
                    heat = float(result.get(f"resource_load.{identifier}.heat_w", 0.0))
                    if heat == 0.0:
                        continue
                    target = str(load.get("heat_node_id") or self.thermal_spec["load_node"])
                    try:
                        target_index = self.node_index_by_id[target]
                    except KeyError as exc:
                        raise ValueError(f"Unknown controlled-load heat node {target!r}") from exc
                    internal[target_index] += heat
            internal[self.loss] += housekeeping * power["load_heat_fraction"]
            internal[self.loss] += result["conversion_loss_w"] + result["battery_loss_w"]
        # A heater is a named thermal source.  Its electrical consumption is
        # already included in the battery ledger, so only its served heat is
        # added here.  Prefixes keep this additive and sparse for old states.
        controlled_loads = power.get("controlled_loads", ())
        for load in controlled_loads:
            identifier = str(load.get("id", ""))
            key = f"resource_control.heater.{identifier}.heat_w"
            if key not in result:
                continue
            control = load.get("thermal_control", {})
            node_id = str(control.get("heater_node_id", control.get("node_id", "")))
            try:
                node_index = self.node_index_by_id[node_id]
            except KeyError as exc:
                raise ValueError(f"Unknown resource-control heater node {node_id!r}") from exc
            internal[node_index] += float(result[key])
        previous = np.array([old[key] for key in self.temperature_keys])
        applied = np.zeros_like(previous)
        for name, node, area, times, fluxes in self.applied_faces:
            flux = float(fluxes[np.searchsorted(times, result["interval_start_s"], side="right")])
            watts = area * flux
            applied[node] += watts
            prefix = f"thermal_face.{name}."
            result.update(
                {prefix + "applied_flux_w_m2": flux, prefix + "applied_heat_w": watts, prefix + "area_m2": area}
            )
            energy_key = prefix + "applied_heat_energy_j"
            # Older saved states have only a vehicle total. Preserve unknown face totals.
            if energy_key in old:
                result[energy_key] = old[energy_key] + watts * h
        external = float(atmospheric_heat_w or 0.0)
        if external < 0.0 or not np.isfinite(external):
            raise ValueError("atmospheric_heat_w must be finite and nonnegative")
        if atmospheric_heat_by_face is not None and atmospheric_heat_id is not None:
            raise ValueError("atmospheric_heat_by_face cannot be combined with atmospheric_heat_id")
        if atmospheric_heat_by_node is not None and atmospheric_node_id is not None:
            raise ValueError("atmospheric_heat_by_node cannot be combined with atmospheric_node_id")
        face_heating = {} if atmospheric_heat_by_face is None else dict(atmospheric_heat_by_face)
        if atmospheric_heat_id is not None:
            face_heating[str(atmospheric_heat_id)] = external
        node_heating = {} if atmospheric_heat_by_node is None else dict(atmospheric_heat_by_node)
        if atmospheric_node_id is not None:
            node_heating[str(atmospheric_node_id)] = external
        for face_key, face_external in face_heating.items():
            try:
                node = self.face_node_by_id[str(face_key)]
                area = self.face_area_by_id[str(face_key)]
            except KeyError as exc:
                raise ValueError(f"Unknown atmospheric-heating face {face_key!r}") from exc
            face_external = float(face_external)
            if not np.isfinite(face_external) or face_external < 0.0:
                raise ValueError("atmospheric face heat must be finite and nonnegative")
            face_prefix = f"thermal_face.{face_key}."
            result[face_prefix + "area_m2"] = area
            result[face_prefix + "atmospheric_heat_w"] = face_external
            result[face_prefix + "atmospheric_heat_energy_j"] = old.get(
                face_prefix + "atmospheric_heat_energy_j", 0.0
            ) + face_external * h
            result[face_prefix + "atmospheric_heat_load_j_m2"] = old.get(
                face_prefix + "atmospheric_heat_load_j_m2", 0.0
            ) + face_external * h / area
            applied[node] += face_external
        for node_key, node_external in node_heating.items():
            try:
                node = self.node_index_by_id[str(node_key)]
            except KeyError as exc:
                raise ValueError(f"Unknown atmospheric-heating node {node_key!r}") from exc
            node_external = float(node_external)
            if not np.isfinite(node_external) or node_external < 0.0:
                raise ValueError("atmospheric node heat must be finite and nonnegative")
            applied[node] += node_external
        if face_heating or node_heating:
            external = float(sum(face_heating.values()) + sum(node_heating.values()))
        coupled = bool(face_heating or node_heating)
        if not coupled and external:
            raise ValueError("Atmospheric heat requires an explicit receiver.")
        incoming = absorbed + internal
        if self.applied_faces or coupled:
            incoming += applied
            result["applied_heat_w"] = float(sum(applied))
            result["applied_heat_energy_j"] = old.get("applied_heat_energy_j", 0.0) + h * result["applied_heat_w"]
        temperature, capacity, laplacian = self._advance_temperatures(previous, incoming, h, result["time_s"])
        native_terms = self._last_native_terms
        if native_terms is None:
            radiated = self.emission * temperature**4
            conducted = -(laplacian @ temperature)
            node_storage = capacity * (temperature - previous) / h
            thermal_residual = float(sum(incoming - radiated) + sum(conducted) - sum(node_storage))
        else:
            conducted, radiated, node_storage, thermal_residual = native_terms
        stored = capacity @ (temperature - previous) / h
        # Retain signed per-link conduction for review and activity coupling.
        # A positive value flows from the declared ``from`` node to ``to``.
        # The solved Laplacian includes both fixed and material-derived links.
        for index, link in enumerate(self.thermal_spec["links"]):
            source = str(link["from"])
            target = str(link["to"])
            source_index = self.node_index_by_id[source]
            target_index = self.node_index_by_id[target]
            conductance = float(max(0.0, -laplacian[source_index, target_index]))
            flow = conductance * (temperature[source_index] - temperature[target_index])
            prefix = f"thermal_link.link_{index}."
            result.update({
                prefix + "link_id": self.link_ids[index],
                prefix + "source_node_id": source,
                prefix + "target_node_id": target,
                prefix + "heat_w": float(flow),
                prefix + "conductive_heat_w": float(flow),
            })
        for i, keys in enumerate(self.node_keys):
            terms = temperature[i], internal[i], absorbed[i], conducted[i], radiated[i]
            result.update(zip(keys, map(float, terms)))
            if self.extended:
                prefix = self.prefixes[i]
                peak = old.get(prefix + "peak_temperature_k", previous[i])
                peak_time = old.get(prefix + "peak_time_s", result["interval_start_s"])
                if temperature[i] > peak:
                    peak, peak_time = temperature[i], result["time_s"]
                result.update(
                    {
                        prefix + "peak_temperature_k": float(peak),
                        prefix + "peak_time_s": float(peak_time),
                        prefix + "stored_heat_w": float(node_storage[i]),
                        prefix + "applied_heat_w": float(applied[i]),
                    }
                )
        weights = (
            self.materials.capacity(self.capacity, temperature, temperature)
            if self.materials and self.materials.variable
            else capacity
        )
        result.update(
            temperature_k=float(np.average(temperature, weights=weights)),
            solar_heat_w=float(sum(direct)),
            albedo_heat_w=float(sum(albedo)),
            earth_ir_heat_w=float(sum(earth_ir)),
            internal_heat_w=float(sum(internal)),
            radiated_heat_w=float(sum(radiated)),
            stored_heat_w=float(stored),
            thermal_balance_residual_w=float(thermal_residual),
        )
