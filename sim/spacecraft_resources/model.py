"""Spacecraft thermal models and bounded battery; SI except orbit km and battery Wh.

Earth radiation uses deterministic apparent-disk quadrature of a uniform
Lambertian sphere. Panels are electrically connected, thermally external to
the body node. This is an engineering model, not hardware qualification.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from operator import itemgetter
from typing import Any

import numpy as np

from sim.aero import resolve_vehicle_aero_properties
from sim.dynamics.coupling import CouplingConnection, CouplingCoordinator, CouplingGraph, CouplingModel, CouplingPort
from sim.dynamics.orbit.atmosphere import atmosphere_state_from_model
from sim.dynamics.orbit.eclipse import resolve_srp_geometry, srp_shadow_factor
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM
from sim.dynamics.orbit.epoch import AU_KM
from sim.dynamics.reentry import (
    ReentryConfig,
    ReentryObjectProperties,
    atmospheric_flow_for_state,
    atmospheric_metrics_for_flow,
    reentry_config_from_dynamics,
)
from sim.dynamics.spacecraft_geometry import _profile_ray_areas
from sim.spacecraft_resources.controls import ResourceControlSet, _clock_tolerance, validate_controlled_loads
from sim.spacecraft_resources.fields import _mapping, _normal_body, _number
from sim.spacecraft_resources.network import SIGMA, ThermalNetwork, validate_network
from sim.utils.quaternion import quaternion_to_dcm_bn

_SCHEDULE_TIME = itemgetter("time_s")

ENERGY_RATES = {
    "solar_generation": "solar_generation_w",
    "load_served": "load_served_w",
    "unmet_load": "unmet_load_w",
    "curtailed": "curtailed_power_w",
    "battery_charge": "battery_charge_w",
    "battery_discharge": "battery_discharge_w",
    "battery_loss": "battery_loss_w",
    "conversion_loss": "conversion_loss_w",
    "solar_heat": "solar_heat_w",
    "albedo_heat": "albedo_heat_w",
    "earth_ir_heat": "earth_ir_heat_w",
    "internal_heat": "internal_heat_w",
    "radiated_heat": "radiated_heat_w",
}


def validate_resource_specs(specs: dict, path="specs") -> tuple[dict, dict]:
    """Validate without loading geometry, plugins, or executing a scenario."""
    numeric_backend = specs.get("numeric_backend", "rust")
    if not isinstance(numeric_backend, str) or numeric_backend not in {"python", "rust"}:
        raise ValueError(f"{path}.numeric_backend must be python or rust")
    thermal = _mapping(
        specs.get("thermal", {}),
        f"{path}.thermal",
        {
            "enabled",
            "initial_temperature_k",
            "heat_capacity_j_k",
            "solar_absorptivity",
            "infrared_emissivity",
            "projected_area_m2",
            "radiating_area_m2",
            "area_mode",
            "internal_heat_w",
            "earth_albedo",
            "earth_ir_w_m2",
            "solar_irradiance_w_m2",
            "max_step_s",
            "earth_quadrature_order",
            "network",
            "atmospheric_heating",
        },
    )
    power = _mapping(
        specs.get("power", {}),
        f"{path}.power",
        {
            "enabled",
            "panels",
            "baseline_load_w",
            "housekeeping_load_w",
            "housekeeping_reserve_wh",
            "load_schedule",
            "load_heat_fraction",
            "conversion_efficiency",
            "battery_capacity_wh",
            "initial_soc",
            "charge_efficiency",
            "discharge_efficiency",
            "max_charge_w",
            "max_discharge_w",
            "solar_irradiance_w_m2",
            "max_step_s",
            "controlled_loads",
            "loads",
        },
    )
    for name, data in (("thermal", thermal), ("power", power)):
        if not isinstance(data.get("enabled", False), bool):
            raise ValueError(f"{path}.{name}.enabled must be boolean")
        if not data.get("enabled", False):
            if set(data) - {"enabled"}:
                raise ValueError(f"{path}.{name}: parameters require enabled: true")
            continue
        _number(data, "solar_irradiance_w_m2", f"{path}.{name}", 1361.0)
        _number(data, "max_step_s", f"{path}.{name}", 1.0, positive=True)
    if thermal.get("enabled"):
        p = f"{path}.thermal"
        if "network" in thermal:
            shared = {"enabled", "network", "earth_albedo", "earth_ir_w_m2",
                      "earth_quadrature_order", "solar_irradiance_w_m2", "max_step_s",
                      "atmospheric_heating"}
            extra = set(thermal) - shared
            if extra:
                raise ValueError(f"{p}: network and single-node fields cannot be mixed: {sorted(extra)}")
            thermal["network"] = validate_network(thermal["network"], p + ".network", power.get("enabled", False))
        else:
            for key in ("initial_temperature_k", "heat_capacity_j_k", "radiating_area_m2"):
                _number(thermal, key, p, positive=True)
            for key in ("solar_absorptivity", "infrared_emissivity"):
                _number(thermal, key, p, high=1.0)
            mode = thermal.setdefault("area_mode", "constant")
            if not isinstance(mode, str) or mode not in {"constant", "geometry"}:
                raise ValueError(f"{p}.area_mode must be constant or geometry")
            if mode == "constant":
                _number(thermal, "projected_area_m2", p, positive=True)
            elif "projected_area_m2" in thermal:
                raise ValueError(f"{p}: geometry and projected_area_m2 are mutually exclusive")
            _number(thermal, "internal_heat_w", p, 0.0)
        _number(thermal, "earth_albedo", p, 0.3, high=1.0)
        _number(thermal, "earth_ir_w_m2", p, 237.0)
        _validate_atmospheric_heating(thermal, p, network=thermal.get("network"))
        order = thermal.setdefault("earth_quadrature_order", 8)
        if isinstance(order, bool) or not isinstance(order, int) or not 4 <= order <= 64:
            raise ValueError(f"{p}.earth_quadrature_order must be an integer in [4, 64]")
    if power.get("enabled"):
        p = f"{path}.power"
        baseline = _number(power, "baseline_load_w", p)
        housekeeping = _number(power, "housekeeping_load_w", p) if "housekeeping_load_w" in power else 0.0
        if not math.isfinite(baseline + housekeeping):
            raise ValueError(f"{p}.baseline_load_w plus housekeeping_load_w must be finite")
        if "load_schedule" in power:
            schedule = power["load_schedule"]
            if not isinstance(schedule, list):
                raise ValueError(f"{p}.load_schedule must be a list")
            points = []
            for i, item in enumerate(schedule):
                pp = f"{p}.load_schedule[{i}]"
                point = _mapping(item, pp, {"time_s", "load_w"})
                _number(point, "time_s", pp)
                load = _number(point, "load_w", pp)
                if not math.isfinite(load + housekeeping):
                    raise ValueError(f"{pp}.load_w plus housekeeping_load_w must be finite")
                if points and points[-1]["time_s"] >= point["time_s"]:
                    raise ValueError(f"{pp}.time_s must increase strictly")
                points.append(point)
            power["load_schedule"] = points
        validate_controlled_loads(power, p, thermal=thermal)
        _number(power, "battery_capacity_wh", p, positive=True)
        if "housekeeping_reserve_wh" in power:
            _number(power, "housekeeping_reserve_wh", p, high=power["battery_capacity_wh"])
            if power["housekeeping_reserve_wh"] and not housekeeping:
                raise ValueError(f"{p}.housekeeping_reserve_wh requires a positive housekeeping_load_w")
        _number(power, "initial_soc", p, high=1.0)
        _number(power, "load_heat_fraction", p, 1.0, high=1.0)
        for key, default in (
            ("conversion_efficiency", 0.95),
            ("charge_efficiency", 0.95),
            ("discharge_efficiency", 0.95),
        ):
            _number(power, key, p, default, high=1.0, positive=True)
        for key in ("max_charge_w", "max_discharge_w"):
            _number(power, key, p)
        panels = power.get("panels")
        if not isinstance(panels, list) or not panels:
            raise ValueError(f"{p}.panels must be a nonempty list")
        normalized = []
        for i, item in enumerate(panels):
            pp = f"{p}.panels[{i}]"
            panel = _mapping(item, pp, {"area_m2", "normal_body", "efficiency"})
            _number(panel, "area_m2", pp, positive=True)
            _number(panel, "efficiency", pp, high=1.0)
            panel["normal_body"] = _normal_body(panel.get("normal_body"), f"{pp}.normal_body")
            normalized.append(panel)
        power["panels"] = normalized
    if thermal.get("enabled") and power.get("enabled"):
        if thermal["solar_irradiance_w_m2"] != power["solar_irradiance_w_m2"]:
            raise ValueError(f"{path}: thermal and power solar irradiance must agree")
    return thermal, power


def _validate_atmospheric_heating(thermal: dict, path: str, *, network: dict | None) -> None:
    """Validate opt-in trajectory-to-thermal coupling settings."""
    raw = thermal.get("atmospheric_heating")
    if "atmospheric_heating" not in thermal:
        return
    if not isinstance(raw, dict):
        raise ValueError(f"{path}.atmospheric_heating must be a mapping")
    allowed = {
        "enabled", "face_id", "node_id", "area_m2", "absorption_fraction",
        "heat_rate_coefficient", "receivers", "distribution_model",
        "angle_exponent", "regime_factors", "reference_area_m2",
    }
    extra = set(raw) - allowed
    if extra:
        raise ValueError(f"{path}.atmospheric_heating has unknown fields: {sorted(extra)}")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"{path}.atmospheric_heating.enabled must be boolean")
    if not enabled:
        if set(raw) - {"enabled"}:
            raise ValueError(f"{path}.atmospheric_heating parameters require enabled: true")
        return
    thermal["atmospheric_heating"] = raw = dict(raw)
    if "receivers" in raw:
        if network is None:
            raise ValueError(f"{path}.atmospheric_heating.receivers requires a network")
        if any(key in raw for key in ("face_id", "node_id", "area_m2")):
            raise ValueError(f"{path}.atmospheric_heating.receivers cannot be combined with face_id, node_id or area_m2")
        receivers = raw["receivers"]
        if not isinstance(receivers, list) or not receivers:
            raise ValueError(f"{path}.atmospheric_heating.receivers must be a nonempty list")
        faces = {str(item.get("id")): item for item in network.get("surfaces", []) if item.get("id") is not None}
        nodes = {str(item.get("id")): item for item in network.get("nodes", []) if item.get("id") is not None}
        normalized = []
        for index, receiver in enumerate(receivers):
            rp = f"{path}.atmospheric_heating.receivers[{index}]"
            receiver = _mapping(receiver, rp, {"face_id", "node_id", "weight", "absorption_fraction", "area_m2"})
            has_face, has_node = receiver.get("face_id") is not None, receiver.get("node_id") is not None
            if has_face == has_node:
                raise ValueError(f"{rp} requires exactly one face_id or node_id")
            if has_face:
                face_id = str(receiver["face_id"])
                if face_id not in faces:
                    raise ValueError(f"{rp}.face_id must reference a declared thermal face")
                if "area_m2" in receiver:
                    raise ValueError(f"{rp}.area_m2 is not allowed for a face receiver")
            else:
                node_id = str(receiver["node_id"])
                if node_id not in nodes:
                    raise ValueError(f"{rp}.node_id must reference a declared thermal node")
                if "area_m2" not in receiver:
                    raise ValueError(f"{rp}.area_m2 is required for a node receiver")
                _number(receiver, "area_m2", rp, positive=True)
            _number(receiver, "weight", rp, 1.0, positive=True)
            # The global fraction scales the entire receiver set once.
            _number(receiver, "absorption_fraction", rp, 1.0, high=1.0)
            normalized.append(receiver)
        raw["receivers"] = normalized
    elif network is not None:
        faces = {str(item.get("id")) for item in network.get("surfaces", []) if item.get("id") is not None}
        nodes = {str(item.get("id")) for item in network.get("nodes", []) if item.get("id") is not None}
        face_id = raw.get("face_id")
        node_id = raw.get("node_id")
        if face_id is not None and str(face_id) not in faces:
            raise ValueError(f"{path}.atmospheric_heating.face_id must reference a declared thermal face")
        if node_id is not None and str(node_id) not in nodes:
            raise ValueError(f"{path}.atmospheric_heating.node_id must reference a declared thermal node")
        if (face_id is None) == (node_id is None):
            raise ValueError(f"{path}.atmospheric_heating requires exactly one face_id or node_id")
        if face_id is not None and "area_m2" in raw:
            raise ValueError(f"{path}.atmospheric_heating uses the declared face area")
        if node_id is not None and "area_m2" not in raw:
            raise ValueError(f"{path}.atmospheric_heating.area_m2 is required with node_id")
    elif "face_id" in raw or "node_id" in raw:
        raise ValueError(f"{path}.atmospheric_heating face_id and node_id require a network")
    elif "area_m2" not in raw:
        raise ValueError(f"{path}.atmospheric_heating.area_m2 is required for scalar thermal models")
    if "area_m2" in raw:
        _number(raw, "area_m2", path + ".atmospheric_heating", positive=True)
    if "reference_area_m2" in raw:
        _number(raw, "reference_area_m2", path + ".atmospheric_heating", positive=True)
    if "absorption_fraction" in raw:
        _number(raw, "absorption_fraction", path + ".atmospheric_heating", high=1.0)
    if "heat_rate_coefficient" in raw:
        _number(raw, "heat_rate_coefficient", path + ".atmospheric_heating", positive=True)
    if "face_id" in raw and not isinstance(raw["face_id"], str):
        raise ValueError(f"{path}.atmospheric_heating.face_id must be a string")
    if "node_id" in raw and not isinstance(raw["node_id"], str):
        raise ValueError(f"{path}.atmospheric_heating.node_id must be a string")
    mode = raw.get("distribution_model", "uniform")
    if mode not in {"uniform", "normal_incidence"}:
        raise ValueError(f"{path}.atmospheric_heating.distribution_model must be uniform or normal_incidence")
    _number(raw, "angle_exponent", path + ".atmospheric_heating", 1.0, positive=False)
    factors = raw.get("regime_factors", {})
    if not isinstance(factors, dict):
        raise ValueError(f"{path}.atmospheric_heating.regime_factors must be a mapping")
    for regime, factor in factors.items():
        if regime not in {"subsonic", "transonic", "supersonic", "hypersonic"}:
            raise ValueError(f"{path}.atmospheric_heating.regime_factors has unknown regime {regime!r}")
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(float(factor)) or float(factor) < 0:
            raise ValueError(f"{path}.atmospheric_heating.regime_factors.{regime} must be finite and nonnegative")
    # Scalar capture uses only area and absorption. A normalized scalar
    # configuration may already contain the default angle exponent.
    if network is None and (
        mode != "uniform" or raw["angle_exponent"] != 1.0 or factors or "reference_area_m2" in raw
    ):
        raise ValueError(f"{path}.atmospheric_heating distribution and regime settings require a thermal network")


@lru_cache(maxsize=16)
def _quadrature(order):
    x, w = np.polynomial.legendre.leggauss(order)
    phi = (np.arange(2 * order) + 0.5) * math.pi / order
    return x, w, phi


def earth_radiation(position, sun_position, order, *, numeric_backend="rust"):
    """Return source directions, solid angles and surface solar irradiance factors."""
    position_array = np.asarray(position, dtype=float)
    sun_array = np.asarray(sun_position, dtype=float)
    if position_array.shape != (3,) or not np.all(np.isfinite(position_array)):
        raise ValueError("position must be finite with shape (3,)")
    if sun_array.shape != (3,) or not np.all(np.isfinite(sun_array)):
        raise ValueError("sun_position must be finite with shape (3,)")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or not 4 <= order <= 64:
        raise ValueError("Earth-radiation quadrature order must be an integer in [4, 64]")
    if numeric_backend == "rust":
        from sim.rust_spacecraft_backend import earth_radiation as rust_earth_radiation

        return rust_earth_radiation(position_array, sun_array, order)
    if numeric_backend != "python":
        raise ValueError("spacecraft resource numeric_backend must be python or rust")
    r = position_array
    distance = float(np.linalg.norm(r))
    # ``np.linalg.norm`` can overflow for a finite input vector.  Reject the
    # resulting non-finite geometry before normalizing the Earth-facing basis;
    # otherwise the Python backend returns NaN rays while the Rust backend
    # correctly rejects the spacecraft position.
    if not math.isfinite(distance) or distance <= EARTH_RADIUS_KM:
        raise ValueError("spacecraft resources require position above the Earth surface")
    axis = -r / distance
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    a = np.cross(axis, helper)
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    x, w, phi = _quadrature(order)
    mu_min = math.sqrt(1.0 - (EARTH_RADIUS_KM / distance) ** 2)
    mu = mu_min + (x + 1.0) * (1.0 - mu_min) / 2.0
    rays = (
        mu[:, None, None] * axis
        + np.sqrt(1.0 - mu**2)[:, None, None] * (np.cos(phi)[None, :, None] * a + np.sin(phi)[None, :, None] * b)
    ).reshape(-1, 3)
    weights = np.repeat(w * (1.0 - mu_min) / 2.0 * math.pi / order, 2 * order)
    dot = rays @ r
    travel = -dot - np.sqrt(np.maximum(0.0, dot**2 - (distance**2 - EARTH_RADIUS_KM**2)))
    points = r + rays * travel[:, None]
    normals = points / EARTH_RADIUS_KM
    to_sun = sun_array - points
    ds = np.linalg.norm(to_sun, axis=1)
    # A finite Sun vector can still coincide with a quadrature point (or
    # overflow the distance computation).  In either case inverse-square
    # illumination is undefined; fail before dividing rather than emitting
    # NaNs/infinities from the Python backend.
    if not np.all(np.isfinite(ds)) or np.any(ds <= 0.0):
        raise ValueError("sun position must not coincide with a quadrature point")
    illumination = np.maximum(0.0, np.sum(normals * to_sun / ds[:, None], axis=1)) * (AU_KM / ds) ** 2
    return rays, weights, illumination


@dataclass(frozen=True)
class SpacecraftResources:
    thermal: dict
    power: dict
    geometry: Any = None
    numeric_backend: str = "rust"
    ground_capable: bool = False
    aero: Any = None
    heating_config: ReentryConfig | None = None
    _pending_records: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False, compare=False)

    @classmethod
    def from_specs(cls, specs, geometry=None, *, ground_capable=False, dynamics=None):
        thermal, power = validate_resource_specs(specs)
        if not thermal.get("enabled") and not power.get("enabled"):
            return None
        numeric_backend = str(specs.get("numeric_backend", "rust"))
        if numeric_backend not in {"python", "rust"}:
            raise ValueError("spacecraft resource numeric_backend must be python or rust")
        if thermal.get("area_mode") == "geometry" and geometry is None:
            raise ValueError("specs.thermal.area_mode=geometry requires spacecraft geometry")
        coupling = thermal.get("atmospheric_heating", {})
        if not coupling.get("enabled"):
            return cls(thermal, power, geometry, numeric_backend, ground_capable)
        cfg = reentry_config_from_dynamics(dynamics or {})
        coefficient = coupling.get("heat_rate_coefficient", cfg.heat_rate_coefficient)
        cfg = replace(cfg, numeric_backend=numeric_backend, heat_rate_coefficient=coefficient)
        aero = resolve_vehicle_aero_properties(specs, default_nose_radius_m=cfg.default_nose_radius_m)
        return cls(thermal, power, geometry, numeric_backend, ground_capable, aero, cfg)

    @property
    def atmospheric_heating_enabled(self) -> bool:
        return bool(self.thermal.get("atmospheric_heating", {}).get("enabled", False))

    def coupling_graph(self) -> CouplingGraph:
        """Return the explicit resource coupling contract for this vehicle."""
        solver_owner = None
        if self.network is not None:
            if self.network.materials is not None and self.network.materials.variable:
                # Both backends use the host nonlinear solve. Rust evaluates
                # the material balance at each distinct probe when selected.
                solver_owner = "sim.spacecraft_resources.network.ThermalNetwork._advance_temperatures"
            elif self.network.numeric_backend == "rust":
                solver_owner = "sim.rust_spacecraft_backend.thermal_network_step"
            else:
                solver_owner = "sim.spacecraft_resources.network.ThermalNetwork._solve"
        resources = CouplingModel(
            "spacecraft_resources",
            "sim.spacecraft_resources.model.SpacecraftResources",
            ports=(
                CouplingPort("spacecraft_resources", "thermal_heat_flux", "input", "W/m^2"),
                CouplingPort("spacecraft_resources", "electrical_load", "input", "W"),
                CouplingPort("spacecraft_resources", "temperature", "output", "K"),
                CouplingPort("spacecraft_resources", "battery_energy", "output", "Wh"),
            ),
            max_step_s=float(self.max_step_s),
            solver_owner=solver_owner,
        )
        graph = CouplingGraph()
        graph.add_model(resources)
        if self.atmospheric_heating_enabled:
            atmosphere = CouplingModel(
                "trajectory_atmosphere",
                "sim.dynamics.reentry.atmospheric_metrics_for_flow",
                ports=(CouplingPort("trajectory_atmosphere", "heat_rate", "output", "W/m^2"),),
                max_step_s=float(self.max_step_s),
            )
            graph.add_model(atmosphere)
            graph.connect(CouplingConnection(
                atmosphere.ports[0], resources.ports[0], mode="sequential"
            ))
        graph.validate()
        return graph

    @cached_property
    def coupling_coordinator(self) -> CouplingCoordinator:
        return CouplingCoordinator(self.coupling_graph())

    @cached_property
    def network(self):
        spec = self.thermal.get("network")
        return (
            ThermalNetwork(
                spec,
                coupled=self.atmospheric_heating_enabled,
                numeric_backend=self.numeric_backend,
            )
            if spec is not None
            else None
        )

    @cached_property
    def control_set(self):
        """Normalized active-load and thermal-limit controls for this vehicle."""
        return ResourceControlSet(tuple(self.power.get("controlled_loads", ())))

    @cached_property
    def load_change_times(self):
        return tuple(sorted(set(
            [point["time_s"] for point in self.power.get("load_schedule", ())]
            + list(self.control_set.schedule_times)
        )))

    @cached_property
    def change_times(self):
        if self.network is None or not self.network.flux_change_times:
            return self.load_change_times
        return tuple(sorted(set(self.load_change_times).union(self.network.flux_change_times)))

    def demand_at(self, time_s):
        """Return nominal total electrical demand at ``time_s``.

        Thermal policies are stateful and therefore are applied by
        ``_advance_python``.  This method remains a nominal query for callers
        that do not hold a resource state.
        """
        base_points = self.power.get("load_schedule", ())
        if base_points:
            base_index = bisect_right(base_points, time_s, key=_SCHEDULE_TIME)
            scheduled = base_points[base_index - 1]["load_w"] if base_index else self.power["baseline_load_w"]
        else:
            scheduled = self.power["baseline_load_w"]
        controlled = sum(load.nominal_load_w(time_s) for load in self.control_set.loads)
        return scheduled + controlled + self.power.get("housekeeping_load_w", 0.0)

    def base_demand_at(self, time_s):
        """Return the legacy baseline plus scheduled non-controlled demand."""
        points = self.power.get("load_schedule", ())
        if points:
            index = bisect_right(points, time_s, key=_SCHEDULE_TIME)
            scheduled = points[index - 1]["load_w"] if index else self.power["baseline_load_w"]
        else:
            scheduled = self.power["baseline_load_w"]
        return scheduled

    def discharge_limit(self, energy_wh, generation_w, h):
        maximum = self.power["max_discharge_w"]
        reserve = self.power.get("housekeeping_reserve_wh", 0.0)
        if not reserve:
            return maximum
        available = max(0.0, energy_wh - reserve) * 3600 * self.power["discharge_efficiency"] / h
        essential_deficit = max(0.0, self.power["housekeeping_load_w"] - generation_w)
        return min(maximum, max(available, essential_deficit))

    def record_housekeeping(self, result, old, h):
        if self.power.get("housekeeping_load_w", 0.0):
            served = min(self.power["housekeeping_load_w"], result["load_served_w"])
            result["housekeeping_served_w"] = served
            result["housekeeping_served_energy_j"] = old.get("housekeeping_served_energy_j", 0.0) + h * served

    @property
    def max_step_s(self):
        return min(d["max_step_s"] for d in (self.thermal, self.power) if d.get("enabled"))

    def initial_state(self, time_s=0.0):
        result = {}
        if self.network is not None:
            result.update(self.network.initial_state(time_s))
        elif self.thermal.get("enabled"):
            result["temperature_k"] = self.thermal["initial_temperature_k"]
        if self.power.get("enabled"):
            result["battery_energy_wh"] = self.power["battery_capacity_wh"] * self.power["initial_soc"]
            result["battery_soc"] = self.power["initial_soc"]
            if self.power.get("housekeeping_load_w", 0.0):
                result["housekeeping_served_energy_j"] = 0.0
            result.update(self.control_set.initial_state(time_s))
            if self.control_set.enabled:
                result["resource_events"] = []
        for key in ENERGY_RATES:
            owner = self.thermal if "heat" in key else self.power
            if owner.get("enabled"):
                result[key + "_energy_j"] = 0.0
        if self.atmospheric_heating_enabled:
            # Rates are intentionally absent until the first resource
            # interval is evaluated. Cumulative truth ledgers start at a
            # known zero and survive vehicle-to-payload deployment copies.
            result["atmospheric_heat_energy_j"] = 0.0
            result["atmospheric_heat_load_j_m2"] = 0.0
            config = self.thermal.get("atmospheric_heating", {})
            face_id = config.get("face_id")
            if face_id is not None and self.network is not None:
                prefix = f"thermal_face.{face_id}."
                result[prefix + "area_m2"] = self.network.face_area(str(face_id))
                result[prefix + "atmospheric_heat_energy_j"] = 0.0
                result[prefix + "atmospheric_heat_load_j_m2"] = 0.0
            for receiver in config.get("receivers", ()):
                face_id = receiver.get("face_id")
                if face_id is not None and self.network is not None:
                    prefix = f"thermal_face.{face_id}."
                    result[prefix + "area_m2"] = self.network.face_area(str(face_id))
                    result[prefix + "atmospheric_heat_energy_j"] = 0.0
                    result[prefix + "atmospheric_heat_load_j_m2"] = 0.0
        return result

    def _area(self, directions_body):
        if self.thermal.get("area_mode") != "geometry":
            return np.full(len(directions_body), self.thermal["projected_area_m2"])
        areas = _profile_ray_areas(self.geometry, directions_body)
        if areas is not None:
            return areas
        method = getattr(self.geometry, "projected_area_for_direction_m2", None)
        if method is None:
            method = self.geometry.projected_area_m2
        return np.array([method(-u) for u in directions_body])

    def advance(self, start, end, environment, dt_s, *, subdivide=False, flow_at=None):
        dt_s = float(dt_s)
        self._pending_records.clear()
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("resource timestep must be finite and positive")
        endpoint_span = end.t_s - start.t_s
        clock_resolution = max(math.ulp(start.t_s), math.ulp(end.t_s))
        if not 0.0 < endpoint_span < math.inf or not math.isclose(
            endpoint_span, dt_s, abs_tol=clock_resolution,
        ):
            raise ValueError("resource interval must match endpoint times")
        # Resolve discontinuities inside the resource step without changing orbit
        # or attitude propagation. Evidence rates describe the final subinterval.
        times = self.change_times
        first = bisect_right(times, start.t_s)
        last = bisect_left(times, end.t_s)
        scheduled = set(times[first:last])
        boundaries = scheduled.copy()
        boundaries.update(self.control_set.tick_boundaries(
            start.t_s,
            end.t_s,
            state=start.resource_state,
        ))
        # Subtracting rounded endpoints (e.g. 0.4 - 0.3) can add one
        # clock ULP. Splitting an already bounded interval would expose only
        # its final half's power as the rate for the entire interval.
        coupled = self.atmospheric_heating_enabled
        needs_steps = subdivide or coupled or self.control_set.has_thermal_controls
        regular_spacing = math.inf
        # CouplingCoordinator cannot allow endpoint rounding when its
        # two-ULP allowance per endpoint would cover a whole step. In that
        # case fit only whole clock ticks and retain each generated split.
        coarse_clock = needs_steps and self.max_step_s <= 4 * clock_resolution
        if coarse_clock:
            # At a power of two the spacing just inside the interval
            # can be smaller than the ULP of the endpoint itself.
            first_tick = math.nextafter(start.t_s, end.t_s) - start.t_s
            last_tick = end.t_s - math.nextafter(end.t_s, start.t_s)
            tick_s = max(first_tick, last_tick)
            # Bound both the recorded span and the duration actually
            # integrated after rescaling rounded timestamps below.
            ticks = math.floor(self.max_step_s / tick_s)
            scale = dt_s / endpoint_span
            while ticks and ticks * tick_s * scale > self.max_step_s:
                ticks -= 1
            if ticks == 0:
                raise ValueError("thermal max_step_s is too small to advance the current clock")
            spacing = ticks * tick_s
            ratio = endpoint_span / spacing
        elif needs_steps and dt_s - self.max_step_s > clock_resolution:
            ratio = dt_s / self.max_step_s
        else:
            ratio = 1.0
        if ratio > 1.0:
            if not math.isfinite(ratio) or start.t_s + self.max_step_s <= start.t_s:
                raise ValueError("thermal max_step_s is too small for this interval")
            count = math.ceil(ratio)
            regular_spacing = endpoint_span / count
            if start.t_s + endpoint_span * ((count - 1) / count) >= end.t_s:
                raise ValueError("thermal max_step_s is too small to advance the current clock")
            if coarse_clock and first_tick != last_tick:
                # A rounded split on either side of a spacing change can
                # stretch the crossing interval. Anchor whole steps at the
                # coarser endpoint and leave the remainder on the finer grid.
                origin, stride = (end.t_s, -spacing) if last_tick > first_tick else (start.t_s, spacing)
                regular_steps = (origin + i * stride for i in range(1, count))
            else:
                regular_steps = (start.t_s + endpoint_span * (i / count) for i in range(1, count))
            boundaries.update(regular_steps)
        elif not boundaries:
            return self._finish_interval_records(
                self._advance_interval(start, end, environment, dt_s, flow_at)
            )
        # A schedule/flux timestamp and a controller tick can be the same
        # mathematical instant while having different binary representations
        # (for example, 0.3 versus 0.30000000000000004).  Coalesce such
        # timestamps before constructing accepted intervals.
        ordered_boundaries = []
        group_start = None
        for boundary in sorted(boundaries):
            # A group must be narrower than adjacent regular splits, even
            # after clock rounding. Keep the coupled solver's one-ULP limit.
            tolerance = math.ulp(boundary) if coupled or math.isfinite(regular_spacing) else _clock_tolerance(start.t_s, end.t_s, boundary)
            if not coarse_clock and group_start is not None and boundary - group_start <= tolerance and (
                boundary - group_start < regular_spacing - clock_resolution
            ):
                # Prefer an exact schedule time to a nearby generated split.
                # Two distinct schedule times can delimit a real heat pulse.
                if ordered_boundaries[-1] not in scheduled:
                    ordered_boundaries[-1] = boundary
                    continue
                if boundary not in scheduled:
                    continue
            ordered_boundaries.append(boundary)
            group_start = boundary
        boundaries = tuple(ordered_boundaries)
        # Subtracting late timestamps can round the span. Use that span to
        # place changes between the endpoints and preserve the step's duration.
        seconds_per_endpoint_second = dt_s / endpoint_span
        current = start
        end_q = end.attitude_quat_bn
        if np.dot(start.attitude_quat_bn, end_q) < 0.0:
            end_q = -end_q
        for t in boundaries:
            if t == current.t_s:
                continue
            f = (t - start.t_s) / endpoint_span
            q = (1 - f) * start.attitude_quat_bn + f * end_q
            boundary = replace(start, t_s=t,
                               position_eci_km=(1 - f) * start.position_eci_km + f * end.position_eci_km,
                               velocity_eci_km_s=(1 - f) * start.velocity_eci_km_s + f * end.velocity_eci_km_s,
                               mass_kg=(1 - f) * start.mass_kg + f * end.mass_kg,
                               attitude_quat_bn=q / np.linalg.norm(q))
            step_s = (t - current.t_s) * seconds_per_endpoint_second
            boundary.resource_state = self._advance_interval(current, boundary, environment, step_s, flow_at)
            current = boundary
        step_s = (end.t_s - current.t_s) * seconds_per_endpoint_second
        return self._finish_interval_records(self._advance_interval(current, end, environment, step_s, flow_at))

    def _finish_interval_records(self, result):
        """Attach records from every accepted resource subinterval once.

        The dynamics owner stores only the endpoint state for an outer step.
        Carrying the newly accepted records in that endpoint preserves control
        transitions and thermal-link flows that occurred between output rows.
        """

        if not self._pending_records:
            return result
        result = dict(result)
        grouped = {
            "resource_events": [], "resource_loads": [], "resource_limits": [],
            "resource_activities": [], "resource_link_flows": [],
        }
        for item in self._pending_records:
            if "event_id" in item:
                grouped["resource_events"].append(dict(item))
            elif "limit_id" in item:
                grouped["resource_limits"].append(dict(item))
            elif "activity_id" in item:
                grouped["resource_activities"].append(dict(item))
            elif "source_node_id" in item or "target_node_id" in item or "link_id" in item:
                grouped["resource_link_flows"].append(dict(item))
            else:
                grouped["resource_loads"].append(dict(item))
        # ``resource_events`` is a cumulative state ledger used by the
        # controller continuation logic.  Do not replace it with only the
        # newly observed sparse events from this outer interval; doing so
        # could erase an excursion that was later promoted to a trip.  The
        # runtime detaches and deduplicates the cumulative ledger separately.
        result.update({key: value for key, value in grouped.items() if value and key != "resource_events"})
        self._pending_records.clear()
        return result

    def _advance_interval(self, start, end, environment, dt_s, flow_at=None):
        if self.atmospheric_heating_enabled:
            # The trajectory supplies a midpoint flux. Only the resource owner
            # converts it to absorbed power and commits the thermal state.
            next_state = {}
            flow = None

            def atmosphere(t0, t1, inputs):
                nonlocal flow
                flux, flow = self._atmospheric_flux(start, end, environment, dt_s, flow_at)
                return {"heat_rate": flux}

            def resources(t0, t1, inputs):
                next_state.update(self._advance_selected(
                    start, end, environment, dt_s, heat_flux=inputs["thermal_heat_flux"], flow=flow,
                ))
                return {"temperature": next_state["temperature_k"]}

            self.coupling_coordinator.advance(start.t_s, end.t_s, {
                "trajectory_atmosphere": atmosphere, "spacecraft_resources": resources,
            })
            return next_state
        return self._advance_selected(start, end, environment, dt_s)

    def _advance_selected(self, start, end, environment, dt_s, *, heat_flux=0.0, flow=None):
        if self.numeric_backend == "rust":
            from sim.rust_spacecraft_backend import advance as rust_advance

            result = rust_advance(self, start, end, environment, dt_s, heat_flux=heat_flux, flow=flow)
            if self.control_set.loads or (self.network is not None and self.network.thermal_spec["links"]):
                # Native arithmetic shares the network solve. Retain every
                # accepted link transfer just as for the Python backend.
                self._record_interval_records(
                    start.resource_state or {}, result, float(start.t_s), float(end.t_s), float(dt_s),
                )
            return result
        return self._advance_python(start, end, environment, dt_s, heat_flux=heat_flux, flow=flow)

    def _advance_python(self, start, end, environment, dt_s, *, heat_flux=0.0, flow=None):
        """Advance owned states with midpoint forcing and implicit radiative cooling.

        Returned rates are interval averages. Backward-Euler radiation ensures
        nonnegative temperatures without clipping energy; integration is first order.
        """
        h = float(dt_s)
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError("resource timestep must be finite and positive")
        old = start.resource_state if start.resource_state is not None else self.initial_state(start.t_s)
        previous_control_state = old
        scalar_temperature = old.get("temperature_k")
        old = self.control_set.prepare(old, start.t_s, scalar_temperature=scalar_temperature)
        # Per-interval records are transport evidence, not controller state.
        # Drop a prior outer batch before integrating this interval; the
        # current ``advance`` call rebuilds its own batch from accepted
        # subintervals.  ``resource_events`` remains cumulative because the
        # operating-limit state machine uses it for continuation.
        for record_field in (
            "resource_loads", "resource_limits", "resource_activities", "resource_link_flows",
        ):
            old.pop(record_field, None)
        result = dict(old)
        position = (start.position_eci_km + end.position_eci_km) / 2.0
        q0, q1 = start.attitude_quat_bn, end.attitude_quat_bn
        q = q0 + (q1 if np.dot(q0, q1) >= 0.0 else -q1)
        q = q / np.linalg.norm(q)
        c_bn = quaternion_to_dcm_bn(q)
        t = (start.t_s + end.t_s) / 2.0
        position, geometry, shadow = self.radiation_geometry(position, t, environment)
        sun_body = c_bn @ np.asarray(geometry["sun_dir_sc_eci"])
        settings = self.thermal if self.thermal.get("enabled") else self.power
        solar = settings["solar_irradiance_w_m2"] * float(geometry["distance_scale"]) * shadow
        result.update(
            time_s=float(end.t_s),
            interval_start_s=float(start.t_s),
            sunlit_fraction=shadow,
            solar_irradiance_w_m2=solar,
        )
        electrical_heat = 0.0
        atmospheric = self._absorbed_heating(heat_flux, h, old, start, end, environment, flow, c_bn)
        if self.power.get("enabled"):
            p = self.power
            raw = solar * sum(
                panel["area_m2"] * panel["efficiency"] * max(0.0, np.dot(panel["normal_body"], sun_body))
                for panel in p["panels"]
            )
            generation = raw * p["conversion_efficiency"]
            base_demand = self.base_demand_at(start.t_s)
            control_rows = self.control_set.requests(start.t_s, old)
            heater_rows = self.control_set.heaters(start.t_s, old, scalar_temperature=scalar_temperature)
            demand = base_demand + p.get("housekeeping_load_w", 0.0) + sum(
                float(row["requested_w"]) for row in control_rows + heater_rows
            )
            energy = old["battery_energy_wh"]
            capacity = p["battery_capacity_wh"]
            charge = min(
                max(generation - demand, 0.0),
                p["max_charge_w"],
                max(0.0, capacity - energy) * 3600.0 / (h * p["charge_efficiency"]),
            )
            discharge = min(
                max(demand - generation, 0.0),
                self.discharge_limit(energy, generation, h),
                max(0.0, energy) * 3600.0 * p["discharge_efficiency"] / h,
            )
            available = generation + discharge
            housekeeping = p.get("housekeeping_load_w", 0.0)
            housekeeping_served = min(housekeeping, available)
            available -= housekeeping_served
            rows = [{
                "id": "__baseline__", "nominal_w": base_demand, "requested_w": base_demand,
                "priority": 0, "heat_fraction": p["load_heat_fraction"], "served_w": 0.0,
            }]
            rows.extend(control_rows)
            rows.extend(heater_rows)
            order = sorted(range(len(rows)), key=lambda index: (-int(rows[index].get("priority", 0)), index))
            for index in order:
                row = rows[index]
                row["served_w"] = min(float(row["requested_w"]), max(0.0, available))
                available -= row["served_w"]
            served = housekeeping_served + sum(float(row["served_w"]) for row in rows)
            curtailed = max(0.0, generation - served - charge)
            battery_rate = charge * p["charge_efficiency"] - discharge / p["discharge_efficiency"]
            # The rate limits enforce capacity, but integrating the rate can round past it.
            new_energy = min(max(energy + h * battery_rate / 3600.0, 0.0), capacity)
            battery_loss = charge * (1.0 - p["charge_efficiency"]) + discharge * (1.0 / p["discharge_efficiency"] - 1.0)
            conversion_loss = (generation - curtailed) * (1.0 / p["conversion_efficiency"] - 1.0)
            base_heat = float(rows[0]["served_w"]) * p["load_heat_fraction"]
            controlled_heat = sum(
                float(row["served_w"]) * float(row.get("heat_fraction", p["load_heat_fraction"]))
                for row in control_rows
            )
            heater_heat = sum(
                float(row["served_w"]) * float(row.get("heat_fraction", 1.0))
                for row in heater_rows
            )
            electrical_heat = (
                housekeeping_served * p["load_heat_fraction"]
                + base_heat + controlled_heat + heater_heat + battery_loss + conversion_loss
            )
            if self.control_set.enabled:
                result["resource_load_heat_w"] = float(base_heat)
            result.update(
                solar_generation_w=generation,
                load_demand_w=demand,
                load_served_w=served,
                unmet_load_w=demand - served,
                curtailed_power_w=curtailed,
                battery_charge_w=charge,
                battery_discharge_w=discharge,
                battery_energy_wh=new_energy,
                battery_soc=new_energy / capacity,
                battery_loss_w=battery_loss,
                conversion_loss_w=conversion_loss,
                electrical_heat_w=electrical_heat,
                power_balance_residual_w=generation + discharge - served - charge - curtailed,
            )
            self.control_set.record_loads(result, old, h, control_rows)
            for row in heater_rows:
                heater_id = str(row["id"])
                served_w = float(row["served_w"])
                prefix = f"resource_control.heater.{heater_id}."
                result[prefix + "requested_w"] = float(row["requested_w"])
                result[prefix + "served_w"] = served_w
                result[prefix + "served_energy_j"] = float(old.get(prefix + "served_energy_j", 0.0)) + h * served_w
                result[prefix + "requested_energy_j"] = float(old.get(prefix + "requested_energy_j", 0.0)) + h * float(row["requested_w"])
                result[prefix + "heat_w"] = served_w * float(row.get("heat_fraction", 1.0))
                load_prefix = f"resource_load.{heater_id}."
                result[load_prefix + "heater_requested_energy_j"] = float(
                    old.get(load_prefix + "heater_requested_energy_j", 0.0)
                ) + h * float(row["requested_w"])
                result[load_prefix + "heater_served_energy_j"] = float(
                    old.get(load_prefix + "heater_served_energy_j", 0.0)
                ) + h * served_w
            self.record_housekeeping(result, old, h)
        if self.network is not None:
            self.advance_network(result, old, position, geometry, c_bn, sun_body, h, atmospheric)
        elif self.thermal.get("enabled"):
            th = self.thermal
            direct = solar * self._area(np.array([sun_body]))[0] * th["solar_absorptivity"]
            rays, weights, surface_sun = earth_radiation(
                position, geometry["sun_pos_eci_km"], th["earth_quadrature_order"],
                numeric_backend="python",
            )
            weighted_area = self._area(rays @ c_bn.T) * weights / math.pi
            albedo = (
                th["solar_absorptivity"]
                * th["earth_albedo"]
                * th["solar_irradiance_w_m2"]
                * float(weighted_area @ surface_sun)
            )
            earth_ir = th["infrared_emissivity"] * th["earth_ir_w_m2"] * float(np.sum(weighted_area))
            internal = th["internal_heat_w"] + electrical_heat
            incoming = direct + albedo + earth_ir + internal + atmospheric["heat_w"]
            capacity = th["heat_capacity_j_k"]
            radiation_coefficient = th["infrared_emissivity"] * SIGMA * th["radiating_area_m2"]
            rhs = old["temperature_k"] + h * incoming / capacity
            lo, hi = 0.0, rhs
            for _ in range(64):
                mid = (lo + hi) / 2.0
                if mid + h * radiation_coefficient * mid**4 / capacity > rhs:
                    hi = mid
                else:
                    lo = mid
            temperature = (lo + hi) / 2.0
            radiation = radiation_coefficient * temperature**4
            stored = capacity * (temperature - old["temperature_k"]) / h
            result.update(
                temperature_k=temperature,
                solar_heat_w=direct,
                albedo_heat_w=albedo,
                earth_ir_heat_w=earth_ir,
                internal_heat_w=internal,
                radiated_heat_w=radiation,
                stored_heat_w=stored,
                thermal_balance_residual_w=incoming - radiation - stored,
            )
        self._record_heating(result, old, h, atmospheric)
        result = self.control_set.observe(
            result,
            old,
            float(start.t_s),
            float(end.t_s),
            scalar_temperature=result.get("temperature_k"),
        )
        for key, rate in ENERGY_RATES.items():
            if rate in result:
                result[key + "_energy_j"] = old.get(key + "_energy_j", 0.0) + h * result[rate]
        self._record_interval_records(previous_control_state, result, float(start.t_s), float(end.t_s), h)
        return result

    def _record_heating(self, result, old, h, atmospheric):
        if self.atmospheric_heating_enabled:
            result.update(
                atmospheric_heat_rate_w_m2=float(atmospheric["heat_rate_w_m2"]),
                atmospheric_heat_w=float(atmospheric["heat_w"]),
                atmospheric_heat_energy_j=old.get("atmospheric_heat_energy_j", 0.0)
                + h * float(atmospheric["heat_w"]),
                atmospheric_heat_load_j_m2=float(atmospheric["heat_load_j_m2"]),
            )
            result["atmospheric_heat_capture_fraction"] = float(atmospheric.get("capture_fraction", 1.0))
            result["atmospheric_heat_regime"] = atmospheric.get("regime", "unknown")

    def _record_interval_records(self, old, result, start_s: float, end_s: float, duration_s: float) -> None:
        """Record accepted loads, transitions, limits and link flows."""

        # ``resource_events`` is a cumulative control ledger retained in the
        # scalar state for continuation.  Copy only newly observed events into
        # the sparse interval stream; the runtime deduplicates the cumulative
        # state again when it separates records from legacy rows.
        old_event_ids = {
            str(item.get("event_id"))
            for item in old.get("resource_events", ())
            if isinstance(item, dict) and item.get("event_id") is not None
        }
        new_events = []
        for event in result.get("resource_events", ()):
            if not isinstance(event, dict):
                continue
            event_id = event.get("event_id")
            if event_id is not None and str(event_id) in old_event_ids:
                continue
            item = dict(event)
            item.setdefault("object_id", result.get("object_id", ""))
            item.setdefault("time_s", end_s)
            self._pending_records.append(item)
            new_events.append(item)

        controls_by_id = {
            load.identifier: load.thermal_control
            for load in self.control_set.loads
            if load.thermal_control is not None
        }
        for event in new_events:
            if event.get("kind") != "thermal_limit":
                continue
            control = controls_by_id.get(str(event.get("load_id", "")))
            if control is None:
                continue
            value = float(event.get("value", result.get(f"resource_control.{event.get('load_id')}.peak_temperature_k", 0.0)))
            self._pending_records.append({
                "object_id": result.get("object_id", ""),
                "time_s": float(event.get("time_s", end_s)),
                "limit_id": f"{event.get('load_id')}:maximum_temperature",
                "component_id": control.node_id,
                "metric": "temperature",
                "value": value,
                "upper": control.maximum_temperature_k,
                "margin": control.maximum_temperature_k - value,
                "units": "K",
                "status": "failed" if value >= control.maximum_temperature_k else "satisfied",
            })

        rows: list[dict[str, Any]] = []
        for load in self.control_set.loads:
            prefix = f"resource_load.{load.identifier}."
            if prefix + "load_demand_w" not in result:
                continue
            rows.append({
                "object_id": result.get("object_id", ""),
                "time_s": end_s,
                "interval_start_s": start_s,
                "load_id": load.identifier,
                "requested_w": float(result.get(prefix + "nominal_load_w", 0.0)),
                "enabled_w": float(result.get(prefix + "load_demand_w", 0.0)),
                "served_w": float(result.get(prefix + "load_served_w", 0.0)),
                "unmet_w": float(result.get(prefix + "unmet_load_w", 0.0)),
                "withheld_w": float(result.get(prefix + "withheld_load_w", 0.0)),
                "heat_w": float(result.get(prefix + "heat_w", 0.0)),
                "requested_energy_j": float(result.get(prefix + "requested_energy_j", 0.0)),
                "enabled_energy_j": float(result.get(prefix + "enabled_energy_j", 0.0)),
                "served_energy_j": float(result.get(prefix + "served_energy_j", 0.0)),
                "unmet_energy_j": float(result.get(prefix + "unmet_energy_j", 0.0)),
                "withheld_energy_j": float(result.get(prefix + "withheld_energy_j", 0.0)),
                "status": (
                    "unmet" if float(result.get(prefix + "unmet_load_w", 0.0)) > 1e-12
                    else "withheld" if float(result.get(prefix + "withheld_load_w", 0.0)) > 1e-12
                    else "served"
                ),
            })
        self._pending_records.extend(rows)
        for key, value in result.items():
            parts = key.split(".")
            if len(parts) == 3 and parts[0] == "thermal_link" and parts[2] == "heat_w":
                link_key = parts[1]
                link_id = result.get(f"thermal_link.{link_key}.link_id", link_key)
                self._pending_records.append({
                    "object_id": result.get("object_id", ""),
                    "time_s": end_s,
                    "interval_start_s": start_s,
                    "link_id": link_id,
                    "source_node_id": result.get(f"thermal_link.{link_key}.source_node_id"),
                    "target_node_id": result.get(f"thermal_link.{link_key}.target_node_id"),
                    "heat_w": float(value),
                    "heat_energy_j": float(value) * duration_s,
                    "conductive_heat_w": float(value),
                    "direction": "source_to_target",
                    "units": "W",
                })

    def radiation_geometry(self, position, t, environment):
        """Use each radiation model's surface limit for a ground-based observer."""
        disk_position = shadow_position = position
        if self.ground_capable:
            radius = np.linalg.norm(position)
            if 0 < radius <= EARTH_RADIUS_KM:
                disk_position = position * ((EARTH_RADIUS_KM + 1e-8) / radius)
                shadow_position = disk_position
                if str(environment.get("srp_shadow_model", "")).lower() == "conical_ellipsoid":
                    from sim.dynamics.orbit.frames import eci_to_ecef_rotation_context, frame_context_from_environment
                    from sim.utils.geodesy import WGS84_A_KM, WGS84_B_KM

                    rotation = eci_to_ecef_rotation_context(t, frame_context_from_environment(environment))
                    scaled_radius = np.linalg.norm((rotation @ position) / [WGS84_A_KM, WGS84_A_KM, WGS84_B_KM])
                    shadow_position = position
                    if scaled_radius <= 1:
                        shadow_position = position * ((1 + 1e-8 / radius) / scaled_radius)
        geometry = resolve_srp_geometry(shadow_position, t, environment)
        shadow = srp_shadow_factor(shadow_position, t, environment, srp_geometry=geometry)
        return disk_position, geometry, shadow

    def _atmospheric_flux(self, start, end, environment, h, flow_at):
        r = (start.position_eci_km + end.position_eci_km) / 2.0
        v = (start.velocity_eci_km_s + end.velocity_eci_km_s) / 2.0
        t = (start.t_s + end.t_s) / 2.0
        cfg = self.heating_config
        if flow_at is None:
            flow = atmospheric_flow_for_state(r, v, t, cfg, environment, model=environment.get("atmosphere_model"))
        else:
            flow = flow_at(r, v, t, cfg)
        aero = self.aero
        props = ReentryObjectProperties(
            mass_kg=float(start.mass_kg + end.mass_kg) / 2.0,
            drag_area_m2=float(aero.drag_area_m2), cd=float(aero.cd),
            nose_radius_m=float(aero.nose_radius_m),
            lift_area_m2=aero.lift_area_m2, cl=float(aero.cl),
        )
        metrics = atmospheric_metrics_for_flow(
            flow, props, cfg, dt_s=h, previous_heat_load_j_m2=0.0, previous_heat_rate_w_m2=None,
        )
        return float(metrics["heat_rate_w_m2"]), flow

    def _heating_inputs(self, start, end, environment, flow, c_bn):
        """Distribute a stagnation heat flux across declared TPS receivers.

        The source diagnostic is a reference stagnation flux.  Receiver powers
        retain their declared area, weight, incidence, regime, and absorption
        factors.  The optional reference area supplies one explicit scale for
        the receiver set.  The vehicle ledger is the sum of the realized
        receiver powers.
        """
        config = self.thermal.get("atmospheric_heating", {})
        receivers = list(config.get("receivers", ()))
        if not receivers:
            face_id, node_id = config.get("face_id"), config.get("node_id")
            if face_id is not None:
                receivers = [{"face_id": face_id, "weight": 1.0, "absorption_fraction": 1.0}]
            else:
                receivers = [{"node_id": node_id, "area_m2": config["area_m2"], "weight": 1.0, "absorption_fraction": 1.0}]
        # Reuse the trajectory owner's midpoint flow, including any wind,
        # and the same interpolated attitude used for solar illumination.
        # Surface normals point outward into the oncoming relative flow at a
        # stagnation point.  In the vehicle body frame that is +v_rel, matching
        # the aerodynamic lift/drag convention used by the dynamics owner.
        incoming_body = c_bn @ (flow.relative_velocity_eci_km_s * 1000.0)
        sound = getattr(flow, "sound_speed_m_s", None)
        if sound is None:
            # A prescribed density may omit the thermodynamic state.
            atmosphere = atmosphere_state_from_model(
                str(environment.get("atmosphere_model") or self.heating_config.atmosphere_model or "ussa1976"),
                (start.position_eci_km + end.position_eci_km) / 2.0,
                (start.t_s + end.t_s) / 2.0,
                env=environment,
            )
            sound = float(atmosphere.get("sound_speed_m_s", 300.0))
        patches = []
        for receiver in receivers:
            if receiver.get("face_id") is not None:
                face_id = str(receiver["face_id"])
                area = self.network.face_area(face_id)
                normal = self.network.face_normal_by_id[face_id]
            else:
                area = float(receiver["area_m2"])
                normal = np.zeros(3)
            patches.append([area, float(receiver.get("weight", 1.0)),
                            float(receiver.get("absorption_fraction", 1.0)), *normal])
        return receivers, patches, incoming_body, sound

    def _atmospheric_receiver_powers(self, flux, start, end, environment, flow, c_bn):
        config = self.thermal["atmospheric_heating"]
        receivers, patches, incoming_body, sound = self._heating_inputs(start, end, environment, flow, c_bn)
        speed = float(np.linalg.norm(incoming_body))
        incoming_body = incoming_body / speed if speed > 0.0 else np.zeros(3)
        model = str(config.get("distribution_model", "uniform"))
        exponent = float(config.get("angle_exponent", 1.0))
        # A compact Mach regime is enough for selecting declared empirical
        # multipliers.  It is intentionally recorded as a validity tag.
        mach = speed / max(sound, 1e-6)
        regime = "hypersonic" if mach >= 5.0 else "supersonic" if mach >= 1.2 else "transonic" if mach >= 0.8 else "subsonic"
        regime_factor = float(config.get("regime_factors", {}).get(regime, 1.0))
        capacities = []
        base_areas = []
        for area, weight, absorption, *normal in patches:
            incidence = 1.0
            if model == "normal_incidence" and np.any(normal):
                cosine = float(np.dot(normal, incoming_body))
                # Match the native cancellation bound near grazing incidence.
                # Scale it by the dot terms so a tiny positive component alone
                # still exposes the face.
                if 0.0 < cosine <= 8.0 * math.ulp(1.0):
                    scale = sum(abs(n * v) for n, v in zip(normal, incoming_body))
                    if cosine <= 8.0 * math.ulp(1.0) * scale:
                        cosine = 0.0
                incidence = cosine ** exponent if cosine > 0.0 else 0.0
            base_areas.append(area * weight)
            capacities.append(area * weight * incidence * regime_factor * absorption)
        capacities = np.asarray(capacities, dtype=float)
        base_area = float(sum(base_areas))
        reference_area = float(config.get("reference_area_m2", base_area))
        scale = reference_area / base_area if base_area > 0.0 else 0.0
        powers = max(0.0, float(flux)) * scale * capacities * float(config.get("absorption_fraction", 1.0))
        face_powers, node_powers = self._receiver_totals(receivers, powers)
        total = sum(face_powers.values()) + sum(node_powers.values())
        incident_reference = max(0.0, float(flux)) * reference_area
        capture = total / incident_reference if incident_reference > 0.0 else 0.0
        return {"faces": face_powers, "nodes": node_powers}, {
            "heat_w": total, "capture_fraction": capture, "regime": regime,
        }

    @staticmethod
    def _receiver_totals(receivers, powers):
        # Retain zero rates when heating stops. Multiple declared patches
        # can share a node, so accumulate instead of overwriting its input.
        face_powers, node_powers = {}, {}
        for receiver, power in zip(receivers, powers):
            if receiver.get("face_id") is not None:
                target, key = face_powers, receiver["face_id"]
            else:
                target, key = node_powers, receiver["node_id"]
            key = str(key)
            target[key] = target.get(key, 0.0) + float(power)
        return face_powers, node_powers

    def _absorbed_heating(self, flux, h, old, start, end, environment, flow, c_bn):
        if not self.atmospheric_heating_enabled:
            return {"heat_w": 0.0}
        config = self.thermal["atmospheric_heating"]
        if self.network is not None:
            receiver_loads, total = self._atmospheric_receiver_powers(flux, start, end, environment, flow, c_bn)
            return {
                "heat_rate_w_m2": float(flux),
                "heat_load_j_m2": old.get("atmospheric_heat_load_j_m2", 0.0) + h * float(flux),
                "heat_w": float(total["heat_w"]),
                "face_heat_w": receiver_loads.get("faces", {}),
                "node_heat_w": receiver_loads.get("nodes", {}),
                "capture_fraction": total.get("capture_fraction", 1.0),
                "regime": total.get("regime", "unknown"),
            }
        area = config.get("area_m2")
        if area is None or flux < 0.0:
            raise ValueError("Atmospheric heating requires an absorbing area and nonnegative flux.")
        absorption = float(config.get("absorption_fraction", 1.0))
        return {
            "heat_rate_w_m2": flux,
            "heat_load_j_m2": old.get("atmospheric_heat_load_j_m2", 0.0) + h * flux,
            "heat_w": flux * float(area) * absorption,
            "capture_fraction": absorption if flux > 0.0 else 0.0,
            "regime": "unknown",
        }

    def advance_network(self, result, old, position, geometry, c_bn, sun_body, h, atmospheric=None):
        rays, weights, surface_sun = earth_radiation(
            position, geometry["sun_pos_eci_km"], self.thermal["earth_quadrature_order"],
            numeric_backend=self.numeric_backend,
        )
        self.network.advance(result, old, self.thermal, self.power, sun_body, rays @ c_bn.T,
                             weights / math.pi, surface_sun, h,
                             atmospheric_heat_w=0.0 if atmospheric is None else atmospheric["heat_w"],
                             atmospheric_heat_id=None if atmospheric and atmospheric.get("face_heat_w") else self.thermal.get("atmospheric_heating", {}).get("face_id"),
                             atmospheric_node_id=None if atmospheric and atmospheric.get("node_heat_w") else self.thermal.get("atmospheric_heating", {}).get("node_id"),
                             atmospheric_heat_by_face=None if atmospheric is None else atmospheric.get("face_heat_w"),
                             atmospheric_heat_by_node=None if atmospheric is None else atmospheric.get("node_heat_w"))
