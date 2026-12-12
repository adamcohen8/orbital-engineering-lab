"""Versioned, data-only spacecraft vehicle definitions.

The atmospheric mission adapter historically carried an illustrative vehicle
inside its runner.  This module makes those assumptions an explicit product
that can be reused by another mission without copying solver code.  A vehicle
definition contains only validated physical data.  It does not contain an
import path, callback, solver, or executable policy.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from sim.aero.tables import research_table
from sim.digital_twin.mass_properties import validate_mass_properties
from sim.dynamics.reentry import SUTTON_GRAVES_COEFFICIENT_SI

VEHICLE_DEFINITION_SCHEMA = "oel.vehicle_definition.v1"


class VehicleDefinitionError(ValueError):
    """Raised when a reusable vehicle definition is malformed."""


def _finite(value: Any, field: str, *, minimum: float | None = None, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise VehicleDefinitionError(f"{field} must be a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise VehicleDefinitionError(f"{field} must be a finite number.") from exc
    if not math.isfinite(result):
        raise VehicleDefinitionError(f"{field} must be finite.")
    lower = 0.0 if positive else minimum
    if positive and result <= 0.0:
        raise VehicleDefinitionError(f"{field} must be positive.")
    if not positive and lower is not None and result < lower:
        comparator = "positive" if positive else f">= {lower:g}"
        raise VehicleDefinitionError(f"{field} must be {comparator}.")
    return result


def _vector(value: Any, field: str, *, length: int = 3) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)):
        raise VehicleDefinitionError(f"{field} must be a vector of length {length}.")
    try:
        values = tuple(_finite(item, f"{field}[{index}]") for index, item in enumerate(value))
    except TypeError as exc:
        raise VehicleDefinitionError(f"{field} must be a vector of length {length}.") from exc
    if len(values) != length:
        raise VehicleDefinitionError(f"{field} must be a vector of length {length}.")
    return values


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise VehicleDefinitionError(f"{field} must be an object.")
    return copy.deepcopy(dict(value))


def _principal_moments(value: Any, path: str) -> tuple[float, ...]:
    moments = _vector(value, f"{path}.inertia_kg_m2")
    if any(moment <= 0.0 for moment in moments):
        raise VehicleDefinitionError(f"{path}.inertia_kg_m2 must contain positive values.")
    audit = validate_mass_properties(
        {"mass_properties": {
            "inertia_kg_m2": np.diag(moments).tolist(),
            "inertia_reference_point": "center_of_mass",
        }},
        path=path,
    )
    if not audit.ok:
        raise VehicleDefinitionError(" ".join(audit.errors))
    return moments


def _components(value: Any) -> tuple[dict[str, Any], ...]:
    if value in (None, ""):
        return ()
    if not isinstance(value, (list, tuple)):
        raise VehicleDefinitionError("components must be an array of fixed component objects.")
    allowed = {"id", "role", "mass_kg", "center_of_mass_body_m", "inertia_kg_m2", "source", "confidence"}
    result: list[dict[str, Any]] = []
    identifiers: set[str] = set()
    for index, raw in enumerate(value):
        field = f"components[{index}]"
        item = _mapping(raw, field)
        unknown = sorted(set(item) - allowed)
        if unknown:
            raise VehicleDefinitionError(f"{field} has unknown fields: {', '.join(unknown)}")
        identifier = str(item.get("id", "")).strip()
        if not identifier or identifier in identifiers:
            raise VehicleDefinitionError(f"{field}.id must be unique and non-empty.")
        identifiers.add(identifier)
        mass = _finite(item.get("mass_kg"), f"{field}.mass_kg", positive=True)
        normalized = {"id": identifier, "mass_kg": mass}
        if "role" in item:
            role = str(item["role"]).strip()
            if not role:
                raise VehicleDefinitionError(f"{field}.role must be non-empty when supplied.")
            normalized["role"] = role
        if "center_of_mass_body_m" in item:
            normalized["center_of_mass_body_m"] = list(
                _vector(item["center_of_mass_body_m"], f"{field}.center_of_mass_body_m")
            )
        if "inertia_kg_m2" in item:
            normalized["inertia_kg_m2"] = list(_principal_moments(item["inertia_kg_m2"], field))
        for key in ("source", "confidence"):
            if key in item:
                text = str(item[key]).strip()
                if not text:
                    raise VehicleDefinitionError(f"{field}.{key} must be non-empty when supplied.")
                normalized[key] = text
        result.append(normalized)
    return tuple(result)


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True, slots=True)
class VehicleDefinition:
    """Validated reusable vehicle data for bounded mission studies."""

    vehicle_id: str
    dry_mass_kg: float
    inertia_kg_m2: tuple[float, float, float]
    inertia_reference_mass_kg: float
    aero: dict[str, Any]
    thermal: dict[str, Any]
    power: dict[str, Any]
    propulsion: dict[str, Any]
    control: dict[str, Any]
    components: tuple[dict[str, Any], ...]
    metadata: dict[str, Any]
    schema_version: str = VEHICLE_DEFINITION_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != VEHICLE_DEFINITION_SCHEMA:
            raise VehicleDefinitionError(f"Unsupported vehicle schema {self.schema_version!r}.")
        vehicle_id = str(self.vehicle_id).strip()
        if not vehicle_id or len(vehicle_id) > 128:
            raise VehicleDefinitionError("vehicle_id must be a non-empty string of at most 128 characters.")
        if any(char in vehicle_id for char in "\r\n\x00"):
            raise VehicleDefinitionError("vehicle_id contains a control character.")
        dry = _finite(self.dry_mass_kg, "dry_mass_kg", positive=True)
        inertia = _principal_moments(self.inertia_kg_m2, "vehicle")
        reference_mass = _finite(self.inertia_reference_mass_kg, "inertia_reference_mass_kg", positive=True)
        aero = _mapping(self.aero, "aero")
        thermal = _mapping(self.thermal, "thermal")
        power = _mapping(self.power, "power")
        propulsion = _mapping(self.propulsion, "propulsion")
        control = _mapping(self.control, "control")
        components = _components(self.components)
        metadata = _mapping(self.metadata, "metadata")
        if "coefficient_table" not in aero or not isinstance(aero["coefficient_table"], Mapping):
            raise VehicleDefinitionError("aero.coefficient_table must be a coefficient-table object.")
        # CoefficientTable performs its detailed axes, dimensions, and source
        # validation.  Import lazily so definition inspection stays data-only.
        from sim.aero.tables import CoefficientTable

        try:
            CoefficientTable.from_spec(dict(aero["coefficient_table"]))
        except (TypeError, ValueError) as exc:
            raise VehicleDefinitionError(f"aero.coefficient_table is invalid: {exc}") from exc
        duplicate_aero_fields = sorted(
            set(aero)
            & {
                "reference_area_m2",
                "area_ref_m2",
                "area_m2",
                "drag_area_m2",
                "cd",
                "drag_cd",
                "lift_area_m2",
                "cl",
                "lift_coefficient",
                "coefficient_of_lift",
                "lift_axis_body",
                "lift_vector_body",
                "cp_offset_body_m",
                "center_of_pressure_offset_body_m",
            }
        )
        if duplicate_aero_fields:
            raise VehicleDefinitionError(
                "aero coefficient_table cannot be combined with duplicate force fields: "
                + ", ".join(duplicate_aero_fields)
            )
        _finite(aero.get("nose_radius_m", 0.5), "aero.nose_radius_m", positive=True)
        _finite(propulsion.get("main_thrust_n", 800.0), "propulsion.main_thrust_n", positive=True)
        _finite(propulsion.get("main_isp_s", 320.0), "propulsion.main_isp_s", positive=True)
        _finite(propulsion.get("rcs_isp_s", 220.0), "propulsion.rcs_isp_s", positive=True)
        if "rcs_max_torque_n_m" in propulsion:
            _finite(propulsion["rcs_max_torque_n_m"], "propulsion.rcs_max_torque_n_m", minimum=0.0)
        component_mass = sum(float(item["mass_kg"]) for item in components)
        if component_mass > dry + max(1.0e-9, 1.0e-9 * dry):
            raise VehicleDefinitionError("components mass exceeds dry_mass_kg.")
        if thermal or power:
            try:
                from sim.spacecraft_resources.model import validate_resource_specs

                validate_resource_specs(
                    {"numeric_backend": "python", "thermal": thermal, "power": power},
                    path="vehicle",
                )
            except (TypeError, ValueError) as exc:
                raise VehicleDefinitionError(f"vehicle resource data is invalid: {exc}") from exc
        if "main_engine_position_body_m" in control:
            position = _vector(control["main_engine_position_body_m"], "control.main_engine_position_body_m")
            if not any(position):
                raise VehicleDefinitionError("control.main_engine_position_body_m must be nonzero.")
        for key in ("attitude_kp_n_m_per_rad", "attitude_kd_n_m_s_per_rad"):
            if key in control:
                gains = _vector(control[key], f"control.{key}")
                if any(value < 0.0 for value in gains):
                    raise VehicleDefinitionError(f"control.{key} must be nonnegative.")
        if "rcs_arm_m" in control:
            _finite(control["rcs_arm_m"], "control.rcs_arm_m", minimum=0.0)
        object.__setattr__(self, "vehicle_id", vehicle_id)
        object.__setattr__(self, "dry_mass_kg", dry)
        object.__setattr__(self, "inertia_kg_m2", inertia)
        object.__setattr__(self, "inertia_reference_mass_kg", reference_mass)
        object.__setattr__(self, "aero", aero)
        object.__setattr__(self, "thermal", thermal)
        object.__setattr__(self, "power", power)
        object.__setattr__(self, "propulsion", propulsion)
        object.__setattr__(self, "control", control)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "metadata", metadata)
        try:
            _canonical(self.to_mapping())
        except (TypeError, ValueError) as exc:
            raise VehicleDefinitionError("vehicle definition must be JSON-compatible and finite.") from exc

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> VehicleDefinition:
        """Validate and normalize a JSON-compatible vehicle object."""

        if not isinstance(value, Mapping):
            raise VehicleDefinitionError("vehicle definition must be an object.")
        allowed = {
            "schema_version", "vehicle_id", "dry_mass_kg", "inertia_kg_m2",
            "inertia_reference_mass_kg", "aero", "thermal", "propulsion", "control", "metadata",
            "power", "components",
        }
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise VehicleDefinitionError("Unknown vehicle definition fields: " + ", ".join(unknown))
        required = {"vehicle_id", "dry_mass_kg", "inertia_kg_m2", "aero"}
        missing = sorted(required - set(value))
        if missing:
            raise VehicleDefinitionError("Missing vehicle definition fields: " + ", ".join(missing))
        return cls(
            vehicle_id=str(value["vehicle_id"]),
            dry_mass_kg=value["dry_mass_kg"],
            inertia_kg_m2=_vector(value["inertia_kg_m2"], "inertia_kg_m2"),
            inertia_reference_mass_kg=value.get("inertia_reference_mass_kg", 211.0),
            aero=_mapping(value["aero"], "aero"),
            thermal=_mapping(value.get("thermal", {}), "thermal"),
            power=_mapping(value.get("power", {}), "power"),
            propulsion=_mapping(value.get("propulsion", {}), "propulsion"),
            control=_mapping(value.get("control", {}), "control"),
            components=_components(value.get("components", ())),
            metadata=_mapping(value.get("metadata", {}), "metadata"),
            schema_version=str(value.get("schema_version", VEHICLE_DEFINITION_SCHEMA)),
        )

    def to_mapping(self) -> dict[str, Any]:
        """Return a deep-copied canonical JSON-compatible mapping."""

        return {
            "schema_version": self.schema_version,
            "vehicle_id": self.vehicle_id,
            "dry_mass_kg": self.dry_mass_kg,
            "inertia_kg_m2": list(self.inertia_kg_m2),
            "inertia_reference_mass_kg": self.inertia_reference_mass_kg,
            "aero": copy.deepcopy(self.aero),
            "thermal": copy.deepcopy(self.thermal),
            "power": copy.deepcopy(self.power),
            "propulsion": copy.deepcopy(self.propulsion),
            "control": copy.deepcopy(self.control),
            "components": copy.deepcopy(list(self.components)),
            "metadata": copy.deepcopy(self.metadata),
        }

    def to_object_specs(self) -> dict[str, Any]:
        """Convert the definition to the supported scenario object-spec shape.

        The returned mapping is suitable for ``objects.<id>.specs`` after the
        caller supplies the object kind and initial state. Component records are
        retained in the mass-property audit block and do not change runtime
        mass or inertia until a future dynamic-assembly model consumes them.
        """

        inertia = [
            [self.inertia_kg_m2[0], 0.0, 0.0],
            [0.0, self.inertia_kg_m2[1], 0.0],
            [0.0, 0.0, self.inertia_kg_m2[2]],
        ]
        mass_properties: dict[str, Any] = {
            "mass_kg": self.dry_mass_kg,
            "center_of_mass_body_m": [0.0, 0.0, 0.0],
            "inertia_kg_m2": inertia,
            "inertia_reference_point": "center_of_mass",
            "frame": "body",
            "source": "oel_estimate",
            "confidence": "assumed",
        }
        if self.components:
            mass_properties["components"] = copy.deepcopy(list(self.components))
        specs: dict[str, Any] = {
            # The default thermal network includes the atmospheric-heating
            # coupling, which is intentionally owned by the Python resource
            # path.  Include the backend in the object-spec mapping so this
            # returned mapping can be handed directly to the scenario parser.
            "numeric_backend": "python",
            "vehicle_definition_id": self.vehicle_id,
            "vehicle_definition_sha256": self.content_sha256,
            "dry_mass_kg": self.dry_mass_kg,
            "mass_properties": mass_properties,
            "aero": copy.deepcopy(self.aero),
            "thermal": copy.deepcopy(self.thermal),
            "power": copy.deepcopy(self.power),
        }
        return specs

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(_canonical(self.to_mapping())).hexdigest()

    def inertia_for_mass(self, mass_kg: float) -> tuple[float, float, float]:
        mass = _finite(mass_kg, "mass_kg", positive=True)
        scale = mass / self.inertia_reference_mass_kg
        return tuple(value * scale for value in self.inertia_kg_m2)

    def coefficient_table(self, *, aero_scale: float = 1.0, moment_scale: float = 1.0) -> dict[str, Any]:
        """Return a scaled copy of the declared coefficient table."""

        scale = _finite(aero_scale, "aero_scale", positive=True)
        moment = _finite(moment_scale, "moment_scale", positive=True)
        source = self.aero["coefficient_table"]
        if scale == 1.0 and moment == 1.0:
            return copy.deepcopy(source)
        # Shared rows (e.g. YAML aliases) must receive the factor exactly once
        # regardless of how many grid points reference the same Python list.
        table = {key: copy.deepcopy(value) for key, value in source.items() if key != "coefficients"}
        values = np.array(source["coefficients"], dtype=float)
        values *= scale
        values[..., 3:] *= moment
        table["coefficients"] = values.tolist()
        return table

    @property
    def heat_rate_coefficient(self) -> float:
        coupling = self.thermal.get("atmospheric_heating", {})
        return float(coupling.get("heat_rate_coefficient", SUTTON_GRAVES_COEFFICIENT_SI))

    def scaled_thermal(self, *, heat_capacity_scale: float = 1.0, heating_scale: float = 1.0) -> dict[str, Any]:
        """Return a scaled copy of the declared resource thermal model."""

        capacity = _finite(heat_capacity_scale, "heat_capacity_scale", positive=True)
        heating = _finite(heating_scale, "heating_scale", positive=True)
        thermal = copy.deepcopy(self.thermal)
        for name, material in (thermal.get("network", {}) or {}).get("materials", {}).items():
            # A copied knot can still be shared between materials. Always read
            # its unscaled value from the original definition.
            original = self.thermal["network"]["materials"][name]["specific_heat_j_kg_k"]
            if isinstance(original, list):
                for knot, point in zip(material["specific_heat_j_kg_k"], original, strict=True):
                    knot["value"] = point["value"] * capacity
            else:
                material["specific_heat_j_kg_k"] = original * capacity
        atmosphere = thermal.get("atmospheric_heating")
        if isinstance(atmosphere, dict) and atmosphere.get("enabled", False):
            atmosphere["heat_rate_coefficient"] = self.heat_rate_coefficient * heating
        return thermal


def default_vehicle_definition() -> VehicleDefinition:
    """Return the existing synthetic atmospheric-study vehicle."""

    from sim.spacecraft_resources.entry import demo_specs

    return VehicleDefinition.from_mapping(
        {
            "schema_version": VEHICLE_DEFINITION_SCHEMA,
            "vehicle_id": "oel.synthetic_lifting_body.v1",
            "dry_mass_kg": 187.0,
            "inertia_kg_m2": [12.0, 10.0, 8.0],
            "inertia_reference_mass_kg": 211.0,
            "aero": {
                "coefficient_table": research_table(),
                "nose_radius_m": 0.5,
            },
            "thermal": demo_specs(),
            "power": {},
            "propulsion": {
                "main_thrust_n": 800.0,
                "main_isp_s": 320.0,
                "rcs_isp_s": 220.0,
                "rcs_max_torque_n_m": 2.0,
            },
            "control": {
                "main_engine_position_body_m": [-1.0, 0.0, 0.0],
                "rcs_arm_m": 0.50,
            },
            "components": [
                {
                    "id": "primary_vehicle_structure",
                    "role": "fixed_structure",
                    "mass_kg": 187.0,
                    "source": "synthetic vehicle fixture",
                    "confidence": "assumed",
                }
            ],
            "metadata": {
                "source": "OEL synthetic atmospheric steering fixture",
                "uncertainty": "Uncalibrated engineering assumptions",
            },
        }
    )


def resolve_vehicle_definition(value: VehicleDefinition | Mapping[str, Any] | None) -> VehicleDefinition:
    """Resolve an optional case vehicle, preserving the historical default."""

    if value is None:
        return default_vehicle_definition()
    if isinstance(value, VehicleDefinition):
        return value
    return VehicleDefinition.from_mapping(value)


__all__ = [
    "VEHICLE_DEFINITION_SCHEMA",
    "VehicleDefinition",
    "VehicleDefinitionError",
    "default_vehicle_definition",
    "resolve_vehicle_definition",
]
