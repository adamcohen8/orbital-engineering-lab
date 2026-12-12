# Reusable vehicle definitions

`sim.analysis.vehicle_definition` provides a versioned, data-only vehicle
definition for bounded engineering studies. It keeps physical assumptions in
one content-addressed object so a mission, comparison, holdout and replay can
refer to the same vehicle without copying solver logic.

The public contract is `oel.vehicle_definition.v1`. A definition contains a
vehicle identifier, dry mass, a diagonal body inertia at a declared reference
mass, aerodynamic coefficient-table data, thermal and power resource
specifications, propulsion limits, control geometry, optional fixed component
mass assumptions and source metadata.

```python
from sim.analysis.vehicle_definition import default_vehicle_definition

vehicle = default_vehicle_definition()
print(vehicle.vehicle_id)
print(vehicle.content_sha256)
print(vehicle.inertia_for_mass(211.0))
print(vehicle.to_object_specs()["power"])
```

The atmospheric steering adapter accepts the definition under the `vehicle`
case field. Omitting it preserves the existing synthetic lifting-body fixture.
When a definition is supplied, the adapter retains the normalized definition
in its validated case and uses its coefficient table, dry mass, inertia,
thermal network, nose radius, propulsion limits and control properties.

```python
from sim.analysis.aero_mission import run_case
from sim.analysis.vehicle_definition import default_vehicle_definition

vehicle = default_vehicle_definition().to_mapping()
vehicle["vehicle_id"] = "study-lifting-body"
vehicle["propulsion"]["main_thrust_n"] = 700.0

result = run_case({
    "vehicle": vehicle,
    "mode": "aero",
    "fidelity": "full",
    "mass_kg": 211.0,
})
```

Definitions are data only. They cannot reference Python modules, callbacks or
external paths. Coefficient tables must declare source and uncertainty, and
their axes, dimensions and finite interpolation values are validated by the
coefficient-table owner. Thermal receiver and material references are checked
when the selected resource model is constructed. A full atmospheric pass
requires an enabled thermal model when `thermal: true` is selected.

`power` uses the normal OEL spacecraft-resource schema, so panel geometry,
battery limits, load schedules and controlled loads can be carried with the
vehicle. `components` is an optional list of fixed, named mass assumptions.
Each component has an identifier and positive mass, may declare a body-frame
center and diagonal component inertia, and contributes to the declared dry-mass
audit. Components are retained in `mass_properties.components` when
`to_object_specs()` is used. They do not yet create dynamic assemblies or
change the runtime inertia automatically.

`aero_scale`, `moment_scale`, `heat_capacity_scale` and `heating_scale` remain
study perturbations. They create scaled copies of the vehicle data for that
run and do not mutate the original definition. `content_sha256` identifies the
normalized, JSON-compatible definition before those run-specific perturbations.

The definition does not claim vehicle qualification. The default fixture is a
synthetic, uncalibrated research vehicle. Dynamic mass properties, evolving
geometry, ablation and flexible-body behavior remain outside this contract.

Validate an atmospheric case before execution through the normal study or
scenario validation boundary. For an atmospheric study, the normalized case
contains the complete vehicle mapping so a saved study digest binds the
vehicle assumptions as well as the mission inputs.
