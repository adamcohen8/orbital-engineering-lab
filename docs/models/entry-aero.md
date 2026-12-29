# Coefficient-table aerodynamics

An attitude-enabled ONP satellite or Earth rocket can select a table under
`objects.<id>.specs.aero.coefficient_table`. Both use the same versioned
interpolation contract in `sim.aero.tables.CoefficientTable`.

The table axes are:

- alpha_deg, air-relative angle of attack in degrees.
- beta_deg, air-relative sideslip angle in degrees.
- mach, Mach number.
- log10_kn, base-10 logarithm of the approximate Knudsen number.

Each grid value contains six dimensionless coefficients in this order:

    [lift, drag, side, roll, pitch, yaw]

The force reference area, span, chord, reference point, source and uncertainty
must be declared. Values are linearly interpolated within the supplied domain.
Extrapolation is rejected. The source and uncertainty strings are required even
for synthetic fixtures so an engineering result cannot silently look like
vehicle qualification data.

The table path uses the same air-relative velocity convention as atmospheric
heating. It computes dynamic pressure, force in ECI, aerodynamic moment in the
body frame, angle telemetry, Mach and Knudsen metadata at each dynamics stage.
The moment arm runs from `specs.mass_properties.center_of_mass_body_m`
(defaulting to the body origin) to the table's `reference_body_m`.
The table owns the object's aerodynamic loads. Its angle of attack is
`atan2(-vz, vx)` for the air-relative vehicle velocity in body axes.
Sideslip is `asin(vy / speed)`. Zero density or speed produces zero loads.

The current table model is a bounded research capability. It does not infer
vehicle data, ablation, real-gas chemistry, rarefied-flow accommodation,
control-surface geometry or thermal protection limits. The synthetic table in
the public smoke scenario only checks parsing, interpolation and force
integration.

## ONP satellites

Enable `simulator.dynamics.orbit.drag`. OEL suppresses the legacy drag and
lift plugins when the table is selected. Validate the example before running it.

    python run_simulation.py --config examples/configs/public_coefficient_table_aero.yaml --validate-only

The satellite path requires an ONP RK4 orbit integrator,
attitude enabled, and the Python or Rust attitude backend supported by the
selected installation. Do not set legacy cd, cl, lift-axis, drag-area or
lift-area fields alongside the table. Those duplicate force definitions are
rejected during validation.

## Earth rockets

Enable `simulator.dynamics.rocket.aero_model_enabled` (the default). The rocket
uses its own atmosphere, wind and attitude. It does not require `orbit.drag`.
The shared Python interpolator runs with either rocket numeric backend.
The dynamic attitude model applies the moments. Prescribed attitude reports
the moments while following the prescribed orientation.

One table supplies the coefficients and reference geometry across all stages.
Omit `use_stagewise_aero_geometry` or set it to `false`. Omit `rocket.cd`,
`rocket.area_ref_m2`, `rocket.aero` under dynamics and legacy object load
definitions. A separate `specs.aero.nose_radius_m` can still be used for
atmospheric heating. Rockets without a table retain the existing defaults.

The [combined example](../../examples/configs/public_rocket_coupled_resources.yaml)
uses synthetic drag coefficients, heats a skin node and runs an isolated
10 W instrument from a battery. The instrument reaches 302 K at 2 s and
suspends. At 4 s the load ledger records 20 J served and 20 J withheld.

    python run_simulation.py --config examples/configs/public_rocket_coupled_resources.yaml --validate-only
    python run_simulation.py --config examples/configs/public_rocket_coupled_resources.yaml
    python -m sim.review outputs/public_rocket_coupled_resources --query "SELECT time_s, status, component_id, value FROM resource_events WHERE kind='thermal_limit'"
    python -m sim.review outputs/public_rocket_coupled_resources --query "SELECT served_energy_j, withheld_energy_j FROM resource_loads WHERE object_id='launcher' AND load_id='camera' ORDER BY time_s DESC LIMIT 1"
