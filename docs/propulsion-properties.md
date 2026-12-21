# ORBINT propulsion properties

`sim.orbint.propulsion_properties` is the E/P05 evidence adapter for a bounded
propulsion-property fit. It consumes Cartesian state measurements and a
finite-difference design produced by an OEL propagation study. It does not
implement a second propagator or infer a controller history.

The following inputs are bound together.

- ordered `observations` and `reference_states`, with immutable
  `measurement_id` values
- the exact `design` and `parameter_names` used by the fit
- a digest-verified U2 packet whose covariance order is exactly the expanded
  observation order (`measurement_id:x_km` through `vz_km_s`)
- a U3 physical-observability request and result using the same design, rows,
  U2 packet, source digest, model, nuisance/physical partition, and constraints.

`infer_propulsion(request)` replays U3 before releasing any individual
parameter claim. It fits the supplied linearized residual with the U2 joint
covariance and reports the fitted integrated velocity change explicitly as
`fit_integrated_delta_v_km_s`. An integrated Δv can be released even when
mass and thrust remain an observationally equivalent acceleration scale. Empty
claim names, altered row masks, changed measurement values, changed
constraints, stale U2/U3 receipts, or a changed mass model fail closed.

The optional `mass_model` is verified against the maintained OEL
`sim.dynamics.orbit.accelerations.OrbitContext` owner. Its positive mass and
force must reproduce the supplied specific acceleration (`force_N /
(initial_mass_kg * 1000)`). This verifies the model identity and dimensional
relationship it is not independent mass telemetry. Consequently, a U3
constraint describing telemetry is not treated as a fitted observation unless
the telemetry value and its covariance are explicitly added to the fit.

The civilian-spacecraft synthetic fixture is
`examples/tracking_od/propulsion_properties.py`. It propagates with OEL's
`OrbitPropagator` and creates sparse and resolved packets. The sparse packet
releases the integrated Δv while withholding separate mass/thrust estimates.
The resolved packet binds an independent mass-telemetry constraint for the U3
observability analysis but still withholds the separate claim in this local fit. Use the [burn history fit](physical-properties.md) with actual initial mass telemetry for absolute scale. `verify_propulsion(request,
receipt, expected_sha256=...)` deterministically replays the complete result.
