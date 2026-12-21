# What can the measurements tell us about the spacecraft?

Start with the observables. A well-measured acceleration can leave a whole
family of masses and forces compatible with the same trajectory. The property
commands fit explicit alternatives and carry the uncertainty and
[observability](physical-observability.md) evidence with the result.

## Run and replay

From a checkout, generate one synthetic observation packet. Save the returned
SHA-256 separately at issue time. Replay needs the original request, result,
and trusted digest, with the same numerical build.

```sh
python -c 'import json, runpy; print(json.dumps(runpy.run_path("examples/tracking_od/burn_histories.py")["generate"]()))' > request.json
python -m sim.orbint properties burns request.json > receipt.json
digest=$(python -c 'import json; print(json.load(open("receipt.json"))["sha256"])')
python -m sim.orbint verify-properties burns request.json receipt.json --sha256 "$digest"
```

| Kind | Use when | Example |
| --- | --- | --- |
| `forces` | Estimating effective drag and solar pressure or comparing density and projected area | [Force contexts](force-properties.md) |
| `burns` | Comparing predeclared event windows and checking mass evolution | [Continuous and pulsed histories](../examples/tracking_od/burn_histories.py) |
| `propulsion` | Checking a local linearized design with a supplied reference trajectory | [Linear sensitivity fit](propulsion-properties.md) |
| `resources` | Comparing threshold and schedule explanations across operating cycles | [Resource histories](resource-properties.md) |

The Python entry points have the same names after `infer_` and `verify_`.
Use `sim.orbint.force_properties`, `sim.orbint.burn_histories`,
`sim.orbint.propulsion_properties` and `sim.orbint.resource_properties`
respectively. The first two use the delivery envelope with results in
`receipt["data"]`. The supplied-design adapters put results at the top
level. All four expose `receipt["sha256"]`. A replay verifies consistency.
It cannot authenticate the provenance of inputs or independent telemetry.

## Reading the evidence

The force and burn requests use increasing elapsed seconds, one unique ID
per Cartesian epoch, a known initial Earth-centered inertial state at zero,
and observed x, y, z, vx, vy, vz in km and km/s. Supply variances in epoch
order or the complete positive-definite covariance in that order. Include
cross terms for correlated samples. Fit results are conditional on the
specified models, fixed starting state and measurement errors. No estimate
establishes operator intent.

For forces, use `validate_force_claim(request, receipt,
expected_sha256=digest, property_name="drag_m2_kg")` from the force module.
A named `context_id` selects a conditional result. By default the claim
requires one adequate context. Area, density, mass, Cd and Cr remain
confounded. The primitive sensitivity check assumes a shared multiplicative
area change. Three starts, a bounded profile with nuisance refits, and
integration and derivative step checks guard each effective estimate.
A constant x measurement bias is eliminated by weighted projection. A prior
refit is a separate diagnostic. Reserved observations affect only the
later check, which conditions on shared measurement noise and excludes
trajectory parameter uncertainty. The profile crossings interpolate a
declared change in chi-square. Coverage requires separate calibration.

For burns, declare disjoint on/off windows in seconds per history, a finite
grid of initial on-accelerations in m/s² including zero, known specific
impulse in seconds and a positive delta chi-square threshold. This initial
implementation uses two-body ONP, fixed ECI +Y thrust, constant on-force,
and OEL mass flow. It reports integrated velocity change in m/s. The
acceleration grid and timing hypotheses are discrete. Bounds enclose only
the retained trials. Even coincident endpoints do not imply exact precision.
Review the grid for gaps or disjoint solutions. Inadequate fits, passive or
upper-edge alternatives and lost rank block release. A window is reported
only if a single supplied history remains.

Optional independent initial mass telemetry supplies an ID, time zero,
mass and standard deviation in kg. Its envelope uses the square root of the
comparison threshold in standard deviations. A positive lower bound and
constrained rank are required for absolute thrust and mass histories.
Without that scale, the grid retains mass fractions. Removing within-event
observations can leave a continuous history and a pulsed history with the
same integrated change. No reserved forecast is implied by this comparison.
