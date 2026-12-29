# Scenario YAML

Scenario YAML is the main user-facing interface for repeatable simulations. A
scenario file defines the objects, algorithms, dynamics settings, outputs, and
optional analysis settings for a run.

Only run scenario YAML files from sources you trust. Scenario configs can point
at importable Python modules/classes for controllers, guidance, mission
strategies, and mission execution modules. Loading an untrusted scenario can run
untrusted Python code.

For a first pass over an untrusted scenario, use safe validation:

```bash
.venv/bin/python run_simulation.py --config <path> --safe-validate
```

Safe validation parses the YAML, applies path-policy checks, and validates plugin
pointer shape without importing configured plugin modules. It is only an
inspection aid; run scenarios only after you trust the referenced code and
paths.

For a stronger restricted profile, add sealed mode:

```bash
.venv/bin/python run_simulation.py --config <path> --sealed-mode --validate-only
```

Sealed mode uses shape-only plugin validation and then rejects plugin modules
outside OEL's trusted built-in prefixes, hosted AI calls, custom AI endpoints,
non-loopback cFS/SIL networking, and high-detail output retention unless the
caller provides an explicit `--allow-*` opt-in.

When you are unsure what values a field accepts, use the config help CLI. It
accepts fuzzy topic names, prints valid options with descriptions, and can show
the value currently set in a scenario file:

```bash
.venv/bin/python config_help.py "ephemeris model"
.venv/bin/python config_help.py "ephemeris model" --config configs/automation_smoke.yaml
.venv/bin/python config_help.py "plot preset"
.venv/bin/python config_help.py --list
```

The `--config` form parses YAML as plain data only. It does not resolve object
presets, import configured plugin classes, or run the simulation.

## Top-Level Shape

```yaml
schema_version: oel.scenario.v1
scenario_name: "my_scenario"

objects:
  target:
    kind: "satellite"
    enabled: true
    preset: "basic_satellite"
    initial_state:
      coes:
        a_km: 7000.0
        ecc: 0.0
        inc_deg: 45.0
        raan_deg: 0.0
        argp_deg: 0.0
        true_anomaly_deg: 0.0

simulator:
  duration_s: 120.0
  dt_s: 1.0

outputs:
  output_dir: "outputs/my_scenario"
  mode: "save"
```

For single-satellite orbital-elements stationkeeping, select the
`fsw.orbit_reference` stack with `translation_mode: orbital_elements`. The
[public stationkeeping example](../examples/configs/public_orbital_elements_stationkeeping.yaml)
sets a target semimajor axis in metres and a dimensionless target eccentricity.

New configs should define scene participants under `objects`, keyed by object
ID. The conventional IDs `rocket`, `chaser`, and `target` are names rather than
fixed engine slots. Legacy top-level `rocket`, `chaser`, and `target` sections
are no longer accepted; use `objects.<id>` entries instead.

Ground stations can be defined at the top level for passive access histories.
The separate `ground_segment` layer can also consume configured station
measurements and service availability to maintain ground-side state and
telemetry; stations do not control spacecraft.

```yaml
ground_stations:
  - id: "colorado_springs"
    lat_deg: 38.803
    lon_deg: -104.526
    alt_km: 1.9
    min_elevation_deg: 10.0
    max_range_km: 2500.0
```

## Object Presets

Agents can point to reusable object preset YAML files:

```yaml
objects:
  chaser:
    kind: "satellite"
    enabled: true
    preset: "../sim/presets/objects/basic_satellite.yaml"
    specs:
      dry_mass_kg: 180.0
      fuel_mass_kg: 20.0
```

Preset paths resolve in this order:

- relative to the scenario YAML file
- relative to the current working directory
- relative to the repository root
- by name inside `sim/presets/objects`

For untrusted YAML, preset paths must stay inside the approved config/project
roots. Absolute paths, `~`, and traversal outside those roots require the caller
to opt into trusted external config paths.

This means built-in names work directly:

```yaml
objects:
  target:
    kind: "satellite"
    enabled: true
    preset: "basic_satellite"
```

Built-in satellite object presets include `basic_satellite`, `cubesat_6u`,
`smallsat_rpo`, `target_bus_passive`, `electric_prop_smallsat`, and
`adcs_demo_sat`.

Scenario-local values override preset values. Nested dictionaries, such as
`specs.mass_properties`, merge recursively.

If a scenario overrides with `specs.mass_kg` and does not provide
`dry_mass_kg` or `fuel_mass_kg`, preset dry/fuel masses are ignored for that
agent so the explicit total mass is honored.

## Mass Properties

Satellite and rocket objects can define simulator-ready mass properties under
`specs.mass_properties`. OEL uses `inertia_kg_m2` for coupled attitude dynamics,
and retains source metadata for twin-building and review workflows:

```yaml
objects:
  chaser:
    kind: "satellite"
    enabled: true
    specs:
      mass_kg: 200.0
      mass_properties:
        mass_kg: 200.0
        center_of_mass_body_m: [0.0, 0.0, 0.0]
        inertia_kg_m2:
          - [12.0, 0.1, 0.0]
          - [0.1, 10.0, 0.0]
          - [0.0, 0.0, 8.0]
        inertia_reference_point: center_of_mass
        frame: body
        source: user_supplied
        confidence: high
```

Strict validation checks that inertia matrices are finite, symmetric,
positive-definite, and satisfy principal-moment triangle inequalities. It also
validates center-of-mass vectors and the source/confidence vocabulary. If no
inertia is supplied, OEL keeps the existing default inertia behavior for
backward compatibility; if an invalid inertia is supplied explicitly, validation
and runtime reject it instead of silently falling back.

To convert a simple CAD-exported mass-property JSON/YAML file into an OEL
snippet and audit report:

```bash
.venv/bin/python tools/import_mass_properties.py cad_mass_properties.json \
  --output assets/twins/my_sat/mass_properties.yaml \
  --report outputs/my_sat_mass_properties_report.md \
  --summary
```

The v1 local edition also supports generic spacecraft twin packages. See
[local workflows](v1-local-workflows.md) for the authoring entry points.

## Actuator Presets

Satellite specs can opt into the public actuator stack with
`specs.actuator_preset` or `specs.actuators.preset`:

```yaml
objects:
  chaser:
    kind: "satellite"
    enabled: true
    specs:
      mass_kg: 250.0
      actuator_preset: BASIC_RCS_6DOF
```

Available actuator presets are `BASIC_RCS_6DOF`,
`BASIC_ELECTRIC_PROPULSION`, `BASIC_MAGNETORQUER_TRIAD`, `BASIC_CMG_TRIAD`,
and `BASIC_GIMBALED_THRUSTER`. `BASIC_RCS_6DOF` is the full six-axis RCS
cluster preset: its geometry is tested for independent force and torque
authority along body X, Y, and Z. When using `specs.actuators.preset`, nested
fields in the same `actuators` block override the preset:

```yaml
specs:
  mass_kg: 250.0
  actuators:
    preset: BASIC_ELECTRIC_PROPULSION
    orbital:
      electric_propulsion:
        max_thrust_n: 0.25
```

Strict plugin validation also validates actuator preset names and core actuator
schema fields before the simulation starts. Scalar-or-vector actuator fields can
use either a single scalar value or a three-element vector, matching the runtime
actuator stack.

## Satellite Initial State

Satellite objects can initialize their orbit from ECI position/velocity,
classical orbital elements, or a TLE.

TLE example:

```yaml
simulator:
  # Optional. When set, TLE initialization samples OGP at this Julian date.
  initial_jd_utc: 2460310.75

objects:
  target:
    kind: "satellite"
    enabled: true
    initial_state:
      tle:
        line1: "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
        line2: "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"
```

Equivalent list form:

```yaml
initial_state:
  tle:
    lines:
      - "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
      - "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"
```

By default, if `simulator.initial_jd_utc` is set, the TLE state is propagated to
that initial epoch. Set `propagate_to_initial_epoch: false` under `tle` to use
the TLE epoch directly. Scenario TLE checksum validation defaults to `true`.
Set `require_checksum: false` only for an explicitly synthetic fixture whose
provenance is recorded in metadata.

The built-in TLE initializer samples OGP (`OGP-SGP4` or `OGP-SDP4`, depending
on the TLE period) and applies the Vallado IAU-80 TEME-to-ECI reduction for the
ONP initial-state handoff. Subsequent
propagation uses the configured ONP force model; it does not continue as
catalog-style OGP propagation or reuse TLE-specific drag/perturbation terms.
The legacy two-body mean-element conversion remains available only by setting
`initialization_model: keplerian_mean_elements` under `tle`. OGP initialization
uses `initialization_frame_transform: teme_to_eci_iau80` by default. The legacy
identity approximation remains available only as the explicit
`initialization_frame_transform: teme_as_eci` compatibility setting.

For passive catalog-style propagation from TLEs, use **OGP**, the OEL General
Propagator family. The compatibility fields `propagation_method: general`
and `general.model: sgp4` select this family. The runtime dispatches to
**OGP-SGP4** for near-Earth elements and **OGP-SDP4** for deep-space elements:

```yaml
objects:
  catalog_object:
    kind: satellite
    enabled: true
    propagation_method: general
    general:
      model: sgp4
      output_frame: teme
    initial_state:
      tle:
        line1: "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
        line2: "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"
```

OGP objects are passive in the current implementation. They can
participate in truth histories, review-store queries, ground access, plots, and
relative-state analysis, but they do not accept OEL thrust, orbit controllers,
maneuver objectives, or special-perturbations force flags as trajectory
modifiers. TLEs with orbital period at or above 225 minutes dispatch to
OGP-SDP4/deep-space/resonance handling.
`general.numeric_backend` defaults to `rust` and selects the `oel_rust_orbit` wheel
for both OGP-SGP4 and OGP-SDP4. The wheel evaluates the general-perturbations
equations in native Rust; OEL still parses TLEs, transforms frames, and writes
scenario evidence in Python. The same selection works with OGP mean elements.
Rust and Python outputs are compared within stated numerical tolerances rather
than treated as bitwise identical. Scale catalog propagation also accepts
`scale_catalog.propagation.backend: rust` for OGP products and downstream
recompute and refinement; the existing `scalar` backend remains the default.
OGP mean-element fitting accepts `propagation_backend="rust"` through its
Python API or `fit_options.propagation_backend: rust` in an OGP PV packet.
OGP product metadata defaults to `output_frame: teme`, preserving the requested
catalog-product frame. Shared engine truth histories are always canonical ECI;
payload and review state-frame metadata therefore report `eci`. Native TEME
arrays remain available from the direct OGP and Scale batch interfaces. The
engine uses the Vallado IAU-76/FK5 + IAU-80 TEME-to-ECI reduction before state
history insertion. That transform is deterministic and
matches the MATLAB SGP4 package equations, with fixed TT-UTC defaults and zero
EOP nutation corrections unless a future caller passes them explicitly. Review
output records per-object propagation provenance in `object_propagation` and
per-object canonical state frame labels in `object_state_frames` / `object_state_frame`.

### Ground track from a TLE to a fixed UTC time

For the historical TLE above, the epoch is 2024-01-01 00:00 UTC. To plot
through 01:22:03 UTC, apply these settings to the
[public OGP example](../agents/examples/public_agent_ogp_sgp4_propagation.yaml).
Replace its `duration_s` with `end_jd_utc`.

```yaml
simulator:
  initial_jd_utc: 2460310.5
  end_jd_utc: 2460310.556979167
  dt_s: 10
  frames:
    model: iau76_80_eop
    dat_s: 37
    dut1_s: 0
    xp_arcsec: 0
    yp_arcsec: 0
outputs:
  plots:
    enabled: true
    figure_ids: [ground_track]
```

The example assumes UT1 equals UTC and zero polar motion. For measured Earth
orientation, replace the four manual values with an `eop_path` covering the run.
The static plots and animations use the scenario frame settings. The legacy
`simple_gmst` rotation skips precession and nutation and can shift a modern
OGP ground track by tens of kilometers. The geocentric latitude plotted here
uses a spherical Earth. For a custom plot, pass the saved frame provenance
to `frame_context_from_mapping` and pass that context to
`ground_track_from_eci_history`.

For direct Python use, `SGP4EphemerisProvider.configured_state_at()` returns
frame-neutral `position_km` / `velocity_km_s` arrays plus an explicit `frame`.
Use `canonical_state_at()` when ECI `StateTruth` is required. The older
`state_at()` method retains its historical `StateTruth` return contract for
compatibility and warns when configured for a non-ECI product frame.

## Ground Stations

Ground stations define site geometry for passive access reports. To use their
tracking measurements and service availability in a delayed ground-knowledge
model, enable the separate top-level `ground_segment` section below. This does
not add a controller or ground-estimator behavior to the spacecraft itself.

```yaml
ground_stations:
  - id: "colorado_springs"
    lat_deg: 38.803
    lon_deg: -104.526
    alt_km: 1.9
    min_elevation_deg: 10.0
    max_range_km: 2500.0
```

Fields:

- `id`: station identifier used in output payloads.
- `lat_deg`: geodetic latitude in degrees.
- `lon_deg`: geodetic longitude in degrees.
- `alt_km`: altitude above the WGS84 ellipsoid in kilometers.
- `min_elevation_deg`: minimum elevation angle required for access.
- `max_range_km`: optional maximum slant range for access.
- `enabled`: optional boolean, default `true`.

You can also use mapping form when station IDs are more readable as keys:

```yaml
ground_stations:
  colorado_springs:
    lat_deg: 38.803
    lon_deg: -104.526
    alt_km: 1.9
    min_elevation_deg: 10.0
```

Access is true when all configured checks pass:

- geometric line of sight from the station to the object,
- elevation at least `min_elevation_deg`,
- range no more than `max_range_km`, when a maximum range is configured.

Single-run payloads include:

- `ground_station_access`: per-sample station/object histories with `access`,
  `line_of_sight`, `range_km`, `elevation_deg`, and diagnostic `reason`.
- `ground_station_access_summary`: access sample counts, access fraction,
  interval-based access duration, first/last access time, minimum range, and
  maximum elevation.

The same summary is also copied into `summary.ground_station_access_summary`
and appears in `index.md` key results when stations are configured.
Single-run artifacts also include satellite-oriented and ground-station-oriented
Markdown access reports. Report AOS/LOS times use UTC based on
`simulator.initial_jd_utc`; if no epoch is configured, the report epoch defaults
to `2026-01-01T00:00:00Z`.
Add `ground_station_access` to `outputs.plots.figure_ids` for a built-in access,
elevation, and slant-range figure. Set `outputs.plots.draw_earth_map: true`
when static ground-track figures should use a world-map background.

## Ground Segment

Ground stations remain passive access observers unless the top-level
`ground_segment` section is enabled. The ground segment can receive the
stations' configured tracking measurements and ideal resource telemetry after
a delay, apply explicit service outages, and maintain a separate ground-side
orbit estimate. See
[`ground_segment_demo.yaml`](../configs/ground_segment_demo.yaml) for a
complete example.

```yaml
ground_segment:
  enabled: true
  cadence_s: 1.0
  latency_s: 2.0
  stale_after_s: 10.0
  prediction_step_s: 1.0
  priors:
    sat:
      state: [6999.7, -134.3, 0.0, 0.144, 7.509, 0.0] # ECI km, km/s
      covariance:
        - [1, 0, 0, 0, 0, 0]
        - [0, 1, 0, 0, 0, 0]
        - [0, 0, 1, 0, 0, 0]
        - [0, 0, 0, 0.001, 0, 0]
        - [0, 0, 0, 0, 0.001, 0]
        - [0, 0, 0, 0, 0, 0.001]
      epoch_s: 0.0
  outages:
    - station_id: test
      start_s: 20.0
      end_s: 40.0
      services: [tracking, downlink]
```

Use station `measurements.enabled: true` for tracking updates. A
`priors.<object_id>` entry is required to initialize that object's orbit
posterior; without one, received tracking is retained but no orbit is estimated.
The prior state is ECI position and velocity, its 6x6 covariance uses the
corresponding squared and cross units, and `epoch_s` is relative to scenario
start and must be zero or earlier. Cadences must be integer multiples of
`simulator.dt_s`; outage intervals include their start and exclude their end.

The ground estimate predicts with two-body dynamics and has no access to truth
forces, maneuvers, or faults. Its stale threshold is a display policy, not an
accuracy guarantee. This experimental layer models geometric access and
explicit outages; it does not model RF budgets, weather, bandwidth, packet loss,
or command execution. See [Ground Segment](models/ground-segment.md) for the
full data and scope contract.

## Flight-software stacks and component discovery

Satellite GNC is selected as one complete stack. A built-in stack declaration
looks like:

```yaml
flight_software:
  stack: fsw.rpo_reference
  task_period_s: 0.1
  hardware_profile: hardware.ideal_wrench.v1
  params:
    reference_object_id: target
    translation_mode: v_bar_approach
    max_acceleration_m_s2: 0.001
```

A versioned use-case profile selects a coherent stack, hardware family,
cadence, and defaults while leaving mission-specific targets explicit:

```yaml
flight_software:
  profile: fsw.profile.rpo_formation_hold.v1
  params:
    reference_object_id: target
    target_relative_state_ric_m: [0.0, 500.0, 0.0, 0.0, 0.0, 0.0]
```

All 18 exact profile versions are Supported only inside their declared
simulation qualification envelopes. Explicit parameters override profile
defaults only where the envelope permits them; hardware overrides are accepted
only from the profile's declared compatibility set. See
[Flight-Software Use-Case Profiles](flight-software-profiles.md) and use
`.venv/bin/python -m sim.flight_software list` for discovery.

Custom stacks use an importable class implementing `SatelliteFlightSoftware`:

```yaml
flight_software:
  module: my_package.rpo_stack
  class_name: MyRpoStack
  hardware_profile: hardware.ideal_wrench.v1
  params: {}
```

The factory passes only the declared `params`; it never injects truth,
dynamics, simulator environment, or controller objects. A satellite with no
onboard behavior declared uses `fsw.passive`. Non-empty satellite
`orbit_control`, `attitude_control`, `mission_strategy`, `mission_execution`,
`mission_objectives`, and `bridge` fields are removed and fail with migration
guidance. Rocket guidance retains its current pointer surface until the later
rocket-stack overhaul.

When only the deterministic trajectory is needed, opt the satellite out of the
onboard runtime explicitly:

```yaml
objects:
  debris:
    kind: satellite
    runtime_profile: trajectory_only
    initial_state:
      default_circular_earth: true
```

`trajectory_only` retains the selected ONP/OGP propagation and configured
physical force models, but creates no sensors, knowledge estimator,
flight-software scheduler, devices, commands, or FSW telemetry. It cannot be
combined with `flight_software` or object-owned `knowledge`; other objects may
still observe its truth state. Omitting `runtime_profile` remains backward
compatible and continues to select `fsw.passive`.

Cadence has two distinct meanings. `simulator.dt_s` is the retained simulation
and scheduler cadence, while `simulator.dynamics.orbit.orbit_substep_s` is the
physical ONP integrator cadence inside each retained step. A timestep comparison
must hold scheduler/runtime behavior fixed or select `runtime_profile:
trajectory_only`; otherwise controller and estimator scheduling can causally
change the result. Review `run_metadata.dt_s` together with the saved config's
orbit substep rather than describing either value as a generic timestep.

Discover the installed catalog and parameter schemas with:

```bash
.venv/bin/python -m sim.gnc list
.venv/bin/python -m sim.gnc show orbit.vbar_approach --json
.venv/bin/python -m sim.gnc validate
```

The `sim.gnc` catalog now describes composable component math, independently
from the complete-stack catalog. A component cannot be installed directly into
the satellite runtime; compose it behind a complete stack first.

File-path plugin loading is not supported in scenario YAML. Custom extensions
should live on the Python import path and be referenced with `module`.

### Custom ONP force models

This experimental extension lets an ONP satellite opt into one or more
object-scoped acceleration models:

```yaml
simulator:
  initial_jd_utc: 2460000.5
  dynamics:
    orbit:
      model: two_body
objects:
  capsule:
    kind: satellite
    runtime_profile: trajectory_only
    initial_state:
      default_circular_earth: true
    force_models:
      - module: my_forces
        class_name: MyForce
        params:
          strength_km_s2: 0.000001
```

`MyForce(**params)` must implement
`acceleration(state_eci_km_km_s, epoch_jd_utc)`. A stateless model may use
`function: my_force` in place of `class_name`; function pointers do not accept
`params`. The input is a read-only six-element snapshot: ECI position in km,
then ECI velocity in km/s. The epoch is the absolute UTC Julian date for the
current integrator evaluation, including intermediate and rejected adaptive
stages. The return value must be exactly three finite ECI acceleration
components in km/s². OEL adds each result to its normal two-body, configured
perturbation, and command accelerations; disable a built-in force if a plugin
replaces that same force to avoid double counting. Models must be deterministic
and safe to call multiple times at the same or nonmonotonic epochs. Each
satellite gets its own class instance.

Force models require `simulator.initial_jd_utc` and ECI ONP special
propagation. They are unavailable in OGP and rotating CR3BP propagation.
Arbitrary Python modules are trusted local code: use `--safe-validate` before
importing validation for unfamiliar scenarios, and review the module before
running it. Sealed mode blocks untrusted module imports unless explicitly
allowed. Users must validate the plugin's physics, inputs, and rights to use
its data. This acceleration interface does not supply atmospheric density,
winds, heating, or reentry diagnostics; those need separate model interfaces.

## Dynamics And Timing

The simulator section defines run duration, step size, and dynamics models:

```yaml
simulator:
  duration_s: 600.0
  dt_s: 1.0
  resource_profile: config
  acceleration:
    mode: "off"
    warmup: false
  frames:
    model: "simple_gmst"
  dynamics:
    orbit:
      model: "two_body"
      j2: false
      drag: false
    attitude:
      enabled: true
      attitude_substep_s: 0.1
```

With `duration_s`, choose a positive integer multiple of `dt_s`. Alternatively,
supply `initial_jd_utc` and `end_jd_utc` to stop at the specified UTC Julian
date. The engine retains the nominal cadence and shortens the last interval
when needed. A stop on the grid produces one final sample. Substeps must divide
the main time step cleanly. When attitude dynamics are enabled,
`attitude_substep_s` must be no larger than `orbit_substep_s`.

`resource_profile` is optional and defaults to config behavior. Set it to
`laptop-safe`, `standard`, `aggressive`, or `off` to select the runtime resource
profile from the scenario file. Quote `"off"` so YAML reads it as a string.

`acceleration.mode` is optional and defaults to `off`. Set it to `auto` to use
available optional numeric acceleration for supported kernels, or `numba` to
request the Numba backend explicitly. Unsupported dynamics combinations fall
back to the standard Python path. Set `acceleration.warmup: true` to compile
supported kernels before the run starts.

`simulator.dynamics.orbit.numeric_backend` defaults to `rust`.
Select `python` explicitly for reference execution. The required `oel_rust_orbit` wheel for
Earth-centered two-body ONP special propagation with RK4, RKF78 (`rkf78`/`adaptive`), or DOPRI5,
or ideal rotating barycentric CR3BP (`model: cr3bp`, requiring wheel 0.6.0
or newer). CR3BP state and reference/STM integration use native equations
and the existing configured Earth–Moon system and physical units.
J2/J3/J4 and supported normalized spherical harmonics, drag, SRP, and Sun/Moon
gravity use native Rust force evaluation. Passive Earth ONP can also select
[`third_body_planets: all`](earth-planetary-gravity.md) or a list of systems
with matching DE440s data. See [precision forces](orbit-precision-forces.md)
for other native combinations. User-supplied Python force models use a callback
at every Rust integration stage. Synchronized two-object forces and coupled
orbit/attitude stepping also use Python stage callbacks. Validation rejects an
unavailable wheel, an older wheel without CR3BP when requested, or an unsupported
propagation family. The Python runtime still
prepares frames, atmosphere, ephemerides, controllers, events, and outputs.
Rust selection is experimental and does not imply a whole-run speed improvement.

`simulator.frames` is the scenario-level frame policy for Earth-fixed
transforms used by ONP force models, ground-station geometry, ground tracks,
and frame provenance. The default `model: simple_gmst` is the legacy simple
GMST/Earth-rotation path. For HPOP/MATLAB-style parity studies with local EOP
data, use:

```yaml
simulator:
  frames:
    model: iau76_80_eop
    eop_path: validation/High Precision Orbit Propagator_4-2/High Precision Orbit Propagator_4.2.2/EOP-All.txt
```

Manual `dut1_s`, `xp_arcsec`, `yp_arcsec`, `dat_s`, `ddpsi_rad`, and
`ddeps_rad` values can be supplied instead of an EOP file for deterministic
fixtures; any EOP-backed or manual EOP frame setting requires
`simulator.initial_jd_utc`.

EOP-All files also supply the equinox nutation corrections dPsi and dEps
(arcseconds, columns following LOD). These are interpolated with the other
EOP values and applied by both Python and Rust frame paths. Explicit
`ddpsi_rad` and `ddeps_rad` are additive offsets when a file is supplied.
Frame metadata records the effective corrections at its sample epoch.

For SRP studies requiring an oblate Earth limb, set
`simulator.environment.srp_shadow_model: conical_ellipsoid`. This uses the
WGS84 flattening and the configured Earth frame to find the limb in the
observer/centre/Sun plane, followed by the finite-disc overlap approximation.
The existing `conical` option retains its spherical Earth geometry. The Rust
force plan supports the ellipsoid option; older fused kernels use the Python
plugin fallback rather than approximating it with a sphere.

EOP requests must fall within the configured table coverage. The default
`eop_extrapolation: error` rejects stale or future requests; endpoint holding
requires an explicit `eop_extrapolation: hold`. The `iau76_80_eop` path uses
the complete bundled IAU-80 nutation series rather than the former four-term
approximation.

The legacy per-force settings `drag_frame_model`, `drag_eop_path`, and
`spherical_harmonics.frame_model/eop_path` remain accepted and override the
scenario-level default for that subsystem. Payload and review output record the
resolved model, EOP path, and time-scale assumptions in `frame_provenance`.

Public OGP supports `simulator.execution.ogp_parallelism` with `enabled: true`
and a nonnegative `workers` count when OGP objects select
`general.numeric_backend: rust`. It prepares bounded native OGP history rows
inside one scenario; ONP stepping and owner-side lifecycle handling stay serial.
See [Parallel OGP](ogp-parallelism.md) for the optional source build, example,
resource limits and actual-worker evidence. Campaign execution is available in
the v1 local edition. Hosted OEL and the OEL Manifold use separate private
orchestration surfaces.

The local edition can plan deterministic within-scenario ONP object workers
automatically.

```yaml
simulator:
  resource_profile: "off"
  execution:
    policy: auto
    object_parallelism:
      enabled: auto
      max_workers: 12
      reserve_workers: 1
      min_objects: 3
```

Execution policies are:

- `serial`: always use parent-process object stepping.
- `parallel`: require the requested parallel backend (processes by default) and fail clearly when the scenario or
  resource profile is incompatible.
- `auto`: select serial or process workers from active-object count, estimated
  object-step cost, planned step count/startup amortization, available CPUs,
  worker caps, resource profile, dynamic membership, OGP mixing, bridges, and
  runtime-state serializability.
- `configured`: backward-compatible behavior for the legacy
  `enabled/backend/workers` fields.

`enabled: auto` is shorthand for `policy: auto`. `workers` requests a worker
count, while `max_workers` caps planner selection. The selected backend,
reason, estimated work score, and deterministic object-to-worker allocation are
recorded under `summary.runtime_profile.executor.planner` and printed in the
completion summary.

The process backend pins each object to a persistent local subprocess while the
main simulator remains the timeline orchestrator. A worker may own multiple
objects. Each worker receives one immutable start-of-step world snapshot, and
knowledge synchronization remains centralized for deterministic observer
ordering. Current automatic eligibility covers fixed-membership ONP scenarios.
Dynamic deployment, mixed OGP/ONP propagation, external object bridges, and
runtime-attached external intent providers select serial execution in `auto`
mode and are rejected by `parallel` mode.
This backend is single-node; distribute independent scenarios or trials, not
individual object steps, across cluster nodes.

Automatic selection records both the per-step `estimated_work_score` and the
duration-aware `estimated_run_work_score`. This prevents short, otherwise
expensive-looking runs from paying process startup costs that cannot be
amortized. A forced `parallel` policy remains available for backend validation
and explicit benchmarking. Programmatic API launches apply the same native
math thread limits to spawned object workers as the CLI; explicit user thread
settings are preserved.

The v1 local edition also supports explicitly selected threads for complete ONP
object steps. Threads use private object state and the same maintained stepping
functions as process workers:

```yaml
simulator:
  resource_profile: standard
  execution:
    policy: parallel
    object_parallelism:
      backend: thread_pool
      thread_scope: object_step
      workers: 2
      min_objects: 2
```

The complete object-step scope supports both Rust and Python reference dynamics;
it does not require a native wheel. Attitude, control, sensing, estimation and
flight software remain part of their ordinary object-step lifecycle. Each
thread receives an independent engine snapshot and independent copies of step
inputs; the timeline owner applies ordered results and performs scenario-wide
processing. The thread contract accepts exact maintained component identities.
Custom components and callbacks require an implementation-level
`OEL_THREAD_SAFE = True` declaration, independent object state, and
process-serializable inputs/results. An instance field or scenario string is
not a thread-safety declaration. Subclasses must declare their own opt-in;
they do not inherit admission from a base implementation. Live FSW input
publishers and process-global ephemeris providers remain owner/process-only.
The contract is checked again before each
threaded step to catch runtime replacement of a component.

Python 3.11 callbacks continue to share the interpreter's GIL. Callback-free
native kernels that release the GIL can compute concurrently; moving ordinary
Python code to threads does not promise a speedup. Native crashes affect the
whole simulation process. Running threads cannot be forcibly killed, so use
process workers when hard termination or dependency isolation is required.
Unrecognized extensions are rejected by `parallel` or cause the existing
configured serial fallback. Existing process restrictions on deployment,
bridges, mixed OGP and coordinated interactions remain applicable.

The default `thread_scope: auto` chooses the native-history optimization when
all objects qualify and its binding is available, otherwise complete object
steps. This is a scope choice within an explicitly selected thread backend;
execution `policy: auto` remains unavailable for threads until its crossover
is qualified. The planner records `parallel_scope: object_step` or
`parallel_scope: native_history_preparation`.

For passive two-body/J2 ONP studies, select the narrow native-history scope
explicitly to require that optimization:

```yaml
simulator:
  resource_profile: "off"
  execution:
    policy: parallel
    object_parallelism:
      backend: thread_pool
      thread_scope: native_history
      workers: 4
      min_objects: 2
  dynamics:
    orbit:
      numeric_backend: rust
      integrator: rk4
      j2: true
    attitude:
      enabled: false
```

In the `native_history` scope every active object must be an independent `trajectory_only` satellite using
ECI RK4 with two-body gravity and optional built-in J2. Controllers, flight
software, sensing/estimation, mission callbacks, resources, geometry callbacks,
other forces, coupled interactions, bridges, OGP, and dynamic deployment are
outside this optimization's envelope. The native wheel must advertise
`PASSIVE_HISTORY_GIL_RELEASED`; validation rejects older bindings. `parallel`
rejects unavailable resources or incompatible objects; `configured` can retain
the ordinary serial fallback and records its reason. Thread selection with
`auto` is deferred until its scenario-level crossover is qualified.

Only copied native propagation inputs go to threads, in groups bounded by the
selected worker count. Compatible objects share one unchanged substep schedule.
Each history retains the existing limits of 256 samples and 4096 internal
steps. The timeline owner consumes rows and runs callbacks, events, knowledge
updates, and output processing in ordinary object/sample order. State, force,
gravity, and cadence changes invalidate prepared rows. Numerical failures in
future rows return to ordinary current-step propagation so earlier termination
boundaries remain visible. The planner records
`parallel_scope: native_history_preparation`. Existing resource profiles and
inherited object-worker budgets also cap threads, preventing nested campaigns
from creating an unbudgeted pool.

For independent local Monte Carlo or sensitivity runs, select the campaign
transport separately from within-scenario object stepping:

```yaml
analysis:
  execution:
    parallel_enabled: true
    parallel_workers: 2
    parallel_backend: thread_pool
```

Keep the existing analysis study definition and use a resource profile that
permits parallel execution. Config queues use `execution.backend: thread_pool`;
controller benchmark and optimization suites use `parallel_backend: thread_pool`.
The default transport remains `process_pool`. Scale queue/campaign commands
expose their explicit thread transport through `--backend thread_pool`.

Campaign threads require independent supported scenarios with per-run plots
and animations disabled. They reject SPICE, unrecognized extension pointers,
live callbacks and nested process pools before simulation work. Runtime
admission also checks the constructed component graph. Owner-side progress,
checkpoint/resume, ordered aggregation and physics-input identity checks keep
their existing contracts. Cancellation is cooperative: queued tasks can be
cancelled, while running threads must reach a cancellation check or finish.
Hierarchical budgets cap campaign and inner object workers together.

When a Monte Carlo, sensitivity, config-queue, or controller-benchmark
campaign is itself parallel, OEL applies one hierarchical worker budget to
both layers. One slot is reserved for the campaign parent. Independent
campaign runs receive slots first because they do not synchronize at every
timestep; remaining slots are divided evenly into per-run object-worker caps.
For example, a 24-CPU allocation with one reserved parent slot and four active
runs selects four campaign workers and at most four object workers per run,
using at most 20 of the 23 worker slots. If there are 20 ready independent
runs, the planner selects 20 campaign workers and keeps child object stepping
serial. A forced child `policy: parallel` reduces campaign concurrency enough
to provide at least two object workers per active run or fails clearly when the
global budget cannot satisfy that contract.

Campaign output records `hierarchical_execution` with the total process
budget, campaign workers, per-run object cap, forced-inner status, and planner
reason. Each child run also records its inherited hierarchy under
`summary.runtime_profile.executor.planner.hierarchical_budget`. Resource
profiles constrain the shared budget once rather than independently multiplying
the same cap at both layers.

Campaign executors keep at most twice the selected worker count in flight, so
large Monte Carlo, sensitivity, config-queue, controller-benchmark, and
optimization campaigns do not retain one future plus a complete task payload
for every queued run. Live progress transport is created only when a progress
consumer is present and is not a prerequisite for parallel physics execution;
if progress transport is unavailable, final artifacts remain the authoritative
evidence. Scale Monte Carlo and sensitivity workers also reuse their parsed
planner config within each persistent worker process.

Controller timing is configured independently:

```yaml
simulator:
  execution:
    controller:
      orbit_budget_ms: 2.0
      attitude_budget_ms: 2.0
      deadline_policy: record  # record, zero_command, or error
```

The configured values are passed to controllers. Deadline misses are recorded
in command diagnostics and can deterministically zero the command or fail the
run. Full controller-debug histories are opt-in with
`outputs.stats.controller_debug: true`.

### Atmospheric Passes And Re-Entry

To record heating during ascent, entry or an atmospheric pass, select vehicles
under the optional phase-independent diagnostic:

```yaml
simulator:
  dynamics:
    aerodynamic_heating:
      enabled: true
      object_ids: [rocket]
```

Omitting `object_ids` selects all enabled vehicles. The run payload includes
`aerodynamic_heating_by_object`. Set `outputs.stats.save_history_npz: true`
to retain its time series with compact output.
See [aerodynamic heating](models/environment-perturbations.md#aerodynamic-heating)
for units, physical inputs and model limits.

Atmospheric passes and re-entry diagnostics live under
`simulator.dynamics.reentry`. Enabled re-entry diagnostics require
`simulator.dynamics.orbit.drag: true`, so reported atmospheric loads and heating
always accompany a trajectory propagated with drag. Re-entry tracking is active
while a selected object is below `begin_altitude_km`; summaries still record whether the object
ever entered, episode count, latest exit time, and cumulative heat load. That
means a vehicle can dip below the threshold for an aero-assisted pass, burn back
above it, and no longer be considered currently in re-entry.

The metric history records density, relative atmospheric speed, dynamic
pressure, drag deceleration, lift acceleration, lift-to-drag ratio, g-load,
Sutton-Graves heat rate, and integrated heat load.

```yaml
simulator:
  dynamics:
    orbit:
      drag: true
    reentry:
      enabled: true
      begin_altitude_km: 300.0
      object_ids: ["chaser"]
      atmosphere_model: "ussa1976"
      termination:
        enabled: true
        max_g_load: 8.0
        max_dynamic_pressure_pa: 50000.0
        max_heat_rate_w_m2: 1000000.0
        max_heat_load_j_m2: 50000000.0
        by_object:
          launch_vehicle:
            enabled: false
          chaser:
            max_g_load: 12.0
  environment:
    atmosphere_model: "ussa1976"
```

When orbit drag or lift is enabled, `simulator.environment.atmosphere_model`
or an explicit `density_kg_m3` is required; no orbital atmosphere is selected
implicitly. Re-entry diagnostics use that same atmospheric source. The legacy
`simulator.dynamics.reentry.atmosphere_model` field is accepted only when it
matches the environment model. Supported deterministic local models include
`exponential`, `ussa1976`, `msis86`, `nrlmsise00`, `jacchia70`,
`jb2006`, `jb2008`, and `harris_priester`. `msis86` and `nrlmsise00` are
source-local backends copied from MATLAB HPOP and can run without external files
by setting `f107`, `f107a`, and `ap` in the atmosphere environment. `msis86`
also accepts model-specific `msis86_f107`, `msis86_f107a`, `msis86_ap`,
`msis86_ap_a`, and optional HPOP-style `msis86_sw_path` inputs. NRLMSISE-00
accepts `nrlmsise00_sw_path` and can read its three-hour Ap history from the
table. Both backends require finite positive solar flux and finite
nonnegative Ap values. See [weather input preparation](data-acquisition.md#environmental-inputs)
for dataset coverage and model-specific row requirements. `jacchia70` can
similarly run without external files by setting `jacchia70_f10`,
`jacchia70_f10b`, and `jacchia70_ap`. `jb2006` and
`jb2008` use local Jacchia-Bowman backends with local HPOP-style space-weather
table inputs. `harris_priester` uses the HPOP Harris-Priester coefficient table
copied into OEL source and supports MC variation through `simulator.environment`,
for example `harris_priester_f107`/`solar_flux_f107` and `harris_priester_n`.

Set each vehicle's re-entry nose geometry on its object specs with
`nose_radius_m` or `reentry_nose_radius_m`. Leave `object_ids` empty to track all
active satellites, or use `"*"`/`"all"` for explicit all-satellite tracking. Add
plot preset `reentry` or figure IDs `reentry_summary`, `reentry_aero`, and
`reentry_thermal` to render the re-entry plot suite. Use preset `aero_assist` or
figure ID `atmospheric_pass` when the run is about a recoverable atmospheric
pass rather than terminal disposal. Optional `termination` limits can stop the
run when the tracked object enters re-entry, drops below `min_altitude_km`,
exceeds dynamic pressure, drag deceleration, g-load, heat rate, or integrated
heat load thresholds. Scenario-level re-entry termination values are defaults;
`termination.by_object.<object_id>` can disable termination for a vehicle or
override individual limits while preserving the rest of the defaults.

Earth-impact termination is also object-aware:

```yaml
simulator:
  termination:
    earth_impact_enabled: true
    earth_radius_km: 6378.137
    by_object:
      launch_vehicle:
        earth_impact_enabled: false
      payload:
        earth_impact_enabled: true
```

This lets a launch vehicle, disposed stage, or atmospheric test article coexist
with satellites whose mission should continue.

### Rocket touchdown classification

An enabled Earth-centered rocket can opt into touchdown classification under
its existing per-object termination policy:

```yaml
simulator:
  termination:
    by_object:
      booster:
        touchdown:
          max_normal_energy_j: 2500.0
          surface_altitude_m: 20.0
          contact_height_m: 2.0
          max_lateral_speed_m_s: 1.0
          max_tilt_deg: 5.0
          max_angular_rate_deg_s: 3.0
```

`max_normal_energy_j` is required. Each optional maximum adds an independent
check and equality passes. The energy is half the current mass times the
squared normal closing speed relative to the Earth-fixed surface. Tilt is
measured from the surface normal to the rocket's nominal body thrust axis.
Angular rate is the magnitude of the body's inertial angular rate.

The effective contact altitude is `surface_altitude_m + contact_height_m`,
both defaulting to zero. These are heights above WGS84 by default. A spherical
impact override uses the configured radius instead. Choose contact height to
represent the reference point's height when the gear first touches. This is
a constant altitude surface with a fixed clearance, so it does not model a
pad footprint, individual gear geometry, or tilt-dependent clearance. Start
at or above the configured contact altitude.

The rocket integrator refines a descending crossing bracketed by step
endpoints. Choose a timestep small enough to resolve the descent. The run
ends at contact with `rocket_landing` if all limits pass or `rocket_crash` if
any fail. `master_run_summary.json` includes a `rocket_touchdown` record with
the pre-contact state, measured values, and individual limit results. The
review store exposes a `rocket_touchdown` event. This classification ends at
first contact, before any gear loads, rebound, or tip-over could occur.

The same limits can be passed as `RocketTouchdownLimits` in
`RocketSimConfig.touchdown` for `RocketAscentSimulator.run(state0=...)`.

### Deployable rocket landing gear

The [synthetic drop example](../examples/configs/public_rocket_landing_gear.yaml)
starts with four deployed legs and records both touchdown and settling.

```bash
config=examples/configs/public_rocket_landing_gear.yaml
python run_simulation.py --config "$config" --safe-validate
python run_simulation.py --config "$config" --validate-only
python run_simulation.py --config "$config"
```

Set `objects.<id>.specs.landing_gear` to use footpads and body points for
contact. Give the rocket a per-object touchdown policy with
`contact_height_m: 0` and use dynamic attitude. The policy still sets the
surface altitude and the vehicle's first-contact energy and motion limits.

Each entry in `legs` defines one actuator. This example shows one entry.
A stable landing requires at least three loaded feet surrounding the
projected center of mass.

```yaml
landing_gear:
  body_contact_points_m: [[-0.5, -1.0, -1.0], [-0.5, 1.0, 1.0]]
  max_step_s: 0.01
  settle_time_s: 0.5
  settle_speed_m_s: 0.05
  settle_rate_deg_s: 0.5
  legs:
    - id: leg_1
      mount_body_m: [0.0, -1.0, -1.0]
      stowed_offset_m: [-0.1, 0.0, 0.0]
      deployed_offset_m: [-2.5, -1.0, -1.0]
      travel_time_s: 0.4
      initially_deployed: false
      retractable: false
      stiffness_n_m: 8000000
      damping_n_s_m: 1000000
      max_stroke_m: 0.7
      friction_coefficient: 0.35
  commands:
    - {time_s: 0.05, leg_id: leg_1, action: deploy}
```

Mounts and body contact points are relative to the rocket center of mass.
Footpad offsets are relative to each mount in the same body axes. The foot
travels in a straight line between the two offsets. Gear remains with the
rocket object across staging. Include gear mass and inertia in the vehicle
properties. Motion of the legs affects footpad velocity and leaves the
vehicle's mass distribution and aerodynamics fixed.

For commands from code, return a tuple of `LandingGearCommand(leg_id,
"deploy")` or `LandingGearCommand(leg_id, "stow")` in
`GuidanceCommand.landing_gear_commands`, or as `landing_gear_commands`
from the rocket's `mission_execution` module. Live commands take precedence
over scheduled commands for the same leg at the same time. Requests persist
until changed. Read `RocketState.landing_legs` for achieved extension,
`stowed`, `deploying`, `down_locked`, or `stowing`, and the last lock or
rejection time. A stow request after touchdown is rejected. The rocket command
path is independent of the satellite flight software actuator bus.

The engine brackets a first contact and records the point ID, lock status,
and Earth-fixed footpad velocity, including body rotation and leg motion.
The first-contact energy and lateral limits still use the center-of-mass
velocity projected onto the local surface. A body strike or contact by an
unlocked leg is a crash. After accepted contact, locked feet exert a
compression spring force and damping along the normal, and sliding friction
opposes tangential motion. The force acts at the footpad and can rotate the
rocket. The integrator uses contact substeps bounded by `max_step_s` and
shortens them for stiff or heavily damped contact. Friction transitions
linearly near zero speed over `friction_transition_speed_m_s`, default
0.01 m/s.

The run ends in `rocket_landing` after the support and surface-relative
motion criteria hold for the specified dwell. Body strike or exceeded stroke
ends the run in `rocket_crash`. If the simulation horizon expires before
either, the gear record has no terminal event. The summary field
`rocket_landing_gear_by_object` records first contact, the first observed
rebound if one occurred, the terminal result, and final and peak per-leg loads
and compression. Query `events` for `rocket_touchdown`, `rocket_rebound`,
`rocket_landing`, or `rocket_crash`.

This model uses rigid bodies, point contacts, smooth reference surfaces and
an equivalent normal spring and damper. Choose body points to represent
possible hull strikes, including tip-over. Use step refinement and hardware
data before treating the calculated loads as representative of a vehicle.

### Cooperative docking

`simulator.docking` advances an explicitly configured probe and receiver
together through rigid-body contact, compliant soft capture, and optional
hard mate. Use the [docking model guide](models/docking.md) for the configuration
contract, four runnable examples, and review queries.

### Elastic spherical collisions

`simulator.collisions` enables an idealized, frictionless collision response for
exactly two enabled `trajectory_only` satellites propagated by Earth-centered
ONP. Specify each sphere radius in meters; the response uses the satellites'
current `specs.mass_kg` values and restitution 1.0:

```yaml
objects:
  a:
    kind: satellite
    runtime_profile: trajectory_only
    specs: {mass_kg: 100.0}
    initial_state:
      position_eci_km: [7000.0, 0.0, 0.0]
      velocity_eci_km_s: [0.01, 7.5, 0.0]
  b:
    kind: satellite
    runtime_profile: trajectory_only
    specs: {mass_kg: 200.0}
    initial_state:
      position_eci_km: [7000.01, 0.0, 0.0]
      velocity_eci_km_s: [-0.01, 7.5, 0.0]
simulator:
  duration_s: 1.0
  dt_s: 1.0
  dynamics:
    attitude: {enabled: false}
  collisions:
    enabled: true
    radii_m: {a: 2.0, b: 2.0}
outputs:
  output_dir: outputs/elastic_spheres
  plots: {enabled: false}
  review: {enabled: true, detail: standard}
```

The engine searches the swept relative path within each step, propagates both
objects to first contact with the configured dynamics, applies a center-line
elastic impulse, then propagates the remainder. `collision_events` in the full
run payload contains contact time, ECI positions, normal, closing speed, and
pre/post ECI velocities. The review `events` table records each impact as
`spherical_collision`. A collision does not count as propulsion delta-v.
This first slice requires serial execution and attitude disabled; validation
rejects OGP, controllers/flight software, force plugins, bridges, reference
orbits, and spacecraft resources. It does not model spin, friction, deformation,
fragmentation, or damage. Use sufficiently short propagation substeps for curved
close approaches and verify convergence of contact time and post-impact state.

SRP uses OEL's default solar radiation pressure at 1 AU unless a scenario needs
to match a specific reference source. Set `simulator.environment.srp_pressure_n_m2`
directly, or set `simulator.environment.solar_irradiance_w_m2` and OEL will
divide by the speed of light. Source-matched validation cases should specify
one of these fields explicitly instead of relying on the general default.

Vehicle aerodynamics use a shared object-level vocabulary under `specs.aero`.
Satellites use `simulator.dynamics.orbit.drag` and rockets use
`simulator.dynamics.rocket.aero_model_enabled` to enable aerodynamic forces.
Both accept a [coefficient table](models/entry-aero.md). Reserve
`simulator.dynamics.rocket.aero` for legacy rocket coefficient refinements.
Use `simulator.dynamics.reentry` for diagnostics and termination limits. The same area, drag, lift, nose-radius,
reference-length, and center-of-pressure terms are used by satellite
re-entry/aero-assist diagnostics and rocket ascent aero. Older flat satellite
aliases such as `specs.cd`, `specs.drag_area_m2`, `specs.cl`, and
`specs.nose_radius_m` still work and take precedence over same-named nested
`specs.aero` values when both are present.

Satellites can use first-pass atmospheric steering when `orbit.drag` is enabled
by setting object aero specs:

```yaml
objects:
  chaser:
    specs:
      aero:
        drag_area_m2: 2.0
        cd: 2.2
        cl: 0.2
        lift_area_m2: 2.0
        lift_axis_body: [0.0, 0.0, 1.0]
        nose_radius_m: 0.5
        reference_length_m: 1.0
        cp_offset_body_m: [0.0, 0.0, 0.0]
```

For attitude-dependent drag/SRP area without running a full mesh force model,
generate a local geometry profile from a body-frame STL mesh and reference the
resulting JSON in satellite specs:

```bash
.venv/bin/python tools/build_geometry_profile.py spacecraft_bus.stl \
  --output assets/geometry/spacecraft_area_profile.json \
  --samples 642 \
  --summary
```

```yaml
objects:
  chaser:
    specs:
      geometry:
        profile_path: assets/geometry/spacecraft_area_profile.json
      cr: 1.2
      aero:
        cd: 2.2
```

The profile stores body-frame incoming directions, projected area, and
projected-area-weighted center of pressure. During propagation, OEL uses the
current attitude to look up `drag_area_m2` and `srp_area_m2` for the existing
drag/SRP models, and disturbance torques use the same profile center of
pressure when drag/SRP torque is enabled. The first implementation is a local,
offline STL facet projection: it does not ray-trace self-shadowing, articulating
solar arrays, material coefficients, or full mesh-level force distribution.

Geometry profiles can also support attitude-aware drag calibration in the
dynamics orbit-determination workflow. `sim.observations fit-orbit` accepts
`--estimate state,cd_scale` with `--drag`, object `--mass-kg`, baseline `--cd`,
`--geometry-profile-path`, and an attitude source. Use
`--attitude-source observed-history` when observation rows include
`attitude_quat_bn`; use `--attitude-source modeled-inline --attitude-mode
sun_track` when the spacecraft attitude should be generated from OEL's mission
attitude stack during each OD candidate propagation. The fitted Cd is
conditional on those attitude, geometry, atmosphere, and mass assumptions.

Rocket objects can use the same object-level block for the common geometry and
baseline drag terms:

```yaml
objects:
  launch_vehicle:
    kind: "rocket"
    specs:
      aero:
        reference_area_m2: 10.0
        reference_length_m: 30.0
        cp_offset_body_m: [-2.5, 0.0, 0.0]
        cd: 0.20
```

`lift_axis_body` is mapped through the current attitude and projected
perpendicular to atmosphere-relative velocity before applying lift. This supports
aero-assisted passes, such as dipping into the atmosphere for plane-change
authority and then burning back up.

The v2 physical runtime accepts modeled aerodynamic-effector commands. Ordinary
satellite scenarios select a complete stack rather than separate orbit and
attitude controllers:

```yaml
flight_software:
  stack: fsw.orbit_reference
  hardware_profile: hardware.ideal_wrench.v1
  params:
    translation_mode: stationkeeping
    max_acceleration_m_s2: 0.02
```

See `configs/aero_assisted_plane_change_demo.yaml` for the checked-in physical
atmospheric-pass example. Its v2 reference stack is Experimental; the prior
separate timed-raise/lift-axis component composition is no longer a released
satellite runtime path.

If a satellite is burning during re-entry, the burn affects the propagated
position and velocity through the normal dynamics path before re-entry metrics
are sampled. The reported `drag_decel_m_s2` and `g_load` are aerodynamic
drag-load estimates only; they do not include commanded thrust acceleration,
plume heating, ablation, or higher-fidelity aero than the configured drag/lift
coefficients and attitude-coupled lift axis.

### Spherical Harmonics

Public scenarios can use inline spherical-harmonic terms directly:

```yaml
simulator:
  dynamics:
    orbit:
      spherical_harmonics:
        enabled: true
        degree: 2
        order: 0
        terms:
          - n: 2
            m: 0
            c_nm: -4.841693259705e-04
            s_nm: 0.0
            normalized: true
```

For inline terms, `spherical_harmonics.normalized` sets the default for
coefficients that omit their own `normalized` flag. An explicit term flag takes
precedence. With both flags omitted, inline coefficients are unnormalized.

The `hpop_ggm03` source expects an explicit coefficient file path in public
distributions:

```yaml
simulator:
  dynamics:
    orbit:
      spherical_harmonics:
        enabled: true
        degree: 8
        order: 8
        source: "hpop_ggm03"
        coeff_path: "/path/to/GGM03C.txt"
```

ICGEM `.gfc` coefficient files use the same explicit degree/order truncation.
OEL reads the file's `radius` and `earth_gravity_constant` headers and applies
them to the harmonic perturbation; an explicit `reference_radius_km` remains an
intentional radius override:

```yaml
simulator:
  dynamics:
    orbit:
      spherical_harmonics:
        enabled: true
        degree: 8
        order: 8
        source: "icgem"
        coeff_path: "/path/to/gravity-model.gfc"
```

`source: "egm96"` uses an explicit `.gfc` path when supplied. Without one,
OEL downloads the pinned EGM96 model into its managed cache and verifies its
size and SHA-256 digest before use; set `allow_download: false` to require an
already verified cached copy. Inline terms infer degree and order when those
fields are omitted. File-backed fields always require `degree >= 2`, and an
enabled block containing only degree/order is rejected because it does not
identify any coefficients. Configure lightweight zonals with
`simulator.dynamics.orbit.j2`, `simulator.dynamics.orbit.j3`, and
`simulator.dynamics.orbit.j4`, not inside the spherical-harmonics block.

The private validation tree may contain HPOP reference data, but those files are
not bundled with the public core.

## Rocket Orbital-Delivery Accuracy

Use `analysis.orbital_delivery` for a deterministic Earth-orbit insertion
check. The [public example](../examples/configs/public_orbital_delivery.yaml)
scores a payload released from the public launch simulation. Run these
commands from the repository root.

```bash
python run_simulation.py --config examples/configs/public_orbital_delivery.yaml --validate-only
python run_simulation.py --config examples/configs/public_orbital_delivery.yaml
```

Read `orbital_delivery` in
`outputs/public_orbital_delivery/master_run_summary.json`. The demonstration
uses illustrative limits. The payload meets the position tolerance and
exceeds the velocity tolerance. These are simulated errors for this scenario.

```yaml
analysis:
  orbital_delivery:
    enabled: true
    deployed_object_id: payload
    target:
      frame: coes
      anomaly_policy: match_actual
      coes: {a_km: 6728.137, ecc: 0.0, inc_deg: 28.5, raan_deg: 190.0, argp_deg: 0.0}
    feasibility:
      max_position_error_km: 50.0
      max_velocity_error_m_s: 100.0
```

The scorer uses the first finite six-component truth sample, including any
separation velocity. An initially active satellite is scored at initialization.
Leave the separate top-level `analysis.enabled` campaign switch off for a
single run. The public scorer supports three target formats.

- `eci` takes `target.state` as three positions in km followed by three
  velocities in km/s in Earth-centered inertial coordinates.
- `relative_ric` takes the same units in rotating radial, in-track and
  cross-track coordinates. Set `reference_object_id` beside
  `deployed_object_id` to a different enabled object. OEL evaluates the
  reference at the delivery sample and uses the position and velocity
  convention for the frame rate.
- `coes` takes classical elements for an elliptical orbit. The default
  `configured` policy requires `true_anomaly_deg` or its alias `ta_deg`.
  `match_actual` uses the achieved true anomaly for an eccentric target.
  If the payload orbit is circular, that anomaly is undefined and the
  eccentric target goes unscored. Use `configured` to specify a phase.
  For a circular target, the projected payload direction sets phase.

`deployed` records whether a finite payload state exists. When `scored` is
false, check `failure_reasons` for missing reference data, an undefined
phase, or a state outside the supported elliptical orbit model. A scored
result includes ECI and target-relative RIC residuals, orbital element
differences and `feasibility_checks`. Each requested upper limit is inclusive.
With no limits, a successful score alone gives `feasible: true`.

Additional limits are `max_abs_a_error_km`, `max_abs_ecc_error`,
`max_abs_inc_error_deg`, `max_abs_raan_error_deg` and
`max_correction_dv_m_s`. An equatorial orbit has no unique ascending node,
so a requested RAAN check fails with a null measurement. Undefined angular
differences are null. The scorer treats eccentricity up to 1e-10 as
circular, matching the orbital element conversion. The correction
estimate is the instantaneous inertial velocity difference in m/s. It
does not account for correcting position or planning a rendezvous.

## Mission Recovery Analysis

Mission recovery is an optional single-run analysis that compares an object's
assessment-state orbit against its initial orbit and estimates the delta-v,
propellant, and time needed to reconstitute the original orbit. It is intended
for simulator-backed questions such as "after this burn, how hard is it to get
back?" rather than for replacing the deterministic propagation itself.

Use `goal: orbit_shape` to estimate restoring the original orbit shape, or
`goal: orbit_slot` to search same-apsis phasing opportunities that recover the
original slot within the configured tolerance. These are the supported YAML
terms; do not use `shaper` or `slot` aliases. To use the Orbit Transfer Planner
as a general orbit-change tool, provide `target_orbit` or `desired_orbit`;
omitted target fields default to the object's initial orbit.

```yaml
analysis:
  mission_recovery:
    enabled: true
    object_id: "target"
    goal: "orbit_shape"  # or "orbit_slot"
    assessment_time_s: "final"
    target_orbit:
      coes:
        a_km: 6878.137
        ecc: 0.0
        inc_deg: 45.0
        raan_deg: 0.0
        argp_deg: 0.0
        true_anomaly_deg: 0.0
    slot_tolerance_deg: 1.0
    max_phasing_orbits: 5000
    planner:
      enabled: true
      sources: [analytic_reconstitution, orbit_transfer]
      modes: [min_delta_v, min_time, constrained]
      max_recovery_time_s: 86400.0
      max_recovery_delta_v_m_s: 25.0
      candidate_count: 12
      simulate_candidates: true
      orbit_transfer:
        enabled: true
        departure_samples: 9
        time_of_flight_samples: 12
        min_time_of_flight_s: 300.0
        max_time_of_flight_s: 86400.0
        short_way: true
        long_way: false
        target_anomaly_samples: 24
        impulse_epsilon_m_s: 0.01
    propulsion:
      spacecraft_mass_kg: 100.0
      isp_s: 220.0
      max_thrust_n: 20.0  # optional; used to estimate burn duration_s
    element_tolerances:
      a_km: 1.0
      ecc: 0.001
```

Planner `sources` controls where candidates come from.
`analytic_reconstitution` provides the fast, interpretable Original-Orbit
Recovery Estimate: local velocity-match, same-apsis recovery, and slot-phasing
candidates referenced to the object's initial orbit. The legacy source name
`existing` remains a compatibility alias for `analytic_reconstitution`.
`orbit_transfer` enables the Orbit Transfer Planner, a two-body Lambert search over
departure wait time and transfer time. For `goal: orbit_slot`, the planner
targets the propagated reference slot at each sampled arrival time. For
`goal: orbit_shape`, it samples target true anomalies on the desired orbit
shape. The reported minimum delta-v is the best candidate found over the
configured search grid, not a proof of global optimality. Lambert candidates
are classified as `zero_impulse`, `one_impulse_departure`,
`one_impulse_arrival`, or `two_impulse_lambert` after collapsing burn rows at
or below `impulse_epsilon_m_s`.

When `outputs.review.enabled: true`, the run writes
`mission_recovery_summary` and `mission_recovery_elements` tables in
`review/run.sqlite`, plus scalar mission-recovery metrics in `metrics`.
When `planner.enabled: true`, it also writes candidate trade-space rows in
`mission_recovery_candidates`, burn rows in `mission_recovery_burns`, and
expected candidate elements in `mission_recovery_candidate_elements`. Planner
candidates are deterministic two-body estimates for comparing time/fuel trade
options. Orbit Transfer Planner rows include transfer timing, classified
transfer type, Lambert branch, solver residual, and verification residual
metadata. Candidate rows explicitly report `source_family` and `target_basis`
so original-orbit baselines cannot be mistaken for configured-target transfers.
When `target_orbit` is configured and `sources` is omitted, both families run,
but recommendations are selected only from verified/feasible Orbit Transfer
Planner candidates; one analytical baseline is retained when the candidate
limit allows. Without a configured target orbit, analytical reconstitution is
the default source. If a configured-target study explicitly enables only
`analytic_reconstitution`, its recommendation fields remain empty because an
original-orbit baseline is not a transfer to the configured target.
The summary preserves legacy final-vs-initial `element_errors` and also reports
`target_element_errors` plus `within_target_element_tolerances` for the actual
configured destination. If `max_thrust_n` and mass are available, reported candidate burn rows
include an impulsive-equivalent burn duration. Planner rows are not operational
flight plans without separate validation for the requested fidelity and
constraints.

To save a planner trade-space PNG, enable static plots and request the figure
ID:

```yaml
outputs:
  plots:
    enabled: true
    figure_ids: [mission_recovery_trade_space]
```

## Outputs

```yaml
outputs:
  output_dir: "outputs/my_scenario"
  mode: "save"
  stats:
    enabled: true
    save_json: true
    # Enable only when downstream analysis requires the full JSON histories.
    save_full_log: false
    # Optional binary NumPy archive for scalable history analysis.
    save_history_npz: false
  plots:
    enabled: true
    preset: "minimal"
    style: "oel_dark"
    # Other presets: orbit, rendezvous, attitude, estimation, rocket, reentry, debug.
  animations:
    enabled: false
    # Optional override; defaults to outputs.plots.style.
    style: "oel_dark"
  review:
    enabled: true
    detail: "standard"
  resource_limits:
    # Configs may lower this cap; raise it from the caller with
    # --max-history-memory-mb or OEL_MAX_HISTORY_MEMORY_MB.
    max_history_memory_mb: 1024
    checkpoint_enabled: true
    throttle_enabled: true
```

Config-controlled output directories are bounded by the path policy. Relative
paths under the project/output roots work by default; external absolute paths or
directory escapes require explicit trust from the CLI or Python API.

Saved single-run plots and animations use the OEL artifact style by default. Set
`outputs.plots.style` to `oel_dark` for screen/demo artifacts, `oel_light` for
print-friendly report figures, or `matplotlib` to use unbranded Matplotlib
defaults. Saved animations inherit that plot style unless
`outputs.animations.style` is set. Branded artifacts include a public-safe
footer with the OEL version, scenario name, artifact ID, and generation
timestamp.

Set `outputs.review.enabled: true` to write a durable SQLite review store under
`outputs.output_dir/review/`. The initial single-run review store writes
`review/run.sqlite` and `review/schema.json` with normalized metadata, object
state, primary-pair relative state, thrust, ground-access, metric, event, and
artifact tables. See [Review Store Contract](review-store.md) for the current
schema and review CLI/API direction.

Set `outputs.orbital_analysis.enabled: true` to evaluate configured whole-Earth
conical coverage and directed free-space links after a deterministic run. Link
endpoints may select active objects with `tx_object_id`/`rx_object_id` or one
configured ground station with `tx_ground_station_id`/`rx_ground_station_id`.
Each endpoint declares exactly one selector; fixed-site-to-fixed-site links are
not supported. The scenario must declare `simulator.initial_jd_utc`;
directional spacecraft terminals require achieved attitude evidence, while a
ground-station terminal uses its physical local ENU frame. Set
`include_fraction_plot` and `include_margin_plot` to place strict-QA native
figures in the run's ordinary plot inventory. See
[Coverage And Link Scenario Analysis](coverage-link-scenario-analysis.md) for
the public example, complete fields, artifacts, review tables, and claim
boundary.

Use `outputs.orbital_analysis.access_chains` for simultaneous access along
ordered directed links, optionally gated by conical sensor visibility. For
analysis from completed review evidence, use `oel review access-chains`.
See [Access chains](coverage-link-scenario-analysis.md#access-chains).

For routine retained evidence, prefer `save_full_log: false` with the standard
review store enabled. Use `save_full_log: true` when a documented custom
analysis needs histories outside the review schema. To reduce the footprint of
an existing review database, see the content-bound
[evidence capsule workflow](review-store.md#evidence-capsules).

Set `outputs.stats.save_history_npz: true` to write
`master_run_history.npz`, a compressed NumPy archive containing time histories
and an embedded manifest. This is useful for long runs where downstream Python
analysis should avoid parsing `master_run_log.json` history lists.

Before allocating dense in-memory histories, single-run execution estimates the
history arrays required by `duration_s`, `dt_s`, active objects, rocket metrics,
and tracked knowledge pairs. The default caller-controlled cap is 1024 MB. Set
`outputs.resource_limits.max_history_memory_mb` to a smaller scenario-specific
budget, or raise the process budget with `--max-history-memory-mb` /
`OEL_MAX_HISTORY_MEMORY_MB` for intentionally large trusted runs.

For Monte Carlo and validation-style batch runs, `simulator.resource_profile`
controls the resource profile. `laptop-safe` forces one case at a time, disables
plots when the scenario is launched through `run_simulation.py` or the validation
harness, and enables checkpoint/resume. Resource preflight uses the same detailed
history-allocation estimate as the single-run engine, adds any parallel-worker and
plotting overhead, and reports the projected post-start memory headroom. On macOS,
the operating system's pressure-adjusted free percentage is preferred over a raw
free-page count. The laptop-safe advisory and hard headroom floors are 512 MB and
256 MB respectively; critical macOS memory pressure still refuses a start.

Serial campaign iterations do not pause because of their own trailing one-minute
load average. CPU-load throttling remains active for parallel launches, while
memory pressure remains active for both serial and parallel batches. Preflight
prints an explicit action: `proceed`, `advisory`, or `refuse`. When a batch waits,
runtime messages report when it resumes and the accumulated wait duration without
changing the deterministic simulation aggregate.

The legacy
`outputs.resource_limits.resource_profile` field is still accepted for older
configs, but new configs should use `simulator.resource_profile`. Use
Local campaign workflows can estimate requirements before long campaign runs.
Monte Carlo checkpoints are stored under `outputs.output_dir/mc_checkpoints`
and keyed by generated iteration config hashes. Remove that checkpoint directory
when you intentionally want a clean local campaign rerun.
Sensitivity-study checkpoints are stored under
`outputs.output_dir/sensitivity_checkpoints` and use the same generated-config
hash rule. Resource preflight estimates sensitivity run count for
one-at-a-time, LHS, and two-parameter grid studies before launch.

Monte Carlo relative-range time-series plots are written through a bounded
streaming artifact writer. This avoids retaining every run's range history in
campaign memory. The plot follows `save_histograms` / `display_histograms` by
default and can be controlled explicitly:

```yaml
outputs:
  monte_carlo:
    save_relative_range_timeseries: true
    display_relative_range_timeseries: false
    relative_range_max_runs: 200
    relative_range_max_points_per_run: 1000
```

Use `configs/automation_smoke.yaml` for the smallest headless example and
`configs/simulation_template.yaml` for the broader reference template.

## Spacecraft thermal and power resources

Earth-centered ONP satellites and rockets may independently enable `specs.thermal` and `specs.power`. [Rocket thermal models](models/spacecraft-resources.md#earth-rockets) require `specs.thermal.network` for retained vehicle components. Both object types support material-defined nodes and prescribed heater flux. See the [material and heater inputs](models/spacecraft-resources.md#non-ablating-material-nodes-and-prescribed-surface-heating).
See [Spacecraft resources](models/spacecraft-resources.md) for the single-node
heat balance, opt-in conductive thermal network, scheduled electrical loads, bounded battery,
and evidence fields. The [example](../configs/spacecraft_resources_demo.yaml)
includes Earth albedo/IR and eclipse with SRP acceleration disabled. The
[two-node compute burst](../configs/thermal_network_compute_burst.yaml) shows scheduled
payload dissipation and two radiator faces.


## Planetary trajectories

Non-Earth primaries use the separate `simulator.central_body` / `simulator.planetary` contract; see [Planetary ONP](planetary-onp.md). Earth remains the default optimized path.

Use `gravity.model: pds_sha_static` and `atmosphere.model: table` to bring your
own compatible datasets, with matching frames, explicit units and validity
bounds. Mars also offers opt-in `gmm2b_static` gravity and
`mars_reference_table` atmosphere. Non-Earth defaults remain point mass and no
atmosphere.
