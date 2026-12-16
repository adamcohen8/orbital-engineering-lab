# Powered planetary trajectories and cooperative encounters

The local planetary ONP workflow propagates spacecraft in body-centered J2000 coordinates with time-dependent gravity from an ephemeris. A scenario can now give each vehicle a piecewise thrust schedule. A standalone encounter problem can vary those burns and vehicle release states to meet position and velocity tolerances at multiple specified times.

## Run a powered scenario

From the source root, activate the matching OEL environment and build the orbit wheel from this checkout as described in [the native build guide](native-source-build.md).

```sh
python run_simulation.py --config examples/workflows/planetary_encounters/powered_cruise.yaml --validate-only
python run_simulation.py --config examples/workflows/planetary_encounters/powered_cruise.yaml
```

Set `simulator.planetary.propulsion.<object_id>` to a dry mass and an ordered list of burns. `objects.<object_id>.specs.mass_kg` is the total initial mass. Each burn has a start and end in elapsed TAI seconds and one vector in J2000 axes.

| Burn fields | Model |
| --- | --- |
| `thrust_j2000_n`, `isp_s` | Constant force in newtons. Mass decreases at the thrust magnitude divided by specific impulse and standard gravity. The native integrator evaluates thrust, drag and radiation acceleration at the current mass at each stage. |
| `acceleration_j2000_m_s2` | Prescribed acceleration in m/s². This kinematic model leaves mass constant. Use it to study a specified acceleration history. |

Burns use half-open intervals. Coasts can occur anywhere and adjacent burns may meet at one epoch. OEL splits propagation steps at the boundaries. Overlap, exhausted propellant and burns beyond the prepared time span fail validation. The supported combination is translational ONP with point or primary harmonic gravity, ephemeris-driven point-mass third bodies, and compatible planetary forces. Coupled attitude propagation, thermal recoil on the powered vehicle and external harmonic gravity have separate model requirements. Review records retain mass and the propulsion acceleration. The public `sample_planetary_forces` API uses the same force stage.

## Solve and replay a cooperative mission

```sh
problem=examples/workflows/planetary_encounters/independent_handoffs.json
solution=outputs/independent_handoffs/solution.json
python -m sim.pro_trajectory_optimization encounters validate "$problem"
python -m sim.pro_trajectory_optimization encounters solve "$problem" --output "$solution"
python -m sim.pro_trajectory_optimization encounters replay "$problem" "$solution"
```

The `oel.planetary_encounter_problem.v1` JSON embeds an ordinary trusted planetary scenario. Resource paths follow the scenario's normal workspace rules. Each enabled vehicle has a release time and physical center ID. Supply its six-component local `state_km_km_s` when releasing away from the scenario epoch or origin. For an initial primary-centered release, the scenario's initial state is the default. A release state overrides that object's initial state in the encounter workflow. Burns use the common mission clock, including those for vehicles released late.

A vehicle encounter specifies a vehicle, cooperative partner, elapsed time, position tolerance in km and full relative velocity tolerance in km/s. An optional six-component target offset allows stand-off or formation conditions. A planetary flyby can target distance from the center, speed relative to the body, and radial speed at the event epoch. To constrain an apsis, specify both distance and zero radial speed and inspect the surrounding trajectory. A required distance at one time supplies no continuous clearance guarantee. Set `handoff_center_id` to export the participating spacecraft in a common local encounter frame.

Each decision variable identifies a vehicle, a field and finite bounds. For a release, use `release_state` with a component index from 0 to 5. For a burn, use its zero-based `burn` index and one of `start_s`, `end_s`, `magnitude`, `azimuth_deg` or `elevation_deg`. Magnitude uses the original vector's units, azimuth is measured from +X toward +Y, and elevation is measured from the XY plane. A fixed magnitude with variable angles preserves constant-thrust or constant-acceleration steering. The encounter evaluator propagates each vehicle continuously from release through its last constraint with the configured ONP integrator. It evaluates all constraints against that same candidate mission.

The solver uses bounded local least squares and the trajectory optimizer's scaled-coordinate finite differences. It seeks a feasible solution within the supplied tolerances and evaluation budget. It reports position and velocity norms separately and repropagates the selected decisions. An infeasible solve saves its residuals and exits with code 2. Replay requires the original problem and matching environment and compares freshly calculated states, mass, residuals, and decisions. Use a new output filename for each solve.

### Sealed inputs and result identity

The local MCP adapter may receive a problem whose scenario, ephemeris, frame,
or ascent resources are outside the owner process. It first authorizes and
copies those bytes into a private snapshot. The planetary engineering owner
then evaluates only that snapshot. The owner retains the physical receipts it
opened for resource verification, while a content-bound wrapper retains the
logical problem and environment identities used in the returned solution and
handoff packets. This keeps replay independent of temporary snapshot paths and
avoids changing owner methods after construction. Ordinary Python and CLI
callers continue to use the unwrapped path-based owner.

## Materialize both spacecraft in a local scenario

```sh
python -m sim.pro_trajectory_optimization encounters materialize "$problem" "$solution" \
  --event earth_check --earth-axes GCRF --duration-s 30 --dt-s 1 \
  --output outputs/independent_handoffs/earth.yaml
python -m sim.pro_trajectory_optimization encounters materialize "$problem" "$solution" \
  --event mars_check --duration-s 30 --dt-s 1 \
  --rotation examples/workflows/planetary_encounters/mars_rotation.json \
  --output outputs/independent_handoffs/mars.yaml
```

Materialization replays the accepted solution, translates **both position and velocity** at the event epoch using the native Hermite ephemeris, validates the receiving scenario, and compares its epoch, mass and Cartesian state for each object before publication. It creates a new local coast from those states. Use ordinary scenario validation and execution to run it. A new force model can diverge after the shared initial instant. An individual `handoff` command emits the content-bound packet and initialization fields for one vehicle. Its optional `--consumer-config` checks a trusted custom consumer against the packet.

For an Earth handoff the adapter checks the table’s declared reference axes. A table without that metadata requires an explicit choice. Use `GCRF` for the provided ICRF-aligned Horizons data. OEL applies its existing frame-bias conversion to Earth EME2000. Use `EME2000` for an ephemeris already expressed in those axes. Native planetary-to-planetary translations retain the original J2000 axes.

## Scope of the handoff example

The two independent vehicle pairs propagate in a common Sun-centered scenario. The first pair starts 10,000 km from Earth's center. The second pair starts 150 seconds later, 5,000 km from Mars's center. Each pair has an imposed release-velocity error. The solver adjusts that velocity and checks the local position and velocity 120 seconds after release. The final constraint also checks the Mars reference vehicle's radius.

The supplied Sun-centered table covers May 20, 2036 through May 27, 2037 TDB. It uses simultaneous geometric Earth (399) and Mars (499) physical-center states in km and km/s. The file records JPL query parameters, target models and response hashes. Daily Hermite interpolation at 372 withheld half-day epochs differed from Horizons by at most 92 m for Earth and 9 m for Mars. These are sampled interpolation errors. The accompanying Sun and Mars orientation resources reproduce the archived IAU 2000 PCK model over this window. They record comparisons to CSPICE at 373 epochs. The example explicitly assumes TAI−UTC remains 37 s over the mission. Future leap-second decisions can change its UTC labels. [JPL Horizons API](https://ssd-api.jpl.nasa.gov/doc/horizons.html) · [NAIF model archive](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/a_old_versions/pck00008.tpc)

## Launch the MAV from Mars

The example launches from an assumed site at 3° south, 17° east on May 24, 2037. The ascent uses the same staged propulsion, propellant accounting, stage geometry, aerodynamic loads and numerical rocket step as the Earth launcher. The launch pad follows the selected Mars rotation and its derivative. Latitude is planetographic, longitude is east-positive and pad height is measured from the atmosphere table's ellipsoid. The simulation applies Mars point-mass gravity in J2000 axes. Specific impulse retains its standard-gravity definition.

```sh
case_dir=examples/workflows/planetary_encounters
run_dir=outputs/mav_example
python -m sim.rocket.mars_ascent "$case_dir/mars_ascent.json" --validate-only
python -m sim.rocket.mars_ascent "$case_dir/mars_ascent.json" --output "$run_dir/ascent.json"
python -m sim.rocket.mars_ascent "$case_dir/mars_ascent.json" \
  --coast-output "$run_dir/coast.yaml" --coast-duration-s 60 --coast-dt-s 1
python run_simulation.py --config "$run_dir/coast.yaml" --validate-only
python run_simulation.py --config "$run_dir/coast.yaml"
```

An `oel.mars_ascent.v1` problem defines its launch-site coordinates, epoch, local rotation and atmosphere resource paths, ordered stages, payload, timestep and pitch program. Each program row contains seconds since liftoff, elevation above the local horizon in degrees, and throttle from zero to one. OEL interpolates elevation between rows and holds each throttle until the next row. Azimuth is clockwise from local north. The optional `pad_hold_s` advances the rotating pad before liftoff. Elapsed output times include the hold. The column stays fixed for the experiment.

The commanded attitude is ideal. At each step the engine samples local pressure, density, temperature, sound speed and wind. Air-relative velocity includes the rotating atmosphere. Pressure selects thrust and specific impulse between the engine's Earth sea-level and vacuum ratings. Stage exhaustion and program boundaries split the integration interval. Optional `target_specific_energy_km2_s2` locates the first rising energy crossing within a step. The result contains the cutoff state, attached mass, remaining propellant per stage, ideal vacuum delta-v, staging times and flight history. State rows describe the end of each interval. Thrust, aerodynamic force, Mach and dynamic pressure describe the preceding step. A surface crossing means descent below the launch elevation. Local terrain is approximated by a constant geodetic height.

Coast materialization reruns the ascent, checks the cutoff against the receiving planetary runtime and writes a point-mass vacuum scenario. It requires cutoff above the top of the ascent column. Choose a coast interval that stays above the atmosphere. UTC Julian dates have finite precision, so the handoff allows 50 microseconds of time conversion rounding. Position, velocity and mass must agree exactly.

### Fit a departure orbit and check a cooperative pass

```sh
python -m sim.pro_trajectory_optimization mars-insertion "$case_dir/mars_insertion_design.json" \
  --output "$run_dir/fitted_ascent.json"
python -m sim.pro_trajectory_optimization encounters validate "$case_dir/mars_ascent_coast.json"
python -m sim.pro_trajectory_optimization encounters solve "$case_dir/mars_ascent_coast.json" \
  --output "$run_dir/approach.json"
python -m sim.pro_trajectory_optimization encounters replay "$case_dir/mars_ascent_coast.json" "$run_dir/approach.json"
```

The insertion designer varies two groups of pitch elevations within declared bounds to meet osculating periapsis radius and radial velocity at energy cutoff. A converged design writes a standalone forward-ascent input with pinned environment files. To use that design in an encounter, point the vehicle's `releases.<vehicle>.mars_ascent_path` at the new file. Relative ascent paths start at the encounter file's directory. Each evaluation of the mission uses the resulting fixed release state, mass and time. A new solve or replay reloads and reruns the ascent. The integrated release also works with a Sun-centered encounter scenario that includes the physical Mars center in its ephemeris.

A post-cutoff powered correction uses the attached stage's available propellant, vacuum thrust and specific impulse limits. The schedule's dry mass must preserve the carried structure, payload and subsequent stages. At the encounter OEL reports the position and velocity margins, correction propellant used and ideal remaining delta-v. The approach comparison uses the whole relative position and velocity vectors at a common instant. Timestep refinement matters when either margin is small.

The local coast fixture releases a passive reference object at the bundled ascent cutoff epoch, displaced by 100 m along J2000 X with the same velocity. Two later comparisons check the relative state and the continuity of both handoffs.

### Use a site- and date-specific atmosphere

The bundled column is a zero-wind isothermal engineering fixture. For a dated climate case, supply a table with positive temperature in K, pressure in Pa and sound speed in m/s alongside the usual density and body-fixed Cartesian wind fields. Use `conditions.type: site_epoch_column` with `latitude_deg`, `longitude_deg` and `initial_jd_utc` matching the launch. OEL checks the pad lies within the column. Density and pressure interpolate logarithmically. Temperature, sound speed and wind interpolate linearly. An explicit `vacuum_above` policy permits flight above the table. Missing data below it is an error.

OEL can import two local Mars Climate Database v6.2 ASCII exports. Select the same UTC Julian date, planetocentric latitude, east longitude, climate scenario and height-above-surface grid for both. Start within one metre of the surface. Export temperature, pressure, density and radial distance in one file. Export east wind, north wind, downward wind and air heat capacity Cp in the other. The importer verifies the headers and grids, converts the reported radii to ellipsoid heights, rotates the winds and derives ideal-gas sound speed. It records both source-file hashes. Copy the returned planetographic site and first-sample altitude into the ascent input. Available radius precision and the vertical spacing of the downloaded rows limit the result. The provider describes these profiles as climatology. [MCD web interface](https://www-mars.lmd.jussieu.fr/mcd_python/index.html) · [MCD use and attribution](https://www-mars.lmd.jussieu.fr/mars/access)

```sh
python -m sim.rocket.mars_climate thermodynamics.txt winds.txt --output "$run_dir/site_column.json"
```

For portable encounter problems, prefix a planetary resource path with
`@problem/` to resolve it relative to the encounter JSON, as in
`independent_handoffs.json`. The usual input-root checks apply.
Plain scenario paths retain their existing workspace rules.
