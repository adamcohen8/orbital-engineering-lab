# Spacecraft thermal and electrical resources

For named loads, thermal operating limits, throttling, suspension, restart and
heater accounting, see [resource controls](resource-controls.md).

Earth-centered ONP satellites and rockets can enable `specs.thermal` and
`specs.power` independently.
These are deterministic simulation-truth models, not received telemetry,
sensors, navigation estimates, or an operator-training interface. Disabled
models leave the mechanical stepping path unchanged. The default satellite thermal
model uses one body temperature. Rockets require a network for thermal modeling. Select the [conductive thermal network](#conductive-thermal-network)
to resolve individual component temperatures.

See [`configs/spacecraft_resources_demo.yaml`](../../configs/spacecraft_resources_demo.yaml)
for a complete runnable configuration. It uses a fixed Sun at 1 AU, a fixed
inertial spacecraft attitude, no SRP acceleration, and a 6000-second LEO orbit.
The fixed Sun is an explicit educational simplification; normal scenarios may
use OEL's epoch-based solar ephemeris instead.

## Configuration

```yaml
specs:
  thermal:
    enabled: true
    initial_temperature_k: 290.0
    heat_capacity_j_k: 80000.0
    solar_absorptivity: 0.3
    infrared_emissivity: 0.8
    area_mode: constant
    projected_area_m2: 1.0
    radiating_area_m2: 4.0
    internal_heat_w: 0.0
    earth_albedo: 0.3
    earth_ir_w_m2: 237.0
    solar_irradiance_w_m2: 1361.0
    earth_quadrature_order: 8
    max_step_s: 1.0
  power:
    enabled: true
    panels:
      - area_m2: 2.0
        normal_body: [1.0, 0.0, 0.0]
        efficiency: 0.3
    baseline_load_w: 150.0
    load_heat_fraction: 1.0
    conversion_efficiency: 0.95
    battery_capacity_wh: 500.0
    initial_soc: 0.6
    max_charge_w: 200.0
    max_discharge_w: 300.0
    charge_efficiency: 0.95
    discharge_efficiency: 0.95
    max_step_s: 1.0
```

Temperatures use kelvin, areas square metres, powers watts, heat capacity J/K,
and battery capacity Wh. Fractions lie in [0,1]; conversion and storage
efficiencies must be greater than zero. Unknown model fields and nonfinite
values are errors. An omitted model is off; parameterized models must explicitly
set `enabled: true`. Battery capacity and charge/discharge limits are required,
not silently unlimited. Panel normals are normalized and expressed in the
spacecraft body frame. OEL's `attitude_quat_bn` rotates inertial vectors to body
coordinates. Disabling attitude dynamics retains the configured orientation.

For a geometry area profile already attached to the spacecraft via
`specs.geometry_profile_path` (or its documented geometry aliases), select
`thermal.area_mode: geometry` and omit `projected_area_m2`. The existing
projected-area interface supplies incident areas toward the Sun and each Earth
quadrature direction. Radiating area is still explicit: projected area is not
surface area. Geometry improves area dependence, not thermal-node resolution.
Profile visibility/self-occlusion limitations still apply.

## Thermal balance and environment

The one-node model integrates

`C dT/dt = Q_solar + Q_albedo + Q_earth_ir + Q_internal - epsilon sigma A_rad T^4`.

Direct solar irradiance scales with inverse squared spacecraft-to-Sun distance.
It reuses OEL's Sun geometry and fractional SRP shadow function even when SRP
acceleration is disabled. `simulator.environment.srp_shadow_model` therefore
also controls resource illumination; `none` explicitly disables Earth eclipse.
OEL's existing conical model approximates partial eclipse; this model does not
upgrade its penumbra fidelity.

Earth is a uniform Lambertian sphere with constant albedo and outgoing IR
exitance. Apparent-disk Gauss-Legendre/azimuth quadrature integrates source
solid angle, receiving projected area, and surface solar incidence. Albedo uses
the visible, sunlit Earth surface and is not multiplied by spacecraft eclipse.
IR persists over the Earth's night side. `earth_quadrature_order` ranges from
4 to 64 and uses twice that many azimuth samples. The defaults are engineering
assumptions, not weather-, geography-, or season-resolved Earth products.

Solar absorptivity applies to direct and reflected shortwave light. IR
emissivity also supplies IR absorptivity under a gray-surface approximation.
Emission uses total exposed radiating area and a negligible deep-space
background. This scalar model treats the body as isothermal. Atmospheric
convection and heater control remain outside its scope. An opt-in
trajectory-to-thermal coupling can route the existing Sutton--Graves
atmospheric heat-rate diagnostic into a declared thermal area or network face.
This coupling uses the same atmospheric model and relative-velocity convention
as aerodynamic diagnostics. It is a prescribed surface heat input and does not
model ablation, catalytic chemistry, or material loss.

Orbit and attitude advance on resource substeps bounded by the smaller enabled
`max_step_s`. Forcing is evaluated at midpoint position and sign-corrected
normalized quaternion interpolation. Temperature uses implicit backward Euler
for the T^4 emission term with a bracketed scalar solve. This positive,
first-order method trades accuracy for stability; reduce `max_step_s` and
increase Earth quadrature order to demonstrate convergence for a study.

## Electrical balance and thermal coupling

### Trajectory atmospheric heating coupling

The coupling is disabled by default. Enable it under the thermal model and
enable the shared aerodynamic-heating diagnostic in the scenario dynamics:

```yaml
simulator:
  dynamics:
    orbit:
      drag: true
    aerodynamic_heating:
      enabled: true
      object_ids: [spacecraft]
  environment:
    atmosphere_model: ussa1976
objects:
  spacecraft:
    specs:
      numeric_backend: rust
      aero:
        drag_area_m2: 1.0
        cd: 2.2
        nose_radius_m: 0.5
      thermal:
        enabled: true
        atmospheric_heating:
          enabled: true
          area_m2: 0.2
```

For a conductive thermal network, choose exactly one destination. Use `face_id`
to route heat to one declared surface; its declared `area_m2` supplies the
absorbing area. Or use a `node_id` plus `area_m2` to route the heat directly to
that node. A scalar thermal model uses only `area_m2`. The
coupled resource path records `atmospheric_heat_rate_w_m2`,
`atmospheric_heat_w`, `atmospheric_heat_energy_j`, and
`atmospheric_heat_load_j_m2` in the resource history. The area and absorption
fraction are explicit so the diagnostic's heat flux is not silently counted as
vehicle-wide heat.

For a distributed fixed-mass TPS model, a network may declare `receivers`
instead of one destination. Each receiver names a face or a node, has a
positive `weight`, and may set its own `absorption_fraction`. Set
`distribution_model: normal_incidence` to weight exposed faces by the
air-relative incoming-flow angle. `angle_exponent` controls that weighting.
At exponent zero, every face with positive incidence gets the full angular
weight. Grazing and back-facing surfaces receive zero. The incidence
calculation treats a dot product within eight machine epsilons times the
sum of its absolute terms as grazing to account for cancellation after
normalization. Use `uniform` to ignore orientation entirely.
`regime_factors` may provide declared multipliers for `subsonic`, `transonic`,
`supersonic`, and `hypersonic` flow. The selected regime and capture fraction
are recorded in each resource row. Receiver powers retain those factors and
their sum is the vehicle atmospheric heat ledger exactly. This is a fixed-mass, non-ablating engineering
model. It does not supply a boundary-layer solution, surface chemistry,
catalytic recombination, or material loss.

`sim.spacecraft_resources.entry.demo_specs()` returns an eight-node illustrative
lifting-body network with nose, leading-edge, windward, leeward, structure, and
avionics zones. Its properties are assumptions and do not qualify a flight
vehicle.

These fields are retained in `spacecraft_resources.json`, CSV, and the
`spacecraft_resources` review table. The initial row starts cumulative energy
and per-area load at zero; the interval heat-rate and absorbed-power fields
remain unevaluated until the first accepted resource interval. Use the saved
review queries `spacecraft_atmospheric_heating_timeline` or
`spacecraft_atmospheric_heating_extrema`, or the typed scientific quantities
`resource_atmospheric_heat_rate_w_m2`, `resource_atmospheric_heat_w`,
`resource_atmospheric_heat_energy_j`, and
`resource_atmospheric_heat_load_j_m2`.

The runtime validates the model dependencies and checks each resource interval. The atmosphere diagnostic is evaluated at the resource substep
midpoint, and its energy contribution is recorded once in the thermal balance.
The existing aerodynamic-heating history remains a diagnostic view of the
same trajectory. It is not added again as a second thermal source.

The Rust resource owner accepts the midpoint heat flux and flow from the
trajectory. The thermal receiver accounts for absorbed power once.
The default absorption fraction is
1.0. The coefficient and fallback nose radius come from the scenario reentry
model. An explicit receiver `heat_rate_coefficient` overrides that coefficient
for the thermal input only. An explicit vehicle nose radius takes precedence
over the scenario default. See [physical model coupling](../physical-model-coupling.md)
for the energy balance and limitations.

### Electrical generation

Each fixed, one-sided panel generates `S * sunlit_fraction * area *
max(0, normal dot Sun_direction) * cell_efficiency`. Generation reported at the
bus includes conversion efficiency. Panels do not articulate, shadow each
other, or receive albedo-generated electrical power in this version. Cell
efficiency is fixed, with no temperature or degradation dependence.

Optional `power.housekeeping_load_w` adds a constant essential demand to the baseline or scheduled load.
It has first claim on delivered power. `power.housekeeping_reserve_wh` protects part of the existing
battery capacity for this demand. Surplus generation recharges the shared battery. If stored energy
or the discharge rate is insufficient even for housekeeping, the delivered housekeeping power falls.
Both inputs default to zero. Aggregate load, energy and unmet-demand fields include both loads.
When enabled, `housekeeping_served_w` and `housekeeping_served_energy_j` give the essential share.
Both loads use `load_heat_fraction`. In a thermal network, housekeeping heat and electrical losses
go to `loss_node`, and the remaining served load heats `load_node`.

Generation serves the requested loads first. Surplus charges the battery within
its bus-side charge limit and capacity; unused potential generation is
curtailed. Deficits discharge storage within its bus-side discharge limit and
available energy. Remaining demand becomes `unmet_load_w`. Storage changes by
`charge_w * charge_efficiency - discharge_w / discharge_efficiency`.
At a capacity boundary, rates are interval averages under midpoint forcing.
No bus-voltage/current model, battery aging, brownout, or actuator shutdown is implied. Operational software must explicitly decide what to do
with a shortfall; existing actuators are not silently inhibited.

The thermal node represents the body **excluding the solar-panel absorbing
surfaces**. Panels are thermally external ideal generators. Include neither
panel area nor panel absorption in the body's thermal geometry. Served load
multiplied by `load_heat_fraction`, conversion losses on harvested power, and
battery charge/discharge losses heat the body. The remaining load fraction is
exported energy. Curtailed generation is unharvested rather than dissipated in
the body. `internal_heat_w` is additional independent heat; do not repeat the
electrical load there. The electrical panel model excludes panel temperature and panel-to-body heat transfer.

## API and evidence

- `StateTruth.resource_state` contains the optional physical state and ledger.
- `SimulationSnapshot.spacecraft_resources` exposes per-object truth snapshots.
- Completed payloads contain `spacecraft_resources` histories.
- When a controlled resource owner emits sparse transitions or a fixed-plan
  assessment, payloads may also contain `spacecraft_resource_records`. These
  records retain event, per-load, limit, activity, and thermal-link evidence
  independently of output sample cadence.
- Saved runs with models enabled write `spacecraft_resources.json` and
  `spacecraft_resources.csv`, including when full-log JSON is disabled.
- Resource records are written to `spacecraft_resource_records.json` and to
  additive review tables named `resource_events`, `resource_loads`,
  `resource_limits`, `resource_activities`, and `resource_link_flows`.
- Enabled review stores include a `spacecraft_resources` table and schema
  sidecar entries, including compact review mode.

Rows use `time_s` for endpoint state. Rates and illumination describe the last
resource integration interval, identified by `interval_start_s`; they are not
averages over the dashboard or output cadence. The initial row contains state
and zero cumulative energy, with unevaluated rates absent/null. Cumulative
`*_energy_j` fields integrate every resource substep so coarse output does not
lose the energy ledger. Thermal and bus power balance residuals are retained.

Sparse load and link rows use the same endpoint `time_s` plus
`interval_start_s`, so a dynamics output step that contains multiple accepted
resource substeps remains reviewable. Per-load rows include requested,
enabled, served, withheld, unmet, heat, and cumulative energy fields; link
rows retain signed `heat_w` and its interval-integrated `heat_energy_j`.

Example read-only review query:

```sql
SELECT object_id, time_s, temperature_k, battery_soc,
       solar_generation_w, unmet_load_w, thermal_balance_residual_w
FROM spacecraft_resources ORDER BY object_id, time_s
```

These outputs deliberately do not inject perfect resource knowledge into
flight software or ground estimation. Sensor and downlink models can consume
them through a separately specified observation boundary.

Use the saved queries `spacecraft_resource_event_timeline`,
`spacecraft_resource_load_timeline`, `spacecraft_resource_limit_timeline`,
`spacecraft_resource_activity_timeline`, and
`spacecraft_resource_link_flow_timeline` to inspect these sparse products.
Older stores omit the tables and remain readable. A control transition is
associated with its committed event time. It is not inferred at an earlier
sample merely because a later row contains the control state.

## Earth rockets

The [rocket example](entry-aero.md#earth-rockets) combines a battery, a
protected instrument and atmospheric heat on a separate skin node. Power
alone can track panels, loads, battery state and unmet demand. When combining
power and a thermal network, declare `network.load_node`. The optional
`network.loss_node` defaults to it. Rust supports active controls and
atmospheric heat transfer. The resource and rocket dynamics backend
selections are independent.

The retained rocket owns its resource history from the pad through flight.
Stage changes do not transfer battery or thermal state to detached vehicles
or deployed payloads. Electrical protection acts on declared loads only.
It does not shut down propulsion or change guidance.

## Continuation limits

OGP and CR3BP
resource configurations are rejected. Existing interchange continuation
materializers reject resource-enabled objects rather than silently resetting
temperature and battery state; a versioned resource-state handoff is future work.

## Verification and limits

Focused tests cover analytic thermal equilibrium, constant heating, Earth-disk
solid angle, day/night heating, panel orientation, bounded battery energy,
shortfalls, energy residuals, YAML validation, disabled-path parity, and API /
JSON / CSV / SQLite integration. The independent DOP853 comparison checks
temperature convergence across all ten nodes of one prescribed, sunlit,
conductive and radiative transient. Hardware validation requires separate
temperature and electrical measurements.

Physical reference: NASA's [Thermal Control](https://www.nasa.gov/smallsat-institute/sst-soa/thermal-control/)
and [Power](https://www.nasa.gov/smallsat-institute/sst-soa/power-subsystems/)
Small Spacecraft Technology State-of-the-Art chapters.

## Conductive thermal network

Set `specs.thermal.network` to integrate separate component temperatures. The
[compute burst scenario](../../configs/thermal_network_compute_burst.yaml)
contains a payload, a radiator, and an electrically served workload. Its
capacities, conductance, surface properties, and initial conditions are
illustrative design inputs.

- Declare 1–128 `nodes` with a unique `id`, positive `heat_capacity_j_k` and
  `initial_temperature_k`, and optional nonnegative `internal_heat_w`. Node
  identifiers begin with a letter and may contain letters, digits, hyphens and underscores.
- Each optional `links` entry connects two distinct nodes (`from`, `to`) with
  a positive `conductance_w_k`. Heat flows in either direction according to
  the temperature difference. Specify each pair once.
- Each optional `surfaces` entry gives a `node`, physical `area_m2`,
  outward `normal_body`, `solar_absorptivity`, and `infrared_emissivity`.
  Both coefficients range from zero to one. Each exposed face emits over
  its physical area. Solar and Earth-disk absorption use its source-facing
  projected area. Describe both faces of a two-sided radiator separately.
  Faces assume an unobstructed exterior hemisphere. Mutual shadowing,
  inter-surface radiative exchange, and panel-to-body conduction are outside
  this model. Electrical generation panels remain thermally external.
- With power enabled, set `network.load_node` to receive the served load
  times `load_heat_fraction`. Battery and conversion losses heat
  `network.loss_node`, which defaults to the load node. Each contribution
  enters the heat balance once. Independent heat sources belong on nodes.
- Set Earth albedo, outgoing infrared flux, solar irradiance, quadrature order,
  and resource time step on `thermal` as usual. A network owns its areas,
  temperatures, and capacities. Mixing it with the scalar model's fields is
  a validation error.

For node *i*, stored power is the sum of absorbed external heat, internal heat
and conductive inflow, less emitted infrared power. A link contributes
`G * (T_j - T_i)` to node *i* and the opposite amount to node *j*. Each face
emits `emissivity * sigma * area * T_i^4`. The network uses a coupled backward
Euler step with a Newton solve. Rust advances the fixed-property network. The Python
reference path uses the NumPy linear solver. For variable properties,
SciPy drives the nonlinear solve with Rust balance terms on the native
path. Inspect convergence and residuals for the chosen material model.
Refine `max_step_s` and output cadence when estimating a temperature-limit
crossing. A link can represent an effective payload-to-radiator conductance
at a specified operating point. Coolant flow, pump limits and chip hot spots
require further physical inputs.

For network runs, aggregate `temperature_k` is the heat-capacity-weighted mean.
JSON, CSV and live resource rows also carry `thermal_node.<id>.temperature_k`
and signed conductive inflow, internal heat, absorbed heat and radiated power.
Query named nodes in the review store, for example:

```sql
SELECT time_s, temperature_k, conducted_heat_w, radiated_heat_w
FROM spacecraft_thermal_nodes
WHERE object_id = 'spacecraft' AND node_id = 'radiator'
ORDER BY time_s;
```

## Non-ablating material nodes and prescribed surface heating

The [instrument heater example](../../configs/thermal_material_pulse.yaml) applies a
known heater pulse to a housing, conducts heat through a spacer into its mount,
and continues through cooldown. The masses and properties are illustrative.
One node represents one bulk temperature. Several connected nodes can represent
layers or cells within a single solid. A cell average represents the material
inside that cell. Resolving an exposed face or a bondline requires an appropriate
discretization and a spatial convergence check.

Each entry in `network.materials` supplies `specific_heat_j_kg_k`,
`conductivity_w_m_k`, optional `density_kg_m3`, and optional `source` text.
A node references a material by name and specifies either `mass_kg` or
`volume_m3`. A volume requires a material density. An explicitly specified
`heat_capacity_j_k` remains available for lumped components.
Specific heat and conductivity accept a positive number or a table of
`{temperature_k, value}` rows in strictly increasing temperature order.
Property values can rise or fall. The model interpolates linearly,
integrates specific heat across all crossed intervals, and rejects a converged
temperature outside a property's table. Supply property data over the expected
temperature range. Material mass stays fixed throughout the simulation.

A material-to-material link can specify `area_m2`, `from_distance_m`,
`to_distance_m`, and optional `contact_resistance_k_w`. Each distance runs
from the node center to the interface. The two material resistances and the
contact resistance add in series. Explicit `conductance_w_k` links can join
any pair of nodes. At each substep all links transfer equal and opposite heat
between their endpoints. The aggregate temperature uses instantaneous heat
capacity weights, while the stored energy uses integrated heat capacity.

A named face can receive an `applied_flux_schedule` of
`{time_s, flux_w_m2}` pairs. Flux is **net applied power per physical area**
from the prescribed heat source. The solver multiplies it by face area once.
Solar absorption, Earth irradiation, and thermal emission retain their own
energy terms. Flux begins at zero and each scheduled value holds until the
next change. Add a final zero to end the pulse. The integrator splits intervals
at each change, including between saved samples. Atmospheric heating diagnostics
are independent of this prescribed source.

A launch vehicle carries the network on the retained vehicle across pad hold,
liftoff, and stage changes. Use nodes for parts that stay with that vehicle.
Thermal subdivisions interpolate position and attitude between mechanical step
endpoints. The thermal calculation does not alter propulsion, mass, guidance,
or stage mechanics. Near an ellipsoidal launch pad inside the Earth radiation
model's spherical reference radius, the Earth view uses its surface limit.
The eclipse calculation uses the surface of the configured shadow model for
a pad at or below that surface, preserving local day and night.
This network models applied heating, internal heat, conduction, and radiation.
It omits ambient-air convection, ground contact, and thermal transfer between
separating bodies.

The JSON and CSV histories and the SQLite review tables use the same object,
time, node, and face identities. With materials or a scheduled face, each node
records stored and applied power and its running peak temperature and time.
Peak tracking starts at activation and includes accepted thermal substep
endpoints. Rates on saved rows describe the final subinterval. Use cumulative
`applied_heat_energy_j` to measure total deposited energy when samples are sparse.
Each scheduled face also records its own `applied_heat_energy_j` in
`spacecraft_thermal_faces`. It starts at zero at activation and accumulates
through every thermal subinterval, including changes between saved samples.
JSON and CSV expose the same value as `thermal_face.<face_id>.applied_heat_energy_j`.
Restarting from an older state that supplies only a vehicle total leaves the
individual face totals unavailable for that history.
If a termination event falls between saved samples, the thermal history can
end at the preceding sample. Check the row timestamp when reporting a peak.

```sql
SELECT node_id, peak_temperature_k, peak_time_s
FROM spacecraft_thermal_nodes
WHERE object_id = 'launch_vehicle'
  AND time_s = (SELECT MAX(time_s) FROM spacecraft_thermal_nodes WHERE object_id = 'launch_vehicle')
ORDER BY peak_time_s;
```

Verification in `sim/tests/test_thermal_materials.py` includes exact pulse
energy with tabulated specific heat, two-material contact resistance, a
closed-form slab diffusion transient, independent integration with variable
conductivity, and rocket and satellite artifact parity. These establish
numerical behavior for fixed-mass solids.

A separate room-temperature bench comparison uses the 3.12 mm copper coupon
from Parker et al. OEL uses the paper's independent handbook property values
and an ideal short surface pulse. At 32 cells, the rear cell reaches half of
its final temperature rise at 12.10 ms. The authors' reported half-rise
diffusivity implies 11.84 ms using their equation (7). The timing difference
is 2.3%, within the selected 5% comparison tolerance. Halving cell width and
timestep changes the answer by 0.23%. Pulse amplitude is normalized for this
timing comparison. Absolute flight temperatures and multi-material assembly
response require separate measurements. [Parker et al., Tables I and II](https://doi.org/10.1063/1.1728417).

## Scheduled electrical load

`specs.power.load_schedule` can be used with either thermal model or with
power alone. Supply a list of `{time_s, load_w}` entries in strictly
increasing elapsed simulation time. Each change sets the scheduled load in
watts until the next change. `baseline_load_w` supplies this portion before the
first entry. The bus demand also includes `housekeeping_load_w` when configured.
Resource integration splits at each change, including changes between
output samples. Endpoint rates describe the final integration interval.
Cumulative energy includes every interval. Temperature limits are measured
by inspecting the run and do not automatically throttle the payload.

### Compute-burst acceptance case

In the example, the payload starts at 320 K and the radiator at 310 K. The
two exposed radiator faces total 560 m². The payload draws 250 kW for 600 s
and then 175 kW for 150 s. Both runs and comparisons use stated initial
temperatures at burst onset. The fixed Sun and orbital plane give continuous
illumination over the example. The two node capacities and optical properties
are assumptions for this numerical exercise.

To reproduce the sensitivity, change only the link conductance for each
case, validate the YAML and run the simulator. Set
`conductance_w_k = 1000 / resistance_in_K_per_kW`. For the refined results
below, set thermal `max_step_s` to 0.25 s and simulator `dt_s` and orbit
`orbit_substep_s` to 0.5 s. Read the last sample below 330 K and the first at
or above it from the payload node during the burst.

| Effective resistance (K/kW) | First 330 K crossing (s) |
| ---: | ---: |
| 0.04 | Below limit through 600 |
| 0.05 | Below limit through 600 |
| 0.06 | Below limit through 600 |
| 0.07 | 304.0–304.5 |
| 0.08 | 137.5–138.0 |
| 0.10 | 49.0–49.5 |
| 0.12 | 35.5–36.0 |
| 0.16 | 26.5–27.0 |
| 0.20 | 23.5–24.0 |

The full scheduled load was served in all 18 runs. Across the six cases
that crossed 330 K, linear interpolation between adjacent samples changed
the estimated crossing time by less than 0.5 s when refining from a 1 s
resource step and 2 s output cadence. These are simulated payload-node
temperatures for the example's assumed hardware and starting state.
