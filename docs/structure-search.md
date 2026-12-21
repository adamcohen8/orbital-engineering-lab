# Bounded structure searches

`sim.orbint.structure_search` provides the bookkeeping layer for two ways of
searching an orbital structure library.

* A `targeted` request names a small set of alternatives, including at least
  one control. It is useful when an analyst has a specific RPO geometry or
  cislunar family in mind.
* An `exhaustive` request expands a finite, declared grid. Every generated
  candidate receives a stable identifier, and the plan records deferred work
  when the candidate or fitting budget is too small.

The planner normalizes units and structure fields, separates concept IDs from
member variants, and records aliases. Repeating the same branch under another
label does not create another explanation. The unrestricted free-state model
is included as a control for both finite grids. The plan also retains the
declared confirmation reserve.

## Evidence flow

Use four content-addressed steps.

1. `compile_structure_search` freezes the candidate inventory, mode, controls,
   budget and enumeration order. It opens no observations and runs no solver.
2. `issue_structure_search` accepts a separately pinned
   `structure_request`. The maintained structure fitter is called once for the
   discovery arc. The issue packet retains the planned model rows and their
   source pins.
3. `rank_structure_search` scores all issued rows together on one independent
   selection arc. The owner comparison is called once, so a model is not
   rescored merely because it has aliases.
4. `confirm_structure_search` requires a different observation digest and
   performs one fresh comparison. A candidate is confirmed only when the
   selection and confirmation dispositions agree and both pass the declared
   adequacy gate.

Each packet has a full-document SHA-256 digest. A changed request, fitter
input, rank, or observation arc is rejected. Budget exhaustion and owner
settings conflicts remain visible in the plan. They do not become evidence
against the tested orbital family.

## Current physical boundary

Formation searches default to HCW and can include the
feedback candidate when the request supplies a reviewed policy. Its physical
model ID is `formation_feedback`, and a policy mismatch is rejected. Cislunar
searches use the maintained halo branch fitter, with phase and local member
refinement handled by that owner. A fixed `z_offset_km` is passed as a member
to the fitter and receives the stable ID returned by
`sim.estimation.structure_fits.fixed_member_id`. The search refuses a fixed
member while branch refinement is enabled, so a refined branch is never
counted as the requested fixed member.

The packets describe compatible geometry and independent predictive support.
They do not establish a maneuver, mission objective, or operator intent.

## Passive Earth ONP

When the chief's geocentric inertial state is known at the discovery epoch,
use the OEL Numerical Propagator (ONP) for both spacecraft. The same settings
apply to direct `fit_structure` calls and to the separately pinned structure
request in targeted and exhaustive searches. For example, start with an
Earth formation request whose observations refer to this chief.

```python
from sim.earth_reference import EARTH_MU_KM3_S2
from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.structures import fit_structure

request["settings"] = {
    "mean_motion_rad_s": (EARTH_MU_KM3_S2 / 6900.0**3)**0.5,
    "policy": None,
    "onp": {
        "chief_initial_state_eci_km_s": [6900.0, 0.0, 0.0, 0.0, 3.0, 7.0],
        "force_model": "j2",
        "integration_substep_s": 10.0,
    },
}
fit = fit_structure(request, canonical_digest(request))
```

Use `two_body` for central gravity alone or `j2` to add Earth's J2.
Both paths use the native ONP RK4 trial kernel. If the installed orbit
wheel lacks that kernel, the fit is held for review. The substep is positive,
at most 30 seconds, with at most 20,000 steps including partial steps
at scheduled epochs. Check sensitivity to a smaller step for your arc.
Supply the chief PV in km and km/s at elapsed time zero, available by issue.
No later chief states are assimilated. Match the circular reference rate
at that radius to one part per million. This rate sets the geometry basis.
ONP propagates both initial states independently in ECI. Relative PV uses
the same rectangular RIC frame rate computed from chief position and velocity
as `project_formation_arc`, including when J2 is enabled.

The free control fits six initial relative components. For each restricted
family, take the HCW epoch basis and replace its along-track velocity with
the co-directional solution for equal two-body specific orbital energy.
This enforces equal osculating semimajor axes at the epoch.

| Family | Remaining epoch constraints |
| --- | --- |
| `bounded` | All five other components are free. |
| `in_plane` | Cross-track position and velocity are zero. |
| `offset` | Only along-track position is adjustable. |
| `circle_ic_positive`, `circle_ic_negative` | Cross-track position and velocity equal plus or minus twice the corresponding radial components. |

These names describe initial geometry. J2 can change osculating elements.
A successful fit does not establish lasting bounded motion, a closed circle
or a controller. The sampled feedback model is available only under HCW.
A confirmed `free` result supports unrestricted motion within the comparison
and provides no identification of a constrained family.

The local least-squares solve starts from the first discovery PV, whitens
the entire discovery arc and uses centered differences through the epoch
constraint and ONP flow. The inverse weighted Jacobian propagates parameter
uncertainty across all forecast epochs. This local covariance assumes the
chief and forces are known. It excludes process noise, unknown commands,
chief uncertainty and inter-arc measurement correlations. Check for shared
processing when using smoothed estimates. Nonconvergence or rank loss in
a selected model holds the search for review. For portable direct fits pass
`fit["data"]["library"]` to the bundle writer to retain the chosen dynamics.

## Configuring ONP forces

Replace the `force_model` string above with a configuration object. The
`orbit` section uses OEL's Earth orbit switches. Both vehicles share the
environment, epoch and Earth frame. Their mass, cross sections and commands
can differ. For example, test a differential-drag explanation as follows.

```python
differential = {
    "orbit": {
        "j2": True, "j3": True, "j4": True, "drag": True, "srp": True,
        "third_body_sun": True, "third_body_moon": True,
    },
    "environment": {
        "ephemeris_mode": "analytic_enhanced",
        "atmosphere_model": "nrlmsise00",
        "nrlmsise00_f107": 150.0, "nrlmsise00_f107a": 145.0,
        "nrlmsise00_ap": 4.0, "srp_shadow_model": "conical",
    },
    "chief": {"mass_kg": 400, "area_m2": 2, "cd": 2.2, "cr": 1.2},
    "deputy": {"mass_kg": 100, "drag_area_m2": 6, "srp_area_m2": 9,
               "cd": 2.4, "cr": 1.4},
}
request["settings"]["onp"]["force_model"] = differential
fit = fit_structure(request, canonical_digest(request))
```

The numbers illustrate fixed assumptions. A comparison that changes several
forces together cannot isolate their individual effects. For a matched test,
vary one quantity and hold every other input fixed. Supply only information
available at issue, including forecast weather, commands and ephemerides.

* The configuration requires `orbit`. Omitted switches are off. The Earth
  central term, Rust backend and RK4 integrator stay fixed. Configurations
  use ONP sampled histories where eligible and ordinary ONP steps for other
  force combinations. The same step limit includes event boundaries.
* For higher degree gravity, omit the zonal switches and set
  `orbit.spherical_harmonics` to an object with `enabled: true` and a
  nonempty `terms` array. Each term contains integer `n`, `m`, and
  `c_nm`, with optional `s_nm` and `normalized` (default false).
  Supply optional `reference_radius_km`, `degree` and `order` through
  degree 360. Every term must be within the declared limits.
* `frames.model` defaults to `simple_gmst`. For `iau76_80_eop`, supply
  fixed `dut1_s`, `xp_arcsec`, `yp_arcsec`, `dat_s` and optional
  `ddpsi_rad`, `ddeps_rad`. UTC comes from the discovery epoch. Split
  configurations at leap seconds.
* `environment.ephemeris_mode` accepts `analytic_simple` or the default
  `analytic_enhanced`. For an active Sun or Moon force, supply an optional
  paired `sun_ephemeris_time_s` and `sun_ephemeris_eci_km` history
  (or the corresponding `moon_` fields). Use strictly increasing elapsed
  times spanning the whole arc and matching three-component positions.
* For drag, set either `density_kg_m3` or `atmosphere_model` in
  `environment`. Use `ussa1976`, `nrlmsise00` with all three weather
  values above, or `exponential` with optional
  `exponential_reference_density_kg_m3`, `exponential_reference_altitude_km`,
  `exponential_scale_height_km` and `exponential_ceiling_altitude_km`.
  For SRP choose `srp_shadow_model` from `none`, `cylindrical`, `conical`
  (default) or `conical_ellipsoid`.
* Drag and SRP each require a positive `mass_kg` and effective area for
  **each** vehicle. Specific `drag_area_m2` and `srp_area_m2` override
  `area_m2`. Supply `cd` for drag and `cr` for SRP. They stay constant.
* Each vehicle can declare up to 128 chronological `impulses` with
  `time_s` and inertial `delta_v_km_s` vectors, and 128 ordered,
  nonoverlapping `burns` with `start_s`, `end_s` and constant
  `acceleration_eci_km_s2` vectors. Use positive impulse times and
  half-open burn intervals within the overall schedule. A row at an
  impulse time sees the updated velocity. These are prescribed commands.
  The fit estimates initial geometry only. It does not infer burn times,
  integrate propellant depletion or run a feedback policy.
* Requests cannot import code, open coefficient files or download data.
  A trusted Python caller can bind an existing deterministic ONP acceleration
  with `sim.estimation.formation_forces.bind_formation_acceleration(sha256, fn)`
  as a context manager and set a vehicle's `custom_force_sha256` to that
  digest. The caller attests the implementation and data digest and must
  restore the same binding for numerical replay. The callback takes a
  read-only inertial PV and UTC Julian date and returns km/s². An optional
  third context identifies the object without supplying other vehicle states.
  Keep the binding scoped to a trusted fit. Ordinary CLI requests have no
  such bindings.

## Comparing force models

For targeted or exhaustive search, freeze a `force_models` mapping on the
**search plan request**. Supply 2–16 distinct configurations or shorthands,
named with 1–48 letters, digits, underscores or hyphens. Include `free` as
a control and at least one constrained geometry. Omit the single force
choice from the separate structure request. For example, after preparing
the formation request above, with at least two future epochs, use

```python
from copy import deepcopy
from sim.orbint.structure_search import compile_structure_search, issue_structure_search

equal = deepcopy(differential)
equal["deputy"]["drag_area_m2"] = 0.5  # same area/mass, distinct Cd
plan_request = dict(
    schema="oel.orbint.structure_search_request.v1", domain="formation",
    mode="exhaustive", candidates=None, control_ids=["free"],
    grid=dict(families=["free", "bounded"], feedback_policy=None),
    force_models={"low_drag": equal, "high_drag": differential},
    budget=dict(max_candidates=4, max_fit_evaluations=2, reserve_confirmation=1),
    selection_times_s=request["future_s"][:1],
    confirmation_times_s=request["future_s"][1:],
)
plan = compile_structure_search(plan_request, canonical_digest(plan_request))
common = deepcopy(request)
del common["settings"]["onp"]["force_model"]
issued = issue_structure_search(plan, plan["sha256"], common, canonical_digest(common))
```

The budget counts all distinct geometry and force combinations and one fit
evaluation per force configuration. Rank and confirm the issued packet
normally. Each score carries `force_id`, `geometry`, `matched_control` and
`gain_over_matched_free_nats`. The overall `gain_over_free_nats` compares the
best constrained row with the strongest unrestricted row across all forces.
A winner must retain the **same force and geometry** through confirmation.
Close alternatives remain ambiguous. A successful `high_drag/free` result
supports an unrestricted forecast under that configuration. It cannot prove
a particular physical cause. For direct fits without a search plan use
`settings.onp.force_models` in place of `force_model`. Optional `families`
on direct ONP fits restricts the inventory to a list containing `free` and
one or more other distinct geometries.

## Free Cartesian control on long arcs

The cislunar comparison fits the unrestricted initial state using the discovery
measurements alone. On arcs longer than half a revolution of the primaries,
the solver first fits shorter prefixes to initialize the full fit. Only the
full arc contributes to the reported fit statistic and covariance. Each
`fit_trace` entry records the row count, evaluation count, convergence and
rank. Nonconvergence is a failed solve. A converged fit with fewer than six
observable state directions is marked `unobservable`. Either condition holds
the comparison for review.

`sim.estimation.periodic_orbits.propagate_states_with_stm` integrates the
variational equations with the state and returns the physical state transition
matrix at each requested epoch. The free fit uses these derivatives for both
the discovery residuals and the joint forecast covariance. That covariance
is a local linear approximation. A long unstable arc can still require
nonlinear coverage checks before a forecast is useful.
