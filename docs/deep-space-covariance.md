# Deep-space covariance transport

`sim.estimation.deep_space_covariance` contains solver-independent uncertainty
operations used by long-arc and deep-space OD. It does not propagate an orbit,
choose a force model or infer a flight-data noise scale. The caller supplies
transitions and sensitivity matrices produced by OEL's maintained dynamics and
measurement owners.

## Process-noise history

`discretize_process_noise_history` applies an existing
`ProcessNoiseModel` at each declared interval. It preserves the named physical
components, optional local state and Jacobian, and the frozen generator.
Rust integrates the continuous covariance equation. An explicit
`numeric_backend="python"` uses the SciPy Van Loan reference. The result can be passed to covariance transport. A state or
force model must provide the local Jacobian. The helper does not estimate one.

`onp_transition_history` is the physical ONP adapter. It replays an existing
`AugmentedONPDynamics.predict` interval by interval and returns the actual ONP
states, STM, and local process covariance. It is the supported bridge for a
multi-arc covariance study; callers do not finite-difference a second
propagator or substitute an identity transition. `build_onp_process_noise_arc`
and `calibrate_onp_process_noise` use the same history to create disjoint
training and confirmation arcs for the existing process-noise calibration
owner. A fitted profile can only be evaluated under a fresh arc ID.

## Multi-arc covariance

`propagate_multi_arc_covariance` transports an initial covariance through a
chronological transition chain. Each transition can receive a local process
covariance. Event covariances add once at the destination state, and a boundary
covariance can represent maneuver execution or arc-handoff uncertainty. Arc
IDs must form contiguous segments. Optional cross-time blocks preserve the
correlation induced by a shared initial state and process history.

`smooth_covariance_chain` implements the covariance part of the fixed-interval
Rauch–Tung–Striebel recursion. It stops at an arc boundary by default. Crossing
one requires an explicit physically valid transition and cross-arc covariance.
It accepts filtered and predicted covariances from the existing estimator and
does not smooth a state that has already been issued as a forecast.

## Consider and maneuver uncertainty

`combine_uncertainty_budget` combines a formal state covariance with a
consider-parameter sensitivity and covariance, state/consider cross terms,
process covariance and maneuver covariance. Each term is labeled in the
returned packet. Consider parameters remain unfitted, and the function rejects
partial or invalid joint covariance declarations.

## Empirical acceleration

`estimate_empirical_acceleration` performs a weighted least-squares estimate
from an explicitly supplied residual/design packet. The sign convention is
fixed: each residual is `observed - nominal`, and each design row is the
derivative of the model prediction with respect to a named empirical
acceleration parameter. The solve is therefore `S * delta ~= observed -
nominal`; callers must not pass a residual derivative with the opposite sign.
Correlated observation blocks and an optional Gaussian prior are supported.
The solve uses a whitened SVD rather than explicitly inverting normal
equations, while reporting the equivalent information-matrix condition
number. Rank, conditioning and independent arc IDs are retained in the
result.

`estimate_empirical_acceleration_from_onp` supplies the maintained
`AugmentedONPDynamics.predict_rtn_response` sensitivity. It compares observed
six-state samples with nominal ONP samples, applies an optional measurement
matrix, and estimates one constant moving-RTN acceleration. It does not read a
truth trajectory or generate truth data. A physical qualification should
estimate on development arcs and evaluate residual coverage on disjoint arcs.

The minimal physical workflow is:

1. Build one trusted `AugmentedONPDynamics` instance with the desired ONP
   force model and process spectrum.
2. Use `onp_transition_history` per arc to retain states, transitions and
   process covariance; carry those arrays into
   `propagate_multi_arc_covariance` and, where appropriate,
   `smooth_covariance_chain`.
3. Form measured-minus-nominal residuals from the actual measurement owner,
   and pass its model-prediction sensitivities to
   `estimate_empirical_acceleration_from_onp` or the generic estimator.
4. Create at least five independent development arcs and two independent
   confirmation arcs with `calibrate_onp_process_noise`. Record matched-model
   confirmation and a deliberately mismatched transition/force-model result;
   do not claim closure when the latter is indistinguishable from the former.

All outputs are formal mathematical products. Positive semidefiniteness,
identifiability and dimensional consistency are checked, while empirical
coverage must be evaluated with independent arcs using the existing covariance
qualification APIs.

## Predicting correlated measurement errors

Choose the projection by the epoch of the derivative. For derivatives with
respect to each local state, use `joint_innovation_covariance` with the
successive transitions and process increments. For a deterministic prediction
differentiated with respect to the fit state, use
`joint_innovation_covariance_from_initial_partials(P0, H, R)`. For example,
perturb the initial state and repeat the full propagation and light-time solve
at both endpoints of every Doppler count to form the rows of `H`. The result
is `H @ P0 @ H.T + R`. The derivative already includes the state transition.
Using a propagated covariance here would count propagation twice.

Both functions preserve correlations between measurements. Keep the rows of
`H`, both axes of the measurement covariance `R`, and the residual IDs in
the same order when calling `score_correlated_innovations`. The initial-state
projection assumes independent measurement and state errors and has no
process-noise increments.

## Estimating physical loads and empirical accelerations

The Python API in `sim.estimation.planetary_arc` fits one body-centred ONP
arc. Use the same elapsed seconds, inertial axes and centre for the initial
state, attitude, density, external bodies and measurement callbacks. Convert
absolute tracking epochs at the boundary of the observation model.

For example, given a configured `DetailedSurfaceForceModel` called `surface`
with active drag and direct solar radiation pressure, this defines two
intervals with independent transverse and normal coefficients.

```python
import numpy as np
from sim.dynamics.planetary.orbit_forces import OrbitForces
from sim.estimation.planetary_arc import ArcParameters, fit_planetary_arc, propagate_arc
from sim.estimation.od_dynamics import PlanetaryONP

loads = OrbitForces(
    surface=surface,
    scales=(("articulated_drag", 1.), ("articulated_srp", 1.)),
    boundaries=(0., 7200., 14400.),
    period_s=7200.,
    coefficients=np.zeros((2, 3, 3)),
    forecast="zero",
)
layout = ArcParameters(
    loads, ("articulated_drag", "articulated_srp"),
    tuple((axis, mode) for axis in ("T", "N") for mode in ("constant", "sin", "cos")),
)

def propagate(active, values):
    model = PlanetaryONP(cfg, object_name, detailed_forces=active.forces)
    return propagate_arc(model, active, values, elapsed_grid_s)

fit = fit_planetary_arc(layout, initial_state, prior_sigma, training_data,
                        measurement_sigma, propagate, observe)
```

Supply a validated planetary configuration without duplicate isotropic
loads. Include the complete signal paths in the grid. Refine the output
grid and variational step separately. `observe(history)` returns predicted
training measurements and their design matrix. The columns follow
`layout.names`, starting with Cartesian km and km/s, dimensionless scale
factors and finally m/s² coefficients. Use that order for the independent
prior standard deviations. The batch fit relinearizes around each trial,
keeps the prior mean fixed and returns the lowest penalized cost observed.
Inspect `converged`, `rms_history`, `data_rank` and `condition_number`.
The condition number includes priors. Formal covariance is conditional on
these priors and independent measurement errors. Active scale bounds can
invalidate the Gaussian approximation.

RTN harmonics use a specified time period and phase origin at the first
boundary. Intervals include their left endpoint. The default forecast drops
the empirical terms at the last boundary. Explicit `continue_last` advances
the phase using the final coefficients. Neither choice adds process noise.
`SurfaceFacet.optical_fractions` sets specular and diffuse reflection with
the remainder absorbed. Lift is optional. Planetary albedo and IR use a
uniform disk approximation. `SolidBodyTide` adds real degree-two response
to each specified source. Avoid duplicating tides already in a gravity
product. `MarsThermosphere` adapts a user-supplied density provider.
`AtmosphericProfiles` interpolates log density along a supplied ground track
without extrapolating. Record the source, time, rotation and coverage of
each input. No atmosphere coefficients or spacecraft geometry are inferred.

## Checking derivatives and issuing predictions

* Use `check_central_steps` in `sim.estimation.derivative_checks` on the
  complete nonlinear measurement function, or `compare_design_matrices`
  on two whitened maps with identical rows and columns. Both compare rank,
  column changes, the scaled pseudoinverse and, for full column rank,
  covariance changes normalized by the larger standard deviations. Stable
  rank deficiency still requires an observability review. For the generic
  batch solver set `jacobian_scheme="central"`, `jacobian_step_native` and
  `derivative_tolerance` to require a symmetric final check at two widths.
* For transmit ramps pass `parameters=history.names` and supply endpoint
  `partials_at` in that order. `geometric_partials_hz` differentiates the
  retarded ramp limits. Media and clock corrections are recomputed in the
  nonlinear count but treated as fixed in this derivative. Check against
  full count differences. `freeze_load_gradient=True` also drops state
  gradients of additional forces from the variational equations.
* Use `history.covariance_at(t, fit.covariance)` for a state prediction.
  For radio predictions pass the full fit-epoch derivatives and noise
  matrix to `issue_held_counts`. Supply unique IDs with training stop times
  and held start times on one clock. The function checks the cutoff and
  guard, and retains shared parameter uncertainty across counts. Freeze the
  predictions, input identities and settings before calling
  `issued.score(observations, arc_id=...)`. Count a correlated arc once.
  An accurate fit or a single withheld arc cannot establish population
  coverage. See `sim/tests/test_planetary_arc.py` for executable examples.

## Calibrating forces and checking what the tracking constrains

Build one `ArcParameters` layout spanning both the training and forecast
intervals. Put a boundary at the prediction cutoff. Use the same order for
the state, physical multipliers, empirical terms and every derivative.
The following pattern uses a training design evaluated at `trial` and
independent measurement standard deviations in `sigma`.

```python
from sim.estimation.arc_calibration import calibrate_arc
from sim.estimation.arc_observability import analyze_arc_observability
from sim.estimation.arc_process_noise import orbit_arc_prior

prior = orbit_arc_prior(layout, state_and_scale_covariance, spectra, correlation_time_s=tau)
report = analyze_arc_observability(
    H_train, layout.names, measurement_covariance=sigma**2,
    parameter_scales=steps, prior_covariance=prior,
    nuisance_names=layout.names[:6], force_names=layout.scale_names,
)
fit = calibrate_arc(
    layout.names, trial, original_mean, prior, observed_train,
    computed_train, H_train, sigma=sigma,
)
state, state_covariance = fit.predict(state_at_trial, state_partials)
counts, joint_covariance = fit.predict(
    counts_at_trial, count_partials, noise_covariance=independent_count_noise,
)
```

* Supply one positive native step per column, a vector of standard deviations
  and a joint prior for the six Cartesian components and physical scales.
  Position uses km, velocity km/s and scale multipliers are dimensionless.
  Exact zero variance fixes a component. The three spectral density matrices
  in `spectra` correspond to constant, sine and cosine terms. Each is a 3×3
  RTN matrix in (m/s²)² s. With zero correlation time, divide this density
  by each interval duration to obtain its coefficient covariance. For
  positive time the stationary exponential kernel has amplitude density
  divided by twice the correlation time. Its integral correlates intervals
  on both sides of the cutoff.
* Compare the design with and without empirical terms. The separation
  fraction measures the component of each scaled, whitened column outside
  the span of all other columns. Inspect absolute residual norms as well.
  Omit fixed and future-only columns from a data-rank check. In
  `select_force_subset`, list every required column as a nuisance parameter.
  Selection is a diagnostic. Prior constraints can stabilize a fit even
  when tracking cannot distinguish two forces.
* To test a model where empirical coefficients are independent of the state
  and physical scales **a priori**, let `B` be their training columns and
  `Q` their joint prior. Analyze only the state and physical columns with
  measurement covariance `R + B @ Q @ B.T`. This marginalizes the random
  accelerations. Use the original `R` in the joint fit. A small projected
  norm after marginalization warns that the inferred force depends on its
  prior. A variance reduction alone cannot establish physical accuracy.
* Each call makes one local correction. Repropagate with ONP at each new
  trial, retaining the original prior and mean. Check the change in computed
  training measurements and predicted state. Record any convergence failure.
  Recompute the nonlinear forecast at the accepted solution. A robust fit
  using iteratively adjusted weights gives only a local covariance conditional
  on those weights.
* For a forecast from an already estimated state with a separate, independent
  acceleration process use `correlated_acceleration_state_covariance` or
  `joint_innovation_covariance_with_correlated_acceleration` in
  `sim.estimation.arc_process_noise`. Never add again the uncertainty of
  terms already carried through the joint fit. Keep the full cross-count
  covariance when scoring a pass and report reference trajectory ancestry.

For an iterated solve with independent measurement noise, use
`fit_correlated_arc` in `sim.estimation.arc_fitting`. Its propagation and
training callbacks follow `fit_planetary_arc`. Propagate through the check
epoch on every iteration. For example, with a 0.5 m position tolerance
and a training correction threshold of 0.05 standard deviations, use

```python
from sim.estimation.arc_fitting import fit_correlated_arc

solution = fit_correlated_arc(
    layout, initial_state, prior, observed_train, sigma, propagate, observe,
    check_time_s=forecast_epoch_s, position_tolerance_km=0.0005,
    correction_tolerance_sigma=0.05, huber_scale=2.5,
)
if not solution.converged:
    raise RuntimeError(f"Review the remaining corrections {solution.iterations}")
prediction = solution.history.state_at(forecast_epoch_s)
covariance = solution.history.covariance_at(forecast_epoch_s, solution.covariance)
```

These thresholds are illustrative. Choose them before scoring. Omitting
`huber_scale` uses Gaussian weights. The returned `solution.values` are
the last propagated parameters. The additional local differential
correction in `solution.local` is used to assess convergence. The check
does not compare against a future measured position.

## Screening counts before estimation

Define the receiver, integration interval, training cutoff and quality policy
before inspecting residuals. For a preassigned window of one-second two-way
ODF records, check source validity, saturation, continuity, link configuration,
steps and second differences before averaging.

```python
from sim.estimation import aggregate_two_way_count

count = aggregate_two_way_count(
    rows, duration_s=60, max_step_hz=step_limit,
    max_second_difference_hz=curvature_limit,
)
audit = count.quality.to_dict()
if count.frequency_hz is None:
    rejected.append((count.source_records, audit))
else:
    accepted.append(count)
```

A failed window stays on the record. Never replace a missing second with
another one. Add a `TwoWayDopplerQualityIndex` as `receiver_index` together
with `median_limit_hz` to require matching station diagnostics. Retain its
flags in `count.receiver`. The station's prediction can share inputs with
the orbit estimate. Report unedited scores and any predeclared subset.

For other integrations use `screen_mro_odf_records`,
`screen_tnf_observations` or `screen_source_records` with an explicit
adapter from `sim.estimation.source_quality`. Pass the same original rows
in the same order to `report.aggregation_spans(rows)`. Preserve the
individual decisions and keep each output span separate.

## Specifying the spacecraft and its environment

`SpacecraftMacromodel.from_source` in `sim.dynamics.planetary.macromodel`
reads a mapping or local JSON file. The file describes static geometry.
Keep the source hash and the conventions of every callback with the study.

```python
from sim.dynamics.planetary import SpacecraftMacromodel, prepared_atmosphere_callbacks

geometry = SpacecraftMacromodel.from_source({
    "schema": "oel.spacecraft_macromodel.v1",
    "mass_kg": 250.0,
    "facets": [
        {"normal_body": [1, 0, 0], "area_m2": 2.0,
         "optical_fractions": [0.1, 0.2], "reradiate_absorbed": True}
    ],
})
density, wind = prepared_atmosphere_callbacks(
    atmosphere, body_to_inertial_at=planet_rotation,
)
surface = geometry.to_surface_force_model(
    density_at=density, wind_body_at=wind, body_rotation_at=planet_rotation,
    body_to_inertial_at=vehicle_rotation, sun_position_at=sun_position,
)
```

Use this surface in `OrbitForces`. Supply the body's angular velocity for
co-rotation when appropriate. The prepared atmosphere owns the altitude
datum, sampling and coverage checks. The two optical fractions are specular
and diffuse. Instantaneous reradiation returns absorbed energy from the
illuminated face with a Lambertian distribution. It neglects thermal lag.
For moving parts supply a trusted `SurfaceFacet.articulation_at` in Python.
The facet model does not infer mutual shadowing from normals and areas.

By default, drag scales with projected area and lift uses each plate
normal. For coefficients referenced to the **full** area of the windward
faces, pass `aerodynamic_convention="windward_area"` when building the
surface. Only faces with positive incidence contribute. Positive lift
follows the body lateral axis crossed with the unit relative velocity,
toward negative body Z for velocity along positive body X. This reference
convention can jump as a panel crosses grazing incidence. Use it only
with compatible coefficients and check sensitivities at sign changes.

For a spatially varying planet, supply `PlanetaryRadiationPanel` entries
in `planetary_radiation_panels`, the planet center and a body-to-inertial
panel rotation. Panel centers are in km and emitting areas in square metres.
Choose one source per radiation component to avoid double counting with the
disk model. Check convergence with panel size and verify eclipse geometry.
A matched force comparison requires the same epoch, state, illumination,
attitudes, density, relative wind, projected area, optical laws and mass.

## Handling maneuvers

Use `read_nav018_sff` and `SmallForcesSchedule.for_forecast` from
`sim.estimation.small_forces`. Supply ET and UTC conversions to the same
clock, the issue time and actual file availability. Preserve both source
and parsed-record digests. Overlaps are rejected by default. Reconstructed
firings discovered later support a separate retrospective replay.

For an inertial impulsive solve, build a `ManeuverSchedule` of
`ManeuverEvent` objects from `sim.estimation.arc_maneuvers`. Specify
velocity increments in km/s, their covariance in squared km/s and optional
timing sigma in seconds. Supply `propagate_maneuver_sensitivities` with
an ONP callback taking state, duration and start time. Samples at a
fixed event include the jump once. Keep timing perturbations away from
measurement epochs. The time derivative of a zero nominal impulse carries
no timing information. Project event and initial sensitivities through
the measurement model in the same parameter order, then apply
`fit_maneuver_schedule` or include the columns in the joint fit below.
Avoid applying the same firing through two paths.

`detect_unscheduled_maneuvers` checks jumps in a six-state residual
history. Provide joint epoch covariance when errors share a common fit.
A candidate from `recover_maneuver` still needs a new orbit fit and
independent downstream checks. A tracking discontinuity alone cannot
identify a firing.

## Carrying an estimate from pass to pass

Use `ArcPosterior` for sequential conditioning with a shared parameter
vector. Start with position and velocity, followed by named force scales,
correlated acceleration coefficients, receiver offsets and execution errors.
Include future coefficients in the prior when they correlate with earlier
ones. All times below share one absolute study origin.

```python
from sim.estimation.arc_sequence import ArcPosterior

estimate = ArcPosterior(context_id, epoch_s, names, prior_mean, prior_covariance)
for block in chronological_passes:
    estimate = estimate.condition_pass(**block)
    snapshot, digest = estimate.checkpoint()
    save_checkpoint(snapshot, digest)

restored = ArcPosterior.restore(snapshot, context_id=context_id, expected_digest=digest)
next_arc = restored.advance_history(
    history, elapsed_s, linearization=trial, retire=completed_terms,
)
```

Each block supplies a unique `pass_id`, unique `sample_ids`, integration
`starts_s` and `stops_s`, `cutoff_s`, `names`, `observed`, `computed`,
`design`, and either `sigma` or `noise_covariance`. Set `linearization`
when the design was evaluated away from the current estimate. Keep
correlated measurement errors together or represent their cause as a shared
parameter. For nonlinear iteration, restart from the same pre-pass prior
on each trial. Assimilate the block only once.

Bind the context to spacecraft, frame, center, units, clock and model
versions. Retain the digest separately. The ONP history starts at elapsed
zero at the posterior epoch. Propagating to the next epoch retains the full
cross-covariance of surviving parameters. Use `advance` with an explicit
rectangular transition to add or retire parameters. Add only independent
new process uncertainty. Check the first-order approximation against
nonlinear repropagation when the carried correction is large.

## Locking and checking forecasts

```python
from sim.estimation.arc_qualification import (
    ArcMetricGate, ArcQualificationProtocol, lock_arc_forecasts,
    score_locked_arc_forecasts,
)

protocol = ArcQualificationProtocol(
    regime="mars-orbiter", horizon_s=21600, minimum_independent_issues=100,
    evidence_class="independent_state_reference", require_partition_integrity=True,
    require_source_digests=True, reference_ancestry_policy="independent",
    metric_gates=(ArcMetricGate("coverage", 0.92, 0.98),
                  ArcMetricGate("mean_nees", 4.8, 7.2)),
)
packet = lock_arc_forecasts(forecasts, protocol, evidence_identity=forecast_id)
save_before_release(packet, packet["lock_sha256"])

# Only after independent release of the references
report = score_locked_arc_forecasts(
    packet, references, expected_lock_digest=retained_digest,
    reference_evidence_identity=reference_id, protocol=protocol,
)
```

Forecast rows identify the regime, issue, horizon, origin, forecast time,
fit and forecast sample identities, fit times, state, covariance and source
digest. References must join exactly once to each case. Supply reference
ancestry, covariance and a justified dependence model, including cross
covariance if shared. A digest detects changes relative to a retained
value. It does not prove when the record was made.

The example tests the 95% six-state region and **total** mean NEES
(six times the per-dimension bounds). Uncertainty intervals use independent
issues. Counts in a pass do not increase the number of independent orbits.
Score held radio data separately using the joint innovation covariance.
Keep synthetic truth, comparison with a related orbit product and
independent flight qualification as distinct evidence classes.

## Neutral atmosphere along a planetary radio leg

Use `sim.estimation.neutral_atmosphere_path` for a first-order excess path
through an exponential neutral atmosphere. In a `LegDelayCorrection` callback,
subtract the planet's position from each endpoint position at its own event
time. Rotate both vectors into the same pole-aligned axes. Supply the two
radii and scale height in kilometres and the dimensionless surface value of
`n - 1`. Add the returned `delay_s` once to that leg's propagation delay.
Set `initialize_geometric=True` on the correction so each leg first
converges with the fixed delay. This avoids evaluating a domain-limited
profile on the initial simultaneous trial. The same iteration limit covers
both stages. The count integrator evaluates each leg at both count boundaries. A constant
path offset and a change in path length have different Doppler effects.

The minimum height uses similar spheroids and an equatorial height coordinate.
The integral follows a finite straight segment with linear motion of the
planet's centre. Contributions beyond 50 scale heights are neglected.
The default lower bound is zero. Only use a negative bound with separate
evidence of terrain clearance and valid profile coverage. The routine does
not establish visibility, trace bent rays or include ionospheric effects.

The geometric partials exclude these delay derivatives. To propagate an
uncertain refractivity, difference the complete count with and without the
profile, keeping orbit, ramps and other corrections fixed. For a small
fractional scale error this difference gives a sensitivity column. Use one
column for counts sharing a scale, including across a forecast boundary if
appropriate. Estimate it jointly with orbit and force parameters or propagate
its prior covariance as a correlated contribution, never both for the same
uncertainty. Check linearity and assess geometry derivatives separately near
the limb. These assumptions need independent validation before flight use.

## Simultaneous intersatellite measurements

Use `sim.estimation.project_intersatellite_observation` for two Cartesian
states at **the same epoch** in the same inertial frame. Supply a joint
12 by 12 covariance in the order `[r_A, v_A, r_B, v_B]`, in km and km/s.
The result contains geometric separation and separation rate, their 2 by 12
Jacobian and the projected 2 by 2 covariance. A positive rate means that the
spacecraft are moving apart.

For example, a common translation of both spacecraft leaves their separation
unchanged. The relative covariance is `P_AA + P_BB - P_AB - P_BA`. Dropping
the off-diagonal blocks can therefore give misleading uncertainty even when
both single-spacecraft solutions are accurate. Include the optional
`measurement_covariance` only for independent measurement errors. Shared
errors between measurements and estimates require a joint model.

A raw crosslink can also contain light time, antenna offsets, clock terms
and a range ambiguity. Model those effects separately or use a corrected
product with a documented simultaneous convention. Averaged range rates
require modelling the measurement interval. This instantaneous projection
alone does not predict a raw carrier count.

## Paired downlink Doppler

`sim.estimation.separate_downlink_doppler` uses two simultaneous
observed-minus-computed counts in Hz. Match the same spacecraft and
stations, count boundaries, timing, sign and reference conventions first.
Resolve oscillator ramps, link ratios and channel-specific instrumentation
in the underlying measurement model. Pass the corresponding physical
downlink frequencies in Hz and the full residual covariance in Hz².
For example, errors in the common orbit prediction can correlate both
residuals.

For each carrier frequency `f_i`, the model is
`residual_i / f_i = common + dispersive_first * (f_1 / f_i)^2`.
Both outputs are fractional frequency shifts. The returned covariance uses
this order. The Jacobian maps residuals in Hz into those two components
and can also project correlations between epochs.

Use `uplinks_hz=None` for a one-way transmission. For coherent links,
supply the same uplink frequency twice after verifying a common signal.
Uplink dispersion then remains in the common term. Two distinct uplinks
and two distinct downlinks can leave three unknown components. Resolving
them needs another independent observation or a separate physical constraint.

## Joint tracking and observable state directions

Use `solve_joint_tracking_update` for one linearized batch around a prior.
Stack each spacecraft state and any nuisance parameters in a single vector.
Supply observed minus computed measurements, derivatives of the computed
measurements, and full positive definite prior and measurement covariance
matrices. The caller owns the linearization, units, data editing, epoch and
any nonlinear iteration. The update assumes prior errors are independent of
the measurement errors.

For two Cartesian states, place A before B. Carry shared uncertainties in
the off-diagonal blocks. Use `project_intersatellite_observation` at each
simultaneous observation and multiply its Jacobian by the transition from
the estimation epoch. A range ambiguity, antenna offset or common clock
requires its own model. A range rate and a range derived from the same
phase data can carry strongly correlated errors.

The solver factors both covariances and computes singular values of the
prior-scaled, noise-whitened design. The square of a singular value measures
the data information relative to the prior in that direction. The columns
of `directions` map these modes back into physical coordinates. A retained
mode has posterior variance fraction `1 / (1 + s**2)`. A rejected or
unobservable mode retains its full prior variance. The default retains all
numerically resolved modes. Set `minimum_information` before evaluating
withheld measurements. A threshold of 1 keeps directions where the data
supply at least as much information as the prior.

For correlated errors across a forecast boundary, use
`forecast_joint_tracking`. Its covariance argument for measurement errors
orders the training rows first, then future rows. The following example
models two scalar position corrections and one future difference. The
first two measurements share some noise with the third.

```python
import numpy as np
from sim.estimation import forecast_joint_tracking

forecast = forecast_joint_tracking(
    innovation=[0.2, -0.1],
    design=np.eye(2),
    prediction_partials=[[-1.0, 1.0]],
    prior_covariance=[[2.0, 1.5], [1.5, 2.0]],
    measurement_covariance=[
        [0.10, 0.02, 0.01],
        [0.02, 0.10, 0.03],
        [0.01, 0.03, 0.05],
    ],
)
posterior_state_change = forecast.update.correction
predicted_difference_change = forecast.correction
predicted_difference_sigma = np.sqrt(forecast.covariance[0, 0])
```

Supply only training innovations. The forecast uses future geometry and
noise assumptions without reading future measured values. Add the total
correction to the prior prediction. When propagating the updated state and
recomputing the measurements, add only `forecast.noise_correction`.
Adding the total correction again counts the state update twice.

Use `score_correlated_innovations` on the withheld observations after
freezing the prediction. A passing measurement consistency test cannot
establish state accuracy if the reference orbit has unknown uncertainty
or reuses the measurements. Report both the unadjusted trajectory
comparison and any predicted instrument correction.

## Comparing joint tracking histories

Use `sim.estimation.joint_tracking_arc.forecast_tracking_arc` to compare fit
durations against the same forecast interval. Propagate the nominal trajectory
and measurement partials from one prior epoch. Keep that prior, the cutoff,
the shared error sources and the future geometry fixed. Change just
`fit_start_s` to isolate the information supplied by earlier measurements.

This example uses simultaneous position observations of two objects and a
later observation of their difference. A shared offset affects both absolute
measurements and cancels in the difference. An additional error on the first
link persists across the forecast boundary. The numbers illustrate units of
metres and seconds.

```python
import numpy as np
from sim.estimation.joint_tracking_arc import TrackingErrorSource, forecast_tracking_arc

inputs = dict(
    innovation=[0.2, -0.1, 0.05],
    design=[[1, 0], [0, 1], [-1, 1]],
    prediction_partials=[[1, 0], [-1, 1]],
    prior_covariance=[[2, 1.5], [1.5, 2]],
    measurement_covariance=np.diag([0.1, 0.1, 0.01, 0.1, 0.01]),
    training_epochs_s=[0, 0, 600],
    prediction_epochs_s=[1200, 1200],
    cutoff_s=900,
    valid=[True, True, True],
    extra_sigma=[0.2, 0, 0],
    sources=[
        TrackingErrorSource([1, 1, 0, 1, 0]),
        TrackingErrorSource([0.2, 0, -0.2, 0.2, -0.2], correlation_time_s=300),
    ],
)
short = forecast_tracking_arc(**inputs, fit_start_s=300)
long = forecast_tracking_arc(**inputs, fit_start_s=0)
assert short.forecast.update.retained.sum() == 1
assert long.forecast.update.retained.sum() == 2
```

Supply a training availability epoch for each scalar row and keep the full
count interval on the training side of the cutoff. Use a common time origin.
Inputs can be interleaved or grouped by link. Covariance and source loadings
must follow input order, with all prediction rows last. Future measurements
are excluded from this interface. Incorrectly using future data to construct
the prior, quality flags, loadings or geometry can still bias a comparison.

The base covariance can include filtered observations and their integrals.
Each independent source adds the outer product of signed loadings, multiplied
by `exp(-abs(t_i - t_j) / correlation_time_s)` for a time-varying source.
Use one source per independent disturbance. Avoid double counting a source
already present in the base covariance or estimated as a state parameter.

A false training flag excludes the row. An extra standard deviation increases
only its independent error variance. The optional `conditional_limit` applies a
single simultaneous check using each training row's discrepancy given the
others under the prior model. For a discrepancy of magnitude `z` above limit
`b`, it adds `((z/b)**2 - 1)` times that row's conditional variance. Multiple
outliers can influence one another. Inspect `training_indices`, `conditional_z`
and `added_variance` together. Use independent observations to evaluate the
resulting uncertainty, particularly with data-dependent quality decisions.

The result's `forecast` follows the same linearization and covariance
conventions as `forecast_joint_tracking`. For nonlinear replay, propagate the
updated state and then apply only `noise_correction` to the recomputed
observable. Compare trajectory-only and conditional errors separately.
Increasing the retained rank does not establish prediction accuracy.
