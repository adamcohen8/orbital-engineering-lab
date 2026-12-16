# Orbit determination in OEL v1.6.0

An orbit fit answers how well a trajectory explains the observations used to
estimate it. To test a prediction, choose a cutoff and set aside later
tracking **before fitting**. To test the reported uncertainty, repeat the
forecast on independent arcs and compare the errors with the predicted
distribution. Each step needs different evidence.

## Choose a study

| Engineering question | Start here | What the result can establish |
| --- | --- | --- |
| Can I reproduce a fit from tracking files? | [TDM study and YAML handoff](tracking-operations.md#reproduce-a-tracking-study) | A batch fit of reduced geometric observations, separate holdout predictions and a comparison of the regenerated review store. |
| How well does a low Earth orbit estimate predict later observations? | [GNSS code](tracking-operations.md#configure-a-precision-earth-fit) and [satellite laser ranging](tracking-operations.md#fit-satellite-laser-ranging-data) | Errors for the declared receiver or laser observable, sites, epochs, force model and weights. Check each forecast horizon separately. |
| Can I issue a revised estimate after delayed data arrive? | [Continuous operations](od-operations.md) and [fault cases](tracking-operations-fault-campaign.md) | Which update met the configured issue policy, which inputs changed and which product remained available after rejection. |
| Can sparse angles distinguish possible orbits? | [Optical recovery](tracking-optical-recovery.md) and [Sun-centered estimation](tracking-heliocentric.md) | How competing solutions predict later directions and how the selected branch affects an encounter. |
| Can a Mars orbiter fit predict another site's observations? | [Mars-centered example](tracking-mars-od.md) | A synthetic test using declared endpoints. A mission study needs actual station, timing, force and tracking products. |
| How much absolute position information does a crosslink provide? | [Joint cislunar fit](tracking-cislunar.md) and [model comparison](tracking-cislunar-model-comparison.md) | Which directions are observable given the prior and external fixes. Compare circular restricted three-body dynamics with ephemeris dynamics on a common geometry. |
| Does changing the central body preserve my estimate? | [State and covariance handoff](tracking-estimate-handoff.md) and [Earth–Mars continuity](tracking-earth-mars.md) | Consistency through coordinate changes, restart and revision. Trajectory accuracy requires a separate reference. |

## Read a result in order

1. **Confirm the inputs.** Record frame, origin, epoch, time scale, units,
   station and spacecraft identities, clock conventions, applied corrections
   and force settings. Keep observations excluded by quality rules in the
   accounting. Preserve both raw and screened results.
2. **Inspect the fit.** Check convergence, residuals by station and pass,
   rejected observations, and [parameter observability](tracking-covariance-review.md).
   A prior can keep a weakly observed direction stable. Check which parameters
   the data actually constrain.
3. **Score the forecast.** Use only information available at issue time.
   A smoother using later observations, reconstructed attitude or a maneuver
   history assembled after the pass can help diagnose a miss. Label such
   comparisons as retrospective. Compare against the same propagated initial
   state, observation selection and horizon. Keep the trajectory prediction
   separate from any conditional measurement correction.
4. **Check uncertainty in the right space.** For tracking, compare individual
   standardized residuals and coverage with the joint normalized innovation
   squared (NIS), including correlations within a pass. For orbit state, use
   normalized estimation error squared (NEES) and joint coverage. Include
   reference uncertainty and any shared errors. The
   [forecast verification guide](tracking-forecast-verification.md) describes
   the metrics.
5. **Decide what can be issued.** Define accuracy, uncertainty, freshness and
   rejection limits for the mission. Verify them on independent forecasts
   before relying on an [issue policy](od-operations.md#policy). Count
   independent issues, never individual measurements from one pass.

For example, a laser range can agree with the forecast while velocity
perpendicular to the line of sight remains weakly observed. Likewise, two
orbit products can agree because they share the same tracking. Report
agreement with the named product unless you can characterize its error and
dependence on the estimate. Keep [calibration](tracking-process-noise.md)
and [confirmation](tracking-covariance-coverage.md) on separate data.

## Deep-space flight limits

**Deep-space prediction and state covariance remain experimental.** OEL
provides [tracking observables](tracking-deep-space.md), [media models](tracking-deep-space-media.md),
[planetary forces](planetary-force-models.md) and
[joint estimation and covariance tools](deep-space-covariance.md).
These are building blocks for a mission-specific analysis. OEL makes no
general claim of improved flight orbit accuracy, a reliable prediction
horizon or calibrated uncertainty across missions.

- For Mars Reconnaissance Orbiter (MRO), [ODF and ramp decoding](tracking-mro.md)
  and [TNF records](tracking-tnf.md) identify counts and station conventions.
  A forecast also needs time-tagged calibration, an independently justified
  force model and [maneuver information available at issue time](tracking-small-forces.md).
  Reconstructing a count on a supplied trajectory tests the observation model.
- For a lunar pair such as GRAIL, evaluate both Earth links, inter-spacecraft
  range rate and separation individually. A longer history can constrain
  more parameter directions while degrading the next prediction. Check
  time correlations and sensitivity to older measurements. A joint state
  test needs both spacecraft's errors and their cross-covariance. A gravity
  coefficient covariance alone cannot supply those quantities.
- If the reference errors or their dependence are unknown, mark independent
  state validation **unavailable**. Keep any failed measurement tests visible.
  A common variance multiplier cannot repair a biased prediction or change
  the relative strengths of correlated error modes.

## Reproduce the public checks

With the source environment active, follow the [six demonstration studies](tracking-release-studies.md)
for receiver, network, imaging, Mars, cislunar and transfer examples. To
inspect coherent Doppler and range estimation in isolation, run this smaller
example from the checkout root.

```sh
python examples/tracking_od/deep_space_doppler.py --output outputs/doppler.json
```

This example uses synthetic observations, two fixed stations, Earth dynamics
and one estimated state component. It checks the count model and the
fit/holdout split. It cannot validate a full six-state planetary orbit.

For a second engineer, send the [resolved YAML and its declared inputs](executable-receipts.md)
for a receipt-enabled study. An `exact` comparison means the normalized
scientific evidence matched. A reproduced forecast can still miss its target.
