# Uncertainty calibration and verification

`sim.estimation.uncertainty_verification` is the evidence boundary for a
frozen forecast covariance. It does not propagate an orbit, estimate a state,
or turn timestamps within one run into independent samples. The numerical
owners remain `process_noise_calibration`, `covariance_calibration`,
`forecast_verification`, and the applicable dynamics/measurement owners.

## Statistical unit and split

The unit is a named independent arc, trial, or generated history. An adjacent
epoch in one arc is not an additional qualification member. A caller supplies
one error row and one complete covariance matrix per unit, plus a non-empty
calibration envelope such as regime, horizon, force model, sensor profile and
clock treatment.

```python
from sim.estimation.uncertainty_verification import calibrate_uncertainty_profile

packet = calibrate_uncertainty_profile(
    errors,
    forecast_covariances,
    unit_ids=arc_ids,
    development_ids=training_arc_ids,
    envelope={"regime": "LEO", "horizon_s": 600.0, "sensor": "range-rate"},
    probabilities=(0.5, 0.9, 0.95, 0.99),
    alpha=0.01,
    family_test_count=4,
    minimum_verification_members=100,
    maximum_interval_width=25.0,
)
```

The implementation requires at least 20 distinct development units. The
held-out IDs must be disjoint from development IDs. The profile is fit only
on development errors and is applied unchanged to held-out errors. The packet
stores the selected held-out arrays as a replay fixture; production callers
may retain the same evidence in a separate immutable artifact instead.

`fit_scale_profile` and `apply_scale_profile` remain the single scalar-profile
owner. This module wraps them and adds the split, envelope, evidence digest and
verification policy; it does not implement a second calibration algorithm.

## Covariance and reference dependence

`covariances` must be the complete error covariance for the forecast being
checked. If the reference trajectory is uncertain, supply both
`reference_covariances` and `estimate_reference_cross_covariances`. The module
forms

\[
P_{e-r}=P_e+P_r-C_{er}-C_{er}^{T}
\]

and checks the joint estimate/reference covariance before using it. Missing
cross-covariance is not silently treated as independence. The packet records
whether reference uncertainty was included. The resulting effective covariance
is scaled once; it is not passed through the reference calculation again.

## What the result means

`verification.summary.assessment` is the maintained Gaussian consistency
assessment. It reports NEES, bias, negative log likelihood, nominal
containment fractions, and finite-sample acceptance counts for every declared
probability level. `verification.summary.intervals` reports two-sided
ellipsoidal coordinate widths for each level, with per-unit, mean and median
values. `summary.width_check` compares every reported coordinate width with
the declared useful-width limit.

The packet freezes the nominal levels, family-adjusted alpha, minimum member
count, acceptance count bands at that minimum, and useful-width limit. A later
call to `verify_uncertainty_profile` cannot change those policy values; a
mismatch is rejected as a policy error. A `verified_consistent` result means
the supplied finite sample passed the declared Gaussian checks and width gate.
`verified_inconsistent` means at least one check failed.
`descriptive_insufficient_independent_units` is an explicit evidence
limitation, not a pass or a probability claim. When no useful-width limit was
declared, the status is `verified_unqualified_no_width_limit`: coverage is
reported, but coverage alone cannot qualify the interval.

`qualification_ready` is true only when the held-out count, Gaussian checks,
and declared width gate all pass. It is still not operational qualification:
the scope is Gaussian calibration at the declared envelope and horizons.
The `coverage_claim` field deliberately says that an adequately powered,
regime-specific calibration study is required before making a general
probability claim. A sensitivity sweep, a wide interval that always contains
truth, or repeated timestamps in one arc cannot establish coverage.

## Integrity and replay

The profile has its own checksum from `fit_scale_profile`. The outer packet has
`calibration_sha256` and `packet_sha256`. `verify_uncertainty_profile` rejects
profile, envelope, development-reuse, covariance-shape, reference-dependence,
and checksum violations. `replay_uncertainty_verification(packet)` recomputes
the held-out assessment from the saved arrays without fitting or propagating.
This provides a small independent audit route for reports and CI fixtures.

## Required controls

Every advertised regime should retain at least these controls:

* a nominal correlated example with an analytically known covariance, including
  a common clock term or other explicitly shared source;
* an independently seeded Monte Carlo comparison at each reported horizon;
* a double-counted source and a missing cross-time term, which must be rejected
  or lose calibration;
* an under-covering covariance and an over-wide covariance as negative controls;
* a dedicated process-noise training split and disjoint confirmation arcs;
* weak geometry, non-positive-definite covariance, stale envelope and
  insufficient-member cases, all of which remain unavailable or failed rather
  than being dropped.

The focused regression tests in
`sim/tests/test_uncertainty_verification.py` exercise the split and minimum
gate, analytic interval widths, held-out replay, profile/envelope integrity,
under-covering and over-wide negative controls, uncertain references with
cross-covariance, JSON-safe evidence, and fail-closed invalid inputs.
