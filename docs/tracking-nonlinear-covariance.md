# Nonlinear covariance forecasting

`sim.estimation.nonlinear_covariance` compares three uncertainty transports
over the same maintained OEL dynamics:

1. `forecast_stm` propagates the full six-state covariance with OEL's
   variational state-transition matrix.
2. `forecast_unscented` applies a scaled unscented transform, propagating each
   sigma point through the same OEL model.
3. `forecast_monte_carlo` draws a seeded Gaussian ensemble and independently
   propagates every member with OEL. It retains the sample mean, unbiased full
   covariance, correlations, valid-member counts, and failures at every epoch.

`compare_nonlinear_covariance` reports mean shifts relative to the nominal
trajectory, position and velocity mean differences, covariance relative
Frobenius error, correlation error, independent Monte Carlo convergence, and
an independently seeded Monte Carlo holdout. Explicit holdout and convergence
tolerances produce `pass`/`fail`; without tolerances the records remain
`descriptive`. `failure_policy="record"` preserves partial sample counts and
the failing epoch/member instead of silently dropping the evidence.

The `OELCR3BPForecastModel` adapter uses the checked-in physical rotating
Earth--Moon CR3BP state and reference-STM propagators. The worked example
evaluates the large L1 northern halo and L2 NRHO seeds through 24 hours:

```bash
python examples/tracking_od/nonlinear_covariance.py
```

This is a synthetic uncertainty-transport comparison. It does not establish
empirical covariance calibration, operational accuracy, ephemeris validity,
Earth-orientation accuracy, measurement-model correctness, or mission-level
coverage. The Monte Carlo samples share the declared initial distribution and
are not independent mission arcs; the 100-member protocol minimum remains a
separate qualification requirement. Weak/high-curvature behavior is shown for
the selected CR3BP seeds, not extrapolated to ephemeris-based cislunar OD.
