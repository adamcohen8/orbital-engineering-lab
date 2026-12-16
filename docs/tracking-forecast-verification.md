# Forecast verification for tracking OD

`sim.estimation.forecast_verification` scores a frozen orbit forecast against
states that were not supplied to the estimate.  It is an auditor-side helper:
it does not fit a state, tune process noise, select an edit, or silently use a
future observation.

The workflow is:

1. Fit and issue an estimate at a declared cutoff.
2. Save only the predicted states/covariances and an independently produced
   reference at the requested future epochs.
3. Call `score_forecast` with the fit and forecast sample identities.  The
   partition gate requires every forecast epoch to be strictly later than the
   issue time and disjoint from the fit IDs.
4. Inspect endpoint error at each horizon and interval RMS from the cutoff to
   that endpoint.  Position errors are reported in metres, velocity errors in
   metres/second, and position components are also resolved in radial,
   in-track and cross-track (RTN) coordinates.
5. Re-run `reconstruct_forecast_report` on the saved packet.  The replay does
   not import or call an estimator and records a SHA-256 digest of the packet.

For covariance studies, the scorer reports position NIS and full-state NEES.
Reference covariance and estimate/reference cross-covariance are optional in
the descriptive scorer, but they are required before claiming consistency
against an uncertain reference.  `assess_empirical_forecasts` keeps a result
descriptive until the declared minimum number of disjoint forecast units is
available (100 by default).  Many timestamps from one spacecraft arc are not
100 independent units.  A single real arc can therefore support a useful
forecast comparison while remaining unavailable for population covariance
qualification.

For the frozen multi-member G protocol, `as_qualification_records` adapts one
array packet to the authoritative `sim.estimation.forecast_qualification`
owner, and `qualify_with_protocol` delegates the final requirements,
containment and requirement-margin verdict there.  The adapter preserves the
arc identity; it does not manufacture independent members from adjacent
timestamps.  The empirical helper also requires the 100-member floor and an
explicit estimate/reference cross-covariance when reference uncertainty is
used.  Unknown dependence is reported as unavailable rather than treated as
zero.

The public control is reproducible with:

```bash
python examples/tracking_od/forecast_verification.py outputs/forecast.json
```

It uses the deterministic spaceborne-GNSS geometry fixture and is explicitly
labelled a synthetic control.  The real Swarm-A receiver study uses the same
partition and replay contract at 1, 6, 12, 24 and 48 hours.  Its ESA reduced-
dynamic comparison shares receiver measurements, so it is an empirical
comparison under stated conventions, not independent truth or a product-level
accuracy qualification.  A disjoint receiver arc and characterized reference
uncertainty remain required for the latter.

With the pinned permitted Swarm-A assets, the private real-arc reproduction is
run by the checked-in driver (the output directory must be new):

```bash
python -m validation.v160_real_gnss_forecast \
  /path/to/v160-gnss/assets /path/to/output \
  --source postprocessed --mode code
```

The matched phase case uses `--source postprocessed --mode phase`; the causal
broadcast comparison uses `--source broadcast --mode code`.  Keep those runs
in separate output directories because the driver refuses to overwrite an
existing study.

The driver records the receiver/product/reference roles, checks the reference
SP3 frame and GPS time declaration, records the fit cutoff and accepted update
count, and writes both the forecast packet and estimator-free audit.  The
future SP3 rows are scored only after the cutoff; they are never assimilated.

## Compare reported uncertainty with realized errors

Use a common Cartesian frame, epoch and native units. With an uncertain
reference, supply both marginal covariances and the cross block
`C = Cov(estimate error, reference error)`. The scorer checks the complete
joint covariance and uses `P + R - C - C.T`. The cross block can be asymmetric.
Supply a zero block only when independence is justified. Missing dependence
makes normalized errors unavailable. With only an estimate covariance,
normalization uses that estimate alone and cannot establish empirical coverage
against an uncertain reference. Each endpoint retains the formal RTN standard
deviations and position root sum of variances in metres.

For [independent OD trials](tracking-od-trials.md), run

```bash
python -m sim.review.od score-trials outputs/od-covariance-trials/od_covariance_trials.json
```

The reviewer checks the saved packet and recomputes coverage at every filtered
and smoothed epoch and every forecast duration from the issued filter state.
The last smoothed state has the same information as the last filtered state.
Within each group, compare the realized position RMS to the square root of the
mean trace of the position difference covariance. The ratio includes bias.
Inspect all three bias components and the corresponding velocity statistics.
A ratio near one can hide directional errors. The family of tests covers the
regimes, epochs, coordinates and ellipsoids together.

Use `python -m sim.review.od score-coverage population.json` to replay one
[coverage population](tracking-covariance-coverage.md) with an explicit
`evidence_class`, serialized `protocol`, `unit_ids`, `errors` and `covariances`.
Retain the identities of development arcs and the reference and cross blocks
when applicable. A replay digest identifies the input. Independent origins
and the reference error model still require a study-level audit.

## Correlated held-out observations

Use `joint_innovation_covariance` to project the issuance covariance through a
sequence of interval transitions, process increments and measurement
Jacobians. Supply the full additive measurement noise matrix in observation
order. This construction assumes independent process increments and no
feedback from the held-out observations. Shared noise may be represented in
the state or the additive matrix. Count each source once.

For example, two future scalar residuals with a shared prediction error can
be saved as `arc.json`.

```json
{"arc_id":"pass-A","sample_ids":["a","b"],"innovations":[1.1,0.9],
 "joint_covariance":[[2.0,1.0],[1.0,2.0]]}
```

Run `python -m sim.review.od score-innovations arc.json`. The output includes
the marginal standardized residuals, the jointly whitened sequence, its
squared length (joint NIS), and both chi-square tails under a frozen Gaussian
prediction model. A very small value can signal excess modeled uncertainty.
The lag-one statistic is descriptive. This sequence contributes one arc.
