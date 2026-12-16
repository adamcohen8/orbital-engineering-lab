# Reviewing an orbit determination result

Start with `python -m sim.review.od examples`. It prints a resource root, examples
and guides available with this installation. Resolve the example paths below
relative to that root. Use a writable working directory for all outputs. Keep an
unchanged copy of each issued product and its SHA-256 from a trusted channel.
Review packets are JSON data. No command in a packet executes during inspection.

## Inspect a forecast without rerunning estimation

With the installed Python active, this example uses a separate unperturbed
trajectory to evaluate a rotating Earth–Moon forecast. The synthetic case
compares position error against a 200 m threshold and the propagated formal
uncertainty every ten minutes. Margin samples are thirty minutes apart.

```sh
OEL_ROOT=$(python -c 'from sim.installation.resources import resource_path; print(resource_path("docs", "tracking-od.md").parents[1])')
python "$OEL_ROOT/examples/tracking_od/od_review.py" > orbit.json
python -m sim.review.od inspect orbit.json
python -m sim.review.od verify orbit.json
python -m sim.review.od plot orbit.json orbit-figures
python -m sim.review.od verify orbit.json --figures orbit-figures
```

Check that the origin is the barycenter, the axes rotate, and the time scale
is ideal model seconds. The last plotted margin is negative in this example.
The output directory must be new. `figures.json` holds the frame, reference,
uncertainty definition, plot columns, units, source rows and image digests.
Use `--sha256 HEX` with `verify` to compare the review packet with an
independently retained digest. Unpinned checks detect internal inconsistencies.
A local hash cannot authenticate the producer, prove the picture depicts its
recorded rows, or attest to the accuracy of the source observations.

## Review a specific issued Earth solution

Generate a trusted synthetic continuous problem, validate, compare a batch
fit with sequential estimation, and extract the first solution vintage.

```sh
python "$OEL_ROOT/examples/tracking_od/maneuver_tracking.py" problem.json
python -m sim.pro_tracking_od validate-continuous problem.json
python -m sim.pro_tracking_od batch-continuous problem.json --output batch.json
python -m sim.pro_tracking_od run-continuous problem.json --output-dir issued
python -m sim.review.od from-issued issued --index 0 --solution filtered > filtered.json
python -m sim.review.od from-issued issued --index 0 --solution smoothed > smoothed.json
python -m sim.review.od compare filtered.json smoothed.json
python -m sim.review.od from-issued issued --index 0 > forecast.json
python -m sim.review.od plot forecast.json forecast-figures
python -m sim.pro_tracking_od replay-continuous issued --output-dir replay
```

The last command re-executes the estimator. Reading the issued ledger and
verifying the packet are separate operations. Retain `issued` to audit
exclusions, rejected rows, full covariance, command histories and per-epoch
smoothing horizons. Follow [the revision procedure](tracking-od.md#correcting-a-previous-solution)
to append or correct data and extract a second vintage. Compare products at
identical epochs only. Smoothed states include later information. Use the
original issued forecast for a causal decision. Filter innovations retain
their original timing even in a smoothed report.

## Supply another trajectory

Use `sim.review.od.make_packet` with a list of dictionaries. Each dictionary
contains `estimate` from `CartesianEstimate.to_dict()` and a matching
`reference_position_km` three-vector or null. Use one origin, axes, clock,
epoch, reference, direction convention, inference mode and model provenance
per arc. The portable format retains the marginal six-state covariance.
Keep augmented state, inter-object covariance, timing corrections, branch
sets and checkpoint evidence in their original products. This projection
cannot initialize a joint estimator. Use a supported Earth interchange profile
only when its frame, epoch and covariance assumptions match the product.

`sim.review.od_plots.series` reconstructs the scalar series. Position RSS
sigma is the square root of the sum of the three position variances.
It is a distance scale. A coverage probability requires a separate calibration.
An admissible set of competing optical trajectories has different semantics
and must remain in the [optical recovery report](tracking-optical-recovery.md).

Observation plots use the OEL review renderer and separate components, units
and normalization conventions. A missing pass ID stays unstated. Optional
intervals, schedules and margins use the OEL confidence renderer. Supply
positive-duration intervals and a single signed-margin requirement per
packet. Schedule rows give `case`, `cost_s`, `error_m` and boolean `feasible`.
Both plotted objectives are minimized. Preserve the common horizon, total
tracking time definition and held-out error statistic in the assumptions.

## Reconstruct a forecast against a state reference

Use this command for a frozen Earth Cartesian array packet, including the
[GNSS example](tracking-forecast-verification.md). It rebuilds the statistics
from arrays, ignoring any embedded score. An interval begins after the
forecast origin and runs through the sampled endpoint.

```sh
python "$OEL_ROOT/examples/tracking_od/forecast_verification.py" receiver.json
python -m sim.review.od score-forecast receiver.json > scores.json
```

Keep endpoint position error and interval position RMS separate. The
reference, its dependence on the fit data, and evidence for population
coverage need [separate checks](tracking-forecast.md).

## Engineer review of an issued solution

The engineer review combines retained solution records, measurement audit rows,
formal covariance growth, observability diagnostics and optional quality gates.
It does not rerun estimation. A separate forecast packet can be supplied to
keep realized accuracy evidence distinct from predicted uncertainty.

```sh
python -m sim.review.od engineer-review issued/operations/operation-000000 \
  --reference forecast.json \
  --requirements od-requirements.json \
  --output od-review
```

The output contains `review.json`, a short `summary.md`, `figures.json` and an
OEL-styled `covariance_growth.png`, `residual_groups.png` and
`innovation_nis.png` when their source records are present. Each figure has
the automated OEL plot-quality report and image digest in `figures.json`; the
report still requires visual inspection. The summary disposition is
`accepted`, `degraded`, `review_required`, `rejected`, `stale` or
`unobservable`. The operations quality owner may supply an explicit policy
with `--policy policy.json --issued-at SECONDS`; the review then records that
owner's disposition and checks without replacing it with a local
interpretation.

The packet keeps formal filter/prediction covariance separate from forecast
ephemeris rows. For an operation-ledger result, `forecast_rows.rows` and
`covariance_growth.forecast` come from the immutable
`result.operational_ephemeris`, even when retained predicted filter rows are
also present. Position and rate uncertainty includes the OEL RTN projection,
and augmented states retain non-kinematic parameter sigmas and the terminal
parameter-correlation matrix. `measurement.grouped` reports station, pass,
channel and component prefit/postfit statistics from the actual
`tracking_audit.rows` layout; a missing postfit field remains explicitly
unavailable. Innovation/NIS epochs, maneuver and coverage events, and a
previous operation-vintage comparison are retained when the producer supplied
them.

When reviewing an operation directory, the command verifies the manifest's
result digest and file receipt, preserves a failed or non-issuable operational
disposition, and binds the optional previous-vintage comparison to the
manifest ancestry. A forecast reference can declare
`issued_solution_sha256` (top-level or under `binding`); the packet records
`realized.binding.status` as `verified`, `unbound` or `mismatch`. A mismatch
is rejected as invalid, while an unbound reference stays descriptive and
cannot be presented as a reference tied to this issued solution.

Every published operation also writes a non-rendered `engineer-review.json`
receipt beside `result.json`. Its packet digest and file digest are recorded in
the operation manifest and checked by `verify`; this automatic receipt is
available for every disposition, including failed and non-issuable attempts.
Rendering `review.json`, `summary.md` and figures remains an explicit analyst
action and never changes the operation ledger.

An absent reference leaves the review usable for diagnostics but keeps the
accuracy disposition at `review_required`. A formal covariance trace is a
scale for uncertainty and is not a coverage claim. A real-data comparison is
descriptive until its independent-unit protocol, reference uncertainty and
dependence are supplied.
