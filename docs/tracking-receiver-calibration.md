# Causal receiver-history forecast calibration

`sim.estimation.receiver_calibration` is an opt-in empirical model for the
uncertainty of a future orbit-product error. It complements the physical
process-noise model. It does not change the estimator, propagator, or
measurement covariance used to produce the orbit solution.

The model uses a frozen development population of independent issue records.
Each record has an issue identifier, issue time, a proxy vector, and a later
product-error vector. For a GNSS receiver workflow, use
`build_matured_receiver_proxies` to construct the proxy from a current
receiver solution and earlier forecast states. The function only pairs a
forecast with a receiver solution after the declared horizon has elapsed.
The caller supplies the coordinate transform. OEL does not silently convert
Cartesian state differences to RTN or another local frame.

Set `include_incomplete=True` for an operational issue sequence. Rows with
`proxy=None` still receive a forecast using the matured history available at
that issue time, which preserves coverage through startup and outages.

```python
from sim.estimation.receiver_calibration import (
    build_matured_receiver_proxies,
    fit_causal_receiver_calibration,
    predict_causal_receiver_calibration,
)

training = build_matured_receiver_proxies(development_receiver_records)
profile = fit_causal_receiver_calibration(
    training,
    residual_estimator="leave_one_issue_out",
    window_days=56,
    prior_count=7,
    source="mission-receiver-archive-v1",
)
forecast_rows = build_matured_receiver_proxies(evaluation_receiver_records)
result = predict_causal_receiver_calibration(profile, forecast_rows)
```

The profile records its training issue IDs and times, source label, proxy
statistics, regression map, residual covariance, horizon and history policy.
`to_mapping()` includes a SHA-256 digest. `from_mapping()` verifies that
digest and rejects unknown fields. Prediction rejects training IDs and issue
times inside the training plus maximum-horizon gap. Target errors in the
prediction records are ignored by the prediction owner and must be held by a
separate scoring owner.

Pass the expected `source` to prediction when the input archive has a bound
manifest label. A mismatch is rejected before any forecast is produced.

The history window includes the declared `window_days` plus the maximum
maturity horizon. This keeps a forecast that matures at the edge of the
window eligible for the next issue update.

Three residual estimators are available. `sample` uses the development
residual covariance. `leave_one_issue_out` uses PRESS residuals so the fitted
regression is not evaluated on its own training residual. `purged` refits each
issue after excluding a declared time window around it. Both alternatives
remain historical sensitivity methods until their data assumptions and
independent population are accepted.

The optional finite-training correction inflates the forecast covariance for
regression leverage and residual degrees of freedom. It is intended for a
declared sensitivity, not an automatic production setting. A passing model
screen is conditional on the supplied product and independent issue records.
It does not qualify complete six-state flight covariance or establish an
operational accuracy guarantee.

## File-backed receiver operations replay

For a daily operations study, use the public example
[`examples/tracking_od/receiver_operations.py`](../examples/tracking_od/receiver_operations.py).
It accepts a portable, sealed `oel.receiver_operations.campaign.v1` JSON
packet. The packet contains the calibration model, issue dates and timestamps,
forecast inputs, any already-derived issue-time proxy, source receipts and the
declared coordinate convention. It must not contain `errors_m`, truth states,
SP3/reference states or other retrospective scoring fields. The preparation
receipt declares whether arrival timestamps are available; the runner never
infers real-time availability from a calendar date.

Run or resume a file-backed replay with:

```sh
python examples/tracking_od/receiver_operations.py run campaign.json \
  --output evidence/receiver-operations
```

The runner writes a frozen manifest and one atomically replaced receipt per
issue date below `issues/`. An interrupted process can be rerun against the
same output directory: completed issue receipts are verified and retained,
the campaign and model digests must match, and the next missing date is
processed. A changed campaign cannot resume an old evidence directory.
Unavailable source dates remain issue receipts with a rejection reason rather
than being removed from the denominator. Each issue receipt carries source
digests, the model digest, a matured-history count and an issue-time digest.

Scoring is deliberately a separate operation and separate packet. A scorer
may provide a sealed `oel.receiver_operations.scores.v1` JSON containing
`errors_m` by date after the issue replay has completed:

```sh
python examples/tracking_od/receiver_operations.py score \
  evidence/receiver-operations scores.json
```

The resulting scoring receipt binds both packet digests and reports per-lead
NIS per degree of freedom, observed RMS, forecast-error RMS and one-sigma
component coverage. Missing score rows and issue-time rejections remain
visible. The causal audit records that reference errors were not present at
issue time. A score packet is therefore not a license to claim real-time
availability, independent-reference accuracy or live staffing performance.

The private Swarm preparation adapter additionally records the independent
daily fit status and source digest for each raw refit. It forms a proxy only
when the exact earlier forecast leads and current terminal state are present;
it does not use a later fit or synthesize a long-lead forecast from truth. If a
raw report lacks the declared 1/2/3-day forecast states, that date remains
unavailable until the producer emits those inputs. The public runner consumes
the resulting portable packet and does not import the private adapter.

## YAML/Python receipt adapter

The installed receipt adapter exposes the same calibration through a
source-bound study:

```yaml
analysis:
  enabled: true
  study_type: orbit_determination
  orbit_determination:
    method: receiver_calibration
    mode: fit
    records_source: development
    source_id: mission-receiver-archive-v1
    residual_estimator: leave_one_issue_out
    transform: position_error
    window_days: 56
    prior_count: 7
    horizon_days: [1, 2, 3]
    minimum_records: 100
data_sources:
  development:
    path: development_receiver_records.json
```

The adapter accepts either matured rows (`proxy` and `target_error`) or daily
rows with `state` and `forecasts`; a retained operations packet with
`records[*].predictors` is also normalized structurally. Set
`transform: position_error` for the public RIC-curvilinear position-error
convention used by the retained packet; `identity` keeps the full state
difference. `validate` checks the source binding and frozen-model digest
without running the estimator. `run`
writes `receiver_calibration.json` and
`receiver_calibration_receipt.json`. Use `mode: apply` with
`model_source`, `history_source`, and the same `source_id` to produce a
portable forecast packet from a frozen model.

Precision-Earth callers can attach one forecast without changing the physical
state covariance:

```python
from sim.receipts.od_receiver_calibration import apply_receiver_calibration_forecast

forecast = apply_receiver_calibration_forecast(
    precision_forecast,
    frozen_model,
    matured_issue_prefix,
    source="mission-receiver-archive-v1",
)
```

The callable rejects issue rows after the forecast origin, overlapping frozen
training IDs, and a mismatched source. It uses only matured proxy history and
records the calibrated product mean/covariance under
`forecast["receiver_calibration"]`; it never consumes retrospective reference
errors and does not silently add an RTN or product-space covariance to the
physical ECI covariance.

The file-backed operations example also copies each producer's independent
daily-fit receipt into the issue record and repeats it in the campaign
summary. A continuous-calibration review can therefore distinguish a missing
daily fit, an unavailable source row and a successful issue with a prior-only
calibration forecast. The private Swarm adapter emits those fields while
keeping reference truth and SP3 data in the separate scoring packet.

The campaign summary also records the calibration history policy, matured
history count by issue date, prior-only dates and source-unavailable dates.
This makes a gap in daily continuity reviewable without treating a missing
day as a silently shortened population.

For OEL sequential GNSS receipts, the preparation adapter reads the explicit
forecast arrays under the report's precision-GNSS forecast section. Those
arrays are issue-time forecast inputs: their origin, state source and
`measurement_assimilated` flag are copied into the source receipt. The
adapter does not replace a missing long-lead array with a later fitted state.

The portable operations boundary is strict about chronology and identity. A
campaign's date keys must be canonical ISO dates, available rows must carry
finite issue times that increase with calendar date, and list-form records may
not contain malformed entries that would be silently discarded. The declared
`campaign.horizons_h` order is retained in the issue receipt; the separate
score packet must bind that campaign's exact SHA-256 and repeat the same
ascending horizon list. A score packet for another campaign or a reordered
error matrix is rejected before scoring.

Each issue receipt copies the supplied `state`, `forecasts` and explicit
`proxy` under `issue_inputs` when present. This preserves what the issuer saw
without adding reference truth. State-derived maturity is evaluated from
chronological prefixes, so a malformed later state or forecast becomes a
rejected issue while earlier forecasts remain valid. The result reports both
`calendar_gap_dates`/`calendar_gap_count` for absent dates and
`source_unavailable_dates` for dates represented by unavailable source rows;
neither category is silently removed from the operational accounting.
