# Which forecasts explain the observations?

This experimental comparison tests fixed predictions against the same
held-out measurements. It preserves individual residuals, cross-epoch
covariance, correction terms and rejected rows. A preferred prediction
is conditional on the models and measurement errors supplied. It does
not establish the physical cause or operator intent.

## Run an example

From an installed source checkout or exported source tree, try the
[synthetic comparison](../examples/tracking_od/native_comparison.py).

```python
import runpy

demo = runpy.run_path("examples/tracking_od/native_comparison.py")
issue, observations, result = demo["run"]("ground", draws=16)
report = result["data"]
print(report["status"], report["outcome"], report["preferred"])
for candidate in report["scores"]:
    print(candidate["id"], candidate["log_score"], candidate["score"]["effective_sample_size"])
```

The ground example uses a visible synthetic pass, paired initial state
draws and two ONP histories. Try `truth="alternate"` for the other history,
`sigma_scale=10` for a less precise sensor, or `step_s=5, draws=32` to
challenge the integration and sampling. The truth generator keeps its
own fixed step. The `radio`, `laser` and `gnss_code` cases compare signal
predictions with declared clock alternatives. These are open controls.

## Define one comparison

1. Use [measurement predictions](measurement-prediction.md) or
   [signal predictions](measurement-signals.md) to predict the observation
   schedule with each simulation. For radio, laser and GNSS code pass
   `bind_schedule=True` to record a common schedule hash separately from
   state and clock adjustments. Keep the original requests and receipts.
   Supply only context available at forecast time. Keep a trusted schedule
   receipt separately. Fit and excluded rows cannot enter the check arc.
2. Use the example's `documents(records)` to inspect the four JSON inputs.
   Each plan names an arc, regime and baseline control. Each scalar row
   declares a unique row ID, source record ID, measurement ID, component,
   profile, epoch in seconds, time system, frame, native units and mask.
   Use the same source and measurement IDs for components from one record.
   Mark edits with `mask=false` and a reason. Bind real source identities
   at ingestion. New names cannot establish independence.
3. List positive normalized draw weights and the realized nuisance values
   by source ID. Use `finite` for an enumerated distribution or `iid` for
   independent, equally weighted samples. Each candidate names its origin
   digest and supplies one run per draw, bound to the draw digest. Within
   each run, map measurement IDs to owner prediction packets. A trajectory
   cannot change partway through a draw. Record unsuccessful runs with
   `status` set to `failed` or `not_evaluated` and an `error` string.
4. In `noise` list full Gaussian observation covariance blocks in accepted
   row order and units. Each block has a source ID and provenance.
   Use `additional` for candidate-specific predictive covariance. Blocks
   are additive and independent of one another. Combine correlated errors,
   such as one station clock shared across passes, into a single joint
   block including the cross terms. Supply each error source once, either
   in the draws or in covariance. The comparison uses these explicit
   blocks and does not automatically add sensor packet noise.
5. Freeze gates before scoring. Use `calibration_domain(rows, regime)`
   from `sim.orbint.comparison_contract` and `calibrate_comparison` from
   `sim.orbint.comparison_calibration`. Supply at least 20 independent,
   matched arcs with unique IDs, residual vectors, covariance, sample IDs,
   provenance and symmetric `null_displacements`. Keep assessment IDs
   disjoint. The upper empirical quantiles of normalized joint squared
   residuals and absolute log-score gaps between paired nulls set the
   adequacy and separation thresholds. The example uses 128 independently
   generated Gaussian controls. These thresholds are development checks.
   They do not calibrate real sensors, model probabilities, arbitrary
   ensemble mixtures or a search across many alternatives.

### Observation conventions

| Profile | Accepted components and limits |
| --- | --- |
| Ground and optical | Reduced geometric azimuth, elevation, range, range rate or moving-observer RA and declination in native units |
| PV | Position or position and velocity at retained epochs |
| Radio | Receive-tagged range and integrated Doppler. The count interval and signal legs remain in the correction record |
| Laser | Passive normal point with an elapsed-time state provider. Choose time of flight or range. The owner's two-way range already equals half the round-trip light distance |
| GNSS code | One ionosphere-free code per transmitter, such as `G01_code_m`, using an as-of product, GPS time and an ITRF or ECEF receiver. Carrier phase is outside this profile |
| Camera | Retarded bearing with declared pointing, in radians |

Use UTC and EME2000 or GCRF for Earth radio and laser comparisons.
Camera rows follow the frame and clock of the declared endpoints.
Use an explicit reduced profile when that is all the data support.
Never substitute a fitted state for unavailable raw observations. Azimuth
and RA residuals use the principal angular interval. This assumes local
Gaussian errors with negligible mass across multiple wraps.

### Use frozen policies

`sim.orbint.comparison_policy.project_policy_predictions` accepts a pinned
[policy issue](orbital-hypotheses.md), its pinned discovery snapshot and
preloaded PV, ground or optical requests at exact forecast epochs. It
removes the original PV measurement noise and projects the remaining joint
state covariance through the observation Jacobians. Use
`issue_policy_comparison` with the pinned projection, a single fixed draw
with empty parameters and native sensor noise in the projection order.
Reporting offsets cannot serve as physical trajectories. A failed
projection prevents selection. Decisions and impulse times remain fixed.

## Issue, deliver, compare and replay

Write the example's plan, candidates and calibration to JSON. Keep a
trusted digest of each receipt separately when created. After issuance,
construct the observation receipt with `observation_packet(arc_id, rows,
values)` using the independently reserved schedule and a mapping of
accepted scalar IDs to delivered values.

```sh
python -m sim.orbint issue-comparison plan.json candidates.json calibration.json --calibration-sha256 "$cal_pin" > issue.json
python -m sim.orbint compare-observations issue.json observations.json --sha256 "$issue_pin" --observations-sha256 "$obs_pin" > result.json
python -m sim.orbint verify-comparison issue.json observations.json result.json --sha256 "$issue_pin" --observations-sha256 "$obs_pin" --result-sha256 "$result_pin"
```

Replay checks the score calculation, conditional on the trusted inputs.
Retain the issuer and simulation evidence separately for physical review.

## Read the evidence

Check `status` before `outcome`. Missing observations or draws give
`not_ready`. A failed or unavailable required candidate blocks selection.
The issue lists attempted and completed runs and each failure. Unsupported
profiles appear explicitly. A complete comparison can be ambiguous, reject
all candidates, or resolve a preference within the supplied set.

Each draw uses the normalized joint Gaussian log density, including the
covariance determinant. Log-sum-exp combines whole-arc densities with the
declared weights. Adequacy uses the contribution-weighted joint squared
residual per scalar. Selection requires an adequate top score and a margin
strictly above the gate. For independent draws a paired sampling error
estimate accounts for their shared variation. A threshold within two
estimated standard errors or fewer than two effective samples triggers
review. These checks cannot detect all missed modes.

Use `challenge_comparison` or `challenge-comparison reference.json
trials.json --sha256 "$reference_pin"` to compare pinned reports on the
same observations and candidate IDs. Each trial gives its `kind`
(`numerical` or `assumption`), axis, units, signed delta, result and
digest in `sha256`. Change one assumption at a time and record the
underlying runs. A numerical change in the decision reopens review.
A reported reversal is the smallest tested change on that axis. The
comparison cannot verify an unrecorded intervention or locate a continuous
boundary between the tested points.

For separate selection and confirmation intervals, late corrections and
withdrawn claims, see [Forecast revisions](forecast-revisions.md).
