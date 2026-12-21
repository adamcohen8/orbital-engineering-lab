# Characterize orbital changes

An unusual measurement, a departure from passive motion and an operator
decision require different evidence. Start with the [history](orbital-history.md)
and an explicit delivery cutoff. Keep the original observations, including
their identities, times and uncertainty.

## Choose the evidence

* Use [orbital features](orbital-features.md) on an estimated Earth orbit.
  Run `python -m sim.orbint features history.json` for embedded histories
  with the default frame model. The Python interface also accepts trusted
  frame context.
* Use [change timelines](change-timeline.md) for residuals. Run
  `python -m sim.orbint changes discovery.json` and separately
  `python -m sim.orbint score-changes verification.json`. Keep evaluator
  windows out of discovery. Freeze thresholds and gap limits before inspecting
  the data. An alert requires enough distinct epochs and available records.
* Use the range comparison below to challenge a suspected change with fixed
  dynamics and station alternatives. Specify the schedule and alternatives
  using information available before the comparison. A hypothesis chosen
  after seeing the ranges needs another arc for confirmation.

## Freeze a comparison

The [two-station study](../examples/tracking_od/change_study.py) provides
complete input objects. Run from an OEL checkout with the package installed.

```python
from runpy import run_path
from sim.orbint.change_forecast import issue_changes
from sim.orbint.change_analysis import assess_changes

study = run_path("examples/tracking_od/change_study.py")["study"]
early, design, later = study("clock_offset")
issued = issue_changes(early, design, expected_sha256=early["sha256"])
pin = issued["sha256"]
report = assess_changes(issued, later, expected_sha256=pin, later_sha256=later["sha256"])
result = report["data"]
print(result["comparison"]["preferred_id"])
print(result["without_group"]["A"]["preferred_id"])
```

The command line accepts the same JSON documents. Keep the original digests
separately from the files. Issuing runs ONP for a trusted tracking problem.
Assessment verifies that projecting the later snapshot back to issue time
reproduces the original discovery snapshot. It never refits the forecasts.

```sh
python -m sim.orbint issue-changes early.json design.json --sha256 "$early_digest" > issued.json
python -m sim.orbint assess-changes issued.json later.json --sha256 "$issue_digest" --later-sha256 "$later_digest" > result.json
```

Use embedded continuous Earth tracking snapshots from the delivery workflow.
The initial profile requires at least three independent six-component Cartesian
epochs beginning at zero, fixed parameters and at least one discovery range
per station. Only Cartesian rows update the state. The last discovery range
at each station gives the persistence baseline. Ground rows must carry
reduced geometric ranges in km, station coordinates, a UTC Julian date and
fixed range variance. Unrelated later observations never enter the score.

| Design field | Meaning |
| --- | --- |
| `schedule` | 1–128 future rows, each with unique `measurement_id`, `station_id` and elapsed `time_s`. One row per station and epoch. |
| `stations` | Up to 16 entries with `station_id`, correlation `group` and nonnegative `shared_sigma_km`. Members of a group share one standard normal draw with the specified loadings. Declare this term only if absent from the independent read noise. |
| `hypotheses` | 2–16 fixed alternatives, each with a unique `id` and `kind`. Include exactly one `passive` baseline. |
| `min_margin_nats`, `min_upper_tail` | Required positive log score separation and minimum Gaussian upper-tail probability. Both gates and at least three observed epochs must hold. |
| `timeline_policy` | Optional detector settings. The default gap limit is twice the median interval in the schedule when two or more epochs exist. |

All departures start at `at_s` after issue. An `impulse` uses inertial
`delta_v_km_s`. A `density` alternative multiplies an enabled positive
baseline by `factor` until `until_s`. A station `clock` step evaluates
both spacecraft and station at nominal time plus `offset_s`. A station
`calibration` step adds `offset_km`. Both require `station_id`.
The [environment study](../examples/tracking_od/change_environment.py)
exercises a drag alternative. These examples are synthetic controls with
known candidate magnitudes and times.

## Interpret the evidence

Each forecast uses the same early estimate. The [measurement owner](measurement-prediction.md)
evaluates range and geometric elevation. Only range enters the score.
The [uncertainty owner](uncertainty-propagation.md) propagates the full joint
covariance with initial, process and measurement terms. Clock-shifted predictions
are restored to nominal row order. Each alternative sees the same delivered
rows above the geometric horizon in every forecast. Inspect `excluded` for
missing or masked opportunities. Geometric visibility alone cannot establish
acquisition.

`comparison` gives the normalized joint Gaussian log score, adequacy,
range RMSE and last-range persistence error. `without_group` repeats the
comparison on each remaining submatrix. In the clock example, removing A
makes the timing and passive forecasts indistinguishable. `timeline` tests
the passive residuals with their marginal sigmas against an unchanged
zero-residual cadence control. `residual_checks` repeats the detector under
each alternative. One change can produce several threshold excursions.
Count them separately in verification. Threshold hits on correlated samples
are descriptive. They are neither independent trials nor event probabilities.

`contrast_observability` uses the same ordered range rows and passive
covariance to test linear combinations of forecast differences after
projecting out station alternatives. A contrast amplitude describes a
fixed pattern. It does not measure a physical coefficient. A physical change
candidate requires a stable impulse preference across group exclusions,
a separable contrast, a persistent passive departure and no remaining
persistent departure under that forecast. Navigation remains open. No
decision time, cause, calibrated uncertainty or operator intent follows.

For an engineering design, use [physical observability](physical-observability.md)
and [bounded profiles](physical-profiles.md). Run
`python -m sim.estimation.forecast_tools observability request.json` for
a local design. The [physical constraints study](../examples/tracking_od/physical_constraints.py)
checks confounding and independent constraints. Use the
[investigation adapter](investigation-observability.md) to bind a design to
a portable forecast. The [portable example](../examples/tracking_od/portable_investigation.py)
accepts `--visible` for five reserved epochs above the horizon on the same
synthetic pass. The original default is a below-horizon control.

Use [physical properties](physical-properties.md) to test which effective
force, timing and resource quantities the observations distinguish.
