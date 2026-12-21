# Reviewing catalog changes and checking numerical claims

Use this optional view to ask what changed in a sequence of catalog fits, when a
reviewer could have seen it and which numbers the selected evidence supports.
Catalog fits can share tracking data. A change in fitted elements or better
agreement with later fits cannot establish a maneuver, cause or intent.

## Compare two objects

For a retrospective encounter review, supply one source manifest per object
with the same UTC origin. Use elapsed SI seconds and declare archive availability
separately from the study interval. This example reviews the second day with
three days of archive. The module also works in a read-only installation.

```sh
python -m sim.orbint pair first.json second.json --start-s 86400 --end-s 172800 --cutoff-s 259200
```

The equivalent operation is `catalog_pair` in the versioned action interface.
The compact CLI reports a digest of the full data. Add `--full` for its sealed
packet, issued history pins, hourly fit IDs, signed ages, availability and
relative position in km (first relative to second in the second object's
radial, in-track and cross-track frame). Select one to 240 hours, end excluded.
The archive must extend through the end. Each block starts at the study start
or a multiple of 24 hours later. A partial final block shows its hour count. In each full row,
`age_s` is the sample time minus the selected orbital epoch, in seconds.
For example, −21600 seconds uses a fit six hours in the future, propagated
backward. Divide by 3600 for hours. The separate `support_s` values give
availability times elapsed from the common origin. For a UTC label use
`format_time(at(parse_time(summary["epoch_utc"]), row["time_s"]))` from
`sim.data_io.time`.

* OGP evaluates the two fits at the same TEME time. Compare nearest (earlier
  wins ties), preceding and following orbital epochs. All three use the archive
  cutoff. Even a preceding epoch can arrive later. The default absolute fit
  age limit is 86400 seconds. Tighten it with `--max-age-s`. An unsupported
  hour makes that selection's block median null. Hourly medians do not bound
  closest approach. Inspect hourly samples for short events.
* A separate baseline freezes the latest usable epoch available for each
  object at the start, subject to the same age limit **at issue**. OGP then
  coasts those fits for the full interval. At hours with fresh preceding
  epochs for both objects after the start, compare their refreshed relative
  position vector with freezing both fits or refreshing either one alone.
  Each reported error is a median of Euclidean vector differences in km.
  The two partial refreshes use later information and are diagnostic, not
  forecasts available at the start. Missing initial or later support means
  no comparison. Timing, stale initial fits, catalog changes, drag or real
  maneuvers can all affect these discrepancies. Related fits and repeated
  hours are not independent validation.
* The archive clock defaults to collection. Choose `--clock` to match the
  manifest. Use the individual histories below for additional sources,
  separate delivery clocks, conflict review and deeper follow-up.

### Measure persistence

Add `--within-km` and a positive threshold in km to measure how often all
three fit choices support proximity. For example, `--within-km 10` counts
grid points with three ranges at or below 10 km. Choose a distance relevant
to the question. Report the threshold and the first and last UTC labels of
the longest consecutive sequence. A missing estimate or disagreement ends
the sequence. Ties use the earlier sequence. Six consecutive samples span
five hours. They cannot establish continuous proximity between samples.
The separate `hourly_sample_minima` give each mode's lowest supported
grid value over the whole study, including times outside the consensus run.
An unsupported mode returns null. Distinguish these values from each block's
median and from the refined candidates below.
This statistic always uses the original hourly age bound, even when combined
with a separate screening age for rapid passes. Supply both options to
compute both. A screen without a distance reports persistence as
`not_requested`. This gives no evidence for or against sustained proximity.

### Screen between hourly samples

Add `--screen-age-s 86400` to screen a possible rapid crossing. For each fit
selection, OGP evaluates a 30-second grid. Each uninterrupted pair of fits
contributes one candidate. For an interior minimum OEL refines the best grid
point with its two neighbors using the conjunction geometry solver on common
TEME coordinates, then evaluates OGP at the proposed time. No interpolation
crosses a gap or a fit change. A grid edge remains unrefined. Compare the
retained smallest candidate per selection and inspect supported point counts.
This bounded search can miss a minimum, especially at an edge.

An explicit larger screen age up to 96 hours tests extrapolation sensitivity.
It does not relax the hourly or initial-fit gate. A candidate marked
`beyond_review_age` relies on an older or more distant future epoch than that
gate allows. These extrapolations cannot resolve missing evidence. A catalog
model minimum has no associated collision probability or guaranteed accuracy.

## Start with an issued history

Keep the original [source manifests](orbital-history.md) and the files they
pin. Declare one object, a common UTC origin, unique delivery IDs and one
availability policy across manifests. Each manifest may contain 1–128 TLE,
GP JSON/CSV or OMM KVN/XML deliveries. Keep parents in the same manifest.
The code checks sibling paths, source hashes, identity and alias basis,
TEME, UTC, Earth, SGP4-family theory and the applicable gravity convention.
An unresolved identity or incompatible convention stops import.

Here is a complete offline example from the repository root.

```python
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sim.orbint.catalog_history import catalog_history
from sim.orbint.catalog_trends import catalog_trends, catalog_selection, catalog_samples
from sim.orbint.interface import execute

with TemporaryDirectory() as folder:
    root = Path(folder)
    sources = []
    for i in range(16):
        t = i * 3600
        gp = dict(NORAD_CAT_ID=99999, EPOCH=f"2024-01-01T{i:02}:00:00Z",
                  INCLINATION=51.6, RA_OF_ASC_NODE=22.5, ECCENTRICITY=0.001,
                  ARG_OF_PERICENTER=10, MEAN_ANOMALY=30,
                  MEAN_MOTION=15.25 if i < 9 else 15.251)
        raw = json.dumps(gp).encode()
        name = f"fit-{i}.json"
        (root / name).write_bytes(raw)
        sources.append(dict(id=f"fit-{i}", file=name, format="gp-json",
                            sha256=sha256(raw).hexdigest(), instrument="feed",
                            frame="TEME", group="shared", parents=[], role="fit",
                            available_s=t + 60, errors="unknown", corrections="none"))
    manifest = root / "sources.json"
    manifest.write_text(json.dumps(dict(schema="oel.orbint.sources.v1",
        epoch_utc="2024-01-01T00:00:00Z", object_id="99999",
        gap_s=7200, sources=sources)))
    inputs = dict(manifests=[str(manifest)], cutoff_s=16*3600)
    history = catalog_history(**inputs)
    assert execute("catalog_history", inputs=inputs, full=True)["result"] == history

trends = catalog_trends(history, expected_sha256=history["sha256"],
    gap_s=7200, windows_s=[21600, 43200], floor_m=1, threshold=5)
selection = catalog_selection(trends, expected_sha256=trends["sha256"],
                              order="local", limit=3)
print(selection["data"]["rows"][0]["phase"])  # onset
samples = catalog_samples(trends, expected_sha256=trends["sha256"])
```

All example heights are synthetic catalog diagnostics. Windows, thresholds,
minimum coverage and display budgets are study choices. Freeze them before
testing. This example exercises the reader and ranking, without simulating a
physical flight.

## Reconcile and revisit deliveries

* Set `available_s` to the chosen clock in elapsed SI seconds. Choose
  `clock="collection"` (default), `"publication"` or `"receipt"`. Optional
  `clocks` maps each delivery ID to a dictionary of these times and
  `precision_s`. Unknown precision remains null. Collection is a proxy for
  availability. It cannot certify publication, receipt or onboard knowledge.
  Availability at the cutoff is included. Missing or late deliveries and
  their descendants are hidden. An epoch after declared delivery is invalid.
* Use `catalog_batch(source, cutoff_s=...)` for a restartable import. Save the
  sealed batches and check their pins on reload. Pass them to
  `merge_catalog(batches)` in any order. Each batch accepts at most 128 MiB,
  subject to the individual reader limits. The in-memory merge accepts
  250,000 records. Each original file stays in the source archive. The view
  stores its digest and row references, including native epoch strings.
* Equal decoded dynamics at one epoch contribute once across encodings.
  `distinct_files` counts byte digests and `distinct_tle_pairs` counts unique
  pairs of lines without names or line terminators. TLE day ticks are 864 µs.
  The time contract resolves microseconds. A different solution quarantines
  the entire epoch even inside study tolerance. Scalar spread is maximum minus
  minimum. Position offset is measured at epoch from the first version in
  digest order. `position_km` is the largest of those offsets. Pass separate
  `tolerances` keyed by `mean_height_m`, `eccentricity`, `inclination_deg`
  and/or `position_km`. Mean height integrates OGP radius over one centered
  revolution using 360 trapezoids and subtracts 6378.135 km.
* Keep every issued packet. Use `catalog_revision(earlier, later,
  earlier_sha256=..., later_sha256=...)` only in a retrospective view.
  The revision distinguishes the next delivery under the selected clock
  from availability of the first usable post-cutoff orbital epoch.
  `catalog_links` checks the history and pin against a list of portable
  `{sources, history}` projections from `investigation_history.history_products`.
  A supplied `vintage` and `vintage_sha256` also verify the forecast object,
  origin and cutoff. This crosswalk makes no claim of shared observations.

## Trace a ranking or a phase

Each change cites the earlier and later epoch IDs, elapsed gap, both heights
and earliest support from a common feed. Conflicts, feed discontinuities and
long gaps split the timeline. Visible environmental labels are optional
`context` rows with `id`, `label` and `available_s`. They add context only.

Global rank sorts absolute changes. For each trailing window the local
score compares the observed change with the median prior rate multiplied
by this gap. It divides the absolute residual by the larger of the declared
metre floor and 1.4826 times the gap-scaled median absolute deviation.
Prior rates must be available and within `gap_fraction` of the current
cadence. Insufficient or zero-scale windows abstain. Maximum supported
score wins, with earlier epoch breaking ties. These are review priorities.

The longest window defines the drift alternative. A candidate needs
`followup` subsequent updates spanning at least `followup_s` and retaining
at least half its departure in the same direction. A reversal can mark a
transient. An unfinished candidate remains open. Supported departures are
compared with projected pre-onset height to describe continuation, renewed
change, partial recovery, recovery or overshoot. Brackets span two estimates.
Support time can be later. Distinct updates still have related ancestry.

`catalog_selection` accepts global, local or chronological order, inclusive
end-time bounds, a limit and a targeted or brute_force review label. Both
retain the same full ranking. Ranked views apply `cluster_s` separation.
Inspect `omitted` before making claims. `catalog_samples` supplies up to
10,000 rows per page for [custom visuals](agent-custom-plots.md), with null
changes at breaks. Use `offset` and `limit` to page. Match `id` back to the
trend row and both history epochs. Only after issue, `score_catalog_phases`
compares supported events and equal-budget lists against separate
`truth_windows` using one-to-one matching. Review false leads, misses,
unobservable intervals, bracket widths and delays together.

## Check a number

```python
from sim.orbint.catalog_trends import catalog_changes_series
from sim.orbint.evidence_claims import check_claims

series = catalog_changes_series(trends, expected_sha256=trends["sha256"])
claim = dict(id="bound", stat="all_abs", op="lt", value=100, unit="m",
             start_s=0, end_s=16*3600, expected_count=15)
review = check_claims(series, [claim], expected_sha256=series["sha256"])
print(review["data"]["results"][0]["violating_ids"])
```

Use the complete series. Select `ids` only for a statement about named rows.
Endpoints are closed unless `left_closed` or `right_closed` is false.
Supported statistics are all, all_abs, min, max, max_abs, count, sign,
difference and rate. Use lt, le, eq, ge or gt. Equality can specify
`decimals` for round-half-even after conversion. Rates use the first and last
distinct selected times and require length data and explicit speed units.
For an engineering client, `evidence_series` accepts rows with id, group,
time_s, available_s and value, plus quantity, unit, frame, cutoff_s,
epoch_utc and revision. Null values record missing coverage. Only declare
`group_independence=True` when the ancestry warrants it.

Results are supported, contradicted, unverifiable or out_of_scope. Inspect
denominators, witnesses, exclusions and missing IDs. Set `expected_count`
from a separately known population to catch omissions. Empty claim lists
fail. A caller must identify and translate prose claims. An observed bound
cannot establish continuous behavior, physical cause or intent.

## Control for fit age

`catalog_forecasts(history, expected_sha256=...)` evaluates adjacent usable
fits up to 24 h apart. It flags bridges across quarantined epochs for a
separate descriptive comparison. Both forecasts use OGP and the same
reference epochs 24–72 h after the newer fit. Strict rows require both fits
before the reference epoch. Retrospective rows relax that check. Three or
more references are needed. Positive gain means the newer fit reduced median
TEME position error in km. The median of paired differences is also reported.
Use `forecast_series` for strict numerical checks. The small-change subset
uses the median magnitude across eligible pairs before reference filtering.

By default later catalog fits are related. For separate observations supply
`references` with id, time_s, available_s, group and a three-component
position_teme_km in the same object and time context. Declare independent
ancestry only with external support. For `calibrate_freshness`, provide a
case and controls, each with forecasts, expected_sha256, pair_id, history_id,
regime, activity, quality and cadence_s. Controls require `quiet=True`.
Use one preselected pair per independent history. Matching checks labels,
policy, strict coverage, both forecast ages, gap, lags and cadence within
`tolerance_s`. Inspect exact matches and half-tolerance sensitivity. Without
sufficient independent matches the adjustment is withheld. Otherwise subtract
the median matched gain. The descriptive bootstrap resamples entire controls,
holding the case fixed. Scientific claims still require [independent
qualification](orbint-qualification.md), including separate search-wide
controls for each search mode.

## Actions and migration

Existing reconstruction, investigation and forecast documents are unchanged.
Reopen the original manifests at the same cutoff to add this optional view.
All new catalog and evidence products use `oel.orbint.<product>.v1` with a
payload digest. Review samples and scoring reuse existing format owners.
Preserve the packet and an independently stored pin at every step.

Each function above has a same-named [action](orbint-actions.md). For example,
save this request with paths to your own manifests as `request.json`.

```json
{"schema":"oel.orbint.action.v1","operation":"catalog_history",
 "inputs":{"manifests":["sources.json"],"cutoff_s":57600}}
```

Run `python -m sim.orbint call request.json --full --save issued.json`.
For later actions pass the saved owner packet as an input with its
`expected_sha256`. File references also require the whole-document digest.
Inspect operation arguments using `python -m sim.orbint capabilities catalog_trends`.
