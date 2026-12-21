# Inspect orbital history

Did both tracking stations see a change, or did one station disagree with the
rest of the observations? Use `python -m sim.orbint` to trace a warning to its
measurements. Inventory and history queries read completed evidence. The
[competition workflow](#compare-competing-forecasts) runs new fits with
`issue` and evaluates the forecasts separately with `score`. These tools
do not associate objects, infer intent or establish operational readiness.

For dated catalog fits, see [reviewing catalog changes and checking numerical claims](catalog-history.md).

See [portable investigations](portable-investigations.md) to preserve an as-of history,
issue a conditional ground forecast and review an earlier decision.

For competing range forecasts, event brackets, source removal and physical
ambiguities, see [characterize orbital changes](orbital-changes.md).

## Inventory before fitting

From a source distribution with OEL installed, use a fresh working directory
for the outputs. This synthetic two-station exercise compresses the cadence
of three scheduled trims into six minutes. It tests data handling only.

```sh
mkdir evidence
python examples/tracking_od/maneuver_tracking.py evidence/arc.json --periodic
python -m sim.orbint inventory evidence --gap-s 30 > inventory.json
```

Inventory inspects regular files directly in the folder. Each entry records
a byte digest when readable. Review unavailable, blocked, duplicate and
skipped entries. A source may be indexed and still fail validation. Matching
declared parent digests flag shared inputs. Missing lineage leaves independence
unknown. Compare sources separately. All results are retrospective because
historical availability is unknown.

| Input | What to inspect |
| --- | --- |
| Continuous tracking problem JSON | Original zero-based row indices, IDs, clocks, duplicates, conflicts and per-stream gaps before validation |
| Verified OD review JSON | Object, solution, frame, clock and marginal sample coverage |
| TLE (.tle), OMM (KVN or .omm.xml), CelesTrak GP (.gp.json or .gp.csv) | Catalog epochs and element theory for OGP trends only |
| OEM (KVN or .oem.xml), OEL trajectory JSON | Separate derived arcs, usable intervals where supplied and covariance counts |
| TDM KVN | Native observables and participants requiring an explicit measurement adapter |
| AEM KVN | Attitude context and declared frames |

Use [modular data IO](data-io.md) for explicit mappings and other formats.
No external files referenced by input documents are opened during inventory.
Keep the original files. The gap threshold is an analyst selection in seconds.
Only separations strictly greater than the threshold count. TDM and OEM
segment offsets start at the first record of each segment.

## Reconcile sources at a common cutoff

Use `reconstruct` before fitting to check exactly which observations are
available, repeated, or derived from one another. Start with the bundled
reduced geometric observations. This example declares a synthetic delivery
at 900 seconds. Never derive availability from an orbit epoch or file mtime.

```python
from pathlib import Path
import hashlib, json, shutil
from sim.orbint import reconstruct

folder = Path("audit")
folder.mkdir(exist_ok=True)
tdm = folder / "pass.tdm"
shutil.copyfile("examples/tracking_od/public_reduced_geometric_azel_range.tdm", tdm)
item = dict(id="pass", file=tdm.name, sha256=hashlib.sha256(tdm.read_bytes()).hexdigest(),
            format="tdm", instrument="OEL-STATION", frame="AZEL", role="fit",
            group="station-1", parents=[], available_s=900, errors="unknown",
            corrections="synthetic reduced geometry")
manifest = dict(schema="oel.orbint.sources.v1", object_id="OEL-SAT",
                epoch_utc="2000-01-01T12:00:00Z", gap_s=60, sources=[item])
path = folder / "sources.json"
path.write_text(json.dumps(manifest))
brief = reconstruct(path, cutoff_s=900, summary=True)
assert brief["counts"] == {"unique": 39}
packet = reconstruct(path, cutoff_s=900, expected_sha256=brief["sha256"])
assert reconstruct(path, cutoff_s=899)["data"]["rows"] == []
```

```sh
python -m sim.orbint reconstruct audit/sources.json --cutoff-s 900 --summary
python -m sim.orbint reconstruct audit/sources.json --cutoff-s 900 > ledger.json
```

Use `--sha256` with the summary digest to require the same full result.
The digest covers visible sources and rows. Later deliveries do not change
earlier results. Omit the cutoff for a retrospective audit. Use JSON null
for unknown availability. A cutoff excludes those files and any descendant
of an unavailable file before reading the contents. Supply one file per
delivery and preserve earlier files when adding corrections. A delivery
must cover all its historical samples. Where available, CCSDS creation
times provide a lower bound. A declared cutoff alone cannot prove when a
product was actually accessible. Use the [delivery workflow](#replay-a-tracking-delivery-cutoff)
below for per-measurement selection before OD.

Use one object and 1–128 named sibling sources. The limit is 250,000 records
and 128 MiB of native input, subject to smaller format limits. Keep files
immutable during inspection. Use a unique source ID, exact case-sensitive
native identities and an explicit instrument. For a documented alias add
`native_id` and `identity_basis`. The tool cannot verify an analyst's
association. Never bridge an unidentified object across a gap.

| Format | Record and frame contract |
| --- | --- |
| `tdm` | Two participants in station, object order. One row per observable. Match REFERENCE_FRAME, local AZEL or station for range only. RADEC requires explicit axes. Supply `radio_units` keyed by radio keyword. Preserve path, correction flags and range units. |
| `crd` | ILRS v2 normal points by station code and target name, frame `station`. Retain flight time, epoch event, native seconds of day and session metadata. |
| `rinex` | Supported RINEX observations by marker name, frame `receiver`. One row per epoch and satellite with measurement codes and flags. Retain original tags for sub-microsecond work. |
| `tle`, `omm-kvn`, `omm-xml`, `gp-json`, `gp-csv` | NORAD ID, TEME. GP JSON/CSV use the CelesTrak profile. Keep the mean elements and corresponding OGP-SGP4 or OGP-SDP4 state at epoch for trends only. B-star alone cannot identify physical drag. |
| `oem-kvn`, `oem-xml`, `sp3`, `trajectory-json` | Single-object derived states in declared native axes with available covariance, interpolation metadata and boundaries. Require SP3 position and velocity. Do not derive velocity across gaps. |
| `aem`, `context` | Quaternion history in reference axes or mapped scalar telemetry with validity intervals. Use `role="context"`. |
| `od` | Trusted continuous ledger directory. Pin its manifest SHA-256, zero-based `index` and `solution` (filtered, smoothed or forecast). Use null availability. The nested history retains its original clock, fit horizon, estimates, residual summaries and event brackets. Use `inspect` for portable marginal packets. |

A mapped scalar file has schema `oel.orbint.context.v1`, matching `object_id`,
`instrument` and `frame`, a `time_system`, `field`, `unit` and a `records`
array of objects with `epoch`, `valid_until` and numeric `value`. A validity
interval permits no automatic interpolation. Provide error and correction
descriptions on every source, including explicit unknowns.

Declare roles `fit`, `check`, `reference` or `context`. List all direct source
IDs in `parents`. Use [] only for a known primary input and null for unknown
ancestry. Use the same `group` for correlated errors and null when unknown.
The audit joins shared ancestry, digests, correlation groups and overlapping
native records transitively. It keeps at most one candidate per connected
group and withholds candidates with uncertain ancestry or links to fit data.
Derived orbits and catalog records stay separate. A candidate is a lead for
review. It establishes neither statistical independence nor a confirmation.

Follow `source` and zero-based `row` back to the input. For grouped sources
use `block` and `index` as well. Coverage describes all recorded epochs.
Inspect per-stream `usable_coverage` and segments after exclusions. Repeats
keep one original, preferring fit data. Conflicting values exclude every
version. A gap brackets missing information and gives no exact event epoch.
Use the original native OD adapter, its quality checks and the appropriate
error model before fitting. The ledger performs no observable reduction,
cross-frame transformation, interpolation or scoring.

## Reconstruct with continuous OD

Only run trusted, reviewed tracking problems. Validate the problem before
execution. The existing continuous tracking workflow owns the physics,
observation corrections, uncertainty, estimation and revision ledger.

```sh
python -m sim.pro_tracking_od validate-continuous evidence/arc.json
python -m sim.pro_tracking_od run-continuous evidence/arc.json --output-dir ledger > result.json
python -m sim.orbint inspect ledger --gap-s 30 > summary.json
```

Read `source_sha256` and `revision` from the summary. Pin both on follow-up
queries with `--sha256` and `--index`. The source digest identifies the
verified revision manifest or, for a portable OD review file, the packet.
An accepted measurement and an issued estimator revision convey no product
approval. See [OD operations](od-operations.md) for quality dispositions.

```sh
python -m sim.orbint query ledger --gap-s 30 --index 0 --original evidence/arc.json --station A --start-s 165 --end-s 180 > rows.json
python -m sim.orbint inspect ledger --gap-s 30 --solution forecast
```

- A query window includes both endpoints. It selects a view of a completed
  revision. It cannot simulate what was available then. A station filter
  restricts observations while retaining the joint state solution.
- Filtered estimates are the default for ledgers. Smoothed samples disclose
  their look-ahead through `conditioned_through_s`. Forecast samples are
  predictions at holdout epochs. The full augmented covariance stays in
  state order. Portable review files contain marginal estimates only and
  lack original tracking rows and per-sample processing cutoffs.
- Coverage describes estimate samples. Check stream coverage and decisions
  separately. A rejected observation still exists. A joint rejection can
  include a station whose own residual is small. Compare the individual
  components, units, normalization, corrections and original uncertainty.
  Smoothed views retain the original observation decisions and residuals.
- The optional original file must normalize to the complete selected
  revision. Use `original_rows` for indices into its measurements array.
  The plain `row` index refers to the retained normalized problem, or the
  observation array of a portable packet. Excluded inputs may have no model
  record or residual. A digest detects changes relative to a trusted pin.
- Samples split at gaps, control boundaries, model changes and warnings.
  No interpolation is supplied. Commands and inferred events have separate
  labels. Use `first_warning_s` for the first warning in the selected window.
  Each `warning_time_s` records the epoch that triggered the warning.
  The `previous_sample_s` field bounds the interval under examination. The cause and actual onset remain
  unknown. In the example, verify the gap from 75 to 150 seconds and the
  three reported commands. A repeated schedule alone cannot establish intent.

## Investigate a discrepancy

Generate a separate problem using `--fault clock_offset` in place of
`--periodic`. Repeat validation and fitting with fresh destinations. Inspect
the first warning without a station filter. Compare each station's range
and range rate with the simultaneous position and velocity observations.
Repeat with `--fault impulse`, `--fault range_bias` and `--fault quiet`.

```sh
python -m sim.orbint samples ledger --gap-s 30 --component range_km > ranges.json
python -m sim.review.visualization inspect ranges.json > discovery.json
```

Use the [custom visualization guide](agent-custom-plots.md) with the
`samples` table. Try points at `time_s` versus `normalized` grouped by
`station`. Each point keeps the measurement ID and decision. Only evaluated
components with one unit and normalization are exported. Check omissions
against the query. Use smaller windows for the planner's 10,000-row limit.
For a marginal EME2000 state view, use the same pinned index with
`python -m sim.review.od from-issued ledger --index 0 --solution filtered`.

In Python, import `inventory`, `history` and `residual_samples` from
`sim.orbint`. Use `history(path, gap_s=30, index=0, expected_sha256=pin,
start_s=165, end_s=180, detail=True)` for the full query.

## Replay a tracking delivery cutoff

A history window filters an existing fit. To reconstruct what an analyst
could have fit earlier, select the available measurements **before fitting**.
A delivery archive contains the full timeline. Keep it and the answer key
with the evaluator. Give the analyst only the selected snapshot and tools.

The open one-day exercise supplies noisy Cartesian position and velocity
every ten minutes. Choose `passive`, `trims`, `density` or `combined`.
The exercise uses ONP with a fixed density in the analyst model. The generator
can introduce scheduled velocity changes and an interval of increased
density without inserting their labels or times in the analyst model.
These are synthetic controls for distinguishing patterns. The density step
is an illustrative force mismatch, without a weather forecast.

From the source distribution with OEL installed, use fresh destinations.
The following commands are for the evaluator.

```sh
python examples/tracking_od/long_history.py combined archive.json --key key.json
python -m sim.orbint select archive.json --cutoff-s 46800 > early.json
python -m sim.orbint select archive.json --cutoff-s 50400 > later.json
python -m sim.orbint select archive.json --cutoff-s 50400 --problem-only > delivered.json
```

In Python use `delivery_packet(problem, available_s=by_id, model_available_s=0,
independent_epochs=True)` and `select_snapshot(packet, cutoff_s=50400)` from
`sim.orbint.delivery`. Supply actual declared times for the prior, model and
each measurement ID in seconds from the same problem epoch. Set
`independent_epochs` only from evidence about measurement errors. The cutoff
is inclusive. The digest of the selected packet covers the released rows,
their clocks and the fixed model. Changing only a later observation leaves
the earlier packet unchanged. Archive pins and packet pins differ.

- Use a trusted continuous tracking problem with independent simultaneous
  measurements. This profile accepts embedded Cartesian and reduced ground
  rows, one availability time per unique ID and a fixed prior and scenario.
  The model availability time must cover every static dependency. Review
  static configuration and metadata separately for information leakage.
  Selection does not sanitize scenarios or authorize execution.
- Keep later commands, weather, external ephemerides, source files and
  correlated epoch blocks out of this profile. Missing clocks, unsupported
  dependencies and unavailable priors block selection. The initial epoch
  and two further distinct epochs must be visible.
- Supply the selected problem to continuous OD in a fresh ledger per cutoff.
  A late observation changes historical input. Appending it to a closed
  epoch would be invalid. Keep older snapshots and results for comparison.

```sh
python -m sim.pro_tracking_od validate-continuous delivered.json
python -m sim.pro_tracking_od run-continuous delivered.json --output-dir later-ledger > fit.json
python -m sim.orbint query later-ledger --snapshot later.json --gap-s 900 --start-s 42600 --end-s 45000 > check.json
```

The optional `--snapshot` must match the entire normalized issued problem.
Pin the snapshot with `--snapshot-sha256` and the revision with `--sha256`.
Check observation `available_s` and estimate `inputs_available_s` separately
from observation time and smoothing horizon. The latter availability field
is the latest required input delivery through that horizon, including the
prior. It says nothing about processing latency or actual product issuance.
The reconstruction remains retrospective. Residual sample exports retain
observation delivery times when bound to a snapshot.

## Check adjacent Cartesian observations

A filter can continue rejecting measurements after one unexpected change.
For an additional check, `python -m sim.orbint.screen` **runs ONP** on a
trusted selected snapshot. It validates the tracking problem before making
predictions. Use one six-component Cartesian observation per epoch and
explicitly independent errors across epochs. Augmented parameters, unknown
dependence and ground observations are outside this diagnostic.

```sh
python -m sim.orbint.screen early.json --gap-s 900
python -m sim.orbint.screen later.json --gap-s 900 --output detail > pairs.json
python -m sim.orbint.screen later.json --gap-s 900 --output samples > pairs-view.json
python -m sim.review.visualization inspect pairs-view.json
```

Use `--sha256` to require a specific selected snapshot. In Python call
`screen(packet, gap_s=900)` and `screen_samples(report)` from
`sim.orbint.screen`. Each pair starts from the first measured state and
predicts the second. The squared Mahalanobis distance uses the propagated
first covariance, process noise and second observation covariance. The
default comparison uses the six-dimensional chi-square quantile at 0.9999.
Set `--probability` to change this per-pair setting. It gives no calibrated
probability of a maneuver. Adjacent pairs share a measurement.

Read `first_flag_s` and `last_flag_s` as observation epochs. The interval
under review starts at `previous_sample_s`. A gap longer than `--gap-s`
has a null score and breaks a sequence. Compare gaps across cutoffs before
interpreting an absence of flags. An isolated flag and a sustained run of
flags suggest different follow-up questions. Either can arise from model or
measurement error. No cause, objective or recurrence is established. Use
the full ledger for the original update decisions and uncertainties.

## Test ambiguous histories

Use the open one-day example to vary signal strength and sampling separately.
Keep the evaluator key and generation settings away from the analyst.
For example, generate a history with 12 mm/s trims and a fourfold density
step. The default example uses 120 mm/s and a fourteenfold step.

```sh
python examples/tracking_od/long_history.py combined archive-a.json --seed 901 --irregular --trim-m-s 0.012 --density-factor 4 --common-seed 890 --shared-fraction 0.85 --key key-a.json
python examples/tracking_od/long_history.py combined archive-b.json --seed 902 --irregular --trim-m-s 0.012 --density-factor 4 --common-seed 890 --shared-fraction 0.85 --key key-b.json
python -m sim.orbint select archive-a.json --cutoff-s 86400 > snapshot-a.json
python -m sim.orbint select archive-b.json --cutoff-s 86400 > snapshot-b.json
python -m sim.orbint.screen snapshot-a.json --gap-s 900 --output detail > pairs-a.json
python -m sim.orbint.screen snapshot-b.json --gap-s 900 --output detail > pairs-b.json
```

The `--irregular` clock varies the observation spacing and omits a pass.
Propagation, commands and density changes stay on their original grid.
The unscored interval from 41,850 to 44,550 s contains the second trim.
Compare against `passive`, `trims` and `density` separately with the same
clock and seeds. Count a trim in the pair ending at its epoch if sampled,
otherwise in the pair spanning it. Count positive time overlap with the
density interval. Report gaps separately from scored misses.

With the same sampling clock, distinct individual seeds and the same
common seed, the two products above share 85% of each component's error
variance. Each uses the original marginal covariance. Errors across
epochs within each product remain independent. The common draw follows
sample order, so keep the clocks identical for this experiment. The
evaluator must disclose the shared measurement ancestry separately.
Reusing the same source under another name adds no evidence. Keep the two
screens separate even if their decisions agree. Unknown ancestry also
leaves independence unverified.

Inspect scores and neighboring samples as well as flags. For example, use
seed 251 on the regular clock with the `passive` case, then use the `trims`
case with `--trim-m-s 0.006`. Both histories can yield
zero flags at the default threshold. A quiet screen leaves weak changes
unresolved. These are synthetic sensitivity checks with fixed inputs.
They provide no operational detection rate or estimate of intent.

## Compare competing forecasts

Which proposed change predicts later observations? Start with a **trusted**
Cartesian discovery snapshot and a fixed [comparison design](../examples/tracking_od/competition.json).
The `issue` command validates its scenario, fits each candidate with ONP and
freezes a forecast. Keep its SHA-256 separately before releasing later data.
The `score` command reads the saved predictions without fitting again.

This synthetic example uses the same fixed clock as the earlier exercise.
Use a fresh directory for artifacts. In an evaluation, keep the full archive
and the generation command with the evaluator. Share only the first snapshot
and a design with the forecaster. A host must enforce data separation.

```sh
python examples/tracking_od/long_history.py density archive.json --seed 401 --density-factor 4
python -m sim.orbint select archive.json --cutoff-s 26400 > discovery.json
python -m sim.orbint issue discovery.json examples/tracking_od/competition.json > issued.json
python -c "import json; print(json.load(open('issued.json'))['sha256'])"
```

After recording the printed digest, release the second snapshot. Substitute
the saved value for `ISSUE_DIGEST`.

```sh
python -m sim.orbint select archive.json --cutoff-s 30000 > later.json
python -m sim.orbint score issued.json later.json --sha256 ISSUE_DIGEST > comparison.json
python -m sim.orbint score issued.json later.json --sha256 ISSUE_DIGEST --summary
```

In Python, use `issue(discovery, design)` and
`score(issued, later, expected_sha256=pin)` from `sim.orbint.competition`.
Pin the discovery snapshot with `expected_sha256` on issue and the later
snapshot with `later_sha256` on score when those identities are available.
A digest checks content. It cannot establish when a human chose a model.

### Design a comparison

Use the `oel.orbint.competition.v1` design. Enter one to 32 strictly
increasing future observation epochs in `times_s` and two to 16 labeled
hypotheses with at most 64 variants total. Include a passive control.
Each hypothesis has a unique `id` and a nonempty `variants` list covering
one mechanism. Use elapsed SI seconds on the discovery clock.

| Variant kind | Fields in addition to `kind` | Prediction rule |
| --- | --- | --- |
| `passive` | None | Keep the baseline forces |
| `impulse` | `at_s`, `delta_v_km_s` | Apply a three-component inertial velocity jump before the observation at that epoch |
| `density` | `at_s`, `until_s`, `factor` | Multiply the declared positive density while drag is enabled, from the start up to the exclusive stop |
| `bias` | `at_s`, `offset_km_km_s` | Add a fixed six-component measurement offset from the start, leaving the physical state unchanged |

A proposed change must begin after time zero and by the last discovery
measurement. Predeclare any density end time. No future commands, plugins
or executable definitions belong in a variant. The example supplies the
candidate onset and a grid containing the generating factor. It tests
prediction under those assumptions. It does not discover arbitrary events.

Use a single independent six-component Cartesian measurement per epoch
in the same declared inertial frame, ordered x, y, z, vx, vy, vz in km
and km/s. Each extended Kalman filter uses the same initial state, prior
covariance and complete discovery rows. There is no candidate-specific
editing, gating or smoothing. The highest summed Gaussian innovation log
density selects one fixed variant per grid. The issue retains all trial
scores, selected states, covariances, forecast vectors and joint forecast
covariances. Grid selection leaves parameter uncertainty unmodeled.

The later snapshot must reproduce the original delivery cutoff exactly.
A planned row must have the measurement covariance assumed at issue, here
the final discovery measurement covariance. Every candidate receives the
same planned rows. Late discovery rows and other unplanned arrivals are
listed separately. Each residual is observed minus predicted. The joint
covariance includes the shared filtered state, propagated process noise
and independent measurement errors. Scoring uses the full Gaussian log
density, including the log determinant. A larger held-out score is better.

### Interpret the result

First read `status`. Missing epochs give `not_ready`. Failed trials or a
tie within a discovery grid give `review_required`. Neither has a winner.
Inspect failed trials in the original issue. Compare tied variants as
separate hypotheses in a fresh design before opening new data.

For `complete` comparisons, read `outcome`, `preferred_ids` and
`margin_nats` directly. The margin subtracts the second highest held-out
score from the highest across all grids. Identical grids share one entry
with multiple names. Distinct grids producing identical distributions are
reported together and tie if they lead.

- `no_supported_hypothesis` means every forecast fails the minimum
  upper-tail check on joint normalized innovation squared.
- `ambiguous` means the leading forecast fails that check while another
  passes, or the leading margin falls below `min_margin_nats`.
- `resolved_within_model_set` means the leader passes both tests. Even
  then, a competing explanation outside the design may fit the data.

For the worked example, the fourfold density candidate leads on six new
observations. The 5-nat margin requirement and 0.001 upper-tail floor are
illustrative, uncalibrated choices. Neither metric is a posterior probability
of a mechanism or an objective. Changing the grid, epochs or thresholds
after scoring requires a new untouched interval for confirmation.

## Discover an unknown change

Use this experimental route when the time and size of a possible change are
unknown. Supply a trusted Cartesian snapshot and a [discovery plan](../examples/tracking_od/discovery.json).
The plan declares a search budget, two future observation windows and the
decision thresholds. It accepts no event times, candidate magnitudes or
generating labels. For a known change or a hand-built grid, use `issue` above.

### Run a three-stage replay

Start with a fresh output directory. In this synthetic exercise the evaluator
creates the archive and releases only the requested snapshot at each stage.
Keep the generator, truth and archive away from the analyst. A digest binds
the file contents but cannot enforce when data became visible.

1. Freeze the search and both sets of forecasts using only the discovery snapshot.

```sh
python examples/tracking_od/long_history.py trims archive.json --seed 510 --trim-m-s 0.006
python -m sim.orbint select archive.json --cutoff-s 18000 > early.json
python -m sim.orbint discover early.json examples/tracking_od/discovery.json > search.json
python -c "import json; print(json.load(open('search.json'))['sha256'])"
```

2. Save that digest separately. Release the selection snapshot and substitute
   the saved value for `SEARCH_DIGEST`. Record the new ranking digest before
   releasing the final snapshot.

```sh
python -m sim.orbint select archive.json --cutoff-s 19800 > selection.json
python -m sim.orbint rank search.json selection.json --sha256 SEARCH_DIGEST > ranking.json
python -c "import json; print(json.load(open('ranking.json'))['sha256'])"
```

3. Check every frozen prediction on the reserved observations. Substitute
   the saved ranking digest for `RANKING_DIGEST`. Omit `--summary` to include
   the residual vectors and partition evidence.

```sh
python -m sim.orbint select archive.json --cutoff-s 21600 > final.json
python -m sim.orbint confirm search.json ranking.json final.json --sha256 RANKING_DIGEST --summary
```

The equivalent functions in `sim.orbint.discovery` are
`discover(early, plan)`, `rank(search, selection, expected_sha256=search_pin)`
and `confirm(search, ranking, final, expected_sha256=ranking_pin)`.
Pass `expected_sha256` to `discover` or `--sha256` on its CLI to pin the
first snapshot as well. Both later snapshots must reproduce the complete
earlier delivery history. Selection must close before the first confirmation
epoch. Use two nonempty, strictly ordered windows totaling at most 32 epochs.
The covariance and independence requirements for `issue` apply throughout.

### Read the search record

Use 5 to 160 discovery epochs. Each candidate starts at an observed epoch
with at least two observations before and two after it. The previous epoch
shows the sampling gap. Timing between samples is unresolved. OEL compares
passive motion with one change at a time.

- An instantaneous inertial velocity change has three fitted components in
  km/s and affects the observation at its onset.
- A persistent measurement offset has six fitted components in km and km/s.
- With drag and positive baseline density, fit a positive density multiplier.
  Test ends at each subsequent discovery epoch before the last and include
  persistence through the forecast. For a persistent candidate `until_s`
  is the forecast horizon, with no inferred end. This effective force change
  cannot identify atmospheric conditions or distinguish all drag errors.

`data.search` records the grid, exclusions, rejections and shortlists.
For screening, OEL linearizes ONP around the nominal prior, propagates
velocity changes with the state transition matrices and differences ONP
at ±1% density locally on each interval. It whitens the stacked residual
and response columns with the same joint covariance, including prior,
process and measurement uncertainty. A least-squares fit estimates the
continuous parameters for each timing choice. A rank-deficient fit or
nonpositive density estimate is recorded and excluded.

`targeted` keeps the lowest weighted squared errors within each family
(`per_family` from 1 to 4, earlier grid entries first on ties).
`exhaustive` requires `per_family: null` and at most 64 grid slots including
passive. It retains every admissible profile on that finite grid. Both
modes use the same continuous parameter estimates. Each retained variant
goes through the existing ONP filter and forecast comparison.
`data.issued.data.forecasts` keeps the exact discovery trial scores and
one fixed forecast per family. Screening can miss a better nonlinear fit.
Neither mode searches arbitrary mechanisms or all continuous parameter values.

### Interpret confirmation

Read `status`, `outcome` and `confirmed_ids`. The example should favor
`impulse` in both windows. Only matching, adequate, separated winners yield
`confirmed_within_model_set`. Different resolved winners give `reversed`.
An unsupported window gives `no_supported_hypothesis`. An unresolved lead
otherwise gives `ambiguous`. Missing observations or failed trials cannot
confirm a winner. An incomplete selection blocks confirmation.

Inspect `selection` and `confirmation` separately. These are marginal checks
on disjoint measurements with shared state uncertainty. Do not add their
scores or multiply their tail probabilities. The predictive covariance
conditions on the fitted variant and omits search and parameter uncertainty.
Thresholds are illustrative. A successful forecast establishes predictive
agreement within the tested set. Cause and operator intent remain open.

### Locate an impulse between measurements

When the maneuver time is unknown, set `"impulse_refinement": "continuous"`
in the [discovery plan](../examples/tracking_od/refinement.json). Omit this
field to retain the original epoch grid and conditional covariance. Either
search mode accepts the option. Only the impulse family changes.

To reproduce an off-grid example, start in a fresh output directory and
replace the first three commands of the replay with the following.

```sh
python examples/tracking_od/long_history.py trims archive.json --seed 510 --trim-m-s 0.012 --trim-offset-s 210
python -m sim.orbint select archive.json --cutoff-s 18000 > early.json
python -m sim.orbint discover early.json examples/tracking_od/refinement.json > search.json
```

Keep the printed digest and follow the same ranking and confirmation steps.
The evaluator delays the first trim to 14,610 s, between samples at 14,400
and 15,000 s. Only the evaluator receives the delay. To compare the two
methods, freeze both searches on the same early snapshot before releasing
either later window.

Each eligible first affected observation defines one timing interval,
open at the preceding observation and closed at the current one. At each
trial time ONP maps the velocity jump to a position and velocity response
at the first affected sample. The joint discovery fit solves again for the
three velocity components. A bounded scalar minimization also checks the
midpoint and both edges, starting one microsecond after the previous sample.
Gaps below 0.1 ms are unsupported. The 0.01 s optimizer tolerance describes
numerical stopping only. Long gaps can contain multiple local minima.

Read `previous_epoch_s`, `first_affected_s`, `at_s`, `evaluations`,
`endpoint_weighted_sse` and `weighted_sse` in the impulse search trials.
Each gap contributes one profile to the existing shortlist or exhaustive
grid. The full ONP filter evaluates the retained profiles. The slot limit
counts profiles, so continuous search costs more ONP evaluations at the
same slot budget.

The impulse entry in each window's `evidence` includes `impulse_uncertainty`.
Use `time_sigma_s`, `magnitude_m_s` and `magnitude_sigma_m_s`. The covariance
follows `parameter_order` in seconds and km/s. Magnitude uncertainty uses a
first-order projection along the estimated velocity change. The estimates
are local standard deviations within the selected gap. They omit alternative
epochs, search selection effects and uncertainty in the physical model.
A confirmed impulse family can still have poorly constrained timing.

- `time_sigma_crosses_observation` warns when one standard deviation extends
  beyond the selected gap. Avoid quoting a symmetric timing interval here.
- `weak_magnitude` marks a magnitude at most twice its local standard deviation.
  The linear magnitude approximation may be unreliable near zero.
- A zero impulse or singular parameter information prevents a complete fit.

OEL differentiates the first affected state using the ONP velocity transition
and small command-time shifts confined to the gap. Each discovery update
reduces the remaining sensitivity through the Cartesian Kalman gain. The
whitened innovation sensitivities give the local information for all four
parameters with the state estimate treated as uncertain. The forecast
propagates their remaining effect jointly across epochs. Inspect
`conditional_joint_covariance` for the fixed-parameter baseline and
`joint_covariance` for the covariance actually scored. Both use the same
point predictions. Never add the parameter contribution a second time.

## Reconstruct several corrections and test the next one

Can repeated velocity changes explain the observations better than a
sustained density change? If so, does the next predicted correction occur?
Use the optional `sequence` section of the [sequence plan](../examples/tracking_od/sequences.json).
The original single-change plan remains the default. This experimental
Cartesian workflow tests one future opportunity. It cannot establish an
operator's objective.

### Run the paired control

In a fresh directory, have the evaluator generate two archives with identical
early observations. Only one has a fourth correction. Keep the generator,
commands and complete archives separate from the forecaster.

```sh
python examples/tracking_od/long_history.py trims repeat.json --seed 811 --trim-m-s 0.012 --trim-epochs-s 3000 6000 9000 12000
python examples/tracking_od/long_history.py trims stop.json --seed 811 --trim-m-s 0.012 --trim-epochs-s 3000 6000 9000
python -m sim.orbint select repeat.json --cutoff-s 10800 > early.json
python -m sim.orbint discover early.json examples/tracking_od/sequences.json > search.json
python -c "import json; print(json.load(open('search.json'))['sha256'])"
```

Record the printed digest before opening either later arc. Use it for
`SEARCH_DIGEST` in both arms. Run the following commands once with
`repeat.json` and again with `stop.json` using separate output files.
Save each ranking digest before releasing the final observations.

```sh
python -m sim.orbint select repeat.json --cutoff-s 12600 > selection.json
python -m sim.orbint rank search.json selection.json --sha256 SEARCH_DIGEST > ranking.json
python -c "import json; print(json.load(open('ranking.json'))['sha256'])"
python -m sim.orbint select repeat.json --cutoff-s 14400 > final.json
python -m sim.orbint confirm search.json ranking.json final.json --sha256 RANKING_DIGEST --summary
```

In this example both arms should use the same three fitted corrections.
The expected `recurrence` results are `one_repeat_supported` for the fourth
correction and `stopping_preferred` for its absence. Both later windows
check the consequences of **one** predicted correction. A claim of
sustained periodic behavior needs additional cycles.

### Search and evidence

Set `max_events` from 2 to 4. Keep at least two samples before the first
affected observation, two after the last and a separation of at least two
sample indices between successive events. The search fits all three
inertial velocity components of every event jointly. It compares the result
with the passive, single-impulse, measurement-bias and eligible density
models on the same measurements. A simultaneous density change and impulses
are outside the candidate set.

Each order has its own `per_family` shortlist. Targeted search screens all
eligible combinations up to 16,000 per order. Above that it extends the
32 best combinations from the previous order by one admissible epoch.
Exhaustive search still requires at most 64 total discovery slots.
`data.search.sequence_search` records possible, searched, rank-deficient and
retained counts per order. Only retained joint profiles appear in the trial
list. `grid_size` includes unsearched slots. `exact_count` counts the
discovery fits and `total_fit_attempts` also counts the derived forecast.

With `"impulse_refinement": "continuous"`, the joint screen tests both
endpoint and midpoint starts. Two sweeps refine one event time at a time
inside its gap, solving for all velocity increments at every step.
This local search can miss a different combination of gaps. Grid runs
condition on exact sample times and report null time sigmas.

Inspect `data.issued.data.pattern` before ranking. Its candidate timeline
contains sample brackets, measurement IDs and fitted inertial and local
radial, in-track and cross-track (RIC) vectors. The timeline is a competing
explanation even if the result ultimately favors a different model.
The discovery ranking subtracts half the number of fitted parameters
times the natural log of the scalar observation count from the innovation
log score. It charges four parameters per impulse, three for density,
seven for a bias and zero for passive motion. This heuristic discourages
extra corrections. The sequence must lead by `min_margin_nats` and clear
the illustrative discovery upper-tail floor before its history is supported.
The tail uses the scalar count less the local fitted parameter dimension.
Neither diagnostic accounts for the full search over possible histories.

### When OEL predicts a repeat

At least three inferred events must pass the discovery checks. Each spacing
must be within `max_interval_deviation_s` of the mean spacing. Each local
vector's distance from the mean must be at most `max_relative_scatter`
times the norm of that mean. Weak fitted magnitudes block extrapolation.
Exactly one predicted opportunity must fall after the cutoff through the
last forecast epoch. Inspect `pattern.status` for the reason when OEL
withholds a prediction.

The repeat model adds the mean spacing to the last event time and rotates
the mean RIC correction into the inertial frame using the ONP forecast at
that epoch. The stopping model propagates the same fitted history without
another correction. Both are frozen before ranking. The scoring covariance
includes the joint fitted velocity errors and, with refinement, their local
timing errors. It retains the dependence of the predicted correction on the
same earlier events. Frame rotations, selected gaps and event count remain
fixed. Cycle-to-cycle variation and omitted mechanisms are unmodeled.
Sequence mode also propagates local parameter errors for the individual
impulse, density and bias competitors.

Read `outcome`, `confirmed_ids`, `pattern.status` and `recurrence` together.
`not_tested` means there was no eligible repeat forecast. `unresolved` means
neither stopping nor recurrence won both windows. A window entirely before
the predicted event cannot distinguish the two. A different or unexpectedly
timed maneuver can leave every forecast inadequate. Do not promote a
candidate timeline or a single high score into a confirmed event history.

## Compare stationkeeping rules over two cycles

For data-only exercise definitions, simulated onboard beliefs, bounded mission phases
and vehicle assumptions, see [executable hypotheses](orbital-hypotheses.md).

Do repeated corrections fit a clock or feedback from an orbital property?
The experimental [behavior plan](../examples/tracking_od/behavior.json)
adds five conditional alternatives to grid-based sequence discovery. It
requires a known opportunity cadence and actuator model. A good prediction
supports a rule in the declared set. It cannot establish operator intent.

### Replay a mapping exercise

Use the installed package and fresh filenames. Keep the complete archive
and optional key with the evaluator. Give the forecaster only the early
snapshot and the plan. Record each printed digest before the next delivery.

```sh
python examples/tracking_od/stationkeeping.py period archive.json --key truth.json
python -m sim.orbint select archive.json --cutoff-s 19200 > early.json
python -m sim.orbint discover early.json examples/tracking_od/behavior.json > search.json
python -c "import json; s=json.load(open('search.json')); print(s['data']['issued']['data']['behavior']['status'], s['sha256'])"
```

Continue only for `issued`. Substitute the recorded digests for the placeholders.

```sh
python -m sim.orbint select archive.json --cutoff-s 26400 > selection.json
python -m sim.orbint rank search.json selection.json --sha256 SEARCH_DIGEST > rank.json
python -c "import json; r=json.load(open('rank.json')); print(r['data']['report']['summary']['status'], r['sha256'])"
python -m sim.orbint select archive.json --cutoff-s 32400 > confirmation.json
python -m sim.orbint confirm search.json rank.json confirmation.json --sha256 RANK_DIGEST --summary > result.json
```

For the default period exercise the first three corrections span two
complete intervals. Both later forecasts are issued at 19,200 s. Look at
`outcome`, `confirmed_ids` and `supported_policy`. A supported policy gives
the frozen decisions at 24,000 and 30,000 s, including predicted pre-command
features, the most recent ascending crossings, pulse counts and prograde
velocity increments in m/s. A zero pulse count predicts coasting. A null
policy means no rule was confirmed. Inspect both windows' adequacy, margins
and equivalent predictions before reporting a conclusion. Never use the
largest score alone. The windows share the original state uncertainty.

### How the comparison works

The sequence discovery checks above apply through history support and weak
event screening. A separate one-repeat extrapolation's scatter and timing
tests do not constrain feedback. The history must have at least three
resolved impulses, an observation at the cutoff and at every opportunity,
and no gap over 900 s. The grid starts one opportunity interval after epoch
zero. Each forecast window must cover the next distinct opportunity and
a subsequent sample. Use an inclined low Earth orbit with a period between
4,000 and 8,000 s and a compatible ONP integration step. Unsupported histories
have no controller forecasts. See `data.issued.data.behavior.status` and
`history_search.pattern` for the reason and discovery evidence.

The estimator smooths the discovery arc, removes each fitted velocity jump
at its epoch and projects it along the incoming velocity. All policies use
the same ONP environment, discovery posterior and per-opportunity pulse cap.

- `altitude` uses osculating perigee altitude or, for `mean`, semimajor
  axis minus Earth radius. `period` uses the osculating orbital period.
- `ground_track` uses wrapped westward longitude error at the latest
  ascending equator crossing. OEL locates crossings by ONP root finding and
  uses simple GMST for Earth rotation. The reference starts at the first
  observed crossing and shifts west by 360 times the declared repeat days
  divided by repeat revolutions at each node. This tests local restoration
  of the grid. The short example cannot verify closure over 43 days.
- `fixed_schedule` rounds mean spacing to opportunities, anchors phase at
  the last correction and uses the rounded mean pulse count.
- `passive_drift` predicts no further commands after the shared history.

Each feedback controller multiplies its fitted trigger minus its feature by
the specified gain. The request is clipped to the available prograde budget
and rounded to pulses. Discovery inverts the rounding intervals and uses the
midpoint of their intersection. Coasting and saturation give one-sided
bounds. A null `compatible_interval` indicates an inconsistent history.
The midpoint of the conflicting bounds then gives a minimum worst-case
violation for forecasting. Inspect `history_pulse_errors` before interpreting
such a forecast. Each alternative evolves its own state through both
decisions. Covariance includes local historical impulse errors and conditions
on the frozen future commands. Trigger, pulse rounding, gain, timing and
model selection uncertainty are outside this calculation. Even a one-pulse
error can cause all alternatives to fail.

### Controls

The [generator](../examples/tracking_od/stationkeeping.py) produces noisy
Cartesian observations without controller telemetry. Compare `fixed_schedule`,
`passive_drift` and `unexpected` with the same seed and reuse one search.
Their early observations are identical. Compare `ground_track` with
`precise_track` for the same physical trajectory with measurement standard
deviations reduced by a factor of 20. Use `quiet` and `sparse` to check that
weak history and lost coverage block a claim. For `equivalent`, use the
period observations and set `behavior.altitude` to `mean` and
`altitude_gain_m_s_per_km` to 0.922 before discovery. The closely related
feedback laws can yield exactly the same pulses. Preserve the tie.

### Carry controller uncertainty through both cycles

For a distribution of possible corrections, substitute
[controller.json](../examples/tracking_od/controller.json) for
`behavior.json` at discovery. Use the same selection and confirmation
commands above with the new digests. Omitting `behavior.uncertainty`
preserves the fixed comparison. Try the `ground_track` exercise with
`--seed 932` under both plans. A single rounded command can miss an
observation even when other plausible triggers predict it.

The optional settings specify a power of two from 256 to 8,192 for
`samples`, an unsigned 32-bit `seed` for scrambled Sobol sampling and
`min_adequate_weight` in (0, 1]. The example uses 4,096 draws and requires
at least 1% of their weight on adequate paths. These are illustrative
analysis choices. Set them before opening either holdout. This mode
requires a positive definite initial covariance and deterministic ONP
between impulses. More than 64 distinct first actions or 256 distinct
pulse pairs across the rules stops the comparison without truncation.

Each draw uses the same discovery prior and measurements. OEL whitens
their local sensitivities to the initial state and the three velocity
components of every historical impulse. The resulting joint covariance
preserves dependence between corrections, observed crossings and the
forecast origin. Local derivatives include the shift in equator crossing
time, Earth rotation, and the direction of each prograde command.
Crossing identity, grid, gain, actuator quantum, cap and event count
stay fixed. Linearization can be poor near singular elements or when a
different crossing would be selected.

OEL rounds each draw's historical impulses and fits a trigger uniformly
within the compatible interval. Inconsistent intervals use the same
minimum worst-case violation as the fixed comparison. Read
`compatible_fraction` and `trigger_p05_p50_p95` alongside the nominal
trigger. The fixed schedule varies its rounded pulse count using the
same draws. Passive drift always coasts. Each draw keeps its trigger
through both operations. ONP propagates each distinct command sequence,
including the first command's effect on the second decision.

The issued `components` contain joint pulse pairs and weights. Within
each pair, OEL matches the mean and covariance of the local state draws.
The low-rank `state_root` projects that uncertainty to all requested
observations. Scoring adds the declared measurement covariance once.
The score is the log of the weighted sum of correlated Gaussian densities.
A path passes an arc if its innovation upper tail clears
`min_upper_tail`. A rule must clear the weight floor and lead by the
planned margin on selection, confirmation and the combined observations.
The combined check also requires sufficient weight on the **same paths**
passing all three checks. The checks reuse observations and their scores
must never be added together.

Read `supported_policy.decisions[].alternatives` for each opportunity's
forecast distribution and `supported_policy.paths` for the possible pairs.
`passes_all` marks consistency with the checks. `common_adequate_weight`
is their original total forecast weight. These weights do not establish
which commands occurred or give probabilities of intent. Inspect the
joint evidence and retain ambiguity for inconclusive cases. Sparse
components, the trigger model and the finite sample design can affect
the outcome. Repeat the frozen analysis with more draws and a different
sampling seed as a sensitivity check.
