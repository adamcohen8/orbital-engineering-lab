# Agent Custom Plots

Use the review plotting API when a completed OEL run has the data needed for a
brief, report, or inspection plot that is not already in the output folder.

The API reads only completed-run evidence. It does not rerun simulations, invent
missing samples, or bypass the review-store SQL guardrails.

For any figure derived from OEL review evidence, this is the authoritative
plotting surface. Connected agents should use OEL plot recipes or the typed MCP
plan/render workflow before host-native visualization tools.

## Plan a scientific view

Use the experimental local planner to check scientific data mappings before
rendering. Start with a verified OD review packet, a completed review root,
a pinned confidence assessment or an authorized revision snapshot. The
planner limits each collection or query to 10,000 rows. The CLI limits
specifications and packet files to 16 MiB each. Specifications accept
JSON or safe YAML without aliases. Source locations stay outside the spec.
Use the local static renderer for Cartesian and spatial PNG and SVG.
Use [synchronized playback](#animate-synchronized-evidence) for MP4 and exact
frame export. Use [linked views](#explore-linked-evidence) for offline HTML.

From the source distribution with OEL installed, try the synthetic example.

```sh
python examples/tracking_od/od_review.py > arc.json
python -m sim.review.visualization inspect arc.json > discovery.json
```

Inspect the frame, clock, reference, available fields, units and sample counts.
The returned example is a starting point. Adapt its layers to the question.

```python
import json
from pathlib import Path

discovery = json.loads(Path("discovery.json").read_text())
spec = discovery["example_spec"]
spec["panels"][0]["layers"].append(
    {"source": "arc", "mark": "point", "x": "time_s", "y": "Position error"}
)
Path("view.json").write_text(json.dumps(spec))
```

```sh
python -m sim.review.visualization plan view.json --source arc=arc.json > plan.json
```

In Python use `inspect_source(packet)`, `plan(spec, {"arc": packet})` and
`verify_plan(saved, {"arc": packet}, expected_sha256=original_digest)` from
`sim.review.visualization`. Keep the original plan SHA-256 separately. Recheck
with `python -m sim.review.visualization verify plan.json --source arc=arc.json --sha256 ORIGINAL_DIGEST`.
The check recomputes all values. Digests identify content and do not establish
authorship. Inspect any changed evidence and create a new plan.

- Bind up to four named sources by packet SHA-256 and table. The caller
  supplies files separately. Each panel needs a unique ID and one or more
  layers, with at most 16 layers across the view.
- Use the position table for elapsed seconds and distance in meters.
  Optional layer field `"window_s": [600, 1200]` includes both endpoints.
  Each planned row contains the original zero-based index, x and y.
  Null y means absent evidence. Check visible, missing and excluded counts.
  A gap supplies no evidence between epochs. A forecast packet alone gives
  no issue time. RSS sigma summarizes marginal covariance without a coverage
  guarantee. Only a supplied reference supports position error.
- Use the margins table separately with x set to `case` and y to `margin`.
  Its units and requirement come from the packet. Treat case labels as
  categories even when they resemble times.
- For a two-source overlay add a top-level
  `"join": {"left":"arc","right":"other","key":"time_s","cardinality":"one_to_one","tolerance_s":0,"missing":"retain"}`.
  Both position sources must agree on object, frame including clock and
  provenance, direction and reference. The crosswalk covers all input epochs
  before layer filters, with time and the two original indices. Unmatched
  indices stay null. Use `"reject"` to require identical sampling. No frame
  conversion, interpolation or statistical independence is implied.

### Render and audit a static figure

For two aligned panels, replace the overlay in the preceding example before
writing `view.json`. Use a separate panel per quantity. Rows are computed from the panel count and columns. Optional `layout.rows`
must match this count. The panel list sets
reading order and the layer list sets draw order at equal style priority.

```python
spec["title"] = "Forecast spread and realized error at retained epochs"
spec["layout"] = {"columns": 1, "share_x": True, "share_y": True}
spec["outputs"] = ["png", "svg"]
spec["panels"] = [
    {"id": key, "type": "cartesian", "title": name, "x_label": "Elapsed time",
     "y_label": "Distance", "layers": [
         {"source": "arc", "mark": "point", "x": "time_s", "y": name, "label": name}
     ]}
    for key, name in [("spread", "RSS sigma"), ("error", "Position error")]
]
Path("view.json").write_text(json.dumps(spec))
```

Plan again and keep the digest from that plan. Supply a new destination
on each attempt. Render recompiles the specification against the inputs
and runs the [plot quality checks](plot-quality-contract.md).

```sh
python -m sim.review.visualization plan view.json --source arc=arc.json > plan.json
python -m sim.review.visualization render plan.json --source arc=arc.json --sha256 ORIGINAL_DIGEST --output comparison
```

Keep the returned `receipt_sha256` separately. In Python import `render`
and `verify_bundle` from `sim.review.visual_rendering`. Call
`render(saved, packets, expected_sha256=digest, output=directory)` or
`verify_bundle(directory, packets, expected_receipt_sha256=receipt_digest)`.
The bundle contains `plan.json`, `receipt.json`, `table.json` and the
requested `figure.png` or fully vector `figure.svg`, or both. Read the table
alongside sparse plots. Check source identity, original row count, selected
indices, excluded and missing values, trial status and contributor lists
before making any population claim. Inspect actual pixels, compare values
and units to the input and check legends, readability and clipping. Replan
and inspect a revised figure if necessary. A shared legend is intentional.
Store the first result and review notes separately from the bundle.

#### Reviewing a revision

Check panel count, labels, title, units and requested output before and
after each revision. Reuse the original mappings for a change of theme.
When comparing separate time series in the same units, consider shared
limits. Keep individual panels when the question calls for separate panels.
If a view already answers the question, say so. Avoid duplicating layers
or inventing new quantities to justify a presentation change. RSS sigma
alone cannot establish conservatism or calibration.

Check claims against the table before handing off a figure. The render
receipt includes `comparisons` for eligible pairs of raw series with
matching physical units, source and x field. Each reports the absolute
difference at the lowest and highest matched x, even on log axes. These
are arithmetic checks on shared rows. Confirm physical comparability
before interpreting them. Duplicate x values, grouped marks, dimensionless
ordinates and summaries are omitted. Compare
values in the same units at the same coordinates. Distinguish an absolute
difference from a ratio, especially on a log axis. Compute each quantity
you discuss at both endpoints. A growing ratio does not determine how
the difference changes. Omit unverified explanations and trends. Report only the requested
quantities. A reference model is a comparator. Agreement between two
simulations cannot establish accuracy against reality. Do not infer a
validity threshold or a physical cause from a comparison alone.

Use point marks for non-time coordinates. Connected lines require a time
field. Preserve the original units unless the conversion is listed by
inspection. For positive quantities across orders of magnitude, use
`y_scale` set to `log` on the panel. Set `units` on a layer only.

#### Layout and presentation

- Set `style.theme` to `light` or `dark`. Markers and line patterns supplement
  color. A layer's `style` can set `opacity` and drawing `order`. Lines can set
  `color` (six-digit hex), `width`, `line_style` (one of `-`, `--`, `:`, `-.`),
  `symbol` and `size`. Points, ellipses and error bars accept those options
  except line style. Color grids use a fixed sequential palette. Use
  distinct short layer labels. Matching series across panels share a key.
- Use compatible units on a shared scale. A layer with `axis: right` has an
  independent ordinate with panel `right_label`. Panel `x_scale`, `y_scale`
  and `right_scale` default to linear. Use log for strictly positive point,
  line and interval data. For single-axis lines or points set panel
  `"inset":{"x_range":[0,600],"title":"Early samples"}` in display units.
  The detail sits beside its parent. Static layouts allow four columns,
  six rows and up to sixteen layers total.
- Panel `annotations` is a list. Use zero-based layer and original source row
  indices. For example, `{"kind":"measurement","layer":0,"row":0,"at":[0.4,0.8]}`
  draws the linked ordinate using the axis format and units. Use `event`
  for a vertical line and `interval` with an additional `end` row for shading.
  Use `annotation` with `text` for a linked interpretation. Free `text` and
  symbolic `equation` notes require `text` and `at` in axes fractions from
  the lower left. Use plain Unicode, for example `d = v t`. Never type
  numerical results into notes. Author-supplied interpretations are marked.
- Lines already show sample markers. Add `"wrap":{"origin":0,"period":360}`
  for phases in degrees. A jump over half a turn starts another segment.

#### Paired samples and scientific marks

To supply a small authorized table, use
`sim.review.visual_science.sample_packet(fields, rows, provenance=description)`.
Each field has a unit, role and definition. Every row contains all keys.
Use null for absent measurements. Numerical roles include `coordinate`,
`measurement`, `estimate`, `simulation`, `bound`, `variance`, `covariance`,
`component`, `weight`, `probability` and `relative_support`. The last three use
unit `"1"`. Text roles `identity`, `category` and `status` use a null unit.
Use the name `status` for status counts. Bind the returned packet with
table `samples`. The caller is responsible for provenance, calibration and
the meaning of supplied fields. A digest alone cannot verify those claims.

| Mark | Required fields beyond source, mark and x |
| --- | --- |
| distribution | Increasing `edges` covering the data. Optional `weight`. Omit y. |
| density | y, `x_edges`, `y_edges` and optional `weight` for a joint histogram |
| contour | y, `z`, interior `levels` and a complete rectangular grid |
| vector | y, `u`, `v` in the respective axis units. Each arrow ends at x + u, y + v. |
| ellipse | y, covariance fields `xx`, `xy`, `yy` (for example m^2, m*m, m^2), positive `radius` and a `covariance_region` interval |
| band or errorbar | y, `interval` and fields `lower` and `upper` bracketing y, or paired `quantiles` and optional `weight`. Bands require a positive `max_gap` in displayed x units. |

Bins are left-closed and right-open except for the inclusive last edge.
Weights are summed without normalization. Relative support cannot be labeled
as probability. Each interval declares `kind` and a nonempty `definition`.
Use `bounded_envelope` for supplied limits. Use `confidence_interval` or
`prediction_interval` only with a defined fractional `level` and method.
For example, a layer can use `"quantiles":[0.25,0.75],"weight":"w",`
`"interval":{"kind":"empirical_quantiles","definition":"Inverse weighted empirical CDF"}`.
At each distinct x the compiler retains original row identities, sorts
observations with their weights and selects the first positive-weight
value reaching the requested cumulative fraction. Error bars center on
the median. No Gaussian assumption or coverage guarantee is implied.

### Explore linked evidence

Use `python -m sim.review.visualization capabilities` and `inspect INPUT`.
Keep the ordinary `oel.visualization.v1` sources, layout and panels. Add
a top-level `explore` mapping. **Every offline linked viewer requires
`html` in outputs.** For a linked offline view plus a PNG, request
`outputs: [html, png]` even if the initial selection is empty. A PNG alone
freezes the visible marks and has no interactive controls. Use `embed` for
a host document, `svg` for a vector still and `mp4` with playback. Copy the `sources` mapping from
`example_spec` in discovery. Use the bound alias as every layer's `source`.
A linked layout takes only `columns`. For example, this independent
calibration view uses a paired sample packet, two panels and a selection.

```yaml
schema: oel.visualization.v1
sources:
  arc: {sha256: REPLACE_WITH_INSPECTED_DIGEST, table: samples}
layout: {columns: 2}
outputs: [html, png]
panels:
  - id: fit
    type: cartesian
    title: Calibration
    layers:
      - {source: arc, mark: point, x: offset, y: error, label: Offset}
  - id: drift
    type: cartesian
    title: Stability
    layers:
      - {source: arc, mark: point, x: age, y: error, label: Age}
explore:
  key: [instrument, run]
  filters: [site]
  weight: sample_weight
  actions:
    - {op: brush, panel: fit, x: [1, 2], y: [-3, 3], reason: Examine the cluster}
    - {op: filter, where: {site: North}}
```

Only `key` is required. Use a list of stable identity fields present in every
linked table. Include independent trial or run identifiers when names repeat.
Rows with one identity at successive epochs link across panels. The source
row key automatically includes time_s, simulation_time or horizon_s when
present. Supply optional `row_key: [station]` to distinguish simultaneous
records. Duplicate row keys are ambiguous. Decline an unsupported match
when genuine identifiers are missing. Never invent an index to join records.
Optional `weight` names a declared weight field constant for each linked ID.
`filters` permits exact matches on the named fields.

A filter restricts the population to an exact match. For a threshold
or disjoint subset, use brush or select. Pass values alone in `ids`.
For example, when `key: [sensor]` and sensor is a string, use
`{op: select, ids: [['7'], ['9']], reason: Inspect drift}`.
Never put field names in ID arrays. Each action uses `op` and the following
arguments. An optional reason on other actions except reset stays in the
trace without changing the selection reason.

| Operation | Arguments and effect |
| --- | --- |
| select | `ids: [[A, '3'], [B, '3']]` in key order, preserving types. A single key still needs nested arrays. |
| brush | `panel` ID and inclusive `x` and `y` pairs in displayed units. Both select and brush accept `combine` (replace, union or intersect) and `reason` (plain text). |
| filter | `where` mapping of allowed fields to scalar values. Use an empty mapping to clear. |
| mode | `value: selected` shows only chosen identities. `value: original` restores context. |
| summary | `value: selected` recomputes the unweighted mean of available plotted y rows in the selection. Default `original` uses all filtered rows. Highlighting and display mode alone never change the mean. Weights travel with the selection. |
| seek | Exact `tick` in the included playback schedule. |
| zoom | `panel`, `x` and `y` pairs. Camera uses `op: camera`, `panel` and integer `pose` from 0 to 3 in 90 degree azimuth steps from the recorded pose. |
| legend | `layer` as panel ID plus dot and zero-based layer index, e.g. `fit.0`, and boolean `visible`. |
| reason, note | `text` of up to 120 printable characters. A note appears on the view. |
| reset | Clear all interactions. |

Plan and render normally. The bundle includes `selection.json` (trace,
source identities, selected IDs, weights, counts and reason) and `view.json`
(resolved coordinates, bounds, camera and summaries). Denominators count
distinct included identities at that tick before filters. Excluded IDs have
no row passing the filters. Hidden legends and zoom affect drawing only.
An empty selection leaves the original population intact. Inspect the view
and export the selection as exploratory evidence. It never runs a study.

```sh
python -m sim.review.visualization replay plan.json --selection selection.json --source arc=arc.json --sha256 ORIGINAL_DIGEST --outputs html png svg --output restored
```

#### Linked renderer matrix

| Surface | Supported projection | State behavior |
| --- | --- | --- |
| HTML, embed | Up to 2 × 2 panels, Cartesian points, lines, explicit error bars, spatial points and trajectories | Drag to brush or zoom. Use Tab and Enter on ledger buttons, arrow keys on timeline, exact filters and legend toggles. Load or export selection JSON. |
| PNG, SVG | Same marks | Freeze the chosen tick, camera, zoom, filter, legend and annotation. Full selected IDs are embedded in metadata. |
| MP4 | V4 schedules, points, lines and trajectories | Freeze display controls and selection while advancing the recorded clock, including pauses. Inspect the decoded movie and contact sheet. |

Use linear numeric axes and optional layer style fields `color`, `size` and `width`. Labels, units,
`where` and `window_s` retain their ordinary meanings. Other geometry,
aggregated marks, right axes, insets, arbitrary callbacks and remote data
are unsupported. Use one source, tables of the same verified evidence, or
compatible issued products. For histories that advance knowledge in
as-issued mode, set `explore.through` to the final authorized tick. Include
only permitted ticks, fields, captions and IDs. The whole HTML file contains
all included frames. Filters and sliders cannot restrict access.

The plan is bounded to 16 MiB, 50,000 projected rows across panels and
ticks and 256 actions. Use `explore.include` with up to 1,000 explicit ID
arrays to package a subset. Omitted mark counts cover each layer at that
tick. Inspect the original source locally for excluded rows.

Python `sim.review.visual_exploration.replay(saved, packets, record,
expected_sha256=digest, outputs=["png"])` rebinds the original evidence
and recomputes the trace before rendering. The browser exposes a frozen
`window.OELView` version 1 interface in the loaded document. A trusted
local host can load the embed document into a same-origin iframe using
`srcdoc` and call `contentWindow.OELView.select([["A","3"]])`,
`seek(60)`, `dispatch(action)`, `export()` and `load(record)`. Methods
return detached selection records. Load only trusted viewer code. Compare
a retained receipt before distribution. Browser replay checks consistency
within that file. Python replay verifies the original sources.

### Explore large ensembles

Use `python -m sim.review.visualization ensemble-index ROWS.jsonl --metadata META.json --output evidence.db` for authorized, completed scalar observations. Supply each row once. Metadata gives a short `provenance` label and `units` mapping from each additional numeric field to its unit. Include only fields authorized for retrieval. A metadata-only index uses empty units. The required fields in every row are

- `family`, `variant`, `run`, `sample` as nonempty strings. Together these form a unique scientific key.
- `time_s` and `available_s` as numeric seconds for measurement and release on their respective clocks.
- `weight` as a nonnegative number, `event` as a label or null, and `status` as ok, failed, invalid, rejected or deferred.
- Every declared additional field, with null for a missing value. Use finite binary64 values.

Keep the returned digest. Use only trusted local, sealed indexes built here. Rebuild into a new path on revision. For Python, use `sim.review.ensemble_store.build(path, metadata, rows)` with an iterable. Never point this interface at a live review store.

Use `python -m sim.review.visualization ensemble evidence.db --sha256 DIGEST --request request.json`. Omit the request for discovery. The Python equivalent is `sim.review.ensemble.inspect_ensemble(path, digest, request)`. Each request is one JSON object.

| Request | Effect |
| --- | --- |
| {"action":"inspect"} | Discover fields and units. |
| {"action":"inventory"} | Count all statuses. Add level family, variant, run or sample for paged groups, with optional where, through, limit and offset. |
| {"action":"rows","where":{"family":"A"}} | Retrieve original records across all statuses, ordered by run and time. Supports through, limit and offset. |
| {"action":"estimate","view":{"x":"voltage_V","y":"current_A"}} | Estimate memory, disk, runtime, panels and frames before rendering. |
| {"action":"overview","view":{"x":"voltage_V","y":"current_A","bins":40}} | Inspect the full count grid, extremes, quantiles and display sample. Add --output NEW_DIR for viewer.html, figure.png, figure.svg, summary.json and receipt.json. |
| {"action":"drill","view":{"x":"voltage_V","y":"current_A","bins":40},"cell":[2,8]} | Retrieve complete eligible rows in a cell. Use the identical view. Use identity instead of cell for an ID prefix in family, variant, run, sample order. |

Choose **x and y from inspected units or time_s**. Use the most useful quantities for the question. The output field quantiles gives overall P05, median and P95 in that order. Check median_by_x_bin and occupied_bin_checks before describing a trend or change in interval width. A flat width range indicates equal widths. Null bins have no defined median. Only report relationships checked against full-population results. Read extremes.y_max and y_min for exact values, IDs and zero-based cell pairs. Each extreme reports tied_rows, the exact number of eligible rows with that value across all cells, and one example id. When tied, give the count and one verified example unless asked for every match. Never infer further IDs from a pattern across families. Another run can have a different release time. To verify an extreme, copy its cell or its id into a drill request with the same view. Inspect returned rows before reporting the identity. Use `limit` of 1 to 250 and follow next_offset. With `packet: true`, a nonempty page also supplies a paired sample packet for a custom linked view. Keep page statistics separate from population statistics.

Inside view use `where` for exact identity, event or status matches and `through` for an inclusive available_s cutoff. An overview counts every row in scope. Only ok rows with both quantities present contribute to density, extrema and empirical percentiles. Missing pairs are reported separately. Cells store [x bin, y bin, count, mass]. Bins include the lower edge and exclude the upper edge except at the maximum. A constant axis uses the middle bin. Exact empirical quantiles use unit row mass by default. Set `weighted: true` to use recorded row weights. Zero mass has no quantile. Density always shows counts. Do not infer independent trials, probabilities or confidence bounds from these summaries.

Use 2–80 bins, 0–32 representative runs and 1–256 time bins (`resolution`) per run. Defaults are 40, 8 and 32. Histories preserve extrema, event neighbors and missing data boundaries. Set a positive `gap_s` to join successive valid observations within that time separation. Without it histories show discrete samples. Reduced histories favor extremes and small families. They never enter a population statistic. Reopen the local index for full histories or changed filters. For offline drill-down, export an occupied cell from the viewer and pass `--selection cell.json` to drill in place of cell.

Reuse a trusted overview with `--reuse summary.json OVERVIEW_SHA256` using the digest returned by the original render. Source, algorithm version, filters and resolution must agree. A changed measurement or weight invalidates the old overview. The PNG and SVG freeze the overall population. Use exact drill rows with the linked viewer or playback for further custom figures and movies.

An optional top-level `budget` on overview sets planning ceilings for memory_mib, disk_mib, seconds, panels and frames. Estimates are heuristics for a warmed installation. They cannot guarantee elapsed time or enforce an operating system quota. Narrow the source, reduce bins or request fewer representatives if declined. The Python interface accepts a cancellation predicate as `cancel`. Output directories are create-only. Keep receipts independently. A cutoff restricts the returned data. It does not secure an index handed to another person.

### Investigate a visual finding

Use `python -m sim.review.visualization inquiry DIRECTORY REQUEST.json` or `sim.review.visual_inquiry.investigate(directory, request, packets, expected_head=head)`. Give each question its own **new** private directory. Retain the returned head digest separately. Every subsequent call needs the latest `--head DIGEST`. Inspect authorized sources first using the ordinary inspect command. Keep paths out of the request. Supply discovery packets with `--source arc=INPUT` on preview, inspect, review of a draft, propose and export. Use only `--source check=FRESH` on challenge. Reserve the alias check when pinning a check packet. For large ensembles start with the overview and retrieve exact drill packets. Label their population scope. A display sample cannot support a population claim.

Send one action per call. Use the following fields.

- `{"action":"begin","question":"...","discriminate":"...","revisions":3}` states the question and what evidence could distinguish alternatives. Set revisions from zero to three beyond the first attempt. Optionally set max_frames from 1 to 600. For a later matched challenge include check_sha256 from a separate precomputed packet. Keep its rows outside discovery.
- `{"action":"preview","reason":"...","spec":{...}}` uses an ordinary complete visualization spec. Use schema oel.visualization.v1, sources copied from example_spec, layout with columns, outputs such as ["png"] and panels. Each panel needs id, type cartesian and layers. Each scalar layer needs source, mark, x and y. Use point for a non-time x. A split by category uses group on the layer. A reason should explain what you expect to see or why you are revising. Each preview spends an attempt. A rejected attempt returns a diagnostic. Correct the error and preview again while budget remains. A draft includes a small preview and full artifacts under its numbered step. Keep all drafts private.
- `{"action":"inspect","marks":[{"panel":"fit","layer":0,"position":1}]}` checks the current draft and resolves displayed evidence. Use zero-based positions within that layer after ordering and filtering. Choose a frame index for a movie. For linked views omit frame for the frozen state. A distribution or density position refers to an individual contributor. Inspect table.json for the distribution and complete membership. Read the actual artifact, check numerical mappings and consider alternate explanations.
- `{"action":"review","decision":"revise","problem":"display","observation":"..."}` records a diagnosis before another preview. Use problem science to require a change to evidence or mapping. A detected unit conflict can also be resolved by correcting the label when the data and conversion are already correct. OEL compares common parenthesized unit suffixes. Review all labels yourself. If unresolved, record `{"action":"review","decision":"withhold","observation":"..."}` with limitations and remaining questions. This also permits a table-based explanation when a visual would mislead.
- `{"action":"review","decision":"accept","observation":"...","marks":[{"panel":"fit","layer":0,"position":1}],"inspections":{"figure.png":{"pixels":"..."}}}` needs one to sixteen visible references and specific observations for **every** required file. Review the full PNG and SVG separately, the decoded MP4 and contact sheet separately, and each HTML document at wide and narrow sizes, with live interaction and selection restoration. Use the exact keys in required. If a subset notice reports omitted marks, include scope subset on the review. Never extrapolate it to the original population. Only attest to checks actually performed. Automated checks cannot establish that a reviewer looked at a file.
- `{"action":"export"}` with `--output NEW_DIR` copies the reviewed bundle after rechecking the original evidence. No re-render or silent replacement. `{"action":"history"}` lists attempts, reasons and digests. Read each step's entry.json for its specification and findings. Use `{"action":"replay"}` with the original discovery sources and, for a checked inquiry, the check source as well. This rebinds the accepted visual, resolves the reviewed marks and repeats any matched comparison. History checks earlier draft hashes. It does not reinterpret superseded sources. A digest protects the trace only if retained independently.

A reviewed observation can lead to `{"action":"propose","hypothesis":"...","alternative":"...","experiment":"...","limitations":"..."}`. Propose a falsifiable prediction and a matched control. This saves the idea and reviewed evidence locally. No experiment runs.

For an optional matched check, include a test object on propose. For example, `{"source":"arc","pair":"batch","arm":"setting","control":"old","treatment":"new","outcome":"drift","unit":"m","direction":"lower","margin":0,"min_pairs":3}`. The outcome must appear in a reviewed mark. Use the raw declared unit. Select a pair identity and categorical arm, with two arms per pair. Freeze higher or lower, a nonnegative margin and minimum of at least two pairs before viewing the check data. Then send `{"action":"challenge","independence":"..."}` with the pinned check packet and explain its provenance. Both must be typed sample packets with the same field definitions and disjoint pair IDs. Compare treatment minus control within each pair. Use the same strict rule in your hypothesis and test. Every pair must exceed the margin in the declared direction. A tie at the threshold fails, even if the mean passes. Missing, invalid or insufficient pairs are inconclusive. A counterexample in complete data gives not_met. A met result applies only to the tested pairs. The challenge closes the inquiry. Report the discovery and check results separately, with the numerical contrasts, failed pairs, missing values and limitations. Establish independence separately. This is exploratory evidence, never automatic confirmation.

### Animate synchronized evidence

Use `python -m sim.review.visualization inspect INPUT` for fields and a source
binding. Start with the returned `example_spec` or a spatial example. Supply
one complete `oel.visualization.v1` document with `outputs: [mp4]`. Keep
`sources`, `layout` and `panels`. Add these top-level mappings, for example

```yaml
clock: {field: observation_cutoff, mode: as_issued}
playback:
  ticks: [0, 2, 4, 6, 8]
  fps: 2
  direction: forward
  events: [{at: 4, label: Scheduled inspection}]
  pauses: [{at: 4, frames: 2}]
```

Each panel needs `sync` alongside `id`, `type` and `layers`. For example

```yaml
id: pressure
type: cartesian
title: Pressure
x_label: Acquisition time
y_label: Pressure
sync: {show: history, xlim: [-1, 9], ylim: [0, 200]}
layers:
  - {source: arc, mark: line, x: time_s, y: pressure_kPa, max_gap_s: 2}
```

Use fixed bounds in displayed units, chosen independently of future
observations. Pad the axes. Choose `point` for isolated readings or `line`
for chronological samples. Only set `max_gap_s` where continuity is justified.
A missing value, segment change or recorded simulation event interrupts a
path. A missing row needs a gap threshold or explicit segment. No resampling.
Use `show: history` through the tick, `show: current` for exact matches, or
`show: trail` with positive `trail_s` for a rolling window on the driving clock.
The dashed cursor marks the tick on compatible time axes. Rings mark samples
active at that tick. Labels, filters and event text are author supplied.
Exclude future facts from all of them.

Choose `clock.field` and preserve the evidence mode.

- `observation_cutoff` uses paired samples with acquisition `time_s` and
  `available_s`, the first release after all processing, both in seconds on
  one origin. Use `as_issued` to show what was available then. Plot against
  acquisition to show delayed arrivals in their original positions. Never
  infer missing availability from acquisition. A late arrival is highlighted
  at release. Add its exact release tick to see the highlight.
  Each non-hold frame reports `observation.released_acquisition_s` (first
  eight distinct epochs), their total `released_epoch_count` and whether an
  acquisition at this tick is visible. To check a missed acquisition, compare
  the expected cadence with **all acquisition times** through the final
  cutoff. A delayed sample can arrive during a gap in acquisitions. A sample
  beyond the inspected cutoff is future evidence. Never count it as missing.
- `simulation_time` uses recorded elapsed seconds. Set `mode: retrospective`
  for completed runs, estimates and smoothed histories. An issued trajectory
  uses the mode of its fixed snapshot. This clock describes physical motion.
- `forecast_horizon` uses `horizon_s` from a single `forecast_comparison`
  snapshot. Issuance, mode and cutoff stay fixed. Pending scores remain null.
- `investigation_time` selects the last completed receipt at or before each
  tick in seconds. `hypothesis_revision` takes the exact ordered revision IDs.
  `computational_budget` also needs `clock.resource` set to `attempts`,
  `wall_s` or `cost`. These clocks select whole discrete snapshots. Include
  each intervening receipt or budget milestone. No trajectories between
  alternatives. Use revision IDs to resolve ties.

Numeric ticks are strictly increasing and define the playback window. Set
`direction: reverse` to play them backwards. Each tick gets one frame.
Optional events require exact ticks. Optional pauses add repeated frames
with the same state ID. Use 2–600 total frames, integer 1–60 fps, up to 30 s
and two million source-row visits. A fixed `playback.secondary` such as
`{field: candidate_id, value: A}` filters every panel. Use a grid of up to
two rows and two columns with one source per panel from the same evidence.
Use separate labeled layers for objects. Spatial panels retain the coordinate
rules below. A 3D camera requires `distance_km` and a fixed `focus_km` or
`track: {layer: 0, object_id: tip}` at every selected simulation epoch.
Use fixed colors and ordinary labels. Interactive HTML is outside playback.

Plan, verify and render with the commands above using a fresh output
directory and the retained plan digest. MP4 requires imageio and
imageio-ffmpeg. Inspect both `contact-sheet.png` and decoded `movie.mp4`.
For a requested epoch, use `--tick` with the exact clock value or revision
ID. Verify that the returned tick matches the requested epoch. Use
`--index` only for a zero-based encoded frame number, including holds.
Neither selector interpolates. Omit `--output` to print the selected state.

```sh
python -m sim.review.visualization seek plan.json --source arc=arc.json --sha256 ORIGINAL_DIGEST --tick 4 --output still
```

The export contains `frame.png` and `state.json`. Compare the RGB digest
with `frames.json` and the state ID with the plan. MP4 is lossy. The receipt
records decoded timing and each frame record gives the mean absolute RGB
error against its source pixels. State row indices are local to the visible
projection. Use `keys` for source epochs and identities. Only share permitted
projections. The full plan and movie cover the whole schedule.

#### Supply a completed branch

Call `sim.review.playback_timing.revision_history(entries)` with ordered
dictionaries containing `snapshot` (a completed `make_snapshot` packet),
`disposition`, `failed`, `reused`, `wall_s`, `cost` and `cost_unit`. Use
cumulative measured totals. Include failed trials in snapshot `attempts`
and count reused results separately. Bind the returned digest and product
table. Every snapshot needs a completion `receipt_s` and after the first
must identify its preceding `parent`. Only supply records available by
completion. For Python use `sim.review.visual_playback.seek` or
`sim.review.playback_rendering.export_frame` with the saved plan, packets,
`expected_sha256`, either `tick` or `index` and, for export, `output`.

### Compare recorded spatial views

Start with `inspect`. Copy a matching entry from `spatial_examples`, keeping
the source hash, ordered `xyz` triplet and exact `frame`. Choose a unique
panel ID and a short title for each view. Give both panels the same layer
filters and `aspect: equal`. Use `layout: {columns: 2}` without shared
Cartesian axes. A layer can use `where: {object_id: ...}` and an inclusive
`window_s`. Omit x_label and y_label on spatial panels. Use `point` for independent samples. A `trajectory` also shows
isolated samples unless you supply a justified positive `max_gap_s`.
Unknown continuity, a missing position, a segment or identity change,
filtered rows and recorded review events break paths. A line between samples
is a visual guide. Never infer a continuous extremum from it.

- Use `type: spatial_2d` with `plane` set to xy, xz, yz or the reverse
  order. The first coordinate runs right and the second up. In rectangular
  chief RIC these are x radial, y in-track, z cross-track. Filter to one chief.
  In a barycentric rotating frame, retain the producer’s X, Y, Z conventions.
  Rotation alone does not establish a local orbital basis.
- For `type: spatial_3d` omit plane. The panel or view accepts
  `camera: {projection: orthographic, azimuth_deg: -60, elevation_deg: 25}`.
  Azimuth increases from +x toward +y. Elevation above xy runs from −90
  to 90 degrees. Both locate the eye relative to focus. At zero angles the
  eye looks down the x axis toward the origin of the view, right is +y
  and up is +z. Positive `roll_deg` rotates camera right toward camera up.
  Camera coordinates are relative to focus. Declare `focus_km: [0, 0, 0]`
  or `track: {layer: 0, object_id: sample, time_s: 60}` for a selected row at
  an exact epoch. Default focus is the geometry bounding box centre.
- Use `projection: perspective` for a depth-dependent scale. Optional
  `distance_km`, `near_km`, `far_km` must put the focus strictly between
  the positive clipping depths. `fov_deg` sets a square window at focus
  (45 degrees by default for perspective, auto-fit for orthographic).
  Tick distances apply at the focus plane. Only an orthographic view has
  constant magnification at all depths. Even then a projection can shorten
  a displacement or conceal a crossing.
- Inspect `data.cameras` for resolved pose, right/up/outward basis and
  frame. Inspect each layer's `rows` for original km coordinates and
  `projected` for [source index, [right, up]] in km. Compare exact indices,
  times and units before interpreting the pixels. For a single complete
  ordered history, check `coordinate_summary` for signed endpoint changes
  and sampled spans in the recorded basis. Distinguish the final coordinate
  from both of those quantities. Check `drawn_paths` for trajectory links.
  An empty list means the figure has isolated markers only. Never rename rotating X, Y, Z as local
  orbital directions without a verified transform. Null projections retain
  a `visibility` reason. Occlusion checks apply to samples against spherical
  bodies. Meshes and surfaces are transparent guides. Hidden samples break
  lines. Visibility between samples is unverified. Use the saved plan for
  replay. Replan older spatial receipts before rendering.

#### Author spatial geometry and parameter views

Use `states` for the Cartesian estimates in an OD packet. The original
covariance supplies its position block in km². Review `object_state`
columns retain their historical ECI suffix even for CR3BP. Require the
recorded frame and explicit Earth–Moon system metadata for a rotating
review. Use `relative_state` only with the selected chief. Put incompatible
frames in separate panels. No implicit change of basis is performed.

For other authorized Cartesian histories, use
`sim.review.spatial_evidence.spatial_packet` with a named `provenance`,
a `frame` containing `axes`, `origin`, `epoch`, `time_scale` and
`orientation`, and a `role` of simulation, geometry, estimate or
reconstruction. Use the producer's right-handed axes. Supported identifiers
include eci, J2000, EME2000, inertial, body_fixed, ecef,
earth_moon_rotating, rotating and chief RIC. Each row declares
`time_s`, `object_id`, `segment` and `position_km` as a triple or null.
Supply increasing times per object. Change segment at each maneuver or
discontinuity. Supply a separate packet on a change of reference.
Optional `velocity_km_s`, `displacement_km` and `covariance_km2` must use
that same basis. The resulting table is `spatial`. A bearing or range
cannot supply a measured Cartesian position. Retain the producer and
assumptions of any separate reconstruction.

All spatial marks use `source` and the ordered `xyz` fields. Use `label`
to distinguish sets. Symbol sizes are in points and have no physical scale.
For a single anchor select one exact sample with `where` or `window_s`.

| Mark | Geometry in the recorded basis |
| --- | --- |
| body | One centre, label and positive physical radius_km. Optional exaggeration multiplies the displayed radius and its occlusion radius. |
| vector | Ordered components [dx_km, dy_km, dz_km] or [vx_km_s, vy_km_s, vz_km_s]. Use the matching vel_* fields for object_state. Positive scale is a multiplier for displacement or seconds for velocity. A cross identifies a zero vector. |
| plane | One centre and two independent half-edge triples u_km and v_km. |
| mesh, surface | Wireframe or translucent triangles. Each entry of faces lists three zero-based offsets into the selected vertices. |
| volume | One centre and three positive full box lengths size_km along the recorded axes. |
| ellipsoid | One centre, interpretation position_covariance and positive Mahalanobis radius. Draw principal and intermediate sections of a positive-definite 3 by 3 covariance. Degenerate or missing matrices fail. A radius alone supplies no coverage probability. |

For elliptic Earth-centred inertial histories with velocities, bind
`elements` in place of `states` or `spatial` in a Cartesian panel. The
OEL element conversion supplies a_km, ecc, inc_deg, raan_deg, argp_deg
and true_anomaly_deg. Undefined angles stay missing. Inspect phase_basis
before using phase_deg. A circular orbit uses argument of latitude, or
true longitude if equatorial. A line for a periodic angle requires
`wrap: {period: 360, origin: 0}` and a justified gap. Lines break on
wraps, missing values and convention changes.

### Inspect a completed study

Use a trusted output directory as the input to `inspect` and as the
right-hand side of `--source name=...`. In Python supply a `pathlib.Path`.
The planner freezes a read-only review snapshot and records its identity,
queries and original row counts. It reads spacecraft resources (including
sunlit fraction, power and temperature), supported thermal nodes, object
states and relative states. The recorded state frame controls spatial use.
Incomplete slices remain available through the review query interface.
Finish writing and checkpoint the study before planning.

For completed workflows the adapter reads numeric summary metrics and
supports artifact sizes, campaign runs, validation durations and benchmark
variant summaries when present. Scalar summaries can also come from a
completed workflow manifest with no database. Unknown units remain unknown.
The planner never follows artifact references or executes saved queries.

For an engineering assessment, supply the independently retained **study
plan** digest with `inspect assessment.json --plan-sha256 DIGEST`. Use
`--source study=assessment.json --confidence-plan study=DIGEST` on both
plan and verify. In Python pass `ConfidenceEvidence(packet, digest)` from
`sim.review.visualization`. The confidence owner rebuilds the ledger.
Each requirement table retains planned iterations, case identities, trial
and requirement status, observations and signed margins. An unattempted
trial stays in the population. Check the requirement operator even when
the margin is zero. The view digest used by verify is separate.

### Select and summarize

Set options on each **layer**. For example, with the thermal network
compute burst review, bind the `spacecraft_thermal_nodes` table as `heat`.
This layer summarizes available payload heat over half-open 60 s bins.

```json
{
  "source": "heat", "mark": "point", "x": "time_s", "y": "internal_heat_w",
  "where": {"node_id": "payload"}, "window_s": [0, 600],
  "group": "object_id", "bin": {"origin": 0, "width": 60},
  "summary": "mean", "units": {"y": "kW"}, "order": "ascending"
}
```

- Up to eight equality filters combine with the inclusive time window.
  Group by a field. Order by x using `source`, `ascending` or `descending`.
  Bin and filter in native units. A sample at the window's upper endpoint
  may start its own bin. Empty intervals receive no invented rows.
- Point summaries use count, sum, mean, min or max per group and x value
  or bin. Inspect `membership` for every contributor index, valid count
  and total before interpreting a result. Values without evidence remain
  null, except the count of available values can be zero.
- Display conversions use only the pairs reported by inspection. Supply
  separate panels for incompatible units. Declare `max_gap_s` on a line
  or trajectory to permit connections between adjacent retained samples.
  Without a declared limit the segments remain separate. No interpolation
  or dynamics runs in the planner.
- Joins require one-to-one keys. A positive time tolerance in seconds is
  permitted only on `time_s`. Ambiguous matches and reused partners fail.
  Both original epochs survive. Exact identity keys include measurement,
  candidate, case digest, object and node identifiers where unique.
  An overlay never authorizes a physical transformation.

### Link an issued projection to its available scores

The following synthetic example exercises the planning contract. Its
coordinates are illustrative and carry no orbit-fitting claim.

```sh
python examples/tracking_od/linked_evidence.py tracks > tracks.json
python examples/tracking_od/linked_evidence.py errors > errors.json
python -m sim.review.visualization plan examples/tracking_od/linked_view.yaml --source tracks=tracks.json --source errors=errors.json > linked.json
```

The snapshot producer supplies authorized records to
`sim.review.visual_snapshot.make_snapshot`. It removes unavailable rows
and replaces future outcomes with pending entries **before** calculating
the visible digest. Set `issued_s` relative to the common origin (default
zero). A score requires both the realization epoch and its availability
to be at or before the cutoff. Give downstream users only that permitted projection.
A digest cannot decide access rights. Never include restricted data in
labels or identifiers. A different cutoff or retrospective comparison
requires a separately issued snapshot. Retrospective mode stays explicit.
Unversioned completed studies cannot be relabeled as issued snapshots.

The example binds two products at one revision, with identical frame,
system constants, cutoff and mode. Inspect `selection.members` to trace
each candidate to rows in both products. Axes use equal spatial scale.
The six clock choices are simulation time, observation cutoff, investigation
receipt time, hypothesis revision, forecast horizon and computational
budget in attempted trials. Each plan records ticks available in that
snapshot. A missing clock fails explicitly. A static plan describes one
revision. It never follows parent references.

A view may request light or dark `style.theme`, a six-digit hex layer
`style.color`, and a spatial `camera` with `azimuth_deg`, `elevation_deg`
and `projection` set to orthographic or perspective. Optional `interactions`
include inspect, select with a linked selection and seek with a clock.
These are planning instructions for subsequent renderers. The planner
emits no image, movie or interactive client.

## Python API

```python
from sim.review import EvidencePlotter, ReviewWorkspace

workspace = ReviewWorkspace.open("outputs/my_run")
plotter = EvidencePlotter(workspace)

plotter.line(
    sql="SELECT time_s, range_km FROM relative_state ORDER BY time_s",
    x="time_s",
    y="range_km",
    title="Relative range over time",
    x_label="Time (s)",
    y_label="Range (km)",
    artifact_id="brief_relative_range",
    style="dark",
)
```

The plot is saved under `review/figures/` by default, styled with the OEL plot
theme, and recorded in `review/generated_artifacts.json` with provenance.
`ReviewWorkspace` and `EvidencePlotter` open complete run or workflow review
stores. Partial review slices are intentionally query-only and must be opened
with `python -m sim.review slice query`; they are not plotter inputs.
Static review plots also apply the supported
[OEL Plot Quality Contract](plot-quality-contract.md), including stable
axis-wide numeric formatting and renderer-level overlap, clipping, font, and
legend checks. Its automated receipt does not replace the visual QA below.

## Plot QA Before Handoff

Agents must inspect generated plots before handing them to the user. A plot is
not done just because the command succeeded.

Minimum QA loop:

1. Generate the plot.
2. Open or render the saved artifact.
3. Check for common presentation defects:
   - legend covers important data,
   - title, axis labels, tick labels, or footer text overlap,
   - long category labels are unreadable,
   - text is clipped at the figure edge,
   - colors or line styles are too hard to distinguish,
   - plotted data is squeezed into a tiny region by an outlier or bad axis,
   - the figure is blank, nearly blank, or missing expected series.
4. Fix the plot before handoff when any defect is visible. Prefer a clear
   layout change over cosmetic tweaks:
   - move the legend outside the axes or to an empty corner,
   - rotate or shorten long tick labels,
   - increase figure size,
   - add margins or use tighter layout,
   - split a cluttered multi-series plot into separate figures,
   - use a bar chart or table when category labels dominate the view,
   - adjust the query or axis mapping when the data does not match the request.
5. In the final response, mention the artifact path and the evidence source
   used. If a visual issue remains because the data is inherently dense, call it
   out plainly.

## CLI

```bash
.venv/bin/python -m sim.review.plot outputs/my_run \
  --sql "SELECT time_s, range_km FROM relative_state ORDER BY time_s" \
  --x time_s \
  --y range_km \
  --title "Relative range over time" \
  --artifact-id brief_relative_range
```

The same CLI is available as a `sim.review` subcommand:

```bash
.venv/bin/python -m sim.review plot outputs/my_run --recipe relative_range
```

Use `--dry-run --json` to validate the query and plot mapping without writing a
figure:

```bash
.venv/bin/python -m sim.review.plot outputs/my_run \
  --sql "SELECT time_s, range_rate_km_s FROM relative_state ORDER BY time_s" \
  --x time_s \
  --y range_rate_km_s \
  --dry-run \
  --json
```

## Built-In Recipes

List available recipes:

```bash
.venv/bin/python -m sim.review.plot --list-recipes
```

Common recipes include:

- `object_eci_radius`
- `relative_range`
- `relative_range_rate`
- `relative_velocity_components`
- `relative_position_ric_2d`
- `burn_activity`
- `ground_access`

The campaign recipes use workflow review tables at the campaign output root:
`campaign_closest_approach` reads Monte Carlo runs, and `sensitivity_effects`
reads sensitivity rankings. They need those recorded tables and are not
single-run scenario plots.

In Python:

```python
plotter.relative_velocity_components(style="light")
plotter.relative_position_ric_2d(style="light")
plotter.burn_activity(artifact_id="brief_burn_activity")
```

`relative_position_ric_2d` creates equal-aspect I-R, I-C, and C-R panels from
the rectangular-RIC columns already recorded in `relative_state`. It marks the
chief origin and the first and last deputy samples. It does not reconstruct or
approximate missing RIC evidence.

## MCP Workflow

Read `oel://review/plot-recipes/v1` to discover the same authoritative recipe
registry used by the CLI, Python API, agent-task runner, and MCP.

Use `oel.plot_evidence.v1` when a supported recipe matches. When it does not,
call `oel.plan_review_plot.v1` with a typed read-only query and chart mapping.
The plan returns a content-bound `plot_plan_id` and performs no write. Echo the
same specification and ID to `oel.render_review_plot.v2` with an operator-
approved write reference. A changed query, chart mapping, or review store makes
the plan ID stale and rendering fails closed.

For motion rather than a static figure, read
`oel://review/animation-recipes/v1`, call `oel.plan_review_animation.v1`, and
render the unchanged content-bound plan with
`oel.render_review_animation.v1`. Version 1 supports the
`relative_position_ric_2d` and `atmospheric_pass_3d` recipes. The atmospheric
pass produces a bounded orbital-plane movie with attitude-derived vehicle
orientation, lift and drag arrows, engine plume state, altitude, plane change,
eccentricity, atmospheric heat rate, and optional recorded temperature. It can
read standard review tables or a typed JSON evidence document supplied through
`extra.evidence_path`. Both recipes produce an MP4 or GIF, a structured quality
receipt, and a deterministic contact sheet. Inspect both visual artifacts
before handoff; see the
[OEL Animation Quality Contract](animation-quality-contract.md).

For a portable atmospheric-pass product without a review SQLite store, use the
typed Python helpers `sim.review.plan_portable_atmospheric_pass` and
`sim.review.render_portable_atmospheric_pass`. The plan ID binds the exact JSON
digest, recipe, specification, and frame plan. The renderer fails closed when
the JSON or specification changes.

The render result includes the artifact, query and review-store provenance,
automated QA checks, and `visual_qa_status: pending_agent_review`. PNG and SVG
results are also returned as MCP image content so the agent can perform the
required visual inspection in the same workflow.

## Custom Plot Types

Supported plot types:

- `line`
- `scatter`
- `bar`
- `histogram`
- `heatmap`

Grouped bars place each series side by side within a shared x category. Return
one SQL row per x category and group, aggregating repeated pairs in the query.
Grouped histograms use shared value bins and show the count for each series.
Heatmaps use the group column as the vertical dimension and one numeric column
as the color scale. Aggregate repeated rows so each x and y category pair has
at most one finite value. Filter or bin the query to keep the product of the x and y
category counts within 1,000,000 cells. Each axis displays a sample of up to ten
category labels while retaining every cell.

Examples:

```bash
.venv/bin/python -m sim.review.plot outputs/my_run \
  --sql "SELECT range_km FROM relative_state" \
  --type histogram \
  --y range_km \
  --title "Relative range distribution"
```

```python
plotter.heatmap(
    sql=(
        "SELECT station_id, object_id, SUM(access) AS access_samples "
        "FROM ground_access GROUP BY station_id, object_id"
    ),
    x="station_id",
    y="object_id",
    value="access_samples",
    title="Access samples by station and object",
)
```

## Agent Rules

- Inspect available tables before inventing a query.
- Use only `SELECT` or `WITH` SQL.
- Do not run a new simulation to create data for a requested post-run plot
  unless the user explicitly asks for a new study.
- If a needed table or column is absent, say what evidence is missing.
- Prefer recipes for common OEL plots, then use custom SQL for the specific
  question.
- Include the SQL query or recipe name when summarizing what a generated plot
  shows.
- Visually QA every generated plot before handoff and revise unprofessional
  artifacts instead of presenting them as finished.

For table inspection without plotting, use `.venv/bin/python -m sim.review`.

## Thermal evidence recipes

Resource-enabled review stores expose six additive recipes for thermal and
electrical inspection. They consume retained review evidence and never rerun
the resource solver.

| Recipe | Evidence view |
| --- | --- |
| `spacecraft_thermal_temperature_activity` | Bulk-node temperature history, with retained control events, operating limits and activity spans overlaid when present |
| `spacecraft_thermal_heat_flow` | Aggregate absorbed, internal, conducted and radiated heat rates in W, with retained interval-integrated link energy shown separately in J when present |
| `spacecraft_thermal_network` | Node-state diagram with signed arrows and heat-flow labels from the additive `resource_link_flows` table when present |
| `spacecraft_thermal_energy_balance` | Thermal terms plus electrical inputs and residuals in separate panels |
| `spacecraft_thermal_surface_loading` | Recorded face area, applied flux and heat. With `examples/thermal/synthetic_surface_mesh.json`, it maps explicit face polygons to nodes; it does not infer a continuous surface-temperature field |
| `spacecraft_thermal_comparison` | Temperature, battery state, served load and unmet load by retained object |

For example:

```python
plotter.recipe(
    "spacecraft_thermal_energy_balance",
    output="review/figures/thermal_energy_balance.png",
)

plotter.recipe(
    "spacecraft_thermal_surface_loading",
    surface_mesh_path="examples/thermal/synthetic_surface_mesh.json",
    output="review/figures/thermal_surface_loading.png",
)
```

Thermal tables are additive across OEL 1.x. If an older store lacks optional
battery, atmospheric, residual or face-ledger columns, the recipe produces a
reduced view using only finite recorded series. It never substitutes zero for
an unavailable measurement. A recipe fails with an evidence diagnostic when
its required table or primary quantity is absent. Bulk node temperature is a
model state and should not be described as a resolved surface temperature.

The network renderer uses a layout derived only from recorded node IDs and
link endpoints; its layout coordinates are not spacecraft geometry. Arrow
direction follows the sign of the retained conductive flow relative to the
declared source-to-target link, while color and width encode that signed flow.
The surface
renderer uses geometry only when a caller supplies an explicit face-to-node mesh
fixture or geometry-bearing query. The checked-in mesh is a public-safe
synthetic presentation fixture, not a thermal model input.

## CR3BP research figures and movies

For Earth–Moon CR3BP evidence, use the frame-aware local
[CR3BP research workflow](cr3bp-research.md): `python -m sim.review cr3bp` or
`sim.review.render_cr3bp_research`. It provides rotating/nonrotating and
barycenter/P1/P2 trajectory projections, zero-velocity slices with forbidden
regions, Jacobi diagnostics, and GIF/MP4 animations with contact sheets.
Do not route rotating states through ECI recipes merely because legacy review
columns contain `eci` in their names. When the active MCP registry lists the
experimental CR3BP tools, plan with `oel.plan_cr3bp_render.v1` and render with
`oel.render_cr3bp.v1` using the unchanged specification, returned plan ID, and
approved write scope. Read the frame, slice, conservation, and visual QA rules
before presenting output.

For a maneuvering CR3BP spacecraft, select `--jacobi-mode instantaneous` with
`--kind zero_velocity --movie-format mp4` (or GIF) to animate the contour and
forbidden shading from recorded C(t). Explain that this is an instantaneous
coast boundary, not a conserved barrier during thrust. Check sample cadence,
coast stability, contour motion during the burn, per-frame C/time provenance,
and both encoded movie and contact sheet. The default fixed-C mode remains
appropriate for an unforced reference contour.


### Comparing separate runs

Use a distinct label for each model, schedule or resolution. This command
reads one object per source and aligns the recorded elapsed times without
interpolation. It rejects disjoint time ranges and truncated histories.

```bash
oel study compare-resources --evidence monitor=outputs/monitor --evidence protected=outputs/protected --output-dir outputs/comparison
python -m sim.review outputs/comparison --query "SELECT label, source_sha256, minimum_margin_k FROM resource_sources"
```

Use the `spacecraft_thermal_comparison` recipe on `outputs/comparison`.
The four panels separate temperature, battery fraction, served power and
unmet power when those quantities are present. A missing temperature limit
leaves the recorded margin empty. The source table binds each label to the
original review database and object. Supply `expected_digests` to
`sim.review.resource_comparison.materialize_resource_comparison` to require an
exact source match on rebuild. Equal elapsed time does not establish equal
orbital epoch, vehicle or environmental inputs.
