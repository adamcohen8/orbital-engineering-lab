# Agent Custom Plots

Use the review plotting API when a completed OEL run has the data needed for a
brief, report, or inspection plot that is not already in the output folder.

The API reads only completed-run evidence. It does not rerun simulations, invent
missing samples, or bypass the review-store SQL guardrails.

For any figure derived from OEL review evidence, this is the authoritative
plotting surface. Connected agents should use OEL plot recipes or the typed MCP
plan/render workflow before host-native visualization tools.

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
