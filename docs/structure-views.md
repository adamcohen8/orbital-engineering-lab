# ORBINT structure views

`examples/tracking_od/structure_views.py` is the visualization adapter for the
two structure studies in `structure_study.py`:

```sh
.venv/bin/python examples/tracking_od/structure_views.py \
  --domain formation --output /tmp/oel-structure-formation-views
.venv/bin/python examples/tracking_od/structure_views.py \
  --domain cislunar --output /tmp/oel-structure-cislunar-views
```

The output directory is create-only. It contains sealed typed packets,
declarative specifications, rendered bundles and `manifest.json`. The input
fit and the independent confirmation arc remain the source of truth; the
adapter does not propagate a new trajectory, convert a frame, or turn a
visual feature into an intent claim.

## One adapter, seven existing surfaces

The adapter uses the ordinary OEL visualization owners rather than a custom
web application or a structure-specific plotting recipe.

| View | Existing surface | ORBINT evidence |
| --- | --- | --- |
| V1 | typed evidence packets and plan compiler | discovery, fit, held-out rows, model and comparison digests |
| V2 | composable scientific plot planner and PNG/SVG renderer | position residuals by model and whole-arc log scores |
| V3 | spatial packet, frame labels and projection renderer | observed and frozen trajectories in chief RIC or Earth–Moon rotating coordinates |
| V4 | playback planner and supported movie encoder | availability-clock playback of residuals and prediction sigma |
| V5 | linked exploration, stable IDs and portable selection | model-linked residual and covariance panels with a replayable selection |
| V6 | bounded ensemble index, overview and exact rows | one indexed row for each model/confirmation epoch, with status counts and drillable IDs |
| V7 | local visual inquiry history | preview, mark inspection, reviewer attestation, exploratory hypothesis and replay |

V6's index is a view of the retained ORBINT metrics, not a synthetic
100,000-trial campaign. Resource qualification for large ensembles belongs to
the V6 scale tests. The structure adapter preserves the same count, status,
identity and exact-row semantics on the smaller real study output.

## Reading the bundles

`packet-metrics.json` is the common source for static, playback and linked
views. `packet-scores.json` records each tested model's log score, upper-tail
probability and adequacy status. `packet-geometry.json` labels the independent
confirmation trajectory separately from each frozen model trajectory. Every
packet has a digest and provenance string that points back to the fit and
confirmation digests.

The static and spatial receipts require the usual OEL visual inspection. For
V4, inspect both `contact-sheet.png` and the decoded `movie.mp4`; seek uses an
exact availability tick and never interpolates an unseen row. V5's
`selection.json` contains a scientific model ID, not a display index. V7's
`history` directory is a portable, append-only inquiry trace; its final
`replay` result verifies the reviewed mark and source binding again.

## Interpretation limits

The plots show a conditional comparison over the scheduled held-out arc. A
smaller residual or larger log score does not by itself establish deliberate
control, long-term stability, catalog truth, or a unique cislunar family.
Formation coordinates are labeled chief RIC. Cislunar coordinates are labeled
Earth–Moon rotating. Prediction sigma is the square root of the recorded
position-covariance trace and is not a coverage probability or pass/fail
bound. Inadequate or ambiguous model sets remain visible in the score table.

For a reproducible review, retain `manifest.json`, the packet digests and the
render receipts together. Re-run the producer and create a new output
directory when the fit, comparison or confirmation evidence changes.
