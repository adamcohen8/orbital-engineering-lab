# Three-mode Earth-imaging fixture

`coastal_three_mode.yaml` records one deterministic 500-km, inclined two-body
trajectory (7,200 s at 2 s cadence) whose first coastal crossing is near
16°N, 95°W at about 100 s. EO, stripmap, and spotlight products are derived
after propagation, so payload, scene, threshold, and acquisition assumptions
can change without rerunning the orbit. The requests use a finite, bounded
Gulf of Tehuantepec coastal scene, two narrow timed dwell windows, and an
order-9 HEALPix bounds selection capped at 512 cells. Stripmap is an explicit
left-looking fixed-off-nadir beam with a finite rectangular FOV; spotlight uses
a finite 0.08-rad beam. The derived products retain qualifying and rejected
rows, ground-track provenance, and SAR SNR/CNR/SCR where radiometry is
available.

Validate and run the trajectory:

```bash
python run_simulation.py --config examples/imaging/coastal_three_mode.yaml --validate-only
python run_simulation.py --config examples/imaging/coastal_three_mode.yaml
```

Derive one immutable imaging product per mode from that completed run:

```bash
python -m sim.review imaging derive \
  outputs/examples/coastal_three_mode_imaging \
  --output-dir outputs/examples/coastal_three_mode_products_readme/eo \
  --request-file examples/imaging/coastal_eo_request.json --json

python -m sim.review imaging derive \
  outputs/examples/coastal_three_mode_imaging \
  --output-dir outputs/examples/coastal_three_mode_products_readme/stripmap \
  --request-file examples/imaging/coastal_stripmap_request.json --json

python -m sim.review imaging derive \
  outputs/examples/coastal_three_mode_imaging \
  --output-dir outputs/examples/coastal_three_mode_products_readme/spotlight \
  --request-file examples/imaging/coastal_spotlight_request.json --json
```

Derive the quality stores consumed by the fixed-catalog optimizer. The
declared `range_projection` convention is part of the fleet gate, so it is
validated with the product rather than inferred by the optimizer:

```bash
python -m sim.review imaging quality-derive \
  outputs/examples/coastal_three_mode_imaging \
  outputs/examples/coastal_three_mode_products_readme/stripmap \
  --output-dir outputs/examples/coastal_three_mode_quality_readme_v2/stripmap \
  --request-file examples/imaging/coastal_constellation_quality_request.json --json

python -m sim.review imaging quality-derive \
  outputs/examples/coastal_three_mode_imaging \
  outputs/examples/coastal_three_mode_products_readme/spotlight \
  --output-dir outputs/examples/coastal_three_mode_quality_readme_v2/spotlight \
  --request-file examples/imaging/coastal_constellation_quality_request.json --json
```

Query one of the bounded-grid cell centers in a derived product. The query
request is JSON because the CLI intentionally accepts the same typed request
as the Python and MCP facades. The coordinates below are a qualifying center
in the bundled order-9 coastal selection:

```bash
python -m sim.review imaging query \
  outputs/examples/coastal_three_mode_products_readme/spotlight \
  --request-json '{"latitude_deg":15.936557718666496,"longitude_deg":-95.009765625,"point_tolerance_deg":1e-9,"time_selector":"whole_run","ranking_metric":"coarser_axis_m"}' \
  --json
```

The response includes the winning acquisition, directional metrics, support
interval, source trajectory identity, and model provenance (including SAR
SNR/CNR/SCR). Use
`"time_selector":"at_time"` with `"time_s"` (or `"time_utc"`), or
`"time_selector":"range"`/`"overlap"` with elapsed or UTC bounds, for temporal
questions. Use `python -m sim.review imaging point ...` when evaluating a new
literal point rather than a point already materialized in the product.

For example, evaluate the scene center as a new literal point (the `-`
product argument tells the CLI to materialize a point product):

```bash
python -m sim.review imaging point \
  outputs/examples/coastal_three_mode_imaging - 16.0 -95.0 \
  --output-dir outputs/examples/coastal_three_mode_products_readme/spotlight_point \
  --request-file examples/imaging/coastal_spotlight_request.json --json
```

Review maps use the source-backed Natural Earth 10m Mexico coastline
(public-domain source; the source URL and extracted bounds are retained in the
local validation metadata). The EO fixture uses a representative 1 ms
exposure rather than a long smear-dominated dwell. To reproduce a review map,
use `python -m sim.review imaging map ... --plot <path>`; the renderer writes
the image, quality sidecar, and content-bound receipt beside the selected
product. Resolution-only SAR maps use the same trajectory and beam geometry
with the scene raster and SNR/CNR/SCR thresholds removed; a metric-selected
map can show the radiometric quality layer.

Run the portable coastal checks with `python -m pytest -q sim/tests/test_imaging_end_to_end.py`.

## Native constellation figure-of-merit examples

The two problem files in this directory exercise the native optimizer rather
than an adapter script. The fixed-catalog problem consumes the immutable
stripmap and spotlight quality products above. The generated ONP problem
constructs its member trajectories from the same scenario template, derives
the stripmap products, and then scores the fleet. Both write an immutable
summary, manifest, candidate map stores, and replayable evidence packet.

For the trusted generated scenario, allow temporary run products
outside the example file's directory:

```bash
export OEL_ALLOW_EXTERNAL_CONFIG_PATHS=1
```

First create the trajectory and products in a clean checkout using the
commands above; then validate and run the fixed catalog:

```bash
python -m sim.pro_constellation_optimization validate \
  examples/imaging/constellation_fixed_catalog.json
python -m sim.pro_constellation_optimization solve \
  examples/imaging/constellation_fixed_catalog.json \
  --output outputs/examples/imaging-constellation-fixed
```

The solve output chooses the recommended candidate when the service gate is
proven. Otherwise `best_evaluated_design_id` remains an explicitly
non-promoted diagnostic result. Query that candidate and copy one returned
`cell_id` into the point plot command:

```bash
CANDIDATE_ID=design-...  # use recommended_design_id or best_evaluated_design_id
CELL_ID=...               # use a cell_id returned by query
python -m sim.pro_constellation_optimization query \
  outputs/examples/imaging-constellation-fixed \
  --candidate-id "$CANDIDATE_ID" --cell-id "$CELL_ID"
python -m sim.pro_constellation_optimization plot \
  outputs/examples/imaging-constellation-fixed \
  --candidate-id "$CANDIDATE_ID" --metric service_fraction \
  --output outputs/examples/imaging-constellation-fixed/service-map.png
python -m sim.pro_constellation_optimization plot \
  outputs/examples/imaging-constellation-fixed \
  --candidate-id "$CANDIDATE_ID" --cell-id "$CELL_ID" \
  --output outputs/examples/imaging-constellation-fixed/cell-evidence.png
python -c 'from sim.imaging.optimization_plot import plot_constellation_output; plot_constellation_output("outputs/examples/imaging-constellation-fixed", "outputs/examples/imaging-constellation-fixed/cell-evidence.png", candidate_id="'"$CANDIDATE_ID"'", cell_id="'"$CELL_ID"'")'
```

The map and limiting-cell timeline are generated from the same native query.
To make the map clickable for an offline review hand-off:

```bash
python -c 'from sim.imaging.constellation_optimization import query; from sim.imaging.optimization_plot import write_constellation_evidence_html; p="outputs/examples/imaging-constellation-fixed"; r=query(p, candidate_id="'"$CANDIDATE_ID"'"); write_constellation_evidence_html(r, p+"/evidence.html")'
```

Open `evidence.html` locally and click a cell. The inspector displays the
status and serialized limiting, qualifying, and unknown witnesses without
making a network request.

The generated ONP problem uses the same native command surface:

```bash
python -m sim.pro_constellation_optimization validate \
  examples/imaging/constellation_generated_onp.json
python -m sim.pro_constellation_optimization solve \
  examples/imaging/constellation_generated_onp.json \
  --output outputs/examples/imaging-constellation-generated-onp
```

Use `query_window(output, start_s, candidate_id=...)` for a precise rolling
window. On a HEALPix product, `query(..., latitude_deg=..., longitude_deg=...)`
selects the cell containing that coordinate. A literal-grid product requires
the exact saved coordinate. Neither query reruns propagation. A status of
`unresolved` or `outside_start_domain` is retained in the result instead of
being inferred as a failed observation.
