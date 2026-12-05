# Earth-imaging coverage and review

OEL's imaging workflow is a deterministic post-processor for a completed
trajectory. It reads the source review store without modifying it, evaluates an
EO or SAR payload at literal WGS84 points and retained map cells, and writes a
content-identified derived review product. A second request can then answer
questions such as “what was the best resolution at this latitude and longitude
during the run?” without repeating the orbit propagation.

The workflow is for environmental Earth-observation analysis. It is a
performance and collection-opportunity model. It does not command a spacecraft,
schedule a real mission, claim calibrated payload performance from nominal
specifications, or make a detection or operational decision.

## Capability model

The reusable capability is independent-target imaging. Given a completed
trajectory, an EO or SAR payload, a scene model, and a target set, OEL searches
the retained trajectory for admissible collection opportunities and evaluates
the complete sensor model at each target. A target set can be one literal
WGS84 point, a regional HEALPix selection, or an opted-in full-Earth grid.
Every result retains the target, opportunity interval, pointing solution,
sensor mode, quality ledger, and source provenance in one immutable review
product.

Use `view_kind: collection_opportunities` with
`pointing.mode: independent_target` when the question is what the payload
could collect if it were pointed independently at each target. Use
`view_kind: simulated_acquisitions` when the request supplies an achieved or
declared acquisition timeline and asks what that timeline collected. The
opportunity result is a performance envelope. It is not a tasking record or a
claim that an image was produced.

The same capability covers the supported payload modes.

| Payload family | `payload.mode` | Independent-target result |
| --- | --- | --- |
| Electro-optical | `framing` | Exposure geometry, GSD, optical/detector/motion resolution, and optional response criterion at each target. |
| Electro-optical | `pushbroom` | A separate look command for each candidate line, held as the detector sweeps the target. Quality uses the detector exposure and projected ground motion. |
| SAR | `stripmap` | A fixed cross-track look for each broadside crossing. Resolution, SNR, CNR, SCR, and NESZ use the same supported aperture and scene. |
| SAR | `spotlight` | Steered aperture geometry and the same resolution and radiometry ledger, subject to the declared steering and aperture limits. |

The solver preserves sample gaps and segment boundaries. A target with no
qualifying opportunity is retained as a complete no-opportunity result, while
an opportunity with missing attitude, scene, or sensitivity evidence is
reported as unavailable with its reason. It does not bridge an untrusted gap
or combine resolution from one collection with SNR from another.

The review facade gives the narrower workflows their common source:

```python
from sim.review import derive_imaging, evaluate_imaging_point, query_imaging_map

product = derive_imaging(
    "outputs/completed_run",
    {
        "analysis_id": "earth_imaging",
        "object_id": "satellite_a",
        "payload_id": "eo_or_sar_payload",
        "payload": payload,
        "pointing": {"mode": "independent_target"},
        "view_kind": "collection_opportunities",
        "grid": {"order": 3, "allow_full": True},
        "scene": scene,
    },
    output_dir="outputs/completed_run/imaging/earth_imaging",
)

world = query_imaging_map(product["product_dir"], {
    "metric": "coarser_axis_m",
    "time_selector": "whole_run",
})

at_epoch = evaluate_imaging_point(
    "outputs/completed_run", product["product_dir"], 34.2, -119.4,
    selection={"time_selector": "at_time", "time_s": 1200.0,
               "ranking_metric": "coarser_axis_m"},
)["answer"]
```

The `grid` entry can be narrowed to a region or replaced by `points` for a
set of literal coordinates. The point query can select the best qualifying observation during the
whole run, at an elapsed time or supported UTC epoch, by completion time, or
within a complete-aperture time range. A map query applies the same selector
to every stored target. The query never recomputes a metric from independent
map layers.

For an exact epoch, framing centers the shutter exposure, pushbroom centers the
selected detector line's exposure, and spotlight centers the requested aperture.
Stripmap evaluates the entire qualifying broadside aperture containing the epoch.
For an interval or the full run, the best value is the best supported collection
found at the configured search cadence and limits. The product records truncated
searches and trajectory gaps.

For a target that was not included in the original grid, the point route
evaluates that literal latitude/longitude against the same completed
trajectory and request identity, then writes a sibling point product. This
keeps the exact-coordinate answer on the shared capability path while leaving
the original full-Earth product immutable.

There are two related time operations. `opportunity_epoch_s` asks the
independent-target solver to evaluate the target at one exact elapsed epoch
while deriving the opportunity. `opportunity_epoch_utc` is the corresponding
absolute-UTC form when the source trajectory has a supported UTC contract.
After opportunities are stored, `time_selector: at_time` (with `time_s` or a
supported UTC value) selects a stored complete observation that contains the
requested instant. A stored point query therefore answers a review question,
while an opportunity epoch controls the capability evaluation itself. A
complete-aperture range uses `time_selector: range` and retains the full
aperture rather than clipping it to the query bounds.

The [coastal example](../examples/imaging/README.md) includes a reproducible trajectory and requests for all three sensor modes.

The shared review facade is:

```python
from sim.review import (
    derive_imaging,
    evaluate_imaging_point,
    write_imaging_inspection,
    plot_imaging_map,
    query_imaging,
    query_imaging_fleet,
    query_imaging_map,
    analyze_fleet_windows,
)

manifest = derive_imaging(
    "outputs/my_completed_run",
    request,
    output_dir="outputs/my_completed_run/imaging/coastal_sar",
)

answer = query_imaging(
    "outputs/my_completed_run/imaging/coastal_sar",
    {
        "latitude_deg": 34.2,
        "longitude_deg": -119.4,
        "time_selector": "whole_run",
        "ranking_metric": "coarser_axis_m",
    },
)

map_answer = query_imaging_map(
    "outputs/my_completed_run/imaging/coastal_sar",
    {"metric": "coarser_axis_m", "time_selector": "at_time", "time_s": 1200.0},
)

plot = plot_imaging_map(
    "outputs/my_completed_run/imaging/coastal_sar",
    {"metric": "coarser_axis_m", "time_selector": "whole_run"},
    "outputs/my_completed_run/imaging/coastal_sar/coverage_map.png",
)

inspection = write_imaging_inspection(
    "outputs/my_completed_run/imaging/coastal_sar",
    "outputs/my_completed_run/imaging/coastal_sar/inspection.html",
    request={"metric": "snr_db", "time_selector": "whole_run"},
)

fleet_answer = query_imaging_fleet(
    ["outputs/run_a/imaging/sar", "outputs/run_b/imaging/sar"],
    {"metric": "coarser_axis_m", "metric_direction": "min"},
)

fleet_windows = analyze_fleet_windows(
    {"sat_a": "outputs/run_a/imaging/sar", "sat_b": "outputs/run_b/imaging/sar"},
    [{"id": "tested_pair", "members": ["sat_a", "sat_b"]}],
    [{"id": "w0", "start_s": 0.0, "end_s": 600.0}],
    variant={"id": "quality", "thresholds": {"snr_db": 10.0}},
    region_cell_indices=[0, 1],
    denominator_cell_indices=[0, 1],
)
```

The same operations are available from the review CLI:

```bash
python -m sim.review imaging derive outputs/my_completed_run \
  --output-dir outputs/my_completed_run/imaging/coastal_sar \
  --request-file imaging-request.json --json

python -m sim.review imaging query \
  outputs/my_completed_run/imaging/coastal_sar \
  --request-file point-query.json --json

python -m sim.review imaging point \
  outputs/my_completed_run - 34.2 -119.4 \
  --output-dir outputs/my_completed_run/imaging/coastal_sar_point \
  --request-file imaging-request.json --json

python -m sim.review imaging map \
  outputs/my_completed_run/imaging/coastal_sar \
  --request-json '{"metric":"coarser_axis_m","view_kind":"collection_opportunities","time_selector":"at_time","time_s":1200.0}' --json

python -m sim.review imaging map \
  outputs/my_completed_run/imaging/coastal_sar \
  --request-json '{"metric":"coarser_axis_m","view_kind":"collection_opportunities","time_selector":"whole_run"}' \
  --plot outputs/my_completed_run/imaging/coastal_sar/coverage_map.png --json

python -m sim.review imaging map \
  outputs/my_completed_run/imaging/coastal_sar \
  --request-json '{"metric":"snr_db","view_kind":"collection_opportunities","time_selector":"whole_run"}' \
  --interactive outputs/my_completed_run/imaging/coastal_sar/inspection.html \
  --interactive-source-run-dir outputs/my_completed_run --json

python -m sim.review imaging fleet \
  outputs/run_a/imaging/sar outputs/run_b/imaging/sar \
  --request-json '{"metric":"coarser_axis_m","metric_direction":"min"}' --json

python -m sim.review imaging fleet-windows \
  --request-file fleet-windows-request.json --json
```

With an installed OEL launcher, prefix the same subcommands with `oel review`
(for example, `oel review imaging query ...`).

`evaluate_imaging_point` is the convenience route for evaluating one literal
point and materializing a point product. It uses the same evaluator and review
schema as a map request. The MCP operation `oel.review_imaging.v1` reads an
existing derived product through the typed, bounded, read-only review route.

`write_imaging_inspection` (or `map --interactive`) creates one standalone
HTML file for local review. It embeds a bounded snapshot of the verified
`imaging_cell_observations` rows, actual four-corner HEALPix cell polygons,
and the retained ground track; it does not
start a server, use network resources, send telemetry, or re-run orbital
physics. Click a HEALPix cell to inspect its metric, units, winning
observation/acquisition, spacecraft, sensor, support checks, resolution
criterion, and retained assumptions. The metric, mode, acquisition, criterion,
and whole-run/at-time/range/completed-by controls all rank the same stored row,
so the UI cannot assemble a figure of merit from separate passes. This first
cut loads one derived product but provides mode and acquisition selectors;
multi-product fleet comparison remains on `query_imaging_fleet` and its
fleet-window route. Retained `ground_track_break_before_s` values are respected
when drawing the contextual track. Unsupported map request fields (for example,
arbitrary SQL predicates or absolute-UTC selectors) are rejected when the HTML
is built rather than silently ignored.

The map is a grid-center preview. It is not an interpolation or a claim that
an arbitrary coordinate was imaged. For an exact uncached latitude/longitude,
use the literal-point route against the completed trajectory and write a new
point product (the command below binds the existing product and writes a new
sibling directory):

```bash
python -m sim.review imaging point outputs/my_completed_run \
  outputs/my_completed_run/imaging/coastal_sar 34.2 -119.4 \
  --output-dir outputs/my_completed_run/imaging/coastal_sar_point \
  --request-json '{"view_kind":"collection_opportunities","selection":{"time_selector":"whole_run"}}' --json
```

The first argument is the same completed trajectory that produced the stored
product, and the second binds the request and model identity. If the exact
coordinate is not cached, this route derives a sibling point product from that
trajectory; it never changes the existing map product.

The point command can materialize and query in one call. Put the imaging
request fields at the top level and put the optional review selection under
`selection`; coordinates always come from the positional point arguments. For
an existing product with the exact literal point (including height) already
materialized, the same `selection` object performs a read-only query without
materializing a new point product:

```bash
python -m sim.review imaging point outputs/my_completed_run \
  outputs/my_completed_run/imaging/coastal_sar 34.2 -119.4 \
  --request-json '{"view_kind":"collection_opportunities","selection":{"time_selector":"at_time","time_s":1200.0}}' --json
```

A selection may bind `analysis_id`, `mode`, `payload_id`, `spacecraft_id`,
quality thresholds, ranking, or time. Latitude, longitude, and the stored
point identity remain bound by the route, so the answer stays tied to one
materialized observation and its provenance. If the exact point is not in the
product cache, the route derives a new point product from the bound source
trajectory when a source run is supplied.

The completed run must retain a settled standard or full review store with
canonical ECI state and the attitude evidence required by the pointing model.
The source adapter validates contiguous sample indices, matching time rows,
configuration identity, state frame, absolute epoch, and source stability.
Trajectory-only or general-OGP histories cannot silently claim achieved
attitude. A request that needs gimbal or beam steering must carry that evidence
or use an explicitly declared ideal pointing model.

An achieved spacecraft attitude can carry a bounded instrument or beam-steering
replay. Use `pointing.mode: attitude` and supply `pointing.instrument_replay`
(the aliases `gimbal_replay` and `beam_replay` are accepted) with a provider ID,
strictly increasing `times_s`, and scalar-first
`quaternions_body_from_sensor`. The replay is interpolated with OEL's shortest
arc quaternion SLERP, is never extrapolated, and composes with the retained
spacecraft `q_body_from_eci` attitude as
`sensor_from_eci = body_from_sensor.T @ body_from_eci`. A fixed mount is
equivalent to a constant two-epoch replay. The provider ID and supported time
range are retained in point provenance. Set
`maximum_interpolation_gap_s` to reject interpolation across a sparse replay
gap, or declare `segments_s` as non-overlapping pairs of recorded epochs. An
exposure or aperture crossing one of these holes is recorded as missing
instrument evidence. A replay request outside its declared support fails with
an explicit missing-evidence error.

Scenario execution can submit the same request after propagation. The mapping
below is only a structural excerpt, not a runnable request; replace the empty
mapping with a complete validated JSON request such as the files under
`examples/imaging/`:

```yaml
outputs:
  review:
    enabled: true
    detail: standard
  orbital_analysis:
    enabled: true
    imaging:
      - analysis_id: coastal_sar
        source_object_id: satellite_a
        request: {}
        output_dir: imaging/coastal_sar
        map_plot:
          request:
            metric: coarser_axis_m
            time_selector: whole_run
          output_path: coverage_map.png
```

`map_plot` is optional post-processing. It reads the just-derived immutable
product with the same map selection as `query_imaging_map`, overlays the
product's retained ground track, and writes the image, its OEL quality sidecar,
and a `.receipt.json` containing the normalized selection and file hashes.
Scenario-relative plot paths are confined to the imaging product directory;
the protected output writer stages and publishes the complete artifact set.

Validate the scenario before running it:

```bash
python run_simulation.py --config configs/my_imaging.yaml --validate-only
```

## Request concepts

An imaging request identifies an analysis, source object, payload, pointing
source, acquisition or opportunity intervals, scene assumptions, requested
metrics, thresholds, and map sampling. All source, payload, scene, and model
parameters are retained in the analysis request digest. The evaluator processes
each spacecraft and acquisition independently. It never combines the best
resolution from one pass with the best SNR from another.

Two views are available.

`simulated_acquisitions` represents the supplied timeline. A point qualifies
only when that one acquisition's complete exposure or synthetic aperture
contains the point and meets every enabled geometry and quality threshold.

`collection_opportunities` represents admissible opportunities under the
declared pointing and mode constraints. It is a capability result, not a
claim that the payload was tasked or that an image was produced.

## Work and product limits

Derivation performs a resource preflight before it materializes a map or
literal-point product. Unless the request supplies a `limits` mapping, the
current work envelope is 250,000 selected-point upper bound, 4,096 acquisition
intervals, 10,000 declared segments, 5,000,000 retained history epochs,
10,000,000 discovery epochs, 50,000,000 candidate evaluations, a 4,000,000,000
byte estimated-work budget, and a 512,000,000 byte peak grid budget. These are
upper bounds, not a promise that a product of that size is inexpensive; the
effective values and estimate are retained in the product receipt. Aliases
such as `max_grid_cells`, `max_evaluations`, and `max_memory_bytes` are
normalized to the same limit names, and unknown limit fields fail closed.
`limits.maximum_resolution_m` is the one non-resource entry: it is retained
as a resolution threshold and is not counted as a work budget.

HEALPix order is bounded to 0 through 29. A grid defaults to a 2,000,000-cell
selection cap and 65,536-cell chunks; regional `bounds` or explicit sorted
`cell_indices` are the normal map route. A full global grid above its grid cap
must explicitly opt into `allow_full`, and it still has to fit the request
point/evaluation and memory limits. A literal-point request consumes the same
point budget but does not allocate a HEALPix grid. Map products are sparse
cell evidence with empty selected cells retained for denominators; point
products materialize only the requested WGS84 points (and the retained track),
so map-cell centers are not an implicit interpolation surface for point
queries.

Published manifests are capped at 5,000,000 bytes and derived databases at
1,000,000,000 bytes. Protected point/fleet read queries remain SELECT/WITH-only
and use bounded rows, VM steps, value bytes, and result bytes; map reads use
the same immutable snapshot and database cap. A resource limit rejects
derivation with a bounded error, while a query limit returns a bounded error
or unavailable disposition. OEL does not silently downsample a requested
point or claim a partial collection.

## Optical payloads

EO supports framing and pushbroom timing. A framing collection has one
exposure. A pushbroom collection has one interval per detector line and
requires a positive line period. `EOPayload` and
`evaluate_eo_resolution` retain the directional ledger:

- cross-track and along-track GSD;
- diffraction contribution;
- detector sampling contribution;
- exposure smear;
- pointing jitter;
- optional measured response width;
- optional optics+detector+motion FWHM criterion with directional detector IFOV;
- effective cross-track and along-track resolution;
- coarser axis and the limiting contribution.

The first-order terms are transparent. GSD is detector pitch times slant range
divided by focal length, projected onto the local ground plane. Diffraction is
`1.22 * wavelength * slant_range / aperture`. Sampling resolution is twice GSD.
For the first-order criterion, smear and jitter combine in quadrature with the
selected baseline. The explicit optics+detector+motion criterion instead
convolves its optical, detector-footprint, and motion LSFs. A measured response
may be supplied as a direct width or sampled response profile with a declared
FWHM or response-level criterion. The reported value is not an MTF or
calibrated image-quality claim unless the supplied response is governed by
independent payload evidence.

For an explicit first-order FWHM ledger, set
`resolution_criterion: optics_detector_motion_fwhm` and provide
`detector_ifov_cross_urad`/`detector_ifov_along_urad`. These detector IFOVs are
the response footprint and remain distinct from `detector_pitch_*` sampling
pitch and pushbroom `line_period_s`. OEL composes the optical FWHM surrogate,
detector footprint, and exposure motion in the LSF criterion. A complete
measured system response is a separate criterion; its axes do not receive a
second exposure-smear term.

## SAR payloads

`SARMode` supports `stripmap` and `spotlight`. A mode declares wavelength,
processed range bandwidth, inner and outer off-nadir limits, maximum squint,
permitted look side, minimum aperture duration, minimum aperture angle,
azimuth beam support, resolution criterion, processing weighting, and range and
azimuth resolution factors.

The per-point `SARPointGeometry` record carries slant range, incidence,
off-nadir, signed squint, observed look side, point-specific aperture start and
end, aperture angular span, beam support, and complete-aperture disposition.
Stripmap and spotlight use the same quality ledger. Their acquisition geometry
and steering histories determine which points receive a complete aperture.

The output retains slant-range, ground-range, and azimuth resolution separately.
Ground range projects slant-range response through the declared incidence angle.
For a squinted image, a cut along a physical ground direction can cross both image axes. Comparing such a measured width requires transforming that direction into the complex image and measuring the two half-power crossings. The nominal ground-range field uses the range projection alone.
Azimuth resolution uses the usable coherent angular span and declared
processing factors. A near-nadir point, an impermissible squint, an invalid look
side, a partial aperture, and an out-of-domain sensitivity model are distinct
dispositions.

### Physical ground-direction convention

The default `ground_resolution_convention: range_projection` preserves the
legacy contract: `ground_range_m` is the incidence-angle projection of the
slant-range width and `azimuth_m` is the slant image-plane azimuth width.  A
SAR payload may opt into
`ground_resolution_convention: directional_half_power` when its declared
criterion is a supported standard half-power response
(`resolution_criterion: three_db_width` or `power_half_width`) and its
processing window is `uniform`, `hamming`, or `hann`.

For that opt-in, the post-processor evaluates the complete retained
trajectory at the aperture samples, derives the WGS-84 target tangent plane
and slant axes from the ECEF observer/LOS history, and evaluates two physical
ground-direction cuts.  It never reads a delivered SICD/CPHD image grid.  The
quality ledger and typed review row expose:

- `ground_resolution_convention` and `ground_resolution_disposition`;
- `ground_range_resolution_m` / `ground_range_m` and
  `ground_azimuth_resolution_m` / `ground_azimuth_m`;
- `slant_range_resolution_m` and `slant_azimuth_resolution_m` /
  `slant_azimuth_m` (the original slant-plane metrics);
- `range_projection_resolution_m` / `range_projection_m` (the legacy
  projected comparison); and
- `coarser_resolution_m` / `coarser_axis_m`, defined as the larger of the two
  named physical ground cuts, plus `ground_resolution_provenance`.

Thus the opt-in `azimuth_m` column is the physical ground-azimuth cut, while
the slant-plane azimuth value remains separately queryable.  Review queries
can rank `ground_azimuth_resolution_m`, `slant_azimuth_resolution_m`, or
`coarser_axis_m` without changing the radiometry normalization: response-cell
area and coherent-window loss continue to use their independent declared
model.

When `range_resolution_factor` or `azimuth_resolution_factor` is explicitly
calibrated, that factor is already included in the corresponding slant FWHM.
The ground-direction solver records it as provenance and normalizes the
declared standard window by its intrinsic half-power crossing; it does not
divide the calibrated width out and apply the factor again.  Consequently a
ground direction exactly parallel to an image axis retains that axis's
supplied FWHM.

Unsupported custom/empirical criteria, an unknown processing window, a
near-nadir tangent projection, or a zero/degenerate aperture returns an
explicit `ground_resolution_disposition: unavailable` with a reason and no
invented axes.  The legacy projected/slant metrics remain in the quality
ledger for diagnosis, but the physical ground metric is not ranked as
available.

Resolution display width and thermal response-cell area are separate quantities.
For a standard separable uniform, Hamming, or Hann processor, OEL models the
cell area from the integral of the unit-peak power impulse response, using
Parseval's identity

```text
F_w = integral |W(u) / W(0)|^2 du
    = integral w(t)^2 dt / (integral w(t) dt)^2
A_response = A_ideal * F_w^2
```

where `A_ideal` uses `c/(2B) / sin(incidence)` and
`lambda/(2*aperture_angle)`. The one-dimensional factors are `1` for uniform,
`1.3628257888` for the declared continuous Hamming window, and `1.5` for the
declared continuous Hann window. Consequently, changing a uniform collection
from the ideal width display to its -3 dB/power-half-width display changes the
reported widths but not the modeled response-cell area or its NESZ. For a
tapered standard window the reciprocal `1/F_w^2` is applied once as the
coherent weighting loss in the transparent PhysicsNESZ ledger, independently
of whether the response-cell area is native or explicitly supplied. Supplying
an area therefore does not imply that `processing_gain_linear` already
contains the taper loss. A tabulated or externally calibrated NESZ is already
an end-to-end sensitivity result and is not reweighted by this model.

An arbitrary or custom width calibration identifies a width crossing but does
not identify the full impulse-response tails. OEL therefore keeps its
directional resolution available while marking the cell area as
`custom_response_unknown` and withholding native physics radiometry until the
trajectory geometry or a reference-scatterer calibration supplies an effective
area; the radiometry disposition is `response_cell_area_unavailable`. A
supplied area is authoritative and its provenance is retained; if a
caller intentionally uses a width-product surrogate, it must be supplied as
an external area with an explicit provenance such as
`transparent_width_product_approximation`. For a custom/empirical response,
OEL does not invent a coherent taper loss; the caller owns any residual
processing gain/loss through the supplied PhysicsNESZ `processing_gain_linear`
and should record that choice in the area/gain provenance. The retained
`coherent_weighting_loss_provenance` distinguishes the standard-window model
from this caller-owned empirical route.

Sensitivity can be supplied as a geometry-indexed `TabulatedNESZ`, an explicit
NESZ value, or a transparent `PhysicsNESZ` ledger. The model preserves the
normalization and does not apply a tabulated processing gain twice. For a
distributed surface, image SNR is surface sigma-zero minus NESZ in dB. A
`CalibratedSurface` or `ReferenceScatterer` can additionally provide the
scene, clutter, RCS, and response-cell terms needed to distinguish SNR from
CNR/SCR; missing background or noise evidence remains explicitly unavailable.

`PhysicsNESZ` accepts average transmit power or an explicit pulse-energy and
PRF pair. A declared coherent-pulse count contributes one power-domain
integration factor. Supplying both average power and pulse energy is checked
for consistency. A table can be bound to stripmap or spotlight, polarization,
processing version, and a stable table ID. Its interpolation coordinate may be
incidence, off-nadir, squint, aperture span, or slant range. Samples outside
the declared domain are reported as unavailable, and a table from another
mode or polarization cannot be silently mixed into a result.

When a tabulated NESZ calibration is selected, its optional `table_id` and
`processing_version` are retained in the SAR quality ledger and therefore in
the ordinary review winner's `quality_json`, including an out-of-domain table
result. A geometry failure occurs before NESZ selection and intentionally has
no selected-table identity. This keeps calibration revisions auditable without
changing serialized keys for payloads that do not use a named table.

When a pulse-energy model is evaluated at a completed-trajectory point, OEL
uses the continuous aperture duration and PRF to count pulses, applying any
declared supported-pulse cap. The matched-filter energy form uses `kT` noise
energy, so changing receiver noise bandwidth alone does not change a fixed
waveform-energy result. Optional slant-range and absolute two-way antenna-gain
traces are integrated over the retained aperture samples. They replace the
scalar range/gain term through the mean gain-over-range-to-the-fourth factor.

| Metric | Definition |
| --- | --- |
| SNR | `S / N` |
| CNR | `C / N`, where CNR means clutter-to-noise ratio in this contract |
| SCR | `S / C` |

A reference scatterer may contain only calibrated RCS and NESZ. OEL then uses
the point's modeled response-cell area for SNR and reports CNR/SCR as
unavailable until a clutter background is supplied. A calibrated response-cell
area may be supplied for a reflector comparison, and the result records whether
that area came from external calibration or the modeled response.

All three use the same effective resolution-cell normalization. A map tile's
size does not change a literal point's SCR. Missing scene or noise evidence is
reported as unavailable, separate from a value below a requested threshold.
The derived review row retains the response-cell model/provenance and coherent
weighting-loss provenance in its quality payload, so later point queries do not
reconstruct those assumptions from the selected metric alone.

The first-order thermal form is the monostatic distributed-target specialization
of the standard SAR SNR/NESZ ledger: `NESZ` is the sigma-zero producing image
SNR = 1 (0 dB), with range spreading, gains, wavelength, response-cell area,
noise temperature, and processing losses explicit. This definition and the
separate distributed-target versus point-target calibration evidence follow
the NASA Joint Earth Observation Mission Quality Assessment SAR Guidelines
([rev. 001](https://ntrs.nasa.gov/api/citations/20240011941/downloads/Joint_SAR_Guidelines_Final_clean.pdf));
the use of an explicit `Acell` and integration-time/processing term is also
shown in the civilian Earth-observation SAR performance treatment by
Rodriguez-Cassola et al. ([IEEE TGRS, 2010](https://elib.dlr.de/55400/1/RoBaKrMo_TGRS10_ieee.pdf)).
The separation of signal and noise gains under spectral weighting is treated
explicitly in DLR's SAR processor normalization note
([Balss et al., CEOS Workshop 2015](https://elib.dlr.de/98356/)); OEL's
standard-window loss is the corresponding bounded, white-noise first-order
specialization rather than a claim about an end-to-end calibrated processor.

## Point queries

The query schema accepts latitude and longitude, view, mode and payload filters,
quality thresholds, a ranking metric, and one time interpretation. Time is
elapsed simulation seconds relative to the source run's absolute UTC epoch.
Coordinate matching uses `point_tolerance_deg` (zero by default); for a
HEALPix cell center, copy the coordinates retained in the manifest or supply a
small tolerance such as `1e-9` to absorb decimal serialization.
The review receipt retains the source manifest, source database and
configuration digests, request, searched rows, candidate count, qualifying
count, completeness disposition, and winner.

| Selector | Inclusion rule |
| --- | --- |
| `whole_run` | Rank every qualifying point observation in the selected analysis. |
| `at_time` | Include a point-specific interval when `start_s <= time_s < end_s`. |
| `completed_by` | Include only intervals with `end_s <= time_s`. |
| `range` | Require the complete point interval to satisfy `from_s <= start_s` and `end_s <= to_s`. |
| `overlap` | List intervals that intersect the requested range. The full aperture remains visible and is not treated as a clipped complete collection. |

The default ranking metric is `coarser_axis_m`, minimized with ties resolved by
earliest completion and stable observation ID. Other directional resolution,
GSD, ground-range, azimuth, SNR, CNR, SCR, and NESZ rankings remain attached to
one observation; SNR/CNR/SCR default to `max`, while NESZ defaults to `min`.
The query’s `metric_group` defaults to `ground_resolution` for resolution axes,
`gsd` for GSD axes, and `radiometry` for SNR/CNR/SCR/NESZ. Use `all` only when
a mixed-metric search is intentional. A query never selects one axis from one
pass and the other axis from another. A valid search with no qualifying row returns
`no_qualifying_observation`. A missing metric, incomplete source, unsupported
time range, insufficient pointing evidence, or a coordinate that was not
materialized in the product returns a distinct unavailable, partial, or
`point_not_evaluated` disposition.

For example, if one point has A from 11:58:00 to 11:58:08 at 0.5 x 2.0 m
and B from 11:59:57 to 12:00:05 at 1.0 x 1.0 m, the whole-run coarser-axis
answer is B. An `at_time` query at noon includes B. `completed_by` noon returns
A. A complete range from noon to 12:10 returns no row because neither full
aperture fits inside it.

## Derived review store

### Quality-qualified interval analysis

When availability alone is not sufficient, derive a quality interval product
from the same completed trajectory. A request declares the quality thresholds
for one collection, a resolution criterion and ground-resolution convention,
the elapsed-time bounds, sampling cadence, transition tolerance, and a bounded
evaluation budget. For example:

```python
from sim.review import derive_imaging_intervals, query_imaging_intervals

interval_product = derive_imaging_intervals(
    "outputs/completed_run",
    "outputs/completed_run/imaging/earth_imaging",
    {
        "analysis_id": "sar_quality_intervals",
        "thresholds": {"coarser_axis_m": 1.0, "snr_db": 10.0},
        "resolution_criterion": "ideal",
        "ground_resolution_convention": "range_projection",
        "start_s": 0.0,
        "end_s": 5677.0,
        "cadence_s": 1.0,
        "tolerance_s": 1.0e-3,
        "include_end_gaps": False,
        "max_evaluations": 100000,
    },
    output_dir="outputs/completed_run/imaging/sar_quality_intervals",
)

answer = query_imaging_intervals(
    interval_product["product_dir"],
    latitude_deg=34.2,
    longitude_deg=-119.4,
)
```

To derive directly from a completed run without an existing parent imaging
product, pass `product_dir=None`. The CLI spelling is `-`. In that form the
request may carry the source imaging request under `imaging_request`, allowing
the interval product to bind the payload, scene, pointing policy, and target
grid in one immutable receipt:

```python
import json
from pathlib import Path
from sim.review import derive_imaging_intervals

parent_request = json.loads(
    Path("examples/imaging/coastal_stripmap_request.json").read_text()
)
parent_request.pop("grid", None)
parent_request["points"] = [
    {"latitude_deg": 34.2, "longitude_deg": -119.4, "altitude_km": 0.0}
]

interval_request = {
    "imaging_request": parent_request,
    "thresholds": {"coarser_axis_m": 1.0, "snr_db": 10.0},
    "resolution_criterion": "ideal",
    "ground_resolution_convention": "range_projection",
    "start_s": 0.0,
    "end_s": 5677.0,
    "cadence_s": 1.0,
    "tolerance_s": 0.001,
    "max_evaluations": 100000,
}

interval_product = derive_imaging_intervals(
    "outputs/completed_run",
    None,
    interval_request,
    output_dir="outputs/completed_run/imaging/sar_quality_intervals",
)

# If the CLI route is preferred, serialize this same validated request.  Do
# not replace `imaging_request` with a payload-only `{ "mode": "stripmap" }`
# stub; the nested request must retain the complete object, payload, scene,
# pointing, and source-policy fields from the checked-in example.
Path("quality-interval-request-with-imaging-request.json").write_text(
    json.dumps(interval_request, indent=2) + "\n",
    encoding="utf-8",
)
```

The interval reducer merges overlapping qualifying collections and reports the
longest verified gap between them. The point answer includes the duration,
start and end epochs, and the two observations that bound that gap. It also
returns leading and trailing boundary gaps when requested. A cell with no
qualifying look is distinct from a cell whose result is unresolved.

The interval window may be specified with elapsed `start_s`/`end_s` or with
ISO-8601 UTC `start_utc`/`end_utc`. Each bound must use one representation;
mixing seconds and UTC for the same bound is rejected. UTC selectors are
resolved against the source run's recorded `initial_jd_utc`, then normalized
to elapsed seconds in the immutable request receipt. They must lie inside the
retained trajectory and obey OEL's supported leap-second contract.

The product retains two related but distinct evidence dispositions. The
interval reducer's target `status` reports the temporal result (for example
`complete`, `continuous_coverage`, `one_qualifying_look`, `undetermined`, or
`no_qualifying_look`). The nested search evidence reports whether the native
search was `partial` and whether its boundaries were only `sampled`; the
target's `completeness_disposition` records the producer-declared completeness
disposition alongside that nested search evidence.
`maximum_gap_status` is `established` only when a longest gap is fully
bounded; otherwise it reports `undetermined`, `no_qualifying_look`, or
`no_evidence`. `unknown_intervals` preserve missing sensitivity, unresolved
transitions, budget truncation, trajectory gaps, and run boundaries. No gap is
bridged across an unknown span, a retained trajectory gap, or a run boundary.
The `evidence_basis` distinguishes `declared_recorded_acquisitions` and
`recorded_observation_intervals` (replay of stored collection evidence) from
`complete_collection_windows` and
`sampled_collection_windows_with_unresolved_spans` (native opportunity search).
Thus a recorded answer, a complete native search, and a cadence-sampled or
`partial` search are not interchangeable; the latter retain uncertainty rather
than asserting that an untested sub-cadence opportunity did not exist.

The command-line equivalents are:

```bash
python -m sim.review imaging quality-derive \
  outputs/completed_run outputs/completed_run/imaging/earth_imaging \
  --output-dir outputs/completed_run/imaging/sar_quality_intervals \
  --request-file quality-interval-request.json --json

# Direct derivation with a nested imaging_request and no parent product.
python -m sim.review imaging quality-derive \
  outputs/completed_run - \
  --output-dir outputs/completed_run/imaging/sar_quality_intervals \
  --request-file quality-interval-request-with-imaging-request.json --json

python -m sim.review imaging quality-query \
  outputs/completed_run/imaging/sar_quality_intervals \
  --latitude-deg 34.2 --longitude-deg -119.4 --json

# Omit all spatial selectors to return the complete global map.
python -m sim.review imaging quality-query \
  outputs/completed_run/imaging/sar_quality_intervals --json
```

The map and point routes use the same persisted interval evidence. A grid-cell
query therefore returns the same gap and bounding observations that appear in
the corresponding full-Earth map. A literal coordinate is evaluated as its
own target and is never silently replaced by a nearby cell.

The native static plot route reads those same query responses; it does not
re-evaluate the trajectory or interpolate a value for a neighboring target.
With no spatial selector it renders only canonical grid cells as a whole-Earth
quality-gap map. A cell selector or an exact latitude/longitude pair renders
that target's elapsed-time interval timeline:

```bash
# Verified gaps are colored by seconds; unknown/incomplete cells and cells
# without two qualifying looks remain visually distinct.
python -m sim.review imaging quality-plot \
  outputs/completed_run/imaging/sar_quality_intervals \
  --output outputs/completed_run/imaging/sar_quality_intervals/gap-map.png \
  --json

# Exact target review; this is not a nearest-cell lookup.
python -m sim.review imaging quality-plot \
  outputs/completed_run/imaging/sar_quality_intervals \
  --cell-index 4 \
  --output outputs/completed_run/imaging/sar_quality_intervals/cell-4.png \
  --json

# Literal target review (requires both coordinates and an exact stored point).
python -m sim.review imaging quality-plot \
  outputs/completed_run/imaging/sar_quality_intervals \
  --latitude-deg 34.2 --longitude-deg -119.4 \
  --output outputs/completed_run/imaging/sar_quality_intervals/point.png \
  --json
```

Each plot has a `.quality.json` presentation receipt and a `.receipt.json`
with the product path, query selector, and file digests. On a declared HEALPix
grid the map fills each selected cell. Verified durations and cadence estimates
have separate scales. Cells with unresolved evidence and cells with too few
qualifying looks have distinct treatments. A point timeline shows the
qualifying apertures, the gap between them, and any spans of missing evidence.

The quality product is published atomically under the separate contract
`oel.imaging-quality-intervals.v1`. Its files are
`quality_review.sqlite` and `quality_manifest.json`. The source trajectory and
ordinary imaging review database remain read-only. The manifest binds the
threshold request and interval model to the source run, source database and
configuration digests, parent and evidence manifests when present, row counts,
database digest, and manifest digest.

The quality relations are:

| Relation | Grain |
| --- | --- |
| `quality_analysis` | One quality-threshold interval request and its provenance. |
| `quality_targets` | One materialized cell or literal target with status, gap summaries, evidence basis, and counts. |
| `quality_target_results` | One complete reducer result for one target, including witness intervals. |
| `quality_intervals` | One qualifying or unknown interval belonging to one target. |

The global query has `status: "completed"`, `query.kind: "map"`, and a
`summary`. When grid metadata is present, `targets` and `grid.cells` contain
the canonical cells used for the map denominator, while literal-only targets
are returned separately in `literal_targets`; therefore an explicit
literal-only product can legitimately report `denominator_cell_count: 0`.
The summary also reports `literal_target_count` and `total_target_count` so
the denominator choice is visible. When a longest gap has bounding evidence,
compact map rows include `maximum_gap_before_id` and
`maximum_gap_after_id` (with explicit left/right aliases); full witness
records remain in the exact-target result. A cell query or exact coordinate
query has a `target` object containing `summary`, the full `result`, and
normalized `intervals`. The point answer is `point_not_found` when the exact
coordinates were not materialized. It never chooses a nearby cell.

The native plot owner accepts these result shapes. Pass the global result to
`write_quality_gap_map(result, path)`. Pass
`point_result["target"]["result"]` to `write_quality_gap_point_plot(result,
path)`. The map renders verified gap durations, unresolved cells, and cells
with fewer than two qualifying looks. The point plot renders qualifying
intervals, unknown spans, and the selected longest verified gap. Plot sidecars
retain the normal OEL presentation-quality receipt. Numeric values remain in
the result and review store, so a plot is a view of interval evidence rather
than a new calculation.

The ordinary imaging review store remains a separate product. It is published
under `oel.imaging.review.v1` with `imaging_review.sqlite` and
`imaging_manifest.json`. Its stable relations are:

| Relation | Grain |
| --- | --- |
| `imaging_analyses` | One post-processing request and its provenance, scene, pointing, time bounds, and completeness. |
| `imaging_collections` | One acquisition or opportunity interval. |
| `imaging_point_observations` | One literal point evaluated for one collection, with directional metrics, quality ratios, dispositions, and provenance. |
| `imaging_cell_observations` | One sparse cell observation with metrics and winning collection identity. |
| `imaging_evaluated_points` | Materialized literal points used to retain empty map denominator cells. |
| `imaging_ground_track` | Protected source ground-track samples used by map overlays. |
| `imaging_product_metadata` | Content-bound model, grid, track, and validation metadata. |

Only `SELECT` and `WITH` statements are accepted by the derived store query
surface. The post-processor owns geometry and numerical evaluation. Review
queries only select already materialized evidence.

## Ground-track maps and aggregation

The map path uses equal-area HEALPix WGS84 cells and a sparse observation
representation. It can color cells by a directional resolution, coarser
resolution, GSD, NESZ, SNR, CNR, or SCR metric, or display a joint threshold
layer. The track overlay retains source times and geodetic positions. A cell
counts once in a reporting window only when one complete collection satisfies
all selected thresholds. The aggregation retains the winning observation and
acquisition IDs, covered cell count, covered area, covered fraction, denominator,
window bounds, and whether the same-collection gate was applied.

Metric direction defaults are metric-specific: resolution and NESZ are
minimized, while SNR, CNR, and SCR are maximized. An explicit
`metric_direction` overrides that default. Resolution values are ranked only
within one recorded `resolution_criterion` (for example `fwhm`,
`optics_detector_motion_fwhm`, or `first_order_diffraction_sampling`). If
eligible rows carry incompatible
criteria, select `resolution_criterion` or request a grouped result; OEL does
not silently compare unlike definitions.

Fleet maps require matching canonical grids and metric selections. Elapsed
windows require a shared product epoch; when runs have different epochs, use
the absolute `at_time_jd_utc`, `window_start_jd_utc`/`window_end_jd_utc`, or the
corresponding `time_selector` aliases so each product is resolved against its
own retained epoch before union.

Equal metric values are resolved deterministically by earliest absolute UTC
completion and then the originating observation ID (with analysis ID as a
stable final tie-break). Empty materialized cells remain in the denominator,
even when no qualifying collection covers them.

Grid spacing, modeled sensor resolution, and area-estimate accuracy are
separate quantities. A map cell is a candidate and visualization unit. A
literal-point query only matches coordinates already materialized in the
product. Use `evaluate_imaging_point` to reevaluate a narrow footprint that
falls between cell centers, then query the resulting point product.

## Fleet and rolling-window review

Fleet sizing is a retrospective report over completed imaging products. The
caller names each product, each explicitly tested subset, and each rolling
window; OEL does not interpolate an untested fleet size. Every product must
carry the same absolute UTC epoch, complete source-run bounds covering every
requested window, and a distinct recorded spacecraft identity within a tested
subset. Products using `collection_opportunities` are rejected by default,
because unioning hypothetical spotlight opportunities is not evidence of
simultaneous acquisitions. An explicit diagnostic opt-in keeps those products
visible but returns `not_simultaneous_evidence` and never selects a qualifying
fleet. The tested region must be contained by the equal-area denominator.

The Python review facade returns equal-area area and time-window fractions:

```python
from sim.review import analyze_fleet_windows

report = analyze_fleet_windows(
    {"sat_a": "outputs/run_a/imaging/a", "sat_b": "outputs/run_b/imaging/b"},
    [
        {"id": "one", "members": ["sat_a"]},
        {"id": "tested_pair", "members": ["sat_a", "sat_b"]},
    ],
    [
        {"id": "w0", "start_s": 0, "end_s": 600},
        {"id": "w1", "start_s": 300, "end_s": 900},
    ],
    variant={
        "id": "quality",
        "kind": "quality",
        "metric": "coarser_axis_m",
        "thresholds": {"snr_db": 10},
    },
    region_cell_indices=[0, 1, 2],
    denominator_cell_indices=[0, 1, 2],
    target_area_fraction=0.5,
    target_window_fraction=0.75,
)
```

`covered_fraction` is the equal-area cell fraction for one window. The report
also returns `available_window_fraction`,
`qualifying_window_fraction`, `area_fraction_over_available_windows`, and the
smallest *tested* qualifying subset. Thresholds are applied to one recorded
observation before member products are unioned, so a cell cannot combine the
resolution from one collection with SNR from another. Geometry, aperture, and
quality variants are descriptive evidence selections; a requested metric that
is absent from a product is reported as unsupported rather than assumed.

## Checking the model

Run the coastal end-to-end tests from the repository root with
`python -m pytest -q sim/tests/test_imaging_end_to_end.py`.
They exercise the three sensor modes, literal-point queries, resolution
conventions and sensitivity to the trajectory sampling cadence.
Predicted image quality depends on the supplied payload and scene parameters.

## Native constellation figure-of-merit review

Constellation optimization consumes the same immutable per-member imaging
products as the review workflow. The optimizer's score is available as a map
of cell rows and as an exact-cell response. The map and point response share
the same candidate score, service-window definition, area denominator, and
quality evidence. A cell marked `unresolved` remains visible as incomplete
evidence and is never rendered as a numeric pass or failure.

```python
from sim.imaging.constellation_optimization import query
from sim.imaging.optimization_plot import (
    plot_constellation_output,
    write_constellation_cell_plot,
    write_constellation_fom_map,
)

output_dir = "outputs/imaging-constellation/example"

# The default candidate is the recommended candidate in the immutable result.
world = query(output_dir)
write_constellation_fom_map(
    world,
    f"{output_dir}/recommended-service.png",
    metric="service_fraction",
)

# Use the same candidate and select a canonical grid cell for an evidence
# timeline. On HEALPix products, coordinates select their containing cell.
# A literal-point product requires an exact saved coordinate.
# Choose an ID from ``world["cells"]`` (or use a point query) rather than
# assuming a fixed grid ID across products.
cell_id = world["cells"][0]["cell_id"]
cell = query(output_dir, cell_id=cell_id)
write_constellation_cell_plot(cell, f"{output_dir}/cell-evidence.png")

# This convenience route performs the query and chooses map or point rendering
# from the selector supplied by the caller.
plot_constellation_output(
    output_dir,
    f"{output_dir}/cell-evidence-2.png",
    cell_id=cell_id,
)
```

The map renderer accepts `service_fraction`, `lower_fraction`,
`upper_fraction`, and `gap_s`. `gap_s` is the longest established service gap
for each cell. A map with a declared HEALPix order is rasterized with OEL's
canonical WGS84 inverse. Sparse or literal products use coordinate markers.
The renderer writes an adjacent `.quality.json` sidecar under the same OEL
plot-quality contract used by review products. A cell timeline shows qualifying
intervals, incomplete evidence, and the limiting gap with its bounding times.

The optimizer writes `imaging_constellation_summary.json` and
`imaging_constellation_manifest.json` alongside the normalized problem and
candidate evidence. Plotting reads those query results and does not rerun
propagation, alter source review stores, or combine measurements from separate
observations. Use the exact candidate ID returned by `query` when comparing a
runner-up or replaying a promoted design.

For an exact rolling-window answer, use `query_window(output_dir, start_s,
candidate_id=...)`. It returns the lower and upper service bounds for the
fully contained window beginning at that elapsed time, with the same cell
denominator as the map. A returned `outside_start_domain` status is explicit:
the requested start lies outside the range where the entire window fits in
the observation period. Starts between stored event boundaries are supported.

The native offline inspector provides the review hand-off expected for a map:

```python
from sim.imaging.constellation_optimization import query
from sim.imaging.optimization_plot import write_constellation_evidence_html

write_constellation_evidence_html(
    query(output_dir, candidate_id=world["candidate_id"]),
    f"{output_dir}/evidence.html",
)
```

Open `evidence.html` locally. Clicking a cell displays its status and the
serialized limiting, qualifying, and unknown witnesses returned by the native
store. The file is self-contained and makes no network requests.

## Designing a constellation from imaging figures of merit

The imaging design entry point accepts
`oel.imaging_constellation_optimization.v1`. Start with either a catalog of
completed quality products or a generated orbital design family. In both
cases the optimizer scores the same native per-member evidence. ONP can use
the campaign runner to prepare trajectories. Passive OGP designs use the
native general propagator with compatible histories grouped for preparation.
The execution receipt records the backend actually selected.

A generated design can inherit its spacecraft and payload settings from a
scenario template. If the template contains several satellites, select the
one to copy with `propagation.template_object_id`.

```json
{
  "propagation": {
    "mode": "onp",
    "scenario_template": "coastal_three_mode.yaml",
    "template_object_id": "coastal_imager"
  }
}
```

Each generated member inherits the selected spacecraft’s settings and receives
its own initial orbit. ONP members use the generated Cartesian state. OGP
members use mean elements or the supplied TLE. Other template objects can
provide context for coupled runs. Validation checks the selector before
running the design search.

For runnable catalog and generated-orbit searches, see the [coastal design examples](../examples/imaging/README.md).

Use `same_cells` when the same area must qualify throughout the study. With
`every_window`, the qualifying area may move between windows. Each answer
includes the area known to pass and the largest area that could pass given
the missing evidence. A missing metric, trajectory gap, or incomplete
aperture can leave a design unresolved. A minimum is proven only when a
design passes and every smaller design in the declared family has been
excluded. The summary retains ties, unevaluated counts, and the cost, count,
revisit and service trade-offs. A refined result’s `proof_scope` records the
declared and evaluated design counts. `untested_smaller_by_count` identifies
which smaller fleet sizes still need evaluation before a minimum can be proven.

To ask which arrangement of five satellites maximizes coverage, set
`design_space.satellite_counts` to `[5]` and supply the orbital alternatives
to compare. For example, a Walker delta family can compare one plane of five
satellites with five planes of one satellite each. Read the row with
`count == 5` from `best_service_by_count` in
`imaging_constellation_summary.json`. Its `best_service_design_id` identifies
the evaluated design with the greatest verified coverage. Equal verified
coverage is resolved by the upper coverage bound, then cost and design ID.
The `area_ratio` triple gives the verified, possible and total integer area
weights. Compare competing bounds and check for unevaluated designs before
claiming a unique best arrangement across the declared family. Use the
selected ID explicitly when plotting or querying its supporting evidence.

Independent opportunities assume each location can be tasked separately. Recorded observations can be scored when their acquisition evidence is supplied.
