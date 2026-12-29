# OGP backend reference accuracy

Use this comparison when selecting the Python or Rust backend for native TEME propagation. OEL computes each backend’s position and velocity differences against the same published verification rows. The command reports the default backend from the active dispatcher. Run it in the environment that will execute the study.

```sh
python -m sim.dynamics.orbit.reference_accuracy --output-dir outputs/ogp-accuracy
```

The included near-Earth cases come from Vallado, Crawford, Hujsak and Kelso’s SGP4 verification suite. Vanguard 1 spans 72 hours at six-hour intervals. CBERS‑2 spans 48 hours at two-hour intervals. Each fixture records its exact TLE, the commit-pinned source URLs and the SHA-256 of the authors’ original ephemeris. The reference uses TEME kilometers and kilometers per second. [Paper and verification materials](https://celestrak.org/publications/AIAA/2006-6753/)

| Case | Epochs | Backend | Maximum position difference (m) | Maximum velocity difference (mm/s) |
| --- | ---: | --- | ---: | ---: |
| Vanguard 1 | 13 | Python | 0.000006819 | 0.00077066 |
| Vanguard 1 | 13 | Rust | 0.000006820 | 0.00077049 |
| CBERS‑2 | 25 | Python | 0.000006783 | 0.00068941 |
| CBERS‑2 | 25 | Rust | 0.000006783 | 0.00068941 |

The 2026-11-28 comparison used v1.2.0 preview source, CPython 3.11.18,
and the installed 0.18.4 native orbit wheel on Apple Silicon.
The Python row measures the scalar dispatcher. Before the near-Earth Python
SGP4 path was aligned with the WGS-72 reference constants and recovered mean
motion, the archived Python maxima were 0.25487 m and 0.16375 mm/s for
Vanguard 1, and 0.14723 m and 0.14908 mm/s for CBERS‑2.

The limits default to 1 m and 1 mm/s. Both included cases passed on both
backends. Each backend must return a state at every requested epoch and satisfy
both limits. The command exits 1 if any backend misses a limit or fails to return
a state. The figures measure agreement with published numerical vectors.
Measuring orbit prediction accuracy requires a separate comparison with
tracking observations.

Each case writes `backend_accuracy.json` and separate Python and Rust CSV and JSON reports with epoch-level differences and propagation errors. In the detailed report, `matched_sample_count` counts epochs with comparable states. Use the summary’s `passed` field for the tolerance verdict. To supply a different reference, use the following command with a positive or zero limit in each unit:

```sh
python -m sim.dynamics.orbit.reference_accuracy --reference my_case.json \
  --position-limit-m 1 --velocity-limit-mm-s 1 --output-dir outputs/my-case
```

Use the structure of either bundled fixture under `sim/dynamics/orbit/data/`. The required fields are `reference_frame` (`teme`), `tle.line1`, `tle.line2`, and a nonempty `samples` array. Each sample supplies elapsed minutes in `tsince_min` and three-component arrays in `position_teme_km` and `velocity_teme_km_s`.

## Rust sensitivities and fit baseline

The Rust diagnostic `ogp::mean_motion_partials` returns the recovered
Brouwer mean motion in radians per minute and seven first partials. It
shares the initialization equation with ordinary OGP. Inputs follow the
[versioned contract](../rust/oel-orbit/benchmarks/ogp_differential_v1.json).
Hold the epoch fixed. The columns are Kozai mean motion (rev/day),
eccentricity, inclination, right ascension of the ascending node, argument
of perigee, mean anomaly (four angles in degrees) and B* (inverse Earth
radii). Only the first three affect this scalar. Zero columns here say
nothing about sensitivity of position or velocity.

### TEME state and element derivatives

The experimental Rust type `ogp::sensitivity::DifferentialPropagator` takes
numeric `Elements` in `new`. Reuse that context for different elapsed minutes
in any order. Construct a new context whenever the elements change.
`propagate(minutes)` returns the ordinary TEME state and, for smooth
OGP-SGP4 and OGP-SDP4 samples, its 6 × 7 Jacobian at fixed epoch and elapsed time.
Rows are Cartesian position (km) followed by velocity (km/s). Columns
use the input order and units above. Seeding precedes angle conversion,
mean-motion recovery and drag initialization. The Kepler derivative uses
the implicit equation at the converged scalar solution. There is no
differentiation through text formatting, catalog identity or branch choices.

Check the result before using any partials.

| Result | Interpretation |
| --- | --- |
| `Smooth` | The sample has a finite Jacobian on its active branch. |
| `BranchLocal` | A floor, guard, unsupported clipped iteration or rejected trial requires review. The Jacobian is absent. |
| `Undefined` | A singular input, switch, angle cut, solver limit or non-finite tangent prevents a supported derivative. The Jacobian is absent. |
| `Err` | Initialization or state propagation failed. |

Inspect `reason` and the propagation `trace` for signed margins in minutes,
km and dimensionless eccentricity, inclination in degrees, angle coordinates
in radians and Kepler convergence. The scalar result at the iteration
limit preserves legacy behavior and should be treated as unconverged.

### Deep-space derivatives

OGP-dSDP4 uses the same input axes, units and fixed epoch. Solar and lunar
phases are evaluated at that epoch. The inclination, node and perigee
corrections include their dependence on the elements and elapsed minutes.
`trace.resonance` reports `NonResonant`, `Synchronous` or `HalfDay`.
A deep-space context keeps the resonant mean motion and longitude together
with their derivative lanes. Queries toward epoch or in the other direction
restart integration. A failed propagation cannot advance the next query.
Rebuild the context when changing the input or seed basis.

At nonzero multiples of 720 minutes, resonant interpolation changes interval.
A smooth fixed-time element Jacobian remains usable there. The time partial
is absent and `trace.resonance_step_boundary` is true. Check this separately
from the element validity. Zero minutes is a common initial condition.
Nonresonant orbits have no integration knots.

Read `motion_margins_rad_min` in lower and upper synchronous, then lower
and upper half-day order. The eccentricity margins use 0.5, 0.65, 0.70
and 0.715. The secular node margins use both near-equatorial limits.
`lyddane_margin_rad` uses the **perturbed** inclination minus 0.2 rad.
An active switch or a probe crossing it withholds the Jacobian.

Eccentric half-day orbits can clip a trial correction before the Kepler
solve converges. In deep space the implicit derivative at a converged root
is available after a clipped trial if the root slope exceeds the square root
of machine epsilon and all other checks pass. Inspect `clipped`, `converged`
and `kepler_root_slope`. Near-Earth clipped trials remain branch-local.

Use `propagate_checked(minutes, &probes)` to reinitialize proposed trial
elements or uncertainty points at the same epoch. An invalid point or branch
change withholds the nominal Jacobian and records the first rejected index.
The check covers only the supplied points. It cannot certify an entire
interval. This propagation API never substitutes numerical derivatives.

A dual number carries one value and a fixed array of directional derivatives.
Use unit seeds for columns and arbitrary seeds for directional checks.
Non-finite tangents indicate unusable derivatives, including square root at
zero and the principal angle at a wrap. Reject invalid domains before
interpreting the result. A finite derivative within a branch alone cannot
establish smoothness across a regime switch.

### Batched sensitivity histories

A current full or OGP-only native wheel can evaluate multiple near-Earth
and deep-space records together. Supply a stable source identifier per
input. Duplicate identifiers retain separate object indices. Times are
elapsed minutes since **each record's own fixed epoch**. Pass a shared
one-dimensional axis or an `[object, time]` grid for different offsets.

```python
from sim.dynamics.orbit import iter_ogp_sensitivity_teme, ogp_sensitivity_teme_batch

# records is a sequence of parsed TLEElements, with corresponding source_ids.
options = dict(source_ids=source_ids, workers=4, memory_budget_bytes=64 << 20)
short = ogp_sensitivity_teme_batch(records, [0, 60, 720], **options)
print(short.jacobian.shape, short.input_axes, short.output_axes)
for block in iter_ogp_sensitivity_teme(records, range(1441), **options):
    smooth = block.rows["validity"] == b"Smooth"
    print(block.object_start, block.time_start, smooth.sum(), block.errors)
    del block
```

The read-only NumPy views `state` and `time_partial_per_min` have shape
`[object, time, 6]`. The `jacobian` adds a trailing axis of seven physical
parameters. The axes and units match the scalar interface. Read the ASCII
fields `rows["validity"]` and `rows["reason"]` per sample. Only `Smooth`
supplies element partials. Check `rows["time_available"]` separately.
`BranchLocal` and `Undefined` retain the state. `Error` indicates an invalid
element record or failed propagation. Unavailable values are NaN.
`errors` lists global zero-based (object, time, message) tuples in input
order. Use the scalar interface for full branch traces and probe checks.

The dense call checks its reservation before preparing any propagators.
The iterator fills consecutive object blocks, splitting the time axis of
one object when necessary. It initializes each object once and preserves
query order across blocks. Keep input sequences unchanged during iteration.
[OGP worker limits](ogp-parallelism.md) apply independently to each block.
One object or fewer than 4,096 samples uses a single worker.

The default 64 MiB budget applies to one block. It reserves native model
storage and conversion space per object, plus 480 bytes of output and
2,048 bytes of scratch and possible error details per sample. Inspect
`reserved_bytes`, `workers_allocated` and `workers_used`. Caller inputs,
retained results, interpreter overhead and thread stacks are outside the
reservation. Release blocks as you go. A request too small to fit one
sample raises `MemoryError`. Timings in seconds separate initialization,
native evaluation including output writes, remaining binding time and
Python buffer preparation and view construction.

### Fit TEME observations with analytic derivatives

Use the full Rust orbit wheel from this checkout for native near-Earth or deep-space fits.
In `sim.estimation.ogp_od.fit_ogp_mean_elements_to_observations`, set
`jacobian_mode="analytic"` with `propagation_backend="rust"`. A version 1
OGP PV packet accepts the same options under `fit_options`.

| Mode | Behavior |
| --- | --- |
| `finite_difference` (default) | Keep the existing numerical solver and report format. |
| `analytic` | Require a fused observation binding for the selected regime and a fixed epoch. Reject an unsupported derivative at a solution, a failed solve or a final rank-deficient data fit. |
| `auto` | Select analytic derivatives when eligible. Record the numerical fallback reason for an active epoch offset or a backend without the required binding. |

The propagation backend must itself be available. A trial that crosses the
fixed regime or has no smooth derivative gets the existing invalid-trial
penalty. The solver cannot accept it as a differentiable solution. The
time-since-epoch partial alone does not account for a changing UTC epoch.

For each included sample Rust computes predicted minus measured TEME
position and velocity, then solves with the observation covariance's lower
Cholesky factor for the residual and all seven physical columns. Python
maps the columns to classical deltas or the prograde or retrograde
nonsingular coordinates. The shared batch solver takes a data-only
`jacobian_fn_native` in the same order and weighting as the residual.
It adds prior rows, scales parameter columns and applies robust loss and
clipping. Numerical stencil options are exclusive with this callback.

B* requires eight or more fit samples, at least two days and a positive
prior sigma. B* and epoch adjustment cannot be estimated together. If an
optional parameter fails the data check, the fitter rebuilds the problem
without it. In OGP-SDP4 fits, numerical derivatives for active B* use
central differences where bounds permit, scaling the B* step by the
allowed interval to reduce cancellation. In every derivative mode, a
nonzero drag column can still give data-only B* uncertainty larger than
the entire allowed interval.
The fitter reports `data_only_sigma` and `allowed_span` and drops B* if
the formal data-only standard deviation reaches the span or is unavailable.
Inspect each entry in `fit_derivatives` for the two opt-in modes.
The active scaled data spectrum, weakest combination (up to sign), rank
and correlations exclude priors and rejected components. Compare them to
augmented rank, posterior correlations and posterior-to-data variance
ratios. A parameter with a prior is flagged as prior dominated if the data
fail the identifiability check or the posterior variance falls below half
the data-only variance. This threshold describes prior influence. Formal
uncertainty still needs independent calibration.

Residual and Jacobian call counts cover solver callbacks. A fused evaluation
serves both at the same parameter vector. Final reporting and predictions
on withheld samples are separate. Changing the fit mask, chart or active
parameters starts a new evaluation cache.

### Inspect and replay sensitivities

Build either native wheel from the matching checkout. The optional
[OGP-only wheel](ogp-parallelism.md) shares the binding with the full
Rust orbit wheel. A legacy wheel may still support ordinary propagation.
Sensitivity requests require a wheel with `OGPSensitivityContext`.

Use one checksummed TLE pair or one Earth, TEME, UTC, SGP4 mean-element
record. The local command accepts `tle`, `omm-kvn`, `omm-xml` and
`gp-json`. The JSON form requires explicit theory, frame, center and time
system. The example reports the mean-motion and B* columns 60 minutes
after epoch. It also solves for the fixed-B* state transition from epoch.

```sh
python -m sim.dynamics.orbit.ogp_sensitivity_cli --input orbit.tle --format tle \
  --minutes 60 --columns mean_motion_rev_day bstar_per_earth_radius \
  --reference-min 0 --output outputs/partials.json
python -m sim.dynamics.orbit.ogp_sensitivity_cli --replay outputs/partials.json \
  --output outputs/repeated.json
```

The command creates a new JSON file and a digest receipt. The
`oel.ogp.sensitivity_request.v1` request holds the source digest, numeric
elements and options. Replay recomputes from that request, ignoring the
previous answer. No source file or network access is needed for replay.
Inspect `sample.validity` and `sample.reason` before using any arrays.

This Python example reads an OMM and saves a replayable result. For a
TLE, change the path and format. `ogp_sensitivity_teme(elements, minutes)`
is the single-call API. Use `OGPSensitivities(elements).sample(minutes)`
for repeated times.

```python
from pathlib import Path
from sim.data_io.catalog import parse_catalog
from sim.data_io.common import decode_text, digest, json_bytes, publish, read_bytes
from sim.dynamics.orbit.ogp_sensitivity_cli import VERSION, evaluate
from sim.dynamics.orbit.tle import ogp_mean_elements_to_mapping

source = Path("orbit.omm")
raw = read_bytes(source)
record, = parse_catalog(decode_text(raw), format="omm-kvn", provider_profile=None)
request = dict(
    schema=VERSION, format="omm-kvn", source_sha256=digest(raw),
    elements=ogp_mean_elements_to_mapping(record.elements), minutes=60.0,
    direction=[0, 0, 0, 0, 0, 0.01, 0],
    loss_gradient=[1, 0, 0, 0, 0, 0],
)
result = evaluate(request)
sample = result["sample"]
print(sample["validity"], sample["time_partial_per_min"], sample["loss_partials"])
publish("outputs/omm-partials.json", json_bytes(result), receipt={"operation": VERSION})
```

The six entries of `time_partial_per_min` differentiate elapsed minutes
directly, with the element epoch held fixed. The first three have units of
km/min and the last three (km/s)/min. Shifting epoch at fixed observation
time would also change initialization. The time column does not model
that change. The seven physical unit seeds and time seed share one Rust
evaluation. `columns` selects named matrix columns in caller order.
`directional` is Jd for a seven-component physical direction. For the
six-component gradient g of a scalar loss with respect to the returned
state, `loss_partials` is Jᵀg. Both products always use the full basis.
The corresponding flags are `--direction` and `--loss-gradient`.

### Transport supplied uncertainty

```python
from sim.dynamics.orbit.ogp import OGPSensitivities

context = OGPSensitivities(record.elements)
# P is a supplied 7 × 7 covariance in the exact physical basis above.
packet = context.covariance_input(P, source_id="fit-1")
marginal = context.transport(packet, 60)
paired = context.transport(packet, 0, 60)
transition = context.state_transition(0, 60)
```

The caller must establish compatibility before labeling a matrix. Never
relabel Cartesian OMM covariance or a fit in a different parameterization.
No covariance is inferred from a catalog entry. The CLI takes the explicit
packet via `--covariance`. A single time gives J P Jᵀ. With two times,
`joint` stacks the states in time order and `cross` is J₁ P J₂ᵀ for one
shared source. Rows and columns use the same TEME axes as the sample.
Rank-deficient PSD inputs are allowed. The input rank uses correlation
coordinates with a 1e-12 threshold. Output rank uses the scaled state covariance.

The local check probes both signs at three standard deviations along
principal directions in scaled input space. A failed state, changed branch
or nonlinear remainder above 10% of the scaled state RMS plus a floating
point allowance raises an error. For OGP-SDP4 each component must also
pass the 10% check against its own projected standard deviation, with
the same roundoff allowance. These points cannot bound every draw.
Linear transport does not establish statistical calibration.

The Cartesian transition solves Φ J₆(reference) = J₆(t) with fixed B*.
It requires smooth samples and a full-rank reference map with condition
number at most 10⁸ in the contract's scaled coordinates. B* uncertainty
requires the full seven-element transport.

### Replay from a source checkout

Use the installed full Rust wheel built from the same source and a development
environment with SciPy. Run the following from the repository root.

```sh
cargo test --locked --manifest-path rust/oel-orbit/Cargo.toml --lib differential_tests
python -m rust.oel-orbit.benchmarks.compare_ogp_od --output outputs/ogp-fit.json
```

The independent regression values use [ESA dSGP4](https://github.com/esa/dSGP4)
1.5.1 with torch 2.8.0 in an isolated float64 environment. To regenerate,
construct each TLE from the contract, initialize with WGS-72 and
`with_grad=True`, and differentiate `_no_unkozai` with respect to the
returned nine-element tensor. Select the zero-based `esa_columns` and
multiply the first partial by π/720 and the four angular partials by π/180.
The Rust tests use absolute tolerances of 2 × 10⁻¹⁵ in these native units.
For a state comparison, initialize a fresh reference for each time, call
`dsgp4.sgp4` at that fixed elapsed minute, and differentiate each TEME
component against the same tensor. Apply the same column conversions.
Scale each physical partial by its input scale divided by its output scale.
Use the contract's absolute plus relative tolerance for each scaled entry.

The Rust tests separately reinitialize ordinary scalar propagation for
central differences along seven scaled axes and two mixed directions.
They require all six components to pass at two adjacent step sizes on
the same branch. Cases include the two archived orbits, the contract's
low Earth orbit and a 16.37 rev/day variant sampled from −60 to 120 minutes.
The tests also exercise thresholds and synthetic solver failures.

The fit benchmark generates 121 synthetic TEME samples over one day and
reserves the next 60 for prediction checks. The timestamps use the same
Julian-date precision as the fit. Compare the input digest before comparing
results. The Python control explicitly selects scalar reference propagation.
Two Rust paths use Python and native whitening respectively. Each receives
one instrumented warm-up followed by ten uninstrumented complete fits in
alternating order. The report separates actual residual calls from solver
`nfev`. Propagation calls count batches and fused evaluations, including
prefit and final diagnostics, excluding truth generation and cache hits.
State counts sum their returned epochs. Timing includes fitting and reporting
in memory, with serialization excluded. The cross-backend fit and holdout
limits are absolute differences in the reported metres and mm/s. A noiseless
same-model replay checks numerical consistency only. It cannot establish
flight prediction accuracy or an improvement from gradient-based fitting.
