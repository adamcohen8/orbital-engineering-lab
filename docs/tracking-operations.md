# From tracking data to an issued orbit

Start with a reproducible study. Issue a product only after defining the
mission's accuracy, freshness, observability and uncertainty requirements.
The example thresholds in these guides are illustrative.

## Reproduce a tracking study

Run these commands from a source checkout with OEL installed. Choose new
output paths for each run. The TDM example includes a tracking file and a
problem definition. Keep both beside the YAML.

```bash
cd examples/tracking_od
oel sim --config tdm_od_workflow.yaml --safe-validate
oel sim --config tdm_od_workflow.yaml --validate-only
oel sim --config tdm_od_workflow.yaml --study-output outputs/tdm-first
oel sim --config outputs/tdm-first/resolved_study.yaml --study-input-root . --export-study outputs/tdm-send
oel sim --config outputs/tdm-send/resolved_study.yaml --safe-validate
oel sim --config outputs/tdm-send/resolved_study.yaml --validate-only
oel sim --config outputs/tdm-send/resolved_study.yaml --study-output outputs/tdm-send/second
python -m sim.review outputs/tdm-send/second --query "SELECT * FROM od_solutions LIMIT 1"
```

Inspect `outputs/tdm-send/second/receipt_verification.json`. For this
unchanged demonstration on the same build, expect `exact`. For a handoff,
copy the export directory **before** running the second study. The recipient
needs the YAML, the TDM and the problem JSON. Keep relative paths intact.

Use the [executable study guide](executable-receipts.md) for Python calls,
export roots, input hashes and verification failures. Share the exported YAML
and input files with a second engineer on a compatible build. Check the
verification result before comparing products. Receipt parity establishes
reproducibility. Accuracy requires independent evidence.

With review enabled, studies using a workflow, precision GNSS or precision
laser ranging also write `review/engineer-review.md` and
`review/engineer-review.json`. Read the disposition and missing evidence
alongside the review tables. A scalar range uncertainty cannot establish
a six-state orbit covariance. See [engineer review](tracking-review.md) for
historical comparisons and horizon requirements.

## Configure a precision Earth fit

For a GNSS code study, place the block below under
`analysis.orbit_determination`. Each string naming an input must have a
matching `data_sources` entry with its format and file path. This fragment
illustrates an analyst's choices. Replace the physical properties, observing
arc, weather values, cadence and calibration with mission inputs.

```yaml
method: gnss_code
receiver: receiver
navigation: navigation
fit_count: 181
max_gap_s: 65.0
orbit_context:
  mu_km3_s2: 398600.4415
  mass_kg: 500.0
  area_m2: 2.0
  cd: 2.2
  cr: 1.3
precision_earth:
  gravity: gravity
  degree: 70
  order: 70
  eop: eop
  rotation_eop: rotation_eop
  de440: ephemeris
  step_s: 15.0
  solar_area_m2: 10.0
  quadrature: 8
  weather:
    nrlmsise00_f107: 120.0
    nrlmsise00_f107a: 130.0
    nrlmsise00_ap: 6.0
  process_profile: profile
  forecast_leads_s: [3600, 21600]
  forecast_covariance: true
```

Use a receiver observation file or normalized GPS epochs and a broadcast
navigation file. Keep at least one epoch after the fit for scoring. The
broadcast cutoff may be earlier than the last fit epoch. Late messages may
never improve an already issued forecast. Record publication cutoffs for
every auxiliary product. A retrospective fit with final Earth orientation
parameters cannot establish real-time performance.

The Python constructor `sim.estimation.precision_forces.precision_earth_orbit`
builds fixed-spacecraft native RK4 ONP dynamics. Provide GGM03C coefficients
covering the requested degree and order, Earth orientation for the force and
measurement rotations, and native DE440 solar and lunar coefficients. The
model includes solar and Earth radiation, solar and lunar gravity, solid
Earth tides and relativity. A separate `ocean` source enables ocean tides.
The weather triple enables NRLMSISE-00 drag with constant indices over the
arc. Omitting it disables drag. Use the declared weather vintage throughout
a forecast. Solar area defaults to the spacecraft reference area.

A [process profile](tracking-process-noise.md) supplies acceleration spectral
density. Use `signal_quality_model` on the method for receiver code variance,
quality bins and common-mode uncertainty. Keep calibration and confirmation
issues separate. [Receiver history calibration](tracking-receiver-calibration.md)
estimates forecast errors from mature earlier predictions. These corrections
and a propagated formal covariance have different statistical meanings.

Forecast leads are seconds from the final filtered epoch. With
`forecast_covariance: true`, the estimator propagates the augmented covariance
and retains its Cartesian marginal for review. The default state-only forecast
requires exact grid times. Query the resulting store with
`SELECT time_s, horizon_s, state_json FROM od_forecasts ORDER BY time_s`.
Use the [laser guide](#fit-satellite-laser-ranging-data) for geodetic corrections, correlated
ranging errors, and the specific assumptions of that measurement model.

## Decide whether to issue

1. Inspect [tracking review](tracking-review.md) for coverage, rejected
   observations, uncertainty growth and limiting requirements. A missing
   diagnostic cannot establish compliance.
2. For continuous tracking, supply the fixed estimator problem, update policy
   and forecast times to the [operations ledger](od-operations.md). Retain
   the ledger and its source inputs. Record delivery time independently from
   observation time. Only accepted updates can advance the issued pointer.
3. For late data, preserve the original vintage and create a revision. Verify
   the ledger before recovery. Score the original forecast against later
   observations and an independent reference wherever available.

## Qualification boundaries

Use the [OD qualification guide](tracking-qualification.md) to distinguish
a successful fit, a withheld measurement test and a state accuracy claim.

| Capability | Evidence and appropriate use | Limit |
| --- | --- | --- |
| Earth GNSS | Code fits, forward prediction, receiver history and retrospective position scoring | Archived product arrival times and independent full six-state flight covariance remain unverified |
| Satellite laser ranging | Precision fit, pass correlations and held-out range scoring | Range consistency alone cannot establish six-state accuracy. Investigate coherent pass residuals individually |
| Continuous updates | Controlled duplicate, late-data, interruption and quality-policy tests | A daily receiver refit differs from a persistent sequential estimator. Qualify each feed and recovery procedure |
| Mars and heliocentric OD | Synthetic measurement and dynamical controls, real tracking format inspection | Calibrated flight reconstruction remains experimental |
| Cislunar OD | CR3BP, model mismatch and observability controls | Idealized dynamics and crosslink geometry limit absolute navigation claims |
| Earth to Mars | [Transfer and continuity controls](tracking-earth-mars.md) | Synthetic insertion and withheld measurements do not establish flight navigation accuracy |

Rehearse [failure cases](tracking-operations-fault-campaign.md) and the
[six demonstration studies](tracking-release-studies.md) before designing a
mission-specific shadow run. Freeze thresholds before opening new confirmation
data and report every outage, alert, revision and missed issue.

## Fit satellite laser ranging data

Select `slr_geodetic` for an enhanced native Earth fit. Declare the following
logical data source names in the receipt. OEL hashes the files on export.

| Input | Contents |
| --- | --- |
| `observations` | JSON list of chronological normal points from the CRD adapter, with one target and relative times starting at zero |
| `gravity`, `eop`, `de440`, `ocean` | GGM03C, Earth orientation, native DE440 and FES2004 coefficients |
| `crd`, `catalog`, `coordinates`, `reflector` | Original CRD v2 file, station YAML with a stations mapping, ITRF2020 SSC coordinates, target center-of-mass table |
| `linearization` | Optional fit-only NPZ with initial state, fitted ranges, design, fixed covariance and five stochastic components |

Supply all four geodetic inputs together and declare `reflector_url` for the
table provenance. Omit this group only for previously corrected observations
that already include complete measurement-model and session-epoch evidence.
Use portable station metadata. Replace historical local path annotations
with stable source identifiers and retain the original input hashes.

Specify `fit_count`, `holdout_count`, `initial` (six Cartesian ECI components
in km and km/s), `degree`, `order`, `step_s` and `orbit_context` (mass, area,
reflectivity and gravitational parameter as in the GNSS example, omitting
drag). The native fit uses relative light time, optical media corrections and
Earth gravitational delay. It withholds the final normal points and estimates
the session noise from the fitted observations. Intermediate validation rows
remain outside the fit. Set `include_session_drift` explicitly to disable the
default drift term if appropriate.

For fixed-design replay, declare the `linearization` source and supply
six `scales` and six `weights` ordered by fixed floor, process, sampling,
station, session and coordinate variance. The floor scale is already in
the fixed matrix. Only the other five scales multiply components. All six
weights apply. Obtain weights from earlier data. Bind the linearization to
the same observations, partition, force model and geometry. OEL checks
the seed, fitted ranges, dimensions, and a 1 mm nonlinear consistency limit.
This option requires the original fit-only matrices as inputs to the study.

The range covariance is conditional on the specified observation schedule.
It describes predicted one-way-equivalent ranges in square metres. It does
not establish accuracy of the spacecraft velocity or state covariance.
Use `slr_forecast_calibration` for separate forecast calibration and reserve
independent dates for verification. The lower-degree `slr_precision` route
retains its separate pooled force and process assumptions.

## Attach empirical receiver uncertainty

Use `method: receiver_calibration` to fit the earlier development arc. Keep
its frozen model JSON. In a later GNSS study, the following optional
`precision_earth` subsection consumes that model and a separate history file.

```yaml
receiver_calibration:
  model: calibration_file
  history: mature_records
  source: mission_receiver_v1
  issue_id: pass_124
  finite_training: true
```

Declare both files in `data_sources`. The source string must match the
frozen model. Supply a chronological JSON list of earlier issues with
`issue_id`, numeric `issue_time_s` in GPS seconds and a mature `proxy` vector
in the model's training coordinates. Use the same time scale for training.
The prediction origin is the last fit tag. A future row or an overlapping
training ID fails the study. Use the same target ordering, units, horizons
and receiver class as training. The forecast retains the empirical mean
and covariance separately from the propagated ECI state.
