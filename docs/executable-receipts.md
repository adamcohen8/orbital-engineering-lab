# Hand off an executable OEL study

Send the recipient `resolved_study.yaml` and its declared input files. Have
them install the same OEL build and run the YAML with the usual simulation
command. OEL builds a fresh review store and compares it with the reference
in the YAML. The recipient needs no producer database, histories or cache.

## First handoff

Run from the source tree with the development environment active. Use a fresh
output location for each run.

```bash
oel sim --config configs/acceptance_relative_coast.yaml --validate-only
oel sim --config configs/acceptance_relative_coast.yaml --study-output outputs/producer
oel sim --config outputs/producer/resolved_study.yaml --export-study outputs/transfer
```

With an installed wheel, start in an empty working directory. Copy the
packaged example locally so that the installation stays read-only.

```bash
python -c "from shutil import copyfile; from sim.installation.resources import resource_path; copyfile(resource_path('configs','acceptance_relative_coast.yaml'),'coast.yaml')"
oel sim --config coast.yaml --safe-validate
oel sim --config coast.yaml --validate-only
oel sim --config coast.yaml --study-output outputs/producer
oel sim --config outputs/producer/resolved_study.yaml --export-study outputs/transfer
```

Copy only `outputs/transfer`. On the receiving computer, inspect the YAML and
the input inventory first. Safe validation checks structure and file bindings.
It does not grant permission to execute plugins or trust a supplied file.

```bash
cd transfer
oel sim --config resolved_study.yaml --safe-validate
oel sim --config resolved_study.yaml --validate-only
oel sim --config resolved_study.yaml --study-output outputs/recipient
python -m sim.review outputs/recipient --query "SELECT time_s, range_km FROM relative_state ORDER BY time_s LIMIT 5"
```

Use a receiving directory outside the source checkout or under its
`outputs/` directory. The CLI resolves `--study-output` from the current
working directory and still applies the output path policy. If no external
files are required, simply copying the YAML is sufficient.
For local inputs outside the config's authorized directory, provide the
specific additional directory with `--study-input-root DIR` when exporting.
Ordinary scenario source paths follow the existing workspace rules. Receipt
and standalone OD input paths resolve relative to their YAML file.
`--export-study` requires a new or empty directory. Check redistribution
rights and inspect the bundle before sharing it. Input files are copied
verbatim. A SHA-256 checksum detects inconsistent content, not authorship.

## Author or change a study

`--save-study FILE` validates and writes a prepared study without starting
a solver. `--study-set` takes a dotted field and a JSON value. Repeat it to
change multiple fields. Review settings remain explicit.

```bash
oel sim --config configs/acceptance_relative_coast.yaml --study-set simulator.duration_s=60 --save-study outputs/coast.yaml
oel sim --config outputs/coast.yaml --validate-only
oel sim --config outputs/coast.yaml --study-output outputs/coast
```

Python accepts either a path or a mapping. Use `source_path` to anchor a
mapping's relative inputs and `destination` to prepare it for a different
directory. The source and destination configuration are separate from
execution. Existing `ScenarioArtifact` instances expose `resolved_study()`.

```python
from pathlib import Path
from sim.api import studies

source = Path("configs/acceptance_relative_coast.yaml")
study = studies.load(source)
study["outputs"]["review"] = {"enabled": True, "detail": "standard"}
studies.validate(study, source_path=source)
prepared = studies.prepare(study, source_path=source, destination=Path("outputs"))
path = studies.save(prepared, "outputs/coast-prepared.yaml")
run = studies.run(path, output_dir="outputs/coast-python")
print(run["receipt_verification"])
print(run["resolved_study"]["receipt"]["study_sha256"])
studies.export("outputs/coast-python/resolved_study.yaml", "outputs/coast-package")
```

Editing science creates a derived study with a parent digest. Output
redirection and campaign worker selection preserve the scientific identity.
A missing or modified input, invalid receipt checksum, incomplete reference
or unsupported build blocks replay. To deliberately establish a new baseline,
start from an authored study, change and validate its inputs, and use a new
output directory. Keep the old receipt for comparison.

## Standalone orbit determination

This example uses the public reduced-geometric TDM and its problem definition.
Put the YAML next to copies of both files from `examples/tracking_od/`.

```yaml
schema_version: oel.od_study.v1
scenario_name: tdm_fit_holdout
data_sources:
  tracking:
    path: public_reduced_geometric_azel_range.tdm
  definition:
    path: public_tdm_fit_holdout_problem.json
analysis:
  enabled: true
  study_type: orbit_determination
  orbit_determination:
    method: tdm_batch
    tdm: tracking
    problem: definition
outputs:
  output_dir: outputs/tdm_fit
  review:
    enabled: true
    detail: standard
```

Alternatively, from the source tree use the existing input files directly.

```bash
oel sim --new-od tdm_batch --data-source tdm=../examples/tracking_od/public_reduced_geometric_azel_range.tdm --data-source problem=../examples/tracking_od/public_tdm_fit_holdout_problem.json --save-study outputs/tdm.yaml
oel sim --config outputs/tdm.yaml --validate-only
oel sim --config outputs/tdm.yaml --study-output outputs/tdm-run
python -m sim.review outputs/tdm-run --query "SELECT * FROM od_forecasts LIMIT 1"
```

Each `data_sources` key names a file. Method settings refer to the logical
key. Put estimator options directly beside `method`. In Python use
`studies.create(name, method=..., settings=..., data_sources=...)`.
The installed method registry is available from `sim.receipts.od.methods()`.
Availability still depends on the installed features, input contracts and
native dependencies. These are adapters to existing solvers.

### Analyst-facing OD workflow plan

An OD study may include one `workflow` block alongside `analysis`. It records
the analyst's objective, source IDs and partitions under review, selected
method, quality gates, requested review products and saved queries. The block
is part of the study digest and is carried into
`review/workflow_manifest.json` and the `od_result_metadata` table. It does
not provide a second solver configuration. The method and source IDs are
checked against the executable analysis before the run, and declared fit and
holdout requirements are evaluated against the returned observation ledger.
The tracking source IDs must be among the logical sources actually named by
the method settings.

Use `examples/tracking_od/tdm_od_workflow.yaml` as a complete starting point.
Its `analysis.orbit_determination` mapping remains the only estimator
definition. Unsupported quality metrics, unknown source IDs, mismatched
methods, invalid partitions and unsupported review detail fail validation
before the estimator opens an output directory.

The workflow block is intentionally bounded. It does not silently change a
force model, measurement correction, estimator parameter or forecast horizon.
Those choices belong to the typed method adapter and its declared sources. A
Consequential `dynamics`, `forecast`, and estimator-noise fields are accepted
only when the matching method setting is present and equal; otherwise
validation rejects the request. A future adapter must expose and bind those
settings before they can be added to the executable workflow contract.

| Method family | Inputs and interpretation |
| --- | --- |
| `onp_batch`, `ogp_batch` | Cartesian observation packet for ONP, TEME position/velocity packet and TLE template for OGP. Respect the method's epoch, units, fit cutoff and initialization rules. |
| `tdm_batch`, `optical_batch` | TDM plus reduced-geometric problem, or optical angles with observer geometry and fit count. |
| `sequential_ekf`, `sequential_ukf`, `sequential_smoother`, `relative_od` | State, covariance, measurement packet and partition, or relative measurement arc, noise and dynamics. |
| `gnss_code`, `gnss_positions`, `gnss_phase` | Receiver observations, selected navigation or precise products, clock and rotation assumptions. Supply external products explicitly. |
| `slr`, `slr_precision`, `slr_pooled`, `radiometric`, `specialized_tracking` | SLR problem or CRD with settings; precision SLR additionally binds gravity/EOP (and optional DE440/correction sources); pooled SLR binds a frozen calibration and declared resources; or tracking problem matching the measurement model. |
| `slr_geodetic` | Prepared corrected laser rows plus source-bound gravity, EOP, DE440 and ocean resources for the native ONP precision fit. |
| `slr_forecast_calibration` | Dated development/confirmation forecast blocks for fitting or applying the frozen SLR covariance law. |
| `receiver_calibration` | Causal receiver-history records or a frozen profile, with matured-history and source-identity checks. |
| `earth_batch`, `earth_ogp`, `earth_sequential`, `earth_joint` | Earth tracking packets and method-specific state and force settings. |
| `mars_batch`, `mars_sequential`, `heliocentric_batch`, `heliocentric_forecast`, `cislunar_joint`, `cislunar_sequential` | Body-specific packet, time scale, frame, state, prior, observation geometry and any required endpoints. Keep model validity and time coverage explicit. |
| `diagnostics`, `propagate` | Covariance diagnostics packet, or ordered prior, state, epoch and propagation model. |
| `process_noise_learn`, `process_noise_apply` | Development and confirmation records for learning. Application takes a frozen profile, matching validity envelope and disjoint trial identifiers. |
| `receiver_calibration` | Causal receiver-history calibration. Fit binds a frozen model to matured issue records; apply consumes a source-matched model and issue-time history prefix. |
| `od_monte_carlo`, `od_sensitivity`, `od_comparison` | One base estimator, explicit master seed and declared design. Comparison binds named estimators to common inputs and draws. |

For an Earth state and force fit, select the parameters explicitly. For
example, use `estimate: "state,srp_scale"` and `srp: true` with
`earth_joint`. Check the covariance ordering for all seven parameters.
The Earth batch owner handles this fit. A multi-spacecraft estimator
requires its own supported model. Use `onp_batch` when supplying a
detailed force configuration or explicit atmosphere.

OGP products keep their issuance ID. A new issue can have a different ID
because its source report includes local paths. The Earth OGP review
compares the orbit payload, frame, epoch, lineage and quality decisions.

OD writes solver products under `solution/`. Query `od_sources`, `od_arcs`,
`od_observations`, `od_solutions`, `od_parameters`, `od_covariance`,
`od_residuals`, `od_forecasts`, `od_decisions` and `od_omissions` through
`sim.review`. Empty tables indicate that the selected method supplied no
records of that kind. The review schema and original evidence preserve
method-specific details. A fitted state or frozen profile consumed by a later
study is an input to that study. Keep the producing receipt for provenance.
Validation never runs upstream producers.

## Campaigns and calibration

Scenario campaigns use the existing `analysis.monte_carlo` and
`analysis.sensitivity` contracts. Use `sim.receipts.campaign.regenerate_case`
with the loaded study and a zero-based index to inspect one generated config.
In OD, for example, place this block under `analysis` and bind `optical` to
`synthetic_optical_holdout.json` in `data_sources`.

```yaml
enabled: true
study_type: orbit_determination
orbit_determination:
  method: od_monte_carlo
  base_method: optical_batch
  base:
    observations: optical
    fit_observation_count: 4
    solver:
      max_hypotheses_to_refine: 2
      max_refinement_nfev: 8
  master_seed: 17
  iterations: 4
  retention: compact
  variations:
    - parameter_path: solver.max_refinement_nfev
      mode: choice
      options: [7, 8]
```

OD sensitivity accepts `parameters` with paths and values. OD comparison
uses `cases` and `comparison.estimators` with unique names, methods and
settings. Keep failed trials in the denominator. Set `resume: true` for an
interrupted OD campaign with the same settings, build and inputs. A finished
study always needs a new destination.

Learning writes `solution/frozen_profile.json`. Pass that file as source
`profile` to `process_noise_apply` with `profile_sha256`, `envelope` and
`trial_ids`. The application can be handed off without training data.
Relearning requires the original development data.

## Read the result

The final YAML carries an `oel.receipt.v1` block with input identities,
resolved choices, environment, and the original comparison target.
`receipt_verification.json` records the current attempt.

| Status | Meaning |
| --- | --- |
| `new`, `prepared`, `derived` | First execution, execution of a prepared study, or a changed study. No previous-result equivalence is claimed. |
| `exact` | The normalized scientific store matched. Absolute paths, local run identifiers, byte layout and execution timing may differ. |
| `checkpoints_matched` | Compact numerical summaries matched. Full store equivalence remains unverified. |
| `mismatch` | Comparison failed. The CLI exits with code 2 and retains the new evidence. |
| `unverified`, `nonportable` | No comparable store or an unbound dependency. Review disabled produces no store. |
| `partial`, `failed` | Interrupted or failed execution. Never a completed comparison target. |

The v1 checkpoint policy compares table counts and numeric column summaries
with default absolute and relative tolerances of 1e-9. This limited comparison
cannot establish row-wise accuracy. With two trusted local stores use
`studies.evidence.compare(studies.evidence.reference(a), studies.evidence.reference(b))`
to check the rows directly. A successful reproduction can still reproduce a
failed scientific test. Preserve calibration, holdout and qualification
dispositions when interpreting the result.

## Environment compatibility

OEL records the package-relative source digest, source and installed
versions, Python ABI, numerical dependencies, available native backends,
BLAS and LAPACK providers, platform and thread settings. A compatible
environment difference is reported separately from the evidence comparison.
Unsupported source, ABI, architecture or numerical backend differences
block replay. Use the producer's build when recreating the study.

Only deterministic, serializable studies with bound inputs can be portable.
Runtime callbacks, interactive changes and live data sources require separate
capture. The ordinary trust boundary still applies. Standalone OD has no
sealed-mode execution contract.
