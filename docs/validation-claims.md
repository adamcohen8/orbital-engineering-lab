# Validation Claims

These validation claims apply to bounded uses with retained source and
configuration identities. Published versions and signed assets are listed
in the [public release history](https://github.com/adamcohen8/orbital-engineering-lab/releases).

## Current Public Claims

The public repository supports these claims:

- Scenario YAML can be parsed, validated, and executed through the documented
  CLI and Python API entrypoints.
- Deterministic single-run two-body, relative-motion, attitude, sensing,
  estimation, and control examples are covered by unit and regression tests.
- Curated public scenarios produce reproducible JSON, CSV, Markdown, and PNG
  artifacts when run in a supported local Python environment.
- The public model-reference docs describe the configured physics equations,
  assumptions, implementation locations, evidence hooks, and limitations needed
  to interpret validation results; see
  [Physics Model Reference](physics-models.md).
- The flagship RIC_PD 10 km scenario demonstrates a closed-loop RPO workflow
  with tuned public controller gains and attitude-gated thrust application under
  the assumptions written in `configs/ric_pd_10km_experiment.yaml`.
- The focused RIC_PD 10 km validation posture documents the flagship scenario's
  intended gates and limitations. The public export can rerun the scenario and
  companion analysis script. Generated release evidence and private
  qualification packets remain outside the source export.
- The public payload and artifact surfaces are documented in the engine,
  scenario YAML, and payload contracts.
- The public [offline validation suite](tracking-od.md#offline-release-validation)
  runs synthetic force and orbit determination checks against an installed
  runtime. Its claims are limited to the tested inputs and tolerances.
- [Orbit determination](tracking-qualification.md) covers bounded fits,
  held-out tracking forecasts and [synthetic demonstrations](tracking-release-studies.md).
  Review fitted residuals, prediction errors and covariance consistency
  separately. The [operations fault campaign](tracking-operations-fault-campaign.md)
  checks update handling against configured policies.
- [Executable receipts](executable-receipts.md#read-the-result) compare
  regenerated evidence on compatible builds. An exact result describes the
  normalized store. Neither a matching store nor a policy acceptance establishes
  flight accuracy. Deep-space flight prediction and state covariance remain
  experimental. See [flight limits](tracking-qualification.md#deep-space-flight-limits).
- Experimental docking covers the documented synthetic contact and capture
  examples, an ideal welded-motion comparison, and one axial bench correlation.
  Rocket touchdown and landing gear cover demonstrated simulation outcomes
  with illustrative contact properties. See the [docking model](models/docking.md)
  and [rocket landing example](scenario-yaml.md#deployable-rocket-landing-gear).

For bounded analysis surfaces, claims are limited to the following retained
evidence and their current contract versions. A later change needs its own
focused replay before it inherits a claim:

- frame/time external evidence covers the retained epoch, state, EOP inputs,
  and stated residual envelopes; routine replay recomputes retained Orekit
  residuals against the current implementation. Separate ERFA and SOFA
  examples cover additional epochs and leap boundaries. Some transforms
  share ERFA primitives with the reference.
- OEM and OPM/OMM external cross-reads cover only the metadata, selected state,
  covariance, maneuver-count, and mean-element fields enumerated by their
  retained reports. Separate CCSDS Annex G checks cover OMM covariance,
  drag and derivative fields and OPM maneuver units.
- [orbit-lifetime checks](orbit-lifetime.md) compare ONP with independent
  Orekit 13.1.7 propagation for one initial orbit, two synthetic exponential
  decay cases and a low-density control. They check states and threshold
  times. They do not validate real density histories or predict reentry dates.
- study-lifecycle evidence validates content identity, citation binding and
  declared comparisons against retained quantities. [Local study execution](study-execution.md)
  can separately recompute domain summaries and compare their digests.
  Its `VC-0` through `VC-4` values are an authoring vocabulary, while every v1
  capability is capped at `VC-1`; acceptance within that ceiling is not an
  independent maturity assessment.

For [coupled resource studies](engineering-confidence.md), conservation checks
and synthetic fixtures test model implementation. A retained margin describes
the selected model and interval. Numerical agreement under refinement applies
only to the chosen metrics, levels and tolerances. Neither establishes vehicle
temperature accuracy, hardware readiness or a guaranteed service lifetime.

These rows are registered in the private validation matrix as non-release-
blocking. The public source release carries rerunnable tests, synthetic
recipes, and redistributable inputs and reference fixtures where licensing
permits. Generated private release-validation runs stay in development. A row
remains visibly `MISSING_MANIFEST`, `FAIL`, `STALE`, or `INCOMPLETE` unless the
exact focused tests and retained replay have produced current content-bound
evidence. Missing harness definitions and reports have separate
`MISSING_HARNESS` and `MISSING_REPORT` statuses.

## Explicit Non-Claims

The public repository does not claim:

- flight qualification,
- operational decision authority,
- safety certification,
- validated performance for arbitrary mission envelopes,
- high-fidelity force-model accuracy for all orbit regimes,
- equivalence to STK, FreeFlyer, GMAT, Orekit, Basilisk, MATLAB/Simulink, or any
  program-specific truth model,
- correctness of user-supplied plugin modules, controllers, or scenario YAML.

## Evidence Artifacts

For public users, the first evidence path is:

```bash
.venv/bin/python run_simulation.py --quickstart --validate-only
.venv/bin/python run_simulation.py --quickstart
.venv/bin/python run_simulation.py --config configs/ric_pd_10km_experiment.yaml --validate-only
.venv/bin/python run_simulation.py --config configs/ric_pd_10km_experiment.yaml
.venv/bin/python examples/python/flagship_analysis.py
```

Review:

- `outputs/quickstart_5min/index.md`
- `outputs/flagship_ric_pd_10km/index.md`
- `outputs/flagship_ric_pd_10km/master_run_summary.json`
- `outputs/flagship_ric_pd_10km/custom_analysis/flagship_metrics.json`

For the focused validation claim and gates, see
[RIC_PD 10 km Validation Package](validation-ric-pd-10km.md).

Selected external comparisons are published as recipes with their commands,
prerequisites, and tolerances. Users can regenerate evidence from the approved
inputs. The development repository retains generated release evidence and
private qualification campaigns; those generated packets are not part of the
public source or wheel.

Model-reference pages are part of that traceability chain. They document what
equations and assumptions a validation result exercised, but they do not replace
tests, external-reference comparisons, or scenario-specific evidence.

## User Responsibility

Users should independently validate:

- initial conditions and scenario assumptions,
- force-model fidelity,
- controller and actuator limits,
- sensor and estimator assumptions,
- numerical tolerances,
- runtime environment and dependency versions,
- mission-specific safety, legal, and compliance requirements.

When in doubt, treat OEL outputs as simulation evidence for review, not as an
authorization to act.
