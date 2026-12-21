# Differentiable OGP refinement

`sim.orbint.ogp_refinement` is the ORBINT adapter for comparing an ordinary
OGP fit with the native OGP Jacobian fit already owned by
`sim.estimation.ogp_od`.  It exposes continuous mean-element refinement while
keeping discrete hypothesis handling in the existing ORBINT search owners.
The adapter never implements a second propagator and never turns a fit into a
claim about operator intent.

## Paired workflow

The request is JSON-shaped and uses native TEME position/velocity observations.
It must include a fit boundary and at least one later row.  Rows at or before
the boundary are the only rows visible to either solver; later rows are
evaluated after both fits finish and are confirmation evidence only.

```python
from sim.orbint.ogp_refinement import REQUEST_SCHEMA, dispatch

request = {
    "schema": REQUEST_SCHEMA,
    "mode": "targeted",                 # or "brute_force"
    "template_tle": {"line1": line1, "line2": line2},
    "observations": {
        "times_jd_utc": times,
        "positions_teme_km": positions,
        "velocities_teme_km_s": velocities,
        "fit_until_jd_utc": fit_boundary,
    },
    "hypotheses": [
        {
            "id": "phase-low",
            "concept_id": "fixed-ogp-phase",
            "parent_hypothesis": "catalog-template",
            "overrides": {"mean_anomaly_deg": 12.3},
        }
    ],
    "fit_options": {"max_nfev": 40, "propagation_backend": "rust"},
}

plan = dispatch("plan_ogp_refinement", {"request": request})
result = dispatch("refine_ogp", {"request": request})
summary = dispatch("compare_ogp_refinement", {"result": result})
```

The operation returns a sealed document (`data` plus `sha256`).  Every
candidate contains two records:

* `original` requests `jacobian_mode="finite_difference"`;
* `refined` requests `jacobian_mode="analytic"` and uses the full native
  observation-Jacobian binding when the installed wheel advertises it.

Both calls share the template, observation digest, covariance, fit boundary,
solver controls and `max_nfev`.  The pair records fit and holdout whitened RMS,
state-space metrics, solver success, data/augmented rank and the OGP owner's
full report.  `selection` is explicitly fit-only; the holdout is never used to
choose a candidate.  `refined` is marked `unsupported` when an older or
OGP-only wheel cannot provide the analytic binding.  It is not silently
relabelled as a finite-difference run.

## Targeted and brute-force modes

`targeted` evaluates the explicit `hypotheses` list.  Each item may provide
`overrides` for the continuous OGP mean-element fields, a `concept_id` and a
`parent_hypothesis`.  These labels are provenance; different numerical
variants do not become independent concepts.

`brute_force` (with `exhaustive` accepted as an alias) evaluates a declared
Cartesian `parameter_grid` for each base hypothesis.  The result records
scheduled and deferred variants, stable IDs, regimes and the common budget.
The owner caps a request at 4,096 candidates and requires an explicit bounded
budget.  Exhaustive enumeration is a statement about the declared finite grid,
not a probability over continuous element space.

The public example exercises both modes:

```sh
.venv/bin/python examples/tracking_od/ogp_refinement.py
.venv/bin/python examples/tracking_od/ogp_refinement.py --mode brute_force
```

Use an ignored local destination for receipts during development, for example
`../../../CODEX.local/v170-remaining/d7/ogp-refinement.json`.

## Installed support and limitations

```python
support = dispatch("inspect_ogp_refinement", {})
```

The support document separates near-Earth OGP-SGP4 (`sgp4`) from deep-space
OGP-SDP4 (`sdp4`).  Finite differences use the maintained scalar, accelerated
or Rust propagation paths.  Analytic refinement requires the full native
`OGPObservationBatch.residual_jacobian_bytes` binding; deep-space analytic
refinement additionally requires the wheel's
`OGP_DEEP_SPACE_DERIVATIVES` capability.  Fixed epoch is supported.  Epoch
adjustment, singular classical angles, branch-local resonance samples and
unqualified deep-space derivatives are withheld explicitly.

This workflow is conditional on OGP-WGS72 mean-element dynamics and the
declared TEME measurement covariance.  A fitted element set is not a precise
orbit or an operational TLE.  `B*` is an OGP parameter and must not be
translated directly to a physical drag coefficient.  Neither a lower residual
nor a faster Jacobian establishes a unique cause, controller or operator
intent.  Independent state/gradient references, external tracking calibration,
ONP follow-up and search-wide false-discovery controls remain separate
qualification work.

## Verification guidance

The focused tests cover request guarding, strict fit/holdout partitioning,
targeted and brute-force planning, matched method/budget metadata, explicit
analytic unavailability and holdout mutation.  Run them with:

```sh
.venv/bin/python -m pytest -q sim/tests/test_ogp_refinement.py
```

For the installed full D6 wheel, put its site directory first on
`PYTHONPATH` and run the same test to exercise the native near-Earth pair.
Deep-space analytic support receives credit only when the wheel advertises its
dedicated derivative flag.  An OGP-only or older wheel still qualifies the
ordinary finite-difference path and reports the missing analytic capability.
