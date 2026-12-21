# Local physical-parameter observability

U3 provides a small, JSON-shaped adapter for asking whether the supplied
measurement design distinguishes physical parameters locally.  The adapter
delegates whitening, scaling, posterior conditioning, and force-column
diagnostics to `sim.estimation.arc_observability`.  It does not execute an OD
fit, select a force model, or claim global uniqueness.

The Python entry point is:

```python
from sim.estimation.physical_observability import analyze_physical_observability

result = analyze_physical_observability(request)
```

## Request contract

The minimum request contains `design`, `row_ids`, and `parameter_names`.
`design` has one row per measurement and one column per parameter, in exactly
the order of `parameter_names`.  `row_ids` are immutable strings or
`[measurement_id, component]` pairs.  They must be unique and must remain in
the same order as the design rows.

```json
{
  "schema": "oel.physical_observability.request.v1",
  "design": [[1.0, 0.2, 0.0], [1.0, 0.4, 1.0]],
  "row_ids": [["arc-7", "range"], ["arc-7", "range_rate"]],
  "parameter_names": ["clock_bias", "area", "orientation"],
  "parameter_units": ["s", "m2", "rad"],
  "parameter_scales": [1.0e-3, 10.0, 1.0],
  "nuisance_names": ["clock_bias"],
  "physical_names": ["area", "orientation"],
  "measurement_covariance": [[4.0, 1.0], [1.0, 2.0]],
  "model": {"family": "onp", "revision": "example"}
}
```

`physical_names` may also be supplied as `physical_parameters` or
`force_names`; when more than one spelling is present they must agree.  The
physical and nuisance lists must cover every parameter exactly once.  A
`measurement_covariance` vector denotes independent variances; a matrix is a
full joint covariance.  Omitting it uses an identity covariance for the
design-only diagnostic.

### U2 covariance binding

Instead of `measurement_covariance`, a request may carry the verified U2
`u2_packet`.  The packet must contain a joint forecast covariance and a
declared `metadata.order` (or the request must provide `u2_order`).  Its order
is normalized in the same way as `row_ids` and compared element-for-element.
The adapter rejects a mismatch and never silently reorders a covariance.  A
packet digest is checked with `verify_uncertainty_packet` before it is used.

`measurement_covariance` and `u2_packet` are mutually exclusive.  A direct
engineering request can therefore use the same function without manufacturing
an empty U2 packet, while an integrated U2 path retains its source digest and
exact row binding in `covariance_binding`.

### Priors and independent constraints

`prior_covariance` is a prior-only influence channel in native parameter units.
It can make a posterior finite without changing the data-only rank conclusion;
the result keeps these conclusions separate under `data_only` and
`prior_influence`.

An independent constraint is a real additional measurement row, not a weak
prior.  Each entry in `constraints` must use `kind: "independent"` (the
`independent` flag, if supplied, must be `true`) and has this shape:

```json
{
  "id": "independent-density",
  "kind": "independent",
  "independent": true,
  "parameter_names": ["density"],
  "design": [[1.0], [0.5]],
  "row_ids": ["lab-0", "lab-1"],
  "measurement_covariance": [[0.04, 0.01], [0.01, 0.09]],
  "source": "laboratory"
}
```

`covariance` is accepted as an alias for `measurement_covariance`.  Constraint
partials are expanded into the full parameter order, whitened with their
covariance, and appended in a block-diagonal independent measurement model.
Constraint row IDs must not collide with base measurement row IDs or with one
another.  A `kind: "prior"` constraint, a false `independent` flag, or a
constraint with both covariance spellings is rejected; use
`prior_covariance` for prior information.

The result reports the base data-only geometry, the augmented
`constrained_data` geometry, and `constraint_withholding` diagnostics.  The
latter rebuilds the augmented design after removing each constraint, so an
engineer can see whether that independent measurement actually supplies a
missing direction.

## Result interpretation

`data_only` is the identifiability answer.  It includes:

- the full and nuisance-projected ranks;
- scaled singular-value combinations and null/singular directions;
- individual parameter withholding, which distinguishes a measurable product
  from individually supported components;
- a missing-observation/constraint prompt when the local physical rank is
  deficient; and
- the underlying `oel.arc_observability.v1` report.

The possible local conclusions are:

- `locally_identifiable_after_nuisance_projection`;
- `only_combinations_identifiable_after_nuisance_projection`; or
- `no_data_information`.

These are local linear statements.  They do not establish global uniqueness,
exclude disconnected solutions, or validate a nonlinear model outside the
verified derivative regime.  `prior_influence` identifies posterior reduction
that came from the prior channel, while `constrained_data` identifies
information supplied by independent measurement rows.  A tight prior must not
be used to relabel a rank-deficient data result as a measurement.

`model_binding` contains a digest of the supplied model identity.  If no model
identity is supplied, the result is explicitly marked `unbound`; the numerical
diagnostic remains usable for design review, but it is not bound to a
particular dynamics/measurement implementation.

## Verification

The focused regression suite is:

```bash
.venv/bin/python -m pytest -q sim/tests/test_physical_observability.py
.venv/bin/python -m pytest -q sim/tests/test_arc_observability.py
.venv/bin/ruff check sim/estimation/physical_observability.py sim/tests/test_physical_observability.py
```

The tests cover exact U2 row-order binding, direct covariance and design-only
requests, nuisance projection, scaled unit changes, aliased physical
parameters, individual withholding, misleading tight priors, true subset
constraints and per-constraint withholding, missing constraints, immutable
row IDs, model-field validation, zero-column/rank-zero cases, and malformed
covariance inputs.
