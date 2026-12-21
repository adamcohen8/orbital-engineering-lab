# Bounded physical-parameter profiles

`sim.estimation.physical_profiles` provides the U3 analysis adapter for
physical-parameter observability. It accepts a prediction callback for an
already-defined OEL numerical model. The adapter does not propagate an orbit or
add a force model.

## Profile a parameter while refitting nuisance terms

Use `profile_parameter` (or its alias `run_profile_grid`) with one fixed
physical parameter and a bounded, strictly increasing grid. The callback
receives a fresh mapping containing the fixed parameter and the current
nuisance values, then returns one prediction for every observed row.

```python
from sim.estimation.physical_profiles import profile_parameter


def predict(parameters):
    area = parameters["area_scale"]
    bias = parameters.get("range_bias", 0.0)
    return [area * 10.0 + bias, area * 3.0 - bias]


result = profile_parameter(
    observed=[10.2, 2.8],
    parameter_name="area_scale",
    parameter_values=[0.5, 0.75, 1.0, 1.25, 1.5],
    evaluator=predict,
    nuisance_names=("range_bias",),
    nuisance_initial={"range_bias": 0.0},
    nuisance_bounds={"range_bias": (-5.0, 5.0)},
    measurement_covariance=[0.04, 0.01],
    row_ids=("range-001", "range-002"),
    row_units=("km", "km"),
    regime_bounds=(0.5, 1.5),
    delta_objective_threshold=1.0,
)

packet = result.to_dict()
```

The covariance may be a positive variance vector or a full positive-definite
matrix. Whitening uses the maintained OEL weighting owner. Nuisance parameters
are refit independently from the supplied initial values at each grid point,
so the result does not silently follow one optimizer path through the grid.

Each profile row records the fixed value, refitted nuisance values, native and
whitened residuals, data-only objective, optional prior penalty, optimizer
status, and the declared regime status. The packet includes row IDs, units,
observations, covariance and source digests in `input_binding`.

## Interpreting the result

`packet["data_only"]` is the primary conclusion. It reports the minimum,
accepted grid points, intervals, and `disconnected_solution_count`. The status
is one of:

- `bounded_profile_interval`
- `disconnected_solutions`
- `regime_boundary_limited`
- `unconstrained_within_grid`

An accepted interval touching a declared regime bound is reported as
boundary-limited. A disconnected result is evidence of multiple solutions on
the tested grid. Neither result is a global uniqueness claim. The packet
always sets `global_uniqueness` to `False` and declares the claim scope as a
bounded local profile grid.

An optional `prior={"mean": ..., "sigma": ...}` produces a separate
`with_prior` summary. `data_only` remains unchanged, and `prior_influence`
records whether the best grid point changed. A tight prior therefore cannot
silently turn a data ambiguity into a data-only identification claim.

`regime_labels` can be supplied for each grid point. Changes between adjacent
labels are retained in `regime_boundary` so a model regime transition remains
visible in the evidence packet.

## Independently perturbed step checks

`check_step_refinement` compares central finite differences at `h` and `h/2`
for each named parameter. Provide `independent_evaluator` for a separate
prediction path. Without it the result is marked
`unverified_independent_path` and cannot be qualified.

```python
from sim.estimation.physical_profiles import check_step_refinement

check = check_step_refinement(
    evaluator=primary_prediction,
    nominal_parameters={"area_scale": 1.0, "mass_scale": 1.0},
    steps={"area_scale": 1.0e-3, "mass_scale": 1.0e-2},
    independent_evaluator=independent_prediction,
    row_ids=("range-001", "range-002"),
    measurement_covariance=[0.04, 0.01],
    parameter_bounds={"area_scale": (0.5, 1.5), "mass_scale": (0.5, 2.0)},
)
```

The packet reports per-parameter coarse and refined derivatives, refinement
error, independent-path error and status. A perturbation that crosses a
declared regime boundary is recorded as `regime_boundary_crossed` without
calling a model outside its declared regime. A result is qualified only when
both refinement and independent-path checks meet the declared tolerance.

## Verification coverage

`sim/tests/test_physical_profiles.py` verifies nuisance refitting, disconnected
solutions, misleading tight priors, regime-boundary reporting, row and source
binding, unit-consistent conclusions, independent step refinement, boundary
crossing protection, JSON serialization and fail-closed input validation.
