# Periodic-orbit references for ORBINT

`sim.estimation.periodic_orbits` provides bounded utilities for the ideal
Earth--Moon circular restricted three-body problem (CR3BP). It is a reference
library for structural hypothesis testing, not an operational ephemeris or a
spacecraft-behavior classifier.

## Local controls

The stable public controls are `correct_member(branch,
z_offset_km=0)`, `trajectory(member)`, `propagate_states(state, times)`, and
the four branch labels `L1_N`, `L1_S`, `L2_S`, and `L2_N`. They start from
checked-in OEL synthetic seeds. `L2_*` is a near-rectilinear halo region of
the L2 halo family; its label does not independently establish a synodic
resonance.

Every accepted member carries its signed section coordinate, normalized and
physical state, period, phase anchor, Jacobi drift, closure, monodromy
diagnostics, correction trace, and sampled primary clearances. A trajectory is
rebuilt from that sealed state and period; the sampled trajectory is not an
independent authority.

```python
from sim.estimation.periodic_orbits import correct_member, trajectory, verify_member

member = correct_member("L2_S", z_offset_km=25.0)
report = verify_member(member)
states = trajectory(member)([0.0, member["data"]["period_s"] / 2.0])
assert report["all_checks_pass"]
```

`verify_member` uses an independent SciPy DOP853 variational integration. It
checks one-period position and velocity closure, Jacobi conservation, all six
STM columns by finite perturbation, time reversal, phase wrap, and sampled
clearance. Long-period STM entries are compared with a relative error so a
large monodromy value is not confused with a numerical absolute error.

## Continuation and difficult arcs

`continue_family(branch, offsets_km)` performs bounded symmetric-section
correction with a retained seed tangent and secant predictors. Forward and
reverse requests are both explicit. Nonconvergence, singular section solves,
exhausted step limits, and sampled primary intersections are retained as
rejected entries; a failed point is never silently replaced by an interpolation.

`pseudo_arclength_continue` follows a local family with an arc constraint in
`(x, vy, half-period, z)` and can continue through a local section-coordinate
fold. `multiple_shooting_continuity` and `check_multiple_shooting` propagate
each segment and check the wrap continuity. They expose constraints for a
future multiple-shoot correction without pretending that endpoint
interpolation is a solution.

`build_periodic_index` stores a compact searchable index. It contains member
digests and diagnostics, not an authoritative sampled trajectory.

## Frozen JPL rows

The module does not make network requests. An analyst first freezes a response
from the [JPL Three-Body Periodic Orbits API](https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html)
and passes that caller-owned mapping to `ingest_jpl_catalog`. The adapter uses
`load_cr3bp_catalog_orbit` from `sim.dynamics.orbit.cr3bp_verification` for row
selection and scale binding, while preserving provider family and branch
labels. Common `xdot/ydot/zdot`, `libr`, Jacobi, and period aliases are
normalized before loading.

For an accepted catalog row, retain all of the following:

* the exact request, API signature/version, raw response SHA-256, selected row
  identity, and a source-rights note;
* the catalog-normalized state, period, Jacobi value, system constants, and
  physical unit conversion;
* the independent CR3BP closure, STM finiteness, Jacobi, and sampled-clearance
  checks.

Missing raw provenance or failed physical checks result in `review_required`.
The adapter reports whether the catalog constants are eligible for the active
OEL Earth--Moon model. A row can be numerically verified in its own
normalization while remaining catalog-only and ineligible for active-model
mixing. `catalog_trajectory` always uses the row's bound scale bundle.

`build_catalog_index` is intentionally compact and records verification and
provenance status for every row. It does not claim that a provider branch label
proves a resonance, that CR3BP closure proves ephemeris accuracy, or that an
ideal reference is the observed spacecraft's orbit. No covariance, maneuver,
tracking, or intent qualification follows from these utilities.

## Verification commands

From an activated checkout:

```bash
.venv/bin/python -m pytest -q sim/tests/test_periodic_orbits.py
.venv/bin/python examples/tracking_od/periodic_orbits.py --branch L2_S
```

The example uses only local synthetic controls. External catalog reproduction
requires a caller-supplied, permissioned, hash-pinned response; no external
input is checked into the public example.
