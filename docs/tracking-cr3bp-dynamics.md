# CR3BP dynamics verification controls

The checked-in public control fixtures live in
`sim.dynamics.orbit.cr3bp_verification`. They are dimensionless rotating
barycentric seeds converted with the active Earth–Moon `CR3BPSystem` constants:

```python
from sim.dynamics.orbit.cr3bp_verification import (
    public_cr3bp_seed,
    public_cr3bp_seed_metadata,
    verify_cr3bp_dynamics,
)

state = public_cr3bp_seed("l2_nrho_southern")
metadata = public_cr3bp_seed_metadata("l2_nrho_southern")
report = verify_cr3bp_dynamics("l2_nrho_southern")
assert report["all_checks_pass"]
```

Run the reproducible packet from the source checkout:

```bash
python examples/tracking_od/cr3bp_dynamics_verification.py --seed l2_nrho_southern
python -m pytest -q sim/tests/test_cr3bp_verification.py
```

The report covers unit normalization, all five equilibrium residuals, short
unforced Jacobi conservation, CR3BP time reversal and reflection symmetry,
split-arc STM composition, and an independent SciPy DOP853 variational
integration. Corrected L1-halo and L2-NRHO controls additionally report
one-period position/velocity closure, the Floquet determinant and multipliers,
finite propagation near a 100-km lunar approach, and a multi-period STM
stability stress. The stability norm is a diagnostic: a large value is
expected for an unstable halo direction and is not an accuracy requirement.

`compare_system_constants(record)` compares a caller-owned catalog record to
the active model and reports every field separately. It does not fetch a
remote record or silently fill missing fields. Consequently, a JPL
Three-Body Periodic Orbits API record must be frozen by the analyst with its
family, branch, units, constants, period and Jacobi value before it can be
called a catalog reproduction. The checked-in fixtures are explicitly labeled
“OEL public synthetic control”; they are not a JPL export and do not establish
ephemeris, measurement-fit, covariance, or operational-navigation accuracy.

For an opt-in catalog-normalized run, use `load_cr3bp_catalog_orbit(record,
row_index=...)`. The loader constructs and returns a `CR3BPCatalogOrbit` whose
state, period, length scale, time scale, and `CR3BPSystem` are one immutable
bundle. A multi-row response without an explicit row index is rejected. An
`expected_system` may be supplied as a strict consistency assertion; any
length, time, mean-motion, or mass-ratio mismatch is rejected rather than
silently mixing catalog and active-model units. The default OEL system and
the public synthetic seeds are unchanged.

All physical states are km and km/s. `state_nd` metadata is dimensionless and
uses the system length and velocity scales. The independent variational path
is a numerical cross-check only; it is not a qualification against a second
force model. Rust/Python backend parity remains conditional on an installed
CR3BP-enabled Rust wheel and is covered by the optional native backend tests.
