# Filtered estimate to an Earth-observation decision

`examples/tracking_od/imaging_handoff.py` is a small, deterministic v1.6
study for the question: can a simulated spacecraft acquire a scheduled Earth
target after a modeled orbit adjustment and a tracking outage?

It composes the maintained OEL owners:

- `OrbitPropagator` produces the physical truth and the post-handoff forecast;
- `run_sequential_orbit_od` fits seeded Cartesian PV observations and exposes
  the filtered state and covariance at the 420 s handoff; and
- `sim.imaging.geometry` evaluates the true Earth-fixed line of sight and the
  pointing commanded from the consumer's estimate.

The handoff is made with
`sim.execution.confidence_continuity.make_filtered_estimate_bundle`.  It
records the UTC epoch, ECI frame, six-component ordering, covariance,
estimator snapshot, last incorporated
observation, timing ledger, and NumPy measurement-stream state.  The consumer
uses a new estimator initialized from a filtered state product.  The
fit's RTS-smoothed state is not used.  Reduced state mappings are accepted
only as named subsets and report the lost components; arbitrary transforms and
an exact-continuation claim are rejected.

## Reproduce

From an activated OEL environment:

```bash
python examples/tracking_od/imaging_handoff.py run outputs/tracking_od/imaging_handoff
python examples/tracking_od/imaging_handoff.py verify outputs/tracking_od/imaging_handoff
python -m pytest -q sim/tests/test_imaging_handoff_continuity.py
```

The JSON report contains the filtered handoff, truth provenance, decision
rows, and the verification controls.  The expected synthetic outcome is:

| Case | Outcome | Reason |
| --- | --- | --- |
| Perfect knowledge | pass | Target is physically visible and in the commanded footprint. |
| Estimated knowledge | fail | The target is visible, but the filtered state propagated through the outage misses the narrow FOV (`orbit_knowledge`). |
| Estimated knowledge + extra pass | pass | A post-outage PV pass restores pointing margin before the scheduled image. |
| Physical visibility control | fail | The target is not visible even with perfect knowledge (`physical_constraint`). |

The study also verifies that an uninterrupted forecast and the checkpointed
forecast are identical, that changing a future extra-pass observation does not
alter commands before that observation, and that no future smoothed state is
used.  The threshold, orbit, target, and measurement noise are fixtures for
continuity reasoning, not an accuracy enclosure or payload qualification.

The implementation intentionally keeps truth and knowledge separate.  A
passing image in this fixture demonstrates only the tested geometry and
handoff semantics.  It does not demonstrate custody of real observations,
calibration, operational pointing performance, or mission success.

The filter estimates only six Cartesian components. Parameter correlations
are marked unavailable. The consumer propagates covariance to the extra
observation before the update and to 920 s for the window's angular
uncertainty estimate. A second run adds 250 m to each observed position
component at 840 s. The report compares 42 earlier commanded boresights
and requires at least one later command to change.
