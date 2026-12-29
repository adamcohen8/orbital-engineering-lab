# Held-out optical recovery exercise

`sim.estimation.optical_recovery_exercise` provides a portable X4 optical
recovery exercise around OEL's angles-only IOD owner.  It separates a frozen
fit arc from future direction observations, retains every fit-eligible
candidate, compares their future sky predictions, and reports a local
linearized uncertainty region.

Run the public example with:

```bash
python examples/tracking_od/optical_recovery_exercise.py /tmp/oel-optical
```

The fixture contains an encounter-like sparse arc and a different observer
network.  The direction generator uses a bounded two-body reference and an
independent scalar RA/Dec conversion.  The fit invokes
`run_angles_only_iod`, whose candidates are ranked from fit rows and physical
checks only.  Held-out rows are scored after the fit and are not assimilated.

For each retained candidate the result records fit and holdout angular RMS
and future RA/Dec predictions. A full-rank whitened and scaled fit design
also yields a finite-difference information covariance and a 95 percent
local RA/Dec ellipse. A rank-deficient design yields
`covariance_status=rank_deficient_fit`, a null covariance and no ellipses.
Pairwise candidate separation is reported by
held-out epoch.  Half the largest retained separation is a field-radius lower
bound only.  It does not establish that a finite field encloses the complete
nonlinear admissible set, and a local covariance is not a validated enclosure.

Juice, TESS, and Orion are represented as historical regression labels in the
exercise-set output.  Their observations are not bundled, and the fresh
synthetic cases must not be described as real mission recovery or operational
accuracy evidence.  A real held-out observation claim remains blocked until a
redistributable arc, observer metadata, timing and an independent check are
admitted and frozen.

For a blind forecast, use `assess_optical_recovery` or supply the fit
observations alone to `run_angles_only_iod(..., fit_only=True)`. This option
excludes all future rows during seed ranking, refinement and branch selection.
Score the archived hypotheses against separate measurements afterward.
The legacy two-part IOD report uses both partitions to rank candidates.
Its validation partition cannot also serve as an independent forecast test.
