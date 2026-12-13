# Decision reversal studies

The reversal workflow compares two named designs at the same physical point.
It classifies only evaluated points and retains unresolved pairs, practical
ties, failed requirements, holdouts and unobserved interiors.

## Atmospheric flight

`reversals.py` supplies an atmospheric example backed by
`sim.analysis.aero_mission.run_case`. It scans vehicle mass and target plane
change in a bounded two-dimensional slice for direct and hybrid modes and
compares fuel after applying the same plane-error limit. Each matched case is
also rerun at base, half and quarter integration-step scales. Adjacent fuel
values must stay within the declared 0.05 kg numerical tolerance and retain
the same feasibility decision before a preference is reported.

```bash
python -m examples.engineering_confidence.reversals outputs/reversal-flight
```

The result describes the tested vehicle, mass/target-angle samples, numerical
levels and full solver fidelity. A preferred mode at sampled points does not
prove an unsampled interior or a global optimum. A failed recovery, missing
metric or numerical disagreement is
`unresolved`, never a cheap win for the other mode.

## Imaging policy

`imaging_plan()` accepts records from a completed scheduled-resources study.
`retained_imaging_runner()` binds those records by alternative and deadline,
preserving byte units and source configuration identities. It is suitable for
comparing a nominal schedule with a power-saving policy after the producer
run has been independently verified. Missing or incompatible records remain
unresolved.

## Interpretation

| Classification | Meaning |
| --- | --- |
| `a_preferred`, `b_preferred` | Both alternatives pass and the objective difference exceeds the practical tie |
| `equivalent` | Both pass and the objective difference is within the declared tie |
| `a_only_feasible`, `b_only_feasible` | Exactly one alternative passes all requirements |
| `neither_feasible` | Both alternatives were evaluated and both failed requirements |
| `unresolved` | A required metric, execution, applicability or pair is unavailable |

The report includes cell bounds, refinement stops, tested witnesses and
coverage limits. Verification replays the recorded evidence without invoking
the simulation runner.
