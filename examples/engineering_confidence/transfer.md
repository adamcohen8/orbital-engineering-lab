# Model applicability and transfer studies

Milestone F exercises the same frozen trial ledger, margins and replay checks
in three more settings. These examples report descriptive
outcomes on selected simulations. They establish neither hardware performance
nor a probability of mission success.

## Reproduce the studies

Run from the source root with the analysis dependencies and native backends
available. Use a fresh directory for each run. The flight study reserves up
to 2 GiB each for storage and memory in the numerical audit. The rendezvous
campaign retains eight full review stores.

```bash
python -m examples.engineering_confidence.transfer run flight outputs/f-flight
python -m examples.engineering_confidence.transfer run od outputs/f-od
python -m examples.engineering_confidence.transfer run rendezvous outputs/f-rpo
python -m examples.engineering_confidence.transfer verify flight outputs/f-flight
python -m examples.engineering_confidence.transfer verify od outputs/f-od
python -m examples.engineering_confidence.transfer verify rendezvous outputs/f-rpo
python -m pytest -q sim/tests/test_confidence_applicability.py sim/tests/test_confidence_transfer.py
```

The runner writes `plan.json` before executing, retains compressed solver
outputs or campaign receipts, and produces `assessment.json`. Flight also
writes `audit.json` and `fuel_ranking.json`. Verify regenerates the plan from the current inputs and
implementation, checks the retained assessment and rebuilds it from the raw
evidence without rerunning the simulation. Keep the same checkout and paths.
A successful replay can reproduce a failed requirement or blocked audit.
Record the plan and assessment digests separately for archival use.

## What qualifies a result?

Use the optional `applicability` argument of `sim.analysis.confidence.make_plan`.
The [declaration helpers](transfer_contracts.py) and
[controls](../../sim/tests/test_confidence_applicability.py) show the complete
`oel.confidence.applicability.v1` mapping. Each configuration hash identifies
model owners, components, version, fidelity, assumptions, variable roles,
frames, units, inclusive intervals, optional same-unit and same-frame
`less_equal` pairs, affected metrics and reference IDs. These declarations
express the examples' study limits. They confer no new physical validity on
the simulator.

* `preflight` checks the configuration, declared inputs and dependency graph.
  A known excursion is retained even if later samples fall inside the limits.
* At collection, supply `model_histories` keyed by declaration with the
  observed scope and ordered solver samples. Each sample has `time_s` and
  every declared variable. Use the actual terminal time for an event-ended
  window. Keep solver substeps or authoritative peak events that would be
  lost at output cadence. A maximum gap can detect insufficient sampling.
  It cannot establish continuous behavior between observations.
* The evaluator retains extrema and times, the first excursion and uncovered
  intervals. Missing histories or undocumented bounds yield unknown coverage.
  Scope mismatches, duplicate epochs and gaps make coverage unsupported.
  A recorded excursion with complete coverage is extrapolated.
* Each requirement asks for domain coverage alone or a particular comparison
  method. References bind a specific scope and metric to a source digest,
  tested intervals, units, tolerance, residual, disposition and validity dates.
  Only accepted, in-tolerance evidence active on the plan date can qualify.
  A newer record for the same scope, method and metric can explicitly retire
  an older one, even if the replacement fails. The reference author is
  responsible for the provenance and interpretation of the cited comparison.
* Dependencies run from derived metrics to their inputs. A blocked result
  retains its exploratory margin but contributes no eligible observation to
  a comparison, percentile or success count. Independent metrics remain
  available. Numerical convergence cannot supply a missing validation method.

## Three bounded experiments

**Atmospheric flight.** Compare the same illustrative 211 kg vehicle and
0.3° target in direct, aero and hybrid modes at screen and full fidelity.
Use a 0.01° plane error ceiling, require exit for atmospheric modes, verify
one revolution within 500 ± 1 km, require owner feasibility and check 2000 K
and 30 kg study ceilings. Screening omits recovery and temperature credit.
Full aero exits and recovers but misses the plane target. Direct and hybrid
also run with a +0.05 m/s initial speed perturbation. These two holdouts
never enter the nominal fuel ranking.

Both eligible full nominal designs pass the step audit. The same coupled
solver gives the following simulated fuel consumption in kg.

| Design | Base | Half step | Quarter step |
|---|---:|---:|---:|
| Direct | 2.66838 | 2.66828 | 2.66811 |
| Hybrid | 23.16852 | 23.15701 | 23.15649 |

Direct uses less fuel. The closest values across the two ranges differ by
20.48812 kg. Replay requires both baseline values to match the trial ledger,
each adjacent change to stay within 0.05 kg, and the ranges to remain
separated after allowing 0.05 kg on each side. The audit also checks plane
error, event times and decisions. Six solver calls add zero trials.

This ordering applies only to these designs and tested steps. At twice the
base step the direct case used 4.286 kg, a 1.6174 kg discrepancy driven by
attitude control propellant. The hybrid case failed recovery. The regression
suite retains the coarse direct case as a blocked result.

The independent tests use retained ECI positions and velocities for
inclination, altitude, swept angle and exit, and check propellant against
mass loss and thermal peaks against individual nodes.

**Orbit determination.** Reuse the harness's seeded synthetic two-body
case and 2 m fit and 10 m prediction RMS limits. Six samples through 300 s
are in the fit. The next five are held out. The unchanged case reproduces
the synthetic baseline at 1.769777 m fit and 2.029699 m prediction RMS.
Only that configuration links to those synthetic truth comparisons.
A separate +0.00001 km/s ECI X velocity bias fails fit. Extending the unbiased
case to 5400 s gives 85 holdout epochs and 18.414 m prediction RMS despite
the same passing fit. Tests recompute RMS and change only held-out
measurements to check the fit is unchanged.

**Rendezvous.** Two distinct initial-state draws use public along-track
dispersions with seed 2501. Each draw is shared by four options. Add 5 m
and 0.05 m/s per-axis sensor noise, a 60 s translation response time,
both or neither. The noise stream uses the same sensor seed 2501.
At 900 s, test a 3 km range and 3 m/s rotating RIC speed waypoint.
Eight of eight simulated cases pass. This is a regression example with
illustrative thresholds and two matched draws. It makes no
docking or reliability claim. Three paired checks ask whether mean terminal
range increased over initial uncertainty alone. A missing counterpart
leaves the corresponding comparison inconclusive.

The [review queries](rendezvous_transfer.py) select chaser versus target
from `relative_state`, the two terminal ECI rows from `object_state`,
relative sensor packets from `fsw_input_events` and the translation device
from `actuator_realization`. The independent tests reconstruct the rotating
velocity including the frame rate, compare the first measurement and
command across matched options, and check the first realized force against
the time constant. Repeated observations never create additional trials.
