# End-to-end mission confidence

Which insertion errors can this modeled spacecraft recover from with its
allocated propellant? A second investigation asks whether a satellite can
accumulate enough ground-station access after a coast. Both use the same
[phase handoff](../../sim/execution/confidence_phases.py) and
[assessment workflow](assessment.md).

These are deterministic development studies with illustrative thresholds
chosen after pilot runs. They support comparisons within the tested designs.
They provide no launch-provider accuracy estimate, docking result, hardware
qualification or probability of mission success.

## Run and verify

Use the activated local environment with the analysis dependencies
and native backends, from the repository root. Reserve at least 1 GiB for
the three studies and use fresh run directories. Each command freezes its
plan before simulation. Each generated scenario goes through safe validation
and ordinary validation before execution.

```bash
python -m examples.engineering_confidence.mission run recovery outputs/g5/recovery
python -m examples.engineering_confidence.mission run boundary outputs/g5/boundary
python -m examples.engineering_confidence.mission run contact outputs/g5/contact

python -m examples.engineering_confidence.mission verify recovery outputs/g5/recovery
python -m examples.engineering_confidence.mission verify boundary outputs/g5/boundary
python -m examples.engineering_confidence.mission verify contact outputs/g5/contact
python -m examples.engineering_confidence.mission_audit run outputs/g5/resolution
python -m examples.engineering_confidence.mission_audit verify outputs/g5/resolution
python -m pytest -q sim/tests/test_confidence_mission.py
```

Read each `report/assessment.md`. The portable G bundle also includes
the plan, compact ledger with selected observations, and machine-readable
assessment. Its verification recomputes findings from the ledger. Retain
the original run tree and checkout for the stronger `verify` commands.
They reopen the review stores, check configuration and source identities,
reconstruct the linked trials, and compare both ledgers and the reports
without invoking the solver. Keep the original paths for raw replay.

## Delivery and recovery

The launch uses the existing illustrative two-stage scenario. The stack
carries an 18,000 kg payload allowance, of which the modeled spacecraft
accounts for 188 kg including 8 kg of fuel. Remaining mass is outside the
downstream study. Launch attitude uses the example's idealized guidance.
A fixed passive reference satellite starts at liftoff. Its initial state
comes from integrating a design state backwards with OEL's two-body RK4
propagator. That state is 2 km ahead of a nominal development separation
at 472 s. Every launch propagates the same reference and scores delivery
against a point 2 km behind it in rectangular RIC at actual separation.

The paired designs share the complete launch, including the realized
separation time and velocity. The study selects simultaneous payload and
reference rows through the completed-run interchange adapter, checks
promotion eligibility and carries position, velocity, mass and UTC epoch
into the consumer. The first consumer samples must agree exactly. The
simulation restarts translation-only flight software and navigation.
It does not continue attitude, estimator memory, thermal or battery history.
The consumer uses two-body motion, the RIC hold controller, ideal wrench
actuation, 5 m and 0.05 m/s per-axis sensor noise and sensor seed 2501.

A pass requires deployment, range at most 4 km and rotating RIC speed at
most 2 m/s at 900 s after separation, and at most 1.75 kg used from the
8 kg onboard. The allocation is an assessment limit. Fuel use comes from
the change in recorded mass. The instantaneous insertion velocity residual
does not measure recovery cost.

| Thrust scale | Insertion position error (km) | Velocity error (m/s) | 0.02 m/s² limit | 0.04 m/s² limit |
|---:|---:|---:|---|---|
| 1.000 | 0.0013 | 0.004 | Pass | Pass |
| 0.999 | 1.483 | 7.978 | Pass | Pass |
| 1.001 | 1.472 | 7.972 | Fail | Pass |
| 1.003 | 4.413 | 23.899 | Fail | Fail |

Two nearly equal insertion error magnitudes gave different baseline
decisions. Increasing the acceleration limit reduced mean terminal range
by 2.360 km and mean terminal speed by 3.979 m/s across the four pairs.
Mean propellant use rose by 0.383 kg. The no-increase fuel check failed.
These means weight each chosen pair equally.

A separate launch stopped at 440 s before deployment. It fails the
deployment requirement and has no recovery phase. Its unavailable metrics
stay unavailable. The report includes it in nine listed outcomes and
excludes it from the four prespecified pairs. An explicitly unscored
delivery with a payload leaves recovery inconclusive. Solver errors retain
their planned trial identities. Inconsistent evidence blocks verification.

## Where the decision changed

The bounded study holds the lower acceleration limit and sensor stream fixed.
Five discovery cases bracketed a transition on the tested thrust-scale axis.
At 1.00075 the terminal range was 3.319 km and speed 1.887 m/s. At 1.000875
both limits failed at 4.112 km and 2.128 m/s. Reserved cases at 1.0001
and 1.00095 passed and failed respectively. They did not guide refinement.
**The numerical audit reopened this bracket.** Holding the controller
interval at 5 s, halving the recovery integration step alone preserved both
outcomes. Halving the launch step from 2 s to 1 s moved separation from
470 s to 469 s at the lower witness. Terminal range increased to 91.966 km
and speed to 105.87 m/s. The upper witness also failed, at 93.271 km
and 107.55 m/s. Joint refinement preserved both failures. These are
repeated evaluations of two inputs. They add no independent trials.
The nominal bracket cannot support a launch tolerance claim.

## Coast and contact

A passive satellite starts on a 7,000 km circular orbit at 45° inclination.
The two initial anomalies are 0° and 90°. After 600 s, the last state
starts six hours of access analysis with the Colorado Springs station,
10° elevation mask and 2,500 km range limit. Both phases include J2.
The study credits each complete 60 s interval with access at its left
endpoint. The final sample earns no additional time. The cases yielded
1,500 s and 1,080 s respectively against 1,200 s required. This measures
sampled geometric access only. Link performance and data delivery remain
outside the claim.

## Evidence and integration

The adapters query `run_metadata` for normalized inputs, `object_state`
for separation, continuity and terminal mass, `relative_state` for the
waypoint, `fsw_input_events` for measurements and `ground_access` for
contact samples. Exact SELECT statements live in
[the study adapters](mission_cases.py) and the shared handoff module.
The tests independently reconstruct terminal range and rotating speed
from the two inertial rows.

See [commissioning](commissioning.md) to continue the recovered state to
a ground station and distinguish geometry, link assumptions and delivery.
The [continuity contract](../../docs/mission-continuity.md) lists the
state that each supported adapter can restore and the limits of a reset.
