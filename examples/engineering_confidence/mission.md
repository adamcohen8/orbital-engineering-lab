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

## Circular delivery with energy and perigee guidance

Can this stack deliver a payload into a viable orbit and meet the same
900 s recovery requirements? Use a fresh directory for each experiment
and reserve 5 GiB per grid. Run and verify from the same source revision
with the same native modules. The plans include source digests.

```bash
python -m examples.engineering_confidence.launch_resolution run outputs/g5/guided
python -m examples.engineering_confidence.launch_resolution verify outputs/g5/guided
```

The default run changes only the base guidance law in the circular study
below. The [controller](launch_guidance.py) requests full thrust through
burnout. The existing dynamic pressure limiter still runs at each step.
The pitch program comes from nominal OEL development flights fitted for
radius, radial speed and semimajor axis, with less weight on along-track
error. The spatial direction uses the current state. The time program
uses the midpoint of the upcoming command interval.

| Seconds since liftoff | 8 | 70 | 140 | 220 | 340 | 465 |
|---|---:|---:|---:|---:|---:|---:|
| Pitch from vertical (degrees) | 0 | 35.86 | 47.89 | 67.95 | 88.73 | 98.61 |

Interpolate linearly and hold the endpoints. The horizontal direction
starts east and follows the horizontal component of inertial velocity
after 220 s. The vehicle points prograde during coast.

At the first guidance releases at or after 450 and 460 s of flight, the
controller copies the current simulation state and tries nine upper-stage
pitch offsets. It starts with the current offset and tests both directions
at successively smaller increments of 2°, 0.5°, 0.125° and 0.03125°.
Each prediction uses OEL's rocket step, the actual remaining propellant,
the launch integration and guidance clocks, a nominal 5 s insertion dwell
after burnout and the body-frame separation impulse. The prediction assumes
immediate insertion eligibility at burnout and no pressure limiting during
this high-altitude segment. The simulator independently checks eligibility,
dwell and deployment. Only the actual payload state counts for assessment.

First minimize any shortfall below 300 km perigee. Break ties by minimizing
the sum of squared errors in predicted payload specific orbital energy
and perigee altitude. The targets are `−μ / (2 × (R_Earth + 350 km))` and
350 km. Dividing the errors by 0.01 km²/s² and 1 km sets their relative
weight for steering. All five acceptance tests remain unchanged. Energy
and perigee alone cannot specify where the payload is along the orbit.

All 33 guided flights deployed above the 300 km perigee floor. Payload
perigees spanned 344.35 to 350.05 km. Every flight reduced the absolute
energy error relative to its open-loop counterpart. The largest absolute
error fell from 0.25613 to 0.02459 km²/s² across the grid.

All 42 assessments still failed both range and speed at 900 s. The
payload arrived 72.39 to 78.08 km ahead of the desired point along
track. The table uses 0.0625 s propagation and guidance, a 1 s recovery
step and a 0.02 m/s² acceleration limit. Energy error is actual minus
target. Terminal range measures distance to the reference satellite.

| Thrust scale | Perigee (km) | Energy error (km²/s²) | Along-track error (km) | Terminal range (km) | Terminal speed (m/s) |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 349.88 | +0.00817 | +76.90 | 70.21 | 15.37 |
| 1.00075 | 348.26 | -0.00145 | +77.99 | 68.41 | 18.26 |
| 1.000875 | 347.67 | -0.00238 | +78.08 | 68.09 | 18.61 |

### Separate launch timing experiment

After observing the immediate-launch along-track error, we tested a
10 s pad hold. The target continues along the same trajectory and the
launch site rotates with Earth. The epoch, reference state, delivery
offset, scoring rules and recovery settings stay fixed. Guidance time
starts at liftoff. The 600 s launch simulation includes the hold.

```bash
python -m examples.engineering_confidence.launch_resolution run outputs/g5/held --hold-10s
python -m examples.engineering_confidence.launch_resolution verify outputs/g5/held --hold-10s
```

All 42 delayed assessments passed. Across the grid, terminal range
reached at most 2.245 km, speed reached 1.860 m/s and fuel use reached
0.940 kg. At nominal thrust with both launch clocks at 0.0625 s, the
hold reduced the along-track error from 76.90 to 4.25 km at separation.
Payload perigee remained 349.88 km to two decimal places.

Treat these results as a separate development comparison. The delay was
chosen using observed delivery error. A successful delayed case cannot
qualify immediate launch or establish a thrust tolerance.

### Planning a target-relative launch

For the same epoch, circular reference, vehicle and five requirements, can
we schedule a recoverable flight before observing the sensor stream?
Use an empty destination with 24 GiB budgeted for the retained reviews.
The worker count controls independent launches. Each linked recovery
reuses its own launch's simultaneous separation states.

```bash
python -m examples.engineering_confidence.launch_window run outputs/g5/window --workers 4
python -m examples.engineering_confidence.launch_window verify outputs/g5/window --workers 4
```

The [planner](launch_window.py) ranks OEL predictions at nominal thrust
by the absolute along-track error to the point 2 km behind the moving
satellite at separation. The earliest delay wins ties. Terminal recovery
metrics do not enter the ranking. The 2 s guidance clock starts at liftoff.
The orbit propagation steps are initially 0.0625 s for launch and 1 s for
recovery. Recovery keeps 1 s control, 5 s sensing and 0.02 m/s² authority.

The immediate control missed by +76.594 km along track. Its terminal
range and speed were 69.003 km and 16.730 m/s. Of 33 scheduled delays
from 8.5 through 12.5 s at 0.125 s spacing, **10.5 s** minimized the
absolute phase error. Separation came at 480.75 s with a +0.308 km
along-track error and 350.026 km perigee. At 900 s after separation,
the range was 1.165 km, speed 1.247 m/s and fuel used 0.4045 kg.
A 10.25 s delay gave lower terminal speed but a +2.124 km phase error.
These objectives select different times.

The plan pins the implementation, native orbit module, reference, gate
definitions and sampling rules. Each stage saves its exact cases before
execution and binds them to the preceding result. Replay regenerates
the schedule, checks the raw reviews and reconstructs the verdicts.
Use the original path, source and native build for verification.

#### Sampled boundaries

At nominal thrust, all seven scheduled delays between 9.875 and 10.625 s
passed. At the selected delay we varied the rocket thrust scale from 0.988
through 1.012 in 0.001 increments, then divided each nearest pass/fail gap
into eight equal intervals. Each pair below holds the other variable fixed.
The values are sampled witnesses at the original propagation steps and
sensor seed 2501. The grid cannot establish continuity between samples.

| Direction | Last pass | First failure | Limiting measurement at failure |
|---|---:|---:|---:|
| Earlier release | 9.875 s | 9.750 s | 2.168 m/s |
| Later release | 10.625 s | 10.750 s | 2.154 m/s |
| Less thrust | 0.995375 | 0.995250 | 2.090 m/s |
| More thrust | 1.001750 | 1.001875 | 4.285 km |

For the schedule and the nearest samples around each transition,
we halved the launch step twice from 0.125 s to 0.03125 s with a
1 s recovery step. Reusing each finest launch, we halved the recovery
step twice to 0.25 s. A stable result requires all five verdicts to agree
and each adjacent change to stay within 0.25 s for separation, 1 km for
perigee, 0.3 km for range, 0.15 m/s for speed and 0.1 kg for propellant.
These numerical checks are separate from the mission gates.

Thirteen of 16 points met both stability tests. The two timing edges
and the lower thrust edge held. At 0.995375 the smallest speed margin
was 0.030 m/s. At **1.001750** the three ranges were 3.870, 3.938 and
4.173 km. Refining launch propagation changed the verdict. Both
1.001875 and 1.002000 failed throughout but exceeded the numerical
difference limits. Across all 16 points, neither recovery halving
changed range, speed or fuel use by more than 6 × 10⁻¹¹ in their
respective units.

#### Independent cases and upper-edge follow-up

At 0.0625 s launch propagation we reserved 21 fresh sensor streams
(71101–71121) for the predeclared confirmation rules. All 17 predicted
passes and four predicted failures matched. The 13 interior cases
included eight joint changes at ±0.0625 and ±0.1875 s crossed with
±0.03125% thrust. Their worst range was 2.202 km, speed 1.922 m/s
and fuel use 0.793 kg. The other eight tests probed inside and outside
each sampled boundary. These cases use the same simulator. They test
predictions on new inputs and give no estimate of real-world reliability.

After the observed reversal we ran a separate [upper-edge study](launch_upper.py).
It keeps the 10.5 s schedule and 1 s recovery propagation. Each thrust
scale uses a fresh sensor seed held fixed across three launch steps.
Budget another 10 GiB for this check.

```bash
python -m examples.engineering_confidence.launch_upper run outputs/g5/upper --workers 4
python -m examples.engineering_confidence.launch_upper verify outputs/g5/upper --workers 4
```

At the fixed schedule the fine-grid high-thrust transition lies between
**1.001625** and **1.0016875** in these samples. Each row pairs one
sensor stream across the three steps. The table reports distance to
the satellite at 900 s in km.

| Thrust scale | 0.03125 s | 0.015625 s | 0.0078125 s | Five-gate decision |
|---|---:|---:|---:|---|
| 1.0015625 | 3.560 | 3.661 | 3.669 | Pass throughout |
| 1.0016250 | 3.710 | 3.762 | 3.871 | Pass throughout |
| 1.0016875 | 4.059 | 4.077 | 4.086 | Fail throughout |
| 1.0017500 | 4.175 | 4.193 | 4.319 | Fail throughout |
| 1.0018125 | 4.355 | 4.556 | 4.567 | Fail throughout |
| 1.0018750 | 5.102 | 5.126 | 5.138 | Fail throughout |
| 1.0019375 | 5.426 | 5.452 | 5.628 | Fail throughout |

Across all seven settings, every decision was stable under both halvings.
The smallest range margin at 1.001625 was 129 m. The smallest excess
at 1.0016875 was 59 m. These margins apply to the tested grids.
The study gives no formal integration error bound.

The earlier confirmation pass at 1.0016875 used a coarser launch
step and a different sensor seed. The fixed-seed reversal at 1.001750
already shows why a coarse pass alone is insufficient.

**Conclusion.** The scheduled flight meets the five criteria for this
deterministic design. Retain 10.5 s as the phase-targeted schedule.
Treat the two one-variable sweeps as sampled limits. Combining their
extremes into a rectangular tolerance would require additional trials.
The immediate-launch failure stands.

## Open-loop control with the same circular reference

Use this study to separate pitch sampling from propagation. The earlier
474 s design below remains available for regression comparisons. Run
from the activated checkout with a fresh directory and 5 GiB available.

```bash
python -m examples.engineering_confidence.launch_resolution run outputs/g5/circular --open-loop
python -m examples.engineering_confidence.launch_resolution verify outputs/g5/circular --open-loop
```

The target begins in a 350 km circular orbit at JD UTC 2460310.75.
Inclination 28.33° and RAAN 20.82° place it near the original launch
plane. Its argument of latitude is 71° at scenario start. These elements fix
the target independently of the launch result. The passive satellite
propagates with launch-phase drag enabled. The desired delivery point
stays 2 km behind it in rectangular RIC at actual separation.

**Acceptance requires a payload perigee of at least 300 km** in addition
to deployment and the range, speed and fuel requirements below. This
illustrative floor allows 50 km below the design altitude. The study
checks the instantaneous orbit of the payload after its 1 m/s release
impulse against the exported ECI state. The rocket's release logic is
unchanged. Recovery after a failed insertion is diagnostic only.

The first guidance modifier holds the pitch law's output. For example,
with a 0.25 s simulator step this samples pitch every eight steps.

```yaml
guidance_modifiers:
  - kind: python
    module: sim.rocket.guidance
    class_name: SampledGuidance
    params: {period_s: 2.0}
```

Place it before the existing pressure limiter. Its period must be a
positive integer multiple of the propagation step. Use one hold per
rocket. Timing starts at launch and each held command takes effect over
the following intervals. Outer modifiers, force evaluation, staging and
insertion checks still use the propagation step. This study checks actual
attitude changes against the expected schedule using its continuously
changing pitch law and ideal attitude model. Constant or dynamic attitude
programs would require different checks.

At each of three thrust scales, the study varies the propagation step
from 2 to 0.0625 s with pitch fixed at 2 s, then varies the pitch period
over the same six values at 0.0625 s propagation. The shared case runs
once. This gives 33 launches. Nine additional recoveries vary the recovery
substep or acceleration limit on the three shared deliveries. The 42 rows
in `results.json` share sensor seed 2501 and add no independent trials.

All 33 open-loop launches deployed a payload. All failed the perigee floor. The
passive target's perigee was about 349.997 km at release. The table shows
payload perigee at 0.0625 s propagation and terminal range with both clocks
at 0.0625 s, a 1 s recovery substep and the 0.02 m/s² acceleration limit.

| Thrust scale | Perigee at 2 s pitch (km) | Perigee at 0.0625 s pitch (km) | Terminal range (km) |
|---:|---:|---:|---:|
| 1.0 | −20.51 | 46.27 | 273.77 |
| 1.00075 | −28.93 | 38.07 | 283.06 |
| 1.000875 | −31.57 | 35.47 | 286.16 |

A negative perigee places the instantaneous ellipse inside the Earth
reference sphere at its low point. The short two-body recovery cannot
establish survival. At nominal thrust and fixed 0.0625 s propagation,
all six pitch periods gave the same 470.1875 s release time. The insertion
velocity error changed from 296.49 to 246.95 m/s across those periods.
The original pitch program cannot support a thrust tolerance claim on
this grid. The guided study above checks insertion and recovery separately.

## Original delivery and recovery regression

The launch uses the existing illustrative two-stage scenario. The stack
carries an 18,000 kg payload allowance, of which the modeled spacecraft
accounts for 188 kg including 8 kg of fuel. Remaining mass is outside the
downstream study. Launch attitude uses the example's idealized guidance.
A fixed passive reference satellite starts at liftoff. Its initial state
comes from integrating a design state backwards with OEL's two-body RK4
propagator. That state is 2 km ahead of a nominal development separation
at 474 s. Every launch propagates the same reference and scores delivery
against a point 2 km behind it in rectangular RIC at actual separation.

The paired designs below use a 2 s launch step. They share the complete launch, including the realized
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
| 1.000 | 0.0031 | 0.008 | Pass | Pass |
| 0.999 | 1.502 | 8.030 | Pass | Pass |
| 1.001 | 1.493 | 8.026 | Fail | Pass |
| 1.003 | 4.473 | 24.058 | Fail | Fail |

Two nearly equal insertion error magnitudes gave different baseline
decisions. Increasing the acceleration limit reduced mean terminal range
by 2.368 km and mean terminal speed by 4.003 m/s across the four pairs.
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
At 1.00075 the terminal range was 3.328 km and speed 1.922 m/s. At 1.000875
both limits failed at 4.125 km and 2.171 m/s. Reserved cases at 1.0001
and 1.00095 passed and failed respectively. They did not guide refinement.
**The numerical audit reopened this bracket.** The recovery simulator
and measurements used a 5 s interval. Flight software ran every second,
splitting propagation at each command boundary. Lowering the maximum orbit
substep from 5 s to 2.5 s left the 1 s actuation intervals and both outcomes
unchanged. This comparison cannot establish recovery integration convergence.
Halving the launch step from 2 s to 1 s moved separation from
472 s to 470 s at the lower witness. Terminal range increased to 11.375 km
and speed to 14.972 m/s. The upper witness also failed, at 12.318 km
and 16.671 m/s. Changing both settings preserved both failures. These are
repeated evaluations of two inputs. They add no independent trials.
The nominal bracket cannot support a launch tolerance claim. These results
use the corrected steering law, which applies the commanded attitude once.
Earlier results used a different nominal separation at 472 s.

### What changes at finer steps?

Use a fresh directory with 2 GiB available for the extended audit. Its
`refinement.json` holds 24 evaluations from 18 launches. The original
eight-case plot uses the separate `resolution.json` above.

```bash
python -m examples.engineering_confidence.mission_audit run outputs/g5/refined --refine
python -m examples.engineering_confidence.mission_audit verify outputs/g5/refined --refine
```

The reference stays fixed to the original 474 s design. The nominal
thrust control tests whether sensitivity also occurs away from the two
boundary cases. It does. Here each cell shows terminal range in km and
rotating RIC speed in m/s at 900 s, with a 1 s recovery substep limit
and a 0.02 m/s² acceleration limit. Only the first two cells of the
2 s row meet the 4 km and 2 m/s limits.

| Launch step (s) | Nominal 1.0 | 1.00075 | 1.000875 |
|---:|---:|---:|---:|
| 2 | 1.114 / 1.128 | 3.328 / 1.922 | 4.125 / 2.171 |
| 1 | 7.312 / 6.949 | 11.375 / 14.972 | 12.318 / 16.671 |
| 0.5 | 12.812 / 10.069 | 11.138 / 11.376 | 11.139 / 11.917 |
| 0.25 | 18.046 / 10.892 | 14.568 / 12.688 | 14.201 / 13.008 |
| 0.125 | 20.957 / 11.407 | 16.130 / 15.211 | 15.809 / 15.665 |
| 0.0625 | 21.523 / 12.509 | 17.179 / 15.491 | 16.625 / 17.099 |

At 1.00075, both the 1 s and 0.5 s launches recorded stage changes at
141 s and 465 s and deployment at 470 s. Their insertion velocity errors
were 7.60 and 14.87 m/s. The launch step changes when OEL samples
guidance and forces, advances stages and checks the 5 s insertion hold.
Matching event times alone cannot resolve the discrepancy. Even the last
halving moved terminal range by 1.05 km for this case. The failure
decision persists across the finer steps, while the miss distance remains
sensitive to the step.

Reusing each finest launch, the recovery substep limits of 1, 0.5 and
0.25 s produced 900, 1,800 and 3,600 actuator intervals respectively.
All had 901 controller calls and 181 measurements. Within each group
the spreads in terminal range, speed and fuel were each below 1e-9 in
km, m/s and kg respectively. This check isolates recovery integration
for these three deployments. It adds no independent trials.

**Orbit limitation.** The reference has an initial osculating perigee
altitude of 8.6 km. At the finest step the three payload perigees at
deployment span 35.5–46.3 km. The launch event checks altitude and
eccentricity for a short hold. It has no minimum perigee requirement.
The two-body recovery omits drag. Use this example for short-horizon
handoff and sensitivity checks only. It cannot demonstrate sustained
orbital insertion or establish an allowable thrust dispersion.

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
