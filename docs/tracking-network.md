# Geometry-aware tracking-network design

`sim.analysis.tracking_network` is the v1.6.0 analysis owner for the question
“which additional observation is worth paying for?” It consumes a forecast
geometry history and produces inspectable candidate passes, feasibility
decisions, a first-order covariance screen, and a deterministic search record.
It does not replace OEL's tracking-OD estimators or claim operational accuracy.

## Candidate passes from OEL geometry

`generate_candidate_passes` accepts sampled ECI spacecraft states and OEL
`TrackingStation` values (or equivalent station mappings). It uses the OEL
WGS84 geodesy and ENU owners, plus either a caller-supplied OEL `FrameContext`
or a declared simple Earth-rotation angle/rate, to turn contiguous visible
samples into passes. Each pass records station, interval, cadence, cost,
sensor quality, forecast issue time, representative line-of-sight partials,
elevation/range statistics, and a geometry-source tag.

The generated sensor choices are explicit: `range` contributes a position
partial, `range_rate` contributes a velocity partial, and `range/range-rate`
contributes both. Unsupported sensor names are rejected instead of silently
adding range information. A higher-fidelity frame or access history may supply
its own `TrackingPass` values and geometry matrix. Do not silently mix an access
forecast with later observations: retain the forecast digest and issue time
with the schedule packet.

```python
import numpy as np
from sim.analysis.tracking_network import generate_candidate_passes

times = np.arange(0.0, 86400.0, 30.0)
states = np.repeat([[7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]], len(times), axis=0)
passes = generate_candidate_passes(
    times,
    states,
    [{"station_id": "A", "latitude_deg": 0.0,
      "longitude_deg": 0.0, "altitude_km": 0.0}],
    minimum_elevation_deg=10.0,
    sensor="range/range-rate",
    forecast_issue_s=0.0,
)
```

## Exact and budgeted selection

`NetworkConstraints` declares the horizon, decision time, station-minute
budget, minimum duration/cadence, simultaneous-use and setup constraints,
outages, prior covariance, forecast transition, station-bias covariance, and
the position requirement. `enumerate_feasible_schedules` checks every subset
through the public 18-opportunity bound. `search_tracking_network` uses the
same evaluator for that exact path. Larger inventories use a deterministic
budgeted path with a feasible greedy incumbent, a declared evaluation cap,
explored scope, and an explicit `search_exhausted` stop reason when the full
power set was not inspected.

```python
from sim.analysis.tracking_network import NetworkConstraints, search_tracking_network

constraints = NetworkConstraints(
    horizon_start_s=0.0,
    horizon_end_s=86400.0,
    decision_time_s=0.0,
    station_minutes_budget=30.0,
    minimum_pass_duration_s=120.0,
    maximum_simultaneous_passes=1,
    position_requirement_km=0.25,
    prior_covariance=tuple(tuple(float(i == j) for j in range(6)) for i in range(6)),
)
result = search_tracking_network(passes, constraints, max_evaluations=10000,
                                 retain_all_feasible=True)
print(result.status, result.selected_schedule.schedule_ids)
print(result.stop_reason, result.explored_scope)
```

The returned `ScheduleEvaluation` keeps no-tracking, infeasible, and
non-qualifying schedules visible. `compare_network_strategies` supplies the
required no-tracking, all-feasible, uniform-cadence, lowest-cost, and
geometry-aware baselines. `marginal_values` recomputes each candidate's gain
conditional on a declared existing schedule; it does not assume marginal
values are independent.

The screen forms `P⁻¹ + HᵀR⁻¹H`, with optional station-bias covariance added to
`R`, then propagates the posterior with the declared forecast matrix. The
reported position value is three sigma from the largest position covariance
eigenvalue. Correlated station bias and weak directions can therefore reduce
the apparent value of redundant passes. This remains a screening quantity,
not a nonlinear estimator result.

## Nonlinear paired confirmation and stress

Pass a caller-owned OEL nonlinear estimator to `paired_confirmation`:

```python
from sim.analysis.tracking_network import paired_confirmation, stress_scenarios

def evaluate(schedule_ids, seed, stress):
    # Generate and fit the same OEL truth/noise draw for every schedule.
    # Apply stress["kind"] in the actual geometry/estimator path.
    return {
        "status": "passed",
        "actual_error_km": 0.1,
        "predicted_3sigma_km": 0.2,
        "qualifies": True,
    }

confirmation = paired_confirmation(
    {"selected": result.selected_schedule, "baseline": ()},
    passes,
    evaluator=evaluate,
    seeds=(1001, 1002, 1003),
    stress=stress_scenarios(),
    frozen_design="selected",
    fresh_confirmation=True,
)
```

The same seed is supplied to every design for each stress case, and the
confirmation seed set must be independent of the screening set in the caller's
study protocol. The canonical stress labels are nominal, missed pass, station
removal, clock degradation, maneuver, and model error. The module does not
invent a maneuver, clock, or estimator: the evaluator must apply the actual
OEL model and return `completed`, `passed`, `failed`, or an explicit unresolved
status. Rows retain realized error beside predicted uncertainty, and a design
that fails confirmation remains in the packet.

## Reproducible local example

Run the public-safe worked example from the repository root:

```bash
source .venv/bin/activate
python examples/tracking_od/tracking_network_design.py
```

It prints the exact small-network optimum, the strategy comparison, a
budget-exhausted larger search, conditional marginal values, and a paired
confirmation table. It uses synthetic states/noise only; no operational
station schedule or accuracy claim is implied.

## Evidence boundary

This owner verifies schedule feasibility and covariance-screen bookkeeping. It
does not establish an empirical 24-hour orbit-knowledge requirement, estimate
station coordinates or clock parameters, model light time/media, or prove
global optimality for a budgeted search. Such conclusions require a frozen OEL
OD protocol, independent truth/measurements, nonlinear estimation, and fresh
confirmation draws. Keep the geometry forecast, candidate digest, estimator
configuration, paired seeds, stress assumptions, and realized validation rows
with the study evidence.

The range-only example freezes twelve candidate slots using a nominal
Earth trajectory and an explicit elevation mask. Each selected slot buys one
measurement at the start and costs one station-minute, including overhead.
The observation partials and the 301 s forecast use ONP transitions. A
separate realization perturbs the true initial conditions and injects
measurement noise. Each nonlinear batch fit starts at the nominal estimate
and receives only the selected ranges. The reference propagates independently
to the forecast epoch. The three-sigma screen uses the largest principal
position standard deviation at that epoch.

The example removes successive trailing slots, then drops one scheduled
slot and freezes a replacement. Three fresh draws compare the redesign with
the surviving schedule. A failure or unresolved draw prevents a preferred
designation. This is a short synthetic comparison. The sample size cannot
establish population coverage or a 24-hour outage limit.
