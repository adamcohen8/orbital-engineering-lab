# Engineering decisions and ORBINT studies

`sim.estimation.engineering_decisions` is the data-only integration boundary
between the ORBINT search products and ordinary engineering clients.  It
composes the maintained estimation owners; it does not implement another
propagator, estimator, controller, scheduler, or model service.  The optional
`sim.orbint.engineering_studies` owner exposes the same functions as versioned
routes for the ORBINT interface.

## Future observation opportunities

`plan_engineering_observation(issue, request, expected_sha256=...)` delegates
to `forecast_opportunities.propose_opportunities`.  The request pins the
forecast issue, objective, candidate passes, constraints, sensor quality,
shared covariance, budget, and seed.  The returned product retains:

- the selected candidate, if one clears the information floor;
- an explicit `no_observation` baseline;
- the earliest useful candidate and strongest alternative;
- a tie, no-useful, or no-feasible result when evidence does not support a
  stable ranking; and
- `future_values_used: false` and `no_scheduling: true`.

`assess_engineering_observation(...)` is the separate reveal boundary.  It
delegates to `realized_opportunities`, evaluates delivered values only, and
reports feasible alternatives whose values were not delivered as
`missing_counterfactual`.  It never changes the original proposal or sends a
tasking command.

The discrimination objective continues to use the predictive mixture and
held-out score separation described above.

The same route now accepts `state_accuracy` and `parameter_information`
requests without a competing-policy issue.  Both use an exact power-set
enumeration through the OEL tracking-network owner, with one explicit
`no_observation` row, common station-minute and count ceilings, feasibility
reasons, and deterministic schedule IDs.  State accuracy ranks the declared
forecasted position uncertainty. A null `position_requirement_km` in the
report means the request supplied no upper bound.  Parameter information passes each selected
schedule through the OEL physical-observability owner, reports data-only rank
and condition controls, and compares a declared prior/posterior covariance
reduction.  A rank-deficient or prior-dominated result remains in the table
and cannot be promoted to a recommendation.

## Spacecraft knowledge

`inspect_engineering_knowledge` opens one pinned F policy issue and projects a
single decision's simulated onboard record.  It returns the belief, update
status (`updated`, `propagated`, `held`, or `unavailable`), packet/state ages,
decision time, and source pin.  The policy's hidden generator, truth state,
future telemetry, and analyst smoothing are not returned.  The record is
explicitly marked as simulated policy knowledge, not authorized mission
telemetry.

`compare_navigation_histories` produces two independent groupings: visible
prediction digests and visible decision-trace digests.  Equivalent histories
remain grouped, but `intent_established` is always false.  A later telemetry
release belongs in a separately pinned child issue via
`study_unnecessary_maneuver`.

## Navigation and the unnecessary maneuver

`study_unnecessary_maneuver` runs the navigation cross on the frozen baseline
and optionally on an independently pinned child issue.  It preserves the
decision trace and distinguishes absent knowledge from held, propagated, or
updated knowledge.  A consistent maneuver may still be explained by policy,
navigation, reference, or environment alternatives; the product therefore
does not attribute intent or recover hidden onboard truth.

## The next observation

`study_next_observation` freezes the observation recommendation and no-observation
baseline first.  It can then consume one independently sealed observation
packet.  The post-reveal assessment is linked to the frozen proposal and
retains missing counterfactuals.  Regret is not claimed unless a complete,
predeclared archive supplies the reference alternatives.

## Generalization clients

`generalization_client` runs one direct client without hypothesis search,
private orchestration, or an investigation directory.  `generalization_matrix`
requires exactly these five clients:

1. `sensor_performance`: measurement prediction from an explicit trajectory;
2. `flight_software_navigation`: packet availability and state age;
3. `mission_design`: uncertainty propagation plus parameter observability;
4. `tracking_network`: opportunity comparison, including no solution under
   an impossible budget; and
5. `formation_flight`: joint-arc projection with the declared object order
   and cross-covariance.

Each result names the direct owner and reports `uses_search: false` and
`uses_private_orchestration: false`.  Owner qualification and profile limits
still apply; generalization does not upgrade an unqualified physics claim.

## Verification

The public example
`examples/tracking_od/engineering_decisions.py` runs a hand-checkable
opportunity case, a policy/navigation case, a reveal, and all five direct
clients.  Its
current deterministic summary is:

```text
Opportunity: selected later; no future values used
Navigation: complete; intent_established false
Reveal: assessed; missing counterfactuals [early]
Clients: complete; 5 direct clients
```

Focused tests should additionally assert exact feasibility and tie handling,
digest and schedule binding, stale/delayed/outage knowledge statuses, hidden
truth exclusion, and the negative no-feasible-budget client.  A clean-install
generalization check must run these direct clients without importing an
investigation module or model service.  These checks establish integration
semantics; they do not qualify nonlinear OD, live scheduling, real telemetry,
or intent claims.  The state screen is first-order and the parameter screen is
local; unmodeled sensor, environment, and cross-arc errors remain outside
their evidence.
