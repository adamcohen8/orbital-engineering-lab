# Analysis Architecture

OEL analysis services are post-run engineering capabilities built on
deterministic simulation and retained evidence. The stable Python import
facade is `sim.analysis`.

## Lazy facade

The facade retains the historical `from sim.analysis import Name` contract.
Importing `sim.analysis` loads only its ownership metadata. A domain module is
loaded when one of its public names is first accessed, then the resolved object
is memoized on the facade. `sim.analysis.__all__`, `dir(sim.analysis)`, and star
imports retain the established public inventory.

Implementation ownership is recorded in
`sim.analysis.architecture.ANALYSIS_FAMILIES`. Each family names one domain
module and the exports it owns. New analysis capabilities should add their
implementation to this map and add only compatibility exports to the facade.

This boundary keeps a simple package inspection or capability discovery call
from importing orbit dynamics, estimators, plotting, reporting, or optional
native runtimes. It also makes implementation identity explicit for tests,
documentation, and downstream integrations.

## Dependency direction

Analysis owners may consume common scientific types, configuration contracts,
deterministic kernels, and retained evidence. They must remain independent of
MCP handlers, reporting orchestration, and single-run execution. Reporting and
interface layers may consume analysis owners.

The architectural test suite checks this direction statically and checks that
each facade export is the same object as the implementation-owned export.

## Adding an analysis capability

1. Put physical or mathematical behavior in a focused `sim.analysis` owner.
2. Define inputs, outputs, units, frames, epochs, limits, evidence schema, and
   replay behavior in the owner.
3. Register public names in the facade ownership map.
4. Add focused owner tests and an identity entry in
   `sim.tests.test_analysis_architecture`.
5. Expose the capability through CLI, Python, or MCP adapters by calling the
   same owner. Do not reimplement engineering semantics in an adapter.

The facade is a compatibility surface. New behavior belongs in the focused
owner, and public names should be added only when their contract is ready.

## Shared trajectory evidence

`sim.trajectory` is the neutral owner for trajectory-product serialization,
the cubic Hermite PV kernel, and one-sided `TrajectoryEvent` semantics. Review
adapters and imaging sources retain the source ECI frame, absolute epoch,
provider identity, sample index, and event pre/post states. An impulsive event
is accepted only when its post-state agrees with the retained sample and its
delta-v (m/s) agrees with the km/s velocity jump. Queries at an event select
the incoming state with `side="left"` and the saved post-event state with
`side="right"`. Interpolation before an event uses the incoming velocity.

The neutral serializer writes `oel.trajectory_history.v1`. The v1 power and
orbit-history interfaces retain their existing wire format. When supplied,
`frame_model`, `time_scale_model` and `max_gap_s` survive a round trip.
A history with a gap larger than the declared limit still permits exact
sample lookup. Interpolation across that gap fails. The simple-GMST
collection and bound link workflows reject a declared incompatible Earth
rotation model. The general data IO sampler retains its conservative
discontinuity rule.

## Native capabilities

Use `sim.numeric_capabilities.discover_native_capabilities()` or the doctor
report to inspect version and symbol requirements before starting a study.
The named contracts cite their owner tests. The additional wrapper inventory
reports symbol availability only. Readiness does not establish accuracy for
a specific scenario. A strict Rust request fails early if its requirements are
missing. For mission scheduling, an explicit `native_fallback="python"`
permits the reference solver.

See [study graphs](study-graph.md) for product bindings and
[local execution](study-execution.md) for input checking and recomputation.

## Atmospheric mission search

Use `sim.analysis.AeroMissionSearchProblem.from_mapping` to parse a bounded
grid and `sim.analysis.run_aero_mission_search(problem, runner)` to evaluate it.
The caller supplies the OEL mission runner. A holdout runner receives a
candidate and the declared overrides. Nominal and holdout cases both apply
the search constraints and respect the runner's Boolean `feasible` flag when
provided. A study can set `require_runner_feasible=False` to rank partial
outcomes. Inspect `runner_feasible` and `partial_recovery` on each record
before interpreting selection as mission success.

Use `write_aero_search_evidence` and `read_aero_search_evidence` for packet
storage and digest checks. For a selected candidate, `replay_aero_search_evidence`
reruns that candidate and checks its retained numeric summary metrics and
runner feasibility. Missing or invalid metrics appear in `mismatches`.
This check covers the selected case only. It does not repeat the grid or
holdouts, verify sample histories, or demonstrate global optimality.
