# ORBINT qualification protocols and scorecards

`sim.orbint.qualification` owns the accounting boundary for the v1.7 K/L
qualification workflow. It is deliberately a data-only layer: it does not
propagate an orbit, choose a hypothesis, call a model, load an evaluator, or
open a sealed benchmark. The scientific owner produces an attempt receipt and
an independently prepared reviewer produces an assessment. The qualification
layer makes those products reproducible and keeps every planned cell visible.

The open replay is
`examples/tracking_od/qualification.py`. It uses synthetic RPO, behavior,
cislunar, ambiguity, unknown, and unusable-input labels only in the toy
reviewer outside the agent payload. It is an accounting example, not release
qualification and not evidence of operational performance.

## Locked protocol

Start with a protocol that is complete before any result is inspected:

```python
from sim.orbint.qualification import preregister_protocol

protocol = preregister_protocol({
    "protocol_id": "open-controls",
    "version": "1",
    "question": "Can the visible evidence support a scoped disposition?",
    "modes": ["targeted", "brute_force"],
    "trials": 3,
    "budgets": {"max_tool_calls": 40, "max_wall_time_s": 1200},
    "primary_metric": "correct_disposition",
    "cases": [
        {"case_id": "h-001", "group": "informative", "input_family": "rpo"},
        {"case_id": "h-002", "group": "ambiguity", "input_family": "cislunar"},
    ],
    "exclusions": [],
    "unknown_rules": {"unknown_is_allowed": True, "decisive_claim": False},
    "evaluator": {
        "implementation": "independent-review-v1",
        "independent": True,
        "truth_visibility": "external",
    },
})
```

The returned packet is `{data, sha256}`. The digest is the protocol identity
and must be carried by every attempt and scorecard. Cases are sorted by
`case_id`; modes, trial count, budgets, the primary metric, unknown policy,
evaluator declaration, and exclusions are all locked. A case can carry an
independent reference digest, units, profile, horizon, and stratum, but it
cannot carry an answer key. Executable fields and evaluator truth are rejected.

An exclusion is not a missing result. It must name a case and a reason before
the protocol is locked. Excluded cells are reported explicitly and removed
from the primary denominator. A later failed run cannot be converted into an
exclusion.

## Attempt receipts and resource costs

An attempt contains the visible case, method, trial, run ID, status, evidence
digests, optional claims, an independently supplied assessment, and actual
costs:

```python
from sim.orbint.qualification import record_attempt

attempt = record_attempt(protocol, {
    "case_id": "h-001",
    "mode": "targeted",
    "trial": 1,
    "run_id": "session-001",
    "status": "complete",
    "cost": {
        "tool_calls": 12,
        "simulation_calls": 4,
        "wall_time_s": 83.2,
        "compute_time_s": 65.0,
        "model_tokens": 0,
        "human_interventions": 0,
        "retained_bytes": 4096,
        "peak_memory_bytes": 0,
    },
    "assessment": {"correct": True, "reviewed": True},
    "evidence": [],
})
```

The supported statuses are `complete`, `partial`, `unsupported`, `failed`,
`blocked`, `unknown`, `abstained`, and `cancelled`. All of them remain visible
in the scorecard. A complete attempt that exceeds a locked cap is rejected. An
over-budget non-complete attempt is retained as an exhausted failure so that a
resource limit cannot silently remove a difficult case. Attempts contain no
imports, modules, callables, evaluator truth, or hidden answer fields.

The receipt records observed cost, not a monetary estimate. `model_tokens` is
an optional observation; it is not a shipped token budget. Reserved budgets
belong to the protocol and actual use belongs to the attempt.

## Denominators and scorecards

`score_protocol(protocol, attempts)` returns another sealed packet. The primary
`pass_rate` is:

```
passed / planned_non_excluded_cells
```

The denominator includes failed, blocked, unsupported, unknown, abstained,
cancelled, and not-run cells. This is the release-facing qualification rate.
The scorecard also reports `conditional_pass_rate`, which uses only cells with
an independently supplied Boolean `assessment.correct` and an explicit
`assessment.reviewed: true`. Missing or pending review leaves the attempt
ungraded. The conditional rate must never replace the primary rate.

A positive grade earns credit only within budget. A reviewed failure,
cancellation, partial result, unsupported task or exhausted attempt counts as
incorrect even if marked correct. A reviewer can credit a correct `unknown`
or `abstained` disposition unless the protocol disables it with
`unknown_rules.allowed` or `unknown_rules.unknown_is_allowed`. A `blocked`
attempt can earn credit only for `failure_class: unsupported_input` with
`unknown_rules.unusable_inputs_block_claims: true`. The independent evaluator
must determine whether the particular case requires that disposition.
The review flag records an assertion and cannot authenticate the reviewer.
Recompute earlier development scorecards from their receipts under these rules.

Other explicit counts include:

* `planned`, `attempted`, `not_run`, `excluded`, and `eligible`;
* `completed`, `partial`, `unsupported`, `failed`, `blocked`, `unknown`,
  `abstained`, `cancelled`, and `budget_exhausted`;
* `passed`, `incorrect`, and `graded`;
* coverage, completion rate, failure rate, failure reasons, total costs, and
  mean cost per attempted cell.

Breakdowns are retained by mode, group, input family, stratum, and case. The
scorecard includes a Wilson interval for both the primary and conditional
rates. These are finite-sample uncertainty intervals; they do not establish a
real-world error rate. Repeated trials share a parent history and do not add
independent histories to a scientific claim.

For a comparison, `compare_scorecards(left, right)` rejects different locked
protocols or different planned case sets. It reports rate, completion, cost,
and status deltas, and states that a paired superiority interval requires the
history-level records. A scorecard delta alone is not a release claim.

## Calibration

`calibrate_uncertainty` accepts independent open histories, one row per
history, and interval bounds at preregistered nominal levels. Vector coverage
counts one history only when all components are covered. It returns empirical
coverage, Wilson uncertainty, interval width, and explicit assumptions. It
rejects duplicate or non-independent IDs.

`calibrate_selected_gain` accepts complete independent null-search controls and
an observed selected gain. It reports the plus-one empirical tail,
finite-sample uncertainty, and resolution `1/(1+n)`. This is a multiple-
comparison calibration, not a posterior probability. A control set too small
to resolve the planned false-positive ceiling must remain inconclusive.

Neither calibration helper turns a balanced synthetic exam into an operational
prevalence estimate. Development, calibration, and final verification histories
must remain disjoint, and final evaluator truth must remain outside the
execution environment.

## Scope and limits

The module supports the K/L bookkeeping contract and open synthetic controls.
It does not run the 120-history blind benchmark, the 80 structure histories,
the V7 visual battery, live agents, cloud work, or sealed/private fixtures.
Those require a separately authorized runner and evaluator. It also does not
claim that a complete attempt is scientifically correct without an independent
reference and review. Unsupported, blocked, failed, unknown, and unrun cells
are evidence of incomplete qualification, not evidence for the hypothesis.

The module advertises standalone `ROUTES` and `dispatch` entries for the
qualification operations. An installed ORBINT interface may register these
routes when its public export and allowlist review is complete.
