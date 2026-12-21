# ORBINT policy surveys

The policy survey is a bounded comparison over reviewed F policy declarations
and matched Cartesian reporting-error draws. It is a research accounting
surface, not an operator-intent classifier. Every result remains conditional
on the released tracking snapshots, the ONP policy vocabulary, the declared
navigation and vehicle assumptions, and the scoring rule.

## Compile a round

Use the `compile_survey` operation with:

- `snapshot`, `request`, and `expected_sha256` for one frozen discovery
  release;
- `offsets_km_km_s`, a list of six-component joint reporting-error draws;
- `mode`, one of `targeted`, `balanced`, or `exhaustive`; and
- `budget_pairs`, the maximum number of policy/draw pairs that may be scored.

The compiler validates the policy declaration through
`sim.orbint.policy_contract.compile_study`. It records rejected proposals,
canonical policy IDs, aliases, concept groups, normalized draws, discovery
grid size, scheduled and deferred pairs, and a deterministic `strategy`
record. Counts distinguish proposed and valid declarations, unique physical
policies, aliases, rejected declarations, runnable policies, and concepts. A
model ID names a physical policy variant. A different label for the
same normalized binding is retained as an alias and does not create another
concept or another pair.

`targeted` and `balanced` may schedule a partial first pass when the budget is
smaller than the full Cartesian product. `exhaustive` is blocked unless its
declared pair budget covers the full product and its underlying discovery grid
is within the owner limit. A planned targeted round is therefore not evidence
that the omitted variants are impossible. The strategy's `challenge` text is
only a recommendation to test the leading concept against a fresh alternative;
it is not a trial or a posterior probability.

The survey requires both `passive_drift` and `unknown` controls. The unknown
control is an abstention and is not counted as a causal concept. Equal mass is
assigned to distinct normalized policies within a concept and to distinct
joint draws. Study weights are descriptive metadata, not posterior weights.

## Execute and resume

Bind a plan with `start_survey`, then repeatedly issue the stage named by the
receipt:

```text
advance_survey -> rank_survey -> confirm_survey -> finished
```

`advance_survey` performs bounded discovery batches. `rank_survey` scores the
sealed forecasts on the selection snapshot, and `confirm_survey` scores the
same forecasts on the later snapshot. The confirmation snapshot must extend
the exact selection history; neither phase refits a policy. A long design is
partitioned into at most 30 policy concepts per discovery batch, with a final
batch of at least two when needed by the policy owner.

`control_survey` accepts `pause`, `resume`, or `cancel` between batches. A
cancelled or completed survey cannot be resumed; a paused survey can be
resumed with its next generation.

### Cap local work explicitly

`start_survey` accepts an optional `limits` object. These limits belong to the
survey's first durable checkpoint and cannot be changed by a later resume.

```json
{
  "max_elapsed_s": 1200,
  "max_batches": 200,
  "max_retries": 2,
  "max_pair_attempts": 10000,
  "max_retained_bytes": 268435456
}
```

Every field is optional. `max_elapsed_s` is measured around the local OEL
work units, `max_batches` counts discovery, selection and confirmation
batches, `max_retries` permits that many failed attempts before recovery is
closed, `max_pair_attempts` charges selection and confirmation score rows, and
`max_retained_bytes` checks regular files in the survey's owned storage
directory. Each new handle owns a separate directory. Earlier shared-directory
checkpoints count their own state and each referenced artifact once. A running
action may finish, so storage and elapsed-time caps may overrun by one batch. The receipt records the observed duration,
storage measurement, completed batches and immutable per-action checks.

When a cap is reached, the survey is durably marked `budget_exhausted` with a
`resource_limit` issue. The completed work and its content-addressed evidence
remain inspectable. A crashed or interrupted process can resume from the last
committed generation only while the cap remains available. The caps are local
resource controls. They do not estimate cloud cost, token use or a physical
population, and they do not authorize a remote run.

Every accepted action advances a generation and is idempotent at its exact
request digest. A failed action is committed as a failed attempt without
advancing the generation. The caller can correct a stale snapshot or other
input and retry the same work unit. The receipt exposes `attempts`, `failures`
and `retries`, while `cost` reports only auditable counts:

```json
{
  "planned_pairs": 128,
  "pair_attempts": 256,
  "pair_completed": 256,
  "discovery_batches": 1,
  "selection_batches": 1,
  "confirmation_batches": 1,
  "retries": 0,
  "failures": 0
}
```

These fields are work-unit accounting, not wall-clock, energy, token, or
monetary estimates. A cache hit or idempotent replay does not add a scientific
pair. Committed result documents are content addressed; a corrupt or
conflicting document is rejected rather than silently reused.

`inspect_survey` pages the pair design and returns the committed batch receipts
that overlap that page. It also returns the current selection and confirmation
dispositions, the strongest alternative, equivalent best predictions, and a
challenge recommendation. A complete result can be
`confirmed_within_tested_subset`, `reversed`, `ambiguous`, or
`no_supported_hypothesis`; none establishes operator intent.

## Calibrate selection-wide improvements

Use `calibrate_survey` after the complete procedure has been repeated on
independent, exchangeable null histories generated under one frozen protocol.
Each control supplies a distinct `history_sha256`, the same
`protocol_sha256`, and all gains observed in that search. The calibration uses
the maximum gain from each search, counts maxima at least as large as the
observed gain, and reports the finite-sample conservative tail
`(1 + exceedances) / (1 + null_searches)` and its resolution. This calibrates
the submitted control histories only; it does not turn a conditional model
score into a posterior or authorize a claim.

## Verification fixture

`examples/tracking_od/policy_survey.py` runs the public synthetic mapping
fixture with eight normalized policy concepts and sixteen matched draws. Its
default exhaustive round schedules all 128 pairs, ranks on one released
snapshot, and checks the frozen ranking on a later release. Pass
`mode="targeted"` and a smaller `budget_pairs` value to exercise partial
coverage and the same independent confirmation path. The example reports the
actual winner, alternatives, coverage, controls, and work accounting; it does
not infer a mission objective from the synthetic result.
