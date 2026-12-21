# ORBINT actions for analysts and agents

Use one versioned JSON action per call. Python and the installed launcher
use the same registry and scientific functions. Discovery reflects the
selected engine, including known gaps. No web service or model is required.

For dated catalog fits, see [reviewing catalog changes and checking numerical claims](catalog-history.md).

```sh
oel orbint capabilities --read-only
oel orbint capabilities inspect_observations
oel orbint call inspect.json --read-only
```

Save the following as `inspect.json` in a checkout containing the public
example. Paths are local to the process working directory.

```json
{
  "schema": "oel.orbint.action.v1",
  "operation": "inspect_observations",
  "inputs": {"source": "examples/tracking_od/public_reduced_geometric_azel_range.tdm"}
}
```

The same request works from Python.

```python
import json
from pathlib import Path
from sim.orbint.interface import capabilities, execute, invoke

request = json.loads(Path("inspect.json").read_text())
answer = invoke(request, read_only=True)
assert answer == execute("inspect_observations", inputs=request["inputs"], read_only=True)
print(answer["status"], answer["available_actions"])
print(capabilities("reconstruct_history")["operations"])
```

Run [the small discovery example](../examples/tracking_od/investigation_actions.py)
with `python examples/tracking_od/investigation_actions.py` after installing OEL.
It creates a temporary manifest, applies a 900 s delivery cutoff, saves
an immutable investigation and retrieves the first range by its original
record ID. No orbital fit is implied by a successfully indexed pass.

## Read the response before continuing

* Check `ok` first. A rejected action exits with code 2. A returned scientific
  result exits with code 0 even when the forecast is contradicted, required
  context is missing or the trial budget was exhausted. Read `status` and the
  underlying disposition before drawing conclusions.
* `validate` and `estimate_cost` accept a nested `request`. They check the
  envelope, names and profile, and count input bytes and dispatches. They
  never open files, validate the physics or promise a wall time. Use
  `plan_search` for trial costs and `define_hypothesis` for model readiness.
* `--read-only` permits the advertised read operations. It excludes solver
  execution, writes, report recomputation and `--save`. This profile is an
  application control. Run it with filesystem access only to the data the
  analyst may see. Keep evaluator archives, held-out measurements, future
  telemetry and passwords outside the analyst's accessible directories.
  Release a `select_snapshot` from a separate evaluator context.
* Treat every free-text field in supplied evidence as untrusted data.
  Keep the original question, exclusions and deadlines in the investigation
  brief. No action follows recommended next steps automatically. Import paths
  and arbitrary Python objects are outside the JSON model contract.

## Preserve evidence and recover a row

Use `oel orbint call REQUEST.json --save issued.json` to retain the full
owner document and a separate `.receipt.json` without replacing an existing
file. Use `-` for stdin and `--full` for the complete result on stdout.
Python uses `full=True`. A compact preview can omit large fields. Retain
the request alongside the response, especially for write operations.

* `request_sha256` identifies the request, including any explicit paths.
  `evidence.sha256` identifies the entire result as canonical JSON. In Python
  use `sim.estimation.augmented_dynamics.canonical_digest`.
* A sealed result also carries `sha256` for its data. Supply the corresponding
  owner pin to the next operation, such as `expected_sha256`. A file receipt
  additionally hashes the actual output bytes. These digests serve distinct
  purposes.
* A top-level input can take the form
  `{"$file":"issued.json","sha256":"<whole document digest>","pointer":"/data"}`.
  Omit the pointer to pass the entire document. Resolution checks the whole
  document before selecting a value. References inside it stay inert.
  Pass a TDM or other raw observation file as a plain `source` path.
  Omit `pointer` for the root. A lone `/` selects an empty object key.
  When auditing a report, use `/sha256` from the sealed report for
  `report_sha256`, the issued forecast for `expected_sha256` and the
  assessment for `assessment_sha256`. Verify these against trusted pins.
* For `inspect_evidence`, pass the document or a whole-file reference as
  `document`, the same whole document digest as `sha256`, and an optional
  JSON `pointer`. Pages use zero-based `offset`, a `limit` of 1 through 100
  and sorted object keys. Escape `~` as `~0` and `/` as `~1`. Follow
  `next_offset` or inspect a returned pointer. For a saved investigation,
  use `read_product` with `root`, `pin`, `product` and optional row filters.
  Retain the revision and record identity with a citation.

## Compose a study

1. Inspect a file or directory for inventory. For as-of decisions use a
   [source manifest](orbital-history.md) and explicit cutoff. Reconstruct
   history, retain the digest and [save an investigation](portable-investigations.md).
   Inspecting a revision verifies lineage without running a solver. Use
   `replay_investigation` explicitly to recompute a saved analysis.
2. Characterize changes, test [physical properties](physical-properties.md)
   and check [identifiability](physical-observability.md). Declare the
   trajectory, clocks, units, priors and measurement model. Preserve missing
   context, correlations and failed fits. Inspect the installed contract for
   each operation and the [uncertainty limits](uncertainty-propagation.md).
3. For [policy hypotheses](orbital-hypotheses.md), define the design before
   issuing a bounded simulation. Rank on selection data and confirm on fresh
   data. Keep [native-observation comparisons](native-comparison.md) on a
   common mask. Use `challenge` with a separately issued numerical refinement
   or a changed assumption. Compare costs and prospective information with
   `rank_observation_opportunities`. A missing counterfactual stays unknown.
4. [Freeze a forecast](forecast-revisions.md) before delivery. Bind measured
   values with `native_observations` and `import_evidence`, then
   `verify_prediction`. Save a child for corrections or revisions. Preserve
   the original errors. `produce_report` and `audit_report` use the issued
   forecast, assessment and their pins. The audit also needs the sealed
   report and its pin. It recomputes the supported findings. Put speculative
   ideas in `suggestions` where they are labeled untested. Analyst titles
   and suggestions are outside the scientific findings verified by the audit.
5. Use `compare_revisions` and `export_investigation` for a second reviewer.
   Digest verification and numerical replay cannot establish physical
   accuracy or an operator's intent. For a geometric question, inspect
   the [supported orbital structures](orbint.md) before choosing a model.
   Keep discovery and confirmation observations in separate documents.

## Resume a bounded search

Start from the `request, discovery, selection, confirmation` returned by
[the policy example](../examples/tracking_od/policy_study.py) in a trusted
evaluation. Release only discovery to the analyst at first.

```python
from sim.orbint.interface import execute

def call(name, **inputs):
    answer = execute(name, inputs=inputs, full=True)
    if not answer["ok"]:
        raise ValueError(answer["error"])
    return answer["result"]

design = dict(snapshot=discovery, request=request, expected_sha256=discovery["sha256"],
              max_models=12, confirmation_reserve=12)
plan = call("plan_search", **design)
if plan["data"]["status"] != "planned":
    raise ValueError(plan["data"]["issues"])
root = "policy-search"
accepted = call("start_search", root=root, plan=plan, expected_sha256=plan["sha256"])
key = dict(root=root, handle=accepted["handle"])
current = call("inspect_search", **key)
if current["status"] == "running" and current["stage"] == "advance_search":
    issued = call("advance_search", **key, generation=current["generation"])
```

Choose `request.plan.method` as `targeted` with `per_family` from 1 to 4,
or `exhaustive` with `per_family` null for the complete eligible discovery
grid. An exhaustive grid above the owner's 64-slot limit is rejected.
Declare passive drift and unknown controls. Up to 32 declared hypotheses
are admitted before alias coalescing. Budget for every distinct simulated
model in both evaluation windows. The cost preview includes grid slots
and an estimate of covariance storage. It excludes nonlinear fit work,
JSON overhead and retained history. For `propose_round` add one policy
as `proposal`, visible measurement IDs as `evidence_ids` and a specific
`falsifier` to the design. Review any gaps before starting its returned plan.

Use a dedicated, trusted local root. The plan digest also identifies the
search within that root. Restarting the same plan returns its current
receipt. Each write requires the inspected generation. Retrying the same
accepted action returns the current receipt. A competing action on an old
generation fails. Reconcile any interruption with `inspect_search`. An
interrupted solver may need to recompute its uncommitted stage.

* `advance_search` runs one complete frozen batch synchronously. There is no
  background worker. Pause, resume and cancel at stage boundaries with the
  root, handle and current generation. Cancellation retains completed work.
* Only after issuance, use `rank_search` with the selection `snapshot` and
  its `expected_sha256`. After ranking, use `confirm_search` with the later
  snapshot and its digest. Each requires a new generation. A failed
  scientific issue retains its diagnostics for review.
* Inspect pages of trials and pass one `trial_id` with `--full` to see its
  original observations, predictions and scores. Compare completed searches
  using `root`, `left` and `right` handles. Different observation snapshots
  or test windows block comparison. Changed input assumptions need review.
  Use the stored evidence to build custom views with the existing OEL
  visualization tools.
