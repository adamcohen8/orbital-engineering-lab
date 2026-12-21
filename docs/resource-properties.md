# ORBINT recurring resource constraints

`sim.orbint.resource_properties` compares repeated operational outcomes against
two rule families. A threshold rule uses a declared resource metric and
an inclusive upper or lower comparison. A schedule rule uses a periodic
time window. Each predicts either suspension or completion.

The adapter consumes the resource owner's native history shape. A request must
include scalar rows under `histories.objects[object_id]` and matching sparse
`histories.resource_activities` records. Each operation names an immutable
`operation_id`, the OEL `activity_id`, cycle, time, outcome, and exact metric
sample. It requires at least three observations spanning at least two cycles.
The activity record, scalar metric, outcome, and operation ID are checked
before any rule is scored.

## Evidence binding

The caller supplies a U2 uncertainty packet whose covariance is positive
definite and whose metadata contains the exact operation/measurement IDs,
activity IDs, binary outcome units, and source digest. The caller also supplies
the U3 physical-observability request and result. U3 must use the same rows,
U2 packet, dynamics declaration, constraints, and source digest. The adapter
recomputes U3 and compares the complete JSON result, including rank, singular
directions, constraint diagnostics, and data-only individual support. A changed
row mask, covariance, source context, or U3 rank therefore fails closed.

Use `resource_rule_design(rules, operations)` to build the design.
Each column is the predicted binary response of a named candidate.
The final column represents a common offset. The test addresses which
rule response is distinguishable, without estimating an exact temperature
or phase. The source digest includes the candidate rules. Ties remain
unresolved, including ties after dropping any single cycle.

Each candidate is scored with the supplied joint covariance. The receipt
records accuracy, joint NIS and upper-tail probability, Gaussian log score, and
leave-one-cycle-out scores using the corresponding covariance submatrix. A
claim is released only when the top rule has a U3-individually-supported claim
parameter, sufficient accuracy and upper-tail probability, a configured score
margin, and the same preference after each cycle is withheld. Otherwise the
claim is withheld. `verify_resources(request, receipt, expected_sha256=...)`
replays the complete computation and requires the expected receipt digest.

The result is model-dependent. It identifies an effective
recurring operating constraint under the supplied resource model. It does not
identify operator intent, establish a physical mechanism, or qualify hardware.
When a phase-shifted schedule and a threshold explain the same rows, the
example's `ambiguous` case demonstrates the required withholding behavior.

```python
import runpy

example = runpy.run_path("examples/tracking_od/resource_properties.py")
request = example["generate"]("threshold")
receipt = example["run"]("threshold")
assert example["verify"](request, receipt)
```
