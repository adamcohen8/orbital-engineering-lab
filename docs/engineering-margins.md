# Engineering requirements and evidence availability

OEL can evaluate a bounded set of engineering requirements against retained
study evidence. A requirement names a metric, comparison operator, limit,
units and optional tolerance.

```json
{
  "requirement_id": "thermal-limit",
  "metric": "peak_temp_k",
  "operator": "less_than_or_equal",
  "limit": 340.0,
  "units": "K",
  "tolerance": 0.0
}
```

The result includes the observed value, a signed margin and an explicit status.
For an upper limit, `margin = limit - observed`. For a lower limit,
`margin = observed - limit`. A positive margin satisfies the requirement and a
negative margin violates it. The raw margin and the display unit remain
separate from any presentation rounding.

OEL does not treat a numeric placeholder as evidence that a quantity was
evaluated. Evidence may declare a metric as `evaluated`, `unavailable`,
`disabled`, `invalid`, `outside_model` or `insufficient_evidence`. A screening
case that does not integrate the thermal model therefore cannot satisfy a
temperature limit merely because a legacy summary contains `peak_temp_k: 0`.
The same rule is applied to legacy packets that identify screening fidelity or
an explicitly disabled thermal model in `resources`, `config`, or `summary`.

Availability declarations may carry provenance such as `component`, `time_s`
or `time_utc`, `source`, `evidence_pointer`, `input_semantic_sha256`, and
`result_semantic_sha256`. These fields are retained with the requirement or
assertion result; they identify where the metric came from but do not turn a
screening or failed metric into a measurement. If a declaration supplies
units, they must agree with both the requirement and any unambiguous unit
encoded in the metric name. OEL does not perform unit conversion.

Comparison packets can place `metric_availability` beside each nested case.
The evaluator follows the assertion or requirement path and uses the most
specific case-level declaration. This prevents one case's unavailable thermal
metric from being confused with another case's measured value.

Status and feasibility summaries are also checked for contradiction. For
example, `feasible: true` together with `status: inconclusive` yields an
`error`/`contradicted_summary` result, not a passed margin. A matrix containing
an error cannot be reported as passed.

The reusable Python owner is `sim.analysis.engineering_margins`:

```python
from sim.analysis.engineering_margins import evaluate_margin_matrix

matrix = evaluate_margin_matrix(requirements, evidence, candidate={"fidelity": "screen"})
print(matrix["status"], matrix["status_counts"])
```

The matrix is a retained-evidence check. It does not rerun a solver or provide
independent model validation. A `not_evaluated` result is useful evidence about
the study boundary and should remain visible when a study is inspected or
replayed. Authoritative replay and independent validation remain separate
verification scopes in the study lifecycle.

## Inspect a saved study

After executing the [schedule and power example](study-execution.md), inspect
the verified bundle directly. Choose JSON for downstream processing and
Markdown for a review table.

```bash
oel study margins outputs/schedule-a/study
oel study margins outputs/schedule-a/study --format markdown
```

The exit code describes whether inspection succeeded. Read `assessment` for
the result of the checks. A verified bundle can contain a failed assertion.
The JSON keeps fractional margins in fractions. The table displays those
margins in percentage points. Compare full-precision values using the
specified operator and tolerance. At a strict upper bound, a zero margin
fails without tolerance. An unevaluated metric has no numeric margin.
