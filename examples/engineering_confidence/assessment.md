# Engineering assessment from retained evidence

Engineering assessment runs locally without account activation. Run the examples in an activated source installation.
`python -m sim.study` and `oel study` have the same arguments here. Selecting a
different installed engine can change the available commands.

## From a question to a decision

Start with a question an engineer could reject. For example, can the specified
spacecraft serve 95% of the requested burst while staying at or below 335 K and at
or above 20% charge in 99% of trials at 95% one-sided confidence? Decide what
constitutes a trial, which design is fixed, how service is measured, which
uncertainty law applies, when sampling stops, which comparisons are required,
and how much evidence to retain. A case count by itself supplies none of this.

1. For agents, start with `oel.describe_capabilities.v1` and the active
   `oel://agent/workflows/v1` and `oel://analysis/workflows/v1` resources.
   [Existing MCP study and review routes](../../docs/engineering-confidence.md)
   cover supported standard study bundles and bounded review queries.
   These new assessment records use the local interface. There are no new MCP
   tools or additional execution permissions.
2. Write a draft with `{"schema_version":"oel.confidence.draft.v1","question":"Can the load be served?"}`.
   Pass it to `validate-plan --confidence` to identify missing choices.
   Fill in `source`, `requirements`, `trials` and `sampling`. Independent
   confirmation also requires explicit `target` and `confidence`. Use the
   sampling owner's prepared trial records. The [computing walkthrough](README.md)
   generates a complete plan and validated scenario. Inspect unknown YAML
   with `--safe-validate` before trusting plugins or importing. Validate every
   edited scenario with `python run_simulation.py --config FILE --validate-only`.
3. Check the normalized design. For a fixed population the run count is exact.
   For a boundary design it is a cap including holdouts. Missing storage
   estimates stay unknown. Planning never schedules work. Run a trusted
   campaign separately using its owner after reviewing these limits.
4. Assess completed evidence in a new directory. Save the report SHA-256
   separately from the bundle. Compare the observed outcomes, model limits
   and recommended investigation before changing an assumption.

```bash
oel study validate-plan --confidence outputs/v150-confirmation/plan.json
oel study check-execution --confidence outputs/v150-confirmation/plan.json
oel study assess outputs/v150-confirmation --output-dir outputs/computing-report
oel study inspect --confidence outputs/computing-report --format markdown
oel study margins --confidence outputs/computing-report
oel study replay --confidence outputs/computing-report --expected-sha256 "$RECEIPT"
```

The digest for `RECEIPT` is the returned `report_sha256`. Replay verifies the
ledger, artifact bytes, numerical evidence and both report representations.
Use `inspect` without an external digest for an internal consistency check.
An internally consistent replacement of the entire bundle needs a separately
trusted receipt to detect. The report describes the model evidence as of
the plan's frozen date. It cannot establish present-day calibration.

### Python and post hoc questions

```python
from pathlib import Path
from sim.analysis.confidence_access import build, compare, inspect, margins, preview
import json

source = Path("outputs/v150-confirmation")
planning = preview(json.loads((source / "plan.json").read_text()))
report = inspect("outputs/computing-report")
print(margins(report)["counterexample"])
derived = build("outputs/computing-report", "outputs/alternative", limits={"battery": 0.18})
print(compare("outputs/computing-report", "outputs/alternative")["incompatibilities"])
```

The equivalent CLI uses `assess outputs/computing-report --limits limits.json
--output-dir outputs/alternative` where the JSON object maps requirement IDs
to revised scalar limits. Use `oel study compare --confidence
outputs/computing-report outputs/alternative`. Comparisons explain incompatible
inputs, model declarations, targets, population designs or gates. They never
select a design automatically. A revised limit keeps the source ledger and
creates a new exploratory identity. Its old statistical demonstration,
numerical checks and boundary brackets cannot qualify the revised question.
Changed physical inputs require new execution.

## Reproduce five conclusions

Use the [computing](README.md), [imaging](boundaries.md) and
[transfer](transfer.md) producers. Give the packing command directories in the
order shown. For linked comparison files, explicitly name the trusted root
containing each relative source path. The OD demonstration uses the repository
root. Pack while the declared references and raw files are available.

```bash
python -m examples.engineering_confidence.reproduce outputs/assessments \
  --pack outputs/v150-confirmation outputs/imaging outputs/f-flight outputs/f-od outputs/f-rpo \
  --reference-root .
python -m examples.engineering_confidence.reproduce outputs/assessments
```

Copy the resulting tree to a different location. A reviewer with the same
local tools can repeat the second command with the new path. The reader
uses the CLI in fresh processes and checks the five outcomes independently.
Keep the receipt file separately if you need a trusted identity. The five
checks on the development evidence have the following interpretation.

| Study | Read this evidence | Conclusion |
|---|---|---|
| Computing | Joint counts, binomial tail and battery witness in trial 112 | 237/299 passed. Minimum charge was 0.179864 fraction. The 75.03% lower bound falls below 99%. |
| Imaging | Discovery witnesses and held-out deadlines | 94.921875 s failed and 95 s passed. This bracket is exploratory. |
| Flight | Full cases, missing screen temperature and the independent step audit | Direct uses 2.6684 kg versus 23.1685 kg for hybrid at baseline. The ordering holds through two step halvings. The earlier double-step audit remains blocked. |
| Orbit determination | Baseline and extended prediction RMS in metres | The baseline passes both limits. The 1.770 m long-case fit passes but its 18.414 m prediction fails. |
| Rendezvous | Matched terminal range and rotating-frame speed | Eight of eight cases passed the waypoint across two distinct draws. Actuation and combined options improved mean terminal range, while sensing increased it slightly. Two draws cannot establish mission reliability. |

## Schema and interpretation

| File or field | Contract |
|---|---|
| `plan.json` | Existing `oel.confidence.plan.v1` or `oel.confidence.boundary.v1`. Includes source, normalized requirements, trial IDs or search axes, and applicable sampling, audit and model policies. |
| `ledger.json` | Canonical retained `oel.confidence.assessment.v1` or boundary result. Cases, holdouts and findings remain linked by stable IDs. Ordered time series retain their order. |
| `audit.json` | Required when the plan declares an audit. Refinements remain separate from the trial population. |
| `artifacts/` | Copied evidence named by case bindings. References use their source digest. Review stores are hashed as bytes. |
| `assessment.json` | `oel.confidence.report.v1` with plan, source, ledger and report identities. Each case has inputs, an evidence pointer, results and applicable model findings. `assessment.md` renders those fields. |
| `joint`, `statistics` | Complete denominator and unresolved cases, sampling method and eligible bounds. Unresolved fixed trials make the result inconclusive even when all completed trials pass. |
| `requirements`, `counterexample` | Signed margins, eligible distributions and limiting rows. The witness uses the worst margin for the most frequently violated requirement. Ties use declared requirement order and stable case ID. |
| `sensitivity`, `robustness` | Largest matched endpoint change per axis and four-corner interaction when present. Discovery and holdouts are labeled separately. Associations do not establish causation. |
| `numerics`, `coverage` | Numerical level checks, scoped model observations and linked comparison dispositions. Stability alone cannot validate a physical model. |
| `next_steps` | Deterministic priority, affected requirement, gap, action, estimated work, expected information and condition for changing the decision. No action runs automatically. |

A successful command may describe a rejected or blocked design. A complete
comparison outside its limit yields `checks_failed`. A missing pair makes
the comparison inconclusive and leaves the planned denominator intact. Errors in
identity, missing bound files and malformed inputs stop verification.
The reader accepts up to 16 MiB per JSON document or Markdown report, 64 MiB
per referenced file, 20,000 files and 2 GiB total referenced bytes. Reserve
room for a second copy when building a bundle.

### Legacy migration

Keep existing study bundles on their original `inspect`, `margins`, `replay`
and `compare` routes. For an older scalar observation, use
`sim.analysis.confidence.make_plan` with `sampling={"method":"retained"}`,
an explicit input digest per trial, and the original units and availability.
Use `record_case` and `assess` to produce the input ledger. Preserve the
separate plan and save the ledger as `assessment.json` next to any referenced
files. An observation without a measured value stays unresolved. A seed,
directory name or completed-run count cannot establish independent sampling.
The [assessment tests](../../sim/tests/test_confidence_access.py) include a
positive all-success fixture, missing-trial and changed-threshold examples.
