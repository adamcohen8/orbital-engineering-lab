# Engineering confidence for orbital computing

Run these synthetic examples from the repository root in an activated
[source installation](../../docs/installation.md) with SciPy and the analysis dependencies.
See [engineering confidence](../../docs/engineering-confidence.md) for the complete workflow.

## What is being tested?

Each modeled trial must meet all three requirements.

| Quantity | Criterion | Observation |
| --- | --- | --- |
| Payload temperature | ≤ 335 K | Maximum over 750 s, including retained control-tick peaks |
| Battery state of charge | ≥ 20% | Minimum recorded over 750 s, including the post-burst tail |
| Service | ≥ 95% | Energy delivered to the compute load in the first 600 s divided by the original 150 MJ request |

The reliability target is a 99% joint pass probability at 95% one-sided confidence. The independent unit is a complete trial. A trial's 376 resource samples count once. Service is an energy proxy. The model does not measure computational throughput.

The [battery-active variant](computing.yaml) uses the enhanced radiator from the original example, 560 m² per face, and a 500 m² solar array. It starts with a 12 kWh battery and 100 kW charge and discharge limits. Only initial state of charge varies, uniformly over 85–95%. This is a synthetic assumption. Temperature and service can therefore remain identical while battery outcomes differ. The separate 250 kg mass counterexample applies to the original 2,500 kg spacecraft and is excluded from the three-requirement question.

## Reassess one existing result

Use a completed case from the [coupled study](../coupled_engineering/README.md). The following commands never start a solver. Choose a fresh destination.

```bash
python -m examples.engineering_confidence.study retained outputs/check-protected outputs/v150-baseline/orbital-computing/protected
python -m examples.engineering_confidence.study verify outputs/check-protected
```

Retrospective evidence is descriptive. Verification here recomputes signed margins, joint disposition and the report from the saved ledger. Repeat the retained command into a different destination to extract again from the original files. The 250 kg limit fails by 2,250 kg. The monitor case exceeds the temperature limit. The protected case also falls short of the service requirement.

## Plan, execute, verify

The plan command compiles the uncertainty metadata into legacy Monte Carlo variations. It uses the existing sampler and generated-case validation, then freezes all inputs, expected effective configurations, seeds, implementation hashes, thresholds and sample count in `plan.json`. Inspect it and `campaign.yaml` before execution. Use an empty directory for each design.

```bash
python run_simulation.py --config examples/engineering_confidence/computing.yaml --validate-only
python -m examples.engineering_confidence.study plan outputs/compute-check --trials 2 --workers 1 --seed 3
python -m examples.engineering_confidence.study run outputs/compute-check
python -m examples.engineering_confidence.study verify outputs/compute-check
python -m tools.audit_computing_confidence outputs/compute-check/assessment.json --output outputs/compute-check/audit.json
```

This small regression exercises both a passing trial and a battery failure. Two trials cannot reach the demonstration target. To reproduce the full development study use the following commands with enough disk for roughly 1.8 GiB of estimated growth and normal workspace reserves.

```bash
python -m examples.engineering_confidence.study plan outputs/compute-299 --trials 299 --workers 4 --seed 151299
python -m examples.engineering_confidence.study run outputs/compute-299
python -m examples.engineering_confidence.study verify outputs/compute-299
python -m tools.audit_computing_confidence outputs/compute-299/assessment.json --output outputs/compute-299/audit.json
```

Only `run` executes the campaign. It checks the plan against the bundled fixture, validates the generated YAML through the regular CLI, then runs that CLI. The development example caps the trial count at 300 and workers at four. The statistical library separately supports larger sample plans. If execution aborts, retain the runner diagnostics and checkpoints. The example does not promote partial solver output or resume a confirmation in place. Use a new directory to repeat the fixed study and disclose reruns.

Read `assessment.md` for the decision and worst margins. In `assessment.json`, join `findings`, `cases` and `plan.trials` on the zero-based iteration. A trial with an established violation fails even if a second measurement is unavailable. Otherwise missing evidence makes the trial unknown. Incomplete populations have no lower bound. Execution errors remain distinct from requirement violations. A successfully generated report can contain a negative engineering result.

Verification recomputes the assessment, checks hashes against the saved plan and reads the original run files. The separate audit reconstructs the service integral, extrema, battery energy balance and joint event from the observed histories, then inverts a binomial tail independently. These are internal consistency checks. Keep an external copy of the plan and assessment hashes for comparison. Matching local hashes alone cannot authenticate the producer.

## Reuse the pieces

- `sim.analysis.confidence_uncertainty.compile_uncertainty` accepts independent, trial-scoped uniform scalar inputs. Supply ID, target path, nominal, units, source, distribution and support as in the fixture. Preserve the input definitions alongside the emitted variations.
- `sim.execution.confidence_campaign.plan_campaign` accepts a parsed Monte Carlo configuration. It rejects paired designs, constraints, bundles, correlated groups and seed overrides. The adapter needs the standard per-run effective config and checkpoint for collection.
- `sim.analysis.confidence.make_plan`, `record_case`, `assess` and `verify_assessment` operate on versioned JSON records. Use the default retained design for pre-existing results. The assessment layer relies on the planner for population and independence assumptions. Never label a sweep, selected cases or repeated time samples as an independent confirmation.
- `sim.analysis.confidence_statistics` provides `minimum_trials`, `lower_bound` and `demonstration_power`. The last function estimates the chance a prospective design passes given an assumed success probability and allowed failures. The one-sided bound quantifies sampling error conditional on the model.
- Changing a requirement after reviewing outcomes creates an exploratory question. Use a fresh prespecified design before making a new reliability claim. Numerical convergence, model applicability and independent physical validation are separate evidence needs.

## Milestone D · Scheduled imaging

Can SAT-A deliver 90 MB during the same planned observation and downlink windows under four different resource and deadline assumptions? The threshold is an illustrative 90,000,000 bytes. The [worked example](imaging.py) reuses the [scheduled resource study](../coupled_engineering/earth_observation.py). It keeps the source scheduler, selects SAT-A, and verifies the source products, case inputs, history identity and activity windows. The thermal case routes the same observation through the named camera load.

Use a fresh directory for `run`. Use `assess` to add an assessment to an existing unassessed output of the scheduled resource study. Use `verify` to check the saved assessment and report against the original artifacts without running a solver.

```bash
python -m examples.engineering_confidence.imaging run outputs/imaging-check
python -m examples.engineering_confidence.imaging verify outputs/imaging-check
```

Read `assessment.md` for the table and `assessment.json` for the plan, individual activity and delivery records, findings and hashes. The modeled image size is approximately 92.682 decimal MB.

| Case | Produced | Delivered | Final storage | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Ample resources | One image | One image | Empty | Positive control |
| Power limited | None | None | Empty | Collection interrupted |
| Thermal stress | None | None | Empty | Camera load interrupted |
| Deadline limited | One image | None | One image | Downlink ends at 95 s, past the 90 s deadline |

The byte balance uses zero initial storage and no discard mechanism in this fixture. Each observation must have one matching delivery record. Interrupted collections earn zero bytes. Produced bytes must equal delivered plus undelivered bytes, and undelivered bytes must equal final storage within one millionth of a byte. The deadline case tests preservation of the stored image. A nonzero initial inventory or discard path needs its own accounting adapter.

One of the four cases passes both scalar requirements. The finite set contains three counterexamples to the delivery requirement. The cases were deliberately selected, so their pass fraction cannot estimate reliability.

### Declaring checks

Pass `checks` to `make_plan` or `plan_campaign` before recording outcomes. Omit it to preserve the earlier plan and assessment format. Each check has a unique `id` and a `kind`. A `requirement` refers to a scalar requirement ID. Scalar results are joined **within a trial**. Campaign checks are separate findings and leave that joint event and the existing exit rules unchanged. Read each check's status, including inconclusive results. No simultaneous confidence claim is made.

| Kind | Additional fields and interpretation |
| --- | --- |
| `deterministic` | `requirement` and zero-based `iteration`. Uses the original unit, comparison and tolerance. |
| `statistical` | Uses the plan's target and confidence for the joint event. Requires a complete eligible fixed independent design. |
| `percentile` | `requirement`, `quantile` in (0, 1) and `method`. The empirical `nearest_rank` uses rank ceil(nq) with iteration order breaking ties. `one_sided` requires the independent design and returns the applicable upper or lower confidence bound. |
| `robust` | `requirement`, named `domain` and explicit `iterations`. Reports counterexamples and unresolved cases. Untested points remain outside the claim. |
| `comparative` | `requirement`, `pairs` of key, candidate and reference iterations, `aggregation` (mean, minimum or maximum) and `difference` (operator, limit and optional tolerance). Differences are candidate minus reference. Both seeds and shared draws must match. For a paired legacy bundle, supply `options` with the exact candidate and reference path-to-value maps. |
| `numerical` | `iteration` and the refinement plan's `plan_semantic_sha256`. Record the convergence packet under `evidence.convergence`. Its plan must include the trial's `config_hash` in `base_problem`, decision fields and event comparison. Verification rebuilds the result from retained levels. |

For a one-sided population quantile check, let B follow the binomial distribution with parameters n and q. For a ceiling, choose the smallest rank k with P(B < k) at least the requested confidence. For a floor, choose the largest k with P(B ≥ k) at least that confidence. This uses [distribution-free order statistics](https://www.jmp.com/content/dam/jmp/documents/en/support/jmp162/basic-analysis.pdf#page=85). An unavailable rank leaves the result inconclusive. A bound that misses the limit leaves compliance undemonstrated. See [executable check examples](../../sim/tests/test_confidence_requirements.py).

### Translating shared inputs

The [design adapters](../../sim/execution/confidence_designs.py) return JSON-compatible records with the base digest, normalized inputs, owner-specific payload and design digest. Retain the full record. Each input has `id`, `parameter_path`, `units`, `nominal`, `source` and `distribution`. The owner defaults to the parent path and validity to the declared scenario. Scope defaults to `trial`. A `vehicle` value is fixed on the specified vehicle throughout that realization. Both scopes set a scalar once. For a time history, target an existing model schedule entry explicitly. Arbitrary drift laws, observation noise processes and dependency expressions are unsupported.

```python
from pathlib import Path
import yaml
from sim.config import scenario_config_from_dict
from sim.execution.confidence_designs import sensitivity_design
from sim.execution.validation import validate_generated_batch_configs

base = yaml.safe_load(Path("examples/engineering_confidence/computing.yaml").read_text())
design = sensitivity_design(base, base["metadata"]["uncertainty"])
cfg = scenario_config_from_dict({**base, "analysis": design["analysis"]})
validate_generated_batch_configs(cfg)
```

Use the ordinary OEL validation and execution workflow for generated scenarios. The adapters leave analysis execution, physics and product access with their existing owners.

| Adapter | Supported mapping |
| --- | --- |
| `monte_carlo_design` | Aleatory uniform (low, high), normal (nominal mean, std) or truncated normal (mean at nominal, std, low, high). Pass legacy `settings` for seed, iterations, linked bundles, comparison and constraints. Within-draw normal `groups` require a name, ordered IDs and a symmetric positive semidefinite correlation matrix. The independent confirmation adapter retains its narrower eligibility rules. |
| `sensitivity_design` | Low, nominal and high levels for one-at-a-time or a two-parameter interaction grid. Latin hypercube sampling accepts uniform or normal inputs and a sample count and seed. The baseline runs separately. |
| `covariance_design` | Normal or centered uniform moments on one object's ECI state at its explicit initial epoch. Position precedes velocity in km and km/s. Uses the same normal groups. Unspecified coordinates are fixed. Propagation uses local linearization. |
| `stress_design` and `stress_cases` | Enumerate all corners of declared epistemic bounds or uniform support within budget. Materialization verifies the base and case list. No probability attaches to a corner. |
| `lifetime_design` | Vary fixed atmosphere parameters and add named atmosphere alternatives within budget. Give the returned `problem` to `compare_orbit_lifetime_models`. The horizon limits interpretation. |
| [`run_robust_search`](../../sim/execution/confidence_search.py) | Pass an existing mission search problem, uncertain top-level scalar inputs, a mission runner and a total call budget. Every candidate gets the same corners. Rank only fully feasible candidates by their worst objective. Reserve distinct in-range holdouts for the selected candidates. Inspect holdouts separately. Selection establishes neither a global optimum nor reliability. |

[Executable adapter examples](../../sim/tests/test_confidence_designs.py) include paired draw parity, singular covariance, a scheduled load, lifetime model alternatives and a small search with OEL's mission runner.

```bash
python -m pytest -q sim/tests/test_confidence_{requirements,designs,imaging}.py
```

## Milestone E · Boundary discovery and numerical audits

[Run the two coupled studies and inspect the independent trials](boundaries.md). The boundary search retains sampled transitions, unresolved cells and separate holdouts. The numerical audit selects cases from a frozen design and checks whether the decisions survive a change in resolution.

For scoped model declarations, reference evidence and the atmospheric,
orbit-determination and rendezvous examples, see [Milestone F](transfer.md).

For local planning, portable assessment reports, threshold comparisons and
the five-study replay procedure, see [Milestone G](assessment.md).

For linked launch and recovery trials, a recoverability boundary and a
coast-to-contact study, see [Milestone G.5](mission.md).
