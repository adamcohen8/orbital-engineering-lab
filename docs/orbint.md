# Investigating orbital behavior

A useful first question is “Which explanation predicts the next pass?” Start
with a source and a decision time. Write down the alternatives, the evidence
that could distinguish them and the limitations of the data. Keep observations
received after the decision out of the initial investigation.

For dated catalog fits, see [reviewing catalog changes and checking numerical claims](catalog-history.md).

## Quickstart

After [installation](installation.md), inspect the available actions and a
reference library without opening an investigation.

```sh
oel orbint capabilities fit_structure
echo '{"schema":"oel.orbint.action.v1","operation":"inspect_structure_library","inputs":{"domain":"formation"}}' | oel orbint call - --read-only
```

For a complete synthetic experiment from a public checkout, run
`python examples/tracking_od/structure_study.py`. To repeat just the
formation experiment in Python, keep the two inputs separate.

```python
from runpy import run_path
from sim.estimation.augmented_dynamics import canonical_digest
from sim.orbint.interface import execute

example = run_path("examples/tracking_od/structure_study.py")["example"]
request, later = example("formation")
issue = execute("fit_structure", inputs=dict(
    request=request, expected_sha256=canonical_digest(request)), full=True)
assert issue["ok"] and issue["status"] == "issued"
fit = issue["result"]
pin = fit["sha256"]  # store independently at issue time

# The evaluator releases the complete scheduled arc after issue.
answer = execute("compare_structures", inputs=dict(
    fit=fit, expected_sha256=pin, observations=later,
    observations_sha256=canonical_digest(later)), full=True)
assert answer["ok"] and answer["status"] == "complete"
report = answer["result"]["data"]
print(report["best_tested"], report["alternatives"], report["outcome"])
```

The default formation control gives a projected circle and a less restrictive
bounded orbit within the declared separation margin. Change the generator to
`example("formation", feedback=True)`. Discovery is identical. Only the
later measurements discriminate the simulated feedback policy. The same
policy owner generated this positive control, so its recovery is a regression
check. Independent flight validation would require other evidence.

## v1.7 development surface

The v1.7 line treats ORBINT as an evidence workflow. An agent declares a
question, preserves the source and availability cutoff, freezes its prediction,
compares explicit alternatives on a later arc and reports unresolved cases.
The public surfaces below are composable. They do not turn a numerical fit or
a visualization into a claim about an operator's intent.

| Question | Public surface | What the result can support | Boundary to state |
| --- | --- | --- | --- |
| What changed between catalog fits? | [Catalog history](catalog-history.md) | Provenance-aware trends, fit sensitivity and as-of comparisons | TLE/GP products are estimates. A catalog change alone does not prove a maneuver. |
| Which physical explanation predicts the held-out arc? | [Physical hypotheses](orbint-physical-hypotheses.md) | Matched passive, environment, area and thrust comparisons | An effective explanation is not a unique cause or intent. |
| Do native measurements distinguish alternatives? | [Native comparison](native-comparison.md) | Typed observations, covariance-aware residuals and frozen forecasts | Open or synthetic references do not calibrate a real sensor or network. |
| Is a relative orbit consistent with a declared structure or policy? | [Structure search](structure-search.md) | Formation and RPO geometry, residuals and competing policy forecasts | A relative pattern does not identify the controller's purpose. |
| Which cislunar periodic family member fits best? | [Periodic observations](periodic-observations.md) and [periodic orbits](periodic-orbits.md) | Conditional branch, phase and member comparisons against a free state | The public family is a local Earth--Moon model. It does not qualify real-ephemeris prediction. |
| How can an analyst inspect the evidence? | [Custom plots and animations](agent-custom-plots.md) | Content-bound plots, animations, selections and replayable visual inquiry | A plot is a view of retained evidence, not an independent observation. |
| Has a workflow been qualified? | [Qualification](orbint-qualification.md) | Protocol, attempt, denominator and scorecard accounting | The public qualification helper does not run agents or establish operational accuracy. |

Agents should build a visualization specification from the retained evidence
when a question needs a plot, animation or interactive view. Pre-made recipes
are useful starting points, but the source, units, filters and provenance must
remain explicit in the resulting plan.

### Ten public study routes

These are independent starting points rather than a fixed catalog. Choose the
smallest route that answers the question and keep its source and confirmation
arc separate from any other study.

1. [Integrated investigations J1--J5](integrated-investigations.md) cover force combinations, stationkeeping, environmental change, historical reconstruction and an agent-facing blind-submission boundary.
2. [Catalog history](catalog-history.md) compares dated catalog products with explicit availability and fit-age limits.
3. [Physical hypotheses](orbint-physical-hypotheses.md) compares maneuver and environmental explanations on common epochs.
4. [Native comparisons](native-comparison.md) scores typed observation profiles with frozen predictions and covariance handling.
5. [Formation structure search](structure-search.md) tests relative-orbit and policy alternatives.
6. [Periodic cislunar observations](periodic-observations.md) compares periodic candidates against a free-state forecast.
7. [Joint tracking estimation](tracking-joint-estimator.md) combines measurement types while retaining parameter and covariance provenance.
8. [Forecast verification](tracking-forecast-verification.md) scores an issued prediction only on later observations.
9. [Engineering decisions](engineering-decisions.md) turns competing explanations into a bounded next-observation or navigation question.
10. [Custom visual inquiry](agent-custom-plots.md) creates replayable plots, animations and interactive evidence views.

## Installation and migration notes

The v1.7 development interfaces require a matching OEL Python package and
native orbit extension. Rebuild native extensions from the same checkout when
using optional ONP planetary, precision-force or related native capabilities.
The public [native build guide](native-source-build.md) describes the supported
source-build route. A v1.6 scenario remains readable during the compatibility
window, but migration is explicit. Use [scenario config migrations](config-migrations.md)
to inspect a plan, review its digest-bound diff and apply it transactionally.
Unknown schema versions and physics-changing defaults fail closed. Re-run the
relevant validation and forecast checks after migration.

This development surface remains bounded. Synthetic recovery, replay,
historical corroboration, forecast performance, software reproducibility and
sensor calibration are separate kinds of evidence. Passing one does not imply
the others.

## Choose a route

| Input and question | Start here | Evidence and limits |
| --- | --- | --- |
| Raw observations, catalog products, uncertain time of receipt | [History](orbital-history.md), [action reference](orbint-actions.md) | Retain source provenance, delivery cutoff and gaps. A catalog update alone does not demonstrate a burn. |
| Fitted physical parameters | [Physical properties](physical-properties.md), `assess_identifiability` | Report identifiable combinations and unsupported directions. |
| Did a maneuver cause an orbital deviation? | [Competing physical explanations](orbint-physical-hypotheses.md), Python `score_external_predictions` | Compare passive motion, density, geomagnetic activity, projected area and thrust on matching Cartesian epochs. Reserve a later arc for verification. |
| Policies with different goals, timing or simulated knowledge | [Hypotheses](orbital-hypotheses.md), [policy survey](policy-survey.md) | Cartesian policy experiments. A simulated controller receives only its modeled inputs. |
| Released sensor measurements | [Native comparison](native-comparison.md), [forecast revisions](forecast-revisions.md) | Use matching units, observation masks and covariance. Preserve the original forecast after a revision. |
| Paired chief and deputy solutions | [Joint arcs](formation-arcs.md), [relative observations](formation-observations.md) | Keep both objects' errors and cross terms. Relative data require an explicit measurement mask. |
| Relative geometry and interventions | `fit_structure`, [intervention controls](formation-interventions.md) | Rectangular RIC with rotating velocity. Choose circular-chief HCW or configurable Earth ONP. An apparent correction may have several causes. |
| Repeat ground track, node or local solar time | [Earth observation](ground-structure.md) | Diagnostic fits require a separate later history for predictive checks. |
| Earth–Moon periodic orbit | [Corrected members](periodic-orbits.md), [native observations](periodic-observations.md), [departures](halo-departures.md) | Local circular restricted model. Recovery of an ideal reference does not qualify real ephemeris forecasts. |
| OGP fit or sensitivity | [Refinement](ogp-refinement.md), `inspect_ogp_support` | Check the installed derivative backend and regime before use. Preserve the baseline. |
| A consequential next observation or a navigation hypothesis | [Engineering decisions](engineering-decisions.md) | Declare an objective and alternatives before scoring. Recommendations do not schedule observations. |
| Independent evaluation | [Qualification](orbint-qualification.md) | Preserve failures and unrun cells. Scores depend on the protocol, evaluator and sample. |

## Structure data contract

Use `oel.orbint.structure_request.v1`. The complete machine-readable example
is the first return value of `example` above. The domain selects either
`formation` or `cislunar`. Both take the following inputs.

* `discovery` contains an ordered `objects` list (chief then deputy, or a
  single cislunar spacecraft), `epoch_utc`, `frame`, `units` equal to
  `["km","km/s"]` and `rows`. Each row has a unique `id`, `time_s`,
  `available_s`, a six-component `state` in position then velocity order,
  and a positive definite 6 by 6 `covariance` in those units. Use elapsed
  SI seconds. Supply at least three discovery epochs starting at zero.
* By default errors are independent across epochs. To retain within-arc
  correlation, supply an epoch-major `joint_covariance` on the arc, with the
  same diagonal blocks. Cross-arc measurement errors must be independent.
  Repeated estimates from a single smoother may violate this requirement.
* `cutoff_s` includes every discovery delivery. `future_s` fixes all
  confirmation epochs strictly after the cutoff. Each arc has at most 128
  rows. The forecast ends within 40 days of epoch. Confirmation uses the
  identical metadata, fresh IDs and every scheduled epoch exactly once.
* Formation `settings` require `mean_motion_rad_s` and `policy`. Use
  `null` for passive alternatives only. The optional sampled feedback
  controller starts at cutoff with `target_ric`, `navigation_bias` and
  `max_accel_km_s2`. Commands are constant between scheduled samples.
  The offset, in-plane, bounded and two signed projected circles use the
  same HCW dynamics as the six-parameter free state by default.
  For a known epoch chief, [passive ONP fits](structure-search.md#passive-earth-onp)
  accept an additional `settings.onp` object and require a null policy.
  [Configure the forces and fixed commands](structure-search.md#configuring-onp-forces)
  or [compare force models](structure-search.md#comparing-force-models) with
  a separate free control per configuration.
* Cislunar `settings` take distinct `branches` from
  `inspect_structure_library` and a boolean `refine_member`. Use Earth-Moon
  barycentric rotating states throughout. Each fit uses one phase for the
  full arc, a 64-point sweep, up to six refined minima and optional local
  correction within 100 km of the reference section. Inspect the profile,
  correction trace, branch, closure and bound flags. Local covariance is
  conditional on the chosen solution. Other families can remain untested.
* Freeze `min_upper_tail` and `min_margin_nats` before seeing the test arc.
  The joint Gaussian log score includes covariance normalization and shared
  fitted-state errors. The upper-tail check tests absolute residual size.
  It does not calibrate selection across a library.

The sealed fit includes the free state, residuals, uncertainty and frozen
predictions. The comparison retains all scores. `best_tested` can fail
adequacy. `gain_over_free_nats` is the strongest constrained forecast's
score minus the free-state score and can be negative. Check `outcome` and
`alternatives` before claiming support. A failed fit calls for review.
If every completed forecast fails, report `no_supported_hypothesis`.
Neither outcome establishes the operator's objective.

Keep [portable structure records](structure-bundle.md) alongside the original
[investigation](portable-investigations.md). Compare the pinned results
after relocation. Existing investigation revisions retain their original
schemas. Use [linked views](structure-views.md) to inspect residuals,
alternatives and evidence IDs. A plot derived from a prediction cannot
serve as an independent observation.


## A longer investigation

1. Start from the [first five open investigations](integrated-investigations.md).
   Use a targeted pass to test a small set of explicit alternatives. For a
   finite challenge, predeclare variants and a budget in a
   [policy survey](policy-survey.md). Compare selection and confirmation
   against a common mask. Report the number of concept graphs, physical
   variants, measurement offsets and scored windows separately.
2. For the formation and lunar controls above, use a
   [structure search](structure-search.md) with adjacent selection and
   confirmation windows. The optional cislunar setting `members` takes
   distinct `branch`, `z_offset_km` pairs. Each uses one fixed section
   coordinate with phase fitted on discovery. An empty `branches` list
   disables additional member refinement when fixed members are supplied.
   Use `verify_halo`, `continue_halo`, `trace_halo` and
   `inspect_periodic_catalog_row` to examine reference geometry separately.
3. Test a navigation alternative, freeze a follow-up opportunity and
   compare direct engineering calls using [the engineering examples](engineering-decisions.md).
   End with the [qualification ledger](orbint-qualification.md). Visible
   demonstration cases cannot provide blind evaluation results.

The public installation includes these guides and examples under
`share/oel/docs` and `share/oel/examples/tracking_od` in the installation
prefix. Keep the example data files with their scripts when relocating them.
