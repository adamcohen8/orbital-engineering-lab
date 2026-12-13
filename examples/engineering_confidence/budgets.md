# Engineering uncertainty budgets

The budget workflow separates four sources of variation in a declared metric.
Aleatory inputs describe a sampled population, design factors describe choices,
model factors describe alternative assumptions, and numerical factors describe
resolution or ledger effects. The report keeps these classes visible instead
of combining them into one probability.

The public example is a 600-second spacecraft compute burst. Its battery
margin is an explicit energy balance:

```text
margin = initial_soc × capacity
       + solar_power × thermal_derating × duration
       − load_power × duration
       + integration_residual
       − reserve
```

Run and verify the compact pilot with a fresh directory. The default command
uses the checked-in coupled orbital-computing owner and retains its resource
histories under `runs/`.

```bash
python -m examples.engineering_confidence.budgets run outputs/confidence-budget
python -m examples.engineering_confidence.budgets verify outputs/confidence-budget
```

Run the paired follow-up around the low-capacity boundary as a separate
experiment.

```bash
python -m examples.engineering_confidence.budgets run outputs/confidence-budget-followup --follow-up
python -m examples.engineering_confidence.budgets verify outputs/confidence-budget-followup --follow-up
```

The follow-up uses the real coupled owner for a coarse three-point charge
slice and a narrowed three-point slice. In the retained pilot, the ambiguous
battery-margin interval narrowed from 40 Wh to 8 Wh, an 80% reduction. The
paired common point is retained explicitly. This is a local decision-boundary
experiment and does not estimate reliability.

The explicit equation can be used as a cheap known-answer control.

```bash
python -m examples.engineering_confidence.budgets run outputs/confidence-budget-control --control
```

The budget evaluates every declared level combination. Main effects report
level means, first-order and total-effect fractions, and effect ranges. With
replicates, the two-level paired difference includes a 95% interval. A
two-level factor pair also reports its four-cell interaction contrast. Model
and numerical factors are retained in separate records, and numerical factors
can carry a convergence tolerance. Declared correlations are reported as
diagnostics and cause an explicit warning that independent attribution is not
identified. Follow-up suggestions rank observed effect per declared
investigation cost.

The coupled pilot uses `SimulationWorkspace` and the public
`examples/coupled_engineering/orbital_computing.yaml` owner. Its results do not
establish battery reliability, thermal model accuracy or a spacecraft
qualification. The equation control is useful for known-answer checks, but it
does not replace the coupled run. To use the API with another solver study,
retain one observation per frozen case and provide the metric in physical
units. Missing cases remain unresolved and untested regions are never
interpolated. The battery margin is computed from the minimum battery energy
over the complete simulated window minus 20% of that case's actual configured
capacity. Replay reopens each effective configuration, summary, and resource
history, checks the owner source digest and recomputes the metric.

```python
from sim.analysis.confidence_budget import evaluate_budget, make_budget_plan
```

The plan digest binds the factors, levels, units, sources, threshold and
resource cap. Replay rejects a modified plan or an observation outside its
declared design.
