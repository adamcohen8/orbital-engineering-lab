# Recover a failed computing design

How much extra storage is needed to deliver a 600 s, 150 MJ workload while
keeping the hot node at or below 335 K and charge at or above 20%? At least
95% of the requested energy must be served. All three criteria must hold in
the same trial. Start with the [original campaign](README.md) to measure
the failure rate and inspect its limiting trials.

## Run a bounded redesign

From an activated local installation with the analysis dependencies, use
a fresh directory for each run. Start with the pilot. It exercises the
same search, audit and freeze as the full demonstration.

```bash
python -m examples.engineering_confidence.investigation run outputs/size-pilot
python -m examples.engineering_confidence.investigation verify outputs/size-pilot
```

For a prespecified statistical demonstration, allow 8 GiB of free space
and run once in a new directory. This also reproduces the original 299
trials with seed 151299, checks their energy ledger and binds the failed
assessment to the redesign. Inspect the original limiting trial in
`baseline/assessment.md`. The pilot skips this historical reproduction.

```bash
python -m examples.engineering_confidence.investigation run outputs/size-full --trials 299 --workers 4
python -m examples.engineering_confidence.investigation verify outputs/size-full
python -m sim.study inspect --confidence outputs/size-full/report --format markdown
```

The four capacities share initial charge fractions 0.85, 0.90 and 0.95.
Discovery retains the worst margin for each requirement and all original
observations. At 0.85 the illustrative results are

| Capacity (Wh) | Minimum charge | Margin above 20% (percentage points) |
|---:|---:|---:|
| 12,000 | 17.97% | −2.03 |
| 12,250 | 19.34% | −0.66 |
| 12,500 | 20.65% | +0.65 |
| 13,000 | 23.12% | +3.12 |

All four served the burst and peaked at about 328.49 K. The audit refines
thermal integration for all four at low charge. Selection takes the least
capacity passing all discovery cases. The 500 Wh change is the smallest
successful **tested** increase. Holding initial charge fraction fixed adds
425 Wh of initial stored energy at 0.85. Power limits, efficiencies,
geometry, thermal model, mass and controller remain fixed. This parametric
comparison does not establish that the added capacity fits the spacecraft.

## Worked result

The original 12 kWh campaign passed 237 of 299 trials. All 62 failures
involved charge. Trial 112 reached 17.9864%, a 2.0136 percentage point
shortfall. The selected 12.5 kWh design passed 299 of 299 fresh trials.
Trial 257 had the least charge remaining, 20.6798%. The one-sided 95%
lower bound was 99.0031%. A broader population including lower initial
charge could change this decision. The campaigns use separate draws.
Use the common discovery cases for matched differences.

One local four-worker run took about 2.5 minutes to generate the studies
and reports, using about 5.1 GiB. Timing depends on the host and storage.
The independent audit reads the frozen capacity and each effective
configuration before checking energy balance and extrema.

## Trace the evidence

1. Inspect `plan.json`, `discovery.json` and `audit.json` for the frozen
   question, inputs, requirement margins and resolution sensitivity.
2. Check `selection.json` and `holdouts.json`. Reserved charge fractions
   0.851 and 0.925 cannot choose the design. Failure stops confirmation.
3. Compare `frozen.yaml` with `confirmation/plan.json`. The configuration
   binds the selection, numerical audit and holdouts. The fresh stream
   begins at 430001 and samples the original uniform charge population.
   The two-trial pilot starts at 420001. Never pool it with the
   full run, change the design based on pilot confirmation, or retry for
   a preferred result. A subsequent redesign needs a new reserved stream.
4. Read `energy.json` for an independent reconstruction of the charge
   ledger, extrema and service. `result.json` links the selection and
   confirmation assessment to the portable `report/`. Save its report
   digest separately. Use [offline replay](../../docs/engineering-confidence.md)
   on the moved report. Keep the original tree for full raw verification.

With 299 successes out of 299 the one-sided 95% exact lower bound is
0.05 raised to 1/299, about 0.99003. One failure prevents demonstration
at this sample count. Two successes alone yield only 0.22361. This claim
is conditional on independent draws, the synthetic population and model.

For fixed-work alternatives see [solar collection, scheduling and protection](alternatives.md).
For reuse see the [scheduled imaging example](imaging_recovery.md), the
[recovery analysis](../../sim/analysis/confidence_recovery.py) and
[execution owner](../../sim/execution/confidence_recovery.py). The runner
must return measured metrics and units from its domain owner.
