# Matched orbital-computing alternatives

This development study asks how three explicit design choices affect the
computing fixture from `examples/engineering_confidence/computing.yaml`.

- solar-array area is 500 or 700 m²
- the 150 MJ compute request is continuous or front-loaded
- thermal control monitors the limit or suspends the load after a trip

The cases share the same orbit, mass, battery capacity, initial state, output
cadence and 750 s duration. The two radiator faces are fixed at 320 m² each,
which keeps this screen near the original task's thermal boundary while
allowing the thermal-policy comparison to produce a retained event. Each case
uses the OEL
`SimulationWorkspace` owner and retains its resource histories. The screen is
the full 2 × 2 × 2 design, with eight cases and a 75 MiB estimated storage
budget.

The continuous schedule requests 250 kW from 0 to 600 s. The front-loaded
schedule requests 300 kW for the first 300 s and 200 kW for the next 300 s.
Both integrate to 150 MJ, so service fractions use a common requested-energy
denominator. The 175 kW post-burst schedule remains in the configuration for
the 600–750 s tail and is included in thermal and battery histories.

Run it from the repository root with a new or empty output directory.

```bash
python -c 'from examples.engineering_confidence.alternatives import run_alternatives; import sys; run_alternatives(sys.argv[1])' /private/tmp/oel-v150-computing-alternatives
```

The saved `summary.json` reports each case's service fraction, minimum battery
SOC, peak payload temperature, requirement dispositions, interval-integrity
checks and output directory. A malformed, overlapping or incomplete load
history is marked inconclusive and cannot produce a joint pass.

This is a paired deterministic parametric screen. Shared initial conditions
make differences useful for comparison, while preventing the cases from being
counted as independent Monte Carlo trials. The result does not establish a
confidence bound, a global optimum, a calibrated thermal model, a flight
design, or a lifetime claim. Array area is a solar-generation input. Radiator
geometry, materials and the thermal network remain fixed. Thermal protection
changes modeled service after a limit event and does not establish survivability
outside the declared resource model.
