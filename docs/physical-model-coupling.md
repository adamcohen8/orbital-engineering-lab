# Physical model coupling

The simulation owner chooses each interval and commits state. A
`sim.dynamics.coupling.CouplingCoordinator` freezes the declared wiring,
checks scalar port directions and units, and orders model callbacks by
dependency. Each connected input has one source. The coordinator refuses a
step larger than the smallest declared model limit. The resource owner splits
longer intervals before calling it.

- `one_way` carries a sampled output to a downstream model.
- `sequential` carries the result of an upstream interval update. Both modes
  evaluate the producer before its consumer.
- `strong` groups models under a named solver callback. The owner must provide
  the numerical method, convergence checks and every connected output.
  Missing solvers, conflicting owners and cycles between groups stop the step.

## Atmospheric heating

For satellites and rockets, enable the trajectory diagnostic and opt into
[thermal coupling](models/spacecraft-resources.md#trajectory-atmospheric-heating-coupling).
The Rust resource backend supports atmospheric transfer to the configured
receiver. Select `specs.numeric_backend: python` only for a reference comparison.

The trajectory supplies the atmospheric flow at the midpoint of each resource
substep. The selected model computes stagnation heat flux in W/m². The
receiver multiplies that flux by its area and absorption fraction to obtain
watts. The areal load and absorbed energy use the same interval widths, so
a fixed receiver obeys
`energy_j = load_j_m2 × area_m2 × absorption_fraction`.
The final power sample represents the last substep. Multiplying it by the
whole run duration is accurate only for constant heating.

Heating is one way. The model assumes a uniform input over the declared
receiver and fixed material mass. It provides no aerodynamic feedback,
ablation, or spatial heating distribution. A component temperature is evidence
about that modeled component.
