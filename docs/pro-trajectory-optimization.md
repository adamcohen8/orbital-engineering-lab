# Trajectory Optimization

The local `sim.pro_trajectory_optimization` workflow supports deterministic
constrained trajectory design using the OEL Numerical Propagator (ONP). Its
results are bounded engineering evidence for the declared problem and model.

The [event-driven targeter](trajectory-targeting.md) provides local equality
correction. The constrained optimizer supports the following additional
capabilities.

- scaled bounded decision variables and weighted objectives;
- terminal, path, resource, equality, and inequality constraints;
- impulsive ECI/RIC burns with rocket-equation mass depletion;
- constant-thrust ECI/RIC finite burns with declared Isp and dry-mass checks;
- state-and-mass multiple shooting with explicit continuity defects;
- deterministic seeded multi-start and bounded local robustness sampling;
- SLSQP and trust-constr adapters with OEL-owned central differences;
- mandatory fresh ONP repropagation before acceptance; and
- atomic, digest-bound evidence packets with authoritative replay.

For powered planetary trajectories with multiple cooperative vehicles on one clock, use the [planetary encounter workflow](planetary-encounters.md).

## Commands

Run strict validation before solving.

```bash
python -m sim.pro_trajectory_optimization validate problem.json
```

The public local release includes solving and replay.

```bash
python -m sim.pro_trajectory_optimization solve problem.json --output outputs/my_trade
python -m sim.pro_trajectory_optimization replay outputs/my_trade
```

The retained workflow pack is under
`examples/workflows/pro_trajectory_optimization/`.

## Modeling Posture

Propagation uses the authoritative ONP owners: `OrbitPropagator` for scalar
steps and the same native RK4 kernels for eligible batched coasts. The optimizer
does not contain a substitute dynamics model. Impulsive mass is updated with the
ideal rocket equation. During a finite-burn step, mass flow is
`thrust / (Isp * g0)`, the commanded acceleration uses midpoint mass, and an
instantaneous RIC direction is rebuilt at each ONP step. A solution that falls
below dry mass is invalid.

`propagation.numeric_backend` defaults to `"rust"`, which selects native ONP
arithmetic and batches uninterrupted fixed-duration RK4 coasts in chunks of
at most 4096 steps. It preserves step order and fractional last steps. Event coasts,
finite burns and adaptive integrators retain their scalar ONP owners with the
selected backend. Missing required native history support fails before solving.
The setting binds derivatives, robustness, evidence writing and replay through
saved problem identity. Use `"python"` to select the Python reference
implementation. Sample rows compute retained Cartesian and altitude fields
with the existing elliptical-state guards. Terminal and event metrics compute
full orbital elements. Resource, optimizer,
mass/direction and constraint policy remain Python-owned.

Multiple shooting introduces seven bounded variables per node: six ECI state
components and mass. The preceding arc is propagated to the node, seven scaled
continuity defects are recorded, and the following arc starts from the node
variables. The selected solution must close every defect within its declared
tolerance during fresh repropagation.

Path constraints operate on retained ONP samples. They therefore establish the
declared sampled-time claim only; a step smaller than the phenomenon being
screened is the analyst's responsibility.

## Solver And Robustness Meaning

SLSQP is the default. `trust-constr` is retained as an independent open-source
comparison path for small validation cases. Both operate in scaled decision
coordinates. OEL computes bounded central-difference objective gradients and
constraint Jacobians, caches exact coordinate evaluations, and enforces a
declared trajectory-evaluation budget.

Multi-start samples declared bounds with a seeded NumPy generator. It improves
local search coverage but is not proof of a global optimum. Robustness applies
seeded initial-state and thrust-scale perturbations to the accepted decision
vector and reports each authoritative result. Its feasible fraction is a
bounded local stress result, not a calibrated probability of mission success.

## Validation

No paid service is required by the acceptance suite. Checked tests cover:

- a closed-form constrained impulsive target;
- a three-variable Hohmann transfer against analytic delta-v and transfer time;
- an independently configured trust-constr comparison;
- central-difference Jacobians against an analytic derivative;
- finite-burn mass flow and dry-mass rejection;
- sampled path constraints and multiple-shooting closure;
- deterministic multi-start and robustness replay; and
- evidence round-trip, inventory, digest, size, symlink, and tamper failures.

Orekit, GMAT, Tudat, or another redistributable independent implementation can
be added for broader force-model envelopes. STK or ODTK is not needed for the
implemented acceptance claim.

See [the contract](contracts/pro-trajectory-optimization-contract.md) for the
machine-facing rules and exact artifact inventory.
