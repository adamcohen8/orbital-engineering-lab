# Pro Trajectory Optimization Contract

Optional `propagation.numeric_backend` accepts `rust` (default) or `python`.
The normalized problem identity binds the selected backend to optimization,
finite differences, robustness, evidence writing and replay. The Rust backend
requires native history support before execution. Uninterrupted fixed-duration RK4 coasts use existing zonal history
kernels in 4096-step chunks. Scalar event/burn/adaptive owners retain their
policies and selected backend. Sample validity checks, ordered integration
widths are preserved.

## Versioned Records

- Problem: `oel.trajectory_optimization_problem.v1`
- Evidence summary: `oel.trajectory_optimization_evidence.v1`
- Packet manifest: `oel.trajectory_optimization_manifest.v1`

Unknown fields, nonfinite numbers, invalid bounds, unsupported segments,
unsupported metrics, duplicate names, and unbounded resource counts fail
closed during normalization. Normalized JSON is hashed with sorted keys and
compact separators.

## Supported Problem Surface

Segments are ordered and uniquely named:

- `coast`: a positive `duration_s`, or a bounded state-event stop;
- `impulsive_burn`: a three-component ECI or RIC delta-v; or
- `finite_burn`: positive thrust, duration, and Isp plus a nonzero ECI or RIC
  direction.

User variables can control coast or finite-burn duration, finite-burn thrust
and direction components, and impulsive-burn components. Every variable has a
finite initial value, finite lower/upper bounds, and a positive scale.

Objectives are weighted, scaled terminal or resource metrics. Constraints may
be terminal, path, or resource scoped and declare either equality or lower and
upper bounds. Equality acceptance uses its tolerance; inequalities use their
scale for the solver and their tolerance for final disposition.

Each shooting node adds six ECI state components and mass to the decision
vector. Position, velocity, and mass each carry a bound span, solver scale, and
continuity tolerance.

## Acceptance Semantics

An optimizer return code is not acceptance. OEL selects only candidates whose
authoritative evaluation satisfies every declared constraint. It then creates
a new evaluator and repropagates the exact selected physical decision vector.
Only a constraint- and defect-satisfying fresh repropagation receives
`status: converged`.

Other terminal statuses are `infeasible`, `non_convergent`,
`budget_exhausted`, and `repropagation_failed`. Individual candidates preserve
their start index, solver disposition, message, iteration count, objective,
feasibility, and physical decision vector.

## Evidence Packet

A packet is created atomically in an absent directory and contains exactly:

- `normalized_problem.json`
- `trajectory_optimization_summary.json`
- `trajectory_optimization_trajectory.csv`
- `trajectory_optimization_constraints.csv`
- `trajectory_optimization_candidates.csv`
- `trajectory_optimization_robustness.csv`
- `trajectory_optimization_manifest.json`

The manifest binds every non-manifest file by relative name, SHA-256, and byte
length. Replay rejects unexpected or missing files, duplicate inventory rows,
symlinks, non-files, files above 50 MB, packets above 100 MB, digest changes,
problem-hash changes, and authoritative repropagation differences.

## Local Runtime And Development Materials

The public local release includes the optimizer, this contract and the [workflow guide](../pro-trajectory-optimization.md). The packaged examples support validation, solving and replay.

## Non-Claims

The contract does not provide collocation, global-optimum proof, calibrated
uncertainty probabilities, atmospheric or propulsion qualification,
operational conjunction avoidance, maneuver authorization, or flight
qualification. Constant direction over one finite-burn ONP step and sampled
path constraints must be bounded through step-size convergence for the study
at hand.
