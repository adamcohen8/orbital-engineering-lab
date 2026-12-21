# Joint formation arcs and multi-arc replay

`sim.estimation.formation_arcs` is the read-only engineering seam for an
ORBINT formation question.  It consumes states and covariance blocks produced
by an estimator; it does not run orbit determination, propagate a force model,
attribute a maneuver or smooth over a missing observation interval.

## Relative state and covariance

Use `project_relative_state(chief, deputy, joint_covariance, frame=...)` with
the complete ordered state

```text
x = [chief position, chief velocity, deputy position, deputy velocity]
```

For a fixed EME2000 result, the relative state is `J x`, where
`J = [-I I]`, and the covariance is exactly `J P Jᵀ`.  Consequently, shared
translation errors cancel when the chief/deputy cross block is present.  The
same cross block must not be dropped merely because each spacecraft has a
valid marginal covariance.

For a RIC result, the chief defines the radial, in-track and cross-track axes.
The owner evaluates the local 6×12 Jacobian numerically from the checked-in
frame transform and returns `J P Jᵀ`.  Chief position and velocity uncertainty
therefore affects both the relative state and its covariance.  This is a
first-order covariance product around one state, not a claim of nonlinear
coverage; use Monte Carlo or an independently qualified estimator when the
uncertainty is large enough for the axes to rotate materially.

## Arc request

`inspect_joint_arcs` accepts a JSON-safe request with:

```yaml
schema: oel.joint_arcs.v1
epoch_utc: 2026-01-01T00:00:00Z
frame: EME2000
output_frame: RIC                 # optional; RIC is the default
objects: [chief, deputy]          # covariance order and roles
roles: {chief: chief, deputy: deputy}  # optional, must agree with objects
cutoff_s: 3600
arcs:
  - id: arc-0
    objects: [chief, deputy]
    time_s: 0
    available_s: 0
    chief: [7000, 0, 0, 0, 7.5, 1]
    deputy: [7001, 1, 0, 0, 7.501, 1]
    joint_covariance: [[...], ...]  # 12×12, post-boundary covariance
    sources: [navigation-solution, tracking-arc-0]
    source_roles: {navigation-solution: state, tracking-arc-0: clock}
    nuisance: {clock_bias_s: 0.0002, station_bias_km: [0.01, 0, 0]}
    boundary: {kind: initial}
```

Each accepted row keeps its source identities, optional source-role and
nuisance metadata, object order, post-boundary covariance and relative
projection.  `available_s` must be no earlier than `time_s`; rows delivered
after the cutoff are reported in `deferred_arcs` and are not read.

The first accepted row has `boundary.kind: initial`.  A `gap` or `reset` row
supplies a new `joint_covariance` and explicitly records a discontinuity.  A
`gap` produces a typed `missing_intervals` entry; a `reset` produces a typed
`reset_intervals` entry.  The historical `unsupported_intervals` key remains
as an alias for both lists for compatibility.  Neither kind is interpolated.

Continuous, impulse and finite-burn boundaries extend the immediately prior
row:

```yaml
boundary:
  kind: finite_burn
  parent: arc-0
  participant: deputy        # required for impulse and finite_burn
  transition: [[...], ...]   # 12×12 F
  noise: [[...], ...]        # 12×12 Q
  cross: [[...], ...]        # optional Cov(x_k, w_k)
  pre_joint_covariance: [[...], ...]  # optional consistency assertion
  pre_state:                  # optional event-side state preservation
    chief: [...]
    deputy: [...]
```

The post-boundary covariance is computed as

```text
P⁺ = F P⁻ Fᵀ + F C + Cᵀ Fᵀ + Q
```

where `C = Cov(x⁻, w)`.  The full block covariance of `[x⁻, w]` is checked
for positive semidefiniteness, so a cross term cannot silently create a
nonphysical result.  A supplied `pre_state` is projected with `P⁻` and kept as
`pre_relative`; the row's `chief` and `deputy` are always the post-boundary
states.  Boundary details retain the transition, process noise, participant,
event and reset metadata.

## Example

`examples/tracking_od/formation_arcs.py` builds a small synthetic chief/deputy
replay with a shared error, a continuous transition and source metadata:

```bash
./.venv/bin/python examples/tracking_od/formation_arcs.py
```

The example is intentionally synthetic.  It demonstrates contract and
covariance semantics; it does not qualify real-mission OD accuracy.

## Verification and limits

`sim/tests/test_formation_arcs.py` checks direct fixed-frame block algebra,
common-mode cancellation, rotating-frame covariance against nonlinear draws,
cross-covariance transport, chief/deputy role swaps, continuity and reset
boundaries, source ownership, deferred data, and malformed requests.  The
tests establish engineering replay behavior only.  External reference
accuracy, a station/clock physical measurement model, and deep-space forecast
qualification remain outside this v1.7 read-only owner.

Use `project_formation_arc` with the joint request and its canonical
`expected_sha256` to build the `discovery` arc for a formation structure fit.
Preserve the sealed projection as a source record. This conversion requires
a complete continuous segment and independent process increments. It carries
the state transition across epochs before projecting both objects' errors
into RIC. A fresh confirmation arc must be independent of the discovery arc.
A trajectory obtained by propagating the same estimate into the future is
ineligible as confirmation.
