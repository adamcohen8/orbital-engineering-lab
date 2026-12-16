# Shared tracking estimator interface

`sim.estimation.tracking_estimator` is the X1 seam for Earth, planetary and
Earth–Moon CR3BP orbit determination. It owns statistical plumbing only. A
dynamics owner still supplies the deterministic force model and a measurement
owner still supplies the physical observable geometry.

## Contracts

Create one `FrameContract` for the physical state representation. It records
the center or barycenter, axes, absolute epoch label, time scale, units,
component order, normalization and transform provenance. An estimate is not
accepted without that contract.

Use `JointStateLayout` (or an existing `ODLayout`) for an arbitrary number of
six-state spacecraft blocks and scalar shared blocks such as clock offsets,
range biases or empirical acceleration scales. The transition assembled by
`layout.transition(...)` is sparse and includes each adapter's named parameter
partials. The covariance remains a complete dense matrix so spacecraft–clock,
spacecraft–spacecraft and arc cross-covariances are retained.

The preferred dynamics adapter is:

```python
class Adapter:
    def transition(self, state, from_epoch_s, to_epoch_s, *, parameters, context):
        return DynamicsStep(
            state=state_at_end,
            transition=phi,
            process_noise=q,
            event_boundaries=(...),
            parameter_sensitivities={"clock_offset": dstate_dclock},
        )
```

An existing OEL `ODTransition` shape (`state`, `stm`, `partials`,
`boundaries_s`) is also accepted. If a result omits a transition, the shared
layer uses central differences of the adapter's `propagate` method and reports
no native sensitivity claim. Dynamics owners should refine and independently
verify those steps before treating the derivative as qualified.

The native adapters already fit this boundary without a second propagator:

```python
# Mars or Sun PlanetaryONP: one adapter per six-state spacecraft block.
dynamics = {"probe": mars_or_sun_planetary_onp}

# CislunarCR3BP owns both spacecraft blocks and returns its full transition.
dynamics = cislunar_cr3bp
```

`CislunarCR3BP.transition` returns `(state, transition)`, while
`PlanetaryONP.transition` returns the OEL transition record; both forms are
normalized by the shared layer. The integration tests use the actual native
Mars, Sun and CR3BP owners and do not replace them with a test propagator.

The preferred measurement adapter is:

```python
class Measurement:
    def predict(self, state, epoch_s, observation, *, layout, context):
        return MeasurementPrediction(value, jacobian)
```

Returning only a value is allowed. The EKF then obtains a local finite-
difference Jacobian. The UKF evaluates the same prediction on sigma points.
`ObservationRecord` carries the event epoch, value, positive-definite
measurement covariance, object/arc identifier and source metadata.

Rows with a shared stochastic source can be supplied through
`ObservationCovarianceBlock(indices, covariance)`. Batch fitting whitens the
complete stacked block, including off-diagonal terms. The EKF/UKF accepts a
correlated block only when all rows share one event epoch; a cross-epoch block
is rejected rather than split into falsely independent updates.

## Estimators

`batch_estimate(problem)` fits all rows against one joint prior with the
existing scaled batch solver. The prior and posterior use the same full state
ordering. Its result contains a `JointEstimate`, data-only covariance when the
Jacobian is full rank, and observability diagnostics. A weak direction remains
visible as prior-dominated; it is not reported as a data-supported certainty.

`filter_estimate(problem, estimator="ekf" or "ukf")` returns forward records,
innovations, transitions, unscented cross-covariances and an RTS fixed-interval
smoother. Setting `break_on_events=True` makes an event boundary an explicit
smoothing segment break. The default preserves an invertible event transition
through the smoother. Filtering is chronological and therefore cannot use a
future observation.

`multi_arc_batch_estimate(...)` estimates one initial state per arc. Optional
continuity rows connect the propagated end of one arc to the next arc start.
The global posterior retains induced off-diagonal arc covariance. A process
jump is represented by a finite continuity covariance; omitting the argument
leaves arcs independent.

`multi_arc_filter_estimate(...)` is the explicit forward-only product for
separately initialized arcs. Its returned covariance is block diagonal and
its diagnostic says `continuity: not_estimated`; it must not be used as a
substitute for a joint continuity solve.

## Coordinate and covariance transforms

`FrameMap` transforms one six-state block and supplies its full 6×6 Jacobian.
`transform_joint_estimate` applies a block map to the state and both sides of
the complete covariance matrix, including untouched shared-parameter terms.
`transform_covariance(P, J, C)` returns `J P Jᵀ` and, when `C` is supplied,
the corresponding transformed cross block `J C`. The transition composition is

```text
Phi_target(t1,t0) = J(t1) Phi_source(t1,t0) J(t0)^(-1)
```

implemented with a linear solve. The map must be explicitly aligned to the
source frame; an origin or epoch mismatch is rejected. A successful transform
does not by itself authorize a measurement model or an estimator mode that
has not been independently verified for that environment.

## Evidence boundary

The module has analytic linear tests for batch, EKF, UKF, smoothing,
multi-spacecraft shared-state correlation, multiple arcs and covariance
transforms. Those tests establish statistical plumbing only. Earth, Mars,
heliocentric and CR3BP owners must still add independent dynamics fixtures,
measurement geometry, event timing, model-validity and external-reference
checks before claiming an environment is qualified.
