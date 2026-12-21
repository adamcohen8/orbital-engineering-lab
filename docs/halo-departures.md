# Near-family and open-arc controls

`sim.estimation.halo_departures` supplies the O5 controls used when a
cislunar observation arc is close to a periodic family but strict closure is
not yet supported.

`transverse_departures` resolves observed-minus-reference state errors into a
local phase projection and radial, along-track, and cross-track components.
`fit_near_family` fits one phase nuisance and bounded radial and cross-track
position and velocity departures over the complete discovery arc. The bounds
are recorded in the result, and a bound hit remains visible. This fit is a
local diagnostic around the supplied reference. It does not replace a free
state estimate.

`recurrence_diagnostics` compares one declared period using a single
continuous phase offset and interpolation. It reports the finite tested arc,
position and velocity closure, and the explicit tolerances. It cannot prove
indefinite recurrence.

`fit_open_arc` is the unconstrained control. It fits one Cartesian initial
state using OEL's existing CR3BP propagator. `compare_open_arc` scores frozen
periodic, near-family, and open-arc forecasts on a strictly future holdout.
The same holdout covariance must be supplied for every candidate.

All outputs carry `intent_established: false`. A geometric match or a better
finite-arc forecast is evidence about the tested model and horizon only. It
does not establish why a spacecraft followed that trajectory.

```python
from sim.estimation.halo_departures import (
    compare_open_arc,
    fit_near_family,
    recurrence_diagnostics,
    transverse_departures,
)

projection = transverse_departures(times, reference, observations)
near = fit_near_family(times, reference, observations, max_position_departure_km=100)
recurrence = recurrence_diagnostics(times, observations, period_s)
comparison = compare_open_arc(
    holdout_times,
    holdout_observations,
    forecast_origin_s=cutoff_s,
    candidates={"near_family": near["predictions"], "free": free_predictions},
    covariances=holdout_covariances,
)
```

The public fixture is synthetic and uses ideal circular restricted three-body
dynamics through the existing OEL owner. It is a regression control, not a
qualification result for a physical lunar ephemeris or a real mission.
