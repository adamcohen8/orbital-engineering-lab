# Mars-centered orbit determination

`sim.estimation.mars_od` provides a small, deterministic development fixture
for the Mars part of v1.6 study 4. It uses the native planetary ONP force plan
through `PlanetaryONP`, supports point-mass and bundled Mars GMM-2B gravity,
and keeps the estimate in the explicit `Mars/J2000/TAI` frame.

The public worked example is:

```sh
python examples/tracking_od/mars_study4.py --gravity gmm2b_static \
  --output outputs/mars-study4-synthetic.json
```

The fixture generates geometric range, one-way Doppler and local angle
observations for a synthetic remote Earth-station endpoint, a rotating Mars
surface site and a known-orbit relay. The remote endpoint is a linear state in
the Mars frame, not an Earth ephemeris. Surface site states use the selected
native Mars rotation dataset and expose station velocities. Each observation retains its
receive epoch, retarded transmit epoch, light time, covariance, site and
visibility metadata. Occulted passes are rejected unless generation is
explicitly asked to retain them for a negative control.

The following routes are available:

```python
from sim.estimation.mars_od import (
    filter_mars_tracking,
    fit_mars_tracking,
    generate_mars_observations,
    mars_od_model,
)
```

`fit_mars_tracking` performs scaled batch least squares through OEL's existing
batch solver. `filter_mars_tracking` provides EKF and UKF updates followed by
an RTS fixed-interval smoother. State corrections are estimated at the prior
epoch. Optional `mass_kg`, `cd`, `cr` and declared finite maneuver corrections
are only estimable when the data geometry and force plan make them observable;
the result exposes rank and correlation diagnostics instead of treating a
prior-dominated value as a measurement.

`compare_mars_force_models` compares native force-plan acceleration components
for point mass and GMM-2B. `independent_point_mass_propagation` is a separate
SciPy two-body control. These checks support force and truncation sensitivity;
they do not establish empirical gravity-coefficient covariance.

`station_uncertainty_sensitivity` applies a declared site offset to one
measurement and reports the projected observable change. It is a geometry
control, not a station calibration.

## Evidence boundaries

The fixture verifies signal event iteration, rotating station motion, local
angles, Mars occultation rejection, point-mass/GMM force differences, batch
recovery, EKF/UKF/RTS execution and a withheld-site score. It does not close
the real MRO case. A real-data claim still needs a qualified MRO record reader,
station and media corrections, clock and count conventions, an independent
reconstruction reference, and at least one held-out pass. The current fixture
also does not claim qualified atmospheric drag at a 300 km orbit, SRP
observability, or empirical gravity covariance.
