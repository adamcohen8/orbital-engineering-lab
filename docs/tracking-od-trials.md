# Independent OD covariance trials

`sim.estimation.od_covariance_trials` provides a reproducible synthetic
protocol for asking what a sequential OD covariance means over a bounded Earth
orbit envelope.  It uses OEL's Cartesian EKF and orbit propagator.  One member
is one independently seeded spacecraft arc.  Adjacent epochs from the same
arc never count as independent members.

Run the public protocol with a new output directory:

```bash
python examples/tracking_od/od_covariance_trials.py outputs/od-covariance-trials
```

The default run contains 100 members in each of five regimes and scores two
post-issue horizons.  It retains filtered and smoothed forecast errors and
covariances, terminal errors, member IDs, seeds, accepted and rejected counts,
force-model declarations, full internal-arc error and covariance arrays, and
the `assess_covariance` result at every internal epoch and forecast horizon.
The output
`od_covariance_trials.json` is a portable packet that can be inspected without
rerunning the estimator:

```bash
python -m sim.estimation.od_covariance_trials inspect \
  outputs/od-covariance-trials/od_covariance_trials.json
```

The regimes are LEO circular two-body, LEO inclined with matched J2, MEO with
matched J2, GEO with J2 truth and a two-body estimator, and Molniya with one
biased position observation.  The first three are consistency evidence for
their declared noise and force-model envelopes.  GEO force mismatch and the
Molniya outlier are characterization controls.  They cannot close a calibrated
or operational claim.

The protocol assumes Gaussian independent initial-estimate and measurement
draws, a Cartesian ECI state in km and km/s, a 1% family error allocation, and
at least 100 independent arcs.  Coverage is assessed separately at each
horizon and for filtered and smoothed forecasts.  The retained covariance is
the estimator covariance propagated from the issue-time state by the same
declared estimator force model.  Reference uncertainty and cross-covariance
are absent because the reference is a synthetic truth trajectory.

The packet is an evidence product.  It does not establish real receiver,
station, ephemeris, atmospheric, maneuver, or operational accuracy.  A
matched synthetic pass can support consistency for its recorded envelope while
an outlier or force-mismatch pass remains a failure characterization.
