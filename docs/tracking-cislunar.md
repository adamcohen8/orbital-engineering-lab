# Cislunar CR3BP tracking and joint OD

`sim.estimation.cislunar_od` provides a public, synthetic tracking surface for
the Earth--Moon circular restricted three-body problem (CR3BP). It uses the
checked-in CR3BP state and variational propagators; it does not replace them.

The `CislunarCR3BP` adapter propagates two six-state spacecraft blocks in
physical rotating barycentric coordinates. It also exposes body centers and
surveyed Earth or lunar surface stations. `CislunarSensor` supports:

- directed inter-spacecraft range, range rate, and bearing;
- Earth-station or lunar-surface range, range rate, and bearing;
- optional spacecraft clock bias/drift terms and constant sensor biases;
- spherical-body visibility, elevation masks, and explicit outage intervals.

`generate_cislunar_observations` omits unavailable rows and records both the
requested count and omission reasons. It never bridges an outage. The
centralized `fit_cislunar_joint_od` path uses OEL's shared batch least-squares
solver and retains the full joint covariance when it is locally available.
`filter_cislunar_joint_od` supplies EKF and UKF forward passes plus an RTS
fixed-interval smoother. `analyze_cislunar_observability` reports data rank and
weak directions, while `assess_cislunar_ambiguity` refits multiple starting
solutions so a prior-dominated local fit is not presented as global
uniqueness. `run_cislunar_pair_study` compares the centralized joint fit with
bounded alternating local updates. Each local update uses the same shared
prior and exchanges only the latest state block; it never receives the truth
state as an anchor. `apply_cislunar_link_controls` records explicit dropped
crosslink rows and arrival delays. A separate holdout packet can be scored
with `evaluate_cislunar_solution`, including a fresh geometry/noise draw.
The distributed disposition remains `conditioned_on_shared_prior` whenever
the local data rank is deficient.

Run the worked example from the repository root:

```bash
python examples/tracking_od/cislunar_joint_od.py
```

This is an ideal-model research control. It does not validate J2000 alignment,
Earth orientation, lunar ephemerides, light time, media corrections, station
hardware, or an operational tracking network. A crosslink-only pair retains
absolute translation/clock weak directions; the example reports those
directions instead of treating a full-rank prior-augmented covariance as
data-only observability. Ephemeris-based cislunar OD and external-reference
comparison remain separate qualification work.
