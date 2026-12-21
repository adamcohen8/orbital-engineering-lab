# Native cooperative relative observations

`sim.estimation.formation_observations` is the ORBINT boundary for a
two-spacecraft RPO observation ledger. It validates the chief and deputy
identities, rectangular RIC frame, elapsed SI-second epochs, native units,
availability, and a positive-definite covariance before delegating to the
existing relative-OD solver.

An arc has one declared native mask. The supported masks are
`relative_state`, `relative_range`, `relative_range_rate`, `relative_angles`,
`relative_angles_range`, and `relative_angles_range_rate`. The angle entries
are radians, ranges are kilometres, and range rates are kilometres per second.
The mask retains the existing relative-OD angle wrapping and prediction
semantics.

```python
from sim.estimation.formation_observations import solve_native_relative_od

result = solve_native_relative_od(
    rows,
    chief_id="chief",
    deputy_id="deputy",
    measurement_model="relative_range_rate",
    issue_cutoff_s=905.0,
    fit_cutoff_s=605.0,
    dynamics_model="hcw",
    initial_guess_ric=initial_guess,
    mean_motion_rad_s=mean_motion,
    fit_duration_s=600.0,
    holdout_duration_s=300.0,
)
```

Each row contains `measurement_id`, `time_s`, `values`, `covariance`, and
`available_s`. `units`, `frame`, `chief_id`, and `deputy_id` may be repeated
per row when the source ledger carries them. The returned report includes the
source rows, native component names, observation IDs, identities, and the
availability cutoff so a result can be replayed from the same ledger.

For a retrospective check with a forecast boundary, declare both cutoffs.
`issue_cutoff_s` limits availability for the complete ledger, including
subsequently delivered holdout observations. `fit_cutoff_s` is the time
at which the prediction could have been issued. Only rows available by that
time can enter the fit. Every scored holdout epoch must be later. Supply
explicit `available_s` for rows subject to an availability check. Deriving
a velocity from neighboring positions can delay availability until the next
position. Keep the underlying position records disjoint across partitions.

Cutoffs use the original ledger clock. Durations start at the first row.
For example, with a first row at 0 s, 60 s sampling and 5 s latency, the
example fits through 600 s and scores 660 through 900 s. Inspect
`fit_observation_ids` and `holdout_observation_ids` to audit the split.
A row reserved for holdout cannot enter the fit. Without a fit cutoff the
split only tests observation epochs and does not establish availability at
forecast time.

A saved arc preserves `measurement_origin` (chief or deputy). Replaying a
packet or prepared arc checks identities, native mask, frame and origin.
An earlier caller cutoff tightens the saved cutoff. A later one cannot
relax it. For older packets missing an origin, supply it explicitly if the
deputy was observing. Otherwise the default is chief.

Mixed masks are rejected until a joint covariance contract is available.
Fit separate native arcs with a shared initial-state convention and compare
their independent holdout evidence. A range-only fit leaves scale and some
velocity directions weakly observed, so its rank and forecast diagnostics
must be reported with the result. This adapter does not infer operator intent
or claim that a bounded fit proves a deliberate maintenance policy.

The executable synthetic example is
`examples/tracking_od/formation_observations.py`.
