# ORBINT physical hypothesis comparison

`sim.orbint.physical_hypotheses` provides a bounded comparison layer for
physical explanations that can resemble a maneuver in an orbital residual
history.  The initial library contains six controls.

| ID | Physical explanation | OEL forward owner |
| --- | --- | --- |
| `passive` | Nominal forces and no change | `PropertyArc` |
| `density_error` | Constant effective density scale | `PropertyArc` |
| `geomagnetic_history` | Density ramp to a new level | `PropertyArc` density profile |
| `area_attitude` | Drag area ramp to a new level | `PropertyArc` area profile |
| `impulsive` | One instantaneous velocity change | Shared OEL ONP plus `ManeuverSchedule` |
| `sustained_thrust` | Low thrust over a finite window | Shared OEL ONP command acceleration |

The declarations describe model mechanisms and non-claims.  They do not encode
operator intent.  The environment alternatives remain effective explanations.
Density and projected area are not separately identifiable without independent
atmospheric, attitude, or vehicle-property evidence.

## Real-study handoff

Use `score_external_predictions` when a real OD or ONP study already owns the
candidate trajectories.  It accepts a mapping from hypothesis ID to separate
fit and holdout prediction arrays, the corresponding fit and holdout
observation arrays, and a covariance per arc. Supply each arc as rows of six Cartesian
components, in the same frame and units for predictions and observations.
Use matching, strictly increasing epoch vectors with the entire holdout after
the fit. Omitting both vectors leaves chronology unchecked. A covariance
may be a vector of variances or a full positive definite matrix in epoch-major
order. Keep the arcs independent. Account for shared OD and observation
errors before treating the diagnostics as calibrated.

```python
from sim.orbint.physical_hypotheses import score_external_predictions

result = score_external_predictions(
    {
        "passive": {"fit": passive_fit, "holdout": passive_holdout, "parameter_count": 0},
        "impulsive": {"fit": burn_fit, "holdout": burn_holdout, "parameter_count": 4},
    },
    fit_observations=fit_observations,
    fit_covariance=fit_covariance,
    holdout_observations=holdout_observations,
    holdout_covariance=holdout_covariance,
    fit_times_s=fit_times_s,
    holdout_times_s=holdout_times_s,
)
```

Each fixed candidate scores the squared whitened residual plus the declared
parameter count times the natural logarithm of the number of scalar fit
observations. The chi-square upper tail uses the full scalar dimension for
fixed predictions. It is a diagnostic when parameters or noise scales were
estimated from the same observations. No correction for searching many
alternatives is applied.

The fit arc determines the BIC ranking.  Holdout scores are returned separately
and cannot promote a tied or inadequate fit.  The top-ranked fit with an insufficient
upper-tail probability returns `no_supported_hypothesis` even when another
model passes that threshold. A fit margin below
the declared threshold or an exact tie returns `ambiguous`.  Every result carries
`intent_established: false`.

## Synthetic qualification

`synthetic_case` generates Cartesian state observations through the existing OEL
forward owners.  `compare_hypotheses` searches the predeclared finite grid and
keeps fit and holdout scoring separate.  `qualify_synthetic` runs distinct
seeds within each family and pairs the noise across families. It reports
non-passive recovery, passive-null false alarms and maneuver selections
across all four nonmaneuver families. Each family submits its best grid
point on the fit arc. A within-family tie retains the first grid point.
Neither a family win nor a holdout rank establishes parameter uniqueness.

All six synthetic alternatives use the same OEL two-body, drag, SRP and RK4
integration owner.  The impulse and sustained-thrust paths alter only the
event or command input.  Zero-event controls are checked against the passive
trajectory exactly on the qualification grid. Density and area profiles
interpolate linearly from epoch zero to the declared change time, then
remain constant. The area control changes drag area only. The impulse grid
varies signed inertial Y velocity and event time. Sustained thrust varies
positive inertial Y acceleration and start time with fixed 1,200 s duration
and constant mass. Each grid therefore counts two parameters. The external
example above counts four for a free three-axis impulse plus its epoch.

The synthetic controls are qualification evidence for the comparison workflow.
They are not flight-data qualification, model validation, or an operational
false-alarm rate.  Real ORBINT studies must bind the observation operator,
force-model context, OD covariance and untouched holdout evidence separately.
