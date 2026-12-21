# Relative-formation intervention assessment

`sim.estimation.formation_interventions` provides the O3 assessment for a
relative-orbit history. It separates four questions that are easy to conflate.

1. What relative geometry is present in the measurements?
2. Does a declared feedback policy predict an independent transition better
   than natural motion or an unrelated correction?
3. Do repeated corrections reduce departure from the same reference band?
4. Is the geometry achieved within the declared tolerance?

The assessment accepts two independent Cartesian RIC arcs. The discovery arc
ends before the confirmation arc begins. Its last relative state seeds every
candidate, and no confirmation sample is refit. Candidates are explicit
`natural_motion`, `apparent_change`, `unrelated_correction`, `acquisition`,
`maintenance`, and `reconfiguration` models. The HCW propagator and the
checked-in `HCWPDController` supply the dynamics and feedback predictions.

```python
from sim.estimation.formation_interventions import compare_intervention_hypotheses

report = compare_intervention_hypotheses(
    discovery={"times_s": [0, 100, 200], "states": discovery_states,
               "covariance": covariance_6x6},
    confirmation={"times_s": [300, 400, 500], "states": confirmation_states,
                  "covariance": covariance_6x6},
    mean_motion_rad_s=0.0011,
    target_state_ric=[0, 0, 0, 0, 0, 0],
    candidates=("natural_motion", "acquisition", "maintenance"),
    settings={
        "acquisition": {"max_accel_km_s2": 1e-7},
        "maintenance": {"max_accel_km_s2": 1e-7},
        "geometry_tolerance_km": 1.0,
    },
)
```

`report["geometry"]`, `report["acquisition"]`, `report["maintenance"]`, and
`report["achieved"]` remain separate. The overall `outcome` is
`supported_within_model_set`, `ambiguous`, or `no_supported_hypothesis` based
on the declared score margin and upper-tail gate. An adequate policy forecast
does not establish operator intent. A single improvement is reported as
compatible with acquisition and remains unresolved against maintenance until
an independent correction opportunity is available.

Confirmation times are absolute elapsed times from the declared epoch. The
propagator subtracts the final discovery time before advancing the seed. The
final discovery covariance is transported through each frozen predictor and
added to the confirmation covariance. The report records
`seed_covariance_included` and its trace so a score cannot silently treat the
chief-relative seed as exact.

`attribute_event` compares chief, deputy, both-spacecraft, and unknown
relative-impulse explanations. Supply the relative state immediately before
the impulse and the observation taken `elapsed_s` seconds later. The predictor
applies the event before coasting. Supply the full six-component residual
covariance at the observation epoch, including propagated initial uncertainty
when relevant. A participant must win by the declared margin and pass the
absolute upper-tail check (default 0.01). If all predictions fail, the
outcome is `no_supported_hypothesis`. A winning null control cannot identify
a participant.

Use `delta_v_ric` for a proposed per-spacecraft impulse, or supply separate
chief and deputy impulses. A measured `relative_delta_v_ric` alone cannot
attribute the event. If multiple participant combinations have the
same relative effect, the result is `relative_only`. A relative history cannot
identify which spacecraft moved without an independent absolute solution or
other maneuver evidence.

By default the sampled feedback models update their command at the seed time
and each subsequent observation. For a known command schedule, set
`control_times_s` in the acquisition, maintenance or reconfiguration settings.
List the strictly increasing absolute update epochs **after** the seed and
**before** the final observation. The seed is the discovery cutoff, or the
switch time for reconfiguration. The first command is implicit. An empty list
holds it throughout the arc. For example, given a cutoff of 200 s and
measurements at 300 and 600 s, set `control_times_s=[300, 400, 500]` to model
100 s feedback through the gap. The score records explicit updates and uses
the same schedule for covariance transport. No measurement is added in the
gap. Declare this schedule before scoring and compare alternatives when the
actual cadence is uncertain.

The target is a rectangular RIC state at the discovery cutoff. The comparison
propagates it with the same HCW dynamics used by the feedback controller.
`geometry.reference_history_ric` records the reference at each confirmation
epoch. Achievement compares the final measurement with the final reference.

Maintenance evidence requires at least two nonzero, temporally matched events.
Each event needs a measurement strictly before and strictly after it. Position
is continuous at an impulse. Two reports sharing a nearest sample or overlapping
the same interval cannot establish two corrections. The report retains
`maintenance.event_matches` with the brackets and reasons for excluded events.
The default maximum spacing is 1.5 times the lower median confirmation spacing.
For irregular tracks, set `settings.maintenance.max_event_gap_s` to the longest
interval over which a correction can be resolved. An interval alone cannot
establish that an impulse caused the reduction in position error.
Zero-magnitude placeholders and events that fall inside an unresolved gap do
not count. The maintenance disposition is supported only when the maintenance
predictor wins the independent confirmation comparison with the declared
margin. Repeated geometry improvement by itself remains ambiguous.

Portable requests use `oel.orbint.formation_intervention_request.v1` and bind a
distinct chief and deputy in that order. The output is
`oel.orbint.formation_intervention_report.v1`. The request digest and the two
arc digests are retained for replay.

## Scope and limits

This is a conditional synthetic relative-PV comparison. It does not estimate
an operator's motivation, prove a controller was onboard, resolve an event
inside a measurement gap, or qualify long-term formation stability. Chief
uncertainty, force-model mismatch, event-time uncertainty, native range or
angle measurements, and nonlinear two-spacecraft ONP verification remain
separate qualification work. A passive look-alike is expected to match the
geometry without earning an active-control finding.
