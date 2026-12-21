# ORBINT change and phase timelines

`sim.orbint.change_timeline` is a transparent measurement-side diagnostic for
ORBINT. It detects persistent departures in a supplied residual history and
returns an auditable event/phase timeline. It does not propagate an orbit,
fit a maneuver, infer intent, or select between physical explanations. Those
questions remain open for the hypothesis and dynamics layers.

## Detector contract

```python
from sim.orbint.change_timeline import detect_changes

packet = detect_changes(
    {
        "rows": [
            {
                "time_s": 120.0,              # observation epoch
                "available_s": 135.0,          # delivery/availability epoch
                "source": "radar-1",
                "group": "independent-arc-1",
                "measurement_id": "m-120",
                "residual": 5.1,               # one common residual unit
                "sigma": 1.0,
                # optional: an explicit decision record, if one exists
                # "decision_epoch_s": 141.0,
            },
        ],
        "policy": {
            "threshold_sigma": 4.0,
            "min_change": 0.0,
            "min_persistence": 3,
            "max_gap_s": 3600.0,
            "event_merge_gap_s": 3600.0,
            "min_coverage_fraction": 0.5,
            "recurrence_min_intervals": 2,
            "recurrence_tolerance_fraction": 0.25,
            "cadence_tolerance_s": 0.0,
        },
        "cutoff_s": 3600.0,
        "metadata": {"spacecraft_id": "example"},
        "source_drop": {"sources": ["radar-1"]},
        "cadence_control": {"rows": []},
    }
)
```

`rows` must contain `time_s`, `available_s`, `source`, `group`,
`measurement_id`, `residual`, and positive `sigma`. `available_s` may be
`None`; that row is explicitly withheld because its delivery state is
unknown. `decision_epoch_s` is optional and is never synthesized from
`available_s`.

The detector freezes a normalized copy of `policy` and returns its
`policy_sha256`. It then applies the policy only to rows that were observable
at `cutoff_s`: rows after the cutoff, delivered after the cutoff, or with
unknown delivery are listed under `withheld`. The result is JSON-compatible
and contains `result_sha256` for replay identity.

## What is detected

Residuals are normalized as `residual / sigma` and compared with
`max(min_change, threshold_sigma * sigma)`. Threshold hits must persist across
`min_persistence` distinct observation epochs; multiple sources at one epoch
do not satisfy persistence by themselves. A single hit is returned as a
`point_anomaly` with `status: "abstained"`. A persistent hit is a
`persistent_departure`, subject to coverage gates.

Each event records:

- observation-time start/end and an onset bracket;
- `first_alert_s`, the first observation epoch at which persistence is
  justified;
- `first_alert_available_s`, the latest delivery time needed for the required
  epochs, so delivery reordering cannot create a non-causal alert;
- `decision_epoch_s` only when explicit decision records were provided;
- source/group and measurement identities, peak residual evidence, and
  support/coverage counts;
- `attribution: "unresolved"` plus the competing explanations
  spacecraft-change, station timing/calibration, environmental variation, and
  navigation/estimation.

The output also includes `coverage` (intervals, gaps, covered duration and
 fraction), `segments` and `phases` (transparent least-squares residual slope/intercept and
RMS for each contiguous arc), and source/group metadata breakdowns. Gaps are
never interpolated or silently treated as evidence.

## Controls and recurrence

`source_drop` reruns the same frozen detector after removing the named source
or sources. An event that disappears becomes source-dependent and is
abstained; an event that survives is still not assigned a physical cause.
Independent evidence is counted by `group`, not merely by source name. Thus
two station labels sharing one group do not become two independent arcs.

`cadence_control` is an unchanged or sampling-control packet with the same row
contract. Control event timestamps must match the primary event start/end
within `policy.cadence_tolerance_s`. A matching control abstains the primary
event and disqualifies the recurrence. A recurrence claim additionally
requires:

1. at least `recurrence_min_intervals` intervals;
2. adequate coverage and one continuous interval covering the full first-to-
   last event period;
3. an explicitly supplied cadence control with no matching event; and
4. coefficient of variation no greater than
   `recurrence_tolerance_fraction`.

Without those conditions, the packet reports a reason such as
`needs_unchanged_cadence_control`, `incomplete_period_coverage`, or
`high_dispersion`; it does not call a sampling cadence a physical cycle.

## Verification scorer

`score_changes` is intentionally separate from detection and is the only API
that accepts truth:

```python
from sim.orbint.change_timeline import score_changes

score = score_changes(
    {
        "detected": packet,
        "truth_windows": [
            {"id": "maintenance-1", "start_s": 120.0, "end_s": 260.0},
            {"id": "unobservable-1", "start_s": 900.0, "end_s": 1000.0},
        ],
        "observed_intervals": packet["coverage"]["intervals"],
        "match_tolerance_s": 0.0,
        # Or supply an exact denominator for a multi-spacecraft study:
        # "observed_spacecraft_days": 1.25,
    }
)
```

Only supported events are scored by default (`include_abstained=True` is an
explicit diagnostic option). Matching is maximum-cardinality and one-to-one;
overlap and then timing proximity break ties. Observable truth windows not
matched are `missed_windows`; windows outside the supplied observed intervals
are `unobservable_windows` and are not counted as misses. False events are
reported with `false_events_per_observed_spacecraft_day`. Overlapping observed
intervals are unioned before their duration is used as the denominator.

The verification packet exposes true positives, false positives, observable
misses, unobservable truth, first-alert errors, observed duration and the
spacecraft-day denominator. It is evidence about detector behavior, not a
qualification of an orbital dynamics model.

## Deliberate limits

This API is not a replacement for OEL propagation, OD, force/environment
comparison, controller analysis, or the targeted/brute-force hypothesis
searches. It supplies those later layers with a causal timeline and explicit
abstentions. A missing supporting source, model, or coverage interval remains
unresolved rather than becoming an asserted maneuver, phase, or intent.


Scoring uses the delivery time of the first complete persistence window.
A later window may arrive before an earlier one. Decision records dated
after the cutoff stay hidden. An unknown left bracket is null. The cadence
control must cover the same eligible epochs and sample multiplicities.

Intervals include both endpoints, so a known instant inside a detection
can match it. An explicitly empty coverage list makes every truth window
unobservable. With a bare event list and no coverage declaration the
evaluator supplies visibility through the truth window flags alone.
