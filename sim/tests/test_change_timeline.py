"""Verification of the causal ORBINT change/phase timeline contract."""

from __future__ import annotations

import copy

import pytest

from sim.orbint.change_timeline import detect_changes, score_changes


def _row(
    time_s: float,
    residual: float = 0.0,
    *,
    available_s: float | None = None,
    source: str = "source-a",
    group: str = "arc-a",
    measurement_id: str | None = None,
    decision_epoch_s: float | None = None,
) -> dict:
    row = {
        "time_s": time_s,
        "available_s": time_s if available_s is None else available_s,
        "source": source,
        "group": group,
        "measurement_id": measurement_id or f"m-{source}-{time_s}",
        "residual": residual,
        "sigma": 1.0,
    }
    if decision_epoch_s is not None:
        row["decision_epoch_s"] = decision_epoch_s
    return row


def _policy(**overrides: object) -> dict:
    policy = {
        "threshold_sigma": 4.0,
        "min_persistence": 3,
        "max_gap_s": 2.0,
        "min_coverage_fraction": 0.5,
    }
    policy.update(overrides)
    return policy


def test_persistent_departure_is_causal_and_policy_is_frozen_before_application():
    rows = [_row(float(time), 5.0 if 2 <= time <= 4 else 0.0) for time in range(7)]
    rows[-1]["available_s"] = 100.0
    request = {"rows": rows, "policy": _policy(), "cutoff_s": 5.0}
    original = copy.deepcopy(request)
    result = detect_changes(request)

    assert request == original
    assert result["policy_frozen"] is True
    assert result["input"]["withheld_count"] == 1
    assert result["events"][0]["status"] == "supported"
    assert result["events"][0]["candidate_type"] == "persistent_departure"
    assert result["events"][0]["first_alert_s"] == 4.0
    assert result["events"][0]["decision_epoch_s"] is None
    assert result["events"][0]["first_alert_available_s"] == 4.0

    # A future-delivered row cannot influence an as-of result, even if its
    # residual is changed after the detector has frozen its policy.
    changed = copy.deepcopy(request)
    changed["rows"][-1]["residual"] = 1.0e9
    assert detect_changes(changed) == result


def test_delivery_reordering_uses_the_latest_required_delivery_not_observation_order():
    rows = [
        _row(1.0, 5.0, available_s=30.0, measurement_id="a"),
        _row(2.0, 5.0, available_s=10.0, measurement_id="b"),
        _row(3.0, 5.0, available_s=20.0, measurement_id="c"),
    ]
    result = detect_changes({"rows": rows, "policy": _policy(), "cutoff_s": 30.0})
    event = result["events"][0]
    assert event["first_alert_s"] == 3.0
    assert event["first_alert_available_s"] == 30.0
    # available_s is a delivery bound.  Without an explicit decision record,
    # the detector must not invent a decision epoch.
    assert event["decision_epoch_s"] is None

    explicit = [_row(1.0, 5.0, available_s=30.0, measurement_id="a", decision_epoch_s=31.0)]
    explicit.extend(
        [
            _row(2.0, 5.0, available_s=10.0, measurement_id="b", decision_epoch_s=31.0),
            _row(3.0, 5.0, available_s=20.0, measurement_id="c", decision_epoch_s=31.0),
        ]
    )
    assert (
        detect_changes({"rows": explicit, "policy": _policy(), "cutoff_s": 30.0})["events"][0]["decision_epoch_s"]
        is None
    )
    assert (
        detect_changes({"rows": explicit, "policy": _policy(), "cutoff_s": 31.0})["events"][0]["decision_epoch_s"]
        == 31.0
    )


def test_simultaneous_measurements_preserve_scatter_about_the_mean():
    rows = [_row(1, 10, source="A"), _row(1, -10, source="B")]
    result = detect_changes(dict(rows=rows, cutoff_s=1, policy=_policy()))
    assert result["segments"][0]["fit"]["slope_per_s"] is None
    assert result["segments"][0]["residual_mean"] == 0.0
    assert result["segments"][0]["residual_rms"] == 10.0
    assert result["phases"][0]["evidence"]["residual_rms"] == 10.0


def test_point_anomaly_and_insufficient_coverage_are_abstentions():
    point = [_row(0.0), _row(1.0, 6.0), _row(2.0), _row(3.0)]
    result = detect_changes({"rows": point, "policy": _policy(), "cutoff_s": 3.0})
    assert result["events"][0]["candidate_type"] == "point_anomaly"
    assert result["events"][0]["status"] == "abstained"
    assert result["events"][0]["abstention_reason"] == "insufficient_persistence"

    sparse = [_row(0.0), _row(10.0, 5.0), _row(11.0, 5.0), _row(12.0, 5.0)]
    sparse_result = detect_changes({"rows": sparse, "policy": _policy(min_coverage_fraction=0.8), "cutoff_s": 12.0})
    assert sparse_result["coverage"]["gaps"]
    assert sparse_result["status"] == "partial"
    assert sparse_result["events"][0]["abstention_reason"] == "insufficient_coverage"


def test_source_drop_and_group_independence_do_not_create_attribution():
    rows = []
    for time in (0.0, 1.0, 2.0):
        rows.extend(
            [
                _row(time, 5.0, source="A", group="same-arc", measurement_id=f"a-{time}"),
                _row(time, 5.0, source="B", group="same-arc", measurement_id=f"b-{time}"),
            ]
        )
    result = detect_changes({"rows": rows, "policy": _policy(), "cutoff_s": 2.0, "source_drop": ["A"]})
    event = result["events"][0]
    assert result["source_drop"]["status"] == "unchanged"
    assert event["source_drop"]["survives"] is True
    assert event["support"]["independent_source_count"] == 2
    assert event["support"]["independent_group_count"] == 1
    assert event["support"]["independent_sources_present"] is False
    assert event["attribution"] == "unresolved"

    station_only = [row for row in rows if row["source"] == "A"]
    dropped = detect_changes({"rows": station_only, "policy": _policy(), "cutoff_s": 2.0, "source_drop": ["A"]})
    assert dropped["events"][0]["supported"] is False
    assert dropped["events"][0]["abstention_reason"] == "source_drop"
    assert dropped["source_drop"]["status"] == "source_dependent"


def test_recurrence_requires_persistent_events_and_cadence_control_can_disqualify_it():
    rows = [_row(float(time), 5.0 if time in (2, 3, 4, 12, 13, 14, 22, 23, 24) else 0.0) for time in range(30)]
    result = detect_changes({"rows": rows, "policy": _policy(), "cutoff_s": 29.0})
    assert result["event_count"] == 3
    assert result["recurrence"]["supported"] is False
    assert result["recurrence"]["status"] == "needs_unchanged_cadence_control"
    assert result["recurrence"]["intervals_s"] == [10.0, 10.0]
    assert result["recurrence"]["dispersion_s"] == 0.0

    control = [_row(float(time), 0.0, source="control") for time in range(30)]
    unchanged_control = detect_changes(
        {"rows": rows, "policy": _policy(), "cutoff_s": 29.0, "cadence_control": {"rows": control}}
    )
    assert unchanged_control["cadence_control"]["status"] == "no_matching_events"
    assert unchanged_control["recurrence"]["supported"] is True

    same_cadence = [
        _row(float(time), 5.0 if time in (2, 3, 4, 12, 13, 14, 22, 23, 24) else 0.0, source="control")
        for time in range(30)
    ]
    controlled = detect_changes(
        {"rows": rows, "policy": _policy(), "cutoff_s": 29.0, "cadence_control": {"rows": same_cadence}}
    )
    assert controlled["cadence_control"]["status"] == "matched"
    assert controlled["recurrence"]["supported"] is False
    assert controlled["recurrence"]["status"] == "cadence_control_match"
    assert all(event["supported"] is False for event in controlled["events"])


def test_equal_overlap_matches_the_nearest_center_regardless_of_input_order():
    distant = dict(start_s=0, end_s=100, supported=True, event_id="distant")
    near = dict(start_s=0, end_s=2, supported=True, event_id="near")
    instant = dict(start_s=1, end_s=1)
    for events in ([distant, near], [near, distant]):
        result = score_changes(dict(detected=events, truth_windows=[instant]))
        assert result["matches"][0]["event_id"] == "near"


def test_score_changes_uses_maximum_cardinality_one_to_one_matching():
    detected = [
        {"event_id": "e1", "start_s": 3.0, "end_s": 5.0, "first_alert_s": 3.0, "supported": True},
        {"event_id": "e2", "start_s": 1.0, "end_s": 4.0, "first_alert_s": 1.0, "supported": True},
        {"event_id": "false", "start_s": 7.0, "end_s": 8.0, "first_alert_s": 7.0, "supported": True},
    ]
    result = score_changes(
        {
            "detected": detected,
            "truth_windows": [
                {"id": "w1", "start_s": 1.0, "end_s": 5.0},
                {"id": "w2", "start_s": 4.0, "end_s": 8.0},
                {"id": "w3", "start_s": 20.0, "end_s": 21.0},
            ],
            "observed_intervals": [{"start_s": 0.0, "end_s": 10.0}],
            "observed_spacecraft_days": 1.0,
        }
    )
    assert result["metrics"]["true_positives"] == 2
    assert result["metrics"]["false_positives"] == 1
    assert result["metrics"]["observable_misses"] == 0
    assert result["metrics"]["unobservable_truth"] == 1
    assert {match["truth_window_id"] for match in result["matches"]} == {"w1", "w2"}
    assert result["metrics"]["false_events_per_observed_spacecraft_day"] == 1.0

    union = score_changes(
        {
            "detected": [{"event_id": "false", "start_s": 7.0, "end_s": 8.0, "supported": True}],
            "truth_windows": [],
            "observed_intervals": [{"start_s": 0.0, "end_s": 10.0}, {"start_s": 5.0, "end_s": 20.0}],
        }
    )
    assert union["metrics"]["observed_duration_s"] == 20.0


@pytest.mark.parametrize(
    "request_payload",
    [
        {"rows": [], "cutoff_s": 0.0, "truth": []},
        {"rows": [], "cutoff_s": 0.0, "unexpected": True},
        {
            "rows": [
                {
                    "time_s": 0.0,
                    "available_s": 0.0,
                    "source": "s",
                    "group": "g",
                    "measurement_id": "m",
                    "residual": 0.0,
                    "sigma": 1.0,
                    "truth": True,
                }
            ],
            "policy": _policy(),
            "cutoff_s": 0.0,
        },
        {
            "rows": [
                {
                    "time_s": 0.0,
                    "available_s": 0.0,
                    "source": "s",
                    "group": "g",
                    "measurement_id": "m",
                    "residual": 0.0,
                    "sigma": 0.0,
                }
            ],
            "cutoff_s": 0.0,
        },
    ],
)
def test_adversarial_detector_inputs_fail_closed(request_payload):
    with pytest.raises(ValueError):
        detect_changes(request_payload)


def test_unknown_scoring_fields_fail_closed():
    with pytest.raises(ValueError, match="unknown scoring"):
        score_changes({"detected": [], "truth_windows": [], "truth": []})


def test_delivery_scoring_can_use_an_earlier_complete_window():
    rows = [_row(t, 6.0, available_s=100.0 if t == 1 else t + 5.0) for t in (1, 2, 3, 4)]
    timeline = detect_changes(dict(rows=rows, policy=_policy(), cutoff_s=100.0))
    assert timeline["events"][0]["first_alert_s"] == 4.0
    assert timeline["events"][0]["first_alert_available_s"] == 9.0
    scores = score_changes(dict(detected=timeline, truth_windows=[dict(start_s=1.0, end_s=2.0)]))
    assert scores["metrics"]["first_alert_error_s"] == [8.0]
    with pytest.raises(ValueError, match="Cadence"):
        detect_changes(dict(rows=rows, policy=_policy(), cutoff_s=100.0, cadence_control=[]))


def test_irregular_drift_and_seasonal_forcing_control():
    times = [i + (i % 3) * 0.15 for i in range(62)]
    drift = [_row(t, 0.1 * t) for t in times]
    timeline = detect_changes(dict(rows=drift, policy=_policy(), cutoff_s=62.0))
    assert timeline["phases"][0]["evidence"]["fit"]["slope_per_s"] == pytest.approx(0.1)
    assert timeline["supported_event_count"] == 1
    # Seasonal forcing alone gives the same repeated departure on the control.
    import math

    forcing = [_row(t, 5.0 * math.sin(2.0 * math.pi * t / 20.0)) for t in times]
    timeline = detect_changes(dict(rows=forcing, policy=_policy(), cutoff_s=62.0, cadence_control=forcing))
    assert timeline["event_count"] >= 3 and not timeline["recurrence"]["supported"]


def test_empty_coverage_and_instantaneous_truth_windows():
    instant = dict(start_s=3.0, end_s=3.0)
    empty = detect_changes(dict(rows=[], cutoff_s=12.0, policy=_policy()))
    result = score_changes(dict(detected=empty, truth_windows=[instant]))
    assert result["metrics"]["unobservable_truth"] == 1
    assert result["metrics"]["observable_misses"] == 0
    event = dict(start_s=2.0, end_s=6.0, supported=True)
    evidence = dict(detected=[event], truth_windows=[instant], observed_intervals=[dict(start_s=1.0, end_s=9.0)])
    assert score_changes(evidence)["metrics"]["true_positives"] == 1
    assert score_changes(dict(evidence, observed_intervals=[]))["metrics"]["unobservable_truth"] == 1
    with pytest.raises(ValueError, match="boolean"):
        score_changes(dict(evidence, include_abstained="false"))


def test_source_drop_cannot_match_a_different_nearby_event():
    # One quiet sample separates the clusters. Only the second has any
    # remaining hits after A is removed.
    rows = [_row(t, 0.0 if t == 3 else 5.0, source="A" if t < 3 else "B") for t in range(7)]
    result = detect_changes(dict(rows=rows, cutoff_s=6, policy=_policy(), source_drop=["A"]))
    first, second = result["events"]
    assert not first["supported"]
    assert first["abstention_reason"] == "source_drop"
    assert first["source_drop"]["matching_event_ids"] == []
    assert second["supported"] and second["source_drop"]["survives"]
    assert result["supported_event_count"] == 1


def test_persistence_uses_one_spacecraft_at_the_delivery_cutoff():
    isolated = [dict(_row(t, 6.0), spacecraft_id=s) for t, s in enumerate("ABC")]
    with pytest.raises(ValueError, match="spacecraft_id"):
        detect_changes(dict(rows=isolated, policy=_policy(), cutoff_s=2))
    rows = [dict(_row(t, 6.0), spacecraft_id="A") for t in range(3)]
    rows.append(dict(_row(3, 6.0, available_s=10), spacecraft_id="B"))
    request = dict(rows=rows, policy=_policy(), cutoff_s=5)
    with pytest.raises(ValueError, match="spacecraft_id"):
        detect_changes(dict(request, cutoff_s=10))
    packet = detect_changes(request)
    assert packet["events"][0]["spacecraft_id"] == "A"
    assert packet["supported_event_count"] == 1
    with pytest.raises(ValueError, match="spacecraft_id"):
        detect_changes(dict(request, metadata={"spacecraft_id": "B"}))
    other = dict(start_s=0, end_s=2, spacecraft_id="B")
    with pytest.raises(ValueError, match="spacecraft_id"):
        score_changes(dict(detected=packet, truth_windows=[other]))
    score = score_changes(dict(detected=packet["events"], truth_windows=[other]))
    assert score["metrics"]["true_positives"] == 0
    assert score["metrics"]["false_positives"] == 1
    assert score["metrics"]["observable_misses"] == 1
    same = dict(other, spacecraft_id="A")
    score = score_changes(dict(detected=packet["events"], truth_windows=[other, same]))
    assert score["matches"][0]["truth_window_id"] == "truth-0002"


def test_single_match_prefers_greater_overlap_even_for_day_long_intervals():
    event = dict(event_id="e", start_s=0, end_s=86401, supported=True)
    unrelated = dict(event_id="other", start_s=400000, end_s=400001, supported=True)
    long = dict(window_id="long", start_s=0, end_s=259200)
    short = dict(window_id="short", start_s=0, end_s=86400)
    for events in ([event], [unrelated, event]):
        for windows in ([short, long], [long, short]):
            result = score_changes(dict(detected=events, truth_windows=windows))
            assert result["matches"][0]["truth_window_id"] == "long"


def test_score_coverage_preserves_window_order_and_closed_boundaries():
    observed = [
        dict(start_s=20, end_s=25),
        dict(start_s=3, end_s=7),
        dict(start_s=12, end_s=12),
        dict(start_s=0, end_s=4),
    ]
    windows = [
        dict(id="after", start_s=26, end_s=27),
        dict(id="last", start_s=25, end_s=25),
        dict(id="gap", start_s=8, end_s=11),
        dict(id="spans-point", start_s=11, end_s=13),
        dict(id="hidden", start_s=0, end_s=30, observable=False),
        dict(id="touches-start", start_s=-1, end_s=0),
        dict(id="touches-end", start_s=7, end_s=8),
        dict(id="before", start_s=-2, end_s=-1),
        dict(id="spans-all", start_s=-1, end_s=30),
    ]
    packet = dict(events=[], coverage=dict(intervals=observed))
    result = score_changes(dict(detected=packet, truth_windows=windows))
    assert [w["window_id"] for w in result["missed_windows"]] == [
        "last", "spans-point", "touches-start", "touches-end", "spans-all"
    ]
    assert [w["window_id"] for w in result["unobservable_windows"]] == [
        "after", "gap", "hidden", "before"
    ]
    assert result["metrics"]["observed_duration_s"] == 12.0
    bare = score_changes(dict(detected=[], truth_windows=windows))
    assert [w["window_id"] for w in bare["unobservable_windows"]] == ["hidden"]
