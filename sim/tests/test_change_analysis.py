"""Range comparisons with known controls and held-out clocks."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from sim.orbint.__main__ import main
from sim.orbint.change_analysis import assess_changes
from sim.orbint.change_forecast import issue_changes
from sim.orbint.change_timeline import score_changes
from sim.orbint.delivery import _seal, delivery_packet, select_snapshot

study = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/change_study.py"))["study"]


def issue(early, design):
    return issue_changes(early, design, expected_sha256=early["sha256"])


def assess(packet, later):
    return assess_changes(packet, later, expected_sha256=packet["sha256"], later_sha256=later["sha256"])["data"]


@pytest.fixture(scope="module")
def issued():
    return issue(*study()[:2])


@pytest.mark.parametrize(
    "fault,expected",
    [
        ("quiet", "passive"),
        ("weak", "passive"),
        ("clock_offset", "timing"),
        ("range_bias", "bias"),
        ("impulse", "change"),
    ],
)
def test_visible_ranges(issued, fault, expected):
    early, _, later = study(fault)
    assert early["sha256"] == issued["data"]["discovery_sha256"]
    a = assess(issued, later)
    assert len(a["used_ids"]) == 28 and not a["excluded"]
    comparison = a["comparison"]
    assert comparison["preferred_id"] == expected
    assert comparison["scores"][0]["rmse_km"] < 1e-5
    assert comparison["scores"][0]["rmse_km"] < comparison["persistence_rmse_km"]
    assert a["physical_change_candidate"] is (fault == "impulse")
    if fault != "impulse":
        assert a["without_group"]["A"]["preferred_id"] is None
    assert a["cause"] == "unresolved" and a["navigation_alternative"] == "open"
    assert not a["covariance_qualified"] and a["decision_epoch_s"] is None
    assert not a["intent_established"]


def test_correlations_and_effective_times(issued):
    assert issued["data"]["fit_through_s"] == 75.0
    assert issued["data"]["fit_ids"][-1] == "position-75"
    assert issued["data"]["schedule"][-1]["time_s"] == 345.0
    f = issued["data"]["forecasts"]
    assert f["timing"]["effective_times_s"][4:6] == [180.008, 180]
    for model in f.values():
        c = np.asarray(model["covariance_km2"])
        assert c.shape == (28, 28) and np.linalg.eigvalsh(c).min() > 0
        assert c[0, 1] != 0 and c[0, -1] != 0
        assert min(model["elevation_deg"]) >= 0
    assert f["timing"]["ranges_km"][5::2] == pytest.approx(f["passive"]["ranges_km"][5::2], abs=1e-7)


def test_partial_deliveries(issued):
    d = study("impulse")[2]["data"]
    arrivals = {k: 400.0 if k.startswith("A-") and t >= 150 else t for k, t in d["available_s"].items()}
    archive = delivery_packet(d["problem"], available_s=arrivals, model_available_s=0.0, independent_epochs=True)
    empty = assess(issued, select_snapshot(archive, cutoff_s=120.0))
    assert not empty["used_ids"] and empty["comparison"]["reason"] == "no_common_coverage"
    a = assess(issued, select_snapshot(archive, cutoff_s=345.0))
    assert len(a["excluded"]) == 14 and a["comparison"]["preferred_id"] == "change"
    assert not a["physical_change_candidate"]
    assert assess(issued, select_snapshot(archive, cutoff_s=400.0))["physical_change_candidate"]


def test_group_dependence():
    early, d, later = study("impulse")
    d["stations"][1]["group"] = "A"
    a = assess(issue(early, d), later)
    assert a["comparison"]["preferred_id"] == "change" and not a["stable_across_groups"]


def test_freeze_and_clock_integrity(issued):
    early, _, later = study()
    with pytest.raises(ValueError, match="digest"):
        assess_changes(issued, later, expected_sha256="wrong", later_sha256=later["sha256"])
    with pytest.raises(ValueError, match="later"):
        assess(issued, early)
    for name in ["A-0", "A-180"]:
        changed = deepcopy(later["data"])
        next(r for r in changed["problem"]["measurements"] if r["measurement_id"] == name)["station"]["lat_deg"] += 0.1
        with pytest.raises(ValueError):
            assess(issued, _seal(changed))
    changed = deepcopy(later["data"])
    changed["available_s"]["B-0"] = 5.0
    with pytest.raises(ValueError, match="unchanged"):
        assess(issued, _seal(changed))


def test_inadequate_and_tied(issued):
    early, d, later = study("range_bias")
    changed = deepcopy(later["data"])
    next(r for r in changed["problem"]["measurements"] if r["measurement_id"] == "A-240")["values"]["range_km"] += 5.0
    a = assess(issued, _seal(changed))
    assert not a["physical_change_candidate"] and a["comparison"]["reason"] == "best_forecast_inadequate"
    d["min_margin_nats"] = 1e8
    assert assess(issue(early, d), later)["comparison"]["reason"] == "unresolved_margin"


def test_invalid_design():
    early, d, _ = study()
    for edit in (
        dict(schedule=d["schedule"] * 2),
        dict(min_margin_nats=True),
        dict(hypotheses=d["hypotheses"][1:]),
        dict(hypotheses=[d["hypotheses"][0], dict(d["hypotheses"][1], at_s=75)]),
        dict(hypotheses=[d["hypotheses"][0], dict(id="air", kind="density", at_s=180.0, until_s=300.0, factor=2.0)]),
    ):
        with pytest.raises(ValueError):
            issue(early, dict(d, **edit))


def test_cli(tmp_path, capsys):
    early, d, later = study("impulse")

    def save(name, obj):
        p = tmp_path / name
        p.write_text(json.dumps(obj))
        return str(p)

    assert main(["issue-changes", save("early", early), save("design", d), "--sha256", early["sha256"]]) == 0
    packet = json.loads(capsys.readouterr().out)
    assert (
        main(
            [
                "assess-changes",
                save("issue", packet),
                save("late", later),
                "--sha256",
                packet["sha256"],
                "--later-sha256",
                later["sha256"],
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["data"]["physical_change_candidate"]


def test_residual_episodes_are_not_a_count_of_physical_events(issued):
    a = assess(issued, study("impulse")[2])
    t = a["timeline"]
    assert a["residual_checks"]["change"]["supported_event_count"] == 0
    assert t["events"][0]["event_bracket_s"] == [180, 195]
    assert t["events"][0]["first_alert_s"] == 225
    assert t["events"][0]["decision_epoch_s"] is None
    assert not t["recurrence"]["supported"]
    metrics = score_changes(dict(detected=t, truth_windows=[dict(start_s=180, end_s=210)]))["metrics"]
    assert metrics["true_positives"] == 1 and metrics["false_positives"] == 1
    assert metrics["observed_duration_s"] == 195
    assert metrics["false_events_per_observed_spacecraft_day"] == pytest.approx(86400 / 195)


def test_fixed_patterns_are_checked_after_station_projection(issued):
    a = assess(issued, study("impulse")[2])
    report = a["contrast_observability"]
    assert report["data_only"]["individually_supported_parameters"] == ["change"]
    assert report["nuisance_projection"]["nuisance_names"] == ["bias", "timing"]


def test_nonvisible_station_excluded_before_scoring():
    early, d, later = study("impulse")
    for snap in [early, later]:
        for row in snap["data"]["problem"]["measurements"]:
            if row.get("station_id") == "A":
                row["station"]["lon_deg"] = 75.0
    packet = issue(_seal(early["data"]), d)
    a = assess(packet, _seal(later["data"]))
    assert len(a["excluded"]) == 14
    assert {r["reason"] for r in a["excluded"]} == {"below_horizon_in_forecast"}
    assert not a["physical_change_candidate"]


def test_observability_cli(tmp_path, capsys):
    from sim.estimation.forecast_tools import main as forecast

    p = tmp_path / "design.json"
    p.write_text(
        json.dumps(
            dict(
                design=[[1.0, 2.0], [2.0, 4.0]],
                row_ids=["r1", "r2"],
                parameter_names=["area", "mass"],
                parameter_units=["m2", "kg"],
                measurement_covariance=[[1.0, 0.2], [0.2, 1.0]],
            )
        )
    )
    forecast(["observability", str(p)])
    result = json.loads(capsys.readouterr().out)
    assert result["data_only"]["physical_rank_after_nuisance_projection"] == 1
    assert result["data_only"]["individually_supported_parameters"] == []
