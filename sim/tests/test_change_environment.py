"""Verification fixtures for the paired environmental-change example."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.orbint.change_analysis import assess_changes
from sim.orbint.change_forecast import issue_changes

_EXAMPLE = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/change_environment.py"))
study = _EXAMPLE["study"]
run = _EXAMPLE["run"]
generate = _EXAMPLE["generate"]


@pytest.fixture(scope="module")
def paired_cases():
    return {case: run(case) for case in ("density", "impulse")}


def test_discovery_snapshot_withholds_future_values_and_keeps_station_metadata() -> None:
    early, design, later = study("density")
    early_rows = early["data"]["problem"]["measurements"]
    later_rows = later["data"]["problem"]["measurements"]
    assert early["data"]["cutoff_s"] == 600.0
    assert [row["time_s"] for row in early_rows if row["kind"] == "pv"] == [0.0, 300.0, 600.0]
    assert {row["station_id"] for row in early_rows if row["kind"] == "ground"} == {"A", "B"}
    assert all(row["measurement_semantics"] == "reduced_geometric" for row in early_rows if row["kind"] == "ground")
    assert all(row["time_s"] <= 600.0 for row in early_rows)
    assert {row["measurement_id"] for row in later_rows} - {row["measurement_id"] for row in early_rows}
    assert all(
        row["station"] == next(item["station"] for item in early_rows if item.get("station_id") == row["station_id"])
        for row in later_rows
        if row["kind"] == "ground"
    )
    assert all(item["time_s"] > early["data"]["cutoff_s"] for item in design["schedule"])


@pytest.mark.parametrize("case,expected", [("density", "drag"), ("impulse", "change")])
def test_paired_truth_cases_select_the_causal_fixed_hypothesis(paired_cases, case, expected) -> None:
    issued, report = paired_cases[case]
    comparison = report["data"]["comparison"]
    assert comparison["preferred_id"] == expected
    assert comparison["margin_nats"] >= 5.0
    assert report["data"]["used_ids"]
    assert not report["data"]["excluded"]
    assert comparison["scores"][0]["id"] == expected
    assert comparison["scores"][0]["rmse_km"] < 1.0e-5
    assert issued["data"]["visible"] == [True] * len(issued["data"]["schedule"])
    assert all(np.asarray(model["covariance_km2"]).shape == (10, 10) for model in issued["data"]["forecasts"].values())


def test_density_and_impulse_remain_distinguishable_and_cause_stays_unresolved(paired_cases) -> None:
    density = paired_cases["density"][1]["data"]
    impulse = paired_cases["impulse"][1]["data"]
    assert density["comparison"]["preferred_id"] == "drag"
    assert impulse["comparison"]["preferred_id"] == "change"
    assert not density["physical_change_candidate"]
    assert impulse["physical_change_candidate"]
    assert density["cause"] == impulse["cause"] == "unresolved"
    assert density["navigation_alternative"] == impulse["navigation_alternative"] == "open"


def test_report_is_sealed_and_reproducible() -> None:
    report = generate("drag")
    assert report == generate("density")
    assert len(report["sha256"]) == 64
    assert report["data"]["schema"] == "oel.orbint.range_change_assessment.v1"
    assert report["data"]["comparison"]["preferred_id"] == "drag"


def test_issue_and_assessment_reject_a_changed_later_snapshot() -> None:
    early, design, later = study("impulse")
    issued = issue_changes(early, design, expected_sha256=early["sha256"])
    assert (
        assess_changes(issued, later, expected_sha256=issued["sha256"], later_sha256=later["sha256"])["data"][
            "comparison"
        ]["preferred_id"]
        == "change"
    )
