"""Tests for the public file-backed receiver operations example."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from examples.tracking_od.receiver_operations import (
    CAMPAIGN_SCHEMA,
    SCORE_SCHEMA,
    _sealed_write,
    canonical_digest,
    run,
    score_campaign,
)
from sim.estimation.receiver_calibration import fit_causal_receiver_calibration


def _model():
    rng = np.random.default_rng(1600)
    rows = []
    for index in range(64):
        proxy = rng.normal(size=18) + index * np.linspace(0.01, 0.03, 18)
        target = rng.normal(size=18) + proxy * 0.2
        rows.append(
            {
                "issue_id": f"development-{index}",
                "issue_time_s": float(index * 86_400),
                "proxy": proxy.tolist(),
                "target_error": target.tolist(),
            }
        )
    return fit_causal_receiver_calibration(
        rows,
        residual_estimator="sample",
        source="test-development",
        minimum_records=20,
    )


def _campaign(tmp_path: Path, *, include_truth: bool = False) -> Path:
    model = _model()
    first = date(2020, 1, 1)
    records = {}
    for index in range(6):
        day = (first + timedelta(days=index)).isoformat()
        state = [7000.0 + index, 10.0 * index, 4.0, 0.0, 7.5, 0.01]
        forecasts = {
            str(horizon): [state[0] + horizon * 0.1, state[1] + horizon, state[2], 0.0, 7.5, 0.01]
            for horizon in (1, 2, 3)
        }
        record = {
            "day": day,
            "issue_time_s": float((100 + index) * 86_400),
            "status": "available" if index != 3 else "unavailable",
            "state": state,
            "forecasts": forecasts,
            "source": {"report_sha256": f"report-{index}"},
        }
        if index == 3:
            record["reason"] = "raw report not available"
        if include_truth:
            record["errors_m"] = np.zeros((6, 3)).tolist()
        records[day] = record
    body = {
        "schema": CAMPAIGN_SCHEMA,
        "campaign": {
            "spacecraft": "test",
            "source": "test-campaign",
            "coordinate_system": "declared test coordinates",
            "horizons_h": [1, 6, 12, 24, 48, 72],
            "arrival_timestamps_available": False,
        },
        "model": model.to_mapping(include_digest=True),
        "records": records,
    }
    path = tmp_path / "campaign.json"
    _sealed_write(path, body)
    return path


def _scores(
    path: Path,
    *,
    campaign_sha256: str = "test-campaign-sha256",
    horizons: list[int] | None = None,
) -> Path:
    body = {
        "schema": SCORE_SCHEMA,
        "campaign_sha256": campaign_sha256,
        "horizons_h": horizons or [1, 6, 12, 24, 48, 72],
        "source": {"reference": "independent test reference"},
        "records": {
            (date(2020, 1, 1) + timedelta(days=index)).isoformat(): {"errors_m": np.zeros((6, 3)).tolist()}
            for index in (0, 1, 2, 4, 5)
        },
    }
    _sealed_write(path, body)
    return path


def test_file_backed_replay_resumes_and_scores_separately(tmp_path: Path):
    campaign = _campaign(tmp_path)
    output = tmp_path / "evidence"
    with pytest.raises(RuntimeError, match="stopped"):
        run(campaign, output, stop_after=2)
    assert (output / "issues/2020-01-01.json").is_file()
    result = run(campaign, output)
    assert result["metrics"]["issues_attempted"] == 6
    assert result["availability_disclosure"]["issue_records_present"] == [
        (date(2020, 1, 1) + timedelta(days=index)).isoformat() for index in range(6)
    ]
    assert result["metrics"]["rejected"] == 1
    assert result["calibration_continuity"]["source_unavailable_dates"] == ["2020-01-04"]
    assert result["calibration_continuity"]["prior_only_dates"]
    for issue in result["issues"]:
        assert "errors_m" not in issue
        assert issue["issue_time_sha256"]
        if issue["day"] != "2020-01-04":
            assert issue["issue_inputs"]["state"]
            assert issue["issue_inputs"]["forecasts"]
    campaign_sha256 = json.loads(campaign.read_text())["sha256"]
    scored = score_campaign(output, _scores(tmp_path / "scores.json", campaign_sha256=campaign_sha256))
    assert scored["issues_attempted"] == 6
    assert scored["scored_issues"] == 5
    assert scored["horizons"]["24"]["count"] == 5
    assert scored["causal_audit"]["reference_error_visibility_at_issue"] is False
    resumed = run(campaign, output)
    assert resumed["sha256"] == result["sha256"]
    assert resumed["metrics"]["storage_bytes"] == result["metrics"]["storage_bytes"]


def test_issue_packet_rejects_truth_at_issue_time(tmp_path: Path):
    path = _campaign(tmp_path, include_truth=True)
    with pytest.raises(ValueError, match="scoring fields"):
        run(path, tmp_path / "evidence")


def test_changed_campaign_cannot_resume_existing_evidence(tmp_path: Path):
    campaign = _campaign(tmp_path)
    output = tmp_path / "evidence"
    run(campaign, output)
    changed = json.loads(campaign.read_text())
    changed["campaign"]["source"] = "different"
    changed_without_digest = dict(changed)
    changed_without_digest.pop("sha256")
    changed["sha256"] = canonical_digest(changed_without_digest)
    campaign.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="campaign or protocol changed"):
        run(campaign, output)


def test_campaign_rejects_malformed_lists_and_nonmonotonic_issue_times(tmp_path: Path):
    source = json.loads(_campaign(tmp_path).read_text())
    malformed = dict(source)
    malformed.pop("sha256")
    malformed["records"] = list(malformed["records"].values()) + ["not a record"]
    malformed_path = tmp_path / "malformed-list.json"
    _sealed_write(malformed_path, malformed)
    with pytest.raises(ValueError, match="list index"):
        run(malformed_path, tmp_path / "malformed-evidence")

    nonmonotonic = json.loads(_campaign(tmp_path).read_text())
    nonmonotonic.pop("sha256")
    days = sorted(nonmonotonic["records"])
    nonmonotonic["records"][days[2]]["issue_time_s"] = nonmonotonic["records"][days[1]]["issue_time_s"]
    nonmonotonic_path = tmp_path / "nonmonotonic.json"
    _sealed_write(nonmonotonic_path, nonmonotonic)
    with pytest.raises(ValueError, match="strictly increasing"):
        run(nonmonotonic_path, tmp_path / "nonmonotonic-evidence")


def test_bad_future_row_does_not_poison_earlier_forecasts_and_gaps_are_counted(tmp_path: Path):
    source = json.loads(_campaign(tmp_path).read_text())
    source.pop("sha256")
    days = sorted(source["records"])
    future = source["records"][days[-1]]
    future["state"] = ["not numeric"]
    future["forecasts"] = {"1": ["not numeric"], "2": ["not numeric"], "3": ["not numeric"]}
    future_path = tmp_path / "bad-future.json"
    _sealed_write(future_path, source)
    result = run(future_path, tmp_path / "future-evidence")
    assert result["issues"][-2]["status"] in {"accepted", "degraded"}
    assert result["issues"][-1]["status"] == "rejected"

    with_gap = json.loads(_campaign(tmp_path).read_text())
    with_gap.pop("sha256")
    del with_gap["records"][days[3]]
    gap_path = tmp_path / "calendar-gap.json"
    _sealed_write(gap_path, with_gap)
    gap_result = run(gap_path, tmp_path / "gap-evidence")
    assert gap_result["availability_disclosure"]["calendar_gap_dates"] == [days[3]]
    assert gap_result["availability_disclosure"]["calendar_gap_count"] == 1
    assert gap_result["metrics"]["calendar_gap_count"] == 1


def test_score_packet_binds_campaign_and_horizon_order(tmp_path: Path):
    campaign = _campaign(tmp_path)
    output = tmp_path / "evidence"
    run(campaign, output)
    campaign_sha256 = json.loads(campaign.read_text())["sha256"]

    with pytest.raises(ValueError, match="campaign_sha256"):
        score_campaign(output, _scores(tmp_path / "wrong-campaign.json"))

    with pytest.raises(ValueError, match="ascending order"):
        score_campaign(
            output,
            _scores(
                tmp_path / "wrong-order.json",
                campaign_sha256=campaign_sha256,
                horizons=[1, 6, 12, 24, 72, 48],
            ),
        )
