"""As-of forecast receipts and anti-contamination controls for ORBINT H."""

from __future__ import annotations

import copy
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.orbint.delivery import delivery_packet, select_snapshot
from sim.orbint.forecast_vintage import (
    as_of_parity,
    issue_vintage,
    revise_vintage,
    verify_vintage,
)

ROOT = Path(__file__).resolve().parents[2]
generate = runpy.run_path(str(ROOT / "examples/tracking_od/long_history.py"))["generate"]


@pytest.fixture(scope="module")
def snapshots():
    problem, arrivals, _ = generate("passive", seed=173)
    archive = delivery_packet(problem, available_s=arrivals, model_available_s=0, independent_epochs=True)
    early = select_snapshot(archive, cutoff_s=7200)
    late = select_snapshot(archive, cutoff_s=7800)
    return archive, early, late


def state_product(snapshot, *, solution="filtered", state_offset=0.0, epoch=None):
    row = snapshot["data"]["problem"]["measurements"][-1]
    state = list(row["vector"])
    state[0] += state_offset
    return dict(
        state=state,
        covariance=row["covariance"],
        solution=solution,
        conditioned_through_s=row["time_s"] if epoch is None else epoch,
        object_id="target",
        epoch_jd_utc=snapshot["data"]["problem"]["epoch_jd_utc"],
        frame="EME2000",
    )


def issue(snapshot, *, product=None, auxiliary=None, mission_log=None):
    return issue_vintage(
        snapshot,
        state_product(snapshot) if product is None else product,
        expected_snapshot_sha256=snapshot["sha256"],
        auxiliary=auxiliary,
        mission_log=mission_log,
        context={"method": "synthetic_filtered", "horizon_s": 3600},
    )


def test_schema_binds_snapshot_and_filtered_state(snapshots):
    _, snapshot, _ = snapshots
    packet = issue(
        snapshot,
        auxiliary=[{"id": "weather-forecast-1", "available_s": 7200, "as_issued": True, "forecast_through_s": 14400}],
        mission_log=[{"id": "mission-log-1", "available_s": 7200, "time_s": 6000}],
    )
    data = verify_vintage(packet, expected_sha256=packet["sha256"])
    assert set(
        (
            "cutoff_s",
            "state",
            "covariance",
            "snapshot_sha256",
            "source_ids",
            "epoch_jd_utc",
            "frame",
            "object_id",
            "context",
        )
    ) <= set(data)
    assert data["snapshot_sha256"] == snapshot["sha256"]
    assert data["source_ids"] == [row["measurement_id"] for row in snapshot["data"]["problem"]["measurements"]]
    assert data["auxiliary"][0]["id"] == "weather-forecast-1"
    assert data["mission_log"][0]["id"] == "mission-log-1"


def test_future_observation_and_weather_mutations_do_not_change_old_receipt(snapshots):
    archive, snapshot, late = snapshots
    product = state_product(snapshot)
    weather = {"id": "weather-1", "available_s": 7200, "as_issued": True, "records": [{"time_s": 10_000, "value": 1.0}]}
    packet = issue(snapshot, product=product, auxiliary=[weather])
    before = copy.deepcopy(packet)
    # Mutations are made to the future/working inputs after issue.  Verification
    # of the sealed receipt must not reopen or depend on them.
    archive["data"]["problem"]["measurements"][-1]["vector"][0] += 50
    weather["records"][0]["value"] = 999.0
    assert packet == before
    assert verify_vintage(packet, expected_sha256=before["sha256"]) == before["data"]
    # A later snapshot is a different source vintage and cannot be silently
    # substituted for the issue-time snapshot.
    assert late["sha256"] != snapshot["sha256"]
    with pytest.raises(ValueError, match="snapshot|digest"):
        verify_vintage(packet, snapshot=late)


@pytest.mark.parametrize(
    "bad",
    [
        {"solution": "smoothed"},
        {"solution": "forecast"},
        {"solution": "batch"},
    ],
)
def test_future_dependent_and_unqualified_products_are_rejected(snapshots, bad):
    _, snapshot, _ = snapshots
    with pytest.raises(ValueError, match="smoothed|future|batch|as.of"):
        issue(snapshot, product=state_product(snapshot, **bad))


def test_future_conditioning_and_auxiliary_are_rejected(snapshots):
    _, snapshot, _ = snapshots
    with pytest.raises(ValueError, match="cutoff|conditioned"):
        issue(snapshot, product=state_product(snapshot, epoch=7201))
    with pytest.raises(ValueError, match="unavailable|cutoff"):
        issue(snapshot, auxiliary=[{"id": "weather-future", "available_s": 7201}])
    with pytest.raises(ValueError, match="event|cutoff"):
        issue(snapshot, mission_log=[{"id": "future-event", "available_s": 7200, "time_s": 7201}])


def test_native_continuous_records_choose_latest_filtered_prefix(snapshots):
    _, snapshot, _ = snapshots
    row = snapshot["data"]["problem"]["measurements"][-1]
    product = dict(
        solution="filtered",
        object_id="target",
        epoch_jd_utc=snapshot["data"]["problem"]["epoch_jd_utc"],
        inertial_frame="EME2000",
        records=[
            dict(time_s=row["time_s"] - 600, filtered_state=row["vector"], filtered_covariance=row["covariance"]),
            dict(time_s=row["time_s"], filtered_state=row["vector"], filtered_covariance=row["covariance"]),
            # A causal record after the issue is not selected; its presence is
            # allowed for a native continuous report, while a smoother is not.
            dict(time_s=row["time_s"] + 600, filtered_state=row["vector"], filtered_covariance=row["covariance"]),
        ],
    )
    packet = issue(snapshot, product=product)
    assert packet["data"]["state_epoch_s"] == row["time_s"]
    assert np.asarray(packet["data"]["state"]) == pytest.approx(row["vector"])

    contaminated = dict(product, solution="smoothed")
    # A deliberate smoother selection is a negative control.  Native reports
    # may retain smoothed siblings, but the caller must select filtered.
    with pytest.raises(ValueError, match="smoother|future"):
        issue(snapshot, product=contaminated)


def test_future_filtered_records_do_not_change_causal_state_product_digest(snapshots):
    _, snapshot, _ = snapshots
    row = snapshot["data"]["problem"]["measurements"][-1]
    product = dict(
        solution="filtered",
        object_id="target",
        epoch_jd_utc=snapshot["data"]["problem"]["epoch_jd_utc"],
        inertial_frame="EME2000",
        records=[
            dict(time_s=row["time_s"], filtered_state=row["vector"], filtered_covariance=row["covariance"]),
            dict(
                time_s=row["time_s"] + 600,
                filtered_state=copy.deepcopy(row["vector"]),
                filtered_covariance=copy.deepcopy(row["covariance"]),
            ),
        ],
    )
    first = issue(snapshot, product=product)
    product["records"][1]["filtered_state"][0] += 10.0
    product["records"][1]["filtered_covariance"][0][0] += 1.0
    second = issue(snapshot, product=product)
    assert second == first
    assert first["data"]["state_product_sha256"] == second["data"]["state_product_sha256"]


def test_continuous_interrupted_and_batch_as_of_parity(snapshots):
    _, snapshot, _ = snapshots
    filtered = issue(snapshot, product=state_product(snapshot, solution="filtered"))
    interrupted = issue(snapshot, product=state_product(snapshot, solution="as_of"))
    batch = issue(snapshot, product=dict(state_product(snapshot, solution="batch"), as_of=True))
    result = as_of_parity([filtered, interrupted, batch])
    assert result["status"] == "parity"
    assert result["methods"] == ["filtered", "as_of", "batch_as_of"]
    assert result["state_max_abs_error"] == 0
    assert result["covariance_max_abs_error"] == 0


def test_late_correction_is_child_and_parent_remains_verifiable(snapshots):
    _, early, late = snapshots
    parent = issue(early)
    correction = {"measurement_id": "pv-7200", "kind": "late_correction", "reason": "revised calibration"}
    child = revise_vintage(
        parent,
        late,
        state_product(late, state_offset=0.001),
        expected_parent_sha256=parent["sha256"],
        expected_snapshot_sha256=late["sha256"],
        correction=correction,
        contradictory_evidence=["residual-7200"],
        withdrawals=["old-pass-assumption"],
    )
    assert child["data"]["parent_sha256"] == parent["sha256"]
    assert child["data"]["revision"] == 1
    assert child["data"]["correction"] == correction
    assert verify_vintage(parent, expected_sha256=parent["sha256"])["cutoff_s"] == 7200
    assert verify_vintage(child, expected_sha256=child["sha256"])["cutoff_s"] == 7800
    assert parent["sha256"] != child["sha256"]


def test_digest_and_source_identity_tampering_fails_closed(snapshots):
    _, snapshot, _ = snapshots
    packet = issue(snapshot)
    altered = copy.deepcopy(packet)
    altered["data"]["source_ids"][0] = "other-measurement"
    with pytest.raises(ValueError, match="digest"):
        verify_vintage(altered, expected_sha256=packet["sha256"])
    with pytest.raises(ValueError, match="digest"):
        issue(snapshot, product=state_product(snapshot), auxiliary=[{"id": "wx", "available_s": 7200, "sha256": "bad"}])


def test_nested_future_context_and_estimates_are_withheld(snapshots):
    _, snapshot, _ = snapshots
    future = dict(id="weather", available_s=7200, records=[dict(time_s=9000, value=1.0)])
    with pytest.raises(ValueError, match="as-issued"):
        issue(snapshot, auxiliary=[future])
    with pytest.raises(ValueError, match="mission"):
        issue(snapshot, mission_log=[dict(future, as_issued=True)])
    p = state_product(snapshot)
    with pytest.raises(ValueError, match="cutoff"):
        issue(snapshot, product=dict(samples=[dict(time_s=7200, **dict(p, conditioned_through_s=9000))]))
