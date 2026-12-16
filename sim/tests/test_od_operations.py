"""Contract tests for the durable OD operations boundary."""

from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.od_operations import OperationError, OperationLedger, core

POLICY = {
    "max_age_s": 100.0,
    "max_position_sigma_m": 100.0,
    "max_rejected_fraction": 0.2,
}


def _report():
    p = (np.eye(6) * 1.0e-4).tolist()
    return {
        "records": [
            {
                "time_s": float(t),
                "measurement_accepted": True,
                "measurement_dimension": 1,
                "innovation": [0.0],
                "nis": 1.0,
                "filtered_state": [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0],
                "filtered_covariance": p,
            }
            for t in (0.0, 10.0, 20.0)
        ],
        "accepted_count": 3,
        "identifiability": {
            "dimension": 6,
            "data_rank": 6,
            "parameter_claim_gate_passed": True,
            "weak_estimated_parameters": [],
        },
        "quality_gates": {
            "covariance_symmetric_psd": True,
            "slr_above_horizon": True,
            "evidence_status": "ready_for_statistical_campaign",
        },
        "holdout": [],
    }


def _install_fake_runner(monkeypatch):
    counter = {"index": -1}
    committed = {}

    def fake_runner(problem, output, *, append=False):
        counter["index"] += 1
        output.mkdir(parents=True, exist_ok=True)
        pointer = {"index": counter["index"], "revision": f"revision-{counter['index']:06d}"}
        (output / "current.json").write_text(json.dumps(pointer))
        return _report()

    monkeypatch.setattr(core, "run_continuous_tracking_od", fake_runner)
    monkeypatch.setattr(core, "source_identity", lambda: {"test": "fixed"})
    monkeypatch.setattr(core, "_estimator_parent", lambda root: None)
    monkeypatch.setattr(core, "_committed_estimator", lambda request, stage, root: committed.get(stage.name))
    monkeypatch.setattr(
        core, "_record_estimator_commit", lambda result, stage, root: committed.__setitem__(stage.name, result)
    )
    return counter


def _problem():
    return {"schema": "test", "fit_through_s": 20.0, "measurements": []}


def test_issue_preserves_accepted_pointer_when_later_operation_is_rejected(tmp_path, monkeypatch):
    _install_fake_runner(monkeypatch)
    ledger = OperationLedger(tmp_path / "ledger")
    accepted = ledger.issue(_problem(), policy=POLICY)
    assert accepted["disposition"]["disposition"] == "accepted"
    accepted_review = tmp_path / "ledger/operations/operation-000000/engineer-review.json"
    assert accepted_review.is_file()
    accepted_manifest = json.loads((tmp_path / "ledger/operations/operation-000000/manifest.json").read_text())
    assert accepted_manifest["engineer_review_sha256"] == json.loads(accepted_review.read_text())["sha256"]
    rejected = ledger.issue(
        _problem(),
        append=True,
        policy={**POLICY, "max_position_sigma_m": 1.0},
    )
    assert rejected["disposition"]["disposition"] == "rejected"
    rejected_review = tmp_path / "ledger/operations/operation-000001/engineer-review.json"
    assert rejected_review.is_file()
    rejected_data = json.loads(rejected_review.read_text())["data"]
    assert rejected_data["quality"]["disposition"] == "rejected"
    assert rejected_data["previous_issue"]["status"] == "available"
    assert rejected_data["previous_issue"]["previous"]["operation"] == "operation-000000"
    assert "terminal_forecast_position_rss_sigma_m" in rejected_data["previous_issue"]["previous"]
    from sim.review.od_engineer import review_solution

    assert review_solution(
        tmp_path / "ledger/operations/operation-000001"
    )["sha256"] == json.loads(rejected_review.read_text())["sha256"]
    state = ledger.verify()
    assert state["operations"] == 2
    assert state["issued"]["operation"] == "operation-000000"
    assert state["current"]["operation"] == "operation-000001"


def test_interrupted_operation_is_pending_and_can_resume(tmp_path, monkeypatch):
    counter = _install_fake_runner(monkeypatch)
    ledger = OperationLedger(tmp_path / "ledger")
    original = core.run_continuous_tracking_od

    def interrupted(*args, **kwargs):
        raise RuntimeError("simulated interruption")

    monkeypatch.setattr(core, "run_continuous_tracking_od", interrupted)
    with pytest.raises(RuntimeError):
        ledger.issue(_problem(), policy=POLICY)
    assert ledger.verify()["pending"] == ["operation-000000"]
    with pytest.raises(OperationError, match="requires resume"):
        ledger.issue(_problem(), policy=POLICY, label="different_request")
    monkeypatch.setattr(core, "run_continuous_tracking_od", original)
    resumed = ledger.resume()
    assert resumed["operation"] == "operation-000000"
    assert ledger.verify()["pending"] == []
    assert counter["index"] == 0


def test_corrupt_result_is_rejected_by_ledger_verification(tmp_path, monkeypatch):
    _install_fake_runner(monkeypatch)
    ledger = OperationLedger(tmp_path / "ledger")
    ledger.issue(_problem(), policy=POLICY)
    result = tmp_path / "ledger/operations/operation-000000/result.json"
    result.write_text(result.read_text() + "\n")
    with pytest.raises(OperationError, match="result receipt"):
        ledger.verify()


def test_forecast_request_is_retained_in_operation_identity(tmp_path, monkeypatch):
    _install_fake_runner(monkeypatch)

    def fake_forecast(problem, report, times):
        p = (np.eye(6) * 1.0e-4).tolist()
        return [{"time_s": t, "state": [7000.0, 0, 0, 0, 7.5, 0], "covariance": p} for t in times]

    monkeypatch.setattr("sim.od_operations.forecast.forecast_samples", fake_forecast, raising=False)
    ledger = OperationLedger(tmp_path / "ledger")
    result = ledger.issue(_problem(), policy=POLICY, forecast_times_s=[30.0, 40.0], issued_at_s=20.0)
    assert [x["time_s"] for x in result["result"]["operational_ephemeris"]] == [30.0, 40.0]
    request = json.loads((tmp_path / "ledger/operations/operation-000000/request.json").read_text())
    assert request["issued_at_s"] == 20.0
    assert canonical_digest(request["policy"]) == canonical_digest(POLICY)


def test_quality_disposition_does_not_drop_incomplete_or_implicit_forecasts():
    result = _report()
    result["holdout"] = [{"time_s": 30.0, "state": [7000.0, 0, 0, 0, 7.5, 0]}]
    with pytest.raises(ValueError, match="ephemeris samples"):
        core._quality_disposition(result, POLICY, issued_at_s=20.0)

    covariance = (np.eye(6) * 1.0).tolist()
    result["holdout"] = [{"time_s": 30.0, "state": [7000.0, 0, 0, 0, 7.5, 0], "covariance": covariance}]
    # An explicit empty forecast request must not silently re-enable the
    # estimator holdout as an operational forecast.
    disposition = core._quality_disposition(result, POLICY, issued_at_s=20.0, ephemeris=[])
    assert disposition["disposition"] == "accepted"


def test_tampered_current_pointer_is_rejected_before_append(tmp_path, monkeypatch):
    _install_fake_runner(monkeypatch)
    ledger = OperationLedger(tmp_path / "ledger")
    ledger.issue(_problem(), policy=POLICY)
    pointer = tmp_path / "ledger/current-operation.json"
    value = json.loads(pointer.read_text())
    value["label"] = "tampered"
    pointer.write_text(json.dumps(value))
    with pytest.raises(OperationError, match="current operation pointer digest"):
        ledger.issue(_problem(), append=True, policy=POLICY)


def test_missing_issued_pointer_is_reported_and_repaired_before_append(tmp_path, monkeypatch):
    _install_fake_runner(monkeypatch)
    ledger = OperationLedger(tmp_path / "ledger")
    ledger.issue(_problem(), policy=POLICY)
    (tmp_path / "ledger/issued.json").unlink()
    with pytest.raises(OperationError, match="issued operation pointer is missing"):
        ledger.verify()
    ledger.issue(_problem(), append=True, policy=POLICY)
    assert ledger.verify()["issued"]["operation"] == "operation-000001"


def test_estimator_commit_is_recovered_without_duplicate_assimilation(tmp_path, monkeypatch):
    ledger = OperationLedger(tmp_path / "ledger")
    problem = _problem()
    report = _report()
    source = {"test": "fixed"}
    manifest = {
        "schema": "fake-estimator",
        "problem_sha256": canonical_digest(problem),
        "sources": source,
        "revision": "revision-000000",
    }
    revision = tmp_path / "ledger/estimation/revision-000000"
    revision.mkdir(parents=True)
    result_path = revision / "result.json"
    result_path.write_text(json.dumps(report, sort_keys=True))
    calls = {"runner": 0}
    committed = {"value": False}

    def fake_runner(request, output, *, append=False):
        calls["runner"] += 1
        output.mkdir(parents=True, exist_ok=True)
        (output / "current.json").write_text(json.dumps({"index": 0}))
        committed["value"] = True
        raise RuntimeError("process died after estimator commit")

    def published(root):
        if not committed["value"]:
            raise ValueError("estimator has not committed")
        return manifest, problem

    monkeypatch.setattr(core, "source_identity", lambda: source)
    monkeypatch.setattr(core, "run_continuous_tracking_od", fake_runner)
    monkeypatch.setattr(core, "_published_revision", published)
    monkeypatch.setattr(core, "_expected_estimator_problem", lambda request, stage: problem)
    with pytest.raises(RuntimeError, match="after estimator commit"):
        ledger.issue(problem, policy=POLICY)

    def committed_runner(*args, **kwargs):
        calls["runner"] += 1
        raise AssertionError("estimator was assimilated twice")

    monkeypatch.setattr(core, "run_continuous_tracking_od", committed_runner)
    resumed = ledger.issue(problem, policy=POLICY)
    assert resumed["disposition"]["disposition"] == "accepted"
    assert calls["runner"] == 1


def test_estimator_recovery_rejects_same_problem_from_unrelated_revision(tmp_path, monkeypatch):
    source = {"test": "fixed"}
    monkeypatch.setattr(core, "source_identity", lambda: source)
    ledger = OperationLedger(tmp_path / "ledger")
    request = {
        "action": "issue",
        "append": False,
        "label": "test",
        "policy": POLICY,
        "forecast_times_s": None,
        "issued_at_s": 20.0,
        "problem": _problem(),
    }
    fd = ledger._lock()
    try:
        _number, stage, _request = ledger._begin(request)
    finally:
        ledger._unlock(fd)

    revision = tmp_path / "ledger/estimation/revision-000001"
    revision.mkdir(parents=True)
    result = {"records": []}
    result_path = revision / "result.json"
    result_path.write_text(json.dumps(result), encoding="utf-8")
    manifest = {
        "schema": "fake-estimator",
        "problem_sha256": canonical_digest(_problem()),
        "sources": source,
        "revision": "revision-000001",
        "parent": "unrelated-parent",
    }
    monkeypatch.setattr(core, "_published_revision", lambda root: (manifest, _problem()))
    monkeypatch.setattr(core, "_expected_estimator_problem", lambda request, stage: _problem())
    with pytest.raises(OperationError, match="parent changed"):
        core._committed_estimator(request, stage, ledger.estimation_root)


def test_replay_refuses_corrupt_operation_receipts(tmp_path, monkeypatch):
    _install_fake_runner(monkeypatch)
    ledger = OperationLedger(tmp_path / "ledger")
    ledger.issue(_problem(), policy=POLICY)
    result = tmp_path / "ledger/operations/operation-000000/result.json"
    result.write_text(result.read_text() + "\n")
    called = {"replay": False}

    def replay(*args, **kwargs):
        called["replay"] = True
        return {"status": "replay_verified"}

    monkeypatch.setattr(core, "replay_continuous_tracking_od", replay)
    with pytest.raises(OperationError, match="result receipt"):
        ledger.replay(tmp_path / "replay")
    assert called["replay"] is False


def test_verification_rejects_deleted_ancestor_from_completed_history(tmp_path, monkeypatch):
    _install_fake_runner(monkeypatch)
    ledger = OperationLedger(tmp_path / "ledger")
    ledger.issue(_problem(), policy=POLICY)
    ledger.issue(_problem(), append=True, policy=POLICY)

    shutil.move(tmp_path / "ledger/operations/operation-000000", tmp_path / "archived-operation-000000")
    with pytest.raises(OperationError, match="missing or reordered index"):
        ledger.verify()


def test_advisory_lock_is_released_by_owner_and_lock_inode_is_retained(tmp_path):
    first = OperationLedger(tmp_path / "ledger")
    second = OperationLedger(tmp_path / "ledger")
    descriptor = first._lock()
    try:
        with pytest.raises(OperationError, match="another OD operations writer"):
            second._lock()
    finally:
        first._unlock(descriptor)
    assert os.path.isfile(tmp_path / "ledger/.operations.lock")
    descriptor = second._lock()
    second._unlock(descriptor)


def test_can_issue_flag_cannot_override_nonaccepted_status(tmp_path, monkeypatch):
    _install_fake_runner(monkeypatch)
    monkeypatch.setattr(
        core,
        "_quality_disposition",
        lambda *args, **kwargs: {"disposition": "degraded", "can_issue": True, "evidence": {}},
    )
    ledger = OperationLedger(tmp_path / "ledger")
    result = ledger.issue(_problem(), policy=POLICY)
    assert result["disposition"]["can_issue"] is True
    assert not (tmp_path / "ledger/issued.json").exists()
    review_path = tmp_path / "ledger/operations/operation-000000/engineer-review.json"
    assert review_path.is_file()
    manifest = json.loads((review_path.parent / "manifest.json").read_text())
    review = json.loads(review_path.read_text())
    assert review["data"]["quality"]["disposition"] == "degraded"
    assert manifest["engineer_review_sha256"] == review["sha256"]
