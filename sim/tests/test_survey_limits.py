"""Local S4 resource caps for resumable policy surveys."""

from __future__ import annotations

import pytest

from sim.orbint import survey, survey_design

from .test_policy_survey import _inputs


def _plan(*, budget_pairs=8):
    inputs, selection, confirmation = _inputs(mode="targeted", budget_pairs=budget_pairs)
    return survey_design.compile_survey(**inputs), selection, confirmation


def _step(root, state, action, **extra):
    args = dict(root=str(root), handle=state["handle"], generation=state["generation"])
    args.update(extra)
    return survey.dispatch(action, args)


def test_batch_cap_closes_after_one_durable_work_unit(tmp_path):
    plan, selection, _confirmation = _plan()
    state = survey.start(str(tmp_path), plan, plan["sha256"], limits={"max_batches": 1})
    assert state["resources"]["limits"] == {"max_batches": 1}
    state = _step(tmp_path, state, "advance_survey")
    assert state["status"] == "budget_exhausted"
    assert state["resources"]["batches"] == 1
    assert state["issues"] == [{"status": "resource_limit", "limit": "max_batches"}]
    assert state["resources"]["checks"][0]["status"] == "completed"
    with pytest.raises(ValueError, match="closed"):
        _step(tmp_path, state, "rank_survey", snapshot=selection, expected_sha256=selection["sha256"])


def test_retry_cap_allows_one_recovery_and_records_the_failure(tmp_path):
    plan, selection, _confirmation = _plan()
    state = survey.start(str(tmp_path), plan, plan["sha256"], limits={"max_retries": 1})
    state = _step(tmp_path, state, "advance_survey")
    with pytest.raises(ValueError):
        _step(tmp_path, state, "rank_survey", snapshot=selection, expected_sha256="0" * 64)
    failed = survey.inspect(str(tmp_path), state["handle"])
    assert failed["status"] == "running"
    assert failed["cost"]["failures"] == 1
    state = _step(
        tmp_path,
        failed,
        "rank_survey",
        snapshot=selection,
        expected_sha256=selection["sha256"],
    )
    assert state["status"] == "running"
    assert state["cost"]["retries"] == 1
    assert state["resources"]["checks"][-2]["status"] == "failed"


def test_zero_retry_cap_fails_closed_after_the_first_failed_attempt(tmp_path):
    plan, selection, _confirmation = _plan()
    state = survey.start(str(tmp_path), plan, plan["sha256"], limits={"max_retries": 0})
    state = _step(tmp_path, state, "advance_survey")
    with pytest.raises(ValueError):
        _step(tmp_path, state, "rank_survey", snapshot=selection, expected_sha256="0" * 64)
    failed = survey.inspect(str(tmp_path), state["handle"])
    assert failed["status"] == "budget_exhausted"
    assert failed["issues"] == [{"status": "resource_limit", "limit": "max_retries"}]


def test_pair_cap_is_charged_before_confirmation(tmp_path):
    plan, selection, confirmation = _plan()
    state = survey.start(str(tmp_path), plan, plan["sha256"], limits={"max_pair_attempts": 8})
    state = _step(tmp_path, state, "advance_survey")
    state = _step(
        tmp_path,
        state,
        "rank_survey",
        snapshot=selection,
        expected_sha256=selection["sha256"],
    )
    assert state["cost"]["pair_completed"] == 8
    assert state["status"] == "budget_exhausted"
    with pytest.raises(ValueError, match="closed"):
        _step(
            tmp_path,
            state,
            "confirm_survey",
            snapshot=confirmation,
            expected_sha256=confirmation["sha256"],
        )


def test_storage_and_elapsed_caps_are_recorded_at_the_checkpoint(tmp_path):
    plan, _selection, _confirmation = _plan()
    storage = survey.start(str(tmp_path), plan, plan["sha256"], limits={"max_retained_bytes": 1})
    assert storage["status"] == "budget_exhausted"
    assert storage["resources"]["storage_bytes"] > 1

    elapsed_root = tmp_path / "elapsed"
    elapsed = survey.start(str(elapsed_root), plan, plan["sha256"], limits={"max_elapsed_s": 1e-12})
    elapsed = _step(elapsed_root, elapsed, "advance_survey")
    assert elapsed["status"] == "budget_exhausted"
    assert elapsed["resources"]["elapsed_s"] > 0


def test_limits_are_immutable_and_validated(tmp_path):
    plan, _selection, _confirmation = _plan()
    state = survey.start(str(tmp_path), plan, plan["sha256"], limits={"max_batches": 2})
    with pytest.raises(ValueError, match="immutable"):
        survey.start(str(tmp_path), plan, plan["sha256"], limits={"max_batches": 3})
    with pytest.raises(ValueError, match="Unsupported"):
        survey.start(str(tmp_path / "bad"), plan, plan["sha256"], limits={"workers": 2})
    with pytest.raises(ValueError, match="nonnegative integer"):
        survey.start(str(tmp_path / "bad2"), plan, plan["sha256"], limits={"max_batches": 1.5})
    assert state["resources"]["limits"] == {"max_batches": 2}


def test_storage_cap_isolated_for_two_surveys_in_one_root(tmp_path):
    a, _, _ = _plan()
    b, _, _ = _plan(budget_pairs=9)
    first = survey.start(str(tmp_path), a, a["sha256"])
    cap = survey._path(tmp_path, first["handle"]).stat().st_size + 4096
    second = survey.start(str(tmp_path), b, b["sha256"], limits={"max_retained_bytes": cap})
    assert second["status"] == "running"
    assert second["resources"]["storage_bytes"] <= cap
    assert survey.start(str(tmp_path), b, b["sha256"]) == second
    _step(tmp_path, first, "advance_survey")
    # The first survey's new evidence cannot prevent the second from starting
    # its first batch. Its own discovery receipts must then exhaust the cap.
    second = _step(tmp_path, second, "advance_survey")
    assert second["cost"]["discovery_batches"] == 1
    assert second["status"] == "budget_exhausted"
    assert second["resources"]["storage_bytes"] > cap
    assert second["issues"] == [{"status": "resource_limit", "limit": "max_retained_bytes"}]


def test_legacy_shared_survey_resumes_without_charging_unrelated_files(tmp_path):
    plan, _, _ = _plan()
    state = survey.start(str(tmp_path), plan, plan["sha256"], limits={"max_retained_bytes": 200_000})
    owned = survey._path(tmp_path, state["handle"])
    shared = owned.parent.parent
    owned.rename(shared / owned.name)
    (shared / ("0" * 64 + ".json")).write_bytes(b"x" * 210_000)
    assert survey.start(str(tmp_path), plan, plan["sha256"]) == state
    paused = _step(tmp_path, state, "control_survey", command="pause")
    resumed = _step(tmp_path, paused, "control_survey", command="resume")
    assert resumed["status"] == "running"
    assert 0 < resumed["resources"]["storage_bytes"] < 200_000
