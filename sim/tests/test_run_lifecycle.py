from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from sim.execution.run_lifecycle import service as lifecycle_service
from sim.execution.run_lifecycle import store as lifecycle_store
from sim.execution.run_lifecycle.models import (
    InvalidTransitionError,
    MalformedRunStateError,
    RunIdentity,
    RunPhase,
    RunPolicyError,
    RunState,
    local_host_sha256,
)
from sim.execution.run_lifecycle.runner import prepare_foreground_run, run_foreground
from sim.execution.run_lifecycle.service import await_run, inspect_run, reconcile_stale_run
from sim.execution.run_lifecycle.store import LifecycleStore, _RunLock
from sim.resource_limits import ResourceEstimate
from sim.security import SecureReadChanged

ROOT = Path(__file__).resolve().parents[2]


def test_heartbeat_start_failure_preserves_original_error_and_exited_owner(monkeypatch):
    from types import SimpleNamespace

    from sim.execution.run_lifecycle import runner

    statuses = []
    store = SimpleNamespace(
        create_owner=lambda *args, **kwargs: None,
        heartbeat_owner=lambda *args, **kwargs: statuses.append(kwargs["status"]),
    )

    class UnstartableThread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            raise RuntimeError("no thread slot")

        def join(self, **kwargs):
            raise AssertionError("must not join a thread that never started")

    monkeypatch.setattr(runner.threading, "Thread", UnstartableThread)
    heartbeat = runner._OwnerHeartbeat(store, "test-run")
    with pytest.raises(RuntimeError, match="no thread slot"):
        heartbeat.start()
    heartbeat.stop()
    assert statuses == ["exited"]


def _store(tmp_path: Path) -> LifecycleStore:
    return LifecycleStore(
        state_root=tmp_path / "state",
        allowed_output_roots=(tmp_path / "outputs",),
    )


def _identity(store: LifecycleStore, output_dir: Path) -> RunIdentity:
    run_id = str(uuid.uuid4())
    digest = "a" * 64
    return RunIdentity(
        run_id=run_id,
        manifest_ref=store.manifest_ref(run_id, output_dir),
        normalized_config_sha256=digest,
        validation_id=f"test:{digest}",
        source_config_sha256="b" * 64,
        source_config_ref="test.yaml",
        output_dir=str(output_dir),
        resource_profile="laptop-safe",
        resource_plan_sha256="c" * 64,
        engine_version="0.28.0",
        engine_edition="public",
        installation_disposition="developer",
        source_revision="test",
        authorization_disposition="explicit_local_invocation",
        plugin_trust_disposition="trusted_local_cli",
    )


def _create(store: LifecycleStore, output_name: str = "run") -> tuple[str, Path]:
    output = store.prepare_output_dir(output_name)
    manifest = store.create(_identity(store, output))
    return manifest.identity.run_id, output


def _complete(store: LifecycleStore, run_id: str) -> None:
    store.transition(
        run_id,
        RunState.STARTING,
        phase=RunPhase.MATERIALIZING,
        event="starting",
    )
    store.transition(
        run_id,
        RunState.RUNNING,
        phase=RunPhase.EXECUTING,
        event="running",
    )
    store.transition(
        run_id,
        RunState.FINALIZING,
        phase=RunPhase.COLLECTING_ARTIFACTS,
        event="finalizing",
    )
    store.transition(
        run_id,
        RunState.COMPLETED,
        phase=RunPhase.COMMITTING_TERMINAL_STATE,
        event="completed",
    )


def _safe_estimate(_: object) -> ResourceEstimate:
    return ResourceEstimate(
        profile="laptop-safe",
        study_type="single",
        runs=1,
        steps_per_run=120,
        requested_workers=1,
        effective_workers=1,
        active_objects=1,
        plots_enabled=False,
        checkpoint_enabled=True,
        estimated_history_mb_per_run=1.0,
        estimated_parallel_history_mb=1.0,
        estimated_incremental_memory_mb=1.0,
        current_available_memory_mb=1024.0,
        projected_available_memory_mb=1023.0,
        memory_pressure_free_percent=50.0,
        load_per_cpu=0.1,
        acceleration_mode="auto",
        acceleration_backend="numpy",
        risk="safe",
    )


def test_manifest_transitions_are_ordered_and_terminal_is_immutable(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    _complete(store, run_id)

    manifest = store.read_manifest(run_id)
    assert manifest.state is RunState.COMPLETED
    assert manifest.sequence == 5
    assert manifest.terminal_at
    events = store.read_events(run_id)
    assert [event.sequence for event in events] == [1, 2, 3, 4, 5]
    assert [event.event for event in events] == [
        "accepted",
        "starting",
        "running",
        "finalizing",
        "completed",
    ]
    with pytest.raises(InvalidTransitionError):
        store.transition(
            run_id,
            RunState.FAILED,
            phase=RunPhase.COMMITTING_TERMINAL_STATE,
            event="failed",
        )


@pytest.mark.parametrize("cursor", [-1, 1.5, True])
def test_event_cursor_requires_a_nonnegative_integer(tmp_path: Path, cursor: object) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    with pytest.raises(ValueError, match="after_sequence"):
        store.read_events(run_id, after_sequence=cursor)  # type: ignore[arg-type]


def test_inspection_reports_root_replacement_as_observer_error(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, output = _create(store)
    lifecycle = output / "lifecycle"
    lifecycle.rename(output / "lifecycle-old")
    lifecycle.mkdir()

    result = inspect_run(store, run_id)

    assert result.outcome == "observer_error"
    assert result.error is not None
    assert result.error["code"] == "observer_error"


def test_invalid_transition_is_rejected_without_mutation(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    before = store.read_manifest(run_id)
    with pytest.raises(InvalidTransitionError):
        store.transition(
            run_id,
            RunState.COMPLETED,
            phase=RunPhase.COMMITTING_TERMINAL_STATE,
            event="completed",
        )
    after = store.read_manifest(run_id)
    assert after.manifest_sha256 == before.manifest_sha256
    assert len(store.read_events(run_id)) == 1


def test_await_timeout_is_bounded_and_does_not_mutate_state(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    before = store.read_manifest(run_id)
    result = await_run(store, run_id, timeout_s=0.02, poll_interval_s=0.01)
    after = store.read_manifest(run_id)
    assert result.outcome == "still_running"
    assert result.wait_observed_s >= 0.0
    assert before.manifest_sha256 == after.manifest_sha256
    with pytest.raises(ValueError, match="between 0 and 3600"):
        await_run(store, run_id, timeout_s=3600.1)


def test_await_transient_manifest_observation_respects_zero_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)

    def always_changed(_: str) -> object:
        raise SecureReadChanged("synthetic concurrent manifest publication")

    monkeypatch.setattr(store, "read_manifest", always_changed)
    monkeypatch.setattr(
        lifecycle_service.time,
        "sleep",
        lambda _: pytest.fail("zero-timeout observation must not sleep"),
    )

    result = await_run(
        store,
        run_id,
        timeout_s=0.0,
        monotonic=lambda: 0.0,
        sleep=lambda _: pytest.fail("zero-timeout observation must not sleep"),
    )

    assert result.outcome == "observer_error"
    assert result.wait_observed_s == 0.0
    assert result.error is not None
    assert result.error["code"] == "observer_error"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_await_rejects_nonfinite_wait_parameters(tmp_path: Path, value: float) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)

    def unexpected_sleep(_: float) -> None:
        pytest.fail("Invalid wait parameters must be rejected before sleeping")

    with pytest.raises(ValueError, match="between 0 and 3600"):
        await_run(store, run_id, timeout_s=value, sleep=unexpected_sleep)
    with pytest.raises(ValueError, match="poll_interval_s must be finite"):
        await_run(store, run_id, timeout_s=1.0, poll_interval_s=value, sleep=unexpected_sleep)


def test_await_wakes_after_terminal_manifest_commit(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)

    def finish() -> None:
        time.sleep(0.05)
        _complete(store, run_id)

    worker = threading.Thread(target=finish)
    worker.start()
    result = await_run(store, run_id, timeout_s=2.0, poll_interval_s=0.01)
    worker.join(timeout=2.0)
    assert result.outcome == "terminal"
    assert result.state is not None
    assert result.state["state"] == "completed"
    assert result.event is not None
    assert result.event["manifest_sha256"] == result.state["manifest_sha256"]


def test_terminal_await_omits_notification_bound_to_another_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    append_event = lifecycle_store._append_event

    def append_with_wrong_digest(path, event):
        if event.state is RunState.COMPLETED:
            event = replace(event, manifest_sha256="0" * 64)
        append_event(path, event)

    monkeypatch.setattr(lifecycle_store, "_append_event", append_with_wrong_digest)
    _complete(store, run_id)

    result = await_run(store, run_id, timeout_s=0.0)
    assert result.outcome == "terminal"
    assert result.state["state"] == "completed"
    assert result.event is None


def test_any_event_uses_sequence_cursor(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    store.transition(
        run_id,
        RunState.STARTING,
        phase=RunPhase.MATERIALIZING,
        event="starting",
    )
    result = await_run(
        store,
        run_id,
        timeout_s=0.0,
        wake_condition="any_event",
        after_sequence=1,
    )
    assert result.outcome == "event"
    assert result.event is not None
    assert result.event["sequence"] == 2


def test_await_prefers_terminal_commit_during_owner_check(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    identity = store.read_manifest(run_id).identity
    store.create_owner(
        run_id,
        owner_token="finishing-owner",
        pid=999999,
        host_sha256=local_host_sha256(),
        heartbeat_interval_s=1.0,
        stale_after_s=15.0,
    )

    def finish_and_exit(_pid: int) -> bool:
        _complete(store, run_id)
        return False

    result = await_run(
        store,
        run_id,
        timeout_s=0.0,
        process_alive=finish_and_exit,
        expected_manifest_ref=identity.manifest_ref,
        expected_normalized_config_sha256=identity.normalized_config_sha256,
    )
    assert result.outcome == "terminal"
    assert result.state == store.read_manifest(run_id).state_dict()
    assert result.event["event"] == "completed"


def test_lost_owner_wakes_read_only_await_then_reconciles_interrupted(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    store.create_owner(
        run_id,
        owner_token="test-owner",
        pid=999999,
        host_sha256=local_host_sha256(),
        heartbeat_interval_s=1.0,
        stale_after_s=15.0,
    )
    store.transition(
        run_id,
        RunState.STARTING,
        phase=RunPhase.MATERIALIZING,
        event="starting",
    )
    store.transition(
        run_id,
        RunState.RUNNING,
        phase=RunPhase.EXECUTING,
        event="running",
    )

    awakened = await_run(
        store,
        run_id,
        timeout_s=10.0,
        process_alive=lambda _: False,
    )
    assert awakened.outcome == "owner_lost"
    assert awakened.owner is not None
    assert store.read_manifest(run_id).state is RunState.RUNNING

    reconciled = reconcile_stale_run(store, run_id, process_alive=lambda _: False)
    assert reconciled.outcome == "interrupted"
    assert reconciled.run_state_changed is True
    assert reconciled.state is not None
    assert reconciled.state["state"] == "interrupted"
    repeated = reconcile_stale_run(store, run_id, process_alive=lambda _: False)
    assert repeated.outcome == "already_terminal"
    assert repeated.run_state_changed is False


@pytest.mark.parametrize("failed_publication", ["event", "locator"])
def test_reconcile_returns_verified_commit_after_notification_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_publication: str,
) -> None:
    with _store(tmp_path) as store:
        run_id, _ = _create(store)
        store.create_owner(
            run_id,
            owner_token="test-owner",
            pid=999999,
            host_sha256=local_host_sha256(),
            heartbeat_interval_s=1.0,
            stale_after_s=15.0,
        )

        def fail_publication(*args: object) -> None:
            raise RunPolicyError("synthetic notification failure")

        if failed_publication == "event":
            monkeypatch.setattr(lifecycle_store, "_append_event", fail_publication)
        else:
            monkeypatch.setattr(store, "_write_locator", fail_publication)

        result = reconcile_stale_run(store, run_id, process_alive=lambda _: False)
        assert result.outcome == "interrupted"
        assert result.run_state_changed
        assert result.state == store.read_manifest(run_id).state_dict()
        assert reconcile_stale_run(store, run_id).outcome == "already_terminal"


def test_reconcile_persistent_transient_owner_read_is_stable_observer_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    store.create_owner(
        run_id,
        owner_token="transient-owner",
        pid=999999,
        host_sha256=local_host_sha256(),
        heartbeat_interval_s=1.0,
        stale_after_s=15.0,
    )
    store.transition(
        run_id,
        RunState.STARTING,
        phase=RunPhase.MATERIALIZING,
        event="starting",
    )
    store.transition(
        run_id,
        RunState.RUNNING,
        phase=RunPhase.EXECUTING,
        event="running",
    )

    attempts = 0

    def always_changed(_: str) -> object:
        nonlocal attempts
        attempts += 1
        raise SecureReadChanged("synthetic concurrent owner publication")

    monkeypatch.setattr(store, "read_owner", always_changed)

    result = reconcile_stale_run(store, run_id, process_alive=lambda _: False)

    assert result.outcome == "observer_error"
    assert result.error is not None
    assert result.error["code"] == "observer_error"
    assert attempts == 4
    assert store.read_manifest(run_id).state is RunState.RUNNING


def test_malformed_owner_nonfinite_heartbeat_is_reported_without_raw_json_error(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, output = _create(store)
    store.create_owner(
        run_id,
        owner_token="malformed-owner",
        pid=os.getpid(),
        host_sha256=local_host_sha256(),
        heartbeat_interval_s=1.0,
        stale_after_s=15.0,
    )
    owner_path = output / "lifecycle" / "execution_owner.json"
    owner = json.loads(owner_path.read_text(encoding="utf-8"))
    owner["heartbeat_interval_s"] = float("nan")
    owner_path.write_text(json.dumps(owner), encoding="utf-8")

    result = await_run(store, run_id, timeout_s=0.0)

    assert result.outcome == "malformed_state"


def test_reconcile_preserves_state_while_owner_is_alive(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    store.create_owner(
        run_id,
        owner_token="test-owner",
        pid=123,
        host_sha256=local_host_sha256(),
        heartbeat_interval_s=1.0,
        stale_after_s=15.0,
    )
    result = reconcile_stale_run(store, run_id, process_alive=lambda _: True)
    assert result.outcome == "owner_active"
    assert result.run_state_changed is False
    assert store.read_manifest(run_id).state is RunState.ACCEPTED


def test_reconcile_reclaims_orphaned_transition_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sim.execution.run_lifecycle.store._process_alive", lambda _: False)
    store = _store(tmp_path)
    run_id, output = _create(store)
    store.create_owner(
        run_id,
        owner_token="lost-owner",
        pid=999999,
        host_sha256=local_host_sha256(),
        heartbeat_interval_s=1.0,
        stale_after_s=15.0,
    )
    store.transition(
        run_id,
        RunState.STARTING,
        phase=RunPhase.MATERIALIZING,
        event="starting",
    )
    store.transition(
        run_id,
        RunState.RUNNING,
        phase=RunPhase.EXECUTING,
        event="running",
    )
    lock_path = output / "lifecycle" / ".run.lock"
    lock_path.write_text(
        json.dumps(
            {
                "token": "orphaned-transition",
                "pid": 999999,
                "host_sha256": local_host_sha256(),
                "created_at": "2026-08-27T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    reconciled = reconcile_stale_run(store, run_id, process_alive=lambda _: False)

    assert reconciled.outcome == "interrupted"
    assert reconciled.run_state_changed is True
    assert store.read_manifest(run_id).state is RunState.INTERRUPTED
    assert not lock_path.exists()


def test_live_transition_lock_is_not_reclaimed(tmp_path: Path) -> None:
    lock_path = tmp_path / ".run.lock"
    lock_path.write_text(
        json.dumps(
            {
                "token": "live-transition",
                "pid": os.getpid(),
                "host_sha256": local_host_sha256(),
                "created_at": "2026-08-27T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RunPolicyError, match="Timed out waiting"):
        with _RunLock(lock_path, timeout_s=0.0):
            pass

    assert json.loads(lock_path.read_text(encoding="utf-8"))["token"] == "live-transition"


def test_torn_transition_lock_is_reclaimed_after_stable_grace(tmp_path: Path) -> None:
    lock_path = tmp_path / ".run.lock"
    lock_path.write_bytes(b'{"token":"torn"')
    stale = time.time() - 2.0
    os.utime(lock_path, (stale, stale))

    with _RunLock(lock_path, timeout_s=0.5):
        assert json.loads(lock_path.read_text(encoding="utf-8"))["token"] != "torn"

    assert not lock_path.exists()


def test_tampered_manifest_is_reported_as_malformed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, output = _create(store)
    path = output / "lifecycle" / "run_manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["state"] = "completed"
    path.write_text(json.dumps(value), encoding="utf-8")
    result = inspect_run(store, run_id)
    assert result.outcome == "malformed_state"
    assert result.state is None


def test_manifest_nonfinite_value_is_reported_as_malformed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, output = _create(store)
    path = output / "lifecycle" / "run_manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["execution"]["nonfinite"] = float("nan")
    path.write_text(json.dumps(value), encoding="utf-8")

    result = inspect_run(store, run_id)

    assert result.outcome == "malformed_state"
    assert result.state is None


def test_manifest_invalid_utf8_is_reported_as_malformed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, output = _create(store)
    (output / "lifecycle" / "run_manifest.json").write_bytes(b"\xff\xfe")

    result = inspect_run(store, run_id)

    assert result.outcome == "malformed_state"
    assert result.state is None


def test_event_log_invalid_utf8_is_reported_as_malformed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, output = _create(store)
    (output / "lifecycle" / "run_events.jsonl").write_bytes(b"\xff\xfe")

    result = await_run(store, run_id, timeout_s=0.0, wake_condition="any_event")

    assert result.outcome == "malformed_state"
    assert result.state is None


def test_locator_nonfinite_value_is_reported_as_malformed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    path = store.locator_root / f"{run_id}.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["updated_at"] = float("nan")
    path.write_text(json.dumps(value), encoding="utf-8")

    result = inspect_run(store, run_id)

    assert result.outcome == "malformed_state"
    assert result.state is None


def test_identity_expectations_fail_closed(tmp_path: Path) -> None:
    store = _store(tmp_path)
    run_id, _ = _create(store)
    result = inspect_run(store, run_id, expected_normalized_config_sha256="f" * 64)
    assert result.outcome == "identity_mismatch"


def test_output_policy_requires_empty_child_and_rejects_symlinks(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.prepare_output_dir("one")
    with pytest.raises(FileExistsError):
        store.prepare_output_dir("one")
    with pytest.raises(RunPolicyError):
        store.prepare_output_dir(tmp_path / "outside")

    output_root = tmp_path / "outputs"
    real = output_root / "real"
    real.mkdir(parents=True)
    alias = output_root / "alias"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(RunPolicyError, match="symlink"):
        store.prepare_output_dir(alias / "run")

    external_alias = tmp_path / "external-alias"
    external_alias.symlink_to(output_root, target_is_directory=True)
    with pytest.raises(RunPolicyError, match="symlink"):
        store.prepare_output_dir(external_alias / "run")


class _SuccessfulExecution:
    def study_type(self, config: Any) -> str:
        return "single_run"

    def run_single(self, config: Any, *, step_callback: Any = None) -> dict[str, object]:
        output = Path(str(config.outputs.output_dir))
        (output / "review").mkdir(parents=True)
        (output / "review" / "run.sqlite").write_bytes(b"sqlite evidence")
        (output / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")
        return {"scenario_name": "automation_smoke", "duration_s": 120.0, "samples": 121}

    def wrap_single_file_payload(
        self,
        *,
        payload: dict[str, object],
        cfg: Any,
        config_path: str | Path,
    ) -> dict[str, object]:
        return payload


class _FailingExecution:
    def study_type(self, config: Any) -> str:
        return "single_run"

    def run_single(self, config: Any, *, step_callback: Any = None) -> dict[str, object]:
        raise RuntimeError("private absolute path must not enter the manifest")

    def wrap_single_file_payload(
        self,
        *,
        payload: dict[str, object],
        cfg: Any,
        config_path: str | Path,
    ) -> dict[str, object]:
        return payload


def _prepared(tmp_path: Path, name: str) -> tuple[LifecycleStore, object]:
    output_root = tmp_path / "outputs"
    store = LifecycleStore(state_root=tmp_path / "state", allowed_output_roots=(output_root,))
    prepared = prepare_foreground_run(
        config_path=ROOT / "configs" / "automation_smoke.yaml",
        output_dir=name,
        output_root=output_root,
        workspace_root=ROOT,
        resource_estimator=_safe_estimate,
    )
    return store, prepared


def test_failed_completion_notification_preserves_committed_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    store, prepared = _prepared(tmp_path, "completion-notification-failure")
    append_event = lifecycle_store._append_event

    def fail_completion_event(path, event):
        if event.state is RunState.COMPLETED:
            raise OSError("synthetic notification write failure")
        append_event(path, event)

    monkeypatch.setattr(lifecycle_store, "_append_event", fail_completion_event)
    result = run_foreground(
        prepared, store=store, execution_service=_SuccessfulExecution(), capture_execution_output=True,
    )
    assert result.succeeded
    manifest = store.read_manifest(result.handle.identity.run_id)
    record = next(item for item in manifest.artifacts["files"] if item["path"] == "lifecycle/execution.log")
    content = (prepared.output_dir / record["path"]).read_bytes()
    assert record["bytes"] == len(content)
    assert record["sha256"] == hashlib.sha256(content).hexdigest()


def test_terminal_await_survives_failed_event_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, prepared = _prepared(tmp_path, "event-publication-failure")
    append_event = lifecycle_store._append_event

    def append_with_one_failure(path, event):
        if event.state is RunState.RUNNING:
            raise OSError("synthetic notification write failure")
        append_event(path, event)

    monkeypatch.setattr(lifecycle_store, "_append_event", append_with_one_failure)
    result = run_foreground(prepared, store=store, execution_service=_SuccessfulExecution())

    identity = result.handle.identity
    assert result.terminal_manifest.state is RunState.FAILED
    awakened = await_run(
        store,
        identity.run_id,
        timeout_s=0.0,
        expected_manifest_ref=identity.manifest_ref,
        expected_normalized_config_sha256=identity.normalized_config_sha256,
    )
    assert awakened.outcome == "terminal"
    assert awakened.state == result.terminal_manifest.state_dict()
    assert awakened.event is None
    with pytest.raises(MalformedRunStateError, match="event ordering"):
        store.read_events(identity.run_id)


@pytest.mark.parametrize(("blocked_modes", "error_type"), [("a", "RuntimeError"), ("aw", "OSError")])
def test_unavailable_execution_log_does_not_prevent_failed_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocked_modes: str, error_type: str,
) -> None:
    store, prepared = _prepared(tmp_path, "log-failure")
    original_open = Path.open

    def selective_open(path, mode="r", *args, **kwargs):
        if path.name == "execution.log" and mode in blocked_modes:
            raise OSError("synthetic diagnostic log failure")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", selective_open)

    result = run_foreground(prepared, store=store, execution_service=_FailingExecution(), capture_execution_output=True)

    run_id = result.handle.identity.run_id
    manifest = store.read_manifest(run_id)
    assert manifest.state is RunState.FAILED
    assert manifest.error["type"] == error_type
    assert store.read_owner(run_id).status == "exited"


def test_foreground_interrupt_releases_heartbeat_without_committing_terminal_state(tmp_path: Path) -> None:
    class InterruptingExecution(_FailingExecution):
        def run_single(self, config: Any, *, step_callback: Any = None) -> dict[str, object]:
            raise KeyboardInterrupt()

    store, prepared = _prepared(tmp_path, "interrupt")
    handles = []
    with pytest.raises(KeyboardInterrupt):
        run_foreground(prepared, store=store, execution_service=InterruptingExecution(), on_handle=handles.append)

    run_id = handles[0].identity.run_id
    assert store.read_manifest(run_id).state is RunState.RUNNING
    assert store.read_owner(run_id).status == "exited"
    assert reconcile_stale_run(store, run_id, process_alive=lambda _: False).outcome == "interrupted"


def test_lifecycle_rejects_duplicate_yaml_mapping_keys(tmp_path: Path) -> None:
    config_path = tmp_path / "duplicate.yaml"
    config_path.write_text(
        "scenario_name: first\n"
        "scenario_name: second\n"
        "simulator:\n"
        "  duration_s: 1.0\n"
        "  dt_s: 1.0\n",
        encoding="utf-8",
    )

    with pytest.raises(RunPolicyError, match="Duplicate YAML mapping key 'scenario_name'"):
        prepare_foreground_run(
            config_path=config_path,
            output_dir="duplicate",
            output_root=tmp_path / "outputs",
            workspace_root=tmp_path,
            resource_estimator=_safe_estimate,
        )


@pytest.mark.parametrize("changed", ["scenario", "plan", "output"])
def test_foreground_rejects_drift_before_acceptance(tmp_path: Path, changed: str) -> None:
    store, prepared = _prepared(tmp_path, "drift")
    if changed == "scenario":
        prepared.config.objects["target"].specs["mass_kg"] = 150.0
    elif changed == "plan":
        prepared.resource_plan["action"] = "refuse"
    else:
        prepared = replace(prepared, output_dir=prepared.output_dir.with_name("other"))
    with pytest.raises(RunPolicyError, match="changed after validation"):
        run_foreground(prepared, store=store, execution_service=_SuccessfulExecution())
    assert not prepared.output_dir.exists()


def test_foreground_uses_validated_snapshot_after_handle_callback(tmp_path: Path) -> None:
    store, prepared = _prepared(tmp_path, "snapshot")
    observed = []

    class RecordingExecution(_SuccessfulExecution):
        def run_single(self, config: Any, *, step_callback: Any = None) -> dict[str, object]:
            observed.append(config.objects["target"].specs["mass_kg"])
            return super().run_single(config, step_callback=step_callback)

    def change_original(_handle: Any) -> None:
        prepared.config.objects["target"].specs["mass_kg"] = 150.0

    result = run_foreground(
        prepared, store=store, execution_service=RecordingExecution(), on_handle=change_original,
    )
    assert result.succeeded
    assert observed == [300.0]


def test_foreground_runner_commits_handle_artifacts_and_review(tmp_path: Path) -> None:
    store, prepared = _prepared(tmp_path, "success")
    handles = []
    result = run_foreground(
        prepared,
        store=store,
        on_handle=handles.append,
        execution_service=_SuccessfulExecution(),
    )
    assert result.succeeded
    assert handles == [result.handle]
    assert handles[0].state is RunState.ACCEPTED
    assert result.terminal_manifest.sequence == 5
    assert result.terminal_manifest.review["available"] is True
    assert result.terminal_manifest.artifacts["complete"] is True
    assert "config_path" not in result.terminal_manifest.execution
    assert {item["path"] for item in result.terminal_manifest.artifacts["files"]} == {
        "lifecycle/execution_owner.json",
        "review/run.sqlite",
        "summary.json",
    }


def test_foreground_runner_commits_sanitized_failure(tmp_path: Path) -> None:
    store, prepared = _prepared(tmp_path, "failure")
    result = run_foreground(prepared, store=store, execution_service=_FailingExecution())
    assert not result.succeeded
    assert result.terminal_manifest.state is RunState.FAILED
    error = result.terminal_manifest.error
    assert error is not None
    assert error["code"] == "execution_failed"
    assert "private absolute path" not in json.dumps(error)


def test_resource_refusal_happens_before_output_creation(tmp_path: Path) -> None:
    unsafe = replace(_safe_estimate(object()), risk="unsafe")
    output_root = tmp_path / "outputs"
    with pytest.raises(RunPolicyError, match="unsafe"):
        prepare_foreground_run(
            config_path=ROOT / "configs" / "automation_smoke.yaml",
            output_dir="refused",
            output_root=output_root,
            workspace_root=ROOT,
            resource_estimator=lambda _: unsafe,
        )
    assert not (output_root / "refused").exists()


def test_only_laptop_safe_is_supported(tmp_path: Path) -> None:
    with pytest.raises(RunPolicyError, match="laptop-safe"):
        prepare_foreground_run(
            config_path=ROOT / "configs" / "automation_smoke.yaml",
            output_dir="run",
            output_root=tmp_path / "outputs",
            workspace_root=ROOT,
            resource_profile="aggressive",
        )
