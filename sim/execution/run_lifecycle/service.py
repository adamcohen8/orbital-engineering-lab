from __future__ import annotations

import math
import os
import time
from typing import Callable

from sim.security.input_reads import SecureReadChanged

from .models import (
    AwaitResult,
    ExecutionOwner,
    InvalidTransitionError,
    MalformedRunStateError,
    ReconcileResult,
    RunIdentityMismatchError,
    RunInspection,
    RunNotFoundError,
    RunPhase,
    RunPolicyError,
    RunState,
    local_host_sha256,
)
from .store import LifecycleStore

MAX_AWAIT_TIMEOUT_S = 3600.0
DEFAULT_POLL_INTERVAL_S = 0.25
_TRANSIENT_OBSERVATION_RETRIES = 4
_TRANSIENT_OBSERVATION_DELAY_S = 0.01


def _error_payload(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _process_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except OverflowError as exc:
        raise MalformedRunStateError("Execution-owner pid is outside the local process ID range.") from exc
    except (PermissionError, OSError):
        return True
    return True


def _owner_observation(
    store: LifecycleStore,
    run_id: str,
    *,
    process_alive: Callable[[int], bool] = _process_alive,
    _retry_deadline: float | None = None,
    _monotonic: Callable[[], float] = time.monotonic,
    _sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, ExecutionOwner | None]:
    for attempt in range(_TRANSIENT_OBSERVATION_RETRIES):
        try:
            owner = store.read_owner(run_id)
            if owner is None:
                return "no_owner", None
            if owner.host_sha256 != local_host_sha256():
                return "owner_unverifiable", owner
            return ("owner_active", owner) if process_alive(owner.pid) else ("owner_lost", owner)
        except SecureReadChanged:
            if attempt + 1 >= _TRANSIENT_OBSERVATION_RETRIES:
                raise
            if _retry_deadline is not None:
                remaining = _retry_deadline - _monotonic()
                if remaining <= 0.0:
                    raise
                _sleep(min(_TRANSIENT_OBSERVATION_DELAY_S, remaining))
            else:
                _sleep(_TRANSIENT_OBSERVATION_DELAY_S)


def inspect_run(
    store: LifecycleStore,
    run_id: str,
    *,
    expected_normalized_config_sha256: str | None = None,
    expected_manifest_ref: str | None = None,
    _retry_deadline: float | None = None,
    _monotonic: Callable[[], float] = time.monotonic,
    _sleep: Callable[[float], None] = time.sleep,
) -> RunInspection:
    for attempt in range(_TRANSIENT_OBSERVATION_RETRIES):
        try:
            manifest = store.read_manifest(run_id)
            if (
                expected_normalized_config_sha256 is not None
                and manifest.identity.normalized_config_sha256 != expected_normalized_config_sha256
            ):
                raise RunIdentityMismatchError("Run normalized-config identity does not match the caller expectation.")
            if expected_manifest_ref is not None and manifest.identity.manifest_ref != expected_manifest_ref:
                raise RunIdentityMismatchError("Run manifest reference does not match the caller expectation.")
            return RunInspection("found", run_id, state=manifest.state_dict())
        except SecureReadChanged:
            if attempt + 1 < _TRANSIENT_OBSERVATION_RETRIES:
                if _retry_deadline is not None:
                    remaining = _retry_deadline - _monotonic()
                    if remaining <= 0.0:
                        break
                    _sleep(min(_TRANSIENT_OBSERVATION_DELAY_S, remaining))
                else:
                    _sleep(_TRANSIENT_OBSERVATION_DELAY_S)
                continue
            return RunInspection(
                "observer_error",
                run_id,
                error=_error_payload("observer_error", "Lifecycle state could not be observed."),
            )
        except RunNotFoundError:
            return RunInspection("not_found", run_id, error=_error_payload("not_found", "Run identity was not found."))
        except RunIdentityMismatchError as exc:
            return RunInspection("identity_mismatch", run_id, error=_error_payload("identity_mismatch", str(exc)))
        except MalformedRunStateError:
            return RunInspection(
                "malformed_state",
                run_id,
                error=_error_payload("malformed_state", "Durable lifecycle state could not be verified."),
            )
        except (OSError, RunPolicyError):
            return RunInspection(
                "observer_error",
                run_id,
                error=_error_payload("observer_error", "Lifecycle state could not be observed."),
            )
    # A caller-supplied await deadline may expire during the bounded
    # descriptor-observation retries.  Do not fall through with ``None``;
    # preserve the public inspection envelope and let await_run report the
    # stable observer_error outcome.
    return RunInspection(
        "observer_error",
        run_id,
        error=_error_payload("observer_error", "Lifecycle state could not be observed before the wait deadline."),
    )


def await_run(
    store: LifecycleStore,
    run_id: str,
    *,
    timeout_s: float,
    wake_condition: str = "terminal",
    after_sequence: int = 0,
    expected_normalized_config_sha256: str | None = None,
    expected_manifest_ref: str | None = None,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    process_alive: Callable[[int], bool] = _process_alive,
) -> AwaitResult:
    requested = float(timeout_s)
    if not 0.0 <= requested <= MAX_AWAIT_TIMEOUT_S:
        raise ValueError(f"timeout_s must be between 0 and {MAX_AWAIT_TIMEOUT_S:.0f} seconds.")
    if wake_condition not in {"terminal", "any_event"}:
        raise ValueError("wake_condition must be 'terminal' or 'any_event'.")
    if isinstance(after_sequence, bool) or not isinstance(after_sequence, int) or after_sequence < 0:
        raise ValueError("after_sequence must be non-negative.")
    interval = float(poll_interval_s)
    if not math.isfinite(interval):
        raise ValueError("poll_interval_s must be finite.")
    interval = min(max(interval, 0.05), 5.0)
    started = monotonic()
    deadline = started + requested
    lost_owner: ExecutionOwner | None = None

    while True:
        inspection = inspect_run(
            store,
            run_id,
            expected_normalized_config_sha256=expected_normalized_config_sha256,
            expected_manifest_ref=expected_manifest_ref,
            _retry_deadline=deadline,
            _monotonic=monotonic,
            _sleep=sleep,
        )
        observed = max(0.0, monotonic() - started)
        if inspection.outcome != "found" or inspection.state is None:
            return AwaitResult(
                inspection.outcome,
                run_id,
                requested,
                observed,
                error=inspection.error,
            )
        state = inspection.state
        terminal = bool(state.get("terminal", False))
        sequence = int(state.get("sequence", 0))
        if terminal or (wake_condition == "any_event" and sequence > int(after_sequence)):
            event = None
            try:
                matching = store.read_events(run_id, after_sequence=max(sequence - 1, 0), limit=1)
                if (
                    matching
                    and matching[0].sequence == sequence
                    and matching[0].manifest_sha256 == state["manifest_sha256"]
                    and matching[0].state.value == state["state"]
                    and matching[0].phase.value == state["phase"]
                    and matching[0].emitted_at == state["updated_at"]
                ):
                    event = matching[0].to_dict()
            except SecureReadChanged:
                # A terminal manifest is authoritative; event publication is
                # advisory and may still be in flight.  Return terminal state
                # without a notification rather than exposing a transient
                # malformed/observer result.
                if terminal:
                    return AwaitResult(
                        "terminal",
                        run_id,
                        requested,
                        observed,
                        state=state,
                    )
                remaining = deadline - monotonic()
                if remaining <= 0.0:
                    return AwaitResult(
                        "observer_error",
                        run_id,
                        requested,
                        observed,
                        state=state,
                        error=_error_payload("observer_error", "Lifecycle events could not be observed."),
                    )
                sleep(min(interval, remaining))
                continue
            except RunPolicyError:
                return AwaitResult(
                    "observer_error",
                    run_id,
                    requested,
                    observed,
                    state=state,
                    error=_error_payload("observer_error", "Lifecycle events could not be observed."),
                )
            except MalformedRunStateError:
                # Event publication follows the authoritative manifest commit.
                if not terminal:
                    return AwaitResult(
                        "malformed_state",
                        run_id,
                        requested,
                        observed,
                        error=_error_payload("malformed_state", "Durable lifecycle events could not be verified."),
                    )
            return AwaitResult(
                "terminal" if terminal else "event",
                run_id,
                requested,
                observed,
                state=state,
                event=event,
            )
        if lost_owner is not None:
            return AwaitResult(
                "owner_lost",
                run_id,
                requested,
                observed,
                state=state,
                owner=lost_owner.to_dict(),
                error=_error_payload(
                    "owner_lost",
                    "The local foreground execution owner is no longer running.",
                ),
            )
        try:
            owner_outcome, owner = _owner_observation(
                store,
                run_id,
                process_alive=process_alive,
                _retry_deadline=deadline,
                _monotonic=monotonic,
                _sleep=sleep,
            )
        except SecureReadChanged:
            remaining = deadline - monotonic()
            if remaining <= 0.0:
                return AwaitResult(
                    "observer_error",
                    run_id,
                    requested,
                    observed,
                    state=state,
                    error=_error_payload("observer_error", "Execution-owner state could not be observed."),
                )
            sleep(min(interval, remaining))
            continue
        except RunPolicyError:
            return AwaitResult(
                "observer_error",
                run_id,
                requested,
                observed,
                state=state,
                error=_error_payload("observer_error", "Execution-owner state could not be observed."),
            )
        except MalformedRunStateError:
            return AwaitResult(
                "malformed_state",
                run_id,
                requested,
                observed,
                state=state,
                error=_error_payload("malformed_state", "Execution-owner state could not be verified."),
            )
        if owner_outcome == "owner_lost" and owner is not None:
            # The process may have committed its terminal manifest and exited
            # since inspection. Recheck the bound state once, even at timeout.
            lost_owner = owner
            continue
        remaining = deadline - monotonic()
        if remaining <= 0.0:
            return AwaitResult("still_running", run_id, requested, observed, state=state)
        sleep(min(interval, remaining))


def reconcile_stale_run(
    store: LifecycleStore,
    run_id: str,
    *,
    expected_normalized_config_sha256: str | None = None,
    expected_manifest_ref: str | None = None,
    process_alive: Callable[[int], bool] = _process_alive,
) -> ReconcileResult:
    inspection = inspect_run(
        store,
        run_id,
        expected_normalized_config_sha256=expected_normalized_config_sha256,
        expected_manifest_ref=expected_manifest_ref,
    )
    if inspection.outcome != "found" or inspection.state is None:
        return ReconcileResult(
            inspection.outcome,
            run_id,
            state=inspection.state,
            error=inspection.error,
        )
    if bool(inspection.state.get("terminal", False)):
        return ReconcileResult("already_terminal", run_id, state=inspection.state)
    try:
        owner_outcome, owner = _owner_observation(store, run_id, process_alive=process_alive)
    except RunPolicyError:
        return ReconcileResult(
            "observer_error",
            run_id,
            state=inspection.state,
            error=_error_payload("observer_error", "Execution-owner state could not be observed."),
        )
    except SecureReadChanged:
        return ReconcileResult(
            "observer_error",
            run_id,
            state=inspection.state,
            error=_error_payload("observer_error", "Execution-owner state could not be observed."),
        )
    except MalformedRunStateError:
        return ReconcileResult(
            "malformed_state",
            run_id,
            state=inspection.state,
            error=_error_payload("malformed_state", "Execution-owner state could not be verified."),
        )
    if owner_outcome != "owner_lost" or owner is None:
        return ReconcileResult(
            owner_outcome,
            run_id,
            state=inspection.state,
            owner=None if owner is None else owner.to_dict(),
        )
    try:
        terminal = store.transition(
            run_id,
            RunState.INTERRUPTED,
            phase=RunPhase.COMMITTING_TERMINAL_STATE,
            event="interrupted",
            execution={"completed": False, "status": "interrupted"},
            error={
                "code": "execution_owner_lost",
                "type": "ExecutionOwnerLost",
                "message": "The local foreground execution owner exited before terminal commit.",
            },
        )
    except InvalidTransitionError:
        terminal = store.read_manifest(run_id)
        return ReconcileResult(
            "already_terminal" if terminal.is_terminal else "transition_race",
            run_id,
            state=terminal.state_dict(),
            owner=owner.to_dict(),
        )
    return ReconcileResult(
        "interrupted",
        run_id,
        state=terminal.state_dict(),
        owner=owner.to_dict(),
        run_state_changed=True,
    )
