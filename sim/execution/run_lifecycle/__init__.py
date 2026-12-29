from importlib import import_module
from typing import TYPE_CHECKING, Any

from .models import (
    AWAIT_RESULT_SCHEMA,
    RUN_EVENT_SCHEMA,
    RUN_HANDLE_SCHEMA,
    RUN_MANIFEST_SCHEMA,
    RUN_STATE_SCHEMA,
    AwaitResult,
    ExecutionOwner,
    ForegroundResult,
    LifecycleError,
    MalformedRunStateError,
    ReconcileResult,
    RunEvent,
    RunHandle,
    RunIdentity,
    RunInspection,
    RunManifest,
    RunPhase,
    RunPolicyError,
    RunState,
)
from .service import MAX_AWAIT_TIMEOUT_S, await_run, inspect_run, reconcile_stale_run
from .store import LifecycleStore

if TYPE_CHECKING:
    from .runner import PreparedLifecycleRun, prepare_foreground_run, run_foreground

__all__ = [
    "AWAIT_RESULT_SCHEMA",
    "MAX_AWAIT_TIMEOUT_S",
    "RUN_EVENT_SCHEMA",
    "RUN_HANDLE_SCHEMA",
    "RUN_MANIFEST_SCHEMA",
    "RUN_STATE_SCHEMA",
    "AwaitResult",
    "ExecutionOwner",
    "ForegroundResult",
    "LifecycleError",
    "LifecycleStore",
    "MalformedRunStateError",
    "PreparedLifecycleRun",
    "RunEvent",
    "RunHandle",
    "RunIdentity",
    "RunInspection",
    "RunManifest",
    "RunPhase",
    "RunPolicyError",
    "ReconcileResult",
    "RunState",
    "await_run",
    "inspect_run",
    "prepare_foreground_run",
    "reconcile_stale_run",
    "run_foreground",
]


# Observers need the verified store and state machine only. Importing the
# foreground runner also loads the scenario parser and simulation engine.
_RUNNER_EXPORTS = {"PreparedLifecycleRun", "prepare_foreground_run", "run_foreground"}


def __getattr__(name: str) -> Any:
    if name == "runner":
        return import_module(".runner", __name__)
    if name not in _RUNNER_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(".runner", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, "runner"})
