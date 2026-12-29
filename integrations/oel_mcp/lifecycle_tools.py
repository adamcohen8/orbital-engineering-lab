"""Bounded MCP access to OEL's durable foreground-run lifecycle.

The lifecycle implementation in :mod:`sim.execution.run_lifecycle` is the
authority for run identity, state transitions, event publication and recovery.
This module only adapts that transport-neutral API to the public local MCP
surface.  It deliberately keeps lifecycle state in an operator-configured
private root and accepts output paths only below the server's write roots.
"""

from __future__ import annotations

import os
import stat
import threading
from pathlib import Path
from threading import Event
from typing import Any

from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import MCPExecutionCancelled
from sim.execution.run_lifecycle import (
    MAX_AWAIT_TIMEOUT_S,
    LifecycleStore,
    await_run,
    inspect_run,
    prepare_foreground_run,
    reconcile_stale_run,
    run_foreground,
)
from sim.execution.run_lifecycle.models import (
    EVENTS_RESULT_SCHEMA,
    RunIdentityMismatchError,
    RunNotFoundError,
    RunPolicyError,
)

_RUN_ID = {"type": "string", "minLength": 1, "maxLength": 80}
_DIGEST = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
_MANIFEST_REF = {"type": "string", "minLength": 1, "maxLength": 240}
_PATH = {"type": "string", "minLength": 1, "maxLength": 4096}
_HANDLING = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "marking": {"type": "string", "minLength": 1, "maxLength": 120},
        "release_scope": {"type": "string", "enum": ["public", "local_only", "frontier_eligible"]},
        "owner": {"type": "string", "maxLength": 160},
    },
    "required": ["marking", "release_scope", "owner"],
}
_APPROVAL = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "approval_id": {"type": "string", "minLength": 1, "maxLength": 120},
        "scope": {"type": "string", "enum": ["trust", "write", "execute"]},
        "operation_id": {"type": "string", "minLength": 1, "maxLength": 160},
    },
    "required": ["approval_id", "scope"],
}


def _result_schema(properties: dict[str, Any], required: tuple[str, ...]) -> dict[str, Any]:
    return object_schema(properties, required=required)


_COMMON_STATE_PROPERTIES = {
    "schema_version": {"type": "string"},
    "outcome": {"type": "string"},
    "run_id": _RUN_ID,
    "state": {"type": ["object", "null"]},
    "error": {"type": ["object", "null"]},
    "run_state_changed": {"type": "boolean"},
}


CONTRACTS: tuple[ToolContract, ...] = (
    ToolContract(
        tool_id="oel.start_run.v1",
        title="Start a durable OEL foreground run",
        description=(
            "Accept one validated deterministic scenario below an authorized output root, "
            "return its durable run handle, and let the foreground owner publish terminal state."
        ),
        risk_class="R2_execute",
        oel_api="sim.execution.run_lifecycle.run_foreground",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("scenario_config", "run_lifecycle_state", "run_evidence"),
        writes=True,
        executes=True,
        input_schema=object_schema(
            handling_properties(
                {
                    "config_path": _PATH,
                    "output_dir": _PATH,
                    "resource_profile": {"type": "string", "enum": ["laptop-safe"], "default": "laptop-safe"},
                    "approval": _APPROVAL,
                    "trust_approval": _APPROVAL,
                }
            ),
            required=("config_path", "output_dir", "resource_profile", "approval", "trust_approval", "handling"),
        ),
        result_schema=_result_schema(
            {
                "status": {"const": "accepted"},
                "handle": {"type": "object"},
                "state": {"type": "object"},
                "output_dir": _PATH,
                "manifest_ref": _MANIFEST_REF,
                "normalized_config_sha256": _DIGEST,
                "source_config_sha256": _DIGEST,
                "state_root_configured": {"const": True},
            },
            (
                "status",
                "handle",
                "state",
                "output_dir",
                "manifest_ref",
                "normalized_config_sha256",
                "source_config_sha256",
                "state_root_configured",
            ),
        ),
        limits={
            "foreground_only": True,
            "resource_profile": "laptop-safe",
            "source_trust_approval_required": True,
            "state_root_environment": "OEL_MCP_RUN_STATE_ROOT",
        },
    ),
    ToolContract(
        tool_id="oel.await_run.v1",
        title="Await a durable OEL run",
        description="Wait for a terminal state or the next lifecycle event while binding the accepted run identity.",
        risk_class="R0_read",
        oel_api="sim.execution.run_lifecycle.await_run",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("run_lifecycle_state",),
        writes=False,
        input_schema=object_schema(
            handling_properties(
                {
                    "run_id": _RUN_ID,
                    "timeout_s": {"type": "number", "minimum": 0, "maximum": MAX_AWAIT_TIMEOUT_S},
                    "wake_condition": {"type": "string", "enum": ["terminal", "any_event"], "default": "terminal"},
                    "after_sequence": {"type": "integer", "minimum": 0, "default": 0},
                    "expected_normalized_config_sha256": _DIGEST,
                    "expected_manifest_ref": _MANIFEST_REF,
                }
            ),
            required=(
                "run_id", "timeout_s", "wake_condition", "after_sequence",
                "expected_normalized_config_sha256", "expected_manifest_ref", "handling",
            ),
        ),
        result_schema=_result_schema(
            {
                **_COMMON_STATE_PROPERTIES,
                "wait_requested_s": {"type": "number"},
                "wait_observed_s": {"type": "number"},
                "event": {"type": ["object", "null"]},
                "owner": {"type": ["object", "null"]},
            },
            ("schema_version", "outcome", "run_id", "wait_requested_s", "wait_observed_s", "state", "event", "error", "owner", "run_state_changed"),
        ),
        limits={"max_timeout_s": MAX_AWAIT_TIMEOUT_S, "state_root_environment": "OEL_MCP_RUN_STATE_ROOT"},
    ),
    ToolContract(
        tool_id="oel.inspect_execution.v1",
        title="Inspect durable OEL run state",
        description="Read a lifecycle manifest by opaque run identity with content identity binding.",
        risk_class="R0_read",
        oel_api="sim.execution.run_lifecycle.inspect_run",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("run_lifecycle_state",),
        writes=False,
        input_schema=object_schema(
            handling_properties(
                {
                    "run_id": _RUN_ID,
                    "expected_normalized_config_sha256": _DIGEST,
                    "expected_manifest_ref": _MANIFEST_REF,
                }
            ),
            required=("run_id", "expected_normalized_config_sha256", "expected_manifest_ref", "handling"),
        ),
        result_schema=_result_schema(_COMMON_STATE_PROPERTIES, ("schema_version", "outcome", "run_id", "state", "error", "run_state_changed")),
        limits={"state_root_environment": "OEL_MCP_RUN_STATE_ROOT"},
    ),
    ToolContract(
        tool_id="oel.run_events.v1",
        title="Read durable OEL run events",
        description="Read ordered lifecycle events after a supplied sequence number.",
        risk_class="R0_read",
        oel_api="sim.execution.run_lifecycle.LifecycleStore.read_events",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("run_lifecycle_state",),
        writes=False,
        input_schema=object_schema(
            handling_properties(
                {
                    "run_id": _RUN_ID,
                    "after_sequence": {"type": "integer", "minimum": 0, "default": 0},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100},
                    "expected_normalized_config_sha256": _DIGEST,
                    "expected_manifest_ref": _MANIFEST_REF,
                }
            ),
            required=(
                "run_id", "after_sequence", "limit", "expected_normalized_config_sha256",
                "expected_manifest_ref", "handling",
            ),
        ),
        result_schema=_result_schema(
            {
                "schema_version": {"type": "string"},
                "run_id": _RUN_ID,
                "events": {"type": "array", "items": {"type": "object"}},
                "run_state_changed": {"const": False},
            },
            ("schema_version", "run_id", "events", "run_state_changed"),
        ),
        limits={"max_events": 1000, "state_root_environment": "OEL_MCP_RUN_STATE_ROOT"},
    ),
    ToolContract(
        tool_id="oel.reconcile_run.v1",
        title="Reconcile a lost OEL run owner",
        description="Commit interrupted only after local owner loss is verified and the accepted identity matches.",
        risk_class="R1_write",
        oel_api="sim.execution.run_lifecycle.reconcile_stale_run",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("run_lifecycle_state",),
        writes=True,
        input_schema=object_schema(
            handling_properties(
                {
                    "run_id": _RUN_ID,
                    "expected_normalized_config_sha256": _DIGEST,
                    "expected_manifest_ref": _MANIFEST_REF,
                    "approval": _APPROVAL,
                }
            ),
            required=(
                "run_id", "expected_normalized_config_sha256", "expected_manifest_ref",
                "approval", "handling",
            ),
        ),
        result_schema=_result_schema(
            {
                "schema_version": {"type": "string"},
                "outcome": {"type": "string"},
                "run_id": _RUN_ID,
                "state": {"type": ["object", "null"]},
                "owner": {"type": ["object", "null"]},
                "error": {"type": ["object", "null"]},
                "run_state_changed": {"type": "boolean"},
            },
            ("schema_version", "outcome", "run_id", "state", "owner", "error", "run_state_changed"),
        ),
        limits={"state_root_environment": "OEL_MCP_RUN_STATE_ROOT"},
    ),
)


def _state_root() -> Path:
    """Return the host-configured private lifecycle state root.

    A model request must never select this location.  Requiring an explicit
    environment variable also prevents lifecycle locators from being written
    into an MCP-authorized data root by accident.
    """

    raw = os.environ.get("OEL_MCP_RUN_STATE_ROOT", "").strip()
    blockers = state_root_readiness_blockers(raw)
    if blockers:
        raise PermissionError(_state_root_error(blockers[0]))
    return Path(raw).expanduser()


_STATE_ROOT_ERROR_MESSAGES = {
    "state_root_not_configured": "Durable MCP runs require OEL_MCP_RUN_STATE_ROOT configured by the host.",
    "state_root_not_absolute": "OEL_MCP_RUN_STATE_ROOT must be an absolute host path.",
    "state_root_not_normalized": "OEL_MCP_RUN_STATE_ROOT must be normalized and contain no traversal components.",
    "state_root_invalid": "OEL_MCP_RUN_STATE_ROOT is not a valid host path.",
    "state_root_uninspectable": "OEL_MCP_RUN_STATE_ROOT could not be inspected safely.",
    "state_root_symlink_component": "OEL_MCP_RUN_STATE_ROOT cannot contain symlink components.",
    "state_root_not_directory": "OEL_MCP_RUN_STATE_ROOT must resolve through directories.",
    "state_root_not_writable": "OEL_MCP_RUN_STATE_ROOT is not writable by the MCP host.",
    "state_root_overlaps_authorized_root": "Lifecycle state root must be outside authorized data roots.",
    "state_root_contains_authorized_root": "Lifecycle state root must not contain an authorized data root.",
}


def _state_root_error(blocker: str) -> str:
    return _STATE_ROOT_ERROR_MESSAGES.get(blocker, "OEL_MCP_RUN_STATE_ROOT is not valid for durable lifecycle state.")


def state_root_readiness_blockers(
    raw: str | os.PathLike[str] | None,
    *,
    authorized_roots: tuple[str | os.PathLike[str], ...] = (),
) -> tuple[str, ...]:
    """Return fail-closed host-root blockers without creating lifecycle state.

    This helper is shared by MCP discovery and lifecycle admission so a host
    cannot be told that durable runs are ready under a root the store would
    later reject.  A missing final directory is allowed; ``LifecycleStore``
    creates it below an existing, no-follow directory chain.
    """

    value = "" if raw is None else str(raw).strip()
    if not value:
        return ("state_root_not_configured",)
    try:
        candidate = Path(value).expanduser()
    except (OSError, RuntimeError, TypeError, ValueError):
        return ("state_root_invalid",)
    if not candidate.is_absolute():
        return ("state_root_not_absolute",)
    if any(part in {"", ".", ".."} for part in candidate.parts[1:]):
        return ("state_root_not_normalized",)
    try:
        lexical = Path(os.path.abspath(os.fspath(candidate)))
    except (OSError, TypeError, ValueError):
        return ("state_root_invalid",)

    current = Path(lexical.anchor)
    existing = current
    for part in lexical.parts[1:]:
        current = current / part
        try:
            metadata = os.lstat(current)
        except FileNotFoundError:
            break
        except (OSError, ValueError):
            return ("state_root_uninspectable",)
        if stat.S_ISLNK(metadata.st_mode):
            return ("state_root_symlink_component",)
        if not stat.S_ISDIR(metadata.st_mode):
            return ("state_root_not_directory",)
        existing = current

    try:
        state_abs = lexical.resolve(strict=False)
        for root in authorized_roots:
            root_abs = Path(root).expanduser().resolve(strict=False)
            try:
                state_abs.relative_to(root_abs)
                return ("state_root_overlaps_authorized_root",)
            except ValueError:
                pass
            try:
                root_abs.relative_to(state_abs)
                return ("state_root_contains_authorized_root",)
            except ValueError:
                pass
    except (OSError, RuntimeError, ValueError):
        return ("state_root_uninspectable",)
    if not os.access(existing, os.R_OK | os.W_OK | os.X_OK):
        return ("state_root_not_writable",)
    return ()


def _lifecycle_store(handler: Any) -> LifecycleStore:
    roots = tuple(dict.fromkeys((*handler.path_policy.read_roots, *handler.path_policy.write_roots)))
    if not roots:
        raise PermissionError("Durable MCP runs require an authorized output root.")
    state_root = _state_root()
    blockers = state_root_readiness_blockers(state_root, authorized_roots=roots)
    if blockers:
        raise PermissionError(_state_root_error(blockers[0]))
    return LifecycleStore(state_root=state_root, allowed_output_roots=roots)


def _output_root(handler: Any, output: Path) -> Path:
    for root in handler.path_policy.write_roots:
        try:
            output.relative_to(root)
        except ValueError:
            continue
        return root
    raise PermissionError("Lifecycle output is outside authorized write roots.")


def _optional_identity(arguments: dict[str, Any]) -> dict[str, str | None]:
    return {
        "expected_normalized_config_sha256": arguments.get("expected_normalized_config_sha256"),
        "expected_manifest_ref": arguments.get("expected_manifest_ref"),
    }


def _require_identity(store: LifecycleStore, arguments: dict[str, Any]) -> None:
    """Bind an event read to the accepted manifest before reading its log."""

    observed = inspect_run(store, arguments["run_id"], **_optional_identity(arguments))
    if observed.outcome == "found":
        return
    message = str((observed.error or {}).get("message", "Lifecycle identity could not be verified."))
    if observed.outcome == "identity_mismatch":
        raise RunIdentityMismatchError(message)
    if observed.outcome == "not_found":
        raise RunNotFoundError(message)
    raise RunPolicyError(message)


def _run_result(result: Any) -> dict[str, Any]:
    return result.to_dict() if hasattr(result, "to_dict") else dict(result)


def _start_async(handler: Any, arguments: dict[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    del progress
    if cancel_event is not None and cancel_event.is_set():
        raise MCPExecutionCancelled("The MCP request was cancelled before accepting the run.")
    # Keep the lexical config path and require the descriptor-bound no-follow
    # check.  ``resolve_read`` follows a symlink and is appropriate for legacy
    # read-only consumers, while a run owner must bind the exact config inode.
    config_path = handler.path_policy.authorized_read_path(arguments["config_path"], kind="file")
    output = handler.path_policy.resolve_write(arguments["output_dir"])
    root = _output_root(handler, output)
    prepared = prepare_foreground_run(
        config_path=config_path,
        output_dir=output,
        output_root=root,
        workspace_root=Path(__file__).resolve().parents[2],
        resource_profile=str(arguments.get("resource_profile", "laptop-safe")),
        read_roots=tuple(handler.path_policy.read_roots),
        require_secure_reads=True,
    )
    enforce_ceiling = getattr(handler, "_enforce_approval_resource_ceiling", None)
    if callable(enforce_ceiling):
        enforce_ceiling(prepared.resource_plan)
    store = _lifecycle_store(handler)
    published = threading.Event()
    publication_lock = threading.Lock()
    outcome: tuple[Any, dict[str, Any]] | BaseException | None = None

    def publish(value: tuple[Any, dict[str, Any]] | BaseException) -> bool:
        # Only one outcome can win. Once accepted, the durable lifecycle
        # reports later owner failures independently of the start request.
        nonlocal outcome
        with publication_lock:
            if outcome is not None:
                return False
            outcome = value
            published.set()
            return True

    def on_handle(handle: Any) -> None:
        try:
            observed = inspect_run(store, handle.identity.run_id)
            if observed.outcome != "found" or observed.state is None:
                raise RuntimeError("The accepted lifecycle run could not be observed.")
        except BaseException as exc:
            publish(exc)
            # Abort before execution if the caller cannot observe acceptance.
            raise
        if not publish((handle, observed.state)):
            raise RuntimeError("The start request timed out before acceptance.")

    def run() -> None:
        try:
            run_foreground(
                prepared,
                store=store,
                on_handle=on_handle,
                # ``redirect_stdout``/``redirect_stderr`` are process-global
                # context managers.  A detached SDK worker must not capture
                # the MCP transport (or another request's output) into its
                # execution log, so leave transport streams untouched.
                capture_execution_output=False,
            )
        except BaseException as exc:  # owner loss is represented by lifecycle state
            publish(exc)
        else:
            if not published.is_set():
                publish(RuntimeError("The lifecycle owner exited before publishing an accepted run handle."))
        finally:
            # The detached owner retains the store only for the duration of
            # foreground execution.  Observation calls reopen their own
            # descriptor-bound store, so this prevents a server-side resource
            # leak without invalidating the accepted response.
            store.close()

    worker = threading.Thread(target=run, name="oel-mcp-foreground-run", daemon=True)
    worker.start()
    if not published.wait(10.0):
        publish(RuntimeError("The lifecycle owner did not publish an accepted run handle."))
    if isinstance(outcome, BaseException):
        raise outcome
    assert outcome is not None
    handle, state = outcome
    return {
        "status": "accepted",
        "handle": handle.to_dict(),
        "state": state,
        "output_dir": str(prepared.output_dir),
        "manifest_ref": handle.identity.manifest_ref,
        "normalized_config_sha256": handle.identity.normalized_config_sha256,
        "source_config_sha256": handle.identity.source_config_sha256,
        "state_root_configured": True,
    }


def dispatch(
    self: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Event | None = None,
    progress: Any | None = None,
) -> dict[str, Any] | None:
    """Dispatch one lifecycle contract using the host handler's envelope."""

    if contract.tool_id not in {item.tool_id for item in CONTRACTS}:
        return None

    if contract.tool_id == "oel.start_run.v1":
        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=lambda: _start_async(self, arguments, cancel_event=cancel_event, progress=progress),
            outcome_status=lambda _result: "accepted",
            evidence=lambda _result: {"complete": False, "empty": False, "truncated": False},
        )
    if contract.tool_id == "oel.await_run.v1":
        def operation() -> dict[str, Any]:
            with _lifecycle_store(self) as store:
                result = await_run(store, arguments["run_id"], timeout_s=float(arguments["timeout_s"]), wake_condition=str(arguments.get("wake_condition", "terminal")), after_sequence=int(arguments.get("after_sequence", 0)), **_optional_identity(arguments))
                return _run_result(result)

        return self._envelope(contract=contract, arguments=arguments, operation=operation, outcome_status=lambda _result: "completed", evidence=lambda result: {"complete": str(result.get("outcome")) in {"terminal", "event"}, "empty": False, "truncated": False})
    if contract.tool_id == "oel.inspect_execution.v1":
        def operation() -> dict[str, Any]:
            with _lifecycle_store(self) as store:
                return _run_result(inspect_run(store, arguments["run_id"], **_optional_identity(arguments)))

        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=operation,
            evidence=lambda result: {
                "complete": result["outcome"] == "found",
                "empty": result["state"] is None,
                "truncated": False,
            },
        )
    if contract.tool_id == "oel.run_events.v1":
        limit = int(arguments.get("limit", 100))
        truncated = False

        def operation() -> dict[str, Any]:
            nonlocal truncated
            with _lifecycle_store(self) as store:
                _require_identity(store, arguments)
                # Look ahead in the same snapshot. The acyclic lifecycle has
                # fewer transitions than the store's 1000-event read cap.
                events = store.read_events(
                    arguments["run_id"],
                    after_sequence=int(arguments.get("after_sequence", 0)),
                    limit=min(limit + 1, 1000),
                )
                truncated = len(events) > limit
                return {
                    "schema_version": EVENTS_RESULT_SCHEMA,
                    "run_id": arguments["run_id"],
                    "events": [item.to_dict() for item in events[:limit]],
                    "run_state_changed": False,
                }

        return self._envelope(
            contract=contract,
            arguments=arguments,
            operation=operation,
            evidence=lambda result: {
                "complete": not truncated,
                "empty": not result["events"],
                "truncated": truncated,
            },
        )
    if contract.tool_id == "oel.reconcile_run.v1":
        def operation() -> dict[str, Any]:
            # Reconciliation only has the already-recorded lifecycle state,
            # not a detached producer resource plan.  Enforce any deferred
            # grant ceiling with no metrics before even opening the lifecycle
            # store; configured ceilings therefore fail closed rather than
            # being silently accepted for this unsupported mutation path
            # (including absolute output ceilings).
            enforce_ceiling = getattr(self, "_enforce_approval_resource_ceiling", None)
            if callable(enforce_ceiling):
                enforce_ceiling(None)
            with _lifecycle_store(self) as store:
                return _run_result(reconcile_stale_run(store, arguments["run_id"], **_optional_identity(arguments)))

        return self._envelope(contract=contract, arguments=arguments, operation=operation, outcome_status=lambda _result: "completed", evidence=lambda result: {"complete": str(result.get("outcome")) in {"interrupted", "already_terminal"}, "empty": False, "truncated": False})
    return None


__all__ = ["CONTRACTS", "dispatch", "state_root_readiness_blockers"]
