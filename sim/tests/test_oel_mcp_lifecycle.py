from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import integrations.oel_mcp.lifecycle_tools as lifecycle_tools
from integrations.oel_mcp.approval_grants import ApprovalGrant, ApprovalGrantStore, canonical_request_digest
from integrations.oel_mcp.base_handlers import BaseOELMCPHandlers
from integrations.oel_mcp.contracts import ToolContract
from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.lifecycle_tools import CONTRACTS, dispatch
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from sim.execution.run_lifecycle.store import LifecycleStore
from sim.security import ConfigPathPolicy, ConfigPathSecurityError, SecureReadChanged, SecureReadError

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "automation_smoke.yaml"


def _handler(monkeypatch, tmp_path: Path) -> BaseOELMCPHandlers:
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    state_root = tmp_path / "state"
    monkeypatch.setenv("OEL_MCP_RUN_STATE_ROOT", str(state_root))
    monkeypatch.setenv("OEL_MCP_EXECUTION_APPROVAL_IDS", "test-execution")
    monkeypatch.setenv("OEL_MCP_TRUST_APPROVAL_IDS", "test-trust")
    return BaseOELMCPHandlers(
        profile="public_local",
        contracts={contract.tool_id: contract for contract in CONTRACTS},
        read_roots=(ROOT,),
        write_roots=(output_root,),
        approval_policy=ExecutionApprovalPolicy.configured(),
    )


def _describing_handler(monkeypatch, tmp_path: Path) -> BaseOELMCPHandlers:
    handler = _handler(monkeypatch, tmp_path)
    describe = ToolContract(
        tool_id="oel.describe_capabilities.v1",
        title="Describe OEL capabilities",
        description="Test discovery contract.",
        risk_class="R0_read",
        oel_api="sim.describe_capabilities",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("capability_metadata",),
        writes=False,
        input_schema={"type": "object", "additionalProperties": False, "properties": {}},
        result_schema={"type": "object", "additionalProperties": True},
    )
    handler.contracts = {describe.tool_id: describe, **handler.contracts}
    return handler


def _start_arguments(output_dir: Path) -> dict:
    return {
        "config_path": str(CONFIG),
        "output_dir": str(output_dir),
        "resource_profile": "laptop-safe",
        "approval": {"approval_id": "test-execution", "scope": "execute"},
        "trust_approval": {"approval_id": "test-trust", "scope": "trust"},
        "handling": {"marking": "PUBLIC", "release_scope": "public", "owner": ""},
    }


def test_public_mcp_lifecycle_start_await_inspect_and_events(monkeypatch, tmp_path: Path) -> None:
    handler = _handler(monkeypatch, tmp_path)
    start = dispatch(
        handler,
        handler.contracts["oel.start_run.v1"],
        _start_arguments(tmp_path / "outputs" / "run"),
    )

    assert start is not None
    assert start["status"] == "accepted"
    assert start["result"]["status"] == "accepted"
    handle = start["result"]["handle"]
    identity = {
        "run_id": handle["run_id"],
        "expected_manifest_ref": start["result"]["manifest_ref"],
        "expected_normalized_config_sha256": start["result"]["normalized_config_sha256"],
        "handling": {"marking": "PUBLIC", "release_scope": "public", "owner": ""},
    }

    awaited = dispatch(
        handler,
        handler.contracts["oel.await_run.v1"],
        {**identity, "timeout_s": 30.0, "wake_condition": "terminal", "after_sequence": 0},
    )
    assert awaited is not None
    assert awaited["status"] == "completed"
    assert awaited["result"]["outcome"] == "terminal"
    assert awaited["result"]["state"]["state"] == "completed"

    inspected = dispatch(handler, handler.contracts["oel.inspect_execution.v1"], identity)
    assert inspected is not None
    assert inspected["result"]["outcome"] == "found"
    assert inspected["evidence"] == {"complete": True, "empty": False, "truncated": False}
    assert inspected["result"]["state"]["state"] == "completed"

    events = dispatch(
        handler,
        handler.contracts["oel.run_events.v1"],
        {**identity, "after_sequence": 0, "limit": 100},
    )
    assert events is not None
    for after, expected_event, truncated in ((0, "accepted", True), (4, "completed", False)):
        page = dispatch(
            handler,
            handler.contracts["oel.run_events.v1"],
            {**identity, "after_sequence": after, "limit": 1},
        )
        assert [row["event"] for row in page["result"]["events"]] == [expected_event]
        assert page["evidence"] == {"complete": not truncated, "empty": False, "truncated": truncated}
    assert [item["event"] for item in events["result"]["events"]] == [
        "accepted", "starting", "running", "finalizing", "completed"
    ]


def test_public_mcp_lifecycle_await_retries_transient_manifest_change(
    monkeypatch, tmp_path: Path,
) -> None:
    handler = _handler(monkeypatch, tmp_path)
    start = dispatch(
        handler,
        handler.contracts["oel.start_run.v1"],
        _start_arguments(tmp_path / "outputs" / "transient-observation"),
    )
    assert start is not None and start["status"] == "accepted"
    accepted = start["result"]
    handle = accepted["handle"]
    identity = {
        "run_id": handle["run_id"],
        "expected_manifest_ref": accepted["manifest_ref"],
        "expected_normalized_config_sha256": accepted["normalized_config_sha256"],
        "handling": {"marking": "PUBLIC", "release_scope": "public", "owner": ""},
    }

    original_read_manifest = LifecycleStore.read_manifest
    transient = {"raised": False}

    def read_manifest_once_with_transient_change(store: LifecycleStore, run_id: str):
        if not transient["raised"]:
            transient["raised"] = True
            raise SecureReadChanged("synthetic concurrent manifest publication")
        return original_read_manifest(store, run_id)

    monkeypatch.setattr(LifecycleStore, "read_manifest", read_manifest_once_with_transient_change)
    awaited = dispatch(
        handler,
        handler.contracts["oel.await_run.v1"],
        {**identity, "timeout_s": 30.0, "wake_condition": "terminal", "after_sequence": 0},
    )

    assert awaited is not None
    assert awaited["status"] == "completed"
    assert awaited["result"]["outcome"] == "terminal"
    assert awaited["result"]["state"]["state"] == "completed"


def test_public_mcp_lifecycle_reconcile_enforces_deferred_ceiling_before_mutation(monkeypatch) -> None:
    calls: list[tuple[str, object]] = []

    class _Store:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

    class _Handler:
        def _envelope(self, *, operation, **_kwargs):
            return operation()

        def _enforce_approval_resource_ceiling(self, metrics):
            calls.append(("ceiling", metrics))

    def fake_reconcile(store, run_id, **_kwargs):
        del store
        calls.append(("mutate", run_id))
        return {
            "outcome": "already_terminal",
            "run_id": run_id,
            "state": None,
            "owner": None,
            "error": None,
            "run_state_changed": False,
        }

    def fake_lifecycle_store(_handler):
        calls.append(("store_opened", None))
        return _Store()

    monkeypatch.setattr(lifecycle_tools, "_lifecycle_store", fake_lifecycle_store)
    monkeypatch.setattr(lifecycle_tools, "reconcile_stale_run", fake_reconcile)
    contract = next(item for item in CONTRACTS if item.tool_id == "oel.reconcile_run.v1")
    result = dispatch(
        _Handler(),
        contract,
        {
            "run_id": "run-1",
            "expected_manifest_ref": "manifest-1",
            "expected_normalized_config_sha256": "a" * 64,
            "approval": {"approval_id": "bounded", "scope": "write"},
            "handling": {"marking": "PUBLIC", "release_scope": "public", "owner": ""},
        },
    )

    assert result["outcome"] == "already_terminal"
    assert calls == [("ceiling", None), ("store_opened", None), ("mutate", "run-1")]


def test_public_mcp_lifecycle_start_rejects_unsupported_output_ceiling_before_mutation(
    monkeypatch, tmp_path: Path,
) -> None:
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    state_root = tmp_path / "state"
    monkeypatch.setenv("OEL_MCP_RUN_STATE_ROOT", str(state_root))
    monkeypatch.setenv("OEL_MCP_OPERATION_LEDGER_ROOT", str(tmp_path / "ledger"))
    arguments = _start_arguments(output_root / "bounded-output")
    arguments["approval"] = {"approval_id": "bounded-execution", "scope": "execute"}
    grant = ApprovalGrant(
        grant_id="bounded-execution",
        scopes=frozenset({"execute"}),
        tool_ids=frozenset({"oel.start_run.v1"}),
        reviewed_arguments_sha256=canonical_request_digest("oel.start_run.v1", arguments),
        resource_ceiling={"output_bytes": 0},
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    handler = PublicOELMCPHandlers(
        read_roots=(ROOT,),
        write_roots=(output_root,),
        approval_policy=ExecutionApprovalPolicy(
            trust_approval_ids=frozenset({"test-trust"}),
            grant_store=ApprovalGrantStore([grant]),
        ),
    )

    result = handler.call("oel.start_run.v1", arguments)

    assert result["status"] == "failed"
    assert result["error"]["type"] == "ApprovalGrantMismatch"
    assert "output_bytes" in result["error"]["message"]
    assert not (output_root / "bounded-output").exists()


def test_public_mcp_lifecycle_requires_private_state_and_binds_identity(monkeypatch, tmp_path: Path) -> None:
    handler = _handler(monkeypatch, tmp_path)
    monkeypatch.delenv("OEL_MCP_RUN_STATE_ROOT")
    missing_state = dispatch(
        handler,
        handler.contracts["oel.start_run.v1"],
        _start_arguments(tmp_path / "outputs" / "missing-state"),
    )
    assert missing_state is not None
    assert missing_state["status"] == "failed"
    assert missing_state["error"]["type"] == "PermissionError"

    monkeypatch.setenv("OEL_MCP_RUN_STATE_ROOT", str(tmp_path / "state"))
    started = dispatch(
        handler,
        handler.contracts["oel.start_run.v1"],
        _start_arguments(tmp_path / "outputs" / "identity"),
    )
    assert started is not None and started["result"] is not None
    handle = started["result"]["handle"]
    mismatch = dispatch(
        handler,
        handler.contracts["oel.inspect_execution.v1"],
        {
            "run_id": handle["run_id"],
            "expected_manifest_ref": started["result"]["manifest_ref"],
            "expected_normalized_config_sha256": "0" * 64,
            "handling": {"marking": "PUBLIC", "release_scope": "public", "owner": ""},
        },
    )
    assert mismatch is not None
    assert mismatch["result"]["outcome"] == "identity_mismatch"
    assert mismatch["evidence"] == {"complete": False, "empty": True, "truncated": False}
    event_mismatch = dispatch(
        handler,
        handler.contracts["oel.run_events.v1"],
        {
            "run_id": handle["run_id"],
            "expected_manifest_ref": started["result"]["manifest_ref"],
            "expected_normalized_config_sha256": "0" * 64,
            "after_sequence": 0,
            "limit": 100,
            "handling": {"marking": "PUBLIC", "release_scope": "public", "owner": ""},
        },
    )
    assert event_mismatch is not None
    assert event_mismatch["status"] == "failed"
    assert event_mismatch["error"]["type"] == "RunIdentityMismatchError"


def test_describe_capabilities_reports_lifecycle_state_root_readiness(monkeypatch, tmp_path: Path) -> None:
    handler = _describing_handler(monkeypatch, tmp_path)
    monkeypatch.delenv("OEL_MCP_RUN_STATE_ROOT")
    missing = handler.describe_capabilities()["result"]
    rows = {item["tool_id"]: item for item in missing["readiness"]["tools"]}
    assert rows["oel.start_run.v1"]["configuration_ready"] is False
    assert "state_root_not_configured" in rows["oel.start_run.v1"]["blockers"]
    assert "state_root_not_configured" in rows["oel.inspect_execution.v1"]["blockers"]

    monkeypatch.setenv("OEL_MCP_RUN_STATE_ROOT", "relative-state")
    relative = handler.describe_capabilities()["result"]
    rows = {item["tool_id"]: item for item in relative["readiness"]["tools"]}
    assert rows["oel.await_run.v1"]["blockers"] == ["state_root_not_absolute"]

    private_missing = tmp_path / "private-state" / "nested"
    monkeypatch.setenv("OEL_MCP_RUN_STATE_ROOT", str(private_missing))
    ready = handler.describe_capabilities()["result"]
    rows = {item["tool_id"]: item for item in ready["readiness"]["tools"]}
    assert rows["oel.inspect_execution.v1"]["configuration_ready"] is True
    assert not private_missing.exists(), "discovery must not create host lifecycle state"

    overlap = tmp_path / "outputs" / "state"
    monkeypatch.setenv("OEL_MCP_RUN_STATE_ROOT", str(overlap))
    blocked = handler.describe_capabilities()["result"]
    rows = {item["tool_id"]: item for item in blocked["readiness"]["tools"]}
    assert "state_root_overlaps_authorized_root" in rows["oel.inspect_execution.v1"]["blockers"]


def test_observation_contracts_require_both_identity_pins(monkeypatch, tmp_path: Path) -> None:
    handler = _handler(monkeypatch, tmp_path)
    handling = {"marking": "PUBLIC", "release_scope": "public", "owner": ""}
    with pytest.raises(ValueError) as inspect_error:
        handler.call("oel.inspect_execution.v1", {"run_id": "unknown", "handling": handling})
    assert getattr(inspect_error.value, "oel_recovery_code", "") == "tool.arguments_invalid"
    with pytest.raises(ValueError) as await_error:
        handler.call(
            "oel.await_run.v1",
            {
                "run_id": "unknown",
                "timeout_s": 0,
                "wake_condition": "terminal",
                "after_sequence": 0,
                "handling": handling,
            },
        )
    assert getattr(await_error.value, "oel_recovery_code", "") == "tool.arguments_invalid"


def test_integrated_public_handler_lifecycle_roundtrip_and_collision(monkeypatch, tmp_path: Path) -> None:
    output_root = tmp_path / "public-outputs"
    output_root.mkdir()
    monkeypatch.setenv("OEL_MCP_RUN_STATE_ROOT", str(tmp_path / "private-state"))
    monkeypatch.setenv("OEL_MCP_EXECUTION_APPROVAL_IDS", "public-execution")
    monkeypatch.setenv("OEL_MCP_TRUST_APPROVAL_IDS", "public-trust")
    handler = PublicOELMCPHandlers(
        read_roots=(ROOT,),
        write_roots=(output_root,),
        approval_policy=ExecutionApprovalPolicy.configured(),
    )
    readiness = {
        item["tool_id"]: item
        for item in handler.describe_capabilities()["result"]["readiness"]["tools"]
    }
    assert readiness["oel.start_run.v1"]["configuration_ready"] is True
    handling = {"marking": "PUBLIC", "release_scope": "public", "owner": ""}
    arguments = {
        "config_path": str(CONFIG),
        "output_dir": str(output_root / "run"),
        "resource_profile": "laptop-safe",
        "approval": {"approval_id": "public-execution", "scope": "execute"},
        "trust_approval": {"approval_id": "public-trust", "scope": "trust"},
        "handling": handling,
    }
    started = handler.call("oel.start_run.v1", arguments)
    assert started["status"] == "accepted"
    accepted = started["result"]
    identity = {
        "run_id": accepted["handle"]["run_id"],
        "expected_manifest_ref": accepted["manifest_ref"],
        "expected_normalized_config_sha256": accepted["normalized_config_sha256"],
        "handling": handling,
    }
    awaited = handler.call(
        "oel.await_run.v1",
        {**identity, "timeout_s": 30.0, "wake_condition": "terminal", "after_sequence": 0},
    )
    inspected = handler.call("oel.inspect_execution.v1", identity)
    events = handler.call("oel.run_events.v1", {**identity, "after_sequence": 0, "limit": 100})
    assert awaited["result"]["state"]["state"] == "completed"
    assert inspected["result"]["outcome"] == "found"
    assert [item["event"] for item in events["result"]["events"]] == [
        "accepted", "starting", "running", "finalizing", "completed"
    ]

    collision = handler.call("oel.start_run.v1", arguments)
    assert collision["status"] == "failed"
    assert collision["error"]["type"] == "FileExistsError"


def test_secure_lifecycle_config_policy_rejects_nested_symlink(tmp_path: Path) -> None:
    target = tmp_path / "trusted.dat"
    target.write_bytes(b"trusted")
    link = tmp_path / "nested.dat"
    link.symlink_to(target)
    policy = ConfigPathPolicy(
        config_path=tmp_path / "scenario.yaml",
        workspace_root=tmp_path,
        read_roots=(tmp_path,),
        write_roots=(tmp_path,),
        require_secure_reads=True,
    )

    with pytest.raises((ConfigPathSecurityError, SecureReadError, OSError)):
        policy.resolve_input_file("nested.dat", purpose="nested lifecycle input", base_dir=tmp_path)


def test_start_operation_ledger_replays_acceptance_without_restarting(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OEL_MCP_OPERATION_LEDGER_ROOT", str(tmp_path / "ledger"))
    handler = _handler(monkeypatch, tmp_path)
    contract = handler.contracts["oel.start_run.v1"]
    assert "accepted" in contract.mcp_definition()["outputSchema"]["properties"]["status"]["enum"]
    args = _start_arguments(tmp_path / "outputs" / "once")
    args["approval"]["operation_id"] = "single-start"
    first = dispatch(handler, contract, args)
    assert first is not None and first["status"] == "accepted"
    accepted = first["result"]
    identity = {
        "run_id": accepted["handle"]["run_id"],
        "expected_manifest_ref": accepted["manifest_ref"],
        "expected_normalized_config_sha256": accepted["normalized_config_sha256"],
        "handling": args["handling"],
    }
    awaited = dispatch(
        handler,
        handler.contracts["oel.await_run.v1"],
        {**identity, "timeout_s": 30.0, "wake_condition": "terminal", "after_sequence": 0},
    )
    assert awaited["result"]["state"]["state"] == "completed"
    replay = dispatch(handler, contract, args)
    assert replay["status"] == "accepted"
    assert replay["result"]["handle"] == accepted["handle"]


@pytest.mark.parametrize("ordering", ["owner_error", "observer_error", "timeout", "preaccept_error"])
def test_start_publishes_exactly_one_outcome(monkeypatch, tmp_path: Path, ordering: str) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    handler = _handler(monkeypatch, tmp_path)
    output = tmp_path / "outputs" / "publication"
    store = Mock()
    handle = Mock()
    handle.identity = SimpleNamespace(
        run_id="opaque", manifest_ref="oel-run-ref:test",
        normalized_config_sha256="a" * 64, source_config_sha256="b" * 64,
    )
    handle.to_dict.return_value = {"run_id": "opaque"}
    observed = SimpleNamespace(
        outcome="observer_error" if ordering == "observer_error" else "found",
        state={"state": "accepted"},
    )
    executed = Mock()

    def foreground(prepared, *, on_handle, **kwargs):
        if ordering == "preaccept_error":
            raise ValueError("owner failed before accepting")
        on_handle(handle)
        executed()
        raise OSError("owner lost after publication")

    # Run the worker deterministically before the caller resumes or after timeout.
    threads = Mock(wraps=lifecycle_tools.threading)
    threads.Thread = Mock()
    if ordering == "timeout":
        threads.Event = Mock()
        threads.Event.return_value.wait.return_value = False
    else:
        threads.Thread.return_value.start.side_effect = lambda: threads.Thread.call_args.kwargs["target"]()
    prepared = SimpleNamespace(output_dir=output, resource_plan={})
    monkeypatch.setattr(lifecycle_tools, "threading", threads)
    monkeypatch.setattr(lifecycle_tools, "prepare_foreground_run", lambda **kw: prepared)
    monkeypatch.setattr(lifecycle_tools, "_lifecycle_store", lambda handler: store)
    monkeypatch.setattr(lifecycle_tools, "run_foreground", foreground)
    monkeypatch.setattr(lifecycle_tools, "inspect_run", lambda *args: observed)

    result = dispatch(handler, handler.contracts["oel.start_run.v1"], _start_arguments(output))
    if ordering == "timeout":
        threads.Thread.call_args.kwargs["target"]()
    store.close.assert_called_once()
    if ordering == "owner_error":
        executed.assert_called_once()
        assert result["status"] == "accepted"
        assert result["result"]["handle"] == {"run_id": "opaque"}
        assert result["result"]["state"] == observed.state
        assert not result["evidence"]["complete"]
    else:
        assert result["status"] == "failed"
        assert result["error"]["type"] == ("ValueError" if ordering == "preaccept_error" else "RuntimeError")
        executed.assert_not_called()
