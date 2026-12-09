from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from integrations.oel_mcp.approval_grants import ApprovalGrant, ApprovalGrantStore, canonical_request_digest
from integrations.oel_mcp.base_handlers import BaseOELMCPHandlers
from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import ExecutionApprovalPolicy, secure_staged_file
from integrations.oel_mcp.public_registry import APPROVAL_SCHEMA

TOOL_ID = "oel.test_staged_output_grant.v1"
HANDLING = {"marking": "PUBLIC", "release_scope": "public"}


def _contract() -> ToolContract:
    return ToolContract(
        tool_id=TOOL_ID,
        title="Test staged output grant",
        description="Exercise the shared MCP staged-output approval boundary.",
        risk_class="R1_write",
        oel_api="test.staged_output",
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("test",),
        writes=True,
        input_schema=object_schema(
            handling_properties(
                {
                    "output_path": {"type": "string", "minLength": 1},
                    "preflight": {"type": "boolean"},
                    "approval": APPROVAL_SCHEMA,
                }
            ),
            required=("output_path", "preflight", "approval", "handling"),
        ),
        result_schema=object_schema(
            {"status": {"const": "ok"}},
            required=("status",),
        ),
    )


class _Handler(BaseOELMCPHandlers):
    def __init__(self, root: Path, grant: ApprovalGrant) -> None:
        super().__init__(
            profile="public_local",
            contracts={TOOL_ID: _contract()},
            read_roots=(root,),
            write_roots=(root,),
            approval_policy=ExecutionApprovalPolicy(
                grant_store=ApprovalGrantStore([grant]),
            ),
        )
        self.seen_plans: list[dict[str, Any] | None] = []

    def _enforce_approval_resource_ceiling(self, resource_plan: dict[str, Any] | None) -> None:
        self._record_approval_resource_plan(resource_plan)
        self.seen_plans.append(None if resource_plan is None else dict(resource_plan))
        metrics = {"resource_plan": dict(resource_plan)} if resource_plan is not None else None
        self.approval_policy.enforce_resource_ceiling(self._current_approval(), metrics)

    def _call_contract(
        self,
        contract: ToolContract,
        arguments: dict[str, Any],
        *,
        cancel_event: Any | None = None,
        progress: Any | None = None,
    ) -> dict[str, Any]:
        del cancel_event, progress

        def operation() -> dict[str, Any]:
            if arguments["preflight"]:
                # The producer supplies an optimistic zero before private
                # staging; the shared boundary replaces it with actual bytes.
                self._enforce_approval_resource_ceiling({"input_bytes": 3, "output_bytes": 0})
            with secure_staged_file(
                self.path_policy,
                arguments["output_path"],
                active_opid=self.active_operation_id,
            ) as (_transaction, staged):
                staged.write_bytes(b"payload")
            return {"status": "ok"}

        return self._envelope(contract=contract, arguments=arguments, operation=operation)


def _arguments(root: Path, *, preflight: bool) -> dict[str, Any]:
    return {
        "output_path": str(root / "artifact.json"),
        "preflight": preflight,
        "approval": {"approval_id": "grant", "scope": "write"},
        "handling": HANDLING,
    }


def _grant(arguments: dict[str, Any], *, resource_ceiling: dict[str, int]) -> ApprovalGrant:
    return ApprovalGrant(
        grant_id="grant",
        scopes=frozenset({"write"}),
        tool_ids=frozenset({TOOL_ID}),
        reviewed_arguments_sha256=canonical_request_digest(TOOL_ID, arguments),
        resource_ceiling=resource_ceiling,
        expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
    )


def test_shared_stage_checks_actual_output_after_preflight_metrics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    arguments = _arguments(tmp_path, preflight=True)
    grant = _grant(arguments, resource_ceiling={"input_bytes": 3, "output_bytes": 0})
    monkeypatch.setenv("OEL_MCP_OPERATION_LEDGER_ROOT", str(tmp_path.parent / "ledger-output"))
    handler = _Handler(tmp_path, grant)

    result = handler.call(TOOL_ID, arguments)

    assert result["status"] == "failed"
    assert result["error"]["type"] == "ApprovalGrantMismatch"
    assert "output_bytes ceiling" in result["error"]["message"]
    assert not (tmp_path / "artifact.json").exists()
    assert handler.seen_plans[-1]["input_bytes"] == 3
    assert handler.seen_plans[-1]["output_bytes"] == len(b"payload")


def test_explicit_unsupported_plan_stays_fail_closed_at_staged_boundary(
    tmp_path: Path,
    monkeypatch,
) -> None:
    arguments = _arguments(tmp_path, preflight=False)
    grant = _grant(arguments, resource_ceiling={"output_bytes": len(b"payload")})
    monkeypatch.setenv("OEL_MCP_OPERATION_LEDGER_ROOT", str(tmp_path.parent / "ledger-unsupported"))
    handler = _Handler(tmp_path, grant)

    # The route explicitly says its host plan is unsupported.  The shared
    # stage hook must not convert that into output-only support.
    original_call_contract = handler._call_contract

    def unsupported_call(contract: ToolContract, args: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            handler._enforce_approval_resource_ceiling(None)
            with secure_staged_file(handler.path_policy, args["output_path"]) as (_transaction, staged):
                staged.write_bytes(b"payload")
            return {"status": "ok"}

        return handler._envelope(contract=contract, arguments=args, operation=operation)

    handler._call_contract = unsupported_call  # type: ignore[method-assign]
    try:
        result = handler.call(TOOL_ID, arguments)
    finally:
        handler._call_contract = original_call_contract  # type: ignore[method-assign]

    assert result["status"] == "failed"
    assert result["error"]["type"] == "ApprovalGrantMismatch"
    assert "host-computed resource plan is required" in result["error"]["message"]
    assert not (tmp_path / "artifact.json").exists()


def test_input_only_grant_does_not_measure_legacy_stage_output(
    tmp_path: Path,
    monkeypatch,
) -> None:
    arguments = _arguments(tmp_path, preflight=True)
    grant = _grant(arguments, resource_ceiling={"input_bytes": 3})
    monkeypatch.setenv("OEL_MCP_OPERATION_LEDGER_ROOT", str(tmp_path.parent / "ledger-input"))
    handler = _Handler(tmp_path, grant)

    result = handler.call(TOOL_ID, arguments)

    assert result["status"] == "completed"
    assert (tmp_path / "artifact.json").read_bytes() == b"payload"
    # Only the explicit preflight call is recorded; no stage inventory was
    # performed for a grant that names input metrics only.
    assert len(handler.seen_plans) == 1


def test_dotted_resource_plan_output_grant_uses_shared_stage_metrics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    arguments = _arguments(tmp_path, preflight=True)
    grant = _grant(arguments, resource_ceiling={"resource_plan.output_bytes": 0})
    monkeypatch.setenv("OEL_MCP_OPERATION_LEDGER_ROOT", str(tmp_path.parent / "ledger-dotted"))
    handler = _Handler(tmp_path, grant)

    result = handler.call(TOOL_ID, arguments)

    assert result["status"] == "failed"
    assert result["error"]["type"] == "ApprovalGrantMismatch"
    assert "resource_plan.output_bytes ceiling" in result["error"]["message"]
    assert not (tmp_path / "artifact.json").exists()
    assert handler.seen_plans[-1]["output_bytes"] == len(b"payload")
