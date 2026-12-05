"""Local MCP server for the BYO frontier planning pilot (Phase 3A)."""

from __future__ import annotations

import os
from typing import Sequence

from integrations.oel_mcp.diagnostics import _adapter_checks, run_server_cli
from integrations.oel_mcp.protocol import MCP_PROTOCOL_VERSION, OELMCPServer
from integrations.oel_mcp.sdk_protocol import MCP_SDK_PROTOCOL_VERSION, installed_sdk_version
from integrations.oel_mcp.study_handlers import StudyPlanningMCPHandlers
from integrations.oel_mcp.study_registry import PROFILE


def _require_study_profile(profile: str) -> str:
    selected = str(profile or "").strip()
    if selected != PROFILE:
        raise PermissionError(f"The study-planning server accepts only the {PROFILE} profile.")
    return selected


def _serve(profile: str) -> None:
    _require_study_profile(profile)
    handlers = StudyPlanningMCPHandlers()
    adapter = os.environ.get("OEL_MCP_ADAPTER", "sdk").strip().lower()
    if adapter == "legacy":
        OELMCPServer(handlers).serve()
        return
    if adapter == "sdk":
        from integrations.oel_mcp.sdk_protocol import serve_sdk

        serve_sdk(handlers)
        return
    raise ValueError("OEL_MCP_ADAPTER must be either 'legacy' or 'sdk'.")


def _doctor(profile: str, adapter: str) -> dict[str, object]:
    _require_study_profile(profile)
    handlers = StudyPlanningMCPHandlers()
    sdk_version = installed_sdk_version()
    checks = _adapter_checks(adapter, sdk_version)
    failed = any(check["required"] and not check["passed"] for check in checks)
    return {
        "status": "failed" if failed else "ready",
        "adapter": adapter,
        "mcp_sdk_version": sdk_version,
        "protocol_revision": MCP_PROTOCOL_VERSION if adapter == "legacy" else MCP_SDK_PROTOCOL_VERSION,
        "deployment_profile": handlers.profile,
        "checks": checks,
        "tool_ids": sorted(handlers.contracts),
        "effects": {"writes": False, "executes": False, "external_communication": False},
        "model_credentials_received_by_oel": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    return run_server_cli(
        argv=None if argv is None else list(argv),
        default_profile=PROFILE,
        serve=_serve,
        doctor=_doctor,
        python_module="integrations.oel_mcp.study_server",
        console_entrypoint="oel-study-mcp",
        validate_profile=_require_study_profile,
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
