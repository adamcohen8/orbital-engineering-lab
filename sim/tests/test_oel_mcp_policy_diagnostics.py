"""Configuration diagnostics must describe grants without disclosing bindings."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from integrations.oel_mcp.diagnostics import doctor_report
from integrations.oel_mcp.protocol import OELMCPServer
from integrations.oel_mcp.public_server import main as public_server_main


def _configure(monkeypatch, tmp_path, *, expires_at: datetime) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for key in (
        "OEL_MCP_WRITE_APPROVAL_IDS", "OEL_MCP_EXECUTION_APPROVAL_IDS",
        "OEL_MCP_TRUST_APPROVAL_IDS", "OEL_MCP_APPROVAL_GRANTS",
        "OEL_MCP_REVOKED_APPROVAL_GRANTS", "OEL_MCP_OPERATION_LEDGER_ROOT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OEL_MCP_READ_ROOTS", str(data))
    monkeypatch.setenv("OEL_MCP_WRITE_ROOTS", str(data))
    monkeypatch.setenv("OEL_MCP_APPROVAL_GRANTS_JSON", json.dumps([{
        "grant_id": "reviewed-binding-keep-private",
        "scopes": ["write"],
        "tool_ids": ["oel.plot_evidence.v1"],
        "reviewed_arguments_sha256": "a" * 64,
        "expires_at": expires_at.isoformat(),
    }]))


def test_doctor_counts_bounded_grants_without_disclosing_bindings(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path, expires_at=datetime.now(timezone.utc) + timedelta(hours=1))
    report = doctor_report(profile="public_local", adapter="legacy")
    checks = {row["check_id"]: row for row in report["checks"]}
    assert checks["operator_approvals"]["passed"] is True
    detail = checks["operator_approvals"]["detail"]
    assert detail["bounded_grants"] == detail["active_bounded_grants"] == 1
    assert checks["bounded_operation_ledger"]["passed"] is False
    serialized = json.dumps(report)
    assert "reviewed-binding-keep-private" not in serialized
    assert "a" * 64 not in serialized


def test_expired_and_revoked_grants_do_not_report_active_authority(monkeypatch, tmp_path):
    _configure(monkeypatch, tmp_path, expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
    report = doctor_report(profile="public_local", adapter="legacy")
    checks = {row["check_id"]: row for row in report["checks"]}
    assert checks["operator_approvals"]["passed"] is False
    assert checks["operator_approvals"]["detail"]["active_bounded_grants"] == 0
    configured = json.loads(os.environ["OEL_MCP_APPROVAL_GRANTS_JSON"])
    configured[0]["expires_at"] = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    monkeypatch.setenv("OEL_MCP_APPROVAL_GRANTS_JSON", json.dumps(configured))
    monkeypatch.setenv("OEL_MCP_REVOKED_APPROVAL_GRANTS", "reviewed-binding-keep-private")
    report = doctor_report(profile="public_local", adapter="legacy")
    check = next(row for row in report["checks"] if row["check_id"] == "operator_approvals")
    assert check["passed"] is False
    assert check["detail"]["active_bounded_grants"] == 0


def test_public_legacy_doctor_matches_the_served_registry(monkeypatch, capsys):
    monkeypatch.setenv("OEL_MCP_ADAPTER", "legacy")
    served = {}

    def capture_server(server: OELMCPServer) -> None:
        initialize = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        tools = server.dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        served["protocol"] = initialize["result"]["protocolVersion"]
        served["tool_count"] = len(tools["result"]["tools"])

    monkeypatch.setattr(OELMCPServer, "serve", capture_server)
    assert public_server_main(["--profile", "public_local"]) == 0
    assert public_server_main(["--profile", "public_local", "--doctor"]) == 0
    report = json.loads(capsys.readouterr().out)
    registry = next(check["detail"] for check in report["checks"] if check["check_id"] == "registry")
    assert registry == {"profile": "public_local", "tool_count": 3, "read_tools": 3, "write_tools": 0, "execute_tools": 0}
    assert report["protocol_revision"] == served["protocol"]
    assert registry["tool_count"] == served["tool_count"]


@pytest.mark.parametrize("adapter", ["sdk", "legacy"])
@pytest.mark.parametrize("host", ["codex", "claude"])
@pytest.mark.parametrize("profile", ["public_local", "direct_frontier_restricted"])
def test_public_host_config_preserves_selected_adapter_and_profile(monkeypatch, capsys, adapter, host, profile):
    monkeypatch.setenv("OEL_MCP_ADAPTER", adapter)
    monkeypatch.setenv("OEL_MCP_PROFILE", "pro_local")
    assert public_server_main([
        "--print-host-config", host, "--command", "python", "--profile", profile,
    ]) == 0
    config = capsys.readouterr().out
    if host == "codex":
        assert f'OEL_MCP_ADAPTER = "{adapter}"' in config
        assert f'OEL_MCP_PROFILE = "{profile}"' in config
        assert 'args = ["-m","integrations.oel_mcp"]' in config
    else:
        server = json.loads(config)["mcpServers"]["oel"]
        assert server["env"]["OEL_MCP_ADAPTER"] == adapter
        assert server["env"]["OEL_MCP_PROFILE"] == profile
        assert server["args"] == ["-m", "integrations.oel_mcp"]


@pytest.mark.parametrize("action", [[], ["--doctor"], ["--print-host-config", "codex"]])
def test_public_cli_rejects_private_profile_for_each_action(capsys, action):
    with pytest.raises(SystemExit, match="2"):
        public_server_main(["--profile", "pro_local", *action])
    captured = capsys.readouterr()
    assert not captured.out
    assert "not authorized by the public MCP server" in captured.err


def test_public_cli_rejects_invalid_adapter_for_host_config(monkeypatch, capsys):
    monkeypatch.setenv("OEL_MCP_ADAPTER", "bogus")
    with pytest.raises(SystemExit, match="2"):
        public_server_main(["--print-host-config", "claude"])
    captured = capsys.readouterr()
    assert not captured.out
    assert "OEL_MCP_ADAPTER must be either 'legacy' or 'sdk'." in captured.err
