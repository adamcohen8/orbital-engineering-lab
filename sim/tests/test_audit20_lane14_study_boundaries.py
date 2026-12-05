from __future__ import annotations

import hashlib
import json
from pathlib import Path

import integrations.oel_mcp.study_handlers as study_handlers
import sim.study_planning.config_validation as config_validation
from integrations.oel_mcp.study_handlers import StudyPlanningMCPHandlers
from sim.study_planning.cli import main as planning_cli
from sim.study_planning.config_validation import validate_config_path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures" / "study_planning"
HANDLING = {"marking": "PUBLIC TEST FIXTURE", "release_scope": "public", "owner": "OEL"}


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_config_validation_uses_descriptor_bound_content_snapshot(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[2] / "configs" / "automation_smoke.yaml"
    snapshot = source.read_bytes()
    selected = tmp_path / "selected.yaml"
    selected.write_bytes(snapshot)

    # A caller that already authenticated the bytes must not have them
    # replaced by a later path reopen. The path remains provenance for
    # relative references, while parsing and hashing use ``snapshot``.
    selected.write_text("this: is not a scenario\n", encoding="utf-8")
    receipt, normalized = validate_config_path(
        "scenario_main",
        selected,
        workspace_root=tmp_path,
        content=snapshot,
    )

    assert receipt["source_sha256"]
    assert receipt["valid"] is True
    assert normalized is not None
    assert normalized["scenario_name"] == "automation_smoke"


def test_local_config_receipt_hashes_the_bytes_it_validates(monkeypatch, tmp_path: Path) -> None:
    snapshot = (ROOT / "configs" / "automation_smoke.yaml").read_bytes()
    selected = tmp_path / "selected.yaml"
    selected.write_bytes(snapshot)
    original = config_validation.read_regular_file_nofollow

    def read_then_replace(path: Path, *, max_bytes: int) -> bytes:
        assert max_bytes == config_validation.MAX_CONFIG_BYTES
        content = original(path, max_bytes=max_bytes)
        revised = path.with_suffix(".new")
        revised.write_bytes(snapshot.replace(b"automation_smoke", b"updated_scenario"))
        revised.replace(path)
        return content

    monkeypatch.setattr(config_validation, "read_regular_file_nofollow", read_then_replace)
    receipt, normalized = validate_config_path("scenario_main", selected, workspace_root=tmp_path)

    assert receipt["source_sha256"] == hashlib.sha256(snapshot).hexdigest()
    assert receipt["valid"] is True
    assert normalized is not None
    assert normalized["scenario_name"] == "automation_smoke"
    assert b"updated_scenario" in selected.read_bytes()


def test_preflight_rejects_duplicate_refs_after_invalid_config(tmp_path: Path, capsys) -> None:
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("unknown_scenario_field: true\n", encoding="utf-8")
    valid = tmp_path / "valid.yaml"
    valid.write_bytes((ROOT / "configs" / "automation_smoke.yaml").read_bytes())

    assert planning_cli([
        "preflight",
        "--request", str(FIXTURES / "passive_request.json"),
        "--plan", str(FIXTURES / "passive_plan.json"),
        "--workspace-root", str(tmp_path),
        "--config", f"scenario_main={invalid}",
        "--config", f"scenario_main={valid}",
    ]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err)["error"] == "Configuration references and paths must be non-empty and unique."


def test_study_mcp_preflight_keeps_authorized_config_snapshot(monkeypatch, tmp_path: Path) -> None:
    selected = tmp_path / "selected.yaml"
    selected.write_bytes((ROOT / "configs" / "automation_smoke.yaml").read_bytes())
    handler = StudyPlanningMCPHandlers(read_roots=(tmp_path,))
    original = study_handlers.validate_config_path

    def replace_visible_path(config_ref: str, path: Path, **kwargs):
        path.write_text("this: is not a scenario\n", encoding="utf-8")
        return original(config_ref, path, **kwargs)

    monkeypatch.setattr(study_handlers, "validate_config_path", replace_visible_path)
    response = handler.call(
        "oel.study.preflight.v1",
        {
            "request": _load_fixture("passive_request.json"),
            "plan": _load_fixture("passive_plan.json"),
            "configs": [{"config_ref": "scenario_main", "path": str(selected)}],
            "handling": HANDLING,
        },
    )

    assert response["status"] == "completed", response["error"]
    assert response["result"]["status"] == "PLAN_VALID"
