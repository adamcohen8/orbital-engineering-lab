from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from integrations.oel_mcp.execution import ExecutionApprovalPolicy
from integrations.oel_mcp.planetary_tools import (
    PLANETARY_TOOL_CONTRACTS,
    PLANETARY_TOOL_IDS,
    _load_ascent_problem,
    _load_problem,
    call_planetary_tool,
)
from integrations.oel_mcp.policy import MCPPathPolicy
from integrations.oel_mcp.public_handlers import PublicOELMCPHandlers
from sim.dynamics.planetary.resources import semantic_digest
from sim.pro_trajectory_optimization.binding import BoundMarsAscent, BoundPlanetaryEncounter
from sim.pro_trajectory_optimization.planetary import PlanetaryEncounterProblem
from sim.rocket.mars_ascent import MarsAscentProblem
from sim.rocket.mars_climate import THERMO, WINDS


class _Handler:
    def __init__(self, root: Path, output: Path) -> None:
        self.path_policy = MCPPathPolicy.configured(read_roots=(root, output), write_roots=(output,))

    def _envelope(self, *, operation, **_kwargs):
        return operation()

    def _enforce_approval_resource_ceiling(self, _resource_plan):
        return None


def _handling() -> dict[str, str]:
    return {"marking": "public", "release_scope": "public"}


def _public_handler(root: Path, output: Path) -> PublicOELMCPHandlers:
    return PublicOELMCPHandlers(
        read_roots=(root, output),
        write_roots=(output,),
        approval_policy=ExecutionApprovalPolicy(
            write_approval_ids=frozenset({"planetary-write"}),
            execution_approval_ids=frozenset({"planetary-execute"}),
        ),
    )


def test_planetary_contract_registry_is_closed_and_public_local() -> None:
    assert tuple(contract.tool_id for contract in PLANETARY_TOOL_CONTRACTS) == PLANETARY_TOOL_IDS
    assert all(contract.deployment_profiles == ("public_local",) for contract in PLANETARY_TOOL_CONTRACTS)
    assert all(contract.input_schema["additionalProperties"] is False for contract in PLANETARY_TOOL_CONTRACTS)
    by_id = {contract.tool_id: contract for contract in PLANETARY_TOOL_CONTRACTS}
    for tool_id in (
        "oel.replay_planetary_encounter.v1",
        "oel.export_planetary_handoff.v1",
        "oel.materialize_planetary_handoff.v1",
        "oel.replay_mars_ascent.v1",
        "oel.materialize_mars_coast.v1",
        "oel.replay_mars_insertion.v1",
    ):
        contract = by_id[tool_id]
        assert contract.risk_class == "R2_execute"
        assert contract.executes is True
        assert "approval" in contract.input_schema["required"]
    assert by_id["oel.validate_planetary_encounter.v1"].risk_class == "R0_read"
    assert by_id["oel.validate_planetary_encounter.v1"].executes is False


def test_inspect_and_validate_mars_encounter_use_existing_engine(tmp_path: Path) -> None:
    root = Path.cwd()
    handler = _Handler(root, tmp_path)
    problem = "examples/workflows/planetary_encounters/mars_ascent_coast.json"

    inspect = call_planetary_tool(
        handler,
        PLANETARY_TOOL_CONTRACTS[0],
        {"problem_path": problem, "handling": _handling()},
    )
    assert inspect["status"] == "completed"
    assert inspect["schema"] == "oel.planetary_encounter_problem.v1"
    assert inspect["scenario"]["central_body"] == "mars"
    assert inspect["variables"] == 0

    validated = call_planetary_tool(
        handler,
        PLANETARY_TOOL_CONTRACTS[1],
        {"problem_path": problem, "handling": _handling()},
    )
    assert validated["status"] == "validated"
    assert validated["encounter_count"] == 2
    assert validated["execution_ready"] is False
    assert validated["initial_evaluation"] is None
    assert validated["execution_authorized"] is False

    public = _public_handler(root, tmp_path)
    public_validation = public.call(
        "oel.validate_planetary_encounter.v1",
        {"problem_path": problem, "handling": _handling()},
    )
    assert public_validation["status"] == "partial"
    assert public_validation["evidence"]["complete"] is False
    assert public_validation["result"]["execution_ready"] is False


def test_planetary_problem_references_remain_inside_mcp_read_roots(tmp_path: Path) -> None:
    handler = _Handler(Path.cwd(), tmp_path)
    with pytest.raises(PermissionError):
        call_planetary_tool(
            handler,
            PLANETARY_TOOL_CONTRACTS[0],
            {"problem_path": "/etc/hosts", "handling": _handling()},
        )


def test_small_encounter_solution_and_handoff_are_replayable(tmp_path: Path) -> None:
    root = Path.cwd()
    handler = _Handler(root, tmp_path)
    problem = "examples/workflows/planetary_encounters/mars_ascent_coast.json"
    handling = _handling()
    solution_path = tmp_path / "solution.json"
    solved = call_planetary_tool(
        handler,
        PLANETARY_TOOL_CONTRACTS[2],
        {
            "problem_path": problem,
            "output_path": str(solution_path),
            "approval": {"approval_id": "test", "scope": "execute"},
            "handling": handling,
        },
    )
    assert solved["status"] == "completed"
    assert solved["converged"] is True

    replayed = call_planetary_tool(
        handler,
        PLANETARY_TOOL_CONTRACTS[3],
        {
            "problem_path": problem,
            "solution_path": str(solution_path),
            "approval": {"approval_id": "test", "scope": "execute"},
            "handling": handling,
        },
    )
    assert replayed["status"] == "verified"
    assert replayed["solution_sha256"] == solved["solution_sha256"]

    product_path = tmp_path / "handoff_product.json"
    exported = call_planetary_tool(
        handler,
        PLANETARY_TOOL_CONTRACTS[4],
        {
            "problem_path": problem,
            "solution_path": str(solution_path),
            "event": "coast_check",
            "vehicle": "reference",
            "output_path": str(product_path),
            "approval": {"approval_id": "test", "scope": "execute"},
            "handling": handling,
        },
    )
    assert exported["status"] == "completed", exported
    product = json.loads(product_path.read_text())
    assert exported["problem_sha256"] == product["problem_sha256"]
    assert exported["solution_sha256"] == product["solution_sha256"]
    assert exported["product_sha256"] == semantic_digest(product)

    public = _public_handler(root, tmp_path)
    public_product_path = tmp_path / "public_handoff_product.json"
    public_export = public.call(
        "oel.export_planetary_handoff.v1",
        {
            "problem_path": problem,
            "solution_path": str(solution_path),
            "event": "coast_check",
            "vehicle": "reference",
            "output_path": str(public_product_path),
            "approval": {"approval_id": "planetary-execute", "scope": "execute"},
            "handling": handling,
        },
    )
    assert public_export["status"] == "completed", public_export
    assert public_export["result"]["product_sha256"] == semantic_digest(
        json.loads(public_product_path.read_text())
    )

    common = {
        "problem_path": problem,
        "solution_path": str(solution_path),
        "event": "coast_check",
        "duration_s": 60.0,
        "dt_s": 1.0,
        "rotation_path": "examples/workflows/planetary_encounters/mars_rotation.json",
        "approval": {"approval_id": "test", "scope": "execute"},
        "handling": handling,
    }
    first_path = tmp_path / "handoff_a.json"
    second_path = tmp_path / "handoff_b.json"
    first = call_planetary_tool(
        handler,
        PLANETARY_TOOL_CONTRACTS[5],
        {**common, "output_path": str(first_path)},
    )
    second = call_planetary_tool(
        handler,
        PLANETARY_TOOL_CONTRACTS[5],
        {**common, "output_path": str(second_path)},
    )
    assert first["handoff_digests"] == second["handoff_digests"]
    assert json.loads(first_path.read_text()) == json.loads(second_path.read_text())
    handoff_document = json.loads(first_path.read_text())
    assert first["problem_sha256"] == handoff_document["metadata"]["planetary_problem_sha256"]
    assert first["solution_sha256"] == handoff_document["metadata"]["planetary_solution_sha256"]
    assert first["scenario_sha256"] == semantic_digest(handoff_document)
    for frame in ("gravity_frame", "atmosphere_frame"):
        resource = Path(handoff_document["simulator"]["planetary"][frame]["data_path"])
        assert resource.samefile(common["rotation_path"])


def test_embedded_ascent_absolute_resources_are_sealed_across_fresh_snapshots(tmp_path: Path) -> None:
    source = Path("examples/workflows/planetary_encounters")
    for name in ("mars_ascent_coast.json", "mars_ascent.json", "mars_rotation.json", "mars_launch_column.json"):
        shutil.copy2(source / name, tmp_path / name)
    ascent_path = tmp_path / "mars_ascent.json"
    ascent = json.loads(ascent_path.read_text())
    ascent["rotation"]["data_path"] = str(tmp_path / "mars_rotation.json")
    ascent["atmosphere"]["data_path"] = str(tmp_path / "mars_launch_column.json")
    ascent_path.write_text(json.dumps(ascent, sort_keys=True) + "\n")
    problem_path = tmp_path / "mars_ascent_coast.json"
    problem = json.loads(problem_path.read_text())
    problem["releases"]["mav"]["mars_ascent_path"] = str(ascent_path)
    problem["scenario"]["simulator"]["planetary"]["gravity_frame"]["data_path"] = str(
        tmp_path / "mars_rotation.json"
    )
    problem["scenario"]["simulator"]["planetary"]["atmosphere_frame"]["data_path"] = str(
        tmp_path / "mars_rotation.json"
    )
    problem_path.write_text(json.dumps(problem, sort_keys=True) + "\n")

    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    output = output_dir / "embedded_solution.json"
    handler = _Handler(tmp_path, output_dir)
    handling = _handling()
    solved = call_planetary_tool(
        handler,
        PLANETARY_TOOL_CONTRACTS[2],
        {
            "problem_path": str(problem_path),
            "output_path": str(output),
            "approval": {"approval_id": "test", "scope": "execute"},
            "handling": handling,
        },
    )
    assert solved["status"] == "completed", solved
    replayed = call_planetary_tool(
        handler,
        PLANETARY_TOOL_CONTRACTS[3],
        {
            "problem_path": str(problem_path),
            "solution_path": str(output),
            "approval": {"approval_id": "test", "scope": "execute"},
            "handling": handling,
        },
    )
    assert replayed["status"] == "verified", replayed
    assert replayed["solution_sha256"] == solved["solution_sha256"]


def test_mars_ascent_verify_and_coast_use_the_public_registry(tmp_path: Path) -> None:
    root = Path.cwd()
    handler = _public_handler(root, tmp_path)
    handling = _handling()
    problem = "examples/workflows/planetary_encounters/mars_ascent.json"
    result_path = tmp_path / "ascent.json"
    common = {"problem_path": problem, "handling": handling}

    validated = handler.call("oel.validate_mars_ascent.v1", common)
    assert validated["status"] == "completed", validated
    assert validated["result"]["status"] == "validated"
    assert validated["result"]["integration_steps"] == 4500

    ran = handler.call(
        "oel.run_mars_ascent.v1",
        {
            **common,
            "output_path": str(result_path),
            "approval": {"approval_id": "planetary-execute", "scope": "execute"},
        },
    )
    assert ran["status"] == "completed", ran
    assert ran["result"]["status"] == "completed"
    assert result_path.is_file()

    replay = handler.call(
        "oel.replay_mars_ascent.v1",
        {
            **common,
            "result_path": str(result_path),
            "approval": {"approval_id": "planetary-execute", "scope": "execute"},
        },
    )
    assert replay["status"] == "completed", replay
    assert replay["result"]["result_sha256"] == ran["result"]["result_sha256"]

    coast_path = tmp_path / "coast.json"
    coast = handler.call(
        "oel.materialize_mars_coast.v1",
        {
            **common,
            "result_path": str(result_path),
            "output_path": str(coast_path),
            "duration_s": 60.0,
            "dt_s": 1.0,
            "approval": {"approval_id": "planetary-execute", "scope": "execute"},
        },
    )
    assert coast["status"] == "completed", coast
    assert coast["result"]["status"] == "completed"
    assert len(coast["result"]["input_sha256"]) == 64
    assert coast_path.is_file()
    coast_document = json.loads(coast_path.read_text())
    assert coast_document["scenario_name"] == "mars_ascent_coast"
    assert coast_document["simulator"]["central_body"] == "mars"
    assert coast_document["objects"]["mav"]["initial_state"]["position_inertial_km"]
    for frame in ("gravity_frame", "atmosphere_frame"):
        resource_path = Path(coast_document["simulator"]["planetary"][frame]["data_path"])
        assert resource_path.samefile(Path(problem).with_name("mars_rotation.json"))


def test_ascent_owner_verification_stays_inside_sealed_snapshot(tmp_path: Path) -> None:
    source = Path("examples/workflows/planetary_encounters")
    for name in ("mars_ascent.json", "mars_rotation.json", "mars_launch_column.json"):
        shutil.copy2(source / name, tmp_path / name)
    handler = _Handler(Path.cwd(), tmp_path)
    problem_path = tmp_path / "mars_ascent.json"
    _, _, input_digest, problem, _, _ = _load_ascent_problem(handler, problem_path)
    for name in ("mars_ascent.json", "mars_rotation.json", "mars_launch_column.json"):
        (tmp_path / name).unlink()
    result = problem.run()
    assert result["input_sha256"] == input_digest
    assert result["schema"] == "oel.mars_ascent_result.v1"


def test_sealed_owner_bindings_preserve_owner_methods_and_two_input_identities(tmp_path: Path) -> None:
    """MCP identity binding is an engineering wrapper, not live-owner mutation."""

    root = Path.cwd()
    handler = _Handler(root, tmp_path)
    source = root / "examples/workflows/planetary_encounters/mars_ascent.json"
    _source, _document, _digest, ascent, _steps, _rows = _load_ascent_problem(handler, source)
    assert isinstance(ascent, BoundMarsAscent)
    assert isinstance(ascent._owner, MarsAscentProblem)
    assert ascent.receipt.path == str(source.resolve())
    assert Path(ascent._owner.receipt.path) != source.resolve()
    assert ascent._owner.verify_inputs.__func__ is MarsAscentProblem.verify_inputs

    encounter_source = root / "examples/workflows/planetary_encounters/mars_ascent_coast.json"
    _source, _document, _digest, encounter = _load_problem(handler, encounter_source)
    assert isinstance(encounter, BoundPlanetaryEncounter)
    assert isinstance(encounter._owner, PlanetaryEncounterProblem)
    assert encounter._owner.evaluate.__func__ is PlanetaryEncounterProblem.evaluate
    assert encounter.source_digest == semantic_digest(json.loads(encounter_source.read_text()))
    assert encounter.environment_sha256 == encounter.evaluate([])["environment_sha256"]


def test_mars_climate_import_is_bounded_and_content_bound(tmp_path: Path) -> None:
    def write_column(path: Path, fields: tuple[str, ...], values: list[tuple[float, float]]) -> None:
        path.write_text(
            "".join(
                "### MCD_v6.2 synthetic test\n### JD 2465202.5. Latitude 0N. Longitude 0E.\n"
                "### Column 1 is height above surface (m)\n"
                f"### Column 2 is {field}\n0.1 {first}\n1000.1 {second}\n"
                for field, (first, second) in zip(fields, values)
            )
        )

    thermo = tmp_path / "thermo.txt"
    winds = tmp_path / "winds.txt"
    write_column(
        thermo,
        THERMO,
        [(200, 190), (600, 300), (0.015, 0.008), (3396190.0, 3397190.0)],
    )
    write_column(winds, WINDS, [(2, 3), (4, 5), (6, 7), (800, 800)])
    handler = _public_handler(Path.cwd(), tmp_path)
    handling = _handling()
    arguments = {
        "thermodynamics_path": str(thermo),
        "winds_path": str(winds),
        "handling": handling,
    }

    validated = handler.call("oel.validate_mars_climate.v1", arguments)
    assert validated["status"] == "completed", validated
    assert validated["result"]["row_count"] == 2
    output = tmp_path / "mars_column.json"
    imported = handler.call(
        "oel.import_mars_climate.v1",
        {
            **arguments,
            "output_path": str(output),
            "approval": {"approval_id": "planetary-write", "scope": "write"},
        },
    )
    assert imported["status"] == "completed", imported
    assert imported["result"]["thermodynamics_sha256"] == validated["result"]["thermodynamics_sha256"]
    assert imported["result"]["output_sha256"]
    assert imported["result"]["output_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert json.loads(output.read_text())["source"]["wind_file_sha256"] == imported["result"]["winds_sha256"]

    oversized = tmp_path / "oversized.txt"
    oversized.write_bytes(b"x\n" * 200_001)
    rejected = handler.call(
        "oel.validate_mars_climate.v1",
        {**arguments, "thermodynamics_path": str(oversized)},
    )
    assert rejected["status"] == "failed"


def test_mars_insertion_validation_and_solve_use_native_owner(tmp_path: Path) -> None:
    source = Path("examples/workflows/planetary_encounters")
    for name in ("mars_ascent.json", "mars_rotation.json", "mars_launch_column.json"):
        shutil.copy2(source / name, tmp_path / name)
    shutil.copy2(source / "mars_insertion_design.json", tmp_path / "design.json")
    handler = _public_handler(Path.cwd(), tmp_path)
    handling = _handling()
    design = {"design_path": str(tmp_path / "design.json"), "handling": handling}
    validated = handler.call("oel.validate_mars_insertion.v1", design)
    assert validated["status"] == "completed", validated
    assert validated["result"]["status"] == "validated"
    assert validated["result"]["estimated_work"] == 135_000
    assert len(validated["result"]["ascent_input_sha256"]) == 64

    fitted = tmp_path / "fitted.json"
    solved = handler.call(
        "oel.run_mars_insertion.v1",
        {
            **design,
            "output_path": str(fitted),
            "approval": {"approval_id": "planetary-execute", "scope": "execute"},
        },
    )
    assert solved["status"] == "completed", solved
    assert solved["result"]["converged"] is True
    assert solved["result"]["output_sha256"]
    assert solved["result"]["output_sha256"] == hashlib.sha256(fitted.read_bytes()).hexdigest()
    assert solved["result"]["ascent_input_sha256"] == validated["result"]["ascent_input_sha256"]
    assert fitted.is_file()
    assert str(tmp_path / "mars_rotation.json") in fitted.read_text()
    assert "oel-mcp-" not in fitted.read_text()

    replay = handler.call(
        "oel.replay_mars_insertion.v1",
        {
            "design_path": str(tmp_path / "design.json"),
            "ascent_path": str(fitted),
            "approval": {"approval_id": "planetary-execute", "scope": "execute"},
            "handling": handling,
        },
    )
    assert replay["status"] == "completed", replay
    assert replay["result"]["optimizer_replay"] is False
    assert replay["result"]["ascent_sha256"] == solved["result"]["output_sha256"]
