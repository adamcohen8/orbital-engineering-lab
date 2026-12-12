"""CLI for deterministic numerical-convergence evidence.

The generic convergence owner intentionally does not import or execute an
arbitrary Python callable named by a JSON file. Execution, when requested,
uses only the built-in ONP, thermal, and atmospheric owners in
``sim.execution.refinement``. This CLI also validates plans, assesses retained
records, and verifies packets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from sim.analysis.convergence import (
    MAX_CONVERGENCE_JSON_BYTES,
    ConvergenceError,
    evaluate_convergence,
    validate_convergence_plan,
    verify_convergence_evidence,
    write_convergence_evidence,
)
from sim.execution.refinement import RefinementExecutionError, run_refinement
from sim.public_api.workspace import SimulationWorkspace


def _read_json(path: Path, field: str) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ConvergenceError(f"{field} must be a regular file: {path}.")
    if not 0 < path.stat().st_size <= MAX_CONVERGENCE_JSON_BYTES:
        raise ConvergenceError(f"{field} has an invalid size: {path}.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConvergenceError(f"Could not read {field}: {exc}") from exc
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sim.convergence",
        description="Validate, execute, assess, and inspect deterministic numerical-convergence evidence.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="Validate and normalize a convergence plan.")
    validate.add_argument("plan", type=Path)
    inspect = commands.add_parser("inspect", help="Verify one retained convergence evidence packet.")
    inspect.add_argument("evidence", type=Path)
    assess = commands.add_parser(
        "assess",
        help="Compare retained level records without executing a solver.",
    )
    assess.add_argument("plan", type=Path)
    assess.add_argument("records", type=Path, help="JSON array containing one runner record per declared level.")
    assess.add_argument("--output", type=Path)
    execute = commands.add_parser(
        "execute",
        help="Run a trusted built-in ONP, thermal, or atmospheric refinement.",
    )
    execute.add_argument("domain", choices=("onp", "thermal", "atmospheric"))
    execute.add_argument("plan", type=Path)
    execute.add_argument(
        "problem",
        type=Path,
        help="JSON case/scenario, or a trusted YAML scenario for ONP/thermal.",
    )
    execute.add_argument("--output-root", type=Path)
    execute.add_argument("--resume-from", type=Path)
    execute.add_argument("--checkpoint", type=Path)
    execute.add_argument("--output", type=Path)
    execute.add_argument(
        "--trusted",
        action="store_true",
        help="Allow ordinary validation/imports for a trusted ONP/thermal YAML or JSON scenario.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            plan = validate_convergence_plan(_read_json(args.plan, "convergence plan"))
            payload = {"status": "valid", "plan": plan.to_mapping(), "plan_semantic_sha256": plan.semantic_sha256}
        elif args.command == "inspect":
            payload = verify_convergence_evidence(args.evidence)
        elif args.command == "assess":
            plan = validate_convergence_plan(_read_json(args.plan, "convergence plan"))
            records = _read_json(args.records, "convergence records")
            if not isinstance(records, list):
                raise ConvergenceError("convergence records must contain a JSON array.")
            result = evaluate_convergence(plan, records)
            if args.output:
                write_convergence_evidence(result, args.output)
            payload = {**result.to_mapping(), "output": str(args.output.resolve()) if args.output else None}
        else:
            plan = validate_convergence_plan(_read_json(args.plan, "convergence plan"))
            problem_path = args.problem.expanduser().absolute()
            if problem_path.is_symlink() or not problem_path.is_file():
                raise RefinementExecutionError(f"refinement problem must be a regular file: {problem_path}.")
            workspace = None
            if args.domain in {"onp", "thermal"}:
                if not args.trusted:
                    raise RefinementExecutionError(
                        "Scenario execution requires --trusted after reviewing its safe validation."
                    )
                if problem_path.suffix.lower() in {".yaml", ".yml"}:
                    workspace = SimulationWorkspace(allow_external_config_paths=True)
                    scenario = workspace.load(problem_path)
                else:
                    workspace = SimulationWorkspace()
                    scenario = workspace.from_dict(_read_json(problem_path, "refinement problem"))
                safe = workspace.validate_safe(scenario)
                if not bool(safe.get("ok", False)):
                    raise RefinementExecutionError(f"safe validation failed: {safe.get('errors', [])}")
                problem = scenario
            else:
                problem = _read_json(problem_path, "refinement problem")
            result = run_refinement(
                args.domain,
                plan,
                problem,
                workspace=workspace,
                output_root=args.output_root,
                resume_from=args.resume_from,
                checkpoint_path=args.checkpoint,
                output_path=args.output,
            )
            payload = {**result.to_mapping(), "output": str(args.output.resolve()) if args.output else None}
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (ConvergenceError, RefinementExecutionError, OSError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
