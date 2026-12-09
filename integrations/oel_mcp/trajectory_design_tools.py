"""Bounded access to OEL's standalone trajectory-design problem and scenario help."""

from __future__ import annotations

import hashlib
import math

from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import cancellation_callback, secure_staged_file
from integrations.oel_mcp.public_registry import APPROVAL_SCHEMA

MAX_PROBLEM_BYTES = 128_000
MAX_STEP_BUDGET = 250_000
MAX_EVIDENCE_BYTES = 16 * 1024 * 1024
SOURCE = {"type": "string", "minLength": 1, "maxLength": 2048}
SHA256 = {"type": "string", "pattern": "^[0-9a-f]{64}$"}


def _load_json_object(raw: bytes, *, field: str) -> dict:
    """Parse one trajectory input with OEL's bounded strict JSON loader."""

    try:
        from sim.data_io.common import strict_json

        value = strict_json(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite UTF-8 JSON object: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object.")
    return value


def _trajectory_contract(operation: str) -> ToolContract:
    execute = operation != "validate"
    properties = {"problem_path": SOURCE}
    required = ["problem_path", "handling"]
    if execute:
        properties.update(
            {
                "expected_source_sha256": SHA256,
                "numeric_backend": {"type": "string", "enum": ["rust", "python"], "default": "rust"},
                "approval": APPROVAL_SCHEMA,
            }
        )
        required.extend(("expected_source_sha256", "approval"))
    writes = operation == "solve_to_file"
    if writes:
        properties["output_path"] = SOURCE
        required.append("output_path")
    evidence_schema = (
        object_schema(
            {
                "path": SOURCE,
                "sha256": SHA256,
                "bytes": {"type": "integer"},
                "status": {"type": "string"},
                "converged": {"type": "boolean"},
            },
            required=("path", "sha256", "bytes", "status", "converged"),
        )
        if writes
        else {"type": "object"}
    )
    return ToolContract(
        tool_id=f"oel.trajectory_design.{operation}.v1",
        title="Solve and save trajectory-design evidence"
        if writes
        else f"{operation.capitalize()} a trajectory-design problem",
        description={
            "validate": "Read and normalize a standalone orbital transfer problem and estimate its propagation and solve budgets.",
            "propagate": "Propagate the declared decision vector and evaluate its terminal constraints.",
            "solve": "Solve the bounded single-shooting problem and return OEL convergence and repropagation evidence.",
            "solve_to_file": "Solve the same content-bound problem and save its native OEL evidence in a new file for study bundles.",
        }[operation],
        risk_class="R2_execute" if execute else "R0_read",
        oel_api="sim.trajectory_design",
        maturity="experimental",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=("trajectory_design_problem",),
        writes=writes,
        executes=execute,
        input_schema=object_schema(handling_properties(properties), required=tuple(required)),
        result_schema=object_schema(
            {
                "source_sha256": SHA256,
                "resource_plan": {"type": "object"},
                "problem": {"type": "object"},
                "evidence": evidence_schema,
            },
            required=("source_sha256", "resource_plan", "evidence" if execute else "problem"),
        ),
        limits={
            "max_input_bytes": MAX_PROBLEM_BYTES,
            "max_nominal_steps": MAX_STEP_BUDGET,
            **({"max_output_bytes": MAX_EVIDENCE_BYTES} if writes else {}),
        },
    )


CONFIG_HELP = ToolContract(
    tool_id="oel.scenario.config_help.v1",
    title="Look up public scenario configuration fields",
    description="List documented config-help topics or look up field options and examples from the installed public catalog.",
    risk_class="R0_read",
    oel_api="sim.config.help",
    maturity="supported",
    install_profile="mcp",
    deployment_profiles=("public_local",),
    data_classes=("public_config_metadata",),
    writes=False,
    input_schema=object_schema(
        handling_properties(
            {
                "query": {"type": "string", "minLength": 1, "maxLength": 200},
            }
        ),
        required=("handling",),
    ),
    result_schema=object_schema({"help": {"type": "string"}}, required=("help",)),
)
IMPULSIVE_TRANSFER = ToolContract(
    tool_id="oel.trajectory_design.solve_impulsive_transfer.v1",
    title="Solve a bounded impulsive Earth-orbit transfer",
    description="Solve a public apogee, perigee, or circular coplanar two-burn specification and return the event and solver evidence.",
    risk_class="R2_execute",
    oel_api="sim.trajectory_targeting",
    maturity="experimental",
    install_profile="mcp",
    deployment_profiles=("public_local",),
    data_classes=("trajectory_design_problem",),
    writes=False,
    executes=True,
    input_schema=object_schema(
        handling_properties({"spec_path": SOURCE, "approval": APPROVAL_SCHEMA}),
        required=("spec_path", "approval", "handling"),
    ),
    result_schema=object_schema(
        {"source_sha256": SHA256, "evidence": {"type": "object"}, "resource_plan": {"type": "object"}},
        required=("source_sha256", "evidence", "resource_plan"),
    ),
    limits={"max_input_bytes": MAX_PROBLEM_BYTES, "max_nominal_steps": MAX_STEP_BUDGET},
)
CONTRACTS = (CONFIG_HELP, IMPULSIVE_TRANSFER) + tuple(
    _trajectory_contract(op) for op in ("validate", "propagate", "solve", "solve_to_file")
)


def _resource_plan(problem, *, solve: bool) -> dict:
    """Bound coast grids even when the corrector varies a segment duration."""
    solver = problem.solver
    variables = len(problem.variables)
    iterations = solver.max_iterations if solve else 0
    if len(problem.segments) > 32 or variables > 16 or len(problem.constraints) > 32 or iterations > 32:
        raise ValueError("Problem exceeds the local trajectory-design dimensions.")
    duration_bounds = {
        v.segment: v.initial + (iterations * solver.correction_limit + v.perturbation if solve else 0)
        for v in problem.variables
        if v.field == "duration_s"
    }
    coast_steps = 0
    for segment in problem.segments:
        if segment["type"] != "coast":
            continue
        stop = segment.get("stop", {})
        duration = duration_bounds.get(segment["name"], stop.get("max_duration_s", segment.get("duration_s")))
        ratio = duration / problem.propagation.step_s
        if not math.isfinite(ratio) or ratio > MAX_STEP_BUDGET:
            raise ValueError("Coast exceeds the local propagation budget.")
        coast_steps += math.ceil(ratio) + 1
        if stop:
            coast_steps += problem.propagation.event_max_iterations + 1
    # Each correction may evaluate a central difference pair per variable, a
    # line search, the trial itself, and a final independent repropagation.
    line_trials = 1 + math.ceil(-math.log2(solver.minimum_line_search_scale))
    evaluations = 2 + iterations * (1 + 2 * variables + line_trials) if solve else 1
    return {"max_trajectory_evaluations": evaluations, "nominal_steps": evaluations * coast_steps}


def _impulsive_resource_plan(spec_class, spec) -> dict[str, int]:
    """Bound the actual public scalar/vector targeter evaluation envelopes."""

    from sim.trajectory_targeting.two_burn import TwoBurnSpec

    ratio = float(spec.max_coast_s) / float(spec.coast_step_s)
    event_steps = math.ceil(ratio) + 40
    if spec_class is TwoBurnSpec:
        # The vector targeter has one initial observation, at most four
        # central-difference observations, and seven bounded line-search
        # trials per iteration, plus the final event re-evaluation.  Keep the
        # established larger public envelope for this two-variable owner.
        evaluations = 20 * (int(spec.max_iterations) + 4)
        nominal_steps = evaluations * event_steps
    else:
        # Scalar targeting evaluates both endpoints, then one midpoint and
        # one derivative probe per iteration.  A converged result is checked
        # again with half the coast step, which can require twice the coast
        # grid plus its event-refinement bisection.
        evaluations = 2 * (int(spec.max_iterations) + 1)
        nominal_steps = evaluations * event_steps + math.ceil(2.0 * ratio) + 40
    return {
        "max_trajectory_evaluations": evaluations,
        "nominal_steps": nominal_steps,
    }


def _solve_impulsive_transfer(handler, arguments, cancel_event):
    from sim.config.scenario.primitives import _load_unique_yaml
    from sim.trajectory_targeting import ApogeeTargetSpec, PerigeeTargetSpec, target_apogee, target_perigee
    from sim.trajectory_targeting.two_burn import TwoBurnSpec, target_two_burn

    _, source = handler.path_policy.read_authorized_bytes(arguments["spec_path"], maximum=MAX_PROBLEM_BYTES)
    data = _load_unique_yaml(source.decode("utf-8"))
    families = {
        "oel.trajectory_target.apogee.v1": (ApogeeTargetSpec, target_apogee),
        "oel.trajectory_target.perigee.v1": (PerigeeTargetSpec, target_perigee),
        "oel.trajectory_target.two_burn.v1": (TwoBurnSpec, target_two_burn),
    }
    if not isinstance(data, dict) or data.get("schema_version") not in families:
        raise ValueError("Supply an OEL apogee, perigee, or coplanar two-burn spec.")
    cls, solve = families[data["schema_version"]]
    spec = cls.from_mapping(data)
    if not (spec.coast_step_s > 0 and math.isfinite(spec.max_coast_s) and 1 <= spec.max_iterations <= 100):
        raise ValueError("Invalid coast or iteration limits.")
    ratio = spec.max_coast_s / spec.coast_step_s
    if not math.isfinite(ratio) or not 0 < ratio <= MAX_STEP_BUDGET:
        raise ValueError("Impulsive transfer exceeds the local coast budget.")
    plan = _impulsive_resource_plan(cls, spec)
    steps = plan["nominal_steps"]
    if steps > MAX_STEP_BUDGET:
        raise ValueError("Impulsive transfer exceeds the local step budget.")
    plan = {"input_bytes": len(source), **plan}
    handler._enforce_approval_resource_ceiling(plan)
    cancellation_callback(cancel_event)()
    evidence = solve(spec)
    return {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "resource_plan": plan,
        "evidence": evidence if isinstance(evidence, dict) else evidence.to_dict(),
    }


def dispatch(self, contract, arguments, *, cancel_event=None, progress=None):
    def run():
        if contract.tool_id == IMPULSIVE_TRANSFER.tool_id:
            return _solve_impulsive_transfer(self, arguments, cancel_event)
        if contract.tool_id == CONFIG_HELP.tool_id:
            from sim.config.help import format_config_help, format_config_help_list

            query = arguments.get("query")
            return {
                "help": format_config_help(query, scope="public") if query else format_config_help_list(scope="public")
            }

        from sim.trajectory_design import (
            TRAJECTORY_TARGETING_EVIDENCE_SCHEMA,
            TrajectoryTargetingProblem,
            evaluate_terminal_constraints,
            execute_trajectory,
            solve_trajectory_target,
            write_trajectory_targeting_evidence,
        )

        _, raw = self.path_policy.read_authorized_bytes(arguments["problem_path"], maximum=MAX_PROBLEM_BYTES)
        digest = hashlib.sha256(raw).hexdigest()
        if contract.executes and digest != arguments["expected_source_sha256"]:
            raise ValueError("Trajectory problem differs from the selected source digest.")
        problem = TrajectoryTargetingProblem.from_mapping(_load_json_object(raw, field="trajectory problem"))
        operation = contract.tool_id.split(".")[2]
        if operation == "validate":
            return {
                "source_sha256": digest,
                "problem": problem.to_dict(),
                "resource_plan": {
                    "propagate": _resource_plan(problem, solve=False),
                    "solve": _resource_plan(problem, solve=True),
                    "max_nominal_steps": MAX_STEP_BUDGET,
                },
            }
        plan = {"input_bytes": len(raw), **_resource_plan(problem, solve=operation != "propagate")}
        if plan["nominal_steps"] > MAX_STEP_BUDGET:
            raise ValueError("Problem exceeds the local trajectory-design step budget.")
        if contract.writes:
            output = self.path_policy.resolve_write(arguments["output_path"])
            plan.update(output_bytes=0, output_file_count=1)
        self._enforce_approval_resource_ceiling(plan)
        cancellation_callback(cancel_event)()
        backend = arguments.get("numeric_backend", "rust")
        if operation == "propagate":
            execution = execute_trajectory(problem, numeric_backend=backend)
            evidence = {
                "schema_version": TRAJECTORY_TARGETING_EVIDENCE_SCHEMA,
                "problem_name": problem.name,
                "mode": "propagate",
                "execution": execution,
                "constraint_evaluation": evaluate_terminal_constraints(problem, execution),
            }
        else:
            evidence = solve_trajectory_target(problem, numeric_backend=backend)
            if contract.writes:
                cancellation_callback(cancel_event)()
                with secure_staged_file(self.path_policy, output, active_opid=self.active_operation_id) as (tx, staged):
                    write_trajectory_targeting_evidence(staged, evidence)
                    size = staged.stat().st_size
                    if size > MAX_EVIDENCE_BYTES:
                        raise ValueError("Trajectory evidence exceeds the supported artifact size.")
                    plan["output_bytes"] = size
                    self._enforce_approval_resource_ceiling(plan)
                    receipt = tx.staging.file_record(staged.relative_to(tx.staging_path))
                    evidence = {
                        "path": str(output),
                        "sha256": receipt["sha256"],
                        "bytes": size,
                        "converged": evidence["converged"],
                        "status": evidence["status"],
                    }
                    cancellation_callback(cancel_event)()
        return {"source_sha256": digest, "resource_plan": plan, "evidence": evidence}

    return self._envelope(
        contract=contract,
        arguments=arguments,
        operation=run,
        outcome_status=lambda r: (
            "partial"
            if r.get("evidence", {}).get("converged") is False
            or (contract.tool_id == IMPULSIVE_TRANSFER.tool_id and r["evidence"].get("status") != "converged")
            else "completed"
        ),
    )
