"""Connect fixed sensitivity grids and selected numerical audits to OEL owners."""

from __future__ import annotations

from sim import SimulationConfig
from sim.analysis.study_lifecycle import _semantic_sha256
from sim.execution.confidence_designs import sensitivity_design
from sim.execution.refinement import (
    _scenario_inputs,
    build_atmospheric_refinement_runner,
    build_onp_refinement_runner,
    build_thermal_refinement_runner,
)


def sensitivity_axes(base, design, widths):
    """Accept the levels and units of a verified D design. LHS has no cell topology."""
    items = design["inputs"]
    method = {1: "one_at_a_time", 2: "two_parameter_grid"}.get(len(items))
    if (
        not method
        or design != sensitivity_design(base, items, method=method)
        or set(widths) != {i["id"] for i in items}
    ):
        raise ValueError("Expected the original single-axis sweep or two-parameter grid and its widths.")
    return [
        dict(parameter_path=p["parameter_path"], units=i["units"], values=p["values"], width=widths[i["id"]])
        for i, p in zip(items, design["analysis"]["sensitivity"]["parameters"], strict=True)
    ]


def scenario_identity(config):
    """The same identity before and after choosing an output directory."""
    return _semantic_sha256(_scenario_inputs(config))


def bind_runner(plan, case, runner, *, config_hash):
    """Bind the exact input used by an owner to the audited case."""
    realization = _semantic_sha256([case.get("seed"), case["point"]])
    if (
        plan.base_problem["config_hash"] != config_hash
        or case["config_hash"] != config_hash
        or plan.base_problem["case_id"] != case["case_id"]
        or plan.base_problem["realization_sha256"] != realization
    ):
        raise ValueError("Selected physical input or realization changed.")

    def bound(request):
        record = runner(request)
        meta = record["metadata"]
        meta.setdefault("source_config_hash", config_hash)
        meta.setdefault("realization_sha256", realization)
        return record

    return bound


def build_solver_audit(plan, case, problem, *, output_root=None, project=None):
    """Preserve owner preflight, decision and effective-step semantics for one axis."""
    if plan.parameter == "step_scale":
        identity = _semantic_sha256(problem)
        runner = build_atmospheric_refinement_runner(plan, problem)
    else:
        if plan.parameter == "simulator.dynamics.orbit.orbit_substep_s":
            build = build_onp_refinement_runner
        elif plan.parameter.endswith(".specs.thermal.max_step_s"):
            build = build_thermal_refinement_runner
        else:
            raise ValueError("Use a retained-history owner to refine history spacing.")
        if case.get("effective_sha256") is not None:
            retained = problem.to_dict()
            if (
                _semantic_sha256(retained) != case["effective_sha256"]
                or retained["metadata"].get("seed") != case["seed"]
            ):
                raise ValueError("Retained trial differs from the effective campaign configuration.")
            # A saved iteration retains its campaign settings. Disable dispatch
            # only after verifying the full original and preserve every other field.
            problem = SimulationConfig.from_dict(dict(retained, analysis={}))
            if dict(problem.to_dict(), analysis=retained["analysis"]) != retained:
                raise ValueError("Single-run conversion changed the realized configuration.")
            identity = case["config_hash"]
        else:
            identity = scenario_identity(problem)
        runner = build(plan, problem, output_root=output_root)

    def run(request):
        record = runner(request)
        if project is not None and record["status"] == "completed":
            project(request, record)
        return record

    return bind_runner(plan, case, run, config_hash=identity)
