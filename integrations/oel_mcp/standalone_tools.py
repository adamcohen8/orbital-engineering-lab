"""Bounded public MCP adapters for standalone deterministic OEL analyses.

This module contains only the transport adapter.  The public analysis modules
remain the owners of validation, numerical work, evidence generation, and
authoritative replay.  Every effect is routed through the MCP path policy and
the shared descriptor-bound staging writer.
"""

from __future__ import annotations

import json
import math
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from typing import Any, Callable, Mapping

from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import cancellation_callback, secure_staged_file, secure_staged_output
from sim.analysis.collection_opportunity import (
    COLLECTION_OPPORTUNITY_EVIDENCE_SCHEMA,
    COLLECTION_OPPORTUNITY_PROBLEM_SCHEMA,
    CollectionOpportunityProblem,
    assess_collection_opportunities,
    write_collection_evidence,
)
from sim.analysis.conjunction_workflow import (
    CONJUNCTION_ASSESSMENT_EVIDENCE_SCHEMA,
    CONJUNCTION_ASSESSMENT_PROBLEM_SCHEMA,
    ConjunctionAssessmentProblem,
    assess_conjunction,
    write_conjunction_evidence,
)
from sim.analysis.constellation_design import (
    CONSTELLATION_DESIGN_PROBLEM_SCHEMA,
    ConstellationDesignProblem,
    solve_constellation_design,
    verify_constellation_design_artifacts,
    write_constellation_design_artifacts,
)
from sim.analysis.history_adapters import history_from_review_store
from sim.analysis.mission_scheduling import (
    MISSION_SCHEDULING_PROBLEM_SCHEMA,
    MissionSchedulingProblem,
    solve_mission_schedule,
    verify_mission_scheduling_artifacts,
    write_mission_scheduling_artifacts,
)
from sim.analysis.mission_scheduling_sources import (
    MissionSchedulingSourcePlan,
    build_solve_mission_schedule_from_sources,
    verify_source_built_mission_schedule,
)
from sim.analysis.orbit_history_product import orbit_history_semantic_sha256, verify_orbit_history_product
from sim.analysis.orbit_lifetime import (
    ORBIT_LIFETIME_COMPARISON_PROBLEM_SCHEMA,
    ORBIT_LIFETIME_PROBLEM_SCHEMA,
    OrbitLifetimeComparisonProblem,
    OrbitLifetimeProblem,
    assess_orbit_lifetime,
    compare_orbit_lifetime_models,
    verify_orbit_lifetime_artifacts,
    verify_orbit_lifetime_comparison_artifacts,
    write_orbit_lifetime_artifacts,
    write_orbit_lifetime_comparison_artifacts,
)
from sim.analysis.spacecraft_power import (
    SPACECRAFT_POWER_PROBLEM_SCHEMA,
    SpacecraftPowerProblem,
    assess_spacecraft_power,
    power_history_from_mapping,
    power_history_to_dict,
    problem_with_mission_schedule,
    validate_spacecraft_power_inputs,
    verify_spacecraft_power_artifacts,
    write_spacecraft_power_artifacts,
)

_APPROVAL_SCHEMA: dict[str, Any] = object_schema(
    {
        "approval_id": {"type": "string", "minLength": 1, "maxLength": 120},
        "scope": {"type": "string", "enum": ["trust", "write", "execute"]},
        "operation_id": {
            "type": "string",
            "minLength": 1,
            "maxLength": 160,
            "pattern": "^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$",
        },
    },
    required=("approval_id", "scope"),
)

_PATH = {"type": "string", "minLength": 1, "maxLength": 2048}
_ID = {"type": "string", "minLength": 1, "maxLength": 160}
_FILE_BYTES = {"type": "integer", "minimum": 1, "maximum": 128 * 1024 * 1024}
_RESULT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"status": {"type": "string"}},
    "required": ["status"],
    "additionalProperties": True,
}
_COMPLETE_RESULT_STATUSES = frozenset({"completed", "complete", "valid", "verified", "exported"})

_DEFAULT_INPUT_BYTES = {
    "constellation": 8 * 1024 * 1024,
    "constellation_optimization": 64 * 1024 * 1024,
    "lifetime": 16 * 1024 * 1024,
    "power": 128 * 1024 * 1024,
    "mission": 4 * 1024 * 1024,
    "conjunction": 8 * 1024 * 1024,
    "collection": 16 * 1024 * 1024,
}
_MAX_SOURCE_FILE_BYTES = 64 * 1024 * 1024
_MAX_SOURCE_TOTAL_BYTES = 128 * 1024 * 1024
_MAX_SOURCE_ENTRIES = 4096
_MAX_OUTPUT_FILES = 4096
_MISSION_SCHEDULE_ARTIFACTS = (
    "normalized_problem.json",
    "mission_schedule_summary.json",
    "mission_schedule.csv",
    "mission_schedule_rejections.csv",
    "mission_resource_summary.csv",
    "mission_data_delivery.csv",
    "mission_schedule_manifest.json",
)


def _input_schema(properties: Mapping[str, Any], required: tuple[str, ...], *, effect: bool = False) -> dict[str, Any]:
    values = handling_properties(dict(properties))
    names = [*required, "handling"]
    if effect:
        values["approval"] = _APPROVAL_SCHEMA
        names.append("approval")
    return object_schema(values, required=tuple(names))


def _contract(
    tool_id: str,
    title: str,
    description: str,
    api: str,
    properties: Mapping[str, Any],
    required: tuple[str, ...],
    *,
    writes: bool = False,
    executes: bool = False,
    data_classes: tuple[str, ...] = ("local_analysis_input", "local_analysis_evidence"),
) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class="R2_execute" if executes else ("R1_write" if writes else "R0_read"),
        oel_api=api,
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=data_classes,
        writes=writes,
        executes=executes,
        input_schema=_input_schema(properties, required, effect=(writes or executes)),
        result_schema=_RESULT_SCHEMA,
        limits={
            "local_only": True,
            "external_communication": False,
            "hidden_truth_access": False,
            "new_output_required": writes,
            "operator_approval_required": writes or executes,
        },
    )


def _json_input(handler: Any, value: str, *, field: str, maximum: int) -> tuple[Path, dict[str, Any]]:
    path, raw = handler.path_policy.read_authorized_bytes(value, maximum=maximum)

    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        parsed: dict[str, Any] = {}
        for key, item in pairs:
            if key in parsed:
                raise ValueError(f"{field} contains duplicate JSON field {key!r}.")
            parsed[key] = item
        return parsed

    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)),
            object_pairs_hook=unique_pairs,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite UTF-8 JSON object.") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{field} must contain a JSON object.")
    return path, parsed


def _max_input_bytes(arguments: Mapping[str, Any], default: int) -> int:
    """Return a caller cap that can only make a family budget smaller."""

    raw = arguments.get("max_file_bytes", default)
    if isinstance(raw, bool):
        raise ValueError("max_file_bytes must be a positive integer.")
    try:
        requested = int(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("max_file_bytes must be a positive integer.") from exc
    if requested <= 0:
        raise ValueError("max_file_bytes must be a positive integer.")
    return min(int(default), requested)


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Evidence contains non-finite or non-serializable JSON: {exc}") from exc


def _same_json(left: Any, right: Any) -> bool:
    return _canonical_json(left) == _canonical_json(right)


def _constellation_optimizer_module() -> Any:
    """Load the public-exported optimizer owner only when its tools are used."""

    try:
        from sim.pro_constellation_optimization import core
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "The public constellation-optimization owner is not available in this export."
        ) from exc
    return core


@contextmanager
def _snapshot_source_tree(
    handler: Any,
    root: Path,
    entries: tuple[Path, ...],
    *,
    maximum_file_bytes: int,
    maximum_total_bytes: int,
):
    """Seal source files and source-product directories through one read root."""

    with handler.path_policy.bind_read_root(root) as bound:
        reader = bound.reader
        files: set[Path] = set()
        directories: set[Path] = set()

        def collect(relative: Path) -> None:
            if relative == Path("."):
                directories.add(relative)
                names = reader.list_names(relative)
                if len(names) > _MAX_SOURCE_ENTRIES:
                    raise ValueError("Mission source directory exceeds the bounded entry budget.")
                for name in names:
                    collect(Path(name))
                return
            metadata = reader.entry_stat(relative)
            if stat.S_ISREG(metadata.st_mode):
                files.add(relative)
                return
            if not stat.S_ISDIR(metadata.st_mode):
                raise PermissionError("Mission source entries must be regular files or real directories.")
            directories.add(relative)
            names = reader.list_names(relative)
            if len(names) > _MAX_SOURCE_ENTRIES:
                raise ValueError("Mission source directory exceeds the bounded entry budget.")
            for name in names:
                collect(relative / name)
            if len(files) + len(directories) > _MAX_SOURCE_ENTRIES:
                raise ValueError("Mission source tree exceeds the bounded entry budget.")

        for entry in entries:
            collect(entry)
        total = 0
        with tempfile.TemporaryDirectory(prefix="oel-mcp-input-tree-") as temporary:
            snapshot = Path(temporary)
            for relative in sorted(files):
                payload = reader.read_bytes(relative, max_bytes=maximum_file_bytes)
                total += len(payload)
                if total > maximum_total_bytes:
                    raise ValueError("Authorized input exceeds the snapshot aggregate size budget.")
                target = snapshot / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            # Detect a source-product directory changing while its contents
            # are being sealed.  A changed child is also caught by read_bytes.
            for relative in sorted(directories):
                expected = tuple(reader.list_names(relative))
                actual = tuple(sorted(path.name for path in snapshot.joinpath(relative).iterdir())) if (snapshot / relative).is_dir() else ()
                if expected != actual:
                    raise PermissionError("Mission source directory changed during its bounded snapshot.")
            yield bound.logical_root, snapshot


@contextmanager
def _snapshot_authorized_directory(
    handler: Any,
    value: str | Path,
    *,
    maximum_file_bytes: int,
    maximum_total_bytes: int,
):
    """Seal a complete authorized directory, including nested directories."""

    logical = handler.path_policy.authorized_read_path(value, kind="directory")
    with _snapshot_source_tree(
        handler,
        logical,
        (Path("."),),
        maximum_file_bytes=maximum_file_bytes,
        maximum_total_bytes=maximum_total_bytes,
    ) as (_logical_root, snapshot):
        yield logical, snapshot


def _read_path(handler: Any, value: str, *, kind: str = "file") -> Path:
    return handler.path_policy.authorized_read_path(value, kind=kind)


def _cancel(cancel_event: Event | None) -> Callable[[], None]:
    return cancellation_callback(cancel_event)


def _policy_result(result: Mapping[str, Any], *, non_claims: tuple[str, ...]) -> dict[str, Any]:
    value = dict(result)
    value.setdefault("status", "completed")
    value["hidden_truth_visible"] = False
    value["local_only"] = True
    value["non_claims"] = list(non_claims)
    return value


def _effect_plan(handler: Any, *, operation: str, input_bytes: int = 0, **values: Any) -> None:
    plan: dict[str, Any] = {"operation": operation, "input_bytes": int(input_bytes), **values}
    # PublicOELMCPHandlers checks configured bounded grants here.  The values
    # are host-computed metadata and never copied from an approval request.
    handler._enforce_approval_resource_ceiling(plan)


def _snapshot_resource_values(root: Path) -> dict[str, int]:
    """Measure a sealed evidence snapshot before handing it to a replay owner."""

    files = [path for path in root.rglob("*") if path.is_file()]
    return {
        "input_bytes": sum(int(path.stat().st_size) for path in files),
        "input_files": len(files),
    }


def _rewrite_path(transaction: Any, path: Any) -> str:
    return str(transaction.rewrite(path))


def _final_path(transaction: Any, private_root: Path, path: Any) -> str:
    """Map one private producer artifact to the published output root."""

    root = private_root.resolve()
    candidate = Path(path).resolve()
    return str(transaction.path / candidate.relative_to(root))


@contextmanager
def _staged_directory(handler: Any, output: Path):
    """Run a legacy path-facing directory producer in a private directory.

    The standalone analysis writers predate OEL's descriptor-bound writer and
    require their destination directory to be absent.  Running them directly
    against the MCP transaction staging root would fail that precondition.
    Produce in a private temporary directory, then copy the exact regular-file
    tree through the transaction's secure writer before publication.
    """

    with secure_staged_output(handler.path_policy, output, active_opid=handler.active_operation_id) as transaction:
        with tempfile.TemporaryDirectory(prefix=".oel-mcp-analysis-") as temporary:
            private_output = Path(temporary) / "payload"
            yield transaction, private_output
            entries = list(private_output.rglob("*"))
            if len(entries) > _MAX_OUTPUT_FILES:
                raise ValueError("Analysis output exceeds the bounded artifact-count budget.")
            if any(path.is_symlink() for path in entries):
                raise ValueError("Analysis output contains a symbolic link.")
            if any(path.exists() and not path.is_file() and not path.is_dir() for path in entries):
                raise ValueError("Analysis output contains a non-regular artifact.")
            files = [path for path in entries if path.is_file()]
            total_bytes = 0
            for source in sorted(files):
                size = source.stat().st_size
                if size > 128 * 1024 * 1024:
                    raise ValueError("Analysis output exceeds the MCP artifact-size budget.")
                total_bytes += size
                if total_bytes > 256 * 1024 * 1024:
                    raise ValueError("Analysis output exceeds the MCP total-artifact budget.")
                relative = source.relative_to(private_output)
                transaction.staging.write_bytes(relative, source.read_bytes())


def _constellation_validate(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    _, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="constellation problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["constellation"]),
    )
    problem = ConstellationDesignProblem.from_mapping(payload)
    return _policy_result(
        {"status": "valid", "schema_version": CONSTELLATION_DESIGN_PROBLEM_SCHEMA, "problem": problem.to_dict(),
         "candidate_count": len(problem.designs)},
        non_claims=("Validation does not solve or rank the candidate inventory.",),
    )


def _constellation_run(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    source, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="constellation problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["constellation"]),
    )
    problem = ConstellationDesignProblem.from_mapping(payload)
    _effect_plan(handler, operation="constellation_design", input_bytes=source.stat().st_size,
                 candidate_count=len(problem.designs), sample_count=int(round(problem.duration_s / problem.sample_step_s)) + 1)
    check = _cancel(cancel_event)
    check()
    if progress:
        progress(1, 3, "Validated the bounded constellation candidate inventory.")
    result = solve_constellation_design(problem)
    check()
    output = handler.path_policy.resolve_write(arguments["output_dir"])
    with _staged_directory(handler, output) as (transaction, private_output):
        artifacts = write_constellation_design_artifacts(result, private_output)
        payload_out = _policy_result(
            {"status": "completed", "analysis_id": problem.analysis_id,
             "recommended_design_id": result.evidence["recommended_design_id"],
             "ranking": result.evidence["ranking"], "evidence_dir": str(output),
             "manifest": _final_path(transaction, private_output, artifacts.manifest_json),
             "resource_estimate": result.evidence.get("resource_estimate", {})},
            non_claims=("The ranking covers only the explicit candidate inventory.", "Coverage and links are engineering estimates, not operational qualification."),
        )
    if progress:
        progress(3, 3, "Published replayable constellation-design evidence.")
    return payload_out


def _constellation_replay(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    with _snapshot_authorized_directory(
        handler,
        arguments["evidence_dir"],
        maximum_file_bytes=_max_input_bytes(arguments, _FILE_BYTES["maximum"]),
        maximum_total_bytes=256 * 1024 * 1024,
    ) as (_logical, evidence):
        values = _snapshot_resource_values(evidence)
        _effect_plan(handler, operation="constellation_design_replay", **values)
        return _policy_result(verify_constellation_design_artifacts(evidence), non_claims=("Replay verifies the retained deterministic evidence, not global optimality.",))


def _optimizer_resource_plan(problem: Any) -> dict[str, Any]:
    """Project only normalized owner-side bounds into the approval plan."""

    evaluation = problem.public_evaluation
    design_space = problem.design_space
    search = problem.search
    return {
        "candidate_count": int(search["max_evaluations"]),
        "generated_candidate_count": int(search["max_generated_candidates"]),
        "ground_site_count": len(evaluation["ground_sites"]),
        "design_dimension_count": sum(
            len(design_space[field])
            for field in (
                "patterns",
                "satellite_counts",
                "plane_counts",
                "phasing_values",
                "altitude_km_values",
                "inclination_deg_values",
                "raan_start_deg_values",
                "initial_phase_deg_values",
                "shell_raan_span_deg_values",
            )
        ),
        "sample_count": int(math.ceil(float(evaluation["duration_s"]) / float(evaluation["sample_step_s"]))) + 1,
    }


def _constellation_optimizer_validate(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    optimizer = _constellation_optimizer_module()
    _, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="constellation optimization problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["constellation_optimization"]),
    )
    problem = optimizer.validate_problem(payload)
    return _policy_result(
        {
            "status": "valid",
            "schema_version": optimizer.PROBLEM_SCHEMA,
            "problem": problem.to_dict(),
            "resource_estimate": _optimizer_resource_plan(problem),
        },
        non_claims=(
            "Validation bounds the declared finite design space but does not evaluate candidates.",
            "A finite exhaustive search is not a proof of continuous global optimality.",
        ),
    )


def _constellation_optimizer_run(
    handler: Any,
    arguments: dict[str, Any],
    *,
    cancel_event: Event | None,
    progress: Any | None,
) -> dict[str, Any]:
    optimizer = _constellation_optimizer_module()
    source, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="constellation optimization problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["constellation_optimization"]),
    )
    problem = optimizer.validate_problem(payload)
    resource_plan = _optimizer_resource_plan(problem)
    _effect_plan(
        handler,
        operation="constellation_optimization",
        input_bytes=source.stat().st_size,
        **resource_plan,
    )
    check = _cancel(cancel_event)
    check()
    if progress:
        progress(1, 3, "Validated the bounded constellation-optimization design space.")
    result = optimizer.solve_pro_constellation_optimization(problem)
    check()
    output = handler.path_policy.resolve_write(arguments["output_dir"])
    with _staged_directory(handler, output) as (transaction, private_output):
        artifacts = optimizer.write_evidence(result, private_output)
        evidence = result.evidence
        payload_out = _policy_result(
            {
                "status": "completed",
                "analysis_id": problem.analysis_id,
                "recommended_design_id": evidence["recommended_design_id"],
                "pareto_design_ids": evidence["pareto_design_ids"],
                "search": evidence["search"],
                "evidence_dir": str(output),
                "manifest": _final_path(transaction, private_output, artifacts.manifest_json),
                "resource_estimate": resource_plan,
            },
            non_claims=(
                "Exhaustive means exhaustive only over the finite declared design grid.",
                "Seeded search, if selected, does not prove global optimality or complete Pareto coverage.",
                "The result is engineering analysis support, not operational qualification or authorization.",
            ),
        )
    if progress:
        progress(3, 3, "Published replayable constellation-optimization evidence.")
    return payload_out


def _constellation_optimizer_replay(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    optimizer = _constellation_optimizer_module()
    with _snapshot_authorized_directory(
        handler,
        arguments["evidence_dir"],
        maximum_file_bytes=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["constellation_optimization"]),
        maximum_total_bytes=optimizer.MAX_TOTAL_EVIDENCE_BYTES,
    ) as (_logical, evidence):
        values = _snapshot_resource_values(evidence)
        _effect_plan(handler, operation="constellation_optimization_replay", **values)
        raw = optimizer.replay_evidence(evidence)
    return _policy_result(
        raw,
        non_claims=(
            "Replay verifies the retained deterministic optimizer packet and its public-evaluator reruns.",
            "Replay does not establish continuous global optimality or operational qualification.",
        ),
    )


def _lifetime_validate(handler: Any, arguments: dict[str, Any], *, comparison: bool = False) -> dict[str, Any]:
    _, payload = _json_input(
        handler,
        arguments["comparison_path" if comparison else "problem_path"],
        field="orbit-lifetime input",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["lifetime"]),
    )
    problem = OrbitLifetimeComparisonProblem.from_mapping(payload) if comparison else OrbitLifetimeProblem.from_mapping(payload)
    return _policy_result({"status": "valid", "problem": problem.to_dict(), "schema_version": (ORBIT_LIFETIME_COMPARISON_PROBLEM_SCHEMA if comparison else ORBIT_LIFETIME_PROBLEM_SCHEMA)}, non_claims=("Validation does not establish a lifetime prediction for unmodeled atmospheric or spacecraft behavior.",))


def _lifetime_run(handler: Any, arguments: dict[str, Any], *, comparison: bool, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    key = "comparison_path" if comparison else "problem_path"
    source, payload = _json_input(
        handler,
        arguments[key],
        field="orbit-lifetime input",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["lifetime"]),
    )
    problem = OrbitLifetimeComparisonProblem.from_mapping(payload) if comparison else OrbitLifetimeProblem.from_mapping(payload)
    plan_values: dict[str, Any] = {
        "output_samples": int(math.ceil(problem.base_problem.duration_s / problem.base_problem.output_step_s)) + 1
        if comparison
        else int(math.ceil(problem.duration_s / problem.output_step_s)) + 1,
        "integration_steps": int(math.ceil(problem.base_problem.duration_s / problem.base_problem.integration_step_s))
        if comparison
        else int(math.ceil(problem.duration_s / problem.integration_step_s)),
    }
    if comparison:
        plan_values["case_count"] = len(problem.cases)
    _effect_plan(handler, operation="orbit_lifetime_comparison" if comparison else "orbit_lifetime", input_bytes=source.stat().st_size, **plan_values)
    check = _cancel(cancel_event)
    check()
    if progress:
        progress(1, 3, "Validated the bounded orbit-lifetime input.")
    result = compare_orbit_lifetime_models(problem) if comparison else assess_orbit_lifetime(problem)
    check()
    output = handler.path_policy.resolve_write(arguments["output_dir"])
    with _staged_directory(handler, output) as (transaction, private_output):
        artifacts = (write_orbit_lifetime_comparison_artifacts(result, private_output) if comparison else write_orbit_lifetime_artifacts(result, private_output))
        manifest = artifacts.manifest_json
        summary = result.summary
        payload_out = _policy_result({"status": "completed", "analysis_id": summary.get("analysis_id", summary.get("comparison_id", "")), "evidence_dir": str(output), "manifest": _final_path(transaction, private_output, manifest), "summary": summary}, non_claims=("The model uses the declared atmosphere and drag assumptions.", "Results are deterministic engineering evidence, not an operational lifetime guarantee."))
    if progress:
        progress(3, 3, "Published replayable orbit-lifetime evidence.")
    return payload_out


def _lifetime_replay(handler: Any, arguments: dict[str, Any], *, comparison: bool) -> dict[str, Any]:
    with _snapshot_authorized_directory(
        handler,
        arguments["evidence_dir"],
        maximum_file_bytes=_max_input_bytes(arguments, _FILE_BYTES["maximum"]),
        maximum_total_bytes=256 * 1024 * 1024,
    ) as (_logical, evidence):
        values = _snapshot_resource_values(evidence)
        _effect_plan(
            handler,
            operation="orbit_lifetime_comparison_replay" if comparison else "orbit_lifetime_replay",
            **values,
        )
        raw = verify_orbit_lifetime_comparison_artifacts(evidence) if comparison else verify_orbit_lifetime_artifacts(evidence)
    return _policy_result(raw, non_claims=("Replay verifies deterministic evidence under the retained model and inputs.",))


def _power_validate(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    maximum = _max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["power"])
    _, problem_payload = _json_input(handler, arguments["problem_path"], field="power problem", maximum=maximum)
    _, history_payload = _json_input(handler, arguments["history_path"], field="power history", maximum=maximum)
    problem = SpacecraftPowerProblem.from_mapping(problem_payload)
    history = power_history_from_mapping(history_payload)
    normalized_problem, normalized_history = validate_spacecraft_power_inputs(problem, history)
    return _policy_result({"status": "valid", "schema_version": SPACECRAFT_POWER_PROBLEM_SCHEMA, "problem": normalized_problem.to_dict(), "history": power_history_to_dict(normalized_history)}, non_claims=("Validation does not assess power margin.",))


def _power_run(handler: Any, arguments: dict[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    maximum = _max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["power"])
    problem_source, problem_payload = _json_input(handler, arguments["problem_path"], field="power problem", maximum=maximum)
    history_source, history_payload = _json_input(handler, arguments["history_path"], field="power history", maximum=maximum)
    problem = SpacecraftPowerProblem.from_mapping(problem_payload)
    history = power_history_from_mapping(history_payload)
    schedule = arguments.get("mission_schedule_path")
    schedule_values = (schedule, arguments.get("observation_load_w"), arguments.get("downlink_load_w"))
    if any(value is not None for value in schedule_values):
        if any(value is None for value in schedule_values):
            raise ValueError("mission_schedule_path, observation_load_w, and downlink_load_w must be supplied together.")
        schedule_path = _read_path(handler, str(schedule), kind="directory")
        with handler.path_policy.snapshot_read_files(
            schedule_path,
            _MISSION_SCHEDULE_ARTIFACTS,
            maximum_file_bytes=maximum,
            maximum_total_bytes=min(_MAX_SOURCE_TOTAL_BYTES, maximum * len(_MISSION_SCHEDULE_ARTIFACTS)),
            optional=False,
        ) as (_logical_schedule, schedule_snapshot):
            problem = problem_with_mission_schedule(
                problem,
                schedule_snapshot,
                activity_power_w={
                    "observation": float(arguments["observation_load_w"]),
                    "downlink": float(arguments["downlink_load_w"]),
                },
            )
    _effect_plan(
        handler,
        operation="spacecraft_power",
        input_bytes=problem_source.stat().st_size + history_source.stat().st_size,
        sample_count=len(history.times_s),
        activity_count=len(problem.activities),
    )
    check = _cancel(cancel_event)
    check()
    if progress:
        progress(1, 3, "Validated the bounded spacecraft-power input.")
    result = assess_spacecraft_power(problem, history)
    check()
    output = handler.path_policy.resolve_write(arguments["output_dir"])
    with _staged_directory(handler, output) as (transaction, private_output):
        artifacts = write_spacecraft_power_artifacts(result, history, private_output)
        payload_out = _policy_result({"status": "completed", "analysis_id": result.summary.get("analysis_id", ""), "evidence_dir": str(output), "manifest": _final_path(transaction, private_output, artifacts.manifest_json), "summary": result.summary}, non_claims=("Power analysis uses the declared load, battery, solar, and history models.", "A feasible result is not a spacecraft qualification or operational guarantee."))
    if progress:
        progress(3, 3, "Published replayable spacecraft-power evidence.")
    return payload_out


def _power_replay(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    with _snapshot_authorized_directory(
        handler,
        arguments["evidence_dir"],
        maximum_file_bytes=_max_input_bytes(arguments, _FILE_BYTES["maximum"]),
        maximum_total_bytes=256 * 1024 * 1024,
    ) as (_logical, evidence):
        values = _snapshot_resource_values(evidence)
        _effect_plan(handler, operation="spacecraft_power_replay", **values)
        return _policy_result(verify_spacecraft_power_artifacts(evidence), non_claims=("Replay verifies deterministic evidence under the retained model and inputs.",))


def _power_export_history(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    with _snapshot_authorized_directory(
        handler,
        arguments["completed_run"],
        maximum_file_bytes=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["power"]),
        maximum_total_bytes=256 * 1024 * 1024,
    ) as (_logical, completed):
        values = _snapshot_resource_values(completed)
        _effect_plan(handler, operation="spacecraft_power_history_export", **values)
        history = history_from_review_store(completed, object_id=str(arguments["object_id"]))
        values["sample_count"] = int(history.times_s.size)
        # The first plan is deliberately before the path-facing owner.  A
        # bounded grant that also names sample_count is checked again with the
        # trusted value after the history has been normalized, before output.
        _effect_plan(handler, operation="spacecraft_power_history_export", **values)
        output = handler.path_policy.resolve_write(arguments["output_path"])
        payload = power_history_to_dict(history)
        with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
            staged.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
            output_path = str(transaction.rewrite(staged))
    return _policy_result({"status": "exported", "schema_version": "oel.spacecraft_power_history.v1", "asset_id": history.object_id, "sample_count": int(history.times_s.size), "output": output_path}, non_claims=("The exported history is derived from recorded review evidence and does not add measurements.",))


def _mission_validate(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    _, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="mission-scheduling problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["mission"]),
    )
    problem = MissionSchedulingProblem.from_mapping(payload)
    return _policy_result({"status": "valid", "schema_version": MISSION_SCHEDULING_PROBLEM_SCHEMA, "problem": problem.to_dict()}, non_claims=("Validation does not solve the schedule.", "The schedule trusts caller-supplied opportunity evidence."))


def _mission_run(handler: Any, arguments: dict[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    source, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="mission-scheduling problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["mission"]),
    )
    problem = MissionSchedulingProblem.from_mapping(payload)
    _effect_plan(handler, operation="mission_scheduling", input_bytes=source.stat().st_size, candidate_count=len(problem.opportunities))
    check = _cancel(cancel_event)
    check()
    if progress:
        progress(1, 3, "Validated the bounded mission-scheduling opportunity set.")
    result = solve_mission_schedule(problem, numeric_backend=str(arguments.get("numeric_backend", "rust")))
    check()
    output = handler.path_policy.resolve_write(arguments["output_dir"])
    with _staged_directory(handler, output) as (transaction, private_output):
        artifacts = write_mission_scheduling_artifacts(result, private_output)
        payload_out = _policy_result({"status": result.status, "analysis_id": problem.analysis_id, "evidence_dir": str(output), "manifest": _final_path(transaction, private_output, artifacts.manifest_json), "summary": result.summary}, non_claims=("The exact search is bounded to the declared opportunity inventory.", "This is a scheduling analysis, not tasking or operational authorization."))
    if progress:
        progress(3, 3, "Published replayable mission-scheduling evidence.")
    return payload_out


def _mission_replay(handler: Any, arguments: dict[str, Any], *, source_replay: bool = False) -> dict[str, Any]:
    with _snapshot_authorized_directory(
        handler,
        arguments["evidence_dir"],
        maximum_file_bytes=_max_input_bytes(arguments, _FILE_BYTES["maximum"]),
        maximum_total_bytes=256 * 1024 * 1024,
    ) as (_logical, evidence):
        values = _snapshot_resource_values(evidence)
        _effect_plan(
            handler,
            operation="mission_scheduling_sources_replay" if source_replay else "mission_scheduling_replay",
            **values,
        )
        raw = verify_source_built_mission_schedule(evidence) if source_replay else verify_mission_scheduling_artifacts(evidence)
    return _policy_result(raw, non_claims=("Replay verifies deterministic evidence under retained source products and constraints.",))


def _mission_build_sources(handler: Any, arguments: dict[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    source_path, payload = _json_input(
        handler,
        arguments["source_plan_path"],
        field="mission source plan",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["mission"]),
    )
    plan = MissionSchedulingSourcePlan.from_mapping(payload)
    # Seal every referenced source through the MCP descriptor before handing
    # the plan to the path-facing builder.  The builder then receives only
    # this private snapshot, avoiding a check/use race on nested source files.
    relative_sources: set[Path] = set()
    for source in (*plan.collection_sources, *plan.link_sources):
        relative = Path(source.path).expanduser()
        if relative.is_absolute():
            try:
                relative = relative.resolve().relative_to(source_path.parent.resolve())
            except ValueError as exc:
                raise PermissionError("Mission source paths must remain under the source-plan directory.") from exc
        if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
            raise PermissionError("Mission source paths must be normalized relative files.")
        relative_sources.add(relative)
    _effect_plan(
        handler,
        operation="mission_scheduling_sources",
        input_bytes=source_path.stat().st_size,
        candidate_count=plan.maximum_candidates,
        source_count=len(plan.collection_sources) + len(plan.link_sources),
    )
    check = _cancel(cancel_event)
    check()
    if progress:
        progress(1, 3, "Validated mission source products and schedule bounds.")
    output = handler.path_policy.resolve_write(arguments["output_dir"])
    source_maximum = min(_MAX_SOURCE_FILE_BYTES, _max_input_bytes(arguments, _MAX_SOURCE_FILE_BYTES))
    with _snapshot_source_tree(
        handler,
        source_path.parent,
        tuple(sorted(relative_sources)),
        maximum_file_bytes=source_maximum,
        maximum_total_bytes=min(_MAX_SOURCE_TOTAL_BYTES, source_maximum * max(1, len(relative_sources))),
    ) as (_logical_source_root, source_snapshot):
        with _staged_directory(handler, output) as (transaction, private_output):
            artifacts = build_solve_mission_schedule_from_sources(
                plan,
                base_dir=source_snapshot,
                output_dir=private_output,
            )
            verified = verify_source_built_mission_schedule(private_output)
            payload_out = _policy_result({"status": "completed", "analysis_id": plan.analysis_id, "evidence_dir": str(output), "manifest": _final_path(transaction, private_output, artifacts.manifest_json), "summary": verified}, non_claims=("Source products are caller-supplied and are verified for identity and horizon coverage.", "The result is a scheduling analysis, not tasking or operational authorization."))
    if progress:
        progress(3, 3, "Published replayable source-bound mission-scheduling evidence.")
    return payload_out


def _conjunction_validate(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    _, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="conjunction problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["conjunction"]),
    )
    problem = ConjunctionAssessmentProblem.from_mapping(payload)
    return _policy_result({"status": "valid", "schema_version": CONJUNCTION_ASSESSMENT_PROBLEM_SCHEMA, "problem": problem.to_dict()}, non_claims=("Validation does not assess a conjunction.", "Covariance and state histories remain declared inputs."))


def _conjunction_run(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    source, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="conjunction problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["conjunction"]),
    )
    problem = ConjunctionAssessmentProblem.from_mapping(payload)
    _effect_plan(
        handler,
        operation="conjunction_assessment",
        input_bytes=source.stat().st_size,
        sample_count=int(math.ceil(problem.duration_s / problem.propagation.step_s)) + 1,
        candidate_count=len(problem.avoidance_candidates),
        screening_object_count=len(problem.screening_objects),
    )
    check = _cancel(cancel_event)
    check()
    evidence = assess_conjunction(problem)
    check()
    output = handler.path_policy.resolve_write(arguments["output_path"])
    with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
        write_conjunction_evidence(evidence, staged)
        output_path = str(transaction.rewrite(staged))
    return _policy_result({"status": str(evidence.get("status", "completed")), "schema_version": evidence.get("schema_version"), "evidence_path": output_path, "problem_sha256": evidence.get("problem_sha256"), "resources": evidence.get("resources", {}), "baseline_status": evidence.get("baseline", {}).get("status")}, non_claims=("This is a bounded civilian collision-safety assessment.", "Educational probability and avoidance candidates are not operational collision-avoidance recommendations."))


def _conjunction_replay(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    maximum = _max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["conjunction"])
    problem_path, problem_payload = _json_input(
        handler,
        arguments["problem_path"],
        field="conjunction problem",
        maximum=maximum,
    )
    evidence_path, evidence = _json_input(
        handler,
        arguments["evidence_path"],
        field="conjunction evidence",
        maximum=maximum,
    )
    if evidence.get("schema_version") != CONJUNCTION_ASSESSMENT_EVIDENCE_SCHEMA:
        raise ValueError("Conjunction evidence has an unsupported schema version.")
    problem = ConjunctionAssessmentProblem.from_mapping(problem_payload)
    _effect_plan(
        handler,
        operation="conjunction_assessment_replay",
        input_bytes=problem_path.stat().st_size + evidence_path.stat().st_size,
        sample_count=int(math.ceil(problem.duration_s / problem.propagation.step_s)) + 1,
        candidate_count=len(problem.avoidance_candidates),
        screening_object_count=len(problem.screening_objects),
    )
    replayed = assess_conjunction(problem)
    if not _same_json(evidence, replayed):
        raise ValueError("Retained conjunction evidence differs from authoritative replay.")
    return _policy_result(
        {
            "status": "verified",
            "schema_version": CONJUNCTION_ASSESSMENT_EVIDENCE_SCHEMA,
            "evidence_path": str(evidence_path),
            "problem_sha256": evidence.get("problem_sha256"),
            "assessment_status": evidence.get("status"),
        },
        non_claims=(
            "Replay verifies deterministic civilian collision-safety evidence under the retained problem.",
            "Replay is not an operational collision-avoidance recommendation.",
        ),
    )


def _collection_validate(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    _, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="collection problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["collection"]),
    )
    problem = CollectionOpportunityProblem.from_mapping(payload)
    return _policy_result({"status": "valid", "schema_version": COLLECTION_OPPORTUNITY_PROBLEM_SCHEMA, "problem": problem.to_dict()}, non_claims=("Validation does not evaluate collection opportunities.", "Collection quality is an engineering model, not an authorization or calibrated product claim."))


def _collection_run(handler: Any, arguments: dict[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    source, payload = _json_input(
        handler,
        arguments["problem_path"],
        field="collection problem",
        maximum=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["collection"]),
    )
    problem = CollectionOpportunityProblem.from_mapping(payload)
    history = None
    history_dir = arguments.get("orbit_history_dir")
    if history_dir:
        source_dir = _read_path(handler, str(history_dir), kind="directory")
        with handler.path_policy.snapshot_read_files(
            source_dir,
            ("normalized_history.json", "orbit_history_manifest.json"),
            maximum_file_bytes=_max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["collection"]),
            maximum_total_bytes=_MAX_SOURCE_TOTAL_BYTES,
            optional=False,
        ) as (_logical_history_root, history_snapshot):
            _, history = verify_orbit_history_product(history_snapshot)
    _effect_plan(
        handler,
        operation="collection_opportunities",
        input_bytes=source.stat().st_size,
        sample_count=int(math.ceil(problem.duration_s / problem.propagation.step_s)) + 1,
        transition_iterations=problem.transition_max_iterations,
    )
    check = _cancel(cancel_event)
    check()
    if progress:
        progress(1, 3, "Validated the bounded civilian collection problem.")
    evidence = assess_collection_opportunities(problem, orbit_history=history)
    check()
    output = handler.path_policy.resolve_write(arguments["output_path"])
    with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
        write_collection_evidence(evidence, staged)
        output_path = str(transaction.rewrite(staged))
    if progress:
        progress(3, 3, "Published collection-opportunity evidence.")
    return _policy_result({"status": str(evidence.get("status", "completed")), "schema_version": evidence.get("schema_version"), "evidence_path": output_path, "problem_sha256": evidence.get("problem_sha256"), "summary": evidence.get("summary", {}), "resources": evidence.get("resources", {})}, non_claims=("Collection opportunities are deterministic engineering evidence, not collection authorization.", "The declared payload and pointing model are not calibrated sensor performance."))


def _collection_replay(handler: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    maximum = _max_input_bytes(arguments, _DEFAULT_INPUT_BYTES["collection"])
    problem_path, problem_payload = _json_input(
        handler,
        arguments["problem_path"],
        field="collection problem",
        maximum=maximum,
    )
    evidence_path, evidence = _json_input(
        handler,
        arguments["evidence_path"],
        field="collection evidence",
        maximum=maximum,
    )
    if evidence.get("schema_version") != COLLECTION_OPPORTUNITY_EVIDENCE_SCHEMA:
        raise ValueError("Collection evidence has an unsupported schema version.")
    problem = CollectionOpportunityProblem.from_mapping(problem_payload)
    expected_history_digest = evidence.get("orbit_history_semantic_sha256")
    history = None
    history_values = {"input_bytes": 0, "input_files": 0}
    history_dir = arguments.get("orbit_history_dir")
    if expected_history_digest and not history_dir:
        raise ValueError("orbit_history_dir is required to replay history-bound collection evidence.")
    if history_dir:
        if not expected_history_digest:
            raise ValueError("orbit_history_dir was supplied for evidence without a retained history binding.")
        source_dir = _read_path(handler, str(history_dir), kind="directory")
        with handler.path_policy.snapshot_read_files(
            source_dir,
            ("normalized_history.json", "orbit_history_manifest.json"),
            maximum_file_bytes=maximum,
            maximum_total_bytes=_MAX_SOURCE_TOTAL_BYTES,
            optional=False,
        ) as (_logical_history_root, history_snapshot):
            history_values = _snapshot_resource_values(history_snapshot)
            _effect_plan(
                handler,
                operation="collection_opportunities_replay",
                input_bytes=problem_path.stat().st_size + evidence_path.stat().st_size + history_values["input_bytes"],
                input_files=2 + history_values["input_files"],
                sample_count=int(math.ceil(problem.duration_s / problem.propagation.step_s)) + 1,
                transition_iterations=problem.transition_max_iterations,
            )
            _, history = verify_orbit_history_product(history_snapshot)
            if orbit_history_semantic_sha256(history) != expected_history_digest:
                raise ValueError("Orbit history does not match the semantic digest retained in collection evidence.")
    if not history_dir:
        _effect_plan(
            handler,
            operation="collection_opportunities_replay",
            input_bytes=problem_path.stat().st_size + evidence_path.stat().st_size,
            input_files=2,
            sample_count=int(math.ceil(problem.duration_s / problem.propagation.step_s)) + 1,
            transition_iterations=problem.transition_max_iterations,
        )
    replayed = assess_collection_opportunities(problem, orbit_history=history)
    if not _same_json(evidence, replayed):
        raise ValueError("Retained collection evidence differs from authoritative replay.")
    return _policy_result(
        {
            "status": "verified",
            "schema_version": COLLECTION_OPPORTUNITY_EVIDENCE_SCHEMA,
            "evidence_path": str(evidence_path),
            "problem_sha256": evidence.get("problem_sha256"),
            "history_bound": bool(expected_history_digest),
            "accepted_opportunity_count": evidence.get("summary", {}).get("accepted_opportunity_count"),
        },
        non_claims=(
            "Replay verifies deterministic civilian collection evidence under the retained problem and history.",
            "Replay is not collection authorization or calibrated sensor performance.",
        ),
    )


STANDALONE_TOOL_CONTRACTS: tuple[ToolContract, ...] = (
    _contract("oel.validate_constellation_design.v1", "Validate a constellation-design problem", "Parse and normalize one bounded civilian constellation candidate inventory.", "sim.constellation_design.ConstellationDesignProblem", {"problem_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path",)),
    _contract("oel.run_constellation_design.v1", "Run a bounded constellation-design trade", "Evaluate and write replayable evidence for an explicit bounded constellation candidate inventory.", "sim.constellation_design.solve_constellation_design", {"problem_path": _PATH, "output_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path", "output_dir"), writes=True, executes=True, data_classes=("constellation_design_problem", "constellation_design_evidence")),
    _contract("oel.replay_constellation_design.v1", "Replay constellation-design evidence", "Authoritatively verify one retained constellation-design evidence directory.", "sim.constellation_design.verify_constellation_design_artifacts", {"evidence_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("evidence_dir",), executes=True, data_classes=("constellation_design_evidence",)),
    _contract("oel.validate_constellation_optimization.v1", "Validate a constellation-optimization problem", "Parse and resource-check one bounded public constellation and ground-network design search.", "sim.pro_constellation_optimization.validate_problem", {"problem_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path",)),
    _contract("oel.run_constellation_optimization.v1", "Run a bounded constellation optimization", "Evaluate a finite public constellation design grid and write replayable ranked evidence.", "sim.pro_constellation_optimization.solve_pro_constellation_optimization", {"problem_path": _PATH, "output_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path", "output_dir"), writes=True, executes=True, data_classes=("constellation_optimization_problem", "constellation_optimization_evidence")),
    _contract("oel.replay_constellation_optimization.v1", "Replay constellation-optimization evidence", "Authoritatively verify one retained public constellation-optimization evidence directory.", "sim.pro_constellation_optimization.replay_evidence", {"evidence_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("evidence_dir",), executes=True, data_classes=("constellation_optimization_evidence",)),
    _contract("oel.validate_orbit_lifetime.v1", "Validate an orbit-lifetime problem", "Parse and normalize one bounded ONP lifetime problem.", "sim.orbit_lifetime.OrbitLifetimeProblem", {"problem_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path",)),
    _contract("oel.run_orbit_lifetime.v1", "Run a bounded orbit-lifetime analysis", "Assess one deterministic ONP orbit-lifetime problem and write replayable evidence.", "sim.orbit_lifetime.assess_orbit_lifetime", {"problem_path": _PATH, "output_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path", "output_dir"), writes=True, executes=True, data_classes=("orbit_lifetime_problem", "orbit_lifetime_evidence")),
    _contract("oel.validate_orbit_lifetime_comparison.v1", "Validate an orbit-lifetime comparison", "Parse and normalize a bounded atmosphere-model comparison.", "sim.orbit_lifetime.OrbitLifetimeComparisonProblem", {"comparison_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("comparison_path",)),
    _contract("oel.run_orbit_lifetime_comparison.v1", "Compare bounded orbit-lifetime models", "Run a deterministic atmosphere-model comparison and write replayable evidence.", "sim.orbit_lifetime.compare_orbit_lifetime_models", {"comparison_path": _PATH, "output_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("comparison_path", "output_dir"), writes=True, executes=True, data_classes=("orbit_lifetime_comparison_problem", "orbit_lifetime_evidence")),
    _contract("oel.replay_orbit_lifetime.v1", "Replay orbit-lifetime evidence", "Verify one retained orbit-lifetime evidence directory.", "sim.orbit_lifetime.verify_orbit_lifetime_artifacts", {"evidence_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("evidence_dir",), executes=True, data_classes=("orbit_lifetime_evidence",)),
    _contract("oel.replay_orbit_lifetime_comparison.v1", "Replay orbit-lifetime comparison evidence", "Verify one retained orbit-lifetime comparison evidence directory.", "sim.orbit_lifetime.verify_orbit_lifetime_comparison_artifacts", {"evidence_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("evidence_dir",), executes=True, data_classes=("orbit_lifetime_evidence",)),
    _contract("oel.validate_spacecraft_power.v1", "Validate a spacecraft-power problem", "Parse and normalize one bounded spacecraft-power problem and history.", "sim.spacecraft_power.validate_spacecraft_power_inputs", {"problem_path": _PATH, "history_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path", "history_path")),
    _contract("oel.run_spacecraft_power.v1", "Run a bounded spacecraft-power analysis", "Assess deterministic spacecraft power against a retained ECI history and write replayable evidence.", "sim.spacecraft_power.assess_spacecraft_power", {"problem_path": _PATH, "history_path": _PATH, "output_dir": _PATH, "max_file_bytes": _FILE_BYTES, "mission_schedule_path": {**_PATH, "default": ""}, "observation_load_w": {"type": ["number", "null"]}, "downlink_load_w": {"type": ["number", "null"]}}, ("problem_path", "history_path", "output_dir"), writes=True, executes=True, data_classes=("spacecraft_power_problem", "spacecraft_power_evidence")),
    _contract("oel.replay_spacecraft_power.v1", "Replay spacecraft-power evidence", "Verify one retained spacecraft-power evidence directory.", "sim.spacecraft_power.verify_spacecraft_power_artifacts", {"evidence_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("evidence_dir",), executes=True, data_classes=("spacecraft_power_evidence",)),
    _contract("oel.export_spacecraft_power_history.v1", "Export a spacecraft-power history", "Export one selected object history from a completed review store as a bounded power-history product.", "sim.analysis.history_adapters.history_from_review_store", {"completed_run": _PATH, "object_id": _ID, "output_path": _PATH}, ("completed_run", "object_id", "output_path"), writes=True, data_classes=("run_evidence", "spacecraft_power_history")),
    _contract("oel.validate_mission_scheduling.v1", "Validate a mission-scheduling problem", "Parse and normalize one bounded civilian mission-scheduling opportunity set.", "sim.mission_scheduling.MissionSchedulingProblem", {"problem_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path",)),
    _contract("oel.run_mission_scheduling.v1", "Run a bounded mission schedule", "Solve one exact bounded multi-asset schedule and write replayable evidence.", "sim.mission_scheduling.solve_mission_schedule", {"problem_path": _PATH, "output_dir": _PATH, "max_file_bytes": _FILE_BYTES, "numeric_backend": {"type": "string", "enum": ["python", "rust"], "default": "rust"}}, ("problem_path", "output_dir"), writes=True, executes=True, data_classes=("mission_scheduling_problem", "mission_scheduling_evidence")),
    _contract("oel.replay_mission_scheduling.v1", "Replay mission-scheduling evidence", "Verify one retained mission-scheduling evidence directory.", "sim.mission_scheduling.verify_mission_scheduling_artifacts", {"evidence_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("evidence_dir",), executes=True, data_classes=("mission_scheduling_evidence",)),
    _contract("oel.run_mission_scheduling_from_sources.v1", "Build and solve a source-bound mission schedule", "Verify retained collection/link products, build a bounded schedule, and write replayable evidence.", "sim.mission_scheduling_sources.build_solve_mission_schedule_from_sources", {"source_plan_path": _PATH, "output_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("source_plan_path", "output_dir"), writes=True, executes=True, data_classes=("mission_scheduling_source_plan", "mission_scheduling_evidence")),
    _contract("oel.replay_mission_scheduling_sources.v1", "Replay a source-bound mission schedule", "Verify one retained source-bound mission-scheduling evidence directory.", "sim.mission_scheduling_sources.verify_source_built_mission_schedule", {"evidence_dir": _PATH, "max_file_bytes": _FILE_BYTES}, ("evidence_dir",), executes=True, data_classes=("mission_scheduling_evidence",)),
    _contract("oel.validate_conjunction_assessment.v1", "Validate a conjunction assessment", "Parse and normalize one bounded civilian collision-safety assessment problem.", "sim.conjunction.ConjunctionAssessmentProblem", {"problem_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path",)),
    _contract("oel.assess_conjunction.v1", "Assess a bounded conjunction", "Run one deterministic civilian collision-safety assessment and write evidence.", "sim.conjunction.assess_conjunction", {"problem_path": _PATH, "output_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path", "output_path"), writes=True, executes=True, data_classes=("conjunction_problem", "conjunction_evidence")),
    _contract("oel.replay_conjunction.v1", "Replay conjunction evidence", "Recompute one retained civilian collision-safety evidence file from its original problem.", "sim.conjunction.assess_conjunction", {"problem_path": _PATH, "evidence_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path", "evidence_path"), executes=True, data_classes=("conjunction_problem", "conjunction_evidence")),
    _contract("oel.validate_collection_opportunities.v1", "Validate a collection-opportunity problem", "Parse and normalize one bounded civilian optical collection problem.", "sim.collection.CollectionOpportunityProblem", {"problem_path": _PATH, "max_file_bytes": _FILE_BYTES}, ("problem_path",)),
    _contract("oel.assess_collection_opportunities.v1", "Assess civilian collection opportunities", "Evaluate one bounded deterministic optical collection-opportunity problem and write evidence.", "sim.collection.assess_collection_opportunities", {"problem_path": _PATH, "output_path": _PATH, "max_file_bytes": _FILE_BYTES, "orbit_history_dir": {**_PATH, "default": ""}}, ("problem_path", "output_path"), writes=True, executes=True, data_classes=("collection_opportunity_problem", "collection_opportunity_evidence")),
    _contract("oel.replay_collection_opportunities.v1", "Replay collection-opportunity evidence", "Recompute one retained civilian collection-opportunity evidence file from its original problem and optional orbit history.", "sim.collection.assess_collection_opportunities", {"problem_path": _PATH, "evidence_path": _PATH, "max_file_bytes": _FILE_BYTES, "orbit_history_dir": {**_PATH, "default": ""}}, ("problem_path", "evidence_path"), executes=True, data_classes=("collection_opportunity_problem", "collection_opportunity_evidence")),
)

STANDALONE_TOOL_IDS: tuple[str, ...] = tuple(contract.tool_id for contract in STANDALONE_TOOL_CONTRACTS)


def call_standalone_tool(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Event | None = None,
    progress: Any | None = None,
) -> dict[str, Any] | None:
    """Dispatch one standalone contract, returning ``None`` for other tools."""

    tool_id = contract.tool_id
    if tool_id not in STANDALONE_TOOL_IDS:
        return None

    def operation() -> dict[str, Any]:
        if tool_id == "oel.validate_constellation_design.v1":
            return _constellation_validate(handler, arguments)
        if tool_id == "oel.run_constellation_design.v1":
            return _constellation_run(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_constellation_design.v1":
            return _constellation_replay(handler, arguments)
        if tool_id == "oel.validate_constellation_optimization.v1":
            return _constellation_optimizer_validate(handler, arguments)
        if tool_id == "oel.run_constellation_optimization.v1":
            return _constellation_optimizer_run(handler, arguments, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_constellation_optimization.v1":
            return _constellation_optimizer_replay(handler, arguments)
        if tool_id == "oel.validate_orbit_lifetime.v1":
            return _lifetime_validate(handler, arguments)
        if tool_id == "oel.run_orbit_lifetime.v1":
            return _lifetime_run(handler, arguments, comparison=False, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.validate_orbit_lifetime_comparison.v1":
            return _lifetime_validate(handler, arguments, comparison=True)
        if tool_id == "oel.run_orbit_lifetime_comparison.v1":
            return _lifetime_run(handler, arguments, comparison=True, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_orbit_lifetime.v1":
            return _lifetime_replay(handler, arguments, comparison=False)
        if tool_id == "oel.replay_orbit_lifetime_comparison.v1":
            return _lifetime_replay(handler, arguments, comparison=True)
        if tool_id == "oel.validate_spacecraft_power.v1":
            return _power_validate(handler, arguments)
        if tool_id == "oel.run_spacecraft_power.v1":
            return _power_run(handler, arguments, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_spacecraft_power.v1":
            return _power_replay(handler, arguments)
        if tool_id == "oel.export_spacecraft_power_history.v1":
            return _power_export_history(handler, arguments)
        if tool_id == "oel.validate_mission_scheduling.v1":
            return _mission_validate(handler, arguments)
        if tool_id == "oel.run_mission_scheduling.v1":
            return _mission_run(handler, arguments, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_mission_scheduling.v1":
            return _mission_replay(handler, arguments)
        if tool_id == "oel.run_mission_scheduling_from_sources.v1":
            return _mission_build_sources(handler, arguments, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_mission_scheduling_sources.v1":
            return _mission_replay(handler, arguments, source_replay=True)
        if tool_id == "oel.validate_conjunction_assessment.v1":
            return _conjunction_validate(handler, arguments)
        if tool_id == "oel.assess_conjunction.v1":
            return _conjunction_run(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_conjunction.v1":
            return _conjunction_replay(handler, arguments)
        if tool_id == "oel.validate_collection_opportunities.v1":
            return _collection_validate(handler, arguments)
        if tool_id == "oel.assess_collection_opportunities.v1":
            return _collection_run(handler, arguments, cancel_event=cancel_event, progress=progress)
        if tool_id == "oel.replay_collection_opportunities.v1":
            return _collection_replay(handler, arguments)
        raise ValueError(f"Unknown standalone MCP tool: {tool_id}")

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda result: "completed" if str(result.get("status", "completed")) in _COMPLETE_RESULT_STATUSES else "partial",
        evidence=lambda result: {"complete": str(result.get("status", "completed")) in _COMPLETE_RESULT_STATUSES, "empty": False, "truncated": False},
    )


# ``CONTRACTS``/``dispatch`` are the small family-module convention used by
# the public registry aggregator.  Keep the descriptive names above for
# callers that import this module directly.
CONTRACTS = STANDALONE_TOOL_CONTRACTS
dispatch = call_standalone_tool

__all__ = [
    "CONTRACTS",
    "STANDALONE_TOOL_CONTRACTS",
    "STANDALONE_TOOL_IDS",
    "call_standalone_tool",
    "dispatch",
]
