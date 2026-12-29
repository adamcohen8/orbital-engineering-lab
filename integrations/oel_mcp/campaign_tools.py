"""Bounded MCP adapters for OEL's local campaign and Controller Bench workflows.

The campaign engines remain the authority.  This module only binds their
existing validation, execution, and evidence writers to the MCP path and
approval boundaries.  It intentionally has no subprocess or provider path.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from integrations.oel_mcp.base_handlers import require_file_size
from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import (
    EXECUTION_MANIFEST_NAME,
    MCPExecutionCancelled,
    bounded_config_path_policy,
    cancellation_callback,
    complete_manifest,
    manifest_base,
    prepare_scenario,
    require_safe_resource_estimate,
    resource_estimate,
    secure_staged_output,
    validate_prepared_scenario,
    write_execution_manifest,
    write_materialized_config,
)
from integrations.oel_mcp.policy import MCPPathPolicy
from sim.data_io.common import strict_json

_PUBLIC_PROFILES = ("public_local",)
_MAX_CAMPAIGN_BYTES = 2_000_000
_MAX_SUITE_BYTES = 2_000_000
_MAX_OUTPUT_BYTES = 5_000_000
_MAX_RUNS = 64
_MAX_BENCH_RUNS = 64
_MAX_QUEUE_STEPS = 2_000_000
_MAX_SCENARIO_DURATION_S = 7_200.0
_MAX_OUTPUT_FILES = 256

# Keep the current writer names and prior inspection aliases together.
_CAMPAIGN_SUMMARIES = {
    "campaign_summary.json": "config_queue",
    "sensitivity_summary.json": "sensitivity",
    "master_monte_carlo_summary.json": "monte_carlo",
    "master_analysis_sensitivity_summary.json": "sensitivity",
    "master_sensitivity_summary.json": "sensitivity",
    "covariance_summary.json": "covariance",
    "master_covariance_summary.json": "covariance",
    "master_run_summary.json": "single_run",
}
_QUEUE_COMPANIONS = ("campaign_runs.csv", "campaign_summary.md", "campaign_summary.csv", "output_index.md")
_BENCH_SUMMARIES = ("controller_bench_summary.json", "controller_bench_evidence_manifest.json")


def _json_result() -> dict[str, Any]:
    # Campaign payloads are deliberately projected by the operation.  The
    # broad result schema keeps this adapter compatible with additive engine
    # summary fields without exposing raw payloads through discovery.
    return {"type": "object", "additionalProperties": True}


_CAMPAIGN_INPUT = {
    "config_path": {"type": "string", "minLength": 1, "maxLength": 2048},
    "output_dir": {"type": "string", "minLength": 1, "maxLength": 2048},
    "resource_profile": {
        "type": "string", "enum": ["laptop-safe", "standard"], "default": "laptop-safe",
    },
}
_VALIDATE_CAMPAIGN_INPUT = {
    **_CAMPAIGN_INPUT,
    "trust_plugins": {"type": "boolean", "default": False},
    "trust_approval": {
        "type": ["object", "null"],
        "properties": {
            "approval_id": {"type": "string", "minLength": 1, "maxLength": 120},
            "scope": {"const": "trust"},
            "operation_id": {"type": "string", "minLength": 1, "maxLength": 160},
        },
        "required": ["approval_id", "scope"],
        "additionalProperties": False,
    },
}


CAMPAIGN_TOOL_CONTRACTS: tuple[ToolContract, ...] = (
    ToolContract(
        tool_id="oel.plan_campaign.v1",
        title="Plan a bounded OEL campaign",
        description=(
            "Inspect a trusted local Monte Carlo, sensitivity, covariance, or config-queue input and "
            "return its normalized identity, workload estimate, and output ownership without execution."
        ),
        risk_class="R0_read", oel_api="sim.execution.campaigns", maturity="supported", install_profile="mcp",
        deployment_profiles=_PUBLIC_PROFILES, data_classes=("scenario_config", "campaign_config"), writes=False,
        input_schema=object_schema(handling_properties(_CAMPAIGN_INPUT), required=("config_path", "output_dir", "handling")),
        result_schema=_json_result(), limits={"max_config_bytes": _MAX_CAMPAIGN_BYTES, "max_scheduled_runs": _MAX_RUNS, "execution": False},
    ),
    ToolContract(
        tool_id="oel.validate_campaign.v1",
        title="Validate a bounded OEL campaign",
        description=(
            "Run safe validation for a local Monte Carlo, sensitivity, covariance, or config-queue campaign "
            "and return a content-bound validation identity without authorizing execution."
        ),
        risk_class="R0_read", oel_api="sim.execution.campaigns", maturity="supported", install_profile="mcp",
        deployment_profiles=_PUBLIC_PROFILES, data_classes=("scenario_config", "campaign_config", "validation_evidence"), writes=False,
        input_schema=object_schema(handling_properties(_VALIDATE_CAMPAIGN_INPUT), required=("config_path", "output_dir", "trust_plugins", "handling")),
        result_schema=_json_result(), limits={"max_config_bytes": _MAX_CAMPAIGN_BYTES, "execution": False},
    ),
    ToolContract(
        tool_id="oel.run_campaign.v1",
        title="Run one validated OEL campaign",
        description=(
            "Execute one validated, bounded local Monte Carlo, sensitivity, covariance, or config-queue "
            "campaign into a new approved output directory and retain its evidence manifest."
        ),
        risk_class="R2_execute", oel_api="sim.execution.campaigns", maturity="supported", install_profile="mcp",
        deployment_profiles=_PUBLIC_PROFILES, data_classes=("scenario_config", "campaign_config", "campaign_evidence"), writes=True, executes=True,
        input_schema=object_schema(
            handling_properties({
                **_CAMPAIGN_INPUT,
                "validation_id": {"type": "string", "minLength": 1, "maxLength": 240},
                "trust_approval": {"type": "object", "properties": {"approval_id": {"type": "string", "minLength": 1, "maxLength": 120}, "scope": {"const": "trust"}, "operation_id": {"type": "string", "minLength": 1, "maxLength": 160}}, "required": ["approval_id", "scope"], "additionalProperties": False},
                "approval": {"type": "object", "properties": {"approval_id": {"type": "string", "minLength": 1, "maxLength": 120}, "scope": {"const": "execute"}, "operation_id": {"type": "string", "minLength": 1, "maxLength": 160}}, "required": ["approval_id", "scope"], "additionalProperties": False},
            }),
            required=("config_path", "output_dir", "resource_profile", "validation_id", "trust_approval", "approval", "handling"),
        ),
        result_schema=_json_result(), limits={"max_config_bytes": _MAX_CAMPAIGN_BYTES, "new_or_empty_output_required": True, "operator_approval_required": True},
    ),
    ToolContract(
        tool_id="oel.inspect_campaign.v1",
        title="Inspect completed OEL campaign evidence",
        description="Read a bounded summary and manifest from a completed local campaign without rerunning it.",
        risk_class="R0_read", oel_api="sim.execution.campaigns", maturity="supported", install_profile="mcp",
        deployment_profiles=_PUBLIC_PROFILES, data_classes=("campaign_evidence",), writes=False,
        input_schema=object_schema(handling_properties({"output_dir": {"type": "string", "minLength": 1, "maxLength": 2048}}), required=("output_dir", "handling")),
        result_schema=_json_result(), limits={"max_file_bytes": _MAX_OUTPUT_BYTES, "execution": False},
    ),
    ToolContract(
        tool_id="oel.plan_controller_bench.v1",
        title="Plan a bounded Controller Bench suite",
        description="Inspect a Controller Bench suite and return its case, variant, and workload estimate without execution.",
        risk_class="R0_read", oel_api="sim.controller_lab.plan_controller_bench", maturity="supported", install_profile="mcp",
        deployment_profiles=_PUBLIC_PROFILES, data_classes=("controller_bench_config",), writes=False,
        input_schema=object_schema(handling_properties({"suite_path": {"type": "string", "minLength": 1, "maxLength": 2048}, "output_dir": {"type": "string", "minLength": 1, "maxLength": 2048}}), required=("suite_path", "output_dir", "handling")),
        result_schema=_json_result(), limits={"max_config_bytes": _MAX_SUITE_BYTES, "max_scheduled_runs": _MAX_BENCH_RUNS, "execution": False},
    ),
    ToolContract(
        tool_id="oel.validate_controller_bench.v1",
        title="Validate a bounded Controller Bench suite",
        description="Validate an explicit local Controller Bench suite before execution.",
        risk_class="R0_read", oel_api="sim.controller_lab.validate_controller_bench_config", maturity="supported", install_profile="mcp",
        deployment_profiles=_PUBLIC_PROFILES, data_classes=("controller_bench_config", "validation_evidence"), writes=False,
        input_schema=object_schema(handling_properties({"suite_path": {"type": "string", "minLength": 1, "maxLength": 2048}, "output_dir": {"type": "string", "minLength": 1, "maxLength": 2048}, "compare_names": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 120}, "maxItems": 32}, "trust_plugins": {"type": "boolean", "default": False}, "trust_approval": {"type": "object", "properties": {"approval_id": {"type": "string", "minLength": 1, "maxLength": 120}, "scope": {"const": "trust"}, "operation_id": {"type": "string", "minLength": 1, "maxLength": 160}}, "required": ["approval_id", "scope"], "additionalProperties": False}}), required=("suite_path", "output_dir", "trust_plugins", "handling")),
        result_schema=_json_result(), limits={"max_config_bytes": _MAX_SUITE_BYTES, "max_scheduled_runs": _MAX_BENCH_RUNS, "execution": False},
    ),
    ToolContract(
        tool_id="oel.run_controller_bench.v1",
        title="Run one validated Controller Bench suite",
        description="Execute a bounded explicit Controller Bench suite into its approved evidence directory.",
        risk_class="R2_execute", oel_api="sim.controller_lab.run_controller_bench", maturity="supported", install_profile="mcp",
        deployment_profiles=_PUBLIC_PROFILES, data_classes=("controller_bench_config", "controller_bench_evidence"), writes=True, executes=True,
        input_schema=object_schema(handling_properties({
            "suite_path": {"type": "string", "minLength": 1, "maxLength": 2048},
            "output_dir": {"type": "string", "minLength": 1, "maxLength": 2048},
            "validation_id": {"type": "string", "minLength": 1, "maxLength": 240},
            "compare_names": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 120}, "maxItems": 32},
            "trust_approval": {"type": "object", "properties": {"approval_id": {"type": "string", "minLength": 1, "maxLength": 120}, "scope": {"const": "trust"}, "operation_id": {"type": "string", "minLength": 1, "maxLength": 160}}, "required": ["approval_id", "scope"], "additionalProperties": False},
            "approval": {"type": "object", "properties": {"approval_id": {"type": "string", "minLength": 1, "maxLength": 120}, "scope": {"const": "execute"}, "operation_id": {"type": "string", "minLength": 1, "maxLength": 160}}, "required": ["approval_id", "scope"], "additionalProperties": False},
        }), required=("suite_path", "output_dir", "validation_id", "trust_approval", "approval", "handling")),
        result_schema=_json_result(), limits={"max_config_bytes": _MAX_SUITE_BYTES, "new_or_empty_output_required": True, "operator_approval_required": True},
    ),
    ToolContract(
        tool_id="oel.inspect_controller_bench.v1",
        title="Inspect Controller Bench evidence",
        description="Read a bounded summary and engineering packet from completed Controller Bench evidence.",
        risk_class="R0_read", oel_api="sim.controller_lab.inspect_controller_bench_output", maturity="supported", install_profile="mcp",
        deployment_profiles=_PUBLIC_PROFILES, data_classes=("controller_bench_evidence",), writes=False,
        input_schema=object_schema(handling_properties({"output_dir": {"type": "string", "minLength": 1, "maxLength": 2048}, "query_names": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 120}, "maxItems": 32}, "max_rows": {"type": "integer", "minimum": 1, "maximum": 200}}), required=("output_dir", "handling")),
        result_schema=_json_result(), limits={"max_file_bytes": _MAX_OUTPUT_BYTES, "execution": False},
    ),
)


def _workflow_from_cfg(cfg: Any) -> str:
    from sim.execution.study import analysis_study_type

    study_type = str(analysis_study_type(cfg) or "single_run")
    return study_type if study_type in {"monte_carlo", "sensitivity", "covariance"} else "single_run"


def _authorized_yaml(owner: Any, path: str | Path, *, maximum: int) -> tuple[Path, bytes, dict[str, Any]]:
    """Read one YAML input through the MCP descriptor boundary."""

    source, content = owner.path_policy.read_authorized_bytes(path, maximum=maximum)
    from sim.config.scenario.loader import _parse_yaml_mapping

    try:
        raw = _parse_yaml_mapping(content, source)
    except (TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"YAML input is not a unique mapping/object: {source}") from exc
    return source, content, raw


def _campaign_input_kind(raw: dict[str, Any]) -> str:
    """Classify the two public campaign inputs without guessing ambiguous YAML."""

    if "runs" not in raw:
        return "scenario"
    scenario_markers = {"objects", "simulator", "ground_stations", "analysis"}
    if scenario_markers.intersection(raw):
        raise ValueError("A campaign input cannot combine scenario fields with a config-queue 'runs' field.")
    return "config_queue"


def _safe_scenario_snapshot(
    owner: Any,
    source: Path,
    content: bytes,
    *,
    output_dir: Path | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Normalize a child scenario from sealed bytes and return its bounded plan."""

    from dataclasses import asdict

    from sim.config.scenario.loader import load_simulation_yaml_bytes
    from sim.resource_limits import estimate_resource_requirements
    from sim.security.sealed_mode import validate_sealed_mode

    config_policy = bounded_config_path_policy(config_path=source, path_policy=owner.path_policy)
    parse_content = content
    if output_dir is not None:
        from sim.config.scenario.loader import _parse_yaml_mapping

        raw = _parse_yaml_mapping(content, source)
        outputs = dict(raw.get("outputs", {}) or {})
        outputs["output_dir"] = str(output_dir)
        raw["outputs"] = outputs
        parse_content = yaml.safe_dump(raw, sort_keys=False).encode("utf-8")
    cfg = load_simulation_yaml_bytes(parse_content, source_path=source, path_policy=config_policy)
    sealed_errors = validate_sealed_mode(cfg)
    if sealed_errors:
        raise ValueError("MCP sealed execution policy failed:\n- " + "\n- ".join(sealed_errors[:12]))
    if _workflow_from_cfg(cfg) != "single_run":
        raise ValueError("Config queues and Controller Bench accept single-run child scenarios only.")
    duration_s = float(cfg.simulator.duration_s)
    if duration_s > _MAX_SCENARIO_DURATION_S:
        raise ValueError(f"Scenario duration exceeds the public campaign bound of {_MAX_SCENARIO_DURATION_S:g}s.")
    normalized = cfg.to_dict()
    if output_dir is not None:
        outputs = dict(normalized.get("outputs", {}) or {})
        outputs["output_dir"] = str(output_dir)
        normalized["outputs"] = outputs
    estimate = asdict(estimate_resource_requirements(cfg))
    return cfg, normalized, estimate


def _validate_sampled_variants(owner: Any, prepared: Any, workflow: str) -> dict[str, Any]:
    """Validate every generated campaign variant against sealed paths and budgets."""

    if workflow == "monte_carlo":
        from sim.execution import prepare_monte_carlo_runs

        generated = prepare_monte_carlo_runs(
            cfg=prepared.config,
            root=dict(prepared.config_dict),
            outdir=prepared.output_dir,
        )
    elif workflow == "sensitivity":
        from sim.execution import prepare_sensitivity_runs

        generated = prepare_sensitivity_runs(
            cfg=prepared.config,
            root=dict(prepared.config_dict),
            outdir=prepared.output_dir,
            sensitivity_method=prepared.config.analysis.sensitivity.method,
        )
        baseline = prepared.config.analysis.baseline
        mode = str(baseline.mode or "none").strip().lower()
        if mode == "run" or (mode == "none" and baseline.enabled):
            # The execution owner also runs the unvaried scenario once.
            unvaried = deepcopy(prepared.config_dict)
            unvaried["analysis"]["enabled"] = False
            generated.append({"config_dict": unvaried})
    else:
        return {"scheduled_runs": 1, "total_steps": 0, "max_steps_per_run": 0}
    if len(generated) > _MAX_RUNS:
        raise ValueError(f"Generated {workflow} variants exceed the public bound of {_MAX_RUNS} runs.")

    from sim.config import scenario_config_from_dict
    from sim.resource_limits import estimate_resource_requirements
    from sim.security.sealed_mode import validate_sealed_mode

    total_steps = 0
    max_steps = 0
    policy = bounded_config_path_policy(config_path=prepared.source_path, path_policy=owner.path_policy)
    for index, item in enumerate(generated):
        sampled_paths = [str(path).strip().lower() for path in dict(item.get("sampled_parameters", {}) or {})]
        for sampled_path in sampled_paths:
            if any(token in sampled_path for token in ("output", "module", "plugin", "config", "read_roots", "write_roots", "endpoint", "provider")):
                raise ValueError(f"Generated {workflow} variant {index} attempted to sample a path, module, or provider field.")
        candidate = deepcopy(dict(item.get("config_dict", {}) or {}))
        outputs = dict(candidate.get("outputs", {}) or {})
        candidate_output_raw = outputs.get("output_dir", "")
        candidate_output = owner.path_policy.resolve_write(candidate_output_raw)
        if not _is_relative_to(candidate_output, prepared.output_dir):
            raise ValueError(f"Generated {workflow} variant {index} attempted to escape the approved output directory.")
        # Keep the candidate parse inside the approved output root while
        # preserving every sampled value that is not a path/module field.
        outputs["output_dir"] = str(prepared.output_dir / ".mcp-variants" / f"variant_{index:04d}")
        candidate["outputs"] = outputs
        cfg = scenario_config_from_dict(candidate, source_path=prepared.source_path, path_policy=policy)
        sealed_errors = validate_sealed_mode(cfg)
        if sealed_errors:
            raise ValueError(
                f"Generated {workflow} variant {index} failed the sealed policy:\n- "
                + "\n- ".join(sealed_errors[:8])
            )
        estimate = estimate_resource_requirements(cfg)
        risk = str(getattr(estimate, "risk", ""))
        if risk == "unsafe" or str(getattr(estimate, "action", "")) == "refuse":
            raise ValueError(f"Generated {workflow} variant {index} failed the resource-safety preflight.")
        duration_s = float(cfg.simulator.duration_s)
        if duration_s > _MAX_SCENARIO_DURATION_S:
            raise ValueError(f"Generated {workflow} variant {index} exceeds the duration budget.")
        steps = int(getattr(estimate, "steps_per_run", 0) or 0)
        total_steps += steps
        max_steps = max(max_steps, steps)
        if total_steps > _MAX_QUEUE_STEPS:
            raise ValueError(f"Generated {workflow} variants exceed the public step bound of {_MAX_QUEUE_STEPS}.")
    return {"scheduled_runs": len(generated), "total_steps": total_steps, "max_steps_per_run": max_steps}


def _validate_queue_snapshot(
    raw: dict[str, Any],
    child_rows: list[dict[str, Any]],
    *,
    trust_plugins: bool,
) -> dict[str, Any]:
    """Validate queue bytes and child bytes from a private temporary snapshot."""

    from sim.execution.config_campaigns import load_config_campaign, validate_config_campaign

    with tempfile.TemporaryDirectory(prefix="oel-mcp-queue-validate-") as temporary:
        snapshot_root = Path(temporary)
        snapshot_inputs = snapshot_root / "inputs"
        snapshot_inputs.mkdir(parents=True, exist_ok=True)
        snapshot_runs: list[dict[str, Any]] = []
        for index, row in enumerate(child_rows):
            normalized = deepcopy(dict(row["normalized"]))
            outputs = dict(normalized.get("outputs", {}) or {})
            outputs["output_dir"] = str(snapshot_inputs / f"run_{index:04d}")
            normalized["outputs"] = outputs
            child_path = snapshot_inputs / f"run_{index:04d}.yaml"
            child_path.write_text(yaml.safe_dump(normalized, sort_keys=False), encoding="utf-8")
            snapshot_runs.append({"name": str(row["name"]), "config": str(child_path)})
        snapshot_raw = deepcopy(raw)
        snapshot_raw["runs"] = snapshot_runs
        snapshot_outputs = dict(snapshot_raw.get("outputs", {}) or {})
        snapshot_outputs["root"] = str(snapshot_root / "output")
        snapshot_outputs["include_payloads"] = False
        snapshot_raw["outputs"] = snapshot_outputs
        snapshot_path = snapshot_root / "queue.yaml"
        snapshot_content = yaml.safe_dump(snapshot_raw, sort_keys=False).encode("utf-8")
        snapshot_path.write_bytes(snapshot_content)
        campaign = load_config_campaign(snapshot_path, _content=snapshot_content)
        return dict(
            validate_config_campaign(
                snapshot_path,
                import_plugins=trust_plugins,
                _campaign=campaign,
                _campaign_sha256=hashlib.sha256(snapshot_content).hexdigest(),
            )
        )


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _enforce_staged_output_budget(root: Path) -> None:
    total = 0
    files = 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Campaign staging does not permit symbolic links.")
        if not path.is_file():
            continue
        files += 1
        if files > _MAX_OUTPUT_FILES:
            raise ValueError(f"Campaign output exceeds the public file-count bound of {_MAX_OUTPUT_FILES}.")
        total += int(path.stat().st_size)
        if total > _MAX_OUTPUT_BYTES:
            raise ValueError(f"Campaign output exceeds the public byte budget of {_MAX_OUTPUT_BYTES}.")


def _queue_preflight(
    owner: Any,
    arguments: dict[str, Any],
    *,
    source: Path,
    content: bytes,
    raw: dict[str, Any],
    trust_plugins: bool,
) -> dict[str, Any]:
    """Prepare a serial, sealed config queue with content-bound identity."""

    from sim.execution.config_campaigns import load_config_campaign

    campaign = load_config_campaign(source, _content=content)
    if len(campaign.runs) > _MAX_RUNS:
        raise ValueError(f"Config queue exceeds the public bound of {_MAX_RUNS} scheduled runs.")
    requested_output = owner.path_policy.resolve_write(arguments["output_dir"])
    declared_output = owner.path_policy.resolve_write(campaign.outputs["root"])
    if declared_output.resolve() != requested_output.resolve():
        raise ValueError("output_dir must exactly match the config queue's declared outputs.root")
    execution = dict(campaign.execution)
    if str(execution.get("mode", "serial")).lower() != "serial":
        raise ValueError("Public config queues are serial-only; parallel queue execution is unsupported.")
    if int(execution.get("max_workers", 0) or 0) > 1:
        raise ValueError("Public config queues cannot request more than one worker.")
    if bool(campaign.outputs.get("include_payloads", False)):
        raise ValueError("Config queue payload retention is not available through the public MCP.")

    child_rows: list[dict[str, Any]] = []
    child_digests: list[str] = []
    total_steps = 0
    for run in campaign.runs:
        child = owner.path_policy.resolve_read(run.config_path, kind="file")
        child_source, child_content = owner.path_policy.read_authorized_bytes(child, maximum=_MAX_CAMPAIGN_BYTES)
        _cfg, normalized, estimate = _safe_scenario_snapshot(
            owner,
            child_source,
            child_content,
            output_dir=requested_output / f".mcp-preflight-{int(run.index):04d}",
        )
        if str(estimate.get("risk", "")) == "unsafe" or str(estimate.get("action", "")) == "refuse":
            raise ValueError(f"Config queue run '{run.name}' failed the resource-safety preflight.")
        digest = hashlib.sha256(child_content).hexdigest()
        child_digests.append(digest)
        steps = int(estimate.get("steps_per_run", 0) or 0)
        total_steps += steps
        if total_steps > _MAX_QUEUE_STEPS:
            raise ValueError(f"Config queue exceeds the public step bound of {_MAX_QUEUE_STEPS}.")
        child_rows.append({
            "index": int(run.index),
            "name": str(run.name),
            "config_path": str(child_source),
            "source_config_sha256": digest,
            "normalized": normalized,
            "resource_estimate": estimate,
        })

    queue_sha256 = hashlib.sha256(content).hexdigest()
    validation: dict[str, Any]
    try:
        validation = _validate_queue_snapshot(raw, child_rows, trust_plugins=trust_plugins)
    except Exception as exc:
        validation = {"valid": False, "errors": [str(exc)]}
    if not bool(validation.get("valid", False)):
        errors = [str(item) for item in list(validation.get("errors", []) or [])]
        if errors:
            raise ValueError("Config queue validation failed:\n- " + "\n- ".join(errors[:12]))
    identity_seed = content + b"\0" + b"\0".join(item.encode("ascii") for item in child_digests)
    validation_id = "oel-mcp-queue-v1:" + hashlib.sha256(identity_seed).hexdigest()
    resource_plan = {
        "scheduled_runs": len(child_rows),
        "total_steps": int(total_steps),
        "max_steps_per_run": max((int(row["resource_estimate"].get("steps_per_run", 0) or 0) for row in child_rows), default=0),
        "action": "proceed",
    }
    owner._enforce_approval_resource_ceiling(resource_plan)
    return {
        "kind": "config_queue",
        "campaign": campaign,
        "source": source,
        "content": content,
        "raw": raw,
        "child_rows": child_rows,
        "validation": validation,
        "queue_sha256": queue_sha256,
        "validation_id": validation_id,
        "resource_plan": resource_plan,
        "output_dir": requested_output,
        "execution_ready": bool(validation.get("valid", False)) and trust_plugins,
    }


def _run_config_queue(
    owner: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    preflight: dict[str, Any],
    cancel_event: Any,
    progress: Any,
) -> dict[str, Any]:
    """Run a queue from private snapshots and publish one evidence tree."""

    if not preflight["execution_ready"]:
        raise ValueError("The config queue is not trusted and validated for execution.")
    if str(arguments["validation_id"]) != str(preflight["validation_id"]):
        raise ValueError("The config queue validation id does not match the exact input bytes.")
    output = _authorize_output(owner.path_policy, preflight["output_dir"], require_empty=True)
    approval_id = str(arguments["approval"]["approval_id"])
    manifest = manifest_base(tool_id=contract.tool_id, approval_id=approval_id)
    manifest.update({
        "workflow": "config_queue",
        "source_config_sha256": preflight["queue_sha256"],
        "validation_id": preflight["validation_id"],
        "resource_plan": preflight["resource_plan"],
        "output_dir": str(output),
    })
    with secure_staged_output(owner.path_policy, output, require_empty=True, active_opid=owner.active_operation_id) as transaction:
        inputs_root = transaction.staging_path / "inputs"
        inputs_root.mkdir(parents=True, exist_ok=True)
        staged_runs: list[dict[str, Any]] = []
        for row in preflight["child_rows"]:
            normalized = deepcopy(dict(row["normalized"]))
            outputs = dict(normalized.get("outputs", {}) or {})
            outputs["output_dir"] = str(inputs_root / f"run_{int(row['index']):04d}")
            normalized["outputs"] = outputs
            staged_case = inputs_root / f"run_{int(row['index']):04d}.yaml"
            staged_case.write_text(yaml.safe_dump(normalized, sort_keys=False), encoding="utf-8")
            staged_runs.append({"name": str(row["name"]), "config": str(staged_case)})
        queue_raw = deepcopy(dict(preflight["raw"]))
        queue_raw["runs"] = staged_runs
        queue_outputs = dict(queue_raw.get("outputs", {}) or {})
        queue_outputs["root"] = str(transaction.staging_path)
        queue_outputs["include_payloads"] = False
        queue_raw["outputs"] = queue_outputs
        queue_execution = dict(queue_raw.get("execution", {}) or {})
        queue_execution.update({"mode": "serial", "max_workers": 1})
        queue_raw["execution"] = queue_execution
        staged_queue = transaction.staging_path / "mcp_config_queue.yaml"
        staged_queue.write_text(yaml.safe_dump(queue_raw, sort_keys=False), encoding="utf-8")
        # Keep the initial manifest private until the producer passes its
        # staged-output budget and the transaction is published.  The final
        # handle is deliberately not used for any pre-publication artifact.
        write_execution_manifest(transaction.staging_path, manifest, writer=transaction.staging)
        try:
            if progress:
                progress(1, 3, "Validated and staged the config queue inputs.")
            from sim.execution import run_config_campaign

            # Every child config and queue root points into the private stage;
            # the transaction is the publication boundary.  The queue engine
            # intentionally retains its normal update semantics inside that
            # private tree (some review writers refresh index.md more than once).
            payload = run_config_campaign(staged_queue, import_plugins=True)
            cancellation_callback(cancel_event)()
            _enforce_staged_output_budget(transaction.staging_path)
            transaction.publish()
            _adopt_published_manifest(transaction)
            payload = transaction.rewrite(dict(payload or {}))
            artifact_paths = [
                str(output / name)
                for name in ("campaign_summary.json", *_QUEUE_COMPANIONS)
                if (output / name).is_file()
            ]
            run_status = _campaign_result_status(dict(payload or {}), "config_queue", artifact_paths)
            complete_manifest(manifest, status=run_status, artifacts=artifact_paths, writer=transaction.final)
            write_execution_manifest(output, manifest, writer=transaction.final)
            if progress:
                progress(3, 3, "Config queue evidence manifest completed.")
            result = _projection(
                dict(payload or {}),
                output_dir=output,
                workflow="config_queue",
                status=run_status,
            )
            result.update({
                "manifest_path": str(output / "mcp_execution_manifest.json"),
                "identity": {"source_config_sha256": preflight["queue_sha256"], "validation_id": preflight["validation_id"]},
                "resource_estimate": preflight["resource_plan"],
                "execution_authorized_outputs": False,
            })
            return result
        except MCPExecutionCancelled:
            transaction.publish()
            _adopt_published_manifest(transaction)
            complete_manifest(manifest, status="cancelled", cancelled=True, artifacts=[], writer=transaction.final, error_type="MCPExecutionCancelled")
            write_execution_manifest(output, manifest, writer=transaction.final)
            return {"status": "cancelled", "workflow": "config_queue", "output_dir": str(output), "manifest_path": str(output / "mcp_execution_manifest.json")}


def _campaign_preflight(owner: Any, arguments: dict[str, Any], *, trust_plugins: bool) -> dict[str, Any]:
    source, content, raw = _authorized_yaml(owner, arguments["config_path"], maximum=_MAX_CAMPAIGN_BYTES)
    if _campaign_input_kind(raw) == "config_queue":
        return _queue_preflight(
            owner,
            arguments,
            source=source,
            content=content,
            raw=raw,
            trust_plugins=trust_plugins,
        )
    prepared, validation, workflow, sampled_plan = _scenario_preflight(owner, arguments, trust_plugins=trust_plugins)
    estimate = _scenario_resource_plan(resource_estimate(prepared), sampled_plan)
    owner._enforce_approval_resource_ceiling(estimate)
    return {
        "kind": "scenario",
        "prepared": prepared,
        "validation": validation,
        "workflow": workflow,
        "estimate": estimate,
    }


def _projection(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    workflow: str,
    status: str = "completed",
) -> dict[str, Any]:
    """Return evidence-sized fields while keeping per-run payloads local."""
    result: dict[str, Any] = {
        "status": status,
        "workflow": workflow,
        "output_dir": str(output_dir),
        "source_config_sha256": payload.get("source_config_sha256", ""),
        "artifacts": dict(payload.get("artifacts", {}) or {}),
    }
    for key in ("campaign", "execution", "summary", "analysis", "aggregate_stats", "constraint_summary", "suite_name", "validation"):
        if key in payload:
            result[key] = payload[key]
    if "run" in payload:
        result["run"] = payload["run"]
    return result


def _scenario_resource_plan(estimate: dict[str, Any], sampled_plan: dict[str, Any]) -> dict[str, Any]:
    """Attach aggregate campaign workload to the single-run estimate."""

    plan = dict(estimate)
    scheduled_runs = max(int(sampled_plan.get("scheduled_runs", 1) or 1), 1)
    steps_per_run = int(plan.get("steps_per_run", 0) or 0)
    total_steps = int(sampled_plan.get("total_steps", 0) or 0)
    max_steps_per_run = int(sampled_plan.get("max_steps_per_run", 0) or 0)
    if total_steps <= 0:
        total_steps = steps_per_run * scheduled_runs
    if max_steps_per_run <= 0:
        max_steps_per_run = steps_per_run
    plan.update(
        {
            "scheduled_runs": scheduled_runs,
            "total_steps": total_steps,
            "max_steps_per_run": max_steps_per_run,
        }
    )
    return plan


def _campaign_envelope_status(result: dict[str, Any]) -> str:
    # Cancellation stays in the native result. The MCP envelope and durable
    # operation ledger both use partial for an interrupted execution.
    status = str(result.get("status", "partial"))
    return status if status in {"completed", "failed"} else "partial"


def _campaign_result_status(
    payload: dict[str, Any],
    workflow: str,
    artifacts: list[str],
) -> str:
    """Distinguish execution completion from a partial campaign result."""

    native_status = str(payload.get("status", "")).strip().lower()
    if native_status in {"partial", "failed", "cancelled"}:
        return native_status
    if not artifacts:
        return "partial"
    if workflow == "config_queue":
        summary = dict(payload.get("summary", {}) or {})
        run_count = int(summary.get("run_count", 0) or 0)
        executed_count = int(summary.get("executed_count", 0) or 0)
        if int(summary.get("failed_count", 0) or 0) > 0 or (
            run_count > 0 and executed_count < run_count
        ):
            return "partial"
    elif workflow == "sensitivity":
        analysis = dict(payload.get("analysis", {}) or {})
        run_count = int(analysis.get("run_count", 0) or 0)
        failed_count = int(analysis.get("failed_run_count", 0) or 0)
        successful_count = int(analysis.get("successful_run_count", 0) or 0)
        if failed_count > 0 or (run_count > 0 and successful_count + failed_count < run_count):
            return "partial"
    elif workflow == "monte_carlo":
        stats = dict(payload.get("aggregate_stats", {}) or {})
        requested = int(stats.get("runs_requested", 0) or 0)
        executed = int(stats.get("runs_executed", 0) or 0)
        if requested > 0 and executed < requested:
            return "partial"
    return "completed"


def _authorize_output(path_policy: MCPPathPolicy, path: Path, *, require_empty: bool = False) -> Path:
    output = path_policy.resolve_write(path)
    if require_empty and output.exists() and any(output.iterdir()):
        raise FileExistsError("The approved campaign output directory must be new or empty.")
    return output


def _adopt_published_manifest(transaction: Any) -> None:
    """Bind the staged manifest after publication for descriptor-safe updates."""

    # ``publish_staging`` copies entries exclusively but intentionally does not
    # infer ownership for the destination handle.  Adoption is therefore the
    # explicit post-publication boundary before the same-call final update.
    transaction.final.adopt_existing("mcp_execution_manifest.json")


def _scenario_preflight(
    owner: Any,
    arguments: dict[str, Any],
    *,
    trust_plugins: bool,
) -> tuple[Any, dict[str, Any], str, dict[str, Any]]:
    prepared = prepare_scenario(
        config_path=arguments["config_path"],
        output_dir=arguments["output_dir"],
        resource_profile=str(arguments.get("resource_profile", "laptop-safe")),
        path_policy=owner.path_policy,
    )
    validation = validate_prepared_scenario(prepared, path_policy=owner.path_policy, trust_plugins=trust_plugins)
    workflow = _workflow_from_cfg(prepared.config)
    if workflow == "single_run":
        raise ValueError("Campaign tools require analysis.study_type monte_carlo, sensitivity, or covariance.")
    sampled_plan = {"scheduled_runs": 1, "total_steps": 0, "max_steps_per_run": 0}
    if bool(validation["safe_validation"].get("ok")):
        sampled_plan = _validate_sampled_variants(owner, prepared, workflow)
    return prepared, validation, workflow, sampled_plan


def _plan_campaign(owner: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        preflight = _campaign_preflight(owner, arguments, trust_plugins=False)
        if preflight["kind"] == "config_queue":
            campaign = preflight["campaign"]
            return {
                "status": "completed",
                "workflow": "config_queue",
                "campaign": {
                    "name": campaign.name,
                    "description": campaign.description,
                    "run_count": len(campaign.runs),
                    "execution": dict(campaign.execution),
                    "outputs": dict(campaign.outputs),
                },
                "identity": {
                    "source_config_sha256": preflight["queue_sha256"],
                    "validation_id": preflight["validation_id"],
                },
                "resource_estimate": preflight["resource_plan"],
                "runs": [
                    {key: row[key] for key in ("index", "name", "config_path", "source_config_sha256", "resource_estimate")}
                    for row in preflight["child_rows"]
                ],
                "execution_authorized": False,
                "non_claims": ["Planning does not execute a campaign or establish statistical robustness."],
            }
        prepared = preflight["prepared"]
        validation = preflight["validation"]
        workflow = preflight["workflow"]
        estimate = preflight["estimate"]
        return {
            "status": "completed" if validation["safe_validation"].get("ok") else "partial",
            "workflow": workflow,
            "scenario": {"scenario_name": prepared.config.scenario_name, "duration_s": float(prepared.config.simulator.duration_s), "dt_s": float(prepared.config.simulator.dt_s)},
            "identity": {"source_config_sha256": prepared.raw_sha256, "normalized_config_sha256": prepared.normalized_sha256, "validation_id": prepared.validation_id},
            "safe_validation": validation["safe_validation"],
            "resource_estimate": estimate,
            "execution_authorized": False,
            "non_claims": ["Planning does not execute a campaign or establish statistical robustness."],
        }

    return owner._envelope(contract=contract, arguments=arguments, operation=operation, outcome_status=lambda r: "completed" if r["status"] == "completed" else "partial", evidence=lambda r: {"complete": r["status"] == "completed", "empty": False, "truncated": False})


def _validate_campaign(owner: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        trust_plugins = bool(arguments.get("trust_plugins", False))
        preflight = _campaign_preflight(owner, arguments, trust_plugins=trust_plugins)
        if preflight["kind"] == "config_queue":
            return {
                "status": "validated" if preflight["execution_ready"] else "blocked",
                "workflow": "config_queue",
                "identity": {
                    "source_config_sha256": preflight["queue_sha256"],
                    "validation_id": preflight["validation_id"] if preflight["execution_ready"] else "",
                },
                "validation": preflight["validation"],
                "resource_estimate": preflight["resource_plan"],
                "execution_ready": bool(preflight["execution_ready"]),
                "execution_authorized": False,
                "non_claims": ["Validation does not run the campaign or establish statistical robustness."],
            }
        prepared = preflight["prepared"]
        validation = preflight["validation"]
        workflow = preflight["workflow"]
        estimate = preflight["estimate"]
        execution_ready = bool(validation["execution_ready"]) and estimate["action"] != "refuse"
        return {
            "status": "validated" if execution_ready else "blocked",
            "workflow": workflow,
            "identity": {"source_config_sha256": prepared.raw_sha256, "normalized_config_sha256": prepared.normalized_sha256, "validation_id": validation.get("validation_id", "")},
            "safe_validation": validation["safe_validation"],
            "trusted_validation": validation["trusted_validation"],
            "resource_estimate": estimate,
            "execution_ready": execution_ready,
            "execution_authorized": False,
            "non_claims": ["Validation does not run the campaign or establish statistical robustness."],
        }

    return owner._envelope(contract=contract, arguments=arguments, operation=operation, outcome_status=lambda r: "completed" if r["status"] == "validated" else "partial", evidence=lambda r: {"complete": r["status"] == "validated", "empty": False, "truncated": False})


def _run_campaign(owner: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Any, progress: Any) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        preflight = _campaign_preflight(owner, arguments, trust_plugins=True)
        if preflight["kind"] == "config_queue":
            return _run_config_queue(owner, contract, arguments, preflight=preflight, cancel_event=cancel_event, progress=progress)
        prepared = preflight["prepared"]
        validation = preflight["validation"]
        workflow = preflight["workflow"]
        estimate = preflight["estimate"]
        if not validation["execution_ready"] or str(arguments["validation_id"]) != str(prepared.validation_id):
            raise ValueError("The trusted campaign validation id does not match the exact normalized config.")
        require_safe_resource_estimate(estimate)
        owner._enforce_approval_resource_ceiling(estimate)
        output = _authorize_output(owner.path_policy, prepared.output_dir, require_empty=True)
        approval_id = str(arguments["approval"]["approval_id"])
        manifest = manifest_base(tool_id=contract.tool_id, approval_id=approval_id, prepared=prepared)
        manifest["workflow"] = workflow
        manifest["resource_estimate"] = estimate
        with secure_staged_output(owner.path_policy, output, require_empty=True, active_opid=owner.active_operation_id) as transaction:
            # Do not expose even the initial execution manifest before the
            # staged producer passes its output budget and is published.
            write_execution_manifest(transaction.staging_path, manifest, writer=transaction.staging)
            # The producer must read its own derived review paths before the
            # private tree is published.  Keep the materialized output root
            # physical during execution; the transaction rebases evidence on
            # publication.
            materialized = write_materialized_config(
                prepared,
                writer=transaction.staging,
                output_dir=transaction.staging_path,
            )
            staged_policy = MCPPathPolicy.configured(
                read_roots=tuple(dict.fromkeys(owner.path_policy.read_roots + (transaction.staging_path,))),
                write_roots=tuple(dict.fromkeys(owner.path_policy.write_roots + (output, transaction.staging_path))),
            )
            execution_path_policy = bounded_config_path_policy(config_path=materialized, path_policy=staged_policy)
            try:
                if progress:
                    progress(1, 3, "Validated and materialized the campaign configuration.")
                from sim.execution import run_simulation_config_file

                # The materialized scenario's output root is the private stage,
                # so all path-facing engine writes remain below the transaction
                # before publication.  Binding the final-root writer here would
                # make the engine's physical stage paths appear out of scope.
                payload = run_simulation_config_file(
                    materialized,
                    path_policy=execution_path_policy,
                    step_callback=cancellation_callback(cancel_event),
                )
                cancellation_callback(cancel_event)()
                _enforce_staged_output_budget(transaction.staging_path)
                transaction.publish()
                _adopt_published_manifest(transaction)
                payload = transaction.rewrite(dict(payload or {}))
                artifacts = [
                    str(output / name)
                    for name in _CAMPAIGN_SUMMARIES
                    if (output / name).is_file()
                ]
                run_status = _campaign_result_status(dict(payload or {}), workflow, artifacts)
                complete_manifest(manifest, status=run_status, artifacts=artifacts, writer=transaction.final)
                write_execution_manifest(output, manifest, writer=transaction.final)
                if progress:
                    progress(3, 3, "Campaign evidence manifest completed.")
                result = _projection(
                    dict(payload or {}),
                    output_dir=output,
                    workflow=workflow,
                    status=run_status,
                )
                result.update({"manifest_path": str(output / "mcp_execution_manifest.json"), "identity": {"source_config_sha256": prepared.raw_sha256, "normalized_config_sha256": prepared.normalized_sha256, "validation_id": prepared.validation_id}, "resource_estimate": estimate, "execution_authorized_outputs": False})
                return result
            except MCPExecutionCancelled:
                transaction.publish()
                _adopt_published_manifest(transaction)
                complete_manifest(manifest, status="cancelled", cancelled=True, artifacts=[], writer=transaction.final, error_type="MCPExecutionCancelled")
                write_execution_manifest(output, manifest, writer=transaction.final)
                return {"status": "cancelled", "workflow": workflow, "output_dir": str(output), "manifest_path": str(output / "mcp_execution_manifest.json")}

    return owner._envelope(contract=contract, arguments=arguments, operation=operation, outcome_status=lambda r: "completed" if r.get("status") == "completed" else "partial", evidence=lambda r: {"complete": r.get("status") == "completed", "empty": False, "truncated": False})


def _campaign_artifacts_match(
    reader: Any, manifest: dict[str, Any], summaries: dict[str, tuple[int, str]],
) -> bool:
    """Compare the receipt with the exact summary bytes and bounded companion files."""
    artifacts = manifest.get("artifacts")
    records = manifest.get("artifact_records")
    if (
        manifest.get("artifacts_complete") is not True or manifest.get("cancelled", False) is not False
        or not summaries or not isinstance(artifacts, list) or not isinstance(records, list)
        or not all(isinstance(path, str) for path in artifacts)
        or len(records) != len(artifacts) or len(set(artifacts)) != len(artifacts)
    ):
        return False
    pending = set(artifacts)
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or type(record.get("bytes")) is not int:
            return False
        raw = record.get("path")
        if not isinstance(raw, str) or raw not in pending:
            return False
        pending.remove(raw)
        name = Path(raw).name
        path = reader.logical_root / name
        if name in seen or raw not in (name, str(path)):
            return False
        seen.add(name)
        if name in summaries:
            identity = summaries[name]
        elif name in (*_QUEUE_COMPANIONS, "controller_bench_report.html"):
            try:
                actual = reader.file_record(path, max_bytes=_MAX_OUTPUT_BYTES)
            except FileNotFoundError:
                return False
            identity = (actual["bytes"], actual["sha256"])
        else:
            return False
        if identity != (record["bytes"], record.get("sha256")):
            return False
    return not pending and summaries.keys() <= seen


def _inspect_campaign(owner: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        summaries: list[dict[str, Any]] = []
        identities: dict[str, tuple[int, str]] = {}
        inspection_status = "completed"
        with owner.path_policy.bind_read_root(arguments["output_dir"]) as reader:
            root = reader.logical_root
            for name in (*_CAMPAIGN_SUMMARIES, *_BENCH_SUMMARIES, EXECUTION_MANIFEST_NAME):
                logical = root / name
                try:
                    content = reader.read_bytes(logical, max_bytes=_MAX_OUTPUT_BYTES)
                except FileNotFoundError:
                    continue
                try:
                    summary = strict_json(content.decode("utf-8"))
                except ValueError as exc:
                    raise ValueError(f"Campaign evidence summary is not valid JSON: {logical}") from exc
                if not isinstance(summary, dict):
                    raise ValueError(f"Campaign evidence summary must be a JSON object: {logical}")
                digest = hashlib.sha256(content).hexdigest()
                summaries.append({"path": str(logical), "sha256": digest, "summary": summary})
                if name == EXECUTION_MANIFEST_NAME:
                    status = str(summary.get("status", "partial")).strip().lower()
                    if status in {"failed", "cancelled"}:
                        inspection_status = status
                    elif status != "completed" or not _campaign_artifacts_match(reader, summary, identities):
                        inspection_status = "partial"
                else:
                    identities[name] = (len(content), digest)
                    status = _campaign_result_status(summary, _CAMPAIGN_SUMMARIES.get(name, "controller_bench"), [name])
                    if status != "completed":
                        inspection_status = status
        if not summaries:
            raise FileNotFoundError("No supported campaign summary or evidence manifest was found.")
        return {"status": inspection_status, "output_dir": str(root), "summaries": summaries, "non_claims": ["Inspection verifies retained artifacts but does not rerun or qualify the campaign."]}

    return owner._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=_campaign_envelope_status,
        evidence=lambda r: {"complete": r.get("status") == "completed", "empty": False, "truncated": False},
    )


def _bench_paths(owner: Any, suite_path: str, output_dir: str) -> tuple[Path, Path]:
    suite = owner.path_policy.resolve_read(suite_path, kind="file")
    require_file_size(suite, maximum=_MAX_SUITE_BYTES)
    output = owner.path_policy.resolve_write(output_dir)
    return suite, output


def _contains_forbidden_variant_value(value: Any) -> bool:
    forbidden = {"module", "path", "config", "config_path", "output", "output_dir", "read_roots", "write_roots", "plugin"}
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key).strip().lower()
            if key_text in forbidden or key_text.endswith(("_path", "_module")):
                return True
            if _contains_forbidden_variant_value(child):
                return True
    elif isinstance(value, list):
        return any(_contains_forbidden_variant_value(child) for child in value)
    return False


def _validate_bench_snapshot(
    raw: dict[str, Any],
    case_rows: list[dict[str, Any]],
    *,
    trust_plugins: bool,
    compare_names: list[str],
) -> tuple[Any, dict[str, Any]]:
    """Load and validate a Controller Bench only from captured suite/case bytes."""

    from sim.controller_lab import load_controller_bench_config, validate_controller_bench_config

    with tempfile.TemporaryDirectory(prefix="oel-mcp-bench-validate-") as temporary:
        snapshot_root = Path(temporary)
        snapshot_inputs = snapshot_root / "inputs"
        snapshot_inputs.mkdir(parents=True, exist_ok=True)
        rows_by_name = {str(row["name"]): row for row in case_rows}
        snapshot_cases: dict[str, Path] = {}
        for index, row in enumerate(case_rows):
            normalized = deepcopy(dict(row["normalized"]))
            outputs = dict(normalized.get("outputs", {}) or {})
            outputs["output_dir"] = str(snapshot_inputs / f"preflight_case_{index:04d}")
            normalized["outputs"] = outputs
            case_path = snapshot_inputs / f"case_{index:04d}.yaml"
            case_path.write_text(yaml.safe_dump(normalized, sort_keys=False), encoding="utf-8")
            snapshot_cases[str(row["name"])] = case_path
        snapshot_raw = deepcopy(raw)
        snapshot_entries: list[dict[str, Any]] = []
        for entry in list(snapshot_raw.get("cases", []) or []):
            if not isinstance(entry, dict):
                raise ValueError("Controller Bench cases must be mappings/objects.")
            name = str(entry.get("name", "") or "").strip()
            if name not in rows_by_name:
                raise ValueError(f"Controller Bench case '{name}' is missing from the captured snapshot.")
            staged_entry = deepcopy(entry)
            staged_entry["config_path"] = str(snapshot_cases[name])
            snapshot_entries.append(staged_entry)
        snapshot_raw["cases"] = snapshot_entries
        snapshot_raw["output_dir"] = str(snapshot_root / "output")
        snapshot_path = snapshot_root / "suite.yaml"
        snapshot_path.write_text(yaml.safe_dump(snapshot_raw, sort_keys=False), encoding="utf-8")
        suite = load_controller_bench_config(snapshot_path)
        validation = dict(
            validate_controller_bench_config(
                snapshot_path,
                compare_names=compare_names,
                import_plugins=trust_plugins,
            )
        )
        return suite, validation


def _bench_preflight(
    owner: Any,
    arguments: dict[str, Any],
    *,
    trust_plugins: bool,
) -> dict[str, Any]:
    """Read and bound a Controller Bench suite before any loader-side writes."""

    suite_path, output = _bench_paths(owner, arguments["suite_path"], arguments["output_dir"])
    source, content, raw = _authorized_yaml(owner, suite_path, maximum=_MAX_SUITE_BYTES)
    envelope = raw.get("envelope")
    if isinstance(envelope, dict) and bool(envelope.get("enabled", False)):
        raise ValueError("Controller Bench envelope generation is not available through the public MCP staging path.")
    if isinstance(raw.get("optimization"), dict) and bool(raw["optimization"].get("enabled", False)):
        raise ValueError("Controller Bench optimization is not available through the bounded public MCP path.")
    if bool(raw.get("parallel_enabled", False)) or int(raw.get("parallel_workers", 0) or 0) > 1:
        raise ValueError("Public Controller Bench execution is serial-only and limited to one worker.")
    engineering = raw.get("engineering")
    if isinstance(engineering, dict) and int(engineering.get("timeline_max_rows", 20_000) or 20_000) > 20_000:
        raise ValueError("Controller Bench engineering timeline exceeds the public row budget.")
    for variant in list(raw.get("variants", []) or []):
        if not isinstance(variant, dict):
            raise ValueError("Controller Bench variants must be mappings/objects.")
        if _contains_forbidden_variant_value(variant):
            raise ValueError("Controller Bench variants cannot introduce paths, modules, plugins, or output settings.")
        overrides = variant.get("overrides", {})
        if isinstance(overrides, dict):
            override_paths = list(overrides.keys())
        elif isinstance(overrides, list):
            override_paths = [item.get("path", "") for item in overrides if isinstance(item, dict)]
        else:
            override_paths = []
        for path in override_paths:
            path_text = str(path).strip().lower()
            if any(token in path_text for token in ("output", "module", "plugin", "path", "config", "simulator", "analysis")):
                raise ValueError("Controller Bench variants may only vary controller parameters.")

    declared_output_raw = str(raw.get("output_dir", f"outputs/controller_bench/{raw.get('suite_name', 'suite')}"))
    declared_output_path = Path(declared_output_raw).expanduser()
    if not declared_output_path.is_absolute():
        declared_output_path = (source.parent / declared_output_path).resolve()
    declared_output = owner.path_policy.resolve_write(declared_output_path)
    if declared_output.resolve() != output.resolve():
        raise ValueError("output_dir must exactly match the suite's declared output_dir")
    raw_cases = list(raw.get("cases", []) or [])
    raw_variants = list(raw.get("variants", []) or [])
    if not raw_cases or not raw_variants:
        raise ValueError("Controller Bench suites require at least one case and one variant.")
    compare_names = list(arguments.get("compare_names", []) or [])
    wanted_compare_names = {
        str(name).strip() for name in compare_names if str(name).strip()
    }
    variant_count = (
        len(raw_variants)
        if not wanted_compare_names
        else sum(
            str(variant.get("name", "") or "") in wanted_compare_names
            for variant in raw_variants
            if isinstance(variant, dict)
        )
    )
    case_rows: list[dict[str, Any]] = []
    case_digests: list[str] = []
    total_steps = 0
    for entry in raw_cases:
        if not isinstance(entry, dict):
            raise ValueError("Controller Bench cases must be mappings/objects.")
        case_name = str(entry.get("name", "") or "").strip()
        case_ref = str(entry.get("config_path", "") or "").strip()
        if not case_name or not case_ref:
            raise ValueError("Controller Bench cases require non-empty name and config_path.")
        case_path = Path(case_ref).expanduser()
        if not case_path.is_absolute():
            case_path = (source.parent / case_path).resolve()
        case_path = owner.path_policy.resolve_read(case_path, kind="file")
        case_source, case_content = owner.path_policy.read_authorized_bytes(
            case_path,
            maximum=_MAX_CAMPAIGN_BYTES,
        )
        _cfg, normalized, estimate = _safe_scenario_snapshot(
            owner,
            case_source,
            case_content,
            output_dir=output / f".mcp-preflight-{len(case_rows):04d}",
        )
        if str(estimate.get("risk", "")) == "unsafe" or str(estimate.get("action", "")) == "refuse":
            raise ValueError(f"Controller Bench case '{case_name}' failed the resource-safety preflight.")
        digest = hashlib.sha256(case_content).hexdigest()
        case_digests.append(digest)
        total_steps += int(estimate.get("steps_per_run", 0) or 0) * variant_count
        case_rows.append({
            "name": case_name,
            "source_path": str(case_source),
            "source_config_sha256": digest,
            "normalized": normalized,
            "resource_estimate": estimate,
        })
    if total_steps > _MAX_QUEUE_STEPS:
        raise ValueError(f"Controller Bench exceeds the public step bound of {_MAX_QUEUE_STEPS}.")
    suite, validation = _validate_bench_snapshot(
        raw,
        case_rows,
        trust_plugins=trust_plugins,
        compare_names=compare_names,
    )
    selected_variant_names = [
        str(variant.name)
        for variant in suite.variants
        if not wanted_compare_names or str(variant.name) in wanted_compare_names
    ]
    scheduled_runs = len(suite.cases) * len(selected_variant_names)
    if scheduled_runs > _MAX_BENCH_RUNS:
        raise ValueError(f"Controller Bench exceeds the public bound of {_MAX_BENCH_RUNS} scheduled runs.")
    total_steps = sum(
        int(row["resource_estimate"].get("steps_per_run", 0) or 0) * len(selected_variant_names)
        for row in case_rows
    )
    if total_steps > _MAX_QUEUE_STEPS:
        raise ValueError(f"Controller Bench exceeds the public step bound of {_MAX_QUEUE_STEPS}.")
    compare_identity = json.dumps(
        sorted(wanted_compare_names),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    identity_seed = (
        content
        + b"\0"
        + b"\0".join(item.encode("ascii") for item in case_digests)
        + b"\0compare_names:\0"
        + compare_identity
    )
    validation_id = "oel-mcp-controller-bench-v1:" + hashlib.sha256(identity_seed).hexdigest()
    resource_plan = {
        "scheduled_runs": scheduled_runs,
        "total_steps": int(total_steps),
        "max_steps_per_run": max((int(row["resource_estimate"].get("steps_per_run", 0) or 0) for row in case_rows), default=0),
        "action": "proceed",
    }
    owner._enforce_approval_resource_ceiling(resource_plan)
    return {
        "suite_path": source,
        "suite_content": content,
        "suite_raw": raw,
        "suite": suite,
        "output_dir": output,
        "case_rows": case_rows,
        "validation": validation,
        "validation_id": validation_id,
        "resource_plan": resource_plan,
        "execution_ready": bool(validation.get("passed", False)) and trust_plugins,
        "compare_names": compare_names,
        "selected_variant_names": selected_variant_names,
    }


def _stage_bench_suite(transaction: Any, preflight: dict[str, Any]) -> Path:
    """Materialize normalized case snapshots and a suite rooted in private staging."""

    raw = deepcopy(dict(preflight["suite_raw"]))
    rows_by_name = {str(row["name"]): row for row in preflight["case_rows"]}
    staged_inputs = transaction.staging_path / "inputs"
    staged_inputs.mkdir(parents=True, exist_ok=True)
    staged_cases: dict[str, Path] = {}
    for index, row in enumerate(preflight["case_rows"]):
        case_path = staged_inputs / f"case_{index:04d}.yaml"
        normalized = deepcopy(dict(row["normalized"]))
        outputs = dict(normalized.get("outputs", {}) or {})
        outputs["output_dir"] = str(staged_inputs / f"preflight_case_{index:04d}")
        normalized["outputs"] = outputs
        case_path.write_text(yaml.safe_dump(normalized, sort_keys=False), encoding="utf-8")
        staged_cases[str(row["name"])] = case_path
    staged_entries: list[dict[str, Any]] = []
    for entry in list(raw.get("cases", []) or []):
        if not isinstance(entry, dict):
            raise ValueError("Controller Bench cases must be mappings/objects.")
        name = str(entry.get("name", "") or "").strip()
        row = rows_by_name.get(name)
        if row is None:
            raise ValueError(f"Controller Bench case '{name}' was not retained in the input snapshot.")
        staged_entry = deepcopy(entry)
        staged_entry["config_path"] = str(staged_cases[name])
        staged_entries.append(staged_entry)
    raw["cases"] = staged_entries
    raw["output_dir"] = str(transaction.staging_path)
    raw["parallel_enabled"] = False
    raw["parallel_workers"] = 1
    raw["save_run_payloads"] = False
    raw["disable_plots"] = True
    raw["disable_animations"] = True
    staged_suite = transaction.staging_path / "mcp_controller_bench.yaml"
    staged_suite.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return staged_suite


def _plan_controller_bench(owner: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        preflight = _bench_preflight(owner, arguments, trust_plugins=False)
        suite = preflight["suite"]
        return {
            "status": "completed",
            "suite_path": str(preflight["suite_path"]),
            "output_dir": str(preflight["output_dir"]),
            "suite_name": str(suite.suite_name),
            "case_count": len(suite.cases),
            "variant_count": len(preflight["selected_variant_names"]),
            "selected_variant_names": list(preflight["selected_variant_names"]),
            "scheduled_run_count": int(preflight["resource_plan"]["scheduled_runs"]),
            "parallel_enabled": False,
            "resource_estimate": preflight["resource_plan"],
            "bounded_output_policy": {"save_run_payloads": False, "plots": False, "animations": False},
            "execution_authorized": False,
        }

    return owner._envelope(contract=contract, arguments=arguments, operation=operation)


def _validate_controller_bench(owner: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        trust_plugins = bool(arguments.get("trust_plugins", False))
        preflight = _bench_preflight(owner, arguments, trust_plugins=trust_plugins)
        result = dict(preflight["validation"])
        result.update({
            "suite_path": str(preflight["suite_path"]),
            "output_dir": str(preflight["output_dir"]),
            "validation_id": preflight["validation_id"] if bool(result.get("passed", False)) and trust_plugins else "",
            "resource_estimate": preflight["resource_plan"],
            "selected_variant_names": list(preflight["selected_variant_names"]),
            "execution_ready": bool(result.get("passed", False)) and trust_plugins,
            "execution_authorized": False,
        })
        return result

    return owner._envelope(contract=contract, arguments=arguments, operation=operation, outcome_status=lambda r: "completed" if bool(r.get("execution_ready")) else "partial", evidence=lambda r: {"complete": bool(r.get("execution_ready")), "empty": False, "truncated": False})


def _run_controller_bench(owner: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Any, progress: Any) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        preflight = _bench_preflight(owner, arguments, trust_plugins=True)
        output = _authorize_output(owner.path_policy, preflight["output_dir"], require_empty=True)
        if not bool(preflight["validation"].get("passed", False)):
            raise ValueError("Controller Bench validation failed: " + "; ".join(str(x) for x in preflight["validation"].get("errors", [])[:8]))
        if str(arguments["validation_id"]) != str(preflight["validation_id"]):
            raise ValueError("Controller Bench validation id does not match the exact suite and case bytes.")
        if progress:
            progress(1, 3, "Validated and staged the Controller Bench inputs.")
        manifest = manifest_base(tool_id=contract.tool_id, approval_id=str(arguments["approval"]["approval_id"]))
        manifest.update({
            "workflow": "controller_bench",
            "source_config_sha256": hashlib.sha256(preflight["suite_content"]).hexdigest(),
            "validation_id": preflight["validation_id"],
            "resource_plan": preflight["resource_plan"],
            "output_dir": str(output),
        })
        with secure_staged_output(owner.path_policy, output, require_empty=True, active_opid=owner.active_operation_id) as transaction:
            staged_suite = _stage_bench_suite(transaction, preflight)
            # Keep the initial manifest in the private stage.  The approved
            # output root is touched only after the bench has passed its
            # bounded-output check and the transaction is published.
            write_execution_manifest(transaction.staging_path, manifest, writer=transaction.staging)
            try:
                from sim.controller_lab import run_controller_bench

                # Controller Bench's engineering exports use matplotlib even
                # when user plots are disabled.  MCP is headless by contract;
                # force a non-AppKit backend before the producer imports pyplot.
                previous_mplconfig = os.environ.get("MPLCONFIGDIR")
                import matplotlib

                previous_backend = matplotlib.get_backend()
                try:
                    with tempfile.TemporaryDirectory(prefix="oel-mcp-mpl-") as mpl_config_dir:
                        os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
                        matplotlib.use("Agg", force=True)
                        result = dict(
                            run_controller_bench(
                                staged_suite,
                                compare_names=list(preflight["compare_names"]),
                                show_progress=False,
                                step_callback=cancellation_callback(cancel_event),
                            )
                        )
                finally:
                    try:
                        matplotlib.use(previous_backend, force=True)
                    except Exception:
                        # Restoring the host backend is best effort; the MCP
                        # producer itself must remain headless and isolated.
                        pass
                    if previous_mplconfig is None:
                        os.environ.pop("MPLCONFIGDIR", None)
                    else:
                        os.environ["MPLCONFIGDIR"] = previous_mplconfig
                cancellation_callback(cancel_event)()
                _enforce_staged_output_budget(transaction.staging_path)
                result = transaction.rewrite(result)
                transaction.publish()
                _adopt_published_manifest(transaction)
                artifact_paths = [
                    str(output / name)
                    for name in (*_BENCH_SUMMARIES, "controller_bench_report.html")
                    if (output / name).is_file()
                ]
                run_status = _campaign_result_status(result, "controller_bench", artifact_paths)
                complete_manifest(manifest, status=run_status, artifacts=artifact_paths, writer=transaction.final)
                write_execution_manifest(output, manifest, writer=transaction.final)
                if progress:
                    progress(3, 3, "Controller Bench evidence manifest completed.")
                return {
                    "status": run_status,
                    "suite_path": str(preflight["suite_path"]),
                    "output_dir": str(output),
                    "summary": result,
                    "manifest_path": str(output / "mcp_execution_manifest.json"),
                    "resource_estimate": preflight["resource_plan"],
                    "identity": {"source_config_sha256": hashlib.sha256(preflight["suite_content"]).hexdigest(), "validation_id": preflight["validation_id"]},
                    "execution_authorized_outputs": False,
                }
            except MCPExecutionCancelled:
                transaction.publish()
                _adopt_published_manifest(transaction)
                complete_manifest(manifest, status="cancelled", cancelled=True, artifacts=[], writer=transaction.final, error_type="MCPExecutionCancelled")
                write_execution_manifest(output, manifest, writer=transaction.final)
                return {"status": "cancelled", "workflow": "controller_bench", "output_dir": str(output), "manifest_path": str(output / "mcp_execution_manifest.json")}

    return owner._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=_campaign_envelope_status,
        evidence=lambda r: {"complete": r.get("status") == "completed", "empty": False, "truncated": False},
    )


def _inspect_controller_bench(owner: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        output = owner.path_policy.resolve_read(arguments["output_dir"], kind="directory")
        from sim.controller_lab.agent import inspect_controller_bench_output

        # The Controller Bench inspector is a legacy path-only API.  Seal the
        # bounded evidence inputs first so a read-only MCP inspection cannot
        # reopen a mutable visible output tree or write its default packet.
        summary_bytes: bytes | None = None
        summary_data: dict[str, Any] = {}
        try:
            _summary_path, summary_bytes = owner.path_policy.read_authorized_bytes(
                output / "controller_bench_summary.json",
                maximum=_MAX_OUTPUT_BYTES,
            )
            parsed = json.loads(summary_bytes)
            if isinstance(parsed, dict):
                summary_data = parsed
        except FileNotFoundError:
            pass
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            # Preserve the original bounded bytes in the snapshot so the
            # native inspector emits its normal malformed-summary evidence.
            pass

        relative_inputs = [
            "controller_bench_summary.json",
            "controller_bench_evidence_manifest.json",
            EXECUTION_MANIFEST_NAME,
            "review/run.sqlite",
            "review/run.sqlite-wal",
            "review/run.sqlite-shm",
            "review/workflow_manifest.json",
            "review/schema.json",
            "review/saved_views.json",
            "review/evidence_capsule.json",
        ]
        raw_artifacts = summary_data.get("artifacts", {})
        artifacts = dict(raw_artifacts) if isinstance(raw_artifacts, dict) else {}
        safe_artifacts: dict[str, str] = {}
        for artifact_id, raw_path in artifacts.items():
            artifact_path = Path(str(raw_path or "")).expanduser()
            if artifact_path.is_absolute():
                artifact_path = Path(os.path.abspath(artifact_path))
                if not _is_relative_to(artifact_path, output):
                    continue
                relative = artifact_path.relative_to(output)
            else:
                if not artifact_path.parts or any(part in {"", ".", ".."} for part in artifact_path.parts):
                    continue
                relative = artifact_path
            safe_artifacts[str(artifact_id)] = relative.as_posix()
            relative_inputs.append(relative.as_posix())
        if summary_data:
            summary_data["artifacts"] = safe_artifacts
            summary_bytes = json.dumps(summary_data, indent=2, sort_keys=True).encode("utf-8")

        relative_inputs = list(dict.fromkeys(relative_inputs))
        with owner.path_policy.snapshot_read_files(
            output,
            relative_inputs,
            maximum_file_bytes=_MAX_OUTPUT_BYTES,
            maximum_total_bytes=_MAX_OUTPUT_BYTES,
        ) as (_logical_root, snapshot):
            if summary_bytes is not None:
                summary_target = snapshot / "controller_bench_summary.json"
                summary_target.parent.mkdir(parents=True, exist_ok=True)
                summary_target.write_bytes(summary_bytes)
            packet = dict(
                inspect_controller_bench_output(
                    snapshot,
                    query_names=tuple(arguments.get("query_names", []) or ()),
                    max_rows=int(arguments.get("max_rows", 50)),
                    write_packet=False,
                )
            )
            mcp_manifest = snapshot / EXECUTION_MANIFEST_NAME
            if mcp_manifest.is_file():
                try:
                    manifest_data = json.loads(mcp_manifest.read_bytes())
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    manifest_data = {"status": "partial", "artifacts_complete": False}
                if isinstance(manifest_data, dict):
                    manifest_status = str(manifest_data.get("status", "partial")).strip().lower()
                    if manifest_status != "completed" or not bool(manifest_data.get("artifacts_complete", False)):
                        packet["status"] = manifest_status if manifest_status in {"partial", "failed", "cancelled"} else "partial"
            packet["output_dir"] = str(output)
            review = dict(packet.get("review", {}) or {})
            if review.get("db_path"):
                review["db_path"] = str(output / "review" / "run.sqlite")
                packet["review"] = review
            for row in list(packet.get("artifacts", []) or []):
                if not isinstance(row, dict):
                    continue
                path = Path(str(row.get("path", "") or ""))
                if path.is_absolute() and _is_relative_to(path, snapshot):
                    row["path"] = str(output / path.relative_to(snapshot))
            return packet

    return owner._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=_campaign_envelope_status,
        evidence=lambda r: {"complete": r.get("status") == "completed", "empty": False, "truncated": False},
    )


def call_campaign_tool(owner: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Any = None, progress: Any = None) -> dict[str, Any] | None:
    """Dispatch one campaign/Controller Bench tool, or return ``None``."""

    tool_id = contract.tool_id
    if tool_id == "oel.plan_campaign.v1":
        return _plan_campaign(owner, contract, arguments)
    if tool_id == "oel.validate_campaign.v1":
        return _validate_campaign(owner, contract, arguments)
    if tool_id == "oel.run_campaign.v1":
        return _run_campaign(owner, contract, arguments, cancel_event=cancel_event, progress=progress)
    if tool_id == "oel.inspect_campaign.v1":
        return _inspect_campaign(owner, contract, arguments)
    if tool_id == "oel.plan_controller_bench.v1":
        return _plan_controller_bench(owner, contract, arguments)
    if tool_id == "oel.validate_controller_bench.v1":
        return _validate_controller_bench(owner, contract, arguments)
    if tool_id == "oel.run_controller_bench.v1":
        return _run_controller_bench(owner, contract, arguments, cancel_event=cancel_event, progress=progress)
    if tool_id == "oel.inspect_controller_bench.v1":
        return _inspect_controller_bench(owner, contract, arguments)
    return None


CONTRACTS = CAMPAIGN_TOOL_CONTRACTS
dispatch = call_campaign_tool


__all__ = ["CAMPAIGN_TOOL_CONTRACTS", "CONTRACTS", "call_campaign_tool", "dispatch"]
