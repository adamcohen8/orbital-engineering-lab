"""Public MCP adapters for the experimental planetary encounter workflow.

The planetary encounter solver remains in :mod:`sim.pro_trajectory_optimization`.
This module only supplies a bounded, path-authorized MCP boundary around the
versioned problem, solution, and handoff products.  It intentionally does not
implement propagation, targeting, or frame conversion itself.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from typing import Any, Mapping

from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import cancellation_callback, secure_staged_file
from sim.config.scenario.loader import load_simulation_yaml, load_simulation_yaml_bytes
from sim.config.scenario.primitives import _parse_float, _parse_int
from sim.dynamics.planetary.preparation import prepare_environment
from sim.dynamics.planetary.resources import semantic_digest
from sim.dynamics.planetary.runtime import create_runtime
from sim.interchange.planetary_handoff import (
    consumer_initial_conditions,
    verify_consumer_initial_conditions,
    verify_planetary_handoff,
)
from sim.pro_trajectory_optimization.planetary import load_problem
from sim.security import ConfigPathPolicy

PLANETARY_TOOL_IDS = (
    "oel.inspect_planetary_encounter.v1",
    "oel.validate_planetary_encounter.v1",
    "oel.run_planetary_encounter.v1",
    "oel.replay_planetary_encounter.v1",
    "oel.export_planetary_handoff.v1",
    "oel.materialize_planetary_handoff.v1",
    "oel.validate_mars_ascent.v1",
    "oel.run_mars_ascent.v1",
    "oel.replay_mars_ascent.v1",
    "oel.materialize_mars_coast.v1",
    "oel.validate_mars_insertion.v1",
    "oel.run_mars_insertion.v1",
    "oel.replay_mars_insertion.v1",
    "oel.validate_mars_climate.v1",
    "oel.import_mars_climate.v1",
)

MAX_PROBLEM_BYTES = 10_000_000
MAX_SOLUTION_BYTES = 50_000_000
MAX_ENCOUNTER_EVALUATIONS = 2_000
MAX_ENCOUNTER_SNAPSHOT_BYTES = 100_000_000
MAX_ENCOUNTER_SNAPSHOT_FILES = 512
MAX_HANDOFF_DURATION_S = 31_536_000.0
MAX_HANDOFF_DT_S = 86_400.0
MAX_ASCENT_BYTES = 10_000_000
MAX_ASCENT_PROGRAM_ROWS = 10_000
MAX_ASCENT_STAGES = 32
MAX_ASCENT_STEPS = 100_000
MAX_COAST_DURATION_S = 31_536_000.0
MAX_COAST_DT_S = 86_400.0
MAX_CLIMATE_INPUT_BYTES = 16_000_000
MAX_CLIMATE_TOTAL_BYTES = 24_000_000
MAX_CLIMATE_LINES = 200_000
MAX_INSERTION_EVALUATIONS = 1_000
MAX_INSERTION_WORK = 2_000_000
MAX_PRODUCT_BYTES = 100_000_000

_APPROVAL_SCHEMA = object_schema(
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

_PATH = {"type": "string", "minLength": 1, "maxLength": 4096}
_ID = {"type": "string", "minLength": 1, "maxLength": 256}

_INSPECT_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "completed"},
        "schema": {"const": "oel.planetary_encounter_problem.v1"},
        "problem_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "problem_path": {"type": "string"},
        "scenario": {"type": "object"},
        "vehicles": {"type": "array", "items": {"type": "string"}},
        "releases": {"type": "array", "items": {"type": "string"}},
        "encounters": {"type": "array", "items": {"type": "object"}},
        "variables": {"type": "integer", "minimum": 0},
        "max_evaluations": {"type": "integer", "minimum": 1},
        "referenced_files": {"type": "array", "items": {"type": "string"}},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "schema", "problem_sha256", "problem_path", "scenario", "vehicles",
        "releases", "encounters", "variables", "max_evaluations", "referenced_files",
        "hidden_truth_visible", "non_claims",
    ],
    "additionalProperties": True,
}

_VALIDATE_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "validated"},
        "problem_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "scenario": {"type": "object"},
        "encounter_count": {"type": "integer", "minimum": 0},
        "variable_count": {"type": "integer", "minimum": 0},
        "initial_evaluation": {"type": ["object", "null"]},
        "execution_ready": {"type": "boolean"},
        "execution_authorized": {"const": False},
        "hidden_truth_visible": {"const": False},
        "resource_plan": {"type": "object"},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "problem_sha256", "scenario", "encounter_count", "variable_count",
        "initial_evaluation", "execution_ready", "execution_authorized",
        "hidden_truth_visible", "resource_plan", "non_claims",
    ],
    "additionalProperties": True,
}

_RUN_RESULT = {
    "type": "object",
    "properties": {
        "status": {"enum": ["completed", "partial"]},
        "problem_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "solution_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "solution_path": {"type": "string"},
        "converged": {"type": "boolean"},
        "encounter_count": {"type": "integer", "minimum": 0},
        "design_evaluations": {"type": "integer", "minimum": 0},
        "authoritative_replay_required": {"const": True},
        "execution_authorized_outputs": {"const": False},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "problem_sha256", "solution_sha256", "solution_path", "converged",
        "encounter_count", "design_evaluations", "authoritative_replay_required",
        "execution_authorized_outputs", "hidden_truth_visible", "non_claims",
    ],
    "additionalProperties": True,
}

_REPLAY_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "verified"},
        "problem_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "solution_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "solution_path": {"type": "string"},
        "converged": {"type": "boolean"},
        "encounter_count": {"type": "integer", "minimum": 0},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "problem_sha256", "solution_sha256", "solution_path", "converged",
        "encounter_count", "hidden_truth_visible", "non_claims",
    ],
    "additionalProperties": True,
}

_HANDOFF_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "completed"},
        "problem_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "solution_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "output_path": {"type": "string"},
        "product_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "event": {"type": "string"},
        "vehicle": {"type": "string"},
        "handoff": {"type": "object"},
        "consumer": {"type": "object"},
        "verification": {"type": "object"},
        "earth_axes": {"type": ["string", "null"]},
        "hidden_truth_visible": {"const": False},
        "execution_authorized_outputs": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "problem_sha256", "solution_sha256", "output_path", "product_sha256", "event", "vehicle", "handoff", "consumer",
        "verification", "earth_axes", "hidden_truth_visible", "execution_authorized_outputs",
        "non_claims",
    ],
    "additionalProperties": True,
}

_MATERIALIZE_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "completed"},
        "problem_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "solution_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "output_path": {"type": "string"},
        "scenario_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "scenario": {"type": "object"},
        "event": {"type": "string"},
        "handoff_digests": {"type": "object"},
        "hidden_truth_visible": {"const": False},
        "execution_authorized_outputs": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "problem_sha256", "solution_sha256", "output_path", "scenario_sha256", "scenario", "event", "handoff_digests",
        "hidden_truth_visible", "execution_authorized_outputs", "non_claims",
    ],
    "additionalProperties": True,
}

_ASCENT_VALIDATE_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "validated"},
        "schema": {"const": "oel.mars_ascent.v1"},
        "input_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "initial_jd_utc": {"type": "number"},
        "cutoff_s": {"type": "number", "exclusiveMinimum": 0.0},
        "dt_s": {"type": "number", "exclusiveMinimum": 0.0},
        "integration_steps": {"type": "integer", "minimum": 1},
        "program_rows": {"type": "integer", "minimum": 2},
        "stage_count": {"type": "integer", "minimum": 1},
        "execution_ready": {"type": "boolean"},
        "execution_authorized": {"const": False},
        "hidden_truth_visible": {"const": False},
        "resource_plan": {"type": "object"},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "schema", "input_sha256", "initial_jd_utc", "cutoff_s", "dt_s",
        "integration_steps", "program_rows", "stage_count", "execution_ready",
        "execution_authorized", "hidden_truth_visible", "resource_plan", "non_claims",
    ],
    "additionalProperties": True,
}

_ASCENT_RUN_RESULT = {
    "type": "object",
    "properties": {
        "status": {"enum": ["completed", "partial"]},
        "schema": {"const": "oel.mars_ascent_result.v1"},
        "input_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "result_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "output_path": {"type": "string"},
        "reason": {"type": "string"},
        "elapsed_tai_s": {"type": "number"},
        "altitude_km": {"type": "number"},
        "mass_kg": {"type": "number"},
        "energy_target_met": {"type": ["boolean", "null"]},
        "sample_count": {"type": "integer", "minimum": 0},
        "execution_authorized_outputs": {"const": False},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "schema", "input_sha256", "result_sha256", "output_path", "reason",
        "elapsed_tai_s", "altitude_km", "mass_kg", "energy_target_met", "sample_count",
        "execution_authorized_outputs", "hidden_truth_visible", "non_claims",
    ],
    "additionalProperties": True,
}

_ASCENT_REPLAY_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "verified"},
        "schema": {"const": "oel.mars_ascent_result.v1"},
        "input_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "result_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "result_path": {"type": "string"},
        "reason": {"type": "string"},
        "elapsed_tai_s": {"type": "number"},
        "energy_target_met": {"type": ["boolean", "null"]},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "schema", "input_sha256", "result_sha256", "result_path", "reason",
        "elapsed_tai_s", "energy_target_met", "hidden_truth_visible", "non_claims",
    ],
    "additionalProperties": True,
}

_COAST_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "completed"},
        "schema": {"const": "oel.scenario.v1"},
        "output_path": {"type": "string"},
        "scenario_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "input_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "ascent_result_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "duration_s": {"type": "number", "exclusiveMinimum": 0.0},
        "dt_s": {"type": "number", "exclusiveMinimum": 0.0},
        "hidden_truth_visible": {"const": False},
        "execution_authorized_outputs": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "schema", "output_path", "scenario_sha256", "input_sha256", "ascent_result_sha256",
        "duration_s", "dt_s", "hidden_truth_visible", "execution_authorized_outputs", "non_claims",
    ],
    "additionalProperties": True,
}

_INSERTION_VALIDATE_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "validated"},
        "schema": {"const": "oel.mars_insertion_design.v1"},
        "design_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "ascent_input_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "ascent_path": {"type": "string"},
        "variable_groups": {"type": "array", "minItems": 2, "maxItems": 2},
        "max_evaluations": {"type": "integer", "minimum": 1, "maximum": MAX_INSERTION_EVALUATIONS},
        "estimated_work": {"type": "integer", "minimum": 1, "maximum": MAX_INSERTION_WORK},
        "execution_ready": {"type": "boolean"},
        "execution_authorized": {"const": False},
        "hidden_truth_visible": {"const": False},
        "resource_plan": {"type": "object"},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "schema", "design_sha256", "ascent_input_sha256", "ascent_path", "variable_groups", "max_evaluations",
        "estimated_work", "execution_ready", "execution_authorized", "hidden_truth_visible",
        "resource_plan", "non_claims",
    ],
    "additionalProperties": True,
}

_INSERTION_RUN_RESULT = {
    "type": "object",
    "properties": {
        "status": {"enum": ["completed", "partial"]},
        "design_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "ascent_input_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "output_path": {"type": "string"},
        "output_sha256": {"type": ["string", "null"], "pattern": "^[a-f0-9]{64}$"},
        "output_written": {"type": "boolean"},
        "converged": {"type": "boolean"},
        "periapsis_error_km": {"type": "number"},
        "radial_speed_error_km_s": {"type": "number"},
        "cutoff_reason": {"type": "string"},
        "hidden_truth_visible": {"const": False},
        "execution_authorized_outputs": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "design_sha256", "ascent_input_sha256", "output_path", "output_sha256", "output_written", "converged",
        "periapsis_error_km", "radial_speed_error_km_s", "cutoff_reason", "hidden_truth_visible",
        "execution_authorized_outputs", "non_claims",
    ],
    "additionalProperties": True,
}

_INSERTION_REPLAY_RESULT = {
    "type": "object",
    "properties": {
        "status": {"const": "verified"},
        "schema": {"const": "oel.mars_ascent_result.v1"},
        "design_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "ascent_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "result_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "optimizer_replay": {"const": False},
        "reason": {"type": "string"},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "schema", "design_sha256", "ascent_sha256", "result_sha256", "optimizer_replay",
        "reason", "hidden_truth_visible", "non_claims",
    ],
    "additionalProperties": True,
}

_CLIMATE_RESULT = {
    "type": "object",
    "properties": {
        "status": {"enum": ["validated", "completed"]},
        "schema": {"const": "oel.mars_climate_column.v1"},
        "thermodynamics_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "winds_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
        "output_path": {"type": ["string", "null"]},
        "output_sha256": {"type": ["string", "null"], "pattern": "^[a-f0-9]{64}$"},
        "row_count": {"type": "integer", "minimum": 2},
        "conditions": {"type": "object"},
        "altitude_domain_km": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}},
        "execution_authorized_outputs": {"const": False},
        "hidden_truth_visible": {"const": False},
        "non_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "status", "schema", "thermodynamics_sha256", "winds_sha256", "output_path", "output_sha256", "row_count",
        "conditions", "altitude_domain_km", "execution_authorized_outputs", "hidden_truth_visible", "non_claims",
    ],
    "additionalProperties": True,
}


def _input(properties: dict[str, Any], *, required: tuple[str, ...]) -> dict[str, Any]:
    return object_schema(handling_properties(properties), required=required + ("handling",))


def _tool(
    tool_id: str,
    title: str,
    description: str,
    risk_class: str,
    writes: bool,
    executes: bool,
    properties: dict[str, Any],
    required: tuple[str, ...],
    result_schema: dict[str, Any],
    *,
    oel_api: str | None = None,
    data_classes: tuple[str, ...] = ("planetary_encounter_problem", "planetary_handoff"),
    limits: dict[str, Any] | None = None,
) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class=risk_class,
        oel_api=oel_api or "sim.pro_trajectory_optimization.encounter_cli; sim.interchange.planetary_handoff",
        maturity="experimental",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=data_classes,
        writes=writes,
        executes=executes,
        input_schema=_input(properties, required=required),
        result_schema=result_schema,
        limits={
            "max_problem_bytes": MAX_PROBLEM_BYTES,
            "max_solution_bytes": MAX_SOLUTION_BYTES,
            "max_evaluations": MAX_ENCOUNTER_EVALUATIONS,
            "max_snapshot_bytes": MAX_ENCOUNTER_SNAPSHOT_BYTES,
            "max_snapshot_files": MAX_ENCOUNTER_SNAPSHOT_FILES,
            "local_only": True,
            "hidden_truth_access": False,
            "operator_approval_required": bool(writes or executes),
            **(limits or {}),
        },
    )


PLANETARY_TOOL_CONTRACTS = (
    _tool(
        PLANETARY_TOOL_IDS[0],
        "Inspect a planetary encounter problem",
        "Inspect the bounded public schema, vehicle releases, encounter constraints, and referenced resources without propagating.",
        "R0_read", False, False,
        {"problem_path": _PATH}, ("problem_path",), _INSPECT_RESULT,
    ),
    _tool(
        PLANETARY_TOOL_IDS[1],
        "Validate a planetary encounter problem",
        "Structurally validate an experimental planetary encounter problem and prepare its bounded owner inputs without propagating.",
        "R0_read", False, False,
        {"problem_path": _PATH}, ("problem_path",), _VALIDATE_RESULT,
    ),
    _tool(
        PLANETARY_TOOL_IDS[2],
        "Solve a planetary encounter problem",
        "Run the bounded deterministic planetary ONP encounter solver and write a replayable solution packet.",
        "R2_execute", True, True,
        {"problem_path": _PATH, "output_path": _PATH, "approval": _APPROVAL_SCHEMA},
        ("problem_path", "output_path", "approval"), _RUN_RESULT,
    ),
    _tool(
        PLANETARY_TOOL_IDS[3],
        "Replay a planetary encounter solution",
        "Repropagate a retained planetary encounter solution and verify its exact content identity.",
        "R2_execute", False, True,
        {
            "problem_path": _PATH,
            "solution_path": _PATH,
            "approval": _APPROVAL_SCHEMA,
        }, ("problem_path", "solution_path", "approval"), _REPLAY_RESULT,
    ),
    _tool(
        PLANETARY_TOOL_IDS[4],
        "Export a verified planetary handoff",
        "Export one exact, content-bound spacecraft state at a solved encounter and verify an optional consumer scenario.",
        "R2_execute", True, True,
        {
            "problem_path": _PATH,
            "solution_path": _PATH,
            "event": _ID,
            "vehicle": _ID,
            "output_path": _PATH,
            "earth_axes": {"type": ["string", "null"], "enum": ["GCRF", "EME2000", None]},
            "consumer_config": {"type": ["string", "null"], "maxLength": 4096},
            "approval": _APPROVAL_SCHEMA,
        },
        ("problem_path", "solution_path", "event", "vehicle", "output_path", "approval"), _HANDOFF_RESULT,
    ),
    _tool(
        PLANETARY_TOOL_IDS[5],
        "Materialize a verified planetary handoff scenario",
        "Build a new passive receiving scenario from every participating handoff at one solved encounter and verify its initial states.",
        "R2_execute", True, True,
        {
            "problem_path": _PATH,
            "solution_path": _PATH,
            "event": _ID,
            "output_path": _PATH,
            "duration_s": {"type": "number", "exclusiveMinimum": 0.0, "maximum": MAX_HANDOFF_DURATION_S},
            "dt_s": {"type": "number", "exclusiveMinimum": 0.0, "maximum": MAX_HANDOFF_DT_S},
            "earth_axes": {"type": ["string", "null"], "enum": ["GCRF", "EME2000", None]},
            "rotation_path": {"type": ["string", "null"], "maxLength": 4096},
            "approval": _APPROVAL_SCHEMA,
        },
        ("problem_path", "solution_path", "event", "output_path", "duration_s", "dt_s", "approval"),
        _MATERIALIZE_RESULT,
    ),
    _tool(
        PLANETARY_TOOL_IDS[6],
        "Validate a Mars ascent problem",
        "Validate one bounded Mars staged-ascent problem and its nested rotation and atmosphere resources without flying it.",
        "R0_read", False, False,
        {"problem_path": _PATH}, ("problem_path",), _ASCENT_VALIDATE_RESULT,
        oel_api="sim.rocket.mars_ascent.MarsAscentProblem",
        data_classes=("mars_ascent_problem", "planetary_resource"),
        limits={
            "max_ascent_bytes": MAX_ASCENT_BYTES,
            "max_program_rows": MAX_ASCENT_PROGRAM_ROWS,
            "max_integration_steps": MAX_ASCENT_STEPS,
        },
    ),
    _tool(
        PLANETARY_TOOL_IDS[7],
        "Run a Mars ascent",
        "Run the bounded deterministic Mars staged-ascent engine and write its complete replayable result packet.",
        "R2_execute", True, True,
        {"problem_path": _PATH, "output_path": _PATH, "approval": _APPROVAL_SCHEMA},
        ("problem_path", "output_path", "approval"), _ASCENT_RUN_RESULT,
        oel_api="sim.rocket.mars_ascent.MarsAscentProblem.run",
        data_classes=("mars_ascent_problem", "mars_ascent_result", "planetary_resource"),
        limits={
            "max_ascent_bytes": MAX_ASCENT_BYTES,
            "max_program_rows": MAX_ASCENT_PROGRAM_ROWS,
            "max_integration_steps": MAX_ASCENT_STEPS,
            "max_product_bytes": MAX_PRODUCT_BYTES,
        },
    ),
    _tool(
        PLANETARY_TOOL_IDS[8],
        "Replay a Mars ascent result",
        "Re-run the retained Mars ascent with its nested resources and verify exact result identity.",
        "R2_execute", False, True,
        {
            "problem_path": _PATH,
            "result_path": _PATH,
            "approval": _APPROVAL_SCHEMA,
        }, ("problem_path", "result_path", "approval"), _ASCENT_REPLAY_RESULT,
        oel_api="sim.rocket.mars_ascent.MarsAscentProblem.run",
        data_classes=("mars_ascent_problem", "mars_ascent_result", "planetary_resource"),
        limits={
            "max_ascent_bytes": MAX_ASCENT_BYTES,
            "max_result_bytes": MAX_SOLUTION_BYTES,
            "max_integration_steps": MAX_ASCENT_STEPS,
        },
    ),
    _tool(
        PLANETARY_TOOL_IDS[9],
        "Materialize a Mars ascent coast",
        "Re-verify a Mars ascent cutoff and write a passive, validated Mars coast scenario from the exact cutoff state.",
        "R2_execute", True, True,
        {
            "problem_path": _PATH,
            "result_path": _PATH,
            "output_path": _PATH,
            "duration_s": {"type": "number", "exclusiveMinimum": 0.0, "maximum": MAX_COAST_DURATION_S},
            "dt_s": {"type": "number", "exclusiveMinimum": 0.0, "maximum": MAX_COAST_DT_S},
            "approval": _APPROVAL_SCHEMA,
        },
        ("problem_path", "result_path", "output_path", "duration_s", "dt_s", "approval"), _COAST_RESULT,
        oel_api="sim.rocket.mars_ascent.MarsAscentProblem.coast_scenario",
        data_classes=("mars_ascent_problem", "mars_ascent_result", "scenario_config"),
        limits={
            "max_ascent_bytes": MAX_ASCENT_BYTES,
            "max_result_bytes": MAX_SOLUTION_BYTES,
            "max_integration_steps": MAX_ASCENT_STEPS,
            "max_coast_duration_s": MAX_COAST_DURATION_S,
            "max_coast_steps": MAX_ASCENT_STEPS,
            "max_product_bytes": MAX_PRODUCT_BYTES,
        },
    ),
    _tool(
        PLANETARY_TOOL_IDS[10],
        "Validate a Mars insertion design",
        "Validate two bounded pitch-variable groups against a Mars ascent and its target cutoff conditions without optimizing.",
        "R0_read", False, False,
        {"design_path": _PATH}, ("design_path",), _INSERTION_VALIDATE_RESULT,
        oel_api="sim.pro_trajectory_optimization.mars_insertion.fit_insertion",
        data_classes=("mars_insertion_design", "mars_ascent_problem", "planetary_resource"),
        limits={
            "max_design_bytes": MAX_PROBLEM_BYTES,
            "max_ascent_bytes": MAX_ASCENT_BYTES,
            "max_evaluations": MAX_INSERTION_EVALUATIONS,
            "max_estimated_work": MAX_INSERTION_WORK,
        },
    ),
    _tool(
        PLANETARY_TOOL_IDS[11],
        "Run a Mars insertion design",
        "Run the bounded Mars pitch-variable insertion fitter and write a standalone pinned ascent input when it converges.",
        "R2_execute", True, True,
        {"design_path": _PATH, "output_path": _PATH, "approval": _APPROVAL_SCHEMA},
        ("design_path", "output_path", "approval"), _INSERTION_RUN_RESULT,
        oel_api="sim.pro_trajectory_optimization.mars_insertion.fit_insertion",
        data_classes=("mars_insertion_design", "mars_ascent_problem", "mars_ascent_result", "planetary_resource"),
        limits={
            "max_design_bytes": MAX_PROBLEM_BYTES,
            "max_ascent_bytes": MAX_ASCENT_BYTES,
            "max_evaluations": MAX_INSERTION_EVALUATIONS,
            "max_estimated_work": MAX_INSERTION_WORK,
            "max_product_bytes": MAX_PRODUCT_BYTES,
        },
    ),
    _tool(
        PLANETARY_TOOL_IDS[12],
        "Replay a Mars insertion ascent",
        "Verify a generated Mars insertion ascent by re-running the pinned ascent input; the legacy fitter does not retain an optimizer trace.",
        "R2_execute", False, True,
        {
            "design_path": _PATH,
            "ascent_path": _PATH,
            "approval": _APPROVAL_SCHEMA,
        }, ("design_path", "ascent_path", "approval"), _INSERTION_REPLAY_RESULT,
        oel_api="sim.rocket.mars_ascent.MarsAscentProblem.run",
        data_classes=("mars_insertion_design", "mars_ascent_problem", "planetary_resource"),
        limits={
            "max_design_bytes": MAX_PROBLEM_BYTES,
            "max_ascent_bytes": MAX_ASCENT_BYTES,
            "max_integration_steps": MAX_ASCENT_STEPS,
        },
    ),
    _tool(
        PLANETARY_TOOL_IDS[13],
        "Validate Mars climate columns",
        "Parse and validate two bounded Mars Climate Database v6.2 ASCII columns without publishing a product.",
        "R0_read", False, False,
        {"thermodynamics_path": _PATH, "winds_path": _PATH},
        ("thermodynamics_path", "winds_path"), _CLIMATE_RESULT,
        oel_api="sim.rocket.mars_climate.import_column",
        data_classes=("mars_climate_ascii", "mars_climate_column"),
        limits={
            "max_input_bytes_each": MAX_CLIMATE_INPUT_BYTES,
            "max_input_bytes_total": MAX_CLIMATE_TOTAL_BYTES,
            "max_input_lines": MAX_CLIMATE_LINES,
        },
    ),
    _tool(
        PLANETARY_TOOL_IDS[14],
        "Import Mars climate columns",
        "Parse two bounded Mars Climate Database v6.2 ASCII columns and publish a content-bound OEL atmosphere column.",
        "R1_write", True, False,
        {
            "thermodynamics_path": _PATH,
            "winds_path": _PATH,
            "output_path": _PATH,
            "approval": _APPROVAL_SCHEMA,
        },
        ("thermodynamics_path", "winds_path", "output_path", "approval"), _CLIMATE_RESULT,
        oel_api="sim.rocket.mars_climate.import_column",
        data_classes=("mars_climate_ascii", "mars_climate_column"),
        limits={
            "max_input_bytes_each": MAX_CLIMATE_INPUT_BYTES,
            "max_input_bytes_total": MAX_CLIMATE_TOTAL_BYTES,
            "max_input_lines": MAX_CLIMATE_LINES,
            "max_product_bytes": MAX_PRODUCT_BYTES,
        },
    ),
)

# Integration aliases match the optional-family convention used by the other
# MCP adapters.  The public registry can append ``CONTRACTS`` without knowing
# this module's internal name, and the handler can call ``dispatch`` without
# taking a dependency on the implementation details above.
CONTRACTS = PLANETARY_TOOL_CONTRACTS


def _reject_nonfinite(value: Any) -> Any:
    raise ValueError(f"Nonfinite planetary JSON value: {value}")


def _parse_json_payload(payload: bytes) -> dict[str, Any]:
    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"Duplicate planetary JSON key: {key}")
            result[key] = item
        return result

    document = json.loads(payload, parse_constant=_reject_nonfinite, object_pairs_hook=unique_pairs)
    if not isinstance(document, dict):
        raise ValueError("Planetary MCP inputs must be JSON objects.")
    json.dumps(document, allow_nan=False)
    return document


def _read_json_with_payload(
    handler: Any, value: str | Path, *, maximum: int
) -> tuple[Path, dict[str, Any], str, bytes]:
    path, payload = handler.path_policy.read_authorized_bytes(value, maximum=maximum)
    return path, _parse_json_payload(payload), hashlib.sha256(payload).hexdigest(), payload


def _read_json(handler: Any, value: str | Path, *, maximum: int) -> tuple[Path, dict[str, Any], str]:
    path, document, digest, _payload = _read_json_with_payload(handler, value, maximum=maximum)
    return path, document, digest


def _resource_policy(handler: Any, source: Path) -> ConfigPathPolicy:
    return ConfigPathPolicy.default(
        config_path=source,
        workspace_root=Path(__file__).resolve().parents[2],
        read_roots=handler.path_policy.read_roots,
        write_roots=handler.path_policy.write_roots,
        allow_external_config_paths=False,
        allow_external_ai_prompt_files=False,
        require_secure_reads=True,
    )


def _authorize_problem_references(handler: Any, source: Path, document: Mapping[str, Any]) -> None:
    """Run scenario path validation under the MCP's narrower read roots."""

    if document.get("schema") != "oel.planetary_encounter_problem.v1":
        raise ValueError("Expected oel.planetary_encounter_problem.v1")
    scenario = document.get("scenario")
    if not isinstance(scenario, dict):
        raise ValueError("Planetary encounter problem requires a scenario object.")
    # Reuse the scenario path owner without parsing the complete scenario.  A
    # planetary encounter may intentionally leave a vehicle state unspecified
    # when a staged Mars-ascent release supplies that state later.
    from sim.config.scenario.paths import _validate_config_read_paths

    _validate_config_read_paths(copy.deepcopy(scenario), _resource_policy(handler, source))
    releases = document.get("releases", {})
    if not isinstance(releases, dict):
        return
    for _object_id, release in releases.items():
        if isinstance(release, dict) and release.get("mars_ascent_path"):
            ascent_path = handler.path_policy.resolve_read(
                source.parent / str(release["mars_ascent_path"]), kind="file"
            )
            _, ascent, _digest, _payload = _read_json_with_payload(
                handler, ascent_path, maximum=MAX_ASCENT_BYTES
            )
            _bound_ascent_document(ascent)
            for section_name in ("rotation", "atmosphere"):
                section = ascent.get(section_name)
                if not isinstance(section, dict):
                    raise ValueError(f"Mars ascent requires a {section_name} object.")
                raw_path = section.get("data_path")
                expected = section.get("sha256")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    raise ValueError(f"Mars ascent {section_name}.data_path must be a non-empty path.")
                nested = handler.path_policy.resolve_read(ascent_path.parent / raw_path, kind="file")
                _nested_path, nested_payload = handler.path_policy.read_authorized_bytes(
                    nested, maximum=MAX_ASCENT_BYTES
                )
                if expected is not None and (
                    not isinstance(expected, str)
                    or len(expected) != 64
                    or hashlib.sha256(nested_payload).hexdigest() != expected
                ):
                    raise ValueError(f"Mars ascent {section_name} resource SHA-256 mismatch.")


def _snapshot_encounter_problem(
    handler: Any,
    source: Path,
    document: Mapping[str, Any],
    source_payload: bytes,
) -> tuple[Path, tempfile.TemporaryDirectory[str], dict[str, str]]:
    """Seal an encounter and every path-only owner input before evaluation.

    ``load_problem`` and the native encounter owner intentionally take
    pathnames.  A prior authorization check alone would leave a replacement
    race between checking a user file and the owner's later ``read_json`` or
    ``MarsAscentProblem`` call.  This snapshot keeps the owner API intact while
    binding the complete call to descriptor-read bytes.  The temporary
    directory is attached to the returned problem by ``_load_problem`` so it
    lives through solve/replay/handoff operations.
    """

    temporary = tempfile.TemporaryDirectory(prefix="oel-mcp-encounter-")
    root = Path(temporary.name)
    safe_document = copy.deepcopy(document)
    cache: dict[Path, Path] = {}
    path_map: dict[str, str] = {}
    resource_index = 0
    snapshot_bytes = 0
    snapshot_files = 0

    def write_snapshot(target: Path, payload: bytes) -> Path:
        nonlocal snapshot_bytes, snapshot_files
        snapshot_files += 1
        snapshot_bytes += len(payload)
        if snapshot_files > MAX_ENCOUNTER_SNAPSHOT_FILES:
            raise ValueError(
                f"Planetary encounter references exceed the MCP bound of {MAX_ENCOUNTER_SNAPSHOT_FILES} files."
            )
        if snapshot_bytes > MAX_ENCOUNTER_SNAPSHOT_BYTES:
            raise ValueError(
                "Planetary encounter sealed resources exceed the MCP aggregate byte budget."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        target.chmod(0o600)
        return target

    def copy_resource(logical: Path, *, label: str) -> Path:
        nonlocal resource_index
        logical = Path(logical).resolve()
        if logical in cache:
            return cache[logical]
        _, payload = handler.path_policy.read_authorized_bytes(logical, maximum=MAX_PROBLEM_BYTES)
        target = root / "resources" / f"{resource_index:04d}_{logical.name}"
        resource_index += 1
        cache[logical] = write_snapshot(target, payload)
        path_map[str(cache[logical])] = str(logical)
        path_map[str(cache[logical].resolve())] = str(logical)
        return cache[logical]

    policy = _resource_policy(handler, source)
    from sim.config.scenario.paths import _config_input_base_dir

    scenario_base = _config_input_base_dir(policy)
    path_keys = {
        "data_path", "coeff_path", "label_path", "eop_path", "profile_path",
        "area_profile_path", "attitude_area_profile_path", "source_path",
    }

    def rewrite_scenario_paths(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in list(value.items()):
                if key in path_keys and isinstance(item, str) and item.strip():
                    logical = policy.resolve_input_file(
                        item,
                        purpose=f"{path}.{key}",
                        base_dir=scenario_base,
                        must_exist=True,
                    )
                    authorized = handler.path_policy.resolve_read(logical, kind="file")
                    value[key] = str(copy_resource(authorized, label=f"{path}.{key}"))
                else:
                    rewrite_scenario_paths(item, f"{path}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                rewrite_scenario_paths(item, f"{path}[{index}]")

    rewrite_scenario_paths(safe_document.get("scenario", {}), "scenario")
    releases = safe_document.get("releases", {})
    if isinstance(releases, dict):
        for object_id, release in releases.items():
            if not isinstance(release, dict) or not release.get("mars_ascent_path"):
                continue
            raw_ascent = release["mars_ascent_path"]
            ascent_logical = handler.path_policy.resolve_read(source.parent / str(raw_ascent), kind="file")
            ascent_path, ascent_document, _ascent_digest, _ascent_payload = _read_json_with_payload(
                handler, ascent_logical, maximum=MAX_ASCENT_BYTES
            )
            _bound_ascent_document(ascent_document)
            ascent_target = root / "ascent" / str(object_id) / ascent_path.name
            ascent_target.parent.mkdir(parents=True, exist_ok=True)
            safe_ascent_document = copy.deepcopy(ascent_document)
            for section_name in ("rotation", "atmosphere"):
                section = safe_ascent_document.get(section_name)
                if not isinstance(section, dict):
                    raise ValueError(f"Mars ascent requires a {section_name} object.")
                raw_nested = section.get("data_path")
                if not isinstance(raw_nested, str) or not raw_nested.strip():
                    raise ValueError(f"Mars ascent {section_name}.data_path must be a non-empty path.")
                nested = handler.path_policy.resolve_read(ascent_path.parent / raw_nested, kind="file")
                _, nested_payload = handler.path_policy.read_authorized_bytes(
                    nested, maximum=MAX_ASCENT_BYTES
                )
                safe_relative = Path("__mcp_resources__") / section_name / nested.name
                nested_target = (ascent_target.parent / safe_relative).resolve()
                nested_target.relative_to(ascent_target.parent.resolve())
                section["data_path"] = safe_relative.as_posix()
                write_snapshot(nested_target, nested_payload)
                path_map[str(nested_target)] = str(nested)
                path_map[str(nested_target.resolve())] = str(nested)
            safe_ascent_payload = (
                json.dumps(safe_ascent_document, sort_keys=True, allow_nan=False) + "\n"
            ).encode("utf-8")
            write_snapshot(ascent_target, safe_ascent_payload)
            path_map[str(ascent_target)] = str(ascent_path)
            path_map[str(ascent_target.resolve())] = str(ascent_path)
            release["mars_ascent_path"] = str(ascent_target)

    problem_target = root / "problem.json"
    write_snapshot(
        problem_target,
        (json.dumps(safe_document, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
    )
    if not source_payload:
        raise ValueError("Encounter source cannot be empty.")
    return problem_target, temporary, path_map


def _restore_snapshot_paths(value: Any, path_map: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return path_map.get(value, value)
    if isinstance(value, dict):
        return {key: _restore_snapshot_paths(item, path_map) for key, item in value.items()}
    if isinstance(value, list):
        return [_restore_snapshot_paths(item, path_map) for item in value]
    if isinstance(value, tuple):
        return tuple(_restore_snapshot_paths(item, path_map) for item in value)
    return value


def _canonical_environment_digest(environment: Any, path_map: Mapping[str, str]) -> str:
    """Recompute the owner digest with original logical resource names.

    Resource bytes and model metadata come from the sealed snapshot; only
    path spellings differ.  Keeping the public path-bound digest stable makes
    solve/replay packets comparable without reopening the user's files.
    """

    raw = {
        "constants_manifest_sha256": environment.constants_receipts[0].sha256,
        "body": asdict(environment.body),
        "gravity": environment.gravity.metadata(),
        "gravity_frame": environment.gravity_frame.metadata(),
        "atmosphere": environment.atmosphere.metadata(),
        "atmosphere_frame": environment.atmosphere_frame.metadata(),
        "selections": environment.selections,
        "ephemeris": None if environment.ephemeris is None else environment.ephemeris.receipt.sha256,
        "initial_jd_utc": environment.initial_jd_utc,
        "duration_s": environment.duration_s,
    }
    if environment.additional_gravity is not None:
        raw["additional_gravity"] = environment.additional_gravity.metadata()
    return semantic_digest(_restore_snapshot_paths(raw, path_map))


def _canonicalize_encounter_result(problem: Any, value: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(value))
    environment_sha = getattr(problem, "_mcp_canonical_environment_sha256", None)
    if environment_sha:
        result["environment_sha256"] = environment_sha
        for event in result.get("encounters", []) or []:
            for packet in (event.get("handoffs", {}) or {}).values():
                if not isinstance(packet, dict):
                    continue
                packet["environment_sha256"] = environment_sha
                packet.pop("sha256", None)
                packet["sha256"] = semantic_digest(packet)
    return result


def _bind_encounter_result_canonicalization(problem: Any) -> None:
    native_evaluate = problem.evaluate

    def evaluate(values: Any) -> dict[str, Any]:
        return _canonicalize_encounter_result(problem, native_evaluate(values))

    problem.evaluate = evaluate


def _load_problem_snapshot(
    handler: Any,
    source: Path,
    document: Mapping[str, Any],
    raw_digest: str,
    source_payload: bytes,
):
    # Reject the solver budget before loading any embedded ascent/resource
    # owner.  ``load_problem`` eagerly prepares those inputs, so this guard
    # keeps an over-budget request from reaching even that preparation path.
    budget = _parse_int(document.get("max_evaluations", 500), "max_evaluations")
    if not 1 <= budget <= MAX_ENCOUNTER_EVALUATIONS:
        raise ValueError(
            f"max_evaluations exceeds the public MCP bound of {MAX_ENCOUNTER_EVALUATIONS}."
        )
    # ``load_problem`` reopens both the encounter JSON and every embedded
    # Mars-ascent/resource pathname.  Evaluate only a descriptor-bound
    # snapshot so the MCP authorization covers the full owner call.
    snapshot_source, snapshot_lifetime, path_map = _snapshot_encounter_problem(
        handler, source, document, source_payload
    )
    problem = load_problem(snapshot_source)
    problem._mcp_snapshot_lifetime = snapshot_lifetime
    problem._mcp_snapshot_path_map = path_map
    problem._mcp_source_size_bytes = len(source_payload)
    problem._mcp_snapshot_bytes = sum(
        path.stat().st_size for path in Path(snapshot_source).parent.rglob("*") if path.is_file()
    )
    problem.source_digest = semantic_digest(document)
    if raw_digest != hashlib.sha256(source_payload).hexdigest():
        raise ValueError("Planetary problem changed while it was being loaded.")
    if problem.budget != budget:
        raise ValueError("Planetary encounter budget changed while it was being loaded.")
    if not math.isfinite(problem.duration) or problem.duration <= 0:
        raise ValueError("Planetary encounter duration must be finite and positive.")
    # Prepare once from the sealed owner inputs, then canonicalize only the
    # digest's path spellings back to the authorized logical source names.
    sealed_cfg = problem._config(problem.data["scenario"])
    sealed_environment = prepare_environment(sealed_cfg)
    problem._mcp_canonical_environment_sha256 = _canonical_environment_digest(
        sealed_environment, path_map
    )
    _bind_encounter_result_canonicalization(problem)
    return source, document, raw_digest, problem


def _load_problem(handler: Any, value: str | Path):
    source, document, raw_digest, source_payload = _read_json_with_payload(
        handler, value, maximum=MAX_PROBLEM_BYTES
    )
    return _load_problem_snapshot(handler, source, document, raw_digest, source_payload)


def _load_solution(handler: Any, value: str | Path) -> tuple[Path, dict[str, Any], str]:
    path, document, _ = _read_json(handler, value, maximum=MAX_SOLUTION_BYTES)
    if document.get("schema") not in (None, "oel.planetary_encounter_solution.v1"):
        raise ValueError("Expected oel.planetary_encounter_solution.v1 solution packet.")
    solution = document.get("solution")
    if not isinstance(solution, dict):
        raise ValueError("Planetary solution packet requires a solution object.")
    expected = document.get("sha256")
    actual = semantic_digest(solution)
    if expected != actual:
        raise ValueError("Planetary encounter solution digest mismatch.")
    return path, document, actual


def _verify_solution(problem: Any, packet: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    solution = packet["solution"]
    if packet.get("problem_sha256") not in (None, problem.source_digest):
        raise ValueError("Planetary solution belongs to a different problem.")
    decisions = solution.get("decisions")
    if not isinstance(decisions, list):
        raise ValueError("Planetary solution does not contain decision values.")
    fresh = problem.evaluate(decisions)
    if fresh != solution:
        raise ValueError("Planetary solution differs from fresh planetary ONP propagation.")
    return fresh, semantic_digest(fresh)


def _resource_plan(problem: Any) -> dict[str, Any]:
    return {
        "action": "proceed" if problem.budget <= MAX_ENCOUNTER_EVALUATIONS else "refuse",
        "problem_bytes": int(getattr(problem, "_mcp_source_size_bytes", problem.path.stat().st_size)),
        "snapshot_bytes": int(getattr(problem, "_mcp_snapshot_bytes", problem.path.stat().st_size)),
        "max_evaluations": int(problem.budget),
        "encounter_count": len(problem.encounters),
        "vehicle_count": len(problem.releases),
        "duration_s": float(problem.duration),
        "execution_authorized": False,
    }


def _structural_encounter_result(
    document: Mapping[str, Any],
    *,
    problem_bytes: int,
    budget: int,
    embedded_ascent_count: int,
) -> dict[str, Any]:
    scenario = document["scenario"]
    simulator = scenario["simulator"]
    duration = _parse_float(simulator.get("duration_s"), "duration_s")
    if duration <= 0:
        raise ValueError("Planetary encounter duration must be finite and positive.")
    releases = document["releases"]
    encounters = document["encounters"]
    variables = document.get("variables", [])
    if not isinstance(releases, dict) or not isinstance(encounters, list) or not encounters:
        raise ValueError("Planetary encounter requires releases and at least one encounter.")
    if not isinstance(variables, list):
        raise ValueError("Planetary encounter variables must be a list.")
    return {
        "status": "validated",
        "problem_sha256": semantic_digest(document),
        "scenario": {
            "central_body": simulator.get("central_body", ""),
            "duration_s": duration,
            "vehicle_count": len(releases),
        },
        "encounter_count": len(encounters),
        "variable_count": len(variables),
        "initial_evaluation": None,
        "validation_mode": "structural",
        "execution_ready": embedded_ascent_count == 0,
        "execution_authorized": False,
        "hidden_truth_visible": False,
        "resource_plan": {
            "action": "proceed" if embedded_ascent_count == 0 else "requires_execute",
            "problem_bytes": problem_bytes,
            "max_evaluations": budget,
            "encounter_count": len(encounters),
            "vehicle_count": len(releases),
            "duration_s": duration,
            "embedded_ascent_count": embedded_ascent_count,
            "execution_authorized": False,
        },
        "non_claims": [
            "Validation checks the declared structure, references, bounds, and owner preparation only.",
            "It does not propagate the initial decision or establish feasibility.",
        ],
    }


def _write_json(
    handler: Any,
    target: str | Path,
    value: Mapping[str, Any],
    *,
    maximum: int | None = None,
    resource_plan: Mapping[str, Any] | None = None,
) -> Path:
    # Bounded approval grants defer host-metric checks until the trusted owner
    # has prepared its actual product.  Re-check immediately before opening
    # the secure writer so a grant revoked or expired during computation cannot
    # authorize the first filesystem effect.
    if resource_plan is not None:
        handler._enforce_approval_resource_ceiling(resource_plan)
    with secure_staged_file(handler.path_policy, target) as (_transaction, staged):
        payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        if maximum is not None and len(payload) > int(maximum):
            raise ValueError("Planetary MCP output exceeds the bounded product-size budget.")
        staged.write_bytes(payload)
    return handler.path_policy.resolve_write(target)


def _json_size(value: Mapping[str, Any]) -> int:
    return len(
        (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bound_ascent_document(document: Mapping[str, Any]) -> tuple[int, int]:
    """Apply MCP work bounds before the path-facing ascent owner opens inputs."""

    if document.get("schema") != "oel.mars_ascent.v1":
        raise ValueError("Expected oel.mars_ascent.v1")
    cutoff = _parse_float(document.get("cutoff_s"), "cutoff_s")
    dt = _parse_float(document.get("dt_s"), "dt_s")
    if cutoff <= 0 or dt <= 0:
        raise ValueError("Mars ascent cutoff_s and dt_s must be positive.")
    steps = int(math.ceil(cutoff / dt))
    if steps > MAX_ASCENT_STEPS:
        raise ValueError(f"Mars ascent exceeds the MCP bound of {MAX_ASCENT_STEPS} integration steps.")
    program = document.get("program")
    if not isinstance(program, list) or len(program) < 2 or len(program) > MAX_ASCENT_PROGRAM_ROWS:
        raise ValueError(
            f"Mars ascent program must contain 2 to {MAX_ASCENT_PROGRAM_ROWS} rows."
        )
    vehicle = document.get("vehicle")
    if not isinstance(vehicle, dict):
        raise ValueError("Mars ascent requires a vehicle object.")
    stages = vehicle.get("stages")
    if not isinstance(stages, list) or not stages or len(stages) > MAX_ASCENT_STAGES:
        raise ValueError(f"Mars ascent must contain 1 to {MAX_ASCENT_STAGES} stages.")
    return steps, len(program)


def _authorize_ascent_references(handler: Any, source: Path, document: Mapping[str, Any]) -> None:
    """Authorize and size-check the two nested files consumed by MarsAscentProblem."""

    if document.get("schema") != "oel.mars_ascent.v1":
        raise ValueError("Expected oel.mars_ascent.v1")
    for section_name in ("rotation", "atmosphere"):
        section = document.get(section_name)
        if not isinstance(section, dict):
            raise ValueError(f"Mars ascent requires a {section_name} object.")
        data_path = section.get("data_path")
        if not isinstance(data_path, str) or not data_path.strip():
            raise ValueError(f"Mars ascent {section_name}.data_path must be a non-empty path.")
        nested = handler.path_policy.resolve_read(source.parent / data_path, kind="file")
        # The owner uses a pathname API.  Read through the retained MCP root
        # first so an oversized or special input is rejected before that API
        # is called.  The owner still verifies the declared resource digest.
        handler.path_policy.read_authorized_bytes(nested, maximum=MAX_ASCENT_BYTES)


def _snapshot_ascent_problem(
    handler: Any,
    source: Path,
    document: Mapping[str, Any],
    source_payload: bytes,
) -> tuple[Path, tempfile.TemporaryDirectory[str], dict[str, str]]:
    """Seal one ascent JSON and its nested resources before owner evaluation.

    The public fitter emits ascent inputs with absolute resource paths.  Those
    paths are still required to pass the MCP read policy, but they must not be
    handed back to the pathname-based owner after authorization.  Rebase both
    relative and absolute selections under a private snapshot and retain the
    original source digest separately.
    """

    temporary = tempfile.TemporaryDirectory(prefix="oel-mcp-ascent-")
    root = Path(temporary.name)
    target = root / source.name
    path_map: dict[str, str] = {}

    def write(path: Path, payload: bytes, logical: Path | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        path.chmod(0o600)
        if logical is not None:
            path_map[str(path)] = str(logical)
            path_map[str(path.resolve())] = str(logical)

    safe_document = copy.deepcopy(dict(document))
    for section_name in ("rotation", "atmosphere"):
        section = safe_document.get(section_name)
        if not isinstance(section, dict):
            raise ValueError(f"Mars ascent requires a {section_name} object.")
        raw_nested = section.get("data_path")
        if not isinstance(raw_nested, str) or not raw_nested.strip():
            raise ValueError(f"Mars ascent {section_name}.data_path must be a non-empty path.")
        nested = handler.path_policy.resolve_read(source.parent / raw_nested, kind="file")
        _, payload = handler.path_policy.read_authorized_bytes(nested, maximum=MAX_ASCENT_BYTES)
        safe_relative = Path("__mcp_resources__") / section_name / nested.name
        nested_target = (root / safe_relative).resolve()
        nested_target.relative_to(root.resolve())
        section["data_path"] = safe_relative.as_posix()
        write(nested_target, payload, nested)
    safe_payload = (json.dumps(safe_document, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    write(target, safe_payload, source)
    return target, temporary, path_map


def _bind_ascent_snapshot_verification(problem: Any, sealed_source_receipt: Any) -> None:
    """Keep the owner's receipt check inside the sealed snapshot.

    ``MarsAscentProblem.run`` calls ``verify_inputs`` immediately before and
    after integration.  Its normal implementation reopens ``problem.receipt``
    by pathname.  The public adapter exposes the caller's logical receipt
    digest, so bind verification to the already-captured snapshot receipt
    instead of reopening that logical source after authorization.
    """

    def verify_inputs() -> None:
        sealed_source_receipt.verify()
        problem.flight.rotation.receipt.verify()
        problem.flight.atmosphere.receipt.verify()

    problem.verify_inputs = verify_inputs


def _load_ascent_problem(handler: Any, value: str | Path):
    source, document, raw_digest, source_payload = _read_json_with_payload(
        handler, value, maximum=MAX_ASCENT_BYTES
    )
    steps, program_rows = _bound_ascent_document(document)
    snapshot_source, snapshot_lifetime, path_map = _snapshot_ascent_problem(
        handler, source, document, source_payload
    )
    from sim.rocket.mars_ascent import MarsAscentProblem

    problem = MarsAscentProblem(snapshot_source)
    sealed_source_receipt = problem.receipt
    # The owner evaluates the sealed snapshot, but result identity remains
    # bound to the exact bytes authorized at the caller's logical path.
    problem.receipt = replace(problem.receipt, path=str(source), sha256=raw_digest, size_bytes=len(source_payload))
    _bind_ascent_snapshot_verification(problem, sealed_source_receipt)
    problem._mcp_snapshot_lifetime = snapshot_lifetime
    problem._mcp_snapshot_path_map = path_map
    return source, document, raw_digest, problem, steps, program_rows


def _ascent_resource_plan(problem: Any, *, estimated_work: int | None = None) -> dict[str, Any]:
    steps = int(math.ceil(float(problem.cutoff) / float(problem.dt)))
    resources = {
        "input_bytes": int(problem.receipt.size_bytes),
        "rotation_bytes": int(problem.flight.rotation.receipt.size_bytes),
        "atmosphere_bytes": int(problem.flight.atmosphere.receipt.size_bytes),
    }
    plan = {
        "action": "proceed",
        "integration_steps": steps,
        "program_rows": int(len(problem.program)),
        "stage_count": int(len(problem.flight.vehicle_cfg.stack.stages)),
        "snapshot_bytes": sum(resources.values()),
        "resource_bytes": resources,
        "execution_authorized": False,
    }
    if estimated_work is not None:
        plan["estimated_work"] = int(estimated_work)
    return plan


def _load_ascent_result(handler: Any, value: str | Path) -> tuple[Path, dict[str, Any], str]:
    path, result, raw_digest = _read_json(handler, value, maximum=MAX_SOLUTION_BYTES)
    if result.get("schema") != "oel.mars_ascent_result.v1":
        raise ValueError("Expected oel.mars_ascent_result.v1 result packet.")
    input_sha = result.get("input_sha256")
    if not isinstance(input_sha, str) or len(input_sha) != 64:
        raise ValueError("Mars ascent result requires an input_sha256 digest.")
    if not isinstance(result.get("state_km_km_s"), list) or len(result["state_km_km_s"]) != 6:
        raise ValueError("Mars ascent result requires a six-component cutoff state.")
    return path, result, raw_digest


def _verify_ascent_result(problem: Any, result: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if result.get("input_sha256") != problem.receipt.sha256:
        raise ValueError("Mars ascent result belongs to a different input problem.")
    fresh = problem.run()
    if fresh != result:
        raise ValueError("Mars ascent result differs from fresh native propagation.")
    return fresh, semantic_digest(fresh)


def _ascent_failed(result: Mapping[str, Any]) -> bool:
    return bool(result.get("reason") == "below_launch_surface" or result.get("energy_target_met") is False)


def _authorize_climate_payload(
    handler: Any,
    value: str | Path,
    *,
    label: str,
) -> tuple[Path, bytes, str]:
    path, payload = handler.path_policy.read_authorized_bytes(value, maximum=MAX_CLIMATE_INPUT_BYTES)
    if len(payload) > MAX_CLIMATE_INPUT_BYTES:
        raise ValueError(f"Mars climate {label} exceeds the MCP input-size budget.")
    if payload.count(b"\n") > MAX_CLIMATE_LINES:
        raise ValueError(f"Mars climate {label} exceeds the MCP line-count budget.")
    try:
        payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Mars climate {label} must be UTF-8 text.") from exc
    return path, payload, hashlib.sha256(payload).hexdigest()


def _import_climate_column(handler: Any, arguments: Mapping[str, Any]):
    thermo_path, thermo_payload, thermo_digest = _authorize_climate_payload(
        handler, arguments["thermodynamics_path"], label="thermodynamics"
    )
    wind_path, wind_payload, wind_digest = _authorize_climate_payload(
        handler, arguments["winds_path"], label="winds"
    )
    if len(thermo_payload) + len(wind_payload) > MAX_CLIMATE_TOTAL_BYTES:
        raise ValueError("Mars climate inputs exceed the MCP aggregate size budget.")
    from sim.rocket.mars_climate import import_column

    # Seal both inputs before handing them to the legacy pathname-based parser.
    # The generated receipts retain byte identity through their hashes, while
    # the original paths never cross the parser boundary after authorization.
    with handler.path_policy.snapshot_read_bytes(
        thermo_path, thermo_payload, maximum=MAX_CLIMATE_INPUT_BYTES
    ) as (_thermo_logical, thermo_root):
        with handler.path_policy.snapshot_read_bytes(
            wind_path, wind_payload, maximum=MAX_CLIMATE_INPUT_BYTES
        ) as (_wind_logical, wind_root):
            column = import_column(thermo_root / thermo_path.name, wind_root / wind_path.name)
    resource_plan = {
        "thermodynamics_bytes": len(thermo_payload),
        "winds_bytes": len(wind_payload),
        "input_bytes": len(thermo_payload) + len(wind_payload),
        "thermodynamics_lines": thermo_payload.count(b"\n"),
        "winds_lines": wind_payload.count(b"\n"),
        "row_count": len(column.get("altitude_km", []) or []),
    }
    return column, thermo_digest, wind_digest, resource_plan


def _climate_summary(
    column: Mapping[str, Any],
    thermo_digest: str,
    wind_digest: str,
    *,
    status: str,
    output_path: str | None,
    output_sha256: str | None = None,
) -> dict[str, Any]:
    conditions = dict(column.get("conditions", {}) or {})
    domain = list(column.get("altitude_domain_km", []) or [])
    return {
        "status": status,
        "schema": "oel.mars_climate_column.v1",
        "thermodynamics_sha256": thermo_digest,
        "winds_sha256": wind_digest,
        "output_path": output_path,
        "output_sha256": output_sha256,
        "row_count": len(column.get("altitude_km", []) or []),
        "conditions": conditions,
        "altitude_domain_km": domain,
        "execution_authorized_outputs": False,
        "hidden_truth_visible": False,
        "non_claims": [
            "Climate columns are local climatology inputs, not weather nowcasts or flight qualification.",
            "Import derives sound speed and geodetic heights from the supplied files; it does not add observations.",
        ],
    }


def _snapshot_insertion_design(
    handler: Any,
    source: Path,
    design: Mapping[str, Any],
    design_payload: bytes,
    ascent_source: Path,
    ascent_document: Mapping[str, Any],
    ascent_payload: bytes,
) -> tuple[Path, tempfile.TemporaryDirectory[str], dict[str, str]]:
    """Seal a fitter design while preserving the ascent receipt identity."""

    temporary = tempfile.TemporaryDirectory(prefix="oel-mcp-insertion-")
    root = Path(temporary.name)
    path_map: dict[str, str] = {}

    def write(path: Path, payload: bytes, logical: Path | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        path.chmod(0o600)
        if logical is not None:
            path_map[str(path)] = str(logical)
            path_map[str(path.resolve())] = str(logical)

    ascent_target = root / "ascent" / ascent_source.name
    safe_ascent_document = copy.deepcopy(dict(ascent_document))
    for section_name in ("rotation", "atmosphere"):
        section = safe_ascent_document.get(section_name)
        if not isinstance(section, dict):
            raise ValueError(f"Mars ascent requires a {section_name} object.")
        raw_nested = section.get("data_path")
        if not isinstance(raw_nested, str) or not raw_nested.strip():
            raise ValueError(f"Mars ascent {section_name}.data_path must be a non-empty path.")
        nested = handler.path_policy.resolve_read(ascent_source.parent / raw_nested, kind="file")
        _, payload = handler.path_policy.read_authorized_bytes(nested, maximum=MAX_ASCENT_BYTES)
        safe_relative = Path("__mcp_resources__") / section_name / nested.name
        nested_target = (ascent_target.parent / safe_relative).resolve()
        nested_target.relative_to(ascent_target.parent.resolve())
        section["data_path"] = safe_relative.as_posix()
        write(nested_target, payload, nested)
    safe_ascent_payload = (
        json.dumps(safe_ascent_document, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    write(ascent_target, safe_ascent_payload, ascent_source)

    safe_design = copy.deepcopy(dict(design))
    safe_design["ascent_path"] = str(ascent_target)
    design_target = root / "design.json"
    write(
        design_target,
        (json.dumps(safe_design, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"),
    )
    return design_target, temporary, path_map


def _load_insertion_design(handler: Any, value: str | Path):
    source, design, raw_digest, design_payload = _read_json_with_payload(
        handler, value, maximum=MAX_PROBLEM_BYTES
    )
    if design.get("schema") != "oel.mars_insertion_design.v1":
        raise ValueError("Expected oel.mars_insertion_design.v1")
    ascent_value = design.get("ascent_path")
    if not isinstance(ascent_value, str) or not ascent_value.strip():
        raise ValueError("Mars insertion design requires a non-empty ascent_path.")
    ascent_path = handler.path_policy.resolve_read(source.parent / ascent_value, kind="file")
    # Load through the same MCP boundary and validate nested atmosphere/rotation
    # references before the insertion owner gets the design pathname.
    ascent_source, ascent_document, ascent_digest, ascent_payload = _read_json_with_payload(
        handler, ascent_path, maximum=MAX_ASCENT_BYTES
    )
    steps, program_rows = _bound_ascent_document(ascent_document)
    owner_design, snapshot_lifetime, path_map = _snapshot_insertion_design(
        handler,
        source,
        design,
        design_payload,
        ascent_source,
        ascent_document,
        ascent_payload,
    )
    from sim.rocket.mars_ascent import MarsAscentProblem

    owner_ascent = Path(snapshot_lifetime.name) / "ascent" / ascent_path.name
    ascent_problem = MarsAscentProblem(owner_ascent)
    sealed_source_receipt = ascent_problem.receipt
    ascent_problem.receipt = replace(
        ascent_problem.receipt,
        path=str(ascent_source),
        sha256=ascent_digest,
        size_bytes=len(ascent_payload),
    )
    _bind_ascent_snapshot_verification(ascent_problem, sealed_source_receipt)
    ascent_problem._mcp_snapshot_lifetime = snapshot_lifetime
    ascent_problem._mcp_snapshot_path_map = path_map
    info = _validate_insertion_document(design, ascent_problem, steps=steps, program_rows=program_rows)
    info["ascent_path"] = str(ascent_path)
    return source, design, raw_digest, ascent_path, ascent_problem, info, owner_design


def _validate_insertion_document(
    design: Mapping[str, Any],
    ascent_problem: Any,
    *,
    steps: int,
    program_rows: int,
) -> dict[str, Any]:
    allowed = {
        "schema", "ascent_path", "elevation_variables", "periapsis_radius_km", "radial_speed_km_s",
        "radius_tolerance_km", "speed_tolerance_km_s", "max_evaluations",
    }
    unknown = set(design) - allowed
    if unknown:
        raise ValueError("Unknown Mars insertion design fields: " + ", ".join(sorted(unknown)))
    if ascent_problem.target is None:
        raise ValueError("Orbit design requires an explicit cutoff energy")
    for key in (
        "periapsis_radius_km", "radial_speed_km_s", "radius_tolerance_km",
        "speed_tolerance_km_s", "max_evaluations", "elevation_variables",
    ):
        if key not in design:
            raise ValueError(f"Mars insertion design requires {key}.")
    periapsis = _parse_float(design["periapsis_radius_km"], "periapsis")
    if periapsis <= 0:
        raise ValueError("periapsis must be positive")
    radial_speed = _parse_float(design["radial_speed_km_s"], "radial speed")
    radius_tolerance = _parse_float(design["radius_tolerance_km"], "radius tolerance")
    speed_tolerance = _parse_float(design["speed_tolerance_km_s"], "speed tolerance")
    if radius_tolerance <= 0 or speed_tolerance <= 0:
        raise ValueError("Insertion tolerances must be positive")
    budget = _parse_int(design["max_evaluations"], "max_evaluations")
    if not 1 <= budget <= MAX_INSERTION_EVALUATIONS:
        raise ValueError(f"Specify 1 to {MAX_INSERTION_EVALUATIONS} solver iterations")
    estimated_work = int(budget * steps)
    if estimated_work > MAX_INSERTION_WORK:
        raise ValueError(
            f"Mars insertion estimated work exceeds the MCP bound of {MAX_INSERTION_WORK} ascent steps."
        )
    variables = design["elevation_variables"]
    if not isinstance(variables, list) or len(variables) != 2:
        raise ValueError("Select exactly two independent elevation variables for the two orbit conditions")
    groups: list[dict[str, Any]] = []
    used: set[int] = set()
    for variable in variables:
        if not isinstance(variable, dict) or set(variable) - {"rows", "lower_deg", "upper_deg"}:
            raise ValueError("Elevation variables require only rows, lower_deg and upper_deg")
        if not all(key in variable for key in ("rows", "lower_deg", "upper_deg")):
            raise ValueError("Elevation variables require rows, lower_deg and upper_deg")
        rows_value = variable["rows"]
        if not isinstance(rows_value, list) or not rows_value or len(rows_value) > program_rows:
            raise ValueError("Elevation variable rows must be a bounded non-empty list")
        rows = [_parse_int(item, "program row") for item in rows_value]
        lower = _parse_float(variable["lower_deg"], "lower_deg")
        upper = _parse_float(variable["upper_deg"], "upper_deg")
        if (
            len(set(rows)) != len(rows)
            or used.intersection(rows)
            or min(rows) < 0
            or max(rows) >= program_rows
            or not -90 <= lower < upper <= 90
        ):
            raise ValueError("Supply distinct pitch program rows and ordered elevation bounds")
        angles = [float(ascent_problem.program[row, 1]) for row in rows]
        if any(angle != angles[0] for angle in angles) or not lower <= angles[0] <= upper:
            raise ValueError("Grouped elevation rows require the same in-bounds initial angle")
        groups.append({"rows": rows, "lower_deg": lower, "upper_deg": upper, "initial_deg": angles[0]})
        used.update(rows)
    return {
        "ascent_path": str(ascent_problem.path),
        "variable_groups": groups,
        "max_evaluations": budget,
        "estimated_work": estimated_work,
        "target": {
            "periapsis_radius_km": periapsis,
            "radial_speed_km_s": radial_speed,
            "radius_tolerance_km": radius_tolerance,
            "speed_tolerance_km_s": speed_tolerance,
        },
    }


def _validate_mars_ascent(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _source, _document, _digest, problem, steps, program_rows = _load_ascent_problem(
            handler, arguments["problem_path"]
        )
        return {
            "status": "validated",
            "schema": "oel.mars_ascent.v1",
            "input_sha256": problem.receipt.sha256,
            "initial_jd_utc": float(problem.epoch),
            "cutoff_s": float(problem.cutoff),
            "dt_s": float(problem.dt),
            "integration_steps": steps,
            "program_rows": program_rows,
            "stage_count": len(problem.flight.vehicle_cfg.stack.stages),
            "execution_ready": True,
            "execution_authorized": False,
            "hidden_truth_visible": False,
            "resource_plan": _ascent_resource_plan(problem),
            "non_claims": [
                "Validation prepares the native ascent model but does not fly it.",
                "The ideal guidance and declared atmosphere are engineering assumptions, not flight qualification.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _run_mars_ascent(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Event | None,
    progress: Any | None,
) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _source, _document, _digest, problem, _steps, _program_rows = _load_ascent_problem(
            handler, arguments["problem_path"]
        )
        plan = _ascent_resource_plan(problem)
        handler._enforce_approval_resource_ceiling(plan)
        check = cancellation_callback(cancel_event)
        check()
        if progress:
            progress(1, 3, "Validated the bounded Mars ascent problem.")
        result = problem.run()
        check()
        result_digest = semantic_digest(result)
        output_path = _write_json(
            handler,
            arguments["output_path"],
            result,
            maximum=MAX_PRODUCT_BYTES,
            resource_plan={**_ascent_resource_plan(problem), "output_bytes": _json_size(result)},
        )
        if progress:
            progress(3, 3, "Wrote the replayable Mars ascent result.")
        return {
            "status": "partial" if _ascent_failed(result) else "completed",
            "schema": result["schema"],
            "input_sha256": result["input_sha256"],
            "result_sha256": result_digest,
            "output_path": str(output_path),
            "reason": str(result["reason"]),
            "elapsed_tai_s": float(result["elapsed_tai_s"]),
            "altitude_km": float(result["altitude_km"]),
            "mass_kg": float(result["mass_kg"]),
            "energy_target_met": result.get("energy_target_met"),
            "sample_count": len(result.get("samples", []) or []),
            "execution_authorized_outputs": False,
            "hidden_truth_visible": False,
            "non_claims": [
                "The result is a deterministic simulation under the declared launch and atmosphere assumptions.",
                "A successful energy cutoff is not a launch, flight-safety, or mission-authorization claim.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda result: str(result["status"]),
        evidence=lambda result: {
            "complete": result["status"] == "completed", "empty": False, "truncated": False
        },
    )


def _replay_mars_ascent(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Event | None,
    progress: Any | None,
) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _source, _document, _digest, problem, _steps, _program_rows = _load_ascent_problem(
            handler, arguments["problem_path"]
        )
        result_path, retained, _raw_digest = _load_ascent_result(handler, arguments["result_path"])
        check = cancellation_callback(cancel_event)
        check()
        handler._enforce_approval_resource_ceiling(
            {**_ascent_resource_plan(problem), "result_bytes": result_path.stat().st_size}
        )
        if progress:
            progress(1, 2, "Verified the retained Mars ascent result identity.")
        fresh, result_digest = _verify_ascent_result(problem, retained)
        check()
        if progress:
            progress(2, 2, "Replayed the native Mars ascent.")
        return {
            "status": "verified",
            "schema": fresh["schema"],
            "input_sha256": problem.receipt.sha256,
            "result_sha256": result_digest,
            "result_path": str(result_path),
            "reason": str(fresh["reason"]),
            "elapsed_tai_s": float(fresh["elapsed_tai_s"]),
            "energy_target_met": fresh.get("energy_target_met"),
            "hidden_truth_visible": False,
            "non_claims": [
                "Replay verifies exact native result identity for the retained inputs.",
                "Replay does not establish hardware performance, weather validity, or operational authority.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _materialize_mars_coast(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _source, _document, _digest, problem, _steps, _program_rows = _load_ascent_problem(
            handler, arguments["problem_path"]
        )
        result_path, result, _raw_digest = _load_ascent_result(handler, arguments["result_path"])
        if result.get("input_sha256") != problem.receipt.sha256:
            raise ValueError("Mars ascent result belongs to a different input problem.")
        duration = _parse_float(arguments["duration_s"], "duration_s")
        dt = _parse_float(arguments["dt_s"], "dt_s")
        if duration <= 0 or duration > MAX_COAST_DURATION_S or dt <= 0 or dt > MAX_COAST_DT_S:
            raise ValueError("Mars coast duration and timestep exceed the public MCP bounds.")
        coast_steps = int(math.ceil(duration / dt))
        if coast_steps > MAX_ASCENT_STEPS:
            raise ValueError(f"Mars coast exceeds the MCP bound of {MAX_ASCENT_STEPS} steps.")
        handler._enforce_approval_resource_ceiling(
            {
                **_ascent_resource_plan(problem),
                "coast_duration_s": duration,
                "coast_steps": coast_steps,
            }
        )
        # coast_scenario performs its own fresh native ascent replay and
        # validates epoch, state, mass, and receiving-runtime continuity.
        snapshot_lifetime = getattr(problem, "_mcp_snapshot_lifetime", None)
        validation_path = (
            Path(snapshot_lifetime.name) / "coast.yaml"
            if snapshot_lifetime is not None
            else Path(arguments["output_path"])
        )
        scenario = problem.coast_scenario(result, duration, dt, validation_path)
        scenario = _restore_snapshot_paths(
            scenario, getattr(problem, "_mcp_snapshot_path_map", {})
        )
        scenario.setdefault("outputs", {})["output_dir"] = str(
            Path(arguments["output_path"]).resolve().with_name(
                Path(arguments["output_path"]).stem + "_run"
            )
        )
        output_path = _write_json(
            handler,
            arguments["output_path"],
            scenario,
            maximum=MAX_PRODUCT_BYTES,
            resource_plan={
                **_ascent_resource_plan(problem),
                "coast_duration_s": duration,
                "coast_steps": coast_steps,
                "output_bytes": _json_size(scenario),
            },
        )
        return {
            "status": "completed",
            "schema": "oel.scenario.v1",
            "output_path": str(output_path),
            "scenario_sha256": semantic_digest(scenario),
            "input_sha256": problem.receipt.sha256,
            "ascent_result_sha256": semantic_digest(result),
            "duration_s": duration,
            "dt_s": dt,
            "hidden_truth_visible": False,
            "execution_authorized_outputs": False,
            "non_claims": [
                "Materialization writes a passive receiving scenario and does not execute the coast.",
                "The coast remains subject to ordinary scenario validation and the declared point-mass model.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _validate_mars_insertion(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        source, design, _raw_digest, _ascent_path, ascent_problem, info, _owner_design = _load_insertion_design(
            handler, arguments["design_path"]
        )
        plan = _ascent_resource_plan(ascent_problem, estimated_work=info["estimated_work"])
        plan.update({"max_evaluations": info["max_evaluations"], "design_bytes": source.stat().st_size})
        return {
            "status": "validated",
            "schema": "oel.mars_insertion_design.v1",
            "design_sha256": semantic_digest(design),
            "ascent_input_sha256": ascent_problem.receipt.sha256,
            "ascent_path": info["ascent_path"],
            "variable_groups": info["variable_groups"],
            "max_evaluations": info["max_evaluations"],
            "estimated_work": info["estimated_work"],
            "execution_ready": True,
            "execution_authorized": False,
            "hidden_truth_visible": False,
            "resource_plan": plan,
            "non_claims": [
                "Validation checks the fitter's declared bounded problem but does not optimize pitch angles.",
                "The insertion target and tolerances are engineering assumptions, not a transfer guarantee.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _run_mars_insertion(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Event | None,
    progress: Any | None,
) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        source, design, _raw_digest, _ascent_path, ascent_problem, info, owner_design = _load_insertion_design(
            handler, arguments["design_path"]
        )
        plan = _ascent_resource_plan(ascent_problem, estimated_work=info["estimated_work"])
        plan.update({"max_evaluations": info["max_evaluations"], "design_bytes": source.stat().st_size})
        handler._enforce_approval_resource_ceiling(plan)
        check = cancellation_callback(cancel_event)
        check()
        if progress:
            progress(1, 3, "Validated the bounded Mars insertion design.")
        from sim.pro_trajectory_optimization.mars_insertion import fit_insertion

        summary: dict[str, Any]
        output_written = False
        output_digest: str | None = None
        handler._enforce_approval_resource_ceiling(plan)
        with secure_staged_file(handler.path_policy, arguments["output_path"]) as (_transaction, staged):
            summary = dict(fit_insertion(owner_design, staged))
            output_written = staged.is_file()
            if output_written:
                if staged.stat().st_size > MAX_PRODUCT_BYTES:
                    raise ValueError("Mars insertion output exceeds the MCP product-size budget.")
                generated = json.loads(staged.read_text(encoding="utf-8"))
                if not isinstance(generated, dict) or generated.get("schema") != "oel.mars_ascent.v1":
                    raise ValueError("Mars insertion owner returned an invalid fitted ascent input.")
                generated = _restore_snapshot_paths(
                    generated, getattr(ascent_problem, "_mcp_snapshot_path_map", {})
                )
                staged.write_text(
                    json.dumps(generated, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                output_digest = _sha256_file(staged)
                handler._enforce_approval_resource_ceiling(
                    {**plan, "output_bytes": staged.stat().st_size}
                )
        check()
        if progress:
            progress(3, 3, "Published the fitted Mars ascent input when convergence was reached.")
        converged = bool(summary.get("converged", False))
        return {
            "status": "completed" if converged and output_written else "partial",
            "design_sha256": semantic_digest(design),
            "ascent_input_sha256": ascent_problem.receipt.sha256,
            "output_path": str(handler.path_policy.resolve_write(arguments["output_path"])),
            "output_sha256": output_digest,
            "output_written": output_written,
            "converged": converged,
            "periapsis_error_km": float(summary["periapsis_error_km"]),
            "radial_speed_error_km_s": float(summary["radial_speed_error_km_s"]),
            "cutoff_reason": str(summary["cutoff_reason"]),
            "hidden_truth_visible": False,
            "execution_authorized_outputs": False,
            "non_claims": [
                "The bounded fitter is a local least-squares search, not a global-optimality proof.",
                "A fitted ascent input remains a simulated engineering product and requires independent review.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda result: str(result["status"]),
        evidence=lambda result: {
            "complete": result["status"] == "completed", "empty": False, "truncated": False
        },
    )


def _replay_mars_insertion(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        design_source, design, _raw_digest, _design_ascent_path, _design_problem, _info, _owner_design = _load_insertion_design(
            handler, arguments["design_path"]
        )
        ascent_source, _ascent_document, _ascent_digest, ascent_problem, _steps, _rows = _load_ascent_problem(
            handler, arguments["ascent_path"]
        )
        handler._enforce_approval_resource_ceiling(
            {
                **_ascent_resource_plan(ascent_problem, estimated_work=_info["estimated_work"]),
                "ascent_bytes": ascent_source.stat().st_size,
                "design_bytes": design_source.stat().st_size,
            }
        )
        result = ascent_problem.run()
        if _ascent_failed(result):
            raise ValueError("The supplied fitted Mars ascent does not meet its cutoff condition.")
        return {
            "status": "verified",
            "schema": result["schema"],
            "design_sha256": semantic_digest(design),
            "ascent_sha256": ascent_problem.receipt.sha256,
            "result_sha256": semantic_digest(result),
            "optimizer_replay": False,
            "reason": str(result["reason"]),
            "hidden_truth_visible": False,
            "non_claims": [
                "Replay verifies the generated pinned ascent input, not the historical optimizer search path.",
                "The legacy insertion fitter does not retain a solver trace or independent global certificate.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _validate_mars_climate(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        column, thermo_digest, wind_digest, _resource_plan = _import_climate_column(handler, arguments)
        return _climate_summary(
            column, thermo_digest, wind_digest, status="validated", output_path=None
        )

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _import_mars_climate(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        column, thermo_digest, wind_digest, resource_plan = _import_climate_column(handler, arguments)
        handler._enforce_approval_resource_ceiling(resource_plan)
        output_path = _write_json(
            handler,
            arguments["output_path"],
            column,
            maximum=MAX_PRODUCT_BYTES,
            resource_plan={**resource_plan, "output_bytes": _json_size(column)},
        )
        output_digest = _sha256_file(output_path)
        return _climate_summary(
            column,
            thermo_digest,
            wind_digest,
            status="completed",
            output_path=str(output_path),
            output_sha256=output_digest,
        )

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _inspect(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        source, document, digest = _read_json(handler, arguments["problem_path"], maximum=MAX_PROBLEM_BYTES)
        _authorize_problem_references(handler, source, document)
        scenario = dict(document.get("scenario", {}) or {})
        simulator = dict(scenario.get("simulator", {}) or {})
        referenced: list[str] = []
        planetary = dict(simulator.get("planetary", {}) or {})
        for key in ("gravity", "gravity_frame", "atmosphere", "atmosphere_frame", "ephemeris"):
            section = planetary.get(key)
            if isinstance(section, dict) and section.get("data_path"):
                referenced.append(str(section["data_path"]))
        for release in (document.get("releases", {}) or {}).values():
            if isinstance(release, dict) and release.get("mars_ascent_path"):
                referenced.append(str(release["mars_ascent_path"]))
        return {
            "status": "completed",
            "schema": document.get("schema"),
            "problem_sha256": semantic_digest(document),
            "problem_path": str(source),
            "scenario": {
                "scenario_name": scenario.get("scenario_name", ""),
                "central_body": simulator.get("central_body", ""),
                "duration_s": simulator.get("duration_s"),
                "dt_s": simulator.get("dt_s"),
                "initial_jd_utc": simulator.get("initial_jd_utc"),
            },
            "vehicles": sorted(str(key) for key in (scenario.get("objects", {}) or {})),
            "releases": sorted(str(key) for key in (document.get("releases", {}) or {})),
            "encounters": list(document.get("encounters", []) or []),
            "variables": len(document.get("variables", []) or []),
            "max_evaluations": int(document.get("max_evaluations", 500)),
            "referenced_files": sorted(set(referenced)),
            "hidden_truth_visible": False,
            "non_claims": [
                "Inspection does not propagate the encounter or establish feasibility.",
                "Referenced resources remain local inputs and are not operational data validation.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _validate(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        source, document, _digest, _payload = _read_json_with_payload(
            handler, arguments["problem_path"], maximum=MAX_PROBLEM_BYTES
        )
        if document.get("schema") != "oel.planetary_encounter_problem.v1":
            raise ValueError("Expected oel.planetary_encounter_problem.v1")
        scenario = document.get("scenario")
        if not isinstance(scenario, dict) or not isinstance(scenario.get("simulator"), dict):
            raise ValueError("Planetary encounter requires a scenario and simulator object.")
        budget = _parse_int(document.get("max_evaluations", 500), "max_evaluations")
        if not 1 <= budget <= MAX_ENCOUNTER_EVALUATIONS:
            raise ValueError(
                f"max_evaluations exceeds the public MCP bound of {MAX_ENCOUNTER_EVALUATIONS}."
            )
        _authorize_problem_references(handler, source, document)
        releases = document.get("releases")
        if not isinstance(releases, dict):
            raise ValueError("Planetary encounter releases must be an object.")
        embedded_ascent_count = sum(
            1
            for release in releases.values()
            if isinstance(release, dict) and release.get("mars_ascent_path")
        )
        if embedded_ascent_count:
            return _structural_encounter_result(
                document,
                problem_bytes=len(_payload),
                budget=budget,
                embedded_ascent_count=embedded_ascent_count,
            )
        _source, _document, _digest, problem = _load_problem_snapshot(
            handler, source, document, _digest, _payload
        )
        check = cancellation_callback(None)
        check()
        return {
            "status": "validated",
            "problem_sha256": problem.source_digest,
            "scenario": {
                "central_body": problem.origin,
                "duration_s": float(problem.duration),
                "vehicle_count": len(problem.releases),
            },
            "encounter_count": len(problem.encounters),
            "variable_count": len(problem.variables),
            "initial_evaluation": None,
            "validation_mode": "structural",
            "execution_ready": True,
            "execution_authorized": False,
            "hidden_truth_visible": False,
            "resource_plan": _resource_plan(problem),
            "non_claims": [
                "Validation checks the declared structure, references, bounds, and owner preparation only.",
                "It does not propagate the initial decision or establish feasibility.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda result: "completed" if result["execution_ready"] else "partial",
        evidence=lambda result: {
            "complete": bool(result["execution_ready"]), "empty": False, "truncated": False
        },
    )


def _run(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        source, _document, _digest, problem = _load_problem(handler, arguments["problem_path"])
        check = cancellation_callback(cancel_event)
        check()
        if progress:
            progress(1, 3, "Validated the bounded planetary encounter problem.")
        handler._enforce_approval_resource_ceiling(_resource_plan(problem))
        solution = problem.solve()
        check()
        if progress:
            progress(2, 3, "Completed planetary ONP encounter solving and re-evaluation.")
        packet = {
            "schema": "oel.planetary_encounter_solution.v1",
            "problem_sha256": problem.source_digest,
            "solution": solution,
            "sha256": semantic_digest(solution),
        }
        output_path = _write_json(
            handler,
            arguments["output_path"],
            packet,
            resource_plan={**_resource_plan(problem), "output_bytes": _json_size(packet)},
        )
        if progress:
            progress(3, 3, "Wrote the replayable planetary encounter solution.")
        converged = bool(solution.get("converged", False))
        return {
            "status": "completed" if converged else "partial",
            "problem_sha256": problem.source_digest,
            "solution_sha256": packet["sha256"],
            "solution_path": str(output_path),
            "converged": converged,
            "encounter_count": len(solution.get("encounters", [])),
            "design_evaluations": int(solution.get("design_evaluations", 0)),
            "authoritative_replay_required": True,
            "execution_authorized_outputs": False,
            "hidden_truth_visible": False,
            "non_claims": [
                "A local solve is not a global-optimality claim.",
                "Planetary handoff products remain simulated state continuity evidence.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=lambda result: str(result["status"]),
        evidence=lambda result: {"complete": result["status"] == "completed", "empty": False, "truncated": False},
    )


def _replay(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Event | None, progress: Any | None) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _source, _document, _digest, problem = _load_problem(handler, arguments["problem_path"])
        solution_path, packet, solution_digest = _load_solution(handler, arguments["solution_path"])
        check = cancellation_callback(cancel_event)
        check()
        handler._enforce_approval_resource_ceiling(
            {**_resource_plan(problem), "solution_bytes": solution_path.stat().st_size}
        )
        if progress:
            progress(1, 2, "Verified the planetary encounter solution packet identity.")
        fresh, fresh_digest = _verify_solution(problem, packet)
        check()
        if progress:
            progress(2, 2, "Repropagated the planetary encounter solution.")
        return {
            "status": "verified",
            "problem_sha256": problem.source_digest,
            "solution_sha256": fresh_digest,
            "solution_path": str(solution_path),
            "converged": bool(fresh.get("converged", False)),
            "encounter_count": len(fresh.get("encounters", [])),
            "hidden_truth_visible": False,
            "non_claims": [
                "Replay verifies deterministic continuity against the retained problem and resources.",
                "Replay does not establish operational qualification or mission authority.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _verified_context(handler: Any, arguments: dict[str, Any]):
    source, _document, _digest, problem = _load_problem(handler, arguments["problem_path"])
    solution_path, packet, solution_digest = _load_solution(handler, arguments["solution_path"])
    # This context repropagates the retained solution before a handoff is
    # written.  Enforce deferred host grant ceilings before that owner call,
    # then re-check with the concrete product size immediately before writing.
    handler._enforce_approval_resource_ceiling(
        {**_resource_plan(problem), "solution_bytes": solution_path.stat().st_size}
    )
    solution, _ = _verify_solution(problem, packet)
    if not solution.get("converged", False):
        raise ValueError("Only a converged planetary encounter solution can be promoted.")
    event_name = str(arguments["event"])
    event = next((row for row in solution.get("encounters", []) if row.get("name") == event_name), None)
    if not isinstance(event, dict):
        raise ValueError("Select an existing encounter event.")
    scenario = copy.deepcopy(problem.data["scenario"])
    if solution.get("propulsion"):
        scenario.setdefault("simulator", {}).setdefault("planetary", {})["propulsion"] = copy.deepcopy(solution["propulsion"])
    cfg = problem._config(scenario)
    env = prepare_environment(cfg)
    canonical_environment_sha = getattr(problem, "_mcp_canonical_environment_sha256", None)
    if canonical_environment_sha:
        env = replace(env, digest=canonical_environment_sha)
    return source, problem, solution_path, packet, solution_digest, event, cfg, env


def _export_handoff(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _source, problem, solution_path, _packet, solution_digest, event, cfg, env = _verified_context(handler, arguments)
        vehicle = str(arguments["vehicle"])
        handoffs = event.get("handoffs", {})
        if vehicle not in handoffs:
            raise ValueError("Select a participating vehicle with a retained handoff.")
        runtime = create_runtime(vehicle, cfg.objects[vehicle], cfg, env)
        plan = runtime.dynamics.orbit_propagator.plan
        packet = handoffs[vehicle]
        verified_packet = verify_planetary_handoff(plan, packet)
        earth_axes = arguments.get("earth_axes")
        consumer = consumer_initial_conditions(plan, verified_packet, earth_axes=earth_axes)
        verification: dict[str, Any] = {"verified": True, "object_id": vehicle, "sha256": verified_packet["sha256"]}
        consumer_config = arguments.get("consumer_config")
        if consumer_config:
            consumer_path = handler.path_policy.resolve_read(consumer_config, kind="file")
            consumer_cfg = load_simulation_yaml(consumer_path, path_policy=_resource_policy(handler, consumer_path))
            verification = verify_consumer_initial_conditions(plan, verified_packet, consumer_cfg, earth_axes=earth_axes)
        product = {
            "schema": "oel.planetary_handoff_product.v1",
            "problem_sha256": problem.source_digest,
            "solution_sha256": solution_digest,
            "handoff": verified_packet,
            "consumer": consumer,
            "earth_axes": earth_axes,
            "verification": verification,
        }
        output_path = _write_json(
            handler,
            arguments["output_path"],
            product,
            resource_plan={
                **_resource_plan(problem),
                "handoff_count": 1,
                "output_bytes": _json_size(product),
            },
        )
        return {
            "status": "completed",
            "problem_sha256": problem.source_digest,
            "solution_sha256": solution_digest,
            "output_path": str(output_path),
            "product_sha256": semantic_digest(product),
            "event": str(arguments["event"]),
            "vehicle": vehicle,
            "handoff": verified_packet,
            "consumer": consumer,
            "verification": verification,
            "earth_axes": earth_axes,
            "hidden_truth_visible": False,
            "execution_authorized_outputs": False,
            "non_claims": [
                "A handoff verifies state continuity under the declared planetary model.",
                "It does not model docking, capture, contact, or mission operations.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def _materialize_handoff(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    def operation() -> dict[str, Any]:
        _source, problem, _solution_path, _packet, solution_digest, event, cfg, env = _verified_context(handler, arguments)
        if not event.get("handoffs"):
            raise ValueError("The selected encounter has no retained handoff states.")
        plans: dict[str, Any] = {}
        local: dict[str, Any] = {
            "schema_version": "oel.scenario.v1",
            "scenario_name": "planetary_encounter_handoff",
            "objects": {},
            "outputs": {"review": {"enabled": True, "detail": "standard"}},
            "metadata": {
                "source_encounter": str(arguments["event"]),
                "planetary_problem_sha256": problem.source_digest,
                "planetary_solution_sha256": solution_digest,
                "planetary_handoff_digests": {},
            },
        }
        earth_axes = arguments.get("earth_axes")
        for vehicle, packet in sorted(event["handoffs"].items()):
            runtime = create_runtime(vehicle, cfg.objects[vehicle], cfg, env)
            plans[vehicle] = runtime.dynamics.orbit_propagator.plan
            initial = consumer_initial_conditions(plans[vehicle], packet, earth_axes=earth_axes)
            local["simulator"] = dict(initial["simulator"])
            local["simulator"].update({"duration_s": float(arguments["duration_s"]), "dt_s": float(arguments["dt_s"])})
            local["objects"][vehicle] = {
                "kind": "satellite",
                "runtime_profile": "trajectory_only",
                "specs": initial["specs"],
                "initial_state": initial["initial_state"],
            }
            local["metadata"]["planetary_handoff_digests"][vehicle] = packet["sha256"]
        identity = semantic_digest(local["metadata"]["planetary_handoff_digests"])[:12]
        local["scenario_name"] = f"encounter_{local['simulator']['central_body']}_{identity}"
        local["outputs"]["output_dir"] = f"outputs/{local['scenario_name']}"
        rotation_path = arguments.get("rotation_path")
        if rotation_path:
            rotation = handler.path_policy.resolve_read(rotation_path, kind="file")
            if local["simulator"]["central_body"] == "earth":
                raise ValueError("Earth consumers use the Earth frame contract.")
            local["simulator"].setdefault("planetary", {}).update(
                gravity_frame={"model": "resource", "data_path": str(rotation)},
                atmosphere_frame={"model": "resource", "data_path": str(rotation)},
            )
        encoded = json.dumps(local, sort_keys=True, allow_nan=False).encode("utf-8")
        consumer = load_simulation_yaml_bytes(
            encoded,
            source_path=problem.path,
            path_policy=_resource_policy(handler, problem.path),
        )
        for vehicle, packet in sorted(event["handoffs"].items()):
            verify_consumer_initial_conditions(plans[vehicle], packet, consumer, earth_axes=earth_axes)
        output_path = _write_json(
            handler,
            arguments["output_path"],
            local,
            resource_plan={
                **_resource_plan(problem),
                "handoff_count": len(event["handoffs"]),
                "object_count": len(local["objects"]),
                "output_bytes": _json_size(local),
            },
        )
        return {
            "status": "completed",
            "problem_sha256": problem.source_digest,
            "solution_sha256": solution_digest,
            "output_path": str(output_path),
            "scenario_sha256": semantic_digest(local),
            "scenario": local,
            "event": str(arguments["event"]),
            "handoff_digests": dict(local["metadata"]["planetary_handoff_digests"]),
            "hidden_truth_visible": False,
            "execution_authorized_outputs": False,
            "non_claims": [
                "Materialization writes a passive receiving scenario and does not execute it.",
                "The receiving scenario remains subject to normal scenario validation before execution.",
            ],
        }

    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        evidence=lambda _result: {"complete": True, "empty": False, "truncated": False},
    )


def call_planetary_tool(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Event | None = None,
    progress: Any | None = None,
) -> dict[str, Any] | None:
    """Dispatch one planetary MCP contract, returning ``None`` for other tools."""

    if contract.tool_id not in PLANETARY_TOOL_IDS:
        return None
    if contract.tool_id == PLANETARY_TOOL_IDS[0]:
        return _inspect(handler, contract, arguments)
    if contract.tool_id == PLANETARY_TOOL_IDS[1]:
        return _validate(handler, contract, arguments)
    if contract.tool_id == PLANETARY_TOOL_IDS[2]:
        return _run(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
    if contract.tool_id == PLANETARY_TOOL_IDS[3]:
        return _replay(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
    if contract.tool_id == PLANETARY_TOOL_IDS[4]:
        return _export_handoff(handler, contract, arguments)
    if contract.tool_id == PLANETARY_TOOL_IDS[5]:
        return _materialize_handoff(handler, contract, arguments)
    if contract.tool_id == PLANETARY_TOOL_IDS[6]:
        return _validate_mars_ascent(handler, contract, arguments)
    if contract.tool_id == PLANETARY_TOOL_IDS[7]:
        return _run_mars_ascent(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
    if contract.tool_id == PLANETARY_TOOL_IDS[8]:
        return _replay_mars_ascent(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
    if contract.tool_id == PLANETARY_TOOL_IDS[9]:
        return _materialize_mars_coast(handler, contract, arguments)
    if contract.tool_id == PLANETARY_TOOL_IDS[10]:
        return _validate_mars_insertion(handler, contract, arguments)
    if contract.tool_id == PLANETARY_TOOL_IDS[11]:
        return _run_mars_insertion(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
    if contract.tool_id == PLANETARY_TOOL_IDS[12]:
        return _replay_mars_insertion(handler, contract, arguments)
    if contract.tool_id == PLANETARY_TOOL_IDS[13]:
        return _validate_mars_climate(handler, contract, arguments)
    return _import_mars_climate(handler, contract, arguments)


dispatch = call_planetary_tool


__all__ = [
    "CONTRACTS",
    "PLANETARY_TOOL_CONTRACTS",
    "PLANETARY_TOOL_IDS",
    "call_planetary_tool",
    "dispatch",
]
