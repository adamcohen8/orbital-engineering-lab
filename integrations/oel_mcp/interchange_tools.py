"""Bounded MCP adapters for OEL's offline data-interchange surface.

The data-IO package owns file syntax, normalization, receipts and scenario
composition.  This module only binds those operations to the MCP path and
approval boundaries.  The review-fit operation delegates its OGP estimator to
the existing owner after a host-computed, bounded fit budget is enforced.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

from integrations.oel_mcp.base_handlers import require_file_size
from integrations.oel_mcp.contracts import (
    HANDLING_SCHEMA,
    MAX_REVIEW_STORE_BYTES,
    ToolContract,
    handling_properties,
    object_schema,
)
from integrations.oel_mcp.execution import secure_staged_file

MAX_IO_FILE_BYTES = 64 * 1024 * 1024
MAX_IO_OPTIONS_BYTES = 512 * 1024
MAX_TABLE_ROWS = 200_000
MAX_MEASUREMENT_ROWS = 200_000
MAX_IO_TOTAL_BYTES = 1_000_000_000
MAX_IO_FILE_COUNT = 20_000
MAX_IO_OUTPUT_BYTES = 256 * 1024 * 1024
MAX_FIT_REVIEW_SAMPLES = 10_000
MAX_FIT_REVIEW_NFEV = 24
MAX_FIT_REVIEW_WORK_UNITS = 2_000_000
FIT_REVIEW_WORK_MULTIPLIER = 8


_HANDLING = {"type": "object", "properties": dict(HANDLING_SCHEMA["properties"]),
             "required": list(HANDLING_SCHEMA["required"]), "additionalProperties": False}


def _result_schema() -> dict[str, Any]:
    return {"type": "object", "additionalProperties": True}


def _path_property(*, max_length: int = 4096) -> dict[str, Any]:
    return {"type": "string", "minLength": 1, "maxLength": max_length}


def _options_property() -> dict[str, Any]:
    # Keep the public schema closed at the MCP boundary as well as in the
    # data-IO owner.  In particular, no caller-controlled import/driver URI or
    # plugin key can be smuggled through an otherwise opaque options mapping.
    return {
        "type": "object",
        "maxProperties": 48,
        "properties": {
            "context": {"type": ["object", "null"], "maxProperties": 64, "additionalProperties": True},
            "column_mapping": {"type": ["object", "null"], "maxProperties": 16, "additionalProperties": {"type": "string", "maxLength": 160}},
            "provider_profile": {"type": "string", "enum": ["celestrak-gp", "spacetrack-gp"]},
            "object_id": {"type": ["string", "null"], "maxLength": 160},
            "body_frame": {"type": ["string", "null"], "maxLength": 160},
            "frame": {"type": ["string", "null"], "maxLength": 160},
            "derive_velocity": {"type": "boolean"},
            "epochs_utc": {"type": "array", "minItems": 1, "maxItems": 100_000, "items": {"type": "string", "maxLength": 160}},
            "target_id": {"type": ["integer", "null"]},
            "center_id": {"type": ["integer", "null"]},
            "instrument_id": {"type": ["integer", "null"]},
            "clock_id": {"type": ["integer", "null"]},
            "kernels": {"type": "array", "minItems": 1, "maxItems": 16, "items": _path_property()},
            "segment_index": {"type": "integer", "minimum": 0},
            "sample_index": {"type": "integer", "minimum": 0},
            "version": {"type": "string", "maxLength": 32},
            "target_center": {"type": ["string", "null"], "maxLength": 160},
            "spice_target_frame": {"type": ["string", "null"], "maxLength": 160},
            "target_frame": {"type": ["string", "null"], "maxLength": 160},
            "eop_path": {"type": ["string", "null"], "maxLength": 4096},
            "maneuvers": {"type": "array", "maxItems": 10_000, "items": {}},
            "satellite_id": {"type": ["string", "null"], "maxLength": 160},
            "time_system": {"type": ["string", "null"], "maxLength": 32},
            "reference_trajectory": {"type": ["string", "null"], "maxLength": 4096},
            "reference_format": {"type": ["string", "null"], "maxLength": 80},
        },
        "additionalProperties": False,
    }


def _input(properties: dict[str, Any], *, required: tuple[str, ...]) -> dict[str, Any]:
    return object_schema(handling_properties(properties), required=(*required, "handling"))


def _read_contract(
    tool_id: str,
    title: str,
    description: str,
    properties: dict[str, Any],
    required: tuple[str, ...],
    *,
    oel_api: str,
    data_classes: tuple[str, ...] = ("offline_data",),
) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class="R0_read",
        oel_api=oel_api,
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=data_classes,
        writes=False,
        input_schema=_input(properties, required=required),
        result_schema=_result_schema(),
        limits={"local_only": True, "simulation_executed": False},
    )


def _write_contract(
    tool_id: str,
    title: str,
    description: str,
    properties: dict[str, Any],
    required: tuple[str, ...],
    *,
    oel_api: str,
    data_classes: tuple[str, ...] = ("offline_data",),
    executes: bool = False,
    limits: Mapping[str, Any] | None = None,
) -> ToolContract:
    properties = {**properties, "approval": _APPROVAL}
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class="R2_execute" if executes else "R1_write",
        oel_api=oel_api,
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=("public_local",),
        data_classes=data_classes,
        writes=True,
        executes=executes,
        input_schema=_input(properties, required=required + ("approval",)),
        result_schema=_result_schema(),
        limits={
            "local_only": True,
            "simulation_executed": False,
            **({"propagator_executed": True} if executes else {}),
            **dict(limits or {}),
        },
    )


_APPROVAL = {
    "type": "object",
    "properties": {
        "approval_id": {"type": "string", "minLength": 1, "maxLength": 120},
        # Match the shared public approval schema.  The handler still binds
        # this write contract to ``scope=write`` during authorization.
        "scope": {"type": "string", "enum": ["trust", "write", "execute"]},
        "operation_id": {
            "type": "string", "minLength": 1, "maxLength": 160,
            "pattern": "^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$",
        },
    },
    "required": ["approval_id", "scope"],
    "additionalProperties": False,
}


_FORMAT = {"type": "string", "minLength": 1, "maxLength": 80}
_FORMAT_LIST = {"type": "array", "items": _FORMAT, "minItems": 1, "maxItems": 16}
_OBJECT_ID = {"type": "string", "minLength": 1, "maxLength": 160}
_OBJECT_IDS = {"type": "array", "items": _OBJECT_ID, "minItems": 1, "maxItems": 64}


INTERCHANGE_CONTRACTS: tuple[ToolContract, ...] = (
    _read_contract(
        "oel.io.formats.v1", "Discover OEL data-IO formats",
        "List public offline interchange profiles, dependencies, limits and supported operations.",
        {}, (), oel_api="sim.data_io.registry.capability_catalog",
    ),
    _read_contract(
        "oel.io.inspect.v1", "Inspect an offline OEL data file",
        "Read a bounded file through an explicit OEL data-IO format without executing a study.",
        {"path": _path_property(), "format": _FORMAT, "options": _options_property()},
        ("path", "format"), oel_api="sim.data_io.api.read_data",
    ),
    _write_contract(
        "oel.io.convert.v1", "Convert an offline OEL data file",
        "Convert a bounded offline file through an explicit input and output profile with a new receipt.",
        {"source": _path_property(), "output": _path_property(), "input_format": _FORMAT,
         "output_format": _FORMAT, "options": _options_property()},
        ("source", "output", "input_format", "output_format"), oel_api="sim.data_io.api.convert",
    ),
    _write_contract(
        "oel.io.export_review.v1", "Export selected completed-run evidence",
        "Serialize a selected completed review arc to a public offline format without rerunning it.",
        {"completed_run": _path_property(), "output": _path_property(), "format": _FORMAT,
         "object_id": {"type": ["string", "null"], "maxLength": 160},
         "start_s": {"type": ["number", "null"]}, "stop_s": {"type": ["number", "null"]},
         "sample_index": {"type": ["integer", "null"], "minimum": 0},
         "final": {"type": "boolean", "default": False}, "options": _options_property()},
        ("completed_run", "output", "format"), oel_api="sim.data_io.api.export_review",
        data_classes=("run_evidence", "offline_data"),
    ),
    _write_contract(
        "oel.io.export_table.v1", "Export a bounded review table",
        "Run a read-only bounded SELECT against completed review evidence and write CSV, JSON or Parquet.",
        {"completed_run": _path_property(), "output": _path_property(), "query": {"type": "string", "minLength": 1, "maxLength": 100_000},
         "format": {"type": "string", "enum": ["csv", "json", "parquet"], "default": "json"},
         "max_rows": {"type": "integer", "minimum": 1, "maximum": MAX_TABLE_ROWS, "default": 200_000},
         "decimal_places": {"type": ["integer", "null"], "minimum": 0, "maximum": 15},
         "column_decimal_places": {"type": ["object", "null"], "maxProperties": 128, "additionalProperties": {"type": "integer", "minimum": 0, "maximum": 15}}},
        ("completed_run", "output", "query"), oel_api="sim.data_io.tables.export_review_table",
        data_classes=("run_evidence", "offline_data"),
    ),
    _read_contract(
        "oel.io.object_describe_import.v1", "Plan an object import",
        "Inspect object-import requirements and promotion disposition without writing or executing a scenario.",
        {"source": _path_property(), "format": _FORMAT, "object_id": {"type": ["string", "null"], "maxLength": 160},
         "sample_index": {"type": "integer", "minimum": 0, "default": 0}, "options": _options_property()},
        ("source", "format"), oel_api="sim.data_io.objects.describe_import",
        data_classes=("offline_data", "scenario_config"),
    ),
    _write_contract(
        "oel.io.object_import.v1", "Import an object into a scenario",
        "Import and safely compose one selected offline object into a new validated scenario; never execute it.",
        {"source": _path_property(), "output": _path_property(), "format": _FORMAT,
         "scenario_name": {"type": "string", "minLength": 1, "maxLength": 160},
         "run_output": _path_property(), "duration_s": {"type": ["number", "null"], "exclusiveMinimum": 0},
         "step_s": {"type": ["number", "null"], "exclusiveMinimum": 0}, "object_id": {"type": ["string", "null"], "maxLength": 160},
         "sample_index": {"type": "integer", "minimum": 0, "default": 0}, "into": {"type": ["string", "null"], "maxLength": 4096},
         "target_object_id": {"type": ["string", "null"], "maxLength": 160}, "replace": {"type": "boolean", "default": False},
         "allow_model_change": {"type": "boolean", "default": False}, "options": _options_property()},
        ("source", "output", "format", "scenario_name", "run_output"),
        oel_api="sim.data_io.objects.create_scenario", data_classes=("offline_data", "scenario_config"),
    ),
    _read_contract(
        "oel.io.object_describe_export.v1", "Plan an object export",
        "Inspect available orbital, evidence and continuation exports for a completed source.",
        {"source": _path_property(), "object_id": {"type": ["string", "null"], "maxLength": 160},
         "source_kind": {"type": "string", "enum": ["auto", "review", "tracking-od"], "default": "auto"}},
        ("source",), oel_api="sim.data_io.objects.describe_export",
        data_classes=("run_evidence", "offline_data"),
    ),
    _write_contract(
        "oel.io.object_export.v1", "Export a completed object or continuation product",
        "Export one selected object, satellite checkpoint, or atomic snapshot with source-bound provenance.",
        {"source": _path_property(), "output": _path_property(), "format": _FORMAT,
         "object_id": {"type": ["string", "null"], "maxLength": 160}, "object_ids": {"type": ["array", "null"], "items": _OBJECT_ID, "minItems": 1, "maxItems": 64},
         "sample_index": {"type": ["integer", "null"], "minimum": 0}, "final": {"type": "boolean", "default": False},
         "source_kind": {"type": "string", "enum": ["auto", "review", "tracking-od"], "default": "auto"},
         "options": _options_property()},
        ("source", "output", "format"), oel_api="sim.data_io.objects.export_object",
        data_classes=("run_evidence", "offline_data", "handoff_product"),
    ),
    _write_contract(
        "oel.io.object_materialize_continuation.v1", "Materialize a continuation product",
        "Write and safely validate an ONP scenario from a satellite checkpoint or atomic snapshot without executing it.",
        {"source": _path_property(), "output": _path_property(), "format": {"type": "string", "enum": ["satellite-checkpoint", "snapshot"]},
         "scenario_name": {"type": "string", "minLength": 1, "maxLength": 160}, "run_output": _path_property(),
         "duration_s": {"type": "number", "exclusiveMinimum": 0}, "step_s": {"type": "number", "exclusiveMinimum": 0},
         "trust_plugins": {"type": "boolean", "default": False}},
        ("source", "output", "format", "scenario_name", "run_output", "duration_s", "step_s"),
        oel_api="sim.data_io.objects.materialize_continuation", data_classes=("handoff_product", "scenario_config"),
    ),
    _read_contract(
        "oel.io.sample.v1", "Sample an offline trajectory",
        "Sample one bounded trajectory state with OEL's prescribed Hermite interpolator; no simulation is executed.",
        {"source": _path_property(), "format": _FORMAT, "time_s": {"type": "number"},
         "max_gap_s": {"type": "number", "exclusiveMinimum": 0}, "options": _options_property()},
        ("source", "format", "time_s", "max_gap_s"), oel_api="sim.data_io.trajectory.TrajectorySampler",
    ),
    _write_contract(
        "oel.io.materialize.v1", "Materialize an offline state scenario",
        "Create and safely validate an ordinary ONP/OGP scenario from selected offline data without executing it.",
        {"source": _path_property(), "output": _path_property(), "format": _FORMAT,
         "scenario_name": {"type": "string", "minLength": 1, "maxLength": 160}, "run_output": _path_property(),
         "duration_s": {"type": "number", "exclusiveMinimum": 0}, "step_s": {"type": "number", "exclusiveMinimum": 0},
         "start_epoch": {"type": ["string", "null"], "maxLength": 160}, "options": _options_property()},
        ("source", "output", "format", "scenario_name", "run_output", "duration_s", "step_s"),
        oel_api="sim.data_io.materialize.materialize_scenario", data_classes=("offline_data", "scenario_config"),
    ),
    _write_contract(
        "oel.io.fit_review.v1", "Run a bounded review-arc fit to OGP mean elements",
        "Run the existing bounded OGP estimator on saved review evidence and publish encoded residual evidence; this executes a local fit but never executes a study scenario.",
        {"completed_run": _path_property(), "output_dir": _path_property(), "template": _path_property(),
         "template_format": {"type": "string", "enum": ["omm-kvn", "omm-xml", "tle", "gp-json", "gp-csv"], "default": "omm-kvn"},
         "object_id": {"type": ["string", "null"], "maxLength": 160}, "fit_until_s": {"type": "number"},
         "max_position_rms_m": {"type": "number", "exclusiveMinimum": 0},
         "max_velocity_rms_m_s": {"type": "number", "exclusiveMinimum": 0},
         "formats": _FORMAT_LIST, "max_nfev": {"type": "integer", "minimum": 1, "maximum": MAX_FIT_REVIEW_NFEV, "default": MAX_FIT_REVIEW_NFEV},
         "estimate_bstar": {"type": "boolean", "default": False}, "options": _options_property()},
        ("completed_run", "output_dir", "template", "fit_until_s", "max_position_rms_m", "max_velocity_rms_m_s"),
        oel_api="sim.data_io.fit.fit_review_catalog", data_classes=("run_evidence", "offline_data", "fit_evidence"),
        executes=True,
        limits={
            "max_samples": MAX_FIT_REVIEW_SAMPLES,
            "max_nfev": MAX_FIT_REVIEW_NFEV,
            "max_work_units": MAX_FIT_REVIEW_WORK_UNITS,
        },
    ),
    _write_contract(
        "oel.io.export_assessment.v1", "Export a saved conjunction assessment",
        "Serialize one problem-bound completed assessment to CDM without recomputing or executing it.",
        {"evidence": _path_property(), "problem": _path_property(), "output": _path_property(),
         "initial_epoch": {"type": "string", "minLength": 1, "maxLength": 160},
         "format": {"type": "string", "enum": ["cdm-kvn", "cdm-xml"], "default": "cdm-kvn"}},
        ("evidence", "problem", "output", "initial_epoch"), oel_api="sim.data_io.products.cdm_from_assessment",
        data_classes=("offline_data", "assessment_evidence"),
    ),
    _write_contract(
        "oel.io.export_measurements.v1", "Export saved measurements",
        "Serialize bounded reduced-geometric measurement rows to TDM with explicit station and object identities.",
        {"source": _path_property(), "output": _path_property(), "station_id": _OBJECT_ID, "object_id": _OBJECT_ID,
         "format": {"type": "string", "enum": ["tdm-kvn", "tdm-xml"], "default": "tdm-kvn"}},
        ("source", "output", "station_id", "object_id"), oel_api="sim.data_io.products.tdm_from_measurements",
        data_classes=("offline_data", "measurement_evidence"),
    ),
    _write_contract(
        "oel.io.export_maneuvers.v1", "Export historical maneuvers",
        "Serialize selected completed-run impulsive maneuver evidence to OPM without authorizing execution.",
        {"completed_run": _path_property(), "output": _path_property(), "object_id": _OBJECT_ID,
         "sample_index": {"type": "integer", "minimum": 0, "default": 0},
         "format": {"type": "string", "enum": ["opm-kvn", "opm-xml"], "default": "opm-kvn"}},
        ("completed_run", "output", "object_id"), oel_api="sim.data_io.products.opm_from_review_maneuvers",
        data_classes=("run_evidence", "offline_data"),
    ),
)


INTERCHANGE_TOOL_IDS = tuple(contract.tool_id for contract in INTERCHANGE_CONTRACTS)
CONTRACTS = INTERCHANGE_CONTRACTS


def _authorized_options(handler: Any, options: Any) -> dict[str, Any]:
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("options must be an object.")
    raw = dict(options)
    if len(json.dumps(raw, default=str).encode()) > MAX_IO_OPTIONS_BYTES:
        raise ValueError("options exceeds the bounded MCP size limit.")

    def reject_unbound_controls(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                lowered = str(key).lower()
                if any(token in lowered for token in ("driver_uri", "import_path", "module", "plugin_uri", "loader")):
                    raise ValueError("Adapter options cannot supply import, loader, driver, or plugin controls.")
                reject_unbound_controls(item)
        elif isinstance(value, list):
            for item in value:
                reject_unbound_controls(item)

    reject_unbound_controls(raw)
    from sim.data_io.api import _options

    options = _options(raw)
    # The API treats these as source files.  Resolve and stat every one before
    # handing the mapping to a path-facing parser.
    for key in ("eop_path", "reference_trajectory"):
        if options.get(key):
            source = handler.path_policy.resolve_read(options[key], kind="file")
            require_file_size(source, maximum=MAX_IO_FILE_BYTES)
            options[key] = str(source)
    if options.get("kernels"):
        resolved = []
        for item in options["kernels"]:
            source = handler.path_policy.resolve_read(item, kind="file")
            require_file_size(source, maximum=MAX_IO_FILE_BYTES)
            resolved.append(str(source))
        options["kernels"] = resolved
    return options


def _authorized_file(
    handler: Any,
    value: Any,
    *,
    maximum: int = MAX_IO_FILE_BYTES,
    sidecar_maximum: int = MAX_IO_OPTIONS_BYTES,
) -> Path:
    source = handler.path_policy.resolve_read(value, kind="file")
    require_file_size(source, maximum=maximum)
    # Keep a descriptor-bound identity check at the boundary.  Downstream
    # data-IO owners repeat their own source-receipt checks after parsing.
    handler.path_policy.authorized_file_record(source, maximum=maximum)
    sidecar = Path(str(source) + ".receipt.json")
    if sidecar.exists():
        handler.path_policy.authorized_file_record(sidecar, maximum=sidecar_maximum)
    return source


def _authorized_directory(handler: Any, value: Any) -> Path:
    source = handler.path_policy.resolve_read(value, kind="directory")
    return source


def _rewrite_receipt(staging: Path, target: Path, replacements: Mapping[str, str] | None = None) -> None:
    receipt = staging.with_name(staging.name + ".receipt.json")
    if not receipt.is_file():
        return
    try:
        value = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    value = _rewrite_paths(value, staging, target, replacements or {})
    receipt.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rewrite_paths(value: Any, staging: Path, target: Path, replacements: Mapping[str, str] | None = None) -> Any:
    stage = str(staging)
    final = str(target)
    if isinstance(value, str):
        mapped = value
        for source, destination in (replacements or {}).items():
            if mapped == source or mapped.startswith(source + os.sep):
                mapped = destination + mapped[len(source):]
                continue
            # Interchange product envelopes commonly store source artifacts
            # relative to the output file. Resolve those bounded relative
            # names against the producer's staging file, then emit the same
            # relative shape from the published logical output file.
            if not Path(mapped).is_absolute():
                try:
                    candidate = (staging.parent / mapped).resolve()
                    source_path = Path(source).expanduser().resolve()
                    destination_path = Path(destination).expanduser()
                    suffix = candidate.relative_to(source_path)
                except (OSError, ValueError):
                    continue
                mapped = os.path.relpath(destination_path / suffix, start=target.parent)
        return final + mapped[len(stage):] if mapped == stage or mapped.startswith(stage + os.sep) else mapped
    if isinstance(value, dict):
        return {key: _rewrite_paths(item, staging, target, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_paths(item, staging, target, replacements) for item in value]
    return value


def _rewrite_result(value: Any, *, staging: Path | None = None, target: Path | None = None,
                    replacements: Mapping[str, str] | None = None) -> Any:
    """Rewrite private snapshot/staging names in a producer result."""
    if staging is None or target is None:
        # A no-op call keeps this helper useful for read-only operations.
        if not replacements:
            return value
        dummy = Path("/__oel_no_staging__")
        return _rewrite_paths(value, dummy, dummy, replacements)
    return _rewrite_paths(value, staging, target, replacements)


def _logical_identity(handler: Any, path: str | Path) -> dict[str, Any]:
    logical, record = handler.path_policy.authorized_file_record(path, maximum=MAX_IO_FILE_BYTES)
    return {"path": str(logical), "sha256": str(record["sha256"]), "size_bytes": int(record["bytes"])}


def _enforce_io_resource_ceiling(
    handler: Any,
    metrics: Mapping[str, Any],
    *,
    output_bytes: int | None = None,
) -> None:
    enforce = getattr(handler, "_enforce_approval_resource_ceiling", None)
    if enforce is None:
        return
    # The public handler wraps this trusted plan under ``resource_plan`` for
    # the configured grant store.  Output is bounded again from the actual
    # staged file before publication.
    plan = {**dict(metrics), "max_output_bytes": MAX_IO_OUTPUT_BYTES}
    if output_bytes is not None:
        plan["output_bytes"] = int(output_bytes)
    enforce(plan)


def _check_staged_output(path: Path) -> None:
    if not path.is_file():
        raise ValueError("Data-IO producer did not create its staged output file.")
    require_file_size(path, maximum=MAX_IO_OUTPUT_BYTES)


def _check_and_enforce_staged_output(handler: Any, metrics: Mapping[str, Any], path: Path) -> None:
    _check_staged_output(path)
    _enforce_io_resource_ceiling(handler, metrics, output_bytes=path.stat().st_size)


def _fit_review_resource_plan(
    completed_run: Path,
    *,
    object_id: str | None,
    fit_until_s: float,
    max_nfev: int,
    format_count: int,
    eop_series: Any | None,
) -> dict[str, Any]:
    """Build the trusted fit budget before the OGP estimator is called.

    ``fit_review_catalog`` performs the authoritative fit and acceptance gates,
    but the MCP host must know the selected sample count and evaluation bound
    before granting a bounded execution approval.  Keep this preparation in
    the adapter so caller-provided ``max_nfev`` cannot silently become an
    unbounded solver budget.
    """

    from sim.data_io.contracts import DataIOError
    from sim.data_io.review import read_review
    from sim.data_io.time import review_elapsed_si_seconds
    from sim.data_io.trajectory import transform_trajectory

    if isinstance(max_nfev, bool) or not isinstance(max_nfev, int) or not 1 <= max_nfev <= MAX_FIT_REVIEW_NFEV:
        raise DataIOError(f"max_nfev must be an integer in [1,{MAX_FIT_REVIEW_NFEV}].")
    if isinstance(format_count, bool) or not isinstance(format_count, int) or format_count < 1:
        raise DataIOError("At least one fitted output format is required.")

    selection = read_review(completed_run, object_id=object_id)
    trajectory = transform_trajectory(selection.trajectory, "TEME", eop_series=eop_series)
    sample_count = len(trajectory.times_s)
    if sample_count > MAX_FIT_REVIEW_SAMPLES:
        raise DataIOError(
            f"Review fit is limited to {MAX_FIT_REVIEW_SAMPLES:,} samples; select a bounded arc."
        )
    fit_until_si_s, = review_elapsed_si_seconds(trajectory.epoch, [float(fit_until_s)])
    fit_sample_count = sum(float(time_s) <= fit_until_si_s for time_s in trajectory.times_s)
    holdout_sample_count = sample_count - fit_sample_count
    if fit_sample_count < 6 or holdout_sample_count < 3:
        raise DataIOError("Fitting requires at least six fit and three untouched holdout samples.")

    estimated_residual_evaluations = int(max_nfev) * int(fit_sample_count)
    estimated_work_units = int(max_nfev) * int(sample_count) * FIT_REVIEW_WORK_MULTIPLIER
    if estimated_work_units > MAX_FIT_REVIEW_WORK_UNITS:
        raise DataIOError(
            "Review fit resource estimate exceeds the bounded MCP fit work budget of "
            f"{MAX_FIT_REVIEW_WORK_UNITS:,} units."
        )
    return {
        "resource_profile": "laptop-safe",
        "operation": "fit_review",
        "sample_count": int(sample_count),
        "max_samples": MAX_FIT_REVIEW_SAMPLES,
        "fit_sample_count": int(fit_sample_count),
        "holdout_sample_count": int(holdout_sample_count),
        "format_count": int(format_count),
        "max_nfev": int(max_nfev),
        "estimated_residual_evaluations": estimated_residual_evaluations,
        "estimated_encoded_samples": int(sample_count) * int(format_count),
        "estimated_work_units": estimated_work_units,
        "work_budget": MAX_FIT_REVIEW_WORK_UNITS,
        "action": "proceed",
        "estimate_only": True,
        "qualification": "planning_estimate_not_measured",
    }


def _rewrite_staged_tree(
    root: Path,
    *,
    replacements: Mapping[str, str] | None = None,
    maximum_total_bytes: int = MAX_IO_OUTPUT_BYTES,
) -> None:
    """Rewrite path-bearing JSON/YAML artifacts before a directory publish."""

    total = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        size = path.stat().st_size
        total += size
        if total > maximum_total_bytes:
            raise ValueError("Data-IO output exceeds the bounded artifact-size limit.")
        if path.suffix.lower() not in {".json", ".yaml", ".yml"}:
            continue
        raw = path.read_bytes()
        if path.suffix.lower() == ".json":
            try:
                value = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                value = None
        else:
            try:
                import yaml
            except ImportError:
                value = None
            else:
                try:
                    value = yaml.safe_load(raw.decode("utf-8"))
                except (UnicodeDecodeError, yaml.YAMLError):
                    value = None
        if value is not None:
            rewritten = _rewrite_paths(value, path, path, replacements or {})
            if path.suffix.lower() == ".json":
                text = json.dumps(rewritten, indent=2, sort_keys=True) + "\n"
            else:
                import yaml

                text = yaml.safe_dump(rewritten, sort_keys=False)
        else:
            text = raw.decode("utf-8")
            for source, destination in (replacements or {}).items():
                text = text.replace(str(source), str(destination))
        path.write_text(text, encoding="utf-8")


def _copy_private_tree(source: Path, destination: Any) -> None:
    """Copy a private producer tree into a secure staging root."""

    total = 0
    files = 0
    for path in source.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(source)
        size = path.stat().st_size
        total += size
        files += 1
        if files > MAX_IO_FILE_COUNT or total > MAX_IO_OUTPUT_BYTES:
            raise ValueError("Data-IO output exceeds the bounded artifact-size limit.")
        destination.write_bytes(relative, path.read_bytes())


def _all_authorized_files(
    handler: Any,
    root: Path,
    *,
    maximum: int = MAX_REVIEW_STORE_BYTES,
) -> list[Path]:
    """Enumerate a bounded tree while rejecting symlink entries."""
    files: list[Path] = []
    for current, dirs, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in list(dirs):
            candidate = current_path / name
            if candidate.is_symlink():
                raise PermissionError("Review source contains a symlinked directory.")
        for name in names:
            candidate = current_path / name
            if candidate.is_symlink():
                raise PermissionError("Review source contains a symlinked file.")
            if not candidate.is_file():
                continue
            if len(files) >= MAX_IO_FILE_COUNT:
                raise ValueError("Authorized review source exceeds the file-count limit.")
            _authorized_file(handler, candidate, maximum=maximum, sidecar_maximum=maximum)
            files.append(candidate)
    return files


@contextmanager
def _snapshot_file_inputs(handler: Any, paths: tuple[str | Path, ...], options: dict[str, Any] | None = None):
    """Snapshot files and path-bearing options before a path-only data-IO owner reads them."""
    normalized = dict(options or {})
    logical_paths: list[Path] = []
    for value in paths:
        if value:
            logical_paths.append(_authorized_file(handler, value))
    for key in ("eop_path", "reference_trajectory"):
        value = normalized.get(key)
        if value:
            logical_paths.append(_authorized_file(handler, value))
    for value in normalized.get("kernels", ()) or ():
        logical_paths.append(_authorized_file(handler, value))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in logical_paths:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    with ExitStack() as stack:
        mapping: dict[str, str] = {}
        snapshots: dict[Path, Path] = {}
        for logical in unique:
            sibling = Path(str(logical) + ".receipt.json")
            relative = [logical.name]
            if sibling.is_file():
                _authorized_file(handler, sibling, maximum=MAX_IO_OPTIONS_BYTES, sidecar_maximum=MAX_IO_OPTIONS_BYTES)
                relative.append(sibling.name)
            _logical_root, snapshot_root = stack.enter_context(
                handler.path_policy.snapshot_read_files(
                    logical.parent,
                    relative,
                    maximum_file_bytes=MAX_IO_FILE_BYTES,
                    maximum_total_bytes=MAX_IO_FILE_BYTES * 2,
                    optional=False,
                )
            )
            snapshots[logical] = snapshot_root / logical.name
            mapping[str(snapshot_root / logical.name)] = str(logical)
            mapping[str((snapshot_root / logical.name).resolve())] = str(logical)
            if sibling.is_file():
                mapping[str(snapshot_root / sibling.name)] = str(sibling)
                mapping[str((snapshot_root / sibling.name).resolve())] = str(sibling)
        def substitute(value: Any) -> Any:
            if isinstance(value, str):
                return str(snapshots.get(Path(value), value))
            if isinstance(value, list):
                return [substitute(item) for item in value]
            if isinstance(value, dict):
                return {key: substitute(item) for key, item in value.items()}
            return value
        normalized = substitute(normalized)
        source_values = tuple(snapshots.get(path, path) for path in [Path(p).resolve() for p in paths if p])
        copied_files = [
            item
            for snapshot in snapshots.values()
            for item in snapshot.parent.rglob("*")
            if item.is_file()
        ]
        total_bytes = sum(path.stat().st_size for path in copied_files)
        yield source_values, normalized, mapping, {
            "input_bytes": int(total_bytes),
            "input_file_count": len(copied_files),
        }


@contextmanager
def _snapshot_directory_input(handler: Any, value: str | Path):
    logical = _authorized_directory(handler, value)
    files = _all_authorized_files(handler, logical, maximum=MAX_REVIEW_STORE_BYTES)
    relative = [path.relative_to(logical) for path in files]
    with handler.path_policy.snapshot_read_files(
        logical,
        relative,
        maximum_file_bytes=MAX_REVIEW_STORE_BYTES,
        maximum_total_bytes=MAX_IO_TOTAL_BYTES,
        optional=False,
    ) as (_logical_root, snapshot_root):
        mapping = {str(snapshot_root): str(logical), str(snapshot_root.resolve()): str(logical)}
        for path in files:
            snapshot_path = snapshot_root / path.relative_to(logical)
            mapping[str(snapshot_path)] = str(path)
            mapping[str(snapshot_path.resolve())] = str(path)
        total_bytes = sum(path.stat().st_size for path in snapshot_root.rglob("*") if path.is_file())
        yield snapshot_root, mapping, {
            "input_bytes": int(total_bytes),
            "input_file_count": len(files),
        }


@contextmanager
def _snapshot_any_input(handler: Any, value: str | Path):
    logical = handler.path_policy.resolve_read(value, kind="any")
    if logical.is_dir():
        with _snapshot_directory_input(handler, logical) as item:
            yield item
        return
    with _snapshot_file_inputs(handler, (logical,)) as (paths, _options, mapping, metrics):
        yield paths[0], mapping, metrics


def _summary(value: Any) -> dict[str, Any]:
    from sim.data_io.contracts import AttitudeHistory, Trajectory

    if isinstance(value, Trajectory):
        return {"object_id": value.object_id, "frame": value.frame, "center": value.center,
                "samples": len(value.times_s), "coverage_s": [float(value.times_s[0]), float(value.times_s[-1])],
                "covariance_samples": 0 if value.covariances is None else len(value.covariances)}
    if isinstance(value, AttitudeHistory):
        return {"object_id": value.object_id, "reference_frame": value.reference_frame,
                "body_frame": value.body_frame, "samples": len(value.times_s),
                "angular_rates": value.rates_rad_s is not None}
    if isinstance(value, list):
        return {"objects": [r.object_id for r in value], "records": len(value)}
    if hasattr(value, "segments"):
        previews, total = [], 0
        for segment in value.segments:
            rows = segment["observations"] if isinstance(segment, dict) else getattr(segment, "states", getattr(segment, "observations", ()))
            metadata = segment["metadata"] if isinstance(segment, dict) else asdict(segment.metadata)
            total += len(rows)
            if len(previews) < 5:
                previews.append({"metadata": metadata, "rows": len(rows)})
        return {"segment_count": len(value.segments), "row_count": total, "segment_preview": previews}
    if hasattr(value, "records"):
        return {"kind": value.kind, "version": value.version, "record_count": len(value.records),
                "observation_types": value.observation_types, "header_line_count": len(value.header)}
    if isinstance(value, dict):
        return {"schema": value.get("schema"), "object_id": value.get("object_id"),
                "maneuver_count": len(value.get("maneuvers", []))}
    if is_dataclass(value):
        return asdict(value)
    raise ValueError("Unknown data model.")


def _bounded_measurement_count(value: Any) -> int:
    """Count native or reduced measurement rows before TDM serialization."""

    if isinstance(value, list):
        count = len(value)
    elif isinstance(value, dict):
        if "measurement_rows" in value:
            rows = value["measurement_rows"]
            if not isinstance(rows, list):
                raise ValueError("measurement_rows must be an array.")
            # The normalized tracking shape expands each component/vector pair
            # into one TDM observable, so bound the emitted row count rather
            # than only the number of source records.
            count = 0
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("measurement_rows entries must be objects.")
                components = row.get("components")
                vector = row.get("vector")
                if isinstance(components, list) and isinstance(vector, list):
                    count += max(len(components), len(vector))
                else:
                    count += 1
        else:
            rows = value.get("rows")
            if not isinstance(rows, list):
                raise ValueError("Measurement input requires a rows or measurement_rows array.")
            count = len(rows)
    else:
        raise ValueError("Measurement input must be a JSON array or object.")
    if count < 1:
        raise ValueError("Measurement input must contain at least one row.")
    if count > MAX_MEASUREMENT_ROWS:
        raise ValueError(
            f"Measurement export is limited to {MAX_MEASUREMENT_ROWS:,} emitted rows."
        )
    return count


class InterchangeOperations:
    """Dispatch methods for a central :class:`BaseOELMCPHandlers` instance."""

    @staticmethod
    def call(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event=None, progress=None) -> dict[str, Any] | None:
        operation = contract.tool_id.removeprefix("oel.io.").removesuffix(".v1")
        method = getattr(InterchangeOperations, "_" + operation, None)
        if method is None:
            return None
        return method(handler, contract, arguments)

    @staticmethod
    def _formats(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.data_io.registry import capability_catalog
            catalog = capability_catalog()
            # The CLI has several bounded post-processing commands that the
            # historical format registry predates.  Advertise their MCP
            # adapters here while leaving format ownership in ``sim.data_io``.
            operations = dict(catalog.get("operations", {}) or {})
            operations.update(
                {
                    "sample": "read only; bounded Hermite sample",
                    "export-assessment": "read saved problem-bound assessment and write CDM",
                    "export-measurements": "read reduced-geometric rows and write TDM",
                    "export-maneuvers": "read completed review maneuvers and write OPM",
                    "fit-review": dict(operations.get("fit-review", {}) or {}),
                }
            )
            catalog["operations"] = operations
            return catalog
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _inspect(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.data_io.api import read_data
            options = _authorized_options(handler, arguments.get("options"))
            source = _authorized_file(handler, arguments["path"])
            identity = _logical_identity(handler, source)
            with _snapshot_file_inputs(handler, (source,), options) as (sources, snapshot_options, _mapping, _metrics):
                value = read_data(sources[0], format=arguments["format"], options=snapshot_options)
            return {"status": "inspected", "format": arguments["format"], "source": identity,
                    "summary": _summary(value), "simulation_executed": False}
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _sample(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.data_io.api import as_trajectory, read_data
            from sim.data_io.trajectory import TrajectorySampler

            options = _authorized_options(handler, arguments.get("options"))
            source = _authorized_file(handler, arguments["source"])
            with _snapshot_file_inputs(handler, (source,), options) as (sources, snapshot_options, _mapping, _metrics):
                value = as_trajectory(read_data(sources[0], format=arguments["format"], options=snapshot_options), options=snapshot_options)
                state = TrajectorySampler(value, max_gap_s=float(arguments["max_gap_s"])).state_at(float(arguments["time_s"]))
            return {
                "position_km": state[:3].tolist(),
                "velocity_km_s": state[3:].tolist(),
                "frame": value.frame,
                "center": value.center,
                "method": "piecewise_cubic_Hermite",
                "simulation_executed": False,
            }

        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _one_file(handler: Any, contract: ToolContract, arguments: dict[str, Any], producer: Any, *, source_keys: tuple[str, ...],
                  replacements: Mapping[str, str] | None = None) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            for key in source_keys:
                value = arguments.get(key)
                if value:
                    _authorized_file(handler, value)
            output = handler.path_policy.resolve_write(arguments["output"])
            with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                result = producer(staged)
                _rewrite_receipt(staged, output, replacements)
                result = _rewrite_result(result, staging=staged, target=output, replacements=replacements)
                result = transaction.rewrite(result)
                transaction.publish()
                return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _convert(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        options = _authorized_options(handler, arguments.get("options"))
        def operation() -> dict[str, Any]:
            source = _authorized_file(handler, arguments["source"])
            output = handler.path_policy.resolve_write(arguments["output"])
            with _snapshot_file_inputs(handler, (source,), options) as (sources, snapshot_options, mapping, metrics):
                _enforce_io_resource_ceiling(handler, metrics)
                with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                    result = __import__("sim.data_io.api", fromlist=["convert"]).convert(
                        sources[0], staged, input_format=arguments["input_format"], output_format=arguments["output_format"], options=snapshot_options
                    )
                    _check_and_enforce_staged_output(handler, metrics, staged)
                    _rewrite_receipt(staged, output, mapping)
                    result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                    result = transaction.rewrite(result)
                    transaction.publish()
                    return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _export_review(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        options = _authorized_options(handler, arguments.get("options"))
        def operation() -> dict[str, Any]:
            output = handler.path_policy.resolve_write(arguments["output"])
            with _snapshot_directory_input(handler, arguments["completed_run"]) as (run, mapping, metrics):
                with _snapshot_file_inputs(handler, (), options) as (_unused, snapshot_options, option_mapping, option_metrics):
                    mapping = {**mapping, **option_mapping}
                    metrics = {
                        "input_bytes": metrics["input_bytes"] + option_metrics["input_bytes"],
                        "input_file_count": metrics["input_file_count"] + option_metrics["input_file_count"],
                    }
                    _enforce_io_resource_ceiling(handler, metrics)
                    with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                        result = __import__("sim.data_io.api", fromlist=["export_review"]).export_review(
                            run, staged, format=arguments["format"], object_id=arguments.get("object_id"),
                            start_s=arguments.get("start_s"), stop_s=arguments.get("stop_s"),
                            sample_index=arguments.get("sample_index"), final=bool(arguments.get("final", False)), options=snapshot_options
                        )
                        _check_and_enforce_staged_output(handler, metrics, staged)
                        _rewrite_receipt(staged, output, mapping)
                        result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                        result = transaction.rewrite(result)
                        transaction.publish()
                        return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _export_table(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            output = handler.path_policy.resolve_write(arguments["output"])
            with _snapshot_directory_input(handler, arguments["completed_run"]) as (run, mapping, metrics):
                _enforce_io_resource_ceiling(handler, metrics)
                with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                    result = __import__("sim.data_io.tables", fromlist=["export_review_table"]).export_review_table(
                        run, staged, query=arguments["query"], format=arguments.get("format", "json"),
                        max_rows=arguments.get("max_rows", MAX_TABLE_ROWS), decimal_places=arguments.get("decimal_places"),
                        column_decimal_places=arguments.get("column_decimal_places")
                    )
                    _check_and_enforce_staged_output(handler, metrics, staged)
                    _rewrite_receipt(staged, output, mapping)
                    result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                    result = transaction.rewrite(result)
                    transaction.publish()
                    return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _materialize(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.data_io.catalog import read_catalog
            from sim.data_io.materialize import materialize_scenario
            from sim.data_io.objects import import_object
            from sim.data_io.time import parse_time

            options = _authorized_options(handler, arguments.get("options"))
            output = handler.path_policy.resolve_write(arguments["output"])
            run_output = handler.path_policy.resolve_write(arguments["run_output"])
            catalog_formats = {"tle", "gp-json", "gp-csv", "omm-kvn", "omm-xml"}
            with ExitStack() as stack:
                source, mapping, metrics = stack.enter_context(_snapshot_any_input(handler, arguments["source"]))
                _unused, snapshot_options, option_mapping, option_metrics = stack.enter_context(
                    _snapshot_file_inputs(handler, (), options)
                )
                mapping = {**mapping, **option_mapping}
                metrics = {
                    "input_bytes": metrics["input_bytes"] + option_metrics["input_bytes"],
                    "input_file_count": metrics["input_file_count"] + option_metrics["input_file_count"],
                }
                _enforce_io_resource_ceiling(handler, metrics)
                source_artifacts: tuple[str | Path, ...]
                expected_identities: list[dict[str, Any]] | None = None
                if arguments["format"] in catalog_formats:
                    if any(snapshot_options.get(key) for key in ("target_frame", "target_center", "spice_target_frame")):
                        raise ValueError("Catalog materialization uses native TEME OGP states; frame conversion is separate.")
                    value = read_catalog(
                        source,
                        format=arguments["format"],
                        provider_profile=snapshot_options.get("provider_profile", "celestrak-gp"),
                    )
                    source_artifacts = (source,)
                else:
                    imported = import_object(source, format=arguments["format"], options=snapshot_options)
                    value = imported.value
                    source_artifacts = tuple(row["path"] for row in imported.sources)
                    expected_identities = list(imported.sources)
                with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                    result = materialize_scenario(
                        value,
                        staged,
                        scenario_name=arguments["scenario_name"],
                        output_dir=run_output,
                        duration_s=float(arguments["duration_s"]),
                        step_s=float(arguments["step_s"]),
                        start_epoch=None if arguments.get("start_epoch") is None else parse_time(arguments["start_epoch"]),
                        source_artifacts=source_artifacts,
                        expected_source_identities=expected_identities,
                    )
                    _check_and_enforce_staged_output(handler, metrics, staged)
                    _rewrite_receipt(staged, output, mapping)
                    # The generated YAML may carry the source artifact path in
                    # its acquisition binding; keep that path logical too.
                    _rewrite_staged_tree(staged.parent, replacements=mapping, maximum_total_bytes=MAX_IO_OUTPUT_BYTES)
                    result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                    result = transaction.rewrite(result)
                    transaction.publish()
                    return result

        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _fit_review(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:

            from integrations.oel_mcp.execution import secure_staged_output
            from sim.data_io.catalog import read_catalog
            from sim.data_io.fit import fit_review_catalog

            options = _authorized_options(handler, arguments.get("options"))
            output_dir = handler.path_policy.resolve_write(arguments["output_dir"])
            with ExitStack() as stack:
                review, review_mapping, review_metrics = stack.enter_context(
                    _snapshot_directory_input(handler, arguments["completed_run"])
                )
                template_values, snapshot_options, template_mapping, template_metrics = stack.enter_context(
                    _snapshot_file_inputs(handler, (arguments["template"],), options)
                )
                template = template_values[0]
                mapping = {**review_mapping, **template_mapping}
                metrics = {
                    "input_bytes": review_metrics["input_bytes"] + template_metrics["input_bytes"],
                    "input_file_count": review_metrics["input_file_count"] + template_metrics["input_file_count"],
                }
                from sim.data_io.api import _eop

                eop_series = _eop(snapshot_options)
                formats = tuple(arguments.get("formats") or ("omm-kvn", "tle"))
                max_nfev = int(arguments.get("max_nfev", MAX_FIT_REVIEW_NFEV))
                resource_plan = _fit_review_resource_plan(
                    review,
                    object_id=arguments.get("object_id"),
                    fit_until_s=float(arguments["fit_until_s"]),
                    max_nfev=max_nfev,
                    format_count=len(formats),
                    eop_series=eop_series,
                )
                # The review sample/evaluation budget is host-computed from the
                # sealed input, and must be checked before opening the output
                # transaction or invoking the iterative estimator.
                fit_metrics = {**metrics, **resource_plan}
                _enforce_io_resource_ceiling(handler, fit_metrics)
                catalog = read_catalog(template, format=arguments.get("template_format", "omm-kvn"))
                if len(catalog) != 1:
                    raise ValueError("Select exactly one template mean-element record.")

                with secure_staged_output(handler.path_policy, output_dir, require_empty=True, active_opid=handler.active_operation_id) as transaction:
                    with tempfile.TemporaryDirectory(prefix="oel-mcp-fit-") as temporary:
                        private_output = Path(temporary) / "fit"
                        result = fit_review_catalog(
                            review,
                            template=catalog[0],
                            output_dir=private_output,
                            object_id=arguments.get("object_id"),
                            fit_until_s=float(arguments["fit_until_s"]),
                            max_position_rms_m=float(arguments["max_position_rms_m"]),
                            max_velocity_rms_m_s=float(arguments["max_velocity_rms_m_s"]),
                            formats=formats,
                            eop_series=eop_series,
                            max_nfev=max_nfev,
                            estimate_bstar=bool(arguments.get("estimate_bstar", False)),
                        )
                        result = {**result, "fit_executed": True, "resource_plan": resource_plan}
                        _copy_private_tree(private_output, transaction.staging)
                        private_mapping = {str(private_output): str(transaction.staging_path)}
                        combined = {**mapping, **private_mapping}
                        _rewrite_staged_tree(transaction.staging_path, replacements=combined)
                        result = _rewrite_result(result, replacements=combined)
                        output_bytes = sum(
                            (transaction.staging_path / relative).stat().st_size
                            for relative in transaction.staging.list_files()
                        )
                        _enforce_io_resource_ceiling(handler, fit_metrics, output_bytes=output_bytes)
                    transaction.publish()
                    return transaction.rewrite(result)

        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _export_assessment(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.data_io.api import encode_data
            from sim.data_io.common import publish, source_receipt
            from sim.data_io.products import cdm_from_assessment

            output = handler.path_policy.resolve_write(arguments["output"])
            with _snapshot_file_inputs(handler, (arguments["evidence"], arguments["problem"])) as (sources, _options, mapping, metrics):
                _enforce_io_resource_ceiling(handler, metrics)
                message = cdm_from_assessment(sources[0], sources[1], initial_epoch=arguments["initial_epoch"])
                data, extra = encode_data(message, format=arguments.get("format", "cdm-kvn"))
                with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                    result = publish(
                        staged,
                        data,
                        receipt={"operation": "export-assessment", "format": arguments.get("format", "cdm-kvn"),
                                 "sources": [source_receipt(path) for path in sources],
                                 "initial_epoch": arguments["initial_epoch"], **extra},
                        sources=tuple(sources),
                    )
                    _check_and_enforce_staged_output(handler, metrics, staged)
                    _rewrite_receipt(staged, output, mapping)
                    result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                    result = transaction.rewrite(result)
                    transaction.publish()
                    return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _export_measurements(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.data_io.common import publish, source_receipt, strict_json
            from sim.data_io.navigation import encode_navigation
            from sim.data_io.products import tdm_from_measurements

            output = handler.path_policy.resolve_write(arguments["output"])
            with _snapshot_file_inputs(handler, (arguments["source"],)) as (sources, _options, mapping, metrics):
                rows = strict_json(sources[0].read_text(encoding="utf-8"))
                emitted_row_count = _bounded_measurement_count(rows)
                measurement_metrics = {**metrics, "measurement_row_count": emitted_row_count}
                _enforce_io_resource_ceiling(handler, measurement_metrics)
                message = tdm_from_measurements(rows, station_id=arguments["station_id"], object_id=arguments["object_id"])
                data = encode_navigation(message, format=arguments.get("format", "tdm-kvn"))
                with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                    result = publish(
                        staged,
                        data,
                        receipt={"operation": "export-measurements", "format": arguments.get("format", "tdm-kvn"),
                                 "source": source_receipt(sources[0]), "station_id": arguments["station_id"],
                                 "object_id": arguments["object_id"]},
                        sources=tuple(sources),
                    )
                    _check_and_enforce_staged_output(handler, measurement_metrics, staged)
                    _rewrite_receipt(staged, output, mapping)
                    result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                    result = transaction.rewrite(result)
                    transaction.publish()
                    return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _export_maneuvers(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.data_io.common import publish
            from sim.data_io.navigation import encode_navigation
            from sim.data_io.products import opm_from_review_maneuvers

            output = handler.path_policy.resolve_write(arguments["output"])
            with _snapshot_directory_input(handler, arguments["completed_run"]) as (run, mapping, metrics):
                _enforce_io_resource_ceiling(handler, metrics)
                message, selection = opm_from_review_maneuvers(
                    run, object_id=arguments["object_id"], sample_index=int(arguments.get("sample_index", 0))
                )
                data = encode_navigation(message, format=arguments.get("format", "opm-kvn"))
                with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                    result = publish(
                        staged,
                        data,
                        receipt={"operation": "export-maneuvers", "format": arguments.get("format", "opm-kvn"), "source": selection},
                        sources=(),
                    )
                    _check_and_enforce_staged_output(handler, metrics, staged)
                    _rewrite_receipt(staged, output, mapping)
                    result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                    result = transaction.rewrite(result)
                    transaction.publish()
                    return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _object_describe_import(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            options = _authorized_options(handler, arguments.get("options"))
            from sim.data_io.objects import describe_import
            with _snapshot_any_input(handler, arguments["source"]) as (source, mapping, _source_metrics):
                with _snapshot_file_inputs(handler, (), options) as (_unused, snapshot_options, option_mapping, _option_metrics):
                    return _rewrite_result(
                        describe_import(
                            source,
                            format=arguments["format"],
                            object_id=arguments.get("object_id"),
                            sample_index=arguments.get("sample_index", 0),
                            options=snapshot_options,
                        ),
                        replacements={**mapping, **option_mapping},
                    )
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _object_import(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            options = _authorized_options(handler, arguments.get("options"))
            from sim.data_io.objects import create_scenario, import_object, write_composed_scenario
            if arguments["format"] in {"satellite-checkpoint", "snapshot"}:
                raise ValueError("Use oel.io.object_materialize_continuation.v1 for checkpoint or snapshot continuation.")
            output = handler.path_policy.resolve_write(arguments["output"])
            run_output = handler.path_policy.resolve_write(arguments["run_output"])
            with ExitStack() as stack:
                source, source_mapping, source_metrics = stack.enter_context(
                    _snapshot_any_input(handler, arguments["source"])
                )
                _unused, snapshot_options, option_mapping, option_metrics = stack.enter_context(
                    _snapshot_file_inputs(handler, (), options)
                )
                mapping = {**source_mapping, **option_mapping}
                metrics = {
                    "input_bytes": source_metrics["input_bytes"] + option_metrics["input_bytes"],
                    "input_file_count": source_metrics["input_file_count"] + option_metrics["input_file_count"],
                }
                destination = None
                if arguments.get("into"):
                    destination_values, _destination_options, destination_mapping, destination_metrics = stack.enter_context(
                        _snapshot_file_inputs(handler, (arguments["into"],), {})
                    )
                    destination = destination_values[0]
                    mapping.update(destination_mapping)
                    metrics["input_bytes"] += destination_metrics["input_bytes"]
                    metrics["input_file_count"] += destination_metrics["input_file_count"]
                    if arguments.get("duration_s") is not None or arguments.get("step_s") is not None:
                        raise ValueError("Composition retains destination timing; omit duration_s and step_s with into.")
                elif arguments.get("duration_s") is None or arguments.get("step_s") is None:
                    raise ValueError("A new imported scenario requires positive duration_s and step_s.")
                _enforce_io_resource_ceiling(handler, metrics)
                imported = import_object(
                    source,
                    format=arguments["format"],
                    object_id=arguments.get("object_id"),
                    sample_index=arguments.get("sample_index", 0),
                    options=snapshot_options,
                )
                with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                    if destination is not None:
                        from sim.api import SimulationWorkspace
                        from sim.scenarios import ScenarioArtifact
                        artifact = ScenarioArtifact.from_yaml(destination)
                        safe = SimulationWorkspace().validate_safe(artifact)
                        if not safe.get("ok", safe.get("valid", False)):
                            raise ValueError(f"Destination scenario failed safe validation: {safe}.")
                        result = write_composed_scenario(
                            artifact, imported, staged, scenario_name=arguments["scenario_name"], output_dir=run_output,
                            object_id=arguments.get("target_object_id"), replace=bool(arguments.get("replace", False)),
                            allow_model_change=bool(arguments.get("allow_model_change", False)), additional_sources=(destination,),
                        )
                    else:
                        if arguments.get("replace") or arguments.get("allow_model_change"):
                            raise ValueError("replace and allow_model_change require into.")
                        result = create_scenario(imported, staged, scenario_name=arguments["scenario_name"], output_dir=run_output,
                                                 duration_s=float(arguments["duration_s"]), step_s=float(arguments["step_s"]),
                                                 object_id=arguments.get("target_object_id"))
                    _check_and_enforce_staged_output(handler, metrics, staged)
                    _rewrite_receipt(staged, output, mapping)
                    result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                    result = transaction.rewrite(result)
                    transaction.publish()
                    return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _object_describe_export(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            from sim.data_io.objects import describe_export
            with _snapshot_any_input(handler, arguments["source"]) as (source, mapping, _metrics):
                return _rewrite_result(
                    describe_export(source, object_id=arguments.get("object_id"), source_kind=arguments.get("source_kind", "auto")),
                    replacements=mapping,
                )
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _object_export(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            options = _authorized_options(handler, arguments.get("options"))
            output = handler.path_policy.resolve_write(arguments["output"])
            fmt = arguments["format"]
            from sim.data_io.objects import export_object
            with ExitStack() as stack:
                source, mapping, metrics = stack.enter_context(_snapshot_any_input(handler, arguments["source"]))
                _unused, snapshot_options, option_mapping, option_metrics = stack.enter_context(
                    _snapshot_file_inputs(handler, (), options)
                )
                mapping = {**mapping, **option_mapping}
                metrics = {
                    "input_bytes": metrics["input_bytes"] + option_metrics["input_bytes"],
                    "input_file_count": metrics["input_file_count"] + option_metrics["input_file_count"],
                }
                _enforce_io_resource_ceiling(handler, metrics)
                with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                    result = export_object(source, staged, format=fmt, object_id=arguments.get("object_id"),
                                           object_ids=arguments.get("object_ids"), sample_index=arguments.get("sample_index"),
                                           final=bool(arguments.get("final", False)), source_kind=arguments.get("source_kind", "auto"), options=snapshot_options)
                    _check_and_enforce_staged_output(handler, metrics, staged)
                    _rewrite_staged_tree(staged.parent, replacements=mapping, maximum_total_bytes=MAX_IO_OUTPUT_BYTES)
                    _rewrite_receipt(staged, output, mapping)
                    result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                    result = transaction.rewrite(result)
                    transaction.publish()
                    return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)

    @staticmethod
    def _object_materialize_continuation(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            if arguments.get("trust_plugins"):
                raise PermissionError("Plugin-trusting continuation materialization is not exposed by the public data-IO adapter.")
            output = handler.path_policy.resolve_write(arguments["output"])
            run_output = handler.path_policy.resolve_write(arguments["run_output"])
            from sim.data_io.objects import materialize_continuation
            with _snapshot_file_inputs(handler, (arguments["source"],)) as (sources, _options, mapping, metrics):
                _enforce_io_resource_ceiling(handler, metrics)
                with secure_staged_file(handler.path_policy, output, active_opid=handler.active_operation_id) as (transaction, staged):
                    result = materialize_continuation(sources[0], staged, format=arguments["format"], scenario_name=arguments["scenario_name"],
                                                      output_dir=run_output, duration_s=float(arguments["duration_s"]), step_s=float(arguments["step_s"]))
                    _check_and_enforce_staged_output(handler, metrics, staged)
                    _rewrite_staged_tree(staged.parent, replacements=mapping, maximum_total_bytes=MAX_IO_OUTPUT_BYTES)
                    _rewrite_receipt(staged, output, mapping)
                    result = _rewrite_result(result, staging=staged, target=output, replacements=mapping)
                    result = transaction.rewrite(result)
                    transaction.publish()
                    return result
        return handler._envelope(contract=contract, arguments=arguments, operation=operation)


def call_interchange_tool(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event=None, progress=None) -> dict[str, Any] | None:
    """Dispatch one public data-IO contract; ``None`` means not ours."""
    if contract.tool_id not in INTERCHANGE_TOOL_IDS:
        return None
    return InterchangeOperations.call(handler, contract, arguments, cancel_event=cancel_event, progress=progress)


def dispatch(self: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event=None, progress=None) -> dict[str, Any] | None:
    """Central-family dispatch entry point used by ``local_tool_families``."""
    return call_interchange_tool(self, contract, arguments, cancel_event=cancel_event, progress=progress)


__all__ = [
    "INTERCHANGE_CONTRACTS",
    "INTERCHANGE_TOOL_IDS",
    "CONTRACTS",
    "InterchangeOperations",
    "call_interchange_tool",
    "dispatch",
]
