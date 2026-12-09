"""Bounded MCP adapters for OEL's public Earth-imaging review workflows.

The imaging implementation is deliberately kept in ``sim.imaging`` and the
review facade.  This module owns only the MCP boundary.  It validates paths,
keeps post-processing writes inside an MCP staging transaction, applies small
input-count limits, and returns the standard OEL envelope through the supplied
handler.

The public server may register these contracts and call :func:`dispatch` from
its normal contract dispatcher.  No imaging operation sends data externally,
commands a spacecraft, or starts a new propagation.
"""

from __future__ import annotations

import hashlib
import json
import math
import stat
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any

from integrations.oel_mcp.contracts import ToolContract, handling_properties, object_schema
from integrations.oel_mcp.execution import cancellation_callback, secure_staged_output

_PUBLIC_PROFILE = ("public_local",)
_MAX_REQUEST_POINTS = 2_000
_MAX_FLEET_PRODUCTS = 64
_MAX_FLEET_SUBSETS = 256
_MAX_FLEET_WINDOWS = 512
_MAX_FLEET_VARIANTS = 64
_MAX_PRODUCT_BYTES = 1_000_000_000
_MAX_SOURCE_SNAPSHOT_BYTES = 1_100_000_000
_MAX_CANDIDATE_EVALUATIONS = 50_000_000
_MAX_ESTIMATED_BYTES = 4_000_000_000
_MAX_INTERVAL_EVALUATIONS = 100_000
_MAX_FLEET_WORK_UNITS = 10_000_000
_MAX_FLEET_INPUT_BYTES = 4_000_000_000
_MAX_OPTIMIZATION_CANDIDATES = 64
_MAX_OPTIMIZATION_ENTRIES = 4_096

# Scientific fields in the review products are deliberately named with unit
# suffixes, but the MCP result should not make a caller reverse-engineer those
# suffixes.  Keep one explicit, additive unit identity map for offline review
# results; no conversion or unit inference is performed at this boundary.
_IMAGING_UNIT_IDENTITIES = {
    "time_s": "s",
    "start_s": "s",
    "end_s": "s",
    "duration_s": "s",
    "winner_end_s": "s",
    "latitude_deg": "deg",
    "longitude_deg": "deg",
    "altitude_km": "km",
    "point_height_km": "km",
    "resolution_axis_1_m": "m",
    "resolution_axis_2_m": "m",
    "coarser_axis_m": "m",
    "ground_range_m": "m",
    "azimuth_m": "m",
    "ground_azimuth_m": "m",
    "slant_azimuth_m": "m",
    "range_projection_m": "m",
    "gsd_axis_1_m": "m",
    "gsd_axis_2_m": "m",
    "snr_db": "dB",
    "cnr_db": "dB",
    "scr_db": "dB",
    "nesz_db": "dB",
    "covered_area_km2": "km^2",
    "denominator_area_km2": "km^2",
    "covered_fraction": "1",
}

# These are MCP budgets, not replacements for the authoritative imaging
# limits.  The latter still validate the native request and are bound into
# the product receipt; these caps prevent a public caller from raising those
# limits to values that would make a preflight or an aggregate review
# unbounded.
_PUBLIC_LIMIT_CAPS = {
    "max_points": _MAX_REQUEST_POINTS,
    "max_acquisitions": 256,
    "max_segments": 512,
    "max_history_epochs": 2_000_000,
    "max_discovery_epochs": 2_000_000,
    "max_candidate_evaluations": _MAX_CANDIDATE_EVALUATIONS,
    "max_broadside_dot_samples": 100_000_000,
    "max_estimated_bytes": _MAX_ESTIMATED_BYTES,
    "max_grid_peak_bytes": 512_000_000,
}
_PUBLIC_LIMIT_ALIASES = {
    "max_point_count": "max_points",
    "max_grid_cells": "max_points",
    "max_acquisition_count": "max_acquisitions",
    "max_history_epoch_count": "max_history_epochs",
    "max_discovery_epoch_count": "max_discovery_epochs",
    "max_evaluations": "max_candidate_evaluations",
    "max_broadside_samples": "max_broadside_dot_samples",
    "max_shared_broadside_samples": "max_broadside_dot_samples",
    "max_memory_bytes": "max_estimated_bytes",
}


_APPROVAL_SCHEMA: dict[str, Any] = object_schema(
    {
        "approval_id": {
            "type": "string", "minLength": 1, "maxLength": 120,
        },
        "scope": {"type": "string", "enum": ["trust", "write", "execute"]},
        "operation_id": {
            "type": "string", "minLength": 1, "maxLength": 160,
            "pattern": "^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$",
        },
    },
    required=("approval_id", "scope"),
)


def _read_path_property(name: str = "product_dir") -> dict[str, Any]:
    return {"type": "string", "minLength": 1, "maxLength": 2048, "description": name}


def _object_property() -> dict[str, Any]:
    # Imaging request schemas are maintained by sim.imaging.  The MCP adapter
    # still bounds the outer JSON value and lets that authoritative validator
    # reject unknown or unsupported fields.
    return {"type": "object", "additionalProperties": True}


_STATUS_RESULT = {
    "type": "object",
    "additionalProperties": True,
}


def _contract(
    tool_id: str,
    title: str,
    description: str,
    properties: dict[str, Any],
    *,
    required: tuple[str, ...],
    writes: bool = False,
    executes: bool = False,
    oel_api: str,
    limits: dict[str, Any] | None = None,
    data_classes: tuple[str, ...] = ("run_evidence", "imaging_evidence"),
) -> ToolContract:
    return ToolContract(
        tool_id=tool_id,
        title=title,
        description=description,
        risk_class="R2_execute" if executes else "R1_write" if writes else "R0_read",
        oel_api=oel_api,
        maturity="supported",
        install_profile="mcp",
        deployment_profiles=_PUBLIC_PROFILE,
        data_classes=data_classes,
        writes=writes,
        executes=executes,
        input_schema=object_schema(handling_properties(properties), required=required + ("handling",)),
        result_schema=_STATUS_RESULT,
        limits={"public_imaging": True, **(limits or {})},
    )


CONTRACTS: tuple[ToolContract, ...] = (
    _contract(
        "oel.validate_imaging_request.v1",
        "Validate an OEL imaging request",
        "Validate a bounded EO or SAR imaging request without reading a run or writing a product.",
        {"request": _object_property()},
        required=("request",),
        oel_api="sim.review.validate_imaging_request",
        limits={"max_points": _MAX_REQUEST_POINTS},
    ),
    _contract(
        "oel.validate_imaging_map_request.v1",
        "Validate an OEL imaging map selection",
        "Validate a typed imaging map selection without opening or changing an imaging product.",
        {"request": _object_property(), "analysis_id": {"type": "string", "maxLength": 128}},
        required=("request",),
        oel_api="sim.review.validate_imaging_map_request",
        limits={"max_cells": _MAX_REQUEST_POINTS},
    ),
    _contract(
        "oel.derive_imaging.v1",
        "Derive an OEL EO or SAR imaging product",
        "Derive a content-bound imaging review product from one completed trajectory.",
        {
            "run_dir": _read_path_property("run_dir"),
            "output_dir": _read_path_property("output_dir"),
            "request": _object_property(),
            "approval": _APPROVAL_SCHEMA,
        },
        required=("run_dir", "output_dir", "request", "approval"),
        writes=True,
        executes=True,
        oel_api="sim.review.derive_imaging",
        limits={
            "max_points": _MAX_REQUEST_POINTS,
            "max_candidate_evaluations": _MAX_CANDIDATE_EVALUATIONS,
            "max_estimated_bytes": _MAX_ESTIMATED_BYTES,
            "resource_plan_schema": "oel.imaging.resource-plan.v1",
            "new_or_empty_output_required": True,
        },
    ),
    _contract(
        "oel.evaluate_imaging_point.v1",
        "Evaluate one OEL imaging point",
        "Evaluate one literal WGS84 target against a completed trajectory and retain a point product.",
        {
            "run_dir": _read_path_property("run_dir"),
            "product_dir": {"type": ["string", "null"], "maxLength": 2048},
            "output_dir": _read_path_property("output_dir"),
            "latitude_deg": {"type": "number", "minimum": -90.0, "maximum": 90.0},
            "longitude_deg": {"type": "number", "minimum": -180.0, "maximum": 180.0},
            "altitude_km": {"type": "number", "minimum": -20.0, "maximum": 1000.0, "default": 0.0},
            "selection": {"type": ["object", "null"], "additionalProperties": True},
            "request": _object_property(),
            "approval": _APPROVAL_SCHEMA,
        },
        required=("run_dir", "product_dir", "output_dir", "latitude_deg", "longitude_deg", "approval"),
        writes=True,
        executes=True,
        oel_api="sim.review.evaluate_imaging_point",
        limits={
            "max_candidate_evaluations": _MAX_CANDIDATE_EVALUATIONS,
            "max_estimated_bytes": _MAX_ESTIMATED_BYTES,
            "resource_plan_schema": "oel.imaging.resource-plan.v1",
            "new_or_empty_output_required": True,
        },
    ),
    _contract(
        "oel.query_imaging_map.v1",
        "Query an OEL imaging map",
        "Read one typed map selection from an immutable EO or SAR imaging product.",
        {"product_dir": _read_path_property(), "request": _object_property()},
        required=("product_dir", "request"),
        oel_api="sim.review.query_imaging_map",
        limits={
            "max_cells": _MAX_REQUEST_POINTS,
            "max_aggregate_work_units": _MAX_FLEET_WORK_UNITS,
            "resource_plan_schema": "oel.imaging.resource-plan.v1",
        },
    ),
    _contract(
        "oel.query_imaging_fleet.v1",
        "Query an OEL imaging fleet",
        "Read and aggregate explicitly supplied immutable imaging products as one fleet map.",
        {
            "product_dirs": {"type": "array", "items": _read_path_property(), "minItems": 1, "maxItems": _MAX_FLEET_PRODUCTS},
            "request": _object_property(),
        },
        required=("product_dirs", "request"),
        oel_api="sim.review.query_imaging_fleet",
        limits={
            "max_products": _MAX_FLEET_PRODUCTS,
            "max_aggregate_work_units": _MAX_FLEET_WORK_UNITS,
            "max_aggregate_input_bytes": _MAX_FLEET_INPUT_BYTES,
            "resource_plan_schema": "oel.imaging.resource-plan.v1",
        },
    ),
    _contract(
        "oel.analyze_imaging_fleet_windows.v1",
        "Analyze OEL imaging fleet windows",
        "Evaluate explicit tested fleet subsets over explicit rolling windows using immutable products.",
        {
            "products": {"type": "object", "additionalProperties": {"type": "string", "minLength": 1}, "maxProperties": _MAX_FLEET_PRODUCTS},
            "tested_subsets": {"type": "array", "items": _object_property(), "minItems": 1, "maxItems": _MAX_FLEET_SUBSETS},
            "windows": {"type": "array", "items": _object_property(), "minItems": 1, "maxItems": _MAX_FLEET_WINDOWS},
            "variant": {"type": ["object", "null"], "additionalProperties": True},
            "variants": {"type": "array", "items": _object_property(), "maxItems": _MAX_FLEET_VARIANTS},
            "options": _object_property(),
        },
        required=("products", "tested_subsets", "windows"),
        oel_api="sim.review.analyze_fleet_windows",
        limits={
            "max_products": _MAX_FLEET_PRODUCTS,
            "max_subsets": _MAX_FLEET_SUBSETS,
            "max_windows": _MAX_FLEET_WINDOWS,
            "max_aggregate_work_units": _MAX_FLEET_WORK_UNITS,
            "max_aggregate_input_bytes": _MAX_FLEET_INPUT_BYTES,
            "resource_plan_schema": "oel.imaging.resource-plan.v1",
        },
    ),
    _contract(
        "oel.derive_imaging_intervals.v1",
        "Derive OEL imaging quality intervals",
        "Derive quality-qualified imaging intervals from a completed trajectory or a bound imaging product.",
        {
            "run_dir": _read_path_property("run_dir"),
            "product_dir": {"type": ["string", "null"], "maxLength": 2048},
            "output_dir": _read_path_property("output_dir"),
            "request": _object_property(),
            "approval": _APPROVAL_SCHEMA,
        },
        required=("run_dir", "product_dir", "output_dir", "request", "approval"),
        writes=True,
        executes=True,
        oel_api="sim.review.derive_imaging_intervals",
        limits={
            "max_evaluations": _MAX_INTERVAL_EVALUATIONS,
            "max_aggregate_work_units": _MAX_FLEET_WORK_UNITS,
            "resource_plan_schema": "oel.imaging.resource-plan.v1",
            "new_or_empty_output_required": True,
        },
    ),
    _contract(
        "oel.query_imaging_intervals.v1",
        "Query OEL imaging quality intervals",
        "Read quality-qualified imaging intervals for a literal target or retained cell.",
        {
            "product_dir": _read_path_property(),
            "latitude_deg": {"type": ["number", "null"], "minimum": -90.0, "maximum": 90.0},
            "longitude_deg": {"type": ["number", "null"], "minimum": -180.0, "maximum": 180.0},
            "altitude_km": {"type": "number", "minimum": -20.0, "maximum": 1000.0, "default": 0.0},
            "cell_index": {"type": ["integer", "null"], "minimum": 0},
        },
        required=("product_dir",),
        oel_api="sim.review.query_imaging_intervals",
        limits={
            "max_aggregate_work_units": _MAX_FLEET_WORK_UNITS,
            "resource_plan_schema": "oel.imaging.resource-plan.v1",
        },
    ),
    _contract(
        "oel.validate_imaging_constellation.v1",
        "Validate a retained imaging constellation design",
        "Validate a bounded fixed-catalog imaging constellation problem whose members are retained EO or SAR products.",
        {
            "problem_path": _read_path_property("problem_path"),
        },
        required=("problem_path",),
        oel_api="sim.imaging.constellation_optimization.validate",
        limits={
            "max_candidate_evaluations": _MAX_OPTIMIZATION_CANDIDATES,
            "max_members": 256,
            "retained_products_only": True,
            "generated_propagation": False,
            "resource_plan_schema": "oel.imaging-constellation.resource-plan.v1",
        },
        data_classes=("imaging_constellation_problem",),
    ),
    _contract(
        "oel.run_imaging_constellation.v1",
        "Run a retained imaging constellation design",
        "Score a bounded fixed catalog of retained EO or SAR products and publish replayable imaging-constellation evidence.",
        {
            "problem_path": _read_path_property("problem_path"),
            "output_dir": _read_path_property("output_dir"),
            "approval": _APPROVAL_SCHEMA,
        },
        required=("problem_path", "output_dir", "approval"),
        writes=True,
        executes=True,
        oel_api="sim.imaging.constellation_optimization.run",
        limits={
            "max_candidate_evaluations": _MAX_OPTIMIZATION_CANDIDATES,
            "max_members": 256,
            "max_aggregate_work_units": _MAX_FLEET_WORK_UNITS,
            "max_aggregate_input_bytes": _MAX_FLEET_INPUT_BYTES,
            "retained_products_only": True,
            "generated_propagation": False,
            "resume": False,
            "resource_plan_schema": "oel.imaging-constellation.resource-plan.v1",
            "new_or_empty_output_required": True,
        },
        data_classes=("imaging_constellation_problem", "imaging_constellation_evidence"),
    ),
    _contract(
        "oel.query_imaging_constellation.v1",
        "Query imaging constellation evidence",
        "Read one bounded candidate map, cell, or rolling-window result from retained imaging-constellation evidence.",
        {
            "evidence_dir": _read_path_property("evidence_dir"),
            "candidate_id": {"type": ["string", "null"], "maxLength": 160},
            "cell_id": {"type": ["string", "null"], "maxLength": 160},
            "latitude_deg": {"type": ["number", "null"], "minimum": -90.0, "maximum": 90.0},
            "longitude_deg": {"type": ["number", "null"], "minimum": -180.0, "maximum": 180.0},
            "window_start_s": {"type": ["number", "null"]},
        },
        required=("evidence_dir",),
        oel_api="sim.imaging.constellation_optimization.query",
        limits={
            "max_candidate_evaluations": _MAX_OPTIMIZATION_CANDIDATES,
            "max_cells": _MAX_REQUEST_POINTS,
            "max_evidence_bytes": _MAX_FLEET_INPUT_BYTES,
            "resource_plan_schema": "oel.imaging-constellation.resource-plan.v1",
        },
        data_classes=("imaging_constellation_evidence",),
    ),
    _contract(
        "oel.replay_imaging_constellation.v1",
        "Replay imaging constellation evidence",
        "Authoritatively replay retained fixed-catalog imaging-constellation evidence from sealed member products.",
        {
            "evidence_dir": _read_path_property("evidence_dir"),
            "approval": _APPROVAL_SCHEMA,
        },
        required=("evidence_dir", "approval"),
        executes=True,
        oel_api="sim.imaging.constellation_optimization.replay",
        limits={
            "max_candidate_evaluations": _MAX_OPTIMIZATION_CANDIDATES,
            "max_members": 256,
            "max_aggregate_work_units": _MAX_FLEET_WORK_UNITS,
            "max_aggregate_input_bytes": _MAX_FLEET_INPUT_BYTES,
            "retained_products_only": True,
            "generated_propagation": False,
            "resource_plan_schema": "oel.imaging-constellation.resource-plan.v1",
        },
        data_classes=("imaging_constellation_evidence",),
    ),
)


CONTRACT_MAP = {contract.tool_id: contract for contract in CONTRACTS}


def _bounded_count(value: Any, maximum: int, name: str) -> None:
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a bounded collection.")
    try:
        count = len(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a bounded collection.") from exc
    if count > maximum:
        raise ValueError(f"{name} exceeds the public imaging limit of {maximum}.")


def _check_public_limits(request: Mapping[str, Any]) -> None:
    """Reject caller-supplied native limits above the MCP envelope.

    ``sim.imaging`` owns the full request contract.  This small front-door
    check is intentionally limited to explicit resource ceilings: otherwise a
    caller could provide an enormous ``max_points``/``max_evaluations`` value
    and make native validation itself do more work than the public tool is
    allowed to perform.
    """

    if not isinstance(request, Mapping):
        raise ValueError("request must be a mapping.")
    limits = request.get("limits")
    if limits is not None:
        if not isinstance(limits, Mapping):
            raise ValueError("request.limits must be a mapping.")
        for raw_name, raw_value in limits.items():
            name = _PUBLIC_LIMIT_ALIASES.get(str(raw_name), str(raw_name))
            maximum = _PUBLIC_LIMIT_CAPS.get(name)
            if maximum is None or raw_name == "maximum_resolution_m":
                continue
            if isinstance(raw_value, bool):
                raise ValueError(f"request.limits.{raw_name} must be a positive integer.")
            try:
                value = int(raw_value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"request.limits.{raw_name} must be a positive integer.") from exc
            if value != raw_value or value <= 0:
                raise ValueError(f"request.limits.{raw_name} must be a positive integer.")
            if value > maximum:
                raise ValueError(
                    f"request.limits.{raw_name} exceeds the public imaging limit of {maximum}."
                )


def _check_request_shape(request: Mapping[str, Any]) -> None:
    """Bound collection and search knobs before native validation."""

    _check_public_limits(request)
    _check_request_points(request)
    _bounded_count(request.get("acquisitions") or (), 256, "request.acquisitions")
    _bounded_count(request.get("segments") or (), 512, "request.segments")
    grid = request.get("grid")
    if isinstance(grid, Mapping):
        literal_points = len(request.get("points") or ())
        declared_grid_cells: int | None = None
        if grid.get("cell_indices") is not None:
            _bounded_count(grid["cell_indices"], _MAX_REQUEST_POINTS, "request.grid.cell_indices")
            declared_grid_cells = len(grid["cell_indices"])
        if grid.get("max_cells") is not None:
            try:
                max_cells = int(grid["max_cells"])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("request.grid.max_cells must be an integer.") from exc
            if max_cells != grid["max_cells"] or max_cells <= 0:
                raise ValueError("request.grid.max_cells must be a positive integer.")
            if max_cells > _MAX_REQUEST_POINTS:
                raise ValueError(
                    f"request.grid.max_cells exceeds the public imaging limit of {_MAX_REQUEST_POINTS}."
                )
            declared_grid_cells = max_cells
        if declared_grid_cells is None:
            # Native SpatialGridConfig defaults to a two-million-cell
            # allowance.  The public adapter must require an explicit bound
            # for a regional traversal; an unbounded global grid is allowed
            # only when its exact HEALPix size is already within the MCP cap.
            bounds = grid.get("bounds")
            if bounds is not None:
                raise ValueError(
                    "request.grid.max_cells is required for a bounded public imaging grid."
                )
            try:
                order = int(grid.get("order", 6))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("request.grid.order must be an integer.") from exc
            if order != grid.get("order", 6) or order < 0 or order > 29:
                raise ValueError("request.grid.order must be an integer in [0, 29].")
            total_cells = 12 * (4 ** order)
            if total_cells > _MAX_REQUEST_POINTS:
                raise ValueError(
                    f"request.grid selects {total_cells} cells; provide cell_indices or "
                    f"max_cells <= {_MAX_REQUEST_POINTS}."
                )
            declared_grid_cells = total_cells
        elif (
            grid.get("allow_full") is True
            and grid.get("cell_indices") is None
            and grid.get("bounds") is None
        ):
            # Native ``allow_full`` intentionally overrides ``max_cells``.
            # Do not let that escape through the public cap by counting only
            # the caller's frontier allowance; the exact global grid is the
            # result cardinality in this mode.
            try:
                order = int(grid.get("order", 6))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("request.grid.order must be an integer.") from exc
            if order != grid.get("order", 6) or order < 0 or order > 29:
                raise ValueError("request.grid.order must be an integer in [0, 29].")
            total_cells = 12 * (4 ** order)
            if total_cells > _MAX_REQUEST_POINTS:
                raise ValueError(
                    f"request.grid selects {total_cells} cells; provide cell_indices or "
                    f"max_cells <= {_MAX_REQUEST_POINTS}."
                )
            declared_grid_cells = total_cells
        if literal_points + int(declared_grid_cells) > _MAX_REQUEST_POINTS:
            raise ValueError(
                "request points and grid cells together exceed the public imaging limit of "
                f"{_MAX_REQUEST_POINTS}."
            )
    for name, maximum in (("max_candidates", 50_000), ("max_windows_per_interval", 256)):
        if request.get(name) is None:
            continue
        try:
            value = int(request[name])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"request.{name} must be a positive integer.") from exc
        if value != request[name] or value <= 0 or value > maximum:
            raise ValueError(f"request.{name} exceeds the public imaging limit of {maximum}.")


def _check_map_shape(request: Mapping[str, Any]) -> None:
    """Bound map selectors in either the flat or nested selection form."""

    if not isinstance(request, Mapping):
        raise ValueError("Imaging map request must be a mapping.")
    candidates: list[Mapping[str, Any]] = [request]
    selection = request.get("selection")
    if selection is not None:
        if not isinstance(selection, Mapping):
            raise ValueError("Imaging map selection must be a mapping.")
        candidates.append(selection)
    for candidate in candidates:
        for key in ("cell_indices", "region_cell_indices", "denominator_cell_indices"):
            if candidate.get(key) is not None:
                _bounded_count(candidate[key], _MAX_REQUEST_POINTS, f"request.{key}")


def _check_fleet_options(options: Mapping[str, Any], *, variant: Mapping[str, Any] | None = None) -> None:
    """Bound explicit fleet geometry/variant selectors before aggregation."""

    if not isinstance(options, Mapping):
        raise ValueError("fleet options must be a mapping.")
    if variant is not None and not isinstance(variant, Mapping):
        raise ValueError("variant must be a mapping.")
    for key in ("region_cell_indices", "denominator_cell_indices"):
        if options.get(key) is not None:
            _bounded_count(options[key], _MAX_REQUEST_POINTS, f"options.{key}")
    for key in ("allowed_modes", "required_metrics"):
        if options.get(key) is not None:
            _bounded_count(options[key], 64, f"options.{key}")
    if variant is not None:
        for key in ("allowed_modes", "required_metrics"):
            if variant.get(key) is not None:
                _bounded_count(variant[key], 64, f"variant.{key}")


def _require_child(
    handler: Any,
    root: Path,
    relative: str,
    *,
    kind: str,
    maximum: int | None = None,
) -> None:
    """Check one child through an anchored descriptor, never a visible path."""

    with handler.path_policy.retain_read_root(root) as (_logical, reader):
        try:
            metadata = reader.entry_stat(relative)
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise FileNotFoundError(f"Required authorized input {relative!r} was not found.") from exc
        if kind == "directory":
            if not stat.S_ISDIR(metadata.st_mode):
                raise ValueError(f"Authorized input {relative!r} is not a directory.")
            return
        if kind != "file" or not stat.S_ISREG(metadata.st_mode):
            raise ValueError(f"Authorized input {relative!r} is not a regular file.")
        if maximum is not None and int(metadata.st_size) > int(maximum):
            raise ValueError(f"Authorized input {relative!r} exceeds the public size budget.")


def _resolve_run(handler: Any, value: str | Path) -> Path:
    run = handler.path_policy.authorized_read_path(value, kind="directory")
    # A completed trajectory must expose a review store.  Both checks are
    # descriptor-bound so a later source snapshot cannot follow a nested
    # symlink or pair a checked parent with a replacement child.
    _require_child(handler, run, "review", kind="directory")
    _require_child(handler, run, "review/run.sqlite", kind="file", maximum=_MAX_SOURCE_SNAPSHOT_BYTES)
    return run


def _resolve_product(handler: Any, value: str | Path) -> Path:
    product = handler.path_policy.authorized_read_path(value, kind="directory")
    _require_child(handler, product, "imaging_manifest.json", kind="file", maximum=_MAX_PRODUCT_BYTES)
    _require_child(handler, product, "imaging_review.sqlite", kind="file", maximum=_MAX_PRODUCT_BYTES)
    return product


def _resolve_quality_product(handler: Any, value: str | Path) -> Path:
    product = handler.path_policy.authorized_read_path(value, kind="directory")
    _require_child(handler, product, "quality_manifest.json", kind="file", maximum=_MAX_PRODUCT_BYTES)
    _require_child(handler, product, "quality_review.sqlite", kind="file", maximum=_MAX_PRODUCT_BYTES)
    return product


@contextmanager
def _snapshot_run(handler: Any, run: Path) -> Iterator[Path]:
    """Seal the exact completed-run bytes used by a path-only imaging API."""

    entries = (
        "review/run.sqlite",
        "review/run.sqlite-wal",
        "review/run.sqlite-shm",
        "review/run.sqlite-journal",
        "review/schema.json",
    )
    with handler.path_policy.snapshot_read_files(
        run,
        entries,
        maximum_file_bytes=_MAX_SOURCE_SNAPSHOT_BYTES,
        maximum_total_bytes=_MAX_SOURCE_SNAPSHOT_BYTES,
        optional=True,
    ) as (_logical, snapshot):
        if not (snapshot / "review" / "run.sqlite").is_file():
            raise FileNotFoundError("The sealed trajectory snapshot has no review database.")
        yield snapshot


@contextmanager
def _snapshot_product(handler: Any, product: Path) -> Iterator[Path]:
    """Seal an imaging product before passing it to a legacy path API."""

    entries = (
        "imaging_manifest.json",
        "imaging_review.sqlite",
        "imaging_review.sqlite-wal",
        "imaging_review.sqlite-shm",
        "imaging_review.sqlite-journal",
    )
    with handler.path_policy.snapshot_read_files(
        product,
        entries,
        maximum_file_bytes=_MAX_PRODUCT_BYTES,
        maximum_total_bytes=_MAX_PRODUCT_BYTES * 2,
        optional=True,
    ) as (_logical, snapshot):
        for suffix in ("-wal", "-shm", "-journal"):
            if (snapshot / f"imaging_review.sqlite{suffix}").exists():
                raise ValueError("Imaging review database has live SQLite sidecars.")
        if not (snapshot / "imaging_manifest.json").is_file() or not (snapshot / "imaging_review.sqlite").is_file():
            raise FileNotFoundError("The sealed imaging product is incomplete.")
        yield snapshot


@contextmanager
def _snapshot_quality_product(handler: Any, product: Path) -> Iterator[Path]:
    """Seal a quality-interval product before interval review."""

    entries = (
        "quality_manifest.json",
        "quality_review.sqlite",
        "quality_review.sqlite-wal",
        "quality_review.sqlite-shm",
        "quality_review.sqlite-journal",
    )
    with handler.path_policy.snapshot_read_files(
        product,
        entries,
        maximum_file_bytes=_MAX_PRODUCT_BYTES,
        maximum_total_bytes=_MAX_PRODUCT_BYTES * 2,
        optional=True,
    ) as (_logical, snapshot):
        for suffix in ("-wal", "-shm", "-journal"):
            if (snapshot / f"quality_review.sqlite{suffix}").exists():
                raise ValueError("Quality review database has live SQLite sidecars.")
        if not (snapshot / "quality_manifest.json").is_file() or not (snapshot / "quality_review.sqlite").is_file():
            raise FileNotFoundError("The sealed quality product is incomplete.")
        yield snapshot


@contextmanager
def _snapshot_authorized_tree(
    handler: Any,
    root: str | Path,
    *,
    maximum_file_bytes: int,
    maximum_total_bytes: int,
) -> Iterator[tuple[Path, Path, int, int]]:
    """Seal a complete retained-evidence tree for a path-facing optimizer.

    The imaging constellation optimizer predates the MCP descriptor boundary
    and accepts directory paths.  This adapter therefore enumerates and reads
    every source entry through one retained descriptor, rejects symlinks and
    special files, and gives the native owner only a private immutable copy.
    """

    logical = handler.path_policy.authorized_read_path(root, kind="directory")
    with handler.path_policy.bind_read_root(logical) as bound:
        reader = bound.reader
        files: set[Path] = set()
        directories: set[Path] = {Path(".")}

        def collect(relative: Path) -> None:
            if relative == Path("."):
                names = reader.list_names(relative)
            else:
                metadata = reader.entry_stat(relative)
                if stat.S_ISREG(metadata.st_mode):
                    files.add(relative)
                    return
                if not stat.S_ISDIR(metadata.st_mode):
                    raise PermissionError("Retained imaging evidence must contain only regular files and directories.")
                directories.add(relative)
                names = reader.list_names(relative)
            if len(names) > _MAX_OPTIMIZATION_ENTRIES:
                raise ValueError("Retained imaging evidence directory exceeds the entry budget.")
            for name in names:
                collect(relative / name)
            if len(files) + len(directories) > _MAX_OPTIMIZATION_ENTRIES:
                raise ValueError("Retained imaging evidence exceeds the entry budget.")

        collect(Path("."))
        total = 0
        with tempfile.TemporaryDirectory(prefix="oel-mcp-imaging-optimization-") as temporary:
            snapshot = Path(temporary).resolve()
            for directory in sorted(directories, key=lambda value: (len(value.parts), str(value))):
                if directory != Path("."):
                    (snapshot / directory).mkdir(parents=True, exist_ok=True)
            for relative in sorted(files):
                payload = reader.read_bytes(relative, max_bytes=maximum_file_bytes)
                total += len(payload)
                if total > maximum_total_bytes:
                    raise ValueError("Retained imaging evidence exceeds the aggregate input-size budget.")
                target = snapshot / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            # Confirm directory inventories after the copy.  Individual file
            # reads already verify inode stability; this closes the directory
            # membership race for a concurrently changing evidence tree.
            for directory in sorted(directories, key=lambda value: (len(value.parts), str(value))):
                expected = tuple(reader.list_names(directory))
                target = snapshot if directory == Path(".") else snapshot / directory
                actual = tuple(sorted(path.name for path in target.iterdir())) if target.is_dir() else ()
                if expected != actual:
                    raise PermissionError("Retained imaging evidence changed during its bounded snapshot.")
            yield logical, snapshot, total, len(files) + len(directories)


def _strict_json_object(payload: bytes, field: str) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"{field} contains forbidden non-finite constant {value}.")

    try:
        value = json.loads(payload.decode("utf-8"), parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite UTF-8 JSON object.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object.")
    return value


def _fixed_catalog_refs(problem: Mapping[str, Any]) -> list[tuple[Mapping[str, Any], Any, str]]:
    """Return mutable catalog fields for the retained-product public subset."""

    if problem.get("refinement") is not None:
        raise ValueError(
            "The public imaging constellation adapter currently accepts complete fixed-catalog searches only; "
            "refinement evidence needs a native sealed-stage contract."
        )
    for field in ("scenario_template", "imaging_request", "quality_request"):
        if isinstance(problem.get(field), str):
            raise ValueError(f"{field} paths are not accepted by the retained-product MCP adapter.")
    propagation = problem.get("propagation")
    if isinstance(propagation, Mapping):
        for field in ("scenario_template", "imaging_request", "quality_request"):
            if isinstance(propagation.get(field), str):
                raise ValueError(f"propagation.{field} paths are not accepted by the retained-product MCP adapter.")
    space = problem.get("design_space")
    if not isinstance(space, Mapping):
        raise ValueError("The imaging constellation problem must contain a design_space object.")
    if problem.get("members") is not None:
        catalog: Any = problem.get("members")
    elif space.get("members") is not None:
        catalog = space.get("members")
    else:
        catalog = space.get("catalog")
    if catalog is None:
        raise ValueError(
            "The public imaging constellation adapter requires a fixed catalog of retained imaging or quality products; "
            "generated orbit propagation remains a native-only route."
        )
    references: list[tuple[Mapping[str, Any], Any, str]] = []
    if isinstance(catalog, Mapping):
        iterator = tuple(catalog.items())
        for member_id, value in iterator:
            if isinstance(value, str):
                references.append((catalog, member_id, value))
                continue
            if not isinstance(value, Mapping) or not isinstance(value.get("product"), str):
                raise ValueError(
                    f"Fixed member {member_id!r} must be a retained product path; native orbit descriptors are not "
                    "accepted by the public MCP adapter."
                )
            references.append((value, "product", str(value["product"])))
    elif isinstance(catalog, Sequence) and not isinstance(catalog, (str, bytes, bytearray)):
        for index, value in enumerate(catalog):
            if not isinstance(value, Mapping) or not isinstance(value.get("product"), str):
                raise ValueError(
                    f"Fixed member {index} must contain a retained product path; native orbit descriptors are not "
                    "accepted by the public MCP adapter."
                )
            references.append((value, "product", str(value["product"])))
    else:
        raise ValueError("The fixed imaging member catalog must be an object or array.")
    if not references:
        raise ValueError("The fixed imaging member catalog must contain at least one retained product.")
    if len(references) > 256:
        raise ValueError("The imaging member catalog exceeds the public MCP member limit.")
    return references


def _product_snapshot_stats(snapshot: Path) -> dict[str, int | str]:
    """Read only manifest metadata needed for the optimizer resource plan."""

    imaging = snapshot / "imaging_manifest.json"
    quality = snapshot / "quality_manifest.json"
    if imaging.is_file() and quality.is_file():
        raise ValueError("A retained member directory cannot contain both imaging and quality manifests.")
    manifest_path = quality if quality.is_file() else imaging if imaging.is_file() else None
    if manifest_path is None:
        raise ValueError("A retained member must contain an imaging_manifest.json or quality_manifest.json.")
    # The optimizer consumes retained products as scientific evidence, not as
    # arbitrary JSON metadata.  Verify the manifest/database digest and the
    # bound analysis row before using counts or provenance for a plan.
    if quality == manifest_path:
        from sim.imaging.quality_store import validate_quality_product

        manifest = validate_quality_product(snapshot)
    else:
        from sim.imaging.store import read_imaging_manifest

        manifest = read_imaging_manifest(snapshot, protected=True)
    counts = manifest.get("counts") if isinstance(manifest.get("counts"), Mapping) else {}
    if quality == manifest_path:
        cells = int(counts.get("targets", 0) or 0)
        events = int(counts.get("intervals", 0) or 0)
        kind = "quality"
    else:
        cells = max(
            int(counts.get("cell_observations", 0) or 0),
            int(counts.get("evaluated_points", 0) or 0),
        )
        events = int(counts.get("cell_observations", 0) or 0) + int(counts.get("point_observations", 0) or 0)
        kind = "imaging"
    if cells <= 0:
        cells = 1
    if cells > _MAX_REQUEST_POINTS:
        raise ValueError(
            f"Retained {kind} member has {cells} cells/targets; the public MCP limit is {_MAX_REQUEST_POINTS}."
        )
    if events <= 0:
        events = cells
    result: dict[str, int | str] = {"product_kind": kind, "cell_count": cells, "event_count": events}
    for field in (
        "schema",
        "schema_version",
        "manifest_sha256",
        "database_sha256",
        "product_content_sha256",
        "source_database_sha256",
        "source_config_sha256",
        "source_run_id",
        "analysis_id",
    ):
        value = manifest.get(field)
        if value is not None and isinstance(value, (str, int)) and not isinstance(value, bool):
            result[field] = value
    return result


def _snapshot_fixed_products(
    handler: Any,
    problem: dict[str, Any],
    *,
    base_dir: Path,
    stack: ExitStack,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Rebase fixed product descriptors to private sealed directories."""

    refs = _fixed_catalog_refs(problem)
    snapshots: dict[str, tuple[Path, int, int, dict[str, int | str]]] = {}
    replacements: dict[str, str] = {}
    records: list[dict[str, Any]] = []
    for parent, key, raw in refs:
        source = Path(raw).expanduser()
        if not source.is_absolute():
            source = base_dir / source
        logical = handler.path_policy.authorized_read_path(source, kind="directory")
        identity = str(logical)
        if identity not in snapshots:
            _logical, sealed, bytes_used, entries = stack.enter_context(
                _snapshot_authorized_tree(
                    handler,
                    logical,
                    maximum_file_bytes=_MAX_PRODUCT_BYTES,
                    maximum_total_bytes=_MAX_PRODUCT_BYTES,
                )
            )
            snapshots[identity] = (sealed, bytes_used, entries, _product_snapshot_stats(sealed))
        sealed, bytes_used, entries, stats = snapshots[identity]
        parent[key] = str(sealed)
        replacements[str(sealed)] = str(raw)
        records.append(
            {
                "source_path": identity,
                "sealed_path": str(sealed),
                "input_bytes": int(bytes_used),
                "input_entries": int(entries),
                **stats,
            }
        )
    return records, replacements


def _replace_bound_paths(value: Any, replacements: Mapping[str, str]) -> Any:
    if isinstance(value, Mapping):
        return {key: _replace_bound_paths(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_bound_paths(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_bound_paths(item, replacements) for item in value)
    if isinstance(value, str):
        return replacements.get(value, value)
    return value


def _optimization_plan(
    problem: Mapping[str, Any],
    members: Sequence[Mapping[str, Any]],
    *,
    phase: str,
    input_bytes: int,
) -> dict[str, Any]:
    from sim.imaging import constellation_optimization as optimizer

    specs, counts = optimizer._specs(problem)
    candidate_count = len(specs)
    if candidate_count <= 0 or candidate_count > _MAX_OPTIMIZATION_CANDIDATES:
        raise ValueError(
            f"Imaging constellation search has {candidate_count} candidate evaluations; "
            f"the public MCP limit is {_MAX_OPTIMIZATION_CANDIDATES}."
        )
    member_count = len(members)
    if member_count <= 0 or member_count > 256:
        raise ValueError("The imaging constellation member count exceeds the public MCP limit.")
    cell_count = sum(int(item.get("cell_count", 0) or 0) for item in members)
    event_count = sum(int(item.get("event_count", 0) or 0) for item in members)
    work_units = candidate_count * max(1, cell_count + event_count)
    if work_units > _MAX_FLEET_WORK_UNITS:
        raise ValueError("Imaging constellation scoring exceeds the aggregate public MCP work budget.")
    if int(input_bytes) > _MAX_FLEET_INPUT_BYTES:
        raise ValueError("Imaging constellation inputs exceed the aggregate public MCP input budget.")
    return {
        "schema": "oel.imaging-constellation.resource-plan.v1",
        "phase": phase,
        "action": "proceed",
        "input_bytes": int(input_bytes),
        # Replay regenerates candidate maps in a private sealed workspace too;
        # include that bounded write budget in the host grant even though no
        # replay artifacts are published to the caller.
        "output_bytes": _MAX_ESTIMATED_BYTES if phase in {"run", "replay"} else 0,
        "candidate_evaluations": candidate_count,
        "candidate_budget": _MAX_OPTIMIZATION_CANDIDATES,
        "member_count": member_count,
        "cell_count": cell_count,
        "event_count": event_count,
        "aggregate_work_units": work_units,
        "aggregate_work_budget": _MAX_FLEET_WORK_UNITS,
        "declared_by_count": {str(key): int(value) for key, value in counts.items()},
        "retained_products_only": True,
        "generated_propagation": False,
    }


def _copy_optimizer_tree(transaction: Any, source: Path, output_name: str) -> tuple[str, dict[str, Any]]:
    files: list[Path] = []
    entries = 0
    total = 0
    for path in sorted(source.rglob("*")):
        entries += 1
        if entries > _MAX_OPTIMIZATION_ENTRIES:
            raise ValueError("Imaging constellation output exceeds the artifact-count budget.")
        if path.is_symlink():
            raise PermissionError("Imaging constellation output contains a symbolic link.")
        if path.is_dir():
            continue
        if not path.is_file():
            raise PermissionError("Imaging constellation output contains a non-regular artifact.")
        size = int(path.stat().st_size)
        if size > _MAX_PRODUCT_BYTES:
            raise ValueError("An imaging constellation artifact exceeds the file-size budget.")
        total += size
        if total > _MAX_FLEET_INPUT_BYTES:
            raise ValueError("Imaging constellation output exceeds the aggregate artifact budget.")
        files.append(path)
    for path in files:
        relative = Path(output_name) / path.relative_to(source)
        transaction.staging.write_bytes(relative, path.read_bytes())
    return str(transaction.path / output_name), {"output_bytes": total, "output_entries": entries}


def _rebase_published_optimizer_output(
    output: Path,
    *,
    logical_base: Path,
    replacements: Mapping[str, str],
) -> dict[str, Any]:
    from sim.imaging.optimization_evidence import atomic_json, receipt

    normalized_path = output / "normalized_problem.json"
    manifest_path = output / "imaging_constellation_manifest.json"
    normalized = _strict_json_object(normalized_path.read_bytes(), "normalized imaging constellation problem")
    normalized = _replace_bound_paths(normalized, replacements)
    atomic_json(normalized_path, normalized)
    manifest = _strict_json_object(manifest_path.read_bytes(), "imaging constellation manifest")
    manifest["base_dir"] = str(logical_base)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Imaging constellation manifest has no artifact receipts.")
    artifacts["normalized_problem.json"] = receipt(normalized_path)
    atomic_json(manifest_path, manifest)
    return manifest


def _optimization_evidence_metadata(root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], int]:
    from sim.imaging.constellation_optimization import _packet

    _checked_root, manifest, summary, index = _packet(root)
    candidate_count = len(index)
    if candidate_count <= 0 or candidate_count > _MAX_OPTIMIZATION_CANDIDATES:
        raise ValueError("Imaging constellation evidence exceeds the public candidate budget.")
    total_cells = 0
    import sqlite3

    for item in index.values():
        path = root / "maps" / str(item["filename"])
        with sqlite3.connect(path) as database:
            database.execute("PRAGMA query_only=ON")
            row = database.execute("SELECT COUNT(*) FROM cells").fetchone()
        total_cells += int(row[0] if row else 0)
    if total_cells > _MAX_REQUEST_POINTS:
        raise ValueError("Imaging constellation evidence exceeds the public cell budget.")
    return manifest, summary, index, max(1, total_cells)


def _enforce_resource_ceiling(handler: Any, plan: Mapping[str, Any]) -> None:
    """Apply host-configured grant ceilings when the public host provides them."""

    enforce = getattr(handler, "_enforce_approval_resource_ceiling", None)
    if enforce is not None:
        enforce(dict(plan))


def _imaging_resource_plan(
    estimate: Any,
    *,
    input_bytes: int = 0,
    phase: str = "derive",
    output_bytes: int = 0,
) -> dict[str, Any]:
    """Serialize one native preflight plus phase and aggregate work bounds."""

    candidate = int(getattr(estimate, "candidate_evaluation_count", 0))
    discovery = int(getattr(estimate, "discovery_epoch_count", 0))
    history = int(getattr(estimate, "retained_history_epoch_count", 0))
    points = int(getattr(estimate, "point_count_upper_bound", 0))
    estimated = int(getattr(estimate, "estimated_bytes", 0))
    aggregate = candidate + discovery + history + points
    if candidate > _MAX_CANDIDATE_EVALUATIONS:
        raise ValueError("Imaging candidate-evaluation budget exceeds the public MCP limit.")
    if estimated > _MAX_ESTIMATED_BYTES:
        raise ValueError("Imaging estimated-work budget exceeds the public MCP limit.")
    return {
        "schema": "oel.imaging.resource-plan.v1",
        "phase": phase,
        "action": "proceed",
        "input_bytes": int(input_bytes),
        "output_bytes": int(output_bytes),
        "point_count": points,
        "history_epochs": history,
        "discovery_epochs": discovery,
        "candidate_evaluations": candidate,
        "estimated_bytes": estimated,
        "aggregate_work_units": aggregate,
        "aggregate_work_budget": _MAX_CANDIDATE_EVALUATIONS + _MAX_FLEET_WORK_UNITS,
        "native": estimate.to_dict() if hasattr(estimate, "to_dict") else dict(estimate),
    }


def _simple_resource_plan(
    *,
    phase: str,
    input_bytes: int,
    work_units: int,
    result_units: int = 0,
    output_bytes: int = 0,
) -> dict[str, Any]:
    """Plan bounded map/fleet/quality review work without hiding aggregation."""

    work_units = int(work_units)
    if work_units < 0 or work_units > _MAX_FLEET_WORK_UNITS:
        raise ValueError("Aggregate imaging review work exceeds the public MCP limit.")
    if int(input_bytes) > _MAX_FLEET_INPUT_BYTES:
        raise ValueError("Aggregate imaging review inputs exceed the public MCP limit.")
    return {
        "schema": "oel.imaging.resource-plan.v1",
        "phase": phase,
        "action": "proceed",
        "input_bytes": int(input_bytes),
        "output_bytes": int(output_bytes),
        "aggregate_work_units": work_units,
        "result_units": int(result_units),
        "aggregate_work_budget": _MAX_FLEET_WORK_UNITS,
    }


def _manifest_receipt(manifest: Mapping[str, Any], *, quality: bool = False) -> dict[str, Any]:
    """Expose the product kind and content hashes at the MCP boundary."""

    receipt = {
        "product_kind": str(
            manifest.get("schema")
            or ("oel.imaging.quality-intervals.v1" if quality else "oel.imaging.review.v1")
        ),
        "schema_version": manifest.get("schema_version"),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "database_sha256": manifest.get("database_sha256"),
        "product_content_sha256": manifest.get("product_content_sha256"),
        "source_database_sha256": manifest.get("source_database_sha256"),
        "source_config_sha256": manifest.get("source_config_sha256"),
        "source_run_id": manifest.get("source_run_id"),
        "analysis_id": manifest.get("analysis_id"),
        "request_sha256": manifest.get("request_sha256"),
        "model_version": manifest.get("model_version"),
        "parent_manifest_sha256": manifest.get("parent_manifest_sha256"),
        "evidence_manifest_sha256": manifest.get("evidence_manifest_sha256"),
        "analysis_identity": manifest.get("analysis_identity"),
        "counts": dict(manifest.get("counts", {})) if isinstance(manifest.get("counts"), Mapping) else {},
        "units": dict(_IMAGING_UNIT_IDENTITIES),
    }
    return receipt


def _product_artifact_paths(product: Mapping[str, Any], *, quality: bool = False) -> list[str]:
    """Return stable published files for durable operation freshness checks."""

    root = product.get("product_dir") or product.get("output_dir")
    if not isinstance(root, (str, Path)) or not str(root).strip():
        return []
    names = (
        ("quality_manifest.json", "quality_review.sqlite")
        if quality
        else ("imaging_manifest.json", "imaging_review.sqlite")
    )
    directory = Path(root)
    return [str(directory / name) for name in names]


def _tree_artifact_paths(root: Path, *, logical_root: Path | None = None) -> list[str]:
    """List bounded regular files in an evidence tree for ledger freshness."""

    result: list[str] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise PermissionError("Imaging evidence contains a symbolic link.")
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        result.append(str((logical_root / relative) if logical_root is not None else path))
    return result


def _annotate_written_product(product: Mapping[str, Any], *, quality: bool = False) -> dict[str, Any]:
    result = dict(product)
    manifest = result.get("manifest")
    if isinstance(manifest, Mapping):
        result.update(_manifest_receipt(manifest, quality=quality))
    result["artifacts"] = _product_artifact_paths(result, quality=quality)
    return result


def _map_request_result_units(manifest: Mapping[str, Any], request: Mapping[str, Any]) -> int:
    """Estimate the exact map cardinality before a sparse/global read."""

    selection = request.get("selection")
    selection_mapping = selection if isinstance(selection, Mapping) else {}
    selected: Any = None
    for key in ("cell_indices", "region_cell_indices"):
        if request.get(key) is not None:
            selected = request[key]
            break
        if selection_mapping.get(key) is not None:
            selected = selection_mapping[key]
            break
    if selected is not None:
        return len(selected)
    counts = manifest.get("counts") if isinstance(manifest.get("counts"), Mapping) else {}
    result_units = int(counts.get("cell_observations", 0) or 0)

    include_empty = request.get("include_empty_grid")
    if include_empty is None:
        include_empty = selection_mapping.get("include_empty_grid", False)
    if include_empty:
        metadata = manifest.get("metadata") if isinstance(manifest.get("metadata"), Mapping) else {}
        grid = metadata.get("grid") if isinstance(metadata.get("grid"), Mapping) else {}
        raw_order = request.get("order")
        if raw_order is None:
            raw_order = selection_mapping.get("order")
        if raw_order is None:
            raw_order = grid.get("order", 6)
        try:
            order = int(raw_order)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Imaging map order must be an integer.") from exc
        if order != raw_order or order < 0 or order > 29:
            raise ValueError("Imaging map order must be an integer in [0, 29].")
        # HEALPix Nside=2**order has exactly 12*4**order nested cells.
        result_units = max(result_units, 12 * (4 ** order))
    return result_units


def _read_bound_product_request(product: Path) -> dict[str, Any]:
    """Read the request from the protected analysis row, not from a path name."""

    from sim.imaging.store import ImagingReviewStore

    with ImagingReviewStore(str(product), protected=True) as store:
        rows = store.query("SELECT request_json FROM imaging_analyses LIMIT 2", max_rows=2)
    if len(rows) != 1:
        raise ValueError("Imaging product must contain exactly one analysis request.")
    try:
        value = json.loads(rows[0]["request_json"])
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("Imaging product request is not valid JSON.") from exc
    if not isinstance(value, Mapping):
        raise ValueError("Imaging product request is not a mapping.")
    return dict(value)


def _rewrite_fleet_paths(value: Any, replacements: Mapping[str, str]) -> Any:
    """Keep private sealed-input paths out of fleet reports."""

    if isinstance(value, Mapping):
        return {key: _rewrite_fleet_paths(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_fleet_paths(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_rewrite_fleet_paths(item, replacements) for item in value)
    if isinstance(value, str):
        return replacements.get(value, value)
    return value


def _check_request_points(request: Mapping[str, Any]) -> None:
    points = request.get("points")
    if points is not None:
        _bounded_count(points, _MAX_REQUEST_POINTS, "request.points")


def _write_product(handler: Any, output_value: str | Path, operation: Any) -> dict[str, Any]:
    output = handler.path_policy.resolve_write(output_value)
    if output.exists():
        raise FileExistsError("Imaging output directory must be new or empty.")
    # The imaging stores publish by atomic directory replacement and therefore
    # need a non-existent product root.  Stage the product as one child of a
    # transaction for its parent, then publish that child into the approved
    # final parent.  Passing the transaction root itself would make the
    # path-facing imaging writer see an already-existing directory.
    with secure_staged_output(
        handler.path_policy,
        output.parent,
        require_empty=False,
        active_opid=handler.active_operation_id,
    ) as transaction:
        result = operation(transaction.staging_path / output.name)
        # Paths returned by sim.imaging point at the private staging root until
        # publication.  Rewrite them to the approved final output path before
        # the transaction closes.
        return transaction.rewrite(result)


def _envelope(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    operation: Any,
    *,
    writes: bool = False,
    outcome_status: Any | None = None,
) -> dict[str, Any]:
    return handler._envelope(
        contract=contract,
        arguments=arguments,
        operation=operation,
        outcome_status=outcome_status or (lambda result: str(result.get("status", "completed"))),
        evidence=lambda result: {
            "complete": str(result.get("status", "completed")) == "completed",
            "empty": not bool(result),
            "truncated": bool(result.get("truncated", False)),
        },
    )


def _validate_request(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    from sim.review.imaging import validate_imaging_request

    request = arguments["request"]
    _check_request_shape(request)
    return _envelope(handler, contract, arguments, lambda: {
        "status": "completed",
        "request": validate_imaging_request(request),
        "hidden_truth_visible": False,
        "execution_authorized": False,
    })


def _validate_map_request(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    from sim.review.imaging import validate_imaging_map_request

    request = arguments["request"]
    _check_public_limits(request)
    _check_map_shape(request)
    analysis_id = str(arguments.get("analysis_id") or "scenario")
    return _envelope(handler, contract, arguments, lambda: {
        "status": "completed",
        "request": validate_imaging_map_request(request, analysis_id=analysis_id),
        "hidden_truth_visible": False,
        "execution_authorized": False,
    })


def _derive(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Any, progress: Any) -> dict[str, Any]:
    from sim.imaging.api import _grid_config
    from sim.imaging.resources import estimate_imaging_work, normalize_resource_limits
    from sim.imaging.source import load_source
    from sim.review.imaging import derive_imaging, validate_imaging_request

    run = _resolve_run(handler, arguments["run_dir"])
    request = dict(arguments["request"])
    _check_request_shape(request)
    normalized = validate_imaging_request(request)
    check = cancellation_callback(cancel_event)

    def operation() -> dict[str, Any]:
        check()
        with _snapshot_run(handler, run) as sealed_run:
            source = load_source(str(sealed_run), normalized["object_id"])
            limits = normalize_resource_limits(normalized.get("limits"))
            _grid, grid_estimate = _grid_config(
                normalized.get("grid"), estimate=True,
                max_points=limits["max_points"],
                literal_point_count=len(normalized.get("points") or ()),
            )
            estimate = estimate_imaging_work(normalized, source.history.times_s, grid=grid_estimate)
            resource_plan = _imaging_resource_plan(
                estimate,
                input_bytes=int((sealed_run / "review" / "run.sqlite").stat().st_size),
            )
            _enforce_resource_ceiling(handler, resource_plan)
            if progress:
                progress(1, 3, "Validated the bounded EO/SAR imaging request and work budget.")
            result = _write_product(
                handler,
                arguments["output_dir"],
                lambda staging: derive_imaging(str(sealed_run), normalized, output_dir=str(staging)),
            )
        if progress:
            progress(3, 3, "Published the content-bound imaging review product.")
        product_artifacts = _product_artifact_paths(result)
        return {
            "status": "completed",
            "product": _annotate_written_product(result),
            **(_manifest_receipt(result.get("manifest", {})) if isinstance(result, Mapping) else {}),
            "artifacts": [str(run / "review" / "run.sqlite"), *product_artifacts],
            "resource_plan": resource_plan,
            "request": normalized,
            "hidden_truth_visible": False,
            "non_claims": [
                "Imaging is a deterministic performance and collection-opportunity model.",
                "The product does not command a spacecraft or establish calibrated payload performance.",
            ],
        }

    return _envelope(handler, contract, arguments, operation)


def _evaluate_point(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Any, progress: Any) -> dict[str, Any]:
    from sim.imaging.api import _grid_config
    from sim.imaging.resources import estimate_imaging_work, normalize_resource_limits
    from sim.imaging.source import load_source
    from sim.review.imaging import evaluate_imaging_point, validate_imaging_request

    run = _resolve_run(handler, arguments["run_dir"])
    parent_value = arguments.get("product_dir")
    parent = None if parent_value is None else _resolve_product(handler, parent_value)
    request = dict(arguments.get("request") or {})
    if parent is not None and request:
        raise ValueError("request is only accepted when evaluating a new point without a parent product.")
    _check_request_shape(request)
    selection = arguments.get("selection")
    check = cancellation_callback(cancel_event)

    def operation() -> dict[str, Any]:
        check()
        point = {
            "latitude_deg": float(arguments["latitude_deg"]),
            "longitude_deg": float(arguments["longitude_deg"]),
            "altitude_km": float(arguments.get("altitude_km", 0.0)),
        }
        with ExitStack() as stack:
            sealed_run = stack.enter_context(_snapshot_run(handler, run))
            sealed_parent = None if parent is None else stack.enter_context(_snapshot_product(handler, parent))
            bound_request = dict(request)
            if sealed_parent is not None:
                bound_request = _read_bound_product_request(sealed_parent)
                bound_request.pop("grid", None)
            bound_request["points"] = [point]
            if not bound_request.get("object_id"):
                raise ValueError("Point evaluation requires a bound object_id in the imaging request.")
            normalized = validate_imaging_request(bound_request)
            source = load_source(str(sealed_run), normalized["object_id"])
            limits = normalize_resource_limits(normalized.get("limits"))
            _grid, grid_estimate = _grid_config(
                normalized.get("grid"), estimate=True,
                max_points=limits["max_points"],
                literal_point_count=len(normalized.get("points") or ()),
            )
            estimate = estimate_imaging_work(normalized, source.history.times_s, grid=grid_estimate)
            resource_plan = _imaging_resource_plan(
                estimate,
                input_bytes=int((sealed_run / "review" / "run.sqlite").stat().st_size),
                phase="point",
            )
            _enforce_resource_ceiling(handler, resource_plan)
            if progress:
                progress(1, 3, "Bound immutable trajectory and imaging product inputs.")
            result = _write_product(
                handler,
                arguments["output_dir"],
                lambda staging: evaluate_imaging_point(
                    str(sealed_run),
                    None if sealed_parent is None else str(sealed_parent),
                    point["latitude_deg"],
                    point["longitude_deg"],
                    output_dir=str(staging),
                    selection=selection,
                    altitude_km=point["altitude_km"],
                    **request,
                ),
            )
        check()
        if progress:
            progress(3, 3, "Published the literal-point imaging product.")
        product_artifacts = _product_artifact_paths(result)
        return {
            "status": "completed",
            "product": _annotate_written_product(result),
            **(_manifest_receipt(result.get("manifest", {})) if isinstance(result, Mapping) else {}),
            "artifacts": [str(run / "review" / "run.sqlite"), *product_artifacts],
            "resource_plan": resource_plan,
            "hidden_truth_visible": False,
            "non_claims": ["A point result is a modelled collection opportunity, not a tasking or detection record."],
        }

    return _envelope(handler, contract, arguments, operation)


def _query_map(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    from sim.imaging.store import read_imaging_manifest
    from sim.review.imaging import query_imaging_map

    request = arguments["request"]
    _check_map_shape(request)

    def operation() -> dict[str, Any]:
        product = _resolve_product(handler, arguments["product_dir"])
        with _snapshot_product(handler, product) as sealed:
            manifest = read_imaging_manifest(str(sealed), protected=True)
            result_units = _map_request_result_units(manifest, request)
            if result_units < 0:
                raise ValueError("Imaging product cell count must be non-negative.")
            if result_units > _MAX_REQUEST_POINTS:
                raise ValueError(
                    "The selected imaging map exceeds the public cell budget; provide a bounded cell selection."
                )
            plan = _simple_resource_plan(
                phase="map",
                input_bytes=int((sealed / "imaging_review.sqlite").stat().st_size)
                + int((sealed / "imaging_manifest.json").stat().st_size),
                work_units=max(1, result_units),
                result_units=result_units,
            )
            _enforce_resource_ceiling(handler, plan)
            result = query_imaging_map(str(sealed), request)
        return {
            **result,
            **_manifest_receipt(manifest),
            "resource_plan": plan,
            "hidden_truth_visible": False,
        }

    return _envelope(handler, contract, arguments, operation)


def _query_fleet(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    from sim.imaging.store import read_imaging_manifest
    from sim.review.imaging import query_imaging_fleet

    paths = arguments["product_dirs"]
    _bounded_count(paths, _MAX_FLEET_PRODUCTS, "product_dirs")
    request = arguments["request"]
    _check_map_shape(request)

    def operation() -> dict[str, Any]:
        products = [_resolve_product(handler, value) for value in paths]
        if len({str(path) for path in products}) != len(products):
            raise ValueError("product_dirs must identify distinct imaging products.")
        with ExitStack() as stack:
            sealed_products: list[Path] = []
            receipts: list[dict[str, Any]] = []
            input_bytes = 0
            result_units = 0
            for product in products:
                sealed = stack.enter_context(_snapshot_product(handler, product))
                sealed_products.append(sealed)
                manifest = read_imaging_manifest(str(sealed), protected=True)
                receipts.append(_manifest_receipt(manifest))
                input_bytes += int((sealed / "imaging_review.sqlite").stat().st_size)
                input_bytes += int((sealed / "imaging_manifest.json").stat().st_size)
                result_units = max(result_units, _map_request_result_units(manifest, request))
            if result_units < 0:
                raise ValueError("Imaging product cell count must be non-negative.")
            if result_units > _MAX_REQUEST_POINTS:
                raise ValueError(
                    "The selected imaging fleet map exceeds the public cell budget; provide a bounded cell selection."
                )
            plan = _simple_resource_plan(
                phase="fleet_map",
                input_bytes=input_bytes,
                work_units=max(1, len(sealed_products) * max(1, result_units)),
                result_units=result_units,
            )
            _enforce_resource_ceiling(handler, plan)
            result = query_imaging_fleet([str(path) for path in sealed_products], request)
        return {
            **result,
            "member_products": receipts,
            "units": dict(_IMAGING_UNIT_IDENTITIES),
            "resource_plan": plan,
            "hidden_truth_visible": False,
        }

    return _envelope(handler, contract, arguments, operation)


def _fleet_windows(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    from sim.imaging.store import read_imaging_manifest
    from sim.review.imaging import analyze_fleet_variants, analyze_fleet_windows

    products = arguments["products"]
    _bounded_count(products, _MAX_FLEET_PRODUCTS, "products")
    _bounded_count(arguments["tested_subsets"], _MAX_FLEET_SUBSETS, "tested_subsets")
    _bounded_count(arguments["windows"], _MAX_FLEET_WINDOWS, "windows")
    options = dict(arguments.get("options") or {})
    variants = arguments.get("variants") or []
    _bounded_count(variants, _MAX_FLEET_VARIANTS, "variants")
    _check_fleet_options(options, variant=arguments.get("variant"))
    for variant in variants:
        if not isinstance(variant, Mapping):
            raise ValueError("variants must contain mappings.")
        _check_fleet_options({}, variant=variant)

    def operation() -> dict[str, Any]:
        checked: dict[str, str] = {}
        receipts: list[dict[str, Any]] = []
        input_bytes = 0
        product_cell_units = 0
        with ExitStack() as stack:
            for member, raw_path in products.items():
                product = _resolve_product(handler, raw_path)
                sealed = stack.enter_context(_snapshot_product(handler, product))
                checked[str(member)] = str(sealed)
                manifest = read_imaging_manifest(str(sealed), protected=True)
                receipts.append({"member_id": str(member), **_manifest_receipt(manifest)})
                input_bytes += int((sealed / "imaging_review.sqlite").stat().st_size)
                input_bytes += int((sealed / "imaging_manifest.json").stat().st_size)
                counts = manifest.get("counts") if isinstance(manifest.get("counts"), Mapping) else {}
                product_cell_units = max(product_cell_units, int(counts.get("cell_observations", 0) or 0))
            variants_count = max(1, len(variants))
            selected_cells = options.get("region_cell_indices") or options.get("denominator_cell_indices")
            cell_units = len(selected_cells) if selected_cells is not None else max(1, product_cell_units)
            if cell_units > _MAX_REQUEST_POINTS:
                raise ValueError(
                    "The selected imaging fleet-window evidence exceeds the public cell budget; "
                    "provide bounded cell indices."
                )
            work_units = (
                len(products) * len(arguments["tested_subsets"]) * len(arguments["windows"])
                * variants_count * max(1, cell_units)
            )
            plan = _simple_resource_plan(
                phase="fleet_windows",
                input_bytes=input_bytes,
                work_units=work_units,
                result_units=len(arguments["windows"]) * variants_count,
            )
            _enforce_resource_ceiling(handler, plan)
            if variants:
                reports = analyze_fleet_variants(
                    checked, arguments["tested_subsets"], arguments["windows"], variants, **options,
                )
                result = {"status": "completed", "reports": reports}
            else:
                report = analyze_fleet_windows(
                    checked,
                    arguments["tested_subsets"],
                    arguments["windows"],
                    variant=arguments.get("variant"),
                    **options,
                )
                result = {"status": "completed", "report": report}
            replacements = {
                str(checked_member): str(products[member_id])
                for member_id, checked_member in checked.items()
            }
            result = _rewrite_fleet_paths(result, replacements)
        result.update({
            "member_products": receipts,
            "units": dict(_IMAGING_UNIT_IDENTITIES),
            "resource_plan": plan,
            "hidden_truth_visible": False,
        })
        return result

    return _envelope(handler, contract, arguments, operation)


def _derive_intervals(handler: Any, contract: ToolContract, arguments: dict[str, Any], *, cancel_event: Any, progress: Any) -> dict[str, Any]:
    from sim.imaging.api import _grid_config
    from sim.imaging.quality_api import _options as normalize_interval_options
    from sim.imaging.resources import normalize_resource_limits
    from sim.imaging.source import load_source
    from sim.imaging.store import read_imaging_manifest
    from sim.review.imaging import derive_imaging_intervals

    run = _resolve_run(handler, arguments["run_dir"])
    parent_value = arguments.get("product_dir")
    parent = None if parent_value is None else _resolve_product(handler, parent_value)
    request = dict(arguments["request"])
    _check_request_shape(request.get("imaging_request", {}) if parent is None else {})
    thresholds = request.get("thresholds")
    if thresholds is not None:
        if not isinstance(thresholds, Mapping):
            raise ValueError("request.thresholds must be a mapping.")
        _bounded_count(thresholds, 64, "request.thresholds")
    if request.get("max_evaluations") is not None:
        if type(request["max_evaluations"]) is not int or not 0 <= request["max_evaluations"] <= _MAX_INTERVAL_EVALUATIONS:
            raise ValueError(f"request.max_evaluations exceeds the public interval limit of {_MAX_INTERVAL_EVALUATIONS}.")
    if parent is None and "imaging_request" not in request:
        raise ValueError("A fresh interval derivation requires request.imaging_request.")
    if parent is not None and "imaging_request" in request:
        raise ValueError("A bound parent product cannot be combined with request.imaging_request.")
    check = cancellation_callback(cancel_event)

    def operation() -> dict[str, Any]:
        check()
        with ExitStack() as stack:
            sealed_run = stack.enter_context(_snapshot_run(handler, run))
            sealed_parent = None if parent is None else stack.enter_context(_snapshot_product(handler, parent))
            source = load_source(str(sealed_run), str((request.get("imaging_request") if sealed_parent is None else {}).get("object_id") or "")) if sealed_parent is None else None
            parent_manifest: dict[str, Any] | None = None
            if sealed_parent is not None:
                parent_manifest = read_imaging_manifest(str(sealed_parent), protected=True)
                parent_request = _read_bound_product_request(sealed_parent)
                object_id = str(parent_request.get("object_id") or "")
                source = load_source(str(sealed_run), object_id)
                bound_for_options = parent_request
            else:
                if source is None:
                    raise ValueError("Fresh interval derivation requires an imaging_request object_id.")
                bound_for_options = dict(request["imaging_request"])
            options = normalize_interval_options(request, bound_for_options, source)
            evaluations = int(options.get("max_evaluations", 0))
            points = options.get("points")
            if points is not None:
                point_count = len(points)
            elif parent_manifest is not None:
                point_count = int(parent_manifest.get("counts", {}).get("evaluated_points", 1) or 1)
            else:
                limits = normalize_resource_limits(bound_for_options.get("limits"))
                literal_count = len(bound_for_options.get("points") or ())
                _grid, grid_estimate = _grid_config(
                    bound_for_options.get("grid"),
                    estimate=True,
                    max_points=limits["max_points"],
                    literal_point_count=literal_count,
                )
                point_count = literal_count + int(getattr(grid_estimate, "selected_cells", 0) or 0)
                if point_count <= 0:
                    point_count = 1
            work_units = evaluations + point_count
            if evaluations > _MAX_INTERVAL_EVALUATIONS or work_units > _MAX_FLEET_WORK_UNITS:
                raise ValueError("Quality interval evaluation budget exceeds the public MCP limit.")
            resource_plan = _simple_resource_plan(
                phase="quality_intervals",
                input_bytes=int((sealed_run / "review" / "run.sqlite").stat().st_size),
                work_units=work_units,
                result_units=point_count,
            )
            _enforce_resource_ceiling(handler, resource_plan)
            if progress:
                progress(1, 3, "Validated the bounded quality-interval request and evaluation budget.")
            result = _write_product(
                handler,
                arguments["output_dir"],
                lambda staging: derive_imaging_intervals(
                    str(sealed_run),
                    None if sealed_parent is None else str(sealed_parent),
                    request,
                    output_dir=str(staging),
                ),
            )
        check()
        if progress:
            progress(3, 3, "Published the quality-qualified imaging intervals.")
        product_artifacts = _product_artifact_paths(result, quality=True)
        return {
            "status": "completed",
            "product": _annotate_written_product(result, quality=True),
            **(_manifest_receipt(result.get("manifest", {}), quality=True) if isinstance(result, Mapping) else {}),
            "artifacts": [str(run / "review" / "run.sqlite"), *product_artifacts],
            "resource_plan": resource_plan,
            "hidden_truth_visible": False,
        }

    return _envelope(handler, contract, arguments, operation)


def _query_intervals(handler: Any, contract: ToolContract, arguments: dict[str, Any]) -> dict[str, Any]:
    from sim.imaging.quality_store import validate_quality_product
    from sim.review.imaging import query_imaging_intervals

    if arguments.get("cell_index") is not None and (
        arguments.get("latitude_deg") is not None or arguments.get("longitude_deg") is not None
    ):
        raise ValueError("Select either cell_index or latitude/longitude for interval review.")
    if (arguments.get("latitude_deg") is None) != (arguments.get("longitude_deg") is None):
        raise ValueError("Interval point review requires both latitude and longitude.")
    def operation() -> dict[str, Any]:
        product = _resolve_quality_product(handler, arguments["product_dir"])
        with _snapshot_quality_product(handler, product) as sealed:
            manifest = validate_quality_product(str(sealed))
            counts = manifest.get("counts") if isinstance(manifest.get("counts"), Mapping) else {}
            target_count = int(counts.get("targets", counts.get("target_count", 1)) or 1)
            has_selector = arguments.get("cell_index") is not None or arguments.get("latitude_deg") is not None
            if target_count < 0:
                raise ValueError("Quality product target count must be non-negative.")
            if not has_selector and target_count > _MAX_REQUEST_POINTS:
                raise ValueError(
                    "The quality interval map exceeds the public target budget; select a cell or literal point."
                )
            plan = _simple_resource_plan(
                phase="quality_interval_query",
                input_bytes=int((sealed / "quality_review.sqlite").stat().st_size)
                + int((sealed / "quality_manifest.json").stat().st_size),
                result_units=target_count,
                work_units=max(1, target_count),
            )
            _enforce_resource_ceiling(handler, plan)
            result = query_imaging_intervals(
                str(sealed),
                latitude_deg=arguments.get("latitude_deg"),
                longitude_deg=arguments.get("longitude_deg"),
                altitude_km=float(arguments.get("altitude_km", 0.0)),
                cell_index=arguments.get("cell_index"),
            )
        return {
            "status": "completed",
            "result": result,
            **_manifest_receipt(manifest, quality=True),
            "units": dict(_IMAGING_UNIT_IDENTITIES),
            "resource_plan": plan,
            "hidden_truth_visible": False,
        }

    return _envelope(handler, contract, arguments, operation)


def _prepare_constellation_problem(
    handler: Any,
    problem_value: str,
    stack: ExitStack,
) -> tuple[Path, Path, dict[str, Any], list[dict[str, Any]], dict[str, str], bytes]:
    """Read one problem and bind all fixed member products to sealed paths."""

    source, payload = handler.path_policy.read_authorized_bytes(
        problem_value,
        maximum=64 * 1024 * 1024,
    )
    original = _strict_json_object(payload, "imaging constellation problem")
    problem = deepcopy(original)
    members, replacements = _snapshot_fixed_products(
        handler,
        problem,
        base_dir=source.parent,
        stack=stack,
    )
    private_root = Path(
        stack.enter_context(tempfile.TemporaryDirectory(prefix="oel-mcp-imaging-constellation-input-"))
    ).resolve()
    problem_path = private_root / "problem.json"
    problem_path.write_bytes(json.dumps(problem, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
    return problem_path, source.parent, original, members, replacements, payload


def _validate_imaging_constellation(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    from sim.imaging import constellation_optimization as optimizer

    def operation() -> dict[str, Any]:
        with ExitStack() as stack:
            problem_path, _logical_base, _original, members, _replacements, payload = _prepare_constellation_problem(
                handler,
                str(arguments["problem_path"]),
                stack,
            )
            normalized = optimizer.validate(problem_path)
            plan = _optimization_plan(
                normalized,
                members,
                phase="validate",
                input_bytes=len(payload) + sum(int(item["input_bytes"]) for item in members),
            )
        return {
            "status": "valid",
            "schema_version": optimizer.SCHEMA,
            "problem_sha256": hashlib.sha256(payload).hexdigest(),
            "problem": normalized,
            "resource_plan": plan,
            "retained_products": [
                {key: value for key, value in item.items() if key != "sealed_path"}
                for item in members
            ],
            "hidden_truth_visible": False,
            "execution_authorized": False,
            "non_claims": [
                "Validation checks a finite retained-product search; it does not propagate generated orbits.",
                "Candidate coverage remains bounded to the declared fixed catalog and does not prove a global optimum.",
            ],
        }

    return _envelope(handler, contract, arguments, operation, outcome_status=lambda _result: "completed")


def _run_imaging_constellation(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Any,
    progress: Any,
) -> dict[str, Any]:
    from sim.imaging import constellation_optimization as optimizer

    check = cancellation_callback(cancel_event)

    # The producer needs the secure transaction around the final output.  The
    # transaction is entered in the operation body only after resource-plan
    # approval, so no visible output or output staging is created on refusal.
    def operation_with_transaction() -> dict[str, Any]:
        check()
        output = handler.path_policy.resolve_write(arguments["output_dir"])
        if output.exists():
            raise FileExistsError("Imaging constellation output directory must be new.")
        # Keep the original problem and retained products in the durable
        # operation receipt as well as the published evidence.  A replay must
        # not silently reuse a result after one of those immutable inputs has
        # changed or disappeared.
        problem_source = handler.path_policy.authorized_read_path(
            arguments["problem_path"], kind="file"
        )
        with ExitStack() as stack:
            problem_path, logical_base, _original, members, replacements, payload = _prepare_constellation_problem(
                handler,
                str(arguments["problem_path"]),
                stack,
            )
            normalized = optimizer.validate(problem_path)
            plan = _optimization_plan(
                normalized,
                members,
                phase="run",
                input_bytes=len(payload) + sum(int(item["input_bytes"]) for item in members),
            )
            _enforce_resource_ceiling(handler, plan)
            if progress:
                progress(1, 3, "Validated the bounded retained imaging constellation catalog.")
            with secure_staged_output(
                handler.path_policy,
                output.parent,
                require_empty=False,
                active_opid=handler.active_operation_id,
            ) as transaction:
                with tempfile.TemporaryDirectory(prefix="oel-mcp-imaging-constellation-run-") as temporary:
                    private_root = Path(temporary).resolve()
                    private_output = private_root / "result"
                    result = optimizer.run(
                        problem_path,
                        private_output,
                        resume=False,
                        cache_dir=private_root / "cache",
                    )
                    check()
                    if str(result.get("status", "complete")) != "complete":
                        raise ValueError("The public imaging constellation route requires a complete result; resume is not published.")
                    manifest = _rebase_published_optimizer_output(
                        private_output,
                        logical_base=logical_base,
                        replacements=replacements,
                    )
                    _published, output_stats = _copy_optimizer_tree(transaction, private_output, output.name)
                if progress:
                    progress(3, 3, "Published replayable imaging constellation evidence.")
        artifacts = _tree_artifact_paths(output)
        artifacts.append(str(problem_source))
        for member in members:
            source_path = member.get("source_path")
            if isinstance(source_path, str):
                artifacts.extend(
                    _product_artifact_paths(
                        {"product_dir": source_path},
                        quality=str(member.get("product_kind")) == "quality",
                    )
                )
        return {
            "status": "completed",
            "schema_version": result.get("schema_version", optimizer.SCHEMA),
            "analysis_id": result.get("analysis_id"),
            "problem_sha256": hashlib.sha256(payload).hexdigest(),
            "evidence_dir": str(output),
            "manifest_path": str(output / optimizer.MANIFEST),
            "manifest": manifest,
            "artifacts": artifacts,
            "units": dict(_IMAGING_UNIT_IDENTITIES),
            "recommended_design_id": result.get("recommended_design_id"),
            "best_evaluated_design_id": result.get("best_evaluated_design_id"),
            "candidate_count": int(plan["candidate_evaluations"]),
            "resource_plan": {**plan, **output_stats},
            "retained_products": [
                {key: value for key, value in item.items() if key != "sealed_path"}
                for item in members
            ],
            "hidden_truth_visible": False,
            "execution_authorized_outputs": False,
            "non_claims": [
                "This is a deterministic score over the retained member products; it does not task, command, or contact a spacecraft.",
                "The search is exhaustive only over the finite declared fixed catalog and does not establish global optimality.",
                "Generated orbit propagation, refinement stages, and resume checkpoints remain native-only until a sealed-stage contract exists.",
            ],
        }

    return _envelope(handler, contract, arguments, operation_with_transaction)


def _query_imaging_constellation(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    from sim.imaging import constellation_optimization as optimizer

    cell_id = arguments.get("cell_id")
    latitude = arguments.get("latitude_deg")
    longitude = arguments.get("longitude_deg")
    window_start = arguments.get("window_start_s")
    if (latitude is None) != (longitude is None):
        raise ValueError("Imaging constellation point review requires both latitude and longitude.")
    if cell_id is not None and latitude is not None:
        raise ValueError("Select a cell ID or coordinates, not both.")
    if window_start is not None and (cell_id is not None or latitude is not None):
        raise ValueError("Select a rolling-window start or a map/cell selector, not both.")
    if window_start is not None:
        try:
            if not math.isfinite(float(window_start)):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("window_start_s must be finite.") from exc

    def operation() -> dict[str, Any]:
        evidence = handler.path_policy.authorized_read_path(arguments["evidence_dir"], kind="directory")
        with _snapshot_authorized_tree(
            handler,
            evidence,
            maximum_file_bytes=_MAX_PRODUCT_BYTES,
            maximum_total_bytes=_MAX_FLEET_INPUT_BYTES,
        ) as (logical, sealed, input_bytes, input_entries):
            manifest, summary, index, total_cells = _optimization_evidence_metadata(sealed)
            if cell_id is None and latitude is None and window_start is None and total_cells > _MAX_REQUEST_POINTS:
                raise ValueError("The selected imaging constellation map exceeds the public cell budget.")
            plan = {
                "schema": "oel.imaging-constellation.resource-plan.v1",
                "phase": "query",
                "action": "proceed",
                "input_bytes": int(input_bytes),
                "input_entries": int(input_entries),
                "candidate_evaluations": len(index),
                "map_count": len(index),
                "result_units": 1 if window_start is not None or cell_id is not None or latitude is not None else total_cells,
                "aggregate_work_units": 1 if window_start is not None or cell_id is not None or latitude is not None else total_cells,
                "aggregate_work_budget": _MAX_REQUEST_POINTS,
            }
            _enforce_resource_ceiling(handler, plan)
            if window_start is not None:
                result = optimizer.query_window(
                    sealed,
                    float(window_start),
                    candidate_id=arguments.get("candidate_id"),
                )
            else:
                result = optimizer.query(
                    sealed,
                    arguments.get("candidate_id"),
                    cell_id=cell_id,
                    latitude_deg=None if latitude is None else float(latitude),
                    longitude_deg=None if longitude is None else float(longitude),
                )
            manifest_bytes = (sealed / optimizer.MANIFEST).read_bytes()
            return {
                **result,
                "evidence_dir": str(logical),
                "evidence_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "analysis_id": summary.get("analysis_id"),
                "schema_version": summary.get("schema_version"),
                "resource_plan": plan,
                "hidden_truth_visible": False,
                "non_claims": [
                    "A constellation query reads retained candidate evidence; it does not rerun propagation or task a sensor.",
                    "The result is bounded to the declared design family and retained map witnesses.",
                ],
            }

    return _envelope(handler, contract, arguments, operation)


def _replay_imaging_constellation(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    from sim.imaging import constellation_optimization as optimizer
    from sim.imaging.optimization_evidence import atomic_json, receipt

    def operation() -> dict[str, Any]:
        evidence = handler.path_policy.authorized_read_path(arguments["evidence_dir"], kind="directory")
        published_artifacts: list[str] = []
        with ExitStack() as stack:
            logical_evidence, sealed_evidence, evidence_bytes, evidence_entries = stack.enter_context(
                _snapshot_authorized_tree(
                    handler,
                    evidence,
                    maximum_file_bytes=_MAX_PRODUCT_BYTES,
                    maximum_total_bytes=_MAX_FLEET_INPUT_BYTES,
                )
            )
            manifest_bytes = (sealed_evidence / optimizer.MANIFEST).read_bytes()
            manifest = _strict_json_object(manifest_bytes, "imaging constellation manifest")
            normalized = _strict_json_object(
                (sealed_evidence / optimizer.NORMALIZED).read_bytes(),
                "normalized imaging constellation problem",
            )
            base_value = manifest.get("base_dir")
            if not isinstance(base_value, str) or not base_value.strip():
                raise ValueError("Imaging constellation manifest has no retained problem base directory.")
            base_dir = Path(base_value).expanduser()
            members, replacements = _snapshot_fixed_products(
                handler,
                normalized,
                base_dir=base_dir,
                stack=stack,
            )
            atomic_json(sealed_evidence / optimizer.NORMALIZED, normalized)
            manifest["base_dir"] = str(sealed_evidence)
            artifacts = manifest.get("artifacts")
            if not isinstance(artifacts, dict):
                raise ValueError("Imaging constellation manifest has no artifact receipts.")
            artifacts[optimizer.NORMALIZED] = receipt(sealed_evidence / optimizer.NORMALIZED)
            atomic_json(sealed_evidence / optimizer.MANIFEST, manifest)
            normalized_problem = optimizer.validate(sealed_evidence / optimizer.NORMALIZED)
            plan = _optimization_plan(
                normalized_problem,
                members,
                phase="replay",
                input_bytes=evidence_bytes + sum(int(item["input_bytes"]) for item in members),
            )
            plan["input_entries"] = evidence_entries
            _enforce_resource_ceiling(handler, plan)
            result = optimizer.replay(sealed_evidence)
            published_artifacts = _tree_artifact_paths(
                sealed_evidence,
                logical_root=logical_evidence,
            )
            for member in members:
                source_path = member.get("source_path")
                if isinstance(source_path, str):
                    published_artifacts.extend(
                        _product_artifact_paths(
                            {"product_dir": source_path},
                            quality=str(member.get("product_kind")) == "quality",
                        )
                    )
        return {
            **result,
            "status": "completed" if result.get("status") == "verified" else result.get("status", "completed"),
            "evidence_dir": str(logical_evidence),
            "evidence_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "artifacts": published_artifacts,
            "units": dict(_IMAGING_UNIT_IDENTITIES),
            "resource_plan": plan,
            "hidden_truth_visible": False,
            "non_claims": [
                "Replay verifies deterministic retained fixed-catalog evidence; it does not establish operational qualification or global optimality.",
                "Replay uses sealed member products and private temporary caches only; it does not task or command a spacecraft.",
                "Generated propagation and refinement-stage replay remain native-only until a sealed-stage contract exists.",
            ],
        }

    return _envelope(handler, contract, arguments, operation)


def dispatch(
    handler: Any,
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    cancel_event: Any | None = None,
    progress: Any | None = None,
) -> dict[str, Any] | None:
    """Dispatch one imaging contract, returning ``None`` for other tools."""

    methods = {
        "oel.validate_imaging_request.v1": _validate_request,
        "oel.validate_imaging_map_request.v1": _validate_map_request,
        "oel.derive_imaging.v1": _derive,
        "oel.evaluate_imaging_point.v1": _evaluate_point,
        "oel.query_imaging_map.v1": _query_map,
        "oel.query_imaging_fleet.v1": _query_fleet,
        "oel.analyze_imaging_fleet_windows.v1": _fleet_windows,
        "oel.derive_imaging_intervals.v1": _derive_intervals,
        "oel.query_imaging_intervals.v1": _query_intervals,
        "oel.validate_imaging_constellation.v1": _validate_imaging_constellation,
        "oel.run_imaging_constellation.v1": _run_imaging_constellation,
        "oel.query_imaging_constellation.v1": _query_imaging_constellation,
        "oel.replay_imaging_constellation.v1": _replay_imaging_constellation,
    }
    method = methods.get(contract.tool_id)
    if method is None:
        return None
    if contract.tool_id in {
        "oel.derive_imaging.v1",
        "oel.evaluate_imaging_point.v1",
        "oel.derive_imaging_intervals.v1",
        "oel.run_imaging_constellation.v1",
    }:
        return method(handler, contract, arguments, cancel_event=cancel_event, progress=progress)
    return method(handler, contract, arguments)


__all__ = ["CONTRACTS", "CONTRACT_MAP", "dispatch"]
