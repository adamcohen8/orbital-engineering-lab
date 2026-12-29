"""Local physical-parameter observability for ORBINT studies.

This module is deliberately a thin, data-bound adapter around
``arc_observability``.  It does not infer an orbit, select a force model, or
turn a prior into evidence.  It answers the local design question: which
scaled parameter combinations are supported by the supplied joint measurement
design after nuisance directions have been projected out?

The public entry point is :func:`analyze_physical_observability`.  Requests are
JSON-shaped so that the same contract can be used by the Python, CLI, and the
OEL Manifold surfaces.  A complete request always carries immutable row IDs.  If
an U2 uncertainty packet is supplied, its joint covariance is accepted only
when its declared order matches those IDs exactly; rows are never silently
reordered.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from sim.estimation.arc_calibration import _factor as _prior_factor
from sim.estimation.arc_observability import (
    _rank_cutoff,
    analyze_arc_observability,
    select_force_subset,
)
from sim.estimation.uncertainty_propagation import verify_uncertainty_packet

REQUEST_SCHEMA = "oel.physical_observability.request.v1"
RESULT_SCHEMA = "oel.physical_observability.v1"
_HEX_DIGEST = re.compile(r"^[0-9a-fA-F]{64}$")
_FORBIDDEN_METADATA_KEY = re.compile(r"(?:ground[_-]?truth|observed[_-]?truth|evaluator|answer|oracle)", re.IGNORECASE)

_ALLOWED_REQUEST_KEYS = {
    "schema",
    "design",
    "row_ids",
    "parameter_names",
    "parameter_units",
    "parameter_scales",
    "nuisance_names",
    "physical_names",
    "physical_parameters",
    "force_names",
    "measurement_covariance",
    "u2_packet",
    "u2_order",
    "prior_covariance",
    "constraints",
    "model",
    "source_digest",
    "rank_rtol",
    "minimum_separation",
    "maximum_condition",
}

_ALLOWED_CONSTRAINT_KEYS = {
    "id",
    "kind",
    "parameter_names",
    "design",
    "row_ids",
    "measurement_covariance",
    "covariance",
    "source",
    "independent",
}


def _jsonable(value: Any) -> Any:
    """Convert numpy values to deterministic JSON-compatible values."""

    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _digest(value: Any) -> str:
    encoded = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _as_finite_array(value: Any, *, name: str, ndim: int | None = None) -> np.ndarray:
    try:
        if any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
            for v in np.asarray(value, dtype=object).flat
        ):
            raise ValueError
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values") from exc
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite numeric values")
    return array


def _row_identity(value: Any, *, index: int) -> str:
    """Return a stable row identity without changing its semantic order."""

    if isinstance(value, str):
        if not value:
            raise ValueError(f"row_ids[{index}] must not be empty")
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2 or not all(isinstance(item, str) and item for item in value):
            raise ValueError(f"row_ids[{index}] must be a non-empty string or [measurement_id, component]")
        return f"{value[0]}:{value[1]}"
    raise ValueError(f"row_ids[{index}] must be a non-empty string or [measurement_id, component]")


def _row_identities(values: Any, *, name: str) -> list[str]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a list")
    result = [_row_identity(item, index=index) for index, item in enumerate(values)]
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must contain unique immutable row IDs")
    return result


def _validate_names(
    values: Any,
    *,
    name: str,
    expected_length: int | None = None,
    allow_empty: bool = False,
    unique: bool = True,
) -> list[str]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a list of strings")
    result = list(values)
    if allow_empty:
        valid_values = all(isinstance(item, str) for item in result)
    else:
        valid_values = all(isinstance(item, str) and item for item in result)
    if not valid_values:
        description = "strings" if allow_empty else "non-empty strings"
        raise ValueError(f"{name} must be a list of {description}")
    if unique and len(result) != len(set(result)):
        raise ValueError(f"{name} must contain unique names")
    if expected_length is not None and len(result) != expected_length:
        raise ValueError(f"{name} must contain exactly {expected_length} entries")
    return result


def _rank_and_svd(
    matrix: np.ndarray, rank_rtol: float, *, threshold: float | None = None
) -> tuple[int, np.ndarray, np.ndarray]:
    if matrix.ndim != 2:
        raise ValueError("design matrix must be two-dimensional")
    _, singular_values, right_vectors = np.linalg.svd(matrix, full_matrices=matrix.shape[0] < matrix.shape[1])
    if singular_values.size == 0:
        return 0, singular_values, right_vectors
    if threshold is None:
        threshold = _rank_cutoff(matrix, singular_values[0], rank_rtol)
    rank = int(np.sum(singular_values > threshold))
    return rank, singular_values, right_vectors


def _normalise_direction(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float).copy()
    if vector.size == 0:
        return vector
    pivot = int(np.argmax(np.abs(vector)))
    if vector[pivot] < 0.0:
        vector *= -1.0
    return vector


def _directions(
    matrix: np.ndarray,
    names: Sequence[str],
    units: Sequence[str],
    rank_rtol: float,
    *,
    threshold: float | None = None,
) -> tuple[int, list[float], list[dict[str, Any]], list[dict[str, Any]]]:
    rank, singular_values, right_vectors = _rank_and_svd(matrix, rank_rtol, threshold=threshold)
    combinations: list[dict[str, Any]] = []
    null_directions: list[dict[str, Any]] = []
    for index in range(rank):
        vector = _normalise_direction(right_vectors[index])
        combinations.append(
            {
                "index": index,
                "singular_value": float(singular_values[index]),
                "coordinates": "scaled",
                "components": {
                    name: float(coefficient)
                    for name, coefficient in zip(names, vector, strict=True)
                    if abs(float(coefficient)) > 1.0e-12
                },
                "units": {name: units[pos] for pos, name in enumerate(names)},
            }
        )
    for index in range(rank, right_vectors.shape[0]):
        vector = _normalise_direction(right_vectors[index])
        null_directions.append(
            {
                "index": index,
                "coordinates": "scaled",
                "components": {
                    name: float(coefficient)
                    for name, coefficient in zip(names, vector, strict=True)
                    if abs(float(coefficient)) > 1.0e-12
                },
                "units": {name: units[pos] for pos, name in enumerate(names)},
            }
        )
    return rank, [float(item) for item in singular_values], combinations, null_directions


def _nuisance_residual(
    design: np.ndarray,
    physical_indices: Sequence[int],
    nuisance_indices: Sequence[int],
    rank_rtol: float,
    cancellation_floor: np.ndarray | None,
    retained_basis: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    physical = design[:, list(physical_indices)]
    if not nuisance_indices:
        return physical.copy(), None, None
    nuisance = design[:, list(nuisance_indices)]
    if retained_basis is None:
        basis, singular_values, directions = np.linalg.svd(nuisance, full_matrices=False)
        threshold = _rank_cutoff(nuisance, singular_values[0], rank_rtol)
        retained_basis = directions[singular_values > threshold]
    else:
        # Refit the augmented nuisance directions from the remaining rows.
        # Slicing the left singular vectors can amplify their roundoff when
        # the withheld block carried nearly all of a direction's weight.
        # Keep the original columns when all directions were selected.
        restricted = nuisance if len(retained_basis) == nuisance.shape[1] else nuisance @ retained_basis.T
        basis, singular_values, _ = np.linalg.svd(restricted, full_matrices=False)
        # Use only machine precision here. A second relative rank decision
        # could discard a still-present confounder after removing rows.
        threshold = np.finfo(float).eps * max(nuisance.shape) * np.linalg.norm(nuisance)
    projector_basis = basis[:, singular_values > threshold]
    residual = physical - projector_basis @ (projector_basis.T @ physical)
    # A relative SVD on the residual alone promotes cancellation noise to
    # full strength when the whole signal lies in the nuisance span.
    if cancellation_floor is None:
        floor = max(rank_rtol, np.finfo(float).eps * max(design.shape))
        cancellation_floor = floor * np.linalg.norm(physical, axis=0)
    residual[:, np.linalg.norm(residual, axis=0) <= cancellation_floor] = 0.0
    return residual, cancellation_floor, retained_basis


def _validate_covariance_shape(value: Any, *, name: str, dimension: int) -> np.ndarray:
    array = _as_finite_array(value, name=name)
    if array.ndim == 1:
        if array.shape != (dimension,):
            raise ValueError(f"{name} must contain exactly {dimension} variances")
        if np.any(array <= 0.0):
            raise ValueError(f"{name} variances must be positive")
        return array
    if array.shape != (dimension, dimension):
        raise ValueError(f"{name} must have shape ({dimension}, {dimension})")
    if not np.allclose(array, array.T, rtol=0.0, atol=1.0e-12):
        raise ValueError(f"{name} must be symmetric")
    eigenvalues = np.linalg.eigvalsh(array)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if np.min(eigenvalues) < -1.0e-10 * scale:
        raise ValueError(f"{name} must be positive semidefinite")
    return array


def _full_covariance(value: np.ndarray, dimension: int) -> np.ndarray:
    if value.ndim == 1:
        return np.diag(value)
    if value.shape != (dimension, dimension):
        raise ValueError("covariance has an unexpected dimension")
    return value


def _extract_u2_covariance(
    packet_value: Any,
    *,
    row_ids: Sequence[str],
    declared_order: Any,
    measurement_count: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not isinstance(packet_value, Mapping):
        raise ValueError("u2_packet must be a JSON object")
    packet = packet_value
    # Portable evidence packets may wrap the exact U2 result under ``result``.
    if "forecast" not in packet and isinstance(packet.get("result"), Mapping):
        packet = packet["result"]
    try:
        if not verify_uncertainty_packet(packet):
            raise ValueError("uncertainty digest mismatch")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"u2_packet failed validation: {exc}") from exc
    forecast = packet.get("forecast")
    if not isinstance(forecast, Mapping):
        raise ValueError("u2_packet must contain a forecast object")
    covariance = forecast.get("covariance")
    if covariance is None:
        covariance = packet.get("covariance")
    if covariance is None:
        raise ValueError("u2_packet does not contain a joint forecast covariance")
    covariance_array = _validate_covariance_shape(
        covariance, name="u2_packet forecast covariance", dimension=measurement_count
    )
    metadata = packet.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    nested = forecast.get("metadata")
    nested = nested if isinstance(nested, Mapping) else {}
    # A valid packet digest can still bind inconsistent covariance row labels.
    orders = [metadata.get("order"), packet.get("order"), nested.get("order"), declared_order]
    if all(order is None for order in orders):
        raise ValueError("u2_packet must declare metadata.order (or request u2_order) for exact row binding")
    packet_ids = list(row_ids)
    for order in orders:
        if order is not None and _row_identities(order, name="u2_packet order") != packet_ids:
            raise ValueError("u2_packet order does not exactly match request row_ids; refusing silent reordering")
    if "units" in metadata and "units" in nested and _jsonable(metadata["units"]) != _jsonable(nested["units"]):
        raise ValueError("u2_packet forecast and packet units disagree")
    if covariance_array.shape[0] != len(packet_ids):
        raise ValueError("u2_packet covariance dimension does not match its declared order")
    digest = packet.get("digest")
    return covariance_array, {
        "source": "u2_packet",
        "packet_schema": packet.get("schema"),
        "packet_digest": digest,
        "order": list(packet_ids),
        "exact_order_match": True,
    }


def _validate_model(model: Any) -> dict[str, Any]:
    if model is None:
        return {"status": "unbound", "identity": None, "warning": "no model identity supplied"}
    if not isinstance(model, Mapping):
        raise ValueError("model must be a JSON object")
    model_copy = _jsonable(model)
    forbidden = [str(key) for key in model_copy if _FORBIDDEN_METADATA_KEY.search(str(key))]
    if forbidden:
        raise ValueError(f"model contains unsupported fields: {sorted(forbidden)}")
    return {
        "status": "bound",
        "identity": model_copy,
        "digest": _digest(model_copy),
    }


def _constraint_rows(
    constraints: Any,
    *,
    names: Sequence[str],
    base_row_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Validate independent measurement rows used to augment the design.

    A constraint is not a weak synthetic prior.  Its ``design`` contains
    partials for the named subset of parameters, and its rows are whitened by
    the supplied covariance before being appended to the original design.
    ``prior_covariance`` remains the separate prior-only path.
    """

    if constraints is None:
        return []
    if not isinstance(constraints, Sequence) or isinstance(constraints, (str, bytes)):
        raise ValueError("constraints must be a list")
    rows: list[dict[str, Any]] = []
    ids: set[str] = set()
    used_row_ids = set(base_row_ids)
    for index, raw in enumerate(constraints):
        if not isinstance(raw, Mapping):
            raise ValueError(f"constraints[{index}] must be an object")
        unknown = set(raw) - _ALLOWED_CONSTRAINT_KEYS
        if unknown:
            raise ValueError(f"constraints[{index}] contains unsupported fields: {sorted(unknown)}")
        identifier = raw.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"constraints[{index}].id must be a non-empty string")
        if identifier in ids:
            raise ValueError(f"constraints contains duplicate id {identifier!r}")
        ids.add(identifier)
        kind = raw.get("kind", "independent")
        if kind != "independent":
            raise ValueError(
                "constraints are independent measurement rows; use prior_covariance for prior-only influence"
            )
        independent = raw.get("independent", True)
        if independent is not True:
            raise ValueError(f"constraints[{index}] has conflicting kind={kind!r} and independent={independent!r}")
        parameter_names = _validate_names(
            raw.get("parameter_names"),
            name=f"constraints[{index}].parameter_names",
        )
        if any(name not in names for name in parameter_names):
            raise ValueError(f"constraints[{index}].parameter_names must be drawn from parameter_names")
        if "design" not in raw:
            raise ValueError(f"constraints[{index}] must provide named measurement design rows")
        constraint_design = _as_finite_array(raw["design"], name=f"constraints[{index}].design", ndim=2)
        if constraint_design.shape[1] != len(parameter_names):
            raise ValueError(f"constraints[{index}].design column count must match its parameter_names")
        if constraint_design.shape[0] == 0:
            raise ValueError(f"constraints[{index}].design must contain at least one row")
        if "row_ids" not in raw:
            raise ValueError(f"constraints[{index}] must provide immutable row_ids")
        constraint_row_ids = _row_identities(raw["row_ids"], name=f"constraints[{index}].row_ids")
        if len(constraint_row_ids) != constraint_design.shape[0]:
            raise ValueError(f"constraints[{index}].row_ids length must equal its design row count")
        if used_row_ids & set(constraint_row_ids):
            raise ValueError(f"constraints[{index}].row_ids must not collide with existing measurement rows")
        used_row_ids.update(constraint_row_ids)
        if "measurement_covariance" in raw and "covariance" in raw:
            raise ValueError(f"constraints[{index}] must use only measurement_covariance or covariance")
        covariance_key = "measurement_covariance" if "measurement_covariance" in raw else "covariance"
        covariance = _validate_covariance_shape(
            raw.get(covariance_key, np.ones(constraint_design.shape[0])),
            name=f"constraints[{index}].{covariance_key}",
            dimension=constraint_design.shape[0],
        )
        source = raw.get("source")
        if source is not None and not isinstance(source, str):
            raise ValueError(f"constraints[{index}].source must be a string when supplied")
        rows.append(
            {
                "id": identifier,
                "kind": kind,
                "independent": independent,
                "parameter_names": list(parameter_names),
                "design": constraint_design,
                "row_ids": constraint_row_ids,
                "covariance": covariance,
                "source": source,
            }
        )
    return rows


def _analysis_with_prior(
    design: np.ndarray,
    names: Sequence[str],
    scales: np.ndarray,
    nuisance_names: Sequence[str],
    physical_names: Sequence[str],
    measurement_covariance: np.ndarray | None,
    prior_covariance: np.ndarray | None,
    rank_rtol: float,
    minimum_separation: float,
) -> Any:
    return analyze_arc_observability(
        design,
        parameter_names=names,
        measurement_covariance=measurement_covariance,
        parameter_scales=scales,
        nuisance_names=nuisance_names,
        force_names=physical_names,
        prior_covariance=prior_covariance,
        rank_rtol=rank_rtol,
        minimum_separation=minimum_separation,
    )


def _augment_with_constraints(
    design: np.ndarray,
    measurement_covariance: np.ndarray | None,
    row_ids: Sequence[str],
    parameter_names: Sequence[str],
    constraints: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    """Append independent constraint rows and a block-diagonal covariance."""

    if not constraints:
        return design.copy(), None if measurement_covariance is None else measurement_covariance.copy(), list(row_ids)
    base_rows = design.shape[0]
    extra_rows = sum(np.asarray(row["design"]).shape[0] for row in constraints)
    augmented = np.zeros((base_rows + extra_rows, design.shape[1]), dtype=float)
    augmented[:base_rows] = design
    augmented_ids = list(row_ids)
    offset = base_rows
    parameter_indices = {name: index for index, name in enumerate(parameter_names)}
    for row in constraints:
        block = np.asarray(row["design"], dtype=float)
        indices = [parameter_indices[name] for name in row["parameter_names"]]
        augmented[offset : offset + block.shape[0], indices] = block
        augmented_ids.extend(row["row_ids"])
        offset += block.shape[0]

    # Keep independent variances on the linear-space whitening path, also
    # when one-row constraints use the equivalent 1x1 matrix spelling.
    blocks = [np.asarray(row["covariance"], dtype=float) for row in constraints]
    if (measurement_covariance is None or measurement_covariance.ndim == 1) and all(
        block.ndim == 1 or block.shape == (1, 1) for block in blocks
    ):
        base = np.ones(base_rows, dtype=float) if measurement_covariance is None else measurement_covariance
        variances = np.concatenate([base, *(block.ravel() for block in blocks)])
        return np.asfortranarray(augmented), variances, augmented_ids

    base_covariance = (
        np.eye(base_rows, dtype=float)
        if measurement_covariance is None
        else _full_covariance(np.asarray(measurement_covariance, dtype=float), base_rows)
    )
    covariance = np.zeros((base_rows + extra_rows, base_rows + extra_rows), dtype=float)
    covariance[:base_rows, :base_rows] = base_covariance
    offset = base_rows
    for row in constraints:
        block = np.asarray(row["covariance"], dtype=float)
        row_count = np.asarray(row["design"]).shape[0]
        covariance[offset : offset + row_count, offset : offset + row_count] = _full_covariance(block, row_count)
        offset += row_count
    return augmented, covariance, augmented_ids


def _physical_diagnostics(
    report: Any,
    *,
    parameter_names: Sequence[str],
    parameter_units: Sequence[str],
    physical_names: Sequence[str],
    nuisance_names: Sequence[str],
    rank_rtol: float,
    physical_threshold: float | None = None,
    cancellation_floor: np.ndarray | None = None,
    retained_basis: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute data-only physical geometry from one arc report."""

    scaled_design = np.asarray(report.whitened_scaled_design, dtype=float)
    physical_indices = [parameter_names.index(name) for name in physical_names]
    nuisance_indices = [parameter_names.index(name) for name in nuisance_names]
    physical_residual, cancellation_floor, nuisance_basis = _nuisance_residual(
        scaled_design, physical_indices, nuisance_indices, rank_rtol, cancellation_floor, retained_basis
    )
    physical_rank, physical_singular, combinations, null_directions = _directions(
        physical_residual,
        physical_names,
        [parameter_units[parameter_names.index(name)] for name in physical_names],
        rank_rtol,
        threshold=physical_threshold,
    )
    data_rank, _, _ = _rank_and_svd(scaled_design, rank_rtol)
    full_physical_rank = physical_rank == len(physical_names)
    if physical_rank == 0:
        conclusion = "no_data_information"
    elif full_physical_rank:
        conclusion = "locally_identifiable_after_nuisance_projection"
    else:
        conclusion = "only_combinations_identifiable_after_nuisance_projection"

    # Compare rank at one resolution across both row and column withholding.
    if physical_threshold is None:
        physical_threshold = _rank_cutoff(physical_residual, physical_singular[0], rank_rtol)
    individual_withholding: list[dict[str, Any]] = []
    for local_index, name in enumerate(physical_names):
        retained = np.delete(physical_residual, local_index, axis=1)
        retained_rank = int(np.count_nonzero(np.linalg.svd(retained, compute_uv=False) > physical_threshold))
        rank_loss = physical_rank - retained_rank
        individual_withholding.append(
            {
                "parameter": name,
                "rank_with_parameter": physical_rank,
                "rank_without_parameter": retained_rank,
                "rank_loss": rank_loss,
                "individually_supported": bool(rank_loss > 0),
            }
        )
    supported_parameters = [row["parameter"] for row in individual_withholding if row["individually_supported"]]
    return {
        "rank": data_rank,
        "full_parameter_rank": bool(report.data_full_rank),
        "physical_rank_after_nuisance_projection": physical_rank,
        "physical_dimension": len(physical_names),
        "physical_full_rank_after_nuisance_projection": full_physical_rank,
        "conclusion": conclusion,
        "singular_values": [float(value) for value in report.singular_values],
        "physical_singular_values": [float(value) for value in physical_singular],
        "observable_combinations": combinations,
        "singular_directions": null_directions,
        "individual_withholding": individual_withholding,
        "individually_supported_parameters": supported_parameters,
        "physical_residual": physical_residual,
        "physical_threshold": physical_threshold,
        "cancellation_floor": cancellation_floor,
        "nuisance_basis": nuisance_basis,
        "missing_constraint_or_observation": (
            "No physical direction survives nuisance projection."
            if physical_rank == 0
            else "Add an observation or independent constraint whose partial is outside the current physical design span."
            if not full_physical_rank
            else None
        ),
    }


def analyze_physical_observability(request: dict[str, Any]) -> dict[str, Any]:
    """Analyze local physical-parameter observability.

    The result is JSON-ready and deliberately separates the data-only answer
    from the posterior obtained after applying priors or independent
    constraints.  A tight prior can make a posterior numerically finite while
    leaving the data-only conclusion rank-deficient; callers must use the
    latter for identifiability claims.
    """

    if not isinstance(request, Mapping):
        raise ValueError("request must be a JSON object")
    unknown = set(request) - _ALLOWED_REQUEST_KEYS
    if unknown:
        raise ValueError(f"request contains unsupported fields: {sorted(unknown)}")
    schema = request.get("schema", REQUEST_SCHEMA)
    if schema != REQUEST_SCHEMA:
        raise ValueError(f"request schema must be {REQUEST_SCHEMA!r}")
    for key in ("design", "row_ids", "parameter_names"):
        if key not in request:
            raise ValueError(f"request is missing required field {key!r}")

    design = _as_finite_array(request["design"], name="design", ndim=2)
    measurement_count, parameter_count = design.shape
    if measurement_count == 0 or parameter_count == 0:
        raise ValueError("design must contain at least one row and one parameter column")
    row_ids = _row_identities(request["row_ids"], name="row_ids")
    if len(row_ids) != measurement_count:
        raise ValueError("row_ids length must equal the number of design rows")
    parameter_names = _validate_names(
        request["parameter_names"],
        name="parameter_names",
        expected_length=parameter_count,
    )
    parameter_units = _validate_names(
        request.get("parameter_units", [""] * parameter_count),
        name="parameter_units",
        expected_length=parameter_count,
        allow_empty=True,
        unique=False,
    )
    if "parameter_scales" in request:
        scales = _as_finite_array(request["parameter_scales"], name="parameter_scales", ndim=1)
        if scales.shape != (parameter_count,):
            raise ValueError(f"parameter_scales must contain exactly {parameter_count} entries")
        if np.any(scales <= 0.0):
            raise ValueError("parameter_scales must be positive")
    else:
        scales = np.ones(parameter_count, dtype=float)

    nuisance_names = _validate_names(request.get("nuisance_names", []), name="nuisance_names")
    if any(name not in parameter_names for name in nuisance_names):
        raise ValueError("nuisance_names must be drawn from parameter_names")
    alias_values = [
        request.get("physical_names"),
        request.get("physical_parameters"),
        request.get("force_names"),
    ]
    aliases = [value for value in alias_values if value is not None]
    if len(aliases) > 1:
        first = _validate_names(aliases[0], name="physical_names")
        for alias in aliases[1:]:
            if _validate_names(alias, name="physical_names") != first:
                raise ValueError("physical_names, physical_parameters, and force_names must agree when combined")
    if aliases:
        physical_names = _validate_names(aliases[0], name="physical_names")
    else:
        physical_names = [name for name in parameter_names if name not in nuisance_names]
    if not physical_names:
        raise ValueError("at least one physical parameter is required")
    if any(name not in parameter_names for name in physical_names):
        raise ValueError("physical_names must be drawn from parameter_names")
    if set(physical_names) & set(nuisance_names):
        raise ValueError("physical_names and nuisance_names must be disjoint")
    if set(physical_names) | set(nuisance_names) != set(parameter_names):
        raise ValueError("physical_names and nuisance_names must cover every parameter exactly once")

    measurement_covariance: np.ndarray | None = None
    covariance_binding: dict[str, Any] = {
        "source": "identity",
        "exact_order_match": True,
        "order": list(row_ids),
    }
    if "measurement_covariance" in request and "u2_packet" in request:
        raise ValueError(
            "provide either measurement_covariance or u2_packet, not both; covariance provenance must be unambiguous"
        )
    if "measurement_covariance" in request:
        measurement_covariance = _validate_covariance_shape(
            request["measurement_covariance"],
            name="measurement_covariance",
            dimension=measurement_count,
        )
        covariance_binding = {
            "source": "direct",
            "exact_order_match": True,
            "order": list(row_ids),
        }
    elif "u2_packet" in request:
        measurement_covariance, covariance_binding = _extract_u2_covariance(
            request["u2_packet"],
            row_ids=row_ids,
            declared_order=request.get("u2_order"),
            measurement_count=measurement_count,
        )
    if request.get("u2_order") is not None:
        declared_order = _row_identities(request["u2_order"], name="u2_order")
        if declared_order != row_ids:
            raise ValueError("u2_order must exactly match row_ids")

    raw_prior = None
    if "prior_covariance" in request:
        raw_prior = _validate_covariance_shape(
            request["prior_covariance"],
            name="prior_covariance",
            dimension=parameter_count,
        )
    constraints = _constraint_rows(request.get("constraints"), names=parameter_names, base_row_ids=row_ids)
    effective_prior = raw_prior
    augmented_design, augmented_covariance, augmented_row_ids = _augment_with_constraints(
        design,
        measurement_covariance,
        row_ids,
        parameter_names,
        constraints,
    )
    model_binding = _validate_model(request.get("model"))
    source_digest = request.get("source_digest")
    if source_digest is not None:
        if not isinstance(source_digest, str) or not _HEX_DIGEST.fullmatch(source_digest):
            raise ValueError("source_digest must be a 64-character hexadecimal SHA-256 digest")
        source_digest = source_digest.lower()
    for key in ("rank_rtol", "minimum_separation", "maximum_condition"):
        if key in request and type(request[key]) not in (int, float):
            raise ValueError(f"{key} must be numeric")
    rank_rtol = float(request.get("rank_rtol", 1.0e-10))
    if not math.isfinite(rank_rtol) or not 0.0 < rank_rtol < 1.0:
        raise ValueError("rank_rtol must lie strictly between zero and one")
    minimum_separation = float(request.get("minimum_separation", 0.05))
    if not math.isfinite(minimum_separation) or minimum_separation < 0.0:
        raise ValueError("minimum_separation must be finite and non-negative")
    maximum_condition = float(request.get("maximum_condition", 1.0e8))
    if not math.isfinite(maximum_condition) or maximum_condition <= 0.0:
        raise ValueError("maximum_condition must be finite and positive")

    data_report = _analysis_with_prior(
        design,
        parameter_names,
        scales,
        nuisance_names,
        physical_names,
        measurement_covariance,
        None,
        rank_rtol,
        minimum_separation,
    )
    posterior_report = _analysis_with_prior(
        design,
        parameter_names,
        scales,
        nuisance_names,
        physical_names,
        measurement_covariance,
        effective_prior,
        rank_rtol,
        minimum_separation,
    )
    constrained_report = _analysis_with_prior(
        augmented_design,
        parameter_names,
        scales,
        nuisance_names,
        physical_names,
        augmented_covariance,
        None,
        rank_rtol,
        minimum_separation,
    )
    data_diagnostics = _physical_diagnostics(
        data_report,
        parameter_names=parameter_names,
        parameter_units=parameter_units,
        physical_names=physical_names,
        nuisance_names=nuisance_names,
        rank_rtol=rank_rtol,
    )
    constrained_diagnostics = _physical_diagnostics(
        constrained_report,
        parameter_names=parameter_names,
        parameter_units=parameter_units,
        physical_names=physical_names,
        nuisance_names=nuisance_names,
        rank_rtol=rank_rtol,
    )
    conclusion = data_diagnostics["conclusion"]
    supported_parameters = data_diagnostics["individually_supported_parameters"]

    try:
        selection = select_force_subset(
            constrained_report if constraints else data_report,
            minimum_separation=minimum_separation,
            maximum_condition=maximum_condition,
        )
    except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
        selection = {"status": "unavailable", "reason": str(exc)}

    constraint_withholding: list[dict[str, Any]] = []
    if constraints:
        for removed in constraints:
            remaining_constraints = [row for row in constraints if row["id"] != removed["id"]]
            remaining_design, remaining_covariance, remaining_row_ids = _augment_with_constraints(
                design,
                measurement_covariance,
                row_ids,
                parameter_names,
                remaining_constraints,
            )
            remaining_report = _analysis_with_prior(
                remaining_design,
                parameter_names,
                scales,
                nuisance_names,
                physical_names,
                remaining_covariance,
                None,
                rank_rtol,
                minimum_separation,
            )
            del remaining_row_ids
            remaining_diagnostics = _physical_diagnostics(
                remaining_report,
                parameter_names=parameter_names,
                parameter_units=parameter_units,
                physical_names=physical_names,
                nuisance_names=nuisance_names,
                rank_rtol=rank_rtol,
                physical_threshold=constrained_diagnostics["physical_threshold"],
                cancellation_floor=constrained_diagnostics["cancellation_floor"],
                retained_basis=constrained_diagnostics["nuisance_basis"],
            )
            constraint_withholding.append(
                {
                    "id": removed["id"],
                    "kind": removed["kind"],
                    "rows": list(removed["row_ids"]),
                    "physical_rank_with_constraint": constrained_diagnostics["physical_rank_after_nuisance_projection"],
                    "physical_rank_without_constraint": remaining_diagnostics[
                        "physical_rank_after_nuisance_projection"
                    ],
                    "physical_rank_loss": constrained_diagnostics["physical_rank_after_nuisance_projection"]
                    - remaining_diagnostics["physical_rank_after_nuisance_projection"],
                    "individually_supported_with_constraint": constrained_diagnostics[
                        "individually_supported_parameters"
                    ],
                    "individually_supported_without_constraint": remaining_diagnostics[
                        "individually_supported_parameters"
                    ],
                    "constraint_adds_physical_information": bool(
                        constrained_diagnostics["physical_rank_after_nuisance_projection"]
                        > remaining_diagnostics["physical_rank_after_nuisance_projection"]
                    ),
                }
            )

    prior_present = raw_prior is not None
    # Positive-definite measurement noise preserves the prior support in
    # calibrate_arc. Use its correlation-scaled rank convention so small
    # variances in mixed physical units are not mistaken for fixed parameters.
    posterior_full_rank = posterior_report.posterior_covariance is not None and (
        raw_prior is None or _prior_factor(raw_prior).shape[1] == parameter_count
    )
    missing_reason = data_diagnostics["missing_constraint_or_observation"]
    prior_dict = posterior_report.to_dict()
    data_dict = data_report.to_dict()
    constrained_dict = constrained_report.to_dict()
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "owner": "sim.estimation.arc_observability",
        "request_schema": schema,
        "request_digest": _digest(_jsonable(request)),
        "source_digest": source_digest,
        "model_binding": model_binding,
        "row_ids": list(row_ids),
        "parameter_names": list(parameter_names),
        "parameter_units": list(parameter_units),
        "parameter_scales": [float(value) for value in scales],
        "nuisance_names": list(nuisance_names),
        "physical_names": list(physical_names),
        "covariance_binding": covariance_binding,
        "constraint_row_ids": [row_id for row in constraints for row_id in row["row_ids"]],
        "data_only": {
            "rank": data_diagnostics["rank"],
            "full_parameter_rank": data_diagnostics["full_parameter_rank"],
            "physical_rank_after_nuisance_projection": data_diagnostics["physical_rank_after_nuisance_projection"],
            "physical_dimension": data_diagnostics["physical_dimension"],
            "physical_full_rank_after_nuisance_projection": data_diagnostics[
                "physical_full_rank_after_nuisance_projection"
            ],
            "conclusion": data_diagnostics["conclusion"],
            "singular_values": data_diagnostics["singular_values"],
            "physical_singular_values": data_diagnostics["physical_singular_values"],
            "observable_combinations": data_diagnostics["observable_combinations"],
            "singular_directions": data_diagnostics["singular_directions"],
            "individual_withholding": data_diagnostics["individual_withholding"],
            "individually_supported_parameters": data_diagnostics["individually_supported_parameters"],
            "missing_constraint_or_observation": missing_reason,
            "arc_report": data_dict,
        },
        "constrained_data": {
            "physical_dimension": len(physical_names),
            "present": bool(constraints),
            "row_ids": list(augmented_row_ids),
            "constraint_count": len(constraints),
            "rank": constrained_diagnostics["rank"],
            "physical_rank_after_nuisance_projection": constrained_diagnostics[
                "physical_rank_after_nuisance_projection"
            ],
            "physical_full_rank_after_nuisance_projection": constrained_diagnostics[
                "physical_full_rank_after_nuisance_projection"
            ],
            "conclusion": constrained_diagnostics["conclusion"],
            "singular_values": constrained_diagnostics["singular_values"],
            "physical_singular_values": constrained_diagnostics["physical_singular_values"],
            "observable_combinations": constrained_diagnostics["observable_combinations"],
            "singular_directions": constrained_diagnostics["singular_directions"],
            "individual_withholding": constrained_diagnostics["individual_withholding"],
            "individually_supported_parameters": constrained_diagnostics["individually_supported_parameters"],
            "arc_report": constrained_dict,
        },
        "nuisance_projection": {
            "nuisance_names": list(nuisance_names),
            "physical_names": list(physical_names),
            "projected_out": bool(nuisance_names),
            "rank": data_diagnostics["physical_rank_after_nuisance_projection"],
            "dimension": len(physical_names),
            "conclusion": conclusion,
        },
        "prior_influence": {
            "present": prior_present,
            "source": "prior_covariance" if raw_prior is not None else "none",
            "data_only_conclusion": conclusion,
            "posterior_available": posterior_report.posterior_covariance is not None,
            "posterior_full_rank": posterior_full_rank,
            "variance_reduction": _jsonable(posterior_report.posterior_variance_reduction),
            "std_reduction": _jsonable(posterior_report.posterior_std_reduction),
            "prior_dominated_parameters": [name for name in physical_names if name not in supported_parameters]
            if prior_present
            else [],
            "posterior_report": prior_dict,
        },
        "constraints": [
            {
                "id": row["id"],
                "kind": row["kind"],
                "independent": row["independent"],
                "parameter_names": row["parameter_names"],
                "row_ids": row["row_ids"],
                "row_count": len(row["row_ids"]),
                "source": row["source"],
                "numerically_applied": True,
            }
            for row in constraints
        ],
        "constraint_withholding": constraint_withholding,
        "force_selection": _jsonable(selection),
    }
    result["digest"] = _digest(result)
    return _jsonable(result)


__all__ = [
    "REQUEST_SCHEMA",
    "RESULT_SCHEMA",
    "analyze_physical_observability",
]
