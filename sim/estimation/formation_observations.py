"""Native cooperative relative-observation adapters for ORBINT.

The relative-OD owner already implements the deterministic propagation and
least-squares solver.  This module owns the boundary between a tracking
ledger and that solver.  It validates the chief/deputy identities, frame,
units, timing and covariance before constructing the existing
``RelativeODArc``.  Each arc has one declared native measurement mask.  The
mask is the measurement model, so angular wrapping and range-rate semantics
remain with the existing relative-OD implementation.

Mixed masks are deliberately rejected at this boundary until a joint
measurement covariance contract is available.  Callers can fit each native
arc with the same initial-state parameterization and compare the resulting
held-out evidence.  This keeps a range-only result from being silently
treated as a Cartesian observation.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from sim.estimation.partitioning import partition_time_arc, validate_selected_observations
from sim.estimation.relative_hcw_ekf import (
    HCW_MEASUREMENT_MODELS,
    hcw_measurement_dimension,
    normalize_hcw_measurement_model,
)
from sim.estimation.relative_od import (
    RelativeODArc,
    make_relative_od_arc,
    solve_batch_relative_od,
)
from sim.estimation.weighting import validate_covariance_block

NATIVE_RELATIVE_SCHEMA = "oel.orbint.native_relative_observations.v1"
_MODELS = frozenset(HCW_MEASUREMENT_MODELS)
_UNITS = {
    "relative_state": ("km", "km", "km", "km/s", "km/s", "km/s"),
    "relative_range": ("km",),
    "relative_range_rate": ("km", "km/s"),
    "relative_angles": ("rad", "rad"),
    "relative_angles_range": ("rad", "rad", "km"),
    "relative_angles_range_rate": ("rad", "rad", "km", "km/s"),
}
_COMPONENTS = {
    "relative_state": ("R_km", "I_km", "C_km", "Rdot_km_s", "Idot_km_s", "Cdot_km_s"),
    "relative_range": ("range_km",),
    "relative_range_rate": ("range_km", "range_rate_km_s"),
    "relative_angles": ("azimuth_rad", "elevation_rad"),
    "relative_angles_range": ("azimuth_rad", "elevation_rad", "range_km"),
    "relative_angles_range_rate": ("azimuth_rad", "elevation_rad", "range_km", "range_rate_km_s"),
}


@dataclass(frozen=True)
class NativeRelativeArc:
    """Validated native rows plus the existing relative-OD arc."""

    arc: RelativeODArc
    rows: tuple[dict[str, Any], ...]
    chief_id: str
    deputy_id: str
    frame: str
    measurement_model: str
    issue_cutoff_s: float | None = None

    @property
    def observation_ids(self) -> tuple[str, ...]:
        return tuple(str(row["measurement_id"]) for row in self.rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": NATIVE_RELATIVE_SCHEMA,
            "chief_id": self.chief_id,
            "deputy_id": self.deputy_id,
            "frame": self.frame,
            "measurement_model": self.measurement_model,
            "measurement_origin": self.arc.measurement_origin,
            "issue_cutoff_s": self.issue_cutoff_s,
            "observations": deepcopy(list(self.rows)),
        }


def native_units(measurement_model: str) -> tuple[str, ...]:
    """Return the required units in the native component order."""

    model = normalize_hcw_measurement_model(measurement_model)
    return _UNITS[model]


def native_components(measurement_model: str) -> tuple[str, ...]:
    """Return stable names for the native components in a mask."""

    model = normalize_hcw_measurement_model(measurement_model)
    return _COMPONENTS[model]


def make_native_relative_arc(
    observations: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    chief_id: str,
    deputy_id: str,
    measurement_model: str | None = None,
    frame: str = "RIC",
    measurement_origin: str | None = None,
    issue_cutoff_s: float | None = None,
) -> NativeRelativeArc:
    """Validate native rows and create an existing ``RelativeODArc``.

    Rows use elapsed SI seconds and native values.  The covariance is in the
    same order as ``native_components(measurement_model)``.  An ``available_s``
    field is required so an as-issued fit can enforce that all selected rows
    were available by its cutoff.  ``measurement_model`` is uniform across an
    arc because the current relative-OD solver owns one native mask at a time.
    """

    if isinstance(observations, Mapping):
        packet = observations
        if packet.get("schema", NATIVE_RELATIVE_SCHEMA) != NATIVE_RELATIVE_SCHEMA:
            raise ValueError("Unsupported native relative observation schema")
        for field, expected in (("chief_id", chief_id), ("deputy_id", deputy_id), ("frame", frame)):
            if packet.get(field, expected) != expected:
                raise ValueError(f"Native packet disagrees with {field}")
        if "measurement_model" in packet:
            declared = normalize_hcw_measurement_model(packet["measurement_model"])
            if measurement_model is not None and normalize_hcw_measurement_model(measurement_model) != declared:
                raise ValueError("Native packet disagrees with measurement_model")
            measurement_model = declared
        if "measurement_origin" in packet:
            if measurement_origin is not None and measurement_origin != packet["measurement_origin"]:
                raise ValueError("Native packet disagrees with measurement_origin")
            measurement_origin = packet["measurement_origin"]
            if measurement_origin is None:
                raise ValueError("measurement_origin must be chief or deputy")
        if packet.get("issue_cutoff_s") is not None:
            bound = _finite(packet["issue_cutoff_s"], "packet.issue_cutoff_s")
            issue_cutoff_s = bound if issue_cutoff_s is None else min(bound, _finite(issue_cutoff_s, "issue_cutoff_s"))
        observations = packet.get("observations", ())
    if measurement_origin is None:
        measurement_origin = "chief"
    if not isinstance(observations, Sequence) or isinstance(observations, (str, bytes)):
        raise ValueError("observations must be a sequence of native rows")
    if not isinstance(chief_id, str) or not chief_id.strip() or not isinstance(deputy_id, str) or not deputy_id.strip():
        raise ValueError("chief_id and deputy_id are required")
    if chief_id == deputy_id:
        raise ValueError("chief_id and deputy_id must identify different spacecraft")
    if frame != "RIC":
        raise ValueError("Native cooperative observations currently require the rectangular RIC frame")
    if measurement_origin not in {"chief", "deputy"}:
        raise ValueError("measurement_origin must be chief or deputy")
    if measurement_model is None:
        raise ValueError("measurement_model is required")
    model = normalize_hcw_measurement_model(measurement_model)
    if model not in _MODELS:
        raise ValueError(f"Unsupported native relative measurement model {model!r}")
    if len(observations) < 2:
        raise ValueError("native relative OD requires at least two observations")
    cutoff = None if issue_cutoff_s is None else _finite(issue_cutoff_s, "issue_cutoff_s")
    expected_units = list(native_units(model))
    dimension = hcw_measurement_dimension(model)
    rows: list[dict[str, Any]] = []
    times: list[float] = []
    values: list[np.ndarray] = []
    covariances: list[np.ndarray] = []
    ids: set[str] = set()
    for index, raw in enumerate(observations):
        if not isinstance(raw, Mapping):
            raise ValueError(f"observation {index} must be a mapping")
        row = dict(raw)
        identifier = row.get("measurement_id")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in ids:
            raise ValueError("native observations require unique measurement_id values")
        ids.add(identifier)
        if str(row.get("chief_id", chief_id)) != chief_id or str(row.get("deputy_id", deputy_id)) != deputy_id:
            raise ValueError(f"observation {identifier!r} has inconsistent chief/deputy identity")
        if str(row.get("frame", frame)) != frame:
            raise ValueError(f"observation {identifier!r} has an incompatible frame")
        if row.get("measurement_origin", measurement_origin) != measurement_origin:
            raise ValueError(f"observation {identifier!r} has an incompatible measurement_origin")
        row_model = normalize_hcw_measurement_model(row.get("measurement_model", model))
        if row_model != model:
            raise ValueError("mixed native measurement masks require a joint covariance contract")
        units = list(row.get("units", expected_units))
        if units != expected_units:
            raise ValueError(f"observation {identifier!r} units disagree with {model}")
        time_s = _finite(row.get("time_s"), f"observation {identifier} time_s")
        if cutoff is not None and "available_s" not in row:
            raise ValueError(f"observation {identifier!r} needs available_s at issue_cutoff_s")
        available_s = _finite(row.get("available_s", time_s), f"observation {identifier} available_s")
        if available_s < time_s:
            raise ValueError(f"observation {identifier!r} is available before its epoch")
        if cutoff is not None and available_s > cutoff:
            raise ValueError(f"observation {identifier!r} is unavailable at issue_cutoff_s")
        vector = np.asarray(row.get("values", row.get("vector")), dtype=float).reshape(-1)
        if vector.size != dimension or not np.all(np.isfinite(vector)):
            raise ValueError(f"observation {identifier!r} values must have dimension {dimension} and be finite")
        covariance = validate_covariance_block(
            row.get("covariance"), dimension=dimension, field_name=f"observation {identifier!r} covariance"
        )
        row["measurement_model"] = model
        row["frame"] = frame
        row["chief_id"] = chief_id
        row["deputy_id"] = deputy_id
        row["units"] = expected_units
        row["time_s"] = time_s
        if "available_s" in row:
            row["available_s"] = available_s
        row["values"] = vector.tolist()
        row["covariance"] = covariance.tolist()
        rows.append(row)
        times.append(time_s)
        values.append(vector)
        covariances.append(covariance)
    order = np.argsort(times)
    if not np.array_equal(order, np.arange(len(times))):
        raise ValueError("native observations must be ordered by time_s")
    if np.any(np.diff(np.asarray(times)) <= 0.0):
        raise ValueError("native observation epochs must be strictly increasing")
    arc = make_relative_od_arc(
        times_s=times,
        measurements=values,
        measurement_model=model,
        noise_diag=np.diag(covariances[0]),
        covariance_blocks=np.asarray(covariances),
        measurement_origin=measurement_origin,
    )
    return NativeRelativeArc(
        arc=arc,
        rows=tuple(rows),
        chief_id=chief_id,
        deputy_id=deputy_id,
        frame=frame,
        measurement_model=model,
        issue_cutoff_s=cutoff,
    )


def solve_native_relative_od(
    observations: NativeRelativeArc | Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    chief_id: str | None = None,
    deputy_id: str | None = None,
    measurement_model: str | None = None,
    frame: str = "RIC",
    measurement_origin: str | None = None,
    issue_cutoff_s: float | None = None,
    fit_cutoff_s: float | None = None,
    **solver_kwargs: Any,
) -> dict[str, Any]:
    """Fit a validated native arc through the existing relative-OD solver."""

    prepared = observations if isinstance(observations, NativeRelativeArc) else None
    source = prepared.to_dict() if prepared is not None else observations
    metadata = source if isinstance(source, Mapping) else {}
    native = make_native_relative_arc(
        source,
        chief_id=metadata.get("chief_id", "chief") if chief_id is None else chief_id,
        deputy_id=metadata.get("deputy_id", "deputy") if deputy_id is None else deputy_id,
        measurement_model=measurement_model,
        frame=frame,
        measurement_origin=measurement_origin,
        issue_cutoff_s=issue_cutoff_s,
    )
    if prepared is not None:
        _check_prepared_arc(prepared.arc, native.arc)

    # The solver's times are relative to the first row. Availability and
    # forecast issue epochs stay in the original ledger time system.
    partition = partition_time_arc(
        np.array([obs.time_s for obs in native.arc.observations]),
        fit_duration_s=solver_kwargs.get("fit_duration_s"),
        holdout_duration_s=solver_kwargs.get("holdout_duration_s"),
    )
    fit = [row for row, use in zip(native.rows, partition.fit_mask, strict=True) if use]
    holdout = [row for row, use in zip(native.rows, partition.holdout_mask, strict=True) if use]
    validate_selected_observations(fit, fitting=True)
    validate_selected_observations(holdout, fitting=False)
    if fit_cutoff_s is not None:
        fit_cutoff_s = _finite(fit_cutoff_s, "fit_cutoff_s")
        if native.issue_cutoff_s is not None and fit_cutoff_s > native.issue_cutoff_s:
            raise ValueError("fit_cutoff_s cannot follow issue_cutoff_s")
        if any("available_s" not in row or row["available_s"] > fit_cutoff_s for row in fit):
            raise ValueError("All fit observations need known availability by fit_cutoff_s")
        if any(row["time_s"] <= fit_cutoff_s for row in holdout):
            raise ValueError("All holdout epochs must follow fit_cutoff_s")
    result = solve_batch_relative_od(native.arc, **solver_kwargs)
    result["fit_cutoff_s"] = fit_cutoff_s
    result["fit_observation_ids"] = [row["measurement_id"] for row in fit]
    result["holdout_observation_ids"] = [row["measurement_id"] for row in holdout]
    result["native_observation_schema"] = NATIVE_RELATIVE_SCHEMA
    result["native_observation_ids"] = list(native.observation_ids)
    result["native_measurement_model"] = native.measurement_model
    result["native_components"] = list(native_components(native.measurement_model))
    result["native_units"] = list(native_units(native.measurement_model))
    result["chief_id"] = native.chief_id
    result["deputy_id"] = native.deputy_id
    result["relative_frame"] = native.frame
    result["measurement_origin"] = native.arc.measurement_origin
    result["availability_cutoff_s"] = native.issue_cutoff_s
    result["source_observations"] = deepcopy(list(native.rows))
    return result


def _check_prepared_arc(original: RelativeODArc, rebuilt: RelativeODArc) -> None:
    """Reject mutations to arrays inside a frozen arc or its source ledger."""
    if (
        original.measurement_model != rebuilt.measurement_model
        or len(original.observations) != len(rebuilt.observations)
        or any(
            a.time_s != b.time_s
            or not np.array_equal(a.vector, b.vector)
            or not np.array_equal(a.covariance, b.covariance)
            or not np.array_equal(a.noise_diag, b.noise_diag)
            for a, b in zip(original.observations, rebuilt.observations, strict=True)
        )
    ):
        raise ValueError("The prepared relative arc disagrees with its native observation ledger")


def _finite(value: Any, name: str) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    return numeric


__all__ = [
    "NATIVE_RELATIVE_SCHEMA",
    "NativeRelativeArc",
    "make_native_relative_arc",
    "native_components",
    "native_units",
    "solve_native_relative_od",
]
