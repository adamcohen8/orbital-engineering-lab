"""Rust OGP-SGP4/SDP4 binding on OEL's numeric mean-element contract."""

from __future__ import annotations

import os
from importlib import import_module
from numbers import Integral

import numpy as np

from sim.dynamics.orbit.tle import TLEElements, _ogp_ephemeris_error

_FULL_LOADER_FAILURE_MARKER = "Rust orbit backend requested but oel_rust_orbit is unavailable"


def _is_full_loader_failure(error: RuntimeError) -> bool:
    return _FULL_LOADER_FAILURE_MARKER in str(error) or isinstance(error.__cause__, ImportError)


def _ogp_only_extension(full_error: BaseException | None = None):
    """Load the public OGP-only wheel after a recognized full-wheel failure."""
    try:
        return import_module("oel_rust_ogp")
    except ImportError as standalone_error:
        detail = (
            "Rust OGP requires the oel_rust_ogp wheel or a compatible "
            "oel_rust_orbit wheel. "
            "See docs/ogp-parallelism.md for the public source build."
        )
        if full_error is not None:
            detail += f" Full-wheel compatibility failure: {full_error}."
        detail += f" OGP-only wheel import failure: {standalone_error}."
        raise RuntimeError(detail) from standalone_error


def _extension():
    """Use the full compatible native wheel or the public OGP-only build."""
    try:
        import_module("oel_rust_orbit")
    except ImportError as full_error:
        return _ogp_only_extension(full_error)
    from sim.rust_orbit_backend import _extension as orbit_extension

    try:
        native = orbit_extension()
    except RuntimeError as full_error:
        # A package can import successfully while its compiled child is an
        # older/incompatible wheel. Only catch the orbit loader's explicit
        # availability/compatibility failure; propagation errors must surface.
        if not _is_full_loader_failure(full_error):
            raise
        return _ogp_only_extension(full_error)
    if getattr(native, "OGPContext", None) is not None:
        return native
    return _ogp_only_extension(RuntimeError("full oel_rust_orbit wheel does not expose OGPContext"))


def _validate_ogp_minutes(offsets: object) -> None:
    """Reject time units, complex values and masks before a lossy float cast."""
    # NaT can cast to a finite -9e18 minutes. Inspect nested rows before
    # stacking loses their masks, and unwrap object cells before conversion.
    if isinstance(offsets, np.ndarray):
        if np.ma.is_masked(offsets) or offsets.dtype.kind in "mMc":
            raise ValueError("OGP time offsets must be unmasked values in real minutes.")
        if offsets.dtype.kind != "O":
            return
        offsets = offsets.flat
    elif not isinstance(offsets, (list, tuple)):
        if isinstance(offsets, (np.datetime64, np.timedelta64, complex, np.complexfloating)):
            raise ValueError("OGP time offsets must be unmasked values in real minutes.")
        return
    for offset in offsets:
        _validate_ogp_minutes(offset)


def _numeric_elements(elements: TLEElements) -> list[float]:
    if error := _ogp_ephemeris_error(elements):
        raise ValueError(error)
    return [
        float(elements.epoch_jd_utc),
        float(elements.mean_motion_rev_per_day),
        float(elements.eccentricity),
        float(elements.inclination_deg),
        float(elements.raan_deg),
        float(elements.argp_deg),
        float(elements.mean_anomaly_deg),
        float(elements.bstar),
    ]


class RustOGPContext:
    """One initialized Rust OGP record; accepts arbitrary time-query order."""

    def __init__(self, elements: TLEElements) -> None:
        self._native = _extension().OGPContext(_numeric_elements(elements))

    def propagate(self, tsince_min: float) -> tuple[np.ndarray, np.ndarray]:
        _validate_ogp_minutes(tsince_min)
        if hasattr(self._native, "propagate_bytes"):
            values = np.frombuffer(self._native.propagate_bytes(float(tsince_min)), dtype="<f8").copy()
            return values[:3], values[3:]
        position, velocity = self._native.propagate(float(tsince_min))
        return np.asarray(position, dtype=np.float64), np.asarray(velocity, dtype=np.float64)

    def propagate_many(self, tsince_min: np.ndarray | list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _validate_ogp_minutes(tsince_min)
        times = np.asarray(tsince_min, dtype=np.float64).reshape(-1)
        if hasattr(self._native, "propagate_many_bytes"):
            positions, velocities, sparse_errors = self._native.propagate_many_bytes(np.asarray(times, dtype="<f8").tobytes())
            errors = np.full(times.shape, "", dtype=object)
            for index, error in sparse_errors:
                errors[index] = error
            return (np.frombuffer(positions, dtype="<f8").reshape(-1, 3).copy(),
                    np.frombuffer(velocities, dtype="<f8").reshape(-1, 3).copy(), errors)
        positions, velocities, errors = self._native.propagate_many(times.tolist())
        return (
            np.asarray(positions, dtype=np.float64).reshape(-1, 3),
            np.asarray(velocities, dtype=np.float64).reshape(-1, 3),
            np.asarray(errors, dtype=object),
        )


def resolve_ogp_batch_workers(requested: int | None = None) -> int:
    """Allocate native workers within the current campaign branch's budget."""
    from sim.execution.worker_budget import (
        CAMPAIGN_WORKER_COUNT_ENV,
        OBJECT_WORKER_BUDGET_ENV,
        TOTAL_PROCESS_BUDGET_ENV,
        worker_budget_value,
    )

    if requested is not None and (isinstance(requested, bool) or not isinstance(requested, Integral) or requested < 0):
        raise ValueError("Rust OGP workers must be a nonnegative integer or None.")
    cpu_cap = max(1, int(os.cpu_count() or 1) - 1)
    workers = min(int(requested or min(4, cpu_cap)), cpu_cap)
    budgets = {}
    for name in (OBJECT_WORKER_BUDGET_ENV, CAMPAIGN_WORKER_COUNT_ENV, TOTAL_PROCESS_BUDGET_ENV):
        raw = worker_budget_value(name)
        if raw in (None, ""):
            continue
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer when set.") from exc
        minimum = 0 if name == OBJECT_WORKER_BUDGET_ENV else 1
        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum} when set.")
        budgets[name] = value
    object_cap = budgets.get(OBJECT_WORKER_BUDGET_ENV)
    campaigns = budgets.get(CAMPAIGN_WORKER_COUNT_ENV, 1)
    if object_cap is not None:
        workers = min(workers, max(1, object_cap))
    elif campaigns > 1:
        # No inner allocation: the outer campaign owns all parallel slots.
        workers = 1
    total = budgets.get(TOTAL_PROCESS_BUDGET_ENV)
    if total is not None:
        # Campaign owners retain their slots while native child threads run.
        cap = max(1, total // campaigns - 1) if campaigns > 1 else total
        workers = min(workers, cap)
    return max(1, workers)


def propagate_batch(
    elements: list[TLEElements], time_grid: np.ndarray, *, workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One binary batch boundary, with the older wheel's row API as fallback."""

    positions, velocities, errors, _ = propagate_batch_with_telemetry(elements, time_grid, workers=workers)
    return positions, velocities, errors


def propagate_batch_with_telemetry(
    elements: list[TLEElements], time_grid: np.ndarray, *, workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    _validate_ogp_minutes(time_grid)
    allocated = resolve_ogp_batch_workers(workers)
    native = _extension()
    shape = (*time_grid.shape, 3)
    errors = np.full(time_grid.shape, "", dtype=object)
    telemetry: dict[str, object] = {
        "binding": "OGPContext.propagate_many",
        "workers_requested": int(workers or 0),
        "workers_allocated": allocated,
        "workers_used": 1,
        "execution_backend": "serial",
        "reason": "compatible wheel uses serial propagation",
    }
    if hasattr(native, "ogp_propagate_batch_parallel_bytes") or hasattr(native, "ogp_propagate_batch_bytes"):
        rows = []
        for index, element in enumerate(elements):
            try:
                rows.append(_numeric_elements(element))
            except ValueError as exc:
                # An invalid zero epoch makes native code skip this entire
                # row. Preserve the specific input diagnostic below.
                rows.append([0.0] * 8)
                errors[index, :] = str(exc)
        numeric = np.asarray(rows, dtype="<f8")
        del rows
    if hasattr(native, "ogp_propagate_batch_parallel_bytes"):
        positions, velocities, sparse_errors, used = native.ogp_propagate_batch_parallel_bytes(
            numeric.tobytes(), np.asarray(time_grid, dtype="<f8").tobytes(), time_grid.shape[1], allocated,
        )
        telemetry.update(
            binding="ogp_propagate_batch_parallel_bytes",
            workers_used=used,
            execution_backend="native_threads" if used > 1 else "serial",
            reason=("bounded object workers" if used > 1 else
                    "worker allocation is serial" if allocated == 1 else
                    "small batch, one object, or native CPU limit"),
        )
        for index, error in sparse_errors:
            errors.flat[index] = errors.flat[index] or error
        return (
            np.frombuffer(positions, dtype="<f8").reshape(shape).copy(),
            np.frombuffer(velocities, dtype="<f8").reshape(shape).copy(), errors, telemetry,
        )
    if hasattr(native, "ogp_propagate_batch_bytes"):
        telemetry["binding"] = "ogp_propagate_batch_bytes"
        positions, velocities, sparse_errors = native.ogp_propagate_batch_bytes(
            numeric.tobytes(), np.asarray(time_grid, dtype="<f8").tobytes(), time_grid.shape[1],
        )
        for index, error in sparse_errors:
            errors.flat[index] = errors.flat[index] or error
        return (
            np.frombuffer(positions, dtype="<f8").reshape(shape).copy(),
            np.frombuffer(velocities, dtype="<f8").reshape(shape).copy(),
            errors,
            telemetry,
        )
    positions = np.zeros(shape, dtype=float)
    velocities = np.zeros(shape, dtype=float)
    for index, element in enumerate(elements):
        try:
            row_pos, row_vel, row_errors = RustOGPContext(element).propagate_many(time_grid[index])
        except (RuntimeError, ValueError) as exc:
            errors[index, :] = str(exc)
            continue
        positions[index], velocities[index], errors[index] = row_pos, row_vel, row_errors
    return positions, velocities, errors, telemetry


class RustOGPObservationBatch:
    """Immutable observation and whitening arrays held natively for one fit."""

    def __init__(self, times_jd_utc, positions, velocities, factors) -> None:
        native = _extension()
        self.supports_deep_jacobian = getattr(native, "OGP_DEEP_SPACE_DERIVATIVES", False)
        if not hasattr(native, "OGPObservationBatch"):
            raise RuntimeError("Fused Rust OGP residuals require an oel_rust_orbit wheel with OGPObservationBatch.")
        observations = np.column_stack((positions, velocities))
        if hasattr(native.OGPObservationBatch, "from_bytes"):
            self._native = native.OGPObservationBatch.from_bytes(
                np.asarray(times_jd_utc, dtype="<f8").tobytes(),
                np.asarray(observations, dtype="<f8").tobytes(),
                np.asarray(factors, dtype="<f8").tobytes(),
            )
            return
        self._native = native.OGPObservationBatch(
            np.asarray(times_jd_utc, dtype=float).tolist(),
            observations.ravel().tolist(),
            np.asarray(factors, dtype=float).ravel().tolist(),
        )

    @property
    def supports_jacobian(self) -> bool:
        return hasattr(self._native, "residual_jacobian_bytes")

    def residual_and_jacobian(self, elements: TLEElements) -> tuple[np.ndarray, np.ndarray]:
        """Return whitened rows and physical element columns in the sensitivity contract order."""
        if not self.supports_jacobian:
            raise RuntimeError("OGP fit derivatives require an updated full Rust orbit wheel.")
        r, j = self._native.residual_jacobian_bytes(_numeric_elements(elements))
        residual = np.frombuffer(r, dtype="<f8")
        return residual, np.frombuffer(j, dtype="<f8").reshape(residual.size, 7)

    def residual(self, elements: TLEElements) -> np.ndarray:
        values = self._native.residual_bytes(_numeric_elements(elements))
        return np.frombuffer(values, dtype="<f8").copy()


def _sensitivity_class(name: str):
    native = _extension()
    if not hasattr(native, name):
        try:
            native = import_module("oel_rust_ogp")
        except ImportError:
            pass
    if not hasattr(native, name):
        raise RuntimeError("OGP sensitivities require a current oel_rust_orbit or oel_rust_ogp wheel.")
    return getattr(native, name)


class RustOGPSensitivityContext:
    """Prepared native element and time sensitivities, with no scalar fallback."""

    def __init__(self, elements: TLEElements) -> None:
        context = _sensitivity_class("OGPSensitivityContext")
        self.values = tuple(_numeric_elements(elements))
        self._native = context(self.values)

    def sample(self, minutes, *, columns=None, direction=None, loss_gradient=None, probes=()):
        """Use zero-based column indices and full-width physical input and loss vectors."""
        _validate_ogp_minutes(minutes)
        return self._native.sample(
            float(minutes), columns=columns, direction=direction, loss_gradient=loss_gradient,
            probes=[_numeric_elements(point) for point in probes],
        )
