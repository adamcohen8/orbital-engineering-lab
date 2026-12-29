"""Bounded object-major native OGP sensitivity histories."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter

import numpy as np

from sim.dynamics.orbit.ogp_sensitivity import AXES, BASIS, OUTPUTS, UNITS
from sim.dynamics.orbit.tle import TLEElements
from sim.rust_ogp_backend import (
    _numeric_elements,
    _sensitivity_class,
    _validate_ogp_minutes,
    resolve_ogp_batch_workers,
)

_DEFAULT_BUDGET = 64 << 20
_ROW = np.dtype(
    [
        ("state", "<f8", (6,)),
        ("jacobian", "<f8", (6, 7)),
        ("time_partial_per_min", "<f8", (6,)),
        ("validity", "S15"),
        ("reason", "S32"),
        ("time_available", "?"),
    ]
)


@dataclass(frozen=True)
class OGPSensitivityBlock:
    """Read-only [object, time] records. Errors use global zero-based indices."""

    schema = "oel.ogp.sensitivity_batch.v1"
    model_revision = "oel.ogp.wgs72.improved.v1"
    frame = "TEME"
    basis = BASIS
    time_coordinate = "minutes_since_fixed_utc_epoch"
    input_axes = AXES
    input_units = UNITS
    output_axes = OUTPUTS

    object_start: int
    time_start: int
    source_ids: tuple[str, ...]
    elements: tuple[TLEElements, ...]
    minutes: np.ndarray
    rows: np.ndarray
    errors: tuple[tuple[int, int, str], ...]
    workers_allocated: int
    workers_used: int
    reserved_bytes: int
    initialization_s: float
    kernel_s: float
    binding_s: float
    transfer_s: float

    @property
    def state(self):
        return self.rows["state"]

    @property
    def jacobian(self):
        return self.rows["jacobian"]

    @property
    def time_partial_per_min(self):
        return self.rows["time_partial_per_min"]


def _time_shape(minutes, objects):
    # Never materialize a long range or nested sequence to plan a block.
    invalid = "Expected numeric minutes with shape [time] or [object, time]"
    if isinstance(minutes, np.ndarray):
        if minutes.ndim not in (1, 2) or not minutes.size or minutes.dtype.kind not in "iuf":
            raise ValueError(invalid)
        if minutes.ndim == 2 and minutes.shape[0] != objects:
            raise ValueError(invalid)
        return minutes.shape[-1], minutes.ndim == 1
    if not isinstance(minutes, Sequence) or not len(minutes) or isinstance(minutes, (str, bytes)):
        raise ValueError(invalid)
    if np.isscalar(minutes[0]):
        return len(minutes), True
    if len(minutes) != objects:
        raise ValueError(invalid)
    try:
        samples = len(minutes[0])
        if not samples or any(len(row) != samples for row in minutes):
            raise ValueError(invalid)
    except TypeError as exc:
        raise ValueError(invalid) from exc
    return samples, False


def _blocks(elements, minutes, source_ids, workers, budget, *, dense):
    if isinstance(budget, bool) or not isinstance(budget, Integral) or not 0 < budget <= np.iinfo(np.intp).max:
        raise ValueError("memory_budget_bytes must be a positive platform-sized integer")
    budget = int(budget)
    objects = len(elements)
    if not objects or any(not isinstance(p, TLEElements) for p in elements):
        raise ValueError("Expected a nonempty sequence of TLEElements")
    if (
        isinstance(source_ids, str)
        or len(source_ids) != objects
        or any(not isinstance(x, str) or not x.strip() for x in source_ids)
    ):
        raise ValueError("Provide one nonempty source_id per object")
    samples, shared = _time_shape(minutes, objects)
    batch = _sensitivity_class("OGPSensitivityBatch")
    if batch.ROW_BYTES != _ROW.itemsize:
        raise RuntimeError("Incompatible OGP sensitivity batch layout")
    base, per_sample = batch.OBJECT_BUDGET, batch.SAMPLE_BUDGET
    per_object = base + samples * per_sample
    required = objects * per_object if dense else base + per_sample
    if required > budget:
        raise MemoryError(f"OGP sensitivity block requires {required} bytes, budget is {budget}")
    # Preserve flattened object order even when one history exceeds the budget.
    width = max(1, budget // per_object)
    depth = min(samples, (budget - base) // per_sample)
    for i in range(0, objects, width):
        start = perf_counter()
        group = tuple(elements[i : i + width])
        labels = tuple(source_ids[i : i + width])
        numeric = [_numeric_elements(p) if str(p.ephemeris_type).strip() in ("", "0") else None for p in group]
        allocated = resolve_ogp_batch_workers(workers)
        native = batch(numeric, budget)
        initialized = perf_counter() - start
        for j in range(0, samples, depth):
            n = min(depth, samples - j)
            shape = (len(group), n)
            start = perf_counter()
            if shared:
                axis = minutes[j : j + n]
            elif isinstance(minutes, np.ndarray):
                axis = minutes[i : i + len(group), j : j + n]
            else:
                axis = [row[j : j + n] for row in minutes[i : i + len(group)]]
            _validate_ogp_minutes(axis)
            axis = np.asarray(axis)
            if axis.dtype.kind not in "iuf" or axis.shape != ((n,) if shared else shape):
                raise ValueError("Expected numeric minutes for each sample")
            wire = np.asarray(axis, dtype="<f8").tobytes()
            times = np.broadcast_to(np.frombuffer(wire, dtype="<f8").reshape(axis.shape), shape)
            sent = perf_counter()
            data, failures, used, kernel = native.sample_bytes(wire, n, allocated)
            received = perf_counter()
            rows = np.frombuffer(data, dtype=_ROW).reshape(shape)
            errors = tuple((i + k // n, j + k % n, message) for k, message in failures)
            transfer = (sent - start) + (perf_counter() - received)
            yield OGPSensitivityBlock(
                i,
                j,
                labels,
                group,
                times,
                rows,
                errors,
                allocated,
                used,
                len(group) * (base + n * per_sample),
                initialized,
                kernel,
                received - sent - kernel,
                transfer,
            )
            del data, rows, wire, times, errors, failures, axis
            initialized = 0.0
        del native, numeric


def iter_ogp_sensitivity_teme(
    elements: Sequence[TLEElements],
    minutes,
    *,
    source_ids: Sequence[str],
    workers: int | None = None,
    memory_budget_bytes: int = _DEFAULT_BUDGET,
) -> Iterator[OGPSensitivityBlock]:
    """Stream complete objects, or consecutive slices of one long history.

    Input sequences must remain stable throughout iteration. Use a numeric
    ndarray for a large time grid. Release each result before retaining another.
    The budget covers one block, excluding caller inputs and retained outputs.
    """
    return _blocks(elements, minutes, source_ids, workers, memory_budget_bytes, dense=False)


def ogp_sensitivity_teme_batch(
    elements: Sequence[TLEElements],
    minutes,
    *,
    source_ids: Sequence[str],
    workers: int | None = None,
    memory_budget_bytes: int = _DEFAULT_BUDGET,
) -> OGPSensitivityBlock:
    """Return one dense block or raise MemoryError before native initialization."""
    return next(_blocks(elements, minutes, source_ids, workers, memory_budget_bytes, dense=True))
