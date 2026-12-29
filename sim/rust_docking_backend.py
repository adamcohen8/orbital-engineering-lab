"""Native synchronized docking mechanics.

The Rust owner integrates the complete pair or mated 6-DOF state.  Python
callbacks are deliberately limited to the already-authorized contact and
flight-software wrench policy at each RK4 stage; they do not integrate or
modify the state.  This keeps docking's physical event policy in the host
while making the stage derivatives, central gravity, mass weighting and
attitude updates use the maintained native mechanical kernels.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sim.dynamics.attitude.rigid_body import _add_guardrail_counts
from sim.rust_orbit_backend import _extension


def _class(name: str):
    native = _extension()
    value = getattr(native, name, None)
    if value is None:
        raise RuntimeError(
            "Rust docking backend requires an oel_rust_orbit wheel with "
            f"{name}"
        )
    return value


def _state(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have finite shape {shape}")
    return np.ascontiguousarray(array)


class DockingPairContext:
    """Rust owner for a synchronized pair of spacecraft states."""

    def __init__(self, mu_km3_s2: float, masses_kg: np.ndarray, inertias_kg_m2: np.ndarray):
        masses = _state(masses_kg, (2,), "masses_kg")
        inertias = _state(inertias_kg_m2, (2, 3, 3), "inertias_kg_m2")
        self._context = _class("DockingPairContext")(
            float(mu_km3_s2), masses.tolist(), inertias.reshape(-1).tolist()
        )

    def step(
        self,
        state: np.ndarray,
        start_time_s: float,
        dt_s: float,
        wrench_at: Callable[[float, np.ndarray], list[float] | np.ndarray],
    ) -> np.ndarray:
        current = _state(state, (2, 13), "docking pair state")
        # FSW nanosecond boundaries can leave a representable positive width
        # that cannot advance the binary floating-point clock.  The owner
        # still advances its integer boundary; the physical state is unchanged.
        if float(start_time_s) + float(dt_s) <= float(start_time_s):
            return current.copy()

        def callback(time_s: float, stage: list[float]) -> list[float]:
            stage_array = _state(stage, (26,), "docking pair callback stage").reshape(2, 13)
            values = _state(wrench_at(float(time_s), stage_array), (12,), "docking stage wrench")
            return values.tolist()

        next_state, counts = self._context.step(
            current.reshape(-1).tolist(), float(start_time_s), float(dt_s), callback
        )
        _add_guardrail_counts(counts)
        return _state(next_state, (26,), "Rust docking pair state").reshape(2, 13)


class DockingMatedContext:
    """Rust owner for the rigid composite state after hard mate."""

    def __init__(
        self,
        mu_km3_s2: float,
        masses_kg: np.ndarray,
        offsets_m: np.ndarray,
        body_axes: np.ndarray,
        inertia_kg_m2: np.ndarray,
    ):
        masses = _state(masses_kg, (2,), "masses_kg")
        offsets = _state(offsets_m, (2, 3), "mated offsets_m")
        axes = _state(body_axes, (2, 3, 3), "mated body_axes")
        inertia = _state(inertia_kg_m2, (3, 3), "mated inertia_kg_m2")
        self._context = _class("DockingMatedContext")(
            float(mu_km3_s2), masses.tolist(), offsets.reshape(-1).tolist(),
            axes.reshape(-1).tolist(), inertia.reshape(-1).tolist(),
        )

    def step(
        self,
        state: np.ndarray,
        start_time_s: float,
        dt_s: float,
        actuation_at: Callable[[float, np.ndarray], list[float] | np.ndarray],
    ) -> np.ndarray:
        current = _state(state, (13,), "mated state")
        if float(start_time_s) + float(dt_s) <= float(start_time_s):
            return current.copy()

        def callback(time_s: float, stage: list[float]) -> list[float]:
            stage_array = _state(stage, (13,), "mated callback stage")
            values = _state(actuation_at(float(time_s), stage_array), (12,), "mated stage actuation")
            return values.tolist()

        next_state, counts = self._context.step(
            current.tolist(), float(start_time_s), float(dt_s), callback
        )
        _add_guardrail_counts(counts)
        return _state(next_state, (13,), "Rust mated state")


def mated_lock(
    pair: np.ndarray, masses_kg: np.ndarray, inertias_kg_m2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the hard-mate mass properties and composite state in Rust."""

    pair_array = _state(pair, (2, 13), "docking pair state")
    masses = _state(masses_kg, (2,), "masses_kg")
    inertias = _state(inertias_kg_m2, (2, 3, 3), "inertias_kg_m2")
    function = getattr(_extension(), "docking_mated_lock", None)
    if function is None:
        raise RuntimeError(
            "Rust docking backend requires an oel_rust_orbit wheel with docking_mated_lock"
        )
    offsets, body_axes, inertia, state = function(
        pair_array.reshape(-1).tolist(), masses.tolist(), inertias.reshape(-1).tolist()
    )
    return (
        _state(offsets, (6,), "Rust mated offsets").reshape(2, 3),
        _state(body_axes, (18,), "Rust mated body axes").reshape(2, 3, 3),
        _state(inertia, (9,), "Rust mated inertia").reshape(3, 3),
        _state(state, (13,), "Rust mated state"),
    )
