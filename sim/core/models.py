from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _copy_resource_state(state: dict[str, Any]) -> dict[str, Any]:
    """Detach flat resource readings and their scalar record batches."""
    if type(state) is not dict:
        return deepcopy(state)

    # The thermal and power owners emit floats and strings, plus lists of
    # flat rows. Only exact builtins can skip the copy protocol. Delegate
    # the entire graph for nested metadata, arrays, subclasses or cycles.
    batches = {}
    memo = {}
    for key, value in state.items():
        if type(key) is not str:
            return deepcopy(state)
        if type(value) is float or type(value) is str:
            continue
        if type(value) is not list:
            return deepcopy(state)
        batch_id = id(value)
        if batch_id in memo:
            batches[key] = memo[batch_id]
            continue

        rows = []
        for row in value:
            if type(row) is not dict:
                return deepcopy(state)
            row_id = id(row)
            if row_id not in memo:
                for name, item in row.items():
                    if type(name) is not str or (type(item) is not float and type(item) is not str):
                        return deepcopy(state)
                memo[row_id] = row.copy()
            rows.append(memo[row_id])
        memo[batch_id] = batches[key] = rows
    result = state.copy()
    result.update(batches)
    return result


@dataclass
class StateTruth:
    position_eci_km: np.ndarray
    velocity_eci_km_s: np.ndarray
    attitude_quat_bn: np.ndarray
    angular_rate_body_rad_s: np.ndarray
    mass_kg: float
    t_s: float
    resource_state: dict[str, Any] | None = None

    def copy(self) -> StateTruth:
        return StateTruth(
            position_eci_km=self.position_eci_km.copy(),
            velocity_eci_km_s=self.velocity_eci_km_s.copy(),
            attitude_quat_bn=self.attitude_quat_bn.copy(),
            angular_rate_body_rad_s=self.angular_rate_body_rad_s.copy(),
            mass_kg=float(self.mass_kg),
            t_s=float(self.t_s),
            # Resource state includes mutable control ledgers and subinterval
            # evidence. A decision snapshot must not share these with truth.
            resource_state=None if self.resource_state is None else _copy_resource_state(self.resource_state),
        )


@dataclass
class StateBelief:
    state: np.ndarray
    covariance: np.ndarray
    last_update_t_s: float


@dataclass
class Command:
    thrust_eci_km_s2: np.ndarray = field(default_factory=lambda: np.zeros(3))
    torque_body_nm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mode_flags: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def zero() -> Command:
        return Command()


@dataclass(frozen=True)
class SimConfig:
    dt_s: float
    steps: int
    integrator: str = "rk4"
    realtime_mode: bool = True
    controller_budget_ms: float = 2.0
    rng_seed: int = 0
    initial_jd_utc: float | None = None
    terminate_on_earth_impact: bool = True
    earth_impact_radius_km: float = 6378.137

    def __post_init__(self) -> None:
        if self.dt_s <= 0.0:
            raise ValueError("dt_s must be positive")
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        if self.controller_budget_ms <= 0.0:
            raise ValueError("controller_budget_ms must be positive")
        if self.initial_jd_utc is not None and self.initial_jd_utc <= 0.0:
            raise ValueError("initial_jd_utc must be positive when provided")
        if self.earth_impact_radius_km <= 0.0:
            raise ValueError("earth_impact_radius_km must be positive")


@dataclass(frozen=True)
class ObjectConfig:
    object_id: str
    controller_budget_ms: float | None = None

    def budget_ms(self, default_budget_ms: float) -> float:
        return default_budget_ms if self.controller_budget_ms is None else self.controller_budget_ms


@dataclass
class SimObject:
    cfg: ObjectConfig
    truth: StateTruth
    belief: StateBelief
    dynamics: Any
    sensor: Any
    estimator: Any
    controller: Any
    actuator: Any
    limits: dict[str, Any]
    knowledge_base: Any | None = None


@dataclass
class Measurement:
    vector: np.ndarray
    t_s: float


@dataclass
class RuntimeStats:
    controller_runtime_ms: dict[str, list[float]]
    controller_skipped: dict[str, list[bool]]


@dataclass
class SimLog:
    t_s: np.ndarray
    truth_by_object: dict[str, np.ndarray]
    belief_by_object: dict[str, np.ndarray]
    applied_thrust_by_object: dict[str, np.ndarray]
    applied_torque_by_object: dict[str, np.ndarray]
    controller_runtime_ms_by_object: dict[str, np.ndarray]
    controller_skipped_by_object: dict[str, np.ndarray]
    knowledge_by_observer: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    srp_shadow_by_object: dict[str, np.ndarray] = field(default_factory=dict)
    terminated_early: bool = False
    termination_reason: str | None = None
    termination_step: int | None = None
    termination_object_id: str | None = None

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "t_s": self.t_s.tolist(),
            "truth_by_object": {k: v.tolist() for k, v in self.truth_by_object.items()},
            "belief_by_object": {k: v.tolist() for k, v in self.belief_by_object.items()},
            "knowledge_by_observer": {
                obs: {tgt: hist.tolist() for tgt, hist in by_tgt.items()}
                for obs, by_tgt in self.knowledge_by_observer.items()
            },
            "applied_thrust_by_object": {k: v.tolist() for k, v in self.applied_thrust_by_object.items()},
            "applied_torque_by_object": {k: v.tolist() for k, v in self.applied_torque_by_object.items()},
            "controller_runtime_ms_by_object": {k: v.tolist() for k, v in self.controller_runtime_ms_by_object.items()},
            "controller_skipped_by_object": {
                k: v.astype(int).tolist() for k, v in self.controller_skipped_by_object.items()
            },
            "srp_shadow_by_object": {k: v.tolist() for k, v in self.srp_shadow_by_object.items()},
            "terminated_early": bool(self.terminated_early),
            "termination_reason": self.termination_reason,
            "termination_step": self.termination_step,
            "termination_object_id": self.termination_object_id,
        }
