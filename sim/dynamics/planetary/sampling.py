"""Single-epoch samples from the same force stage used by planetary ONP."""

from __future__ import annotations

import numpy as np

from sim.config import SimulationScenarioConfig
from sim.utils.frames import ric_dcm_ir_from_rv

from .runtime import create_runtime


def sample_planetary_forces(
    config: SimulationScenarioConfig, object_id: str, *, t_s: float = 0.0,
    state_j2000=None, frame: str = "J2000",
) -> dict:
    """Evaluate a validated object's force plan at a supplied epoch and state.

    At epoch zero the scenario initial state is the default. At another elapsed
    time supply the corresponding primary-relative J2000 position (km) and
    velocity (km/s). RTN projects physical force vectors on the instantaneous
    radial, transverse, normal basis; it adds no rotating-frame acceleration.
    """
    if config.simulator.central_body == "earth":
        raise ValueError("sample_planetary_forces requires a planetary ONP scenario")
    if object_id not in config.objects or not config.objects[object_id].enabled:
        raise ValueError(f"Expected an enabled planetary object ID, got {object_id!r}")
    if frame not in ("J2000", "RTN"):
        raise ValueError("frame must be J2000 or RTN")
    if not np.isfinite(t_s) or not 0 <= t_s <= config.simulator.duration_s:
        raise ValueError("t_s must be within the configured elapsed time interval")
    agent = create_runtime(object_id, config.objects[object_id], config)
    if state_j2000 is None:
        if t_s != 0:
            raise ValueError("Supply state_j2000 for a noninitial epoch")
        state_j2000 = np.r_[agent.truth.position_eci_km, agent.truth.velocity_eci_km_s]
    state = np.asarray(state_j2000, dtype=float)
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise ValueError("state_j2000 requires six finite position and velocity values")
    plan = agent.dynamics.orbit_propagator.plan
    total, diagnostics = plan.stage(t_s, state)
    rotation = ric_dcm_ir_from_rv(state[:3], state[3:]).T if frame == "RTN" else np.eye(3)

    def project(vector):
        acceleration = rotation @ vector
        return {"acceleration_km_s2": acceleration.tolist(),
                "force_N": (acceleration * (1000 * plan.mass_kg)).tolist()}

    return {
        "object_id": object_id, "central_body": config.simulator.central_body,
        "initial_jd_utc": config.simulator.initial_jd_utc, "elapsed_tai_s": float(t_s),
        "state_j2000_km_km_s": state.tolist(), "frame": frame,
        "axes": ["R", "T", "N"] if frame == "RTN" else ["X", "Y", "Z"],
        "mass_kg": plan.mass_kg, "total": project(total),
        "components": {name: project(value) for name, value in diagnostics["forces_km_s2"].items()},
    }
