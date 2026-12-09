"""Single-epoch samples from the same force stage used by planetary ONP."""

from __future__ import annotations

import numpy as np

from sim.config import SimulationScenarioConfig
from sim.utils.frames import ric_dcm_ir_from_rv

from .runtime import create_runtime


def enabled_planetary_object(config: SimulationScenarioConfig, object_id: str):
    """Resolve an exact enabled object from the selected configuration."""
    obj = config.objects.get(object_id)
    if obj is not None and obj.enabled:
        return obj
    enabled = sorted(name for name, candidate in config.objects.items() if candidate.enabled)
    # Bound recovery text even for large configurations or unusual identifiers.
    choices = ", ".join(repr(name) for name in enabled[:8] if len(name) <= 160)
    if len(enabled) > 8 or any(len(name) > 160 for name in enabled[:8]):
        choices = (choices + ", " if choices else "") + "…"
    raise ValueError(f"Expected an enabled planetary object ID, got {object_id!r}. "
                     f"Enabled IDs in this configuration: {choices or '(none)'}.")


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
    obj = enabled_planetary_object(config, object_id)
    if frame not in ("J2000", "RTN"):
        raise ValueError("frame must be J2000 or RTN")
    if not np.isfinite(t_s) or not 0 <= t_s <= config.simulator.duration_s:
        raise ValueError("t_s must be within the configured elapsed time interval")
    agent = create_runtime(object_id, obj, config)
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

    mass = plan.native.mass_at(t_s) if plan.schedule else plan.mass_kg

    def project(vector):
        acceleration = rotation @ vector
        return {"acceleration_km_s2": acceleration.tolist(),
                "force_N": (acceleration * (1000 * mass)).tolist()}

    return {
        "object_id": object_id, "central_body": config.simulator.central_body,
        "initial_jd_utc": config.simulator.initial_jd_utc, "elapsed_tai_s": float(t_s),
        "state_j2000_km_km_s": state.tolist(), "frame": frame,
        "axes": ["R", "T", "N"] if frame == "RTN" else ["X", "Y", "Z"],
        "mass_kg": mass, "total": project(total),
        "components": {name: project(value) for name, value in diagnostics["forces_km_s2"].items()},
    }
