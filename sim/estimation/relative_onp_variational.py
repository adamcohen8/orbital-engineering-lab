from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.covariance import validate_central_steps
from sim.numeric_backend import normalize_numeric_backend
from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_state_to_eci


@dataclass(frozen=True)
class ONPRelativeVariationalResult:
    """Nonlinear ONP relative state and local initial-state transition matrix."""

    relative_state_ric: np.ndarray
    transition_matrix: np.ndarray
    chief_state_eci_km_s: np.ndarray
    deputy_state_eci_km_s: np.ndarray
    metadata: Mapping[str, Any]


def onp_relative_variational_propagate(
    initial_relative_state_ric: np.ndarray,
    dt_s: float,
    chief_initial_state_eci_km_s: np.ndarray,
    *,
    propagator: OrbitPropagator,
    context: OrbitContext,
    deputy_context: OrbitContext | None = None,
    environment: Mapping[str, Any] | None = None,
    epoch_t_s: float = 0.0,
    integration_substep_s: float = 10.0,
    perturbation_steps: np.ndarray | None = None,
    numeric_backend: str = "rust",
) -> ONPRelativeVariationalResult:
    """Propagate two ONP objects and central-difference the relative flow.

    This is the nonlinear companion to HCW/SS/TH/YA. It differentiates the
    checked-in ONP flow map in rectangular RIC coordinates; it does not create
    or approximate a separate force model. Every configured ONP acceleration
    plugin, including J2, therefore contributes to both the reference state and
    local STM.
    """

    relative0 = np.asarray(initial_relative_state_ric, dtype=float).reshape(6)
    chief0 = np.asarray(chief_initial_state_eci_km_s, dtype=float).reshape(6)
    dt = float(dt_s)
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError("dt_s must be finite and nonnegative.")
    if not np.isfinite(integration_substep_s) or integration_substep_s <= 0.0:
        raise ValueError("integration_substep_s must be finite and positive.")
    backend = normalize_numeric_backend(numeric_backend, error_message="numeric_backend must be 'python' or 'rust'.")
    steps = (
        np.array([1.0e-5] * 3 + [1.0e-8] * 3, dtype=float)
        if perturbation_steps is None
        else np.asarray(perturbation_steps, dtype=float).reshape(6)
    )
    if np.any(~np.isfinite(steps)) or np.any(steps <= 0.0):
        raise ValueError("perturbation_steps must contain six finite positive values.")
    deputy_ctx = deputy_context or context
    env = dict(environment or {})

    chief_accel0 = _chief_acceleration_or_none(propagator, chief0, epoch_t_s, context, env)
    chief = _propagate(propagator, chief0, epoch_t_s, dt, context, env, integration_substep_s)
    chief_accel_final = _chief_acceleration_or_none(
        propagator,
        chief,
        float(epoch_t_s) + dt,
        context,
        env,
    )

    trial_relatives = [relative0]
    if dt > 0.0:
        validate_central_steps(relative0, steps)
        for axis, step in enumerate(steps):
            plus, minus = relative0.copy(), relative0.copy()
            plus[axis] += step
            minus[axis] -= step
            trial_relatives.extend((plus, minus))
    initial_deputies = [
        ric_rect_state_to_eci(value, chief0[:3], chief0[3:], chief_accel_eci_km_s2=chief_accel0)
        for value in trial_relatives
    ]
    if dt > 0.0:
        # Adding the chief can erase a trial even when its RIC step survived.
        # A position step must change position, not just the rotating-frame rate.
        for axis in range(6):
            block = slice(0, 3) if axis < 3 else slice(3, 6)
            nominal = initial_deputies[0][block]
            plus, minus = initial_deputies[2 * axis + 1:2 * axis + 3]
            if (not np.isfinite([plus, minus]).all()
                    or np.array_equal(plus[block], nominal)
                    or np.array_equal(minus[block], nominal)
                    or np.array_equal(plus[block], minus[block])):
                raise ValueError(f"RIC perturbation on axis {axis} is not representable in ECI.")
    trial_deputies = None
    if backend == "rust":
        from sim.rust_relative_backend import try_orbit_trial_batch

        trial_deputies = try_orbit_trial_batch(
            propagator, np.asarray(initial_deputies), _interval_widths(dt, integration_substep_s), deputy_ctx,
        )
    if trial_deputies is None:
        trial_deputies = [
            _propagate(propagator, value, epoch_t_s, dt, deputy_ctx, env, integration_substep_s)
            for value in initial_deputies
        ]

    deputy = trial_deputies[0]
    if dt == 0.0:
        # The relative flow is exactly the identity. Differencing a round
        # trip through a much larger ECI state adds spurious STM entries.
        relative = relative0.copy()
        transition = np.eye(6)
    else:
        final_relatives = [
            eci_relative_to_ric_rect(value, chief, chief_accel_eci_km_s2=chief_accel_final)
            for value in trial_deputies
        ]
        relative = final_relatives[0]
        plus_minus = np.asarray(final_relatives[1:]).reshape(6, 12)
        if backend == "rust":
            from sim.rust_relative_backend import finite_difference_stm

            transition = finite_difference_stm(plus_minus, steps)
        else:
            transition = ((plus_minus[:, :6] - plus_minus[:, 6:]) / (2.0 * steps[:, None])).T.copy()

    metadata = {
        "model": "onp_relative_variational",
        "state_basis": "rectangular_RIC_deputy_relative_to_chief",
        "differencing": "centered" if dt > 0.0 else "identity_at_zero_duration",
        "perturbation_steps": steps.tolist(),
        "force_model_source": "supplied_OEL_Numerical_Propagator",
        "configured_plugin_count": len(propagator.plugins),
        "integration_substep_s": float(integration_substep_s),
    }
    from sim.dynamics.orbit.earth_planets import EarthPlanets
    for plugin in propagator.plugins:
        if isinstance(plugin, EarthPlanets):
            metadata["earth_planets"] = plugin.metadata()
    if backend == "rust":
        metadata["numeric_backend"] = "rust"
    return ONPRelativeVariationalResult(
        relative_state_ric=relative,
        transition_matrix=transition,
        chief_state_eci_km_s=chief,
        deputy_state_eci_km_s=deputy,
        metadata=metadata,
    )


def _interval_widths(dt_s: float, integration_substep_s: float) -> list[float]:
    widths = []
    elapsed = 0.0
    while elapsed < float(dt_s) - 1.0e-12:
        step = min(float(integration_substep_s), float(dt_s) - elapsed)
        widths.append(step)
        elapsed += step
    return widths


def _propagate(
    propagator: OrbitPropagator,
    state: np.ndarray,
    epoch_t_s: float,
    dt_s: float,
    context: OrbitContext,
    environment: Mapping[str, Any],
    integration_substep_s: float,
) -> np.ndarray:
    current = np.asarray(state, dtype=float).copy()
    elapsed = 0.0
    while elapsed < float(dt_s) - 1.0e-12:
        step = min(float(integration_substep_s), float(dt_s) - elapsed)
        current = propagator.propagate(
            current,
            step,
            float(epoch_t_s) + elapsed,
            np.zeros(3),
            dict(environment),
            context,
        )
        elapsed += step
    return current


def _chief_acceleration_or_none(
    propagator: OrbitPropagator,
    chief_state: np.ndarray,
    t_s: float,
    context: OrbitContext,
    environment: Mapping[str, Any],
) -> np.ndarray | None:
    """Resolve the supplied ONP force model for an ECI chief state."""

    if propagator.state_frame != "eci":
        raise ValueError("Relative ONP propagation requires an ECI propagator.")
    return np.asarray(
        propagator.acceleration_at(
            t_s=float(t_s),
            x_eci=np.asarray(chief_state, dtype=float).reshape(6),
            command_accel_eci_km_s2=np.zeros(3, dtype=float),
            env=dict(environment),
            ctx=context,
        ),
        dtype=float,
    ).reshape(3)
