from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from functools import partial
from itertools import chain
from numbers import Integral, Real
from pathlib import Path
from types import BuiltinFunctionType, CodeType, FunctionType, MethodType
from typing import Any, Mapping, Sequence

import numpy as np

from sim import rust_orbit_backend
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import (
    OrbitPropagator,
    _uses_builtin_propagation,
    _uses_builtin_rk4,
    j2_plugin,
)
from sim.estimation.batch_least_squares import solve_batch_least_squares
from sim.estimation.covariance import (
    _validate_normalized_covariance,
    correlation_from_covariance,
    validate_covariance,
)
from sim.estimation.maneuver_detection import chi_square_threshold
from sim.estimation.parameters import EstimatedParameter, ParameterSet
from sim.estimation.partitioning import validate_selected_observations
from sim.observations import ObservationPacket, observation_packet_from_dict
from sim.security.output_writes import mkdir_output, staged_output_file, write_output_text
from sim.utils.io import write_json

SEQUENTIAL_OD_SCHEMA_VERSION = 1
SEQUENTIAL_OD_CHECKPOINT_VERSION = 2
_CARTESIAN_COMPONENTS = ("x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s")

SequentialMeasurementModel = Callable[[Mapping[str, Any], np.ndarray], Mapping[str, Any]]


@dataclass(frozen=True)
class SequentialProcessNoise:
    """Discrete covariance policy for a Cartesian ECI orbit state.

    ``white_acceleration`` interprets the three values as continuous white
    acceleration spectral densities in km^2/s^3. ``state_random_walk`` uses
    six per-second Cartesian covariance rates in native km/km-s units.
    """

    model: str = "white_acceleration"
    spectral_density: tuple[float, ...] = (1.0e-14, 1.0e-14, 1.0e-14)

    def __post_init__(self) -> None:
        if not isinstance(self.model, str):
            raise ValueError("process noise model must be a string.")
        model = str(self.model).strip().lower()
        expected = 3 if model == "white_acceleration" else 6 if model == "state_random_walk" else 0
        if not expected:
            raise ValueError("process noise model must be 'white_acceleration' or 'state_random_walk'.")
        values = np.asarray(self.spectral_density, dtype=float).reshape(-1)
        if values.size != expected or np.any(~np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(f"{model} spectral_density must contain {expected} finite nonnegative values.")
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "spectral_density", tuple(float(value) for value in values))

    def covariance(self, dt_s: float, *, numeric_backend: str = "rust") -> np.ndarray:
        if isinstance(dt_s, (bool, np.bool_)) or not isinstance(dt_s, Real):
            raise ValueError("process-noise interval must be a finite nonnegative number.")
        try:
            dt = float(dt_s)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("process-noise interval must be a finite nonnegative number.") from exc
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError("process-noise interval must be a finite nonnegative number.")
        backend = str(numeric_backend).strip().lower()
        if backend not in {"python", "rust"}:
            raise ValueError("numeric_backend must be python or rust")
        values = np.asarray(self.spectral_density, dtype=float)
        if backend == "rust":
            from sim.rust_sequential_backend import process_noise

            return process_noise(self.model, values, dt)
        if self.model == "state_random_walk":
            return np.diag(values * dt)
        q = np.zeros((6, 6), dtype=float)
        for axis, spectral_density in enumerate(values):
            q[axis, axis] = spectral_density * dt**3 / 3.0
            q[axis, axis + 3] = spectral_density * dt**2 / 2.0
            q[axis + 3, axis] = q[axis, axis + 3]
            q[axis + 3, axis + 3] = spectral_density * dt
        return q


@dataclass(frozen=True)
class SequentialODConfig:
    estimator: str = "ekf"
    process_noise: SequentialProcessNoise = field(default_factory=SequentialProcessNoise)
    innovation_gate_probability: float = 0.999
    maneuver_warning_probability: float = 0.99
    maneuver_confirmation_probability: float = 0.999
    maneuver_confirmation_count: int = 2
    maneuver_window: int = 3
    reinitialize_after_maneuver: bool = True
    reinitialization_covariance_inflation: float = 4.0
    covariance_eigenvalue_floor: float = 1.0e-18
    finite_difference_position_step_km: float = 1.0e-3
    finite_difference_velocity_step_km_s: float = 1.0e-6
    integration_substep_s: float = 10.0
    checkpoint_interval: int = 25
    ukf_alpha: float = 0.1
    ukf_beta: float = 2.0
    ukf_kappa: float = 0.0
    numeric_backend: str = "rust"

    def __post_init__(self) -> None:
        backend = str(self.numeric_backend).strip().lower()
        if backend not in {"python", "rust"}:
            raise ValueError("numeric_backend must be python or rust")
        object.__setattr__(self, "numeric_backend", backend)
        if self.estimator not in {"ekf", "ukf"}:
            raise ValueError("estimator must be 'ekf' or 'ukf'.")
        if not isinstance(self.process_noise, SequentialProcessNoise):
            raise ValueError("process_noise must be a SequentialProcessNoise instance.")
        def finite_float(name: str) -> float:
            raw = getattr(self, name)
            if isinstance(raw, (bool, np.bool_)):
                raise ValueError(f"{name} must be a finite number.")
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be a finite number.") from exc
            if not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
            object.__setattr__(self, name, value)
            return value

        for name in (
            "innovation_gate_probability",
            "maneuver_warning_probability",
            "maneuver_confirmation_probability",
        ):
            value = finite_float(name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between zero and one.")
        if self.maneuver_warning_probability > self.maneuver_confirmation_probability:
            raise ValueError("maneuver warning probability cannot exceed confirmation probability.")
        integer_fields = (
            "maneuver_confirmation_count",
            "maneuver_window",
            "checkpoint_interval",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be a positive integer.")
            object.__setattr__(self, name, int(value))
        if self.maneuver_confirmation_count <= 0 or self.maneuver_window <= 0:
            raise ValueError("maneuver confirmation count and window must be positive.")
        if self.maneuver_confirmation_count > self.maneuver_window:
            raise ValueError("maneuver confirmation count cannot exceed the maneuver window.")
        if not isinstance(self.reinitialize_after_maneuver, (bool, np.bool_)):
            raise ValueError("reinitialize_after_maneuver must be a boolean.")
        object.__setattr__(self, "reinitialize_after_maneuver", bool(self.reinitialize_after_maneuver))
        inflation = finite_float("reinitialization_covariance_inflation")
        if inflation < 1.0:
            raise ValueError("reinitialization covariance inflation must be at least one.")
        if self.checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be positive.")
        covariance_floor = finite_float("covariance_eigenvalue_floor")
        if covariance_floor <= 0.0:
            raise ValueError("covariance_eigenvalue_floor must be finite and positive.")
        position_step = finite_float("finite_difference_position_step_km")
        velocity_step = finite_float("finite_difference_velocity_step_km_s")
        if position_step <= 0.0 or velocity_step <= 0.0:
            raise ValueError("finite-difference state steps must be finite and positive.")
        integration_step = finite_float("integration_substep_s")
        if integration_step <= 0.0:
            raise ValueError("integration_substep_s must be finite and positive.")
        ukf_alpha = finite_float("ukf_alpha")
        if ukf_alpha <= 0.0:
            raise ValueError("ukf_alpha must be finite and positive.")
        ukf_beta = finite_float("ukf_beta")
        if ukf_beta < 0.0:
            raise ValueError("ukf_beta must be finite and nonnegative.")
        ukf_kappa = finite_float("ukf_kappa")
        if 6.0 + ukf_kappa <= 0.0:
            raise ValueError("ukf_kappa must be finite and greater than -6.")


def _valid_epoch_intervals(times: np.ndarray, *, initial_time_s: float | None = None) -> bool:
    # Even finite endpoints can overflow when subtracted. An infinite interval
    # would keep the trial scheduler adding steps without reaching its target.
    if not np.isfinite(times).all():
        return False
    with np.errstate(over="ignore"):
        intervals = np.diff(times) if initial_time_s is None else np.diff(times, prepend=initial_time_s)
    return bool(np.isfinite(intervals).all() and (intervals > 0.0).all())


def run_sequential_orbit_od(
    packet: ObservationPacket | Mapping[str, Any],
    *,
    initial_state_eci_km_s: Sequence[float] | np.ndarray,
    initial_covariance: Sequence[Sequence[float]] | np.ndarray,
    config: SequentialODConfig | None = None,
    propagator: OrbitPropagator | None = None,
    orbit_context: OrbitContext | None = None,
    environment: Mapping[str, Any] | None = None,
    truth_states_eci_km_s: Sequence[Sequence[float]] | np.ndarray | None = None,
    output_dir: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    compare_batch: bool = False,
    measurement_model: SequentialMeasurementModel | None = None,
    measurement_model_id: str = "eci_cartesian_position_velocity_v1",
    dynamics_model: Any | None = None,
    allow_append: bool = False,
    _verified_prefix: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run replayable EKF/UKF orbit OD and a fixed-interval RTS smoother.

    The input is the common OEL observation packet. The initial state is at the
    first observation epoch. All state histories are canonical ECI Cartesian
    states in km and km/s. Propagation uses the supplied checked-in OEL
    ``OrbitPropagator`` and ``OrbitContext``.
    """

    packet_obj = packet if isinstance(packet, ObservationPacket) else observation_packet_from_dict(packet)
    packet_data = packet_obj.to_dict()
    # Revalidate mutable Cartesian rows. Custom models define their own rows,
    # and the imaging adapter uses legacy PV samples without a packet envelope.
    if isinstance(packet, ObservationPacket) and measurement_model is None and any(
        key in packet_data for key in ("kind", "packet_version", "observation_schema_version", "observation_contract")
    ):
        rows = observation_packet_from_dict(packet_data).observations
    else:
        rows = packet_obj.observations
    if len(rows) < 3:
        raise ValueError("sequential OD requires at least three ordered observations.")
    validate_selected_observations(rows, fitting=True)
    times = np.asarray([float(row["time_s"]) for row in rows], dtype=float)
    if not _valid_epoch_intervals(times):
        raise ValueError("sequential OD observations must have finite and strictly increasing epochs.")
    if str(packet_data.get("frame", "")).strip().upper() != "ECI":
        raise ValueError("sequential OD requires the normalized ECI observation contract.")
    cfg = config or SequentialODConfig()
    model_id = str(measurement_model_id).strip()
    if not model_id:
        raise ValueError("measurement_model_id must be non-empty.")
    if measurement_model is not None and cfg.estimator != "ekf":
        raise ValueError("Custom nonlinear sequential measurement models currently require estimator='ekf'.")
    if measurement_model is not None and compare_batch:
        raise ValueError("compare_batch is available only for the canonical Cartesian measurement model.")
    if measurement_model is not None and cfg.reinitialize_after_maneuver:
        raise ValueError(
            "Custom nonlinear measurement models require reinitialize_after_maneuver=False; "
            "Cartesian measurement reinitialization is not valid for arbitrary measurement units."
        )
    prop = propagator or OrbitPropagator(integrator="rk4", numeric_backend=cfg.numeric_backend)
    context = orbit_context or OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=100.0)
    env = dict(environment or {})
    # A receiver may wrap the augmented ONP predictor. Bind evidence to
    # the actual orbit owner rather than the unused Cartesian defaults.
    orbit_model = getattr(dynamics_model, "orbit", dynamics_model)
    if dynamics_model is None:
        x0 = _state6(initial_state_eci_km_s, "initial_state_eci_km_s")
        p0 = _covariance6(initial_covariance, "initial_covariance")
    else:
        x0 = np.asarray(initial_state_eci_km_s, dtype=float).reshape(-1)
        if x0.size != len(dynamics_model.state_names) or x0.size < 6 or not np.all(np.isfinite(x0)):
            raise ValueError("augmented initial state must match the dynamics state contract")
        p0 = validate_covariance(initial_covariance, x0.size)
        if cfg.estimator != "ekf" or cfg.reinitialize_after_maneuver or compare_batch:
            raise ValueError("augmented dynamics requires EKF, no Cartesian reset, and no legacy batch comparison")
    n = x0.size
    truth = None if truth_states_eci_km_s is None else np.asarray(truth_states_eci_km_s, dtype=float)
    if truth is not None and (truth.shape != (len(rows), n) or not np.all(np.isfinite(truth))):
        raise ValueError("truth_states_eci_km_s must be finite and match observation count and state dimension.")

    identity = {"sequential_measurement_model_id": model_id}
    if dynamics_model is not None:
        identity["dynamics_model"] = dynamics_model.identity()
        identity["initial_state"] = x0.tolist()
        identity["initial_covariance"] = p0.tolist()
    normalized_packet = packet_data.get("kind") == "oel.observation_packet"

    def digest_at(count, *, legacy=False):
        active_identity = dict(identity)
        if dynamics_model is not None:
            model_identity = dict(dynamics_model.identity())
            model_identity["events"] = [e for e in model_identity.get("events", [])
                                       if e["time_s"] <= float(rows[count - 1]["time_s"])]
            active_identity["dynamics_model"] = model_identity
        # Preserve the original checkpoint identity. Revalidation can round
        # optional attitude quaternions again without changing the OD inputs.
        prefix_data = {**packet_data, "observations": packet_data["observations"][:count], **active_identity}
        if normalized_packet and not legacy:
            # These descriptions include the new suffix. Hash every actual
            # observation in the processed prefix.
            for key in ("summary", "warnings", "measurement_type"):
                prefix_data.pop(key, None)
        return _observation_packet_digest(prefix_data)

    packet_digest = digest_at(len(rows)) if allow_append else _observation_packet_digest({**packet_data, **identity})
    checkpoint = Path(checkpoint_path).expanduser() if checkpoint_path is not None else None
    dynamics_digest = None
    if checkpoint is not None:
        from sim.estimation.augmented_dynamics import AugmentedONPDynamics

        orbit_inputs = None
        if dynamics_model is None:
            orbit_inputs = (prop, context, env)
        elif isinstance(orbit_model, AugmentedONPDynamics):
            # The model supplies its own forces. The Cartesian defaults above
            # are unused and would accept a changed physical history on append.
            orbit_inputs = (orbit_model.propagator, orbit_model.context, orbit_model.environment)
        if orbit_inputs is not None:
            # The digest binds constructor settings and force plugins, but
            # cannot identify a replaced method or the instance it runs on.
            if not _uses_builtin_propagation(orbit_inputs[0]):
                raise ValueError("checkpoint orbit dynamics cannot verify overridden propagation methods.")
            dynamics_digest = _checkpoint_dynamics_digest(*orbit_inputs)
    state = _empty_runtime(x0, p0)
    start_index = 0
    schedule = getattr(dynamics_model, "schedule", None)
    if _verified_prefix is not None:
        if resume or checkpoint is None or not allow_append or schedule is None:
            raise ValueError("Incompatible tracking revision restart")
        count = len(_verified_prefix["records"])
        _write_checkpoint(
            checkpoint,
            packet_digest=digest_at(count),
            config=cfg,
            next_index=count,
            state=_verified_prefix,
            dynamics_digest=dynamics_digest,
            schedule=schedule,
        )
        resume = True
    if resume:
        if checkpoint is None or not checkpoint.exists():
            raise ValueError("resume requires an existing checkpoint_path.")
        old = json.loads(checkpoint.read_text(encoding="utf-8"))
        if schedule is not None:
            if old.pop("checkpoint_sha256", None) != _digest(old) or old.get("command_queue") != schedule.control:
                raise ValueError("Maneuver checkpoint content or schedule mismatch")
        prefix = old.get("next_index")
        if type(prefix) is not int or not 1 <= prefix <= len(rows):
            raise ValueError("checkpoint next_index must identify an existing processed observation prefix.")
        expected = digest_at(prefix) if allow_append else packet_digest
        if allow_append and normalized_packet and old.get("packet_digest_sha256") != expected:
            # Older append checkpoints included the full packet summary.
            # Only allow that exact earlier digest against the same inputs.
            expected = digest_at(prefix, legacy=True)
        state, start_index = _load_checkpoint(checkpoint, packet_digest=expected, config=cfg, payload=old)
        records = state["records"]
        if len(records) != prefix or any(
            row["sample_index"] != i or row["time_s"] != times[i] for i, row in enumerate(records)
        ):
            raise ValueError("checkpoint records do not match the processed observation prefix.")
        # Version 2 checkpoints already record these values, including older
        # Cartesian files whose packet digest covered observations alone.
        if (not np.array_equal(records[0]["predicted_state"], x0)
                or not np.array_equal(records[0]["predicted_covariance"], p0)):
            raise ValueError("checkpoint initial state or covariance does not match.")
        if any(not np.array_equal(row["truth_state"], None if truth is None else truth[i])
               for i, row in enumerate(records)):
            raise ValueError("checkpoint truth history does not match.")
        if (not np.array_equal(records[-1]["filtered_state"], state["x"])
                or not np.array_equal(records[-1]["filtered_covariance"], state["p"])):
            raise ValueError("checkpoint filter state does not match the last processed observation.")
        if (dynamics_model is not None and dynamics_digest is not None
                and "dynamics_sha256" not in old and allow_append):
            raise ValueError("checkpoint cannot verify augmented orbit dynamics for append.")
        if dynamics_model is None and prop.plugins and "dynamics_sha256" not in old:
            raise ValueError("checkpoint orbit dynamics cannot verify the supplied force plugins.")
        if "dynamics_sha256" in old and old["dynamics_sha256"] != dynamics_digest:
            raise ValueError("checkpoint orbit dynamics do not match.")

    for index in range(start_index, len(rows)):
        row = rows[index]
        t = float(times[index])
        previous_t = float(times[index - 1]) if index > 0 else t
        dt = max(t - previous_t, 0.0)
        if index == 0 and start_index == 0:
            x_pred = state["x"].copy()
            p_pred = state["p"].copy()
            transition = np.eye(n)
            sigma_bundle = None
        elif dynamics_model is not None:
            x_pred, transition, q = dynamics_model.predict(state["x"], previous_t, dt)
            noise_path = getattr(orbit_model, "last_noise_path", None)
            if noise_path and noise_path not in state.setdefault("noise_paths", []):
                state["noise_paths"].append(noise_path)
            p_pred = dynamics_model.stabilize(transition @ state["p"] @ transition.T + q)
            sigma_bundle = None
        elif cfg.estimator == "ekf":
            x_pred, transition = _predict_ekf(
                state["x"], previous_t, dt, prop, context, env, cfg
            )
            p_pred = transition @ state["p"] @ transition.T + cfg.process_noise.covariance(
                dt, numeric_backend=cfg.numeric_backend
            )
            if dt > 0.0:
                noise_path = (
                    "rust_sequential_process_noise"
                    if cfg.numeric_backend == "rust"
                    else "python_sequential_process_noise"
                )
                if noise_path not in state["noise_paths"]:
                    state["noise_paths"].append(noise_path)
            p_pred = _project_covariance(p_pred, cfg.covariance_eigenvalue_floor)
            sigma_bundle = None
        else:
            x_pred, p_pred, sigma_bundle = _predict_ukf(
                state["x"], state["p"], previous_t, dt, prop, context, env, cfg
            )
            # The unscented forward pass already contains the exact
            # filtered-to-predicted cross covariance required by the RTS
            # backward pass.  Retaining it is both mathematically consistent
            # with the UKF and avoids a separate six-propagation EKF STM.
            transition = np.eye(6)
            if dt > 0.0:
                noise_path = (
                    "rust_sequential_process_noise"
                    if cfg.numeric_backend == "rust"
                    else "python_sequential_process_noise"
                )
                if noise_path not in state["noise_paths"]:
                    state["noise_paths"].append(noise_path)

        numeric_owner = orbit_model if orbit_model is not None else prop
        observed_paths = set(getattr(numeric_owner, "last_numeric_paths", ()))
        path = getattr(numeric_owner, "last_numeric_path", None)
        if path:
            observed_paths.add(path)
        if index and observed_paths:
            paths = state.setdefault("numeric_paths", [])
            for observed_path in sorted(observed_paths):
                if observed_path not in paths:
                    paths.append(observed_path)
        if measurement_model is None:
            z, h, r = _measurement(row)
            if n > 6:
                h = np.pad(h, ((0, 0), (0, n - 6)))
            predicted_measurement = h @ x_pred
            innovation = z - predicted_measurement
        else:
            evaluation = _validate_measurement_evaluation(measurement_model(row, x_pred), x_pred)
            z = evaluation["observed"]
            predicted_measurement = evaluation["predicted"]
            h = evaluation["jacobian"]
            r = evaluation["covariance"]
            innovation = evaluation["innovation"]
        update_mask = None if dynamics_model is None else np.asarray(dynamics_model.update_mask(t), dtype=bool)
        if cfg.estimator == "ukf" and sigma_bundle is not None:
            innovation, innovation_covariance, gain = _ukf_measurement_update(
                z, h, r, x_pred, p_pred, sigma_bundle
            )
            update_path = "python_ukf_measurement_update"
        else:
            innovation_covariance = h @ p_pred @ h.T + r
            gain = _right_solve(p_pred @ h.T, innovation_covariance)
            update_path = "python_innovation_solve"
        update_paths = state.setdefault("filter_update_paths", [])
        if update_path not in update_paths:
            update_paths.append(update_path)
        nis = _quadratic(innovation, innovation_covariance)
        gate_threshold = chi_square_threshold(z.size, cfg.innovation_gate_probability)
        accepted = bool(np.isfinite(nis) and nis <= gate_threshold)

        maneuver = _maneuver_decision(state["maneuver_nis"], nis, z.size, cfg)
        state["maneuver_nis"].append(float(maneuver["confirmation_score"]))
        reinitialized = False
        estimated_delta_v_m_s: list[float] | None = None
        if maneuver["confirmed"] and cfg.reinitialize_after_maneuver:
            x_post, p_post, estimated_delta_v_m_s = _reinitialize_from_measurement(
                x_pred, p_pred, z, h, r, cfg
            )
            accepted = True
            reinitialized = True
            state["maneuvers"].append(
                {
                    "sample_index": index,
                    "time_s": t,
                    "nis": float(nis),
                    "estimated_delta_v_m_s": estimated_delta_v_m_s,
                    "action": "measurement_reinitialization",
                }
            )
            state["maneuver_nis"].clear()
        elif accepted:
            if dynamics_model is not None:
                mask = update_mask
                gain = gain * mask[:, None]
                if cfg.numeric_backend == "rust":
                    if np.all(mask):
                        from sim.rust_estimation_backend import ekf_update_innovation

                        x_post, p_post, _y, _s, _nis = ekf_update_innovation(
                            x_pred, p_pred, innovation, h, r
                        )
                        native_update_path = "rust_ekf_update_innovation"
                    else:
                        from sim.rust_sequential_backend import masked_ekf_update

                        x_post, p_post, _y, _s, _nis = masked_ekf_update(
                            x_pred, p_pred, innovation, h, r, mask
                        )
                        native_update_path = "rust_masked_ekf_update"
                    if native_update_path not in update_paths:
                        update_paths.append(native_update_path)
                else:
                    x_post, p_post = joseph_update(x_pred, p_pred, innovation, h, r, gain=gain)
                    if "python_masked_joseph_update" not in update_paths:
                        update_paths.append("python_masked_joseph_update")
            else:
                # The UKF also observes a linear Cartesian projection. Joseph
                # form preserves measurement noise when P - K S K.T would
                # subtract nearly equal matrices after a broad prior.
                x_post, p_post = joseph_update(x_pred, p_pred, innovation, h, r, gain=gain)
                if "python_joseph_update" not in update_paths:
                    update_paths.append("python_joseph_update")
            p_post = (dynamics_model.stabilize(p_post) if dynamics_model is not None
                      else _project_covariance(p_post, cfg.covariance_eigenvalue_floor))
        else:
            x_post = x_pred.copy()
            p_post = p_pred.copy()
            state["rejections"].append(
                {
                    "sample_index": index,
                    "time_s": t,
                    "nis": float(nis),
                    "threshold": float(gate_threshold),
                    "reason": "innovation_gate",
                }
            )

        truth_row = None if truth is None else truth[index]
        nees = None if truth_row is None else _quadratic(x_post - truth_row, p_post)
        state["records"].append(
            {
                "sample_index": index,
                "time_s": t,
                "measurement_dimension": int(z.size),
                "measurement_accepted": accepted,
                "innovation": innovation.tolist(),
                "observed_measurement": z.tolist(),
                "predicted_measurement": predicted_measurement.tolist(),
                "nis": float(nis),
                "nis_gate_threshold": float(gate_threshold),
                "maneuver_warning": bool(maneuver["warning"]),
                "maneuver_confirmed": bool(maneuver["confirmed"]),
                "reinitialized": reinitialized,
                "smoothing_boundary": reinitialized or (dynamics_model is not None and
                    dynamics_model.boundary_at(t, previous_t)),
                "estimated_delta_v_m_s": estimated_delta_v_m_s,
                "predicted_state": x_pred.tolist(),
                "filtered_state": x_post.tolist(),
                "predicted_covariance": p_pred.tolist(),
                "filtered_covariance": p_post.tolist(),
                "transition_from_previous": transition.tolist(),
                "smoother_cross_covariance_from_previous": (
                    None
                    if sigma_bundle is None
                    else np.asarray(sigma_bundle["cross_covariance"], dtype=float).tolist()
                ),
                "truth_state": None if truth_row is None else truth_row.tolist(),
                "filtered_nees": nees,
            }
        )
        state["x"] = x_post
        state["p"] = p_post
        if checkpoint is not None and ((index + 1) % cfg.checkpoint_interval == 0 or index + 1 == len(rows)):
            _write_checkpoint(
                checkpoint,
                packet_digest=digest_at(index + 1) if allow_append else packet_digest,
                config=cfg,
                next_index=index + 1,
                state=state,
                dynamics_digest=dynamics_digest,
                **({"schedule": schedule} if schedule is not None else {}),
            )

    lag = None if schedule is None else schedule.lag
    smoother_paths = set()
    smoothed_states, smoothed_covariances = _rts_smooth(
        state["records"],
        cfg.covariance_eigenvalue_floor,
        numeric_backend=cfg.numeric_backend, observed=smoother_paths,
        lag=lag,
        stabilize=None if dynamics_model is None else dynamics_model.stabilize,
    )
    segment_end = len(rows) - 1
    for index in reversed(range(len(rows))):
        record = state["records"][index]
        if index < len(rows) - 1 and state["records"][index + 1]["smoothing_boundary"]:
            segment_end = index
        if schedule is not None:
            record["smoothed_through_s"] = state["records"][
                segment_end if lag is None else min(index + lag, segment_end)
            ]["time_s"]
            record["update_mask"] = dynamics_model.update_mask(record["time_s"]).tolist()
        record["smoothed_state"] = smoothed_states[index].tolist()
        record["smoothed_covariance"] = smoothed_covariances[index].tolist()
        truth_row = record["truth_state"]
        record["smoothed_nees"] = (
            None
            if truth_row is None
            else _quadratic(smoothed_states[index] - np.asarray(truth_row, dtype=float), smoothed_covariances[index])
        )

    owner = getattr(orbit_model, "propagator", prop)
    report = _build_report(
        packet_obj=packet_obj,
        packet_digest=packet_digest,
        cfg=cfg,
        prop=owner,
        context=getattr(orbit_model, "context", context),
        state=state,
        measurement_model_id=model_id,
    )
    from sim.numeric_backend import orbit_binary_identity, stage_receipt

    native_smoothing = cfg.numeric_backend == "rust" and bool(smoother_paths)
    report["smoother_numeric_stage"] = stage_receipt(
        "estimation.rts", cfg.numeric_backend, cfg.numeric_backend, smoother_paths,
        binding="estimation_rts_bytes" if native_smoothing else None,
        binary=orbit_binary_identity() if native_smoothing else None,
    )
    paths = state.get("numeric_paths", [])
    backend = getattr(owner, "numeric_backend", prop.numeric_backend)
    report["dynamics"]["numeric_stage"] = stage_receipt(
        "sequential.orbit", backend, backend, paths,
        binding=paths or None, binary=orbit_binary_identity() if any(p.startswith("rust") for p in paths) else None,
    )
    if dynamics_model is None:
        noise_paths = state.get("noise_paths", [])
        native_noise = "rust_sequential_process_noise" in noise_paths
        report["process_noise_numeric_stage"] = stage_receipt(
            "sequential.noise", cfg.numeric_backend, cfg.numeric_backend, noise_paths,
            binding="sequential_process_noise_bytes" if native_noise else None,
            binary=orbit_binary_identity() if native_noise else None,
        )
    update_paths = sorted(set(state.get("filter_update_paths", [])))
    if update_paths:
        native_update = any(
            path in {"rust_ekf_update_innovation", "rust_masked_ekf_update"}
            for path in update_paths
        )
        if native_update:
            # The native augmented update still calls the host gate/solve
            # policy. Encode that host callback with the established Rust
            # callback naming convention so stage_receipt reports mixed.
            observed_updates = [
                *[path for path in update_paths if path.startswith("rust_")],
                "rust_python_innovation_solve_callback",
            ]
            native_bindings = []
            if "rust_ekf_update_innovation" in update_paths:
                native_bindings.append("estimation_ekf_update_innovation_bytes")
            if "rust_masked_ekf_update" in update_paths:
                native_bindings.append("sequential_masked_ekf_update_bytes")
            native_binding = native_bindings[0] if len(native_bindings) == 1 else native_bindings
            update_stage = stage_receipt(
                "sequential.update", cfg.numeric_backend, cfg.numeric_backend, observed_updates,
                binding=native_binding,
                binary=orbit_binary_identity(),
            )
        else:
            observed_updates = [path for path in update_paths if path.startswith("python_")]
            update_stage = stage_receipt(
                "sequential.update", None, "python", observed_updates,
                fallback="qualified legacy filter policy remains host-owned",
            )
        update_stage["policy"] = (
            "Legacy six-state EKF/UKF filter updates remain the qualified Python reference. "
            "Explicit Python masked Schmidt updates remain Python Joseph-form updates; Rust "
            "augmented full-state and masked updates use native kernels after the host gate/solve."
        )
        if native_update:
            update_stage["fallback"] = "host innovation gate/solve callback retained by the qualified policy"
        report["filter_update_numeric_stage"] = update_stage
    if dynamics_model is not None:
        report["state_contract"]["names"] = list(dynamics_model.state_names)
        report["state_contract"]["representation"] = "cartesian_with_augmented_parameters"
        report["state_contract"]["units"] = list(dynamics_model.state_units)
        augmented = dynamics_model.identity()
        report["dynamics"]["augmented_model"] = augmented
        model = augmented.get("orbit", augmented)
        if "step_s" in model:
            report["dynamics"]["integration_substep_s"] = model["step_s"]
        if "noise_model" in model and "acceleration_spectral_density" in model:
            report["process_noise"] = {
                "model": model["noise_model"],
                "spectral_density": model["acceleration_spectral_density"],
            }
            if "clock_noise" in augmented:
                report["process_noise"]["clock_noise"] = augmented["clock_noise"]
        noise_paths = state.get("noise_paths", [])
        native_noise = "rust_stochastic_integrals" in noise_paths
        report["dynamics"]["process_noise_numeric_stage"] = stage_receipt(
            "estimation.noise", backend, backend, noise_paths,
            binding="estimation_stochastic_integrals_bytes" if native_noise else None,
            binary=orbit_binary_identity() if native_noise else None,
        )
        report["claim_posture"]["note"] = "Augmented workflow requires its own frozen qualification campaign."
    if schedule is not None:
        if lag is not None:
            report["smoother"] = "bounded_lag_RTS"
        report["process_noise"]["impulse_disturbances"] = [
            c["id"] for c in schedule.control["commands"] if "disturbance_covariance_km2_s2" in c
        ]
        report["maneuver_control"] = schedule.receipt(state["records"])
    if compare_batch:
        report["batch_filter_smoother_comparison"] = _batch_filter_smoother_comparison(
            rows=rows,
            times=times,
            initial_state=x0,
            propagator=prop,
            context=context,
            environment=env,
            records=state["records"],
            integration_substep_s=cfg.integration_substep_s,
        )
    if output_dir is not None:
        output_root = Path(output_dir).expanduser()
        mkdir_output(output_root)
        packet_path = output_root / "observation_packet.json"
        write_output_text(
            str(packet_path),
            json.dumps(packet_obj.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
        artifacts = _write_artifacts(output_root, report, state["records"])
        artifacts["observation_packet_json"] = str(packet_path)
        report["artifacts"] = artifacts
        write_json(str(output_root / "sequential_od_report.json"), report)
        emission_path = output_root / "state_estimate_products_emission.json"
        try:
            from sim.interchange.adapters.sequential_od import emit_sequential_od_state_products

            emission = emit_sequential_od_state_products(output_root)
        except ValueError as exc:
            emission = {
                "status": "not_emitted",
                "selection_required_for_materialization": True,
                "reason": str(exc),
            }
        write_json(str(emission_path), emission)
        report["state_estimate_products_emission"] = emission
        report["artifacts"]["state_estimate_products_emission_json"] = str(emission_path)
    return report


def joseph_update(state, covariance, innovation, jacobian, measurement_covariance, *, gain=None):
    """Joseph update with an optional Schmidt/consider-state gain mask."""
    h, r, p = jacobian, measurement_covariance, covariance
    if gain is None:
        gain = _right_solve(p @ h.T, h @ p @ h.T + r)
    ikh = np.eye(len(state)) - gain @ h
    return state + gain @ innovation, ikh @ p @ ikh.T + gain @ r @ gain.T


def _empty_runtime(x: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    return {
        "x": x.copy(),
        "p": p.copy(),
        "records": [],
        "rejections": [],
        "maneuvers": [],
        "maneuver_nis": [],
        "noise_paths": [],
        "filter_update_paths": [],
    }


def _predict_ekf(
    state: np.ndarray,
    t_s: float,
    dt_s: float,
    propagator: OrbitPropagator,
    context: OrbitContext,
    environment: dict[str, Any],
    config: SequentialODConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if dt_s > 0.0:
        steps = np.asarray([config.finite_difference_position_step_km] * 3
                           + [config.finite_difference_velocity_step_km_s] * 3)
        # Both the batched and scalar EKF use forward differences. A
        # rounded-away displacement would discard that prior covariance.
        with np.errstate(over="ignore"):
            trials = np.vstack((state, state + np.diag(steps)))
        if not np.isfinite(trials).all() or not np.all(trials[1:].diagonal() > state):
            raise ValueError("Forward difference perturbation is not representable at the nominal value.")
        batch = _trial_batch(trials, dt_s, propagator, context, config)
        if batch is not None:
            # Normalize by the displacement actually passed to the propagator.
            # Distinct requested steps can round to the same trial state.
            spans = trials[1:].diagonal() - state
            return batch[0], ((batch[1:] - batch[0]) / spans[:, None]).T
    predicted = _propagate(
        state,
        t_s,
        dt_s,
        propagator,
        context,
        environment,
        config.integration_substep_s,
    )
    transition = _numerical_transition(
        state, predicted, t_s, dt_s, propagator, context, environment, config
    )
    return predicted, transition


def _predict_ukf(
    state: np.ndarray,
    covariance: np.ndarray,
    t_s: float,
    dt_s: float,
    propagator: OrbitPropagator,
    context: OrbitContext,
    environment: dict[str, Any],
    config: SequentialODConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    def advance(sigma_array):
        propagated = _trial_batch(sigma_array, dt_s, propagator, context, config)
        if propagated is None:
            propagated = np.asarray(
                [
                    _propagate(
                        item,
                        t_s,
                        dt_s,
                        propagator,
                        context,
                        environment,
                        config.integration_substep_s,
                    )
                    for item in sigma_array
                ],
                dtype=float,
            )
        return propagated

    steps = max(1, int(np.ceil(dt_s / config.integration_substep_s)))
    return _sigma_prediction(state, covariance, dt_s, config, advance, propagation_steps=steps)


def _sigma_prediction(state, covariance, dt_s, config, advance, *, propagation_steps=1):
    """Shared six-state unscented prediction and lag covariance."""
    n = 6
    alpha_squared = config.ukf_alpha * config.ukf_alpha
    scale = alpha_squared * (n + config.ukf_kappa)
    if not np.isfinite(scale) or scale - n <= -n:
        raise ValueError("UKF alpha/kappa parameters produce invalid sigma-point weights.")
    radius = np.sqrt(scale)
    root = _stable_cholesky(_project_covariance(covariance, config.covariance_eigenvalue_floor))
    # Round each displacement once, on the coarser (outward) side of
    # the mean. Independent rounding of +/- offsets across a power of two
    # can create a fictitious second difference, amplified by 1/scale.
    steps = radius * root.T
    magnitude = np.abs(state)
    steps = np.copysign((magnitude + np.abs(steps)) - magnitude, steps)
    if not np.isfinite(steps).all() or np.any(np.diag(steps) == 0):
        raise ValueError("UKF sigma points cannot resolve this covariance; check ukf_alpha.")
    sigma_array = np.empty((2 * n + 1, n))
    sigma_array[0] = state
    sigma_array[1::2] = state + steps
    sigma_array[2::2] = state - steps
    propagated = advance(sigma_array)
    wm = np.full(2 * n + 1, 0.5 / scale, dtype=float)
    wc = wm.copy()
    wm[0] = 1.0 - n / scale
    wc[0] = wm[0] + (1.0 - alpha_squared + config.ukf_beta)

    # Split each propagated pair into odd (secant) and even (curvature)
    # terms. Map the measured secants back onto the exact prior root.
    # This preserves linear moments despite rounding of the actual steps.
    offsets = propagated - propagated[0]
    plus, minus = offsets[1::2] * 0.5, offsets[2::2] * 0.5
    secants = np.linalg.solve(steps, plus - minus)
    odd = root.T @ secants
    even = (plus + minus) / radius
    # With signed mean weights, the center and every trial can round in
    # the same direction. Estimate their combined first-order error using
    # absolute weights and unit roundoff. Include input errors mapped by
    # the secants: a rotation can nearly cancel large input coordinates,
    # leaving a misleadingly small output ulp. Exact symmetric pairs
    # contribute no curvature and need no cancellation test.
    # Consecutive integrator steps can accumulate aligned errors too.
    # This first-order estimate is a conditioning guard, not an error
    # bound on the propagator or on arbitrary external transforms.
    unit_roundoff = propagation_steps * (np.finfo(float).eps / 2.0)
    weights = np.abs(wm)
    resolution = weights @ (unit_roundoff * np.abs(propagated))
    resolution += (weights @ (unit_roundoff * np.abs(sigma_array))) @ np.abs(secants)
    spread = np.sqrt(np.sum(odd**2 + even**2, axis=0))
    unresolved = (resolution > spread) & np.any(even != 0, axis=0)
    if np.any(unresolved):
        # The linear step count assumes every rounding error reinforces
        # the preceding ones. For long coasts, also check an uncorrelated
        # step estimate plus the full observed absolute curvature. The
        # latter counts coherent offsets even if different pairs cancel.
        # A single-step failure cannot be rescued by this check.
        accumulated = resolution / np.sqrt(propagation_steps)
        observed = np.sum(np.abs(even), axis=0) / radius
        if np.any(unresolved & (accumulated + observed > spread)):
            raise ValueError("UKF curvature is unresolved at this precision; increase ukf_alpha.")
    mean_offset = np.sum(even, axis=0) / radius
    mean = propagated[0] + mean_offset
    # Centering the even rows leaves a mean outer-product coefficient
    # beta - alpha^2 + scale/n = beta + alpha^2*kappa/n. No subtraction
    # of large weighted covariance matrices is necessary.
    centered = even - np.mean(even, axis=0)
    predicted_covariance = config.process_noise.covariance(
        dt_s, numeric_backend=config.numeric_backend
    )
    predicted_covariance += odd.T @ odd + centered.T @ centered
    predicted_covariance += (config.ukf_beta + alpha_squared * (config.ukf_kappa / n)) * np.outer(
        mean_offset, mean_offset
    )
    cross_covariance = root @ odd
    predicted_covariance = _project_covariance(predicted_covariance, config.covariance_eigenvalue_floor)
    return mean, predicted_covariance, {
        "sigma": propagated,
        "wm": wm,
        "wc": wc,
        "cross_covariance": cross_covariance,
    }


def _ukf_measurement_update(
    measurement: np.ndarray,
    measurement_matrix: np.ndarray,
    measurement_covariance: np.ndarray,
    predicted_state: np.ndarray,
    predicted_covariance: np.ndarray,
    bundle: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    del bundle
    z_mean = measurement_matrix @ predicted_state
    innovation_covariance = (
        measurement_matrix @ predicted_covariance @ measurement_matrix.T
        + measurement_covariance
    )
    cross_covariance = predicted_covariance @ measurement_matrix.T
    gain = _right_solve(cross_covariance, innovation_covariance)
    return measurement - z_mean, innovation_covariance, gain


def _trial_batch(states, dt_s, propagator, context, config):
    """Batch only the time-independent, identity-checked native orbit plan."""
    from sim.rust_relative_backend import _can_batch_orbit_trials, try_orbit_trial_batch

    if config.numeric_backend != "rust" or not _can_batch_orbit_trials(propagator):
        return None

    # covariance_orbit::propagate_trials bounds states times widths. Reject
    # oversized grids before allocating the width list. Allow for rounding in
    # up to limit positive sums and enforce the actual count below.
    limit = 10_000_000 // max(1, len(states))
    end = float(dt_s) - 1.0e-12
    max_span = limit * config.integration_substep_s
    if end > max_span * (1.0 + limit * np.finfo(float).eps):
        raise ValueError("invalid bounded orbit trial batch")
    elapsed = 0.0
    widths = []
    while elapsed < end:
        if len(widths) >= limit:
            raise ValueError("invalid bounded orbit trial batch")
        step = min(float(config.integration_substep_s), float(dt_s) - elapsed)
        widths.append(step)
        elapsed += step
    if not widths:
        return np.asarray(states, dtype=float).copy()
    return try_orbit_trial_batch(propagator, states, widths, context)


@dataclass
class _PropagationPrefix:
    """Last complete step for one chronological trial with a fixed initial epoch."""

    elapsed: float = 0.0
    state: np.ndarray | None = None


def _can_batch_rk4_coast(propagator, context, environment):
    # The first regular step has already established the numeric path. Keep
    # overrides, callbacks and nonstandard contexts on ordinary dispatch.
    if not (
        _uses_builtin_rk4(propagator)
        and propagator.last_numeric_path == "rust_native_zonal"
        and type(propagator.plugins) in (list, tuple)
        and (not propagator.plugins or (len(propagator.plugins) == 1 and propagator.plugins[0] is j2_plugin))
        and type(context) is OrbitContext
        and type(context.mu_km3_s2) in (float, int)
        and type(environment) is dict and not environment
    ):
        return False
    native = rust_orbit_backend._extension()
    if type(getattr(native, "rk4_step_eci", None)) is not BuiltinFunctionType:
        return False
    history = getattr(native, "propagate_history_eci_bytes", None)
    return callable(history if history is not None else getattr(native, "propagate_history_eci", None))


def _propagate(
    state: np.ndarray,
    t_s: float,
    dt_s: float,
    propagator: OrbitPropagator,
    context: OrbitContext,
    environment: dict[str, Any],
    integration_substep_s: float,
    *,
    prefix: _PropagationPrefix | None = None,
) -> np.ndarray:
    if prefix is not None and prefix.state is not None:
        current, elapsed = prefix.state.copy(), prefix.elapsed
    else:
        current, elapsed = np.asarray(state, dtype=float).copy(), 0.0
    while elapsed < float(dt_s) - 1.0e-12:
        step = min(float(integration_substep_s), float(dt_s) - elapsed)
        current = np.asarray(
            propagator.propagate(
                x_eci=current,
                dt_s=step,
                t_s=float(t_s) + elapsed,
                command_accel_eci_km_s2=np.zeros(3),
                env=dict(environment),
                ctx=context,
            ),
            dtype=float,
        )
        elapsed += step
        # For an autonomous RK4 coast, the history kernel repeats the same
        # rk4_step_validated function as scalar dispatch. Batch only exactly
        # counted whole steps. Leave the final fractional step, and all
        # prefix checkpoint updates, to their original clock.
        if (
            prefix is None and elapsed == step and step > 0.0 and step.is_integer()
            and type(t_s) in (float, int) and type(dt_s) in (float, int)
            and type(integration_substep_s) in (float, int)
            and 3 * step <= dt_s <= 2**53
            and _can_batch_rk4_coast(propagator, context, environment)
        ):
            remaining = int(dt_s) // int(step) - 1
            while remaining:
                count = min(remaining, 4096)
                current = rust_orbit_backend.propagate_history_eci(
                    current, step, count, context.mu_km3_s2,
                    include_j2=bool(propagator.plugins), command_accel_eci_km_s2=np.zeros(3),
                )[-1].copy()
                elapsed += count * step
                remaining -= count
        # Keep the actual accumulated elapsed time, including roundoff. A
        # shortened step belongs only to this endpoint, never to the next one.
        if prefix is not None and step == integration_substep_s:
            prefix.state, prefix.elapsed = current, elapsed
    return current


def _numerical_transition(
    state: np.ndarray,
    base: np.ndarray,
    t_s: float,
    dt_s: float,
    propagator: OrbitPropagator,
    context: OrbitContext,
    environment: dict[str, Any],
    config: SequentialODConfig,
) -> np.ndarray:
    if dt_s <= 0.0:
        return np.eye(6)
    steps = np.asarray(
        [config.finite_difference_position_step_km] * 3
        + [config.finite_difference_velocity_step_km_s] * 3,
        dtype=float,
    )
    transition = np.zeros((6, 6), dtype=float)
    for axis, step in enumerate(steps):
        perturbed = np.asarray(state, dtype=float).copy()
        perturbed[axis] += step
        transition[:, axis] = (
            _propagate(
                perturbed,
                t_s,
                dt_s,
                propagator,
                context,
                environment,
                config.integration_substep_s,
            )
            - base
        ) / (perturbed[axis] - state[axis])
    return transition


def _measurement(row: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    position = np.asarray(row["position_eci_km"], dtype=float).reshape(3)
    velocity = row.get("velocity_eci_km_s")
    if velocity is None:
        z = position
        h = np.hstack((np.eye(3), np.zeros((3, 3))))
    else:
        z = np.hstack((position, np.asarray(velocity, dtype=float).reshape(3)))
        h = np.eye(6)
    uncertainty = dict(row.get("uncertainty", {}) or {})
    covariance = uncertainty.get("matrix")
    # Legacy PV packets can omit the envelope and component labels, but
    # an explicit axis order must agree with the Cartesian projection.
    if "components" in uncertainty:
        expected = _CARTESIAN_COMPONENTS[:z.size]
        if not np.array_equal(uncertainty["components"], expected):
            raise ValueError(f"observation covariance components must be ordered as {list(expected)}.")
    if covariance is None:
        position_sigma = float(row.get("position_sigma_km", 1.0) or 1.0)
        sigmas = [position_sigma] * 3
        if velocity is not None:
            sigmas.extend([float(row.get("velocity_sigma_km_s", 1.0e-3) or 1.0e-3)] * 3)
        r = np.diag(np.square(sigmas))
    else:
        r = np.asarray(covariance, dtype=float)
    if r.shape != (z.size, z.size):
        raise ValueError("observation covariance shape does not match its measurement dimension.")
    validate_covariance(r, z.size, name="observation covariance")
    return z, h, _project_covariance(r, 1.0e-24)


def _validate_measurement_evaluation(
    value: Mapping[str, Any], predicted_state: np.ndarray
) -> dict[str, np.ndarray]:
    if not isinstance(value, Mapping):
        raise ValueError("sequential measurement model must return a mapping.")
    required = {"observed", "predicted", "jacobian", "covariance", "innovation"}
    if set(value) != required:
        raise ValueError("sequential measurement evaluation must contain exactly observed, predicted, jacobian, covariance, and innovation.")
    observed = np.asarray(value["observed"], dtype=float).reshape(-1)
    predicted = np.asarray(value["predicted"], dtype=float).reshape(-1)
    innovation = np.asarray(value["innovation"], dtype=float).reshape(-1)
    jacobian = np.asarray(value["jacobian"], dtype=float)
    covariance = np.asarray(value["covariance"], dtype=float)
    dimension = observed.size
    if dimension <= 0 or predicted.shape != observed.shape or innovation.shape != observed.shape:
        raise ValueError("sequential measurement vectors must have one common nonzero dimension.")
    if jacobian.shape != (dimension, predicted_state.size):
        raise ValueError("sequential measurement Jacobian shape does not match measurement and state dimensions.")
    if covariance.shape != (dimension, dimension):
        raise ValueError("sequential measurement covariance shape does not match its measurement dimension.")
    if any(np.any(~np.isfinite(item)) for item in (observed, predicted, innovation, jacobian, covariance)):
        raise ValueError("sequential measurement evaluation must contain only finite values.")
    validate_covariance(covariance, dimension, name="sequential measurement covariance")
    return {
        "observed": observed,
        "predicted": predicted,
        "innovation": innovation,
        "jacobian": jacobian,
        "covariance": _project_covariance(covariance, 1.0e-24),
    }


def _maneuver_decision(
    history: Sequence[float],
    nis: float,
    dof: int,
    config: SequentialODConfig,
) -> dict[str, bool | float]:
    warning = bool(nis >= chi_square_threshold(dof, config.maneuver_warning_probability))
    detection_threshold = chi_square_threshold(dof, config.maneuver_confirmation_probability)
    confirmation_score = float(nis / detection_threshold) if detection_threshold > 0.0 else float("inf")
    start = max(0, len(history) + 1 - config.maneuver_window)
    recent = [*history[start:], confirmation_score]
    detections = sum(value >= 1.0 for value in recent)
    return {
        "warning": warning,
        "confirmed": detections >= config.maneuver_confirmation_count,
        "confirmation_score": confirmation_score,
    }


def _reinitialize_from_measurement(
    predicted_state: np.ndarray,
    predicted_covariance: np.ndarray,
    measurement: np.ndarray,
    measurement_matrix: np.ndarray,
    measurement_covariance: np.ndarray,
    config: SequentialODConfig,
) -> tuple[np.ndarray, np.ndarray, list[float] | None]:
    state = predicted_state.copy()
    measured_indices = np.flatnonzero(np.any(np.abs(measurement_matrix) > 0.0, axis=0))
    state[measured_indices] = measurement
    covariance = predicted_covariance.copy()
    covariance[measured_indices, :] = 0.0
    covariance[:, measured_indices] = 0.0
    covariance[np.ix_(measured_indices, measured_indices)] = (
        config.reinitialization_covariance_inflation * measurement_covariance
    )
    covariance = _project_covariance(covariance, config.covariance_eigenvalue_floor)
    delta_v = None
    if measurement.size == 6:
        delta_v = (1000.0 * (measurement[3:] - predicted_state[3:])).tolist()
    return state, covariance, delta_v


def _rts_smooth(
    records: Sequence[Mapping[str, Any]], eigenvalue_floor: float, *, stabilize=None, lag=None,
    numeric_backend="rust", observed=None,
) -> tuple[np.ndarray, np.ndarray]:
    from sim.numeric_backend import normalize_numeric_backend

    backend = normalize_numeric_backend(numeric_backend)
    count = len(records)
    if not count or lag == 0 or all(row.get("smoothing_boundary", False) for row in records[1:]):
        return (np.asarray([row["filtered_state"] for row in records], dtype=float),
                np.asarray([row["filtered_covariance"] for row in records], dtype=float))
    if backend == "python":
        result = _reference_rts(records, eigenvalue_floor, stabilize=stabilize, lag=lag)
        if observed is not None:
            observed.add("python_rts")
        return result

    from sim.rust_estimation_backend import rts_smooth

    n = len(records[0]["filtered_state"])
    filtered = np.empty((count, n + 1, n))
    predicted = np.zeros((count - 1, n + 1, n))
    links = np.zeros((count - 1, n, n))
    modes = bytearray(count - 1)
    for i, row in enumerate(records):
        filtered[i, 0] = row["filtered_state"]
        filtered[i, 1:] = row["filtered_covariance"]
        if i == 0 or row.get("smoothing_boundary", False):
            continue
        predicted[i - 1, 0] = row["predicted_state"]
        predicted[i - 1, 1:] = row["predicted_covariance"]
        cross = row.get("smoother_cross_covariance_from_previous")
        modes[i - 1] = 1 if cross is None else 2
        links[i - 1] = row["transition_from_previous"] if cross is None else cross

    def singular(left, right):
        if observed is not None:
            observed.add("rust_rts_pseudoinverse_callback")
        return left @ np.linalg.pinv(right)

    result = rts_smooth(
        filtered, predicted, links, modes, lag=lag, normalize=stabilize is not None,
        stabilize=stabilize if stabilize is not None else lambda p: _project_covariance(p, eigenvalue_floor),
        singular=singular,
    )
    if observed is not None:
        observed.add("rust_rts_stabilize_callback")
    return result


def _reference_rts(
    records: Sequence[Mapping[str, Any]], eigenvalue_floor: float, *, stabilize=None, lag=None
) -> tuple[np.ndarray, np.ndarray]:
    if lag is not None and lag < len(records) - 1:
        # Each target sees at most lag subsequent updates. The same backward
        # recursion and segment breaks apply to both smoothing modes.
        xs, ps = [], []
        for i in range(len(records)):
            x, p = _reference_rts(records[i:i + lag + 1], eigenvalue_floor, stabilize=stabilize)
            xs.append(x[0].copy())
            ps.append(p[0].copy())
        return np.array(xs), np.array(ps)
    filtered = np.asarray([row["filtered_state"] for row in records], dtype=float)
    filtered_covariance = np.asarray([row["filtered_covariance"] for row in records], dtype=float)
    smoothed = filtered.copy()
    smoothed_covariance = filtered_covariance.copy()
    for index in range(len(records) - 2, -1, -1):
        if bool(records[index + 1].get("smoothing_boundary", False)):
            # A measurement reinitialization represents an unmodeled state
            # discontinuity.  Without a maneuver-state transition and its
            # covariance, post-event information must not be smoothed across
            # that boundary into the pre-event arc.
            continue
        transition = np.asarray(records[index + 1]["transition_from_previous"], dtype=float)
        predicted_next = np.asarray(records[index + 1]["predicted_state"], dtype=float)
        predicted_covariance_next = np.asarray(records[index + 1]["predicted_covariance"], dtype=float)
        cross_covariance = records[index + 1].get("smoother_cross_covariance_from_previous")
        if cross_covariance is None:
            smoother_numerator = filtered_covariance[index] @ transition.T
        else:
            smoother_numerator = np.asarray(cross_covariance, dtype=float)
        if stabilize is not None:
            # Solve in correlation coordinates for augmented mixed-unit states.
            # No diagonal jitter or variance floor is added to the model.
            scales = np.sqrt(np.maximum(np.diag(predicted_covariance_next), np.finfo(float).tiny))
            normalized = predicted_covariance_next / np.outer(scales, scales)
            gain = _right_solve(smoother_numerator / scales, normalized) / scales
        else:
            gain = _right_solve(smoother_numerator, predicted_covariance_next)
        smoothed[index] = filtered[index] + gain @ (smoothed[index + 1] - predicted_next)
        smoothed_covariance[index] = filtered_covariance[index] + gain @ (
            smoothed_covariance[index + 1] - predicted_covariance_next
        ) @ gain.T
        smoothed_covariance[index] = (stabilize(smoothed_covariance[index]) if stabilize else
                                      _project_covariance(smoothed_covariance[index], eigenvalue_floor))
    return smoothed, smoothed_covariance


def _build_report(
    *,
    packet_obj: ObservationPacket,
    packet_digest: str,
    cfg: SequentialODConfig,
    prop: OrbitPropagator,
    context: OrbitContext,
    state: Mapping[str, Any],
    measurement_model_id: str,
) -> dict[str, Any]:
    records = list(state["records"])
    covariance_checks = _covariance_checks(records)
    filtered_metrics = _truth_metrics(records, state_key="filtered_state", nees_key="filtered_nees")
    smoothed_metrics = _truth_metrics(records, state_key="smoothed_state", nees_key="smoothed_nees")
    finite_nis = np.asarray([row["nis"] for row in records if np.isfinite(row["nis"])], dtype=float)
    accepted_count = sum(bool(row["measurement_accepted"]) for row in records)
    smoothing_preserved = True
    if filtered_metrics["available"]:
        smoothing_preserved = bool(
            smoothed_metrics["position_rms_m"] <= filtered_metrics["position_rms_m"] * 1.000001
        )
    return {
        "schema_version": SEQUENTIAL_OD_SCHEMA_VERSION,
        "kind": "oel.sequential_orbit_determination_report",
        "packet_digest_sha256": packet_digest,
        "object_id": str(packet_obj.to_dict().get("object_id", "")),
        "measurement_model_id": measurement_model_id,
        "state_contract": {
            "frame": "ECI",
            "representation": "cartesian_position_velocity",
            "units": ["km", "km", "km", "km/s", "km/s", "km/s"],
        },
        "estimator": cfg.estimator,
        "filter_update": "Joseph form",
        "smoother": (
            "fixed_interval_unscented_RTS"
            if cfg.estimator == "ukf"
            else "fixed_interval_RTS"
        ),
        "dynamics": {
            "implementation": "sim.dynamics.orbit.propagator.OrbitPropagator",
            "model": prop.model,
            "integrator": prop.integrator,
            "plugins": [getattr(plugin, "__name__", str(plugin)) for plugin in prop.plugins],
            "mu_km3_s2": float(context.mu_km3_s2),
            "integration_substep_s": float(cfg.integration_substep_s),
            "observation_cadence_decoupled_from_integrator_step": True,
        },
        "process_noise": asdict(cfg.process_noise),
        "observation_count": len(records),
        "accepted_count": accepted_count,
        "rejected_count": len(state["rejections"]),
        "innovation_statistics": {
            "nis_mean": None if finite_nis.size == 0 else float(np.mean(finite_nis)),
            "nis_median": None if finite_nis.size == 0 else float(np.median(finite_nis)),
            "nis_max": None if finite_nis.size == 0 else float(np.max(finite_nis)),
        },
        "covariance_checks": covariance_checks,
        "filtered_truth_metrics": filtered_metrics,
        "smoothed_truth_metrics": smoothed_metrics,
        "smoothing_improves_or_preserves_position_rms": smoothing_preserved,
        "maneuver_recovery": {
            "confirmed_count": len(state["maneuvers"]),
            "events": list(state["maneuvers"]),
            "policy": (
                "innovation change-point with controlled measurement reinitialization"
                if cfg.reinitialize_after_maneuver else "anomaly flags only, no automatic event insertion"
            ),
        },
        "rejections": list(state["rejections"]),
        "quality_gates": {
            "covariance_symmetric_psd": bool(covariance_checks["all_symmetric_psd"]),
            "smoothing_improves_or_preserves": smoothing_preserved,
            "evidence_status": (
                "ready_for_statistical_campaign"
                if accepted_count > 0
                and covariance_checks["all_symmetric_psd"]
                and smoothing_preserved
                else "review_required"
            ),
        },
        "claim_posture": {
            "single_arc": "diagnostic only",
            "calibrated_covariance": False,
            "note": "A covariance claim requires the separate 100-plus-member Phase 7 ensemble gate.",
        },
        "records": records,
    }


def _batch_filter_smoother_comparison(
    *,
    rows: Sequence[Mapping[str, Any]],
    times: np.ndarray,
    initial_state: np.ndarray,
    propagator: OrbitPropagator,
    context: OrbitContext,
    environment: dict[str, Any],
    records: Sequence[Mapping[str, Any]],
    integration_substep_s: float,
) -> dict[str, Any]:
    labels = _CARTESIAN_COMPONENTS
    scales = (1.0, 1.0, 1.0, 1.0e-3, 1.0e-3, 1.0e-3)
    parameters = ParameterSet(
        [
            EstimatedParameter(
                label,
                float(initial_state[index]),
                scale=scales[index],
                lower=float(initial_state[index] - 100.0 * scales[index]),
                upper=float(initial_state[index] + 100.0 * scales[index]),
            )
            for index, label in enumerate(labels)
        ]
    )

    def residual(candidate: np.ndarray) -> np.ndarray:
        states = _propagate_series(
            candidate,
            times,
            propagator=propagator,
            context=context,
            environment=environment,
            integration_substep_s=integration_substep_s,
        )
        chunks = []
        for row, state in zip(rows, states, strict=True):
            measurement, h, covariance = _measurement(row)
            chunks.append(np.linalg.solve(_stable_cholesky(covariance), measurement - h @ state))
        return np.concatenate(chunks)

    solve = solve_batch_least_squares(parameters, residual, max_nfev=60)
    batch_states = _propagate_series(
        solve.x_native,
        times,
        propagator=propagator,
        context=context,
        environment=environment,
        integration_substep_s=integration_substep_s,
    )
    truth_rows = [record.get("truth_state") for record in records]
    truth_available = all(item is not None for item in truth_rows)
    batch_position_rms_m = None
    if truth_available:
        truth = np.asarray(truth_rows, dtype=float)
        batch_position_rms_m = float(
            1000.0 * np.sqrt(np.mean(np.sum((batch_states[:, :3] - truth[:, :3]) ** 2, axis=1)))
        )
    filtered_position_rms_m = _series_position_rms(records, "filtered_state")
    smoothed_position_rms_m = _series_position_rms(records, "smoothed_state")
    return {
        "observation_identity": "same normalized rows and covariance blocks",
        "dynamics_identity": "same OrbitPropagator, OrbitContext, and environment",
        "batch_solver_success": bool(solve.success),
        "batch_initial_state_eci_km_s": solve.x_native.tolist(),
        "batch_position_rms_m": batch_position_rms_m,
        "filtered_position_rms_m": filtered_position_rms_m,
        "smoothed_position_rms_m": smoothed_position_rms_m,
        "selection_policy": "report all three; no winner selected from fit residual alone",
    }


def _series_position_rms(records: Sequence[Mapping[str, Any]], key: str) -> float | None:
    selected = [record for record in records if record.get("truth_state") is not None]
    if not selected:
        return None
    estimate = np.asarray([record[key] for record in selected], dtype=float)
    truth = np.asarray([record["truth_state"] for record in selected], dtype=float)
    return float(1000.0 * np.sqrt(np.mean(np.sum((estimate[:, :3] - truth[:, :3]) ** 2, axis=1))))


def _propagate_series(
    initial_state: np.ndarray,
    times: np.ndarray,
    *,
    propagator: OrbitPropagator,
    context: OrbitContext,
    environment: dict[str, Any],
    integration_substep_s: float,
) -> np.ndarray:
    states = [np.asarray(initial_state, dtype=float).copy()]
    for index in range(1, len(times)):
        states.append(
            _propagate(
                states[-1],
                float(times[index - 1]),
                float(times[index] - times[index - 1]),
                propagator,
                context,
                environment,
                integration_substep_s,
            )
        )
    return np.asarray(states)


def predict_sequential_state_covariance(
    initial_state_eci_km_s: Sequence[float] | np.ndarray,
    initial_covariance: Sequence[Sequence[float]] | np.ndarray,
    *,
    initial_time_s: float,
    prediction_times_s: Sequence[float] | np.ndarray,
    config: SequentialODConfig | None = None,
    propagator: OrbitPropagator | None = None,
    orbit_context: OrbitContext | None = None,
    environment: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Propagate one state and covariance to explicit future epochs.

    This uses the same authoritative propagation, numerical transition, and
    process-noise policy as the sequential EKF.  It performs no measurement
    updates and makes no covariance-calibration claim.
    """

    cfg = config or SequentialODConfig(estimator="ekf")
    state = _state6(initial_state_eci_km_s, "initial_state_eci_km_s")
    covariance = _covariance6(initial_covariance, "initial_covariance")
    prop = propagator or OrbitPropagator(integrator="rk4", numeric_backend=cfg.numeric_backend)
    context = orbit_context or OrbitContext(mu_km3_s2=EARTH_MU_KM3_S2, mass_kg=100.0)
    env = dict(environment or {})
    times = np.asarray(prediction_times_s, dtype=float).reshape(-1)
    if not np.isfinite(initial_time_s):
        raise ValueError("initial_time_s must be finite.")
    if not _valid_epoch_intervals(times, initial_time_s=float(initial_time_s)):
        raise ValueError("prediction_times_s must be finite, strictly increasing, and later than initial_time_s.")
    records: list[dict[str, Any]] = []
    current_time = float(initial_time_s)
    for target_time in times:
        dt = float(target_time - current_time)
        predicted, transition = _predict_ekf(state, current_time, dt, prop, context, env, cfg)
        covariance = _project_covariance(
            transition @ covariance @ transition.T
            + cfg.process_noise.covariance(dt, numeric_backend=cfg.numeric_backend),
            cfg.covariance_eigenvalue_floor,
        )
        state = predicted
        records.append(
            {
                "time_s": float(target_time),
                "state_eci_km_km_s": state.tolist(),
                "covariance_eci_km_km_s": covariance.tolist(),
                "transition_from_previous": transition.tolist(),
            }
        )
        current_time = float(target_time)
    return records


def _covariance_checks(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Test PSD in dimensionless coordinates and retain the historical raw check.

    A single absolute eigenvalue tolerance is unreliable across the km,
    km/s and metre-valued receiver slots. Congruence by the inverse standard
    deviations preserves inertia on the positive-variance subspace. Validate
    zero-variance rows and negative diagonals before using that subspace.
    """
    minimum_eigenvalue = float("inf")
    minimum_normalized = None
    maximum_asymmetry = 0.0
    passed = True
    for asymmetry, eigenvalue, smallest, valid in _covariance_diagnostics(records):
        maximum_asymmetry = max(maximum_asymmetry, asymmetry)
        minimum_eigenvalue = min(minimum_eigenvalue, eigenvalue)
        if not valid:
            passed = False
        if smallest is not None:
            minimum_normalized = smallest if minimum_normalized is None else min(smallest, minimum_normalized)
    return {
        "all_symmetric_psd": bool(passed and maximum_asymmetry <= 1e-10),
        "maximum_asymmetry": maximum_asymmetry,
        "minimum_eigenvalue": minimum_eigenvalue,
        "minimum_normalized_eigenvalue_valid_blocks": minimum_normalized,
        "raw_absolute_check_passed": bool(maximum_asymmetry <= 1e-10 and minimum_eigenvalue >= -1e-14),
        "psd_basis": "validated_positive_variance_correlation_subspace",
        "tolerances": {"symmetry_absolute": 1.0e-10, "minimum_eigenvalue": -1.0e-14},
    }


_COVARIANCE_KEYS = ("predicted_covariance", "filtered_covariance", "smoothed_covariance")


def _covariance_diagnostics(records):
    # Only ordinary report lists and tuples are safe to slice and replay.
    if type(records) not in (list, tuple):
        yield from _scalar_covariance_diagnostics(records)
        return
    for start in range(0, len(records), 128):
        chunk = records[start:start + 128]
        if len(chunk) >= 8 and all(type(row) is dict for row in chunk):
            try:
                with np.errstate(all="raise"):
                    batch = _positive_covariance_diagnostics(chunk)
            except (KeyError, ValueError, TypeError, OverflowError, FloatingPointError, np.linalg.LinAlgError):
                # Replay unusual input in order, including original exceptions.
                batch = None
            if batch is not None:
                yield _summarize_covariance_chunk(*batch)
                continue
        yield from _scalar_covariance_diagnostics(chunk)


def _positive_covariance_diagnostics(records):
    """Batch finite, strictly positive-variance blocks from the filter's tolist() records."""
    blocks = [row[key] for row in records for key in _COVARIANCE_KEYS]
    if set(map(type, blocks)) != {list}:
        return None
    n = len(blocks[0])
    if not 0 < n <= 64 or set(map(len, blocks)) != {n}:
        return None
    rows = list(chain.from_iterable(blocks))
    if set(map(type, rows)) != {list} or set(map(len, rows)) != {n}:
        return None
    # Never coerce user objects speculatively: replay could call __float__
    # a second time or change warning order for non-real scalar inputs.
    if set(map(type, chain.from_iterable(rows))) != {float}:
        return None
    covariance = np.fromiter(chain.from_iterable(rows), dtype=float, count=len(rows) * n).reshape(-1, n, n)
    diagonal = np.diagonal(covariance, axis1=1, axis2=2)
    if not np.isfinite(covariance).all() or not (diagonal > 0).all():
        return None
    transpose = covariance.swapaxes(1, 2)
    asymmetry = np.max(np.abs(covariance - transpose), axis=(1, 2))
    eigenvalue = np.min(np.linalg.eigvalsh(0.5 * (covariance + transpose)), axis=1)
    scales = np.sqrt(diagonal)
    normalized = covariance / (scales[:, :, None] * scales[:, None, :])
    _validate_normalized_covariance(normalized, "covariance")
    # On a strictly positive block the correlation uses the same division,
    # but explicitly sets unit diagonals *after* the separate validation.
    indices = np.arange(n)
    normalized[:, indices, indices] = 1.0
    smallest = np.linalg.eigvalsh(0.5 * (normalized + normalized.swapaxes(1, 2)))[:, 0]
    if not (np.isfinite(eigenvalue).all() and np.isfinite(smallest).all()):
        return None
    return asymmetry, eigenvalue, smallest


def _summarize_covariance_chunk(asymmetry, eigenvalue, smallest):
    # The historical min(previous, raw) keeps the first tie, while
    # min(normalized, previous) keeps the last. Preserve signed zero too.
    raw_min = eigenvalue[eigenvalue.argmin()]
    normalized_min = smallest[::-1][smallest[::-1].argmin()]
    passed = not np.any((eigenvalue < -1e-14) & (smallest < 0))
    return float(asymmetry.max()), float(raw_min), float(normalized_min), passed


def _scalar_covariance_diagnostics(records):
    for record in records:
        for key in _COVARIANCE_KEYS:
            covariance = np.asarray(record[key], dtype=float)
            asymmetry = float(np.max(np.abs(covariance - covariance.T)))
            eigenvalue = float(np.min(np.linalg.eigvalsh(0.5 * (covariance + covariance.T))))
            try:
                validate_covariance(covariance, len(covariance), name=key)
            except ValueError:
                yield asymmetry, eigenvalue, None, False
                continue
            positive = np.diag(covariance) > 0
            smallest = None
            if np.any(positive):
                normalized = correlation_from_covariance(covariance[np.ix_(positive, positive)])
                smallest = float(np.linalg.eigvalsh(0.5 * (normalized + normalized.T))[0])
            valid = not (eigenvalue < -1e-14 and smallest is not None and smallest < 0)
            yield asymmetry, eigenvalue, smallest, valid


def _truth_metrics(
    records: Sequence[Mapping[str, Any]], *, state_key: str, nees_key: str
) -> dict[str, Any]:
    selected = [row for row in records if row.get("truth_state") is not None]
    if not selected:
        return {"available": False}
    estimates = np.asarray([row[state_key] for row in selected], dtype=float)
    truth = np.asarray([row["truth_state"] for row in selected], dtype=float)
    errors = estimates - truth
    nees = np.asarray([row[nees_key] for row in selected], dtype=float)
    containment = {}
    for label, probability in (("one_sigma", 0.6827), ("two_sigma", 0.9545), ("three_sigma", 0.9973)):
        threshold = chi_square_threshold(errors.shape[1], probability)
        containment[label] = float(np.mean(nees <= threshold))
    return {
        "available": True,
        "position_rms_m": float(1000.0 * np.sqrt(np.mean(np.sum(errors[:, :3] ** 2, axis=1)))),
        "velocity_rms_mm_s": float(1.0e6 * np.sqrt(np.mean(np.sum(errors[:, 3:6] ** 2, axis=1)))),
        "final_position_error_m": float(1000.0 * np.linalg.norm(errors[-1, :3])),
        "final_velocity_error_mm_s": float(1.0e6 * np.linalg.norm(errors[-1, 3:6])),
        "nees_mean": float(np.mean(nees)),
        "containment": containment,
    }


def _write_artifacts(
    output: Path, report: Mapping[str, Any], records: Sequence[Mapping[str, Any]], *, review_report_ref: str | None = None
) -> dict[str, str]:
    mkdir_output(output)
    report_path = output / "sequential_od_report.json"
    residual_path = output / "sequential_od_samples.csv"
    review_path = output / "review/run.sqlite"
    mkdir_output(residual_path.parent)
    with staged_output_file(residual_path) as residual_target:
        with residual_target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=(
                    "sample_index",
                    "time_s",
                    "measurement_accepted",
                    "nis",
                    "filtered_nees",
                    "smoothed_nees",
                    "maneuver_confirmed",
                    "reinitialized",
                ),
            )
            writer.writeheader()
            for row in records:
                writer.writerow({key: row.get(key) for key in writer.fieldnames})
    mkdir_output(review_path.parent)
    with staged_output_file(review_path) as review_target:
        with sqlite3.connect(review_target) as connection:
            connection.executescript(
                """
                DROP TABLE IF EXISTS sequential_od_run;
                DROP TABLE IF EXISTS sequential_od_samples;
                DROP TABLE IF EXISTS sequential_od_rejections;
                DROP TABLE IF EXISTS sequential_od_maneuvers;
                CREATE TABLE sequential_od_run (
                    schema_version INTEGER NOT NULL, object_id TEXT NOT NULL,
                    estimator TEXT NOT NULL, observation_count INTEGER NOT NULL,
                    accepted_count INTEGER NOT NULL, rejected_count INTEGER NOT NULL,
                    evidence_status TEXT NOT NULL, report_json TEXT NOT NULL
                );
                CREATE TABLE sequential_od_samples (
                    sample_index INTEGER PRIMARY KEY, time_s REAL NOT NULL,
                    measurement_accepted INTEGER NOT NULL, nis REAL,
                    filtered_nees REAL, smoothed_nees REAL,
                    maneuver_confirmed INTEGER NOT NULL, reinitialized INTEGER NOT NULL,
                    filtered_state_json TEXT NOT NULL, smoothed_state_json TEXT NOT NULL
                );
                CREATE TABLE sequential_od_rejections (
                    sample_index INTEGER NOT NULL, time_s REAL NOT NULL,
                    nis REAL NOT NULL, threshold REAL NOT NULL, reason TEXT NOT NULL
                );
                CREATE TABLE sequential_od_maneuvers (
                    sample_index INTEGER NOT NULL, time_s REAL NOT NULL,
                    nis REAL NOT NULL, estimated_delta_v_json TEXT, action TEXT NOT NULL
                );
                """
            )
            connection.execute(
                "INSERT INTO sequential_od_run VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    int(report["schema_version"]),
                    str(report["object_id"]),
                    str(report["estimator"]),
                    int(report["observation_count"]),
                    int(report["accepted_count"]),
                    int(report["rejected_count"]),
                    str(report["quality_gates"]["evidence_status"]),
                    review_report_ref if review_report_ref is not None else str(report_path),
                ),
            )
            connection.executemany(
                "INSERT INTO sequential_od_samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        int(row["sample_index"]),
                        float(row["time_s"]),
                        int(bool(row["measurement_accepted"])),
                        float(row["nis"]),
                        row.get("filtered_nees"),
                        row.get("smoothed_nees"),
                        int(bool(row["maneuver_confirmed"])),
                        int(bool(row["reinitialized"])),
                        json.dumps(row["filtered_state"]),
                        json.dumps(row["smoothed_state"]),
                    )
                    for row in records
                ],
            )
            connection.executemany(
                "INSERT INTO sequential_od_rejections VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        int(row["sample_index"]),
                        float(row["time_s"]),
                        float(row["nis"]),
                        float(row["threshold"]),
                        str(row["reason"]),
                    )
                    for row in report["rejections"]
                ],
            )
            connection.executemany(
                "INSERT INTO sequential_od_maneuvers VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        int(row["sample_index"]),
                        float(row["time_s"]),
                        float(row["nis"]),
                        json.dumps(row.get("estimated_delta_v_m_s")),
                        str(row["action"]),
                    )
                    for row in report["maneuver_recovery"]["events"]
                ],
            )
    write_json(str(report_path), dict(report))
    return {
        "report_json": str(report_path),
        "samples_csv": str(residual_path),
        "review_sqlite": str(review_path),
    }


def _checkpoint_code_identity(code: CodeType) -> dict[str, Any]:
    # Hash code by value. Serialized code objects can change with runtime
    # reference counts, and identical source can be installed at other paths.
    def constant(value):
        if isinstance(value, CodeType):
            return _checkpoint_code_identity(value)
        if isinstance(value, tuple):
            return [constant(item) for item in value]
        if isinstance(value, frozenset):
            return {"frozenset": sorted((constant(item) for item in value), key=repr)}
        return repr(value)

    return {
        "bytecode": code.co_code.hex(),
        "exceptions": getattr(code, "co_exceptiontable", b"").hex(),
        "constants": constant(code.co_consts),
        "names": [code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars],
        "arguments": [code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags],
    }


def _checkpoint_plugin_identity(plugin: Callable) -> dict[str, Any]:
    """Bind Python force implementations and the settings bound to each callable."""
    if isinstance(plugin, partial):
        return {"partial": _checkpoint_plugin_identity(plugin.func), "args": plugin.args, "kwargs": plugin.keywords}
    if isinstance(plugin, FunctionType):
        # Functions built by one factory share code and qualified name. Capture
        # their bound values too. Hash code locally, never load checkpoint code.
        return {
            "function": [plugin.__module__, plugin.__qualname__],
            "code": _checkpoint_code_identity(plugin.__code__),
            "defaults": plugin.__defaults__,
            "kwdefaults": plugin.__kwdefaults__,
            "closure": [cell.cell_contents for cell in plugin.__closure__ or ()],
        }
    if isinstance(plugin, MethodType):
        owner, method = plugin.__self__, plugin.__func__
    else:
        owner, method = plugin, type(plugin).__call__
    if not isinstance(method, FunctionType):
        raise ValueError("checkpoint orbit plugin requires a Python implementation with serializable settings.")
    if is_dataclass(owner) and not isinstance(owner, type):
        settings = {f.name: getattr(owner, f.name) for f in fields(owner)}
    elif hasattr(owner, "__dict__") and not any(hasattr(cls, "__slots__") for cls in type(owner).__mro__):
        settings = vars(owner)
    else:
        raise ValueError("checkpoint orbit plugin settings cannot be verified.")
    return {
        "owner": [type(owner).__module__, type(owner).__qualname__],
        "method": _checkpoint_plugin_identity(method),
        "settings": settings,
    }


def _checkpoint_dynamics_digest(prop: OrbitPropagator, context: OrbitContext, environment: dict[str, Any]) -> str:
    # Omit mutable integrator scratch/caches. Bind the declared constructor
    # settings, ordered force owners, physical context and environment.
    settings = {f.name: getattr(prop, f.name) for f in fields(prop) if f.init and f.name != "plugins"}
    if prop.numeric_backend == "rust":
        from sim.numeric_backend import orbit_binary_identity

        settings["native_binary"] = orbit_binary_identity()
    settings["plugins"] = [_checkpoint_plugin_identity(plugin) for plugin in prop.plugins]

    def encode(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        if hasattr(value, "__dataclass_fields__"):
            return asdict(value)
        raise ValueError("checkpoint orbit inputs must be serializable.")

    data = {"propagator": settings, "context": asdict(context), "environment": environment}
    encoded = json.dumps(data, default=encode, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _write_checkpoint(
    path: Path,
    *,
    packet_digest: str,
    config: SequentialODConfig,
    next_index: int,
    state: Mapping[str, Any],
    dynamics_digest: str | None = None,
    schedule=None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": SEQUENTIAL_OD_CHECKPOINT_VERSION,
        "packet_digest_sha256": packet_digest,
        "config": _config_payload(config),
        "next_index": int(next_index),
        "state": {
            "x": np.asarray(state["x"], dtype=float).tolist(),
            "p": np.asarray(state["p"], dtype=float).tolist(),
            "records": list(state["records"]),
            "rejections": list(state["rejections"]),
            "maneuvers": list(state["maneuvers"]),
            "maneuver_nis": list(state["maneuver_nis"]),
            "numeric_paths": list(state.get("numeric_paths", [])),
            "noise_paths": list(state.get("noise_paths", [])),
            "filter_update_paths": list(state.get("filter_update_paths", [])),
        },
    }
    if dynamics_digest is not None:
        payload["dynamics_sha256"] = dynamics_digest
    if schedule is not None:
        payload["command_queue"] = schedule.control
        payload["command_status"] = schedule.status(state["records"][-1]["time_s"])
        payload["checkpoint_sha256"] = _digest(payload)
    write_json(str(path), payload)


def _load_checkpoint(
    path: Path, *, packet_digest: str, config: SequentialODConfig, payload: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    if payload is None:
        payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("checkpoint_version", 0)) != SEQUENTIAL_OD_CHECKPOINT_VERSION:
        raise ValueError("unsupported sequential OD checkpoint version.")
    if str(payload.get("packet_digest_sha256", "")) != packet_digest:
        raise ValueError("checkpoint observation packet digest does not match.")
    if payload.get("config") != _config_payload(config):
        raise ValueError("checkpoint sequential OD configuration does not match.")
    raw = dict(payload["state"])
    state = {
        "x": np.asarray(raw["x"], dtype=float),
        "p": np.asarray(raw["p"], dtype=float),
        "records": list(raw["records"]),
        "rejections": list(raw["rejections"]),
        "maneuvers": list(raw["maneuvers"]),
        "maneuver_nis": list(raw["maneuver_nis"]),
        "numeric_paths": list(raw.get("numeric_paths", [])),
        "noise_paths": list(raw.get("noise_paths", [])),
        "filter_update_paths": list(raw.get("filter_update_paths", [])),
    }
    paths = state["filter_update_paths"]
    if "python_joseph_update" in paths and "python_innovation_solve" not in paths:
        # Older v2 Cartesian checkpoints labeled the pre-gate solve as a
        # Joseph update, even for rejected or reinitialized observations.
        paths.append("python_innovation_solve")
        updated = any(row["measurement_accepted"] and not row["reinitialized"] for row in state["records"])
        if not updated or config.estimator == "ukf":
            paths.remove("python_joseph_update")
        if updated and config.estimator == "ukf":
            # Both subtractive and Joseph UKF covariance updates used
            # this v2 label. Only the host covariance update is certain.
            paths.append("python_ukf_covariance_update")
    return state, int(payload["next_index"])


def _config_payload(config: SequentialODConfig) -> dict[str, Any]:
    payload = asdict(config)
    # Preserve an explicit selector across checkpoint round trips now that the
    # omitted selector uses Rust.
    return json.loads(json.dumps(payload, sort_keys=True))


def _state6(value: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    state = np.asarray(value, dtype=float).reshape(-1)
    if state.size != 6 or np.any(~np.isfinite(state)):
        raise ValueError(f"{name} must contain six finite values.")
    return state


def _covariance6(value: Sequence[Sequence[float]] | np.ndarray, name: str) -> np.ndarray:
    covariance = np.asarray(value, dtype=float)
    if covariance.shape != (6, 6) or np.any(~np.isfinite(covariance)):
        raise ValueError(f"{name} must be a finite 6x6 matrix.")
    if not np.allclose(covariance, covariance.T, rtol=1.0e-10, atol=1.0e-14):
        raise ValueError(f"{name} must be symmetric.")
    if np.min(np.linalg.eigvalsh(covariance)) < -1.0e-14:
        raise ValueError(f"{name} must be positive semidefinite.")
    return validate_covariance(covariance, 6, name=name)


def _project_covariance(covariance: np.ndarray, floor: float) -> np.ndarray:
    symmetric = 0.5 * (np.asarray(covariance, dtype=float) + np.asarray(covariance, dtype=float).T)
    # The projection is the identity above the floor. Check this before
    # diagonalizing: reconstructing a valid mixed-scale covariance from
    # unscaled eigenpairs can erase precise measurement components.
    try:
        np.linalg.cholesky(symmetric - float(floor) * np.eye(symmetric.shape[0]))
    except np.linalg.LinAlgError:
        pass
    else:
        return symmetric
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    return (eigenvectors * np.maximum(eigenvalues, float(floor))) @ eigenvectors.T


def _right_solve(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(right.T, left.T).T
    except np.linalg.LinAlgError:
        return left @ np.linalg.pinv(right)


def _quadratic(vector: np.ndarray, covariance: np.ndarray) -> float:
    value = np.asarray(vector, dtype=float)
    try:
        solved = np.linalg.solve(covariance, value)
    except np.linalg.LinAlgError:
        solved = np.linalg.pinv(covariance) @ value
    return float(value.T @ solved)


def _stable_cholesky(covariance: np.ndarray) -> np.ndarray:
    jitter = 0.0
    for _ in range(8):
        try:
            return np.linalg.cholesky(covariance + jitter * np.eye(covariance.shape[0]))
        except np.linalg.LinAlgError:
            jitter = 1.0e-18 if jitter == 0.0 else jitter * 10.0
    return np.linalg.cholesky(_project_covariance(covariance, 1.0e-12))


def _digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _observation_packet_digest(packet: Mapping[str, Any]) -> str:
    """Hash estimation semantics while ignoring packet packaging time."""

    semantic_packet = dict(packet)
    semantic_packet.pop("created_utc", None)
    return _digest(semantic_packet)
