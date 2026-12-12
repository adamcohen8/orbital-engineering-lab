"""Payload orbital-delivery accuracy analysis from deterministic OEL run evidence."""

from __future__ import annotations

from typing import Any

import numpy as np

from sim.dynamics.orbit.elements import coes_mapping_to_rv_eci, rv_to_coe_eci
from sim.utils.frames import eci_relative_to_ric_rect, ric_rect_state_to_eci


def _angle_error_deg(actual: float, desired: float) -> float:
    return float((float(actual) - float(desired) + 180.0) % 360.0 - 180.0)


def _first_finite_state(history: np.ndarray) -> tuple[int, np.ndarray] | None:
    rows = np.asarray(history, dtype=float)
    if rows.ndim != 2 or rows.shape[1] < 6:
        return None
    finite = np.all(np.isfinite(rows[:, :6]), axis=1)
    if not finite.any():
        return None
    idx = int(finite.argmax())
    return idx, rows[idx, :6].copy()


def _target_state(
    *,
    target: dict[str, Any],
    actual_state: np.ndarray,
    actual_anomaly_deg: float,
    numeric_backend: str,
    reference_state: np.ndarray | None,
) -> np.ndarray | None:
    frame = str(target.get("frame", "eci") or "eci").strip().lower()
    if frame == "eci":
        return np.asarray(target["state"], dtype=float).reshape(6)
    if frame == "relative_ric":
        if reference_state is None:
            raise ValueError("A finite reference-object state is required for a relative_ric delivery target.")
        return ric_rect_state_to_eci(
            np.asarray(target["state"], dtype=float), reference_state[:3], reference_state[3:6],
            numeric_backend=numeric_backend,
        )
    if frame != "coes":
        raise ValueError(f"Unknown orbital-delivery target frame {frame!r}.")
    coes = dict(target.get("coes", {}) or {})
    if str(target.get("anomaly_policy", "configured") or "configured").strip().lower() == "match_actual":
        if float(coes["ecc"]) <= 1e-10:
            # A circular orbit has no unique periapsis. Match the payload's
            # direction in the target plane, independent of the chosen origin.
            r0, v0 = coes_mapping_to_rv_eci(coes, true_anomaly_deg=0.0)
            direction = actual_state[:3] / np.linalg.norm(actual_state[:3])
            x = direction @ (r0 / np.linalg.norm(r0))
            y = direction @ (v0 / np.linalg.norm(v0))
            if np.hypot(x, y) <= 1e-12:
                return None
            actual_anomaly_deg = float(np.degrees(np.arctan2(y, x)))
        r_eci, v_eci = coes_mapping_to_rv_eci(coes, true_anomaly_deg=actual_anomaly_deg)
    else:
        r_eci, v_eci = coes_mapping_to_rv_eci(coes)
    return np.hstack((r_eci, v_eci))


def build_orbital_delivery_summary(
    *,
    cfg: Any,
    t_s: np.ndarray,
    truth_hist: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Score the first delivered payload state against its configured target."""

    section = dict(getattr(getattr(cfg, "analysis", None), "orbital_delivery", {}) or {})
    if not bool(section.get("enabled", False)):
        return {}
    object_id = str(section.get("deployed_object_id", "") or "").strip()
    if not object_id:
        raise ValueError("analysis.orbital_delivery.deployed_object_id is required when enabled.")
    if object_id not in truth_hist:
        raise ValueError(f"Orbital-delivery object {object_id!r} has no truth history.")
    times = np.asarray(t_s, dtype=float)
    history = np.asarray(truth_hist[object_id], dtype=float)
    if (times.ndim != 1 or history.ndim != 2 or history.shape[1] < 6
            or history.shape[0] != times.size or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Orbital delivery requires aligned truth rows and finite, increasing sample times.")
    delivered = _first_finite_state(history)
    if delivered is None:
        return {
            "enabled": True,
            "deployed_object_id": object_id,
            "deployed": False,
            "delivered": False,
            "scored": False,
            "feasible": False,
            "failure_reasons": ["payload_not_delivered"],
        }
    index, actual = delivered
    reference_id = str(section.get("reference_object_id", "") or "").strip()
    target_spec = section["target"]
    frame = str(target_spec.get("frame", "eci")).strip().lower()
    evidence = {
        "enabled": True,
        "deployed": True,
        "delivered": True,
        "deployed_object_id": object_id,
        "reference_object_id": reference_id or None,
        "delivery_time_s": float(times[index]),
        "sample_index": index,
        "target_frame": frame,
        "actual_state_eci_km_km_s": actual.tolist(),
    }

    def unscored(reason: str) -> dict[str, Any]:
        return {**evidence, "scored": False, "feasible": False, "failure_reasons": [reason]}

    reference_state = None
    if frame == "relative_ric":
        if not reference_id or reference_id == object_id or reference_id not in truth_hist:
            raise ValueError("Orbital delivery requires a distinct reference object with truth history.")
        ref = np.asarray(truth_hist[reference_id], dtype=float)
        if ref.ndim != 2 or ref.shape[0] != times.size or ref.shape[1] < 6:
            raise ValueError("Orbital delivery requires aligned reference and payload histories.")
        reference_state = ref[index, :6]
        if not np.isfinite(reference_state).all():
            return unscored("reference_unavailable_at_delivery")
        if np.linalg.norm(np.cross(reference_state[:3], reference_state[3:])) == 0:
            return unscored("undefined_reference_ric")
    dynamics = getattr(getattr(cfg, "simulator", None), "dynamics", {}) or {}
    backend = dynamics.get("orbit", {}).get("numeric_backend", "rust")
    try:
        actual_coes = rv_to_coe_eci(actual[:3], actual[3:6])
    except ValueError:
        return unscored("unsupported_payload_orbit")
    if (frame == "coes" and target_spec.get("anomaly_policy") == "match_actual"
            and actual_coes.ecc <= 1e-10 < float(target_spec["coes"]["ecc"])):
        # The converter's circular phase is measured from a node or axis,
        # so it cannot serve as an anomaly measured from periapsis.
        return unscored("undefined_payload_true_anomaly")
    target = _target_state(
        target=target_spec,
        actual_state=actual,
        actual_anomaly_deg=actual_coes.true_anomaly_deg,
        numeric_backend=backend,
        reference_state=reference_state,
    )
    if target is None:
        return unscored("undefined_circular_target_phase")
    try:
        target_coes = rv_to_coe_eci(target[:3], target[3:6])
    except ValueError:
        return unscored("unsupported_target_orbit")
    error_eci = actual - target
    error_ric = eci_relative_to_ric_rect(actual, target, numeric_backend=backend)
    # The canonical zero node used by the element converter at the equator
    # cannot justify passing a RAAN tolerance.
    node_defined = all(
        abs(np.sin(np.deg2rad(orbit.inc_deg))) > 1e-12 for orbit in (actual_coes, target_coes)
    )
    periapsis_defined = min(actual_coes.ecc, target_coes.ecc) > 1e-10
    element_errors = {
        "a_km": float(actual_coes.a_km - target_coes.a_km),
        "ecc": float(actual_coes.ecc - target_coes.ecc),
        "inc_deg": _angle_error_deg(actual_coes.inc_deg, target_coes.inc_deg),
        "raan_deg": _angle_error_deg(actual_coes.raan_deg, target_coes.raan_deg) if node_defined else None,
        "argp_deg": (
            _angle_error_deg(actual_coes.argp_deg, target_coes.argp_deg)
            if node_defined and periapsis_defined else None
        ),
        "true_anomaly_deg": (
            _angle_error_deg(actual_coes.true_anomaly_deg, target_coes.true_anomaly_deg)
            if periapsis_defined else None
        ),
    }
    position_error_km = float(np.linalg.norm(error_eci[:3]))
    velocity_error_m_s = float(np.linalg.norm(error_eci[3:6]) * 1000.0)
    # This is an instantaneous velocity-match proxy. A finite-time rendezvous correction
    # requires a transfer planner and is intentionally not implied here.
    correction_dv_m_s = velocity_error_m_s
    observed = {
        "max_position_error_km": position_error_km,
        "max_velocity_error_m_s": velocity_error_m_s,
        "max_correction_dv_m_s": correction_dv_m_s,
        "max_abs_a_error_km": abs(element_errors["a_km"]),
        "max_abs_ecc_error": abs(element_errors["ecc"]),
        "max_abs_inc_error_deg": abs(element_errors["inc_deg"]),
        "max_abs_raan_error_deg": abs(element_errors["raan_deg"]) if node_defined else None,
    }
    thresholds = dict(section.get("feasibility", {}) or {})
    checks = {
        name: {
            "actual": observed[name],
            "threshold": float(limit),
            "pass": bool(observed[name] is not None and observed[name] <= float(limit)),
        }
        for name, limit in thresholds.items()
    }
    failures = [name for name, check in checks.items() if not bool(check["pass"])]
    return {
        **evidence,
        "scored": True,
        "target_state_eci_km_km_s": target.tolist(),
        "error_state_eci_km_km_s": error_eci.tolist(),
        "error_state_target_ric_km_km_s": error_ric.tolist(),
        "position_error_km": position_error_km,
        "velocity_error_m_s": velocity_error_m_s,
        "correction_dv_estimate_m_s": correction_dv_m_s,
        "correction_dv_method": "instantaneous_velocity_match_proxy",
        "actual_coes": vars(actual_coes),
        "target_coes": vars(target_coes),
        "element_errors": element_errors,
        "feasibility_checks": checks,
        "feasible": not failures,
        "failure_reasons": failures,
    }


def aggregate_orbital_delivery_runs(runs):
    return {}
