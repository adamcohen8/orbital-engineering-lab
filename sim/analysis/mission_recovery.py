from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from sim.config import default_reference_object_id, object_section
from sim.dynamics.orbit.elements import (
    ClassicalOrbitalElements,
    coe_to_rv_eci,
    coes_target_state_at_current_true_anomaly,
    rv_to_coe_eci,
)
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2, EARTH_RADIUS_KM
from sim.dynamics.orbit.lambert import solve_lambert_universal_variable
from sim.dynamics.orbit.two_body import propagate_two_body_rk4
from sim.orbital_calculator import (
    apogee_perigee_from_elements,
    mission_recovery_from_intrack_impulse,
    rocket_equation_mass_ratio,
)
from sim.presets.thrusters import resolve_thruster_max_thrust_n_from_specs, resolve_thruster_preset_from_specs

_SCALAR_RK4 = propagate_two_body_rk4


class _UnsupportedOrbitTransferCandidate(ValueError):
    """A sampled transfer cannot be represented by the supported orbit contract."""


def build_mission_recovery_summary(
    *,
    cfg: Any,
    t_s: np.ndarray,
    truth_hist: dict[str, np.ndarray],
) -> dict[str, Any]:
    section = getattr(getattr(cfg, "analysis", None), "mission_recovery", None)
    if section is None or not bool(getattr(section, "enabled", False)):
        return {}
    object_id = _resolve_object_id(cfg=cfg, section=section, truth_hist=truth_hist)
    if not object_id:
        return _unavailable_summary(section=section, object_id="", notes=["No object state history is available."])
    hist = np.asarray(truth_hist.get(object_id), dtype=float)
    times = np.asarray(t_s, dtype=float).reshape(-1)
    if hist.ndim != 2 or hist.shape[0] <= 0 or hist.shape[1] < 6 or times.size <= 0:
        return _unavailable_summary(
            section=section,
            object_id=object_id,
            notes=[f"Object '{object_id}' does not have a usable 6D truth history."],
        )

    n = int(min(hist.shape[0], times.size))
    assessment_idx = _assessment_index(times[:n], getattr(section, "assessment_time_s", "final"))
    initial_state = np.asarray(hist[0, :6], dtype=float)
    final_state = np.asarray(hist[assessment_idx, :6], dtype=float)
    if not np.all(np.isfinite(initial_state)) or not np.all(np.isfinite(final_state)):
        return _unavailable_summary(
            section=section,
            object_id=object_id,
            notes=[f"Object '{object_id}' needs finite initial and assessment states for orbit recovery."],
        )
    if np.linalg.norm(final_state[:3]) <= EARTH_RADIUS_KM:
        return _unavailable_summary(
            section=section, object_id=object_id, notes=["Assessment state is at or below Earth's surface."]
        )
    try:
        initial_elements = rv_to_coe_eci(initial_state[:3], initial_state[3:6])
        final_elements = rv_to_coe_eci(final_state[:3], final_state[3:6])
    except ValueError as exc:
        return _unavailable_summary(
            section=section,
            object_id=object_id,
            notes=[f"Object '{object_id}' needs supported initial and assessment orbits for recovery. {exc}"],
        )
    target_orbit_configured = bool(getattr(section, "target_orbit", {}) or {})
    target_elements = _resolve_target_orbit_elements(section=section, fallback_elements=initial_elements)
    target_reference_state = _state_from_elements(target_elements)
    mass_kg = _resolve_mass_kg(cfg=cfg, object_id=object_id, section=section, hist=hist, idx=assessment_idx)
    isp_s = _resolve_isp_s(cfg=cfg, object_id=object_id, section=section)
    max_thrust_n = _resolve_max_thrust_n(cfg=cfg, object_id=object_id, section=section)
    element_errors = _element_errors(initial_elements, final_elements, initial_state, final_state)
    target_reference_at_assessment = _propagate_state(target_reference_state, float(times[assessment_idx]))
    target_element_errors = _element_errors(
        target_elements,
        final_elements,
        target_reference_at_assessment,
        final_state,
    )
    goal = str(getattr(section, "goal", "orbit_shape") or "orbit_shape")
    recovery = _estimate_recovery(
        section=section,
        goal=goal,
        assessment_time_s=float(times[assessment_idx]),
        initial_state=initial_state,
        final_state=final_state,
        initial_elements=initial_elements,
        final_elements=final_elements,
        mass_kg=mass_kg,
        isp_s=isp_s,
    )
    tolerances = dict(getattr(section, "element_tolerances", {}) or {})
    if "slot_phase_deg" in tolerances:
        initial_at_assessment = (
            _propagate_state(initial_state, float(times[assessment_idx]))
            if target_orbit_configured else target_reference_at_assessment
        )
        element_errors["slot_phase_deg"] = _position_angle_error_deg(initial_at_assessment, final_state)
        target_element_errors["slot_phase_deg"] = _position_angle_error_deg(target_reference_at_assessment, final_state)
    summary = {
        "enabled": True,
        "object_id": object_id,
        "goal": goal,
        "assessment_time_s": float(times[assessment_idx]),
        "assessment_sample_index": int(assessment_idx),
        "initial_elements": _elements_dict(initial_elements),
        "target_elements": _elements_dict(target_elements),
        "target_orbit_configured": target_orbit_configured,
        "final_elements": _elements_dict(final_elements),
        "element_errors": element_errors,
        "target_element_errors": target_element_errors,
        "element_tolerances": tolerances,
        "within_element_tolerances": _within_tolerances(element_errors, tolerances),
        "within_target_element_tolerances": _within_tolerances(target_element_errors, tolerances),
        "mass_kg": mass_kg,
        "isp_s": isp_s,
        "max_thrust_n": max_thrust_n,
        "recovery_estimate": recovery,
    }
    recovery["scope"] = "original_orbit_reconstitution"
    recovery["display_name"] = "Original-Orbit Recovery Estimate"
    recovery["recovery_time_from_assessment_s"] = recovery.get("recovery_time_s")
    recovery["run_start_to_estimated_recovery_s"] = (
        None
        if recovery.get("recovery_time_s") is None
        else float(times[assessment_idx]) + float(recovery["recovery_time_s"])
    )
    if target_orbit_configured:
        recovery.setdefault("notes", []).append(
            "This analytical estimate remains referenced to the object's initial orbit; "
            "configured target-orbit recommendations come from Orbit Transfer Planner candidates."
        )
    planner = _build_recovery_planner(
        section=section,
        goal=goal,
        assessment_time_s=float(times[assessment_idx]),
        initial_state=initial_state,
        final_state=final_state,
        initial_elements=initial_elements,
        target_elements=target_elements,
        target_reference_state=target_reference_state,
        final_elements=final_elements,
        mass_kg=mass_kg,
        isp_s=isp_s,
        max_thrust_n=max_thrust_n,
        tolerances=tolerances,
        recovery_estimate=recovery,
    )
    if planner:
        for candidate in list(planner.get("candidates", []) or []):
            if isinstance(candidate, dict):
                candidate.setdefault("planned_time_basis", "elapsed_from_assessment_state")
                candidate.setdefault(
                    "run_start_to_planned_completion_s",
                    float(times[assessment_idx]) + float(candidate.get("planned_time_s", 0.0) or 0.0),
                )
        summary["planner"] = planner
    return summary


def write_mission_recovery_trade_space_plot(
    *,
    mission_recovery: dict[str, Any],
    outdir: Path,
    mode: str = "save",
    dpi: int = 150,
) -> str | None:
    planner = dict(mission_recovery.get("planner", {}) or {})
    candidates = [dict(item or {}) for item in list(planner.get("candidates", []) or [])]
    if not candidates:
        return None

    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        time_s = _finite_or_none(candidate.get("planned_time_s"))
        delta_v = _finite_or_none(candidate.get("planned_delta_v_m_s"))
        if time_s is None or delta_v is None:
            continue
        rows.append(
            {
                "candidate_id": str(candidate.get("candidate_id") or ""),
                "time_min": time_s / 60.0,
                "delta_v_m_s": delta_v,
                "feasible": bool(candidate.get("feasible", False)),
                "verified": bool(candidate.get("verified", False)),
                "source": str(candidate.get("source") or ""),
                "source_family": str(candidate.get("source_family") or ""),
            }
        )
    if not rows:
        return None

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from sim.plotting.style import show_save_close_oel
    from sim.utils.figure_size import cap_figsize

    recommendations = dict(planner.get("recommended", {}) or {})
    modes_by_candidate: dict[str, list[str]] = {}
    for mode_name, candidate_id in recommendations.items():
        if candidate_id is None:
            continue
        modes_by_candidate.setdefault(str(candidate_id), []).append(str(mode_name))

    fig, ax = plt.subplots(figsize=cap_figsize(10.5, 6.0))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.16, top=0.86)
    palette = {
        "verified": "#2e8b57",
        "feasible": "#3973b7",
        "infeasible": "#b94b48",
    }
    for row in rows:
        marker = "D" if row["source_family"] == "analytic_reconstitution" else "o"
        if row["verified"]:
            color = palette["verified"]
            label = "Verified"
        elif row["feasible"]:
            color = palette["feasible"]
            label = "Feasible"
        else:
            color = palette["infeasible"]
            label = "Infeasible"
        scatter_kwargs: dict[str, Any] = {
            "s": 110,
            "marker": marker,
            "color": color,
            "linewidths": 0.9,
            "alpha": 0.92,
            "zorder": 3,
        }
        scatter_kwargs["edgecolors"] = "white"
        ax.scatter(row["time_min"], row["delta_v_m_s"], **scatter_kwargs)
        modes = modes_by_candidate.get(row["candidate_id"], [])
        if modes:
            ax.scatter(
                row["time_min"],
                row["delta_v_m_s"],
                s=260,
                marker="*",
                color="#f2b84b",
                edgecolors="#3d2c00",
                linewidths=0.7,
                zorder=4,
            )
            label = f"{row['candidate_id']} / {', '.join(modes)}"
            label_offset = (7, 18)
        else:
            label = ""
        if label:
            ax.annotate(
                label,
                (row["time_min"], row["delta_v_m_s"]),
                xytext=label_offset,
                textcoords="offset points",
                fontsize=8.5,
                color="#d7deea",
            )

    max_time_s = _finite_or_none(planner.get("max_recovery_time_s"))
    if max_time_s is not None and max_time_s > 0.0:
        ax.axvline(max_time_s / 60.0, color="#6f6f6f", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.text(
            max_time_s / 60.0,
            0.98,
            "max time",
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="top",
            rotation=90,
            fontsize=8,
            color="#6f6f6f",
        )
    max_delta_v = _finite_or_none(planner.get("max_recovery_delta_v_m_s"))
    if max_delta_v is not None and max_delta_v > 0.0:
        ax.axhline(max_delta_v, color="#6f6f6f", linestyle=":", linewidth=1.0, alpha=0.75)
        ax.text(ax.get_xlim()[1], max_delta_v, "max dV", ha="right", va="bottom", fontsize=8, color="#6f6f6f")

    x_vals = [float(row["time_min"]) for row in rows]
    y_vals = [float(row["delta_v_m_s"]) for row in rows]
    _pad_axis(ax, "x", x_vals, min_span=1.0)
    _pad_axis(ax, "y", y_vals, min_span=1.0)
    goal = str(mission_recovery.get("goal") or "")
    object_id = str(mission_recovery.get("object_id") or "")
    ax.set_title("Original-Orbit Recovery / Orbit Transfer Trade Space")
    ax.set_xlabel("Planned time after assessment state (min)")
    ax.set_ylabel("Planned total delta-V (m/s)")
    subtitle = " / ".join(part for part in (object_id, goal) if part)
    if subtitle:
        ax.text(0.0, 1.01, subtitle, transform=ax.transAxes, fontsize=9.5, color="#666666", va="bottom")
    ax.grid(True, alpha=0.25)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=palette["verified"], label="Verified", markersize=8),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=palette["feasible"], label="Feasible", markersize=8),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=palette["infeasible"], label="Infeasible", markersize=8),
            Line2D([0], [0], marker="D", color="w", markerfacecolor="#808080", label="Original-orbit analytical baseline", markersize=7),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#808080", label="Orbit Transfer Planner", markersize=8),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#f2b84b", label="Recommended", markersize=12),
        ],
        loc="best",
        fontsize=8.5,
    )

    out_path = Path(outdir) / "mission_recovery_trade_space.png"
    mode_norm = str(mode or "save").strip().lower()
    should_save = mode_norm in {"save", "both"}
    saved = show_save_close_oel(
        fig,
        mode=mode_norm,
        out_path=out_path if should_save else None,
        dpi=int(dpi),
        artifact_id="mission_recovery_trade_space",
        plt_module=plt,
        close=should_save,
        show_block=False,
    )
    return str(saved or out_path) if should_save else None


def _resolve_object_id(*, cfg: Any, section: Any, truth_hist: dict[str, np.ndarray]) -> str:
    requested = str(getattr(section, "object_id", "") or "").strip()
    if requested:
        return requested
    return str(default_reference_object_id(cfg, available_ids=truth_hist.keys()) or "")


def _assessment_index(times: np.ndarray, value: Any) -> int:
    if isinstance(value, str) and value.strip().lower() == "final":
        return int(times.size - 1)
    target = float(value)
    return int(np.argmin(np.abs(times - target)))


def _resolve_mass_kg(*, cfg: Any, object_id: str, section: Any, hist: np.ndarray, idx: int) -> float | None:
    if hist.shape[1] > 13:
        mass = _finite_positive(hist[idx, 13])
        if mass is not None:
            return mass
    propulsion = dict(getattr(section, "propulsion", {}) or {})
    mass = _finite_positive(propulsion.get("spacecraft_mass_kg"))
    if mass is not None:
        return mass
    obj = object_section(cfg, object_id)
    specs = dict(getattr(obj, "specs", {}) or {}) if obj is not None else {}
    return _finite_positive(specs.get("mass_kg", specs.get("dry_mass_kg")))


def _resolve_isp_s(*, cfg: Any, object_id: str, section: Any) -> float | None:
    propulsion = dict(getattr(section, "propulsion", {}) or {})
    isp = _finite_positive(propulsion.get("isp_s"))
    if isp is not None:
        return isp
    obj = object_section(cfg, object_id)
    specs = dict(getattr(obj, "specs", {}) or {}) if obj is not None else {}
    if "isp_s" in specs or "thruster_isp_s" in specs:
        return _finite_positive(specs.get("isp_s", specs.get("thruster_isp_s")))
    preset = resolve_thruster_preset_from_specs(specs)
    return None if preset is None else _finite_positive(preset.isp_s)


def _resolve_max_thrust_n(*, cfg: Any, object_id: str, section: Any) -> float | None:
    propulsion = dict(getattr(section, "propulsion", {}) or {})
    max_thrust = _finite_positive(propulsion.get("max_thrust_n"))
    if max_thrust is not None:
        return max_thrust
    obj = object_section(cfg, object_id)
    specs = dict(getattr(obj, "specs", {}) or {}) if obj is not None else {}
    return _finite_positive(resolve_thruster_max_thrust_n_from_specs(specs))


def _resolve_target_orbit_elements(*, section: Any, fallback_elements: ClassicalOrbitalElements) -> ClassicalOrbitalElements:
    raw = dict(getattr(section, "target_orbit", {}) or {})
    if not raw:
        return fallback_elements
    coes = dict(raw.get("coes", raw) or {})
    merged = {
        "a_km": float(coes.get("a_km", coes.get("semi_major_axis_km", fallback_elements.a_km))),
        "ecc": float(coes.get("ecc", coes.get("e", fallback_elements.ecc))),
        "inc_deg": float(coes.get("inc_deg", coes.get("inclination_deg", fallback_elements.inc_deg))),
        "raan_deg": float(coes.get("raan_deg", fallback_elements.raan_deg)),
        "argp_deg": float(coes.get("argp_deg", coes.get("arg_periapsis_deg", fallback_elements.argp_deg))),
        "true_anomaly_deg": float(coes.get("true_anomaly_deg", coes.get("ta_deg", fallback_elements.true_anomaly_deg))),
    }
    r_tgt, v_tgt = coe_to_rv_eci(**merged)
    return rv_to_coe_eci(r_tgt, v_tgt)


def _state_from_elements(elements: ClassicalOrbitalElements) -> np.ndarray:
    r_eci, v_eci = coe_to_rv_eci(
        a_km=float(elements.a_km),
        ecc=float(elements.ecc),
        inc_deg=float(elements.inc_deg),
        raan_deg=float(elements.raan_deg),
        argp_deg=float(elements.argp_deg),
        true_anomaly_deg=float(elements.true_anomaly_deg),
    )
    return np.hstack((r_eci, v_eci))


def _local_shape_target(elements: ClassicalOrbitalElements, state: np.ndarray) -> np.ndarray:
    """Evaluate the reference orbit at the current radius direction projected into its plane.

    A disturbance can rotate the line of apsides. The disturbed true anomaly
    then describes a different direction in space from the reference anomaly.
    """
    coes = _elements_dict(elements)
    coes["true_anomaly_deg"] = 0.0
    periapsis, tangent = coe_to_rv_eci(**coes)
    x = float(state[:3] @ periapsis) / np.linalg.norm(periapsis)
    y = float(state[:3] @ tangent) / np.linalg.norm(tangent)
    coes["true_anomaly_deg"] = math.degrees(math.atan2(y, x))
    return np.hstack(coe_to_rv_eci(**coes))


def _intersects_earth(elements: ClassicalOrbitalElements) -> bool:
    return apogee_perigee_from_elements(elements.a_km, elements.ecc).perigee_altitude_km <= 0.0


def _recovery_departure(
    state: np.ndarray, elements: ClassicalOrbitalElements, wait_s: float,
) -> np.ndarray | None:
    # A burn before impact can still be useful. Check both the coast endpoint
    # and an intervening perigee, even if the endpoint has risen above Earth.
    if _intersects_earth(elements):
        perigee_time = _time_to_apsis_s(elements, "perigee")
        if perigee_time is not None and perigee_time <= wait_s:
            return None
    departure = _propagate_state(state, wait_s) if wait_s else state
    return departure if np.linalg.norm(departure[:3]) > EARTH_RADIUS_KM else None


def _estimate_recovery(
    *,
    section: Any,
    goal: str,
    assessment_time_s: float,
    initial_state: np.ndarray,
    final_state: np.ndarray,
    initial_elements: ClassicalOrbitalElements,
    final_elements: ClassicalOrbitalElements,
    mass_kg: float | None,
    isp_s: float | None,
) -> dict[str, Any]:
    notes: list[str] = []
    local_target = _local_shape_target(initial_elements, final_state)
    local_delta_v_m_s = float(np.linalg.norm(local_target[3:6] - final_state[3:6]) * 1000.0)
    local_position_error_km = float(np.linalg.norm(local_target[:3] - final_state[:3]))
    in_track = _inferred_intrack_impulse(initial_elements=initial_elements, final_elements=final_elements, final_state=final_state)
    if in_track is not None:
        mass_for_calc = float(mass_kg) if mass_kg is not None else 1.0
        isp_for_calc = float(isp_s) if isp_s is not None else 220.0
        calc = mission_recovery_from_intrack_impulse(
            reference_altitude_km=float(initial_elements.a_km - EARTH_RADIUS_KM),
            disturbance_delta_v_m_s=float(in_track["disturbance_delta_v_m_s"]),
            spacecraft_mass_kg=mass_for_calc,
            isp_s=isp_for_calc,
            slot_tolerance_deg=float(getattr(section, "slot_tolerance_deg", 1.0)),
            max_phasing_orbits=int(getattr(section, "max_phasing_orbits", 5000)),
        )
        if goal != "orbit_slot":
            notes.extend(calc.notes)
        notes.append("Disturbance was inferred from the simulated final orbit, not from a declared burn.")
        if mass_kg is None or isp_s is None:
            notes.append("Propellant estimate unavailable because spacecraft mass or Isp was not available.")
        if abs(float(calc.disturbance_delta_v_m_s)) <= 1e-9 or str(calc.disturbance_apsis) == "circular":
            shape_wait_s = 0.0
        else:
            shape_wait_s = _time_to_apsis_s(final_elements, str(calc.disturbance_apsis))
        if (
            (goal == "orbit_slot" and (calc.disturbed_perigee_altitude_km <= 0.0 or _intersects_earth(final_elements)))
            or (goal == "orbit_shape" and _intersects_earth(final_elements) and shape_wait_s is not None
                and _recovery_departure(final_state, final_elements, shape_wait_s) is None)
        ):
            notes.append("Earth intersection prevents the required same-apsis recovery coast.")
            return {
                "available": False,
                "method": "sim_state_inferred_intrack_impulse",
                "recovery_delta_v_m_s": None,
                "recovery_time_s": None,
                "recovery_time_basis": "unavailable",
                "propellant_kg": None,
                "propellant_fraction": None,
                "disturbance_delta_v_m_s": float(calc.disturbance_delta_v_m_s),
                "disturbance_apsis": calc.disturbance_apsis,
                "disturbed_period_s": float(calc.disturbed_period_s),
                "slot_recovery_found": False,
                "slot_recovery_time_s": None,
                "slot_recovery_wait_time_s": None,
                "best_slot_wait_time_s": None,
                "local_orbit_shape_delta_v_m_s": local_delta_v_m_s,
                "local_orbit_shape_position_error_km": local_position_error_km,
                "notes": notes,
            }
        if goal == "orbit_slot":
            slot = _slot_recovery_from_assessment(
                calc=calc,
                initial_state=initial_state,
                final_state=final_state,
                final_elements=final_elements,
                apsis_wait_s=shape_wait_s,
                assessment_time_s=assessment_time_s,
                slot_tolerance_deg=_slot_tolerances(
                    section=section, tolerances=getattr(section, "element_tolerances", {}) or {},
                )["slot_phase_deg"],
                max_phasing_orbits=int(getattr(section, "max_phasing_orbits", 5000)),
            )
            notes.extend(_slot_search_notes(slot))
            recovery_time_s = slot["slot_recovery_wait_time_s"]
            if recovery_time_s is None:
                recovery_time_s = slot["best_slot_wait_time_s"]
                notes.append("Using best slot-recovery time because no candidate met the configured tolerance.")
        else:
            slot = None
            recovery_time_s = shape_wait_s
        row = {
            "available": True,
            "method": "sim_state_inferred_intrack_impulse",
            "recovery_delta_v_m_s": float(calc.recovery_delta_v_m_s),
            "recovery_time_s": None if recovery_time_s is None else float(recovery_time_s),
            "recovery_time_basis": "from_assessment_state_to_slot" if goal == "orbit_slot" else "from_assessment_state_to_same_apsis",
            "propellant_kg": None if mass_kg is None or isp_s is None else float(calc.recovery_propellant_kg),
            "propellant_fraction": None if mass_kg is None or isp_s is None else float(calc.recovery_propellant_fraction),
            "disturbance_delta_v_m_s": float(calc.disturbance_delta_v_m_s),
            "disturbance_apsis": calc.disturbance_apsis,
            "disturbed_period_s": float(calc.disturbed_period_s),
            **(_calculator_slot_fields(calc) if slot is None else slot),
            "local_orbit_shape_delta_v_m_s": local_delta_v_m_s,
            "local_orbit_shape_position_error_km": local_position_error_km,
            "notes": notes,
        }
        return row
    if mass_kg is None or isp_s is None:
        notes.append("Propellant estimate unavailable because spacecraft mass or Isp was not available.")
    if in_track is None:
        notes.append("Final orbit was not recognized as a simple in-track impulse from an initially circular orbit.")
    propellant = _propellant_for_delta_v(delta_v_m_s=local_delta_v_m_s, mass_kg=mass_kg, isp_s=isp_s)
    return {
        "available": goal == "orbit_shape",
        "method": "local_orbit_shape_velocity_match",
        "recovery_delta_v_m_s": local_delta_v_m_s,
        "recovery_time_s": 0.0 if goal == "orbit_shape" else None,
        "recovery_time_basis": "instantaneous_local_velocity_match" if goal == "orbit_shape" else "unavailable",
        "propellant_kg": propellant[0],
        "propellant_fraction": propellant[1],
        "local_orbit_shape_delta_v_m_s": local_delta_v_m_s,
        "local_orbit_shape_position_error_km": local_position_error_km,
        "notes": notes,
    }


def _build_recovery_planner(
    *,
    section: Any,
    goal: str,
    assessment_time_s: float,
    initial_state: np.ndarray,
    final_state: np.ndarray,
    target_elements: ClassicalOrbitalElements,
    initial_elements: ClassicalOrbitalElements,
    target_reference_state: np.ndarray,
    final_elements: ClassicalOrbitalElements,
    mass_kg: float | None,
    isp_s: float | None,
    max_thrust_n: float | None,
    tolerances: dict[str, float],
    recovery_estimate: dict[str, Any],
) -> dict[str, Any]:
    planner_cfg = dict(getattr(section, "planner", {}) or {})
    if not bool(planner_cfg.get("enabled", False)):
        return {}
    max_time_s = float(planner_cfg.get("max_recovery_time_s", 86400.0) or 0.0)
    max_delta_v = planner_cfg.get("max_recovery_delta_v_m_s")
    max_delta_v_m_s = None if max_delta_v in (None, "") else float(max_delta_v)
    candidate_count = max(int(planner_cfg.get("candidate_count", 12) or 12), 1)
    sources = [
        str(source)
        for source in list(
            planner_cfg.get("sources", ["analytic_reconstitution"])
            or ["analytic_reconstitution"]
        )
    ]
    modes = [str(mode) for mode in list(planner_cfg.get("modes", []) or [])] or [
        "min_delta_v",
        "min_time",
        "constrained",
    ]
    simulate_candidates = bool(planner_cfg.get("simulate_candidates", True))
    candidates, candidate_rejections = _generate_recovery_candidates(
        section=section,
        goal=goal,
        assessment_time_s=assessment_time_s,
        initial_state=initial_state,
        final_state=final_state,
        initial_elements=initial_elements,
        target_elements=target_elements,
        target_reference_state=target_reference_state,
        final_elements=final_elements,
        mass_kg=mass_kg,
        isp_s=isp_s,
        max_thrust_n=max_thrust_n,
        tolerances=tolerances,
        recovery_estimate=recovery_estimate,
        max_time_s=max_time_s,
        max_delta_v_m_s=max_delta_v_m_s,
        candidate_count=candidate_count,
        simulate_candidates=simulate_candidates,
        planner_cfg=planner_cfg,
    )
    configured_target_orbit = bool(getattr(section, "target_orbit", {}) or {})
    preferred_source_family = "orbit_transfer" if configured_target_orbit else None
    target_transfer_enabled = configured_target_orbit and "orbit_transfer" in sources
    recommendations = {
        mode: _recommended_candidate_id(
            candidates,
            mode=mode,
            max_delta_v_m_s=max_delta_v_m_s,
            max_time_s=max_time_s,
            preferred_source_family=preferred_source_family,
        )
        for mode in modes
    }
    warnings = _candidate_rejection_warnings(candidate_rejections)
    return {
        "enabled": True,
        "sources": sources,
        "modes": modes,
        "max_recovery_time_s": max_time_s,
        "max_recovery_delta_v_m_s": max_delta_v_m_s,
        "candidate_count": len(candidates),
        "simulate_candidates": simulate_candidates,
        "recommendation_basis": (
            "configured_target_orbit_lambert"
            if target_transfer_enabled
            else "configured_target_orbit_no_transfer_source"
            if configured_target_orbit
            else "original_orbit_reconstitution"
        ),
        "analytical_baseline_candidate_ids": [
            str(candidate.get("candidate_id"))
            for candidate in candidates
            if candidate.get("source_family") == "analytic_reconstitution"
        ],
        "candidate_rejections": {
            "total": int(sum(candidate_rejections.values())),
            "by_reason": dict(candidate_rejections),
        },
        "warnings": warnings,
        "recommended": recommendations,
        "candidates": candidates,
    }


def _generate_recovery_candidates(
    *,
    section: Any,
    goal: str,
    assessment_time_s: float,
    initial_state: np.ndarray,
    final_state: np.ndarray,
    initial_elements: ClassicalOrbitalElements,
    target_elements: ClassicalOrbitalElements,
    target_reference_state: np.ndarray,
    final_elements: ClassicalOrbitalElements,
    mass_kg: float | None,
    isp_s: float | None,
    max_thrust_n: float | None,
    tolerances: dict[str, float],
    recovery_estimate: dict[str, Any],
    max_time_s: float,
    max_delta_v_m_s: float | None,
    candidate_count: int,
    simulate_candidates: bool,
    planner_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    candidates: list[dict[str, Any]] = []
    candidate_rejections: dict[str, int] = {}
    sources = set(
        str(source)
        for source in list(
            planner_cfg.get("sources", ["analytic_reconstitution"])
            or ["analytic_reconstitution"]
        )
    )
    if "analytic_reconstitution" in sources:
        analytic_start = len(candidates)

        def append_state_match(wait_s: float) -> None:
            disturbed_state = _recovery_departure(final_state, final_elements, wait_s)
            if disturbed_state is None:
                reason = "earth_intersection_before_burn"
                candidate_rejections[reason] = candidate_rejections.get(reason, 0) + 1
                return
            try:
                candidate = _candidate_from_state_match(
                    candidate_id=f"candidate_{len(candidates) + 1:03d}",
                    source="sampled_coast_local_velocity_match" if wait_s else "immediate_local_velocity_match",
                    description=(
                        "Coast, then burn to restore the initial orbit shape at the recovery position."
                        if wait_s else "Immediate burn that restores the initial orbit shape at the assessment position."
                    ),
                    recovery_time_s=wait_s,
                    initial_elements=initial_elements,
                    disturbed_state=disturbed_state,
                    mass_kg=mass_kg,
                    isp_s=isp_s,
                    max_thrust_n=max_thrust_n,
                    tolerances=tolerances,
                    max_delta_v_m_s=max_delta_v_m_s,
                    max_time_s=max_time_s,
                    simulate_candidates=simulate_candidates,
                )
            except _UnsupportedOrbitTransferCandidate:
                reason = "unsupported_local_recovery_orbit"
                candidate_rejections[reason] = candidate_rejections.get(reason, 0) + 1
            else:
                candidates.append(candidate)

        if goal == "orbit_shape":
            append_state_match(0.0)

        in_track = _inferred_intrack_impulse(
            initial_elements=initial_elements,
            final_elements=final_elements,
            final_state=final_state,
        )
        if in_track is not None and not recovery_estimate["available"]:
            candidate_rejections["earth_intersection_before_burn"] = 1
        elif in_track is not None:
            candidates.extend(
                _intrack_recovery_candidates(
                    section=section,
                    goal=goal,
                    assessment_time_s=assessment_time_s,
                    initial_state=initial_state,
                    final_state=final_state,
                    initial_elements=initial_elements,
                    final_elements=final_elements,
                    mass_kg=mass_kg,
                    isp_s=isp_s,
                    max_thrust_n=max_thrust_n,
                    in_track=in_track,
                    tolerances=tolerances,
                    max_delta_v_m_s=max_delta_v_m_s,
                    max_time_s=max_time_s,
                    simulate_candidates=simulate_candidates,
                    start_index=len(candidates) + 1,
                )
            )

        sample_count = max(candidate_count - len(candidates) - sum(candidate_rejections.values()), 0)
        if goal == "orbit_shape" and sample_count > 0 and max_time_s > 0.0:
            sample_times = np.linspace(0.0, max_time_s, sample_count + 2, dtype=float)[1:-1]
            for dt_s in sample_times:
                append_state_match(float(dt_s))
        for candidate in candidates[analytic_start:]:
            candidate["source_family"] = "analytic_reconstitution"
            candidate["target_basis"] = "initial_orbit"
            candidate.setdefault("notes", []).append(
                "This candidate is an Original-Orbit Recovery Estimate baseline, not a configured target-orbit transfer."
            )

    orbit_transfer_cfg = dict(planner_cfg.get("orbit_transfer", {}) or {})
    if bool(orbit_transfer_cfg.get("enabled", False)) or "orbit_transfer" in sources:
        transfer_candidates, transfer_rejections = _orbit_transfer_lambert_candidates(
            section=section,
            goal=goal,
            assessment_time_s=assessment_time_s,
            initial_state=initial_state,
            final_state=final_state,
            final_elements=final_elements,
            target_elements=target_elements,
            target_reference_state=target_reference_state,
            mass_kg=mass_kg,
            isp_s=isp_s,
            max_thrust_n=max_thrust_n,
            tolerances=tolerances,
            max_delta_v_m_s=max_delta_v_m_s,
            max_time_s=max_time_s,
            simulate_candidates=simulate_candidates,
            planner_cfg=orbit_transfer_cfg,
            target_basis=(
                "configured_target_orbit"
                if bool(getattr(section, "target_orbit", {}) or {})
                else "initial_orbit"
            ),
            start_index=len(candidates) + 1,
        )
        candidates.extend(transfer_candidates)
        for reason, count in transfer_rejections.items():
            candidate_rejections[reason] = candidate_rejections.get(reason, 0) + count

    unique: dict[tuple[str, float], dict[str, Any]] = {}
    for candidate in candidates:
        phase = float(candidate.get("target_phase_deg", 0.0) or 0.0)
        branch = 1.0 if bool(candidate.get("lambert_short_way", True)) else -1.0
        key = (
            str(candidate.get("source", "")),
            round(float(candidate.get("departure_wait_s", 0.0) or 0.0), 6),
            round(float(candidate.get("time_of_flight_s", candidate.get("planned_time_s", 0.0)) or 0.0), 6),
            round(phase, 6),
            branch,
        )
        existing = unique.get(key)
        if existing is None or float(candidate.get("planned_delta_v_m_s", math.inf)) < float(
            existing.get("planned_delta_v_m_s", math.inf)
        ):
            unique[key] = candidate
    ranked = sorted(
        unique.values(),
        key=lambda item: (
            # Apply the same eligibility rule before truncating the candidate list.
            not _recommendable(item),
            not bool(item.get("feasible", False)),
            float(item.get("planned_delta_v_m_s", math.inf)),
            float(item.get("planned_time_s", math.inf)),
        ),
    )
    candidate_families = {str(item.get("source_family") or "") for item in ranked}
    if {"analytic_reconstitution", "orbit_transfer"}.issubset(candidate_families):
        if candidate_count > 1 or getattr(section, "target_orbit", None):
            ranked = _retain_transfer_with_analytical_baseline(ranked, candidate_count)
        else:
            # One slot and a shared target. Honor a single requested objective
            # before truncation. Multiple objectives keep the default ranking.
            modes = set(planner_cfg.get("modes") or ())
            if len(modes) == 1:
                selected = _recommended_candidate(
                    ranked, mode=next(iter(modes)), max_delta_v_m_s=max_delta_v_m_s, max_time_s=max_time_s,
                )
                if selected is not None:
                    ranked = [selected]
    return (
        [
            {**candidate, "candidate_id": f"candidate_{idx:03d}"}
            for idx, candidate in enumerate(ranked[:candidate_count], start=1)
        ],
        candidate_rejections,
    )


def _orbit_transfer_lambert_candidates(
    *,
    section: Any,
    goal: str,
    assessment_time_s: float,
    initial_state: np.ndarray,
    final_state: np.ndarray,
    final_elements: ClassicalOrbitalElements,
    target_elements: ClassicalOrbitalElements,
    target_reference_state: np.ndarray,
    mass_kg: float | None,
    isp_s: float | None,
    max_thrust_n: float | None,
    tolerances: dict[str, float],
    max_delta_v_m_s: float | None,
    max_time_s: float,
    simulate_candidates: bool,
    planner_cfg: dict[str, Any],
    target_basis: str,
    start_index: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if max_time_s <= 0.0:
        return [], {}
    departure_samples = max(int(planner_cfg.get("departure_samples", 9) or 9), 1)
    tof_samples = max(int(planner_cfg.get("time_of_flight_samples", 12) or 12), 1)
    anomaly_samples = max(int(planner_cfg.get("target_anomaly_samples", 24) or 24), 1)
    impulse_epsilon_m_s = max(float(planner_cfg.get("impulse_epsilon_m_s", 1.0e-2) or 0.0), 0.0)
    min_tof = max(float(planner_cfg.get("min_time_of_flight_s", 60.0) or 60.0), 1.0e-6)
    max_tof_cfg = planner_cfg.get("max_time_of_flight_s")
    max_tof = max_time_s if max_tof_cfg in (None, "") else min(float(max_tof_cfg), max_time_s)
    if max_tof < min_tof:
        return [], {}
    branches: list[bool] = []
    if bool(planner_cfg.get("short_way", True)):
        branches.append(True)
    if bool(planner_cfg.get("long_way", False)):
        branches.append(False)
    if not branches:
        branches.append(True)

    departure_times = _sample_transfer_axis(0.0, max(0.0, max_time_s - min_tof), departure_samples)
    candidates: list[dict[str, Any]] = []
    solver_rejections = 0
    unsupported_orbit_rejections = 0
    departure_rejections = 0
    for departure_wait_s in departure_times:
        remaining = max_time_s - float(departure_wait_s)
        if remaining < min_tof:
            continue
        tof_values = _sample_transfer_axis(min_tof, min(max_tof, remaining), tof_samples)
        departure_state = _recovery_departure(final_state, final_elements, float(departure_wait_s))
        if departure_state is None:
            departure_rejections += len(tof_values) * len(branches) * (anomaly_samples if goal == "orbit_shape" else 1)
            continue
        for tof_s in tof_values:
            total_time_s = float(departure_wait_s + tof_s)
            target_states = _orbit_transfer_target_states(
                goal=goal,
                target_reference_state=target_reference_state,
                target_elements=target_elements,
                assessment_time_s=assessment_time_s,
                total_time_s=total_time_s,
                anomaly_samples=anomaly_samples,
            )
            for target_phase_deg, target_state in target_states:
                for short_way in branches:
                    try:
                        solution = solve_lambert_universal_variable(
                            departure_state[:3],
                            target_state[:3],
                            float(tof_s),
                            short_way=short_way,
                            revolutions=0,
                        )
                    except ValueError:
                        solver_rejections += 1
                        continue
                    burn1_km_s = solution.v1_km_s - departure_state[3:6]
                    burn2_km_s = target_state[3:6] - solution.v2_km_s
                    burn1_m_s = float(np.linalg.norm(burn1_km_s) * 1000.0)
                    burn2_m_s = float(np.linalg.norm(burn2_km_s) * 1000.0)
                    total_delta_v_m_s = burn1_m_s + burn2_m_s
                    try:
                        candidate = _orbit_transfer_candidate_row(
                            candidate_id=f"candidate_{start_index + len(candidates):03d}",
                            goal=goal,
                            total_delta_v_m_s=total_delta_v_m_s,
                            departure_wait_s=float(departure_wait_s),
                            time_of_flight_s=float(tof_s),
                            total_time_s=total_time_s,
                            target_phase_deg=target_phase_deg,
                            departure_state=departure_state,
                            target_state=target_state,
                            burn1_km_s=burn1_km_s,
                            burn2_km_s=burn2_km_s,
                            burn1_m_s=burn1_m_s,
                            burn2_m_s=burn2_m_s,
                            solution=solution,
                            mass_kg=mass_kg,
                            isp_s=isp_s,
                            max_thrust_n=max_thrust_n,
                            tolerances=_slot_tolerances(section=section, tolerances=tolerances)
                            if goal == "orbit_slot"
                            else tolerances,
                            max_delta_v_m_s=max_delta_v_m_s,
                            max_time_s=max_time_s,
                            simulate_candidates=simulate_candidates,
                            target_elements=target_elements,
                            target_basis=target_basis,
                            impulse_epsilon_m_s=impulse_epsilon_m_s,
                        )
                    except _UnsupportedOrbitTransferCandidate:
                        unsupported_orbit_rejections += 1
                        continue
                    candidates.append(candidate)

    if bool(planner_cfg.get("keep_per_time_best", True)):
        candidates = _best_orbit_transfer_candidates_per_time(candidates)
    if solver_rejections or unsupported_orbit_rejections:
        for candidate in candidates:
            notes = list(candidate.get("notes", []) or [])
            if solver_rejections:
                notes.append(
                    "Orbit Transfer Planner skipped "
                    f"{solver_rejections} non-converged or singular Lambert grid points."
                )
            if unsupported_orbit_rejections:
                notes.append(
                    "Orbit Transfer Planner rejected "
                    f"{unsupported_orbit_rejections} candidate grid points whose simulated post-transfer "
                    "states were not supported elliptical Earth-centered orbits."
                )
            candidate["notes"] = notes
    rejection_counts = {
        reason: count
        for reason, count in (
            ("earth_intersection_before_burn", departure_rejections),
            ("lambert_solver", solver_rejections),
            ("unsupported_post_transfer_orbit", unsupported_orbit_rejections),
        )
        if count
    }
    return candidates, rejection_counts


def _lambert_arc_intersects_earth(departure: np.ndarray, arrival: np.ndarray) -> bool:
    """Screen the flown zero-revolution arc, including unbound Lambert conics."""
    from sim.orbital_calculator import rv_to_robust_elements

    if min(np.linalg.norm(departure[:3]), np.linalg.norm(arrival[:3])) <= EARTH_RADIUS_KM:
        return True
    try:
        orbit = rv_to_robust_elements(*departure)
    except ValueError as exc:
        raise _UnsupportedOrbitTransferCandidate("Unsupported Lambert transfer orbit.") from exc
    if orbit.perigee_altitude_km > 0.0:
        return False
    # A sub-surface perigee outside the traversed angle is harmless.
    sweep_deg = _position_angle_error_deg(departure, arrival) % 360.0
    return orbit.true_anomaly_deg is None or orbit.true_anomaly_deg + sweep_deg >= 360.0


def _orbit_transfer_candidate_row(
    *,
    candidate_id: str,
    goal: str,
    total_delta_v_m_s: float,
    departure_wait_s: float,
    time_of_flight_s: float,
    total_time_s: float,
    target_phase_deg: float | None,
    departure_state: np.ndarray,
    target_state: np.ndarray,
    burn1_km_s: np.ndarray,
    burn2_km_s: np.ndarray,
    burn1_m_s: float,
    burn2_m_s: float,
    solution: Any,
    mass_kg: float | None,
    isp_s: float | None,
    max_thrust_n: float | None,
    tolerances: dict[str, float],
    max_delta_v_m_s: float | None,
    max_time_s: float,
    simulate_candidates: bool,
    target_elements: ClassicalOrbitalElements,
    target_basis: str,
    impulse_epsilon_m_s: float,
) -> dict[str, Any]:
    propellant = _propellant_for_delta_v(delta_v_m_s=total_delta_v_m_s, mass_kg=mass_kg, isp_s=isp_s)
    feasible = bool(solution.converged and _candidate_feasible(total_delta_v_m_s, total_time_s, max_delta_v_m_s, max_time_s))
    expected_final_elements: dict[str, float] = {}
    expected_element_errors: dict[str, float] = {}
    within_tolerances = None
    position_residual_km = None
    velocity_residual_m_s = None
    simulated_delta_v = None
    simulated_recovery_time = None
    post_burn1 = np.hstack((departure_state[:3], departure_state[3:6] + burn1_km_s))
    intersects_earth = _lambert_arc_intersects_earth(post_burn1, target_state)
    # The transfer can clear Earth yet arrive at a high point of an
    # Earth-intersecting orbit. Screen the target even without replay.
    destination_intersects_earth = _intersects_earth(target_elements)
    if intersects_earth or destination_intersects_earth:
        feasible = False
    if simulate_candidates:
        try:
            transfer_arrival = _propagate_state(post_burn1, time_of_flight_s, lambert_replay=True)
        except ValueError as exc:
            raise _UnsupportedOrbitTransferCandidate("Could not propagate the Lambert transfer arc.") from exc
        recovered_state = np.hstack((transfer_arrival[:3], transfer_arrival[3:6] + burn2_km_s))
        position_residual_km = float(np.linalg.norm(recovered_state[:3] - target_state[:3]))
        velocity_residual_m_s = float(np.linalg.norm(recovered_state[3:6] - target_state[3:6]) * 1000.0)
        simulated_delta_v = float(burn1_m_s + burn2_m_s)
        simulated_recovery_time = float(total_time_s)
        try:
            recovered_elements = rv_to_coe_eci(recovered_state[:3], recovered_state[3:6])
        except ValueError as exc:
            raise _UnsupportedOrbitTransferCandidate(
                "Simulated post-transfer state is outside the supported elliptical Earth-centered orbit domain."
            ) from exc
        if _intersects_earth(recovered_elements):
            destination_intersects_earth = True
            feasible = False
        reference_elements = (
            rv_to_coe_eci(target_state[:3], target_state[3:6]) if goal == "orbit_slot" else target_elements
        )
        expected_element_errors = _element_errors(reference_elements, recovered_elements, target_state, recovered_state)
        if goal == "orbit_slot" or "slot_phase_deg" in tolerances:
            expected_element_errors["slot_phase_deg"] = _position_angle_error_deg(target_state, recovered_state)
        expected_final_elements = _elements_dict(recovered_elements)
        within_tolerances = _within_tolerances(expected_element_errors, tolerances)
    verified = bool(simulate_candidates and feasible and within_tolerances is not False)
    if position_residual_km is not None and position_residual_km > 1.0e-2:
        verified = False
    transfer_type = _orbit_transfer_type(
        burn1_m_s=burn1_m_s,
        burn2_m_s=burn2_m_s,
        impulse_epsilon_m_s=impulse_epsilon_m_s,
    )
    burn_sequence = _orbit_transfer_burn_sequence(
        departure_wait_s=departure_wait_s,
        total_time_s=total_time_s,
        burn1_km_s=burn1_km_s,
        burn2_km_s=burn2_km_s,
        burn1_m_s=burn1_m_s,
        burn2_m_s=burn2_m_s,
        mass_kg=mass_kg,
        max_thrust_n=max_thrust_n,
        impulse_epsilon_m_s=impulse_epsilon_m_s,
    )
    collapsed = 2 - len(burn_sequence)
    notes = [
        "Candidate is an Orbit Transfer Planner two-body Lambert solution.",
        "Minimum delta-v claims apply only to the configured sampled search grid.",
        "Verified field reflects deterministic two-body propagation of the planned impulses.",
    ]
    if intersects_earth:
        notes.append("The Lambert transfer arc intersects Earth before arrival.")
    if destination_intersects_earth:
        notes.append("The post-transfer recovery orbit intersects Earth.")
    if collapsed:
        notes.append(
            f"Collapsed {collapsed} Lambert impulse(s) at or below "
            f"{float(impulse_epsilon_m_s):.6g} m/s for reporting."
        )
    return {
        "candidate_id": candidate_id,
        "source": "orbit_transfer_lambert",
        "source_family": "orbit_transfer",
        "target_basis": str(target_basis),
        "description": "Orbit Transfer Planner Lambert transfer over a sampled departure and arrival time.",
        "goal": goal,
        "planned_delta_v_m_s": float(total_delta_v_m_s),
        "simulated_delta_v_m_s": simulated_delta_v,
        "planned_time_s": float(total_time_s),
        "simulated_recovery_time_s": simulated_recovery_time,
        "propellant_kg": propellant[0],
        "propellant_fraction": propellant[1],
        "feasible": feasible,
        "verified": verified,
        "within_tolerances": within_tolerances,
        "score": _candidate_score(total_delta_v_m_s, total_time_s, max_delta_v_m_s, max_time_s),
        "expected_final_elements": expected_final_elements,
        "expected_element_errors": expected_element_errors,
        "transfer_type": transfer_type,
        "departure_wait_s": float(departure_wait_s),
        "time_of_flight_s": float(time_of_flight_s),
        "arrival_time_s": float(total_time_s),
        "target_phase_deg": None if target_phase_deg is None else float(target_phase_deg),
        "lambert_short_way": bool(solution.short_way),
        "lambert_revolutions": int(solution.revolutions),
        "solver_iterations": int(solution.iterations),
        "solver_residual_s": float(solution.residual_s),
        "position_residual_km": position_residual_km,
        "velocity_residual_m_s": velocity_residual_m_s,
        "burn_sequence": burn_sequence,
        "notes": notes,
    }


def _candidate_rejection_warnings(candidate_rejections: dict[str, int]) -> list[str]:
    warnings: list[str] = []
    impact_rejections = candidate_rejections.get("earth_intersection_before_burn", 0)
    if impact_rejections:
        warnings.append(f"Skipped {impact_rejections} recovery coasts reaching Earth before the burn.")
    local_rejections = candidate_rejections.get("unsupported_local_recovery_orbit", 0)
    if local_rejections:
        warnings.append(
            f"Skipped {local_rejections} local velocity matches outside the supported elliptical orbit domain."
        )
    solver_rejections = int(candidate_rejections.get("lambert_solver", 0) or 0)
    if solver_rejections:
        warnings.append(
            "Orbit Transfer Planner skipped "
            f"{solver_rejections} non-converged or singular Lambert grid points and continued."
        )
    unsupported_rejections = int(candidate_rejections.get("unsupported_post_transfer_orbit", 0) or 0)
    if unsupported_rejections:
        warnings.append(
            "Orbit Transfer Planner rejected "
            f"{unsupported_rejections} candidate grid points outside the supported elliptical "
            "Earth-centered orbit domain and continued without aborting the planner."
        )
    return warnings


def _orbit_transfer_type(
    *,
    burn1_m_s: float,
    burn2_m_s: float,
    impulse_epsilon_m_s: float,
) -> str:
    departure_active = float(burn1_m_s) > float(impulse_epsilon_m_s)
    arrival_active = float(burn2_m_s) > float(impulse_epsilon_m_s)
    if departure_active and arrival_active:
        return "two_impulse_lambert"
    if departure_active:
        return "one_impulse_departure"
    if arrival_active:
        return "one_impulse_arrival"
    return "zero_impulse"


def _orbit_transfer_burn_sequence(
    *,
    departure_wait_s: float,
    total_time_s: float,
    burn1_km_s: np.ndarray,
    burn2_km_s: np.ndarray,
    burn1_m_s: float,
    burn2_m_s: float,
    mass_kg: float | None,
    max_thrust_n: float | None,
    impulse_epsilon_m_s: float,
) -> list[dict[str, Any]]:
    sequence: list[dict[str, Any]] = []
    for start_time_s, axis, delta_v_km_s, delta_v_m_s in (
        (float(departure_wait_s), "lambert_departure", burn1_km_s, float(burn1_m_s)),
        (float(total_time_s), "lambert_arrival_match", burn2_km_s, float(burn2_m_s)),
    ):
        if delta_v_m_s <= float(impulse_epsilon_m_s):
            continue
        sequence.append(
            {
                "burn_index": len(sequence),
                "start_time_s": float(start_time_s),
                "duration_s": _burn_duration_s(delta_v_m_s=delta_v_m_s, mass_kg=mass_kg, max_thrust_n=max_thrust_n),
                "frame": "eci",
                "axis": axis,
                "delta_v_m_s": float(delta_v_m_s),
                "delta_v_eci_m_s": [float(x) for x in np.asarray(delta_v_km_s, dtype=float) * 1000.0],
            }
        )
    return sequence


def _orbit_transfer_target_states(
    *,
    goal: str,
    target_reference_state: np.ndarray,
    target_elements: ClassicalOrbitalElements,
    assessment_time_s: float,
    total_time_s: float,
    anomaly_samples: int,
) -> list[tuple[float | None, np.ndarray]]:
    if goal == "orbit_slot":
        state = _propagate_state(target_reference_state, float(assessment_time_s + total_time_s))
        return [(None, state)]
    if int(anomaly_samples) == 1:
        anomalies = [float(target_elements.true_anomaly_deg)]
    else:
        anomalies = [float(x) for x in np.linspace(0.0, 360.0, int(anomaly_samples), endpoint=False)]
    out: list[tuple[float | None, np.ndarray]] = []
    for anomaly_deg in anomalies:
        r_tgt, v_tgt = coe_to_rv_eci(
            a_km=float(target_elements.a_km),
            ecc=float(target_elements.ecc),
            inc_deg=float(target_elements.inc_deg),
            raan_deg=float(target_elements.raan_deg),
            argp_deg=float(target_elements.argp_deg),
            true_anomaly_deg=float(anomaly_deg),
        )
        out.append((float(anomaly_deg), np.hstack((r_tgt, v_tgt))))
    return out


def _sample_transfer_axis(start: float, stop: float, count: int) -> np.ndarray:
    if int(count) <= 1 or abs(float(stop) - float(start)) <= 1.0e-12:
        return np.array([float(start)], dtype=float)
    return np.linspace(float(start), float(stop), int(count), dtype=float)


def _best_orbit_transfer_candidates_per_time(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def rank(candidate: dict[str, Any]) -> tuple[bool, bool, float]:
        return (
            not candidate["feasible"],
            not candidate["verified"],
            float(candidate["planned_delta_v_m_s"]),
        )

    best: dict[tuple[float, bool], dict[str, Any]] = {}
    for candidate in candidates:
        key = (
            round(float(candidate.get("planned_time_s", 0.0) or 0.0), 6),
            bool(candidate.get("lambert_short_way", True)),
        )
        existing = best.get(key)
        if existing is None or rank(candidate) < rank(existing):
            best[key] = candidate
    return list(best.values())


def _retain_transfer_with_analytical_baseline(
    ranked: list[dict[str, Any]],
    candidate_count: int,
) -> list[dict[str, Any]]:
    """Prefer configured-target transfers while retaining one original-orbit baseline."""

    limit = max(int(candidate_count), 1)
    transfers = [item for item in ranked if item.get("source_family") == "orbit_transfer"]
    baselines = [item for item in ranked if item.get("source_family") == "analytic_reconstitution"]
    if not transfers:
        return ranked[:limit]
    selected = list(transfers[:limit])
    if limit > 1 and baselines:
        selected = [*transfers[: limit - 1], baselines[0]]
    selected_ids = {id(item) for item in selected}
    for item in ranked:
        if len(selected) >= limit:
            break
        if id(item) not in selected_ids:
            selected.append(item)
            selected_ids.add(id(item))
    rank_by_id = {id(item): idx for idx, item in enumerate(ranked)}
    return sorted(selected, key=lambda item: rank_by_id[id(item)])


def _candidate_from_state_match(
    *,
    candidate_id: str,
    source: str,
    description: str,
    recovery_time_s: float,
    initial_elements: ClassicalOrbitalElements,
    disturbed_state: np.ndarray,
    mass_kg: float | None,
    isp_s: float | None,
    max_thrust_n: float | None,
    tolerances: dict[str, float],
    max_delta_v_m_s: float | None,
    max_time_s: float,
    simulate_candidates: bool,
) -> dict[str, Any]:
    target_state = _local_shape_target(initial_elements, disturbed_state)
    delta_v_eci_km_s = target_state[3:6] - disturbed_state[3:6]
    delta_v_m_s = float(np.linalg.norm(delta_v_eci_km_s) * 1000.0)
    recovered_state = np.hstack((disturbed_state[:3], disturbed_state[3:6] + delta_v_eci_km_s))
    try:
        recovered_elements = rv_to_coe_eci(recovered_state[:3], recovered_state[3:6])
    except ValueError as exc:
        raise _UnsupportedOrbitTransferCandidate("Unsupported local velocity match.") from exc
    if _intersects_earth(recovered_elements):
        raise _UnsupportedOrbitTransferCandidate("Local velocity match leaves an Earth-intersecting orbit.")
    errors = _element_errors(initial_elements, recovered_elements, target_state, recovered_state)
    if "slot_phase_deg" in tolerances:
        errors["slot_phase_deg"] = _position_angle_error_deg(target_state, recovered_state)
    within_tolerances = _within_tolerances(errors, tolerances)
    propellant = _propellant_for_delta_v(delta_v_m_s=delta_v_m_s, mass_kg=mass_kg, isp_s=isp_s)
    feasible = _candidate_feasible(delta_v_m_s, recovery_time_s, max_delta_v_m_s, max_time_s)
    verified = bool(simulate_candidates and feasible and within_tolerances is not False)
    return {
        "candidate_id": candidate_id,
        "source": source,
        "description": description,
        "goal": "orbit_shape",
        "planned_delta_v_m_s": delta_v_m_s,
        "simulated_delta_v_m_s": delta_v_m_s if simulate_candidates else None,
        "planned_time_s": float(recovery_time_s),
        "simulated_recovery_time_s": float(recovery_time_s) if simulate_candidates else None,
        "propellant_kg": propellant[0],
        "propellant_fraction": propellant[1],
        "feasible": feasible,
        "verified": verified,
        "within_tolerances": within_tolerances,
        "score": _candidate_score(delta_v_m_s, recovery_time_s, max_delta_v_m_s, max_time_s),
        "expected_final_elements": _elements_dict(recovered_elements),
        "expected_element_errors": errors,
        "burn_sequence": [
            {
                "burn_index": 0,
                "start_time_s": float(recovery_time_s),
                "duration_s": _burn_duration_s(delta_v_m_s=delta_v_m_s, mass_kg=mass_kg, max_thrust_n=max_thrust_n),
                "frame": "eci",
                "axis": "velocity_match",
                "delta_v_m_s": delta_v_m_s,
                "delta_v_eci_m_s": [float(x) for x in delta_v_eci_km_s * 1000.0],
            }
        ],
        "notes": [
            "Candidate uses a two-body local velocity match against the initial orbit shape.",
            "Verified field reflects analytic post-burn element comparison, not a separate closed-loop controller run.",
        ],
    }


def _intrack_recovery_candidates(
    *,
    section: Any,
    goal: str,
    assessment_time_s: float,
    initial_state: np.ndarray,
    final_state: np.ndarray,
    initial_elements: ClassicalOrbitalElements,
    final_elements: ClassicalOrbitalElements,
    mass_kg: float | None,
    isp_s: float | None,
    max_thrust_n: float | None,
    in_track: dict[str, float],
    tolerances: dict[str, float],
    max_delta_v_m_s: float | None,
    max_time_s: float,
    simulate_candidates: bool,
    start_index: int,
) -> list[dict[str, Any]]:
    mass_for_calc = float(mass_kg) if mass_kg is not None else 1.0
    isp_for_calc = float(isp_s) if isp_s is not None else 220.0
    calc = mission_recovery_from_intrack_impulse(
        reference_altitude_km=float(initial_elements.a_km - EARTH_RADIUS_KM),
        disturbance_delta_v_m_s=float(in_track["disturbance_delta_v_m_s"]),
        spacecraft_mass_kg=mass_for_calc,
        isp_s=isp_for_calc,
        slot_tolerance_deg=float(getattr(section, "slot_tolerance_deg", 1.0)),
        max_phasing_orbits=int(getattr(section, "max_phasing_orbits", 5000)),
    )
    rows: list[dict[str, Any]] = []
    shape_time = 0.0
    if abs(float(calc.disturbance_delta_v_m_s)) > 1e-9 and str(calc.disturbance_apsis) != "circular":
        shape_time = float(_time_to_apsis_s(final_elements, str(calc.disturbance_apsis)) or 0.0)
    signed_recovery_delta_v_m_s = -float(in_track["disturbance_delta_v_m_s"])
    if goal == "orbit_shape":
        rows.append(
            _simple_impulse_candidate(
                candidate_id=f"candidate_{start_index:03d}",
                source="same_apsis_shape_recovery",
                description="Wait to the disturbed apsis, then apply the equal-and-opposite in-track recovery burn.",
                goal="orbit_shape",
                signed_delta_v_m_s=signed_recovery_delta_v_m_s,
                recovery_time_s=shape_time,
                assessment_time_s=assessment_time_s,
                initial_state=initial_state,
                final_state=final_state,
                initial_elements=initial_elements,
                mass_kg=mass_kg,
                isp_s=isp_s,
                max_thrust_n=max_thrust_n,
                tolerances=tolerances,
                max_delta_v_m_s=max_delta_v_m_s,
                max_time_s=max_time_s,
                simulate_candidates=simulate_candidates,
                notes=list(calc.notes) + ["Candidate is valid for simple inferred in-track disturbances."],
            )
        )
    if goal == "orbit_slot":
        slot_tolerances = _slot_tolerances(section=section, tolerances=tolerances)
        slot = _slot_recovery_from_assessment(
            calc=calc,
            initial_state=initial_state,
            final_state=final_state,
            final_elements=final_elements,
            apsis_wait_s=shape_time,
            assessment_time_s=assessment_time_s,
            slot_tolerance_deg=slot_tolerances["slot_phase_deg"],
            max_phasing_orbits=int(getattr(section, "max_phasing_orbits", 5000)),
        )
        slot_time = slot["slot_recovery_wait_time_s"]
        if slot_time is None:
            slot_time = slot["best_slot_wait_time_s"]
        rows.append(
            _simple_impulse_candidate(
                candidate_id=f"candidate_{start_index + 1:03d}",
                source="slot_phasing_recovery",
                description="Use same-apsis phasing opportunity to recover the original orbit slot.",
                goal="orbit_slot",
                signed_delta_v_m_s=signed_recovery_delta_v_m_s,
                recovery_time_s=float(slot_time),
                assessment_time_s=assessment_time_s,
                initial_state=initial_state,
                final_state=final_state,
                initial_elements=initial_elements,
                mass_kg=mass_kg,
                isp_s=isp_s,
                max_thrust_n=max_thrust_n,
                tolerances=slot_tolerances,
                max_delta_v_m_s=max_delta_v_m_s,
                max_time_s=max_time_s,
                simulate_candidates=simulate_candidates,
                notes=_slot_search_notes(slot),
                extra=slot,
            )
        )
    return rows


def _simple_impulse_candidate(
    *,
    candidate_id: str,
    source: str,
    description: str,
    goal: str,
    signed_delta_v_m_s: float,
    recovery_time_s: float,
    assessment_time_s: float,
    initial_state: np.ndarray,
    final_state: np.ndarray,
    initial_elements: ClassicalOrbitalElements,
    mass_kg: float | None,
    isp_s: float | None,
    max_thrust_n: float | None,
    tolerances: dict[str, float],
    max_delta_v_m_s: float | None,
    max_time_s: float,
    simulate_candidates: bool,
    notes: list[str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    delta_v_m_s = abs(float(signed_delta_v_m_s))
    propellant = _propellant_for_delta_v(delta_v_m_s=delta_v_m_s, mass_kg=mass_kg, isp_s=isp_s)
    feasible = _candidate_feasible(delta_v_m_s, recovery_time_s, max_delta_v_m_s, max_time_s)
    expected_final_elements: dict[str, float] = {}
    expected_element_errors: dict[str, float] = {}
    within_tolerances = None
    delta_v_eci_m_s: list[float] | None = None
    if simulate_candidates:
        burn_state = _propagate_state(final_state, recovery_time_s)
        intrack = _intrack_unit(burn_state)
        delta_v_eci_km_s = intrack * (float(signed_delta_v_m_s) / 1000.0)
        delta_v_eci_m_s = [float(x) for x in delta_v_eci_km_s * 1000.0]
        recovered_state = np.hstack((burn_state[:3], burn_state[3:6] + delta_v_eci_km_s))
        recovered_elements = rv_to_coe_eci(recovered_state[:3], recovered_state[3:6])
        if goal == "orbit_slot":
            reference_state = _propagate_state(initial_state, assessment_time_s + recovery_time_s)
            reference_elements = rv_to_coe_eci(reference_state[:3], reference_state[3:6])
            expected_element_errors = _element_errors(reference_elements, recovered_elements, reference_state, recovered_state)
            expected_element_errors["slot_phase_deg"] = _position_angle_error_deg(reference_state, recovered_state)
        else:
            target_state = _local_shape_target(initial_elements, recovered_state)
            expected_element_errors = _element_errors(initial_elements, recovered_elements, target_state, recovered_state)
            if "slot_phase_deg" in tolerances:
                expected_element_errors["slot_phase_deg"] = _position_angle_error_deg(target_state, recovered_state)
        expected_final_elements = _elements_dict(recovered_elements)
        within_tolerances = _within_tolerances(expected_element_errors, tolerances)
    elif goal == "orbit_slot" and extra and extra.get("slot_recovery_found") is False:
        # A known phase miss rules out the estimate. A hit alone cannot
        # establish all element tolerances without replay.
        within_tolerances = False
    row = {
        "candidate_id": candidate_id,
        "source": source,
        "description": description,
        "goal": goal,
        "planned_delta_v_m_s": float(delta_v_m_s),
        "simulated_delta_v_m_s": float(delta_v_m_s) if simulate_candidates else None,
        "planned_time_s": float(recovery_time_s),
        "simulated_recovery_time_s": float(recovery_time_s) if simulate_candidates else None,
        "propellant_kg": propellant[0],
        "propellant_fraction": propellant[1],
        "feasible": feasible,
        "verified": bool(simulate_candidates and feasible and within_tolerances is not False),
        "within_tolerances": within_tolerances,
        "score": _candidate_score(delta_v_m_s, recovery_time_s, max_delta_v_m_s, max_time_s),
        "expected_final_elements": expected_final_elements,
        "expected_element_errors": expected_element_errors,
        "burn_sequence": [
            {
                "burn_index": 0,
                "start_time_s": float(recovery_time_s),
                "duration_s": _burn_duration_s(delta_v_m_s=delta_v_m_s, mass_kg=mass_kg, max_thrust_n=max_thrust_n),
                "frame": "ric",
                "axis": "+I" if float(signed_delta_v_m_s) >= 0.0 else "-I",
                "delta_v_m_s": delta_v_m_s,
                "delta_v_eci_m_s": delta_v_eci_m_s,
            }
        ],
        "notes": notes,
    }
    if extra:
        row.update(dict(extra))
    return row


def _candidate_feasible(
    delta_v_m_s: float,
    recovery_time_s: float,
    max_delta_v_m_s: float | None,
    max_time_s: float,
) -> bool:
    if max_delta_v_m_s is not None and delta_v_m_s > max_delta_v_m_s:
        return False
    if recovery_time_s > max_time_s:
        return False
    return True


def _candidate_score(delta_v_m_s: float, recovery_time_s: float, max_delta_v_m_s: float | None, max_time_s: float) -> float:
    dv_den = max(float(max_delta_v_m_s) if max_delta_v_m_s is not None else max(delta_v_m_s, 1.0), 1.0)
    t_den = max(float(max_time_s), 1.0)
    return float((delta_v_m_s / dv_den) + (recovery_time_s / t_den))


def _recommendable(candidate: dict[str, Any]) -> bool:
    # An unsimulated estimate may lack evidence, but a known tolerance
    # violation still rules it out. Replayed candidates require verification.
    return bool(
        candidate.get("feasible")
        and candidate.get("within_tolerances") is not False
        and (candidate.get("verified") or candidate.get("simulated_delta_v_m_s") is None)
    )


def _recommended_candidate(
    candidates: list[dict[str, Any]],
    *,
    mode: str,
    max_delta_v_m_s: float | None,
    max_time_s: float,
    preferred_source_family: str | None = None,
) -> dict[str, Any] | None:
    eligible = candidates
    if preferred_source_family is not None:
        eligible = [
            item for item in candidates if item.get("source_family") == preferred_source_family
        ]
    feasible = [item for item in eligible if _recommendable(item)]
    if not feasible:
        return None
    verified = [item for item in feasible if bool(item.get("verified", False))]
    if verified:
        feasible = verified
    if mode == "min_time":
        selected = min(feasible, key=lambda item: (float(item.get("planned_time_s", math.inf)), float(item.get("planned_delta_v_m_s", math.inf))))
    elif mode == "constrained":
        constrained = [
            item
            for item in feasible
            if _candidate_feasible(
                float(item.get("planned_delta_v_m_s", math.inf)),
                float(item.get("planned_time_s", math.inf)),
                max_delta_v_m_s,
                max_time_s,
            )
        ]
        if not constrained:
            return None
        selected = min(constrained, key=lambda item: float(item.get("score", math.inf)))
    else:
        selected = min(feasible, key=lambda item: (float(item.get("planned_delta_v_m_s", math.inf)), float(item.get("planned_time_s", math.inf))))
    return selected


def _recommended_candidate_id(
    candidates: list[dict[str, Any]],
    *,
    mode: str,
    max_delta_v_m_s: float | None,
    max_time_s: float,
    preferred_source_family: str | None = None,
) -> str | None:
    selected = _recommended_candidate(
        candidates,
        mode=mode,
        max_delta_v_m_s=max_delta_v_m_s,
        max_time_s=max_time_s,
        preferred_source_family=preferred_source_family,
    )
    if selected is None:
        return None
    return str(selected.get("candidate_id"))


def _calculator_slot_fields(calc: Any) -> dict[str, Any]:
    return {
        "slot_recovery_found": bool(calc.slot_recovery_found),
        "slot_recovery_orbits": calc.slot_recovery_orbits,
        "slot_recovery_time_s": calc.slot_recovery_time_s,
        "slot_recovery_phase_error_deg": calc.slot_recovery_phase_error_deg,
        "best_slot_orbits": int(calc.best_slot_orbits),
        "best_slot_time_s": float(calc.best_slot_time_s),
        "best_slot_phase_error_deg": float(calc.best_slot_phase_error_deg),
    }


def _slot_search_notes(slot: dict[str, Any]) -> list[str]:
    if slot["best_slot_phase_error_from_assessment_deg"] is None:
        return ["Slot phasing requires positive reference and disturbed periods."]
    return [
        "Two-body slot phasing uses the observed assessment state.",
        f"Best assessment phase error was {slot['best_slot_phase_error_deg']:.6g} deg.",
        "The separate run-start calculator assumed an initial impulse and found a best phase error "
        f"of {slot['run_start_calculator']['best_slot_phase_error_deg']:.6g} deg.",
    ]


def _slot_recovery_from_assessment(
    *,
    calc: Any,
    initial_state: np.ndarray,
    final_state: np.ndarray,
    final_elements: ClassicalOrbitalElements,
    apsis_wait_s: float | None,
    assessment_time_s: float,
    slot_tolerance_deg: float,
    max_phasing_orbits: int,
) -> dict[str, Any]:
    disturbed_period = float(calc.disturbed_period_s)
    reference_period = float(calc.reference_period_s)
    if disturbed_period <= 0.0 or reference_period <= 0.0:
        return {
            "slot_recovery_found": False,
            "slot_recovery_wait_time_s": None,
            "slot_recovery_total_time_s": None,
            "slot_recovery_orbits_from_assessment": None,
            "slot_recovery_phase_error_from_assessment_deg": None,
            "best_slot_wait_time_s": None,
            "best_slot_total_time_s": None,
            "best_slot_orbits_from_assessment": None,
            "best_slot_phase_error_from_assessment_deg": None,
        }
    elapsed = max(float(assessment_time_s), 0.0)
    # Anchor the search to the observed line of apsides. The burn epoch
    # need not be known and may be several revolutions before assessment.
    zero_impulse = calc.disturbance_apsis == "circular"
    if zero_impulse:
        first_orbit = max(1, int(math.ceil((elapsed - 1e-9) / reference_period)))
        first_wait = max(0.0, first_orbit * reference_period - elapsed)
        # The in-track inference tolerates a small plane change. Only
        # coplanar circular motion cancels from the position angle.
        h0 = np.cross(initial_state[:3], initial_state[3:6])
        hf = np.cross(final_state[:3], final_state[3:6])
        coplanar = np.linalg.norm(np.cross(h0, hf)) <= 1e-12 * np.linalg.norm(h0) * np.linalg.norm(hf)
        if final_elements.ecc <= 1e-12 and coplanar:
            phase = _position_angle_error_deg(initial_state, final_state)
            return_error = abs(_wrap_signed_deg(360.0 * (elapsed / reference_period) - phase))
        else:
            # Equal semimajor axes can still leave a cross-track or eccentric phase error.
            # At the next full reference period the target is back at its
            # initial position. Advance the measured ellipse to that epoch.
            from sim.dynamics.orbit.tle import _solve_eccentric_anomaly

            e = final_elements.ecc
            mean = _mean_anomaly_from_true(math.radians(final_elements.true_anomaly_deg), e)
            rate = math.sqrt(EARTH_MU_KM3_S2 / final_elements.a_km**3)
            anomaly = _solve_eccentric_anomaly(mean + rate * first_wait, e)
            elements = _elements_dict(final_elements)
            elements["true_anomaly_deg"] = math.degrees(
                math.atan2(math.sqrt(1 - e * e) * math.sin(anomaly), math.cos(anomaly) - e)
            )
            returned = np.hstack(coe_to_rv_eci(**elements))
            return_error = abs(_position_angle_error_deg(initial_state, returned))
    else:
        # An apsis at assessment can already be a return. Before one
        # disturbed period has elapsed, only the impulse itself is possible.
        first_wait = disturbed_period if apsis_wait_s is None else apsis_wait_s
        if first_wait <= 1e-9 and elapsed < disturbed_period - 1e-9:
            first_wait = disturbed_period
        apsis = _elements_dict(final_elements)
        apsis["true_anomaly_deg"] = 180.0 if calc.disturbance_apsis == "apogee" else 0.0
        apsis_state = np.hstack(coe_to_rv_eci(**apsis))
        apsis_phase_deg = _position_angle_error_deg(initial_state, apsis_state)
    reference_mean_motion = 2.0 * math.pi / reference_period
    best_orbit: int | None = None
    best_error = float("inf")
    best_wait: float | None = None
    found_orbit: int | None = None
    found_error: float | None = None
    found_wait: float | None = None
    # Equal periods cannot improve the phase on a later return.
    search_count = 1 if zero_impulse else int(max_phasing_orbits)
    for orbit_count in range(1, search_count + 1):
        wait_time = first_wait + (orbit_count - 1) * disturbed_period
        total_time = elapsed + wait_time
        if zero_impulse:
            phase_error = return_error
        else:
            phase_error = abs(_wrap_signed_deg(math.degrees(reference_mean_motion * total_time) - apsis_phase_deg))
        if phase_error < best_error:
            best_error = phase_error
            best_orbit = orbit_count
            best_wait = max(wait_time, 0.0)
        if found_orbit is None and phase_error <= float(slot_tolerance_deg):
            found_orbit = orbit_count
            found_error = phase_error
            found_wait = max(wait_time, 0.0)
            break
    best_total = None if best_wait is None else elapsed + best_wait
    found_total = None if found_wait is None else elapsed + found_wait
    return {
        # Summary times remain run-relative. The standalone calculator
        # assumes an impulse at run start and can predict a different result.
        "run_start_calculator": _calculator_slot_fields(calc),
        "slot_recovery_found": found_orbit is not None,
        "slot_recovery_orbits": found_orbit,
        "slot_recovery_time_s": found_total,
        "slot_recovery_phase_error_deg": found_error,
        "best_slot_orbits": best_orbit,
        "best_slot_time_s": best_total,
        "best_slot_phase_error_deg": best_error,
        "slot_recovery_wait_time_s": None if found_wait is None else float(found_wait),
        "slot_recovery_total_time_s": found_total,
        "slot_recovery_orbits_from_assessment": found_orbit,
        "slot_recovery_phase_error_from_assessment_deg": found_error,
        "best_slot_wait_time_s": None if best_wait is None else float(best_wait),
        "best_slot_total_time_s": best_total,
        "best_slot_orbits_from_assessment": best_orbit,
        "best_slot_phase_error_from_assessment_deg": None if not math.isfinite(best_error) else float(best_error),
    }


def _slot_tolerances(*, section: Any, tolerances: dict[str, float]) -> dict[str, float]:
    merged = dict(tolerances)
    merged.setdefault("slot_phase_deg", float(getattr(section, "slot_tolerance_deg", 1.0)))
    return merged


def _intrack_unit(state: np.ndarray) -> np.ndarray:
    r = np.asarray(state[:3], dtype=float).reshape(3)
    v = np.asarray(state[3:6], dtype=float).reshape(3)
    h = np.cross(r, v)
    radial_norm = float(np.linalg.norm(r))
    h_norm = float(np.linalg.norm(h))
    if radial_norm <= 0.0 or h_norm <= 0.0:
        v_norm = max(float(np.linalg.norm(v)), 1e-12)
        return v / v_norm
    radial = r / radial_norm
    cross_track = h / h_norm
    intrack = np.cross(cross_track, radial)
    norm = max(float(np.linalg.norm(intrack)), 1e-12)
    return intrack / norm


def _position_angle_error_deg(reference_state: np.ndarray, recovered_state: np.ndarray) -> float:
    ref = np.asarray(reference_state[:3], dtype=float).reshape(3)
    rec = np.asarray(recovered_state[:3], dtype=float).reshape(3)
    cross = np.cross(ref, rec)
    unsigned = math.degrees(math.atan2(float(np.linalg.norm(cross)), float(np.dot(ref, rec))))
    h = np.cross(ref, np.asarray(reference_state[3:6], dtype=float).reshape(3))
    sign = 1.0 if float(np.dot(h, cross)) >= 0.0 else -1.0
    return float(sign * unsigned)


def _burn_duration_s(
    *,
    delta_v_m_s: float,
    mass_kg: float | None,
    max_thrust_n: float | None,
) -> float | None:
    if mass_kg is None or max_thrust_n is None:
        return None
    acceleration_m_s2 = float(max_thrust_n) / float(mass_kg)
    if acceleration_m_s2 <= 0.0:
        return None
    return float(abs(float(delta_v_m_s)) / acceleration_m_s2)


def _propagate_state(state: np.ndarray, dt_s: float, *, lambert_replay: bool = False) -> np.ndarray:
    if dt_s <= 0.0:
        return np.asarray(state, dtype=float).reshape(6).copy()
    out = np.asarray(state, dtype=float).reshape(6).copy()
    # A 60 s RK4 step can miss the 10 m Lambert verification gate even
    # for a clear near-Hohmann transfer. Keep the other coast grids intact.
    max_step_s = 30.0 if lambert_replay else 60.0
    steps = max(int(math.ceil(abs(float(dt_s)) / max_step_s)), 1)
    h = float(dt_s) / float(steps)
    # Fixed-width point-mass coasts share the native RK4 arithmetic. Leave
    # replaced scalar steppers and explicit underflow handling on their path.
    if lambert_replay or (
        propagate_two_body_rk4 is _SCALAR_RK4 and steps <= sys.maxsize and np.geterr()["under"] == "ignore"
    ):
        from sim.rust_targeting_backend import try_two_body_coast

        try:
            replay = try_two_body_coast(out, step_s=h, steps=steps, mu_km3_s2=EARTH_MU_KM3_S2)
        except ValueError as exc:
            # Replay rejected states from the unchanged input for the scalar
            # zero-radius and nonfinite semantics. Keep Lambert errors strict.
            if lambert_replay or str(exc) not in {
                "targeting state must be finite", "position must be nonzero",
                "state must contain only finite values",
            }:
                raise
        except RuntimeError as exc:
            if lambert_replay or not isinstance(exc.__cause__, ImportError):
                raise
        else:
            if replay is not None:
                return replay if lambert_replay else np.array(replay, dtype=float, copy=True)
    zero = np.zeros(3, dtype=float)
    for _ in range(steps):
        out = propagate_two_body_rk4(out, h, EARTH_MU_KM3_S2, zero)
    return out


def _inferred_intrack_impulse(
    *,
    initial_elements: ClassicalOrbitalElements,
    final_elements: ClassicalOrbitalElements,
    final_state: np.ndarray,
) -> dict[str, float] | None:
    if initial_elements.ecc > 5e-3:
        return None
    h_angle_deg = _plane_angle_deg(initial_elements, final_state)
    if h_angle_deg > 1.0e-3:
        return None
    r0 = float(initial_elements.a_km)
    perigee = final_elements.a_km * (1.0 - final_elements.ecc)
    apogee = final_elements.a_km * (1.0 + final_elements.ecc)
    apsis_errors = {"perigee": abs(perigee - r0), "apogee": abs(apogee - r0)}
    apsis, error = min(apsis_errors.items(), key=lambda item: item[1])
    if error > max(1.0, 5e-3 * r0):
        return None
    disturbed_speed = math.sqrt(EARTH_MU_KM3_S2 * (2.0 / r0 - 1.0 / final_elements.a_km))
    circular_speed = math.sqrt(EARTH_MU_KM3_S2 / r0)
    sign = 1.0 if apsis == "perigee" else -1.0
    # Apply the shape-wait noise floor before the calculator assigns an apsis.
    magnitude = abs(disturbed_speed - circular_speed) * 1000.0
    return {
        "disturbance_delta_v_m_s": sign * magnitude if magnitude > 1e-9 else 0.0,
        "apsis_error_km": float(error),
        "plane_angle_deg": float(h_angle_deg),
    }


def _plane_angle_deg(initial_elements: ClassicalOrbitalElements, final_state: np.ndarray) -> float:
    initial_target = coes_target_state_at_current_true_anomaly(_elements_dict(initial_elements), final_state)
    h0 = np.cross(initial_target[:3], initial_target[3:6])
    hf = np.cross(final_state[:3], final_state[3:6])
    denom = max(float(np.linalg.norm(h0) * np.linalg.norm(hf)), 1e-12)
    return float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(h0, hf) / denom))))))


def _time_to_apsis_s(elements: ClassicalOrbitalElements, apsis: str) -> float | None:
    if elements.ecc >= 1.0 or elements.a_km <= 0.0:
        return None
    target_nu = math.pi if apsis == "apogee" else 0.0
    current_nu = math.radians(elements.true_anomaly_deg)
    e = float(elements.ecc)
    current_m = _mean_anomaly_from_true(current_nu, e)
    target_m = _mean_anomaly_from_true(target_nu, e)
    delta_m = (target_m - current_m) % (2.0 * math.pi)
    if delta_m > 2.0 * math.pi - 1e-9:
        delta_m = 0.0
    mean_motion = math.sqrt(EARTH_MU_KM3_S2 / (elements.a_km**3))
    return float(delta_m / mean_motion)


def _mean_anomaly_from_true(nu_rad: float, ecc: float) -> float:
    if ecc <= 1e-12:
        return float(nu_rad % (2.0 * math.pi))
    e_anom = math.atan2(math.sqrt(1.0 - ecc * ecc) * math.sin(nu_rad), ecc + math.cos(nu_rad))
    return float((e_anom - ecc * math.sin(e_anom)) % (2.0 * math.pi))


def _propellant_for_delta_v(
    *,
    delta_v_m_s: float,
    mass_kg: float | None,
    isp_s: float | None,
) -> tuple[float | None, float | None]:
    if mass_kg is None or isp_s is None:
        return None, None
    mass_ratio = rocket_equation_mass_ratio(delta_v_m_s=delta_v_m_s, isp_s=isp_s)
    return float(float(mass_kg) * mass_ratio.propellant_fraction), float(mass_ratio.propellant_fraction)


def _element_errors(
    initial: ClassicalOrbitalElements,
    final: ClassicalOrbitalElements,
    initial_state: np.ndarray,
    final_state: np.ndarray,
) -> dict[str, float]:
    return {
        "a_km": float(final.a_km - initial.a_km),
        "ecc": float(final.ecc - initial.ecc),
        "inc_deg": _wrap_signed_deg(final.inc_deg - initial.inc_deg),
        "raan_deg": _wrap_signed_deg(final.raan_deg - initial.raan_deg),
        "argp_deg": _wrap_signed_deg(final.argp_deg - initial.argp_deg),
        "true_anomaly_deg": _wrap_signed_deg(final.true_anomaly_deg - initial.true_anomaly_deg),
        "position_norm_error_km": float(np.linalg.norm(final_state[:3]) - np.linalg.norm(initial_state[:3])),
        "speed_error_m_s": float((np.linalg.norm(final_state[3:6]) - np.linalg.norm(initial_state[3:6])) * 1000.0),
    }


def _within_tolerances(errors: dict[str, float], tolerances: dict[str, float]) -> bool | None:
    if not tolerances:
        return None
    for key, tolerance in tolerances.items():
        if key not in errors or not abs(float(errors[key])) <= float(tolerance):
            return False
    return True


def _elements_dict(elements: ClassicalOrbitalElements) -> dict[str, float]:
    return {
        "a_km": float(elements.a_km),
        "ecc": float(elements.ecc),
        "inc_deg": float(elements.inc_deg),
        "raan_deg": float(elements.raan_deg),
        "argp_deg": float(elements.argp_deg),
        "true_anomaly_deg": float(elements.true_anomaly_deg),
    }


def _finite_positive(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) and out > 0.0 else None


def _finite_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _pad_axis(ax: Any, axis: str, values: list[float], *, min_span: float) -> None:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return
    lo = min(finite)
    hi = max(finite)
    span = max(hi - lo, float(min_span))
    pad = max(span * 0.18, float(min_span) * 0.2)
    lower = lo - pad
    upper = hi + pad
    if axis == "x":
        ax.set_xlim(max(0.0, lower), upper)
    else:
        ax.set_ylim(max(0.0, lower), upper)


def _wrap_signed_deg(value: float) -> float:
    return float((float(value) + 180.0) % 360.0 - 180.0)


def _unavailable_summary(*, section: Any, object_id: str, notes: list[str]) -> dict[str, Any]:
    return {
        "enabled": True,
        "object_id": object_id,
        "goal": str(getattr(section, "goal", "orbit_shape") or "orbit_shape"),
        "recovery_estimate": {
            "available": False,
            "method": "unavailable",
            "recovery_delta_v_m_s": None,
            "recovery_time_s": None,
            "propellant_kg": None,
            "notes": notes,
        },
    }
