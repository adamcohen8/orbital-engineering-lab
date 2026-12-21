"""Verified Earth--Moon CR3BP periodic-orbit controls and catalog adapters.

This module deliberately keeps the public control surface small.  The four
``BRANCHES`` entries are local, public synthetic controls used by the ORBINT
structure fit.  They are not JPL data and are not an assertion about a
spacecraft's trajectory.  Catalog records are accepted only through the
existing :mod:`sim.dynamics.orbit.cr3bp_verification` loader; this module adds
provenance, physical checks, continuation, and trajectory rebuilding around
that owner without fetching or redistributing a remote response.

The equations are the ideal circular restricted three-body problem (CR3BP) in
rotating barycentric coordinates.  A successful differential correction is a
numerical reference solution.  It is not evidence of station keeping,
ephemeris accuracy, tracking quality, or intent.
"""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from sim.dynamics.orbit.cr3bp import (
    EARTH_MOON_CR3BP as SYSTEM,
)
from sim.dynamics.orbit.cr3bp import (
    CR3BPSystem,
    cr3bp_derivative_nondimensional,
    cr3bp_jacobian_physical,
)
from sim.dynamics.orbit.cr3bp_research import cr3bp_jacobi_diagnostics
from sim.dynamics.orbit.cr3bp_verification import (
    PUBLIC_CR3BP_SEEDS,
    CR3BPCatalogOrbit,
    independent_variational_solution,
    load_cr3bp_catalog_orbit,
)

from .augmented_dynamics import canonical_digest


def _scale(system: CR3BPSystem) -> np.ndarray:
    return np.array(
        [system.distance_km] * 3 + [system.distance_km * system.mean_motion_rad_s] * 3,
        dtype=float,
    )


SCALE = _scale(SYSTEM)
BRANCHES = {
    "L1_N": ("l1_northern_large", 1),
    "L1_S": ("l1_northern_large", -1),
    "L2_S": ("l2_nrho_southern", 1),
    "L2_N": ("l2_nrho_southern", -1),
}
SUPPORTED_BRANCHES = tuple(sorted(BRANCHES))
MEMBER_SCHEMA = "oel.halo_member.v1"
CATALOG_SCHEMA = "oel.periodic_catalog_member.v1"
VERIFICATION_SCHEMA = "oel.periodic_orbit_verification.v1"
FAMILY_SCHEMA = "oel.periodic_orbit_family.v1"


def _propagate(
    state: np.ndarray,
    duration: float,
    *,
    stm: bool = False,
    system: CR3BPSystem = SYSTEM,
):
    """Return a dense, normalized-time DOP853 solution.

    ``state`` and ``duration`` are nondimensional.  This path is intentionally
    independent from OEL's production CR3BP propagator and is therefore useful
    for verification as well as the small correction solve.
    """

    state = np.asarray(state, dtype=float).reshape(6)
    duration = float(duration)
    if not np.isfinite(state).all() or not np.isfinite(duration):
        raise ValueError("CR3BP state and duration must be finite")
    initial = np.r_[state, np.eye(6).ravel()] if stm else state
    if duration == 0.0:
        frozen = initial.copy()

        def at_zero(times):
            values = np.asarray(times, dtype=float)
            if values.ndim == 0:
                return frozen.copy()
            return np.repeat(frozen[:, None], values.size, axis=1)

        return at_zero

    scale = _scale(system)

    def rhs(_t, x):
        rate = cr3bp_derivative_nondimensional(x[:6], mu=system.mu)
        if not stm:
            return rate
        # Convert the physical Jacobian to normalized state and normalized
        # time coordinates: A_nd = D^-1 A_phys D / n.
        a = (
            cr3bp_jacobian_physical(x[:6] * scale, system=system)
            * scale[None, :]
            / scale[:, None]
            / system.mean_motion_rad_s
        )
        return np.r_[rate, (a @ x[6:].reshape(6, 6)).ravel()]

    solution = solve_ivp(
        rhs,
        (0.0, duration),
        initial,
        method="DOP853",
        rtol=2e-12,
        atol=2e-14,
        dense_output=True,
    )
    if not solution.success:
        raise ValueError(f"Failed CR3BP integration: {solution.message}")
    return solution.sol


def propagate_states(
    state_km_s: np.ndarray,
    times_s: Sequence[float],
    *,
    system: CR3BPSystem = SYSTEM,
) -> np.ndarray:
    """Propagate a physical rotating-frame state over a forward arc.

    The original two-argument API remains unchanged; ``system`` is an additive
    keyword used by catalog verification when a catalog's own normalization is
    deliberately retained.
    """

    state, normalized, scale = _forward_inputs(state_km_s, times_s, system)
    return _propagate(state / scale, normalized.max(), system=system)(normalized).T * scale


def propagate_states_with_stm(state_km_s, times_s, *, system: CR3BPSystem = SYSTEM):
    """Return physical PV rows and their derivatives with respect to the epoch PV."""
    state, normalized, scale = _forward_inputs(state_km_s, times_s, system)
    solution = _propagate(state / scale, normalized.max(), system=system, stm=True)(normalized).T
    # Transform both output and input axes from normalized to physical units.
    stm = solution[:, 6:].reshape(-1, 6, 6) * scale[None, :, None] / scale
    return solution[:, :6] * scale, stm


def _forward_inputs(state_km_s, times_s, system):
    times = np.asarray(times_s, dtype=float)
    if (
        times.ndim != 1
        or not times.size
        or np.min(times) < 0.0
        or not np.isfinite(times).all()
        or np.max(times) > 40 * 86400
        or (times.size > 1 and np.any(np.diff(times) < 0.0))
    ):
        raise ValueError("Use a finite, ordered, forward CR3BP arc up to 40 days")
    state = np.asarray(state_km_s, dtype=float).reshape(6)
    if not np.isfinite(state).all():
        raise ValueError("state_km_s must contain six finite values")
    scale = _scale(system)
    normalized = times * system.mean_motion_rad_s
    return state, normalized, scale


def _branch_inputs(branch: str, z_offset_km: float) -> tuple[str, int, Any, float, np.ndarray]:
    if branch not in BRANCHES:
        raise ValueError(f"Unsupported branch {branch!r}; choose one of {SUPPORTED_BRANCHES}")
    if not np.isfinite(z_offset_km) or abs(z_offset_km) > 500.0:
        raise ValueError("Unsupported branch or local continuation beyond 500 km")
    name, reflection = BRANCHES[branch]
    seed = PUBLIC_CR3BP_SEEDS[name]
    seed_z = float(seed.state_nd[2]) * reflection
    z = seed_z + float(z_offset_km) / SYSTEM.distance_km
    parameters = np.array(
        [seed.state_nd[0], seed.state_nd[4], seed.period_s * SYSTEM.mean_motion_rad_s / 2.0],
        dtype=float,
    )
    return name, reflection, seed, z, parameters


def _section_state(parameters: Sequence[float], z_nd: float) -> np.ndarray:
    x, vy, _half_period_nd = np.asarray(parameters, dtype=float)
    return np.array([x, 0.0, z_nd, 0.0, vy, 0.0], dtype=float)


def _section_residual_jacobian(parameters: Sequence[float], z_nd: float, *, system: CR3BPSystem = SYSTEM):
    p = np.asarray(parameters, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or p[2] <= 0.0:
        raise ValueError("Section parameters must be finite with a positive half period")
    start = _section_state(p, z_nd)
    endpoint = _propagate(start, p[2], stm=True, system=system)(p[2])
    state_end = endpoint[:6]
    phi = endpoint[6:].reshape(6, 6)
    derivative = cr3bp_derivative_nondimensional(state_end, mu=system.mu)
    rows = [1, 3, 5]
    residual = state_end[rows]
    jacobian = np.column_stack((phi[:, 0], phi[:, 4], derivative))[rows]
    return residual, jacobian, state_end, phi


def _seed_predictor(branch: str, z_offset_km: float) -> np.ndarray:
    """Tangent predictor from the published local synthetic seed."""

    _name, reflection, seed, _z, parameters = _branch_inputs(branch, z_offset_km)
    if not z_offset_km:
        return parameters
    base_z = float(seed.state_nd[2]) * reflection
    fixed = _section_state(parameters, base_z)
    endpoint = _propagate(fixed, parameters[2], stm=True)(parameters[2])
    phi = endpoint[6:].reshape(6, 6)
    derivative = cr3bp_derivative_nondimensional(endpoint[:6], mu=SYSTEM.mu)
    jacobian = np.column_stack((phi[:, 0], phi[:, 4], derivative))[[1, 3, 5]]
    dz = float(z_offset_km) / SYSTEM.distance_km
    try:
        return parameters - np.linalg.solve(jacobian, phi[[1, 3, 5], 2]) * dz
    except np.linalg.LinAlgError as exc:
        raise ValueError("Singular section tangent during continuation") from exc


def _parameters_from_member(member: Mapping[str, Any]) -> np.ndarray:
    data = _member_data(member)
    state = np.asarray(data["state_km_s"], dtype=float)
    return np.array(
        [
            state[0] / SYSTEM.distance_km,
            state[4] / SCALE[4],
            data["period_s"] * SYSTEM.mean_motion_rad_s / 2.0,
        ],
        dtype=float,
    )


def _physical_checks(
    states_km_s: np.ndarray,
    *,
    system: CR3BPSystem = SYSTEM,
    clearance_floor_km: float = 0.0,
) -> dict[str, Any]:
    states = np.asarray(states_km_s, dtype=float)
    if states.ndim != 2 or states.shape[1] != 6 or not np.isfinite(states).all():
        raise ValueError("Physical checks require a finite state history shaped (N, 6)")
    primary = np.array([-system.mu * system.distance_km, 0.0, 0.0])
    secondary = np.array([(1.0 - system.mu) * system.distance_km, 0.0, 0.0])
    primary_distance = np.linalg.norm(states[:, :3] - primary, axis=1)
    secondary_distance = np.linalg.norm(states[:, :3] - secondary, axis=1)
    minimum = float(min(primary_distance.min(), secondary_distance.min()))
    floor = float(clearance_floor_km)
    if not np.isfinite(floor) or floor < 0.0:
        raise ValueError("clearance_floor_km must be finite and nonnegative")
    return {
        "state_finite": True,
        "minimum_primary_distance_km": float(primary_distance.min()),
        "minimum_secondary_distance_km": float(secondary_distance.min()),
        "minimum_primary_clearance_km": float(primary_distance.min() - floor),
        "minimum_secondary_clearance_km": float(secondary_distance.min() - floor),
        "clearance_floor_km": floor,
        "collision_free_at_samples": bool(minimum > floor),
        "sample_count": int(states.shape[0]),
        "interpretation": "Sampled geometric clearance in ideal CR3BP; it is not a continuous collision or ephemeris guarantee.",
    }


def _correct_member(
    branch: str,
    z_offset_km: float,
    *,
    initial_parameters: Sequence[float] | None = None,
    continuation: Mapping[str, Any] | None = None,
) -> dict:
    name, reflection, seed, z, _seed_parameters = _branch_inputs(branch, z_offset_km)
    initial = (
        np.asarray(initial_parameters, dtype=float).reshape(3).copy()
        if initial_parameters is not None
        else _seed_predictor(branch, z_offset_km)
    )
    if not np.isfinite(initial).all() or initial[2] <= 0.0:
        raise ValueError("Invalid continuation predictor")
    trace: list[dict[str, Any]] = []

    @lru_cache(maxsize=32)
    def section(parameters: tuple[float, float, float]):
        residual, jacobian, _state, _phi = _section_residual_jacobian(parameters, z)
        trace.append(
            {
                "parameters": list(parameters),
                "residual_norm": float(np.linalg.norm(residual)),
            }
        )
        return residual, jacobian

    span = np.array([0.03, 0.12, 0.30], dtype=float)
    lower = initial - span
    lower[2] = max(lower[2], 1.0e-7)
    upper = initial + span
    fit = least_squares(
        lambda p: section(tuple(float(value) for value in p))[0],
        initial,
        jac=lambda p: section(tuple(float(value) for value in p))[1],
        bounds=(lower, upper),
        xtol=2e-13,
        gtol=2e-13,
        ftol=2e-13,
        max_nfev=40,
        x_scale="jac",
    )
    residual_norm = float(np.linalg.norm(fit.fun))
    if not fit.success or residual_norm > 1e-9 or np.linalg.matrix_rank(fit.jac) < 3:
        reason = "nonconvergent section correction"
        if np.linalg.matrix_rank(fit.jac) < 3:
            reason = "singular section correction"
        raise ValueError(reason)

    start = _section_state(fit.x, z) * SCALE
    period = float(2.0 * fit.x[2] / SYSTEM.mean_motion_rad_s)
    final, phi = independent_variational_solution(start, period, rtol=2e-13, atol=1e-13)
    states = propagate_states(start, np.linspace(0.0, period, 257))
    jacobi = cr3bp_jacobi_diagnostics(states)
    drift = jacobi["max_absolute_change"]
    closure = final - start
    position = float(np.linalg.norm(closure[:3]))
    speed = float(np.linalg.norm(closure[3:]))
    physical = _physical_checks(states, clearance_floor_km=0.0)
    if position > 0.01 or speed > 1e-6 or drift > 1e-8:
        raise ValueError("Reference failed full-period closure or Jacobi check")
    if not physical["collision_free_at_samples"]:
        raise ValueError("Reference intersects a primary at a sampled epoch")
    data = dict(
        schema=MEMBER_SCHEMA,
        branch=branch,
        branch_coordinate_km=float(z_offset_km),
        family="halo",
        source=name,
        source_provenance="OEL public synthetic control; not an external catalog row",
        reflection=reflection,
        system=asdict(SYSTEM),
        normalization={
            "position_unit": "km",
            "velocity_unit": "km/s",
            "time_unit": "s",
            "normalized_length_km": float(SYSTEM.distance_km),
            "normalized_time_s": float(1.0 / SYSTEM.mean_motion_rad_s),
        },
        frame="Earth-Moon barycentric rotating",
        state_km_s=start.tolist(),
        state_nd=(_section_state(fit.x, z)).tolist(),
        period_s=period,
        period_nd=float(2.0 * fit.x[2]),
        phase_origin="y=0, vx=vz=0 at the declared signed z section",
        z_offset_km=float(z_offset_km),
        closure_km=position,
        closure_km_s=speed,
        jacobi_drift=float(drift),
        jacobi_constant=float(jacobi["initial"]),
        monodromy_radius=float(max(abs(np.linalg.eigvals(phi)))),
        monodromy_determinant=float(np.linalg.det(phi)),
        section_rank=int(np.linalg.matrix_rank(fit.jac)),
        correction={
            "method": "single-shooting symmetric-section differential correction",
            "corrected_parameters": fit.x.tolist(),
            "residual_norm_nd": residual_norm,
            "residual_components": ["y_end", "vx_end", "vz_end"],
            "bounded_step_half_width": span.tolist(),
            "trace": trace,
            "predictor": None if continuation is None else dict(continuation),
        },
        trace=trace,
        physical_checks=physical,
        verification={
            "independent_variational_solver": "scipy.DOP853",
            "full_period_checked": True,
            "stm_checked": True,
            "observed_vehicle_adherence": False,
        },
        scope="Ideal circular restricted dynamics. A corrected geometric reference does not establish spacecraft recurrence.",
    )
    return {"data": data, "sha256": canonical_digest(data)}


def correct_member(branch: str, *, z_offset_km: float = 0.0) -> dict:
    """Correct a halo member on its verified symmetric section.

    This is the stable four-control entry point used by existing structure
    fitting code.  ``z_offset_km`` is a local coordinate around the checked-in
    synthetic seed, not a JPL catalog index.
    """

    return _correct_member(branch, float(z_offset_km))


def _member_data(member: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(member, Mapping) or not isinstance(member.get("data"), Mapping):
        raise ValueError("Periodic member must be a sealed {data, sha256} mapping")
    data = dict(member["data"])
    if member.get("sha256") != canonical_digest(data):
        raise ValueError("Changed member or normalization")
    required = ("schema", "branch", "system", "frame", "state_km_s", "period_s")
    if any(key not in data for key in required) or data["schema"] != MEMBER_SCHEMA:
        raise ValueError("Unsupported or incomplete periodic member")
    if data["branch"] not in BRANCHES or data["frame"] != "Earth-Moon barycentric rotating":
        raise ValueError("Unsupported periodic member branch or frame")
    if data["system"] != asdict(SYSTEM):
        raise ValueError("Changed member or normalization")
    state = np.asarray(data["state_km_s"], dtype=float)
    period = float(data["period_s"])
    if state.shape != (6,) or not np.isfinite(state).all() or not np.isfinite(period) or period <= 0.0:
        raise ValueError("Periodic member state and period must be finite")
    return data


def trajectory(member: Mapping[str, Any]):
    """Rebuild a periodic trajectory from a sealed verified member."""

    data = _member_data(member)
    period = float(data["period_s"])
    state = np.asarray(data["state_km_s"], dtype=float)
    solution = _propagate(state / SCALE, period * SYSTEM.mean_motion_rad_s)

    def sample(seconds):
        values = np.asarray(seconds, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Trajectory sample times must be finite")
        result = solution(np.remainder(values, period) * SYSTEM.mean_motion_rad_s).T * SCALE
        return result if values.ndim else result.reshape(6)

    return sample


def verify_member(
    member: Mapping[str, Any],
    *,
    samples: int = 257,
    check_stm: bool = True,
    closure_position_tolerance_km: float = 0.05,
    closure_velocity_tolerance_km_s: float = 1e-5,
    jacobi_tolerance: float = 1e-8,
    stm_tolerance: float = 2e-4,
) -> dict[str, Any]:
    """Independently verify closure, Jacobi conservation, STM and reversibility."""

    data = _member_data(member)
    if not isinstance(samples, int) or samples < 9 or samples > 4097:
        raise ValueError("samples must be an integer between 9 and 4097")
    tolerances = np.array(
        [closure_position_tolerance_km, closure_velocity_tolerance_km_s, jacobi_tolerance, stm_tolerance],
        dtype=float,
    )
    if not np.isfinite(tolerances).all() or np.any(tolerances <= 0.0):
        raise ValueError("verification tolerances must be finite and positive")
    state = np.asarray(data["state_km_s"], dtype=float)
    period = float(data["period_s"])
    final, phi = independent_variational_solution(state, period, rtol=3e-13, atol=2e-13)
    states = propagate_states(state, np.linspace(0.0, period, samples))
    jacobi = cr3bp_jacobi_diagnostics(states)
    physical = _physical_checks(states)
    closure_position = float(np.linalg.norm(final[:3] - state[:3]))
    closure_velocity = float(np.linalg.norm(final[3:] - state[3:]))

    # Integrating exactly one period backwards is a time-reversal check on the
    # same independent equations, not an assertion about a physical vehicle.
    reverse, _ = independent_variational_solution(state, -period, rtol=3e-13, atol=2e-13)
    reversal_error = float(np.max(np.abs(reverse - state)))
    wrapped = trajectory(member)(np.array([0.0, period, 2.0 * period, 0.25 * period]))
    phase_wrap_error = float(np.max(np.abs(wrapped[0] - wrapped[1])))

    stm_error = None
    stm_columns: list[int] = []
    if check_stm:
        scale = np.array([1e-3, 1e-3, 1e-3, 1e-8, 1e-8, 1e-8], dtype=float)
        columns = []
        for index, step in enumerate(scale):
            plus, _ = independent_variational_solution(
                state + np.eye(6)[index] * step,
                period,
                rtol=2e-11,
                atol=2e-11,
            )
            minus, _ = independent_variational_solution(
                state - np.eye(6)[index] * step,
                period,
                rtol=2e-11,
                atol=2e-11,
            )
            columns.append((plus - minus) / (2.0 * step))
            stm_columns.append(index)
        finite_difference = np.column_stack(columns)
        # Long-period halo monodromy entries can be O(1e8).  Compare the
        # perturbation columns in a scale-aware way so integration round-off
        # is not mistaken for an STM inconsistency.
        stm_error = float(np.max(np.abs(finite_difference - phi) / np.maximum(np.abs(phi), 1.0)))

    checks = {
        "closure": {
            "position_km": closure_position,
            "velocity_km_s": closure_velocity,
            "position_pass": closure_position <= closure_position_tolerance_km,
            "velocity_pass": closure_velocity <= closure_velocity_tolerance_km_s,
        },
        "jacobi": {
            **jacobi,
            "pass": jacobi["max_absolute_change"] <= jacobi_tolerance,
        },
        "stm": {
            "checked": bool(check_stm),
            "columns": stm_columns,
            "max_relative_finite_difference_error": stm_error,
            "pass": (not check_stm) or stm_error <= stm_tolerance,
        },
        "time_reversal": {
            "max_absolute_error": reversal_error,
            "pass": reversal_error <= closure_position_tolerance_km,
        },
        "phase_wrap": {
            "max_absolute_error": phase_wrap_error,
            "pass": phase_wrap_error <= closure_position_tolerance_km,
        },
        "physical": physical,
    }
    all_checks_pass = bool(
        checks["closure"]["position_pass"]
        and checks["closure"]["velocity_pass"]
        and checks["jacobi"]["pass"]
        and checks["stm"]["pass"]
        and checks["time_reversal"]["pass"]
        and checks["phase_wrap"]["pass"]
        and checks["physical"]["collision_free_at_samples"]
    )
    return {
        "schema": VERIFICATION_SCHEMA,
        "member_sha256": member["sha256"],
        "branch": data["branch"],
        "period_s": period,
        "checks": checks,
        "all_checks_pass": all_checks_pass,
        "status": "verified" if all_checks_pass else "review_required",
        "limitations": [
            "Independent numerical closure applies to the ideal circular restricted model only.",
            "Sampled clearance does not establish continuous collision avoidance or ephemeris accuracy.",
            "No observation, maneuver, covariance, or spacecraft-adherence claim is made.",
        ],
    }


def multiple_shooting_continuity(
    states_km_s: Sequence[Sequence[float]],
    durations_s: Sequence[float],
    *,
    system: CR3BPSystem = SYSTEM,
    tolerance_km: float = 1e-4,
    tolerance_km_s: float = 1e-8,
) -> dict[str, Any]:
    """Check continuity of a segmented arc, including the wrap segment.

    This operation intentionally does not interpolate between endpoints.  Each
    segment is propagated through the CR3BP equations, so a caller can use the
    returned continuity residuals as the constraints for a future difficult-arc
    multiple-shoot correction.
    """

    states = np.asarray(states_km_s, dtype=float)
    durations = np.asarray(durations_s, dtype=float)
    if states.ndim != 2 or states.shape[1] != 6 or states.shape[0] < 2:
        raise ValueError("states_km_s must be shaped (N, 6) with N >= 2")
    if durations.shape != (states.shape[0],) or not np.isfinite(durations).all() or np.any(durations <= 0.0):
        raise ValueError("durations_s must contain one positive duration per segment")
    if not np.isfinite(states).all():
        raise ValueError("states_km_s must be finite")
    ends = []
    for state, duration in zip(states, durations, strict=True):
        ends.append(propagate_states(state, [0.0, float(duration)], system=system)[-1])
    ends_array = np.asarray(ends)
    residuals = ends_array - np.roll(states, -1, axis=0)
    position = np.linalg.norm(residuals[:, :3], axis=1)
    velocity = np.linalg.norm(residuals[:, 3:], axis=1)
    return {
        "schema": "oel.periodic_multiple_shooting_check.v1",
        "segment_count": int(states.shape[0]),
        "durations_s": durations.tolist(),
        "continuity_residuals_km_s": residuals.tolist(),
        "max_position_residual_km": float(position.max()),
        "max_velocity_residual_km_s": float(velocity.max()),
        "position_tolerance_km": float(tolerance_km),
        "velocity_tolerance_km_s": float(tolerance_km_s),
        "all_checks_pass": bool(position.max() <= tolerance_km and velocity.max() <= tolerance_km_s),
        "interpretation": "Segment continuity only; no correction or physical qualification is implied.",
    }


def check_multiple_shooting(member: Mapping[str, Any], *, segments: int = 4) -> dict[str, Any]:
    """Run a continuity check on equal sections of a verified member."""

    data = _member_data(member)
    if not isinstance(segments, int) or not 2 <= segments <= 32:
        raise ValueError("segments must be an integer between 2 and 32")
    period = float(data["period_s"])
    times = np.linspace(0.0, period, segments, endpoint=False)
    states = trajectory(member)(times)
    return multiple_shooting_continuity(states, np.full(segments, period / segments))


def continue_family(
    branch: str,
    offsets_km: Sequence[float],
    *,
    stop_on_failure: bool = False,
    max_step_km: float = 125.0,
) -> dict[str, Any]:
    """Continue a local halo branch using secant predictors and bounded solves.

    The section coordinate is retained in the output.  A near-zero change in
    that coordinate is reported as a fold/ambiguity instead of silently
    switching branches.  This fixed-section API is intentionally conservative;
    ``pseudo_arclength_continue`` is available when a caller needs to follow a
    fold without prescribing a section coordinate.
    """

    if branch not in BRANCHES:
        raise ValueError(f"Unsupported branch {branch!r}; choose one of {SUPPORTED_BRANCHES}")
    offsets = np.asarray(offsets_km, dtype=float)
    if offsets.ndim != 1 or not offsets.size or not np.isfinite(offsets).all():
        raise ValueError("offsets_km must be a nonempty finite one-dimensional sequence")
    if np.any(np.abs(offsets) > 500.0):
        raise ValueError("Local continuation is limited to 500 km from the synthetic seed")
    if not np.isfinite(max_step_km) or max_step_km <= 0.0:
        raise ValueError("max_step_km must be positive and finite")

    accepted: list[dict] = []
    entries: list[dict[str, Any]] = []
    previous_offset = None
    previous_parameters = None
    previous_previous_offset = None
    previous_previous_parameters = None
    for raw_offset in offsets:
        offset = float(raw_offset)
        predictor = None
        try:
            if previous_parameters is None:
                parameters = _seed_predictor(branch, offset)
                method = "seed-tangent"
            elif previous_previous_parameters is not None and previous_offset != previous_previous_offset:
                delta = offset - previous_offset
                if abs(delta) > max_step_km:
                    raise ValueError("continuation step exhausted configured bound")
                tangent = (previous_parameters - previous_previous_parameters) / (
                    previous_offset - previous_previous_offset
                )
                parameters = previous_parameters + tangent * delta
                method = "secant-predictor"
                predictor = {
                    "offset_from_km": previous_offset,
                    "offset_to_km": offset,
                    "parameters": parameters.tolist(),
                    "method": method,
                }
            else:
                delta = offset - previous_offset
                if abs(delta) > max_step_km:
                    raise ValueError("continuation step exhausted configured bound")
                # The first step has no secant yet.  Reuse the analytic local
                # tangent from the frozen seed so a reverse continuation does
                # not start the solve at the wrong section geometry.
                parameters = _seed_predictor(branch, offset)
                method = "seed-tangent"
            member = _correct_member(branch, offset, initial_parameters=parameters, continuation=predictor)
            accepted.append(member)
            entries.append(
                {
                    "offset_km": offset,
                    "status": "accepted",
                    "member_sha256": member["sha256"],
                    "predictor": predictor,
                    "correction_method": method,
                }
            )
            previous_previous_offset, previous_previous_parameters = previous_offset, previous_parameters
            previous_offset, previous_parameters = offset, _parameters_from_member(member)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            entries.append(
                {
                    "offset_km": offset,
                    "status": "rejected",
                    "reason": str(exc),
                    "predictor": predictor,
                }
            )
            if stop_on_failure:
                break
    data = {
        "schema": FAMILY_SCHEMA,
        "branch": branch,
        "coordinate": "signed z section offset from local synthetic seed (km)",
        "method": "bounded symmetric correction with secant continuation predictors",
        "members": accepted,
        "entries": entries,
        "accepted_count": len(accepted),
        "rejected_count": sum(entry["status"] == "rejected" for entry in entries),
        "status": "complete" if not any(entry["status"] == "rejected" for entry in entries) else "partial",
        "limitations": [
            "Fixed symmetric sections cover only verified symmetric halo controls.",
            "A fold or branch ambiguity is rejected when the section coordinate is not locally usable.",
            "Members are ideal CR3BP references, not observed vehicle trajectories.",
        ],
    }
    return {"data": data, "sha256": canonical_digest(data)}


def continue_members(branch: str, offsets_km: Sequence[float], **kwargs) -> dict[str, Any]:
    """Compatibility alias for :func:`continue_family`."""

    return continue_family(branch, offsets_km, **kwargs)


def pseudo_arclength_continue(
    branch: str,
    *,
    step_km: float = 25.0,
    steps: int = 4,
    direction: int = 1,
) -> dict[str, Any]:
    """Follow a local symmetric family with a pseudo-arclength constraint.

    This utility reports a member sequence rather than guessing a catalog
    branch label.  It is bounded to the local public controls and stops on a
    singular correction, collision, or branch ambiguity.
    """

    if not np.isfinite(step_km) or step_km <= 0.0 or step_km > 125.0:
        raise ValueError("step_km must be positive and no greater than 125 km")
    if not isinstance(steps, int) or not 1 <= steps <= 16:
        raise ValueError("steps must be an integer between 1 and 16")
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    # A small fixed-section pair initializes a tangent.  The rest is solved in
    # (x, vy, half-period, z) with three section constraints plus one arc
    # constraint, so the method remains well-defined at a z-coordinate fold.
    first = correct_member(branch)
    first_parameters = _parameters_from_member(first)
    delta = float(direction * min(step_km / 2.0, 50.0))
    try:
        second = correct_member(branch, z_offset_km=delta)
    except ValueError as exc:
        data = {
            "schema": FAMILY_SCHEMA,
            "branch": branch,
            "method": "pseudo-arclength",
            "members": [first],
            "entries": [{"status": "rejected", "reason": str(exc)}],
            "status": "partial",
        }
        return {"data": data, "sha256": canonical_digest(data)}
    second_parameters = _parameters_from_member(second)
    z_first = float(first["data"]["state_nd"][2])
    z_second = float(second["data"]["state_nd"][2])
    q_first = np.r_[first_parameters, z_first]
    q_second = np.r_[second_parameters, z_second]
    tangent = q_second - q_first
    norm = float(np.linalg.norm(tangent))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Unable to initialize a nonzero continuation tangent")
    tangent /= norm
    current_q = q_second
    members = [first, second]
    entries = [
        {"status": "accepted", "member_sha256": first["sha256"], "method": "seed"},
        {"status": "accepted", "member_sha256": second["sha256"], "method": "seed-tangent"},
    ]
    step_nd = step_km / SYSTEM.distance_km
    for _ in range(max(0, steps - 1)):
        # The signed seed displacement already orients the secant.
        predicted = current_q + step_nd * tangent

        def residual(q, predicted=predicted, tangent=tangent):
            section_residual, _jacobian, _end, _phi = _section_residual_jacobian(q[:3], q[3])
            return np.r_[section_residual, np.dot(q - predicted, tangent)]

        def jacobian(q, tangent=tangent):
            _section_residual_value, section_jacobian, end, phi = _section_residual_jacobian(q[:3], q[3])
            del _section_residual_value
            # The section Jacobian is x, vy, half-period.  z's column is the
            # STM perturbation of the starting z coordinate.
            z_column = phi[:, 2][[1, 3, 5]]
            full = np.column_stack((section_jacobian, z_column))
            return np.vstack((full, tangent))

        try:
            fit = least_squares(
                residual,
                predicted,
                jac=jacobian,
                bounds=(
                    np.array([0.1, -2.0, 1e-7, -0.6]),
                    np.array([1.4, 2.0, 8.0, 0.6]),
                ),
                xtol=2e-12,
                ftol=2e-12,
                gtol=2e-12,
                max_nfev=40,
                x_scale="jac",
            )
            if not fit.success or np.linalg.norm(fit.fun[:3]) > 1e-9 or np.linalg.matrix_rank(fit.jac) < 4:
                raise ValueError("singular or nonconvergent pseudo-arclength correction")
            offset = float((fit.x[3] - z_first) * SYSTEM.distance_km)
            if abs(offset) > 500.0:
                raise ValueError("pseudo-arclength continuation exceeded local 500 km bound")
            member = _correct_member(
                branch,
                offset,
                initial_parameters=fit.x[:3],
                continuation={"method": "pseudo-arclength", "predicted": predicted.tolist()},
            )
            members.append(member)
            entries.append(
                {
                    "status": "accepted",
                    "member_sha256": member["sha256"],
                    "method": "pseudo-arclength",
                    "offset_km": offset,
                    "predictor": predicted.tolist(),
                }
            )
            new_q = np.r_[fit.x[:3], fit.x[3]]
            new_tangent = new_q - current_q
            if np.linalg.norm(new_tangent) <= 1e-12:
                raise ValueError("pseudo-arclength tangent collapsed")
            tangent = new_tangent / np.linalg.norm(new_tangent)
            current_q = new_q
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            entries.append({"status": "rejected", "reason": str(exc), "method": "pseudo-arclength"})
            break
    data = {
        "schema": FAMILY_SCHEMA,
        "branch": branch,
        "method": "pseudo-arclength symmetric-section continuation",
        "members": members,
        "entries": entries,
        "accepted_count": len(members),
        "rejected_count": sum(entry["status"] == "rejected" for entry in entries),
        "status": "complete" if not any(entry["status"] == "rejected" for entry in entries) else "partial",
        "limitations": [
            "Local ideal CR3BP halo continuation only; it does not establish a physical mission family.",
            "The section symmetry and local seed remain assumptions even when the arc constraint is satisfied.",
        ],
    }
    return {"data": data, "sha256": canonical_digest(data)}


def build_periodic_index(
    members: Sequence[Mapping[str, Any]],
    *,
    source: str = "OEL public synthetic controls",
) -> dict[str, Any]:
    """Create a compact searchable index without copying full trajectories."""

    rows = []
    for member in members:
        data = _member_data(member)
        rows.append(
            {
                "member_sha256": member["sha256"],
                "branch": data["branch"],
                "branch_coordinate_km": data.get("branch_coordinate_km", data.get("z_offset_km", 0.0)),
                "period_s": data["period_s"],
                "jacobi_constant": data.get("jacobi_constant"),
                "closure_km": data.get("closure_km"),
                "closure_km_s": data.get("closure_km_s"),
                "monodromy_radius": data.get("monodromy_radius"),
                "source": data.get("source"),
            }
        )
    rows.sort(key=lambda row: (row["branch"], row["branch_coordinate_km"]))
    data = {
        "schema": "oel.periodic_orbit_index.v1",
        "source": str(source),
        "system": asdict(SYSTEM),
        "frame": "Earth-Moon barycentric rotating",
        "rows": rows,
        "trajectory_policy": "Rebuild from the sealed member state and period; no sampled trajectory is authoritative.",
        "limitations": "Index entries are ideal CR3BP references and do not qualify observed spacecraft adherence.",
    }
    return {"data": data, "sha256": canonical_digest(data)}


def _normalise_catalog_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize common JPL response aliases before the existing loader."""

    if not isinstance(record, Mapping):
        raise ValueError("CR3BP catalog record must be a mapping")
    normalized = dict(record)
    if "libration_point" not in normalized:
        normalized["libration_point"] = normalized.get("libr", normalized.get("libration", "unspecified"))
    if "family" not in normalized and "family_name" in normalized:
        normalized["family"] = normalized["family_name"]
    if "branch" not in normalized and "branch_name" in normalized:
        normalized["branch"] = normalized["branch_name"]
    fields = normalized.get("fields")
    rows = normalized.get("data")
    aliases = {
        "xdot": "vx",
        "ydot": "vy",
        "zdot": "vz",
        "vx_nd": "vx",
        "vy_nd": "vy",
        "vz_nd": "vz",
        "c": "jacobi",
        "jacobi_constant": "jacobi",
    }
    if fields is not None:
        if not isinstance(fields, (list, tuple)):
            raise ValueError("CR3BP catalog fields must be a sequence")
        mapped = [aliases.get(str(field).strip().lower(), str(field)) for field in fields]
        if len(set(mapped)) != len(mapped):
            raise ValueError("CR3BP catalog fields contain aliases for one column")
        normalized["fields"] = mapped
        if rows is not None:
            converted = []
            for row in rows:
                if isinstance(row, Mapping):
                    converted.append([row.get(old) for old in fields])
                else:
                    converted.append(list(row))
            normalized["data"] = converted
    return normalized


def _catalog_row_identity(record: Mapping[str, Any], row_index: int | None) -> dict[str, Any]:
    identity: dict[str, Any] = {"row_index": row_index}
    fields, rows = record.get("fields"), record.get("data")
    if row_index is not None and isinstance(fields, (list, tuple)) and isinstance(rows, (list, tuple)):
        if 0 <= row_index < len(rows) and isinstance(rows[row_index], (list, tuple)):
            selected = dict(zip(fields, rows[row_index], strict=False))
            for key in ("id", "row_id", "orbit_id", "member_id", "index"):
                if key in selected:
                    identity[key] = selected[key]
    for key in ("row_id", "orbit_id", "member_id"):
        if key in record:
            identity[key] = record[key]
    return identity


def _catalog_provenance(
    record: Mapping[str, Any],
    *,
    row_index: int | None,
    request: Mapping[str, Any] | str | None,
    source_sha256: str | None,
    rights: str | None,
) -> dict[str, Any]:
    signature = record.get("signature") if isinstance(record.get("signature"), Mapping) else {}
    request_value = request if request is not None else record.get("request", signature.get("request"))
    digest = source_sha256 or record.get("source_sha256") or record.get("raw_sha256") or signature.get("sha256")
    if digest is not None:
        digest = str(digest).lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("source_sha256 must be a 64-character hexadecimal digest")
        digest_kind = "provided_source_bytes"
    else:
        digest = canonical_digest(record)
        digest_kind = "canonical_record_fallback"
    api_version = signature.get("version", record.get("api_version"))
    source = signature.get("source", record.get("source", "unspecified"))
    source_rights = rights if rights is not None else record.get("source_rights", record.get("rights"))
    complete = bool(
        request_value is not None
        and signature
        and api_version is not None
        and (source_sha256 or record.get("source_sha256") or record.get("raw_sha256") or signature.get("sha256"))
        and row_index is not None
        and source_rights is not None
    )
    return {
        "source": str(source),
        "request": request_value,
        "api_signature": dict(signature),
        "api_version": api_version,
        "source_sha256": digest,
        "source_digest_kind": digest_kind,
        "row_identity": _catalog_row_identity(record, row_index),
        "source_rights": source_rights,
        "complete": complete,
        "interpretation": "Complete provenance requires a frozen request, API signature/version, raw-source digest, row identity and rights note.",
    }


def _catalog_from_public(value: Mapping[str, Any]) -> CR3BPCatalogOrbit:
    if isinstance(value, CR3BPCatalogOrbit):
        return value
    if isinstance(value, Mapping) and "data" in value and isinstance(value["data"], Mapping):
        value = value["data"]
    if "catalog" in value and isinstance(value["catalog"], Mapping):
        value = value["catalog"]
    if not isinstance(value, Mapping):
        raise ValueError("Expected CR3BPCatalogOrbit or catalog mapping")
    system_data = value.get("system")
    if not isinstance(system_data, Mapping):
        raise ValueError("Catalog mapping is missing system constants")
    system = CR3BPSystem(
        name=str(system_data.get("name", "catalog_earth_moon")),
        distance_km=float(system_data["distance_km"]),
        mu=float(system_data["mu"]),
        mean_motion_rad_s=float(system_data["mean_motion_rad_s"]),
    )
    return CR3BPCatalogOrbit(
        source=str(value.get("source", "unspecified")),
        family=str(value.get("family", "unspecified")),
        branch=str(value.get("branch", "unspecified")),
        libration_point=str(value.get("libration_point", "unspecified")),
        row_index=value.get("row_index"),
        state_nd=tuple(float(item) for item in value["state_nd"]),
        jacobi=float(value["jacobi"]),
        period_nd=float(value["period_nd"]),
        stability=None if value.get("stability") is None else float(value["stability"]),
        system=system,
        length_unit_km=float(system.distance_km),
        time_unit_s=float(1.0 / system.mean_motion_rad_s),
    )


def verify_catalog_orbit(
    orbit: CR3BPCatalogOrbit | Mapping[str, Any],
    *,
    samples: int = 257,
    closure_position_tolerance_km: float = 5.0,
    closure_velocity_tolerance_km_s: float = 1e-4,
    jacobi_tolerance: float = 1e-7,
) -> dict[str, Any]:
    """Independently check a frozen catalog row in its own normalization."""

    catalog = _catalog_from_public(orbit)
    if not isinstance(samples, int) or samples < 9 or samples > 4097:
        raise ValueError("samples must be an integer between 9 and 4097")
    state = catalog.state_km_s()
    period = catalog.period_s
    final, phi = independent_variational_solution(
        state,
        period,
        system=catalog.system,
        rtol=3e-12,
        atol=2e-12,
    )
    states = propagate_states(state, np.linspace(0.0, period, samples), system=catalog.system)
    jacobi = cr3bp_jacobi_diagnostics(states, system=catalog.system)
    physical = _physical_checks(states, system=catalog.system)
    initial_c = float(jacobi["initial"])
    closure_position = float(np.linalg.norm(final[:3] - state[:3]))
    closure_velocity = float(np.linalg.norm(final[3:] - state[3:]))
    catalog_jacobi_error = float(initial_c - catalog.jacobi)
    checks = {
        "state_finite": bool(np.isfinite(state).all()),
        "period_positive": bool(np.isfinite(period) and period > 0.0),
        "catalog_jacobi": {
            "catalog": float(catalog.jacobi),
            "recomputed": initial_c,
            "absolute_error": abs(catalog_jacobi_error),
            "pass": abs(catalog_jacobi_error) <= jacobi_tolerance,
        },
        "closure": {
            "position_km": closure_position,
            "velocity_km_s": closure_velocity,
            "position_pass": closure_position <= closure_position_tolerance_km,
            "velocity_pass": closure_velocity <= closure_velocity_tolerance_km_s,
        },
        "jacobi_drift": {
            **jacobi,
            "pass": jacobi["max_absolute_change"] <= jacobi_tolerance,
        },
        "physical": physical,
        "stm_finite": bool(np.isfinite(phi).all()),
    }
    all_checks_pass = bool(
        checks["state_finite"]
        and checks["period_positive"]
        and checks["catalog_jacobi"]["pass"]
        and checks["closure"]["position_pass"]
        and checks["closure"]["velocity_pass"]
        and checks["jacobi_drift"]["pass"]
        and checks["physical"]["collision_free_at_samples"]
        and checks["stm_finite"]
    )
    return {
        "schema": "oel.periodic_catalog_verification.v1",
        "source": catalog.source,
        "family": catalog.family,
        "branch": catalog.branch,
        "libration_point": catalog.libration_point,
        "row_index": catalog.row_index,
        "checks": checks,
        "all_checks_pass": all_checks_pass,
        "status": "verified" if all_checks_pass else "review_required",
        "limitations": [
            "This is an ideal CR3BP numerical check of the frozen row, not a second force-model validation.",
            "A catalog label or numerical closure does not establish a spacecraft's adherence or mission intent.",
            "A sampled minimum distance is not a continuous collision guarantee.",
        ],
    }


def ingest_jpl_catalog(
    record: Mapping[str, Any],
    *,
    row_index: int | None = None,
    request: Mapping[str, Any] | str | None = None,
    source_sha256: str | None = None,
    rights: str | None = None,
    expected_system: CR3BPSystem | None = None,
    verify: bool = True,
    require_jpl_signature: bool = False,
) -> dict[str, Any]:
    """Ingest one caller-frozen JPL row without performing network I/O.

    The existing catalog owner performs all scale and row parsing.  This
    wrapper normalizes common JPL aliases, preserves branch/family labels and
    records provenance completeness.  Missing raw-source metadata is retained
    as ``review_required`` rather than being invented.
    """

    normalized = _normalise_catalog_record(record)
    signature = normalized.get("signature") if isinstance(normalized.get("signature"), Mapping) else {}
    source_text = " ".join(str(value) for value in (signature.get("source"), normalized.get("source")))
    if require_jpl_signature and "jpl" not in source_text.lower():
        raise ValueError("Catalog record is not identified as a JPL source")
    catalog = load_cr3bp_catalog_orbit(normalized, row_index=row_index, expected_system=expected_system)
    provenance = _catalog_provenance(
        normalized,
        row_index=catalog.row_index,
        request=request,
        source_sha256=source_sha256,
        rights=rights,
    )
    verification = verify_catalog_orbit(catalog) if verify else None
    active_comparison = None
    try:
        from sim.dynamics.orbit.cr3bp_verification import compare_system_constants

        active_comparison = compare_system_constants(
            {
                "distance_km": catalog.system.distance_km,
                "mu": catalog.system.mu,
                "mean_motion_rad_s": catalog.system.mean_motion_rad_s,
            },
            system=SYSTEM,
        )
    except (TypeError, ValueError):
        active_comparison = {"match": False, "interpretation": "Unable to compare catalog and active constants"}
    catalog_data = catalog.to_public_dict()
    catalog_data["branch_normalized"] = _normalise_branch_label(catalog.branch, catalog.libration_point)
    data = {
        "schema": CATALOG_SCHEMA,
        "catalog": catalog_data,
        "provenance": provenance,
        "normalization": {
            "state": "nondimensional rotating barycentric state from catalog",
            "physical_state_units": ["km", "km/s"],
            "period_units": "seconds after catalog time-unit conversion",
            "length_unit_km": catalog.length_unit_km,
            "time_unit_s": catalog.time_unit_s,
            "velocity_unit_km_s": catalog.length_unit_km / catalog.time_unit_s,
            "active_model_constants_match": None if active_comparison is None else active_comparison["match"],
            "active_model_eligible": bool(active_comparison is not None and active_comparison["match"]),
            "active_model_eligibility": (
                "eligible"
                if active_comparison is not None and active_comparison["match"]
                else "catalog-only normalization; do not mix with active constants"
            ),
        },
        "branch": catalog.branch,
        "family": catalog.family,
        "branch_normalized": catalog_data["branch_normalized"],
        "verification": verification,
        "status": "accepted"
        if provenance["complete"] and verification is not None and verification["all_checks_pass"]
        else "review_required",
        "limitations": [
            "No remote request is made; the caller must freeze and hash the source response.",
            "Catalog normalization and ideal-CR3BP checks do not establish ephemeris, covariance, or tracking accuracy.",
            "The provider's branch label is preserved but not treated as proof of a dynamical resonance or spacecraft behavior.",
        ],
    }
    return {"data": data, "sha256": canonical_digest(data)}


def ingest_catalog_orbit(record: Mapping[str, Any], **kwargs) -> dict[str, Any]:
    """Provider-neutral alias for :func:`ingest_jpl_catalog`."""

    return ingest_jpl_catalog(record, **kwargs)


def catalog_trajectory(orbit: CR3BPCatalogOrbit | Mapping[str, Any]):
    """Rebuild a trajectory from a catalog row in its own scale bundle."""

    catalog = _catalog_from_public(orbit)
    period = catalog.period_s
    scale = _scale(catalog.system)
    solution = _propagate(catalog.state_nd, catalog.period_nd, system=catalog.system)

    def sample(seconds):
        values = np.asarray(seconds, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Trajectory sample times must be finite")
        result = solution(np.remainder(values, period) * catalog.system.mean_motion_rad_s).T * scale
        return result if values.ndim else result.reshape(6)

    return sample


def _normalise_branch_label(branch: str, libration_point: str) -> str | None:
    branch_text = str(branch).strip().upper().replace("-", "_").replace(" ", "_")
    libr = str(libration_point).strip().upper().replace("L", "")
    if branch_text in {"N", "S"} and libr in {"1", "2"}:
        return f"L{libr}_{branch_text}"
    if branch_text.startswith("L") and branch_text in BRANCHES:
        return branch_text
    return None


def build_catalog_index(
    records: Sequence[Mapping[str, Any]],
    *,
    source: str = "JPL Three-Body Periodic Orbits API",
    verify: bool = True,
) -> dict[str, Any]:
    """Build a compact index from caller-frozen catalog responses."""

    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("records must be a nonempty sequence of catalog mappings")
    entries = []
    for record in records:
        ingested = ingest_jpl_catalog(record, verify=verify)
        data = ingested["data"]
        catalog = data["catalog"]
        entries.append(
            {
                "member_sha256": ingested["sha256"],
                "source": catalog["source"],
                "family": catalog["family"],
                "branch": catalog["branch"],
                "branch_normalized": data["branch_normalized"],
                "libration_point": catalog["libration_point"],
                "row_index": catalog["row_index"],
                "period_s": catalog["period_s"],
                "jacobi": catalog["jacobi"],
                "status": data["status"],
                "provenance_complete": data["provenance"]["complete"],
                "verification_pass": None if data["verification"] is None else data["verification"]["all_checks_pass"],
            }
        )
    entries.sort(
        key=lambda row: (row["family"], row["branch"], row["row_index"] if row["row_index"] is not None else -1)
    )
    data = {
        "schema": "oel.periodic_catalog_index.v1",
        "source": source,
        "entries": entries,
        "limitations": "Index preserves provider labels and provenance status; it does not imply all rows are dynamically verified.",
    }
    return {"data": data, "sha256": canonical_digest(data)}
