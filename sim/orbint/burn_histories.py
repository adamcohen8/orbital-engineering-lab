"""Compare bounded continuous and pulsed, fixed-direction spacecraft histories."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2

from sim.actuators.physical import _mass_flow_kg_s
from sim.core.models import Command, StateTruth
from sim.dynamics.model import OrbitalAttitudeDynamics
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.augmented_dynamics import canonical_digest
from sim.estimation.measurement_evidence import PV
from sim.estimation.physical_observability import analyze_physical_observability
from sim.estimation.uncertainty_propagation import JointUncertaintyForecast, build_uncertainty_packet
from sim.estimation.weighting import prepare_covariance_whitener
from sim.orbital_calculator.core import rocket_equation_delta_v

from .competition import _fields, _number
from .delivery import _open, _seal
from .force_properties import _numbers

SCHEMA = "oel.orbint.burn_histories.v1"


def _trajectory(initial, times, windows, isp, acceleration, mass):
    """ONP with fixed ECI +Y thrust. Mass normalization cancels from the orbit."""
    dynamics = OrbitalAttitudeDynamics(
        EARTH_MU_KM3_S2,
        np.eye(3),
        propagate_attitude=False,
        orbit_substep_s=5.0,
        orbit_propagator=OrbitPropagator(model="two_body", integrator="rk4", numeric_backend="rust"),
    )
    state = StateTruth(initial[:3].copy(), initial[3:].copy(), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), mass, 0.0)
    thrust = (0.0, mass * acceleration, 0.0)
    flow = _mass_flow_kg_s(thrust, isp)
    if flow * sum(b - a for a, b in windows) >= mass:
        raise ValueError("Candidate exceeds available mass")
    active = Command(mode_flags=dict(physical_force_eci_n=thrust, mass_flow_kg_s=flow))
    switches = {t for w in windows for t in w}
    clock = set(times)
    values = []
    masses = []
    t = 0.0
    for end in sorted(clock | switches):
        if end > t:
            on = any(a <= t < b for a, b in windows)
            state = dynamics.step(state, active if on else Command.zero(), {}, float(end - t))
        t = end
        if t in clock:
            values.extend([*state.position_eci_km, *state.velocity_eci_km_s])
            masses.append(float(state.mass_kg))
    dv = rocket_equation_delta_v(isp, mass / state.mass_kg).delta_v_m_s
    return np.array(values), masses, dv


def _inputs(q):
    _fields(
        q,
        "initial_state times_s measurement_ids states covariance isp_s histories acceleration_grid_m_s2 mass_telemetry delta_chi2",
    )
    n = len(q["times_s"])
    times = _numbers(q["times_s"], (n,))
    if not 3 <= n <= 96 or times[0] < 0 or times[-1] > 7200 or np.any(np.diff(times) <= 0):
        raise ValueError("Need increasing tracking epochs over at most two hours")
    ids = q["measurement_ids"]
    if (
        len(ids) != n
        or not isinstance(ids, list)
        or any(not isinstance(i, str) or not i.strip() for i in ids)
        or len(set(ids)) != n
    ):
        raise ValueError("Need unique measurement IDs")
    y = _numbers(q["states"], (n, 6)).ravel()
    cov = q["covariance"]
    cov = np.diag(_numbers(cov, (6 * n,))) if np.ndim(cov) == 1 else _numbers(cov, (6 * n, 6 * n))
    initial = _numbers(q["initial_state"], (6,))
    grid = q["acceleration_grid_m_s2"]
    values = _numbers(grid, (len(grid),))
    if not 3 <= len(grid) <= 65 or np.any(np.diff(values) <= 0) or values[0] != 0.0:
        raise ValueError("Bounded increasing acceleration grid must include passive zero")
    if _number(q["isp_s"]) <= 0 or not 0 < _number(q["delta_chi2"]) <= 100:
        raise ValueError("Positive specific impulse and comparison threshold required")
    histories = q["histories"]
    if not isinstance(histories, dict) or not 1 <= len(histories) <= 16:
        raise ValueError("Declare 1 to 16 timing alternatives")
    for name, w in histories.items():
        if not isinstance(name, str) or not name.strip() or not 1 <= len(w) <= 32:
            raise ValueError("Expected named nonempty operating windows")
        pairs = _numbers(w, (len(w), 2))
        if (
            pairs[0, 0] < 0
            or pairs[-1, 1] >= times[-1]
            or np.any(pairs[:, 1] <= pairs[:, 0])
            or np.any(pairs[1:, 0] < pairs[:-1, 1])
        ):
            raise ValueError("Ordered disjoint windows need subsequent observations")
    telemetry = q["mass_telemetry"]
    if telemetry is not None:
        _fields(telemetry, "id time_s initial_mass_kg sigma_kg")
        if (
            not isinstance(telemetry["id"], str)
            or not telemetry["id"].strip()
            or telemetry["id"] in ids
            or _number(telemetry["time_s"]) != 0
            or not 0 < _number(telemetry["sigma_kg"]) < _number(telemetry["initial_mass_kg"])
        ):
            raise ValueError("Require distinct initial mass telemetry with uncertainty")
    return initial, times, y, cov


def infer_burns(request):
    request = deepcopy(request)
    initial, times, y, cov = _inputs(request)
    digest = canonical_digest(request)
    factor = prepare_covariance_whitener(cov, dimension=y.size)
    ids = [f"{i}/{k}" for i in request["measurement_ids"] for k in PV]
    packet = build_uncertainty_packet(
        forecast=JointUncertaintyForecast(cov, "cartesian_measurement"), metadata=dict(order=ids)
    )
    telemetry = request["mass_telemetry"]
    mass = telemetry["initial_mass_kg"] if telemetry else 1.0
    grid = request["acceleration_grid_m_s2"]
    trials = []
    designs = {}
    for name, w in request["histories"].items():

        def simulate(a, windows=w):
            return _trajectory(initial, times, windows, request["isp_s"], a, mass)

        group = []
        for a in grid:
            prediction, masses, dv = simulate(a)
            z = solve_triangular(factor, y - prediction, lower=True)
            group.append(
                dict(
                    history=name,
                    initial_acceleration_m_s2=a,
                    integrated_dv_m_s=dv,
                    mass_fraction=(np.array(masses) / mass).tolist(),
                    chi2=float(z @ z),
                )
            )
        trials.extend(group)
        best = min(group, key=lambda r: r["chi2"])
        a = best["initial_acceleration_m_s2"]
        step = max(a, grid[1]) * 1e-3
        lo = max(0.0, a - step)
        hi = min(grid[-1], a + step)
        derivative = (simulate(hi)[0] - simulate(lo)[0]) / (hi - lo)
        common = dict(
            row_ids=ids,
            model=dict(history=name, windows_s=w, axis="ECI +Y", isp_s=request["isp_s"]),
            source_digest=digest,
            u2_packet=packet,
        )
        acceleration = analyze_physical_observability(
            dict(
                common,
                parameter_names=["initial_acceleration"],
                parameter_units=["m/s2"],
                parameter_scales=[grid[-1]],
                design=derivative[:, None].tolist(),
            )
        )
        constraints = []
        if telemetry:
            constraints = [
                dict(
                    id="initial_mass",
                    kind="independent",
                    parameter_names=["mass_kg"],
                    design=[[1.0]],
                    row_ids=[telemetry["id"]],
                    source=telemetry["id"],
                    measurement_covariance=[telemetry["sigma_kg"] ** 2],
                )
            ]
        scale = analyze_physical_observability(
            dict(
                common,
                parameter_names=["thrust_N", "mass_kg"],
                parameter_units=["N", "kg"],
                parameter_scales=[mass * grid[-1], mass],
                design=np.column_stack([derivative / mass, -a * derivative / mass]).tolist(),
                constraints=constraints,
            )
        )
        designs[name] = dict(acceleration=acceleration, scale=scale, linearization_m_s2=a)
    minimum = min(r["chi2"] for r in trials)
    kept = [r for r in trials if r["chi2"] <= minimum + request["delta_chi2"]]
    histories = sorted({r["history"] for r in kept})
    reasons = []
    if chi2.sf(minimum, len(y) - 1) < 0.001:
        reasons.append("inadequate_fit")
    if any(r["initial_acceleration_m_s2"] in (0.0, grid[-1]) for r in kept):
        reasons.append("grid_edge_or_passive")
    if any(not designs[h]["acceleration"]["data_only"]["full_parameter_rank"] for h in histories):
        reasons.append("unobservable")

    def bounds(items):
        items = list(items)
        return [min(items), max(items)]

    resolved = not reasons and len(histories) == 1
    scale_known = bool(
        not reasons
        and telemetry
        and mass > telemetry["sigma_kg"] * np.sqrt(request["delta_chi2"])
        and all(
            designs[h]["scale"]["constrained_data"]["physical_full_rank_after_nuisance_projection"] for h in histories
        )
    )
    mass_interval = force_interval = None
    if scale_known:
        # Combine the retained acceleration grid with an explicit telemetry envelope.
        radius = float(telemetry["sigma_kg"] * np.sqrt(request["delta_chi2"]))
        scales = (mass - radius, mass + radius)
        mass_interval = [bounds(s * r["mass_fraction"][i] for r in kept for s in scales) for i in range(len(times))]
        force_interval = bounds(s * r["initial_acceleration_m_s2"] for r in kept for s in scales)
    from sim.numeric_backend import orbit_binary_identity

    return _seal(
        dict(
            schema=SCHEMA,
            propagation=dict(model="two_body", integrator="rk4", backend="rust", binary=orbit_binary_identity()),
            source_sha256=digest,
            uncertainty=packet,
            observability=designs,
            grid=trials,
            histories=request["histories"],
            times_s=times.tolist(),
            compatible_histories=histories if not reasons else [],
            supported_windows_s=request["histories"][histories[0]] if resolved else None,
            acceleration_m_s2=None if reasons else bounds(r["initial_acceleration_m_s2"] for r in kept),
            integrated_dv_m_s=None if reasons else bounds(r["integrated_dv_m_s"] for r in kept),
            thrust_N=force_interval,
            mass_history_kg=mass_interval,
            scale_family=None
            if scale_known
            else "Scaling initial mass, thrust and flow together leaves motion unchanged.",
            limitations=reasons,
            scope="Envelopes over supplied grid points under fixed specific impulse and ECI +Y direction.",
            intent_established=False,
            calibrated=False,
        )
    )


def verify_burns(request, receipt, *, expected_sha256):
    if not expected_sha256:
        raise ValueError("Pin the original receipt")
    _open(receipt, SCHEMA, expected_sha256)
    if infer_burns(request)["sha256"] != expected_sha256:
        raise ValueError("Burn history replay mismatch")
    return True
