"""Non-Earth clocks and frame-aware trajectory attachments."""

from __future__ import annotations

import math

import numpy as np

from .codec import _bytes, _digest
from .engineering import _Writer


def export_three_body(
    destination,
    *,
    system,
    times_s,
    states_rotating_km_s,
    reference_time_s,
    reference_angle_rad,
    object_id,
    plane="xy",
    slice_km=0.0,
    bounds_km=None,
    resolution=101,
    member=None,
    burns=(),
):
    """One OEL rotating barycentric history. No Earth ephemeris or shared tracer constant."""
    from sim.dynamics.orbit import cr3bp_research as cr
    from sim.dynamics.orbit.cr3bp import cr3bp_system

    model = cr3bp_system(system)
    times = np.asarray(times_s, dtype=float)
    states = np.asarray(states_rotating_km_s, dtype=float)
    if (
        times.ndim != 1
        or not 2 <= times.size <= 10000
        or states.shape != (len(times), 6)
        or not np.all(np.diff(times) > 0)
    ):
        raise ValueError("Expected ordered CR3BP epochs and six-component states")
    if not 16 <= resolution <= 401:
        raise ValueError("Select a resolution from 16 through 401")
    opts = dict(system=model, reference_time_s=reference_time_s, reference_angle_rad=reference_angle_rad)
    inertial = cr.transform_cr3bp_state(states, times, **opts)
    back = cr.transform_cr3bp_state(inertial, times, source_axes="inertial", target_axes="rotating", **opts)
    if not np.allclose(back, states, rtol=1e-13, atol=1e-8):
        raise ValueError("CR3BP state round trip failed")
    jacobi = cr.cr3bp_jacobi_constant(states, system=model)
    u, v, field = cr.cr3bp_zero_velocity_grid(
        float(jacobi[0]), plane=plane, slice_km=slice_km, bounds_km=bounds_km, resolution=resolution, system=model
    )
    context = dict(
        role="ideal CR3BP",
        clock="model seconds",
        system=system,
        origin="barycenter",
        object_id=object_id,
        reference_time_s=reference_time_s,
        reference_angle_rad=reference_angle_rad,
        mu=model.mu,
        distance_km=model.distance_km,
        mean_motion_rad_s=model.mean_motion_rad_s,
        libration_km={k: v.tolist() for k, v in cr.cr3bp_libration_points(system=model).items()},
        fixed_jacobi=float(jacobi[0]),
        plane=plane,
        slice_km=slice_km,
        units={"states": "km and km/s", "jacobi": "dimensionless"},
        limitation="Negative on this slice excludes coast motion there only",
    )
    source = _digest(_bytes([context, times.tolist(), states.tolist(), burns]))
    out = _Writer(source, (float(times[0]), float(times[-1])), context)
    # Cache 2 Omega once. Each frame uses its own constant, including during thrust.
    potential = field + float(jacobi[0])
    out.add(
        "slice",
        float(times[0]),
        dict(
            u_km=u[0].tolist(),
            v_km=v[:, 0].tolist(),
            twice_potential=np.where(np.isfinite(potential), potential, None).tolist(),
        ),
    )
    for t, x, y, c in zip(times, states, inertial, jacobi):
        out.add(
            "three_body", float(t), dict(rotating=x.tolist(), inertial=y.tolist(), jacobi=float(c), object_id=object_id)
        )
    last = times[0]
    for burn in burns:
        if burn["start_s"] < last or burn["end_s"] > times[-1]:
            raise ValueError("Overlapping or out-of-range burn")
        last = burn["end_s"]
        out.add("burn", burn["start_s"], burn, end=last)
    if member is not None:
        from sim.estimation.periodic_orbits import trajectory, verify_member

        report = verify_member(member)
        if not report["all_checks_pass"] or model.name != "earth_moon":
            raise ValueError("Unverified or incompatible periodic orbit")
        phase = np.linspace(0.0, report["period_s"], 513)
        out.add(
            "periodic",
            float(times[0]),
            dict(verification=report, phase_s=phase.tolist(), rotating=trajectory(member)(phase).tolist()),
        )
    return out.save(destination)


def export_encounters(product, destination, *, expected_sha256, participants):
    """Inspect a pinned mission evaluation, with ordered vehicle IDs for each event."""
    from sim.dynamics.planetary.resources import semantic_digest

    if product["schema"] != "oel.planetary_encounter_solution.v1" or semantic_digest(product) != expected_sha256:
        raise ValueError("Planetary product mismatch")
    env = product["environment_sha256"]
    context = dict(
        role="encounter epochs only",
        axes="J2000",
        clock="TAI_seconds",
        environment_sha256=env,
        problem_sha256=product["problem_sha256"],
        converged=product["converged"],
    )
    out = _Writer(expected_sha256, (0.0, max(e["elapsed_s"] for e in product["encounters"])), context)
    for oid, r in product["releases"].items():
        out.add("release", r["elapsed_s"], dict(object_id=oid, **r))
    for e in product["encounters"]:
        t = e["elapsed_s"]
        ids = participants[e["name"]]
        if len(ids) not in (1, 2) or set(ids) != set(e["handoffs"]) or len(set(ids)) != len(ids):
            raise ValueError("Ambiguous participating vehicles")
        states = []
        clock = None
        for oid in ids:
            p = e["handoffs"][oid]
            if (
                p["object_id"] != oid
                or p["axes"] != "J2000"
                or p["environment_sha256"] != env
                or p["elapsed_tai_s"] != t
                or t < product["releases"][oid]["elapsed_s"]
            ):
                raise ValueError("Invalid planetary state or release epoch")
            if (
                not p["ephemeris_sha256"]
                or p["ephemeris_sha256"] != context.setdefault("ephemeris_sha256", p["ephemeris_sha256"])
                or p["initial_jd_utc"] != context.setdefault("initial_jd_utc", p["initial_jd_utc"])
            ):
                raise ValueError("Mixed ephemerides or epochs")
            frame = (p["destination_center_id"], p["tdb_seconds_past_j2000"])
            if clock is not None and frame != clock:
                raise ValueError("Missing common transform")
            clock = frame
            if semantic_digest({k: v for k, v in p.items() if k != "sha256"}) != p["sha256"]:
                raise ValueError("Changed handoff packet")
            state = np.asarray(p["state_km_km_s"])
            if state.shape != (6,) or not np.isfinite(state).all():
                raise ValueError("Missing position or velocity")
            states.append(state)
            out.add("handoff", t, dict(event=e["name"], **p))
        relative = states[0] - states[1] if len(states) > 1 else states[0]
        if not np.allclose(relative, e["relative_state_km_km_s"], rtol=0, atol=1e-8) or not all(
            math.isclose(float(np.linalg.norm(part)), expected, rel_tol=1e-12, abs_tol=1e-8)
            for part, expected in ((relative[:3], e["range_km"]), (relative[3:], e["relative_speed_km_s"]))
        ):
            raise ValueError("Encounter state disagreement")
        out.add(
            "encounter",
            t,
            dict(**{k: v for k, v in e.items() if k != "handoffs"}, participants=list(ids), center_id=clock[0]),
        )
    return out.save(destination)
