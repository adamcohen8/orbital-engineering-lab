"""Evaluate a named scenario sensor at one WGS84 point or coverage cell center."""

from dataclasses import asdict

import numpy as np

from sim.analysis.event_refinement import availability_intervals, refine_availability_transitions
from sim.analysis.global_coverage import (
    _ANGULAR_TOLERANCE_RAD,
    _RANGE_TOLERANCE_KM,
    _prepare_ecef_state,
)
from sim.analysis.healpix import cached_healpix_wgs84_centers
from sim.analysis.observer_target_geometry import evaluate_surface_targets_ecef
from sim.utils.geodesy import WGS84_A_KM, WGS84_B_KM, geodetic_to_ecef_km


def evaluate_sensor_gate(gate, config, history, frame_context, *, cell_windows=None, source_digest=None):
    if history.attitude_quat_bn is None or history.attitude_source_kind != "achieved":
        raise ValueError("Access-chain sensor gates require retained achieved attitude.")
    if gate.cell_index is None:
        target = geodetic_to_ecef_km(gate.latitude_deg, gate.longitude_deg, 0.0)
        normal = target / np.square([WGS84_A_KM, WGS84_A_KM, WGS84_B_KM])
        targets = target[None, :]
        normals = (normal / np.linalg.norm(normal))[None, :]
    else:
        cell = cached_healpix_wgs84_centers(config["order"], np.asarray([gate.cell_index], dtype=np.int64))
        targets, normals = cell.ecef_km, cell.outward_normal_ecef
    mounting = np.asarray(config.get("quat_body_from_sensor", [1, 0, 0, 0]), dtype=float)
    half_angle = np.deg2rad(float(config["half_angle_deg"]))
    max_range = config.get("max_range_km")
    # Point and HEALPix gates share the same WGS84 surface-target kernel.  A
    # point gate used to force the reference implementation, which made the
    # access-chain selector misleading and left the most common exact-target
    # route outside the native coverage contract.  Preserve an explicit
    # ``numeric_backend="python"`` comparison, but otherwise honor the
    # resolved coverage selector for both target forms.
    backend = config.get("numeric_backend", "rust")

    def geometry(observer, boresight):
        result = evaluate_surface_targets_ecef(
            observer_ecef_km=observer, boresight_ecef=boresight,
            target_ecef_km=targets, target_outward_normal_ecef=normals,
            half_angle_rad=half_angle, max_range_km=max_range, numeric_backend=backend,
        )
        return bool(result.available[0])

    times = history.times_s
    positions, boresights = _prepare_ecef_state(
        times, history.position_eci_km, history.attitude_quat_bn, mounting, frame_context,
        numeric_backend=backend,
    )
    available = []
    mask = None
    if backend == "rust" and len(positions) > 1 and positions.shape == boresights.shape:
        from sim.rust_coverage_backend import try_surface_targets_tile

        # The scalar entry point checks the fixed WGS84 target, normal, cone
        # and range. Keep its per-row NumPy norm check too, including rounding
        # at the unit-vector threshold. Replay suspect rows in scalar order
        # so bad evidence produces the same first error and message.
        available.append(geometry(positions[0], boresights[0]))
        if (
            np.all(np.isfinite(positions[1:]))
            and np.all(np.isfinite(boresights[1:]))
            and all(abs(float(np.linalg.norm(axis)) - 1.0) <= 1.0e-10 for axis in boresights[1:])
        ):
            mask = try_surface_targets_tile(
                positions[1:], targets, normals, boresights[1:], half_angle,
                None if max_range is None else float(max_range),
                _ANGULAR_TOLERANCE_RAD, _RANGE_TOLERANCE_KM,
            )
    if mask is None:
        start = len(available)
        available.extend(geometry(pos, axis) for pos, axis in zip(positions[start:], boresights[start:], strict=True))
    else:
        available.extend(mask[:, 0].tolist())

    def evaluate(time):
        state = history.state_at(time)
        pos, axis = _prepare_ecef_state(
            np.asarray([time]), state.position_eci_km[None, :],
            state.attitude_quat_bn[None, :], mounting, frame_context,
            numeric_backend=backend,
        )
        passes = geometry(pos[0], axis[0])
        return passes, "available" if passes else "not_covered"

    windows = cell_windows
    if windows is None:
        reasons = ["available" if passes else "not_covered" for passes in available]
        transitions = ()
        if "transition_time_tolerance_s" in config:
            transitions = refine_availability_transitions(
                times, np.asarray(available), reasons, evaluator_at_time=evaluate,
                time_tolerance_s=float(config["transition_time_tolerance_s"]),
                max_iterations=config["transition_max_iterations"], numeric_backend=backend,
            )
        windows = [asdict(row) for row in availability_intervals(
            times, np.asarray(available), reasons, transitions=transitions,
        )]
    return {
        "times_s": times.tolist(),
        "available": available,
        "windows": windows,
        "provenance": {
            **asdict(gate), "sensor_id": config["sensor_id"], "source_object_id": history.object_id,
            "target_kind": "wgs84_surface_point" if gate.cell_index is None else "healpix_cell_center",
            "target_ecef_km": targets[0].tolist(),
            "coverage_semantic_sha256": source_digest,
            "state_provider_id": history.state_provider_id,
            "attitude_provider_id": history.attitude_provider_id,
            "refinement_source": history.refinement_source,
        },
    }
