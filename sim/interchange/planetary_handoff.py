"""Content-bound Cartesian handoffs between physical centers on a common clock."""

from __future__ import annotations

import numpy as np

from sim.dynamics.orbit.frame_time import (
    Epoch,
    FrameTimeError,
    FrameTransformContext,
    TimeScale,
    epoch_julian_date,
    state_transform_matrix,
    tai_minus_utc,
)
from sim.dynamics.planetary.frames import _planetary_tai_seconds
from sim.dynamics.planetary.resources import semantic_digest

SCHEMA = "oel.planetary_handoff.v1"


def _vector(value):
    state = np.asarray(value, dtype=float)
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise ValueError("Handoff requires six finite geometric J2000 components in km and km/s")
    return state


def center_state(plan, center_id, elapsed_s):
    if type(center_id) is not int or center_id <= 0:
        raise ValueError("Expected a positive integer physical center ID")
    if not np.isfinite(elapsed_s) or not 0 <= elapsed_s <= plan.environment.duration_s:
        raise ValueError("Handoff epoch outside scenario")
    native = getattr(plan.native, "base", plan.native)
    if not hasattr(native, "center_state"):
        raise ValueError("Planetary center states require rebuilding rust/oel-orbit")
    return np.asarray(native.center_state(center_id, elapsed_s))


def translate_state(plan, state, source_center_id, destination_center_id, elapsed_s):
    """Translate position and velocity at exactly one dynamical epoch."""
    source = center_state(plan, source_center_id, elapsed_s)
    destination = center_state(plan, destination_center_id, elapsed_s)
    return _vector(state) + (source - destination)


def export_planetary_handoff(plan, *, object_id, state, mass_kg, elapsed_s, destination_center_id):
    """Export a primary-relative propagated state into a destination-centered packet."""
    env = plan.environment
    if not isinstance(object_id, str) or not object_id or not np.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError("Expected an object identity and positive finite mass")
    if plan.object_id is not None and object_id != plan.object_id:
        raise ValueError("Handoff object identity differs from the planetary force plan")
    local = translate_state(plan, state, env.body.center_id, destination_center_id, elapsed_s)
    expected_mass = plan.native.mass_at(elapsed_s) if plan.schedule else plan.mass_kg
    if mass_kg != expected_mass:
        raise ValueError("Handoff mass differs from the vehicle burn schedule")
    ephemeris = env.ephemeris
    data = {
        "schema": SCHEMA,
        "object_id": object_id,
        "source_center_id": env.body.center_id,
        "destination_center_id": destination_center_id,
        "initial_jd_utc": env.initial_jd_utc,
        "elapsed_tai_s": float(elapsed_s),
        "tdb_seconds_past_j2000": env.gravity_frame.elapsed_tdb_s(elapsed_s),
        "axes": "J2000",
        "source_state_km_km_s": _vector(state).tolist(),
        "state_km_km_s": local.tolist(),
        "mass_kg": float(mass_kg),
        "environment_sha256": env.digest,
        "ephemeris_sha256": ephemeris.receipt.sha256 if ephemeris else None,
    }
    return {**data, "sha256": semantic_digest(data)}


def verify_planetary_handoff(plan, packet):
    """Recompute the translation against the current resource bytes and original clock."""
    plan.environment.verify_resources()
    expected = export_planetary_handoff(
        plan,
        object_id=packet["object_id"],
        state=packet["source_state_km_km_s"],
        mass_kg=packet["mass_kg"],
        elapsed_s=packet["elapsed_tai_s"],
        destination_center_id=packet["destination_center_id"],
    )
    if packet != expected:
        raise ValueError("Planetary handoff content, epoch, environment, or translated state mismatch")
    return expected


def planetary_epoch(frame, elapsed_s):
    # OEL Epoch uses seconds from 1970 TAI. Frame initial_tt_s is measured
    # from J2000 TT. Converting through TAI preserves leap seconds across a leg.
    tai = _planetary_tai_seconds(frame.initial_tt_s, elapsed_s)
    return Epoch(tai, TimeScale.TAI, "planetary handoff")


def _utc_clock(epoch, assumed):
    # The offset can change during the leg. Look up coverage separately so
    # a known leap-second instant still fails scalar UTC conversion.
    try:
        known = tai_minus_utc(epoch)
    except FrameTimeError:
        if assumed is None:
            raise
        return 2440587.5 + (epoch.tai_seconds - assumed) / 86400, assumed
    return epoch_julian_date(epoch, "UTC"), known if assumed is not None else None


def planetary_utc_clock(frame, elapsed_s):
    """Return the receiving UTC Julian date and optional mission offset."""
    return _utc_clock(planetary_epoch(frame, elapsed_s), frame.assumed_tai_minus_utc_s)


def planetary_utc_jd(frame, elapsed_s):
    return planetary_utc_clock(frame, elapsed_s)[0]


def consumer_initial_conditions(plan, packet, *, earth_axes=None):
    """Return simulator epoch and initial data for the verified receiving object."""
    verify_planetary_handoff(plan, packet)
    env = plan.environment
    epoch = planetary_epoch(env.gravity_frame, packet["elapsed_tai_s"])
    state = _vector(packet["state_km_km_s"])
    dest = packet["destination_center_id"]
    if dest == 399:
        source = env.ephemeris.source if env.ephemeris is not None else None
        declared = source.get("reference_axes") if isinstance(source, dict) else None
        known = {"ICRF": "GCRF", "GCRF": "GCRF", "EME2000": "EME2000"}.get(declared)
        if known is not None:
            if earth_axes is not None and earth_axes != known:
                raise ValueError("Earth handoff axes conflict with ephemeris source metadata")
            earth_axes = known
        if earth_axes not in ("GCRF", "EME2000"):
            raise ValueError("Declare the planetary table axes as GCRF (ICRF-aligned) or EME2000 for Earth handoff")
        state = state_transform_matrix(earth_axes, "EME2000", context=FrameTransformContext(epoch)) @ state
        primary, pos, vel = "earth", "position_eci_km", "velocity_eci_km_s"
    else:
        from sim.dynamics.planetary.definitions import BODIES

        primary = next((body.body_id for body in BODIES.values() if body.center_id == dest), None)
        if primary is None or earth_axes is not None:
            raise ValueError("Expected a supported planetary consumer and no Earth axes override")
        pos, vel = "position_inertial_km", "velocity_inertial_km_s"
    jd, assumed = _utc_clock(epoch, env.gravity_frame.assumed_tai_minus_utc_s)
    simulator = {"central_body": primary, "initial_jd_utc": jd}
    if assumed is not None and primary != "earth":
        simulator["planetary"] = {"assumed_tai_minus_utc_s": assumed}
    return {
        "simulator": simulator,
        "object_id": packet["object_id"],
        "specs": {"mass_kg": packet["mass_kg"]},
        "initial_state": {pos: state[:3].tolist(), vel: state[3:].tolist()},
    }


def verify_consumer_initial_conditions(plan, packet, consumer, *, earth_axes=None):
    """Compare the validated receiving object's initial state with its source."""
    expected = consumer_initial_conditions(plan, packet, earth_axes=earth_axes)
    sim = consumer.simulator
    if (
        sim.central_body != expected["simulator"]["central_body"]
        or sim.initial_jd_utc != expected["simulator"]["initial_jd_utc"]
    ):
        raise ValueError("Consumer origin or UTC epoch differs from the handoff")
    obj = consumer.objects.get(packet["object_id"])
    if obj is None or not obj.enabled or obj.specs.get("mass_kg") != packet["mass_kg"]:
        raise ValueError("Consumer vehicle or mass differs from the handoff")
    if (
        sim.central_body != "earth"
        and sim.planetary.get("assumed_tai_minus_utc_s")
        != expected["simulator"].get("planetary", {}).get("assumed_tai_minus_utc_s")
    ):
        raise ValueError("Consumer mission clock assumption differs from the handoff")
    for key, values in expected["initial_state"].items():
        if key not in obj.initial_state or not np.array_equal(obj.initial_state[key], values):
            raise ValueError(f"Consumer {key} differs from translated handoff")
    return {"verified": True, "object_id": obj.object_id, "sha256": packet["sha256"]}


# The physical packet above remains the legacy planetary handoff contract.
# Re-export the estimator-side contract here so existing planetary consumers
# can discover both halves from one stable interchange owner.  The focused
# implementation lives in estimate_handoff.py to keep the physical adapter
# readable and independently testable.
from .estimate_handoff import (  # noqa: E402, F401
    ContinuationDecision,
    ContinuationRejected,
    EstimateHandoff,
    EstimateHandoffError,
    OriginMap,
    StateDistribution,
    account_for_trigger_time_uncertainty,
    assess_continuation,
    compare_overlap,
    continue_handoff,
    map_estimate_handoff,
    map_filter_memory,
    map_transition,
    record_boundary_event,
    validate_event_order,
)
