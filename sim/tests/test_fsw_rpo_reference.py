from __future__ import annotations

from dataclasses import replace
from math import cos, pi, sin

import pytest

from sim.flight_software import (
    ActuatorTelemetryPayload,
    IdealWrenchCommand,
    InputEvent,
    InputKind,
    PacketId,
    Quality,
    RpoReferenceFlightSoftwareStack,
    TelemetryField,
    ThrusterOnOffCommand,
    ThrusterPulseCommand,
    canonical_json_bytes,
)
from sim.gnc.attitude_v2 import (
    AttitudeAllocatorConfig,
    AttitudeAllocatorKind,
    AttitudeReferenceConfig,
    AttitudeReferenceMode,
)
from sim.gnc.navigation_v2 import NavigationInitializationMode
from sim.gnc.orbit_v2 import (
    RcsThrusterBelief,
    TranslationAllocatorConfig,
    TranslationAllocatorKind,
    TranslationControlLaw,
    TranslationMode,
)
from sim.tests.fsw_v2_helpers import ACTUATOR_FRAME, BOOT_ID, SATELLITE_ID, batch, boot_event, clock, ideal_event
from sim.tests.fsw_v2_orbit_helpers import (
    ENGINE_FRAME,
    fault_event,
    gnss_event,
    navigation_batch,
    relative_event,
    rpo_config,
    safety_constraint,
    telemetry_fields,
)


@pytest.mark.parametrize(
    "mode",
    (
        TranslationMode.RIC_HOLD,
        TranslationMode.R_BAR_APPROACH,
        TranslationMode.V_BAR_APPROACH,
        TranslationMode.C_BAR_APPROACH,
        TranslationMode.WAYPOINT,
        TranslationMode.RIC_PD_TRANSFER,
        TranslationMode.TERMINAL_BRAKING,
        TranslationMode.PASSIVE_RETREAT,
    ),
)
def test_every_advertised_rpo_mode_has_a_nominal_typed_command(mode: TranslationMode) -> None:
    waypoints = ((500.0, 0.0, 0.0, 0.0, 0.0, 0.0),) if mode is TranslationMode.WAYPOINT else ()
    stack = RpoReferenceFlightSoftwareStack(rpo_config(mode, waypoints=waypoints))
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1))
    assert output.commands
    assert isinstance(output.commands[-1].payload, IdealWrenchCommand)
    fields = telemetry_fields(output)
    assert fields["selected_mode"] == mode.value
    assert fields["translation_allocation_status"] in ("exact", "saturated")


def test_rmoe_starts_cross_track_motion_from_coplanar_hold() -> None:
    base = rpo_config(TranslationMode.RIC_HOLD)
    control = replace(
        base.control, control_law=TranslationControlLaw.RMOE_IF_THEN, mean_motion_rad_s=0.001,
        rmoe_target_in_track_center_m=1000.0, rmoe_target_cross_track_amplitude_m=1000.0,
    )
    stack = RpoReferenceFlightSoftwareStack(replace(base, control=control))
    stack.boot(boot_event())
    output = stack.step(batch(1, ideal_event(0, 1), relative_event(0, 1, los=(0.0, 1.0, 0.0))))
    assert telemetry_fields(output)["control_phase"] == "rmoe_trim_cross_track_amplitude"
    assert output.commands[-1].payload.force_n[2] > 0.0


def test_nonzero_hold_commands_back_toward_the_target_relative_state() -> None:
    stack = RpoReferenceFlightSoftwareStack(rpo_config(TranslationMode.RIC_HOLD))
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1, range_m=1_000.0))
    command = output.commands[-1].payload
    assert isinstance(command, IdealWrenchCommand)
    assert command.force_n[0] < 0.0


@pytest.mark.parametrize(
    ("mode", "range_m", "range_rate_m_s", "expected_force_n"),
    (
        (TranslationMode.R_BAR_APPROACH, 500.0, 0.0, -0.04),
        (TranslationMode.R_BAR_APPROACH, 125.0, 0.0, -0.02),
        (TranslationMode.TERMINAL_BRAKING, 500.0, -0.25, 0.08),
    ),
)
def test_guided_velocity_affects_commanded_force(
    mode: TranslationMode, range_m: float, range_rate_m_s: float, expected_force_n: float
) -> None:
    base = rpo_config(mode)
    # Isolate the rate term with a 100 kg vehicle and a 0.004/s derivative gain.
    control = replace(base.control, kp_position_s2=0.0, approach_speed_m_s=0.1, terminal_max_closing_speed_m_s=0.05)
    stack = RpoReferenceFlightSoftwareStack(replace(base, control=control))
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1, range_m=range_m, rate_m_s=range_rate_m_s))
    command = output.commands[-1].payload
    assert isinstance(command, IdealWrenchCommand)
    assert command.force_n == pytest.approx((expected_force_n, 0.0, 0.0))


def test_translation_stack_accepts_held_navigation_exactly_at_decimal_age_limit() -> None:
    stack = RpoReferenceFlightSoftwareStack(replace(rpo_config(), measurement_stale_after_s=0.3))
    stack.boot(boot_event())
    assert stack.step(navigation_batch(1)).commands
    boundary = stack.step(batch(4))
    assert telemetry_fields(boundary)["navigation_ready"] is True
    assert boundary.commands
    assert stack.step(batch(5)).commands == ()


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_velocity_pointing_uses_the_filtered_orbit_after_a_rejected_sample(backend):
    from sim.gnc.navigation_v2 import OrbitFilterKind
    from sim.tests.fsw_v2_helpers import attitude_config

    config = replace(
        rpo_config(attitude_allocator=attitude_config().allocator),
        attitude_reference=AttitudeReferenceConfig(AttitudeReferenceMode.VELOCITY),
        require_pointing_for_translation=False,
        navigation_filter=OrbitFilterKind.EKF,
    )
    stack = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
    stack.boot(boot_event())
    stack.step(navigation_batch(1))
    outlier = ideal_event(1, 2, velocity_m_s=(0.0, -7_500.0, 0.0))
    output = stack.step(batch(2, outlier, relative_event(1, 2)))
    nav = next(record for record in output.telemetry if record.topic == "oel.navigation_state.v1")
    assert {field.name: field.value for field in nav.fields}["velocity_y_m_s"] > 7_400.0
    torque = next(c.payload.torque_n_m for c in output.commands if c.frame == ACTUATOR_FRAME)
    assert torque[2] > 0.0


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("initialization", [NavigationInitializationMode.COLD, NavigationInitializationMode.IDEAL])
def test_velocity_pointing_uses_only_a_fresh_held_orbit(backend, initialization):
    from sim.flight_software import GyroMeasurement, MeasurementEvent, StarTrackerMeasurement
    from sim.tests.fsw_v2_helpers import BODY_FRAME, attitude_config

    config = replace(
        rpo_config(initialization=initialization, attitude_allocator=attitude_config().allocator),
        attitude_reference=AttitudeReferenceConfig(AttitudeReferenceMode.VELOCITY),
        require_pointing_for_translation=False,
        measurement_stale_after_s=0.1,
    )
    stack = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
    stack.boot(boot_event())
    if initialization is NavigationInitializationMode.IDEAL:
        events = [ideal_event(0, 1), relative_event(0, 1)]
    else:
        events = [gnss_event(0, 1), relative_event(0, 1)]
        for sensor, payload in (
            ("gyro", GyroMeasurement((0.0, 0.0, 0.0))),
            ("star_tracker", StarTrackerMeasurement((1.0, 0.0, 0.0, 0.0))),
        ):
            measurement = MeasurementEvent(sensor, payload.schema, clock(1), BODY_FRAME, payload)
            events.append(InputEvent(
                PacketId(sensor, BOOT_ID, 0), InputKind.MEASUREMENT, clock(1), clock(1), Quality(), measurement
            ))
    output = stack.step(batch(1, *events))
    assert any(c.frame == ACTUATOR_FRAME and c.payload.torque_n_m[2] > 0.0 for c in output.commands)
    assert stack.step(batch(3)).commands == ()


def test_translation_stack_does_not_command_from_stale_sample_hold_navigation() -> None:
    stack = RpoReferenceFlightSoftwareStack(replace(rpo_config(), measurement_stale_after_s=0.1))
    stack.boot(boot_event())
    assert stack.step(navigation_batch(1)).commands

    stale = stack.step(batch(3))

    assert stale.commands == ()
    assert telemetry_fields(stale)["navigation_ready"] is False


def test_rmoe_disabled_close_zone_coasts_at_nonzero_in_track_center() -> None:
    base = rpo_config(TranslationMode.RIC_HOLD)
    control = replace(
        base.control, control_law=TranslationControlLaw.RMOE_IF_THEN, mean_motion_rad_s=0.001,
        rmoe_target_in_track_center_m=1000.0, rmoe_close_zone_m=0.0,
    )
    stack = RpoReferenceFlightSoftwareStack(replace(base, control=control))
    stack.boot(boot_event())
    output = stack.step(batch(1, ideal_event(0, 1), relative_event(0, 1, los=(0.0, 1.0, 0.0))))
    assert telemetry_fields(output)["control_phase"] == "rmoe_coast"
    assert output.commands[-1].payload.force_n == (0.0, 0.0, 0.0)


def test_passive_retreat_commands_outward_from_the_chief() -> None:
    stack = RpoReferenceFlightSoftwareStack(rpo_config(TranslationMode.PASSIVE_RETREAT))
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1, range_m=100.0))
    command = output.commands[-1].payload
    assert isinstance(command, IdealWrenchCommand)
    assert command.force_n[0] > 0.0


@pytest.mark.parametrize(
    ("los", "expected_force_n"),
    (
        ((1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 1.0, 0.0), (0.2, 0.0, 0.0)),
    ),
)
def test_no_radial_mask_rotates_with_ric_axes(los, expected_force_n) -> None:
    base = rpo_config(TranslationMode.RIC_HOLD)
    control = replace(base.control, control_axis_mask=(0.0, 1.0, 1.0))
    stack = RpoReferenceFlightSoftwareStack(replace(base, control=control))
    stack.boot(boot_event())
    # Radial is +Y and in-track is -X. The body and ECI axes coincide.
    output = stack.step(
        batch(
            1,
            ideal_event(0, 1, position_m=(0.0, 7_000_000.0, 0.0), velocity_m_s=(-7_500.0, 0.0, 0.0)),
            relative_event(0, 1, los=los, range_m=500.0),
        )
    )
    command = output.commands[-1].payload
    assert isinstance(command, IdealWrenchCommand)
    assert command.force_n == pytest.approx(expected_force_n)


def test_rcs_allocator_rejects_duplicate_physical_thruster_ids() -> None:
    thruster = RcsThrusterBelief("jet", (1.0, 0.0, 0.0), 1.0)
    with pytest.raises(ValueError, match="thruster IDs must be unique"):
        replace(
            rpo_config().allocator,
            kind=TranslationAllocatorKind.RCS_PULSE,
            rcs_thrusters=(thruster, thruster),
        )


def test_rmoe_ahead_of_chief_raises_orbit_to_make_secular_drift_negative() -> None:
    base = rpo_config(TranslationMode.RIC_HOLD)
    control = replace(base.control, control_law=TranslationControlLaw.RMOE_IF_THEN, mean_motion_rad_s=0.001)
    stack = RpoReferenceFlightSoftwareStack(replace(base, control=control))
    stack.boot(boot_event())
    output = stack.step(batch(1, ideal_event(0, 1), relative_event(0, 1, los=(0.0, 1.0, 0.0))))
    command = output.commands[-1].payload
    assert isinstance(command, IdealWrenchCommand)
    assert command.force_n[1] > 0.0


def test_live_game_navigation_fast_path_preserves_rpo_outputs() -> None:
    config = rpo_config(TranslationMode.PASSIVE_RETREAT)
    optimized = RpoReferenceFlightSoftwareStack(config, _live_navigation_fast_path=True)
    audit_path = RpoReferenceFlightSoftwareStack(config)
    optimized.boot(boot_event())
    audit_path.boot(boot_event())

    for invocation in range(1, 201):
        current = navigation_batch(invocation, range_m=100.0 + invocation)
        assert optimized.step(current) == audit_path.step(current)

    assert len(optimized._navigator._own_packets) == 1
    assert len(audit_path._navigator._own_packets) == 200


@pytest.mark.parametrize(
    "law",
    (
        TranslationControlLaw.REFERENCE_PD,
        TranslationControlLaw.HCW_LQR,
        TranslationControlLaw.CURVILINEAR_RIC_PD,
        TranslationControlLaw.RMOE_IF_THEN,
    ),
)
def test_each_cataloged_relative_control_law_is_selectable_in_the_complete_stack(
    law: TranslationControlLaw,
) -> None:
    base = rpo_config(TranslationMode.RIC_HOLD)
    stack = RpoReferenceFlightSoftwareStack(replace(base, control=replace(base.control, control_law=law)))
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1, range_m=1_000.0))
    assert output.commands
    assert telemetry_fields(output)["control_law"] == law.value


@pytest.mark.parametrize(("cross_track_los", "expected_force_sign"), ((1.0, -1.0), (-1.0, 1.0)))
def test_subsecond_hcw_lqr_commands_against_cross_track_error(
    cross_track_los: float,
    expected_force_sign: float,
) -> None:
    base = rpo_config(TranslationMode.RIC_HOLD)
    stack = RpoReferenceFlightSoftwareStack(
        replace(
            base,
            control=replace(
                base.control,
                control_law=TranslationControlLaw.HCW_LQR,
                control_design_dt_s=0.1,
                mean_motion_rad_s=0.0010780076,
            ),
        )
    )
    stack.boot(boot_event())
    output = stack.step(
        batch(
            1,
            ideal_event(0, 1),
            relative_event(0, 1, range_m=100.0, los=(0.0, 0.0, cross_track_los)),
        )
    )
    command = output.commands[-1].payload
    assert isinstance(command, IdealWrenchCommand)
    assert expected_force_sign * command.force_n[2] > 0.0


@pytest.mark.parametrize(
    "mode",
    (
        TranslationMode.RIC_HOLD,
        TranslationMode.R_BAR_APPROACH,
        TranslationMode.V_BAR_APPROACH,
        TranslationMode.C_BAR_APPROACH,
        TranslationMode.WAYPOINT,
        TranslationMode.RIC_PD_TRANSFER,
        TranslationMode.TERMINAL_BRAKING,
        TranslationMode.PASSIVE_RETREAT,
    ),
)
def test_each_rpo_mode_has_saturation_infeasibility_and_fault_evidence(mode: TranslationMode) -> None:
    waypoints = ((500.0, 0.0, 0.0, 0.0, 0.0, 0.0),) if mode is TranslationMode.WAYPOINT else ()
    saturated = RpoReferenceFlightSoftwareStack(rpo_config(mode, max_acceleration_m_s2=1e-7, waypoints=waypoints))
    saturated.boot(boot_event())
    assert telemetry_fields(saturated.step(navigation_batch(1)))["control_saturated"] is True

    continuous = rpo_config(
        mode,
        initialization=NavigationInitializationMode.COLD,
        allocator_kind=TranslationAllocatorKind.CONTINUOUS_ENGINE,
        waypoints=waypoints,
    )
    infeasible = RpoReferenceFlightSoftwareStack(continuous)
    infeasible.boot(boot_event())
    output = infeasible.step(batch(1, gnss_event(0, 1), relative_event(0, 1)))
    assert telemetry_fields(output)["translation_allocation_status"] == "infeasible"

    faulted = RpoReferenceFlightSoftwareStack(rpo_config(mode, waypoints=waypoints))
    faulted.boot(boot_event())
    faulted.step(navigation_batch(1))
    sensor_fault = faulted.step(batch(2, fault_event(0, 2, "relative"), relative_event(1, 2)))
    assert telemetry_fields(sensor_fault)["executive_phase"] == "recovery"
    actuator_fault = faulted.step(batch(3, fault_event(1, 3, "translation"), relative_event(2, 3)))
    assert actuator_fault.commands == ()


def test_rpo_saturation_and_infeasible_allocation_are_explicit_evidence() -> None:
    saturated = RpoReferenceFlightSoftwareStack(rpo_config(max_acceleration_m_s2=1e-5, max_force_n=1e-4))
    saturated.boot(boot_event())
    saturated_output = saturated.step(navigation_batch(1, range_m=10_000.0))
    fields = telemetry_fields(saturated_output)
    assert fields["control_saturated"] is True
    assert fields["translation_allocation_status"] == "saturated"

    config = rpo_config(allocator_kind=TranslationAllocatorKind.CONTINUOUS_ENGINE)
    cold_config = replace(config, navigation_initialization=NavigationInitializationMode.COLD)
    infeasible = RpoReferenceFlightSoftwareStack(cold_config)
    infeasible.boot(boot_event())
    output = infeasible.step(batch(1, gnss_event(0, 1), relative_event(0, 1)))
    assert output.commands == ()
    assert telemetry_fields(output)["navigation_ready"] is True
    assert telemetry_fields(output)["translation_allocation_status"] == "infeasible"


@pytest.mark.parametrize(
    ("kind", "payload_type"),
    (
        (TranslationAllocatorKind.RCS_PULSE, ThrusterPulseCommand),
        (TranslationAllocatorKind.RCS_ON_OFF, ThrusterOnOffCommand),
    ),
)
def test_rcs_pulse_and_on_off_allocation_publish_device_commands(
    kind: TranslationAllocatorKind,
    payload_type: type[object],
) -> None:
    base = rpo_config()
    thrusters = (
        RcsThrusterBelief("plus-x", (1.0, 0.0, 0.0), 2.0),
        RcsThrusterBelief("minus-x", (-1.0, 0.0, 0.0), 2.0),
        RcsThrusterBelief("plus-y", (0.0, 1.0, 0.0), 2.0),
        RcsThrusterBelief("minus-y", (0.0, -1.0, 0.0), 2.0),
        RcsThrusterBelief("plus-z", (0.0, 0.0, 1.0), 2.0),
        RcsThrusterBelief("minus-z", (0.0, 0.0, -1.0), 2.0),
    )
    allocator = TranslationAllocatorConfig(
        SATELLITE_ID,
        kind,
        "translation",
        ENGINE_FRAME,
        12.0,
        rcs_thrusters=thrusters,
        pulse_window_s=0.5,
    )
    stack = RpoReferenceFlightSoftwareStack(replace(base, allocator=allocator))
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1))
    assert output.commands
    assert all(isinstance(command.payload, payload_type) for command in output.commands)
    if kind is TranslationAllocatorKind.RCS_PULSE:
        assert any(field.name.startswith("requested_impulse") for field in output.telemetry[0].fields)
    else:
        # On/off realization uses full rated thrust, not the fractional force
        # used to select the thruster set, so the residual is explicit.
        assert telemetry_fields(output)["translation_allocation_status"] == "saturated"


def test_rcs_allocation_obeys_the_configured_stack_force_limit() -> None:
    base = rpo_config()
    thrusters = (
        RcsThrusterBelief("plus-x", (1.0, 0.0, 0.0), 2.0),
        RcsThrusterBelief("minus-x", (-1.0, 0.0, 0.0), 2.0),
    )
    allocator = TranslationAllocatorConfig(
        SATELLITE_ID,
        TranslationAllocatorKind.RCS_PULSE,
        "translation",
        ENGINE_FRAME,
        0.01,
        rcs_thrusters=thrusters,
        pulse_window_s=0.5,
    )
    stack = RpoReferenceFlightSoftwareStack(replace(base, allocator=allocator))
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1))
    fields = telemetry_fields(output)

    assert fields["allocator_requested_force_n"] > 0.01
    assert fields["translation_allocation_status"] == "saturated"
    requested_impulse = sum(
        float(field.value) for field in output.telemetry[0].fields if field.name.startswith("requested_impulse")
    )
    assert requested_impulse <= 0.01 * allocator.pulse_window_s + 1.0e-12


def test_rcs_allocation_releases_a_clamped_jet_to_cancel_lateral_force() -> None:
    base = rpo_config()
    # The exact solution is (0.1, 1/3, 1/30) N. Jet C is initially
    # clamped to zero but must fire once jet A reaches its upper limit.
    allocator = replace(
        base.allocator,
        kind=TranslationAllocatorKind.RCS_PULSE,
        rcs_thrusters=(
            RcsThrusterBelief("a", (-0.8, 0.6, 0.0), 0.1),
            RcsThrusterBelief("b", (-0.96, -0.28, 0.0), 1.0),
            RcsThrusterBelief("c", (0.0, 1.0, 0.0), 1.0),
        ),
    )
    control = replace(base.control, validity_ticks=10)
    stack = RpoReferenceFlightSoftwareStack(replace(base, allocator=allocator, control=control))
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1))
    fields = telemetry_fields(output)
    assert fields["translation_allocation_status"] == "exact"
    assert fields["residual_force_n"] == pytest.approx(0.0, abs=1.0e-12)
    assert fields["requested_impulse.c_n_s"] == pytest.approx(1.0 / 30.0)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("primary", ["target", "threat"])
@pytest.mark.parametrize("pointing", [False, True])
def test_avoidance_uses_threat_frame_for_slew_and_burn(backend, primary, pointing):
    from sim.flight_software import IdealTrackedObjectStateMeasurement, MeasurementEvent
    from sim.gnc.operations_v2 import ConjunctionConfig
    from sim.tests.fsw_v2_helpers import INERTIAL_FRAME, attitude_config

    def tracked(tick, name, position, velocity):
        epoch = clock(tick)
        payload = IdealTrackedObjectStateMeasurement(name, position, velocity)
        measurement = MeasurementEvent(name, payload.schema, epoch, INERTIAL_FRAME, payload)
        return InputEvent(PacketId(name, BOOT_ID, tick - 1), InputKind.MEASUREMENT, epoch, epoch, Quality(), measurement)

    base = rpo_config(attitude_allocator=attitude_config().allocator if pointing else None)
    config = replace(
        base,
        control=replace(base.control, target_id=primary, mean_motion_rad_s=0.0011),
        conjunction=ConjunctionConfig(enabled=True, prediction_horizon_s=2.0, maneuver_lead_time_s=0.1),
    )
    stack = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
    stack.boot(boot_event())
    # The threat's +C is inertial +Z. The other object's +C is inertial -Y.
    # Align body +X with +Z for pointing, or leave body and inertial axes identical.
    attitude = (0.5, 0.5, -0.5, 0.5) if pointing else (1.0, 0.0, 0.0, 0.0)
    for tick in (1, 2):
        events = batch(
            tick,
            ideal_event(tick - 1, tick, position_m=(7e6, 0.0, 50.0), quaternion=attitude),
            tracked(tick, "target", (6_999_000.0, 0.0, 0.0), (0.0, 0.0, 7500.0)),
            tracked(tick, "threat", (7e6, 0.0, 0.0), (0.0, 7500.0, 0.0)),
        )
        output = stack.step(events)
        fields = telemetry_fields(output)
        assert fields["maneuver_plan_target_id"] == "threat"
        if pointing:
            assert fields["pointing_compliant"] is True
        burns = [cmd.payload for cmd in output.commands if cmd.actuator_id == "translation"]
        if tick == 1:
            assert not burns
        else:
            assert len(burns) == 1
            assert burns[0].force_n == pytest.approx((5.0, 0.0, 0.0) if pointing else (0.0, 0.0, 5.0))


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("refresh", [False, True])
def test_aligned_hcw_burn_requires_current_relative_track(backend, refresh):
    from sim.gnc.operations_v2 import HcwManeuverConfig
    from sim.tests.fsw_v2_helpers import attitude_config

    config = replace(
        rpo_config(attitude_allocator=attitude_config().allocator),
        autonomous_maneuver=HcwManeuverConfig(enabled=True),
        measurement_stale_after_s=0.05,
    )
    stack = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
    stack.boot(boot_event())

    # A relative-only track uses the own-state basis. It expires before alignment.
    def observation(tick):
        return relative_event(tick - 1, tick, range_m=50.0, los=(0.0, 0.0, -1.0))

    first = stack.step(batch(1, ideal_event(0, 1), observation(1)))
    assert telemetry_fields(first)["maneuver_plan_state"] == "planned"
    events = (observation(2),) if refresh else ()
    aligned = stack.step(batch(2, ideal_event(1, 2, quaternion=(0.5, 0.5, -0.5, 0.5)), *events))
    assert any(cmd.actuator_id == "translation" for cmd in aligned.commands) is refresh


def test_slew_then_burn_gates_translation_until_pointing_is_compliant() -> None:
    attitude_allocator = AttitudeAllocatorConfig(
        SATELLITE_ID,
        AttitudeAllocatorKind.IDEAL_WRENCH,
        "attitude",
        ACTUATOR_FRAME,
    )
    stack = RpoReferenceFlightSoftwareStack(
        rpo_config(attitude_allocator=attitude_allocator, pointing_tolerance_rad=0.02)
    )
    stack.boot(boot_event())
    half = 0.5 * 1.5707963267948966
    misaligned = stack.step(
        batch(
            1,
            ideal_event(0, 1, quaternion=(cos(half), 0.0, 0.0, sin(half))),
            relative_event(0, 1),
        )
    )
    assert {command.actuator_id for command in misaligned.commands} == {"attitude"}
    assert telemetry_fields(misaligned)["pointing_compliant"] is False

    # The corrected deputy-relative-chief convention commands -R for this
    # state, so body +X is aligned by a 180-degree yaw.
    aligned = stack.step(batch(2, ideal_event(1, 2, quaternion=(0.0, 0.0, 0.0, 1.0)), relative_event(1, 2)))
    assert {command.actuator_id for command in aligned.commands} == {"attitude", "translation"}
    assert telemetry_fields(aligned)["pointing_compliant"] is True


@pytest.mark.parametrize("avoidance", [False, True])
def test_planned_burn_waits_for_thrust_axis_alignment(avoidance: bool) -> None:
    from sim.gnc.operations_v2 import ConjunctionConfig, HcwManeuverConfig
    from sim.tests.fsw_v2_helpers import attitude_config

    attitude = attitude_config()
    base = rpo_config(
        allocator_kind=TranslationAllocatorKind.CONTINUOUS_ENGINE,
        max_force_n=50.0,
        attitude_allocator=attitude.allocator,
        pointing_tolerance_rad=0.02,
    )
    stack = RpoReferenceFlightSoftwareStack(
        replace(
            base,
            allocator=replace(base.allocator, gimbal_limit_rad=0.0),
            attitude_reference=attitude.reference,
            autonomous_maneuver=HcwManeuverConfig(enabled=not avoidance),
            conjunction=ConjunctionConfig(enabled=avoidance, prediction_horizon_s=1.0, maneuver_lead_time_s=0.1),
        )
    )
    stack.boot(boot_event())
    # The HCW target switches sides during the slew. Both plans ultimately
    # request +Z in ECI. The fixed engine starts along +X.
    los = (1.0, 0.0, 0.0) if avoidance else (0.0, 0.0, -1.0)
    for tick in (1, 2):
        current_los = (0.0, 0.0, 1.0) if tick == 1 and not avoidance else los
        slewing = stack.step(
            batch(tick, ideal_event(tick - 1, tick), relative_event(tick - 1, tick, range_m=50.0, los=current_los))
        )
        assert [command.actuator_id for command in slewing.commands] == ["attitude-actuator"]
        assert slewing.commands[0].payload.torque_n_m[1] != 0.0
        assert telemetry_fields(slewing)["maneuver_plan_state"] == "planned"
        assert telemetry_fields(slewing)["pointing_compliant"] is False

    aligned = stack.step(
        batch(
            3,
            ideal_event(2, 3, quaternion=(0.5, 0.5, -0.5, 0.5)),
            relative_event(2, 3, range_m=50.0, los=los),
        )
    )
    assert {command.actuator_id for command in aligned.commands} == {"attitude-actuator", "translation"}
    assert telemetry_fields(aligned)["pointing_compliant"] is True
    assert telemetry_fields(aligned)["continuous_engine_gimbal_saturated"] is False
    assert telemetry_fields(aligned)["maneuver_plan_state"] == "awaiting_receipt"


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("mode", ["hold", "hcw", "avoidance"])
@pytest.mark.parametrize(
    "gimbal_limit, tolerance, max_force, allowed",
    [(0.0, 0.02, 5.0, False), (1.56, 0.02, 5.0, True), (pi / 2, 0.0, 0.001, True)],
)
def test_burn_requires_achievable_engine_direction(backend, mode, gimbal_limit, tolerance, max_force, allowed):
    from sim.gnc.operations_v2 import ConjunctionConfig, HcwManeuverConfig
    from sim.tests.fsw_v2_helpers import attitude_config

    base = rpo_config(
        allocator_kind=TranslationAllocatorKind.CONTINUOUS_ENGINE,
        max_force_n=max_force,
        attitude_allocator=attitude_config().allocator,
        pointing_tolerance_rad=tolerance,
    )
    avoidance = mode == "avoidance"
    config = replace(
        base,
        allocator=replace(base.allocator, gimbal_limit_rad=gimbal_limit),
        attitude_reference=AttitudeReferenceConfig(
            AttitudeReferenceMode.QUATERNION, boresight_body=(0.0, 0.0, 1.0)
        ),
        autonomous_maneuver=HcwManeuverConfig(enabled=mode == "hcw"),
        conjunction=ConjunctionConfig(enabled=avoidance, prediction_horizon_s=1.0, maneuver_lead_time_s=0.1),
    )
    stack = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
    stack.boot(boot_event())
    # The configured boresight points along the requested +Z burn. The
    # physical engine starts at +X and can only reach +Z by gimbaling.
    los = (1.0, 0.0, 0.0) if avoidance else (0.0, 0.0, -1.0)
    for tick in range(1, 3 if avoidance else 2):
        output = stack.step(
            batch(tick, ideal_event(tick - 1, tick), relative_event(tick - 1, tick, range_m=50.0, los=los))
        )
    fields = telemetry_fields(output)
    assert fields["continuous_engine_gimbal_saturated"] is (gimbal_limit < pi / 2)
    if tolerance == 0.0:
        assert fields["translation_allocation_status"] == "saturated"
        assert fields["pointing_error_rad"] == 0.0
    assert any(c.actuator_id == "translation" for c in output.commands) is allowed
    assert fields["pointing_compliant"] is allowed
    if mode != "hold":
        assert fields["maneuver_plan_state"] == ("awaiting_receipt" if allowed else "planned")


def test_slew_then_burn_uses_the_configured_body_thrust_axis() -> None:
    attitude_allocator = AttitudeAllocatorConfig(
        SATELLITE_ID,
        AttitudeAllocatorKind.IDEAL_WRENCH,
        "attitude",
        ACTUATOR_FRAME,
    )
    base = rpo_config(attitude_allocator=attitude_allocator, pointing_tolerance_rad=0.02)
    stack = RpoReferenceFlightSoftwareStack(
        replace(
            base,
            attitude_reference=AttitudeReferenceConfig(
                AttitudeReferenceMode.QUATERNION,
                boresight_body=(0.0, 0.0, 1.0),
            ),
        )
    )
    stack.boot(boot_event())

    # This quaternion aligns body +X with the requested -R force. The same
    # attitude must remain gated when the configured physical thrust axis is +Z.
    output = stack.step(batch(1, ideal_event(0, 1, quaternion=(0.0, 0.0, 0.0, 1.0)), relative_event(0, 1)))

    assert {command.actuator_id for command in output.commands} == {"attitude"}
    assert telemetry_fields(output)["pointing_compliant"] is False


def test_waypoint_terminal_goal_requires_visiting_preceding_waypoints() -> None:
    waypoints = ((500.0, 0.0, 0.0, 0.0, 0.0, 0.0), (1000.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    stack = RpoReferenceFlightSoftwareStack(rpo_config(TranslationMode.WAYPOINT, waypoints=waypoints))
    stack.boot(boot_event())
    initial = stack.step(navigation_batch(1, range_m=1000.0))
    assert telemetry_fields(initial)["goal_state"] == "active"
    assert telemetry_fields(initial)["control_phase"] == "waypoint_0"
    assert initial.commands[-1].payload.force_n[0] < 0.0

    intermediate = stack.step(navigation_batch(2, range_m=500.0))
    assert telemetry_fields(intermediate)["control_phase"] == "waypoint_1"
    final = stack.step(navigation_batch(3, range_m=1000.0))
    assert telemetry_fields(final)["goal_state"] == "achieved"
    assert final.commands == ()


def test_safety_review_violation_does_not_modify_commands_unless_stack_configures_recovery() -> None:
    nominal_config = rpo_config()
    reviewed_config = replace(
        nominal_config,
        executive=replace(
            nominal_config.executive,
            constraints=(safety_constraint(2_000.0),),
            recovery_constraint_kinds=(),
        ),
    )
    nominal = RpoReferenceFlightSoftwareStack(nominal_config)
    reviewed = RpoReferenceFlightSoftwareStack(reviewed_config)
    nominal.boot(boot_event())
    reviewed.boot(boot_event())
    nominal_output = nominal.step(navigation_batch(1))
    reviewed_output = reviewed.step(navigation_batch(1))
    assert canonical_json_bytes(nominal_output.commands[0].payload) == canonical_json_bytes(
        reviewed_output.commands[0].payload
    )
    assert telemetry_fields(reviewed_output)["safety_review_violation_count"] == 1


@pytest.mark.parametrize(
    ("range_m", "rate_m_s", "expected_goal"),
    ((1.0, 0.0, "active"), (1001.0, -0.2, "active"), (1001.0, 0.2, "achieved")),
)
def test_retreat_terminal_goal_uses_outward_coast_gate(
    range_m: float, rate_m_s: float, expected_goal: str
) -> None:
    stack = RpoReferenceFlightSoftwareStack(rpo_config(TranslationMode.PASSIVE_RETREAT))
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1, range_m=range_m, rate_m_s=rate_m_s))
    assert telemetry_fields(output)["goal_state"] == expected_goal
    if expected_goal == "active":
        assert output.commands[-1].payload.force_n[0] > 0.0
    else:
        assert output.commands == ()


def test_sensor_and_actuator_fault_evidence_is_stack_owned() -> None:
    stack = RpoReferenceFlightSoftwareStack(rpo_config())
    stack.boot(boot_event())
    stack.step(navigation_batch(1))
    recovery = stack.step(batch(2, fault_event(0, 2, "relative"), relative_event(1, 2)))
    assert telemetry_fields(recovery)["executive_phase"] == "recovery"
    assert telemetry_fields(recovery)["selected_mode"] == "passive_retreat"

    faulted_actuator = stack.step(
        batch(
            3,
            fault_event(1, 3, "relative", active=False),
            fault_event(2, 3, "translation"),
            ideal_event(2, 3),
            relative_event(2, 3),
        )
    )
    assert faulted_actuator.commands == ()
    assert telemetry_fields(faulted_actuator)["executive_phase"] == "recovery"


def test_requested_and_realized_impulse_are_separate_review_fields() -> None:
    base = rpo_config()
    thrusters = (RcsThrusterBelief("minus-x", (-1.0, 0.0, 0.0), 2.0),)
    allocator = TranslationAllocatorConfig(
        SATELLITE_ID,
        TranslationAllocatorKind.RCS_PULSE,
        "translation",
        ENGINE_FRAME,
        2.0,
        rcs_thrusters=thrusters,
        pulse_window_s=0.5,
    )
    stack = RpoReferenceFlightSoftwareStack(replace(base, allocator=allocator))
    stack.boot(boot_event())
    requested = stack.step(navigation_batch(1))
    assert any(field.name.startswith("requested_impulse") for field in requested.telemetry[0].fields)

    time = clock(2)
    realized = InputEvent(
        PacketId("translation-telemetry", BOOT_ID, 0),
        InputKind.ACTUATOR_TELEMETRY,
        time,
        time,
        Quality(),
        ActuatorTelemetryPayload("translation", (TelemetryField("impulse_n_s", 0.12, "N*s"),)),
    )
    reviewed = stack.step(batch(2, ideal_event(1, 2), relative_event(1, 2), realized))
    assert telemetry_fields(reviewed)["realized.translation.impulse_n_s"] == 0.12


@pytest.mark.parametrize("autonomous", [False, True])
def test_command_interlock_blocks_all_publication_until_cleared(autonomous: bool) -> None:
    from sim.flight_software.loads import ConstraintKind
    from sim.gnc.operations_v2 import HcwManeuverConfig
    from sim.tests.fsw_v2_helpers import attitude_config

    base = rpo_config()
    interlock = replace(safety_constraint(2_000.0), kind=ConstraintKind.COMMAND_INTERLOCK)
    attitude = attitude_config()
    stack = RpoReferenceFlightSoftwareStack(
        replace(
            base,
            executive=replace(base.executive, constraints=(interlock,)),
            autonomous_maneuver=HcwManeuverConfig(enabled=autonomous),
            attitude_allocator=attitude.allocator,
            attitude_reference=attitude.reference,
            require_pointing_for_translation=False,
        )
    )
    stack.boot(boot_event())
    blocked = stack.step(navigation_batch(1, range_m=1_000.0))
    assert telemetry_fields(blocked)["constraint_violation_count"] == 1
    assert blocked.commands == ()
    if autonomous:
        assert telemetry_fields(blocked)["maneuver_plan_state"] == "planned"
    cleared = stack.step(navigation_batch(2, range_m=3_000.0))
    assert {command.actuator_id for command in cleared.commands} == {"translation", "attitude-actuator"}


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_delayed_hcw_burn_uses_current_navigation_after_interlock_and_restore(backend):
    from sim.flight_software.loads import ConstraintKind
    from sim.gnc.operations_v2 import HcwManeuverConfig

    base = rpo_config()
    interlock = replace(safety_constraint(2_000.0), kind=ConstraintKind.COMMAND_INTERLOCK)
    config = replace(
        base, executive=replace(base.executive, constraints=(interlock,)),
        autonomous_maneuver=HcwManeuverConfig(enabled=True), measurement_stale_after_s=0.05,
    )
    stack = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
    stack.boot(boot_event())
    blocked = stack.step(navigation_batch(1))
    assert not blocked.commands
    resumed = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
    resumed.boot(boot_event())
    resumed.restore(stack.snapshot())
    assert not resumed.step(batch(2, ideal_event(1, 2))).commands  # No fresh target.
    current = batch(3, ideal_event(2, 3), relative_event(2, 3, range_m=3000.0, los=(-1.0, 0.0, 0.0)))
    delayed = resumed.step(current)
    fresh = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
    fresh.boot(boot_event())
    expected = fresh.step(current)
    assert delayed.commands[0].payload.force_n == pytest.approx(expected.commands[0].payload.force_n)
    miss = "maneuver_plan_predicted_miss_distance_m"
    assert telemetry_fields(delayed)[miss] == pytest.approx(telemetry_fields(expected)[miss])
    assert telemetry_fields(delayed)["maneuver_plan_id"] == telemetry_fields(blocked)["maneuver_plan_id"]
    assert telemetry_fields(delayed)["maneuver_plan_state"] == "awaiting_receipt"
    assert not resumed.step(navigation_batch(4, range_m=3000.0)).commands


@pytest.mark.parametrize("rejected_first", [True, False])
def test_hcw_mixed_jet_receipts_do_not_repeat_first_burn(rejected_first):
    from sim.flight_software import ActuatorCommandReceipt, CommandDisposition
    from sim.gnc.operations_v2 import HcwManeuverConfig

    allocator = TranslationAllocatorConfig(
        SATELLITE_ID, TranslationAllocatorKind.RCS_PULSE, "translation", ENGINE_FRAME, 12.0,
        rcs_thrusters=(
            RcsThrusterBelief("minus-x", (-1.0, 0.0, 0.0), 5.0),
            RcsThrusterBelief("minus-y", (0.0, -1.0, 0.0), 5.0),
        ),
    )
    config = replace(rpo_config(), allocator=allocator, autonomous_maneuver=HcwManeuverConfig(enabled=True))
    stack = RpoReferenceFlightSoftwareStack(config)
    stack.boot(boot_event())
    commands = stack.step(navigation_batch(1)).commands
    assert len(commands) == 2
    for tick, command in enumerate(commands, start=2):
        now = clock(tick)
        rejected = (tick == 2) == rejected_first
        disposition = CommandDisposition.REJECTED_TIME if rejected else CommandDisposition.ACCEPTED
        receipt = InputEvent(
            PacketId("bus", BOOT_ID, tick), InputKind.ACTUATOR_RECEIPT, now, now, Quality(),
            ActuatorCommandReceipt(command.command_id, now, disposition),
        )
        inputs = navigation_batch(tick)
        output = stack.step(replace(inputs, events=(*inputs.events, receipt)))
        assert not output.commands
        assert telemetry_fields(output)["maneuver_plan_state"] == (
            "awaiting_receipt" if tick == 2 else "partial_acceptance"
        )
        restored = RpoReferenceFlightSoftwareStack(config)
        restored.boot(boot_event())
        restored.restore(stack.snapshot())
        stack = restored
    assert not stack.step(navigation_batch(4)).commands


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("accepted_on", [False, True])
def test_hcw_on_off_retry_distinguishes_shutdown_from_thrust(backend, accepted_on):
    from sim.flight_software import ActuatorCommandReceipt, CommandDisposition
    from sim.gnc.operations_v2 import HcwManeuverConfig

    allocator = TranslationAllocatorConfig(
        SATELLITE_ID, TranslationAllocatorKind.RCS_ON_OFF, "translation", ENGINE_FRAME, 12.0,
        rcs_thrusters=(
            RcsThrusterBelief("plus-z", (0.0, 0.0, 1.0), 5.0),
            RcsThrusterBelief("minus-x", (-1.0, 0.0, 0.0), 5.0),
            RcsThrusterBelief("minus-y", (0.0, -1.0, 0.0), 5.0),
        ),
    )
    config = replace(rpo_config(), allocator=allocator, autonomous_maneuver=HcwManeuverConfig(enabled=True))
    stack = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
    stack.boot(boot_event())
    commands = stack.step(navigation_batch(1)).commands
    assert [cmd.payload.enabled for cmd in commands] == [False, True, True]
    for tick, command in enumerate(commands, start=2):
        now = clock(tick)
        accepted = not command.payload.enabled or (accepted_on and tick == 3)
        disposition = CommandDisposition.ACCEPTED if accepted else CommandDisposition.REJECTED_TIME
        receipt = InputEvent(
            PacketId("bus", BOOT_ID, tick), InputKind.ACTUATOR_RECEIPT, now, now, Quality(),
            ActuatorCommandReceipt(command.command_id, now, disposition),
        )
        inputs = navigation_batch(tick)
        output = stack.step(replace(inputs, events=(*inputs.events, receipt)))
        if tick < 4:
            assert not output.commands
            restored = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
            restored.boot(boot_event())
            restored.restore(stack.snapshot())
            stack = restored
    if accepted_on:
        assert not output.commands
        assert telemetry_fields(output)["maneuver_plan_state"] == "partial_acceptance"
    else:
        assert [cmd.payload.enabled for cmd in output.commands] == [False, True, True]
        assert telemetry_fields(output)["maneuver_plan_state"] == "awaiting_receipt"
    assert not stack.step(navigation_batch(5)).commands


def test_command_interlock_cannot_consume_a_blocked_retreat_pulse() -> None:
    from sim.flight_software.loads import ConstraintKind
    from sim.gnc.executive_v2 import ActionDefinition, ActionKind

    base = rpo_config()
    interlock = replace(safety_constraint(2_000.0), kind=ConstraintKind.COMMAND_INTERLOCK)
    pulse = ActionDefinition("retreat", "passive_retreat", ActionKind.PULSED, pulse_count=1)
    executive = replace(base.executive, constraints=(interlock,), actions=(pulse,))
    stack = RpoReferenceFlightSoftwareStack(replace(base, executive=executive))
    stack.boot(boot_event())
    blocked = stack.step(navigation_batch(1, range_m=1_000.0))
    assert blocked.commands == ()
    cleared = stack.step(navigation_batch(2, range_m=3_000.0))
    assert telemetry_fields(cleared)["selected_mode"] == "passive_retreat"
    assert cleared.commands[0].payload.force_n[0] > 0.0
    after = stack.step(navigation_batch(3, range_m=3_000.0))
    assert telemetry_fields(after)["selected_mode"] == "ric_hold"


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_avoidance_screens_each_chief_with_its_own_mean_motion(backend):
    from sim.flight_software import IdealTrackedObjectStateMeasurement, MeasurementEvent
    from sim.gnc.operations_v2 import ConjunctionConfig
    from sim.tests.fsw_v2_helpers import INERTIAL_FRAME

    def tracked(name, radius, speed):
        epoch = clock(1)
        payload = IdealTrackedObjectStateMeasurement(name, (radius, 0.0, 0.0), (0.0, speed, 0.0))
        measurement = MeasurementEvent(name, payload.schema, epoch, INERTIAL_FRAME, payload)
        return InputEvent(PacketId(name, BOOT_ID, 0), InputKind.MEASUREMENT, epoch, epoch, Quality(), measurement)

    def screen(primary, mean_motion=0.0):
        base = rpo_config()
        config = replace(
            base,
            control=replace(base.control, target_id=primary, mean_motion_rad_s=mean_motion),
            conjunction=ConjunctionConfig(enabled=True, keep_out_radius_m=100.0, prediction_horizon_s=300.0),
        )
        stack = RpoReferenceFlightSoftwareStack(config, numeric_backend=backend)
        stack.boot(boot_event())
        events = batch(
            1,
            ideal_event(0, 1, position_m=(7e6, 0.0, 104.5), velocity_m_s=(0.0, 7546.0, 0.0)),
            tracked("target", 8e6, 7059.0),
            tracked("threat", 7e6, 7546.0),
        )
        return telemetry_fields(stack.step(events))

    # Pure cross-track motion reaches 104.5 cos(n * 300) at the horizon.
    # The 7000 km chief crosses 100 m. Using the 8000 km chief misses it.
    for primary in ("target", "threat"):
        result = screen(primary)
        assert result["maneuver_plan_target_id"] == "threat"
        assert result["maneuver_plan_predicted_miss_distance_m"] == pytest.approx(99.082686713)
    assert "maneuver_plan_target_id" not in screen("threat", mean_motion=0.00085)
