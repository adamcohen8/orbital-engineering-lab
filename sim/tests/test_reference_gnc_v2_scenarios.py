from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sim.flight_software import (
    GoalDefinition,
    GoalMode,
    IdealWrenchCommand,
    OrbitReferenceFlightSoftwareStack,
    OrbitReferenceStackConfig,
    RpoReferenceFlightSoftwareStack,
)
from sim.gnc.executive_v2 import ReferenceExecutiveConfig
from sim.gnc.navigation_v2 import NavigationInitializationMode
from sim.gnc.orbit_v2 import (
    RcsThrusterBelief,
    ScheduledBurn,
    TranslationAllocatorConfig,
    TranslationAllocatorKind,
    TranslationControlConfig,
    TranslationController,
    TranslationMode,
)
from sim.tests.fsw_v2_helpers import BODY_FRAME, INERTIAL_FRAME, SATELLITE_ID, batch, boot_event, ideal_event
from sim.tests.fsw_v2_orbit_helpers import (
    ENGINE_FRAME,
    RELATIVE_FRAME,
    fault_event,
    gnss_event,
    navigation_batch,
    rpo_config,
    telemetry_fields,
)


def _orbit_config(control: TranslationControlConfig, goal_type: str) -> OrbitReferenceStackConfig:
    goal = GoalDefinition("orbit-goal", goal_type, GoalMode.TERMINAL, target_frame=INERTIAL_FRAME)
    return OrbitReferenceStackConfig(
        SATELLITE_ID,
        BODY_FRAME,
        INERTIAL_FRAME,
        RELATIVE_FRAME,
        NavigationInitializationMode.IDEAL,
        control,
        TranslationAllocatorConfig(
            SATELLITE_ID,
            TranslationAllocatorKind.IDEAL_WRENCH,
            "translation",
            INERTIAL_FRAME,
            5.0,
        ),
        ReferenceExecutiveConfig(goal, control.default_mode.value, recovery_mode=control.default_mode.value),
    )


def _orbit_stack(control: TranslationControlConfig, goal_type: str) -> OrbitReferenceFlightSoftwareStack:
    config = _orbit_config(control, goal_type)
    stack = OrbitReferenceFlightSoftwareStack(config)
    stack.boot(boot_event())
    return stack


def test_stationkeeping_reference_uses_si_state_and_force_command() -> None:
    control = TranslationControlConfig(
        TranslationMode.STATIONKEEPING,
        100.0,
        0.02,
        target_state_eci=(7_000_100.0, 0.0, 0.0, 0.0, 7_500.0, 0.0),
        position_tolerance_m=1.0,
    )
    output = _orbit_stack(control, "orbit.stationkeeping").step(batch(1, ideal_event(0, 1)))
    assert isinstance(output.commands[0].payload, IdealWrenchCommand)
    assert output.commands[0].payload.force_n[0] > 0.0
    assert telemetry_fields(output)["selected_mode"] == "stationkeeping"


def test_ideal_wrench_command_is_expressed_in_actuator_body_frame() -> None:
    control = TranslationControlConfig(
        TranslationMode.STATIONKEEPING,
        100.0,
        0.02,
        target_state_eci=(7_000_100.0, 0.0, 0.0, 0.0, 7_500.0, 0.0),
        position_tolerance_m=1.0,
    )
    half = float(np.sqrt(0.5))
    output = _orbit_stack(control, "orbit.stationkeeping").step(
        batch(1, ideal_event(0, 1, quaternion=(half, 0.0, 0.0, -half)))
    )

    force_body = np.asarray(output.commands[0].payload.force_n, dtype=float)  # type: ignore[union-attr]
    assert abs(force_body[0]) < 1.0e-12
    assert force_body[1] > 0.0


def test_orbital_element_reference_generates_bounded_element_trim() -> None:
    control = TranslationControlConfig(
        TranslationMode.ORBITAL_ELEMENTS,
        100.0,
        0.001,
        target_semi_major_axis_m=7_100_000.0,
        target_eccentricity=0.001,
        position_tolerance_m=100.0,
    )
    output = _orbit_stack(control, "orbital_elements").step(batch(1, ideal_event(0, 1)))
    assert output.commands
    assert 0.0 < telemetry_fields(output)["requested_force_n"] <= 0.1


def test_atmospheric_pass_recovery_is_state_driven_and_restart_safe() -> None:
    control = TranslationControlConfig(
        TranslationMode.ATMOSPHERIC_PASS,
        100.0,
        0.01,
        atmospheric_prograde_acceleration_m_s2=0.01,
        atmospheric_pass_entry_altitude_m=180_000.0,
        atmospheric_pass_exit_altitude_m=190_000.0,
        atmospheric_recovery_delta_v_m_s=0.002,
    )
    stack = _orbit_stack(control, "orbit.atmospheric_pass")
    earth_radius_m = 6_378_137.0

    before = stack.step(batch(1, ideal_event(0, 1, position_m=(earth_radius_m + 200_000.0, 0.0, 0.0))))
    assert telemetry_fields(before)["control_phase"] == "awaiting_pass"
    assert before.commands[0].payload.force_n == pytest.approx((0.0, 0.0, 0.0))  # type: ignore[union-attr]

    inside = stack.step(batch(2, ideal_event(1, 2, position_m=(earth_radius_m + 175_000.0, 0.0, 0.0))))
    assert telemetry_fields(inside)["control_phase"] == "atmospheric_pass"
    assert inside.commands[0].payload.force_n == pytest.approx((0.0, 0.0, 0.0))  # type: ignore[union-attr]

    snapshot = stack.snapshot()
    restored = _orbit_stack(control, "orbit.atmospheric_pass")
    restored.restore(snapshot)
    exited = restored.step(batch(3, ideal_event(2, 3, position_m=(earth_radius_m + 195_000.0, 0.0, 0.0))))
    assert telemetry_fields(exited)["control_phase"] == "post_pass_recovery"
    assert exited.commands[0].payload.force_n[1] > 0.0  # type: ignore[union-attr]

    complete = restored.step(batch(6, ideal_event(3, 6, position_m=(earth_radius_m + 200_000.0, 0.0, 0.0))))
    assert telemetry_fields(complete)["goal_state"] == "achieved"
    assert telemetry_fields(complete)["command_count"] == 0


@pytest.mark.parametrize("rejected", [False, True])
def test_scheduled_burn_completion_accounts_for_every_command_across_restart(rejected: bool) -> None:
    from sim.flight_software import (
        ActuatorCommandReceipt,
        CommandDisposition,
        InputEvent,
        InputKind,
        PacketId,
        Quality,
    )
    from sim.tests.fsw_v2_helpers import clock

    def receipt(tick: int, command_id: PacketId, disposition: CommandDisposition) -> InputEvent:
        time = clock(tick)
        return InputEvent(
            PacketId("bus", "boot", tick),
            InputKind.ACTUATOR_RECEIPT,
            time,
            time,
            Quality(),
            ActuatorCommandReceipt(command_id, time, disposition),
        )

    control = TranslationControlConfig(
        TranslationMode.SCHEDULED_BURN,
        100.0,
        0.01,
        scheduled_burns=(ScheduledBurn(100_000_000, 200_000_000, (0.001, 0.0, 0.0)),),
    )
    stack = _orbit_stack(control, "orbit.scheduled_burn")
    first = stack.step(batch(1, ideal_event(0, 1)))
    disposition = CommandDisposition.REJECTED_INTERLOCK if rejected else CommandDisposition.ACCEPTED
    second = stack.step(batch(2, ideal_event(1, 2), receipt(2, first.commands[0].command_id, disposition)))
    restored = _orbit_stack(control, "orbit.scheduled_burn")
    restored.restore(stack.snapshot())
    last_receipt = receipt(3, second.commands[0].command_id, CommandDisposition.ACCEPTED)
    fields = telemetry_fields(restored.step(batch(3, ideal_event(2, 3), last_receipt)))
    assert fields["scheduled_burn_pending_receipts"] == 0
    assert fields["scheduled_burn_receipt_failed"] is rejected
    assert (fields["goal_state"] == "achieved") is not rejected


def test_scheduled_burns_reject_overlapping_intervals() -> None:
    with pytest.raises(ValueError, match="must not overlap"):
        TranslationControlConfig(
            TranslationMode.SCHEDULED_BURN,
            100.0,
            0.01,
            scheduled_burns=(
                ScheduledBurn(1_000_000_000, 2_000_000_000, (0.001, 0.0, 0.0)),
                ScheduledBurn(2_000_000_000, 1_000_000_000, (0.001, 0.0, 0.0)),
            ),
        )


def test_rpo_hold_command_has_the_expected_closed_loop_direction() -> None:
    stack = RpoReferenceFlightSoftwareStack(rpo_config())
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1, range_m=1_000.0, rate_m_s=0.0))
    force_x = output.commands[0].payload.force_n[0]  # type: ignore[union-attr]
    # The canonical relative state is deputy minus chief.  A positive radial
    # displacement therefore requires a negative radial correction.
    assert force_x < 0.0
    acceleration = force_x / 100.0
    propagated_relative_x = 1_000.0 + 0.5 * acceleration * 10.0**2
    assert propagated_relative_x < 1_000.0


@pytest.mark.parametrize(
    ("mode", "goal_type", "control_changes"),
    (
        (
            TranslationMode.SCHEDULED_BURN,
            "orbit.scheduled_burn",
            {"scheduled_burns": (ScheduledBurn(0, 1_000_000_000, (0.001, 0.0, 0.0)),)},
        ),
        (
            TranslationMode.STATIONKEEPING,
            "orbit.stationkeeping",
            {"target_state_eci": (7_000_100.0, 0.0, 0.0, 0.0, 7_500.0, 0.0)},
        ),
        (
            TranslationMode.ORBITAL_ELEMENTS,
            "orbital_elements",
            {"target_semi_major_axis_m": 7_100_000.0, "target_eccentricity": 0.001},
        ),
        (
            TranslationMode.ATMOSPHERIC_PASS,
            "orbit.atmospheric_pass",
            {
                "atmospheric_raise_start_ns": 0,
                "atmospheric_raise_end_ns": 1_000_000_000,
                "atmospheric_prograde_acceleration_m_s2": 0.001,
            },
        ),
    ),
)
def test_each_advertised_orbit_mode_has_saturation_infeasible_and_fault_evidence(
    mode: TranslationMode,
    goal_type: str,
    control_changes: dict[str, object],
) -> None:
    control = TranslationControlConfig(mode, 100.0, 1.0e-9, **control_changes)
    config = _orbit_config(control, goal_type)

    saturated = OrbitReferenceFlightSoftwareStack(config)
    saturated.boot(boot_event())
    assert telemetry_fields(saturated.step(batch(1, ideal_event(0, 1))))["control_saturated"] is True

    continuous_allocator = TranslationAllocatorConfig(
        SATELLITE_ID,
        TranslationAllocatorKind.CONTINUOUS_ENGINE,
        "translation",
        ENGINE_FRAME,
        5.0,
    )
    infeasible = OrbitReferenceFlightSoftwareStack(
        replace(
            config,
            navigation_initialization=NavigationInitializationMode.COLD,
            allocator=continuous_allocator,
        )
    )
    infeasible.boot(boot_event())
    infeasible_output = infeasible.step(batch(1, gnss_event(0, 1)))
    assert telemetry_fields(infeasible_output)["translation_allocation_status"] == "infeasible"

    faulted = OrbitReferenceFlightSoftwareStack(config)
    faulted.boot(boot_event())
    faulted.step(batch(1, ideal_event(0, 1)))
    sensor_fault = faulted.step(batch(2, fault_event(0, 2, "ideal-own-state"), ideal_event(1, 2)))
    assert telemetry_fields(sensor_fault)["executive_phase"] == "recovery"
    actuator_fault = faulted.step(
        batch(
            3,
            fault_event(1, 3, "ideal-own-state", active=False),
            fault_event(2, 3, "translation"),
            ideal_event(2, 3),
        )
    )
    assert actuator_fault.commands == ()


@pytest.mark.parametrize("window_s,expected_s", [(1.0, 0.1), (0.1, 0.05)])
def test_finite_rcs_burn_applies_duty_fraction_inside_validity(window_s, expected_s):
    # A 100 kg spacecraft requests 0.5 N for the last 0.2 seconds.
    control = TranslationControlConfig(
        TranslationMode.SCHEDULED_BURN, 100.0, 0.02, validity_ticks=10,
        scheduled_burns=(ScheduledBurn(100_000_000, 200_000_000, (0.005, 0.0, 0.0)),),
    )
    base = _orbit_config(control, "orbit.scheduled_burn")
    allocator = replace(
        base.allocator, kind=TranslationAllocatorKind.RCS_PULSE, actuator_frame=ENGINE_FRAME,
        rcs_thrusters=(RcsThrusterBelief("jet", (1.0, 0.0, 0.0), 1.0),), pulse_window_s=window_s,
    )
    stack = OrbitReferenceFlightSoftwareStack(replace(base, allocator=allocator))
    stack.boot(boot_event())
    output = stack.step(batch(1, ideal_event(0, 1)))
    assert output.commands[0].payload.duration_s == pytest.approx(expected_s)
    assert telemetry_fields(output)["requested_impulse.jet_n_s"] == pytest.approx(expected_s)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("task_ticks,stale_after_s", [(10, 1.0), (1, 1.0), (10, 0.05)])
def test_conjunction_release_rechecks_held_navigation(backend, task_ticks, stale_after_s):
    from sim.core.models import StateTruth
    from sim.gnc.operations_v2 import ConjunctionConfig
    from sim.runtime.satellites.flight_software_runtime import SatelliteFlightSoftwareRuntime, ideal_wrench_device

    base = rpo_config()
    config = replace(
        base,
        control=replace(base.control, mean_motion_rad_s=0.0011),
        conjunction=ConjunctionConfig(enabled=True, prediction_horizon_s=2.0, maneuver_lead_time_s=0.1),
        measurement_stale_after_s=stale_after_s,
    )
    device, hardware = ideal_wrench_device(
        SATELLITE_ID, "translation", INERTIAL_FRAME, max_force_n=5.0, max_torque_n_m=1.0,
    )
    tick = 100_000_000
    runtime = SatelliteFlightSoftwareRuntime(
        satellite_id=SATELLITE_ID,
        stack=RpoReferenceFlightSoftwareStack(config, numeric_backend=backend),
        devices=(device,),
        hardware={"translation": hardware},
        inertial_frame=INERTIAL_FRAME,
        body_frame=BODY_FRAME,
        task_period_ns=task_ticks * tick,
        sensor_period_ns=10 * tick,
        tick_period_ns=tick,
        reference_object_id="target",
    )
    own = StateTruth(
        position_eci_km=np.array([7000.0, 0.0, 0.05]),
        velocity_eci_km_s=np.array([0.0, 7.5, 0.0]),
        attitude_quat_bn=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_rate_body_rad_s=np.zeros(3),
        mass_kg=100.0,
        t_s=0.0,
    )
    target = replace(own, position_eci_km=np.array([7000.0, 0.0, 0.0]))
    runtime.prepare_interval(own, start_time_ns=0, world_truth={"target": target})
    initial = runtime.evidence.outputs[0]
    assert telemetry_fields(initial)["maneuver_plan_state"] == "planned"
    assert not initial.commands
    assert runtime.next_hard_boundary_ns(after_time_ns=0, before_time_ns=10 * tick) == tick
    runtime.prepare_interval(own, start_time_ns=tick)
    assert len(runtime.evidence.outputs) == 2
    reasons = runtime.evidence.invocations[1]["task_releases"][0]["release_reasons"]
    assert "requested_release" in reasons and "sensor_sample" not in reasons
    assert ("scheduled_task" in reasons) == (task_ticks == 1)
    due = runtime.evidence.outputs[1]
    assert not due.requested_next_invocations
    if stale_after_s < 0.1:
        assert "maneuver_plan_id" not in telemetry_fields(due)
        assert not due.commands
    else:
        assert telemetry_fields(due)["maneuver_plan_state"] == "awaiting_receipt"
        assert len(due.commands) == 1
        assert due.commands[0].payload.force_n == pytest.approx((0.0, 0.0, 5.0))


def test_short_burn_between_periodic_releases_reaches_the_command_bus() -> None:
    from sim.core.models import StateTruth
    from sim.runtime.satellites.flight_software_runtime import SatelliteFlightSoftwareRuntime, ideal_wrench_device

    control = TranslationControlConfig(
        TranslationMode.SCHEDULED_BURN,
        100.0,
        0.01,
        validity_ticks=1_000_000_000,
        scheduled_burns=(ScheduledBurn(250_000_000, 100_000_000, (0.001, 0.0, 0.0)),),
    )
    device, hardware = ideal_wrench_device(
        SATELLITE_ID, "translation", INERTIAL_FRAME, max_force_n=5.0, max_torque_n_m=1.0,
    )
    runtime = SatelliteFlightSoftwareRuntime(
        satellite_id=SATELLITE_ID,
        stack=OrbitReferenceFlightSoftwareStack(_orbit_config(control, "orbit.scheduled_burn")),
        devices=(device,),
        hardware={"translation": hardware},
        inertial_frame=INERTIAL_FRAME,
        body_frame=BODY_FRAME,
        task_period_ns=1_000_000_000,
        tick_period_ns=1,
    )
    truth = StateTruth(
        position_eci_km=np.array([7000.0, 0.0, 0.0]),
        velocity_eci_km_s=np.array([0.0, 7.5, 0.0]),
        attitude_quat_bn=np.array([1.0, 0.0, 0.0, 0.0]),
        angular_rate_body_rad_s=np.zeros(3),
        mass_kg=100.0,
        t_s=0.0,
    )
    runtime.prepare_interval(truth, start_time_ns=0)
    start = runtime.next_hard_boundary_ns(after_time_ns=0, before_time_ns=1_000_000_000)
    assert start == 250_000_000
    runtime.prepare_interval(truth, start_time_ns=start)
    assert runtime.next_hard_boundary_ns(after_time_ns=start, before_time_ns=1_000_000_000) == 350_000_000
    runtime.command_interval(truth, start_time_ns=start, end_time_ns=350_000_000)
    assert runtime.evidence.realizations[-1].realized_force_n == pytest.approx((0.1, 0.0, 0.0))
    runtime.command_interval(truth, start_time_ns=350_000_000, end_time_ns=1_000_000_000)
    assert runtime.evidence.realizations[-1].realized_force_n == pytest.approx((0.0, 0.0, 0.0))


@pytest.mark.parametrize("blocked_tick", [None, 1, 2])
def test_scheduled_burn_completion_requires_each_window_across_restart(blocked_tick) -> None:
    from sim.flight_software import (
        ActuatorCommandReceipt,
        CommandDisposition,
        InputEvent,
        InputKind,
        PacketId,
        Quality,
    )
    from sim.flight_software.loads import ConstraintKind
    from sim.tests.fsw_v2_helpers import clock
    from sim.tests.fsw_v2_orbit_helpers import safety_constraint

    control = TranslationControlConfig(
        TranslationMode.SCHEDULED_BURN, 100.0, 0.01,
        scheduled_burns=(
            ScheduledBurn(100_000_000, 100_000_000, (0.001, 0.0, 0.0)),
            ScheduledBurn(200_000_000, 100_000_000, (0.0, 0.001, 0.0)),
        ),
    )
    base = _orbit_config(control, "orbit.scheduled_burn")
    interlock = replace(safety_constraint(2_000.0), kind=ConstraintKind.COMMAND_INTERLOCK)
    config = replace(base, executive=replace(base.executive, constraints=(interlock,)))
    stack = OrbitReferenceFlightSoftwareStack(config)
    stack.boot(boot_event())
    receipts = ()
    for tick in (1, 2, 3):
        inputs = navigation_batch(tick, range_m=1_000.0 if tick == blocked_tick else 3_000.0)
        output = stack.step(replace(inputs, events=(*inputs.events, *receipts)))
        if tick < 3:
            assert bool(output.commands) == (tick != blocked_tick)
        now = clock(tick + 1)
        receipts = tuple(
            InputEvent(
                PacketId("bus", "boot", tick), InputKind.ACTUATOR_RECEIPT, now, now, Quality(),
                ActuatorCommandReceipt(command.command_id, now, CommandDisposition.ACCEPTED),
            )
            for command in output.commands
        )
        if tick == 1:
            restored = OrbitReferenceFlightSoftwareStack(config)
            restored.boot(boot_event())
            restored.restore(stack.snapshot())
            stack = restored
    fields = telemetry_fields(output)
    assert fields["scheduled_burn_pending_receipts"] == 0
    assert (fields["goal_state"] == "achieved") == (blocked_tick is None)


def test_scheduled_burn_lookup_handles_adjacent_burns_gaps_and_off_grid_releases() -> None:
    tick = 100_000_000
    burns = (
        ScheduledBurn(2 * tick, 2 * tick, (0.001, 0.0, 0.0)),
        ScheduledBurn(4 * tick, tick, (0.002, 0.0, 0.0)),
        ScheduledBurn(6 * tick + 1, 2 * tick, (0.003, 0.0, 0.0)),
    )
    control = TranslationControlConfig(
        TranslationMode.SCHEDULED_BURN, 100.0, 0.01, validity_ticks=10, scheduled_burns=burns,
    )
    stack = _orbit_stack(control, "orbit.scheduled_burn")
    for at, phase, next_tick, expires, accel in (
        (1, "coast_to_burn", 2, None, None),
        (2, "finite_burn", 4, 4, 0.001),
        (3, "finite_burn", 4, 4, 0.001),
        (4, "finite_burn", 7, 5, 0.002),
        (5, "coast_to_burn", 7, None, None),
        (6, "coast_to_burn", 7, None, None),
        (7, "finite_burn", None, 8, 0.003),
        (9, "complete", None, None, None),
    ):
        if at == 4:
            checkpoint = stack.snapshot()
            stack = _orbit_stack(control, "orbit.scheduled_burn")
            stack.restore(checkpoint)
        output = stack.step(batch(at, ideal_event(at - 1, at)))
        fields = telemetry_fields(output)
        assert fields["control_phase"] == phase
        releases = [r.release_at.ticks for r in output.requested_next_invocations if r.task_id == "scheduled_burn"]
        assert releases == ([] if next_tick is None else [next_tick])
        if expires is not None:
            assert output.commands[0].validity.expires_at.ticks == expires
            assert fields["scheduled_burn_original_accel_m_s2"] == accel


def test_scheduled_burn_candidates_accept_rewind_and_fall_back_on_other_schedules() -> None:
    burns = tuple(ScheduledBurn(10 * i, 5, (0.001, 0.0, 0.0)) for i in range(100))
    control = TranslationControlConfig(TranslationMode.SCHEDULED_BURN, 100.0, 0.01, scheduled_burns=burns)
    controller = TranslationController(control)

    def window(items, now):
        active = next((b for b in items if b.start_time_ns <= now < b.start_time_ns + b.duration_ns), None)
        future = next((b for b in items if b.start_time_ns > now), None)
        return active, future

    for now in (999, 105, 0, 44, 1000, 85, 90):
        candidates = controller._burn_candidates(burns, now)
        assert len(candidates) <= 2
        assert window(candidates, now) == window(burns, now)

    replacement = burns[20:]
    controller.config = replace(control, scheduled_burns=replacement)
    assert controller._burn_candidates(replacement, 400) is replacement
    nonstandard = (replace(burns[0], duration_ns=5.0), *burns[1:])
    other = TranslationController(replace(control, scheduled_burns=nonstandard))
    assert other._burn_candidates(nonstandard, 400) is nonstandard
