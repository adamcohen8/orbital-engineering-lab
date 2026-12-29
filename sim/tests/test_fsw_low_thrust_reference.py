from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sim.flight_software import (
    ContinuousEngineCommand,
    GoalDefinition,
    GoalMode,
    LowThrustReferenceFlightSoftwareStack,
    LowThrustReferenceStackConfig,
    MeasurementEvent,
    PacketId,
    Quality,
    VehicleResourceMeasurement,
    canonical_json_bytes,
)
from sim.flight_software.contracts import InputEvent, InputKind
from sim.gnc.executive_v2 import ReferenceExecutiveConfig
from sim.gnc.navigation_v2 import NavigationInitializationMode
from sim.gnc.operations_v2 import ResourceLimits
from sim.gnc.orbit_v2 import (
    TranslationAllocatorConfig,
    TranslationAllocatorKind,
    TranslationControlConfig,
    TranslationController,
    TranslationMode,
)
from sim.tests.fsw_v2_helpers import (
    BODY_FRAME,
    BOOT_ID,
    INERTIAL_FRAME,
    SATELLITE_ID,
    batch,
    boot_event,
    clock,
    ideal_event,
)
from sim.tests.fsw_v2_orbit_helpers import (
    ENGINE_FRAME,
    RELATIVE_FRAME,
    fault_event,
    gnss_event,
    navigation_batch,
    relative_event,
    telemetry_fields,
)


def _config(
    mode: TranslationMode = TranslationMode.LOW_THRUST_PHASING,
    *,
    max_force_n: float = 0.2,
    control_options: dict[str, object] | None = None,
) -> LowThrustReferenceStackConfig:
    goal_type = "low_thrust_phasing" if mode is TranslationMode.LOW_THRUST_PHASING else "orbital_elements"
    goal = GoalDefinition("phase", goal_type, GoalMode.TERMINAL, target_frame=RELATIVE_FRAME)
    mode_options: dict[str, object] = (
        {"target_relative_state_ric": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "approach_speed_m_s": 0.02}
        if mode is TranslationMode.LOW_THRUST_PHASING
        else {"target_semi_major_axis_m": 7_100_000.0, "target_eccentricity": 0.001}
    )
    mode_options.update(control_options or {})
    return LowThrustReferenceStackConfig(
        SATELLITE_ID,
        BODY_FRAME,
        INERTIAL_FRAME,
        RELATIVE_FRAME,
        NavigationInitializationMode.IDEAL,
        TranslationControlConfig(
            mode,
            100.0,
            0.002,
            target_id="target",
            **mode_options,
        ),
        TranslationAllocatorConfig(
            SATELLITE_ID,
            TranslationAllocatorKind.CONTINUOUS_ENGINE,
            "engine",
            ENGINE_FRAME,
            max_force_n,
            gimbal_limit_rad=0.5,
        ),
        ReferenceExecutiveConfig(goal, mode.value),
    )


def test_low_thrust_phasing_publishes_bounded_continuous_engine_command() -> None:
    stack = LowThrustReferenceFlightSoftwareStack(_config())
    stack.boot(boot_event())
    output = stack.step(navigation_batch(1, range_m=2_000.0))
    assert len(output.commands) == 1
    payload = output.commands[0].payload
    assert isinstance(payload, ContinuousEngineCommand)
    assert 0.0 < payload.throttle_0_1 <= 1.0
    assert len(payload.gimbal_angles_rad) == 2
    assert telemetry_fields(output)["selected_mode"] == "low_thrust_phasing"


def test_low_thrust_saturation_is_reported_and_snapshot_replay_is_exact() -> None:
    stack = LowThrustReferenceFlightSoftwareStack(_config(max_force_n=0.001))
    stack.boot(boot_event())
    stack.step(navigation_batch(1))
    snapshot = stack.snapshot()
    expected = stack.step(navigation_batch(2, range_m=1_500.0))
    stack.restore(snapshot)
    replay = stack.step(navigation_batch(2, range_m=1_500.0))
    assert canonical_json_bytes(replay.commands) == canonical_json_bytes(expected.commands)
    assert telemetry_fields(replay)["translation_allocation_status"] == "saturated"


def _window_batch(invocation: int):
    return batch(
        invocation,
        ideal_event(invocation, invocation),
        relative_event(invocation, invocation, range_m=2_000.0),
    )


def test_low_thrust_windows_coast_count_missed_opportunities_and_restart_exactly() -> None:
    stack = LowThrustReferenceFlightSoftwareStack(
        _config(
            control_options={
                "thrust_window_period_s": 0.4,
                "thrust_window_duration_s": 0.2,
            }
        )
    )
    stack.boot(boot_event())

    initial = stack.step(_window_batch(1))
    assert telemetry_fields(initial)["low_thrust_window_open"] is True
    assert initial.commands
    observed = stack.step(_window_batch(5))
    assert telemetry_fields(observed)["low_thrust_missed_window_count"] == 0
    snapshot = stack.snapshot()

    expected = stack.step(_window_batch(13))
    fields = telemetry_fields(expected)
    assert fields["low_thrust_window_open"] is True
    assert fields["low_thrust_missed_window_count"] == 1
    stack.restore(snapshot)
    replay = stack.step(_window_batch(13))
    assert canonical_json_bytes(replay) == canonical_json_bytes(expected)

    coast = stack.step(_window_batch(14))
    assert telemetry_fields(coast)["control_phase"] == "thrust_window_coast"
    payload = coast.commands[0].payload
    assert isinstance(payload, ContinuousEngineCommand)
    assert payload.throttle_0_1 == 0.0


def test_low_thrust_window_gap_after_restart_preserves_phase_and_missed_count() -> None:
    stack = LowThrustReferenceFlightSoftwareStack(
        _config(control_options={
            "thrust_window_period_s": 0.4,
            "thrust_window_duration_s": 0.2,
            "thrust_window_phase_s": 0.1,
        })
    )
    stack.boot(boot_event())
    stack.step(_window_batch(1))
    snapshot = stack.snapshot()
    # Window 0 was observed. Window 10,000 is opening, not yet closed.
    output = stack.step(_window_batch(40_001))
    fields = telemetry_fields(output)
    assert fields["low_thrust_window_open"] is True
    assert fields["low_thrust_missed_window_count"] == 9_999
    stack.restore(snapshot)
    assert canonical_json_bytes(stack.step(_window_batch(40_001))) == canonical_json_bytes(output)
    coast = telemetry_fields(stack.step(_window_batch(40_003)))
    assert coast["low_thrust_window_open"] is False
    assert coast["low_thrust_missed_window_count"] == 9_999


def test_low_thrust_window_retirement_touches_only_newly_closed_indices() -> None:
    control = TranslationController(
        _config(control_options={"thrust_window_period_s": 1.0, "thrust_window_duration_s": 0.5}).control
    )
    control.restore_state({
        "last_window_evaluation_ns": 500_000_000,
        "observed_thrust_windows": [0, 1, 3, 20],
        "missed_thrust_window_count": 7,
    })
    # The previous close is excluded. Indices 1 through 3 close now.
    assert not control._evaluate_thrust_window(3_500_000_000)
    assert control.snapshot_state()["observed_thrust_windows"] == [0, 20]
    assert control.missed_thrust_window_count == 8
    # No newly closed window on a repeated or earlier timestamp.
    assert not control._evaluate_thrust_window(3_500_000_000)
    assert not control._evaluate_thrust_window(2_500_000_000)
    assert control.missed_thrust_window_count == 8
    assert not control._evaluate_thrust_window(21_500_000_000)
    assert control.snapshot_state()["observed_thrust_windows"] == [0]
    assert control.missed_thrust_window_count == 26


@pytest.mark.parametrize("window_s", [0.0, 1.0])
@pytest.mark.parametrize("backdated", [False, True])
def test_element_window_replays_legacy_rows_and_preserves_exact_means(window_s, backdated) -> None:
    config = _config(TranslationMode.ORBITAL_ELEMENTS, control_options={"element_averaging_window_s": window_s})
    stack = LowThrustReferenceFlightSoftwareStack(config)
    stack.boot(boot_event())
    # Duplicate epochs at the inclusive lower edge and an intentionally
    # nonchronological snapshot test the stable ordering of retained rows.
    history = [[i * 1_000_000, 7_000_000.0 + i / 17.0, i / 1e6] for i in range(257)]
    history.insert(100, [100_000_000, 7_000_003.0, -0.0])
    if backdated:
        history.reverse()
    stack._controller.restore_state({"element_samples": history})
    assert stack._controller.snapshot_state()["element_samples"] == history
    checkpoint = stack.snapshot()
    output = stack.step(batch(11, ideal_event(1, 11)))
    state = stack._controller.snapshot_state()
    rows = state["element_samples"]
    expected = [sample for sample in history if sample[0] >= 1_100_000_000 - int(window_s * 1e9)]
    assert rows[:-1] == expected
    assert rows[-1][0] == 1_100_000_000
    assert stack._controller.element_averaging_sample_count == len(rows)
    # Compare the actual controller's errors against the original full-list
    # reductions. Do not assume a rolling sum gives the same result.
    solution = stack._navigator.solution(clock(11))
    stack._controller.restore_state({"element_samples": history})
    _, a_error, e_error = stack._controller._orbital_elements(solution)
    assert a_error == abs(config.control.target_semi_major_axis_m - float(np.mean([row[1] for row in rows])))
    assert e_error == abs(config.control.target_eccentricity - float(np.mean([row[2] for row in rows])))
    stack.restore(checkpoint)
    assert stack.snapshot() == checkpoint
    assert canonical_json_bytes(stack.step(batch(11, ideal_event(1, 11)))) == canonical_json_bytes(output)
    assert stack._controller.snapshot_state() == state


def test_element_window_recovers_after_mean_overflow_while_traceback_is_retained() -> None:
    config = _config(TranslationMode.ORBITAL_ELEMENTS, control_options={"element_averaging_window_s": 1.0})
    stack = LowThrustReferenceFlightSoftwareStack(config)
    stack.boot(boot_event())
    stack.step(batch(1, ideal_event(1, 1)))
    solution = stack._navigator.solution(clock(1))
    stack._controller.restore_state({"element_samples": [[0, 1e308, 0.0], [1, 1e308, -0.0]]})
    with np.errstate(over="raise"), pytest.raises(FloatingPointError) as error:
        stack._controller._orbital_elements(solution)
    assert error.value is not None
    stack._controller._orbital_elements(replace(solution, generated_at=clock(12)))
    assert stack._controller.element_averaging_sample_count == 1


def test_low_thrust_power_inhibition_and_resumption_are_stack_owned() -> None:
    base = _config()
    config = replace(
        base,
        resources=ResourceLimits(minimum_available_power_w=50.0),
        executive=replace(base.executive, recovery_clear_dwell_s=0.0),
    )
    stack = LowThrustReferenceFlightSoftwareStack(config)
    stack.boot(boot_event())

    def resource_event(sequence: int, tick: int, power_w: float) -> InputEvent:
        time = clock(tick)
        payload = VehicleResourceMeasurement(available_power_w=power_w)
        measurement = MeasurementEvent("platform", payload.schema, time, BODY_FRAME, payload)
        return InputEvent(
            PacketId("platform", BOOT_ID, sequence),
            InputKind.MEASUREMENT,
            time,
            time,
            Quality(),
            measurement,
        )

    inhibited = stack.step(
        batch(1, ideal_event(0, 1), relative_event(0, 1), resource_event(0, 1, 10.0))
    )
    inhibited_fields = telemetry_fields(inhibited)
    assert inhibited_fields["resource_command_allowed"] is False
    assert inhibited_fields["resource_violation.available_power_low"] is True
    assert inhibited.commands == ()

    resumed = stack.step(
        batch(2, ideal_event(1, 2), relative_event(1, 2), resource_event(1, 2, 100.0))
    )
    assert telemetry_fields(resumed)["resource_command_allowed"] is True
    assert resumed.commands


@pytest.mark.parametrize("mode", (TranslationMode.LOW_THRUST_PHASING, TranslationMode.ORBITAL_ELEMENTS))
def test_each_advertised_low_thrust_mode_has_nominal_saturation_infeasible_and_fault_evidence(
    mode: TranslationMode,
) -> None:
    nominal = LowThrustReferenceFlightSoftwareStack(_config(mode))
    nominal.boot(boot_event())
    nominal_output = nominal.step(navigation_batch(1))
    assert isinstance(nominal_output.commands[0].payload, ContinuousEngineCommand)
    assert telemetry_fields(nominal_output)["selected_mode"] == mode.value

    saturated = LowThrustReferenceFlightSoftwareStack(_config(mode, max_force_n=1.0e-9))
    saturated.boot(boot_event())
    assert telemetry_fields(saturated.step(navigation_batch(1)))["translation_allocation_status"] == "saturated"

    cold = replace(_config(mode), navigation_initialization=NavigationInitializationMode.COLD)
    infeasible = LowThrustReferenceFlightSoftwareStack(cold)
    infeasible.boot(boot_event())
    events = [gnss_event(0, 1)]
    if mode is TranslationMode.LOW_THRUST_PHASING:
        events.append(relative_event(0, 1))
    infeasible_output = infeasible.step(batch(1, *events))
    assert telemetry_fields(infeasible_output)["translation_allocation_status"] == "infeasible"

    faulted = LowThrustReferenceFlightSoftwareStack(_config(mode))
    faulted.boot(boot_event())
    faulted.step(navigation_batch(1))
    sensor_fault = faulted.step(
        batch(
            2,
            fault_event(0, 2, "ideal-own-state"),
            ideal_event(1, 2),
            relative_event(1, 2),
        )
    )
    assert telemetry_fields(sensor_fault)["executive_phase"] == "recovery"
    actuator_fault = faulted.step(
        batch(
            3,
            fault_event(1, 3, "ideal-own-state", active=False),
            fault_event(2, 3, "engine"),
            ideal_event(2, 3),
            relative_event(2, 3),
        )
    )
    assert actuator_fault.commands == ()
