from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from sim.actuators.command_bus import ActuatorDeviceDefinition, ExpiryBehavior
from sim.actuators.physical import ContinuousEngineHardware, ReactionWheelHardware
from sim.config import scenario_config_from_dict
from sim.core.models import StateTruth
from sim.flight_software import (
    ActuatorCommand,
    ContinuousEngineCommand,
    FrameId,
    PacketId,
    PassiveFlightSoftwareStack,
    PassiveStackConfig,
    ReactionWheelTorqueCommand,
    ValidityInterval,
)
from sim.flight_software.schemas import _to_primitive_trusted
from sim.runtime.satellite_factory import _scenario_uses_aerodynamic_lift
from sim.runtime.satellites.flight_software_runtime import SatelliteFlightSoftwareRuntime
from sim.single_run import _run_single_config, _SingleRunEngine


def _actuator_config(tmp_path: Path) -> dict:
    return {
        "scenario_name": "actuator_runtime_integration",
        "objects": {
            "reference": {
                "enabled": True,
                "specs": {"mass_kg": 500.0},
                "initial_state": {
                    "position_eci_km": [7000.0, 0.0, 0.0],
                    "velocity_eci_km_s": [0.0, 7.5, 0.0],
                },
                "flight_software": {
                    "stack": "fsw.passive",
                    "hardware_profile": "hardware.passive.v1",
                },
            },
            "target": {
                "enabled": True,
                "specs": {
                    "mass_kg": 500.0,
                    "dry_mass_kg": 450.0,
                    "fuel_mass_kg": 50.0,
                    "isp_s": 1600.0,
                },
                "initial_state": {
                    "relative_to": "reference",
                    "relative_ric_rect": [0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                },
                "flight_software": {
                    "stack": "fsw.low_thrust_reference",
                    "hardware_profile": "hardware.continuous_engine.v1",
                    "task_period_s": 1.0,
                    "params": {
                        "translation_mode": "low_thrust_phasing",
                        "reference_object_id": "reference",
                        "target_relative_state_ric_m": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        "max_force_n": 0.5,
                        "max_acceleration_m_s2": 0.001,
                    },
                },
            }
        },
        "simulator": {
            "duration_s": 2.0,
            "dt_s": 1.0,
            "termination": {"earth_impact_enabled": False},
            "dynamics": {"attitude": {"enabled": False}},
        },
        "outputs": {
            "output_dir": str(tmp_path),
            "mode": "save",
            "stats": {
                "print_summary": False,
                "save_json": False,
                "save_csv": False,
                "save_full_log": False,
                "controller_debug": True,
            },
            "plots": {"enabled": False, "figure_ids": []},
            "animations": {"enabled": False, "types": []},
        },
    }


def _mixed_propulsion_attitude_runtime(
    *,
    dry_mass_kg: float,
    initial_checkpoint: dict[str, object] | None = None,
    publish_commands: bool = True,
) -> tuple[SatelliteFlightSoftwareRuntime, StateTruth]:
    body = FrameId("BODY", "1")
    inertial = FrameId("ECI", "1")
    devices = (
        ActuatorDeviceDefinition("sat", "engine", body, (ContinuousEngineCommand,), ExpiryBehavior.ZERO),
        ActuatorDeviceDefinition("sat", "wheels", body, (ReactionWheelTorqueCommand,), ExpiryBehavior.ZERO),
    )
    runtime = SatelliteFlightSoftwareRuntime(
        satellite_id="sat",
        stack=PassiveFlightSoftwareStack(PassiveStackConfig("sat")),
        devices=devices,
        hardware={
            "engine": ContinuousEngineHardware("engine", max_thrust_n=1.0, specific_impulse_s=100.0),
            "wheels": ReactionWheelHardware(
                "wheels",
                axes_body=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                max_torque_n_m=(1.0, 1.0, 1.0),
                max_momentum_n_m_s=(1.0, 1.0, 1.0),
            ),
        },
        inertial_frame=inertial,
        body_frame=body,
        task_period_ns=1_000_000_000,
        tick_period_ns=1,
        dry_mass_kg=dry_mass_kg,
        initial_checkpoint=initial_checkpoint,
    )
    if publish_commands:
        issued = runtime.clock_tag(0)
        validity = ValidityInterval(issued, runtime.clock_tag(2_000_000_000))
        runtime.command_bus.publish_all(
            (
                ActuatorCommand(
                    PacketId("test", "boot", 0),
                    "sat",
                    "engine",
                    issued,
                    validity,
                    body,
                    ContinuousEngineCommand(1.0),
                ),
                ActuatorCommand(
                    PacketId("test", "boot", 1),
                    "sat",
                    "wheels",
                    issued,
                    validity,
                    body,
                    ReactionWheelTorqueCommand((0.1, 0.0, 0.0)),
                ),
            ),
            received_at=issued,
        )
    truth = StateTruth(
        np.array([7000.0, 0.0, 0.0]),
        np.array([0.0, 7.5, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
        100.0,
        0.0,
    )
    return runtime, truth


def test_reaction_wheel_hardware_rejects_nonunit_axes_and_nonfinite_restore() -> None:
    with pytest.raises(ValueError, match="axes must be unit vectors"):
        ReactionWheelHardware(
            "wheels",
            axes_body=((2.0, 0.0, 0.0),),
            max_torque_n_m=(1.0,),
            max_momentum_n_m_s=(1.0,),
        )
    hardware = ReactionWheelHardware(
        "wheels",
        axes_body=((1.0, 0.0, 0.0),),
        max_torque_n_m=(1.0,),
        max_momentum_n_m_s=(1.0,),
    )
    with pytest.raises(ValueError, match="checkpoint momentum is invalid"):
        hardware.restore_state({"momentum_n_m_s": [float("nan")]})


@pytest.mark.parametrize("jet_isp,expected_isp", [(None, 1600.0), (1200.0, 1200.0)])
def test_rcs_jet_inherits_shared_isp_unless_overridden(tmp_path, jet_isp, expected_isp):
    from sim.flight_software import ThrusterOnOffCommand
    from sim.runtime.satellites.factory import build_satellite_flight_software_runtime

    raw = _actuator_config(tmp_path)
    raw["objects"]["target"]["flight_software"] = {
        "stack": "fsw.orbit_reference",
        "hardware_profile": "hardware.rcs.v1",
        "task_period_s": 1.0,
        "params": {"rcs_thrusters": [{
            "thruster_id": "jet",
            "direction_body": [1.0, 0.0, 0.0],
            "position_body_m": [0.0, 1.0, 0.0],
            "max_thrust_n": 1.0,
            "isp_s": jet_isp,
        }]},
    }
    cfg = scenario_config_from_dict(raw)
    target = cfg.objects["target"]
    runtime = build_satellite_flight_software_runtime(
        object_id="target", agent_cfg=target, scenario_cfg=cfg, mass_kg=500.0,
        specific_impulse_s=target.specs["isp_s"], dry_mass_kg=450.0,
    )
    truth = StateTruth(
        np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 500.0, 0.0,
    )
    runtime.prepare_interval(truth, start_time_ns=0)
    issued = runtime.clock_tag(0)
    command = ActuatorCommand(
        PacketId("test", "boot", 0), "target", "jet", issued,
        ValidityInterval(issued, runtime.clock_tag(1_000_000_000)),
        FrameId("OEL/ACTUATOR/target/translation", "frames-v1"), ThrusterOnOffCommand("jet", True),
    )
    runtime.command_bus.publish(command, received_at=issued)
    wet = runtime.command_interval(truth, start_time_ns=0, end_time_ns=100_000_000)
    assert wet.force_body_n == (1.0, 0.0, 0.0)
    assert wet.torque_body_n_m == (0.0, 0.0, -1.0)
    assert wet.mass_flow_kg_s == pytest.approx(1.0 / (expected_isp * 9.80665))
    truth.mass_kg = runtime.dry_mass_kg
    truth.t_s = 0.1
    dry = runtime.command_interval(truth, start_time_ns=100_000_000, end_time_ns=200_000_000)
    assert dry.realizations[0].saturated
    assert dry.force_body_n == dry.torque_body_n_m == (0.0, 0.0, 0.0)


def test_propellant_limit_does_not_scale_independent_reaction_wheel_torque() -> None:
    runtime, truth = _mixed_propulsion_attitude_runtime(dry_mass_kg=99.99999)

    command = runtime.command_interval(truth, start_time_ns=0, end_time_ns=1_000_000_000)
    wheel = next(item for item in command.realizations if item.actuator_id == "wheels")
    engine = next(item for item in command.realizations if item.actuator_id == "engine")

    assert engine.saturated and engine.realized_force_n[0] < 0.02
    np.testing.assert_allclose(command.torque_body_n_m, (-0.1, 0.0, 0.0), atol=1.0e-15)
    np.testing.assert_allclose(wheel.realized_torque_n_m, (-0.1, 0.0, 0.0), atol=1.0e-15)
    np.testing.assert_allclose(runtime.hardware["wheels"].momentum_n_m_s, (0.1, 0.0, 0.0), atol=1.0e-15)


def test_delta_v_limit_does_not_scale_independent_reaction_wheel_torque() -> None:
    runtime, truth = _mixed_propulsion_attitude_runtime(dry_mass_kg=0.0)
    runtime.max_delta_v_m_s = 1.0e-5

    command = runtime.command_interval(truth, start_time_ns=0, end_time_ns=1_000_000_000)
    engine = next(item for item in command.realizations if item.actuator_id == "engine")

    assert engine.saturated
    assert engine.realized_force_n[0] == pytest.approx(0.001)
    np.testing.assert_allclose(command.torque_body_n_m, (-0.1, 0.0, 0.0), atol=1.0e-15)
    assert runtime.used_delta_v_m_s == pytest.approx(1.0e-5)


def test_subnanosecond_command_interval_enforces_delta_v_budget() -> None:
    runtime, truth = _mixed_propulsion_attitude_runtime(dry_mass_kg=0.0)
    runtime.max_delta_v_m_s = 5.0e-13

    command = runtime.command_interval(
        truth,
        start_time_ns=0,
        end_time_ns=0,
        duration_s=1.0e-10,
    )
    engine = next(item for item in command.realizations if item.actuator_id == "engine")

    assert engine.saturated
    assert engine.realized_force_n[0] == pytest.approx(0.5)
    assert runtime.used_delta_v_m_s == pytest.approx(5.0e-13)


def test_subnanosecond_command_interval_enforces_propellant_budget() -> None:
    available_mass_kg = 5.0e-14
    runtime, truth = _mixed_propulsion_attitude_runtime(dry_mass_kg=100.0 - available_mass_kg)

    command = runtime.command_interval(
        truth,
        start_time_ns=0,
        end_time_ns=0,
        duration_s=1.0e-10,
    )
    engine = next(item for item in command.realizations if item.actuator_id == "engine")

    assert engine.saturated
    assert engine.mass_flow_kg_s * 1.0e-10 == pytest.approx(available_mass_kg)


@pytest.mark.parametrize("native", [False, True])
def test_subnanosecond_command_interval_advances_reaction_wheel_owner_duration(native: bool) -> None:
    runtime, truth = _mixed_propulsion_attitude_runtime(dry_mass_kg=0.0)
    if native:
        pytest.importorskip("oel_rust_orbit")
        from sim.actuators.rust_physical import enable_hardware

        enable_hardware(runtime.hardware["wheels"])

    command = runtime.command_interval(
        truth,
        start_time_ns=0,
        end_time_ns=0,
        duration_s=1.5e-9,
    )
    wheel = next(item for item in command.realizations if item.actuator_id == "wheels")

    np.testing.assert_allclose(
        runtime.hardware["wheels"].momentum_n_m_s,
        (1.5e-10, 0.0, 0.0),
        rtol=1.0e-12,
        atol=1.0e-20,
    )
    np.testing.assert_allclose(wheel.realized_torque_n_m, (-0.1, 0.0, 0.0))


def test_configured_v2_stack_commands_physical_continuous_engine(tmp_path: Path) -> None:
    payload = _run_single_config(scenario_config_from_dict(_actuator_config(tmp_path)))
    evidence = payload["flight_software_evidence_by_object"]["target"]

    assert evidence["outputs"]
    assert evidence["receipts"]
    assert evidence["realizations"]
    assert payload["summary"]["actuator_diagnostics_summary"]["target"]["actuator_stack_samples"] > 0
    assert payload["summary"]["actuator_diagnostics_summary"]["target"]["max_electric_propulsion_thrust_n"] > 0.0
    mass_history = np.asarray(payload["truth_by_object"]["target"], dtype=float)[:, 13]
    assert mass_history[-1] < mass_history[0]
    assert mass_history[-1] >= 450.0
    assert any(float(row["mass_flow_kg_s"]) > 0.0 for row in evidence["realizations"])


def test_subnanosecond_startup_interval_honors_control_inhibit(tmp_path: Path) -> None:
    config = _actuator_config(tmp_path)
    config["simulator"]["duration_s"] = 4.0e-10
    config["simulator"]["dt_s"] = 4.0e-10
    config["objects"]["target"]["initial_state"]["initialization_delay_s"] = 6.0e-10

    payload = _run_single_config(scenario_config_from_dict(config))
    evidence = payload["flight_software_evidence_by_object"]["target"]

    # Both owner endpoints round to runtime tick zero.  The quantized-boundary
    # query must still apply the normal startup inhibit and never expose the
    # queued continuous-engine demand as physical thrust.
    assert evidence["realizations"] == []
    mass_history = np.asarray(payload["truth_by_object"]["target"], dtype=float)
    assert mass_history[-1, 13] == mass_history[0, 13]


def test_startup_command_never_precedes_exact_control_boundary(tmp_path: Path) -> None:
    config = _actuator_config(tmp_path)
    config["simulator"]["duration_s"] = 1.5e-9
    config["simulator"]["dt_s"] = 1.5e-9
    delay_s = 1.4e-9
    config["objects"]["target"]["initial_state"]["initialization_delay_s"] = delay_s

    payload = _run_single_config(scenario_config_from_dict(config))
    evidence = payload["flight_software_evidence_by_object"]["target"]

    assert evidence["realizations"]
    assert all(float(row["interval_start_ns"]) * 1.0e-9 >= delay_s for row in evidence["realizations"])


def test_startup_command_keeps_owner_tail_after_rounded_delay(tmp_path: Path) -> None:
    config = _actuator_config(tmp_path)
    config["simulator"]["duration_s"] = 1.2e-9
    config["simulator"]["dt_s"] = 1.2e-9
    config["objects"]["target"]["initial_state"]["initialization_delay_s"] = 1.1e-9
    # Make the 0.1 ns active-tail mass change measurable without changing the
    # command timing under test.
    config["objects"]["target"]["specs"]["isp_s"] = 1.0e-4

    payload = _run_single_config(scenario_config_from_dict(config))
    evidence = payload["flight_software_evidence_by_object"]["target"]

    assert len(evidence["realizations"]) == 1
    mass_history = np.asarray(payload["truth_by_object"]["target"], dtype=float)
    realization = evidence["realizations"][0]
    # The command is physically active for the exact 0.1 ns owner tail, even
    # though both the delay and the interval end are between runtime ticks.
    assert float(realization["mass_flow_kg_s"]) > 0.0
    assert mass_history[0, 13] - mass_history[-1, 13] == pytest.approx(
        float(realization["mass_flow_kg_s"]) * 0.1e-9,
        rel=1.0e-8,
        abs=1.0e-14,
    )


def test_legacy_actuator_preset_does_not_replace_declared_v2_hardware(tmp_path: Path) -> None:
    config = _actuator_config(tmp_path)
    config["objects"]["target"]["specs"]["actuator_preset"] = "BASIC_ELECTRIC_PROPULSION"

    payload = _run_single_config(scenario_config_from_dict(config))
    summary = payload["summary"]["actuator_diagnostics_summary"]["target"]

    assert summary["actuator_stack_samples"] > 0
    assert summary["max_electric_propulsion_thrust_n"] <= 0.5


def test_sensor_release_cadence_is_independent_from_task_and_receipts_do_not_retrigger(
    tmp_path: Path,
) -> None:
    config = _actuator_config(tmp_path)
    config["objects"]["target"]["knowledge"] = {
        "refresh_rate_s": 0.5,
        "targets": ["reference"],
        "sensor_error": {"seed": 4},
    }

    payload = _run_single_config(scenario_config_from_dict(config))
    evidence = payload["flight_software_evidence_by_object"]["target"]
    gnss_times_ns = [
        int(row["payload"]["sample_time"]["ticks"])
        for row in evidence["input_events"]
        if row["kind"] == "measurement" and row["payload"]["sensor_id"] == "gnss"
    ]

    assert gnss_times_ns == [0, 500_000_000, 1_000_000_000, 1_500_000_000, 2_000_000_000]
    assert len(evidence["invocations"]) == 5


def test_next_boundary_handles_reordered_and_coincident_commands_across_restart() -> None:
    runtime, truth = _mixed_propulsion_attitude_runtime(dry_mass_kg=0.0, publish_commands=False)
    runtime.prepare_interval(truth, start_time_ns=0)
    issued = runtime.clock_tag(0)
    ms = 1_000_000
    for sequence, start in enumerate((400, 300, 1200)):
        command = ActuatorCommand(
            PacketId("test", "boot", sequence), "sat", "engine", issued,
            ValidityInterval(runtime.clock_tag(start * ms), runtime.clock_tag((start + 100) * ms)),
            runtime.body_frame, ContinuousEngineCommand(1.0),
        )
        runtime.command_bus.publish(command, received_at=issued)

    def check_boundaries(owner: SatelliteFlightSoftwareRuntime, offset: int) -> None:
        for start, stop, expected in (
            (100, 299, 299), (100, 300, 300), (100, 1500, 300), (300, 1500, 400),
            (400, 1500, 500), (500, 1500, 1000), (1300, 1500, 1500),
        ):
            assert owner.next_hard_boundary_ns(
                after_time_ns=(start - offset) * ms, before_time_ns=(stop - offset) * ms,
            ) == (expected - offset) * ms

    check_boundaries(runtime, 0)
    runtime.shutdown(time_ns=100 * ms)
    restored, _ = _mixed_propulsion_attitude_runtime(
        dry_mass_kg=0.0, publish_commands=False, initial_checkpoint=runtime.review_evidence()["snapshots"][-1],
    )
    check_boundaries(restored, 100)


def test_runtime_records_skipped_periodic_releases_in_audit_and_checkpoint_state() -> None:
    runtime, truth = _mixed_propulsion_attitude_runtime(dry_mass_kg=0.0)

    runtime.prepare_interval(truth, start_time_ns=0)
    runtime.prepare_interval(truth, start_time_ns=3_000_000_000)

    latest = runtime.review_evidence()["invocations"][-1]
    assert latest["missed_task_releases"] == 2
    assert latest["missed_sensor_releases"] == 2
    checkpoint_state = runtime._runtime_state(run_time_ns=3_000_000_000)
    assert checkpoint_state["missed_task_releases"] == 2
    assert checkpoint_state["missed_sensor_releases"] == 2

    runtime.shutdown(time_ns=3_000_000_000)
    checkpoint = runtime.review_evidence()["snapshots"][-1]
    restored, _ = _mixed_propulsion_attitude_runtime(
        dry_mass_kg=0.0,
        initial_checkpoint=checkpoint,
        publish_commands=False,
    )
    restored_state = restored._runtime_state(run_time_ns=0)
    assert restored_state["missed_task_releases"] == 2
    assert restored_state["missed_sensor_releases"] == 2


def test_runtime_evidence_is_exactly_equal_to_typed_evidence_conversion() -> None:
    runtime, truth = _mixed_propulsion_attitude_runtime(dry_mass_kg=0.0)
    runtime.prepare_interval(truth, start_time_ns=0)
    runtime.command_interval(truth, start_time_ns=0, end_time_ns=1_000_000_000)
    runtime.shutdown(time_ns=1_000_000_000)

    expected = {
        "invocations": _to_primitive_trusted(runtime.evidence.invocations),
        "input_events": _to_primitive_trusted(runtime.evidence.input_events),
        "outputs": _to_primitive_trusted(runtime.evidence.outputs),
        "receipts": _to_primitive_trusted(runtime.evidence.receipts),
        "realizations": _to_primitive_trusted(runtime.evidence.realizations),
        "snapshots": _to_primitive_trusted(runtime.evidence.snapshots),
    }

    assert runtime.review_evidence() == expected


def test_review_evidence_callers_cannot_mutate_nested_records() -> None:
    runtime, truth = _mixed_propulsion_attitude_runtime(dry_mass_kg=0.0)
    runtime.prepare_interval(truth, start_time_ns=0)
    runtime.command_interval(truth, start_time_ns=0, end_time_ns=1_000_000_000)
    runtime.shutdown(time_ns=1_000_000_000)
    first = runtime.review_evidence()
    expected = deepcopy(first)

    first["outputs"][0]["commands"].append({"injected": True})
    first["snapshots"][0]["fsw_snapshot"]["stack_id"] = "corrupted"
    first["invocations"].clear()

    assert runtime.review_evidence() == expected


def test_aerodynamic_lift_detection_reflects_nested_config_mutation(tmp_path: Path) -> None:
    cfg = scenario_config_from_dict(_actuator_config(tmp_path))
    assert _scenario_uses_aerodynamic_lift(cfg) is False

    cfg.objects["target"].specs.update(
        {
            "cl": 0.5,
            "lift_area_m2": 2.0,
            "lift_axis_body": [0.0, 0.0, 1.0],
        }
    )

    assert _scenario_uses_aerodynamic_lift(cfg) is True


def test_single_run_computes_scenario_aerodynamic_lift_need_once(tmp_path: Path) -> None:
    cfg = scenario_config_from_dict(_actuator_config(tmp_path))
    with patch(
        "sim.single_run._scenario_uses_aerodynamic_lift",
        wraps=_scenario_uses_aerodynamic_lift,
    ) as detector:
        engine = _SingleRunEngine(cfg)
    try:
        assert detector.call_count == 1
    finally:
        engine.object_step_executor.shutdown()


@pytest.mark.parametrize(
    "specs,expected_isp",
    [
        ({"actuator_preset": "BASIC_ELECTRIC_PROPULSION"}, 1600.0),
        ({"actuators": {"preset": "BASIC_GIMBALED_THRUSTER"}}, 235.0),
        ({"actuator_preset": "BASIC_RCS_6DOF"}, 230.0),
        ({"actuators": {"orbital": {"isp_s": 350.0}}}, 350.0),
        ({"actuator_preset": "BASIC_GIMBALED_THRUSTER", "actuators": {"orbital": {"isp_s": 310.0}}}, 310.0),
        ({"actuator_preset": "BASIC_ELECTRIC_PROPULSION", "isp_s": 1700.0}, 1700.0),
        ({}, 220.0),
    ],
)
def test_fueled_satellite_resolves_preset_specific_impulse_before_fallback(specs, expected_isp):
    from sim.runtime.actuator_factory import _resolve_satellite_isp_s

    assert _resolve_satellite_isp_s({"dry_mass_kg": 99.0, "fuel_mass_kg": 1.0, **specs}) == expected_isp


@pytest.mark.parametrize(
    "preset,device",
    [("BASIC_ELECTRIC_PROPULSION", "electric_propulsion"), ("BASIC_RCS_6DOF", "rcs_cluster")],
)
@pytest.mark.parametrize("orbital_override,expected_isp", [({}, 220.0), ({"isp_s": 310.0}, 310.0)])
def test_disabled_preset_device_does_not_supply_specific_impulse(preset, device, orbital_override, expected_isp):
    from sim.runtime.actuator_factory import _build_satellite_actuator_stack_from_specs, _resolve_satellite_isp_s

    specs = {
        "dry_mass_kg": 99.0,
        "fuel_mass_kg": 1.0,
        "actuator_preset": preset,
        "actuators": {"orbital": {device: {"enabled": False}, **orbital_override}},
    }
    _, limits, _ = _build_satellite_actuator_stack_from_specs(specs)
    assert getattr(limits["orbital"], device) is None
    assert limits["orbital"].isp_s == expected_isp
    assert _resolve_satellite_isp_s(specs) == expected_isp


@pytest.mark.parametrize("native", [False, True])
def test_dry_cutoff_cannot_expose_unbudgeted_opposing_jet(native):
    from sim.flight_software import ThrusterOnOffCommand
    from sim.runtime.satellites.flight_software_runtime import rcs_thruster_device

    body = FrameId("BODY", "1")
    # The requested jets cancel. With an empty tank only the zero-flow jet remains.
    jets = [
        rcs_thruster_device(
            "sat", name, body, direction_body=(direction, 0.0, 0.0),
            max_thrust_n=1.0, position_body_m=(0.0, 1.0, 0.0), specific_impulse_s=isp,
        )
        for name, direction, isp in (("fueled", 1.0, 100.0), ("ideal", -1.0, None))
    ]
    if native:
        pytest.importorskip("oel_rust_orbit")
        from sim.actuators.rust_physical import enable_hardware

        for _, hardware in jets:
            enable_hardware(hardware)
    runtime = SatelliteFlightSoftwareRuntime(
        satellite_id="sat", stack=PassiveFlightSoftwareStack(PassiveStackConfig("sat")),
        devices=tuple(device for device, _ in jets),
        hardware={device.actuator_id: hardware for device, hardware in jets},
        inertial_frame=FrameId("ECI", "1"), body_frame=body,
        task_period_ns=1_000_000_000, tick_period_ns=1, dry_mass_kg=100.0,
    )
    runtime.max_delta_v_m_s = 0.0025
    issued = runtime.clock_tag(0)
    validity = ValidityInterval(issued, runtime.clock_tag(1_000_000_000))
    for index, (device, _) in enumerate(jets):
        command = ActuatorCommand(
            PacketId("test", "boot", index), "sat", device.actuator_id, issued, validity, body,
            ThrusterOnOffCommand(device.actuator_id, True),
        )
        runtime.command_bus.publish(command, received_at=issued)
    truth = StateTruth(
        np.array([7000.0, 0.0, 0.0]), np.array([0.0, 7.5, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 100.0, 0.0,
    )
    actual = runtime.command_interval(truth, start_time_ns=0, end_time_ns=1_000_000_000)
    assert runtime.used_delta_v_m_s == pytest.approx(0.0025)
    assert actual.force_body_n == pytest.approx((-0.25, 0.0, 0.0))
    assert actual.torque_body_n_m == pytest.approx((0.0, 0.0, 0.25))
    assert actual.mass_flow_kg_s == 0.0
