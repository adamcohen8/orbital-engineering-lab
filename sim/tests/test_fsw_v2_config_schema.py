from __future__ import annotations

import pytest

from sim.config import scenario_config_from_dict


def _scenario(object_body: dict) -> dict:
    return {
        "scenario_name": "fsw_v2_config",
        "objects": {
            "sat": {
                "kind": "satellite",
                "initial_state": {"default_circular_earth": True},
                **object_body,
            }
        },
        "simulator": {"duration_s": 1.0, "dt_s": 1.0},
    }


def test_v2_stack_and_hardware_selection_are_typed() -> None:
    config = scenario_config_from_dict(
        _scenario(
            {
                "flight_software": {
                    "stack": "fsw.passive",
                    "hardware_profile": "hardware.passive.v1",
                    "task_period_s": 0.25,
                }
            }
        )
    )
    section = config.objects["sat"].flight_software
    assert section is not None
    assert section.stack == "fsw.passive"
    assert section.task_period_s == 0.25


@pytest.mark.parametrize("period", [False, True, -1, 0, "invalid", float("nan"), float("inf"), 0.5e-9, 1e300])
def test_onboard_periods_must_round_to_positive_finite_nanoseconds(period) -> None:
    with pytest.raises(ValueError, match=r"objects\.sat\.flight_software\.task_period_s"):
        scenario_config_from_dict(_scenario({"flight_software": {"stack": "fsw.passive", "task_period_s": period}}))
    with pytest.raises(ValueError, match=r"objects\.sat\.knowledge\.refresh_rate_s"):
        scenario_config_from_dict(_scenario({"knowledge": {"refresh_rate_s": period}}))


def test_task_budget_must_fit_review_integer_without_limiting_sensor_clock() -> None:
    too_large = (2**63) / 1e9
    with pytest.raises(ValueError, match=r"objects\.sat\.flight_software\.task_period_s"):
        scenario_config_from_dict(_scenario({"flight_software": {"stack": "fsw.passive", "task_period_s": too_large}}))
    raw = _scenario({"knowledge": {"refresh_rate_s": too_large}})
    assert scenario_config_from_dict(raw).objects["sat"].knowledge["refresh_rate_s"] == too_large


def test_onboard_period_defaults_and_valid_fractional_ticks_are_preserved() -> None:
    defaults = scenario_config_from_dict(
        _scenario({"flight_software": {"stack": "fsw.passive", "task_period_s": None}})
    ).objects["sat"]
    assert defaults.flight_software.task_period_s is None
    assert "refresh_rate_s" not in defaults.knowledge
    raw = _scenario({
        "flight_software": {"stack": "fsw.passive", "task_period_s": 1e-9},
        "knowledge": {"refresh_rate_s": 1.0 / 30.0},
    })
    sat = scenario_config_from_dict(raw).objects["sat"]
    assert sat.flight_software.task_period_s == 1e-9
    assert sat.knowledge == raw["objects"]["sat"]["knowledge"]


def test_v2_config_rejects_legacy_satellite_fields_with_migration_guidance() -> None:
    with pytest.raises(ValueError, match="Move goals into flight_software.mission_load"):
        scenario_config_from_dict(
            _scenario(
                {
                    "flight_software": {"stack": "fsw.passive", "hardware_profile": "hardware.passive.v1"},
                    "orbit_control": {"builtin": "orbit.zero"},
                }
            )
        )


def test_v1_only_satellite_fields_are_rejected_instead_of_silently_migrated() -> None:
    with pytest.raises(ValueError, match="removed GNC v1 satellite field"):
        scenario_config_from_dict(_scenario({"orbit_control": {"builtin": "orbit.zero"}}))


def test_satellite_without_onboard_behavior_defaults_to_v2_passive_stack() -> None:
    section = scenario_config_from_dict(_scenario({})).objects["sat"].flight_software
    assert section is not None
    assert section.stack == "fsw.passive"
    assert section.hardware_profile == "hardware.passive.v1"


def test_stack_hardware_compatibility_is_validated() -> None:
    with pytest.raises(ValueError, match="not compatible"):
        scenario_config_from_dict(
            _scenario(
                {
                    "flight_software": {
                        "stack": "fsw.low_thrust_reference",
                        "hardware_profile": "hardware.reaction_wheels.v1",
                    }
                }
            )
        )


def test_custom_stack_pointer_receives_only_explicit_params() -> None:
    config = scenario_config_from_dict(
        _scenario(
            {
                "flight_software": {
                    "module": "example.custom_stack",
                    "class_name": "CustomStack",
                    "params": {"gain": 2.0},
                    "hardware_profile": "hardware.custom.v1",
                }
            }
        )
    )
    section = config.objects["sat"].flight_software
    assert section is not None
    assert section.params == {"gain": 2.0}
    assert not ({"truth", "world_truth", "dynamics", "environment"} & set(section.params))


def test_reaction_wheel_profile_rejects_nonunit_axes() -> None:
    with pytest.raises(ValueError, match="wheel_axes_body must contain unit vectors"):
        scenario_config_from_dict(
            _scenario(
                {
                    "flight_software": {
                        "stack": "fsw.attitude_reference",
                        "hardware_profile": "hardware.reaction_wheels.v1",
                        "params": {
                            "wheel_axes_body": [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                        },
                    }
                }
            )
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("wheel_axes_body", ["100", "010", "001"]),
        ("wheel_max_torque_n_m", "125"),
        ("wheel_max_momentum_n_m_s", [1.0, 2.0]),
        ("wheel_initial_momentum_n_m_s", "001"),
        ("magnetic_field_body_t", "001"),
    ],
)
def test_attitude_hardware_rejects_malformed_channels(key, value) -> None:
    section = {
        "stack": "fsw.attitude_reference",
        "hardware_profile": "hardware.reaction_wheels_magnetorquer.v1",
        "params": {key: value},
    }
    with pytest.raises(ValueError, match=key):
        scenario_config_from_dict(_scenario({"flight_software": section}))


def test_initial_wheel_momentum_respects_each_rotor_capacity() -> None:
    params = {
        "wheel_inertia_kg_m2": [0.002, 0.001, 0.003],
        "wheel_max_speed_rad_s": [100.0],
        "wheel_initial_momentum_n_m_s": [-0.1],
    }
    section = {
        "stack": "fsw.attitude_reference", "hardware_profile": "hardware.reaction_wheels.v1", "params": params
    }
    scenario_config_from_dict(_scenario({"flight_software": section}))
    params["wheel_initial_momentum_n_m_s"] = [-0.11]
    with pytest.raises(ValueError, match="wheel_initial_momentum_n_m_s.*wheel 1"):
        scenario_config_from_dict(_scenario({"flight_software": section}))


def test_translation_requires_coupled_wheel_geometry() -> None:
    section = {
        "stack": "fsw.orbit_reference",
        "hardware_profile": "hardware.ideal_wrench.v1",
        "params": {"attitude_reference_mode": "quaternion", "attitude_hardware_profile": "hardware.reaction_wheels.v1"},
    }
    with pytest.raises(ValueError, match="wheel_axes_body"):
        scenario_config_from_dict(_scenario({"flight_software": section}))
