from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sim.analysis.orbital_delivery import build_orbital_delivery_summary
from sim.config import scenario_config_from_dict


def _cfg(section: dict) -> SimpleNamespace:
    return SimpleNamespace(analysis=SimpleNamespace(orbital_delivery=section))


def test_match_actual_uses_payload_anomaly_even_when_coes_use_ta_alias():
    from sim.dynamics.orbit.elements import coe_to_rv_eci

    coes = {"a_km": 7000, "ecc": 0.02, "inc_deg": 10, "raan_deg": 20, "argp_deg": 30}
    actual = np.hstack(coe_to_rv_eci(**coes, true_anomaly_deg=90))
    summary = build_orbital_delivery_summary(
        cfg=_cfg({
            "enabled": True,
            "deployed_object_id": "payload",
            "target": {"frame": "coes", "coes": {**coes, "ta_deg": 0}, "anomaly_policy": "match_actual"},
        }),
        t_s=np.array([0.0]), truth_hist={"payload": actual.reshape(1, 6)},
    )
    assert summary["position_error_km"] < 1e-8
    assert summary["velocity_error_m_s"] < 1e-8


def test_delivery_scores_eci_target_and_feasibility() -> None:
    target = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    actual = target + np.array([0.1, -0.2, 0.0, 0.0, 0.001, 0.0])
    history = np.vstack((np.full(6, np.nan), actual))
    summary = build_orbital_delivery_summary(
        cfg=_cfg(
            {
                "enabled": True,
                "deployed_object_id": "payload",
                "target": {"frame": "eci", "state": target.tolist()},
                "feasibility": {"max_position_error_km": 0.25, "max_velocity_error_m_s": 1.1},
            }
        ),
        t_s=np.array([0.0, 10.0]),
        truth_hist={"payload": history},
    )
    assert summary["delivery_time_s"] == 10.0
    assert np.isclose(summary["position_error_km"], np.sqrt(0.05))
    assert np.isclose(summary["velocity_error_m_s"], 1.0)
    assert summary["feasible"] is True


def test_escape_speed_payload_is_not_scored_as_a_feasible_elliptical_delivery():
    from sim.orbital_calculator import escape_velocity_at_radius

    radius = 6578.137
    payload = [radius, 0, 0, 0, escape_velocity_at_radius(radius).escape_velocity_km_s, 0]
    result = build_orbital_delivery_summary(
        cfg=_cfg({
            "enabled": True,
            "deployed_object_id": "payload",
            "target": {"frame": "eci", "state": [radius, 0, 0, 0, 7.5, 0]},
            "feasibility": {"max_position_error_km": 1.0},
        }),
        t_s=np.array([0.0]),
        truth_hist={"payload": np.array([payload])},
    )
    assert not result["scored"] and not result["feasible"]
    assert result["failure_reasons"] == ["unsupported_payload_orbit"]


def test_delivery_relative_ric_target_resolves_against_reference() -> None:
    chief = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
    payload = chief.copy()
    payload[0] += 1.0
    summary = build_orbital_delivery_summary(
        cfg=_cfg(
            {
                "enabled": True,
                "deployed_object_id": "payload",
                "reference_object_id": "target",
                "target": {"frame": "relative_ric", "state": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
                "feasibility": {"max_position_error_km": 1e-9},
            }
        ),
        t_s=np.array([0.0]),
        truth_hist={"payload": payload.reshape(1, 6), "target": chief.reshape(1, 6)},
    )
    assert summary["position_error_km"] < 1e-9
    assert summary["feasible"] is True


def test_orbital_delivery_config_contract_parses() -> None:
    cfg = scenario_config_from_dict(
        {
            "objects": {"payload": {"enabled": True, "kind": "satellite"}},
            "analysis": {
                "orbital_delivery": {
                    "enabled": True,
                    "deployed_object_id": "payload",
                    "target": {"frame": "eci", "state": [7000, 0, 0, 0, 7.5, 0]},
                    "feasibility": {"max_position_error_km": 5.0},
                }
            },
        }
    )
    assert cfg.analysis.orbital_delivery["deployed_object_id"] == "payload"


def test_orbital_delivery_config_requires_deployed_object_when_enabled() -> None:
    with np.testing.assert_raises_regex(ValueError, "deployed_object_id is required"):
        scenario_config_from_dict(
            {
                "analysis": {
                    "orbital_delivery": {
                        "enabled": True,
                        "target": {"frame": "eci", "state": [7000, 0, 0, 0, 7.5, 0]},
                    }
                }
            }
        )


@pytest.mark.parametrize("inclination", [0.0, 45.0, 180.0])
def test_circular_match_is_independent_of_periapsis_origin(inclination):
    from sim.dynamics.orbit.elements import coe_to_rv_eci

    coes = dict(a_km=7000, ecc=0, inc_deg=inclination, raan_deg=10, argp_deg=60, true_anomaly_deg=25)
    state = np.hstack(coe_to_rv_eci(**coes))
    section = {
        "enabled": True, "deployed_object_id": "payload",
        "target": {"frame": "coes", "coes": coes, "anomaly_policy": "match_actual"},
    }
    for origin in (60, 120):
        coes["argp_deg"] = origin
        result = build_orbital_delivery_summary(
            cfg=_cfg(section), t_s=np.array([0.0]), truth_hist={"payload": state[None, :]},
        )
        assert result["position_error_km"] < 1e-8
        assert result["velocity_error_m_s"] < 1e-8
        assert result["element_errors"]["argp_deg"] is None
        assert result["element_errors"]["true_anomaly_deg"] is None
    section["target"]["anomaly_policy"] = "configured"
    fixed = build_orbital_delivery_summary(
        cfg=_cfg(section), t_s=np.array([0.0]), truth_hist={"payload": state[None, :]},
    )
    assert fixed["position_error_km"] == pytest.approx(7000.0)


@pytest.mark.parametrize("target", [
    {"frame": "eci", "state": [0] * 6},
    {"frame": "eci", "state": [7000, False, 0, 0, 7.5, 0]},
    {"frame": "eci", "state": [7000, 0, 0, 0, 7.5, 0], "coes": {}},
    {"frame": "relative_ric", "state": [None] * 6},
    {"frame": "relative_ric", "state": [0] * 6},
    *[{"frame": "coes", "coes": {
        "a_km": 7000, "ecc": 0.05, "inc_deg": 12, "raan_deg": 10, "argp_deg": 20, "ta_deg": 0, **extra,
    }} for extra in (
        {"ecc": -0.01}, {"ecc": 1}, {"inc_deg": 181}, {"true_anomaly_deg": 90},
        {"argp_deg": np.nan}, {"a_km": 0}, {"unused": 1},
    )],
])
def test_invalid_delivery_target_is_rejected_at_configuration(target):
    with pytest.raises(ValueError, match="orbital_delivery"):
        scenario_config_from_dict({
            "objects": {"payload": {"enabled": True, "kind": "satellite"}},
            "analysis": {"orbital_delivery": {
                "deployed_object_id": "payload", "reference_object_id": "payload", "target": target,
            }},
        })


@pytest.mark.parametrize("field", ["deployed_object_id", "reference_object_id"])
@pytest.mark.parametrize("unavailable", ["absent", "off"])
def test_delivery_object_must_be_enabled(field, unavailable):
    with pytest.raises(ValueError, match=field):
        scenario_config_from_dict({
            "objects": {
                "payload": {"kind": "satellite", "enabled": True},
                "chief": {"kind": "satellite", "enabled": True},
                "off": {"kind": "satellite", "enabled": False},
            },
            "analysis": {"orbital_delivery": {
                "deployed_object_id": "payload", "reference_object_id": "chief",
                "target": {"frame": "relative_ric", "state": [0] * 6}, field: unavailable,
            }},
        })


def test_missing_reference_at_deployment_does_not_move_the_score_to_a_later_sample():
    cfg = _cfg({
        "enabled": True, "deployed_object_id": "payload", "reference_object_id": "chief",
        "target": {"frame": "relative_ric", "state": [0] * 6},
    })
    state = [7000, 0, 0, 0, 7.5, 0]
    result = build_orbital_delivery_summary(
        cfg=cfg, t_s=np.arange(2),
        truth_hist={"payload": np.array([state, state]), "chief": np.vstack((np.full(6, np.nan), state))},
    )
    assert result["sample_index"] == 0
    assert result["deployed"] and not result["scored"] and not result["feasible"]
    assert result["failure_reasons"] == ["reference_unavailable_at_delivery"]


def test_undefined_equatorial_node_cannot_pass_a_raan_limit():
    state = [7000, 0, 0, 0, 7.5, 0]
    result = build_orbital_delivery_summary(
        cfg=_cfg({"enabled": True, "deployed_object_id": "sat", "target": {"state": state},
                  "feasibility": {"max_abs_raan_error_deg": 0.5}}),
        t_s=np.array([0.0]), truth_hist={"sat": np.array([state])},
    )
    assert result["element_errors"]["raan_deg"] is None
    assert result["failure_reasons"] == ["max_abs_raan_error_deg"]
    assert not result["feasible"]


def test_trajectory_only_delivery_is_scored(tmp_path):
    from sim import SimulationSession

    state = [7000, 0, 0, 0, 7.5, 0]
    result = SimulationSession.from_config({
        "objects": {"sat": {
            "enabled": True, "kind": "satellite", "runtime_profile": "trajectory_only",
            "specs": {"mass_kg": 10.0},
            "initial_state": {"position_eci_km": state[:3], "velocity_eci_km_s": state[3:]},
        }},
        "analysis": {"orbital_delivery": {"deployed_object_id": "sat", "target": {"state": state}}},
        "simulator": {"duration_s": 1.0, "dt_s": 1.0, "dynamics": {
            "orbit": {"numeric_backend": "python"}, "attitude": {"enabled": False},
        }},
        "outputs": {"output_dir": str(tmp_path), "plots": {"enabled": False}},
    }).run()
    assert result.summary["orbital_delivery"]["position_error_km"] == 0.0


def test_public_example_scores_first_payload_sample_after_separation(tmp_path):
    from pathlib import Path

    from sim import SimulationConfig, SimulationSession

    path = Path(__file__).resolve().parents[2] / "examples/configs/public_orbital_delivery.yaml"
    cfg = SimulationConfig.from_yaml(path).to_dict()
    cfg["outputs"]["output_dir"] = str(tmp_path)
    run = SimulationSession.from_config(cfg).run()
    row = run.summary["orbital_delivery"]
    i = row["sample_index"]
    assert row["delivery_time_s"] == run.summary["rocket_insertion_time_s"]
    payload = np.asarray(run.truth["payload"])
    rocket = np.asarray(run.truth["rocket"])
    assert i > 0 and not np.isfinite(payload[:i, 0]).any()
    np.testing.assert_array_equal(row["actual_state_eci_km_km_s"], payload[i, :6])
    assert np.linalg.norm(payload[i, 3:6] - rocket[i, 3:6]) * 1000 == pytest.approx(1.0)
    assert row["scored"] and not row["feasible"]
    assert row["failure_reasons"] == ["max_velocity_error_m_s"]


def test_missing_payload_is_reported_without_fabricated_errors():
    section = {"enabled": True, "deployed_object_id": "sat", "target": {"state": [7000, 0, 0, 0, 7.5, 0]}}
    result = build_orbital_delivery_summary(
        cfg=_cfg(section), t_s=np.arange(2), truth_hist={"sat": np.full((2, 6), np.nan)},
    )
    assert not result["deployed"] and not result["scored"] and not result["feasible"]
    assert "position_error_km" not in result
    assert result["failure_reasons"] == ["payload_not_delivered"]


def test_circular_payload_cannot_supply_true_anomaly_for_eccentric_target():
    from sim.dynamics.orbit.elements import coe_to_rv_eci

    orbit = dict(a_km=7000, ecc=0, inc_deg=30, raan_deg=10, argp_deg=20)
    state = np.hstack(coe_to_rv_eci(**orbit, true_anomaly_deg=60))
    target = {"frame": "coes", "anomaly_policy": "match_actual", "coes": {**orbit, "ecc": 0.02}}
    result = build_orbital_delivery_summary(
        cfg=_cfg({"enabled": True, "deployed_object_id": "sat", "target": target}),
        t_s=np.array([0.0]), truth_hist={"sat": state[None, :]},
    )
    assert result["delivered"] and not result["scored"]
    assert result["failure_reasons"] == ["undefined_payload_true_anomaly"]


def test_circular_match_requires_a_direction_in_the_target_plane():
    result = build_orbital_delivery_summary(
        cfg=_cfg({
            "enabled": True, "deployed_object_id": "sat",
            "target": {"frame": "coes", "anomaly_policy": "match_actual",
                       "coes": dict(a_km=7000, ecc=0, inc_deg=0, raan_deg=0, argp_deg=0)},
        }),
        t_s=np.array([0.0]), truth_hist={"sat": np.array([[0, 0, 7000, 7.5, 0, 0]])},
    )
    assert not result["scored"]
    assert result["failure_reasons"] == ["undefined_circular_target_phase"]


@pytest.mark.parametrize("times", [[0], [0, np.nan], [1, 0], [0, 0]])
def test_delivery_requires_consistent_sample_times(times):
    state = [7000, 0, 0, 0, 7.5, 0]
    with pytest.raises(ValueError, match="sample times"):
        build_orbital_delivery_summary(
            cfg=_cfg({"enabled": True, "deployed_object_id": "sat", "target": {"state": state}}),
            t_s=np.array(times), truth_hist={"sat": np.array([state, state])},
        )
