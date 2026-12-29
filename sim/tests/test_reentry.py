from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from sim.config import scenario_config_from_dict, validate_scenario_plugins
from sim.dynamics.orbit.environment import EARTH_RADIUS_KM
from sim.dynamics.reentry import (
    ReentryConfig,
    ReentryObjectProperties,
    ReentryTerminationConfig,
    locate_reentry_termination_crossing,
    reentry_metrics_for_state,
)
from sim.master_outputs import AVAILABLE_FIGURE_IDS
from sim.single_run import _SingleRunEngine
from sim.single_run_support import _TerminationMonitor


def _reentry_config(tmp_path: Path) -> dict:
    return {
        "scenario_name": "reentry_smoke",
        "objects": {
            "capsule": {
                "kind": "satellite",
                "specs": {
                    "mass_kg": 100.0,
                    "drag_area_m2": 2.0,
                    "cd": 2.2,
                    "nose_radius_m": 0.4,
                },
                "initial_state": {
                    "position_eci_km": [6500.0, 0.0, 0.0],
                    "velocity_eci_km_s": [0.0, 7.8, 0.0],
                },
            }
        },
        "simulator": {
            "duration_s": 2.0,
            "dt_s": 1.0,
            "dynamics": {
                "orbit": {"drag": True},
                "reentry": {
                    "enabled": True,
                    "begin_altitude_km": 130.0,
                    "object_ids": ["capsule"],
                },
                "attitude": {"enabled": False},
            },
            "environment": {"atmosphere_model": "ussa1976"},
            "termination": {"earth_impact_enabled": False},
        },
        "outputs": {
            "output_dir": str(tmp_path),
            "mode": "save",
            "plots": {"enabled": False},
            "stats": {"print_summary": False, "save_json": False, "save_full_log": False},
        },
    }


def test_telemetry_only_monitor_honors_new_object_override() -> None:
    cfg = ReentryConfig(enabled=True)
    engine = SimpleNamespace(
        reentry_cfg=cfg,
        current_index=1,
        t_s=np.array([1.0, 2.0]),
        agents={"capsule": SimpleNamespace(active=True)},
        reentry_metric_hists={
            "capsule": {"active": np.ones(2), "dynamic_pressure_pa": np.array([50.0, 150.0])}
        },
        terminated_early=False,
    )
    monitor = _TerminationMonitor(engine)
    with patch("sim.single_run_support.evaluate_reentry_termination", return_value=None) as evaluate:
        assert not monitor.check_reentry(t_s=2.0)
        evaluate.assert_not_called()
    assert engine.terminated_early is False
    cfg.termination_by_object["capsule"] = ReentryTerminationConfig(enabled=True, max_dynamic_pressure_pa=100.0)
    assert monitor.check_reentry(t_s=2.0)
    assert engine.termination_reason == "reentry_dynamic_pressure"
    assert engine.termination_object_id == "capsule"
    assert engine.termination_time_s == 1.5


def test_reentry_threshold_crossing_is_localized_inside_segment() -> None:
    cfg = ReentryConfig(
        enabled=True,
        termination=ReentryTerminationConfig(enabled=True, max_dynamic_pressure_pa=100.0),
    )

    crossing = locate_reentry_termination_crossing(
        {"active": 1.0, "dynamic_pressure_pa": 40.0},
        {"active": 1.0, "dynamic_pressure_pa": 160.0},
        cfg,
    )

    assert crossing is not None
    assert crossing[0] == "reentry_dynamic_pressure"
    assert crossing[1] == pytest.approx(0.5)


@pytest.mark.parametrize("object_ids", [("late", "early"), ("early", "late")])
def test_reentry_monitor_selects_the_earliest_crossing_across_objects(object_ids: tuple[str, str]) -> None:
    engine = SimpleNamespace(
        reentry_cfg=ReentryConfig(
            enabled=True,
            termination=ReentryTerminationConfig(enabled=True, max_dynamic_pressure_pa=100.0),
        ),
        current_index=1,
        t_s=np.array([1.0, 2.0]),
        agents={object_id: SimpleNamespace(active=True) for object_id in object_ids},
        reentry_metric_hists={
            object_id: {
                "active": np.ones(2),
                "dynamic_pressure_pa": np.array([50.0, 250.0 if object_id == "early" else 150.0]),
            }
            for object_id in object_ids
        },
    )

    assert _TerminationMonitor(engine).check_reentry(t_s=2.0)
    assert engine.termination_reason == "reentry_dynamic_pressure"
    assert engine.termination_object_id == "early"
    assert engine.termination_time_s == pytest.approx(1.25)


@pytest.mark.parametrize(
    ("pressure_rate", "reason"), [(75.0, "earth_impact"), (600.0, "reentry_dynamic_pressure")],
)
def test_earliest_localized_termination_wins_when_both_checks_trigger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pressure_rate: float, reason: str,
) -> None:
    raw = _reentry_config(tmp_path)
    raw["objects"]["capsule"]["specs"]["drag_area_m2"] = 0.0001
    raw["objects"]["capsule"]["initial_state"] = {
        "position_eci_km": [EARTH_RADIUS_KM + 0.5, 0.0, 0.0],
        "velocity_eci_km_s": [-2.0, 0.0, 0.0],
    }
    raw["simulator"]["dynamics"]["reentry"]["termination"] = {
        "enabled": True,
        "max_dynamic_pressure_pa": 100.0,
    }
    raw["simulator"]["termination"]["earth_impact_enabled"] = True

    def record_test_metrics(self, *, aid, truth, sample_index, dt_s):
        metrics = self.reentry_metric_hists[aid]
        metrics["active"][sample_index] = 1.0
        metrics["dynamic_pressure_pa"][sample_index] = 40.0 + pressure_rate * truth.t_s

    monkeypatch.setattr(_SingleRunEngine, "_record_reentry_metrics", record_test_metrics)
    engine = _SingleRunEngine(scenario_config_from_dict(raw))
    observed = []
    engine.active_step_callback = lambda step, total: observed.append(
        (step, engine.done, engine.termination_reason, engine.termination_time_s)
    )
    result = engine.run()

    assert observed == [(1, True, reason, result["time_s"][-1])]
    assert result["summary"]["termination_reason"] == reason
    assert result["summary"]["termination_object_id"] == "capsule"
    assert result["summary"]["termination_time_s"] == pytest.approx(
        0.25 if reason == "earth_impact" else 0.1, abs=0.005,
    )
    assert result["time_s"][-1] == result["summary"]["termination_time_s"]


def test_reentry_metrics_activate_and_summarize(tmp_path: Path) -> None:
    cfg = scenario_config_from_dict(_reentry_config(tmp_path))
    engine = _SingleRunEngine(cfg)
    while not engine.done:
        engine.step()

    payload = engine.build_run_payload()
    metrics = payload["reentry_metrics_by_object"]["capsule"]
    summary = payload["summary"]["reentry_summary_by_object"]["capsule"]

    assert summary["entered_reentry"] is True
    assert summary["entry_time_s"] == 0.0
    assert np.nanmax(np.array(metrics["dynamic_pressure_pa"], dtype=float)) > 0.0
    assert np.nanmax(np.array(metrics["heat_rate_w_m2"], dtype=float)) > 0.0
    assert np.nanmax(np.array(metrics["heat_load_j_m2"], dtype=float)) > 0.0


def test_reentry_requires_drag_coupled_trajectory(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["simulator"]["dynamics"]["orbit"]["drag"] = False

    with pytest.raises(ValueError, match=r"reentry\.enabled requires .*orbit\.drag=true"):
        scenario_config_from_dict(raw)


def test_reentry_rejects_atmosphere_model_mismatch(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["simulator"]["dynamics"]["reentry"]["atmosphere_model"] = "exponential"

    with pytest.raises(ValueError, match="reentry.atmosphere_model must match"):
        scenario_config_from_dict(raw)


def test_heating_selection_preserves_available_order_and_live_selection() -> None:
    from sim.dynamics.reentry import heating_object_ids

    available = ("bus", "probe", "stage", "bus")
    selection = ["stage", "bus", "stage", "absent"]
    heating = {"enabled": True, "object_ids": selection}
    dynamics = {"aerodynamic_heating": heating}
    assert heating_object_ids(dynamics, available) == ("bus", "stage", "bus")
    selection[:] = ["probe"]
    assert heating_object_ids(dynamics, available) == ("probe",)
    selection.clear()
    assert heating_object_ids(dynamics, available) == available
    heating["enabled"] = False
    assert heating_object_ids(dynamics, available) == ()


def test_reentry_relative_speed_uses_configured_drag_frame() -> None:
    cfg = ReentryConfig(enabled=True, begin_altitude_km=300.0, atmosphere_model="ussa1976")
    props = ReentryObjectProperties(mass_kg=100.0, drag_area_m2=2.0, cd=2.2, nose_radius_m=0.5)

    with patch(
        "sim.dynamics.reentry.atmosphere_relative_velocity_eci_km_s",
        return_value=np.array([1.0, 2.0, 2.0], dtype=float),
    ) as rel_vel:
        out = reentry_metrics_for_state(
            r_eci_km=np.array([6378.137 + 250.0, 0.0, 0.0]),
            v_eci_km_s=np.array([0.0, 7.8, 0.0]),
            t_s=42.0,
            dt_s=1.0,
            cfg=cfg,
            props=props,
            env={
                "density_kg_m3": 1.0e-9,
                "drag_frame_model": "hpop_like",
                "jd_utc_start": 2460310.5,
            },
            active=True,
        )

    assert out["relative_speed_m_s"] == 3000.0
    kwargs = rel_vel.call_args.kwargs
    assert kwargs["frame_model"] == "hpop_like"
    assert kwargs["jd_utc_start"] == 2460310.5
    assert kwargs["eop_path"] is None


def test_reentry_heat_rate_can_terminate_run(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["simulator"]["dynamics"]["reentry"]["termination"] = {
        "enabled": True,
        "max_heat_rate_w_m2": 1.0,
    }
    cfg = scenario_config_from_dict(raw)
    payload = _SingleRunEngine(cfg).run()
    summary = payload["summary"]

    assert summary["terminated_early"] is True
    assert summary["termination_reason"] == "reentry_heat_rate"
    assert summary["termination_object_id"] == "capsule"


def test_reentry_termination_by_object_can_enable_specific_vehicle(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["simulator"]["dynamics"]["reentry"]["termination"] = {
        "enabled": False,
        "by_object": {
            "capsule": {
                "enabled": True,
                "max_heat_rate_w_m2": 1.0,
            }
        },
    }
    cfg = scenario_config_from_dict(raw)
    payload = _SingleRunEngine(cfg).run()
    summary = payload["summary"]

    assert summary["terminated_early"] is True
    assert summary["termination_reason"] == "reentry_heat_rate"
    assert summary["termination_object_id"] == "capsule"


def test_reentry_termination_by_object_can_disable_specific_vehicle(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["simulator"]["dynamics"]["reentry"]["termination"] = {
        "enabled": True,
        "max_heat_rate_w_m2": 1.0,
        "by_object": {
            "capsule": {
                "enabled": False,
            }
        },
    }
    cfg = scenario_config_from_dict(raw)
    payload = _SingleRunEngine(cfg).run()
    summary = payload["summary"]

    assert summary["terminated_early"] is False
    assert summary["termination_reason"] is None
    assert summary["termination_object_id"] is None


def test_reentry_terminate_on_entry_can_stop_at_threshold(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["simulator"]["dynamics"]["reentry"]["termination"] = {
        "enabled": True,
        "terminate_on_entry": True,
    }
    cfg = scenario_config_from_dict(raw)
    payload = _SingleRunEngine(cfg).run()
    summary = payload["summary"]

    assert summary["terminated_early"] is True
    assert summary["termination_reason"] == "reentry_entry"
    assert summary["termination_time_s"] == 0.0
    assert summary["termination_object_id"] == "capsule"


def test_reentry_plot_ids_are_public() -> None:
    assert "reentry_summary" in AVAILABLE_FIGURE_IDS
    assert "reentry_aero" in AVAILABLE_FIGURE_IDS
    assert "reentry_thermal" in AVAILABLE_FIGURE_IDS
    assert "atmospheric_pass" in AVAILABLE_FIGURE_IDS


def test_reentry_plot_suite_writes_files(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["outputs"]["plots"] = {"enabled": True, "preset": "reentry"}
    cfg = scenario_config_from_dict(raw)
    payload = _SingleRunEngine(cfg).run()
    plots = payload["summary"]["plot_outputs"]

    assert Path(plots["reentry_summary"]).is_file()
    assert Path(plots["reentry_aero"]).is_file()
    assert Path(plots["reentry_thermal"]).is_file()


def test_atmospheric_pass_plot_writes_file(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["objects"]["capsule"]["specs"].update({"cl": 0.5, "lift_area_m2": 2.0, "lift_axis_body": [0.0, 0.0, 1.0]})
    raw["outputs"]["plots"] = {"enabled": True, "figure_ids": ["atmospheric_pass"]}
    cfg = scenario_config_from_dict(raw)
    payload = _SingleRunEngine(cfg).run()
    plots = payload["summary"]["plot_outputs"]

    assert Path(plots["atmospheric_pass"]).is_file()


def test_reentry_uses_per_object_nose_radius_for_multiple_satellites(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["objects"] = {
        "sharp": {
            **raw["objects"]["capsule"],
            "specs": {
                **raw["objects"]["capsule"]["specs"],
                "nose_radius_m": 0.25,
            },
        },
        "blunt": {
            **raw["objects"]["capsule"],
            "specs": {
                **raw["objects"]["capsule"]["specs"],
                "nose_radius_m": 1.0,
            },
        },
    }
    raw["simulator"]["dynamics"]["reentry"]["object_ids"] = []
    cfg = scenario_config_from_dict(raw)
    payload = _SingleRunEngine(cfg).run()
    metrics = payload["reentry_metrics_by_object"]

    sharp_heat = np.nanmax(np.array(metrics["sharp"]["heat_rate_w_m2"], dtype=float))
    blunt_heat = np.nanmax(np.array(metrics["blunt"]["heat_rate_w_m2"], dtype=float))

    assert sharp_heat > blunt_heat


def test_reentry_uses_nested_object_aero_specs(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["objects"]["capsule"]["specs"] = {
        "mass_kg": 100.0,
        "aero": {
            "drag_area_m2": 2.0,
            "cd": 2.2,
            "nose_radius_m": 0.25,
            "lift_area_m2": 5.0,
            "cl": 0.5,
        },
    }
    cfg = scenario_config_from_dict(raw)
    payload = _SingleRunEngine(cfg).run()
    metrics = payload["reentry_metrics_by_object"]["capsule"]

    assert np.nanmax(np.array(metrics["heat_rate_w_m2"], dtype=float)) > 0.0
    assert np.nanmax(np.array(metrics["lift_accel_m_s2"], dtype=float)) > 0.0


def test_reentry_metrics_remain_inactive_above_threshold() -> None:
    cfg = ReentryConfig(enabled=True, begin_altitude_km=100.0, atmosphere_model="ussa1976")
    out = reentry_metrics_for_state(
        r_eci_km=np.array([6500.0, 0.0, 0.0]),
        v_eci_km_s=np.array([0.0, 7.8, 0.0]),
        t_s=0.0,
        dt_s=1.0,
        cfg=cfg,
        props=ReentryObjectProperties(mass_kg=100.0, drag_area_m2=2.0, cd=2.2, nose_radius_m=0.5),
        env={},
        active=False,
    )
    assert out["active"] == 0.0
    assert np.isfinite(out["altitude_km"])
    assert np.isnan(out["heat_rate_w_m2"])


def test_reentry_g_load_includes_lift_acceleration() -> None:
    cfg = ReentryConfig(enabled=True, begin_altitude_km=300.0, atmosphere_model="ussa1976")
    props = ReentryObjectProperties(
        mass_kg=100.0,
        drag_area_m2=2.0,
        cd=0.0,
        lift_area_m2=2.0,
        cl=1.0,
        nose_radius_m=0.5,
    )

    out = reentry_metrics_for_state(
        r_eci_km=np.array([6378.137 + 90.0, 0.0, 0.0]),
        v_eci_km_s=np.array([0.0, 7.8, 0.0]),
        t_s=0.0,
        dt_s=1.0,
        cfg=cfg,
        props=props,
        env={},
        active=True,
    )

    assert out["drag_decel_m_s2"] == 0.0
    assert out["lift_accel_m_s2"] > 0.0
    assert out["g_load"] > 0.0


def test_reentry_current_active_can_exit_while_heat_load_is_preserved() -> None:
    cfg = ReentryConfig(enabled=True, begin_altitude_km=300.0, atmosphere_model="ussa1976")
    props = ReentryObjectProperties(mass_kg=100.0, drag_area_m2=2.0, cd=2.2, nose_radius_m=0.5)
    entered = reentry_metrics_for_state(
        r_eci_km=np.array([6378.137 + 250.0, 0.0, 0.0]),
        v_eci_km_s=np.array([0.0, 7.8, 0.0]),
        t_s=0.0,
        dt_s=1.0,
        cfg=cfg,
        props=props,
        env={},
        active=True,
    )
    exited = reentry_metrics_for_state(
        r_eci_km=np.array([6378.137 + 350.0, 0.0, 0.0]),
        v_eci_km_s=np.array([0.0, 7.8, 0.0]),
        t_s=1.0,
        dt_s=1.0,
        cfg=cfg,
        props=props,
        env={},
        active=False,
        previous_heat_load_j_m2=entered["heat_load_j_m2"],
    )

    assert entered["active"] == 1.0
    assert exited["active"] == 0.0
    assert exited["heat_load_j_m2"] == entered["heat_load_j_m2"]


def test_object_lift_axis_can_steer_atmospheric_pass(tmp_path: Path) -> None:
    raw = _reentry_config(tmp_path)
    raw["objects"]["capsule"]["specs"].update(
        {
            "cd": 0.0,
            "cl": 1.0,
            "lift_area_m2": 10.0,
            "lift_axis_body": [0.0, 0.0, 1.0],
        }
    )
    raw["simulator"]["duration_s"] = 1.0
    raw["simulator"]["dynamics"]["orbit"]["drag"] = True
    raw["simulator"]["environment"] = {"density_kg_m3": 1.0e-6}
    cfg = scenario_config_from_dict(raw)
    payload = _SingleRunEngine(cfg).run()
    truth = np.array(payload["truth_by_object"]["capsule"], dtype=float)

    assert truth[-1, 5] > 0.0


def test_aero_assisted_plane_change_demo_runs_and_exits_reentry(tmp_path: Path) -> None:
    config_path = Path(__file__).resolve().parents[2] / "configs" / "aero_assisted_plane_change_demo.yaml"
    with config_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["outputs"]["output_dir"] = str(tmp_path)
    raw["outputs"]["plots"]["enabled"] = False
    raw["outputs"]["stats"]["print_summary"] = False
    cfg = scenario_config_from_dict(raw)
    assert validate_scenario_plugins(cfg) == []

    payload = _SingleRunEngine(cfg).run()
    summary = payload["summary"]
    reentry = summary["reentry_summary_by_object"]["chaser"]
    truth = np.array(payload["truth_by_object"]["chaser"], dtype=float)
    alt = np.linalg.norm(truth[:, :3], axis=1) - 6378.137

    assert summary["terminated_early"] is False
    assert reentry["entered_reentry"] is True
    assert reentry["currently_in_reentry"] is False
    assert reentry["latest_exit_time_s"] is not None
    assert reentry["peak_lift_accel_m_s2"] > 0.0
    assert alt[-1] > 350.0
    assert truth[-1, 2] > 25.0


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_phase_independent_heating_uses_rocket_force_environment(tmp_path, backend):
    from sim.aero import sutton_graves_heat_rate_w_m2
    from sim.rocket.navigation import build_rocket_nav_state

    raw = {
        "scenario_name": "rocket_wind_heating",
        "objects": {"rocket": {
            "kind": "rocket", "role": "rocket",
            "specs": {"preset_stack": "BASIC_TWO_STAGE_STACK", "payload_mass_kg": 150,
                      "aero": {"nose_radius_m": 0.4}},
            "initial_state": {"launch_lat_deg": 28.5, "launch_lon_deg": -80.6, "launch_alt_km": 1.0},
        }},
        "simulator": {
            "duration_s": 2.0, "dt_s": 0.5,
            "dynamics": {"orbit": {"drag": True}, "rocket": {
                "attitude_mode": "cheater", "numeric_backend": backend,
                "wind_enu_m_s": [0.0, 15.0, 0.0], "atmosphere_model": "ussa1976",
            }},
            "environment": {"atmosphere_model": "exponential"},
            "termination": {"earth_impact_enabled": False},
        },
        "outputs": {"output_dir": str(tmp_path), "plots": {"enabled": False},
                    "stats": {"print_summary": False, "save_full_log": False, "save_history_npz": True}},
    }
    baseline = _SingleRunEngine(scenario_config_from_dict(raw)).run()
    dyn = raw["simulator"]["dynamics"]
    dyn["aerodynamic_heating"] = {"enabled": True, "object_ids": ["rocket"]}
    dyn["reentry"] = {"enabled": True, "object_ids": ["rocket"], "numeric_backend": backend}
    engine = _SingleRunEngine(scenario_config_from_dict(raw))
    agent = engine.agents["rocket"]
    expected_pressure = []
    while True:
        nav = build_rocket_nav_state(agent.rocket_state, agent.rocket_sim.sim_cfg, agent.rocket_sim.vehicle_cfg)
        expected_pressure.append(nav.dynamic_pressure_pa)
        if engine.done:
            break
        engine.step()
    payload = engine.build_run_payload()
    heat = payload["aerodynamic_heating_by_object"]["rocket"]
    entry = payload["reentry_metrics_by_object"]["rocket"]
    for key in heat:
        np.testing.assert_allclose(heat[key], entry[key], rtol=1e-12)
    assert heat["relative_speed_m_s"][0] == pytest.approx(15.0, abs=1e-7)
    np.testing.assert_allclose(heat["dynamic_pressure_pa"], expected_pressure, rtol=1e-12)
    expected_rate = sutton_graves_heat_rate_w_m2(
        density_kg_m3=heat["density_kg_m3"][0], speed_m_s=15, nose_radius_m=0.4,
        coefficient=engine.reentry_cfg.heat_rate_coefficient,
    )
    assert heat["heat_rate_w_m2"][0] == pytest.approx(expected_rate)
    assert heat["heat_load_j_m2"][0] == 0.0
    rate = np.asarray(heat["heat_rate_w_m2"])
    np.testing.assert_allclose(np.diff(heat["heat_load_j_m2"]), np.diff(payload["time_s"]) * (rate[1:] + rate[:-1]) / 2)
    np.testing.assert_array_equal(payload["truth_by_object"]["rocket"], baseline["truth_by_object"]["rocket"])
    assert "aerodynamic_heating_by_object" not in baseline


def test_heating_only_and_separate_entry_window(tmp_path):
    raw = _reentry_config(tmp_path)
    dyn = raw["simulator"]["dynamics"]
    dyn["aerodynamic_heating"] = {"enabled": True}
    dyn["reentry"]["begin_altitude_km"] = 1
    combined = _SingleRunEngine(scenario_config_from_dict(raw)).run()
    assert combined["summary"]["reentry_summary_by_object"]["capsule"]["entered_reentry"] is False
    entry = combined["reentry_metrics_by_object"]["capsule"]
    assert all(np.isnan(entry["heat_rate_w_m2"]))
    assert max(entry["heat_load_j_m2"]) == 0
    heat = combined["aerodynamic_heating_by_object"]["capsule"]
    assert heat["heat_load_j_m2"][-1] > 0
    summary = combined["summary"]["aerodynamic_heating_summary_by_object"]["capsule"]
    assert summary["peak_heat_rate_w_m2"] == max(heat["heat_rate_w_m2"])
    assert summary["final_heat_load_j_m2"] == heat["heat_load_j_m2"][-1]
    del dyn["reentry"]
    raw["outputs"]["stats"]["save_history_npz"] = True
    standalone = _SingleRunEngine(scenario_config_from_dict(raw)).run()
    assert standalone["reentry_metrics_by_object"] == {}
    np.testing.assert_allclose(heat["heat_load_j_m2"], standalone["aerodynamic_heating_by_object"]["capsule"]["heat_load_j_m2"])
    with np.load(tmp_path / "master_run_history.npz") as archive:
        np.testing.assert_allclose(archive["aerodynamic_heating__capsule__heat_load_j_m2"], heat["heat_load_j_m2"])


def test_heating_selection_rejects_unknown_object(tmp_path):
    raw = _reentry_config(tmp_path)
    raw["simulator"]["dynamics"]["aerodynamic_heating"] = {"enabled": True, "object_ids": ["missing"]}
    with pytest.raises(ValueError, match="unknown or disabled object"):
        scenario_config_from_dict(raw)


def test_rocket_heating_follows_orbital_drag_fallback(tmp_path):
    raw = _reentry_config(tmp_path)
    raw["objects"] = {"rocket": {
        "kind": "rocket", "role": "rocket",
        "specs": {"preset_stack": "BASIC_TWO_STAGE_STACK", "payload_mass_kg": 100},
        "initial_state": {"launch_lat_deg": 0, "launch_lon_deg": 0, "launch_alt_km": 1.0},
    }}
    simulator = raw["simulator"]
    simulator["dynamics"]["rocket"] = {"aero_model_enabled": False, "wind_enu_m_s": [20, 0, 0]}
    simulator["dynamics"]["aerodynamic_heating"] = {"enabled": True}
    del simulator["dynamics"]["reentry"]
    row = _SingleRunEngine(scenario_config_from_dict(raw)).build_run_payload()["aerodynamic_heating_by_object"]["rocket"]
    assert row["density_kg_m3"][0] > 0
    assert row["relative_speed_m_s"][0] == pytest.approx(0, abs=1e-7)
