from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace

import numpy as np
import pytest

from sim.analysis.global_coverage import GlobalCoverageConfig, evaluate_global_coverage
from sim.analysis.history_adapters import (
    AnalysisHistory,
    AnalysisState,
    global_coverage_refinement_evaluator,
    history_from_ogp_product,
)
from sim.api import SimulationConfig, SimulationSession
from sim.dynamics.orbit.frames import FrameContext, eci_to_ecef_rotation_context
from sim.review import EvidencePlotter
from sim.utils.geodesy import WGS84_A_KM
from sim.utils.quaternion import dcm_to_quaternion_bn


def test_history_adapter_uses_hermite_and_shortest_arc_slerp() -> None:
    history = AnalysisHistory(
        object_id="sat", product_kind="onp_completed_run", state_provider_id="run:sat",
        frame="eci", initial_jd_utc=2451545.0, times_s=np.array([0.0, 2.0]),
        position_eci_km=np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        velocity_eci_km_s=np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        attitude_quat_bn=np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]),
        attitude_source_kind="achieved", attitude_provider_id="run:sat:attitude",
    )
    midpoint = history.state_at(1.0)
    np.testing.assert_allclose(midpoint.position_eci_km, [1.0, 0.0, 0.0], atol=1.0e-14)
    np.testing.assert_allclose(midpoint.velocity_eci_km_s, [1.0, 0.0, 0.0], atol=1.0e-14)
    np.testing.assert_allclose(midpoint.attitude_quat_bn, [1.0, 0.0, 0.0, 0.0], atol=1.0e-14)
    np.testing.assert_allclose(history.attitude_quat_bn[1], [1.0, 0.0, 0.0, 0.0], atol=0.0)


def test_history_replay_sign_continuity_survives_provider_backed_refinement() -> None:
    history = AnalysisHistory(
        object_id="sat", product_kind="test", state_provider_id="provider", frame="eci",
        initial_jd_utc=2451545.0, times_s=np.array([0.0, 1.0, 2.0]),
        position_eci_km=np.zeros((3, 3)), velocity_eci_km_s=np.zeros((3, 3)),
        refinement_source="provider", evaluator_at_time=lambda time_s: AnalysisState(
            time_s, np.zeros(3), np.zeros(3), None,
        ),
    )
    replay = history.with_attitude_replay(
        np.array([
            [1.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [np.cos(0.01), 0.0, 0.0, np.sin(0.01)],
        ]),
        attitude_source_kind="replay", attitude_provider_id="replay:sat",
    )

    q_before = replay.state_at(1.0 - 1.0e-8).attitude_quat_bn
    q_at = replay.state_at(1.0).attitude_quat_bn
    q_after = replay.state_at(1.0 + 1.0e-8).attitude_quat_bn
    assert float(np.dot(q_before, q_at)) > 0.0
    assert float(np.dot(q_at, q_after)) > 0.0
    np.testing.assert_allclose(q_at, [1.0, 0.0, 0.0, 0.0], atol=0.0)


def test_attitude_replay_preserves_arbitrary_epoch_orbit_state_provider() -> None:
    def evaluate(time_s: float) -> AnalysisState:
        phase = 0.5 * np.pi * time_s
        return AnalysisState(
            time_s,
            np.array([7000.0 + np.sin(phase), 7.5 * time_s, 0.0]),
            np.array([0.5 * np.pi * np.cos(phase), 7.5, 0.0]),
            None,
        )

    samples = [evaluate(time_s) for time_s in (0.0, 2.0)]
    history = AnalysisHistory(
        object_id="sat", product_kind="test", state_provider_id="provider", frame="eci",
        initial_jd_utc=2451545.0, times_s=np.array([0.0, 2.0]),
        position_eci_km=np.array([sample.position_eci_km for sample in samples]),
        velocity_eci_km_s=np.array([sample.velocity_eci_km_s for sample in samples]),
        refinement_source="analytic", evaluator_at_time=evaluate,
    )
    replay = history.with_attitude_replay(
        np.array([[1.0, 0.0, 0.0, 0.0], [-np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)]]),
        attitude_source_kind="replay", attitude_provider_id="replay:sat",
    )

    state = replay.state_at(1.0)

    np.testing.assert_array_equal(state.position_eci_km, evaluate(1.0).position_eci_km)
    np.testing.assert_array_equal(state.velocity_eci_km_s, evaluate(1.0).velocity_eci_km_s)
    expected_attitude = [np.cos(np.pi / 8.0), 0.0, 0.0, np.sin(np.pi / 8.0)]
    np.testing.assert_allclose(state.attitude_quat_bn, expected_attitude, rtol=0.0, atol=1.0e-14)
    assert replay.refinement_source == "analytic"

    invalid = replace(history, evaluator_at_time=lambda time_s: replace(evaluate(time_s), time_s=float("nan")))
    with pytest.raises(ValueError, match="for the requested epoch"):
        invalid.state_at(1.0)


@dataclass
class _OGPProduct:
    propagation_product_id: str = "ogp:one"
    object_id: str = "catalog_sat"
    output_frame: str = "eci"
    start_jd_utc: float = 2451545.0
    status: str = "completed"
    samples: list[dict] | None = None


def test_ogp_adapter_requires_eci_and_does_not_invent_attitude() -> None:
    samples = [
        {"sample_index": 0, "jd_utc": 2451545.0, "t_s": 0.0,
         "pos_x_km": 7000.0, "pos_y_km": 0.0, "pos_z_km": 0.0,
         "vel_x_km_s": 0.0, "vel_y_km_s": 7.5, "vel_z_km_s": 0.0, "error": ""},
        {"sample_index": 1, "jd_utc": 2451545.0 + 60.0 / 86400.0, "t_s": 60.0,
         "pos_x_km": 6985.0, "pos_y_km": 449.0, "pos_z_km": 0.0,
         "vel_x_km_s": -0.48, "vel_y_km_s": 7.48, "vel_z_km_s": 0.0, "error": ""},
    ]
    history = history_from_ogp_product(_OGPProduct(samples=samples))
    assert history.product_kind == "ogp_product"
    assert history.attitude_quat_bn is None
    assert history.attitude_source_kind == "not_required"
    with pytest.raises(ValueError, match="Directional terminal"):
        history.link_endpoint(require_attitude=True)
    replay = history.with_attitude_replay(
        np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        attitude_source_kind="replay",
        attitude_provider_id="catalog_sat.attitude_replay",
    )
    endpoint = replay.link_endpoint(require_attitude=True)
    assert endpoint.attitude_source_kind == "replay"
    assert endpoint.initial_jd_utc == history.initial_jd_utc
    with pytest.raises(ValueError, match="ECI output product"):
        history_from_ogp_product(_OGPProduct(output_frame="teme", samples=samples))
    mismatched = [dict(row) for row in samples]
    mismatched[1]["jd_utc"] += 1.0e-4
    with pytest.raises(ValueError, match="sample epochs"):
        history_from_ogp_product(_OGPProduct(samples=mismatched))


def _attitude_for_boresight(boresight_eci: np.ndarray) -> np.ndarray:
    body_z = np.asarray(boresight_eci, dtype=float)
    body_z /= np.linalg.norm(body_z)
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, body_z))) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    body_x = np.cross(reference, body_z)
    body_x /= np.linalg.norm(body_x)
    body_y = np.cross(body_z, body_x)
    return dcm_to_quaternion_bn(np.vstack((body_x, body_y, body_z)))


def _coverage_transition_inputs():
    times = np.array([0.0, 10.0])
    frame_context = FrameContext(jd_utc_start=2451545.0)
    position_ecef = np.array([WGS84_A_KM + 500.0, 0.0, 0.0])
    positions = []
    attitudes = []
    for index, time_s in enumerate(times):
        rotation = eci_to_ecef_rotation_context(float(time_s), frame_context)
        positions.append(rotation.T @ position_ecef)
        boresight_ecef = np.array([1.0, 0.0, 0.0]) if index == 0 else np.array([-1.0, 0.0, 0.0])
        attitudes.append(_attitude_for_boresight(rotation.T @ boresight_ecef))
    history = AnalysisHistory(
        object_id="sat", product_kind="onp_completed_run", state_provider_id="run:sat",
        frame="eci", initial_jd_utc=2451545.0, times_s=times,
        position_eci_km=np.asarray(positions), velocity_eci_km_s=np.zeros((2, 3)),
        attitude_quat_bn=np.asarray(attitudes), attitude_source_kind="achieved",
        attitude_provider_id="run:sat:attitude",
    )
    config = GlobalCoverageConfig(
        analysis_id="refined_coverage", source_asset_id="sat", state_provider_id="run:sat",
        attitude_source_kind="achieved", attitude_provider_id="run:sat:attitude", sensor_id="sat.sensor",
        order=5, half_angle_rad=float(np.deg2rad(20.0)), quat_body_from_sensor=(1.0, 0.0, 0.0, 0.0),
        transition_time_tolerance_s=0.1, transition_max_iterations=20,
    )
    return config, history, frame_context


def test_global_coverage_uses_provider_backed_transition_refinement() -> None:
    config, history, frame_context = _coverage_transition_inputs()
    times = history.times_s
    evaluator = global_coverage_refinement_evaluator(
        history, order=5, half_angle_rad=config.half_angle_rad,
        quat_body_from_sensor=config.quat_body_from_sensor, max_range_km=None,
        frame_context=frame_context,
    )
    result = evaluate_global_coverage(
        config, times_s=times, positions_eci_km=history.position_eci_km,
        attitudes_quat_bn=history.attitude_quat_bn, frame_context=frame_context,
        evaluator_at_time=evaluator, refinement_provider_id="run:sat:history_hermite_slerp",
    )
    assert result.refined_intervals
    assert result.refined_transitions
    assert all(
        transition.bracket_start_s <= transition.time_s <= transition.bracket_end_s
        for transition in result.refined_transitions
    )
    acquisitions = [row for row in result.refined_intervals if row.acquisition_disposition == "provider_refined"]
    assert acquisitions
    assert all(0.0 < row.start_s < 10.0 for row in acquisitions)
    assert result.summary["transition_refinement"]["evaluator_call_count"] > 0


@pytest.mark.parametrize("numeric_backend", ["python", "rust"])
def test_history_coverage_refinement_respects_numeric_backend(monkeypatch, numeric_backend):
    from sim import rust_coverage_backend
    from sim.analysis.history_adapters import evaluate_history_global_coverage

    config, history, frame_context = _coverage_transition_inputs()
    native = rust_coverage_backend.surface_targets_ecef
    calls = 0

    def observe_native(*args, **kwargs):
        nonlocal calls
        calls += 1
        if numeric_backend == "python":
            raise RuntimeError("Native coverage unavailable")
        return native(*args, **kwargs)

    monkeypatch.setattr(rust_coverage_backend, "surface_targets_ecef", observe_native)
    result = evaluate_history_global_coverage(
        replace(config, numeric_backend=numeric_backend), history=history, frame_context=frame_context,
    )
    assert (calls > 0) == (numeric_backend == "rust")
    interval = next(row for row in result.refined_intervals if row.cell_index == 4351)
    assert interval.acquisition_disposition == "provider_refined"
    assert interval.start_s == pytest.approx(9.2578125)
    assert interval.duration_s > 0.0


def test_history_coverage_rejects_mismatched_frame_epoch() -> None:
    history = AnalysisHistory(
        object_id="sat", product_kind="onp_completed_run", state_provider_id="run:sat",
        frame="eci", initial_jd_utc=2451545.0, times_s=np.array([0.0, 1.0]),
        position_eci_km=np.array([[7000.0, 0.0, 0.0], [7000.0, 7.5, 0.0]]),
        velocity_eci_km_s=np.array([[0.0, 7.5, 0.0], [0.0, 7.5, 0.0]]),
        attitude_quat_bn=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        attitude_source_kind="achieved", attitude_provider_id="run:sat:attitude",
    )
    config = GlobalCoverageConfig(
        analysis_id="epoch_guard", source_asset_id="sat", state_provider_id="run:sat",
        attitude_source_kind="achieved", attitude_provider_id="run:sat:attitude",
        sensor_id="sat.sensor", order=5, half_angle_rad=0.2,
        quat_body_from_sensor=(1.0, 0.0, 0.0, 0.0),
    )
    from sim.analysis.history_adapters import evaluate_history_global_coverage

    with pytest.raises(ValueError, match="initial_jd_utc must match"):
        evaluate_history_global_coverage(
            config, history=history, frame_context=FrameContext(jd_utc_start=2451546.0)
        )


@pytest.mark.parametrize("numeric_backend", ["python", "rust"])
def test_scenario_adapter_writes_coverage_and_link_review_tables(tmp_path, numeric_backend) -> None:
    if numeric_backend == "rust":
        native = pytest.importorskip("oel_rust_orbit")
        if not hasattr(native, "coverage_surface_targets_ecef"):
            pytest.skip("installed Rust wheel predates coverage kernels")
    config = {
        "scenario_name": "orbital_analysis_adapter_smoke",
        "objects": {
            "tx": {
                "enabled": True,
                "initial_state": {"position_eci_km": [0.0, 0.0, 6878.137], "velocity_eci_km_s": [7.612, 0.0, 0.0]},
            },
            "rx": {
                "enabled": True,
                "initial_state": {"position_eci_km": [0.0, 0.0, 6888.137], "velocity_eci_km_s": [7.606, 0.0, 0.0]},
            },
        },
        "simulator": {
            "duration_s": 2.0, "dt_s": 1.0, "initial_jd_utc": 2451545.0,
            "dynamics": {"attitude": {"enabled": True}},
            "termination": {"earth_impact_enabled": False},
        },
        "outputs": {
            "output_dir": str(tmp_path), "mode": "save",
            "stats": {"print_summary": False, "save_json": True, "save_csv": True, "save_full_log": True},
            "plots": {"enabled": False}, "animations": {"enabled": False},
            "review": {"enabled": True, "detail": "standard"},
            "orbital_analysis": {
                "enabled": True,
                "coverage": [{
                    "analysis_id": "earth_view", "source_object_id": "tx", "sensor_id": "tx.imager",
                    "order": 5, "half_angle_deg": 20.0,
                    "quat_body_from_sensor": [0.0, 1.0, 0.0, 0.0],
                    "transition_time_tolerance_s": 0.05, "transition_max_iterations": 20,
                }],
                "directed_links": [{
                    "analysis_id": "tx_to_rx", "link_id": "tx_to_rx", "tx_object_id": "tx", "rx_object_id": "rx",
                    "tx_terminal": {"terminal_id": "tx.rf", "pattern": {"kind": "constant", "gain_dbi": 20.0}},
                    "rx_terminal": {"terminal_id": "rx.rf", "pattern": {"kind": "constant", "gain_dbi": 20.0}},
                    "carrier_frequency_hz": 2.0e9, "tx_power_w": 10.0, "data_rate_bps": 1.0e6,
                    "system_noise_temperature_k": 300.0, "required_eb_n0_db": 5.0,
                    "transition_time_tolerance_s": 0.05, "transition_max_iterations": 20,
                    "include_margin_plot": False,
                }],
            },
        },
    }
    if numeric_backend == "rust":
        for family in ("coverage", "directed_links"):
            config["outputs"]["orbital_analysis"][family][0]["numeric_backend"] = "rust"
    result = SimulationSession.from_config(SimulationConfig.from_dict(config)).run()
    orbital_summary = result.summary["orbital_analysis"]
    assert orbital_summary["coverage_analysis_count"] == 1
    assert orbital_summary["directed_link_analysis_count"] == 1
    assert orbital_summary["schema_version"] == "oel.scenario-orbital-analysis.v1"
    assert orbital_summary["coverage"][0]["analysis_id"] == "earth_view"
    assert orbital_summary["coverage"][0]["time_weighted_mean_covered_fraction"] > 0.0
    assert orbital_summary["directed_links"][0]["analysis_id"] == "tx_to_rx"
    assert orbital_summary["directed_links"][0]["sampled_available_fraction"] == 1.0
    assert (tmp_path / "master_run_history.csv").is_file()
    assert result.artifacts["orbital_analysis"]["coverage"][0]["summary_json"].endswith(
        "coverage_summary.json"
    )
    assert result.evidence_manifest()["artifacts"]["orbital_analysis"]["directed_links"]
    database = tmp_path / "review" / "run.sqlite"
    run_log = json.loads((tmp_path / "master_run_log.json").read_text(encoding="utf-8"))
    assert "intervals" not in run_log["orbital_analysis"]["coverage"][0]
    assert "samples" not in run_log["orbital_analysis"]["directed_links"][0]
    with sqlite3.connect(database) as conn:
        assert conn.execute("SELECT analysis_id FROM coverage_summary").fetchone() == ("earth_view",)
        assert conn.execute("SELECT COUNT(*) FROM coverage_samples").fetchone()[0] == 3
        assert conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'coverage_transitions'"
        ).fetchone()[0] == 1
        assert conn.execute("SELECT analysis_id FROM link_summary").fetchone() == ("tx_to_rx",)
        assert conn.execute(
            "SELECT tx_endpoint_kind, rx_endpoint_kind, tx_terminal_parent_frame, rx_terminal_parent_frame "
            "FROM link_summary"
        ).fetchone() == ("spacecraft", "spacecraft", "body", "body")
        assert conn.execute("SELECT COUNT(*) FROM link_samples").fetchone()[0] == 3
        disposition = conn.execute("SELECT acquisition_disposition FROM link_windows").fetchone()[0]
        assert disposition in {"study_start_censored", "provider_refined"}
    link_plot = EvidencePlotter(tmp_path).recipe("directed_link_margin")
    assert link_plot.path.is_file()
    assert link_plot.spec.renderer_id == "directed_link_margin"
    assert link_plot.qa["automated_status"] == "passed"


def test_scenario_link_accepts_configured_ground_station_endpoint(tmp_path) -> None:
    config = {
        "scenario_name": "ground_station_link_adapter_smoke",
        "objects": {
            "sat": {
                "enabled": True,
                "initial_state": {
                    "position_eci_km": [0.0, 0.0, 6878.137],
                    "velocity_eci_km_s": [7.612, 0.0, 0.0],
                },
            },
        },
        "ground_stations": [
            {
                "id": "north_site",
                "lat_deg": 90.0,
                "lon_deg": 0.0,
                "alt_km": 0.0,
                "min_elevation_deg": 5.0,
                "max_range_km": 2000.0,
            }
        ],
        "simulator": {
            "duration_s": 2.0,
            "dt_s": 1.0,
            "initial_jd_utc": 2451545.0,
            "dynamics": {"attitude": {"enabled": False}},
            "termination": {"earth_impact_enabled": False},
        },
        "outputs": {
            "output_dir": str(tmp_path),
            "mode": "save",
            "stats": {"print_summary": False, "save_json": True, "save_full_log": True},
            "plots": {"enabled": False},
            "animations": {"enabled": False},
            "review": {"enabled": True, "detail": "standard"},
            "orbital_analysis": {
                "enabled": True,
                "directed_links": [
                    {
                        "analysis_id": "sat_to_north_site",
                        "link_id": "sat_to_north_site",
                        "tx_object_id": "sat",
                        "rx_ground_station_id": "north_site",
                        "tx_terminal": {
                            "terminal_id": "sat.rf",
                            "pattern": {"kind": "constant", "gain_dbi": 20.0},
                        },
                        "rx_terminal": {
                            "terminal_id": "north_site.rf",
                            "quat_parent_from_terminal": [1.0, 0.0, 0.0, 0.0],
                            "pattern": {"kind": "constant", "gain_dbi": 20.0},
                        },
                        "carrier_frequency_hz": 2.0e9,
                        "tx_power_w": 10.0,
                        "data_rate_bps": 1.0e6,
                        "system_noise_temperature_k": 300.0,
                        "required_eb_n0_db": 5.0,
                        "transition_time_tolerance_s": 0.05,
                        "transition_max_iterations": 20,
                        "include_margin_plot": True,
                    }
                ],
            },
        },
    }
    result = SimulationSession.from_config(SimulationConfig.from_dict(config)).run()
    link = result.summary["orbital_analysis"]["directed_links"][0]
    assert link["tx_endpoint_kind"] == "spacecraft"
    assert link["rx_endpoint_kind"] == "fixed_wgs84_site"
    assert link["rx_endpoint_id"] == "north_site"
    assert link["sampled_available_fraction"] == 1.0
    assert "directed_link:sat_to_north_site" in result.summary["plot_outputs"]
    quality_path = tmp_path / "orbital_analysis" / "directed_links" / "sat_to_north_site" / "link_margin.quality.json"
    assert json.loads(quality_path.read_text(encoding="utf-8"))["automated_status"] == "passed"
    with sqlite3.connect(tmp_path / "review" / "run.sqlite") as conn:
        assert conn.execute(
            "SELECT tx_object_id, rx_object_id, tx_endpoint_kind, rx_endpoint_kind, "
            "tx_terminal_parent_frame, rx_terminal_parent_frame FROM link_summary"
        ).fetchone() == ("sat", "north_site", "spacecraft", "fixed_wgs84_site", "body", "enu")


def test_scenario_directional_analysis_fails_closed_without_attitude(tmp_path) -> None:
    config = {
        "scenario_name": "orbital_analysis_attitude_guard",
        "objects": {"sat": {"enabled": True, "initial_state": {
            "position_eci_km": [7000.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.5, 0.0]
        }}},
        "simulator": {"duration_s": 1.0, "dt_s": 1.0, "initial_jd_utc": 2451545.0,
                      "dynamics": {"attitude": {"enabled": False}}, "termination": {"earth_impact_enabled": False}},
        "outputs": {"output_dir": str(tmp_path), "stats": {"print_summary": False},
                    "plots": {"enabled": False}, "animations": {"enabled": False},
                    "orbital_analysis": {"enabled": True, "coverage": [{
                        "analysis_id": "invalid", "source_object_id": "sat", "sensor_id": "sensor",
                        "order": 5, "half_angle_deg": 20.0,
                    }]}},
    }
    with pytest.raises(ValueError, match="requires achieved attitude"):
        SimulationSession.from_config(SimulationConfig.from_dict(config)).run()


def test_scenario_ogp_directional_analysis_does_not_claim_static_attitude(tmp_path) -> None:
    config = {
        "scenario_name": "ogp_orbital_analysis_attitude_guard",
        "objects": {"sat": {"enabled": True, "initial_state": {
            "position_eci_km": [7000.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.5, 0.0]
        }}},
        "simulator": {
            "duration_s": 1.0,
            "dt_s": 1.0,
            "initial_jd_utc": 2451545.0,
            "dynamics": {
                "orbit": {"propagation_method": "general"},
                "attitude": {"enabled": True},
            },
            "termination": {"earth_impact_enabled": False},
        },
        "outputs": {"output_dir": str(tmp_path), "stats": {"print_summary": False},
                    "plots": {"enabled": False}, "animations": {"enabled": False},
                    "orbital_analysis": {"enabled": True, "coverage": [{
                        "analysis_id": "invalid_ogp_attitude", "source_object_id": "sat", "sensor_id": "sensor",
                        "order": 5, "half_angle_deg": 20.0,
                    }]}},
    }
    with pytest.raises(ValueError, match="general OGP propagation retains only static initial attitude"):
        SimulationConfig.from_dict(config)


@pytest.mark.parametrize("analysis_id", ["../escape", ".", "/absolute", "has/slash"])
def test_orbital_analysis_rejects_unsafe_artifact_ids(tmp_path, analysis_id) -> None:
    config = {
        "scenario_name": "unsafe_orbital_analysis_id",
        "objects": {"sat": {"enabled": True, "initial_state": {
            "position_eci_km": [7000.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.5, 0.0]
        }}},
        "simulator": {"initial_jd_utc": 2451545.0},
        "outputs": {"output_dir": str(tmp_path), "orbital_analysis": {"enabled": True, "coverage": [{
            "analysis_id": analysis_id, "source_object_id": "sat", "sensor_id": "sensor",
            "order": 5, "half_angle_deg": 20.0,
        }]}},
    }
    with pytest.raises(ValueError, match="path-safe identifier"):
        SimulationConfig.from_dict(config)


def test_orbital_analysis_rejects_duplicate_ids_and_quoted_boolean(tmp_path) -> None:
    item = {
        "analysis_id": "same", "source_object_id": "sat", "sensor_id": "sensor",
        "order": 5, "half_angle_deg": 20.0,
    }
    base = {
        "scenario_name": "duplicate_orbital_analysis_id",
        "objects": {"sat": {"enabled": True, "initial_state": {
            "position_eci_km": [7000.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.5, 0.0]
        }}},
        "simulator": {"initial_jd_utc": 2451545.0},
        "outputs": {"output_dir": str(tmp_path), "orbital_analysis": {
            "enabled": True, "coverage": [dict(item), dict(item)],
        }},
    }
    with pytest.raises(ValueError, match="duplicates coverage analysis"):
        SimulationConfig.from_dict(base)
    base["outputs"]["orbital_analysis"]["coverage"] = [{**item, "include_cell_csv": "false"}]
    with pytest.raises(ValueError, match="include_cell_csv must be a boolean"):
        SimulationConfig.from_dict(base)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("stacked", [False, True])
def test_scenario_link_refinement_keeps_future_impulse_out_of_incoming_arc(tmp_path, backend, monkeypatch, stacked):
    from types import SimpleNamespace

    from sim.reporting import run_payload_assembly
    from sim.reporting.orbital_analysis import run_scenario_orbital_analysis

    if backend == "rust":
        native = pytest.importorskip("oel_rust_orbit")
        if not hasattr(native, "link_endpoint_kinematics"):
            pytest.skip("installed Rust wheel predates directed link kernels")

    link = {
        "analysis_id": "tx_to_rx", "link_id": "tx_to_rx", "tx_object_id": "tx", "rx_object_id": "rx",
        "tx_terminal": {"terminal_id": "tx.rf", "pattern": {"kind": "constant", "gain_dbi": 20.0}},
        "rx_terminal": {"terminal_id": "rx.rf", "pattern": {"kind": "constant", "gain_dbi": 20.0}},
        "carrier_frequency_hz": 2.0e9, "tx_power_w": 10.0, "data_rate_bps": 1.0e6,
        "system_noise_temperature_k": 300.0, "required_eb_n0_db": 5.0,
        "max_range_km": 105.0, "transition_time_tolerance_s": 0.001, "transition_max_iterations": 20,
        "include_margin_plot": False, "numeric_backend": backend,
    }
    section = SimpleNamespace(enabled=True, coverage=[], directed_links=[link], access_chains=[])
    cfg = SimpleNamespace(
        simulator=SimpleNamespace(initial_jd_utc=2451545.0, dynamics={"attitude": {"enabled": False}}, frames={}),
        outputs=SimpleNamespace(orbital_analysis=section), scenario_name="impulse", ground_stations=[],
    )
    # The range grows from 100 to 110 km at 1 km/s. Only at t=10 does the
    # transmitter gain another 0.1 km/s. The 105 km exit is at t=5.
    burn = {
        "maneuver_id": "burn", "object_id": "tx", "sample_index": 1, "time_s": 10.0,
        "frame": "eci", "delta_v_eci_m_s": [0.0, 100.0, 0.0],
        "pre_state_eci": [7000, 110, 0, 0, 1, 0], "post_state_eci": [7000, 110, 0, 0, 1.1, 0],
    }
    engine = SimpleNamespace(cfg=cfg, outdir=tmp_path, bridge_hist={}, rocket=None)
    assembler = run_payload_assembly.SingleRunPayloadAssembler(engine, initialization_metadata_builder=lambda: {})
    parts = SimpleNamespace(
        t_s=np.array([0.0, 10.0, 20.0]), target_reference_orbit_truth=None,
        belief_hist={}, thrust_hist={}, torque_hist={}, desired_attitude_hist={}, knowledge_hist={},
        knowledge_measurement_hist={}, rocket_metrics={}, reentry_metrics={}, heating_metrics={},
        truth_hist={
            "tx": np.array([[7000, 100, 0, 0, 1, 0], burn["post_state_eci"], [7000, 121, 0, 0, 1.1, 0]]),
            "rx": np.array([[7000, 0, 0, 0, 0, 0]] * 3),
        },
    )
    # Exercise the real payload-to-context handoff, omitting unrelated artifact writers.
    monkeypatch.setattr(
        run_payload_assembly, "write_single_run_artifacts",
        lambda payload, context: run_scenario_orbital_analysis(context=context),
    )
    burns = [burn]
    if stacked:
        intermediate = [7000, 110, 0, 0, 1.15, 0]
        burns = [
            dict(burn, maneuver_id="z", delta_v_eci_m_s=[0, 150, 0], post_state_eci=intermediate),
            dict(burn, maneuver_id="a", delta_v_eci_m_s=[0, -50, 0], pre_state_eci=intermediate),
        ]
    result = assembler.write_artifacts({"impulsive_maneuvers": burns}, parts)
    (window,) = result["directed_links"][0]["windows"]
    assert window["end_s"] == pytest.approx(5.0, abs=0.001)


def test_scenario_history_selection_uses_live_catalog_and_retains_frame_checks():
    from types import SimpleNamespace

    from sim.reporting.orbital_analysis import _histories, _object_lookup

    class LegacyFrames(dict):
        def get(self, *args):
            raise AssertionError("custom mapping should be normalized before lookup")

    cfg = SimpleNamespace(
        scenario_name="selection",
        simulator=SimpleNamespace(dynamics={}, initial_jd_utc=2451545.0),
        objects={"b": SimpleNamespace(runtime_profile="trajectory_only")},
    )
    truth = {name: np.zeros((2, 14)) for name in ("c", "b", "a")}
    truth["a"][:, 6] = 1.0
    context = SimpleNamespace(
        cfg=cfg, t_s=np.array([0.0, 1.0]), truth_hist=truth,
        object_state_frames=LegacyFrames(c="eci"), object_propagation={"c": {}},
    )
    assert _object_lookup(truth) is truth
    assert _object_lookup(cfg.objects) is cfg.objects
    assert type(_object_lookup(context.object_state_frames)) is dict
    result = _histories(context, object_ids={"c", "b", "a"})
    assert list(result) == ["a", "b", "c"]
    assert result["a"].attitude_source_kind == "achieved"
    assert np.shares_memory(result["a"].position_eci_km, truth["a"])
    assert result["b"].attitude_quat_bn is None
    assert result["c"].product_kind == "ogp_scenario_history"
    assert result["c"].attitude_quat_bn is None

    context.object_state_frames = {"c": "teme"}
    with pytest.raises(ValueError, match="canonical ECI history for 'c'"):
        _histories(context, object_ids={"c", "missing"})
    del truth["c"]
    with pytest.raises(ValueError, match="without retained truth history"):
        _histories(context, object_ids={"c"})
