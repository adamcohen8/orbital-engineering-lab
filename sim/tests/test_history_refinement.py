from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.analysis.convergence import (
    ConvergenceError,
    ConvergencePlan,
    evaluate_convergence,
    verify_convergence_evidence,
)
from sim.analysis.history_adapters import AnalysisHistory
from sim.execution.history_refinement import (
    HISTORY_REFINEMENT_PARAMETER,
    HistoryRefinementError,
    build_scheduled_resource_history_runner,
    retain_history,
    run_scheduled_resource_history_refinement,
)

ROOT = Path(__file__).resolve().parents[2]


def _scenario(tmp_path: Path) -> dict:
    value = yaml.safe_load((ROOT / "configs" / "automation_smoke.yaml").read_text(encoding="utf-8"))
    value["scenario_name"] = "history_refinement_fixture"
    value["simulator"]["duration_s"] = 32.0
    value["simulator"]["dt_s"] = 1.0
    value["simulator"]["initial_jd_utc"] = 2451545.0
    value["simulator"]["dynamics"]["orbit"]["orbit_substep_s"] = 1.0
    value["simulator"]["dynamics"]["attitude"]["attitude_substep_s"] = 1.0
    value["outputs"]["output_dir"] = str(tmp_path / "unused")
    value["outputs"]["mode"] = "save"
    value["outputs"]["review"] = {"enabled": False, "detail": "compact"}
    return value


def _schedule() -> dict:
    return {
        "asset_id": "target",
        "schedule_semantic_sha256": "a" * 64,
        "activities": [
            {
                "activity_id": "obs-1",
                "opportunity_id": "obs-1",
                "asset_id": "target",
                "kind": "observation",
                "start_s": 0.0,
                "end_s": 10.0,
                "data_produced_bytes": 100.0,
            },
            {
                "activity_id": "dl-1",
                "opportunity_id": "dl-1",
                "asset_id": "target",
                "kind": "downlink",
                "start_s": 12.0,
                "end_s": 32.0,
                "data_downlinked_bytes": 100.0,
            },
        ],
    }


def test_retained_history_preserves_run_payload_impulse_vectors():
    from sim.execution.history_refinement import _events_from_payload

    row = {
        "maneuver_id": "burn", "object_id": "sat", "sample_index": 2, "time_s": 20.0,
        "frame": "eci", "delta_v_eci_m_s": [0.0, 2.0, 0.0],
        "pre_state_eci": [20.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "post_state_eci": [20.0, 0.0, 0.0, 1.0, 0.002, 0.0],
    }
    history = AnalysisHistory(
        object_id="sat", product_kind="test", state_provider_id="test", frame="eci",
        initial_jd_utc=2451545.0, times_s=np.array([0.0, 10.0, 20.0, 30.0]),
        position_eci_km=np.array([[0, 0, 0], [10, 0, 0], [20, 0, 0], [30, 0.02, 0]]),
        velocity_eci_km_s=np.array([[1, 0, 0], [1, 0, 0], [1, 0.002, 0], [1, 0.002, 0]]),
        events=_events_from_payload({"impulsive_maneuvers": [row]}, object_id="sat"),
    )
    retained = retain_history(history, 30.0)
    assert retained.events[0].event_id == "burn"
    assert retained.events[0].sample_index == 1
    assert retained.state_at(15.0).velocity_eci_km_s[1] == 0.0
    assert retained.state_at(20.0).velocity_eci_km_s[1] == 0.002


def _resource_specs() -> dict:
    return {
        "numeric_backend": "python",
        "power": {
            "enabled": True,
            "panels": [{"area_m2": 2.0, "normal_body": [1.0, 0.0, 0.0], "efficiency": 0.3}],
            "baseline_load_w": 0.0,
            "battery_capacity_wh": 100.0,
            "initial_soc": 0.8,
            "max_charge_w": 1000.0,
            "max_discharge_w": 1000.0,
        },
        "thermal": {
            "enabled": True,
            "initial_temperature_k": 290.0,
            "heat_capacity_j_k": 10_000.0,
            "solar_absorptivity": 0.0,
            "infrared_emissivity": 0.8,
            "projected_area_m2": 1.0,
            "radiating_area_m2": 4.0,
            "internal_heat_w": 0.0,
        },
    }


def _plan(levels=(8.0, 4.0, 2.0)) -> ConvergencePlan:
    return ConvergencePlan.from_mapping(
        {
            "schema_version": "oel.numerical_convergence_plan.v1",
            "study_id": "retained-history",
            "parameter": HISTORY_REFINEMENT_PARAMETER,
            "direction": "decreasing",
            "levels": [{"label": f"level-{value:g}".replace(".", "p"), "value": value} for value in levels],
            "metrics": [
                {"name": "minimum_battery_soc", "units": "fraction", "absolute_tolerance": 1.0e-9},
                {"name": "data_delivered_bytes", "units": "bytes", "absolute_tolerance": 1.0e-9},
            ],
            "decision_fields": ["feasibility", "completed_activity_count"],
        }
    )


@pytest.mark.parametrize("spacing, stride", [(0.1, 1), (0.2, 2), (0.3, 3)])
def test_fractional_retention_stays_on_the_producer_grid(spacing, stride):
    times = np.arange(101) * 0.1
    history = AnalysisHistory(
        object_id="sat", product_kind="test", state_provider_id="test", frame="eci",
        initial_jd_utc=2451545.0, times_s=times,
        position_eci_km=np.zeros((101, 3)), velocity_eci_km_s=np.zeros((101, 3)),
    )
    retained = retain_history(history, spacing)
    np.testing.assert_array_equal(retained.times_s, np.r_[times[:-1:stride], times[-1]])


def test_retained_history_keeps_endpoints_and_events() -> None:
    history = AnalysisHistory(
        object_id="sat",
        product_kind="test",
        state_provider_id="test",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=np.arange(0.0, 11.0),
        position_eci_km=np.column_stack((np.arange(11.0), np.zeros((11, 2)))),
        velocity_eci_km_s=np.tile([1.0, 0.0, 0.0], (11, 1)),
    )
    retained = retain_history(history, 4.0)
    assert retained.times_s.tolist() == [0.0, 4.0, 8.0, 10.0]
    assert retained.times_s[0] == history.times_s[0]
    assert retained.times_s[-1] == history.times_s[-1]


@pytest.mark.parametrize("duration_s", [32.0, 33.0])
def test_real_onp_producer_changes_retained_history_only(tmp_path: Path, duration_s: float) -> None:
    scenario = _scenario(tmp_path)
    scenario["simulator"]["duration_s"] = duration_s
    plan = _plan()
    result = run_scheduled_resource_history_refinement(
        plan,
        scenario,
        schedule=_schedule(),
        resource_specs=_resource_specs(),
        activity_power_w={"observation": 10.0, "downlink": 5.0},
        asset_id="target",
        attitude_mode="history",
        output_root=tmp_path / "levels",
    )
    assert result.status == "completed"
    assert result.disposition in {"converged", "unresolved"}
    assert all(item["status"] == "completed" for item in result.records)
    steps = [item["effective_resolution"]["effective_step_s"] for item in result.records]
    assert steps == pytest.approx([8.0, 4.0, 2.0])
    if duration_s == 33.0:
        assert all(item["effective_resolution"]["actual_min_spacing_s"] == 1.0 for item in result.records)
    assert all(item["metadata"]["solver_step_s"] == pytest.approx(1.0) for item in result.records)
    assert all(item["metadata"]["base_problem_sha256"] == result.records[0]["metadata"]["base_problem_sha256"] for item in result.records)
    assert all(item["metadata"]["schedule_semantic_sha256"] == "a" * 64 for item in result.records)

    # The ONP step was fixed at one second. Neither new nor legacy
    # retention records demonstrate refinement of that step.
    wrong = {**plan.to_mapping(), "parameter": "simulator.dynamics.orbit.orbit_substep_s"}
    legacy = result.to_mapping()["records"]
    for row in legacy:
        row["effective_resolution"].pop("requested_parameter", None)
    legacy_result = evaluate_convergence(plan, legacy)
    assert legacy_result.disposition == result.disposition
    assert verify_convergence_evidence(legacy_result.to_mapping())["status"] == "verified"
    for rows in (legacy, result.records):
        with pytest.raises(ConvergenceError, match="requested_parameter|requested_spacing_s"):
            evaluate_convergence(wrong, rows)
    assert all(row["effective_resolution"]["requested_parameter"] == plan.parameter for row in result.records)


@pytest.mark.parametrize("short_final", [False, True])
def test_non_honored_spacing_is_incomplete(tmp_path: Path, short_final: bool) -> None:
    scenario = _scenario(tmp_path)
    if short_final:
        simulator = scenario["simulator"]
        simulator.pop("duration_s")
        simulator["end_jd_utc"] = simulator["initial_jd_utc"] + 32.25 / 86400.0
    plan = _plan((0.5, 0.25, 0.125))
    result = run_scheduled_resource_history_refinement(
        plan,
        scenario,
        schedule=_schedule(),
        resource_specs=_resource_specs(),
        activity_power_w={"observation": 10.0, "downlink": 5.0},
        asset_id="target",
        output_root=tmp_path / "levels",
    )
    assert result.disposition == "incomplete"
    assert all(item["status"] == "unsupported" for item in result.records)


def test_refinement_metadata_binds_the_full_assessed_history():
    from types import SimpleNamespace

    from sim.execution.history_refinement import _record_for_level

    config = SimpleNamespace(
        scenario_name="fixture",
        to_dict=lambda: {"simulator": {"initial_jd_utc": 2451545.0, "dt_s": 1.0,
                                       "dynamics": {"attitude": {"enabled": False}}}},
    )
    digests = []
    for speed in (7.5, 7.6):
        result = SimpleNamespace(
            config=config, time_s=np.arange(33.0),
            truth={"target": np.tile([7000, 0, 0, 0, speed, 0], (33, 1))},
            payload={"object_state_frames": {"target": "eci"}},
        )
        record = _record_for_level(
            {"value": 8.0}, _plan(), config, result, schedule=_schedule(), resource_specs=_resource_specs(),
            activity_power_w={"observation": 10.0, "downlink": 5.0}, asset_id="target", attitude_mode="identity",
            initial_storage_bytes=0.0, delivery_deadlines_s=None, default_delivery_deadline_s=None,
            environment=None, sun_pos_eci_km=None, physical_base_sha256="fixture",
        )
        assert record["metadata"]["history_semantic_sha256"] == record["summary"]["history_semantic_sha256"]
        digests.append(record["metadata"]["history_semantic_sha256"])
    assert digests[0] != digests[1]


def test_identity_mismatch_prevents_convergence() -> None:
    plan = _plan()
    records = []
    for level in plan.levels:
        records.append(
            {
                "status": "completed",
                "metrics": {"minimum_battery_soc": 0.5, "data_delivered_bytes": 100.0},
                "decision": {"feasibility": "feasible", "completed_activity_count": 2},
                "events": [],
                "effective_resolution": {"effective_step_s": level.value},
                "metadata": {"solver_owner": "onp", "base_problem_sha256": "a" * 64},
            }
        )
    records[-1]["metadata"]["base_problem_sha256"] = "b" * 64
    result = evaluate_convergence(plan, records)
    assert result.disposition == "incomplete"
    assert result.pairs[-1]["reason"] == "incompatible_models"


@pytest.mark.parametrize(
    "frame, family", [("cr3bp_rotating", "CR3BP"), ("planetary_inertial", "ONP"), ("eci", "OGP")]
)
def test_history_refinement_requires_earth_onp_evidence(frame, family):
    from types import SimpleNamespace

    from sim.execution.history_refinement import _history_from_result

    result = SimpleNamespace(
        time_s=[0, 1],
        truth={"sat": [[7000, 0, 0, 0, 7, 0]] * 2},
        config=SimpleNamespace(
            scenario_name="test", to_dict=lambda: {"simulator": {"initial_jd_utc": 2451545.0}}
        ),
        payload={
            "object_state_frames": {"sat": frame},
            "object_propagation": {"sat": {"propagator_family": family}},
        },
    )
    with pytest.raises(HistoryRefinementError, match="ONP truth in canonical ECI"):
        _history_from_result(result, object_id="sat")


@pytest.mark.parametrize("mode", ["ogp", "inherited", "cr3bp", "planetary", "override", "rocket", "unknown", "disabled"])
def test_history_refinement_preflights_selected_producer(tmp_path, mode):
    from sim.public_api.workspace import SimulationWorkspace

    class RecordingWorkspace(SimulationWorkspace):
        def run(self, config):
            calls.append(config.scenario_name)
            raise RuntimeError("producer reached")

    calls = []
    path, asset = {
        "cr3bp": ("configs/cr3bp_research.yaml", "vehicle"),
        "planetary": ("configs/mars_reference_drag.yaml", "probe"),
        "rocket": ("configs/rocket_launch_to_orbit.yaml", "rocket"),
    }.get(mode, ("examples/configs/public_sgp4_passive_eci_transform.yaml", "iss"))
    raw = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    raw["simulator"].setdefault("initial_jd_utc", 2451545.0)
    if mode in {"unknown", "disabled"}:
        raw["objects"]["target"] = _scenario(tmp_path)["objects"]["target"]
        if mode == "unknown":
            asset = "nonexistent"
        else:
            raw["objects"][asset]["enabled"] = False
    if mode in {"inherited", "override"}:
        raw["simulator"]["dynamics"]["orbit"]["propagation_method"] = "general"
        raw["objects"]["iss"].pop("propagation_method")
    if mode == "override":
        asset = "target"
        raw["objects"][asset] = _scenario(tmp_path)["objects"][asset]
        raw["objects"][asset]["propagation_method"] = "special"

    plan, runner = build_scheduled_resource_history_runner(
        _plan(), raw, schedule=_schedule(), resource_specs=_resource_specs(),
        activity_power_w={"observation": 10.0, "downlink": 5.0}, asset_id=asset,
        workspace=RecordingWorkspace(), output_root=tmp_path / "levels",
    )
    if mode == "override":
        with pytest.raises(RuntimeError, match="producer reached"):
            runner(plan.levels[0].to_mapping())
        assert len(calls) == 1
    else:
        with pytest.raises(HistoryRefinementError, match="ONP truth in canonical ECI"):
            runner(plan.levels[0].to_mapping())
        assert calls == []


def test_builder_rejects_other_convergence_parameters(tmp_path: Path) -> None:
    bad = _plan().to_mapping()
    bad["parameter"] = "simulator.dt_s"
    with pytest.raises(HistoryRefinementError, match="retained_history_spacing_s"):
        build_scheduled_resource_history_runner(
            bad,
            _scenario(tmp_path),
            schedule=_schedule(),
            resource_specs=_resource_specs(),
            activity_power_w={"observation": 10.0, "downlink": 5.0},
            asset_id="target",
        )
