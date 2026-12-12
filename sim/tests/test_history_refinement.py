from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from sim.analysis.convergence import ConvergencePlan, evaluate_convergence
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


def test_real_onp_producer_changes_retained_history_only(tmp_path: Path) -> None:
    plan = _plan()
    result = run_scheduled_resource_history_refinement(
        plan,
        _scenario(tmp_path),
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
    assert all(item["metadata"]["solver_step_s"] == pytest.approx(1.0) for item in result.records)
    assert all(item["metadata"]["base_problem_sha256"] == result.records[0]["metadata"]["base_problem_sha256"] for item in result.records)
    assert all(item["metadata"]["schedule_semantic_sha256"] == "a" * 64 for item in result.records)


def test_non_honored_spacing_is_incomplete(tmp_path: Path) -> None:
    plan = _plan((0.5, 0.25, 0.125))
    result = run_scheduled_resource_history_refinement(
        plan,
        _scenario(tmp_path),
        schedule=_schedule(),
        resource_specs=_resource_specs(),
        activity_power_w={"observation": 10.0, "downlink": 5.0},
        asset_id="target",
        output_root=tmp_path / "levels",
    )
    assert result.disposition == "incomplete"
    assert all(item["status"] == "unsupported" for item in result.records)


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
