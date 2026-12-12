"""Offline smoke tests for the v1.4.0 coupled-engineering examples."""

from __future__ import annotations

import json
import multiprocessing
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from examples.coupled_engineering import atmospheric_flight
from examples.coupled_engineering.atmospheric_flight import run_study as run_atmospheric
from examples.coupled_engineering.earth_observation import run_study as run_earth_observation
from examples.coupled_engineering.orbital_computing import run_study as run_orbital_computing
from sim.analysis import aero_mission

ROOT = Path(__file__).resolve().parents[2]


def test_coupled_example_inputs_are_public_and_validated() -> None:
    config = ROOT / "examples/coupled_engineering/orbital_computing.yaml"
    assert config.exists()
    text = config.read_text(encoding="utf-8")
    assert "public_surface: public-example" in text
    assert "load_schedule:" in text
    assert "network:" in text


def test_orbital_computing_example_retains_resource_evidence(tmp_path: Path) -> None:
    result = run_orbital_computing(tmp_path / "computing")
    assert result["status"] == "verified"
    assert result["monitor"]["resource_samples"] > 1
    assert result["protected"]["resource_samples"] > 1
    assert result["comparison"]["protection_changes_service"] is True
    assert result["comparison"]["protected_withholds_energy"] is True
    assert result["comparison"]["protected_reduces_peak_temperature"] is True
    assert result["protected"]["protected_hours"] > 0.0
    assert result["protected"]["peak_temperature_node"] == "payload"
    assert result["protected"]["peak_temperature_time_s"] == 196.0
    assert result["protected"]["trip_count"] == 5.0
    assert result["protected"]["restart_count"] == 5.0
    assert result["protected"]["limiting_margin_k"] < 0.0
    assert result["heat_rejection"]["enhanced_monitor"]["trip_count"] == 0.0
    assert result["heat_rejection"]["enhanced_monitor"]["limiting_margin_k"] > 0.0
    assert result["comparison"]["enhanced_heat_rejection_reduces_monitor_peak"] is True
    assert result["comparison"]["effective_resolution_is_solver_refined"] is True
    assert result["refinement"]["passed"] is True
    assert result["refinement"]["verification_status"] == "verified"
    assert result["refinement"]["effective_resolutions"] == [1.0, 0.5, 0.25]
    saved = json.loads((tmp_path / "computing/summary.json").read_text(encoding="utf-8"))
    assert saved["schema_version"] == "oel.coupled_orbital_computing_summary.v1"
    assert Path(saved["monitor"]["review_store"]).exists()


def test_earth_observation_example_replays_schedule_and_resources(tmp_path: Path) -> None:
    result = run_earth_observation(tmp_path / "earth-observation")
    assert result["status"] == "verified"
    assert result["source_status"] == "verified"
    assert result["selected_observation_count"] >= 2
    assert result["source_delivered_data_bytes"] > 0.0
    cases = result["resource_assessments"]
    assert set(cases) == {"thermal_stress", "power_limited", "unconstrained", "deadline_limited"}
    assert cases["power_limited"]["feasibility"] == "infeasible"
    assert cases["power_limited"]["data_delivered_bytes"] == 0.0
    assert cases["power_limited"]["activity_results"][0]["limiting_reason"] == "unmet_power"
    thermal_observation = next(
        item for item in cases["thermal_stress"]["activity_results"] if item["kind"] == "observation"
    )
    assert thermal_observation["disposition"] == "interrupted"
    assert thermal_observation["data_realized_bytes"] == 0.0
    assert thermal_observation["limiting_reason"] == "thermal_suspend"
    assert thermal_observation["limiting_event"] == "thermal_trip"
    assert cases["unconstrained"]["feasibility"] == "feasible"
    assert cases["unconstrained"]["data_delivered_bytes"] > 0.0
    assert cases["unconstrained"]["delivery_results"][0]["fully_delivered"] is True
    assert cases["unconstrained"]["delivery_results"][0]["delivered_bytes"] > 0.0
    assert cases["deadline_limited"]["delivery_deadline_miss_count"] == 1
    assert cases["deadline_limited"]["data_produced_bytes"] > 0.0
    assert cases["deadline_limited"]["data_delivered_bytes"] == 0.0
    assert cases["deadline_limited"]["activity_results"][0]["disposition"] == "missed"
    assert all(item["storage_reconciliation"]["balanced"] for item in cases.values())
    assert cases["thermal_stress"]["peak_temperature_k"] > cases["unconstrained"]["peak_temperature_k"]
    assert result["comparison"]["power_limit_changes_outcome"] is True
    assert result["comparison"]["unconstrained_completes_fixed_schedule"] is True
    assert result["comparison"]["thermal_stress_withholds_named_observation"] is True
    assert result["comparison"]["deadline_threshold_fails"] is True
    assert result["comparison"]["storage_reconciles_all_cases"] is True
    assert result["comparison"]["unconstrained_delivers_real_image_bytes"] is True
    assert all(item["status"] == "verified" for item in cases.values())


def test_atmospheric_screen_labels_missing_thermal_evidence(tmp_path: Path) -> None:
    result = run_atmospheric(tmp_path / "atmospheric", fidelity="screen")
    assert result["status"] == "inconclusive"
    assert result["thermal_evidence_complete"] is False
    assert set(result["cases"]) == {"direct", "aero", "hybrid"}
    assert all(item["thermal_evidence"] == "not_evaluated" for item in result["cases"].values())
    assert result["cases"]["direct"]["feasible"] is True
    assert result["cases"]["aero"]["feasible"] is False
    assert "unavailable evidence" in " ".join(result["claim_limits"])


def _run_full_case(config):
    # Spawned workers import the unmodified solver. Every request gets a fresh run.
    return aero_mission.run_case(config)


def test_atmospheric_full_evaluates_thermal_evidence(tmp_path: Path, monkeypatch) -> None:
    # Overlap independent simulations in this test only. The example still owns
    # validation, sequencing, convergence, artifact writing and verification.
    inputs = atmospheric_flight._comparison_document("full")["inputs"]
    # Start the longest refinement first. Include BOTH baseline executions and
    # the separate coarse refinement even when their input dictionaries match.
    cases = [
        atmospheric_flight._case_config("aero", "full", step_scale=scale)
        for scale in reversed(atmospheric_flight._REFINEMENT_SCALES)
    ]
    cases.append(inputs["aero-pass"]["problem"]["config"])
    cases.extend(item["config"] for item in inputs["aero-comparison"]["problem"]["cases"])
    pending = defaultdict(deque)

    def take_case(config):
        key = json.dumps(config, sort_keys=True, allow_nan=False)
        assert pending.get(key), "Unexpected atmospheric case or duplicate request"
        record = pending[key].popleft().result()
        assert record["config"] == config
        return record

    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
        for case in cases:
            config = aero_mission.validate_case(case)
            key = json.dumps(config, sort_keys=True, allow_nan=False)
            pending[key].append(pool.submit(_run_full_case, config))
        monkeypatch.setattr(aero_mission, "run_case", take_case)
        result = run_atmospheric(tmp_path / "atmospheric-full", fidelity="full")
        assert not any(pending.values()), "The example did not consume every simulation"
    assert result["refinement"]["passed"] is True
    assert result["status"] == "verified"
    assert result["thermal_evidence_complete"] is True
    assert all(item["thermal_evidence"] == "evaluated" for item in result["cases"].values())
    assert result["cases"]["aero"]["peak_temp_k"] > result["cases"]["direct"]["peak_temp_k"]
