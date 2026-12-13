from __future__ import annotations

from pathlib import Path

from examples.engineering_confidence.computing import extract_metrics, load_variant_config
from sim import SimulationWorkspace
from sim.analysis.engineering_margins import evaluate_margin_matrix, metric_availability


def test_variant_is_explicitly_battery_active_and_declares_uncertainty() -> None:
    config = load_variant_config()
    data = config.to_dict()
    power = data["objects"]["spacecraft"]["specs"]["power"]
    assert power["battery_capacity_wh"] == 12000
    assert power["max_discharge_w"] == 100000
    assert power["panels"][0]["area_m2"] == 500
    assert data["metadata"]["uncertainty"][0]["parameter_path"].endswith("initial_soc")


def test_variant_run_retains_real_battery_discharge(tmp_path: Path) -> None:
    config = load_variant_config().with_output_dir(tmp_path / "variant")
    workspace = SimulationWorkspace(allow_external_config_paths=True)
    assert workspace.validate(config)["ok"]
    result = workspace.run(config)
    metrics = extract_metrics(result)
    assert metrics["status"] == "evaluated"
    assert metrics["battery"]["minimum_soc"] < 0.95
    assert metrics["battery"]["minimum_soc"] > 0.2
    assert metrics["compute"]["served_fraction"] == 1.0
    assert metrics["thermal"]["limiting_margin_k"] > 0.0


def test_extractor_uses_declared_burst_denominator_and_availability() -> None:
    source = {
        "spacecraft_resources": {"spacecraft": [
            {"time_s": 0.0, "battery_soc": 0.9, "thermal_node.payload.temperature_k": 320.0},
            {"time_s": 1.0, "battery_soc": 0.8, "thermal_node.payload.temperature_k": 321.0},
        ]},
        "spacecraft_resource_records": {"resource_loads": [
            {"load_id": "compute_payload", "interval_start_s": 0.0, "time_s": 1.0, "requested_w": 10.0, "served_w": 5.0, "withheld_w": 5.0, "unmet_w": 0.0},
            {"load_id": "compute_payload", "interval_start_s": 1.0, "time_s": 2.0, "requested_w": 20.0, "served_w": 20.0, "withheld_w": 0.0, "unmet_w": 0.0},
        ]},
    }
    metrics = extract_metrics(source, burst_start_s=0.0, burst_end_s=1.5)
    assert metrics["compute"]["requested_energy_j"] == 20.0
    assert metrics["compute"]["served_energy_j"] == 15.0
    assert metrics["compute"]["served_fraction"] == 0.75
    assert metrics["service_fraction"] == 0.75
    assert metrics["compute"]["covered_duration_s"] == 1.5
    assert metrics["battery"]["minimum_soc"] == 0.8
    assert metrics["minimum_soc"] == 0.8
    assert metric_availability(metrics, "compute.served_fraction")["status"] == "evaluated"
    assert metric_availability(metrics, "thermal.peak_temperature_k")["status"] == "evaluated"
    assert metric_availability(metrics, "service_fraction")["status"] == "evaluated"


def test_extractor_keeps_missing_history_inconclusive() -> None:
    metrics = extract_metrics({"spacecraft_resources": {}, "spacecraft_resource_records": {}})
    assert metrics["status"] == "insufficient_evidence"
    assert metrics["battery"]["minimum_soc"] is None
    assert metric_availability(metrics, "battery.minimum_soc")["status"] == "insufficient_evidence"
    result = evaluate_margin_matrix(
        [{"requirement_id": "soc", "metric": "battery.minimum_soc", "operator": "greater_than_or_equal", "limit": 0.2, "units": "fraction"}],
        metrics,
    )
    assert result["status"] == "not_evaluated"


def test_extractor_does_not_accept_numeric_zero_as_missing_thermal_history() -> None:
    metrics = extract_metrics({
        "spacecraft_resources": {"spacecraft": [{"time_s": 0.0, "battery_soc": 0.9, "thermal_node.payload.temperature_k": 0.0}]},
        "spacecraft_resource_records": {"resource_loads": []},
    })
    assert metrics["thermal"]["peak_temperature_k"] == 0.0
    assert metric_availability(metrics, "thermal.peak_temperature_k")["status"] == "evaluated"


def test_extractor_rejects_gaps_overlaps_and_malformed_load_intervals() -> None:
    base = {"spacecraft_resources": {"spacecraft": [{"time_s": 0.0, "battery_soc": 0.9}]}}
    gap = {**base, "spacecraft_resource_records": {"resource_loads": [{"load_id": "compute_payload", "interval_start_s": 0.0, "time_s": 0.5, "requested_w": 10.0, "served_w": 10.0}]}}
    assert extract_metrics(gap)["audit"]["interval_status"] == "incomplete"
    overlap = {**base, "spacecraft_resource_records": {"resource_loads": [
        {"load_id": "compute_payload", "interval_start_s": 0.0, "time_s": 1.0, "requested_w": 10.0, "served_w": 10.0},
        {"load_id": "compute_payload", "interval_start_s": 0.5, "time_s": 2.0, "requested_w": 10.0, "served_w": 10.0},
    ]}}
    overlap_result = extract_metrics(overlap, burst_start_s=0.0, burst_end_s=1.5)
    assert overlap_result["status"] == "invalid"
    assert overlap_result["metric_availability"]["compute"]["served_fraction"]["status"] == "invalid"
    malformed = {**base, "spacecraft_resource_records": {"resource_loads": [{"load_id": "compute_payload", "interval_start_s": 0.0, "time_s": 1.0, "served_w": 10.0}]}}
    malformed_result = extract_metrics(malformed, burst_start_s=0.0, burst_end_s=1.0)
    assert malformed_result["status"] == "invalid"
    assert malformed_result["audit"]["malformed_record_indices"] == [0]
