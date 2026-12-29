from __future__ import annotations

from pathlib import Path

import pytest

from sim.config import scenario_config_from_dict
from sim.execution import create_single_run_engine
from sim.resource_limits import (
    ResourceGovernor,
    ResourcePressureError,
    ResourceSnapshot,
    SimulationMemoryBudgetError,
    _memory_bytes_to_mb,
    _parse_macos_memory_pressure,
    _parse_macos_vm_stat_mb,
    apply_resource_profile_to_config_dict,
    current_resource_snapshot,
    estimate_history_memory_from_config,
    estimate_resource_requirements,
)


def _single_target_config(output_dir: Path, *, duration_s: float = 1000.0) -> dict:
    return {
        "scenario_name": "memory_guard_test",
        "objects": {
            "target": {
                "enabled": True,
                "specs": {"mass_kg": 100.0},
                "initial_state": {
                    "position_eci_km": [7000.0, 0.0, 0.0],
                    "velocity_eci_km_s": [0.0, 7.5, 0.0],
                },
            },
        },
        "simulator": {
            "duration_s": duration_s,
            "dt_s": 1.0,
            "termination": {"earth_impact_enabled": False},
            "dynamics": {"attitude": {"enabled": False}},
        },
        "outputs": {
            "output_dir": str(output_dir),
            "mode": "save",
            "stats": {"print_summary": False, "save_json": False, "save_full_log": False},
            "plots": {"enabled": False},
            "animations": {"enabled": False},
        },
    }


def test_history_memory_guard_fails_before_output_directory_creation(tmp_path: Path) -> None:
    outdir = tmp_path / "guarded"
    root = _single_target_config(outdir)
    root["outputs"]["resource_limits"] = {"max_history_memory_mb": 0.01}
    cfg = scenario_config_from_dict(root)

    assert estimate_resource_requirements(cfg).action == "refuse"
    with pytest.raises(SimulationMemoryBudgetError, match="Estimated simulation history memory"):
        create_single_run_engine(cfg)

    assert not outdir.exists()


def test_history_memory_guard_uses_caller_cap_even_if_config_requests_more(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _single_target_config(tmp_path / "guarded")
    root["outputs"]["resource_limits"] = {"max_history_memory_mb": 1000.0}
    cfg = scenario_config_from_dict(root)
    monkeypatch.setenv("OEL_MAX_HISTORY_MEMORY_MB", "0.01")

    with pytest.raises(SimulationMemoryBudgetError, match="limit=0.01 MB"):
        create_single_run_engine(cfg)


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), float("-inf")])
def test_history_memory_guard_rejects_nonfinite_config_cap(tmp_path: Path, limit: float) -> None:
    root = _single_target_config(tmp_path / "guarded")
    root["outputs"]["resource_limits"] = {"max_history_memory_mb": limit}

    with pytest.raises(ValueError, match=r"outputs\.resource_limits\.max_history_memory_mb.*finite"):
        scenario_config_from_dict(root)


@pytest.mark.parametrize("limit", ["nan", "inf", "-inf"])
def test_history_memory_guard_rejects_nonfinite_environment_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
) -> None:
    outdir = tmp_path / "guarded"
    cfg = scenario_config_from_dict(_single_target_config(outdir))
    monkeypatch.setenv("OEL_MAX_HISTORY_MEMORY_MB", limit)

    with pytest.raises(ValueError, match="OEL_MAX_HISTORY_MEMORY_MB.*finite"):
        create_single_run_engine(cfg)

    assert not outdir.exists()


def test_history_memory_guard_allows_run_under_budget(tmp_path: Path) -> None:
    root = _single_target_config(tmp_path / "ok", duration_s=2.0)
    root["outputs"]["resource_limits"] = {"max_history_memory_mb": 10.0}
    cfg = scenario_config_from_dict(root)

    engine = create_single_run_engine(cfg)

    assert engine.history_memory_estimate.estimated_peak_mb < 10.0


def test_config_history_estimate_matches_engine_allocation_contract(tmp_path: Path) -> None:
    root = _single_target_config(tmp_path / "rich", duration_s=20.0)
    root["simulator"]["dynamics"]["attitude"]["enabled"] = True
    root["objects"]["target"]["knowledge"] = {"targets": ["target"]}
    root["outputs"]["stats"]["controller_debug"] = True
    cfg = scenario_config_from_dict(root)

    preflight = estimate_history_memory_from_config(cfg)
    engine = create_single_run_engine(cfg)

    assert preflight == engine.history_memory_estimate


def test_history_estimate_counts_targets_by_iteration_for_custom_sequences(tmp_path):
    class ExtraTarget(list):
        def __iter__(self):
            yield from super().__iter__()
            yield "target"

    cfg = scenario_config_from_dict(_single_target_config(tmp_path / "knowledge"))
    empty = estimate_history_memory_from_config(cfg)
    knowledge = cfg.objects["target"].knowledge
    pair = ["target", "target"]
    for targets in (pair, tuple(pair), ExtraTarget(["target"]), iter(pair)):
        knowledge["targets"] = targets
        estimate = estimate_history_memory_from_config(cfg)
        assert estimate.knowledge_pairs == 2
        assert estimate.array_bytes == empty.array_bytes + empty.samples * 2 * 12 * 8


def test_laptop_safe_profile_rewrites_batch_config(tmp_path: Path) -> None:
    root = _single_target_config(tmp_path / "mc", duration_s=10.0)
    root["analysis"] = {
        "enabled": True,
        "study_type": "monte_carlo",
        "execution": {"parallel_enabled": True, "parallel_workers": 8},
        "monte_carlo": {"iterations": 4, "variations": []},
    }
    root["outputs"]["plots"] = {"enabled": True}

    profiled = apply_resource_profile_to_config_dict(root, "laptop-safe")

    assert profiled["analysis"]["execution"]["parallel_enabled"] is False
    assert profiled["analysis"]["execution"]["parallel_workers"] == 1
    assert profiled["outputs"]["plots"]["enabled"] is False
    assert profiled["outputs"]["monte_carlo"]["checkpoint_enabled"] is True
    assert profiled["outputs"]["resource_limits"]["min_available_memory_mb"] == 512.0
    assert profiled["outputs"]["resource_limits"]["hard_min_available_memory_mb"] == 256.0
    assert profiled["simulator"]["resource_profile"] == "laptop-safe"


def test_resource_estimate_reports_effective_batch_shape(tmp_path: Path) -> None:
    root = _single_target_config(tmp_path / "mc", duration_s=12.0)
    root["analysis"] = {
        "enabled": True,
        "study_type": "monte_carlo",
        "execution": {"parallel_enabled": True, "parallel_workers": 2},
        "monte_carlo": {"iterations": 3, "variations": []},
    }
    cfg = scenario_config_from_dict(root)

    estimate = estimate_resource_requirements(cfg)

    assert estimate.study_type == "monte_carlo"
    assert estimate.runs == 3
    assert estimate.steps_per_run == 12
    assert estimate.effective_workers == 2


def test_resource_estimate_uses_configured_load_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _single_target_config(tmp_path / "mc", duration_s=12.0)
    root["analysis"] = {
        "enabled": True,
        "study_type": "monte_carlo",
        "execution": {"parallel_enabled": True, "parallel_workers": 2},
        "monte_carlo": {"iterations": 3, "variations": []},
    }
    root["outputs"]["resource_limits"] = {
        "throttle_enabled": True,
        "max_load_per_cpu": 0.1,
    }
    cfg = scenario_config_from_dict(root)
    snapshot = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=8.0,
        total_memory_mb=8192.0,
        available_memory_mb=4096.0,
    )
    monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: snapshot)

    estimate = estimate_resource_requirements(cfg)
    governor = ResourceGovernor(cfg)

    assert estimate.risk == "heavy"
    assert "current system load is elevated for a parallel launch" in estimate.notes
    assert governor.pressure_reasons(snapshot) == ["load/core 1.00 > 0.10"]


@pytest.mark.parametrize("field", [
    "min_available_memory_mb",
    "hard_min_available_memory_mb",
    "max_load_per_cpu",
])
def test_resource_governor_rejects_negative_pressure_thresholds(tmp_path: Path, field: str) -> None:
    root = _single_target_config(tmp_path / field, duration_s=2.0)
    root["outputs"]["resource_limits"] = {field: -1.0}
    cfg = scenario_config_from_dict(root)

    with pytest.raises(ValueError, match="nonnegative"):
        ResourceGovernor(cfg)


@pytest.mark.parametrize("field", [
    "min_available_memory_mb",
    "hard_min_available_memory_mb",
    "max_load_per_cpu",
])
def test_resource_governor_rejects_boolean_pressure_thresholds(tmp_path: Path, field: str) -> None:
    root = _single_target_config(tmp_path / field, duration_s=2.0)
    root["outputs"]["resource_limits"] = {field: False}
    cfg = scenario_config_from_dict(root)

    with pytest.raises(ValueError, match="not boolean"):
        ResourceGovernor(cfg)


def test_resource_governor_honors_zero_max_wait(tmp_path: Path) -> None:
    root = _single_target_config(tmp_path / "zero_wait", duration_s=2.0)
    root["outputs"]["resource_limits"] = {"resource_max_wait_s": 0.0}
    cfg = scenario_config_from_dict(root)

    governor = ResourceGovernor(cfg)

    assert governor.max_wait_s == 0.0


def test_resource_governor_rejects_zero_pause_seconds(tmp_path: Path) -> None:
    root = _single_target_config(tmp_path / "zero_pause", duration_s=2.0)
    root["outputs"]["resource_limits"] = {"resource_pause_seconds": 0.0}
    cfg = scenario_config_from_dict(root)

    with pytest.raises(ValueError, match="positive and finite"):
        ResourceGovernor(cfg)


def test_resource_estimate_reports_sensitivity_shape(tmp_path: Path) -> None:
    root = _single_target_config(tmp_path / "sensitivity", duration_s=12.0)
    root["analysis"] = {
        "enabled": True,
        "study_type": "sensitivity",
        "execution": {"parallel_enabled": True, "parallel_workers": 3},
        "sensitivity": {
            "method": "two_parameter_grid",
            "parameters": [
                {"parameter_path": "objects.target.specs.mass_kg", "values": [90.0, 100.0]},
                {"parameter_path": "objects.target.specs.drag_area_m2", "values": [0.8, 1.0, 1.2]},
            ],
        },
    }
    cfg = scenario_config_from_dict(root)

    estimate = estimate_resource_requirements(cfg)

    assert estimate.study_type == "sensitivity"
    assert estimate.runs == 6
    assert estimate.requested_workers == 3
    assert estimate.effective_workers == 3


def test_resource_governor_honors_off_profile(tmp_path: Path) -> None:
    root = _single_target_config(tmp_path / "mc", duration_s=2.0)
    root["simulator"]["resource_profile"] = "off"
    cfg = scenario_config_from_dict(root)

    governor = ResourceGovernor(cfg)

    assert governor.enabled is False


def test_simulator_resource_profile_is_canonical_over_legacy_outputs_profile(tmp_path: Path) -> None:
    root = _single_target_config(tmp_path / "mc", duration_s=2.0)
    root["simulator"]["resource_profile"] = "laptop-safe"
    root["outputs"]["resource_limits"] = {"resource_profile": "off"}
    cfg = scenario_config_from_dict(root)

    estimate = estimate_resource_requirements(cfg)
    governor = ResourceGovernor(cfg)

    assert estimate.profile == "laptop-safe"
    assert governor.profile.name == "laptop-safe"


@pytest.mark.parametrize(
    ("available_mb", "expected_risk", "expected_action"),
    [
        (700.0, "safe", "proceed"),
        (500.0, "heavy", "advisory"),
        (200.0, "unsafe", "refuse"),
    ],
)
def test_laptop_safe_uses_projected_headroom_for_small_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    available_mb: float,
    expected_risk: str,
    expected_action: str,
) -> None:
    root = apply_resource_profile_to_config_dict(
        _single_target_config(tmp_path / "small", duration_s=2.0),
        "laptop-safe",
    )
    cfg = scenario_config_from_dict(root)
    snapshot = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=0.0,
        total_memory_mb=8192.0,
        available_memory_mb=available_mb,
        memory_pressure_free_percent=40.0,
    )
    monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: snapshot)

    estimate = estimate_resource_requirements(cfg)

    assert estimate.risk == expected_risk
    assert estimate.action == expected_action


def test_laptop_safe_refuses_large_increment_despite_nominal_current_availability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _single_target_config(tmp_path / "large", duration_s=100_000.0)
    root["outputs"]["stats"]["controller_debug"] = True
    cfg = scenario_config_from_dict(apply_resource_profile_to_config_dict(root, "laptop-safe"))
    snapshot = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=0.0,
        total_memory_mb=8192.0,
        available_memory_mb=700.0,
        memory_pressure_free_percent=40.0,
    )
    monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: snapshot)

    estimate = estimate_resource_requirements(cfg)

    assert estimate.estimated_incremental_memory_mb > estimate.current_available_memory_mb
    assert estimate.risk == "unsafe"


def test_serial_resource_wait_ignores_trailing_load_average(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = scenario_config_from_dict(
        apply_resource_profile_to_config_dict(_single_target_config(tmp_path / "serial", duration_s=2.0), "laptop-safe")
    )
    snapshot = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=24.0,
        total_memory_mb=8192.0,
        available_memory_mb=4000.0,
        memory_pressure_free_percent=40.0,
    )
    monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: snapshot)
    governor = ResourceGovernor(cfg)

    assert governor.pressure_reasons(snapshot, include_load=False) == []
    assert governor.pressure_reasons(snapshot, include_load=True) == ["load/core 3.00 > 1.25"]


def test_macos_critical_pressure_is_unsafe_even_with_nominal_available_memory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = scenario_config_from_dict(
        apply_resource_profile_to_config_dict(_single_target_config(tmp_path / "critical", duration_s=2.0), "laptop-safe")
    )
    snapshot = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=0.0,
        total_memory_mb=8192.0,
        available_memory_mb=4000.0,
        memory_pressure_free_percent=4.0,
    )
    monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: snapshot)

    assert estimate_resource_requirements(cfg).risk == "unsafe"
    with pytest.raises(ResourcePressureError, match="critical memory pressure"):
        ResourceGovernor(cfg).assert_safe_to_start()


def test_guarded_profile_fails_closed_when_memory_telemetry_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = scenario_config_from_dict(
        apply_resource_profile_to_config_dict(_single_target_config(tmp_path / "unknown", duration_s=2.0), "laptop-safe")
    )
    snapshot = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=0.0,
        total_memory_mb=None,
        available_memory_mb=None,
        memory_pressure_free_percent=None,
    )
    monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: snapshot)

    estimate = estimate_resource_requirements(cfg)

    assert estimate.risk == "unsafe"
    assert "memory telemetry is unavailable for the configured safety floor" in estimate.notes
    with pytest.raises(ResourcePressureError, match="Memory telemetry is unavailable"):
        ResourceGovernor(cfg).assert_safe_to_start()


def test_stats_sensitivity_does_not_charge_all_histories_after_compaction(tmp_path, resource_host):
    root = _single_target_config(tmp_path / "compact", duration_s=10000)
    root["analysis"] = {
        "enabled": True, "study_type": "sensitivity",
        "execution": {"parallel_enabled": False},
        "sensitivity": {"parameters": [
            {"parameter_path": "objects.target.specs.mass_kg", "values": list(range(100, 200))},
        ]},
    }
    resource_host(memory=350, disk=81920)
    root["outputs"]["campaign_retention"] = {"mode": "stats"}
    compact = estimate_resource_requirements(scenario_config_from_dict(root))
    assert compact.action == "proceed"
    assert not any("full run payloads retained" in note for note in compact.notes)
    root["analysis"]["metrics"] = ["payload.truth_by_object.target"]
    cached = estimate_resource_requirements(scenario_config_from_dict(root))
    assert cached.action == "refuse"
    root["analysis"]["metrics"] = []
    root["outputs"]["campaign_retention"] = {"mode": "full"}
    full = estimate_resource_requirements(scenario_config_from_dict(root))
    assert full.action == "refuse"


def test_sensitivity_resource_estimate_scales_with_retained_payload_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=0.0,
        total_memory_mb=16384.0,
        available_memory_mb=12000.0,
        memory_pressure_free_percent=50.0,
    )
    monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: snapshot)

    def _estimate(values: list[float]):
        root = _single_target_config(tmp_path / f"sensitivity-{len(values)}", duration_s=12.0)
        root["analysis"] = {
            "enabled": True,
            "study_type": "sensitivity",
            "execution": {"parallel_enabled": False},
            "sensitivity": {
                "method": "one_at_a_time",
                "parameters": [
                    {"parameter_path": "objects.target.specs.mass_kg", "values": values},
                ],
            },
        }
        return estimate_resource_requirements(scenario_config_from_dict(root))

    two_runs = _estimate([90.0, 110.0])
    five_runs = _estimate([80.0, 90.0, 100.0, 110.0, 120.0])

    assert five_runs.estimated_incremental_memory_mb > two_runs.estimated_incremental_memory_mb
    assert "full run payloads retained for 2 batch runs" in two_runs.notes
    assert "full run payloads retained for 5 batch runs" in five_runs.notes


def test_monte_carlo_payload_gate_adds_iteration_scaled_retention_to_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=0.0,
        total_memory_mb=16384.0,
        available_memory_mb=12000.0,
        memory_pressure_free_percent=50.0,
    )
    monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: snapshot)

    def _estimate(iterations: int, *, payload_gate: bool):
        root = _single_target_config(tmp_path / f"mc-{iterations}-{payload_gate}", duration_s=12.0)
        root["analysis"] = {
            "enabled": True,
            "study_type": "monte_carlo",
            "execution": {"parallel_enabled": False},
            "monte_carlo": {"iterations": iterations, "variations": []},
        }
        if payload_gate:
            root["outputs"]["monte_carlo"] = {
                "gates": {
                    "metric_gates": [
                        {"metric": "payload.truth_by_object.target", "op": "!=", "value": None},
                    ],
                },
            }
        return estimate_resource_requirements(scenario_config_from_dict(root))

    two_runs = _estimate(2, payload_gate=True)
    five_runs = _estimate(5, payload_gate=True)
    five_runs_without_payloads = _estimate(5, payload_gate=False)

    assert five_runs.estimated_incremental_memory_mb > two_runs.estimated_incremental_memory_mb
    assert five_runs.estimated_incremental_memory_mb > five_runs_without_payloads.estimated_incremental_memory_mb
    assert "full run payloads retained for 5 batch runs" in five_runs.notes


def test_governor_caps_sleep_and_records_wait_without_a_logger(tmp_path, monkeypatch, resource_host):
    from types import SimpleNamespace

    root = _single_target_config(tmp_path / "wait", duration_s=2.0)
    root["outputs"]["resource_limits"] = {
        "resource_pause_seconds": 10, "resource_max_wait_s": 0.25, "min_available_memory_mb": 500,
    }
    delays = []
    clock = SimpleNamespace(monotonic=lambda: sum(delays), sleep=delays.append)
    monkeypatch.setattr("sim.resource_limits.time", clock)
    resource_host(memory=400)
    governor = ResourceGovernor(scenario_config_from_dict(root))
    with pytest.raises(ResourcePressureError, match="remained high"):
        governor.wait_for_capacity()
    assert delays == [0.25]

    def recover(delay):
        delays.append(delay)
        resource_host(memory=800)

    clock.sleep = recover
    governor.wait_for_capacity()
    assert delays == [0.25, 0.25]
    assert governor.wait_event_count == 1
    assert governor.total_wait_s == 0.25


def test_resource_governor_reports_wait_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = scenario_config_from_dict(
        apply_resource_profile_to_config_dict(_single_target_config(tmp_path / "wait", duration_s=2.0), "laptop-safe")
    )
    high = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=0.0,
        total_memory_mb=8192.0,
        available_memory_mb=700.0,
        memory_pressure_free_percent=40.0,
    )
    low = ResourceSnapshot(
        timestamp_s=0.0,
        cpu_count=8,
        load_1m=0.0,
        total_memory_mb=8192.0,
        available_memory_mb=400.0,
        memory_pressure_free_percent=40.0,
    )
    snapshots = iter([high, low, high])
    monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: next(snapshots))
    monkeypatch.setattr("sim.resource_limits.time.sleep", lambda _seconds: None)
    messages: list[str] = []
    governor = ResourceGovernor(cfg, emit=messages.append)

    governor.wait_for_capacity(context="test iteration", include_load=False)

    assert governor.wait_event_count == 1
    assert governor.total_wait_s >= 0.0
    assert messages[0].startswith("Throttling test iteration:")
    assert messages[-1].startswith("Resuming test iteration after ")


def test_macos_vm_stat_parser_counts_reclaimable_inactive_memory() -> None:
    text = """
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                7100.
Pages active:                            130919.
Pages inactive:                          127528.
Pages speculative:                         2780.
Pages wired down:                        145265.
Pages purgeable:                           4311.
Pages occupied by compressor:             74159.
""".strip()

    total_mb, available_mb = _parse_macos_vm_stat_mb(text)

    free_only_mb = (7100 + 2780) * 16384 / (1024 * 1024)
    assert available_mb is not None
    assert total_mb is not None
    assert available_mb > free_only_mb * 10


def test_macos_memory_pressure_parser_reads_total_and_free_percentage() -> None:
    text = """
The system has 8589934592 (524288 pages with a page size of 16384).
System-wide memory free percentage: 44%
""".strip()

    total_mb, free_percent = _parse_macos_memory_pressure(text)

    assert total_mb == 8192.0
    assert free_percent == 44.0


def test_windows_memory_bytes_convert_to_mb() -> None:
    total_mb, available_mb = _memory_bytes_to_mb(16 * 1024 * 1024 * 1024, 5 * 1024 * 1024 * 1024)

    assert total_mb == 16384.0
    assert available_mb == 5120.0


def test_resource_snapshot_uses_windows_memory_reader_when_unix_readers_are_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sim.resource_limits._read_proc_mem_available_mb", lambda: (None, None))
    monkeypatch.setattr("sim.resource_limits._read_macos_memory_mb", lambda: (None, None))
    monkeypatch.setattr("sim.resource_limits._read_macos_memory_pressure", lambda: (None, None))
    monkeypatch.setattr("sim.resource_limits._read_windows_memory_mb", lambda: (8192.0, 4096.0))

    snapshot = current_resource_snapshot()

    assert snapshot.total_memory_mb == 8192.0
    assert snapshot.available_memory_mb == 4096.0


@pytest.fixture
def resource_host(monkeypatch):
    def set_capacity(*, memory=16384, disk=32768, cpus=12):
        snapshot = ResourceSnapshot(0, cpus, 0.0, 32768, memory)
        monkeypatch.setattr("sim.resource_limits.current_resource_snapshot", lambda: snapshot)
        monkeypatch.setattr("sim.resource_limits.available_output_mb", lambda _path: disk)

    set_capacity()
    return set_capacity


@pytest.mark.parametrize("field", ["controlled_loads", "loads"])
def test_history_budget_counts_control_ticks_between_samples(tmp_path, resource_host, field):
    root = _single_target_config(tmp_path / "guarded", duration_s=600.0)
    root["simulator"]["dt_s"] = 60.0
    root["outputs"]["resource_limits"] = {"max_history_memory_mb": 2.0}
    # Isolate the thermal control clock. A default one-second flight clock
    # would independently exceed the cap before the tick rate is changed.
    root["objects"]["target"]["flight_software"] = {"stack": "fsw.passive", "task_period_s": 60}
    control = {"node_id": "bus", "maximum_temperature_k": 350.0, "tick_s": 1.0}
    root["objects"]["target"]["specs"].update({
        "thermal": {"enabled": True, "network": {
            "nodes": [{"id": "bus", "initial_temperature_k": 300.0, "heat_capacity_j_k": 100.0}],
            "load_node": "bus",
        }},
        "power": {
            "enabled": True, "battery_capacity_wh": 100.0, "initial_soc": 1.0, "baseline_load_w": 0.0,
            "max_charge_w": 100.0, "max_discharge_w": 100.0,
            "panels": [{"area_m2": 1.0, "normal_body": [1, 0, 0], "efficiency": 0.3}],
            field: [{"id": "camera", "baseline_load_w": 1.0, "thermal_control": control}],
        },
    })
    assert estimate_resource_requirements(scenario_config_from_dict(root)).action == "proceed"

    # The same eleven endpoint samples now retain 2,400 load records.
    control["tick_s"] = 0.25
    cfg = scenario_config_from_dict(root)
    assert estimate_resource_requirements(cfg).action == "refuse"
    with pytest.raises(SimulationMemoryBudgetError):
        create_single_run_engine(cfg)
    assert not (tmp_path / "guarded").exists()


def test_history_budget_counts_thermal_link_substeps(tmp_path):
    root = _single_target_config(tmp_path / "links", duration_s=60.0)
    root["simulator"]["dt_s"] = 60.0
    thermal = {
        "enabled": True,
        "network": {
            "nodes": [{"id": name, "initial_temperature_k": 300.0, "heat_capacity_j_k": 100.0}
                      for name in ("a", "b")],
            "links": [{"from": "a", "to": "b", "conductance_w_k": 10.0}],
        },
    }
    root["objects"]["target"]["specs"]["thermal"] = thermal
    slow = estimate_history_memory_from_config(scenario_config_from_dict(root))
    thermal["max_step_s"] = 0.1
    fast = estimate_history_memory_from_config(scenario_config_from_dict(root))
    assert slow.samples == fast.samples == 2
    assert fast.array_bytes - slow.array_bytes >= (600 - 60) * 400

    # Satellite dynamics can force the same number of retained intervals
    # even when the thermal model itself requests only a one-second step.
    thermal["max_step_s"] = 1.0
    dynamics = root["simulator"]["dynamics"]
    dynamics["orbit"] = {"orbit_substep_s": 0.1}
    orbital = estimate_history_memory_from_config(scenario_config_from_dict(root))
    assert orbital.array_bytes - slow.array_bytes >= (600 - 60) * 400
    dynamics["orbit"]["orbit_substep_s"] = 1.0
    dynamics["attitude"] = {"enabled": True, "attitude_substep_s": 0.1}
    attitude = estimate_history_memory_from_config(scenario_config_from_dict(root))
    assert attitude.array_bytes - slow.array_bytes >= (600 - 60) * 400


@pytest.mark.parametrize("detail", ["standard", "full"])
def test_output_forecast_counts_distinct_onboard_releases_between_samples(tmp_path, resource_host, detail):
    root = _single_target_config(tmp_path / "unwritten", duration_s=600.0)
    root["simulator"]["dt_s"] = 10.0
    root["outputs"]["review"] = {"enabled": True, "detail": detail}
    root["outputs"]["stats"]["save_full_log"] = True
    target = root["objects"]["target"]

    def plan(task_s=None, sensor_s=None):
        target["flight_software"] = {"stack": "fsw.passive", "task_period_s": task_s}
        target["knowledge"] = {} if sensor_s is None else {"refresh_rate_s": sensor_s}
        return estimate_resource_requirements(scenario_config_from_dict(root))

    # Independent review-store counts for this span: 61 samples, 601 default
    # invocations, and 401 invocations for the union of 2 s and 3 s clocks.
    sparse, default, mixed = plan(10), plan(), plan(3, 2)
    assert sparse.steps_per_run == default.steps_per_run == mixed.steps_per_run == 60
    assert default.estimated_review_mb > sparse.estimated_review_mb + 2
    assert default.estimated_output_mb > sparse.estimated_output_mb + 7
    for field in ("estimated_review_mb", "estimated_output_mb"):
        increase = getattr(default, field) - getattr(sparse, field)
        assert getattr(mixed, field) - getattr(sparse, field) == pytest.approx(increase * 340 / 540)
        assert getattr(plan(1, 1), field) == getattr(default, field)
        assert getattr(plan(10, 1), field) == getattr(default, field)
    root["outputs"]["review"]["detail"] = "compact"
    assert plan().estimated_review_mb == plan(10).estimated_review_mb
    assert plan().estimated_output_mb > plan(10).estimated_output_mb
    root["outputs"]["stats"]["save_full_log"] = False
    assert plan().estimated_output_mb == plan(10).estimated_output_mb
    assert not (tmp_path / "unwritten").exists()


def test_output_forecast_refuses_insufficient_space_for_between_sample_diagnostics(tmp_path, resource_host):
    root = _single_target_config(tmp_path / "unwritten", duration_s=21600.0)
    root["simulator"]["dt_s"] = 10.0
    root["outputs"]["review"] = {"enabled": True}
    root["outputs"]["stats"]["save_full_log"] = True
    resource_host(disk=200)
    forecast = estimate_resource_requirements(scenario_config_from_dict(root))
    assert forecast.estimated_output_mb > 200
    assert forecast.action == "refuse"
    assert not (tmp_path / "unwritten").exists()


def test_day_of_passive_propagation_is_not_a_pressure_signal(tmp_path, resource_host):
    from sim.config import load_simulation_yaml

    source = Path(__file__).resolve().parents[2] / "agents/examples/public_agent_ogp_sgp4_propagation.yaml"
    root = load_simulation_yaml(source).to_dict()
    root["simulator"].update(duration_s=86400, dt_s=1)
    root["outputs"].update(output_dir=str(tmp_path / "day"), review={"enabled": True, "detail": "standard"})
    root["outputs"]["stats"]["save_full_log"] = False
    cfg = scenario_config_from_dict(apply_resource_profile_to_config_dict(root, "laptop-safe"))
    plan = estimate_resource_requirements(cfg)
    assert plan.steps_per_run == 86400
    assert (plan.risk, plan.action) == ("safe", "proceed")
    low, high = plan.estimated_runtime_range_s
    assert 0 < low < plan.estimated_runtime_s < high
    assert 400 < plan.estimated_review_mb < 650
    assert plan.estimated_output_mb > plan.estimated_review_mb
    assert plan.projected_free_disk_mb == pytest.approx(32768 - plan.estimated_output_mb)
    assert not (tmp_path / "day").exists()
    satellite = root["objects"]["catalog_object"]
    satellite.pop("flight_software")
    satellite["runtime_profile"] = "trajectory_only"
    trajectory = estimate_resource_requirements(scenario_config_from_dict(root))
    assert trajectory.estimated_review_mb < plan.estimated_review_mb / 5
    assert trajectory.estimated_runtime_s < plan.estimated_runtime_s
    assert trajectory.action == "proceed"


@pytest.mark.parametrize("study_type", ["monte_carlo", "sensitivity"])
def test_campaign_forecast_bounds_reserved_slots_by_fixed_membership(tmp_path, resource_host, monkeypatch, study_type):
    from copy import deepcopy

    from sim.execution.worker_budget import worker_budget_context
    from sim.resource_limits import DEFAULT_PARALLEL_WORKER_OVERHEAD_MB

    resource_host(memory=1024, disk=1e7, cpus=9)
    monkeypatch.setattr("os.cpu_count", lambda: 9)
    monkeypatch.delenv("OEL_OBJECT_WORKER_BUDGET", raising=False)
    root = _single_target_config(tmp_path / "fixed", duration_s=100000)
    # Keep retained flight packets below the simulated host budget so
    # the decision isolates process counts and worker overhead.
    root["objects"]["target"]["flight_software"] = {"stack": "fsw.passive", "task_period_s": 100}
    path = "objects.target.specs.mass_kg"
    if study_type == "monte_carlo":
        design = {"iterations": 8, "variations": []}
    else:
        design = {"parameters": [{"parameter_path": path, "values": [90, 100]}]}
    root["analysis"] = {
        "enabled": True, "study_type": study_type,
        "execution": {"parallel_enabled": False}, study_type: design,
    }
    root["simulator"]["execution"] = {"policy": "auto"}

    def forecast():
        return estimate_resource_requirements(scenario_config_from_dict(root))

    single = forecast()
    assert single.action == "proceed"
    assert (single.object_workers_per_run, single.hierarchical_processes) == (0, 1)
    root["objects"]["second"] = deepcopy(root["objects"]["target"])
    assert forecast().object_workers_per_run == 0  # below min_objects
    root["objects"]["third"] = deepcopy(root["objects"]["target"])
    eligible = forecast()
    assert (eligible.object_workers_per_run, eligible.hierarchical_processes) == (3, 4)
    assert eligible.estimated_parallel_history_mb == eligible.estimated_history_mb_per_run
    with worker_budget_context(object_workers_per_run=0, campaign_workers=1, total_process_budget=1):
        serial = forecast()
    assert eligible.estimated_incremental_memory_mb == pytest.approx(
        serial.estimated_incremental_memory_mb + 3 * DEFAULT_PARALLEL_WORKER_OVERHEAD_MB
    )

    if study_type == "monte_carlo":
        design["variations"] = [{"parameter_path": "objects.third.enabled", "mode": "choice", "options": [True, False]}]
    else:
        design["parameters"] = [{"parameter_path": "simulator.execution.policy", "values": ["auto", "serial"]}]
    assert forecast().object_workers_per_run == 7


def test_single_run_process_budget_includes_children_without_copying_history(tmp_path, resource_host):
    from copy import deepcopy

    from sim.execution.worker_budget import worker_budget_context
    from sim.resource_limits import DEFAULT_PARALLEL_WORKER_OVERHEAD_MB

    root = _single_target_config(tmp_path / "processes", duration_s=10000)
    # Keep retained flight packets below the simulated host budget so
    # the decision isolates process counts and worker overhead.
    root["objects"]["target"]["flight_software"] = {"stack": "fsw.passive", "task_period_s": 100}
    for index in range(2):
        root["objects"][f"sat_{index}"] = deepcopy(root["objects"]["target"])
    resource_host(memory=350, cpus=2)
    serial = estimate_resource_requirements(scenario_config_from_dict(root))
    root["simulator"]["execution"] = {
        "policy": "parallel",
        "object_parallelism": {"backend": "process_pool", "workers": 3},
    }
    cfg = scenario_config_from_dict(root)
    with worker_budget_context(object_workers_per_run=2, campaign_workers=1, total_process_budget=3):
        parallel = estimate_resource_requirements(cfg)
    assert serial.action == "proceed"
    assert parallel.action == "refuse"
    assert (parallel.object_workers_per_run, parallel.hierarchical_processes) == (2, 3)
    assert "parallel workers exceed available logical CPUs" in parallel.notes
    assert parallel.estimated_parallel_history_mb == serial.estimated_parallel_history_mb
    assert parallel.estimated_incremental_memory_mb == pytest.approx(
        serial.estimated_incremental_memory_mb + 2 * DEFAULT_PARALLEL_WORKER_OVERHEAD_MB
    )
    root["simulator"]["execution"]["object_parallelism"]["backend"] = "thread_pool"
    threads = estimate_resource_requirements(scenario_config_from_dict(root))
    assert threads.estimated_incremental_memory_mb == serial.estimated_incremental_memory_mb


def test_worker_pressure_and_runtime_are_separate(tmp_path, resource_host):
    def plan(runs, workers):
        root = _single_target_config(tmp_path / "batch", duration_s=60)
        root["analysis"] = {
            "enabled": True, "study_type": "monte_carlo",
            "execution": {"parallel_enabled": True, "parallel_workers": workers},
            "monte_carlo": {"iterations": runs, "variations": []},
        }
        root["outputs"]["review"] = {"enabled": True}
        return estimate_resource_requirements(scenario_config_from_dict(root))

    one, serial, parallel = plan(1, 1), plan(6, 1), plan(6, 3)
    assert parallel.effective_workers == 3
    assert serial.action == parallel.action == "proceed"
    assert serial.estimated_runtime_s > parallel.estimated_runtime_s > one.estimated_runtime_s
    assert serial.estimated_output_mb == parallel.estimated_output_mb == pytest.approx(6 * one.estimated_output_mb)
    resource_host(cpus=2)
    assert plan(6, 3).action == "advisory"


@pytest.mark.parametrize(("method", "runs"), [("one_at_a_time", 5), ("two_parameter_grid", 6)])
def test_sensitivity_forecast_counts_every_axis_entry(tmp_path, resource_host, method, runs):
    root = _single_target_config(tmp_path / "sweep")
    root["analysis"] = {
        "enabled": True,
        "study_type": "sensitivity",
        "sensitivity": {
            "method": method,
            "parameters": [
                {"parameter_path": "objects.target.specs.mass_kg", "values": [90, 100, 100]},
                {"parameter_path": "simulator.duration_s", "values": [120, 180]},
            ],
        },
    }
    assert estimate_resource_requirements(scenario_config_from_dict(root)).runs == runs


def test_sensitivity_output_includes_only_executed_baselines(tmp_path, resource_host):
    from sim.resource_limits import estimate_output_mb

    root = _single_target_config(tmp_path / "baseline", duration_s=10000)
    root["outputs"]["review"] = {"enabled": True, "detail": "standard"}
    root["analysis"] = {
        "enabled": True, "study_type": "sensitivity",
        "sensitivity": {"parameters": [{"parameter_path": "objects.target.specs.mass_kg", "values": [105]}]},
    }
    resource_host(disk=100)
    iteration = estimate_resource_requirements(scenario_config_from_dict(root))
    root["analysis"]["baseline"] = {"mode": "file", "summary_json": "previous.json"}
    assert estimate_output_mb(scenario_config_from_dict(root)) == iteration.estimated_output_mb
    root["analysis"]["baseline"] = {"mode": "run"}
    cfg = scenario_config_from_dict(root)
    both = estimate_resource_requirements(cfg)
    assert both.action == "refuse"
    assert both.estimated_review_mb == 2 * iteration.estimated_review_mb
    assert both.estimated_output_mb == estimate_output_mb(cfg) == 2 * iteration.estimated_output_mb
    assert both.estimated_runtime_s == pytest.approx(2 * iteration.estimated_runtime_s)
    root["outputs"]["campaign_retention"] = {"mode": "stats"}
    compact = estimate_resource_requirements(scenario_config_from_dict(root))
    root["analysis"]["baseline"] = {"mode": "none"}
    compact_iterations = estimate_resource_requirements(scenario_config_from_dict(root))
    assert compact.estimated_review_mb == compact_iterations.estimated_review_mb
    assert compact.estimated_runtime_s > compact_iterations.estimated_runtime_s


def test_forecast_accounts_for_details_and_selected_artifacts(tmp_path, resource_host):
    root = _single_target_config(tmp_path / "logs", duration_s=1000)

    def plan(detail):
        root["outputs"]["review"] = {"enabled": bool(detail), "detail": detail or "standard"}
        return estimate_resource_requirements(scenario_config_from_dict(root))

    off, compact, standard, full = [plan(detail) for detail in (None, "compact", "standard", "full")]
    assert off.estimated_review_mb == 0
    assert 0 < compact.estimated_review_mb < standard.estimated_review_mb < full.estimated_review_mb
    assert off.estimated_runtime_s < standard.estimated_runtime_s < full.estimated_runtime_s
    previous = standard
    for name in ("save_csv", "save_history_npz", "save_full_log"):
        root["outputs"]["stats"][name] = True
        current = plan("standard")
        assert current.estimated_output_mb > previous.estimated_output_mb
        assert current.estimated_review_mb == standard.estimated_review_mb
        previous = current
    root["simulator"]["dynamics"]["orbit"] = {"orbit_substep_s": 0.1}
    finer = plan("standard")
    assert finer.estimated_runtime_s > previous.estimated_runtime_s
    assert finer.action == previous.action == "proceed"


def test_same_study_on_different_machines(tmp_path, resource_host):
    root = _single_target_config(tmp_path / "space", duration_s=10000)
    root["outputs"]["review"] = {"enabled": True}
    cfg = scenario_config_from_dict(root)
    initial = estimate_resource_requirements(cfg)
    assert initial.action == "proceed"
    for factor, action in ((1.5, "advisory"), (0.5, "refuse")):
        resource_host(disk=factor * initial.estimated_output_mb)
        assert estimate_resource_requirements(cfg).action == action
        resource_host(memory=factor * initial.estimated_incremental_memory_mb)
        assert estimate_resource_requirements(cfg).action == action
    resource_host(disk=None)
    missing = estimate_resource_requirements(cfg)
    assert missing.current_free_disk_mb is missing.projected_free_disk_mb is None
    assert any("unavailable" in note for note in missing.forecast_notes)
    resource_host(memory=None, disk=0)
    refused = estimate_resource_requirements(
        scenario_config_from_dict(apply_resource_profile_to_config_dict(root, "laptop-safe"))
    )
    assert refused.action == "refuse"
    assert "memory telemetry is unavailable for the configured safety floor" not in refused.notes


def test_disk_probe_follows_output_volume_without_writing(tmp_path, monkeypatch):
    import shutil

    from sim.resource_forecast import available_output_mb

    output = tmp_path / "new" / "deeper"

    def usage(path):
        if path != tmp_path:
            raise FileNotFoundError
        return shutil._ntuple_diskusage(8 * 1024**2, 2 * 1024**2, 6 * 1024**2)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    assert available_output_mb(str(output)) == 6
    assert not output.parent.exists()

    def denied(_path):
        raise PermissionError

    monkeypatch.setattr(shutil, "disk_usage", denied)
    assert available_output_mb(str(output)) is None

@pytest.mark.parametrize("retention", [None, "full", "stats"])
def test_campaign_forecast_covers_drawn_task_clocks_without_preparing_runs(tmp_path, resource_host, retention):
    from sim.execution.monte_carlo_preparation import prepare_monte_carlo_runs
    from sim.resource_limits import estimate_output_mb

    root = _single_target_config(tmp_path / "unwritten", duration_s=600)
    root["simulator"]["dt_s"] = 10
    root["objects"]["target"]["flight_software"] = {"stack": "fsw.passive", "task_period_s": 10}
    root["outputs"]["stats"]["save_full_log"] = True
    root["outputs"]["review"] = {"enabled": True, "detail": "standard"}
    if retention:
        root["outputs"]["campaign_retention"] = {"mode": retention}
    root["analysis"] = {
        "enabled": True, "study_type": "monte_carlo",
        "monte_carlo": {"iterations": 9, "base_seed": 2500, "variations": [
            {"parameter_path": "objects.target.flight_software.task_period_s",
             "mode": "choice", "options": [0.1, 1, 10]},
        ]},
    }
    cfg = scenario_config_from_dict(root)
    cases = prepare_monte_carlo_runs(cfg=cfg, root=root, outdir=tmp_path / "unwritten")
    drawn = []
    for case in cases:
        data = case["config_dict"]
        data.pop("analysis")
        data["outputs"].pop("campaign_retention", None)
        drawn.append(estimate_output_mb(scenario_config_from_dict(data)))
    assert min(drawn) < max(drawn)
    resource_host(disk=sum(drawn) - 1)
    estimate = estimate_resource_requirements(cfg)
    assert estimate.estimated_output_mb == estimate_output_mb(cfg) == max(drawn) * 9
    assert estimate.action == "refuse"
    assert cfg.objects["target"].flight_software.task_period_s == 10
    assert not (tmp_path / "unwritten").exists()


def test_campaign_forecast_counts_independent_sensor_and_task_clocks(tmp_path, resource_host):
    root = _single_target_config(tmp_path / "unwritten", duration_s=600)
    root["simulator"]["dt_s"] = 10
    target = root["objects"]["target"]
    target["flight_software"] = {"stack": "fsw.passive", "task_period_s": 2}
    target["knowledge"] = {"refresh_rate_s": 2}
    root["outputs"]["review"] = {"enabled": True}
    root["analysis"] = {
        "enabled": True, "study_type": "sensitivity",
        "sensitivity": {"parameters": [{"parameter_path": "target.knowledge.refresh_rate_s", "values": [2, 3]}]},
    }
    sweep = estimate_resource_requirements(scenario_config_from_dict(root))
    root.pop("analysis")
    target["knowledge"]["refresh_rate_s"] = 3
    slower = estimate_resource_requirements(scenario_config_from_dict(root))
    # The slower 3 s clock overlaps fewer 2 s task releases than the faster
    # one. Assuming the clocks always coincide would underestimate the sweep.
    assert sweep.estimated_review_mb >= slower.estimated_review_mb * 2


def test_campaign_forecast_combines_grid_clock_bounds_and_preserves_baseline(tmp_path, resource_host):
    root = _single_target_config(tmp_path / "unwritten", duration_s=600)
    root["simulator"]["dt_s"] = 10
    root["outputs"]["review"] = {"enabled": True}
    base = estimate_resource_requirements(scenario_config_from_dict(root))
    root["analysis"] = {
        "enabled": True, "study_type": "sensitivity", "baseline": {"mode": "run"},
        "sensitivity": {"method": "two_parameter_grid", "parameters": [
            {"parameter_path": "simulator.duration_s", "values": [600, 3600]},
            {"parameter_path": "simulator.dt_s", "values": [10, 0.5]},
        ]},
    }
    grid = estimate_resource_requirements(scenario_config_from_dict(root))
    root.pop("analysis")
    root["simulator"].update(duration_s=3600, dt_s=0.5)
    largest = estimate_resource_requirements(scenario_config_from_dict(root))
    assert grid.estimated_output_mb == largest.estimated_output_mb * 4 + base.estimated_output_mb
    assert grid.estimated_history_mb_per_run == largest.estimated_history_mb_per_run
    assert grid.steps_per_run == largest.steps_per_run


def test_campaign_forecast_covers_larger_log_packets_at_coarser_steps(tmp_path, resource_host):
    root = _single_target_config(tmp_path / "unwritten", duration_s=600)
    root["simulator"]["dt_s"] = 10
    root["outputs"]["stats"]["save_full_log"] = True
    root["outputs"]["review"] = {"enabled": True}
    sparse = estimate_resource_requirements(scenario_config_from_dict(root))
    root["analysis"] = {
        "enabled": True, "study_type": "sensitivity",
        "sensitivity": {"parameters": [{"parameter_path": "simulator.dt_s", "values": [1, 10]}]},
    }
    sweep = estimate_resource_requirements(scenario_config_from_dict(root))
    assert sweep.estimated_output_mb >= 2 * sparse.estimated_output_mb
    assert sweep.estimated_review_mb >= 2 * sparse.estimated_review_mb


@pytest.mark.parametrize("field", ["flight_software", "knowledge"])
def test_history_limit_counts_retained_periodic_packets_even_without_logs(tmp_path, resource_host, field):
    data = _single_target_config(tmp_path / "unused", duration_s=1)
    data["outputs"]["review"] = {"enabled": False}
    data["outputs"]["resource_limits"] = {"max_history_memory_mb": 1}
    obj = data["objects"]["target"]
    obj["flight_software"] = {"stack": "fsw.passive", "task_period_s": 1}
    slow = estimate_resource_requirements(scenario_config_from_dict(data))
    if field == "flight_software":
        obj[field]["task_period_s"] = 0.001
    else:
        obj[field] = {"refresh_rate_s": 0.001}
    cfg = scenario_config_from_dict(data)
    fast = estimate_resource_requirements(cfg)
    assert slow.action == "proceed"
    # The ordinary endpoint releases also have retained packet records.
    assert slow.estimated_history_mb_per_run * 1024**2 >= 2 * 6000
    assert fast.estimated_output_mb == slow.estimated_output_mb
    assert fast.estimated_history_mb_per_run > 5
    assert fast.action == "refuse"
    with pytest.raises(SimulationMemoryBudgetError):
        create_single_run_engine(cfg)
    assert not (tmp_path / "unused").exists()


def test_campaign_history_covers_resource_remainders_at_interior_timestep(tmp_path, resource_host):
    root = _single_target_config(tmp_path / "unused", duration_s=1010)
    obj = root["objects"]["target"]
    obj["flight_software"] = {"stack": "fsw.passive", "task_period_s": 10}
    obj["specs"]["thermal"] = {
        "enabled": True, "max_step_s": 1,
        "network": {
            "nodes": [{"id": n, "initial_temperature_k": 300, "heat_capacity_j_k": 100} for n in ("a", "b")],
            "links": [{"from": "a", "to": "b", "conductance_w_k": 10}],
        },
    }
    root["outputs"]["resource_limits"] = {"max_history_memory_mb": 12}
    root["outputs"]["stats"]["save_history_npz"] = True
    root["outputs"]["review"] = {"enabled": True}
    root["simulator"]["dt_s"] = 1.01
    expensive = estimate_resource_requirements(scenario_config_from_dict(root))
    root["simulator"]["dt_s"] = 1
    root["analysis"] = {
        "enabled": True, "study_type": "monte_carlo",
        "monte_carlo": {"iterations": 2, "variations": [
            {"parameter_path": "simulator.dt_s", "mode": "choice",
             "options": [1, 1.01, 2], "weights": [0, 1, 0]},
        ]},
    }
    sweep = estimate_resource_requirements(scenario_config_from_dict(root))
    assert expensive.action == sweep.action == "refuse"
    assert sweep.estimated_history_mb_per_run >= expensive.estimated_history_mb_per_run
    assert sweep.estimated_output_mb >= 2 * expensive.estimated_output_mb


@pytest.mark.parametrize(("field", "values", "expected"), [
    ("flight_software.task_period_s", [None, 10], 1),
    ("flight_software", [{"stack": "fsw.passive", "task_period_s": t} for t in (0.1, 10)], 0.1),
    ("knowledge", [{"refresh_rate_s": 0.1}, {}], 0.1),
])
def test_campaign_clock_replacement_covers_defaults_and_sections(tmp_path, resource_host, field, values, expected):
    root = _single_target_config(tmp_path / "unused", duration_s=600)
    root["simulator"]["dt_s"] = 10
    root["outputs"]["review"] = {"enabled": True}
    target = root["objects"]["target"]
    target["flight_software"] = {"stack": "fsw.passive", "task_period_s": expected}
    fast = estimate_resource_requirements(scenario_config_from_dict(root))
    target["flight_software"]["task_period_s"] = 10
    root["analysis"] = {
        "enabled": True, "study_type": "sensitivity",
        "sensitivity": {"parameters": [{"parameter_path": "target." + field, "values": values}]},
    }
    forecast = estimate_resource_requirements(scenario_config_from_dict(root))
    assert forecast.estimated_output_mb >= 2 * fast.estimated_output_mb
    assert forecast.estimated_history_mb_per_run >= fast.estimated_history_mb_per_run


def test_normal_campaign_ignores_unused_bounds_and_covers_constant_draw(tmp_path, resource_host):
    root = _single_target_config(tmp_path / "unused", duration_s=600)
    root["simulator"]["dt_s"] = 10
    root["outputs"]["review"] = {"enabled": True}
    target = root["objects"]["target"]
    target["flight_software"] = {"stack": "fsw.passive", "task_period_s": 0.1}
    fast = estimate_resource_requirements(scenario_config_from_dict(root))
    target["flight_software"]["task_period_s"] = 10
    variation = {"parameter_path": "objects.target.flight_software.task_period_s",
                 "mode": "normal", "mean": 0.1, "std": 0, "low": 9, "high": 10}
    root["analysis"] = {
        "enabled": True, "study_type": "monte_carlo",
        "monte_carlo": {"iterations": 2, "variations": [variation]},
    }
    sweep = estimate_resource_requirements(scenario_config_from_dict(root))
    assert sweep.estimated_output_mb == 2 * fast.estimated_output_mb
    assert sweep.estimated_history_mb_per_run >= fast.estimated_history_mb_per_run
    variation["std"] = 0.001
    sampled = estimate_resource_requirements(scenario_config_from_dict(root))
    assert any("no positive finite bound" in text.lower() for text in sampled.forecast_notes)
    assert sampled.estimated_output_mb >= sweep.estimated_output_mb


@pytest.mark.parametrize(("scenario", "scheduled"), [
    ("game_mode_basic", 24_001 + 1_201),  # 50 ms attitude clock and 1 s RPO target
    ("game_training_rpo_bonus_cislunar_rendezvous", 25_921),  # 10 s orbit clock, passive trajectory
])
def test_pilot_packet_forecast_uses_the_same_clock_as_the_active_stack(tmp_path, scenario, scheduled):
    from sim.config import load_simulation_yaml
    from sim.resource_forecast import flight_software_releases

    source = Path(__file__).resolve().parents[1] / "game" / "configs" / f"{scenario}.yaml"
    cfg = load_simulation_yaml(source)
    assert flight_software_releases(cfg, 0, {}) == scheduled
    estimate = estimate_history_memory_from_config(cfg)
    assert scheduled * 6_000 < estimate.estimated_peak_bytes < estimate.limit_bytes
    data = cfg.to_dict()
    data["outputs"]["output_dir"] = str(tmp_path / "runtime")
    runtime = create_single_run_engine(scenario_config_from_dict(data))
    count = 0
    for agent in runtime.agents.values():
        stack = agent.flight_software_runtime
        if stack is not None:
            assert stack.task_period_ns == stack.sensor_period_ns
            count += 1 + round(cfg.simulator.duration_s * 1e9) // stack.task_period_ns
    assert count == scheduled
