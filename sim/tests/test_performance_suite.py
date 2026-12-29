from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml

import sim.performance.suite as performance_suite
from sim.performance import load_performance_manifest, physics_payload_hash, run_performance_suite
from sim.performance.suite import (
    _deterministic_payload,
    _effective_scenario_config,
    _reset_scenario_measurement_caches,
    _scenario_work_counts,
    _simulated_duration_s,
    main,
)


def test_full_path_manifest_covers_distinct_runtime_families() -> None:
    manifest = load_performance_manifest()
    names = {case.name for case in manifest.cases}

    assert {"smoke", "standard", "full"} <= set(manifest.profile_defaults)
    assert {
        "zonal_rk4_accelerated",
        "sensing_relative_ekf",
        "modern_actuator_stack",
            "cr3bp_earth_moon",
            "ogp_sgp4",
            "ogp_sdp4",
            "rocket_ascent",
        "reentry_diagnostics",
        "artifact_output_pipeline",
    } <= names
    if "attitude_reference_oel" in names:
        assert {
            "attitude_reference_oel",
            "attitude_reference_basilisk",
            "full_satellite_serial",
            "full_satellite_parallel",
            "adaptive_high_fidelity",
            "monte_carlo_orchestration",
        } <= names


def test_performance_suite_rejects_nonmatching_filters_without_writing_output(tmp_path: Path) -> None:
    output = tmp_path / "benchmark"
    manifest = load_performance_manifest()
    case = manifest.cases[0]
    other_category = next(item.category for item in manifest.cases if item.category != case.category)

    with pytest.raises(ValueError, match="Unknown performance cases"):
        run_performance_suite(case_names={"missing_case"}, output_dir=output)
    with pytest.raises(ValueError, match="Unknown performance categories"):
        run_performance_suite(categories={"missing_category"}, output_dir=output)
    with pytest.raises(ValueError, match="No performance cases match"):
        run_performance_suite(case_names={case.name}, categories={other_category}, output_dir=output)

    assert not output.exists()


def test_performance_cli_returns_nonzero_for_unknown_category(tmp_path: Path, capsys) -> None:
    output = tmp_path / "benchmark"

    with pytest.raises(SystemExit) as error:
        main(["--category", "missing_category", "--output-dir", str(output)])

    assert error.value.code == 2
    assert "Unknown performance categories: missing_category" in capsys.readouterr().err
    assert not output.exists()


def test_performance_suite_preserves_explicitly_skipped_cases(tmp_path: Path) -> None:
    source = tmp_path / "performance.yaml"
    source.write_text(
        yaml.safe_dump(
            {
                "default_profile": "smoke",
                "profiles": {"smoke": {}},
                "cases": [{"name": "external_reference", "external": True}],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "benchmark"

    with pytest.raises(ValueError, match="Unknown performance profile"):
        run_performance_suite(source, profile="missing_profile", output_dir=output)
    assert not output.exists()

    report = run_performance_suite(source, case_names={"external_reference"}, output_dir=output)

    assert report["cases_skipped"] == 1
    assert report["cases"][0]["status"] == "skipped"


def test_cr3bp_performance_case_is_explicitly_trajectory_only() -> None:
    manifest = load_performance_manifest()
    case = next(case for case in manifest.cases if case.name == "cr3bp_earth_moon")
    config_path = Path(__file__).resolve().parents[2] / str(case.config_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    vehicle = raw["objects"]["vehicle"]

    assert vehicle["runtime_profile"] == "trajectory_only"
    assert "flight_software" not in vehicle
    assert "trajectory_only" in case.tags


def test_onp_propagation_performance_fixtures_are_trajectory_only() -> None:
    root = Path(__file__).resolve().parents[2]
    fixture_paths = tuple(
        root / relative_path
        for relative_path in (
        "configs/performance/zonal_rk4.yaml",
        "configs/performance/adaptive_high_fidelity.yaml",
        "configs/performance/drag_model_single_satellite.yaml",
        )
    )
    assert fixture_paths[0].is_file()
    for fixture_path in fixture_paths:
        if not fixture_path.is_file():
            continue
        raw = yaml.safe_load(fixture_path.read_text(encoding="utf-8"))
        satellite = raw["objects"]["satellite"]
        assert satellite["runtime_profile"] == "trajectory_only"
        assert "flight_software" not in satellite


def test_ogp_performance_cases_override_compatibility_fsw_with_trajectory_only(tmp_path: Path) -> None:
    manifest = load_performance_manifest()
    cases = {case.name: case for case in manifest.cases}

    for case_name, object_id in (("ogp_sgp4", "iss"), ("ogp_sdp4", "synthetic_geo")):
        case = cases[case_name]
        profile = dict(manifest.profile_defaults["smoke"])
        profile.update(case.profiles["smoke"])
        cfg, effective = _effective_scenario_config(
            case,
            profile,
            output_dir=tmp_path / case_name,
        )
        object_config = effective["objects"][object_id]
        runtime_object = cfg.scenario.objects[object_id]

        assert object_config["runtime_profile"] == "trajectory_only"
        assert object_config["flight_software"] is None
        assert runtime_object.runtime_profile == "trajectory_only"
        assert runtime_object.flight_software is None
        assert "trajectory_only" in case.tags
        assert case.checks[f"summary.object_runtime_profiles.{object_id}"] == {"equals": "trajectory_only"}


def test_performance_case_config_falls_back_to_installed_resource(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = next(case for case in load_performance_manifest().cases if case.name == "zonal_rk4_accelerated")
    packaged = tmp_path / "share" / "oel" / "configs" / "performance" / "zonal_rk4.yaml"
    packaged.parent.mkdir(parents=True)
    packaged.write_text("scenario_name: packaged_fixture\n", encoding="utf-8")
    checkout = tmp_path / "checkout"

    monkeypatch.setattr(performance_suite, "REPO_ROOT", checkout)

    def resolve_resource(*parts: str) -> Path:
        assert parts == ("configs", "performance", "zonal_rk4.yaml")
        return packaged

    from sim.installation import resources

    monkeypatch.setattr(resources, "resource_path", resolve_resource)
    assert performance_suite._case_config_path(case) == packaged


def test_drag_model_cases_share_one_two_body_fixture() -> None:
    manifest = load_performance_manifest()
    expected_models = {
        "exponential",
        "ussa1976",
        "msis86",
        "nrlmsise00",
        "jacchia70",
        "jb2006",
        "jb2008",
        "harris_priester",
    }
    cases = {case.name: case for case in manifest.cases if case.category == "atmosphere"}

    if manifest.suite_name == "oel_public_core":
        assert cases == {}
        return

    assert set(cases) == {f"drag_{model}" for model in expected_models}
    assert {case.config_path for case in cases.values()} == {
        "configs/performance/drag_model_single_satellite.yaml"
    }
    assert {
        str(case.base_overrides["simulator.environment.atmosphere_model"])
        for case in cases.values()
    } == expected_models
    assert {case.profiles["standard"]["duration_s"] for case in cases.values()} == {1200.0}


def test_drag_measurements_clear_only_trajectory_epoch_caches() -> None:
    manifest = load_performance_manifest()
    cases = {case.name: case for case in manifest.cases}

    if manifest.suite_name == "oel_public_core":
        assert not any(name.startswith("drag_") for name in cases)
        return

    with patch("sim.dynamics.orbit.jacchia70_backend.clear_trajectory_epoch_caches") as clear_jacchia:
        policy = _reset_scenario_measurement_caches(cases["drag_jacchia70"])
    assert policy == "cold_trajectory_epoch_cache"
    clear_jacchia.assert_called_once_with()

    with patch("sim.dynamics.orbit.harris_priester_backend.clear_trajectory_epoch_caches") as clear_harris:
        policy = _reset_scenario_measurement_caches(cases["drag_harris_priester"])
    assert policy == "cold_trajectory_epoch_cache"
    clear_harris.assert_called_once_with()

    assert _reset_scenario_measurement_caches(cases["zonal_rk4_accelerated"]) == "warm_process_state"


def test_drag_cache_reset_covers_loaded_epoch_data_despite_profile_overrides() -> None:
    from sim.dynamics.orbit import atmosphere

    base = load_performance_manifest().cases[0]
    model = "simulator.environment.atmosphere_model"
    case = replace(
        base, category="atmosphere", base_overrides={model: "msis86"},
        profiles={"smoke": {"overrides": {model: "harris_priester"}}},
    )
    terms = atmosphere._local_solar_time_epoch_terms
    terms(2451545.0, None, 0.0, 32.0, 64.184, 0.0, 0.0)
    assert terms.cache_info().currsize > 0
    with patch("sim.dynamics.orbit.harris_priester_backend.clear_trajectory_epoch_caches") as clear_harris:
        assert _reset_scenario_measurement_caches(case) == "cold_trajectory_epoch_cache"
    assert terms.cache_info().currsize == 0
    clear_harris.assert_called_once_with()


def test_physics_hash_ignores_timing_and_output_provenance() -> None:
    first = {
        "truth": {"satellite": [1.0, 2.0, 3.0]},
        "summary": {
            "runtime_profile": {"total_step_wall_s": 1.0},
            "output_dir": "/tmp/run-a",
            "plot_outputs": {"trajectory": "/tmp/run-a/trajectory.png"},
        },
        "reproducibility": {"generated_utc": "first", "config_sha256": "path-sensitive-a"},
    }
    second = {
        "truth": {"satellite": [1.0, 2.0, 3.0]},
        "summary": {
            "runtime_profile": {"total_step_wall_s": 99.0},
            "output_dir": "/tmp/run-b",
            "plot_outputs": {"trajectory": "/tmp/run-b/trajectory.png"},
        },
        "reproducibility": {"generated_utc": "second", "config_sha256": "path-sensitive-b"},
    }

    assert physics_payload_hash(first) == physics_payload_hash(second)
    second["truth"]["satellite"][2] = 4.0
    assert physics_payload_hash(first) != physics_payload_hash(second)


def test_streaming_physics_hash_matches_legacy_canonical_encoding() -> None:
    payload = {
        "z": np.array([[1.0, float("nan")], [float("inf"), -2.5]]),
        "a": (Path("relative/output.txt"), np.int64(4), {"keep": True, "elapsed_ms": 99.0}),
        2: "numeric-key",
        "scalars": [None, False, -0.0, float("-inf"), 10**90, 1e-300, 1e300, "é☄\"\\\n"],
        "numpy_scalar": np.float32(0.1),
        "zero_dimensional": np.array(1.25),
        "colliding_keys": {1: "first", "1": "last"},
        "runtime_profile": {"ignored": "timing"},
    }
    legacy_json = json.dumps(
        _deterministic_payload(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=True,
    ).encode("utf-8")

    assert physics_payload_hash(payload) == hashlib.sha256(legacy_json).hexdigest()


def test_physics_hash_encoder_reuse_is_independent_across_threads() -> None:
    payloads = [
        {"sample": index, "values": [index / 7.0, -0.0, None, "é"], "elapsed_ms": index}
        for index in range(64)
    ]
    expected = [
        hashlib.sha256(
            json.dumps(
                _deterministic_payload(payload),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=True,
            ).encode("utf-8")
        ).hexdigest()
        for payload in payloads
    ]
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(physics_payload_hash, payloads * 3)) == expected * 3


def test_campaign_work_is_aggregated_across_runs() -> None:
    def run_payload(duration_s: float) -> dict:
        return {
            "summary": {
                "duration_s": duration_s,
                "runtime_profile": {
                    "completed_steps": 2,
                    "stage_totals": {"object_step": {"count": 4}},
                    "object_totals": {
                        "satellite": {
                            "stages": {
                                "dynamics_step": {"count": 2},
                                "estimator_update": {"count": 2},
                                "decision": {"count": 2},
                            }
                        }
                    },
                },
            }
        }

    payload = {"runs": [run_payload(10.0), run_payload(20.0)]}

    assert _simulated_duration_s(payload, 1.0) == 30.0
    assert _scenario_work_counts(payload) == {
        "outer_steps": 4,
        "object_steps": 8,
        "dynamics_steps": 4,
        "estimator_updates": 4,
        "decisions": 4,
        "general_propagation_steps": 0,
    }


def test_smoke_case_repeats_with_exact_physics_parity(tmp_path) -> None:
    payload = run_performance_suite(
        profile="smoke",
        case_names={"zonal_rk4_accelerated"},
        warmups=0,
        repeats=2,
        output_dir=tmp_path / "benchmark",
    )

    assert payload["cases_failed"] == 0
    case = payload["cases"][0]
    assert case["status"] == "passed"
    assert case["deterministic_parity"] is True
    assert len(set(case["physics_hashes"])) == 1
    assert case["coverage_passed"] is True
    assert case["measurement_cache_policy"] == "warm_process_state"
    assert case["end_to_end_elapsed_s"] == case["elapsed_s"]
    assert case["median_end_to_end_elapsed_s"] == case["median_elapsed_s"]
    assert len(case["propagation_elapsed_s"]) == 2
    assert (tmp_path / "benchmark" / "benchmark_results.json").is_file()
    assert (tmp_path / "benchmark" / "benchmark_report.md").is_file()


def test_ogp_case_reports_propagation_separately_from_end_to_end(tmp_path: Path) -> None:
    payload = run_performance_suite(
        profile="smoke",
        case_names={"ogp_sdp4"},
        warmups=0,
        repeats=1,
        output_dir=tmp_path / "ogp_benchmark",
    )

    case = payload["cases"][0]
    assert case["work_counts"]["general_propagation_steps"] > 0
    assert case["median_propagation_elapsed_s"] > 0.0
    assert case["median_end_to_end_elapsed_s"] > case["median_propagation_elapsed_s"]
    assert case["general_propagation_steps_per_propagation_second"] > 0.0
    report = (tmp_path / "ogp_benchmark" / "benchmark_report.md").read_text(encoding="utf-8")
    assert "| Dynamics steps/s | Propagation steps/s | Parity |" in report
    expected_rate = f"{case['general_propagation_steps_per_propagation_second']:.1f}"
    ogp_row = next(line for line in report.splitlines() if line.startswith("| ogp_sdp4 |"))
    assert ogp_row == (
        f"| ogp_sdp4 | {case['category']} | passed | {case['median_elapsed_s']:.6f} | "
        f"{case['median_propagation_elapsed_s']:.6f} | "
        f"{case['simulated_seconds_per_wall_second']:.1f}x | 0.0 | {expected_rate} | pass | pass |"
    )


@pytest.mark.parametrize(
    "value, rule, expected",
    [
        (float("nan"), {"truthy": True}, False),
        (1, {"equals": True}, False),
        (True, {"min": 1}, False),
        (True, {"truthy": "false"}, False),
        ("a", {"one_of": "abc"}, False),
        (1, {"truthy": True}, True),
        (np.bool_(True), {"equals": True}, True),
        ("1.25", {"min": "1", "max": 2}, True),
        (False, {"truthy": "false"}, True),
        ("a", {"one_of": ["a", "b"]}, True),
        ("001", {"equals": "1"}, False),
        (1, {"max": True}, False),
        (np.bool_(False), {"one_of": [0]}, False),
        (np.array([True]), {"equals": 1}, False),
        (0, {"truthy": "no"}, False),
        ({"x": [True]}, {"equals": {"x": [1]}}, False),
        ({"x": [np.inf]}, {"truthy": True}, False),
        ("ok", {"one_of": ["ok", {"x": ["NaN"]}]}, False),
        (np.array([np.nan]), {"truthy": True}, False),
    ],
)
def test_performance_check_operands(value, rule, expected):
    (row,) = performance_suite._evaluate_checks({"metric": value}, {"metric": rule})
    assert row["passed"] is expected


def test_performance_length_and_path_checks(tmp_path):
    path = tmp_path / "output.md"
    path.touch()
    rows = performance_suite._evaluate_checks(
        {"history": np.array([1, 2]), "path": str(path)},
        {"history": {"min_length": 2}, "path": {"path_exists": True}},
    )
    assert all(row["passed"] for row in rows)
    assert rows[0]["actual"] == 2


def test_performance_checks_retain_first_failed_repeat():
    case = replace(load_performance_manifest().cases[0], checks={"ok": {"truthy": True}})
    checks = []
    for value in [True, np.nan, False, True]:
        checks = performance_suite._check_repeat({"ok": value}, case, checks)
    assert not checks[0]["passed"]
    assert "Nonfinite" in checks[0]["error"]
