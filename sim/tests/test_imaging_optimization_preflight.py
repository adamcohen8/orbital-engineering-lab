from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim.imaging.optimization_preflight import OptimizationPreflightError, validate_controls

ROOT = Path(__file__).resolve().parents[2]
IMAGING_EXAMPLES = ROOT / "examples" / "imaging"


def _read(name: str) -> tuple[dict, Path]:
    path = IMAGING_EXAMPLES / name
    return json.loads(path.read_text(encoding="utf-8")), path.parent


def test_checked_in_generated_and_fixed_examples_pass_without_execution(tmp_path: Path) -> None:
    generated, base = _read("constellation_generated_onp.json")
    fixed, _ = _read("constellation_fixed_catalog.json")
    generated_result = validate_controls(generated, base)
    # Reproduce the directory layout created by the preceding example commands.
    fixed_base = tmp_path / "examples" / "imaging"
    fixed_base.mkdir(parents=True)
    products = tmp_path / "outputs" / "examples" / "coastal_three_mode_quality_readme_v2"
    for mode in ("stripmap", "spotlight"):
        (products / mode).mkdir(parents=True)
    fixed_result = validate_controls(fixed, fixed_base)
    assert generated_result["scenario"]["duration_s"] == 7200.0
    assert generated_result["imaging_request"]["payload"]["mode"] == "stripmap"
    assert fixed_result["scenario"] is None


def test_unknown_nested_controls_are_rejected() -> None:
    problem, base = _read("constellation_generated_onp.json")
    problem["search"]["max_evalutions"] = 2
    with pytest.raises(OptimizationPreflightError, match="Unknown search field"):
        validate_controls(problem, base)


def test_generated_search_is_bounded_before_candidate_expansion() -> None:
    problem, base = _read("constellation_generated_onp.json")
    problem["search"]["max_generated_candidates"] = 100_001
    with pytest.raises(OptimizationPreflightError, match="max_generated_candidates"):
        validate_controls(problem, base)


def test_quality_window_must_cover_service_window() -> None:
    problem, base = _read("constellation_generated_onp.json")
    quality_path = IMAGING_EXAMPLES / str(problem["quality_request"])
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    quality["end_s"] = 100.0
    problem["quality_request"] = quality
    with pytest.raises(OptimizationPreflightError, match="shorter than service"):
        validate_controls(problem, base)


def test_quality_bounds_keep_native_one_sided_and_mixed_time_semantics() -> None:
    problem, base = _read("constellation_generated_onp.json")
    quality_path = IMAGING_EXAMPLES / str(problem["quality_request"])
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    quality.pop("end_s")
    quality["end_utc"] = "2026-01-01T02:00:00Z"
    problem["quality_request"] = quality
    # quality_api resolves omitted bounds against the parent source and permits
    # a UTC bound for one side alongside an elapsed bound for the other.
    validate_controls(problem, base)


def test_bad_template_and_bad_propagation_control_fail_without_running() -> None:
    problem, base = _read("constellation_generated_onp.json")
    problem["propagation"]["unknown_force_model"] = "j2"
    with pytest.raises(OptimizationPreflightError, match="Unknown propagation field"):
        validate_controls(problem, base)

    problem, base = _read("constellation_generated_onp.json")
    problem["scenario_template"] = "missing-scenario.yaml"
    with pytest.raises(OptimizationPreflightError, match="does not exist"):
        validate_controls(problem, base)


def test_propagation_template_object_selector_is_part_of_the_validated_contract() -> None:
    problem, base = _read("constellation_generated_onp.json")
    problem["propagation"]["template_object_id"] = "coastal_imager"
    result = validate_controls(problem, base)
    assert result["propagation"]["template_object_id"] == "coastal_imager"

    for invalid in ("   ", "absent-satellite"):
        problem["propagation"]["template_object_id"] = invalid
        with pytest.raises(OptimizationPreflightError, match="template_object_id"):
            validate_controls(problem, base)


def test_product_paths_are_trusted_and_must_exist(tmp_path: Path) -> None:
    problem, _ = _read("constellation_fixed_catalog.json")
    product = tmp_path / "quality"
    product.mkdir()
    problem["members"] = {"one": str(product)}
    problem["design_space"]["subset_sizes"] = [1]
    validate_controls(problem, tmp_path)
    problem["members"]["one"] = "missing-quality"
    with pytest.raises(OptimizationPreflightError, match="does not exist"):
        validate_controls(problem, tmp_path)


def _fixed_descriptor_problem(members: list[dict]) -> tuple[dict, Path]:
    problem, base = _read("constellation_fixed_catalog.json")
    problem.pop("members", None)
    problem["design_space"] = {"members": members, "subset_sizes": [1]}
    return problem, base


def test_fixed_sequence_descriptors_use_the_same_orbit_validation_boundary() -> None:
    problem, base = _fixed_descriptor_problem(
        [{"member_id": "one", "initial_state": {
            "position_eci_km": [7000.0, 0.0, 0.0],
            "velocity_eci_km_s": [0.0, 7.5, 0.0],
        }}]
    )
    validate_controls(problem, base)

    problem["design_space"]["members"][0]["initial_state"].pop("velocity_eci_km_s")
    with pytest.raises(OptimizationPreflightError, match="both position_eci_km and velocity_eci_km_s"):
        validate_controls(problem, base)


def test_fixed_member_cannot_mix_orbit_sources() -> None:
    problem, base = _fixed_descriptor_problem(
        [{"member_id": "one", "position_eci_km": [7000.0, 0.0, 0.0],
          "velocity_eci_km_s": [0.0, 7.5, 0.0], "tle": ["bad", "bad"]}]
    )
    with pytest.raises(OptimizationPreflightError, match="exactly one orbital source"):
        validate_controls(problem, base)


@pytest.mark.parametrize("mode", ["onp", "ogp"])
def test_template_epoch_reaches_generated_orbit_when_no_override(tmp_path: Path, mode: str) -> None:
    from sim.imaging.constellation_optimization import validate
    from sim.imaging.optimization_design import expand_designs, preparation_config

    problem, base = _read("constellation_generated_onp.json")
    for name in ("scenario_template", "imaging_request", "quality_request"):
        problem[name] = str(base / problem[name])
    problem["propagation"] = {"mode": mode}
    source = tmp_path / "design.json"
    source.write_text(json.dumps(problem), encoding="utf-8")
    normalized = validate(source)
    candidates = expand_designs(normalized)["candidates"]
    group = preparation_config(normalized, candidates)["groups"][0]
    assert group["epoch_jd_utc"] == 2461041.5
    if mode == "ogp":
        assert group["members"][0]["ogp_mean_elements"]["epoch_jd_utc"] == 2461041.5


def test_service_window_checks_explicit_duration_before_template_duration() -> None:
    problem, base = _read("constellation_generated_onp.json")
    problem["propagation"]["duration_s"] = 900.0
    with pytest.raises(OptimizationPreflightError, match="shorter than service"):
        validate_controls(problem, base)
