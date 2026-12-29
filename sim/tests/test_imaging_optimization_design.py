from __future__ import annotations

import copy

import pytest

from sim.dynamics.orbit.ogp import ogp_propagate_teme
from sim.dynamics.orbit.tle import ogp_mean_elements_from_mapping, parse_tle_lines, tle_to_rv_eci_ogp
from sim.imaging.optimization_design import (
    DESIGN_SPACE_SCHEMA,
    ImagingDesignSpaceError,
    expand_designs,
    preparation_config,
)

ISS_LINE1 = "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003"
ISS_LINE2 = "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004"


def _generated_problem(**overrides):
    problem = {
        "analysis_id": "design-test",
        "propagation": {"mode": "onp", "initial_jd_utc": 2451545.0, "model": "two_body"},
        "design_space": {
            "patterns": ["walker_delta", "walker_star", "shell"],
            "satellite_counts": [2, 4],
            "plane_counts": [1, 2],
            "phasing_values": [0, 1],
            "altitude_km_values": [550.0],
            "inclination_deg_values": [53.0],
            "raan_start_deg_values": [0.0],
            "initial_phase_deg_values": [0.0],
            "shell_raan_span_deg_values": [180.0],
        },
        "search": {"method": "exhaustive", "max_evaluations": 100, "max_generated_candidates": 1000, "seed": 29},
        "cost_model": {"fixed_cost": 1.0, "satellite_unit_cost": 2.0},
    }
    problem.update(overrides)
    return problem


def test_generated_grid_is_deterministic_and_members_are_design_scoped():
    first = expand_designs(_generated_problem())
    second = expand_designs(_generated_problem())

    assert first["schema_version"] == DESIGN_SPACE_SCHEMA
    assert first["search"]["generated_candidate_count"] == second["search"]["generated_candidate_count"]
    assert [item["design_id"] for item in first["candidates"]] == [item["design_id"] for item in second["candidates"]]
    for candidate in first["candidates"]:
        assert len(candidate["members"]) == candidate["member_count"]
        assert len({item["member_id"] for item in candidate["members"]}) == candidate["member_count"]
        assert all(item["member_id"].startswith("orbit-") for item in candidate["members"])
        assert candidate["proof"]["complete_over_declared_grid"] is True
        assert candidate["propagation_inputs"]["mode"] == "onp"
        assert all(item["orbit_identity_sha256"] for item in candidate["members"])


def test_orbit_identity_binds_epoch_even_when_design_geometry_is_unchanged():
    first = expand_designs(_generated_problem(propagation={"mode": "onp", "initial_jd_utc": 2451545.0}))
    second = expand_designs(_generated_problem(propagation={"mode": "onp", "initial_jd_utc": 2451546.0}))
    assert first["candidates"][0]["design_id"] == second["candidates"][0]["design_id"]
    assert first["candidates"][0]["members"][0]["orbit_identity_sha256"] != second["candidates"][0]["members"][0]["orbit_identity_sha256"]


def test_physically_identical_generated_orbits_reuse_ids_across_candidates():
    problem = _generated_problem()
    problem["design_space"]["satellite_counts"] = [1, 2]
    problem["design_space"]["plane_counts"] = [1]
    packet = expand_designs(problem)
    one = next(item for item in packet["candidates"] if item["member_count"] == 1)
    two = next(item for item in packet["candidates"] if item["member_count"] == 2)
    assert one["member_ids"][0] in two["member_ids"]
    shared = next(item for item in two["members"] if item["member_id"] == one["member_ids"][0])
    assert one["members"][0]["orbit_identity_sha256"] == shared["orbit_identity_sha256"]


def test_common_one_member_orbit_reuses_id_across_walker_and_shell_labels():
    problem = _generated_problem()
    problem["design_space"].update({"satellite_counts": [1], "plane_counts": [1]})
    packet = expand_designs(problem)
    assert len(packet["candidates"]) == 3
    assert len({item["member_ids"][0] for item in packet["candidates"]}) == 1


def test_one_two_four_member_family_has_four_reusable_native_orbits():
    problem = _generated_problem()
    problem["design_space"].update({"patterns": ["walker_delta"], "satellite_counts": [1, 2, 4], "plane_counts": [1]})
    packet = expand_designs(problem)
    prepared = preparation_config(problem, packet["candidates"])
    assert len(prepared["groups"]) == 1
    rows = prepared["groups"][0]["members"]
    assert len(rows) == 4
    assert len({row["member_id"] for row in rows}) == 4
    assert {len(item["member_ids"]) for item in packet["candidates"]} == {1, 2, 4}


def test_physical_identity_preserves_nearby_native_inputs_and_normalizes_periodic_angles():
    problem = _generated_problem()
    problem["design_space"].update({
        "patterns": ["walker_delta"],
        "satellite_counts": [1],
        "plane_counts": [1],
        "altitude_km_values": [550.0, 550.0000000001],
        "raan_start_deg_values": [0.0, 360.0],
    })
    packet = expand_designs(problem)
    assert packet["search"]["generated_candidate_count"] == 2
    assert len({item["member_ids"][0] for item in packet["candidates"]}) == 2


def test_ogp_candidates_use_native_mean_element_payload_without_tle_text():
    problem = _generated_problem(propagation={"mode": "ogp", "initial_jd_utc": 2451545.0})
    packet = expand_designs(problem)
    member = packet["candidates"][0]["propagation_inputs"]["members"][0]

    elements = member["ogp_mean_elements"]
    assert elements["epoch_jd_utc"] == 2451545.0
    assert elements["mean_motion_rev_per_day"] > 0.0
    assert "line1" not in elements and "line2" not in elements
    native = ogp_mean_elements_from_mapping(elements)
    state = ogp_propagate_teme(native, 0.0, backend="python")
    assert state.error is None
    assert all(abs(value) < float("inf") for value in (*state.position_teme_km, *state.velocity_teme_km_s))
    assert elements["source"] == "declared_circular_design_mean_elements.v1"


def test_fixed_tle_is_validated_and_reaches_native_sgp4_at_its_mean_epoch():
    problem = {
        "members": {"iss": {"tle": {"line1": ISS_LINE1, "line2": ISS_LINE2, "require_checksum": True}}},
        "design_space": {"subset_sizes": [1]},
        "propagation": {"mode": "ogp", "initial_jd_utc": 2460310.5},
        "search": {"method": "exhaustive", "max_evaluations": 1, "max_generated_candidates": 1},
    }
    packet = expand_designs(problem)
    tle = packet["candidates"][0]["propagation_inputs"]["members"][0]["tle"]
    elements = parse_tle_lines(tle["line1"], tle["line2"], require_checksum=True)
    expected_position, expected_velocity = tle_to_rv_eci_ogp(elements, target_jd_utc=elements.epoch_jd_utc, numeric_backend="python")
    assert len(expected_position) == len(expected_velocity) == 3
    assert tle["line1"] == ISS_LINE1 and tle["line2"] == ISS_LINE2


def test_fixed_catalog_accepts_top_level_product_references_and_subsets():
    problem = {
        "members": {"alpha": "/tmp/alpha-quality", "bravo": "/tmp/bravo-quality", "charlie": "/tmp/charlie-quality"},
        "design_space": {"subset_sizes": [2]},
        "propagation": {"mode": "onp", "initial_jd_utc": 2451545.0},
        "search": {"method": "exhaustive", "max_evaluations": 3, "max_generated_candidates": 3},
    }
    packet = expand_designs(problem)
    assert packet["search"]["generated_candidate_count"] == 3
    assert packet["search"]["minimum_count_proven"] is False
    assert packet["search"]["minimum_count_status"] == "pending_scoring"
    assert packet["candidates"][0]["member_ids"] == ["alpha", "bravo"]
    assert packet["candidates"][0]["propagation_inputs"]["members"][0]["product"] == "/tmp/alpha-quality"


def test_seeded_sampling_is_repeatable_and_declares_unproven_minimum():
    problem = _generated_problem()
    problem["search"] = {"method": "seeded_sample", "seed": 17, "max_evaluations": 2, "max_generated_candidates": 1000}
    first = expand_designs(problem)
    second = expand_designs(copy.deepcopy(problem))
    assert [item["design_id"] for item in first["candidates"]] == [item["design_id"] for item in second["candidates"]]
    assert first["search"]["minimum_count_proven"] is False
    assert first["search"]["exhaustive_over_generated_space"] is False


def test_invalid_exhaustive_budget_is_rejected():
    problem = _generated_problem()
    problem["search"] = {"method": "exhaustive", "max_evaluations": 1, "max_generated_candidates": 1000}
    with pytest.raises(ImagingDesignSpaceError, match="max_evaluations"):
        expand_designs(problem)


def test_singleton_design_is_enumerated_for_minimum_count_proof():
    problem = _generated_problem()
    problem["design_space"] = {
        "patterns": ["walker_delta"],
        "satellite_counts": [1],
        "plane_counts": [1],
        "phasing_values": [0],
        "altitude_km_values": [550.0],
        "inclination_deg_values": [53.0],
        "raan_start_deg_values": [0.0],
        "initial_phase_deg_values": [0.0],
        "shell_raan_span_deg_values": [180.0],
    }
    packet = expand_designs(problem)
    assert packet["search"]["generated_by_count"] == {"1": 1}
    assert packet["candidates"][0]["member_count"] == 1
    assert packet["candidates"][0]["members"][0]["position_eci_km"]


def test_generated_design_space_rejects_combinations_without_a_valid_layout():
    problem = _generated_problem()
    problem["design_space"] = {
        "patterns": ["walker_delta"],
        "satellite_counts": [3],
        "plane_counts": [2],
        "phasing_values": [0],
        "altitude_km_values": [550.0],
        "inclination_deg_values": [53.0],
        "raan_start_deg_values": [0.0],
        "initial_phase_deg_values": [0.0],
    }
    with pytest.raises(ImagingDesignSpaceError, match="no valid candidates"):
        expand_designs(problem)


def test_generated_design_space_rejects_negative_walker_phasing():
    problem = _generated_problem()
    problem["design_space"].update({"patterns": ["walker_delta"], "satellite_counts": [2], "plane_counts": [2], "phasing_values": [-1]})
    with pytest.raises(ImagingDesignSpaceError, match="no valid candidates"):
        expand_designs(problem)


def test_preparation_config_groups_only_identical_backend_settings():
    problem = _generated_problem()
    problem["design_space"]["satellite_counts"] = [2]
    problem["design_space"]["patterns"] = ["walker_delta"]
    packet = expand_designs(problem)
    prepared = preparation_config(problem, packet["candidates"])
    assert prepared["schema_version"] == "oel.imaging_constellation_preparation.v1"
    assert len(prepared["groups"]) == 1
    assert prepared["groups"][0]["design_ids"] == sorted(item["design_id"] for item in packet["candidates"])


def test_preparation_config_carries_propagation_template_selector():
    problem = _generated_problem(
        propagation={
            "mode": "onp",
            "initial_jd_utc": 2451545.0,
            "model": "two_body",
            "template_object_id": "template-satellite",
        }
    )
    packet = expand_designs(problem)
    prepared = preparation_config(problem, packet["candidates"])
    assert prepared["groups"][0]["template_object_id"] == "template-satellite"


def test_preparation_config_deduplicates_shared_physical_members():
    problem = _generated_problem()
    problem["design_space"]["satellite_counts"] = [1, 2]
    problem["design_space"]["plane_counts"] = [1]
    packet = expand_designs(problem)
    prepared = preparation_config(problem, packet["candidates"])
    group = prepared["groups"][0]
    assert len(group["members"]) == 2
    assert len({row["member_id"] for row in group["members"]}) == 2
    assert len(group["design_ids"]) == len(packet["candidates"])


@pytest.mark.parametrize("nested", [False, True])
def test_coupled_preparation_keeps_candidate_groups_separate(nested):
    problem = _generated_problem()
    controls = problem["propagation"] if nested else problem
    controls["execution"] = {"coupled": True}
    problem["design_space"]["satellite_counts"] = [1, 2]
    problem["design_space"]["plane_counts"] = [1]
    packet = expand_designs(problem)
    prepared = preparation_config(problem, packet["candidates"])
    assert len(prepared["groups"]) == len(packet["candidates"])
    assert all(group["coupled"] and len(group["design_ids"]) == 1 for group in prepared["groups"])


def test_shared_member_id_with_changed_descriptor_is_rejected():
    problem = _generated_problem()
    packet = expand_designs(problem)
    first = copy.deepcopy(packet["candidates"][0])
    second = copy.deepcopy(packet["candidates"][0])
    second["design_id"] = "other"
    second["propagation_inputs"]["members"][0]["initial_state"]["position_eci_km"][0] += 1.0
    with pytest.raises(ImagingDesignSpaceError, match="incompatible propagation descriptors"):
        preparation_config(problem, [first, second])


def test_fixed_ogp_cannot_silently_circularize_or_erase_cartesian_phase():
    problem = {
        "members": {
            "a": {"position_eci_km": [6900.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.6, 0.0]},
            "b": {"position_eci_km": [-6900.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, -7.6, 0.0]},
        },
        "design_space": {"subset_sizes": [2]},
        "propagation": {"mode": "ogp"},
    }
    with pytest.raises(ImagingDesignSpaceError, match="mean elements or a TLE"):
        expand_designs(problem)
    problem["propagation"]["mode"] = "onp"
    rows = expand_designs(problem)["candidates"][0]["propagation_inputs"]["members"]
    assert [row["initial_state"]["position_eci_km"][0] for row in rows] == [6900.0, -6900.0]


def test_fixed_ogp_mean_elements_require_ogp_mode():
    elements = {
        "epoch_jd_utc": 2451545.0, "inclination_deg": 53.0, "raan_deg": 0.0, "eccentricity": 0.01,
        "argp_deg": 45.0, "mean_anomaly_deg": 120.0, "mean_motion_rev_per_day": 15.0,
    }
    problem = {
        "members": {"a": {"ogp_mean_elements": elements}},
        "design_space": {"subset_sizes": [1]},
        "propagation": {"mode": "onp"},
    }
    with pytest.raises(ImagingDesignSpaceError, match="Use OGP"):
        expand_designs(problem)
    problem["propagation"]["mode"] = "ogp"
    rows = expand_designs(problem)["candidates"][0]["propagation_inputs"]["members"]
    assert rows[0]["ogp_mean_elements"] == elements


@pytest.mark.parametrize("fixed", [False, True])
def test_ogp_preparation_separates_catalog_epoch_from_design_phase(tmp_path, fixed):
    from sim.imaging.constellation_optimization import _stage_spec
    from sim.imaging.optimization_propagation import _preparation_scenario

    elements = {
        "epoch_jd_utc": 2460200.5, "inclination_deg": 53.0, "raan_deg": 0.0,
        "eccentricity": 0.01, "argp_deg": 45.0, "mean_anomaly_deg": 120.0,
        "mean_motion_rev_per_day": 15.25,
    }
    problem = {"propagation": {"mode": "ogp", "initial_jd_utc": 2460201.5}}
    if fixed:
        problem.update(members={"a": {"ogp_mean_elements": elements}}, design_space={"subset_sizes": [1]})
    else:
        problem["design_space"] = {"satellite_counts": [1], "plane_counts": [1]}
    candidate = expand_designs(problem)["candidates"][0]
    refined = _stage_spec(problem, candidate, {"propagation_overrides": {"initial_jd_utc": 2460202.5}})
    for spec, start in ((candidate, 2460201.5), (refined, 2460202.5)):
        group = preparation_config(problem, [spec])["groups"][0]
        scenario, _, _ = _preparation_scenario(group, mode="ogp", epoch=group["epoch_jd_utc"], base_dir=tmp_path)
        assert scenario["simulator"]["initial_jd_utc"] == start
        member_id = spec["member_ids"][0]
        actual = scenario["objects"][member_id]["initial_state"]["ogp_mean_elements"]
        if fixed:
            assert spec["members"][0]["ogp_mean_elements"] == elements
            assert actual == elements
        else:
            assert actual["epoch_jd_utc"] == start
