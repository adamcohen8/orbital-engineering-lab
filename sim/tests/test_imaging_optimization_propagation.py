"""Contract tests for the private constellation imaging preparation route."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sim.imaging import optimization_propagation as propagation


def _scenario(*, general: bool = True) -> dict:
    item = {
        "kind": "satellite",
        "enabled": True,
        "initial_state": {
            "position_eci_km": [7000.0, 0.0, 0.0],
            "velocity_eci_km_s": [0.0, 7.5, 0.0],
            "attitude_quat_bn": [1.0, 0.0, 0.0, 0.0],
            "angular_rate_body_rad_s": [0.0, 0.0, 0.0],
        },
        "flight_software": {"stack": "fsw.passive", "hardware_profile": "hardware.passive.v1", "params": {}},
    }
    if general:
        item["propagation_method"] = "general"
        item["general"] = {"model": "sgp4", "output_frame": "teme"}
        item["initial_state"] = {
            "tle": {
                "line1": "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003",
                "line2": "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004",
                "require_checksum": True,
            }
        }
    return {
        "schema_version": "oel.scenario.v1",
        "scenario_name": "optimization-test",
        "objects": {"sat-a": item, "sat-b": item.copy()},
        "simulator": {"duration_s": 10.0, "dt_s": 10.0, "initial_jd_utc": 2460310.5,
                       "dynamics": {"orbit": {"model": "two_body"}, "attitude": {"enabled": False},
                                    "rocket": {"enabled": False}}},
        "outputs": {"output_dir": "outputs/unused", "review": {"enabled": True, "detail": "standard"}},
    }


def _request(member: str) -> dict:
    return {
        "analysis_id": f"analysis-{member}",
        "object_id": member,
        "payload_id": "payload",
        "view_kind": "simulated_acquisitions",
        "payload": {"mode": "eo", "wavelength_m": 0.55e-6, "focal_length_m": 1.0,
                     "aperture_diameter_m": 0.1, "pixel_pitch_m": 10e-6, "detector_pixels": 1024},
        "pointing": {"mode": "fixed_nadir"},
        "acquisitions": [{"acquisition_id": "a", "start_s": 0.0, "end_s": 1.0}],
        "points": [{"latitude_deg": 0.0, "longitude_deg": 0.0}],
    }


def test_grouped_ogp_executes_one_native_run_and_reuses_it(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runs: list[Path] = []

    def fake_run(path: Path):
        # The production function uses the configured output directory.  Read
        # it from YAML so this fake still checks the generated scenario shape.
        import yaml
        raw = yaml.safe_load(Path(path).read_text())
        output = Path(raw["outputs"]["output_dir"])
        if not output.is_absolute():
            output = Path(path).parent / output
        (output / "review").mkdir(parents=True)
        with sqlite3.connect(output / "review" / "run.sqlite") as connection:
            connection.executescript(
                "CREATE TABLE time_samples(sample_index INTEGER, time_s REAL);"
                "CREATE TABLE object_state(object_id TEXT, sample_index INTEGER);"
                "CREATE TABLE run_metadata(run_id TEXT, config_sha256 TEXT);"
            )
            connection.execute("INSERT INTO run_metadata VALUES ('run', 'config')")
            connection.executemany("INSERT INTO time_samples VALUES (?, ?)", [(0, 0.0), (1, 1.0)])
            connection.executemany("INSERT INTO object_state VALUES (?, ?)", [("sat-a", 0), ("sat-a", 1), ("sat-b", 0), ("sat-b", 1)])
        runs.append(output)
        return {"summary": {"review_sqlite_path": str(output / "review" / "run.sqlite")}}

    def fake_image(run_dir: str, request: dict, *, output_dir: str):
        product = Path(output_dir)
        product.mkdir(parents=True, exist_ok=True)
        (product / "imaging_manifest.json").write_text("{}")
        return {"product_dir": str(product)}

    def fake_quality(run_dir: str, product_dir: str, request: dict, *, output_dir: str):
        product = Path(output_dir)
        product.mkdir(parents=True, exist_ok=True)
        (product / "quality_manifest.json").write_text("{}")
        return {"product_dir": str(product)}

    monkeypatch.setattr(propagation, "run_simulation_config_file", fake_run)
    monkeypatch.setattr(propagation, "derive_imaging", fake_image)
    monkeypatch.setattr(propagation, "derive_imaging_intervals", fake_quality)
    monkeypatch.setattr(propagation, "validate_imaging_product", lambda path: {})
    monkeypatch.setattr(propagation, "validate_quality_product", lambda path: {})

    scenario = _scenario(general=True)
    config = {
        "scenario": scenario,
        "execution": {"ogp_workers": 2},
        "members": [
            {"member_id": "one", "object_id": "sat-a", "imaging_request": _request("sat-a"),
             "quality_request": {"thresholds": {"resolution": 10.0}}},
            {"member_id": "two", "object_id": "sat-b", "imaging_request": _request("sat-b"),
             "quality_request": {"thresholds": {"resolution": 10.0}}},
        ],
    }
    result = propagation.prepare_members(config, base_dir=tmp_path, cache_dir=tmp_path / "cache")
    assert set(result) == {"one", "two"}
    assert len(runs) == 1
    assert result["one"]["backend"] == "unknown"
    assert result["one"]["execution_route"] == "ogp_native_history"
    assert result["two"]["quality_product_dir"]
    # A second invocation validates the immutable receipts and does no work.
    assert propagation.prepare_members(config, base_dir=tmp_path, cache_dir=tmp_path / "cache") == result
    assert len(runs) == 1


def test_onp_members_keep_independent_run_boundaries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runs: list[Path] = []

    def fake_run(path: Path):
        import yaml
        raw = yaml.safe_load(Path(path).read_text())
        # Independent ONP member tasks must not propagate every object from a
        # shared design template.
        assert len(raw["objects"]) == 1
        output = Path(raw["outputs"]["output_dir"])
        if not output.is_absolute():
            output = Path(path).parent / output
        (output / "review").mkdir(parents=True)
        with sqlite3.connect(output / "review" / "run.sqlite") as connection:
            connection.executescript(
                "CREATE TABLE time_samples(sample_index INTEGER, time_s REAL);"
                "CREATE TABLE object_state(object_id TEXT, sample_index INTEGER);"
                "CREATE TABLE run_metadata(run_id TEXT, config_sha256 TEXT);"
            )
            connection.execute("INSERT INTO run_metadata VALUES ('run', 'config')")
            connection.executemany("INSERT INTO time_samples VALUES (?, ?)", [(0, 0.0), (1, 1.0)])
            object_id = "sat-b" if "two" in str(path) else "sat-a"
            connection.executemany("INSERT INTO object_state VALUES (?, ?)", [(object_id, 0), (object_id, 1)])
        runs.append(output)
        return {"summary": {"review_sqlite_path": str(output / "review" / "run.sqlite")}}

    monkeypatch.setattr(propagation, "run_simulation_config_file", fake_run)
    monkeypatch.setattr(propagation, "derive_imaging", lambda run, request, *, output_dir: (Path(output_dir).mkdir(parents=True, exist_ok=True), (Path(output_dir) / "imaging_manifest.json").write_text("{}"), {"product_dir": output_dir})[-1])
    monkeypatch.setattr(propagation, "validate_imaging_product", lambda path: {})

    scenario = _scenario(general=False)
    config = {
        "scenario": scenario,
        "execution": {"onp_backend": "members"},
        "members": [
            {"member_id": "one", "object_id": "sat-a", "imaging_request": _request("sat-a")},
            {"member_id": "two", "object_id": "sat-b", "imaging_request": _request("sat-b")},
        ],
    }
    result = propagation.prepare_members(config, base_dir=tmp_path, cache_dir=tmp_path / "cache")
    assert len(result) == 2
    assert len(runs) == 2
    assert {item["backend"] for item in result.values()} == {"unknown"}
    assert {item["execution_route"] for item in result.values()} == {"onp_member"}


def test_generated_coupled_group_flag_is_carried_into_native_execution(tmp_path: Path) -> None:
    config = {
        "schema_version": "oel.imaging_constellation_preparation.v1",
        "groups": [{
            "batch_id": "coupled-candidate",
            "mode": "onp",
            "coupled": True,
            "epoch_jd_utc": 2460310.5,
            "settings": {"duration_s": 10.0, "dt_s": 10.0},
            "imaging_request": _request("member-a"),
            "members": [
                {"member_id": "member-a", "position_eci_km": [7000.0, 0.0, 0.0],
                 "velocity_eci_km_s": [0.0, 7.5, 0.0]},
                {"member_id": "member-b", "position_eci_km": [7001.0, 0.0, 0.0],
                 "velocity_eci_km_s": [0.0, 7.5, 0.0]},
            ],
        }],
    }
    members, _ = propagation._preparation_members(config, base_dir=tmp_path)
    assert {item["execution"].get("coupled") for item in members} == {True}


def test_template_stage_settings_override_conflicts_but_unspecified_values_inherit(tmp_path: Path) -> None:
    template = _scenario(general=False)
    template["simulator"].update({"duration_s": 999.0, "dt_s": 99.0, "initial_jd_utc": 2400000.5})
    template["simulator"]["dynamics"]["orbit"]["model"] = "cr3bp"
    bound_group = {
        "batch_id": "template-bound",
        "mode": "onp",
        "epoch_jd_utc": 2461000.5,
        "scenario_template": template,
        "settings": {"duration_s": 17.0, "dt_s": 2.0, "model": "two_body"},
        "members": [{"member_id": "sat-a", "position_eci_km": [7000.0, 0.0, 0.0],
                     "velocity_eci_km_s": [0.0, 7.5, 0.0]}],
    }
    scenario, _, _ = propagation._preparation_scenario(
        bound_group, mode="onp", epoch=2461000.5, base_dir=tmp_path
    )
    simulator = scenario["simulator"]
    assert simulator["initial_jd_utc"] == 2461000.5
    assert simulator["duration_s"] == 17.0
    assert simulator["dt_s"] == 2.0
    assert simulator["dynamics"]["orbit"]["model"] == "two_body"

    inherited_group = {"scenario_template": template, "settings": {}, "members": bound_group["members"]}
    inherited, _, _ = propagation._preparation_scenario(
        inherited_group, mode="onp", epoch=2451545.0, base_dir=tmp_path
    )
    inherited_simulator = inherited["simulator"]
    assert inherited_simulator["initial_jd_utc"] == 2400000.5
    assert inherited_simulator["duration_s"] == 999.0
    assert inherited_simulator["dt_s"] == 99.0
    assert inherited_simulator["dynamics"]["orbit"]["model"] == "cr3bp"


def test_preparation_replaces_template_satellite_with_generated_members(tmp_path: Path) -> None:
    template = _scenario(general=False)
    template["objects"].pop("sat-b")
    template["objects"]["support"] = {"kind": "ground_station", "enabled": True}
    group = {
        "mode": "onp",
        "generated_design": True,
        "scenario_template": template,
        "epoch_jd_utc": 2461000.5,
        "members": [{
            "member_id": "generated-a",
            "position_eci_km": [7000.0, 0.0, 0.0],
            "velocity_eci_km_s": [0.0, 7.5, 0.0],
        }],
    }
    scenario, _, _ = propagation._preparation_scenario(
        group, mode="onp", epoch=2461000.5, base_dir=tmp_path
    )
    assert set(scenario["objects"]) == {"generated-a", "support"}


def test_explicit_preparation_preserves_template_satellite_context_and_bus(tmp_path: Path) -> None:
    template = _scenario(general=False)
    template["objects"]["sat-a"]["specs"] = {"mass_kg": 321.0}
    template["objects"]["sat-a"]["payloads"] = {"camera": {"kind": "eo"}}
    template["objects"]["target"] = {
        "kind": "satellite", "enabled": True,
        "initial_state": {"position_eci_km": [7100.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.4, 0.0]},
    }
    group = {
        "mode": "onp",
        "scenario_template": template,
        "coupled": True,
        "members": [{
            "member_id": "generated-a",
            "position_eci_km": [7000.0, 0.0, 0.0],
            "velocity_eci_km_s": [0.0, 7.5, 0.0],
        }],
    }
    scenario, _, _ = propagation._preparation_scenario(
        group, mode="onp", epoch=2461000.5, base_dir=tmp_path
    )
    assert set(scenario["objects"]) == {"sat-a", "sat-b", "target", "generated-a"}
    generated = scenario["objects"]["generated-a"]
    # Explicit preparation preserves the original coupled context. A
    # generated-design group opts into template replacement and inheritance.
    assert generated["specs"]["mass_kg"] != 321.0


def test_generated_preparation_inherits_selected_template_bus_and_payload(tmp_path: Path) -> None:
    template = _scenario(general=False)
    template["objects"].pop("sat-b")
    template["objects"]["sat-a"]["specs"] = {"mass_kg": 321.0}
    template["objects"]["sat-a"]["payloads"] = {"camera": {"kind": "eo"}}
    template["simulator"]["dynamics"]["attitude"]["enabled"] = True
    template["objects"]["sat-a"]["initial_state"].update(
        attitude_quat_bn=[0.0, 0.0, 1.0, 0.0], angular_rate_body_rad_s=[0.0, 0.0, 0.2]
    )
    group = {
        "mode": "onp", "generated_design": True, "template_object_id": "sat-a",
        "scenario_template": template,
        "members": [{"member_id": "generated-a", "position_eci_km": [7000.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.5, 0.0]}],
    }
    scenario, _, _ = propagation._preparation_scenario(group, mode="onp", epoch=2461000.5, base_dir=tmp_path)
    assert set(scenario["objects"]) == {"generated-a"}
    assert scenario["objects"]["generated-a"]["specs"]["mass_kg"] == 321.0
    assert scenario["objects"]["generated-a"]["payloads"] == {"camera": {"kind": "eo"}}
    state = scenario["objects"]["generated-a"]["initial_state"]
    assert state["attitude_quat_bn"] == [0.0, 0.0, 1.0, 0.0]
    assert state["angular_rate_body_rad_s"] == [0.0, 0.0, 0.2]


def test_generated_preparation_requires_template_id_for_ambiguous_satellites(tmp_path: Path) -> None:
    template = _scenario(general=False)
    template["objects"]["target"] = dict(template["objects"]["sat-a"])
    group = {
        "mode": "onp", "generated_design": True,
        "scenario_template": template,
        "members": [{"member_id": "generated-a", "position_eci_km": [7000.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.5, 0.0]}],
    }
    with pytest.raises(propagation.OptimizationPropagationError, match="template_object_id"):
        propagation._preparation_scenario(group, mode="onp", epoch=2461000.5, base_dir=tmp_path)


def test_generated_onp_overrides_an_ogp_template_engine_and_state(tmp_path: Path) -> None:
    template = _scenario(general=True)
    template["objects"].pop("sat-b")
    group = {
        "mode": "onp",
        "generated_design": True,
        "template_object_id": "sat-a",
        "scenario_template": template,
        "members": [{
            "member_id": "generated-a",
            "position_eci_km": [7000.0, 0.0, 0.0],
            "velocity_eci_km_s": [0.0, 7.5, 0.0],
        }],
    }
    scenario, _, _ = propagation._preparation_scenario(
        group, mode="onp", epoch=2461000.5, base_dir=tmp_path
    )
    generated = scenario["objects"]["generated-a"]
    assert generated["propagation_method"] == "special"
    assert "general" not in generated
    assert "tle" not in generated["initial_state"]
    assert "position_eci_km" in generated["initial_state"]


@pytest.mark.parametrize("with_template", [False, True])
def test_generated_onp_forwards_explicit_numeric_backend(tmp_path: Path, with_template: bool) -> None:
    group = {
        "mode": "onp",
        "generated_design": True,
        "settings": {"numeric_backend": "python"},
        "members": [{"member_id": "a", "position_eci_km": [7000.0, 0.0, 0.0], "velocity_eci_km_s": [0.0, 7.5, 0.0]}],
    }
    if with_template:
        template = _scenario(general=False)
        template["objects"].pop("sat-b")
        template["simulator"]["dynamics"]["orbit"]["numeric_backend"] = "rust"
        group["scenario_template"] = template
    scenario, _, _ = propagation._preparation_scenario(group, mode="onp", epoch=2461000.5, base_dir=tmp_path)
    assert scenario["simulator"]["dynamics"]["orbit"]["numeric_backend"] == "python"


def test_generated_ogp_overrides_an_onp_template_engine_and_state(tmp_path: Path) -> None:
    template = _scenario(general=False)
    template["objects"].pop("sat-b")
    group = {
        "mode": "ogp",
        "generated_design": True,
        "template_object_id": "sat-a",
        "scenario_template": template,
        "settings": {"numeric_backend": "python"},
        "members": [{
            "member_id": "generated-a",
            "ogp_mean_elements": {
                "inclination_deg": 53.0,
                "raan_deg": 0.0,
                "eccentricity": 0.0,
                "argp_deg": 0.0,
                "mean_anomaly_deg": 0.0,
                "mean_motion_rev_per_day": 15.0,
            },
        }],
    }
    scenario, _, _ = propagation._preparation_scenario(
        group, mode="ogp", epoch=2461000.5, base_dir=tmp_path
    )
    generated = scenario["objects"]["generated-a"]
    assert generated["propagation_method"] == "general"
    assert generated["general"]["model"] == "sgp4"
    assert generated["general"]["numeric_backend"] == "python"
    assert "ogp_mean_elements" in generated["initial_state"]
    assert "position_eci_km" not in generated["initial_state"]
    assert "tle" not in generated["initial_state"]


def test_settings_epoch_reanchors_ogp_mean_elements_when_group_epoch_is_omitted(tmp_path: Path) -> None:
    epoch = 2461000.5
    group = {
        "mode": "ogp",
        "settings": {"epoch_jd_utc": epoch},
        "members": [{
            "member_id": "sat-a",
            "ogp_mean_elements": {
                "inclination_deg": 53.0,
                "raan_deg": 0.0,
                "eccentricity": 0.0,
                "argp_deg": 0.0,
                "mean_anomaly_deg": 0.0,
                "mean_motion_rev_per_day": 15.0,
            },
        }],
    }
    scenario, _, _ = propagation._preparation_scenario(
        group, mode="ogp", epoch=2451545.0, base_dir=tmp_path
    )
    assert scenario["simulator"]["initial_jd_utc"] == epoch
    assert scenario["objects"]["sat-a"]["initial_state"]["ogp_mean_elements"]["epoch_jd_utc"] == epoch


def test_bound_group_epoch_reanchors_explicit_ogp_mean_element_epoch(tmp_path: Path) -> None:
    old_epoch = 2451545.0
    new_epoch = 2461000.5
    group = {
        "mode": "ogp",
        "epoch_jd_utc": new_epoch,
        "members": [{"member_id": "sat-a", "ogp_mean_elements": {
            "epoch_jd_utc": old_epoch,
            "inclination_deg": 53.0,
            "raan_deg": 0.0,
            "eccentricity": 0.0,
            "argp_deg": 0.0,
            "mean_anomaly_deg": 0.0,
            "mean_motion_rev_per_day": 15.0,
        }}],
    }
    scenario, _, _ = propagation._preparation_scenario(
        group, mode="ogp", epoch=new_epoch, base_dir=tmp_path
    )
    assert scenario["objects"]["sat-a"]["initial_state"]["ogp_mean_elements"]["epoch_jd_utc"] == new_epoch


def test_template_epoch_is_used_when_ogp_mean_element_epoch_is_omitted(tmp_path: Path) -> None:
    template = _scenario(general=False)
    template["simulator"]["initial_jd_utc"] = 2400000.5
    group = {
        "mode": "ogp",
        "scenario_template": template,
        "members": [{"member_id": "sat-a", "ogp_mean_elements": {
            "inclination_deg": 53.0,
            "raan_deg": 0.0,
            "eccentricity": 0.0,
            "argp_deg": 0.0,
            "mean_anomaly_deg": 0.0,
            "mean_motion_rev_per_day": 15.0,
        }}],
    }
    scenario, _, _ = propagation._preparation_scenario(
        group, mode="ogp", epoch=2451545.0, base_dir=tmp_path
    )
    assert scenario["simulator"]["initial_jd_utc"] == 2400000.5
    assert scenario["objects"]["sat-a"]["initial_state"]["ogp_mean_elements"]["epoch_jd_utc"] == 2400000.5


def test_preparation_rejects_symlinked_product_path(tmp_path: Path) -> None:
    product = tmp_path / "product"
    product.mkdir()
    link = tmp_path / "product-link"
    try:
        link.symlink_to(product, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are unavailable")
    config = {
        "schema_version": "oel.imaging_constellation_preparation.v1",
        "groups": [{"mode": "onp", "members": [{"member_id": "sat-a", "product": str(link)}]}],
    }
    with pytest.raises(propagation.OptimizationPropagationError, match="symbolic link"):
        propagation._preparation_members(config, base_dir=tmp_path)
