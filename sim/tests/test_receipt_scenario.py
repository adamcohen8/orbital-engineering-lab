from __future__ import annotations

import copy
from pathlib import Path

from sim.config.scenario.loader import (
    _read_scenario_mapping,
    load_simulation_yaml,
    scenario_config_from_dict,
)
from sim.receipts.scenario import effective_identity, effective_identity_digest, resolve
from sim.security import ConfigPathPolicy

ROOT = Path(__file__).resolve().parents[2]


def _study_and_config(name: str):
    path = ROOT / "configs" / name
    _, study = _read_scenario_mapping(path, ConfigPathPolicy.default(config_path=path))
    return path, study, load_simulation_yaml(path)


def test_realistic_scenarios_resolve_to_ordinary_loadable_yaml() -> None:
    for name in ("acceptance_relative_coast.yaml", "automation_smoke.yaml"):
        path, study, cfg = _study_and_config(name)
        executable, effective, reasons = resolve(study, cfg, path.parent)
        round_tripped = scenario_config_from_dict(copy.deepcopy(executable), source_path=path)

        assert executable["metadata"]["seed"] == 123
        assert effective["schema"] == "oel.receipt.scenario_resolution.v1"
        assert effective["effective_identity_sha256"] == effective_identity_digest(cfg)
        assert reasons == []
        assert effective_identity(round_tripped) == effective_identity(cfg)


def test_default_seed_is_part_of_mapping_and_scientific_identity() -> None:
    _, study, cfg = _study_and_config("automation_smoke.yaml")
    executable, effective, _ = resolve(study, cfg, ROOT / "configs")

    assert executable["metadata"]["seed"] == 123
    assert {row["path"] for row in effective["defaults"] if row["path"] == "metadata.seed"} == {"metadata.seed"}
    identity = effective_identity(cfg)
    assert identity["metadata"] == {"seed": 123}
    assert "outputs" not in identity
    assert "scenario_name" not in identity


def test_effective_identity_excludes_output_location_but_keeps_science() -> None:
    _, study, _ = _study_and_config("automation_smoke.yaml")
    first = copy.deepcopy(study)
    second = copy.deepcopy(study)
    first["outputs"]["output_dir"] = "/host/one"
    second["outputs"]["output_dir"] = "/host/two"
    first_cfg = scenario_config_from_dict(first)
    second_cfg = scenario_config_from_dict(second)

    assert effective_identity(first_cfg) == effective_identity(second_cfg)
    assert effective_identity_digest(first_cfg) == effective_identity_digest(second_cfg)
    changed = copy.deepcopy(second)
    changed["simulator"]["dt_s"] = 2.0
    changed_cfg = scenario_config_from_dict(changed)
    assert effective_identity(changed_cfg) != effective_identity(first_cfg)


def test_absolute_input_is_nonportable_unless_dependency_capture_manages_it() -> None:
    _, study, cfg = _study_and_config("automation_smoke.yaml")
    unmanaged = copy.deepcopy(study)
    unmanaged.setdefault("simulator", {}).setdefault("frames", {})["eop_path"] = "/host/eop.all"
    _, _, reasons = resolve(unmanaged, cfg, ROOT / "configs")
    assert "simulator.frames.eop_path is an absolute input path" in reasons

    managed = copy.deepcopy(unmanaged)
    managed["metadata"]["acquisition_inputs"] = [{"field": "simulator.frames.eop_path"}]
    _, _, reasons = resolve(managed, cfg, ROOT / "configs")
    assert "simulator.frames.eop_path is an absolute input path" not in reasons


def test_resolution_does_not_embed_host_paths_in_default_or_override_metadata() -> None:
    _, study, cfg = _study_and_config("automation_smoke.yaml")
    raw = copy.deepcopy(study)
    raw["simulator"]["frames"] = {"eop_path": "/host/eop.all"}
    cfg = scenario_config_from_dict(raw)
    executable, effective, _ = resolve(raw, cfg, ROOT / "configs")
    assert executable["simulator"]["frames"]["eop_path"] == "/host/eop.all"
    entries = effective["defaults"] + effective["overrides"]
    assert all(not str(item.get("value", item.get("effective", ""))).startswith("/") for item in entries)
