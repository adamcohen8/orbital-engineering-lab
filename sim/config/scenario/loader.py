from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from sim.config.scenario.analysis import (
    _monte_carlo_from_analysis,
    _parse_analysis_section,
)
from sim.config.scenario.models import (
    SimulationScenarioConfig,
)
from sim.config.scenario.objects import (
    _parse_agent_section,
    _parse_ground_stations_section,
    _parse_objects_section,
)
from sim.config.scenario.outputs import (
    _parse_outputs_section,
)
from sim.config.scenario.paths import (
    _validate_config_read_paths,
)
from sim.config.scenario.presets import _resolve_agent_presets
from sim.config.scenario.primitives import (
    _ROOT_UNSUPPORTED_ALIASES,
    _as_dict,
    _enforce_strict_booleans,
    _load_unique_yaml,
    _parse_int,
    _reject_unknown_fields,
    _reject_unsupported_aliases,
)
from sim.config.scenario.simulator import (
    _parse_simulator_section,
)
from sim.config.scenario.validation import (
    _validate_object_references,
    _validate_orbital_analysis_references,
    _validate_physics_runtime_settings,
)
from sim.schema_versions import LEGACY_SCENARIO_SCHEMA_VERSION, SCENARIO_SCHEMA_VERSION
from sim.security import ConfigPathPolicy

__all__ = [
    'scenario_config_from_dict',
    'load_simulation_yaml',
    'load_simulation_yaml_bytes',
]

def scenario_config_from_dict(
    data: dict[str, Any],
    source_path: str | Path | None = None,
    path_policy: ConfigPathPolicy | None = None,
) -> SimulationScenarioConfig:
    root = _as_dict(data, "root")
    authored = deepcopy(root)
    if path_policy is None and source_path is not None:
        path_policy = ConfigPathPolicy.default(config_path=source_path)
    read_policy = path_policy
    if "receipt" in root:
        from sim.receipts import core
        from sim.receipts.runtime import preflight, receipt_policy

        base = Path(source_path).expanduser().resolve().parent if source_path is not None else Path.cwd()
        read_policy = receipt_policy(path_policy)
        preflight(authored, base, read_policy)
        root = core.body(root)
    if str(_as_dict(root.get("simulator"), "simulator").get("central_body", "earth")).strip().lower() != "earth":
        from .planetary import apply_planetary_defaults
        root = apply_planetary_defaults(root)
    _reject_unsupported_aliases(root, "", _ROOT_UNSUPPORTED_ALIASES)
    _reject_unknown_fields(
        root,
        "root",
        {
            "schema_version",
            "scenario_name",
            "scenario_description",
            "objects",
            "ground_stations",
            "ground_segment",
            "simulator",
            "outputs",
            "analysis",
            "metadata",
        },
    )
    schema_version = str(root.get("schema_version", LEGACY_SCENARIO_SCHEMA_VERSION) or "").strip()
    if schema_version not in {SCENARIO_SCHEMA_VERSION, LEGACY_SCENARIO_SCHEMA_VERSION}:
        raise ValueError(
            f"schema_version must be {SCENARIO_SCHEMA_VERSION!r}; "
            f"unversioned legacy configs are represented as {LEGACY_SCENARIO_SCHEMA_VERSION!r}."
        )
    base_dir = None if source_path is None else Path(source_path).expanduser().resolve().parent
    root = _resolve_agent_presets(root, base_dir=base_dir, path_policy=path_policy)
    _validate_config_read_paths(root, read_policy)
    if dict(root.get("metadata", {}) or {}).get("acquisition_inputs"):
        from sim.data_acquisition.binding import verify_bindings

        verify_bindings(root, path_policy=path_policy)
    _enforce_strict_booleans(root)
    analysis = _parse_analysis_section(root.get("analysis"))
    normalized_mc = _monte_carlo_from_analysis(analysis)
    objects = _parse_objects_section(root.get("objects"))
    # Evaluate defaults only when their object is absent.  ``dict.get``
    # evaluates its default argument eagerly, so the former form parsed all
    # three default agents even for configs that supplied every object.
    rocket = objects.get("rocket")
    if rocket is None:
        rocket = _parse_agent_section(None, role="rocket", object_id="rocket", default_kind="rocket")
    chaser = objects.get("chaser")
    if chaser is None:
        chaser = _parse_agent_section(None, role="chaser", object_id="chaser", default_kind="satellite")
    target = objects.get("target")
    if target is None:
        # The implicit target is a real satellite when no objects were
        # supplied. Parse it like an explicit empty object to select passive FSW.
        target = _parse_agent_section(
            None if objects else {},
            role="target",
            object_id="target",
            default_kind="satellite",
            default_enabled=False if objects else None,
        )
    if not objects and target.enabled:
        objects = {"target": target}
    from sim.ground_segment.config import normalize_config, validate_scenario

    metadata = dict(root.get("metadata", {}) or {})
    if "seed" in metadata:
        metadata["seed"] = _parse_int(metadata["seed"], "metadata.seed")
        if metadata["seed"] < 0:
            raise ValueError("metadata.seed must be nonnegative.")

    cfg = SimulationScenarioConfig(
        schema_version=schema_version,
        scenario_name=str(root.get("scenario_name", "unnamed_scenario")),
        scenario_description=str(root.get("scenario_description", "") or ""),
        rocket=rocket,
        chaser=chaser,
        target=target,
        objects=objects,
        ground_stations=_parse_ground_stations_section(root.get("ground_stations")),
        ground_segment=normalize_config(root.get("ground_segment")),
        simulator=_parse_simulator_section(root.get("simulator")),
        outputs=_parse_outputs_section(root.get("outputs"), path_policy=path_policy),
        monte_carlo=normalized_mc,
        analysis=analysis,
        metadata=metadata,
    )
    if source_path is not None:
        object.__setattr__(cfg, "source_path", Path(source_path).expanduser().resolve())
    for object_id, section in dict(cfg.objects or {}).items():
        if bool(dict(section.reference_orbit or {}).get("enabled", False)) and (not bool(section.enabled)):
            raise ValueError(f"{object_id}.reference_orbit.enabled requires {object_id}.enabled to be true.")
    validate_scenario(cfg)
    if cfg.simulator.docking:
        from .docking import validate_docking_scenario

        validate_docking_scenario(cfg)
    _validate_physics_runtime_settings(cfg)
    _validate_object_references(cfg)
    _validate_orbital_analysis_references(cfg)
    # Non-scientific provenance stays out of the typed scenario and its
    # existing serialization contract. Store the pre-path-resolution mapping.
    object.__setattr__(cfg, "_receipt_study", authored)
    object.__setattr__(cfg, "_receipt_policy", read_policy)
    return cfg


def _parse_yaml_mapping(content: bytes, source_path: str | Path) -> dict[str, Any]:
    """Syntax-only scenario parsing shared by validation and draft composition."""
    p = Path(source_path)
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Simulation YAML must be UTF-8: {p}") from exc
    raw = _load_unique_yaml(text)
    if not isinstance(raw, dict):
        raise ValueError("Simulation YAML root must be a mapping/object.")
    return raw


def load_simulation_yaml_bytes(
    content: bytes,
    *,
    source_path: str | Path,
    path_policy: ConfigPathPolicy | None = None,
    allow_external_config_paths: bool = False,
    allow_external_ai_prompt_files: bool = False,
) -> SimulationScenarioConfig:
    """Parse a scenario from exact caller-supplied bytes with path provenance."""

    p = Path(source_path)
    raw = _parse_yaml_mapping(content, p)
    policy = path_policy or ConfigPathPolicy.default(
        config_path=p,
        allow_external_config_paths=allow_external_config_paths,
        allow_external_ai_prompt_files=allow_external_ai_prompt_files,
    )
    return scenario_config_from_dict(raw, source_path=p, path_policy=policy)


def _read_scenario_mapping(path: str | Path, policy: ConfigPathPolicy) -> tuple[Path, dict[str, Any]]:
    """Read the original mapping once, including duplicate-key and size checks."""
    p = Path(path)
    logical, content = policy.read_input_bytes(
        p,
        purpose="simulation scenario config",
        base_dir=Path.cwd() if not p.is_absolute() else None,
        max_bytes=2_000_000,
    )
    return logical, _parse_yaml_mapping(content, logical)


def load_simulation_yaml(
    path: str | Path,
    *,
    path_policy: ConfigPathPolicy | None = None,
    allow_external_config_paths: bool = False,
    allow_external_ai_prompt_files: bool = False,
) -> SimulationScenarioConfig:
    p = Path(path)
    policy = path_policy or ConfigPathPolicy.default(
        config_path=p,
        allow_external_config_paths=allow_external_config_paths,
        allow_external_ai_prompt_files=allow_external_ai_prompt_files,
    )
    logical, raw = _read_scenario_mapping(p, policy)
    return scenario_config_from_dict(raw, source_path=logical, path_policy=policy)
