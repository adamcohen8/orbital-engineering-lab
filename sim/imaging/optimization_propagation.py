"""Native propagation and imaging preparation for constellation optimization.

This module is the execution boundary used by the private constellation
optimizer.  A candidate is always evaluated through OEL's ordinary scenario
loader and propagator, followed by the native imaging and quality review
surfaces.  The optimizer never receives synthetic state vectors or a copied
physics implementation.

The public-facing primitive is :func:`prepare_members`.  Its input is a
mapping containing ``members``.  Each member may reference a scenario YAML
file through ``scenario``/``config`` or inherit the top-level ``scenario``
mapping, and supplies an ``object_id``, ``imaging_request`` and optional
``quality_request``.  Members sharing one scenario are executed from one
multi-object review run.  This gives OGP a native grouped-history route while
ONP members retain an independent scenario route suitable for a campaign
runner.  The returned mapping is deliberately small and stable so the fleet
scorer can consume it without knowing how a trajectory was produced.

The cache is content addressed by the scenario, requests, model identity and
member identity.  A cached result is accepted only after its source review,
imaging product and quality product manifests have been validated again.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sqlite3
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from importlib import import_module
from importlib import metadata as importlib_metadata
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import yaml

from sim.execution import run_simulation_config_file
from sim.imaging.api import derive_imaging
from sim.imaging.quality_api import derive_imaging_intervals
from sim.imaging.quality_store import validate_quality_product
from sim.imaging.store import validate_imaging_product

PROPAGATION_SCHEMA = "oel.imaging.optimization-propagation.v1"
TRAJECTORY_SCHEMA = "oel.imaging.optimization-trajectory.v1"
_CACHE_RECEIPT = "optimization_member.json"
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_MAX_MEMBERS = 256
_IDENTITY_FILE_CACHE: dict[str, tuple[int, int, int, str]] = {}


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _identity_file_digest(path: Path) -> str:
    """Hash a dependency once per unchanged stat identity.

    Trajectory and product keys are computed for every member, but the engine
    sources are process-wide dependencies.  Retaining the digest behind a
    size/mtime/inode key keeps cache-key construction cheap while still
    invalidating a cache after an ordinary source or resource replacement.
    """

    resolved = path.resolve()
    stat = resolved.stat()
    signature = (int(stat.st_mtime_ns), int(stat.st_size), int(stat.st_ino))
    cached = _IDENTITY_FILE_CACHE.get(str(resolved))
    if cached is not None and cached[:3] == signature:
        return cached[3]
    digest = _file_digest(resolved)
    _IDENTITY_FILE_CACHE[str(resolved)] = (*signature, digest)
    return digest


def _native_dependency_identity() -> dict[str, Any]:
    """Identify optional native binaries used by ONP/OGP execution."""

    distributions: dict[str, str | None] = {}
    for name in ("oel-rust-orbit", "oel-rust-ogp", "oel-precision-forces"):
        try:
            distributions[name] = str(importlib_metadata.version(name))
        except importlib_metadata.PackageNotFoundError:
            distributions[name] = None
    extensions: dict[str, Any] = {}
    for module_name in ("oel_rust_orbit", "oel_rust_ogp"):
        try:
            module = import_module(module_name)
            record: dict[str, Any] = {"version": str(getattr(module, "__version__", "") or "")}
            files: dict[str, str] = {}
            candidates = [module, getattr(module, module_name, None)]
            for candidate in candidates:
                module_path = getattr(candidate, "__file__", None)
                if isinstance(module_path, str) and Path(module_path).is_file():
                    path = Path(module_path).resolve()
                    files[str(path)] = _identity_file_digest(path)
            if files:
                record["files_sha256"] = files
            extensions[module_name] = record
        except (ImportError, OSError, RuntimeError):
            # A missing optional wheel is a legitimate public fallback.  The
            # selected Python path and package version still remain in the
            # identity, and native execution will surface its own error if it
            # was explicitly requested.
            extensions[module_name] = {"available": False}
    return {"distributions": distributions, "extensions": extensions}


def _engine_source_paths(root: Path) -> tuple[tuple[str, Path], ...]:
    """Return the source and immutable resource owners of orbit propagation."""

    names = {
        "execution/service.py", "execution/ogp_history.py", "execution/object_step_coordinator.py",
        "execution/passive_history.py", "execution/system_forces.py", "single_run.py",
        "dynamics/model.py", "rust_orbit_backend.py", "rust_ogp_backend.py", "rust_environment_backend.py",
        "config/scenario_yaml.py",
    }
    orbit_root = root / "dynamics" / "orbit"
    names.update(str(path.relative_to(root)) for path in orbit_root.glob("*.py"))
    config_root = root / "config" / "scenario"
    names.update(str(path.relative_to(root)) for path in config_root.glob("*.py"))
    paths = [(name, root / name) for name in sorted(names)]
    resource_root = orbit_root / "data"
    if resource_root.is_dir():
        paths.extend((f"dynamics/orbit/data/{path.name}", path) for path in sorted(resource_root.iterdir()) if path.is_file())
    return tuple(paths)


def _engine_identity() -> dict[str, Any]:
    """Return the code identity that owns trajectory and review semantics."""

    root = Path(__file__).resolve().parents[1]
    files = {
        name: _identity_file_digest(path)
        for name, path in _engine_source_paths(root)
        if path.is_file() and not path.is_symlink()
    }
    # The history adapters are the contract between the complete native review
    # run and imaging.  They are deliberately upstream of the separate
    # imaging implementation identity below.
    adapter = root / "analysis" / "history_adapters.py"
    if adapter.is_file() and not adapter.is_symlink():
        files["analysis/history_adapters.py"] = _identity_file_digest(adapter)
    return {
        "schema": TRAJECTORY_SCHEMA,
        "files_sha256": files,
        "native": _native_dependency_identity(),
        "runtime": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
        },
    }


def _external_dependency_identity(value: Any) -> dict[str, Any]:
    """Bind file-backed/plugin-backed trajectory inputs to their exact source.

    A scenario can name an EOP table, gravity resource, or custom force module
    without embedding its content.  Resolved regular files are hashed.  A
    mutable or unresolved plugin reference is retained in the identity but
    marked non-reusable so a later solve cannot silently consume a stale
    trajectory.
    """

    file_digests: dict[str, str] = {}
    unverified: set[str] = set()
    path_keys = {"path", "file", "filename", "resource", "resource_path", "plugin_path", "module_path"}
    module_keys = {"module", "module_name", "plugin_module"}

    def visit(node: Any, key: str = "") -> None:
        if isinstance(node, Mapping):
            for raw_key, child in node.items():
                child_key = str(raw_key)
                normalized = child_key.lower()
                if isinstance(child, str) and (normalized.endswith("_path") or normalized in path_keys):
                    candidate = Path(child).expanduser()
                    try:
                        if candidate.is_absolute() and candidate.is_file() and not candidate.is_symlink():
                            resolved = candidate.resolve()
                            file_digests[str(resolved)] = _identity_file_digest(resolved)
                        else:
                            unverified.add(f"path:{child_key}:{child}")
                    except OSError:
                        unverified.add(f"path:{child_key}:{child}")
                if isinstance(child, str) and normalized in module_keys:
                    try:
                        spec = find_spec(child)
                        origin = getattr(spec, "origin", None) if spec is not None else None
                        if isinstance(origin, str) and origin not in {"built-in", "frozen"} and Path(origin).is_file():
                            resolved = Path(origin).resolve()
                            file_digests[str(resolved)] = _identity_file_digest(resolved)
                        else:
                            unverified.add(f"module:{child_key}:{child}")
                    except (ImportError, AttributeError, ModuleNotFoundError, OSError, ValueError):
                        unverified.add(f"module:{child_key}:{child}")
                visit(child, child_key)
        elif isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
            for child in node:
                visit(child, key)

    visit(value)
    return {
        "files_sha256": dict(sorted(file_digests.items())),
        "unverified": sorted(unverified),
        "cache_reusable": not unverified,
    }


def _trajectory_scenario_identity(scenario: Mapping[str, Any], *, object_id: str,
                                  kind: str, execution: Mapping[str, Any]) -> dict[str, Any]:
    """Project a scenario to the physics that determines one member history."""

    simulator = dict(scenario.get("simulator", {}) or {})
    # Coupled ONP scenarios intentionally retain every object. Independent
    # passive histories can be reused when a later design adds or removes a
    # different member.
    coupled = bool(execution.get("coupled") or execution.get("onp_coupled"))
    objects = dict(scenario.get("objects", {}) or {})
    object_projection = objects if coupled else {object_id: objects.get(object_id)}
    return {
        "schema": TRAJECTORY_SCHEMA,
        # Preparation determines the native scenario boundary (including
        # epoch binding, object projection, and route selection). Keep its
        # implementation in the trajectory identity so a preparation fix
        # cannot silently reuse an older run under the same user inputs.
        "preparation_sha256": _identity_file_digest(Path(__file__).resolve()),
        "engine": _engine_identity(),
        "kind": kind,
        "object_id": object_id,
        "objects": object_projection,
        "simulator": {
            key: value for key, value in simulator.items()
            if key not in {"execution"}  # worker allocation does not alter deterministic physics
        },
        "external_dependencies": _external_dependency_identity({
            "objects": object_projection,
            "simulator": {
                key: value for key, value in simulator.items()
                if key not in {"execution"}
            },
        }),
        "metadata": {"coupled": coupled},
    }


def _trajectory_key(scenario: Mapping[str, Any], *, object_id: str, kind: str,
                   execution: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    identity = _trajectory_scenario_identity(scenario, object_id=object_id, kind=kind, execution=execution)
    return _digest(identity), identity


class OptimizationPropagationError(ValueError):
    """Raised when an optimization propagation request is incomplete."""


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _copy(value: Any) -> Any:
    return json.loads(_json(value))


def _imaging_identity() -> dict[str, Any]:
    """Return the native imaging implementation identity only."""

    from sim.imaging import api

    return api._implementation_identity()


def _quality_identity() -> dict[str, Any]:
    """Return the quality-interval implementation identity only."""

    from sim.imaging import quality_api

    return quality_api._numerics()


def _identifier(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value.strip()):
        raise OptimizationPropagationError(
            f"{field} must be a portable identifier containing letters, numbers, '.', '_' or '-'."
        )
    return value.strip()


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise OptimizationPropagationError(f"{field} must be an object.")
    return _copy(dict(value))


def _trusted_path(value: Any, *, base_dir: Path, field: str, kind: str) -> Path:
    """Resolve an input path without crossing a symlink boundary."""

    raw = Path(value).expanduser()
    path = raw if raw.is_absolute() else base_dir / raw
    path = path.absolute()
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        if current.is_symlink():
            raise OptimizationPropagationError(f"{field} contains a symbolic link: {current}")
    if kind == "file" and not path.is_file():
        raise OptimizationPropagationError(f"{field} must reference a regular file: {path}")
    if kind == "directory" and not path.is_dir():
        raise OptimizationPropagationError(f"{field} must reference a regular directory: {path}")
    if kind not in {"file", "directory"} and not (path.is_file() or path.is_dir()):
        raise OptimizationPropagationError(f"{field} must reference a regular file or directory: {path}")
    return path


def _load_mapping(value: Any, *, base_dir: Path, field: str) -> tuple[dict[str, Any], str | None]:
    """Load one trusted YAML/JSON scenario and return its source path."""

    if isinstance(value, Mapping):
        return _mapping(value, field), None
    if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
        raise OptimizationPropagationError(f"{field} must be a scenario mapping or a file path.")
    path = _trusted_path(value, base_dir=base_dir, field=field, kind="file")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise OptimizationPropagationError(f"Unable to read {field}: {path}") from exc
    return _mapping(raw, field), str(path)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = _copy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = _copy(value)
    return result


def _scenario_objects(scenario: Mapping[str, Any]) -> dict[str, Any]:
    objects = scenario.get("objects")
    if not isinstance(objects, Mapping):
        raise OptimizationPropagationError("scenario.objects must be an object.")
    return dict(objects)


def _first_satellite(scenario: Mapping[str, Any]) -> str:
    for object_id, object_value in _scenario_objects(scenario).items():
        if isinstance(object_value, Mapping) and object_value.get("enabled", True) and str(
            object_value.get("kind", "satellite")
        ).lower() == "satellite":
            return str(object_id)
    raise OptimizationPropagationError("scenario must contain at least one enabled satellite object.")


def _propagation_kind(scenario: Mapping[str, Any], member: Mapping[str, Any], global_execution: Mapping[str, Any]) -> str:
    explicit = member.get("propagation_kind", member.get("propagator"))
    if explicit is None:
        explicit = global_execution.get("propagation_kind", global_execution.get("propagator"))
    if explicit is not None:
        kind = str(explicit).strip().lower()
        if kind in {"ogp", "general", "sgp4", "sdp4"}:
            return "ogp"
        if kind in {"onp", "numerical", "special"}:
            return "onp"
        raise OptimizationPropagationError(f"Unsupported propagation kind {explicit!r}.")
    for item in _scenario_objects(scenario).values():
        if isinstance(item, Mapping) and str(item.get("propagation_method", "special")).lower() == "general":
            return "ogp"
    return "onp"


def _request(value: Any, *, base_dir: Path, field: str, required: bool) -> dict[str, Any] | None:
    if value is None:
        if required:
            raise OptimizationPropagationError(f"{field} is required.")
        return None
    if isinstance(value, (str, os.PathLike)):
        path = _trusted_path(value, base_dir=base_dir, field=field, kind="file")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise OptimizationPropagationError(f"Unable to read {field}: {path}") from exc
        return _mapping(raw, field)
    return _mapping(value, field)


def _execution_cache_root(cache: Path) -> Path:
    """Choose a native-run root accepted by OEL's config path policy.

    The optimizer's content cache may live anywhere the caller controls, but
    an ordinary simulator config created inside the repository may write only
    below ``outputs``.  Keep run/review artifacts under that approved root
    when the cache is repository-local; external caches retain their adjacent
    config-directory write boundary.  The cache receipts continue to point to
    the immutable execution root in either case.
    """

    repository = Path(__file__).resolve().parents[2]
    outputs = repository / "outputs"
    try:
        cache.relative_to(outputs)
        return cache
    except ValueError:
        pass
    try:
        cache.relative_to(repository)
    except ValueError:
        return cache
    return outputs / "imaging-optimization-cache" / _digest({"cache_root": str(cache)})[:24]


def _normalize_members(config: Mapping[str, Any], base_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if config.get("schema_version") == "oel.imaging_constellation_preparation.v1":
        return _preparation_members(config, base_dir=base_dir)
    members_raw = config.get("members", config.get("scenarios"))
    if not isinstance(members_raw, Sequence) or isinstance(members_raw, (str, bytes)) or not members_raw:
        raise OptimizationPropagationError("config.members must be a non-empty array.")
    if len(members_raw) > _MAX_MEMBERS:
        raise OptimizationPropagationError(f"config.members exceeds the {_MAX_MEMBERS}-member bound.")
    global_execution = _mapping(config.get("execution", {}), "execution")
    top_scenario_value = config.get("scenario", config.get("base_scenario"))
    top_scenario = None
    top_source = None
    if top_scenario_value is not None:
        top_scenario, top_source = _load_mapping(top_scenario_value, base_dir=base_dir, field="scenario")
    top_image = config.get("imaging_request", config.get("imaging"))
    top_quality = config.get("quality_request", config.get("quality"))
    top_object = config.get("object_id")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(members_raw):
        member = _mapping(raw, f"members[{index}]")
        member_id = _identifier(member.get("member_id", member.get("id")), f"members[{index}].member_id")
        if member_id in seen:
            raise OptimizationPropagationError(f"Duplicate member_id {member_id!r}.")
        seen.add(member_id)
        scenario_value = member.get("scenario", member.get("config", top_scenario_value))
        if scenario_value is None:
            raise OptimizationPropagationError(f"members[{index}] has no scenario.")
        scenario, source = _load_mapping(scenario_value, base_dir=base_dir, field=f"members[{index}].scenario")
        if top_scenario is not None and scenario_value is top_scenario_value:
            scenario = _copy(top_scenario)
            source = top_source
        overrides = member.get("scenario_overrides", member.get("overrides"))
        if overrides is not None:
            scenario = _deep_merge(scenario, _mapping(overrides, f"members[{index}].scenario_overrides"))
            source = None
        object_id = member.get("object_id", top_object)
        if object_id is None:
            object_id = _first_satellite(scenario)
        object_id = _identifier(object_id, f"members[{index}].object_id")
        if object_id not in _scenario_objects(scenario):
            raise OptimizationPropagationError(f"members[{index}].object_id {object_id!r} is absent from scenario.objects.")
        imaging = _request(member.get("imaging_request", member.get("imaging", top_image)), base_dir=base_dir,
                           field=f"members[{index}].imaging_request", required=True)
        quality = _request(member.get("quality_request", member.get("quality", top_quality)), base_dir=base_dir,
                           field=f"members[{index}].quality_request", required=False)
        kind = _propagation_kind(scenario, member, global_execution)
        normalized.append({
            "member_id": member_id,
            "object_id": object_id,
            "scenario": scenario,
            "scenario_source": source,
            "imaging_request": imaging,
            "quality_request": quality,
            "propagation_kind": kind,
            "group_id": str(member.get("group_id", "")).strip() or None,
            "scenario_source_digest": hashlib.sha256(_json(scenario).encode()).hexdigest(),
        })
    return normalized, global_execution


def _configure_scenario(scenario: Mapping[str, Any], *, output_dir: Path, kind: str, workers: int | None) -> dict[str, Any]:
    result = _copy(dict(scenario))
    outputs = dict(result.get("outputs", {}) or {})
    outputs["output_dir"] = str(output_dir)
    outputs["mode"] = "save"
    outputs["review"] = {**dict(outputs.get("review", {}) or {}), "enabled": True, "detail": "standard"}
    outputs.setdefault("stats", {"print_summary": False, "save_json": True, "save_csv": False, "save_full_log": False})
    result["outputs"] = outputs
    if kind == "ogp":
        simulator = dict(result.get("simulator", {}) or {})
        execution = dict(simulator.get("execution", {}) or {})
        requested_workers = workers if workers is not None else int(dict(execution.get("ogp_parallelism", {}) or {}).get("workers", 0) or 0)
        if requested_workers > 0:
            execution["ogp_parallelism"] = {"enabled": True, "workers": requested_workers}
            simulator["execution"] = execution
            result["simulator"] = simulator
    return result


def _project_member_scenario(scenario: Mapping[str, Any], *, object_id: str) -> dict[str, Any]:
    """Build an object-local scenario for an independent preparation task.

    The grouped OGP and coupled ONP routes intentionally retain their full
    object set.  An independent member task, however, must not silently
    propagate every other candidate object merely because they shared an
    input template.  Keeping the projection here also makes the campaign
    child's native review store match its member-level trajectory receipt.
    """

    objects = _scenario_objects(scenario)
    if object_id not in objects:
        raise OptimizationPropagationError(f"scenario is missing member object {object_id!r}.")
    result = _copy(dict(scenario))
    result["objects"] = {object_id: _copy(objects[object_id])}
    return result


def _preparation_scenario(group: Mapping[str, Any], *, mode: str, epoch: float,
                           base_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Materialize one backend-neutral preparation group into a scenario.

    The design expander emits native Cartesian states for ONP and native OGP
    mean elements for OGP.  This adapter puts those exact forms into the
    ordinary scenario contract.  It never converts mean elements to a TLE or
    turns a state vector into an unverified catalog product.
    """

    settings = _mapping(group.get("settings", {}), "group.settings")
    propagation_settings = _mapping(settings.get("propagation", {}), "group.settings.propagation")
    template_value = group.get("scenario_template", settings.get("scenario_template", settings.get("scenario")))

    def explicit_setting(*names: str) -> tuple[bool, Any]:
        for name in names:
            if name in settings:
                return True, settings[name]
            if name in propagation_settings:
                return True, propagation_settings[name]
        return False, None

    group_epoch_bound = "epoch_jd_utc" in group or "initial_jd_utc" in group
    settings_epoch_bound, settings_epoch = explicit_setting("epoch_jd_utc", "initial_jd_utc")
    effective_epoch = float(epoch if group_epoch_bound or not settings_epoch_bound else settings_epoch)
    duration_bound, duration_value = explicit_setting("duration_s", "simulation_duration_s")
    cadence_bound, cadence_value = explicit_setting("dt_s", "sample_step_s", "integration_step_s")
    model_bound, model_value = explicit_setting("model", "orbit_model")
    if template_value is None:
        duration = float(duration_value if duration_bound else 3600.0)
        cadence = float(cadence_value if cadence_bound else 60.0)
        orbit_model = str(model_value if model_bound else "two_body") or "two_body"
        scenario: dict[str, Any] = {
            "schema_version": "oel.scenario.v1",
            "scenario_name": f"imaging_optimization_{str(group.get('batch_id', 'group'))[:32]}",
            "scenario_description": "Native constellation optimization preparation run.",
            "metadata": {"owner": "private-oel-imaging-optimization", "support_level": "experimental"},
            "objects": {},
            "simulator": {
                "duration_s": duration,
                "dt_s": cadence,
                "initial_jd_utc": effective_epoch,
                "dynamics": {"orbit": {"model": orbit_model}, "attitude": {"enabled": False},
                             "rocket": {"enabled": False}},
                "termination": {"earth_impact_enabled": False},
            },
            "outputs": {"mode": "save", "review": {"enabled": True, "detail": "standard"},
                        "stats": {"print_summary": False, "save_json": True, "save_csv": False, "save_full_log": False}},
        }
        dynamics = dict(scenario["simulator"].get("dynamics", {}) or {})
        if isinstance(settings.get("dynamics"), Mapping):
            dynamics = _deep_merge(dynamics, settings["dynamics"])
        if isinstance(settings.get("force_model"), Mapping):
            dynamics["orbit"] = _deep_merge(dict(dynamics.get("orbit", {}) or {}), settings["force_model"])
        if isinstance(settings.get("attitude"), Mapping):
            dynamics["attitude"] = _deep_merge(dict(dynamics.get("attitude", {}) or {}), settings["attitude"])
        scenario["simulator"]["dynamics"] = dynamics
    else:
        scenario, _ = _load_mapping(template_value, base_dir=base_dir, field="group.scenario_template")
        scenario = _copy(scenario)
        simulator = dict(scenario.get("simulator", {}) or {})
        # A stage descriptor is authoritative only for settings it actually
        # binds. Preserve a source template's duration, cadence, and model
        # when the descriptor leaves them unspecified, but apply explicit
        # refinement/holdout values instead of silently retaining stale coarse
        # settings. Epoch remains defaultable when the template omitted it.
        if group_epoch_bound or settings_epoch_bound:
            simulator["initial_jd_utc"] = effective_epoch
        else:
            simulator.setdefault("initial_jd_utc", effective_epoch)
        if duration_bound:
            simulator["duration_s"] = float(duration_value)
        if cadence_bound:
            simulator["dt_s"] = float(cadence_value)
        dynamics = dict(simulator.get("dynamics", {}) or {})
        if isinstance(settings.get("dynamics"), Mapping):
            dynamics = _deep_merge(dynamics, settings["dynamics"])
        if isinstance(settings.get("force_model"), Mapping):
            dynamics["orbit"] = _deep_merge(dict(dynamics.get("orbit", {}) or {}), settings["force_model"])
        if isinstance(settings.get("attitude"), Mapping):
            dynamics["attitude"] = _deep_merge(dict(dynamics.get("attitude", {}) or {}), settings["attitude"])
        if model_bound:
            dynamics["orbit"] = _deep_merge(dict(dynamics.get("orbit", {}) or {}), {"model": str(model_value)})
        simulator["dynamics"] = dynamics
        scenario["simulator"] = simulator
    backend_bound, backend = explicit_setting("numeric_backend")
    if mode == "onp" and backend_bound:
        orbit = dict(dynamics.get("orbit", {}) or {})
        orbit["numeric_backend"] = backend
        dynamics["orbit"] = orbit
    objects = dict(scenario.get("objects", {}) or {})
    generated_design = group.get("generated_design") is True
    template_object: Mapping[str, Any] | None = None
    if generated_design:
        satellite_ids = [
            str(object_id)
            for object_id, object_value in objects.items()
            if isinstance(object_value, Mapping)
            and str(object_value.get("kind", "satellite")).lower() == "satellite"
        ]
        requested_template_id = group.get("template_object_id", settings.get("template_object_id"))
        if requested_template_id is not None:
            template_id = _identifier(requested_template_id, "template_object_id")
            if template_id not in satellite_ids:
                raise OptimizationPropagationError(
                    f"template_object_id {template_id!r} must identify a satellite in scenario_template."
                )
        elif len(satellite_ids) > 1:
            raise OptimizationPropagationError(
                "Generated preparation requires template_object_id when scenario_template contains multiple satellites."
            )
        else:
            template_id = satellite_ids[0] if satellite_ids else None
        if template_id is not None:
            template_object = _mapping(objects[template_id], f"scenario_template.objects[{template_id}]")
            # The selected satellite is the generated-member bus/payload
            # template. Other satellites remain explicit coupled context.
            objects.pop(template_id)
    members: list[dict[str, Any]] = []
    for index, raw in enumerate(group.get("members", ())):
        item = _mapping(raw, f"groups.members[{index}]")
        member_id = _identifier(item.get("member_id"), f"groups.members[{index}].member_id")
        descriptor = {"member_id": member_id, **item}
        state: dict[str, Any]
        if "initial_state" in item:
            state = _mapping(item["initial_state"], f"groups.members[{index}].initial_state")
        elif "position_eci_km" in item or "velocity_eci_km_s" in item:
            state = {"position_eci_km": item.get("position_eci_km"), "velocity_eci_km_s": item.get("velocity_eci_km_s")}
        elif "ogp_mean_elements" in item or "mean_elements" in item:
            state = {"ogp_mean_elements": _mapping(item.get("ogp_mean_elements", item.get("mean_elements")),
                                                      f"groups.members[{index}].ogp_mean_elements")}
        elif "tle" in item:
            state = {"tle": _mapping(item["tle"], f"groups.members[{index}].tle")}
        elif "product" in item:
            # Product references are resolved by the member preparation route.
            state = {}
        else:
            raise OptimizationPropagationError(
                f"groups.members[{index}] requires initial_state, position/velocity, ogp_mean_elements, or product."
            )
        if state:
            object_defaults = {
                "kind": "satellite", "enabled": True, "role": "imaging_source",
                "specs": {"mass_kg": float(settings.get("mass_kg", 250.0))},
                "initial_state": state,
                "flight_software": {"stack": "fsw.passive", "hardware_profile": "hardware.passive.v1", "params": {}},
            }
            template = item.get("spacecraft", item.get("object"))
            if template is None and "spacecraft_template" in settings:
                template = settings["spacecraft_template"]
            if template is None and "object_template" in settings:
                template = settings["object_template"]
            if template is None:
                template = template_object or {}
            object_block = (
                _deep_merge(object_defaults, _mapping(template, f"groups.members[{index}].spacecraft"))
                if template is not None else object_defaults
            )
            object_block["initial_state"] = dict(state)
            if isinstance(settings.get("force_models"), Sequence) and not isinstance(settings.get("force_models"), (str, bytes)):
                object_block.setdefault("force_models", _copy(settings["force_models"]))
            if mode == "ogp":
                object_block["propagation_method"] = "general"
                object_block["general"] = {
                    "model": "sgp4", "output_frame": str(settings.get("output_frame", "eci") or "eci"),
                    "numeric_backend": str(settings.get("numeric_backend", "rust") or "rust"),
                }
                if "tle" in state:
                    # Preserve a supplied, checksum-validated TLE.  This is
                    # the catalog path and must not be rewritten as synthetic
                    # mean elements.
                    object_block["initial_state"] = {"tle": dict(state["tle"])}
                else:
                    mean = dict(state.get("ogp_mean_elements", {}) or {})
                    # Generated phases follow the stage start. Catalog elements
                    # retain their own epoch even when the study starts later.
                    simulator_epoch = float(scenario.get("simulator", {}).get("initial_jd_utc", effective_epoch))
                    if item.get("identity_kind") != "catalog" and (group_epoch_bound or settings_epoch_bound):
                        mean["epoch_jd_utc"] = effective_epoch
                    else:
                        mean.setdefault("epoch_jd_utc", simulator_epoch)
                    allowed = {"epoch_jd_utc", "inclination_deg", "raan_deg", "eccentricity", "argp_deg",
                               "mean_anomaly_deg", "mean_motion_rev_per_day", "mean_motion_derivative_rev_per_day2",
                               "mean_motion_second_derivative_rev_per_day3", "bstar", "norad_number", "classification",
                               "international_designator", "epoch_text", "ephemeris_type", "element_number", "revolution_number"}
                    object_block["initial_state"] = {"ogp_mean_elements": {k: v for k, v in mean.items() if k in allowed}}
            elif generated_design:
                # The selected generated ONP route is authoritative even when
                # the spacecraft template came from an OGP/TLE scenario.
                # Replace the object-level selector and remove the OGP-only
                # section before the normal scenario validator sees it.
                object_block["propagation_method"] = "special"
                object_block.pop("general", None)
            # Replace the orbital state without resetting the template's
            # pointing and body rates. An explicit member value takes priority.
            if generated_design:
                initial = object_block["initial_state"]
                template_state = template.get("initial_state") or {}
                for key in ("attitude_quat_bn", "angular_rate_body_rad_s"):
                    if key in state or key in template_state:
                        initial[key] = _copy(state[key] if key in state else template_state[key])
            if generated_design and member_id in objects:
                raise OptimizationPropagationError(
                    f"Generated member {member_id!r} conflicts with an existing scenario object."
                )
            objects[member_id] = object_block
        members.append(descriptor)
    scenario["objects"] = objects
    return scenario, members, settings


def _preparation_members(config: Mapping[str, Any], *, base_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Expand ``oel.imaging_constellation_preparation.v1`` groups."""

    groups = config.get("groups")
    if not isinstance(groups, Sequence) or isinstance(groups, (str, bytes)) or not groups:
        raise OptimizationPropagationError("preparation.groups must be a non-empty array.")
    normalized: list[dict[str, Any]] = []
    execution_global = _mapping(config.get("execution", {}), "execution")
    for group_index, raw_group in enumerate(groups):
        group = _mapping(raw_group, f"groups[{group_index}]")
        mode = str(group.get("mode", "onp") or "onp").strip().lower()
        if mode in {"general", "catalog", "sgp4", "sdp4"}:
            mode = "ogp"
        if mode not in {"onp", "ogp"}:
            raise OptimizationPropagationError(f"groups[{group_index}].mode must be onp or ogp.")
        epoch = float(group.get("epoch_jd_utc", group.get("initial_jd_utc", 2451545.0)))
        scenario, descriptors, settings = _preparation_scenario(group, mode=mode, epoch=epoch, base_dir=base_dir)
        execution = {**execution_global, **dict(group.get("execution", {}) or {}), **dict(settings.get("execution", {}) or {})}
        # ``preparation_config`` emits coupled isolation at the group level
        # because it is a property of the candidate batch, not a campaign
        # worker setting. Carry it into the execution contract before the
        # native grouping decision is made; otherwise two coupled candidates
        # could accidentally share an independent-member cache namespace.
        for key in ("coupled", "onp_coupled"):
            if key in group:
                execution[key] = bool(group[key])
        for key in ("coupled", "onp_coupled", "onp_backend", "campaign_mode", "campaign_backend", "campaign_workers", "ogp_workers"):
            if key in settings and key not in execution:
                execution[key] = settings[key]
        top_image = group.get("imaging_request", settings.get("imaging_request", settings.get("imaging")))
        top_quality = group.get("quality_request", settings.get("quality_request", settings.get("quality")))
        if top_image is None and any(not descriptor.get("product") for descriptor in descriptors):
            raise OptimizationPropagationError(f"groups[{group_index}] must define imaging_request in group or settings.")
        for descriptor in descriptors:
            member_id = str(descriptor["member_id"])
            product = descriptor.get("product")
            image = _request(descriptor.get("imaging_request", descriptor.get("imaging", top_image)),
                             base_dir=base_dir, field=f"groups[{group_index}].imaging_request", required=product is None)
            quality = _request(descriptor.get("quality_request", descriptor.get("quality", top_quality)),
                               base_dir=base_dir, field=f"groups[{group_index}].quality_request", required=False)
            object_id = member_id
            product_path = None
            if product:
                product_path = Path(str(product)).expanduser()
                product_path = _trusted_path(
                    product_path, base_dir=base_dir,
                    field=f"groups[{group_index}] member {member_id!r} product", kind="directory",
                )
            normalized.append({"member_id": member_id, "object_id": object_id, "scenario": scenario,
                               "scenario_source": None, "imaging_request": image, "quality_request": quality,
                               "propagation_kind": mode, "group_id": str(group.get("batch_id", group_index)),
                               "execution": execution,
                               "product": str(product_path) if product_path is not None else None,
                               "scenario_source_digest": hashlib.sha256(_json(scenario).encode()).hexdigest()})
    return normalized, execution_global


def _run_root(payload: Mapping[str, Any], fallback: Path) -> Path:
    summary = payload.get("summary") if isinstance(payload.get("summary"), Mapping) else {}
    for item in (summary.get("review_sqlite_path"), payload.get("review_sqlite_path"), payload.get("output_dir"), summary.get("output_dir")):
        if item:
            path = Path(str(item)).expanduser().resolve()
            if path.name == "run.sqlite" and path.parent.name == "review":
                return path.parent.parent
            if path.is_dir():
                return path
    review = fallback / "review" / "run.sqlite"
    if review.is_file():
        return fallback
    raise OptimizationPropagationError("OEL execution did not publish a review/run.sqlite source.")


def _complete_review_run(path: Path) -> bool:
    """Return true only for a readable, non-empty native review database.

    A failed process can leave the review pathname behind before the run has
    committed all of its tables.  Reusing that pathname would turn a retry
    into a downstream imaging failure and could hide the original run error.
    The integrity check is intentionally small and read-only.  The immutable
    source/config digests are checked again when the derived products are
    validated.
    """

    review = path / "review" / "run.sqlite"
    if not review.is_file() or review.is_symlink():
        return False
    connection = None
    try:
        import sqlite3

        connection = sqlite3.connect(f"file:{review.resolve()}?mode=ro&immutable=1", uri=True)
        connection.execute("PRAGMA query_only=ON")
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            return False
        row = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='time_samples'"
        ).fetchone()
        if row is None:
            return False
        return connection.execute("SELECT COUNT(*) FROM time_samples").fetchone()[0] > 0
    except (OSError, sqlite3.Error):
        return False
    finally:
        if connection is not None:
            connection.close()


def _run_provenance(run_dir: Path, *, object_id: str) -> dict[str, Any]:
    """Read backend and worker facts emitted by the native run."""

    summary_path = run_dir / "master_run_summary.json"
    summary: Mapping[str, Any] = {}
    try:
        value = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(value, Mapping):
            summary = value
    except (OSError, UnicodeError, json.JSONDecodeError):
        pass
    executor = dict(summary.get("executor", {}) or {})
    if not executor:
        runtime_profile = dict(summary.get("runtime_profile", {}) or {})
        executor = dict(runtime_profile.get("executor", {}) or {})
    planner = dict(executor.get("planner", {}) or {})
    object_propagation: dict[str, Any] = {}
    review = run_dir / "review" / "run.sqlite"
    try:
        with sqlite3.connect(f"file:{review.resolve()}?mode=ro&immutable=1", uri=True) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT propagation_method, propagator_family, propagator_name, general_model, "
                "native_frame, output_frame, state_history_frame, frame_transform "
                "FROM object_propagation WHERE object_id=?", (object_id,)
            ).fetchone()
            if row is not None:
                object_propagation = dict(row)
    except (OSError, sqlite3.Error):
        pass
    requested = planner.get("requested_backend") or executor.get("object_step_backend") or "unknown"
    selected = planner.get("selected_backend") or executor.get("object_step_backend") or "unknown"
    selected_workers = planner.get("selected_workers")
    if selected_workers is None:
        selected_workers = executor.get("object_step_workers")
    return {
        "object_id": object_id,
        "backend": str(selected),
        "requested_backend": str(requested),
        "selected_workers": int(selected_workers) if isinstance(selected_workers, (int, float)) else None,
        "ogp_batches": planner.get("ogp_batches", executor.get("ogp_batches")),
        "planner": planner,
        "object_propagation": object_propagation,
    }


def _trajectory_receipt_path(cache_root: Path, key: str) -> Path:
    return cache_root / "trajectories" / key / "trajectory.json"


def _trajectory_receipt_payload(*, key: str, identity: Mapping[str, Any], member: Mapping[str, Any],
                                run_dir: Path, provenance: Mapping[str, Any]) -> dict[str, Any]:
    review = run_dir / "review" / "run.sqlite"
    if not _complete_review_run(run_dir):
        raise OptimizationPropagationError(f"Cannot publish incomplete trajectory review: {review}")
    source_run_id = None
    source_config_sha256 = None
    sample_count = None
    object_state_count = None
    try:
        with sqlite3.connect(f"file:{review.resolve()}?mode=ro&immutable=1", uri=True) as connection:
            row = connection.execute("SELECT run_id, config_sha256 FROM run_metadata LIMIT 1").fetchone()
            if row is not None:
                source_run_id, source_config_sha256 = row
            sample_count = connection.execute("SELECT COUNT(*) FROM time_samples").fetchone()[0]
            object_state_count = connection.execute(
                "SELECT COUNT(*) FROM object_state WHERE object_id=?", (str(member["object_id"]),)
            ).fetchone()[0]
    except (OSError, sqlite3.Error) as exc:
        raise OptimizationPropagationError(f"Trajectory review is missing identity metadata: {review}") from exc
    if not source_run_id or not source_config_sha256:
        raise OptimizationPropagationError(f"Trajectory review is missing run identity metadata: {review}")
    if sample_count < 2 or object_state_count != sample_count:
        raise OptimizationPropagationError(f"Trajectory review does not contain a complete history for {member['object_id']!r}.")
    payload: dict[str, Any] = {
        "schema": TRAJECTORY_SCHEMA,
        "status": "completed",
        "trajectory_key": key,
        "identity_sha256": _digest(identity),
        "engine": identity.get("engine"),
        "member_id": str(member["member_id"]),
        "object_id": str(member["object_id"]),
        "run_dir": str(run_dir.resolve()),
        "review_database": str(review.resolve()),
        "review_database_sha256": _file_digest(review),
        "source_run_id": source_run_id,
        "source_config_sha256": source_config_sha256,
        "sample_count": int(sample_count),
        "object_state_count": int(object_state_count),
        "trajectory_cache_reusable": bool(
            identity.get("external_dependencies", {}).get("cache_reusable", True)
        ),
        "provenance": dict(provenance),
    }
    # Bind the receipt itself to all preceding fields. This detects partial
    # writes and edits before the product cache is consulted.
    payload["receipt_sha256"] = _digest(payload)
    return payload


def _read_trajectory_receipt(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or value.get("schema") != TRAJECTORY_SCHEMA or value.get("status") != "completed":
        return None
    digest = value.get("receipt_sha256")
    unsigned = dict(value)
    unsigned.pop("receipt_sha256", None)
    try:
        valid = isinstance(digest, str) and digest == _digest(unsigned)
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        return None
    return value


def _valid_trajectory(path: Path, *, key: str, identity: Mapping[str, Any], member: Mapping[str, Any]) -> dict[str, Any] | None:
    dependencies = identity.get("external_dependencies", {})
    if isinstance(dependencies, Mapping) and dependencies.get("cache_reusable") is False:
        return None
    expected_reusable = not (isinstance(dependencies, Mapping) and dependencies.get("cache_reusable") is False)
    receipt = _read_trajectory_receipt(path)
    if receipt is None or receipt.get("trajectory_key") != key or receipt.get("identity_sha256") != _digest(identity):
        return None
    if receipt.get("member_id") != member.get("member_id") or receipt.get("object_id") != member.get("object_id"):
        return None
    if receipt.get("trajectory_cache_reusable") is not expected_reusable:
        return None
    run_dir = Path(str(receipt.get("run_dir", "")))
    review = Path(str(receipt.get("review_database", "")))
    if not _complete_review_run(run_dir) or review != (run_dir / "review" / "run.sqlite").resolve():
        return None
    try:
        if _file_digest(review) != receipt.get("review_database_sha256"):
            return None
        with sqlite3.connect(f"file:{review}?mode=ro&immutable=1", uri=True) as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM object_state WHERE object_id=?", (str(member["object_id"]),)
            ).fetchone()[0]
            epochs = connection.execute("SELECT COUNT(*) FROM time_samples").fetchone()[0]
            identity_row = connection.execute("SELECT run_id, config_sha256 FROM run_metadata LIMIT 1").fetchone()
            if (
                identity_row is None
                or not receipt.get("source_run_id")
                or not receipt.get("source_config_sha256")
                or identity_row[0] != receipt.get("source_run_id")
                or identity_row[1] != receipt.get("source_config_sha256")
            ):
                return None
            if count < 2 or count != epochs or count != receipt.get("object_state_count") or epochs != receipt.get("sample_count"):
                return None
    except (OSError, sqlite3.Error):
        return None
    return receipt


def _read_receipt(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or value.get("schema") != PROPAGATION_SCHEMA or value.get("status") != "completed":
        return None
    digest = value.get("receipt_sha256")
    unsigned = dict(value)
    unsigned.pop("receipt_sha256", None)
    try:
        valid = isinstance(digest, str) and digest == _digest(unsigned)
    except (TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        return None
    return value


def _valid_cached(receipt_path: Path, expected: Mapping[str, Any]) -> dict[str, Any] | None:
    if expected.get("trajectory_cache_reusable") is False:
        return None
    receipt = _read_receipt(receipt_path)
    if receipt is None:
        return None
    for key in ("member_id", "object_id", "cache_key", "scenario_sha256", "trajectory_key", "imaging_request_sha256",
                "quality_request_sha256", "trajectory_cache_reusable"):
        if receipt.get(key) != expected.get(key):
            return None
    run_dir = Path(str(receipt.get("run_dir", ""))) if receipt.get("run_dir") else None
    if run_dir is not None and not (run_dir / "review" / "run.sqlite").is_file():
        return None
    if run_dir is None and receipt.get("backend") != "supplied_validated_product":
        return None
    imaging_text = receipt.get("imaging_product_dir")
    quality_text = receipt.get("quality_product_dir")
    if not imaging_text and not quality_text:
        return None
    try:
        imaging_dir = Path(str(imaging_text)) if imaging_text else None
        quality_dir = Path(str(quality_text)) if quality_text else None
        if imaging_dir is not None:
            validate_imaging_product(imaging_dir)
        if quality_dir is not None:
            validate_quality_product(quality_dir)
    except (OSError, ValueError):
        return None
    trajectory_receipt_path = receipt.get("trajectory_receipt")
    if trajectory_receipt_path:
        trajectory_receipt = _read_trajectory_receipt(Path(str(trajectory_receipt_path)))
        if trajectory_receipt is None or trajectory_receipt.get("trajectory_key") != receipt.get("trajectory_key"):
            return None
    try:
        if imaging_text:
            imaging_manifest = Path(str(imaging_text)) / "imaging_manifest.json"
            if hashlib.sha256(imaging_manifest.read_bytes()).hexdigest() != receipt.get("imaging_manifest_sha256"):
                return None
        if quality_text:
            quality_manifest = Path(str(quality_text)) / "quality_manifest.json"
            if hashlib.sha256(quality_manifest.read_bytes()).hexdigest() != receipt.get("quality_manifest_sha256"):
                return None
        if run_dir is not None:
            review = run_dir / "review" / "run.sqlite"
            if hashlib.sha256(review.read_bytes()).hexdigest() != receipt.get("review_database_sha256"):
                return None
    except OSError:
        return None
    return receipt


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(dict(value), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _one_member(member: Mapping[str, Any], *, scenario: Mapping[str, Any], group_root: Path, cache_root: Path,
                execution: Mapping[str, Any], group_kind: str, run_payload: Mapping[str, Any] | None = None,
                run_dir: Path | None = None, campaign_provenance: Mapping[str, Any] | None = None) -> dict[str, Any]:
    member_id = str(member["member_id"])
    product_reference = member.get("product")
    if product_reference:
        product = Path(str(product_reference)).resolve()
        identity = {"schema": PROPAGATION_SCHEMA, "member_id": member_id, "product": str(product),
                    "product_sha256": hashlib.sha256(product.read_bytes()).hexdigest() if product.is_file() else ""}
        cache_key = _digest(identity)
        destination = cache_root / cache_key
        receipt_path = destination / _CACHE_RECEIPT
        expected = {"member_id": member_id, "object_id": member_id, "cache_key": cache_key,
                    "scenario_sha256": hashlib.sha256(_json(scenario).encode()).hexdigest(),
                    "trajectory_key": "", "imaging_request_sha256": "", "quality_request_sha256": "",
                    "trajectory_cache_reusable": True}
        cached = _valid_cached(receipt_path, expected)
        if cached is not None:
            return cached
        try:
            validate_quality_product(product)
            quality_dir = product
            image_dir = None
        except (OSError, ValueError):
            validate_imaging_product(product)
            quality_dir = None
            image_dir = product
        destination.mkdir(parents=True, exist_ok=True)
        receipt = {
            "schema": PROPAGATION_SCHEMA, "status": "completed", **expected,
            "object_id": member_id, "propagation_kind": group_kind,
            "backend": "supplied_validated_product", "run_dir": None, "review_database": None,
            "review_database_sha256": None,
            "imaging_product_dir": str(image_dir) if image_dir else None,
            "quality_product_dir": str(quality_dir) if quality_dir else None,
            "imaging_manifest_sha256": hashlib.sha256((image_dir / "imaging_manifest.json").read_bytes()).hexdigest() if image_dir else None,
            "quality_manifest_sha256": hashlib.sha256((quality_dir / "quality_manifest.json").read_bytes()).hexdigest() if quality_dir else None,
            "source_payload": {"product_reference": str(product)},
        }
        receipt["receipt_sha256"] = _digest(receipt)
        _atomic_json(receipt_path, receipt)
        return receipt
    imaging_request = _copy(member["imaging_request"])
    quality_request = _copy(member["quality_request"]) if member.get("quality_request") is not None else None
    object_id = str(member["object_id"])
    imaging_request["object_id"] = object_id
    if quality_request is not None:
        quality_request.setdefault("analysis_id", f"{imaging_request['analysis_id']}_quality")
    trajectory_key, trajectory_identity = _trajectory_key(
        scenario, object_id=object_id, kind=group_kind, execution=execution,
    )
    scenario_sha = hashlib.sha256(_json(scenario).encode()).hexdigest()
    image_sha = _digest(imaging_request)
    quality_sha = _digest(quality_request) if quality_request is not None else ""
    imaging_implementation = _imaging_identity()
    quality_implementation = _quality_identity() if quality_request is not None else None
    physics_identity = {
        "schema": PROPAGATION_SCHEMA,
        "trajectory": trajectory_key,
        "engine": _engine_identity(),
        "imaging_engine": imaging_implementation,
        "quality_engine": quality_implementation,
        "imaging": image_sha,
        "quality": quality_sha,
        "member_id": member_id,
        "object_id": member["object_id"],
        "kind": group_kind,
    }
    cache_key = _digest(physics_identity)
    destination = cache_root / "members" / cache_key
    receipt_path = destination / _CACHE_RECEIPT
    expected = {"member_id": member_id, "object_id": object_id, "cache_key": cache_key, "scenario_sha256": scenario_sha,
                "trajectory_key": trajectory_key, "imaging_request_sha256": image_sha,
                "quality_request_sha256": quality_sha,
                "trajectory_cache_reusable": bool(
                    trajectory_identity.get("external_dependencies", {}).get("cache_reusable", True)
                )}
    cached = _valid_cached(receipt_path, expected)
    if cached is not None:
        return cached
    destination.mkdir(parents=True, exist_ok=True)
    trajectory_receipt_path = _trajectory_receipt_path(cache_root, trajectory_key)
    trajectory_receipt = _valid_trajectory(
        trajectory_receipt_path, key=trajectory_key, identity=trajectory_identity, member=member,
    )
    if run_dir is None and trajectory_receipt is not None:
        run_dir = Path(str(trajectory_receipt["run_dir"]))
    if run_dir is None:
        run_dir = group_root / "run"
        group_root.mkdir(parents=True, exist_ok=True)
        # A completed trajectory is a separate cache layer from the derived
        # imaging and quality products. Reuse it when a later request changes
        # only the sensor thresholds, target set, or review cadence.
        dependencies = trajectory_identity.get("external_dependencies", {})
        trajectory_reusable = not (
            isinstance(dependencies, Mapping) and dependencies.get("cache_reusable") is False
        )
        if not trajectory_reusable or not _complete_review_run(run_dir):
            config_path = group_root / "scenario.yaml"
            run_scenario = scenario
            if not (execution.get("coupled") or execution.get("onp_coupled")):
                run_scenario = _project_member_scenario(scenario, object_id=object_id)
            configured = _configure_scenario(run_scenario, output_dir=run_dir.resolve(), kind=group_kind,
                                             workers=int(execution.get("ogp_workers", 0) or 0) or None)
            config_path.write_text(yaml.safe_dump(configured, sort_keys=False), encoding="utf-8")
            # The ordinary simulator validator and execution service own all
            # physics, plugins, review-store writing, and source identity checks.
            run_payload = run_simulation_config_file(config_path)
            run_dir = _run_root(run_payload, run_dir)
        else:
            run_payload = {"summary": {"review_sqlite_path": str(run_dir / "review" / "run.sqlite")}}
    elif run_payload is None:
        run_payload = {"summary": {"review_sqlite_path": str(run_dir / "review" / "run.sqlite")}}
    if trajectory_receipt is None:
        provenance = _run_provenance(run_dir, object_id=object_id)
        trajectory_receipt = _trajectory_receipt_payload(
            key=trajectory_key, identity=trajectory_identity, member=member,
            run_dir=run_dir, provenance=provenance,
        )
        _atomic_json(trajectory_receipt_path, trajectory_receipt)
    else:
        provenance = dict(trajectory_receipt.get("provenance", {}) or {})
    if group_kind == "ogp":
        execution_route = "ogp_grouped_native_history" if int(provenance.get("selected_workers") or 1) > 1 else "ogp_native_history"
    elif execution.get("coupled") or execution.get("onp_coupled"):
        execution_route = "onp_coupled_native_run"
    elif campaign_provenance:
        execution_route = "onp_campaign"
    else:
        execution_route = "onp_member"
    image_identity: dict[str, Any] = {
        "schema": PROPAGATION_SCHEMA,
        "trajectory": trajectory_key,
        "imaging": imaging_request,
        "engine": imaging_implementation,
    }
    # An unresolved external dependency deliberately cannot make a stable
    # trajectory key. Bind derived products to the exact review bytes for that
    # case; otherwise a changed plugin/resource could leave an old imaging
    # product under the same non-reusable trajectory key.
    if not expected["trajectory_cache_reusable"]:
        image_identity["review_database_sha256"] = trajectory_receipt.get("review_database_sha256")
    image_key = _digest(image_identity)
    image_dir = cache_root / "imaging" / image_key
    image_manifest = image_dir / "imaging_manifest.json"
    if image_manifest.is_file():
        try:
            validate_imaging_product(image_dir)
            image_product = image_dir.resolve()
        except (OSError, ValueError):
            image_product = None
    else:
        image_product = None
    if image_product is None:
        image_result = derive_imaging(str(run_dir), imaging_request, output_dir=str(image_dir))
        image_product = Path(str(image_result["product_dir"])).resolve()
        validate_imaging_product(image_product)
    quality_product: Path | None = None
    quality_key = None
    if quality_request is not None:
        quality_key = _digest({"schema": PROPAGATION_SCHEMA, "trajectory": trajectory_key,
                               "imaging_manifest": _file_digest(image_product / "imaging_manifest.json"),
                               "quality": quality_request, "engine": quality_implementation})
        quality_dir = cache_root / "quality" / quality_key
        if (quality_dir / "quality_manifest.json").is_file():
            try:
                validate_quality_product(quality_dir)
                quality_product = quality_dir.resolve()
            except (OSError, ValueError):
                quality_product = None
        if quality_product is None:
            quality_result = derive_imaging_intervals(
                str(run_dir), str(image_product), quality_request,
                output_dir=str(quality_dir),
            )
            quality_product = Path(str(quality_result["product_dir"])).resolve()
            validate_quality_product(quality_product)
    receipt = {
        "schema": PROPAGATION_SCHEMA,
        "status": "completed",
        **expected,
        "object_id": object_id,
        "propagation_kind": group_kind,
        # ``backend`` reports the engine's observed backend.  The route is
        # recorded separately so a serial engine run is never mislabeled as a
        # campaign or native-thread execution.
        "backend": str(provenance.get("backend", "unknown")),
        "execution_route": execution_route,
        "run_dir": str(run_dir.resolve()),
        "review_database": str((run_dir / "review" / "run.sqlite").resolve()),
        "review_database_sha256": hashlib.sha256((run_dir / "review" / "run.sqlite").read_bytes()).hexdigest(),
        "imaging_product_dir": str(image_product),
        "quality_product_dir": str(quality_product) if quality_product else None,
        "imaging_cache_key": image_key,
        "quality_cache_key": quality_key,
        "trajectory_receipt": str(trajectory_receipt_path.resolve()),
        "provenance": provenance,
        "campaign_provenance": dict(campaign_provenance or {}),
        "imaging_implementation": imaging_implementation,
        "quality_implementation": quality_implementation,
        "imaging_manifest_sha256": hashlib.sha256((image_product / "imaging_manifest.json").read_bytes()).hexdigest(),
        "quality_manifest_sha256": hashlib.sha256((quality_product / "quality_manifest.json").read_bytes()).hexdigest() if quality_product else None,
        "source_payload": {"scenario_source": member.get("scenario_source"), "group_id": member.get("group_id")},
    }
    receipt["receipt_sha256"] = _digest(receipt)
    _atomic_json(receipt_path, receipt)
    return receipt


def _run_onp_campaign(group: Sequence[Mapping[str, Any]], *, scenario: Mapping[str, Any],
                      group_root: Path, execution: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Run independent ONP members through OEL's config-queue campaign.

    The campaign runner owns worker selection, validation, cancellation and
    per-run review boundaries.  This helper only creates the already-normalized
    child scenario files and maps the runner's returned output directories back
    to immutable member IDs.
    """

    from sim.execution import run_config_campaign

    config_root = group_root / "campaign-configs"
    config_root.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, str]] = []
    member_paths: dict[str, Path] = {}
    for member in group:
        member_id = str(member["member_id"])
        output = config_root / "runs" / member_id
        child_scenario = _project_member_scenario(scenario, object_id=str(member["object_id"]))
        child = _configure_scenario(child_scenario, output_dir=output.resolve(), kind="onp", workers=None)
        child_path = config_root / f"{member_id}.yaml"
        child_path.write_text(yaml.safe_dump(child, sort_keys=False), encoding="utf-8")
        runs.append({"name": member_id, "config": str(child_path)})
        member_paths[member_id] = output
    campaign = {
        "name": f"oel_imaging_{group_root.name}",
        "description": "Private constellation optimization ONP member campaign.",
        "runs": runs,
        "execution": {
            "mode": str(execution.get("campaign_mode", "serial") or "serial"),
            "backend": str(execution.get("campaign_backend", "process_pool") or "process_pool"),
            "max_workers": int(execution.get("campaign_workers", 0) or 0),
            "validate_first": True,
            "stop_on_failure": bool(execution.get("campaign_stop_on_failure", False)),
        },
        "outputs": {"root": str((group_root / "campaign").resolve()), "include_payloads": False},
    }
    campaign_path = group_root / "campaign.yaml"
    campaign_path.write_text(yaml.safe_dump(campaign, sort_keys=False), encoding="utf-8")
    payload = run_config_campaign(campaign_path, backend=campaign["execution"]["backend"])
    failures = [item for item in payload.get("runs", []) if item.get("status") != "passed"]
    if failures:
        detail = "; ".join(f"{item.get('name')}: {item.get('error', 'failed')}" for item in failures)
        raise OptimizationPropagationError(f"ONP campaign failed: {detail}")
    campaign_execution = dict(payload.get("execution", {}) or {})
    output_dirs: dict[str, dict[str, Any]] = {}
    for item in payload.get("runs", []):
        member_id = str(item.get("name", ""))
        summary = item.get("summary") if isinstance(item.get("summary"), Mapping) else {}
        output_text = summary.get("output_dir") or member_paths.get(member_id)
        if not output_text:
            raise OptimizationPropagationError(f"ONP campaign did not return output for member {member_id!r}.")
        output_dirs[member_id] = {
            "run_dir": _run_root(
                {"summary": {"output_dir": str(output_text)}}, Path(str(output_text)).resolve()
            ),
            "campaign_provenance": {
                "mode": campaign_execution.get("mode"),
                "requested_mode": campaign_execution.get("requested_mode"),
                "parallel_backend": campaign_execution.get("parallel_backend"),
                "parallel_workers": campaign_execution.get("parallel_workers"),
                "parallel_fallback_reason": campaign_execution.get("parallel_fallback_reason"),
            },
        }
    return output_dirs


def prepare_members(config: Mapping[str, Any], *, base_dir: str | Path = ".", cache_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Execute native trajectories and return validated per-member products.

    ``base_dir`` resolves relative scenario/request paths.  ``cache_dir`` is
    content-addressed and may be reused between optimizer checkpoints.  The
    returned value is keyed by the exact user-provided ``member_id`` and each
    value contains the quality product path, source run identity, and backend
    receipt.  Missing ``quality_request`` returns a validated imaging product
    with ``quality_product_dir`` set to ``None``.
    """

    raw = _mapping(config, "optimization propagation config")
    base = Path(base_dir).expanduser().resolve()
    # Generated design candidates arrive as the backend-neutral preparation
    # packet. Fixed member products and explicit scenario campaigns retain the
    # historical ``members`` route. Keeping the two contracts distinct makes
    # the native state construction visible in the receipt and avoids treating
    # a design descriptor as an already-propagated scenario.
    if "groups" in raw and "members" not in raw:
        members, execution = _preparation_members(raw, base_dir=base)
    else:
        members, execution = _normalize_members(raw, base)
    cache = Path(cache_dir).expanduser().resolve() if cache_dir is not None else base / "optimization-cache"
    cache.mkdir(parents=True, exist_ok=True)
    execution_cache = _execution_cache_root(cache)
    execution_cache.mkdir(parents=True, exist_ok=True)
    # Explicit route is intentionally visible in receipts.  It does not alter
    # the underlying propagation model; OGP grouping is achieved by sharing a
    # native multi-object scenario, while ONP keeps one member run per campaign
    # task to preserve object-local integrator state and failure boundaries.
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for member in members:
        key = (member["scenario_source_digest"], member.get("group_id") or "")
        groups[key].append(member)
    output: dict[str, dict[str, Any]] = {}
    for group_index, group in enumerate(groups.values()):
        scenario = group[0]["scenario"]
        kind = group[0]["propagation_kind"]
        group_execution = dict(group[0].get("execution", {}) or {})
        if not group_execution:
            group_execution = execution
        if any(item["propagation_kind"] != kind for item in group):
            raise OptimizationPropagationError("Members sharing a grouped scenario must use one propagation family.")
        group_root = execution_cache / "runs" / f"group-{group_index:04d}-{group[0]['scenario_source_digest'][:16]}"
        group_root.mkdir(parents=True, exist_ok=True)
        run_dir = None
        payload = None
        coupled_onp = bool(group_execution.get("coupled") or group_execution.get("onp_coupled"))
        trajectory_records: dict[str, dict[str, Any]] = {}
        missing_members: list[dict[str, Any]] = []
        unreusable_members: set[str] = set()
        for member in group:
            trajectory_key, trajectory_identity = _trajectory_key(
                scenario, object_id=str(member["object_id"]), kind=kind, execution=group_execution,
            )
            dependencies = trajectory_identity.get("external_dependencies", {})
            if isinstance(dependencies, Mapping) and dependencies.get("cache_reusable") is False:
                unreusable_members.add(str(member["member_id"]))
            cached_trajectory = _valid_trajectory(
                _trajectory_receipt_path(cache, trajectory_key),
                key=trajectory_key,
                identity=trajectory_identity,
                member=member,
            )
            if cached_trajectory is None:
                missing_members.append(member)
            else:
                trajectory_records[str(member["member_id"])] = cached_trajectory
        grouped_route = (kind == "ogp" and len(group) > 1) or (kind == "onp" and coupled_onp)
        if grouped_route and (not all(item.get("product") for item in missing_members) or unreusable_members):
            run_dir = group_root / "run"
            if unreusable_members or not _complete_review_run(run_dir):
                configured = _configure_scenario(scenario, output_dir=run_dir.resolve(), kind=kind,
                                                 workers=int(group_execution.get("ogp_workers", 0) or 0) or None)
                config_path = group_root / "scenario.yaml"
                config_path.write_text(yaml.safe_dump(configured, sort_keys=False), encoding="utf-8")
                payload = run_simulation_config_file(config_path)
                run_dir = _run_root(payload, run_dir)
            # A grouped run is authoritative only if every requested object is
            # represented in the source review store.  The imaging loader will
            # give a precise error for any missing object below.
        campaign_dirs: dict[str, dict[str, Any]] | None = None
        requested_onp_backend = str(group_execution.get("onp_backend", "") or "").strip().lower()
        default_campaign = not requested_onp_backend and len(missing_members) > 1
        if (kind == "onp" and missing_members and not all(item.get("product") for item in missing_members)
                and not coupled_onp
                and (requested_onp_backend == "campaign" or default_campaign)):
            campaign_dirs = _run_onp_campaign(missing_members, scenario=scenario, group_root=group_root, execution=group_execution)
        for member in group:
            # Keep standalone run roots visibly bound to the orbit identity,
            # not merely to the source scenario.  A sensor/quality change can
            # therefore reuse the native run, while an orbital-state change
            # receives a new run root even when the scenario filename and
            # member id happen to stay the same.  Grouped runs retain their
            # shared root because the complete trajectory receipt is the
            # authoritative member-level boundary there.
            member_trajectory_key, _ = _trajectory_key(
                scenario, object_id=str(member["object_id"]), kind=kind, execution=group_execution,
            )
            member_group_root = (
                group_root
                if run_dir is not None
                else execution_cache / "runs" / f"{member['member_id']}-{member_trajectory_key[:16]}"
            )
            member_run_dir = run_dir
            cached_trajectory = trajectory_records.get(str(member["member_id"]))
            if cached_trajectory is not None:
                member_run_dir = Path(str(cached_trajectory["run_dir"]))
            if campaign_dirs is not None:
                member_run_dir = campaign_dirs[str(member["member_id"])]["run_dir"]
            receipt = _one_member(member, scenario=scenario, group_root=member_group_root, cache_root=cache,
                                  execution=group_execution, group_kind=kind, run_payload=payload, run_dir=member_run_dir,
                                  campaign_provenance=(campaign_dirs or {}).get(str(member["member_id"]), {}).get("campaign_provenance"))
            output[str(member["member_id"])] = receipt
    return output


__all__ = ["PROPAGATION_SCHEMA", "OptimizationPropagationError", "prepare_members"]
