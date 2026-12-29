"""User-owned OEL workspace manifests, audits, and explicit migrations."""

from __future__ import annotations

import difflib
import json
import re
import shutil
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping

import yaml

from sim.project_version import installed_project_version, source_project_version
from sim.schema_versions import LEGACY_SCENARIO_SCHEMA_VERSION, SCENARIO_SCHEMA_VERSION

from .contracts import (
    COMPATIBILITY_REPORT_SCHEMA,
    COMPATIBILITY_STATUSES,
    MIGRATION_PLAN_SCHEMA,
    TEMPLATE_MANIFEST_SCHEMA,
    WORKSPACE_SCHEMA,
    ContractError,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    validate_release_manifest,
    validate_version,
    version_satisfies,
    version_tuple,
)
from .state import StateLock, atomic_write_json, atomic_write_text, read_state

WORKSPACE_FILENAME = "oel-workspace.yaml"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# Source checkouts declare X.Y.Z.devN. Keep these identities out of the
# shared release, channel and managed-installation version grammar.
_NUMBER = r"(?:0|[1-9][0-9]*)"
_DEVELOPMENT_VERSION = re.compile(rf"({_NUMBER}\.{_NUMBER}\.{_NUMBER})\.dev{_NUMBER}")


def _development_core(version: str) -> str | None:
    match = _DEVELOPMENT_VERSION.fullmatch(version)
    return match[1] if match else None


def _workspace_version(value: Any, *, label: str) -> str:
    if isinstance(value, str) and _development_core(value):
        return value
    return validate_version(value, label=label)


def _workspace_satisfies(version: str, requirement: str) -> bool:
    core = _development_core(version)
    if core is None or requirement in ("", "*"):
        return version_satisfies(version, requirement)
    # Numeric bounds use the same dotted core as preview/build labels.
    # A source pin must name the entire identity, even for dev0.
    for clause in map(str.strip, requirement.split(",")):
        if clause.startswith(("<", ">")):
            if not version_satisfies(core, clause):
                return False
        elif clause and clause.removeprefix("==").strip() != version:
            return False
    return True


def _default_engine_requirement(version: str) -> str:
    parts = version_tuple(_development_core(version) or version)
    if len(parts) < 2:
        return f"=={version}"
    return f">={parts[0]}.{parts[1]},<{parts[0]}.{parts[1] + 3}"


def _inside(path: Path, root: Path, *, label: str, must_exist: bool = True) -> Path:
    lexical = path.expanduser()
    try:
        relative = lexical.relative_to(root)
    except ValueError:
        relative = None
    if relative is not None:
        current = root
        for part in relative.parts:
            current = current / part
            # ``Path.exists()`` is deliberately not part of this guard: a
            # dangling link is still a routing decision and must be rejected
            # before resolution.
            if current.is_symlink():
                if current == lexical:
                    raise ContractError(f"{label} may not be a symbolic link: {path}")
                raise ContractError(f"{label} may not contain symbolic links: {path}")
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ContractError(f"{label} must remain inside the workspace: {path}") from exc
    if must_exist and not resolved.exists():
        raise ContractError(f"{label} does not exist: {resolved}")
    return resolved


def _workspace_relative_path(text: str, root: Path, *, label: str) -> Path:
    relative = Path(text)
    windows = PureWindowsPath(text)
    if relative.is_absolute() or windows.anchor or ".." in relative.parts or ".." in windows.parts:
        raise ContractError(f"Workspace {label} must be a relative path without parent components: {text}")
    return _inside(root / relative, root, label=label, must_exist=False).relative_to(root)


def workspace_manifest_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.name == WORKSPACE_FILENAME else path / WORKSPACE_FILENAME


def load_workspace(value: str | Path) -> dict[str, Any]:
    manifest_path = workspace_manifest_path(value).expanduser()
    if manifest_path.is_symlink():
        raise ContractError(f"Workspace manifest may not be a symbolic link: {manifest_path}")
    manifest_path = manifest_path.resolve()
    try:
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Workspace manifest missing: {manifest_path}. "
            "Use an existing OEL workspace or run 'oel workspace init <empty-directory>' to create one."
        ) from exc
    except yaml.YAMLError as exc:
        raise ContractError(f"Workspace manifest YAML is invalid: {exc}") from exc
    if not isinstance(raw, dict):
        raise ContractError("Workspace manifest must contain a mapping/object.")
    return validate_workspace_manifest(raw, root=manifest_path.parent)


def validate_workspace_manifest(value: Mapping[str, Any], *, root: str | Path) -> dict[str, Any]:
    workspace_root = Path(root).expanduser().resolve()
    allowed = {"schema_version", "workspace_id", "created_with", "engine", "contracts", "paths", "dependencies", "policy"}
    unknown = sorted(str(key) for key in value if str(key) not in allowed)
    if unknown:
        raise ContractError(f"Workspace manifest has unsupported field(s): {', '.join(unknown)}.")
    required = {"schema_version", "workspace_id", "created_with", "engine", "contracts", "paths", "dependencies", "policy"}
    missing = sorted(required - set(value))
    if missing:
        raise ContractError(f"Workspace manifest is missing field(s): {', '.join(missing)}.")
    if value["schema_version"] != WORKSPACE_SCHEMA:
        raise ContractError(f"Workspace schema_version must be {WORKSPACE_SCHEMA!r}.")
    workspace_id = str(value["workspace_id"] or "").strip()
    if not workspace_id or not workspace_id.replace("_", "").replace("-", "").isalnum():
        raise ContractError("workspace_id must contain letters, digits, underscores, or hyphens.")
    engine = value["engine"]
    contracts = value["contracts"]
    paths = value["paths"]
    dependencies = value["dependencies"]
    policy = value["policy"]
    if not all(isinstance(item, Mapping) for item in (engine, contracts, paths, dependencies, policy)):
        raise ContractError("Workspace engine, contracts, paths, dependencies, and policy must be objects.")
    locked_version = _workspace_version(engine.get("locked_version"), label="engine.locked_version")
    created_with = _workspace_version(value["created_with"], label="created_with")
    channel = engine.get("channel", "stable")
    if not isinstance(channel, str) or channel not in {"stable", "preview"}:
        raise ContractError("Workspace engine.channel must be 'stable' or 'preview'.")
    requirement = str(engine.get("requirement", f"=={locked_version}") or "").strip()
    if not _workspace_satisfies(locked_version, requirement):
        raise ContractError(f"Locked engine {locked_version} does not satisfy engine.requirement {requirement!r}.")
    resolved_paths: dict[str, str] = {}
    legacy_paths: dict[str, str] = {}
    for key in ("configs", "flight_software", "tests", "outputs"):
        text = str(paths.get(key, "") or "").strip()
        if not text:
            raise ContractError(f"Workspace paths.{key} must be non-empty.")
        relative = _workspace_relative_path(text, workspace_root, label=f"paths.{key}")
        resolved_paths[key] = relative.as_posix()
        legacy_paths[key] = str(relative)
    lock_text = str(dependencies.get("lock", "") or "").strip()
    lock_path = _workspace_relative_path(lock_text, workspace_root, label="dependencies.lock").as_posix() if lock_text else ""
    network = policy.get("network", "explicit_only")
    if not isinstance(network, str) or network not in {"disabled", "explicit_only"}:
        raise ContractError("Workspace policy.network must be 'disabled' or 'explicit_only'.")
    trust_user_code = policy.get("trust_user_code", False)
    if not isinstance(trust_user_code, bool):
        raise ContractError("Workspace policy.trust_user_code must be a boolean true/false value.")
    normalized = {
        "schema_version": WORKSPACE_SCHEMA,
        "workspace_id": workspace_id,
        "created_with": created_with,
        "engine": {
            "channel": channel,
            "requirement": requirement,
            "locked_version": locked_version,
        },
        "contracts": {
            "scenario": str(contracts.get("scenario", SCENARIO_SCHEMA_VERSION)),
            "fsw": str(contracts.get("fsw", "oel.fsw.boundary.v2")),
            "candidate": str(contracts.get("candidate", "oel.fswdk.candidate.v1")),
        },
        "paths": resolved_paths,
        "dependencies": {"lock": lock_path},
        "policy": {
            "network": network,
            "trust_user_code": trust_user_code,
        },
        "root": str(workspace_root),
        "manifest_path": str(workspace_root / WORKSPACE_FILENAME),
    }
    # v1 evidence uses native path separators and the original lock spelling.
    # Continue binding existing audit and migration receipts to that identity.
    identity = {key: item for key, item in normalized.items() if key not in {"root", "manifest_path"}}
    identity.update(paths=legacy_paths, dependencies={"lock": lock_text})
    normalized["manifest_sha256"] = sha256_bytes(canonical_json_bytes(identity))
    return normalized


def _workspace_template_config(source: Path, *, quickstart: bool = False) -> str:
    label = "Quickstart config" if quickstart else "Example config"
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ContractError(f"{label} YAML is invalid: {source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ContractError(f"{label} must contain a mapping/object.")
    raw["schema_version"] = SCENARIO_SCHEMA_VERSION
    if quickstart:
        outputs = raw.setdefault("outputs", {})
        if not isinstance(outputs, dict):
            raise ContractError("Quickstart config outputs must contain a mapping/object.")
        outputs["output_dir"] = "outputs/quickstart_5min"
    return yaml.safe_dump(raw, sort_keys=False)


def _workspace_identifier(root: Path, workspace_id: str | None) -> str:
    if workspace_id:
        return workspace_id
    identifier = "".join(character if character.isalnum() else "_" for character in root.name.lower())
    return identifier if identifier.strip("_") else "oel_workspace"


def init_workspace(
    destination: str | Path,
    *,
    workspace_id: str | None = None,
    engine_version: str | None = None,
    engine_requirement: str | None = None,
    quickstart_config: str | Path | None = None,
    example_configs: tuple[str | Path, ...] = (),
) -> dict[str, Any]:
    root = Path(destination).expanduser().resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Refusing to initialize a non-empty workspace: {root}")
    version = engine_version or source_project_version() or installed_project_version() or "0.0.0"
    _workspace_version(version, label="engine version")
    identifier = _workspace_identifier(root, workspace_id)
    manifest = {
        "schema_version": WORKSPACE_SCHEMA,
        "workspace_id": identifier,
        "created_with": version,
        "engine": {
            "channel": "stable",
            "requirement": engine_requirement or _default_engine_requirement(version),
            "locked_version": version,
        },
        "contracts": {
            "scenario": SCENARIO_SCHEMA_VERSION,
            "fsw": "oel.fsw.boundary.v2",
            "candidate": "oel.fswdk.candidate.v1",
        },
        "paths": {"configs": "configs", "flight_software": "fsw", "tests": "tests", "outputs": "outputs"},
        "dependencies": {"lock": "requirements.lock"},
        "policy": {"network": "explicit_only", "trust_user_code": False},
    }
    validate_workspace_manifest(manifest, root=root)
    from .resources import agent_bootstrap_text

    template_files = {"AGENTS.md": agent_bootstrap_text()}
    if quickstart_config is not None:
        source = Path(quickstart_config).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Quickstart config was not found: {source}")
        template_files["configs/quickstart_5min.yaml"] = _workspace_template_config(source, quickstart=True)
    for example in example_configs:
        source = Path(example).expanduser().resolve()
        relative = f"configs/{source.name}"
        if relative in template_files:
            raise FileExistsError(f"Workspace template config names must be unique: {source.name}")
        template_files[relative] = _workspace_template_config(source)

    for relative in ("configs", "fsw", "tests", "outputs", ".oel/compatibility", ".oel/migrations", ".oel/receipts"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    atomic_write_text(root / WORKSPACE_FILENAME, yaml.safe_dump(manifest, sort_keys=False))
    atomic_write_text(root / "requirements.lock", "# Workspace-specific dependencies. Keep hashes when adding packages.\n")
    generated = []
    for relative, content in template_files.items():
        target = root / relative
        if target.exists():
            raise FileExistsError(f"Workspace template target already exists: {target}")
        atomic_write_text(target, content)
        generated.append({"path": relative, "sha256": sha256_file(target), "user_editable": True})
    template = {
        "schema_version": TEMPLATE_MANIFEST_SCHEMA,
        "template_id": "oel.workspace.default.v1",
        "template_version": "1",
        "oel_version": version,
        "generated_at": utc_now(),
        "parameters": {"workspace_id": identifier},
        "files": generated,
    }
    atomic_write_json(root / ".oel" / "template-manifest.json", template)
    return {"schema_version": "oel.workspace-init-receipt.v1", "status": "ready", "workspace": load_workspace(root)}


def register_workspace(
    value: str | Path,
    *,
    registry_path: str | Path,
    lock_path: str | Path | None = None,
) -> dict[str, Any]:
    registry_target = Path(registry_path)
    transaction_lock = Path(lock_path) if lock_path is not None else registry_target.parent / "update.lock"
    with StateLock(transaction_lock, operation="register-workspace"):
        return _register_workspace_unlocked(value, registry_path=registry_target)


def _register_workspace_unlocked(value: str | Path, *, registry_path: str | Path) -> dict[str, Any]:
    workspace = load_workspace(value)
    registry = _workspace_registry_slot(registry_path, workspace_id=workspace["workspace_id"], root=Path(workspace["root"]))
    items = dict(registry.get("workspaces", {}) or {})
    items[workspace["workspace_id"]] = {
        "path": workspace["root"],
        "manifest_sha256": workspace["manifest_sha256"],
        "locked_version": workspace["engine"]["locked_version"],
        "registered_at": utc_now(),
    }
    registry["schema_version"] = "oel.workspace-registry.v1"
    registry["workspaces"] = items
    atomic_write_json(registry_path, registry)
    return {"status": "ready", "workspace_id": workspace["workspace_id"], "path": workspace["root"]}


def _workspace_registry_slot(registry_path: str | Path, *, workspace_id: str, root: Path) -> dict[str, Any]:
    registry = read_state(registry_path, default={"schema_version": "oel.workspace-registry.v1", "workspaces": {}})
    entries = registry.get("workspaces", {})
    if not isinstance(entries, Mapping):
        raise ContractError("Workspace registry has a malformed workspaces mapping.")
    if workspace_id in entries:
        entry = entries[workspace_id]
        path = entry.get("path") if isinstance(entry, Mapping) else None
        if not isinstance(path, str) or not path.strip():
            raise ContractError(f"Workspace registry entry {workspace_id!r} is malformed and cannot be updated safely.")
        try:
            registered_root = Path(path).expanduser().resolve()
        except OSError as exc:
            raise ContractError(f"Workspace registry entry {workspace_id!r} has an unsafe path.") from exc
        if registered_root != root:
            raise ContractError(f"Workspace ID {workspace_id!r} is already registered to another directory. Choose a distinct workspace ID.")
    return registry


def registered_workspace_versions(registry: Mapping[str, Any]) -> dict[str, list[str]]:
    """Index recorded and verified live pins, including registrations made by older releases."""
    versions: dict[str, list[str]] = {}
    for workspace_id, item in dict(registry.get("workspaces", {}) or {}).items():
        if not isinstance(item, dict):
            continue
        pins = {str(item["locked_version"])} if item.get("locked_version") else set()
        registered_path = item.get("path")
        if isinstance(registered_path, str) and registered_path:
            path = Path(registered_path)
            try:
                workspace = load_workspace(path)
            except (OSError, RuntimeError, ValueError):
                pass
            else:
                # Older registries may retain an otherwise equivalent spelling
                # such as ``/workspace/../workspace``.  ``load_workspace``
                # binds the manifest to its resolved root, so compare the same
                # canonical identity here or cleanup/uninstall can miss a live
                # pin when the recorded path is not textually normalized.
                if (
                    workspace["workspace_id"] == workspace_id
                    and Path(workspace["root"]).resolve() == path.expanduser().resolve()
                ):
                    pins.add(workspace["engine"]["locked_version"])
        for pin in pins:
            versions.setdefault(pin, []).append(str(workspace_id))
    return versions


def _scenario_files(workspace: Mapping[str, Any]) -> list[Path]:
    root = Path(str(workspace["root"]))
    config_root = _inside(root / workspace["paths"]["configs"], root, label="configs")
    return sorted({*config_root.rglob("*.yaml"), *config_root.rglob("*.yml")})


def audit_workspace(
    value: str | Path,
    *,
    target_version: str,
    release_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    report = _workspace_audit_report(value, target_version=target_version, release_manifest=release_manifest)
    output = Path(report["workspace"]["root"]) / ".oel" / "compatibility" / f"{report['target']['version']}.json"
    atomic_write_json(output, report)
    report["report_path"] = str(output)
    return report


def _workspace_audit_report(
    value: str | Path, *, target_version: str, release_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    workspace = load_workspace(value)
    issues: list[dict[str, Any]] = []
    configs: list[dict[str, Any]] = []
    target = _workspace_version(target_version, label="target version")
    requirement = workspace["engine"]["requirement"]
    if not _workspace_satisfies(target, requirement):
        issues.append(
            {
                "code": "engine_requirement",
                "severity": "blocked",
                "message": f"Target OEL {target} does not satisfy workspace requirement {requirement!r}.",
            }
        )
    if release_manifest is not None:
        release = validate_release_manifest(release_manifest)
        if release["version"] != target:
            issues.append(
                {
                    "code": "target_release_version",
                    "severity": "blocked",
                    "message": f"Release manifest version {release['version']} does not match target OEL {target}.",
                }
            )
        for key, expected in (("workspace", WORKSPACE_SCHEMA), ("scenario", SCENARIO_SCHEMA_VERSION)):
            declared = release["contracts"][key]
            if declared != expected:
                issues.append(
                    {
                        "code": f"target_{key}_contract",
                        "severity": "blocked",
                        "message": f"Target release advertises unsupported {key} contract {declared!r}.",
                    }
                )
        for key in ("fsw", "candidate"):
            expected = workspace["contracts"][key]
            declared = release["contracts"].get(key, expected)
            if declared != expected:
                issues.append(
                    {
                        "code": f"target_{key}_contract",
                        "severity": "manual_review",
                        "message": f"Target release changes the workspace {key} contract from {expected!r} to {declared!r}.",
                    }
                )
    for path in _scenario_files(workspace):
        relative = path.relative_to(Path(workspace["root"])).as_posix()
        if path.is_symlink():
            issues.append(
                {
                    "code": "config_symlink",
                    "severity": "invalid",
                    "path": relative,
                    "message": "Scenario config may not be a symbolic link.",
                }
            )
            configs.append({"path": relative, "status": "invalid", "error": "symbolic link rejected"})
            continue
        row: dict[str, Any] = {"path": relative, "status": "compatible"}
        try:
            from sim.config import validate_scenario_plugins
            from sim.config.scenario.loader import load_simulation_yaml_bytes
            from sim.security import ConfigPathPolicy

            policy = ConfigPathPolicy.default(config_path=path, workspace_root=workspace["root"])
            logical, content = policy.read_input_bytes(
                path, purpose="simulation scenario config", max_bytes=2_000_000,
            )
            row["sha256"] = sha256_bytes(content)
            raw = yaml.safe_load(content.decode("utf-8"))
            if not isinstance(raw, dict):
                raise ContractError("YAML root must be a mapping/object.")
            schema = str(raw.get("schema_version", LEGACY_SCENARIO_SCHEMA_VERSION))
            row["schema_version"] = schema
            if schema not in {SCENARIO_SCHEMA_VERSION, LEGACY_SCENARIO_SCHEMA_VERSION}:
                row["status"] = "blocked"
                issues.append(
                    {
                        "code": "unsupported_scenario_schema",
                        "severity": "blocked",
                        "path": relative,
                        "message": f"Unsupported scenario schema {schema!r}.",
                    }
                )
            else:
                config = load_simulation_yaml_bytes(content, source_path=logical, path_policy=policy)
                plugin_issues = list(validate_scenario_plugins(config, import_plugins=False))
                if plugin_issues:
                    row["status"] = "manual_review"
                    issues.extend(
                        {
                            "code": "plugin_pointer",
                            "severity": "manual_review",
                            "path": relative,
                            "message": str(item),
                        }
                        for item in plugin_issues
                    )
                elif schema == LEGACY_SCENARIO_SCHEMA_VERSION:
                    row["status"] = "migration_available"
                    issues.append(
                        {
                            "code": "legacy_scenario_schema",
                            "severity": "migration",
                            "path": relative,
                            "message": f"Add schema_version: {SCENARIO_SCHEMA_VERSION}.",
                        }
                    )
            if sha256_file(path) != row["sha256"]:
                row["status"] = "cancelled"
                issues.append(
                    {
                        "code": "config_changed_during_audit",
                        "severity": "cancelled",
                        "path": relative,
                        "message": "Scenario config changed during compatibility audit; rerun the audit.",
                    }
                )
        except Exception as exc:
            row["status"] = "invalid"
            row["error"] = str(exc)
            issues.append({"code": "config_invalid", "severity": "invalid", "path": relative, "message": str(exc)})
        configs.append(row)
    candidate_rows = _inspect_candidate_manifests(workspace)
    for row in candidate_rows:
        if row["status"] != "compatible":
            issues.append(
                {
                    "code": "candidate_contract",
                    "severity": row["status"],
                    "path": row["path"],
                    "message": row["message"],
                }
            )
    lock_text = str(workspace["dependencies"].get("lock", "") or "")
    dependency = {"path": lock_text, "status": "not_declared"}
    if lock_text:
        lock_path = Path(workspace["root"]) / lock_text
        lock_lines = [
            line.strip()
            for line in lock_path.read_text(encoding="utf-8").splitlines()
            if lock_path.is_file() and line.strip() and not line.lstrip().startswith("#")
        ] if lock_path.is_file() else []
        unhashed = [line for line in lock_lines if "--hash=" not in line]
        dependency = {
            "path": lock_text,
            "status": "compatible" if lock_path.is_file() else "blocked",
            "sha256": sha256_file(lock_path) if lock_path.is_file() else None,
            "entries": len(lock_lines),
            "unhashed_entries": len(unhashed),
        }
        if not lock_path.is_file():
            issues.append(
                {
                    "code": "dependency_lock_missing",
                    "severity": "blocked",
                    "path": lock_text,
                    "message": "Workspace dependency lock is missing.",
                }
            )
        elif unhashed:
            dependency["status"] = "manual_review"
            issues.append(
                {
                    "code": "dependency_lock_unhashed",
                    "severity": "manual_review",
                    "path": lock_text,
                    "message": "Workspace dependency entries must be reviewed because one or more are not hash-locked.",
                }
            )
    evidence = _inspect_run_evidence(workspace, target_version=target)
    current_workspace = load_workspace(workspace["root"])
    if current_workspace["manifest_sha256"] != workspace["manifest_sha256"]:
        issues.append(
            {
                "code": "workspace_changed_during_audit",
                "severity": "cancelled",
                "message": "Workspace manifest changed during compatibility audit; rerun the audit.",
            }
        )
    severities = {str(item["severity"]) for item in issues}
    if "cancelled" in severities:
        status = "cancelled"
    elif "invalid" in severities:
        status = "invalid"
    elif "blocked" in severities:
        status = "blocked"
    elif "manual_review" in severities:
        status = "manual_review"
    elif "migration" in severities:
        status = "migration_available"
    elif issues:
        status = "compatible_with_warnings"
    else:
        status = "compatible"
    assert status in COMPATIBILITY_STATUSES
    report = {
        "schema_version": COMPATIBILITY_REPORT_SCHEMA,
        "status": status,
        "generated_at": utc_now(),
        "workspace": {
            "id": workspace["workspace_id"],
            "root": workspace["root"],
            "manifest_sha256": workspace["manifest_sha256"],
            "current_version": workspace["engine"]["locked_version"],
        },
        "target": {
            "version": target,
            "release_manifest_sha256": (
                sha256_bytes(canonical_json_bytes(release_manifest)) if release_manifest is not None else None
            ),
        },
        "configs": configs,
        "candidates": candidate_rows,
        "dependencies": dependency,
        "evidence": evidence,
        "issues": issues,
        "effects": {
            "user_source_modified": False,
            "workspace_metadata_written": True,
            "code_executed": False,
            "network_used": False,
        },
    }
    return report


def _migration_inputs_digest(report: Mapping[str, Any]) -> str:
    # Include unchanged and newly discovered configs, candidates and the dependency lock.
    # Prior outputs are advisory evidence and can change independently of adoption.
    return sha256_bytes(canonical_json_bytes({
        key: report[key] for key in ("configs", "candidates", "dependencies")
    }))


def _inspect_run_evidence(workspace: Mapping[str, Any], *, target_version: str) -> dict[str, Any]:
    root = Path(str(workspace["root"]))
    outputs = _inside(root / workspace["paths"]["outputs"], root, label="outputs", must_exist=False)
    rows: list[dict[str, Any]] = []
    if outputs.is_dir():
        for path in sorted(outputs.rglob("master_run_summary.json")):
            if path.is_symlink():
                rows.append({"path": path.relative_to(root).as_posix(), "status": "invalid"})
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                provenance = dict(payload.get("installation_provenance", {}) or {}) if isinstance(payload, dict) else {}
                engine = str(provenance.get("engine_version", "") or "unknown")
                rows.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "sha256": sha256_file(path),
                        "engine_version": engine,
                        "status": "current" if engine == target_version else "prior_or_unknown",
                    }
                )
            except (OSError, ValueError):
                rows.append({"path": path.relative_to(root).as_posix(), "status": "invalid"})
    return {
        "status": "current" if rows and all(row["status"] == "current" for row in rows) else ("not_present" if not rows else "stale"),
        "runs": rows,
        "non_claim": "Prior evidence is retained and is not requalified by a compatibility audit.",
    }


def plan_template_sync(
    value: str | Path,
    *,
    target_template_manifest: str | Path,
    template_root: str | Path,
) -> dict[str, Any]:
    """Classify template changes without overwriting user-owned workspace files."""

    workspace = load_workspace(value)
    root = Path(workspace["root"])
    origin_path = root / ".oel" / "template-manifest.json"
    origin = json.loads(origin_path.read_text(encoding="utf-8"))
    target = json.loads(Path(target_template_manifest).expanduser().read_text(encoding="utf-8"))
    if origin.get("schema_version") != TEMPLATE_MANIFEST_SCHEMA or target.get("schema_version") != TEMPLATE_MANIFEST_SCHEMA:
        raise ContractError("Template sync requires oel.template-manifest.v1 manifests.")
    new_root = Path(template_root).expanduser().resolve()
    old_files = {str(item["path"]): item for item in origin.get("files", []) if isinstance(item, dict)}
    new_files = {str(item["path"]): item for item in target.get("files", []) if isinstance(item, dict)}
    changes: list[dict[str, Any]] = []
    for relative in sorted(set(old_files) | set(new_files)):
        current = _inside(root / relative, root, label="template file", must_exist=False)
        old_digest = str(old_files.get(relative, {}).get("sha256", ""))
        current_digest = sha256_file(current) if current.is_file() else None
        new_digest = str(new_files.get(relative, {}).get("sha256", "")) or None
        if relative not in new_files:
            classification = "upstream_removed" if current_digest == old_digest else "conflict"
        elif relative not in old_files:
            classification = "new" if not current.exists() else "conflict"
        elif current_digest != old_digest and new_digest != old_digest:
            classification = "conflict"
        elif current_digest != old_digest:
            classification = "user_modified"
        elif new_digest != old_digest:
            classification = "upstream_changed"
        else:
            classification = "unchanged"
        proposed = new_root / relative
        if new_digest and (not proposed.is_file() or sha256_file(proposed) != new_digest):
            raise ContractError(f"Target template content does not match its manifest: {relative}")
        changes.append(
            {
                "path": relative,
                "classification": classification,
                "original_sha256": old_digest or None,
                "current_sha256": current_digest,
                "target_sha256": new_digest,
                "user_editable": bool(new_files.get(relative, old_files.get(relative, {})).get("user_editable", True)),
            }
        )
    return {
        "schema_version": "oel.template-sync-plan.v1",
        "status": "manual_review" if any(item["classification"] == "conflict" for item in changes) else "ready",
        "workspace": {"id": workspace["workspace_id"], "manifest_sha256": workspace["manifest_sha256"]},
        "origin_template": origin.get("template_id"),
        "target_template": target.get("template_id"),
        "changes": changes,
        "effects": {"user_source_modified": False, "code_executed": False, "network_used": False},
    }


def _inspect_candidate_manifests(workspace: Mapping[str, Any]) -> list[dict[str, Any]]:
    root = Path(str(workspace["root"]))
    fsw_root = _inside(root / workspace["paths"]["flight_software"], root, label="flight_software")
    rows: list[dict[str, Any]] = []
    candidates = sorted({*fsw_root.rglob("candidate.yaml"), *fsw_root.rglob("candidate.yml"), *fsw_root.rglob("candidate.json")})
    for path in candidates:
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            rows.append({"path": relative, "status": "invalid", "message": "Candidate manifest symlink rejected."})
            continue
        try:
            initial_sha256 = sha256_file(path)
            raw = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ContractError("Candidate manifest must contain an object.")
            schema = str(raw.get("schema_version", ""))
            interfaces = raw.get("interfaces", {}) if isinstance(raw.get("interfaces"), dict) else {}
            onboard = str(interfaces.get("onboard_contract", ""))
            compatible = schema == workspace["contracts"]["candidate"] and onboard == workspace["contracts"]["fsw"]
            rows.append(
                {
                    "path": relative,
                    "sha256": initial_sha256,
                    "schema_version": schema,
                    "fsw_contract": onboard,
                    "status": "compatible" if compatible else "manual_review",
                    "message": (
                        "Candidate manifest and FSW contract match the workspace."
                        if compatible
                        else "Candidate manifest or FSW contract does not match the workspace contract."
                    ),
                }
            )
            if sha256_file(path) != initial_sha256:
                rows[-1].update(status="cancelled", message="Candidate manifest changed during audit; rerun.")
        except Exception as exc:
            rows.append({"path": relative, "status": "invalid", "message": str(exc)})
    return rows


def plan_migration(value: str | Path, *, target_version: str, release_manifest: Mapping[str, Any] | None = None) -> dict[str, Any]:
    report = audit_workspace(value, target_version=target_version, release_manifest=release_manifest)
    if report["status"] in {"blocked", "invalid", "manual_review", "incomplete", "cancelled"}:
        return {
            "schema_version": MIGRATION_PLAN_SCHEMA,
            "status": report["status"],
            "workspace": report["workspace"],
            "target": report["target"],
            "compatibility_report": report["report_path"],
            "changes": [],
            "effects": {"user_source_modified": False},
        }
    root = Path(report["workspace"]["root"])
    manifest_path = root / WORKSPACE_FILENAME
    manifest_content = manifest_path.read_bytes()
    manifest_text = manifest_content.decode("utf-8")
    raw_manifest = yaml.safe_load(manifest_text)
    if not isinstance(raw_manifest, dict) or (
        validate_workspace_manifest(raw_manifest, root=root)["manifest_sha256"] != report["workspace"]["manifest_sha256"]
    ):
        raise ContractError("Workspace manifest changed after the compatibility audit.")
    migration_id = str(uuid.uuid4())
    migration_root = root / ".oel" / "migrations" / migration_id
    proposed_root = migration_root / "proposed"
    changes: list[dict[str, Any]] = []
    for row in report["configs"]:
        if row["status"] != "migration_available":
            continue
        original = _inside(root / row["path"], root, label="migration target")
        original_content = original.read_bytes()
        if sha256_bytes(original_content) != row["sha256"]:
            raise ContractError(f"Migration target changed after the compatibility audit: {row['path']}")
        original_text = original_content.decode("utf-8")
        raw = yaml.safe_load(original_text)
        raw = dict(raw)
        raw["schema_version"] = SCENARIO_SCHEMA_VERSION
        proposed_text = yaml.safe_dump(raw, sort_keys=False)
        proposed = proposed_root / row["path"]
        atomic_write_text(proposed, proposed_text)
        changes.append(
            {
                "kind": "scenario_schema",
                "path": row["path"],
                "original_sha256": row["sha256"],
                "proposed_sha256": sha256_file(proposed),
                "proposed_path": str(proposed),
                "diff": "".join(
                    difflib.unified_diff(
                        original_text.splitlines(keepends=True),
                        proposed_text.splitlines(keepends=True),
                        fromfile=row["path"],
                        tofile=f"{row['path']} ({SCENARIO_SCHEMA_VERSION})",
                    )
                ),
            }
        )
    proposed_manifest = dict(raw_manifest)
    proposed_manifest["engine"] = dict(proposed_manifest["engine"])
    proposed_manifest["engine"]["locked_version"] = report["target"]["version"]
    proposed_manifest_path = proposed_root / WORKSPACE_FILENAME
    proposed_manifest_text = yaml.safe_dump(proposed_manifest, sort_keys=False)
    atomic_write_text(proposed_manifest_path, proposed_manifest_text)
    changes.append(
        {
            "kind": "engine_pin",
            "path": WORKSPACE_FILENAME,
            "original_sha256": sha256_bytes(manifest_content),
            "proposed_sha256": sha256_file(proposed_manifest_path),
            "proposed_path": str(proposed_manifest_path),
            "diff": "".join(
                difflib.unified_diff(
                    manifest_text.splitlines(keepends=True),
                    proposed_manifest_text.splitlines(keepends=True),
                    fromfile=WORKSPACE_FILENAME,
                    tofile=f"{WORKSPACE_FILENAME} ({target_version})",
                )
            ),
        }
    )
    plan = {
        "schema_version": MIGRATION_PLAN_SCHEMA,
        "migration_id": migration_id,
        "status": "ready",
        "generated_at": utc_now(),
        "workspace": {**report["workspace"], "inputs_sha256": _migration_inputs_digest(report)},
        "target": report["target"],
        "compatibility_report": report["report_path"],
        "changes": changes,
        "effects": {"user_source_modified": False, "code_executed": False},
    }
    plan_path = migration_root / "migration-plan.json"
    atomic_write_json(plan_path, plan)
    plan["plan_path"] = str(plan_path)
    return plan


def _next_pin_state(path: Path, previous: str, version: str) -> dict[str, Any]:
    state = read_state(path, default={"schema_version": "oel.workspace-pins.v1", "history": []})
    if previous != version:
        history = list(state.get("history", []) or [])
        history.append({"previous": previous, "current": version, "changed_at": utc_now()})
        state.update({"current": version, "previous": previous, "history": history[-100:]})
    return state


def apply_migration(plan_path: str | Path, *, registry_path: Path | None = None) -> dict[str, Any]:
    """Apply a bound plan. Managed callers hold the update lock when passing a registry."""
    source = Path(plan_path).expanduser().resolve()
    existing_receipt = source.parent / "migration-receipt.json"
    if existing_receipt.is_file():
        existing = json.loads(existing_receipt.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and existing.get("status") == "ready":
            return {**existing, "receipt_path": str(existing_receipt), "idempotent": True}
    plan = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or plan.get("schema_version") != MIGRATION_PLAN_SCHEMA or plan.get("status") != "ready":
        raise ContractError("Migration plan is not a ready OEL migration plan.")
    workspace_root = Path(plan["workspace"]["root"]).resolve()
    current = load_workspace(workspace_root)
    if current["manifest_sha256"] != plan["workspace"]["manifest_sha256"]:
        raise ContractError("Workspace manifest changed after the migration plan was created.")
    # Recheck the audit without overwriting the original release-bound report.
    fresh = _workspace_audit_report(workspace_root, target_version=plan["target"]["version"])
    expected_inputs = plan["workspace"].get("inputs_sha256")
    if fresh["status"] not in {"compatible", "compatible_with_warnings", "migration_available"} or (
        expected_inputs is not None and _migration_inputs_digest(fresh) != expected_inputs
    ):
        raise ContractError("Workspace compatibility inputs changed after planning; create a new migration plan.")
    registry = read_state(registry_path) if registry_path is not None else {}
    registration = dict(registry.get("workspaces", {}) or {}).get(current["workspace_id"])
    registered_path = registration.get("path") if isinstance(registration, dict) else None
    if isinstance(registered_path, str) and Path(registered_path).expanduser().resolve() == workspace_root:
        assert registry_path is not None
        registry_backup = registry_path.read_bytes().decode("utf-8")
    else:
        registration = None
        registry_backup = None
    backup_root = source.parent / "originals"
    applied: list[dict[str, Any]] = []
    staged: list[tuple[Path, str, Path, Mapping[str, Any]]] = []
    for change in plan["changes"]:
        target = _inside(workspace_root / change["path"], workspace_root, label="migration target")
        if sha256_file(target) != change["original_sha256"]:
            raise ContractError(f"Migration target changed after planning: {change['path']}")
        proposed = Path(change["proposed_path"]).resolve()
        proposed_content = proposed.read_bytes()
        if sha256_bytes(proposed_content) != change["proposed_sha256"]:
            raise ContractError(f"Proposed migration content changed: {proposed}")
        backup = backup_root / change["path"]
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, backup)
        if sha256_file(backup) != change["original_sha256"]:
            raise ContractError(f"Migration target changed after planning: {change['path']}")
        staged.append((target, proposed_content.decode("utf-8"), backup, change))
    written: list[tuple[Path, Path]] = []
    registry_changed = False
    pin_path = workspace_root / ".oel" / "pins.json"
    previous = current["engine"]["locked_version"]
    version = plan["target"]["version"]
    pin_backup = pin_path.read_bytes() if previous != version and pin_path.is_file() else None
    pin_changed = False
    receipt_path = source.parent / "migration-receipt.json"
    try:
        for target, proposed_text, backup, change in staged:
            if sha256_file(target) != change["original_sha256"]:
                raise ContractError(f"Migration target changed after planning: {change['path']}")
            written.append((target, backup))
            atomic_write_text(
                target,
                proposed_text,
                mode=stat.S_IMODE(backup.stat().st_mode),
                newline="",
            )
            applied.append({"path": change["path"], "backup": str(backup), "sha256": sha256_file(target)})
        if previous != version:
            atomic_write_json(pin_path, _next_pin_state(pin_path, previous, version))
            pin_changed = True
        if registration is not None:
            assert registry_path is not None
            refreshed = load_workspace(workspace_root)
            if refreshed["workspace_id"] != current["workspace_id"]:
                raise ContractError("A managed workspace migration must preserve its registered ID.")
            registration.update(
                manifest_sha256=refreshed["manifest_sha256"],
                locked_version=refreshed["engine"]["locked_version"],
            )
            registry_changed = True
            atomic_write_json(registry_path, registry)
        receipt = {
            "schema_version": "oel.workspace-migration-receipt.v1",
            "status": "ready",
            "migration_id": plan["migration_id"],
            "applied_at": utc_now(),
            "workspace": {"id": current["workspace_id"], "root": str(workspace_root)},
            "target": plan["target"],
            "applied": applied,
            "effects": {"user_source_modified": bool(applied), "code_executed": False, "network_used": False},
            "idempotent": False,
        }
        atomic_write_json(receipt_path, receipt)
    except Exception:
        for target, backup in reversed(written):
            atomic_write_text(
                target,
                backup.read_bytes().decode("utf-8"),
                mode=stat.S_IMODE(backup.stat().st_mode),
                newline="",
            )
        if pin_changed:
            if pin_backup is None:
                pin_path.unlink(missing_ok=True)
            else:
                atomic_write_text(pin_path, pin_backup.decode("utf-8"), newline="")
        if registry_changed:
            assert registry_path is not None and registry_backup is not None
            atomic_write_text(registry_path, registry_backup, newline="")
        raise
    receipt["receipt_path"] = str(receipt_path)
    return receipt
