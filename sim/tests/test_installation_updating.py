from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import venv
import zipfile
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path, PureWindowsPath

import pytest
import yaml

from sim.installation import manager as installation_manager
from sim.installation import workspace as installation_workspace
from sim.installation.archive import UnsafeArchiveError, safe_extract
from sim.installation.cli import (
    _build_parser,
    _dispatch,
    _engine_lease,
    _source_from_record,
    _split_dispatch_argv,
    _write_workspace_pin,
    main,
)
from sim.installation.contracts import (
    CHANNEL_INDEX_SCHEMA,
    RELEASE_MANIFEST_SCHEMA,
    ContractError,
    canonical_json_bytes,
    sha256_file,
    validate_release_manifest,
    version_satisfies,
)
from sim.installation.integrity import build_installation_integrity, build_runtime_inventory
from sim.installation.manager import (
    _source_and_python,
    _validate_offline_runtime_compatibility,
    activate,
    check_channel,
    cleanup,
    configure_channel,
    configured_channel_url,
    download_release,
    download_release_wheelhouse,
    install_bundle,
    install_latest_release,
    install_release,
    pro_installation_available,
    rollback,
    rotate_trusted_release_keys,
    uninstall,
    verify_installation,
    write_launchers,
    write_support_receipt,
)
from sim.installation.paths import InstallationPaths
from sim.installation.signing import (
    RSAPublicKey,
    generate_rsa_private_key,
    private_key_to_json,
    public_key_to_json,
    sign_payload,
    verify_payload,
)
from sim.installation.state import StateLock, atomic_write_json, read_state
from sim.installation.workspace import (
    apply_migration,
    audit_workspace,
    init_workspace,
    load_workspace,
    plan_migration,
    plan_template_sync,
    register_workspace,
    registered_workspace_versions,
)
from sim.schema_versions import SCENARIO_SCHEMA_VERSION
from tools.build_installable_release import (
    _collect_wheelhouse,
    _official_signing_material,
    _render_installers,
    _source_files,
    _verify_offline_runtime_install,
    build_release,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def signing_keys() -> tuple[object, dict[str, RSAPublicKey]]:
    private = generate_rsa_private_key("installation-tests", bits=2048)
    return private, {private.key_id: RSAPublicKey(key_id=private.key_id, n=private.n)}


def _paths(tmp_path: Path, public: dict[str, RSAPublicKey] | None = None) -> InstallationPaths:
    paths = InstallationPaths(tmp_path / "managed data", tmp_path / "managed config")
    if public is not None:
        paths.config_root.mkdir(parents=True, exist_ok=True)
        paths.trusted_release_keys.write_text(
            json.dumps({"keys": [public_key_to_json(key) for key in public.values()]}, sort_keys=True),
            encoding="utf-8",
        )
    return paths


def _public_boundary_checker_available() -> bool:
    """Report whether the owner-side public-boundary checker is installed."""

    try:
        importlib.import_module("tools.check_public_export")
    except ModuleNotFoundError as exc:
        if exc.name != "tools.check_public_export":
            raise
        return False
    return True


@pytest.mark.parametrize(
    "script",
    [
        "tools/build_installable_release.py",
        "tools/generate_release_signing_key.py",
    ],
)
def test_release_tools_support_direct_invocation(script: str) -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / script), "--help"],
        cwd=ROOT.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def _release(
    root: Path,
    version: str,
    private_key: object,
    *,
    edition: str = "public",
    artifact_platform: str | None = None,
    include_wheel: bool = False,
) -> tuple[Path, Path]:
    release = root / f"release-{version}"
    source = release / f"source-{version}"
    source.mkdir(parents=True)
    (source / "pyproject.toml").write_text(
        f'[project]\nname = "orbital-engineering-lab"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (source / "run_simulation.py").write_text("print('fixture')\n", encoding="utf-8")
    (source / "sim").mkdir()
    (source / "sim" / "__init__.py").write_text("", encoding="utf-8")
    archive = release / f"orbital-engineering-lab-{version}-{edition}.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(source, arcname=f"orbital-engineering-lab-{version}")
    artifact = {
        "name": archive.name,
        "kind": "source",
        "path": archive.name,
        "url": archive.as_uri(),
        "bytes": archive.stat().st_size,
        "sha256": sha256_file(archive),
        **({"platform": artifact_platform} if artifact_platform else {}),
    }
    wheel: Path | None = None
    wheel_artifact: dict[str, object] | None = None
    if include_wheel:
        wheel = _write_fixture_wheel(release / "wheelhouse" / f"oel_fixture-{version}-py3-none-any.whl", version=version)
        wheel_artifact = {
            "name": wheel.name,
            "kind": "wheel",
            "path": f"wheelhouse/{wheel.name}",
            "bytes": wheel.stat().st_size,
            "sha256": sha256_file(wheel),
            "media_type": "application/zip",
        }
    artifacts = [artifact, *([wheel_artifact] if wheel_artifact is not None else [])]
    manifest = {
        "schema_version": RELEASE_MANIFEST_SCHEMA,
        "product": "orbital-engagement-lab",
        "edition": edition,
        "version": version,
        "channel": "stable",
        "published_at": "2026-08-15T00:00:00Z",
        "artifacts": artifacts,
        "platforms": [platform.system()],
        **({"architecture": platform.machine()} if include_wheel else {}),
        "python": {"requires": ">=3.10,<3.15"},
        "profiles": ["core"],
        "contracts": {"workspace": "oel.workspace.v1", "scenario": SCENARIO_SCHEMA_VERSION},
        "supply_chain": {
            "installation_integrity": build_installation_integrity(
                source,
                [wheel] if wheel is not None else [],
                interpreter="Scripts/python.exe" if os.name == "nt" else "bin/python",
                provider={"boundary": "external-interpreter", "trust": "operator-owned"},
            ),
            **(
                {"offline_runtime_qualification": {"python": platform.python_version()}}
                if include_wheel
                else {}
            ),
        },
    }
    signed = sign_payload(manifest, private_key)  # type: ignore[arg-type]
    manifest_path = release / "release-manifest.json"
    manifest_path.write_text(json.dumps(signed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if include_wheel and wheel is not None:
        tag = f"py{sys.version_info.major}{sys.version_info.minor}"
        bundle = release / f"oel-{edition}-{version}-{platform.machine().lower()}-{tag}.bundle.zip"
        with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive_bundle:
            archive_bundle.writestr("release-manifest.json", manifest_path.read_bytes())
            archive_bundle.write(wheel, arcname=f"wheelhouse/{wheel.name}")
    return manifest_path, archive


def _approved_external_provider() -> Path:
    """Return the interpreter identity accepted by the managed-runtime gate."""

    return Path(getattr(sys, "_base_executable", sys.executable)).expanduser().resolve()


def _record_digest(data: bytes) -> str:
    encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode("ascii").rstrip("=")
    return f"sha256={encoded}"


def _write_fixture_wheel(path: Path, *, version: str) -> Path:
    """Write the tiny dependency-free wheel used by closed-wheel fixtures."""

    path.parent.mkdir(parents=True, exist_ok=True)
    dist_info = f"oel_fixture-{version}.dist-info"
    members: dict[str, bytes] = {
        "oel_fixture/__init__.py": b"fixture_value = 1\n",
        f"{dist_info}/METADATA": (
            b"Metadata-Version: 2.1\n"
            b"Name: oel-fixture\n"
            + f"Version: {version}\n\n".encode()
        ),
        f"{dist_info}/WHEEL": b"Wheel-Version: 1.0\nGenerator: oel-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n\n",
    }
    record_rows = [
        f"{name},{_record_digest(data)},{len(data)}"
        for name, data in sorted(members.items())
    ]
    members[f"{dist_info}/RECORD"] = ("\n".join(record_rows) + f"\n{dist_info}/RECORD,,\n").encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(members.items()):
            archive.writestr(name, data)
    return path


def _materialize_fixture_wheels(runtime_root: Path, wheel_paths: list[Path]) -> None:
    site_packages = runtime_root / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    for wheel in wheel_paths:
        with zipfile.ZipFile(wheel) as archive:
            for info in archive.infolist():
                if info.filename.endswith("/"):
                    continue
                target = site_packages / Path(info.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(info))
                mode = (info.external_attr >> 16) & 0o777
                target.chmod(mode or 0o644)


def _patch_minimal_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch manager provisioning to create the signed fixture runtime surface."""

    if os.name == "nt":
        pytest.skip("the minimal provider-boundary fixture is POSIX-only")

    def fake_install_runtime(source_root: Path, runtime_root: Path, **kwargs: object) -> dict[str, object]:
        del source_root
        provider = _approved_external_provider()
        site_packages = (
            runtime_root
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
        site_packages.mkdir(parents=True)
        scripts = runtime_root / "bin"
        scripts.mkdir(parents=True)
        for name in ("python", "python3", f"python{sys.version_info.major}.{sys.version_info.minor}"):
            (scripts / name).symlink_to(provider)
        (runtime_root / "pyvenv.cfg").write_text(
            f"home = {provider.parent}\ninclude-system-site-packages = false\n",
            encoding="utf-8",
        )
        (runtime_root / "lib64").symlink_to("lib", target_is_directory=True)
        raw_wheels = kwargs.get("signed_wheels")
        wheel_paths = [Path(item) for item in list(raw_wheels or [])]
        if not wheel_paths:
            raise AssertionError("official fixture provisioning requires a signed wheel closure")
        _materialize_fixture_wheels(runtime_root, wheel_paths)
        return {
            "python": str(scripts / "python"),
            "install_command": ["test-minimal-runtime"],
            "pip_check": "No broken requirements found.",
        }

    monkeypatch.setattr(installation_manager, "_install_runtime", fake_install_runtime)


def _install_minimal_official(
    manifest: Path,
    *,
    paths: InstallationPaths,
    public: dict[str, RSAPublicKey],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, object]:
    """Provision the signed fixture inventory without downloading a runtime.

    The release fixture signs the complete venv convenience surface emitted by
    ``build_runtime_inventory``.  Recreating that small surface keeps these
    manager tests focused on installation state while preserving the official
    provider, pyvenv and alias checks.
    """

    _patch_minimal_runtime(monkeypatch)
    receipt = install_release(
        manifest,
        paths=paths,
        public_keys=public,
        create_runtime=True,
        offline_wheelhouse=manifest.parent / "wheelhouse",
    )
    assert receipt["installation"]["status"] == "official"  # type: ignore[index]
    return receipt


def test_version_range_grammar_is_bounded() -> None:
    assert version_satisfies("0.25.1", ">=0.24,<0.27")
    assert not version_satisfies("0.27.0", ">=0.24,<0.27")
    assert not version_satisfies("0.25.0", "~=0.25")


def test_qualified_version_pins_match_only_the_named_build() -> None:
    assert version_satisfies("1.2.0+preview.1", "==1.2.0+preview.1")
    assert version_satisfies("1.2.0-preview.1", ">=1.2,==1.2.0-preview.1")
    assert version_satisfies("1.2.0+preview.1", ">=1.2,<1.3")
    assert not version_satisfies("1.2.0", "==1.2.0+preview.1")
    assert not version_satisfies("1.2.0+preview.2", "==1.2.0+preview.1")
    assert not version_satisfies("1.2.0+preview.2", ">=1.2.0+preview.1")


@pytest.mark.parametrize("version", ["1.6.0.dev0", "1.7.0.dev0", "1.7.0.dev12"])
def test_workspace_development_pin_round_trips_and_selects_only_matching_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], version: str,
) -> None:
    paths = _paths(tmp_path)
    root = tmp_path / "study"
    cli = ["--data-root", str(paths.data_root), "--config-root", str(paths.config_root)]
    monkeypatch.setattr("sim.installation.cli.source_project_version", lambda **kwargs: version)
    assert main([*cli, "workspace", "init", str(root)]) == 0
    capsys.readouterr()
    workspace = load_workspace(root)
    assert workspace["created_with"] == workspace["engine"]["locked_version"] == version
    minor = int(version.split(".")[1])
    assert workspace["engine"]["requirement"] == f">=1.{minor},<1.{minor + 3}"
    assert registered_workspace_versions(read_state(paths.workspaces_state)) == {version: ["study"]}
    selected = [*cli, "--workspace", str(root), "version"]
    assert main(selected) == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["version"], payload["disposition"]) == (version, "developer")
    monkeypatch.setattr("sim.installation.cli.source_project_version", lambda **kwargs: "1.7.0.dev1")
    assert main(selected) == 2
    assert f"pinned to OEL {version}" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_workspace_development_pin_respects_ranges_and_exact_identity(tmp_path: Path) -> None:
    version = "1.7.0.dev0"
    root = tmp_path / "exact"
    init_workspace(root, engine_version=version, engine_requirement=">=1.7,<1.10,==1.7.0.dev0")
    assert audit_workspace(root, target_version=version)["status"] == "compatible"
    for other in ("1.7.0.dev1", "1.7.0", "1.7.0-dev0", "1.7.0+build.1"):
        assert audit_workspace(root, target_version=other)["status"] == "blocked"
    for requirement in ("<1.7", ">=1.8", "==1.7.0", "==1.7.0.dev1", ">=1.7.0.dev0", "==1.7.0+build.1"):
        with pytest.raises(ContractError, match="does not satisfy"):
            init_workspace(tmp_path / "bad", engine_version=version, engine_requirement=requirement)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("suffix", ["", "-1", "01", "a", "0.1", "0/x", "0junk"])
def test_workspace_development_pin_rejects_malformed_numbers(tmp_path: Path, suffix: str) -> None:
    with pytest.raises(ContractError, match="dotted version"):
        init_workspace(tmp_path / "bad", engine_version="1.7.0.dev" + suffix)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    ("roots", "expected"),
    [(("setuptools",), "setuptools"), ((), None), (("setuptools", "other"), None)],
)
def test_wheel_distribution_ignores_nested_metadata(tmp_path: Path, roots, expected) -> None:
    wheel = tmp_path / "setuptools-84.1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("setuptools/_vendor/helper-1.dist-info/METADATA", "Name: helper\n")
        for name in roots:
            archive.writestr(f"{name}-84.1.0.dist-info/METADATA", f"Name: {name}\n")
    assert installation_manager._wheel_distribution_name(wheel) == expected


def test_workspace_development_pin_is_not_a_signed_release(tmp_path: Path, signing_keys) -> None:
    private, keys = signing_keys
    manifest, _ = _release(tmp_path, "1.7.0.dev0", private)
    signed = json.loads(manifest.read_text(encoding="utf-8"))
    assert verify_payload(signed, keys)
    with pytest.raises(ContractError, match="dotted version"):
        validate_release_manifest(signed)


def test_launcher_preserves_downstream_flags() -> None:
    head, downstream = _split_dispatch_argv(
        ["--workspace", "workspace with spaces", "sim", "--quickstart", "--validate-only"]
    )
    assert head == ["--workspace", "workspace with spaces", "sim"]
    assert downstream == ["--quickstart", "--validate-only"]


def test_workspace_cli_preserves_operands_named_like_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    paths = _paths(tmp_path)
    cli = ["--data-root", str(paths.data_root), "--config-root", str(paths.config_root), "workspace"]

    assert main([*cli, "init", "review", "--id", "named_review"]) == 0
    assert json.loads(capsys.readouterr().out)["workspace"]["workspace_id"] == "named_review"
    assert main([*cli, "status", "review"]) == 0
    assert json.loads(capsys.readouterr().out)["workspace"]["root"] == str(tmp_path / "review")


def test_duplicate_workspace_id_keeps_the_registered_pin(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = _paths(tmp_path)
    original = tmp_path / "project-a" / "workspace"
    duplicate = tmp_path / "project-b" / "workspace"
    init_workspace(original, engine_version="1.0.0")
    register_workspace(original, registry_path=paths.workspaces_state)
    old_registry = paths.workspaces_state.read_bytes()
    cli = ["--data-root", str(paths.data_root), "--config-root", str(paths.config_root), "workspace", "init"]

    assert main([*cli, str(duplicate), "--engine-version", "1.1.0", "--id", " workspace "]) == 2
    assert "already registered" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not duplicate.exists()

    init_workspace(duplicate, engine_version="1.1.0")
    old_manifest = (duplicate / "oel-workspace.yaml").read_bytes()
    with pytest.raises(ContractError, match="already registered"):
        register_workspace(duplicate, registry_path=paths.workspaces_state)
    with pytest.raises(ContractError, match="already registered"):
        _write_workspace_pin(duplicate, "1.2.0", paths=paths)
    assert paths.workspaces_state.read_bytes() == old_registry
    assert (duplicate / "oel-workspace.yaml").read_bytes() == old_manifest
    assert not (duplicate / ".oel" / "pins.json").exists()

    assert _write_workspace_pin(original, "1.1.0", paths=paths)["current"] == "1.1.0"
    assert read_state(paths.workspaces_state)["workspaces"]["workspace"]["path"] == str(original)


@pytest.mark.parametrize("entry", [{}, None, {"path": None}])
def test_workspace_register_rejects_malformed_registry_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], entry,
) -> None:
    paths = _paths(tmp_path)
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    paths.workspaces_state.parent.mkdir(parents=True, exist_ok=True)
    registry_json = json.dumps({"workspaces": {"workspace": entry}})
    paths.workspaces_state.write_text(registry_json, encoding="utf-8")

    code = main([
        "--data-root", str(paths.data_root), "--config-root", str(paths.config_root),
        "workspace", "register", str(workspace),
    ])

    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["type"] == "ContractError"
    assert "malformed" in payload["error"]["message"]
    assert paths.workspaces_state.read_text() == registry_json


def test_missing_workspace_reports_initialization_command(tmp_path, capsys) -> None:
    assert main(["--workspace", str(tmp_path), "version"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert "oel workspace init" in error["message"]
    assert str(tmp_path.resolve() / "oel-workspace.yaml") in error["message"]


def test_workspace_status_reports_directory_manifest_path_as_structured_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    paths = _paths(tmp_path)
    manifest_path = tmp_path / "oel-workspace.yaml"
    manifest_path.mkdir()

    code = main([
        "--data-root", str(paths.data_root), "--config-root", str(paths.config_root),
        "workspace", "status", str(manifest_path),
    ])

    assert code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["type"] == "IsADirectoryError"


@pytest.mark.parametrize(
    "invalid_arguments",
    [
        ["--id", "invalid.id"],
        ["--engine-requirement", ">=99.0"],
        ["--quickstart-config", "invalid.yaml"],
        ["--quickstart-config", "invalid-outputs.yaml"],
    ],
)
def test_workspace_cli_validates_initialization_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    invalid_arguments: list[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    paths = _paths(tmp_path)
    (tmp_path / "invalid.yaml").write_text("objects: [\n", encoding="utf-8")
    (tmp_path / "invalid-outputs.yaml").write_text("outputs: 12\n", encoding="utf-8")
    cli = ["--data-root", str(paths.data_root), "--config-root", str(paths.config_root), "workspace", "init", "model.v2"]

    assert main([*cli, *invalid_arguments]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "ContractError"
    assert not (tmp_path / "model.v2").exists()

    assert main(cli) == 0
    assert json.loads(capsys.readouterr().out)["workspace"]["workspace_id"] == "model_v2"


def test_launcher_records_workspace_provenance_from_relative_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    paths = _paths(tmp_path)
    workspace = Path("relative workspace")
    receipt = init_workspace(workspace, example_configs=(ROOT / "configs" / "acceptance_relative_coast.yaml",))
    config = workspace / "configs" / "acceptance_relative_coast.yaml"
    scenario = yaml.safe_load(config.read_text(encoding="utf-8"))
    scenario["simulator"]["duration_s"] = 10.0
    config.write_text(yaml.safe_dump(scenario), encoding="utf-8")

    code = main([
        "--data-root", str(paths.data_root), "--config-root", str(paths.config_root),
        "--workspace", str(workspace), "runs", "start", "--jsonl",
        "--config", "configs/acceptance_relative_coast.yaml", "--output-dir", "run",
    ])
    captured = capfd.readouterr()
    assert code == 0, captured.out + captured.err
    summary = json.loads((workspace / "outputs" / "run" / "master_run_summary.json").read_text(encoding="utf-8"))
    provenance = summary["installation_provenance"]["workspace"]
    assert provenance["workspace_id"] == receipt["workspace"]["workspace_id"]
    assert provenance["manifest_sha256"] == receipt["workspace"]["manifest_sha256"]


def test_launcher_advertises_fswdk_only_when_edition_contains_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sim.installation.cli._fswdk_available", lambda: False)
    assert "fswdk" not in _build_parser().format_help()
    head, downstream = _split_dispatch_argv(["fswdk", "--help"])
    assert head == ["fswdk", "--help"]
    assert downstream is None

    monkeypatch.setattr("sim.installation.cli._fswdk_available", lambda: True)
    assert "fswdk" in _build_parser().format_help()
    head, downstream = _split_dispatch_argv(["fswdk", "--help"])
    assert head == ["fswdk"]
    assert downstream == ["--help"]


def test_launcher_advertises_pro_installation_only_when_license_verifier_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sim.installation.cli.pro_installation_available", lambda: False)
    public_only = _build_parser()
    parsed = public_only.parse_args(["update", "check", "--edition", "public"])
    assert parsed.edition == "public"
    with pytest.raises(SystemExit):
        public_only.parse_args(["update", "check", "--edition", "pro"])

    monkeypatch.setattr("sim.installation.cli.pro_installation_available", lambda: True)
    private = _build_parser().parse_args(["update", "check", "--edition", "pro"])
    assert private.edition == "pro"


def test_pro_installation_fails_closed_without_license_module(
    tmp_path: Path,
    signing_keys: tuple[object, dict[str, RSAPublicKey]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private, public = signing_keys
    manifest, _ = _release(tmp_path, "0.26.0", private, edition="pro")
    monkeypatch.setattr("sim.installation.manager.importlib.util.find_spec", lambda _name: None)
    assert pro_installation_available() is False
    with pytest.raises(ContractError, match="Managed OEL Pro installation is unavailable"):
        install_release(manifest, paths=_paths(tmp_path, public), public_keys=public, create_runtime=False)


def test_pro_installation_rejects_license_module_from_another_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    external_module = tmp_path / "other-oel" / "sim" / "licensing" / "offline.py"
    spec = importlib.util.spec_from_file_location("sim.licensing.offline", external_module)
    monkeypatch.setattr("sim.installation.manager.importlib.util.find_spec", lambda _name: spec)

    assert pro_installation_available() is False


def test_release_contract_rejects_unknown_fields(signing_keys: tuple[object, dict[str, RSAPublicKey]]) -> None:
    private, _ = signing_keys
    payload = {
        "schema_version": RELEASE_MANIFEST_SCHEMA,
        "product": "orbital-engagement-lab",
        "edition": "public",
        "version": "0.25.0",
        "channel": "stable",
        "published_at": "2026-08-15T00:00:00Z",
        "artifacts": [{"name": "x", "kind": "source", "path": "x", "bytes": 0, "sha256": "0" * 64}],
        "platforms": [platform.system()],
        "python": {},
        "profiles": ["core"],
        "contracts": {},
        "surprise": True,
    }
    with pytest.raises(ContractError, match="unsupported field"):
        validate_release_manifest(sign_payload(payload, private))  # type: ignore[arg-type]


@pytest.mark.parametrize("product", ["orbital-engagement-lab", "orbital-engineering-lab"])
def test_release_contract_accepts_both_product_identities(product: str) -> None:
    manifest = {
        "schema_version": RELEASE_MANIFEST_SCHEMA,
        "product": product,
        "edition": "public",
        "version": "0.28.0",
        "channel": "stable",
        "published_at": "2026-08-15T00:00:00Z",
        "artifacts": [{"name": "source.tar.gz", "kind": "source", "path": "source.tar.gz", "bytes": 0, "sha256": "0" * 64}],
        "platforms": [platform.system()],
        "python": {"requires": ">=3.10,<3.15"},
        "profiles": ["core"],
        "contracts": {"workspace": "oel.workspace.v1", "scenario": SCENARIO_SCHEMA_VERSION},
    }
    assert validate_release_manifest(manifest)["product"] == product


def test_signature_tamper_expiry_and_revocation(signing_keys: tuple[object, dict[str, RSAPublicKey]]) -> None:
    private, keys = signing_keys
    signed = sign_payload({"value": 1}, private)  # type: ignore[arg-type]
    assert verify_payload(signed, keys)
    assert not verify_payload({**signed, "value": 2}, keys)
    now = datetime.now(timezone.utc)
    expired = RSAPublicKey(
        key_id=private.key_id,  # type: ignore[attr-defined]
        n=private.n,  # type: ignore[attr-defined]
        expires_at=now - timedelta(seconds=1),
    )
    assert not verify_payload(signed, {expired.key_id: expired}, now=now)
    revoked = RSAPublicKey(key_id=private.key_id, n=private.n, revoked=True)  # type: ignore[attr-defined]
    assert not verify_payload(signed, {revoked.key_id: revoked})


@pytest.mark.parametrize("member_name", ["../escape", "/absolute", "C:/drive"])
def test_safe_extract_rejects_path_escape(tmp_path: Path, member_name: str) -> None:
    archive = tmp_path / "unsafe.tar"
    with tarfile.open(archive, "w") as bundle:
        info = tarfile.TarInfo(member_name)
        info.size = 1
        bundle.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(UnsafeArchiveError):
        safe_extract(archive, tmp_path / "output")


def test_safe_extract_rejects_duplicate_and_link(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.tar"
    with tarfile.open(duplicate, "w") as bundle:
        for value in (b"a", b"b"):
            info = tarfile.TarInfo("same")
            info.size = 1
            bundle.addfile(info, io.BytesIO(value))
    with pytest.raises(UnsafeArchiveError, match="duplicate"):
        safe_extract(duplicate, tmp_path / "duplicate-output")
    linked = tmp_path / "link.tar"
    with tarfile.open(linked, "w") as bundle:
        info = tarfile.TarInfo("link")
        info.type = tarfile.SYMTYPE
        info.linkname = "target"
        bundle.addfile(info)
    with pytest.raises(UnsafeArchiveError, match="special"):
        safe_extract(linked, tmp_path / "link-output")


def test_state_lock_is_exclusive_and_atomic(tmp_path: Path) -> None:
    state = tmp_path / "state.json"
    atomic_write_json(state, {"value": 1})
    assert read_state(state) == {"value": 1}
    lock = tmp_path / "lock"
    with StateLock(lock, operation="first"):
        with pytest.raises(RuntimeError, match="Another OEL state transaction"):
            with StateLock(lock, operation="second"):
                pass
    assert not lock.exists()


@pytest.mark.parametrize("failure", ["partial", "close", "replaced"])
def test_failed_state_lock_entry_releases_only_its_own_file(tmp_path, monkeypatch, failure):
    import errno

    lock = tmp_path / "transaction.lock"
    replacement = tmp_path / "replacement"
    replacement.write_text('{"transaction_id": "other"}', encoding="utf-8")
    original_close = os.close
    write_error = OSError(errno.ENOSPC, "lock write failed")
    closed = []

    def fail_write(payload, stream, **kwargs):
        stream.write('{"pid"')
        raise write_error

    def close_descriptor(fd):
        original_close(fd)
        closed.append(fd)
        if failure == "replaced":
            replacement.replace(lock)
        if failure != "partial":
            raise write_error

    with monkeypatch.context() as mp:
        if failure == "partial":
            mp.setattr(json, "dump", fail_write)
        mp.setattr(os, "close", close_descriptor)
        with pytest.raises(OSError) as error:
            with StateLock(lock, operation="interrupted"):
                pytest.fail("Lock entry should have failed")
        assert error.value is write_error
    assert len(closed) == 1
    if failure == "replaced":
        assert read_state(lock) == {"transaction_id": "other"}
        with pytest.raises(RuntimeError, match="Another OEL state transaction"):
            with StateLock(lock, operation="contender"):
                pass
    else:
        assert not lock.exists()
        with StateLock(lock, operation="retry") as retry:
            assert read_state(lock)["transaction_id"] == retry.transaction_id
        assert not lock.exists()


def test_windows_bootstrap_empty_local_app_data_uses_absolute_default(tmp_path, monkeypatch):
    from tools.installers import bootstrap_install

    monkeypatch.setattr(bootstrap_install.sys, "platform", "win32")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", "")
    user_bin, target = bootstrap_install._user_launcher_location()
    assert user_bin == tmp_path / "AppData/Local/Programs/OEL/bin"
    assert target == user_bin / "oel.cmd"


def test_empty_platform_data_environment_uses_home_defaults(tmp_path: Path) -> None:
    home = tmp_path / "home"

    posix = InstallationPaths.default(
        home=home,
        environ={"XDG_DATA_HOME": "", "XDG_CONFIG_HOME": ""},
        system="Linux",
    )
    assert posix.data_root == home / ".local" / "share" / "oel"
    assert posix.config_root == home / ".config" / "oel"

    windows = InstallationPaths.default(
        home=home,
        environ={"LOCALAPPDATA": "", "APPDATA": ""},
        system="Windows",
    )
    assert windows.data_root == home / "AppData" / "Local" / "OEL"
    assert windows.config_root == home / "AppData" / "Roaming" / "OEL"

    explicit_windows = InstallationPaths.default(
        home=home,
        environ={
            "OEL_DATA_HOME": str(tmp_path / "managed-data"),
            "OEL_CONFIG_HOME": str(tmp_path / "managed-config"),
            "LOCALAPPDATA": str(tmp_path / "local-app-data"),
            "APPDATA": str(tmp_path / "app-data"),
        },
        system="Windows",
    )
    assert explicit_windows.data_root == tmp_path / "managed-data"
    assert explicit_windows.config_root == tmp_path / "managed-config"


def test_workspace_audit_preserves_user_source_and_does_not_import_candidates(tmp_path: Path) -> None:
    workspace_root = tmp_path / "user workspace"
    init_workspace(workspace_root, engine_version="0.25.0")
    config = workspace_root / "configs" / "legacy.yaml"
    config.write_text("scenario_name: user_owned\n", encoding="utf-8")
    candidate = workspace_root / "fsw" / "candidate.yaml"
    candidate.write_text(
        yaml.safe_dump(
            {
                "schema_version": "oel.fswdk.candidate.v1",
                "interfaces": {"onboard_contract": "oel.fsw.boundary.v2"},
                "module": "would_create_a_side_effect_if_imported",
            }
        ),
        encoding="utf-8",
    )
    before = {path: path.read_bytes() for path in (config, candidate)}

    report = audit_workspace(workspace_root, target_version="0.26.0")

    assert report["status"] == "migration_available"
    assert report["effects"] == {
        "user_source_modified": False,
        "workspace_metadata_written": True,
        "code_executed": False,
        "network_used": False,
    }
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize(
    "scenario_text, message",
    [
        ("simulator:\n  unrecognized_field: 1\n", "unrecognized_field"),
        ("scenario_name: first\nscenario_name: second\n", "Duplicate"),
    ],
)
def test_invalid_legacy_scenario_cannot_be_migrated(tmp_path: Path, scenario_text: str, message: str) -> None:
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.1.0")
    scenario = workspace / "configs" / "legacy.yaml"
    scenario.write_text(scenario_text, encoding="utf-8")

    plan = plan_migration(workspace, target_version="1.2.0")

    assert plan["status"] == "invalid"
    report = json.loads(Path(plan["compatibility_report"]).read_text(encoding="utf-8"))
    assert message.casefold() in report["configs"][0]["error"].casefold()
    assert plan["changes"] == []
    assert scenario.read_text(encoding="utf-8") == scenario_text
    assert load_workspace(workspace)["engine"]["locked_version"] == "1.1.0"


def test_workspace_audit_matches_target_release_identity_and_contracts(tmp_path: Path, signing_keys) -> None:
    private, _ = signing_keys
    manifest_path, _ = _release(tmp_path, "1.2.0", private)
    release = json.loads(manifest_path.read_text(encoding="utf-8"))
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.1.0")

    matching = audit_workspace(workspace, target_version="1.2.0", release_manifest=release)
    assert matching["status"] == "compatible"
    assert matching["target"]["release_manifest_sha256"] == hashlib.sha256(canonical_json_bytes(release)).hexdigest()

    mismatch = plan_migration(workspace, target_version="1.3.0", release_manifest=release)
    assert mismatch["status"] == "blocked"
    report = json.loads(Path(mismatch["compatibility_report"]).read_text(encoding="utf-8"))
    assert [issue["code"] for issue in report["issues"]] == ["target_release_version"]

    contracts = {**release["contracts"], "workspace": "oel.workspace.v2", "fsw": "oel.fsw.boundary.v3"}
    report = audit_workspace(workspace, target_version="1.2.0", release_manifest={**release, "contracts": contracts})
    assert report["status"] == "blocked"
    assert [(issue["code"], issue["severity"]) for issue in report["issues"]] == [
        ("target_workspace_contract", "blocked"),
        ("target_fsw_contract", "manual_review"),
    ]


def test_migration_plan_rejects_scenario_changed_after_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.1.0")
    scenario = workspace / "configs" / "legacy.yaml"
    scenario.write_text("scenario_name: reviewed\n", encoding="utf-8")

    def audit_then_edit(*args, **kwargs):
        report = audit_workspace(*args, **kwargs)
        scenario.write_text("scenario_name: edited\n", encoding="utf-8")
        return report

    monkeypatch.setattr(installation_workspace, "audit_workspace", audit_then_edit)

    with pytest.raises(ContractError, match="changed after the compatibility audit"):
        plan_migration(workspace, target_version="1.2.0")
    assert not any((workspace / ".oel" / "migrations").glob("*/migration-plan.json"))


def test_workspace_manifest_symlink_is_rejected_before_resolution(tmp_path: Path) -> None:
    target = tmp_path / "target"
    init_workspace(target, engine_version="0.25.0")
    alias = tmp_path / "alias" / "oel-workspace.yaml"
    alias.parent.mkdir()
    alias.symlink_to(target / "oel-workspace.yaml")

    with pytest.raises(ContractError, match="manifest may not be a symbolic link"):
        load_workspace(alias)


@pytest.mark.parametrize("text", ["[absolute]", "configs/../tests", r"C:\project\files", r"C:files", r"folder\..\files"])
def test_workspace_rejects_nonrelative_or_parent_paths(tmp_path: Path, text: str) -> None:
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.1.0")
    manifest = workspace / "oel-workspace.yaml"
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    raw["paths"]["configs"] = str(workspace / "configs") if text == "[absolute]" else text
    manifest.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ContractError, match="must be a relative path without parent components"):
        load_workspace(workspace)


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("engine", "channel", "development", "engine.channel"),
        ("policy", "network", "always_on", "policy.network"),
        ("policy", "trust_user_code", "false", "policy.trust_user_code"),
    ],
)
def test_workspace_rejects_values_outside_manifest_schema(
    tmp_path: Path, section: str, field: str, value: object, message: str
) -> None:
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.1.0")
    manifest = workspace / "oel-workspace.yaml"
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    raw[section][field] = value
    manifest.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ContractError, match=message):
        load_workspace(workspace)


@pytest.mark.parametrize("windows", [False, True])
def test_workspace_nested_paths_preserve_legacy_v1_identity(tmp_path: Path, monkeypatch, windows: bool) -> None:
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.1.0")
    manifest = workspace / "oel-workspace.yaml"
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    raw["paths"]["configs"] = "project files/configs"
    raw["dependencies"]["lock"] = "project files/requirements.lock"
    manifest.write_text(yaml.safe_dump(raw), encoding="utf-8")
    native_path = PureWindowsPath if windows else Path
    if windows:
        resolve_path = installation_workspace._workspace_relative_path

        def windows_path(*args, **kwargs):
            return PureWindowsPath(resolve_path(*args, **kwargs))

        monkeypatch.setattr(installation_workspace, "_workspace_relative_path", windows_path)
    legacy = {**raw, "paths": {key: str(native_path(value)) for key, value in raw["paths"].items()}}
    expected = hashlib.sha256(canonical_json_bytes(legacy)).hexdigest()
    loaded = load_workspace(workspace)

    assert loaded["paths"]["configs"] == "project files/configs"
    assert loaded["dependencies"]["lock"] == "project files/requirements.lock"
    assert loaded["manifest_sha256"] == expected


@pytest.mark.parametrize("path, content", [
    ("requirements.lock", "demo==2.1"),
    ("fsw/candidate.yaml", "schema_version: obsolete"),
    ("configs/added.yaml", "scenario_name: new_legacy_config"),
])
def test_migration_rechecks_audited_inputs_before_adoption(tmp_path, path, content):
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    plan = plan_migration(workspace, target_version="1.1.0")
    report = Path(plan["compatibility_report"])
    original = report.read_bytes()
    (workspace / path).write_text(content, encoding="utf-8")

    with pytest.raises(ContractError, match="compatibility inputs changed"):
        apply_migration(plan["plan_path"])
    assert report.read_bytes() == original
    assert load_workspace(workspace)["engine"]["locked_version"] == "1.0.0"
    assert not Path(plan["plan_path"]).with_name("migration-receipt.json").exists()


def test_migration_is_explicit_recoverable_and_idempotent(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    init_workspace(workspace_root, engine_version="0.25.0")
    manifest = workspace_root / "oel-workspace.yaml"
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    raw["paths"]["configs"] = "project files/configs"
    manifest.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = workspace_root / raw["paths"]["configs"] / "legacy.yaml"
    config.parent.mkdir(parents=True)
    original = b"scenario_name: user_owned\n"
    config.write_bytes(original)
    if os.name != "nt":
        config.chmod(0o644)
        manifest.chmod(0o640)

    plan = plan_migration(workspace_root, target_version="0.26.0")
    assert config.read_bytes() == original
    assert plan["status"] == "ready"
    receipt = apply_migration(plan["plan_path"])

    assert yaml.safe_load(config.read_text(encoding="utf-8"))["schema_version"] == SCENARIO_SCHEMA_VERSION
    backup = Path(next(item["backup"] for item in receipt["applied"] if item["path"] == "project files/configs/legacy.yaml"))
    assert backup.read_bytes() == original
    if os.name != "nt":
        assert config.stat().st_mode & 0o777 == 0o644
        assert manifest.stat().st_mode & 0o777 == 0o640
    repeated = apply_migration(plan["plan_path"])
    assert repeated["idempotent"] is True
    assert load_workspace(workspace_root)["engine"]["locked_version"] == "0.26.0"


def _managed_developer_source(paths: InstallationPaths, version: str) -> Path:
    from sim.installation.contracts import INSTALLATION_RECORD_SCHEMA, sha256_bytes, sha256_tree

    root = paths.version_root(version)
    source = root / "source"
    source.mkdir(parents=True)
    readme = source / "README.md"
    readme.write_text("original", encoding="utf-8")
    atomic_write_json(root / "installed-tree.json", installation_manager._tree_inventory(source))
    atomic_write_json(root / "release-manifest.json", {})
    atomic_write_json(root / "installation-record.json", {
        "schema_version": INSTALLATION_RECORD_SCHEMA,
        "version": version,
        "status": "developer",
        "source": {"path": "source", "sha256": sha256_tree(source)},
        "release_manifest_sha256": sha256_bytes(canonical_json_bytes({})),
    })
    assert verify_installation(version, paths=paths, full=True)["status"] == "developer"
    return readme


@pytest.mark.parametrize("outcome", [0, 7, None])
def test_dispatch_leases_managed_developer_source(tmp_path, monkeypatch, outcome):
    paths = _paths(tmp_path.resolve())
    version = "1.1.0"
    _managed_developer_source(paths, version)
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version=version)

    def run(command, *, env, **kwargs):
        assert env["OEL_INSTALLATION_DISPOSITION"] == "developer"
        receipt = uninstall(version, paths=paths, dry_run=True)
        assert receipt["status"] == "blocked"
        assert len(receipt["blockers"]["active_leases"]) == 1
        if outcome is None:
            raise OSError("launch failed")
        return subprocess.CompletedProcess(command, outcome)

    monkeypatch.setattr("sim.installation.cli.subprocess.run", run)
    assert uninstall(version, paths=paths, dry_run=True)["status"] == "ready"
    if outcome is None:
        with pytest.raises(OSError, match="launch failed"):
            _dispatch("doctor", [], paths=paths, workspace_path=workspace)
    else:
        assert _dispatch("doctor", [], paths=paths, workspace_path=workspace) == outcome
    assert uninstall(version, paths=paths, dry_run=True)["status"] == "ready"


def test_checkout_dispatch_does_not_lease_matching_installation(tmp_path, monkeypatch):
    paths = _paths(tmp_path.resolve())
    version = "1.1.0"
    _managed_developer_source(paths, version)
    monkeypatch.setattr("sim.installation.cli.source_project_version", lambda **kwargs: version)

    def run(command, **kwargs):
        assert uninstall(version, paths=paths, dry_run=True)["status"] == "ready"
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("sim.installation.cli.subprocess.run", run)
    assert _dispatch("doctor", [], paths=paths, workspace_path=None) == 0


def test_workspace_use_rejects_engine_with_stale_source_inventory(tmp_path, capsys):
    paths = _paths(tmp_path.resolve())
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    register_workspace(workspace, registry_path=paths.workspaces_state)
    manifest = workspace / "oel-workspace.yaml"
    original_manifest = manifest.read_bytes()
    original_registry = paths.workspaces_state.read_bytes()

    version = "1.1.0"
    readme = _managed_developer_source(paths, version)
    readme.write_text("revised", encoding="utf-8")
    assert verify_installation(version, paths=paths, full=True)["status"] == "modified"

    args = [
        "--data-root", str(paths.data_root), "--config-root", str(paths.config_root),
        "workspace", "use", str(workspace), version,
    ]
    assert main(args) == 2
    assert "not installed and verified" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert manifest.read_bytes() == original_manifest
    assert paths.workspaces_state.read_bytes() == original_registry
    assert not (workspace / ".oel" / "pins.json").exists()

    readme.write_text("original", encoding="utf-8")
    assert main(args) == 0
    assert load_workspace(workspace)["engine"]["locked_version"] == version


@pytest.mark.parametrize("migration", [False, True])
def test_workspace_rollback_tracks_last_distinct_pin(tmp_path, migration):
    paths = _paths(tmp_path)
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    manifest = workspace / "oel-workspace.yaml"
    if os.name != "nt":
        manifest.chmod(0o640)
    _write_workspace_pin(workspace, "1.1.0", paths=paths)
    if migration:
        plan = plan_migration(workspace, target_version="1.2.0")
        apply_migration(plan["plan_path"], registry_path=paths.workspaces_state)
        expected = "1.1.0"
    else:
        _write_workspace_pin(workspace, "1.1.0", paths=paths)
        expected = "1.0.0"
    assert main([
        "--data-root", str(paths.data_root), "--config-root", str(paths.config_root),
        "workspace", "rollback", str(workspace),
    ]) == 0
    assert load_workspace(workspace)["engine"]["locked_version"] == expected
    assert read_state(paths.workspaces_state)["workspaces"]["workspace"]["locked_version"] == expected
    if os.name != "nt":
        assert manifest.stat().st_mode & 0o777 == 0o640


def _apply_managed_migration(paths: InstallationPaths, plan_path: str) -> int:
    return main([
        "--data-root", str(paths.data_root), "--config-root", str(paths.config_root),
        "workspace", "migrate", "--apply-plan", plan_path,
    ])


def test_managed_migration_updates_the_registered_pin_and_preserves_receipt(tmp_path, capsys):
    paths = _paths(tmp_path)
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    register_workspace(workspace, registry_path=paths.workspaces_state)
    prior = read_state(paths.workspaces_state)["workspaces"]["workspace"]
    plan = plan_migration(workspace, target_version="1.1.0")

    assert _apply_managed_migration(paths, plan["plan_path"]) == 0
    result = json.loads(capsys.readouterr().out)
    receipt = Path(result["receipt_path"])
    receipt_bytes = receipt.read_bytes()
    loaded = load_workspace(workspace)
    current = read_state(paths.workspaces_state)["workspaces"]["workspace"]
    assert current == {**prior, "locked_version": "1.1.0", "manifest_sha256": loaded["manifest_sha256"]}
    assert uninstall("1.1.0", paths=paths)["blockers"]["workspaces"] == ["workspace"]

    assert _apply_managed_migration(paths, plan["plan_path"]) == 0
    assert json.loads(capsys.readouterr().out)["idempotent"] is True
    assert receipt.read_bytes() == receipt_bytes


def test_workspace_registry_resolves_legacy_path_spellings_for_live_pins(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    legacy_path = workspace.parent / "unmaterialized" / ".." / workspace.name
    registry = {"workspaces": {"workspace": {"path": str(legacy_path)}}}

    assert registered_workspace_versions(registry) == {"1.0.0": ["workspace"]}


def test_managed_migration_updates_registration_with_legacy_path_spelling(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    register_workspace(workspace, registry_path=paths.workspaces_state)
    registry = read_state(paths.workspaces_state)
    registry["workspaces"]["workspace"]["path"] = str(workspace.parent / "unmaterialized" / ".." / workspace.name)
    atomic_write_json(paths.workspaces_state, registry)

    plan = plan_migration(workspace, target_version="1.1.0")
    apply_migration(plan["plan_path"], registry_path=paths.workspaces_state)

    assert read_state(paths.workspaces_state)["workspaces"]["workspace"]["locked_version"] == "1.1.0"


def test_managed_migration_preserves_unregistered_workspace_status(tmp_path, capsys):
    paths = _paths(tmp_path)
    registered = tmp_path / "registered"
    workspace = tmp_path / "unregistered"
    init_workspace(registered, workspace_id="shared", engine_version="1.0.0")
    register_workspace(registered, registry_path=paths.workspaces_state)
    init_workspace(workspace, workspace_id="shared", engine_version="1.0.0")
    old_registry = paths.workspaces_state.read_bytes()
    plan = plan_migration(workspace, target_version="1.1.0")

    assert _apply_managed_migration(paths, plan["plan_path"]) == 0
    assert json.loads(capsys.readouterr().out)["target"]["version"] == "1.1.0"
    assert load_workspace(workspace)["engine"]["locked_version"] == "1.1.0"
    assert paths.workspaces_state.read_bytes() == old_registry


@pytest.mark.parametrize("failure", ["registry", "receipt"])
def test_managed_migration_rolls_back_workspace_and_registry_on_publish_failure(tmp_path, capsys, monkeypatch, failure):
    paths = _paths(tmp_path)
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    register_workspace(workspace, registry_path=paths.workspaces_state)
    manifest = workspace / "oel-workspace.yaml"
    scenario = workspace / "configs" / "legacy.yaml"
    scenario.write_bytes(b"scenario_name: old_example\r\n")
    plan = plan_migration(workspace, target_version="1.1.0")
    receipt = Path(plan["plan_path"]).with_name("migration-receipt.json")
    original = {path: path.read_bytes() for path in (manifest, scenario, paths.workspaces_state)}

    def fail_publication(path, payload):
        if Path(path) == (paths.workspaces_state if failure == "registry" else receipt):
            assert paths.transaction_lock.is_file()
            raise RuntimeError("simulated publication failure")
        return atomic_write_json(path, payload)

    monkeypatch.setattr(installation_workspace, "atomic_write_json", fail_publication)
    assert _apply_managed_migration(paths, plan["plan_path"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["message"] == "simulated publication failure"
    assert not receipt.exists()
    assert not (workspace / ".oel" / "pins.json").exists()
    assert {path: path.read_bytes() for path in original} == original


def test_cleanup_and_uninstall_protect_live_pins_from_legacy_stale_registrations(tmp_path, monkeypatch):
    paths = _paths(tmp_path)
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    register_workspace(workspace, registry_path=paths.workspaces_state)
    plan = plan_migration(workspace, target_version="1.1.0")
    apply_migration(plan["plan_path"])
    assert read_state(paths.workspaces_state)["workspaces"]["workspace"]["locked_version"] == "1.0.0"
    versions = ("1.0.0", "1.1.0", "1.2.0")
    for version in versions:
        paths.version_root(version).mkdir(parents=True)
    atomic_write_json(paths.installations_state, {"installations": {version: {} for version in versions}})
    monkeypatch.setattr(installation_manager, "verify_installation", lambda version, **_kwargs: {"version": version})

    assert uninstall("1.1.0", paths=paths)["blockers"]["workspaces"] == ["workspace"]
    with pytest.raises(RuntimeError, match="Cannot uninstall referenced OEL 1.1.0"):
        uninstall("1.1.0", paths=paths, dry_run=False)
    assert cleanup(paths=paths, keep=0)["candidates"] == ["1.2.0"]
    assert cleanup(paths=paths, keep=0, dry_run=False)["removed"] == ["1.2.0"]
    assert paths.version_root("1.0.0").exists()
    assert paths.version_root("1.1.0").exists()


@pytest.mark.parametrize("operation", ["cleanup", "uninstall"])
def test_removal_rechecks_live_pins_under_the_update_lock(tmp_path, monkeypatch, operation):
    paths = _paths(tmp_path)
    workspace = tmp_path / "workspace"
    init_workspace(workspace, engine_version="1.0.0")
    register_workspace(workspace, registry_path=paths.workspaces_state)
    target = "1.1.0"
    plan = plan_migration(workspace, target_version=target)
    paths.version_root(target).mkdir(parents=True)
    atomic_write_json(paths.installations_state, {"installations": {target: {}}})
    monkeypatch.setattr(installation_manager, "verify_installation", lambda version, **_kwargs: {"version": version})

    class LockWithMigration(StateLock):
        def __enter__(self):
            lock = super().__enter__()
            apply_migration(plan["plan_path"])
            return lock

    monkeypatch.setattr(installation_manager, "StateLock", LockWithMigration)
    if operation == "cleanup":
        assert cleanup(paths=paths, keep=0, dry_run=False)["removed"] == []
    else:
        with pytest.raises(RuntimeError, match="Cannot uninstall referenced OEL 1.1.0"):
            uninstall(target, paths=paths, dry_run=False)
    assert paths.version_root(target).is_dir()


def test_developer_activation_preserves_working_stable_launcher(tmp_path, signing_keys):
    private, _ = signing_keys
    path, _ = _release(tmp_path, "1.1.0", private)
    manifest = read_state(path)
    del manifest["signature"]
    atomic_write_json(path, manifest)
    paths = _paths(tmp_path)
    install_release(path, paths=paths, require_signature=False, create_runtime=False)
    assert verify_installation("1.1.0", paths=paths, full=True)["status"] == "developer"
    atomic_write_json(paths.current_state, {"current": "1.0.0"})
    launcher = paths.launcher / "oel"
    launcher.write_bytes(b"existing launcher")
    with pytest.raises(RuntimeError, match="official release"):
        activate("1.1.0", paths=paths)
    assert launcher.read_bytes() == b"existing launcher"
    assert read_state(paths.current_state) == {"current": "1.0.0"}


def test_side_by_side_install_activation_rollback_integrity_and_uninstall(
    tmp_path: Path,
    signing_keys: tuple[object, dict[str, RSAPublicKey]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private, keys = signing_keys
    paths = _paths(tmp_path, keys)
    manifest_a, _ = _release(tmp_path, "0.25.0", private, include_wheel=True)
    manifest_b, _ = _release(tmp_path, "0.26.0", private, include_wheel=True)
    workspace_root = tmp_path / "workspace"
    init_workspace(workspace_root, engine_version="0.25.0")
    register_workspace(workspace_root, registry_path=paths.workspaces_state)

    first = _install_minimal_official(manifest_a, paths=paths, public=keys, monkeypatch=monkeypatch)
    second = _install_minimal_official(manifest_b, paths=paths, public=keys, monkeypatch=monkeypatch)
    assert first["installation"]["status"] == "official"
    assert second["installation"]["status"] == "official"
    activate("0.25.0", paths=paths)
    activate("0.26.0", paths=paths)
    assert load_workspace(workspace_root)["engine"]["locked_version"] == "0.25.0"
    assert rollback(paths=paths)["current"] == "0.25.0"

    blocked = uninstall("0.25.0", paths=paths, dry_run=True)
    assert blocked["status"] == "blocked"
    assert blocked["blockers"]["workspaces"]
    source = next(paths.version_root("0.26.0").glob("source/*"))
    (source / "run_simulation.py").write_text("modified\n", encoding="utf-8")
    assert verify_installation("0.26.0", paths=paths, full=True)["status"] == "modified"


def test_signed_download_is_installable_by_local_manifest(
    tmp_path: Path, signing_keys: tuple[object, dict[str, RSAPublicKey]],
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    private, keys = signing_keys
    paths = _paths(tmp_path, keys)
    manifest, _ = _release(tmp_path, "0.26.0", private, include_wheel=True)
    downloaded = download_release(manifest.as_uri(), paths=paths, public_keys=keys, allow_local_file=True)
    _patch_minimal_runtime(monkeypatch)
    argv = [
        "--data-root", str(paths.data_root), "--config-root", str(paths.config_root),
        "update", "install", downloaded["manifest"],
    ]
    for repeated in (False, True):
        assert main(argv) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["installation"]["status"] == "official"
        assert result["idempotent"] is repeated
    wheel = next(Path(downloaded["wheelhouse"]).glob("*.whl"))
    wheel.write_bytes(b"changed")
    assert main(argv) == 2
    assert "size mismatch" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_signed_bundle_inherits_profile_and_rejects_same_version_conflicts(
    tmp_path: Path, signing_keys: tuple[object, dict[str, RSAPublicKey]],
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    private, keys = signing_keys
    paths = _paths(tmp_path, keys)
    _patch_minimal_runtime(monkeypatch)
    argv = ["--data-root", str(paths.data_root), "--config-root", str(paths.config_root), "update", "install-bundle"]
    for version in ("0.25.0", "0.26.0"):
        manifest, _ = _release(tmp_path, version, private, include_wheel=True)
        unsigned = json.loads(manifest.read_text(encoding="utf-8"))
        unsigned.pop("signature")
        unsigned["profiles"] = ["core", "game"]
        wheels = list((manifest.parent / "wheelhouse").glob("*.whl"))
        unsigned["supply_chain"]["installation_integrity"] = build_installation_integrity(
            manifest.parent / f"source-{version}", interpreter="bin/python",
            provider={"boundary": "external-interpreter", "trust": "operator-owned"},
            profile_wheels={"core": wheels, "game": wheels},
        )
        atomic_write_json(manifest, sign_payload(unsigned, private))  # type: ignore[arg-type]
        options = ["--profile", "game"] if version == "0.25.0" else []
        assert main([*argv, str(manifest.parent), *options]) == 0
        assert json.loads(capsys.readouterr().out)["installation"]["profile"] == "game"
        atomic_write_json(paths.current_state, {"current": version})

    assert main([*argv, str(manifest.parent), "--profile", "core"]) == 2
    assert "already installed with profile 'game'" in json.loads(capsys.readouterr().out)["error"]["message"]
    unsigned["published_at"] = "2026-08-16T00:00:00Z"
    atomic_write_json(manifest, sign_payload(unsigned, private))  # type: ignore[arg-type]
    assert main([*argv, str(manifest.parent)]) == 2
    assert "different release manifest" in json.loads(capsys.readouterr().out)["error"]["message"]
    existing = verify_installation(version, paths=paths, full=True)
    assert existing["status"] == "official"
    assert existing["profile"] == "game"


def test_existing_install_reverification_rejects_source_tamper(
    tmp_path: Path,
    signing_keys: tuple[object, dict[str, RSAPublicKey]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private, keys = signing_keys
    paths = _paths(tmp_path, keys)
    manifest, _ = _release(tmp_path, "0.26.0", private, include_wheel=True)
    _install_minimal_official(manifest, paths=paths, public=keys, monkeypatch=monkeypatch)
    source = next(paths.version_root("0.26.0").glob("source/*"))
    (source / "run_simulation.py").write_text("tampered\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="not verified"):
        install_release(
            manifest,
            paths=paths,
            public_keys=keys,
            create_runtime=True,
            offline_wheelhouse=manifest.parent / "wheelhouse",
        )


@pytest.mark.skipif(os.name == "nt", reason="POSIX virtualenv interpreters are symlinks")
def test_managed_runtime_selection_preserves_virtualenv_python_symlink(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    root = paths.version_root("0.26.0")
    source = root / "source" / "orbital-engineering-lab-0.26.0"
    source.mkdir(parents=True)
    runtime_python = root / "runtime" / "bin" / "python"
    runtime_python.parent.mkdir(parents=True)
    runtime_python.symlink_to(Path(sys.executable).resolve())
    atomic_write_json(
        root / "installation-record.json",
        {
            "runtime": {
                "created": True,
                "python": str(root / ".transaction" / "runtime" / "bin" / "python"),
            },
            "source": {"path": str(source.relative_to(root))},
        },
    )

    selected_source, selected_python = _source_and_python("0.26.0", paths)

    assert selected_source == source.resolve()
    assert selected_python == runtime_python.absolute()
    assert selected_python != runtime_python.resolve()

    dispatched_source, dispatched_python = _source_from_record("0.26.0", paths)
    assert dispatched_source == source.resolve()
    assert dispatched_python == runtime_python.absolute()
    assert dispatched_python != runtime_python.resolve()

    launchers = write_launchers("0.26.0", paths=paths)
    posix_launcher = Path(launchers["posix"]).read_text(encoding="utf-8")
    windows_launcher = Path(launchers["windows"]).read_text(encoding="utf-8")
    assert f"--data-root '{paths.data_root}'" in posix_launcher
    assert f"--config-root '{paths.config_root}'" in posix_launcher
    assert f'--data-root "{paths.data_root}"' in windows_launcher
    assert f'--config-root "{paths.config_root}"' in windows_launcher
    runtime_python.unlink()


def test_dispatch_does_not_inherit_another_runs_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _paths(tmp_path)
    inherited = {
        "OEL_WORKSPACE_ROOT": str(tmp_path / "previous"),
        "OEL_ENGINE_EDITION": "public",
        "OEL_RELEASE_MANIFEST_SHA256": "a" * 64,
        "OEL_INSTALLATION_TRANSACTION_ID": "previous",
    }
    for key, value in inherited.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        "sim.installation.cli._selected_engine",
        lambda *_: ("0.26.0", tmp_path, Path(sys.executable), "developer", False),
    )

    def fake_run(command, *, env, **kwargs):
        assert env["OEL_INSTALLATION_DISPOSITION"] == "developer"
        assert not set(inherited).intersection(env)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("sim.installation.cli.subprocess.run", fake_run)
    assert _dispatch("runs", ["--help"], paths=paths, workspace_path=None) == 0


def test_managed_dispatch_disables_source_bytecode_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _paths(tmp_path)
    version_root = paths.version_root("0.26.0")
    version_root.mkdir(parents=True)
    atomic_write_json(
        version_root / "installation-record.json",
        {
            "edition": "public",
            "release_manifest_sha256": "fixture-manifest",
            "transaction_id": "fixture-transaction",
        },
    )
    source = tmp_path / "installed source"
    source.mkdir()
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        "sim.installation.cli._selected_engine",
        lambda _paths, _workspace: ("0.26.0", source, Path(sys.executable), "official", True),
    )

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["command"] = command
        captured["environment"] = kwargs["env"]
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("sim.installation.cli.subprocess.run", fake_run)

    assert _dispatch("doctor", [], paths=paths, workspace_path=None) == 0
    environment = captured["environment"]
    assert isinstance(environment, dict)
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"
    assert environment["OEL_ENGINE_EDITION"] == "public"
    assert environment["OEL_RELEASE_MANIFEST_SHA256"] == "fixture-manifest"
    assert environment["OEL_INSTALLATION_TRANSACTION_ID"] == "fixture-transaction"


def test_managed_dispatch_routes_hosted_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _paths(tmp_path)
    version_root = paths.version_root("0.26.0")
    version_root.mkdir(parents=True)
    atomic_write_json(
        version_root / "installation-record.json",
        {
            "edition": "public",
            "release_manifest_sha256": "fixture-manifest",
            "transaction_id": "fixture-transaction",
        },
    )
    source = tmp_path / "installed source"
    source.mkdir()
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        "sim.installation.cli._selected_engine",
        lambda _paths, _workspace: ("0.26.0", source, Path(sys.executable), "official", True),
    )

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured["command"] = command
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("sim.installation.cli.subprocess.run", fake_run)

    assert _dispatch("hosted", ["--help"], paths=paths, workspace_path=None) == 0
    assert captured["command"][0:4] == [sys.executable, "-I", "-B", "-c"]
    assert captured["command"][5:] == [str(source), "sim.hosted_client", "--help"]


@pytest.mark.parametrize(
    ("arguments", "module"),
    [
        (["capabilities", "--scope", "discovery"], "sim.study_planning"),
        (["schema", "oel.hosted_study_plan.v2"], "sim.study_planning"),
        (["preflight", "--help"], "sim.study_planning"),
        (["plan-review", "--help"], "sim.study_planning"),
        (["prepare-feedback", "--help"], "sim.study_planning"),
        (["build", "--help"], "sim.study"),
        (["inspect", "bundle"], "sim.study"),
        (["replay", "bundle"], "sim.study"),
        (["--help"], "sim.study"),
    ],
)
def test_dispatch_preserves_both_study_cli_workflows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: list[str], module: str
) -> None:
    paths = _paths(tmp_path)
    monkeypatch.setattr(
        "sim.installation.cli._selected_engine",
        lambda _paths, _workspace: (None, tmp_path, Path(sys.executable), "developer", False),
    )
    captured = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("sim.installation.cli.subprocess.run", fake_run)
    assert _dispatch("study", arguments, paths=paths, workspace_path=None) == 0
    assert len(captured) == 1
    assert captured[0][0:4] == [sys.executable, "-I", "-B", "-c"]
    assert captured[0][5:] == [str(tmp_path), module, *arguments]


def test_wrong_platform_and_source_version_are_rejected(
    tmp_path: Path,
    signing_keys: tuple[object, dict[str, RSAPublicKey]],
) -> None:
    private, keys = signing_keys
    wrong_platform = "Windows" if platform.system() != "Windows" else "Linux"
    manifest, _ = _release(tmp_path, "0.25.0", private, artifact_platform=wrong_platform)
    with pytest.raises(ContractError, match="no source artifact"):
        install_release(manifest, paths=_paths(tmp_path, keys), public_keys=keys, create_runtime=False)

    manifest, _ = _release(tmp_path / "mismatch", "0.26.0", private)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["version"] = "0.27.0"
    payload = sign_payload(payload, private)  # type: ignore[arg-type]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ContractError, match="does not match signed manifest"):
        install_release(manifest, paths=_paths(tmp_path / "mismatch", keys), public_keys=keys, create_runtime=False)


@pytest.mark.parametrize("defect", [None, "wheel", "manifest", "extra"])
def test_online_release_fetches_only_signed_bundle_wheels(
    tmp_path: Path, signing_keys: tuple[object, dict[str, RSAPublicKey]], defect: str | None,
) -> None:
    import hashlib

    private, keys = signing_keys
    manifest_path, _ = _release(tmp_path, "0.32.0", private)
    manifest = json.loads(manifest_path.read_text())
    contents = b"qualified native wheel bytes"
    wheel = {
        "name": "native-0.1-py3-none-any.whl", "kind": "wheel",
        "path": "wheelhouse/native-0.1-py3-none-any.whl", "bytes": len(contents),
        "sha256": hashlib.sha256(contents).hexdigest(), "media_type": "application/zip",
    }
    manifest["artifacts"].append(wheel)
    manifest["architecture"] = platform.machine()
    manifest["supply_chain"] = {"offline_runtime_qualification": {"python": platform.python_version()}}
    manifest = sign_payload(manifest, private)  # type: ignore[arg-type]
    manifest_path.write_text(json.dumps(manifest))
    tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    bundle = manifest_path.parent / f"oel-public-0.32.0-{platform.machine().lower()}-{tag}.bundle.zip"
    bundled = dict(manifest)
    if defect == "manifest":
        bundled["version"] = "0.31.0"
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("release-manifest.json", json.dumps(bundled))
        archive.writestr(wheel["path"], b"tampered" if defect == "wheel" else contents)
        if defect == "extra":
            archive.writestr("wheelhouse/unlisted.whl", b"untrusted")
    if defect:
        with pytest.raises((ContractError, ValueError)):
            download_release(manifest_path.as_uri(), paths=_paths(tmp_path), public_keys=keys, allow_local_file=True)
        assert not (_paths(tmp_path).cache / "public/stable/0.32.0/wheelhouse").exists()
    else:
        receipt = download_release(manifest_path.as_uri(), paths=_paths(tmp_path), public_keys=keys, allow_local_file=True)
        assert (Path(receipt["wheelhouse"]) / wheel["name"]).read_bytes() == contents
        assert verify_payload(json.loads(Path(receipt["manifest"]).read_text()), keys)


def test_bundled_online_download_rejects_wrong_minor_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def network(*args: object, **kwargs: object) -> None:
        pytest.fail("A mismatched runtime must fail before downloading or pip")
    monkeypatch.setattr("sim.installation.manager._download_url", network)
    manifest = {
        "version": "0.32.0", "artifacts": [{"kind": "wheel"}],
        "supply_chain": {"offline_runtime_qualification": {"python": f"3.{sys.version_info.minor + 1}.0"}},
    }
    with pytest.raises(ContractError, match="qualified for CPython"):
        download_release_wheelhouse(manifest, "https://example.test/release-manifest.json", tmp_path)


@pytest.mark.parametrize("system,machine", [("Linux", "x86_64"), ("Windows", "AMD64"), ("Darwin", "x86_64")])
def test_bootstrap_rejects_other_hosts_before_python_selection_or_artifact_download(
    monkeypatch: pytest.MonkeyPatch, system: str, machine: str,
) -> None:
    from tools.installers import bootstrap_install as bootstrap

    manifest = {"version": "0.35.0", "platforms": ["Darwin"], "architecture": "arm64"}
    calls = []
    monkeypatch.setattr(bootstrap, "_fetch", lambda *a, **k: json.dumps(manifest).encode())
    monkeypatch.setattr(bootstrap, "_validate_bootstrap_manifest", lambda value, **k: value)
    monkeypatch.setattr(bootstrap, "TRUSTED_KEYS_RENDERED", "true")
    monkeypatch.setattr(bootstrap, "TRUSTED_KEYS_B64", base64.b64encode(b"{}").decode())
    monkeypatch.setattr(bootstrap, "_validate_trusted_keys_payload", lambda value: value)
    monkeypatch.setattr(bootstrap, "_verify", lambda *a: calls.append("signature") or True)
    monkeypatch.setattr(bootstrap.platform, "system", lambda: system)
    monkeypatch.setattr(bootstrap.platform, "machine", lambda: machine)
    monkeypatch.setattr(bootstrap, "_use_qualified_python", lambda *a: pytest.fail("interpreter selection reached"))
    monkeypatch.setattr(bootstrap, "_fetch_to_file", lambda *a, **k: pytest.fail("artifact download reached"))
    with pytest.raises(SystemExit, match="source-build instructions"):
        bootstrap.main(["--manifest-url", "https://example.test/release-manifest.json"])
    assert calls == ["signature"]

    monkeypatch.setattr(bootstrap, "_verify", lambda *a: False)
    with pytest.raises(SystemExit, match="signature verification failed"):
        bootstrap.main(["--manifest-url", "https://example.test/release-manifest.json"])


@pytest.mark.parametrize("expected,actual", [("arm64", "aarch64"), ("x86_64", "AMD64"), ("any", "x86_64")])
def test_bootstrap_host_admission_normalizes_architecture_aliases(monkeypatch, expected, actual):
    from tools.installers import bootstrap_install as bootstrap

    monkeypatch.setattr(bootstrap.platform, "system", lambda: "Linux")
    monkeypatch.setattr(bootstrap.platform, "machine", lambda: actual)
    bootstrap._validate_host_compatibility({"version": "0.35.0", "platforms": ["Linux"], "architecture": expected})


def test_bootstrap_uses_canonical_provider_for_symlinked_python(tmp_path, monkeypatch):
    from tools.installers import bootstrap_install

    provider = tmp_path / "provider" / "python3.11"
    provider.parent.mkdir()
    provider.touch()
    alias = tmp_path / "bin" / "python3.11"
    alias.parent.mkdir()
    alias.symlink_to(provider)
    monkeypatch.setattr(bootstrap_install.sys, "version_info", (3, 11, 0))
    monkeypatch.setattr(bootstrap_install.sys, "_base_executable", str(alias))
    calls = []
    monkeypatch.setattr(bootstrap_install.os, "execv", lambda path, args: calls.append((path, args)))
    manifest = {"artifacts": [{"kind": "wheel"}], "supply_chain": {"offline_runtime_qualification": {"python": "3.11"}}}
    bootstrap_install._use_qualified_python(manifest)
    assert calls == [(str(provider), [str(provider), str(Path(bootstrap_install.__file__).resolve()), *sys.argv[1:]])]
    monkeypatch.setattr(bootstrap_install.sys, "_base_executable", str(provider))
    bootstrap_install._use_qualified_python(manifest)
    assert len(calls) == 1


def test_bootstrap_selects_signed_qualified_python_before_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tools.installers import bootstrap_install

    monkeypatch.setattr(bootstrap_install.sys, "version_info", (3, 14, 0))
    monkeypatch.setattr(bootstrap_install.shutil, "which", lambda name: "/trusted/python3.11" if name == "python3.11" else None)
    monkeypatch.setattr(bootstrap_install.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0))
    calls = []
    def execute(path: str, arguments: list[str]) -> None:
        calls.append((path, arguments))
        raise RuntimeError("verified interpreter selected")
    monkeypatch.setattr(bootstrap_install.os, "execv", execute)
    manifest = {"artifacts": [{"kind": "wheel"}], "supply_chain": {"offline_runtime_qualification": {"python": "3.11.14"}}}
    with pytest.raises(RuntimeError, match="verified interpreter selected"):
        bootstrap_install._use_qualified_python(manifest)
    assert calls[0][0] == "/trusted/python3.11"
    monkeypatch.setattr(bootstrap_install.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="requires CPython 3.11"):
        bootstrap_install._use_qualified_python(manifest)


def test_channel_compares_publication_instants_across_offsets_and_precision(tmp_path, signing_keys):
    private, keys = signing_keys
    paths = _paths(tmp_path, keys)
    channel_path = tmp_path / "channel.json"

    def check(stamp):
        channel = {
            "schema_version": CHANNEL_INDEX_SCHEMA,
            "edition": "public",
            "channel": "stable",
            "latest": "1.1.0",
            "manifest_url": (tmp_path / "release.json").as_uri(),
            "published_at": stamp,
        }
        atomic_write_json(channel_path, sign_payload(channel, private))
        return check_channel(channel_path.as_uri(), public_keys=keys, paths=paths, allow_local_file=True)

    check("2026-08-15T00:00:00Z")
    assert check("2026-08-15T00:00:00.123Z")["status"] == "ready"
    assert check("2026-08-14T22:00:01-02:00")["status"] == "ready"
    before = paths.channel_state.read_bytes()
    with pytest.raises(ContractError, match="timestamp rollback"):
        check("2026-08-15T00:10:00+01:00")
    with pytest.raises(ContractError, match="published_at"):
        check("2026-08-15T00:10:00")
    assert paths.channel_state.read_bytes() == before


def test_download_preserves_signed_manifest_and_rejects_feed_rollback(
    tmp_path: Path,
    signing_keys: tuple[object, dict[str, RSAPublicKey]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private, keys = signing_keys
    manifest_path, _ = _release(tmp_path, "0.26.0", private, include_wheel=True)
    paths = _paths(tmp_path, keys)
    receipt = download_release(manifest_path.as_uri(), paths=paths, public_keys=keys, allow_local_file=True)
    downloaded = json.loads(Path(receipt["manifest"]).read_text(encoding="utf-8"))
    assert verify_payload(downloaded, keys)
    _install_minimal_official(Path(receipt["manifest"]), paths=paths, public=keys, monkeypatch=monkeypatch)

    channel = {
        "schema_version": CHANNEL_INDEX_SCHEMA,
        "edition": "public",
        "channel": "stable",
        "latest": "0.26.0",
        "manifest_url": manifest_path.as_uri(),
        "published_at": "2026-08-15T00:00:00Z",
    }
    channel_path = tmp_path / "channel.json"
    channel_path.write_text(json.dumps(sign_payload(channel, private)), encoding="utf-8")  # type: ignore[arg-type]
    configured = configure_channel(
        channel_path.as_uri(),
        paths=paths,
        source="test-bootstrap",
        allow_local_file=True,
    )
    assert Path(configured["path"]).is_file()
    assert configured_channel_url(paths=paths, allow_local_file=True) == channel_path.as_uri()
    check_channel(public_keys=keys, paths=paths, allow_local_file=True)
    channel["latest"] = "0.25.0"
    channel_path.write_text(json.dumps(sign_payload(channel, private)), encoding="utf-8")  # type: ignore[arg-type]
    with pytest.raises(ContractError, match="rollback rejected"):
        check_channel(public_keys=keys, paths=paths, allow_local_file=True)


@pytest.mark.parametrize("cached, expected_range", [(b"ab", "bytes=2-"), (b"stale", None)])
def test_download_resumes_only_short_partial_files(tmp_path, monkeypatch, cached, expected_range):
    target = tmp_path / "release.tar.gz.partial"
    target.write_bytes(cached)

    def open_response(request, *, timeout):
        assert request.get_header("Range") == expected_range
        response = io.BytesIO(b"cde" if expected_range else b"abcde")
        response.status = 206 if expected_range else 200
        return response

    monkeypatch.setattr(installation_manager, "_open_pinned_url", open_response)
    installation_manager._download_url("https://example.org/source", target, max_bytes=5)
    assert target.read_bytes() == b"abcde"


def test_download_cache_isolated_by_edition_and_channel(
    tmp_path: Path,
    signing_keys: tuple[object, dict[str, RSAPublicKey]],
) -> None:
    private, keys = signing_keys
    stable_manifest, _ = _release(tmp_path / "stable", "0.26.0", private)
    preview_manifest, _ = _release(tmp_path / "preview", "0.26.0", private)
    preview_payload = json.loads(preview_manifest.read_text(encoding="utf-8"))
    preview_payload.pop("signature")
    preview_payload["channel"] = "preview"
    preview_manifest.write_text(
        json.dumps(sign_payload(preview_payload, private)),  # type: ignore[arg-type]
        encoding="utf-8",
    )
    paths = _paths(tmp_path / "managed", keys)

    stable = download_release(stable_manifest.as_uri(), paths=paths, public_keys=keys, allow_local_file=True)
    preview = download_release(preview_manifest.as_uri(), paths=paths, public_keys=keys, allow_local_file=True)

    assert Path(stable["manifest"]).parent != Path(preview["manifest"]).parent
    assert json.loads(Path(stable["manifest"]).read_text(encoding="utf-8"))["channel"] == "stable"
    assert json.loads(Path(preview["manifest"]).read_text(encoding="utf-8"))["channel"] == "preview"


def test_engine_lease_checks_selected_version_while_holding_transaction_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _paths(tmp_path)
    version_root = paths.version_root("0.26.0")
    version_root.mkdir(parents=True)

    class RemovingLock:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> None:
            shutil.rmtree(version_root)

        def __exit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr("sim.installation.cli.StateLock", RemovingLock)

    with pytest.raises(RuntimeError, match="disappeared before it could be leased"):
        with _engine_lease(paths, "0.26.0"):
            pytest.fail("missing selected engine must not be dispatched")


def test_engine_lease_exits_during_another_state_transaction(tmp_path: Path) -> None:
    paths = _paths(tmp_path)
    version = "1.1.0"
    version_root = paths.version_root(version)
    version_root.mkdir(parents=True)
    lease_root = version_root / "leases"

    with ExitStack() as run:
        run.enter_context(_engine_lease(paths, version))
        assert len(list(lease_root.iterdir())) == 1
        with StateLock(paths.transaction_lock, operation="concurrent workspace registration"):
            run.close()
            assert list(lease_root.iterdir()) == []
            assert paths.transaction_lock.is_file()


def test_install_latest_uses_configured_channel_without_activation(
    tmp_path: Path,
    signing_keys: tuple[object, dict[str, RSAPublicKey]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private, keys = signing_keys
    manifest_path, _ = _release(tmp_path, "0.26.0", private, include_wheel=True)
    channel = {
        "schema_version": CHANNEL_INDEX_SCHEMA,
        "edition": "public",
        "channel": "stable",
        "latest": "0.26.0",
        "manifest_url": manifest_path.as_uri(),
        "published_at": "2026-08-15T00:00:00Z",
    }
    channel_path = tmp_path / "channel.json"
    channel_path.write_text(json.dumps(sign_payload(channel, private)), encoding="utf-8")  # type: ignore[arg-type]
    paths = _paths(tmp_path / "managed", keys)
    configure_channel(
        channel_path.as_uri(),
        paths=paths,
        source="test-bootstrap",
        allow_local_file=True,
    )
    _patch_minimal_runtime(monkeypatch)

    receipt = install_latest_release(
        paths=paths,
        public_keys=keys,
        create_runtime=True,
        allow_local_file=True,
    )

    assert receipt["status"] == "ready"
    assert receipt["version"] == "0.26.0"
    assert receipt["activated"] is False
    assert receipt["workspace_modified"] is False
    assert not paths.current_state.exists()
    assert verify_installation("0.26.0", paths=paths, full=True)["status"] == "official"

    channel["latest"] = "0.27.0"
    channel["published_at"] = "2026-08-16T00:00:00Z"
    channel_path.write_text(json.dumps(sign_payload(channel, private)), encoding="utf-8")  # type: ignore[arg-type]
    with pytest.raises(ContractError, match="identities do not agree"):
        install_latest_release(
            paths=paths,
            public_keys=keys,
            create_runtime=True,
            allow_local_file=True,
        )


def test_channel_configuration_requires_https(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="must use HTTPS"):
        configure_channel("http://downloads.example.test/stable/channel.json", paths=_paths(tmp_path))


def test_template_sync_classifies_user_and_upstream_changes(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    template_source = tmp_path / "quickstart.yaml"
    template_source.write_text("scenario_name: original\n", encoding="utf-8")
    init_workspace(workspace_root, engine_version="0.25.0", quickstart_config=template_source)
    current = workspace_root / "configs" / "quickstart_5min.yaml"
    current.write_text(current.read_text(encoding="utf-8") + "# user edit\n", encoding="utf-8")
    target_root = tmp_path / "new-template"
    target_file = target_root / "configs" / "quickstart_5min.yaml"
    target_file.parent.mkdir(parents=True)
    target_file.write_text("scenario_name: upstream\nschema_version: oel.scenario.v1\n", encoding="utf-8")
    target_manifest = tmp_path / "target-template.json"
    target_manifest.write_text(
        json.dumps(
            {
                "schema_version": "oel.template-manifest.v1",
                "template_id": "oel.workspace.default.v2",
                "files": [
                    {
                        "path": "configs/quickstart_5min.yaml",
                        "sha256": sha256_file(target_file),
                        "user_editable": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    plan = plan_template_sync(
        workspace_root,
        target_template_manifest=target_manifest,
        template_root=target_root,
    )

    assert plan["status"] == "manual_review"
    changes = {row["path"]: row for row in plan["changes"]}
    assert changes["configs/quickstart_5min.yaml"]["classification"] == "conflict"
    assert changes["AGENTS.md"]["classification"] == "upstream_removed"
    assert current.read_text(encoding="utf-8").endswith("# user edit\n")


@pytest.mark.parametrize("hashed_constraints", [True, False])
def test_release_build_is_reproducible_signed_and_contains_evidence(
    tmp_path: Path,
    signing_keys: tuple[object, dict[str, RSAPublicKey]],
    monkeypatch: pytest.MonkeyPatch,
    hashed_constraints: bool,
) -> None:
    private, keys = signing_keys
    source = tmp_path / "public-source"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[build-system]\n'
        'requires = ["setuptools>=61"]\n'
        'build-backend = "setuptools.build_meta"\n\n'
        '[project]\n'
        'name = "orbital-engineering-lab"\n'
        'version = "0.25.0"\n\n'
        '[tool.setuptools]\n'
        'packages = []\n',
        encoding="utf-8",
    )
    (source / "README.md").write_text("public fixture\n", encoding="utf-8")
    (source / "constraints").mkdir()
    constraint = "example==1" + (" --hash=sha256:" + "0" * 64 if hashed_constraints else "")
    (source / "constraints" / "py314.txt").write_text(constraint + "\n", encoding="utf-8")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    private_path = tmp_path / "private-key.json"
    private_path.write_text(json.dumps(private_key_to_json(private)), encoding="utf-8")  # type: ignore[arg-type]
    public_path = tmp_path / "public-keys.json"
    public_path.write_text(
        json.dumps({"keys": [public_key_to_json(next(iter(keys.values())))]}),
        encoding="utf-8",
    )
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()

    if not _public_boundary_checker_available():
        with pytest.raises(ValueError, match="private release workspace"):
            build_release(
                source_root=source,
                output_dir=tmp_path / "public-boundary-rejected",
                edition="public",
                channel="stable",
                version="0.25.0",
                private_key=private_path,
                public_keys=public_path,
                base_url="https://downloads.example.test/oel/0.25.0",
                channel_url="https://downloads.example.test/oel/stable/channel.json",
                developer_unsigned=False,
                epoch=315532800,
                supply_chain_evidence=evidence,
                wheelhouse=wheelhouse,
            )
        return

    def write_valid_wheel(path: Path, *, distribution: str) -> None:
        """Create a tiny wheel whose RECORD authenticates every member."""

        normalized = distribution.replace("-", "_")
        dist_info = f"{normalized}-1.0.dist-info"
        members: dict[str, bytes] = {
            f"{normalized}/__init__.py": b"",
            f"{dist_info}/METADATA": (
                f"Metadata-Version: 2.1\nName: {distribution}\nVersion: 1.0\n\n".encode()
            ),
            f"{dist_info}/WHEEL": (
                b"Wheel-Version: 1.0\n"
                b"Generator: oel-installation-test\n"
                b"Root-Is-Purelib: true\n"
                b"Tag: py3-none-any\n\n"
            ),
        }
        record_rows = [
            f"{name},{_record_digest(data)},{len(data)}"
            for name, data in sorted(members.items())
        ]
        record_path = f"{dist_info}/RECORD"
        members[record_path] = ("\n".join(record_rows) + f"\n{record_path},,\n").encode()
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in sorted(members.items()):
                archive.writestr(name, data)

    wheel = wheelhouse / "fixture-1.0-py3-none-any.whl"
    write_valid_wheel(wheel, distribution="fixture")
    from tools.build_installable_release import release_source_identity
    from tools.native_source_identity import native_source_identity

    native_receipts = []
    native_inventory = []
    for name, crate_name in (("oel-rust-orbit", "oel-orbit"), ("oel-rust-game", "oel-game")):
        crate = source / "rust" / crate_name
        (crate / "src").mkdir(parents=True)
        for file in ("Cargo.toml", "Cargo.lock", "pyproject.toml", "src/lib.rs"):
            (crate / file).write_text("# public native fixture\n", encoding="utf-8")
        native_wheel = wheelhouse / f"{name.replace('-', '_')}-1.0-py3-none-any.whl"
        write_valid_wheel(native_wheel, distribution=name)
        native_receipts.append({
            "package": name, "wheel": native_wheel.name, "sha256": sha256_file(native_wheel),
            "source_identity_sha256": native_source_identity(crate)["sha256"],
        })
        native_inventory.append({"artifact": native_wheel.name, "artifact_type": "wheel", "sha256": sha256_file(native_wheel)})
    evidence_payloads = {
        "pip-install-report.json": '{"install": []}\n',
        "build-install-report.json": '{"install": []}\n',
        "pip-check.txt": "No broken requirements found.\n",
        "wheel-inventory.json": json.dumps(
            {
                "packages": [*native_inventory,
                    {
                        "artifact": wheel.name,
                        "artifact_type": "wheel",
                        "sha256": sha256_file(wheel),
                    }
                ]
            }
        )
        + "\n",
        "sbom.cdx.json": '{"private_path": "/Users/example/private-oel", "product": "oel-pro"}\n',
        "python-freeze.txt": "fixture==1.0\n",
        "pip-audit.json": '{"dependencies": []}\n',
    }
    evidence_artifacts = []
    for name, content in evidence_payloads.items():
        artifact = evidence / name
        artifact.write_text(content, encoding="utf-8")
        evidence_artifacts.append(
            {"path": str(artifact), "bytes": artifact.stat().st_size, "sha256": sha256_file(artifact)}
        )
    gate = {
        "schema_version": 1,
        "kind": "oel_supply_chain_gate",
        "product": "oel-public",
        "isolated_environment": True,
        "source_identity": release_source_identity(source),
        "dependency_sources": {"qualified_native_wheels": native_receipts},
        "package_version": "0.25.0",
        "passed": True,
        "artifacts": evidence_artifacts,
    }
    (evidence / "supply-chain-gate.json").write_text(json.dumps(gate), encoding="utf-8")
    qualification = {
        "status": "passed",
        "network_used": False,
        "profile": "full",
        "python": platform.python_version(),
        "platform": "fixture",
        "architecture": "fixture",
    }

    def fake_profile_runtime_inventories(
        *,
        archive: Path,
        wheelhouse: Path,
        version: str,
        wheel_files: list[Path],
        profiles: list[str],
        wheel_digests: dict[str, str] | None = None,
    ) -> tuple[dict[str, dict[str, object]], dict[str, object]]:
        """Use the real wheel inventory contract without creating six venvs."""

        del archive, wheelhouse, version, wheel_digests
        provider = {"boundary": "external-interpreter", "trust": "operator-owned"}
        # Probe one real host layout, including CPython 3.14's Unicode alias,
        # while leaving all six profile wheel installations mocked.
        layout_root = tmp_path / "inventory-runtime"
        venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(layout_root)
        inventories = {
            profile: build_runtime_inventory(
                wheel_files,
                interpreter="Scripts/python.exe" if os.name == "nt" else "bin/python",
                provider=provider,
                profile=profile,
                runtime_root=layout_root,
            )
            for profile in profiles
        }
        return inventories, qualification

    monkeypatch.setattr(
        "tools.build_installable_release._build_profile_runtime_inventories",
        fake_profile_runtime_inventories,
    )
    monkeypatch.setattr(
        "tools.build_installable_release._verify_offline_runtime_install",
        lambda **_kwargs: qualification,
    )

    first_output = tmp_path / "build-one"
    stale_evidence = first_output / "release-evidence" / "supply-chain-gate.json"
    stale_evidence.parent.mkdir(parents=True)
    stale_evidence.write_text('{"private": true}\n', encoding="utf-8")
    first = build_release(
        source_root=source,
        output_dir=first_output,
        edition="public",
        channel="stable",
        version="0.25.0",
        private_key=private_path,
        public_keys=public_path,
        base_url="https://downloads.example.test/oel/0.25.0",
        channel_url="https://downloads.example.test/oel/stable/channel.json",
        developer_unsigned=False,
        epoch=315532800,
        supply_chain_evidence=evidence,
        wheelhouse=wheelhouse,
    )
    second = build_release(
        source_root=source,
        output_dir=tmp_path / "build-two",
        edition="public",
        channel="stable",
        version="0.25.0",
        private_key=private_path,
        public_keys=public_path,
        base_url="https://downloads.example.test/oel/0.25.0",
        channel_url="https://downloads.example.test/oel/stable/channel.json",
        developer_unsigned=False,
        epoch=315532800,
        supply_chain_evidence=evidence,
        wheelhouse=wheelhouse,
    )

    assert sha256_file(first["artifact"]) == sha256_file(second["artifact"])
    manifest = json.loads(Path(first["manifest"]).read_text(encoding="utf-8"))
    assert verify_payload(manifest, keys)
    assert "full" in manifest["profiles"]
    assert manifest["supply_chain"]["status"] == "passed"
    assert manifest["supply_chain"]["offline_runtime_qualification"] == qualification
    assert Path(first["offline_bundle"]).name.endswith(
        f"-py{sys.version_info.major}{sys.version_info.minor}.bundle.zip"
    )
    assert {row["name"] for row in first["release_assets"]} == {
        "SHA256SUMS",
        "bootstrap_install.py",
        "install.ps1",
        "install.sh",
        Path(first["offline_bundle"]).name,
        "orbital-engineering-lab-0.25.0-public.tar.gz",
        "public-stable.json",
        "release-manifest.json",
        "trusted-release-keys.json",
    }
    assert manifest["supply_chain"]["gate"] == "release-evidence/public-supply-chain-attestation.json"
    assert [item["name"] for item in manifest["supply_chain"]["artifacts"]] == [
        "public-supply-chain-attestation.json"
    ]
    assert "__OEL_BOOTSTRAP_SHA256__" not in Path(first["installers"][1]).read_text(encoding="utf-8")
    installer_text = Path(first["installers"][1]).read_text(encoding="utf-8")
    assert "__OEL_DEFAULT_CHANNEL_URL__" not in installer_text
    assert "https://downloads.example.test/oel/stable/channel.json" in installer_text
    assert first["channel_url"] == "https://downloads.example.test/oel/stable/channel.json"
    offline = install_bundle(
        first["offline_bundle"],
        paths=_paths(tmp_path / "offline-install", keys),
        public_keys=keys,
        create_runtime=True,
    )
    assert offline["installation"]["status"] == "official"
    assert offline["effects"]["network_used"] is False

    # Change a valid wheel after the signed inventory has been checked.  Pip
    # must still enforce the original release hash, with or without hashes in
    # the constraints file; a fresh digest here would bless the changed bytes.
    install_runtime = installation_manager._install_runtime

    def install_changed_wheel(source_root: Path, runtime_root: Path, **kwargs: object) -> dict[str, object]:
        selected_wheels = kwargs["signed_wheels"]
        assert isinstance(selected_wheels, list) and selected_wheels
        changed_wheel = selected_wheels[0]
        changed_wheel.write_bytes(changed_wheel.read_bytes() + b"changed after signed verification")
        return install_runtime(source_root, runtime_root, **kwargs)

    tampered_paths = _paths(tmp_path / "changed-wheel-install", keys)
    with monkeypatch.context() as patch:
        patch.setattr(installation_manager, "_install_runtime", install_changed_wheel)
        with pytest.raises(RuntimeError, match="DO NOT MATCH THE HASHES"):
            install_bundle(first["offline_bundle"], paths=tampered_paths, public_keys=keys, create_runtime=True)
    assert not tampered_paths.version_root("0.25.0").exists()

    with zipfile.ZipFile(first["offline_bundle"]) as archive:
        names = set(archive.namelist())
        assert "release-evidence/public-supply-chain-attestation.json" in names
        assert "release-evidence/supply-chain-gate.json" not in names
        assert "release-evidence/sbom.cdx.json" not in names
        attestation_bytes = archive.read("release-evidence/public-supply-chain-attestation.json")
    attestation_text = attestation_bytes.decode("utf-8")
    assert str(tmp_path) not in attestation_text
    assert "/Users/example/private-oel" not in attestation_text
    assert "oel-pro" not in attestation_text
    attestation = json.loads(attestation_text)
    evidence_paths = [
        evidence / "supply-chain-gate.json",
        *[evidence / name for name in evidence_payloads],
    ]
    expected_source_evidence = [
        {
            "bytes": artifact.stat().st_size,
            "name": artifact.name,
            "sha256": sha256_file(artifact),
        }
        for artifact in evidence_paths
    ]
    assert attestation == {
        "package_version": "0.25.0",
        "schema_version": "oel.public-supply-chain-attestation.v1",
        "source_evidence": expected_source_evidence,
        "status": "passed",
    }
    assert "build-install-report.json" in {row["name"] for row in attestation["source_evidence"]}


@pytest.mark.parametrize("hash_case", ["missing", "extra", "malformed", "duplicate"])
def test_signed_runtime_rejects_incomplete_or_invalid_wheel_hashes(tmp_path: Path, hash_case: str) -> None:
    from sim.installation.manager import _install_runtime

    wheel = tmp_path / "fixture-1.0-py3-none-any.whl"
    wheels = [wheel]
    hashes: dict[str, str] | None = {wheel.name: "a" * 64}
    if hash_case == "missing":
        hashes = None
    elif hash_case == "extra":
        hashes["other-1.0-py3-none-any.whl"] = "b" * 64
    elif hash_case == "malformed":
        hashes[wheel.name] = "invalid#hash"
    else:
        wheels.append(tmp_path / "other-directory" / wheel.name)
    runtime = tmp_path / "runtime"
    with pytest.raises(ContractError, match="Signed runtime wheel"):
        _install_runtime(
            tmp_path, runtime, profile="core", constraints=None, signed_wheels=wheels, signed_wheel_hashes=hashes,
        )
    assert not runtime.exists()


def test_developer_unsigned_build_does_not_require_trusted_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "public-source"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[project]\nname = "orbital-engineering-lab"\nversion = "0.27.0"\n',
        encoding="utf-8",
    )
    (source / "README.md").write_text("public fixture\n", encoding="utf-8")

    receipt = build_release(
        source_root=source,
        output_dir=tmp_path / "unsigned",
        edition="public",
        channel="preview",
        version="0.27.0",
        private_key=None,
        public_keys=None,
        base_url=None,
        developer_unsigned=True,
        epoch=315532800,
        channel_url=None,
    )

    assert receipt["status"] == "ready"
    assert receipt["developer_unsigned"] is True
    assert "trusted-release-keys.json" not in {row["name"] for row in receipt["release_assets"]}


def test_offline_runtime_qualification_requires_matching_python_minor() -> None:
    matching = {
        "supply_chain": {
            "offline_runtime_qualification": {"python": platform.python_version()},
        }
    }
    _validate_offline_runtime_compatibility(matching)

    other_minor = 10 if sys.version_info.minor != 10 else 11
    mismatched = {
        "supply_chain": {
            "offline_runtime_qualification": {"python": f"3.{other_minor}.0"},
        }
    }
    with pytest.raises(ContractError, match="Offline bundle was qualified for CPython"):
        _validate_offline_runtime_compatibility(mismatched)


def test_official_signing_material_requires_strong_matching_trust_root(tmp_path: Path) -> None:
    weak = generate_rsa_private_key("weak", bits=512)
    weak_private = tmp_path / "weak-private.json"
    weak_public = tmp_path / "weak-public.json"
    weak_private.write_text(json.dumps(private_key_to_json(weak)), encoding="utf-8")
    weak_public.write_text(
        json.dumps({"keys": [public_key_to_json(RSAPublicKey(key_id=weak.key_id, n=weak.n))]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 2048"):
        _official_signing_material(private_key=weak_private, public_keys=weak_public)

    strong = generate_rsa_private_key("strong", bits=2048)
    strong_private = tmp_path / "strong-private.json"
    mismatched_public = tmp_path / "mismatched-public.json"
    strong_private.write_text(json.dumps(private_key_to_json(strong)), encoding="utf-8")
    mismatched_public.write_text(
        json.dumps({"keys": [public_key_to_json(RSAPublicKey(key_id=strong.key_id, n=weak.n))]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match"):
        _official_signing_material(private_key=strong_private, public_keys=mismatched_public)


def test_release_source_inventory_excludes_local_drag_racing_prototype(tmp_path: Path) -> None:
    source = tmp_path / "source"
    tracked = source / "sim" / "game" / "runner.py"
    local_config = source / "sim" / "game" / "configs" / "game_training_rpo_bonus_drag_racing.yaml"
    local_art = source / "sim" / "game" / "assets" / "drag_racing_chaser_side.png"
    local_test = source / "sim" / "tests" / "test_game_drag_racing_local.py"
    for path in (tracked, local_config, local_art, local_test):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture\n", encoding="utf-8")

    relative_files = {path.relative_to(source).as_posix() for path in _source_files(source)}

    assert relative_files == {"sim/game/runner.py"}


def test_release_source_inventory_uses_only_tracked_files_in_git_checkout(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    tracked = source / "tracked.py"
    ignored = source / "local-only.txt"
    ignore_file = source / ".gitignore"
    tracked.write_text("tracked = True\n", encoding="utf-8")
    ignored.write_text("not release material\n", encoding="utf-8")
    ignore_file.write_text("local-only.txt\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(source), "add", ".gitignore", "tracked.py"], check=True)

    relative_files = {path.relative_to(source).as_posix() for path in _source_files(source)}

    assert relative_files == {".gitignore", "tracked.py"}


def test_release_source_inventory_rejects_linked_source_directory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    module = source / "module"
    module.mkdir(parents=True)
    tracked = module / "tracked.py"
    tracked.write_text("tracked = True\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "module/tracked.py"], check=True)
    actual_module = source / "local-module"
    module.rename(actual_module)
    module.symlink_to(actual_module, target_is_directory=True)

    with pytest.raises(ValueError, match="Release source may not contain symbolic links"):
        _source_files(source)


def test_wheelhouse_rejects_non_wheel_bytes(tmp_path: Path) -> None:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    (wheelhouse / "fixture-1.0-py3-none-any.whl").write_bytes(b"not a wheel")
    with pytest.raises(ValueError, match="not a valid wheel archive"):
        _collect_wheelhouse(wheelhouse, tmp_path / "output", required=True)


def test_offline_runtime_qualification_uses_no_index_and_import_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr("tools.build_installable_release.subprocess.run", fake_run)
    result = _verify_offline_runtime_install(
        archive=tmp_path / "release.tar.gz",
        wheelhouse=tmp_path / "wheelhouse",
        version="0.26.0",
    )

    assert result["status"] == "passed"
    assert result["network_used"] is False
    assert "--no-index" in commands[1]
    assert "--only-binary=:all:" in commands[1]
    assert commands[1][-1].endswith("release.tar.gz[full]")
    assert "import sim.installation.cli" in commands[2][-1]


def test_rendered_posix_installer_routes_verified_bootstrap_arguments(tmp_path: Path) -> None:
    keys = tmp_path / "keys.json"
    keys.write_text('{"keys": []}\n', encoding="utf-8")
    installers = _render_installers(
        tmp_path / "rendered",
        public_keys=keys,
        base_url="https://downloads.example.test/oel/0.26.0",
        channel_url="https://downloads.example.test/oel/stable/channel.json",
    )
    bootstrap, install_sh, _install_ps1 = installers
    syntax = subprocess.run(["sh", "-n", str(install_sh)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python3.14"
    fake_python.write_text(
        "#!/bin/sh\n"
        "if [ \"${1:-}\" = \"-c\" ]; then exit 0; fi\n"
        "printf '%s\\n' \"$@\" > \"$OEL_TEST_RECORD\"\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    fake_curl = fake_bin / "curl"
    fake_curl.write_text(
        "#!/bin/sh\n"
        "out=''\n"
        "while [ \"$#\" -gt 0 ]; do\n"
        "  if [ \"$1\" = \"-o\" ]; then out=$2; shift 2; else shift; fi\n"
        "done\n"
        "cp \"$OEL_TEST_BOOTSTRAP\" \"$out\"\n",
        encoding="utf-8",
    )
    fake_curl.chmod(0o755)
    record = tmp_path / "posix-arguments.txt"
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "OEL_TEST_BOOTSTRAP": str(bootstrap),
        "OEL_TEST_RECORD": str(record),
        "TMPDIR": str(tmp_path),
    }
    completed = subprocess.run(
        ["sh", str(install_sh), "--data-root", str(tmp_path / "data")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    arguments = record.read_text(encoding="utf-8")
    assert "--manifest-url\nhttps://downloads.example.test/oel/0.26.0/release-manifest.json" in arguments
    assert "--channel-url\nhttps://downloads.example.test/oel/stable/channel.json" in arguments
    assert f"--data-root\n{tmp_path / 'data'}" in arguments


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell is not installed on this host")
def test_rendered_powershell_installer_routes_verified_bootstrap_arguments(tmp_path: Path) -> None:
    keys = tmp_path / "keys.json"
    keys.write_text('{"keys": []}\n', encoding="utf-8")
    bootstrap, _install_sh, install_ps1 = _render_installers(
        tmp_path / "rendered",
        public_keys=keys,
        base_url="https://downloads.example.test/oel/0.26.0",
        channel_url="https://downloads.example.test/oel/stable/channel.json",
    )
    record = tmp_path / "powershell-arguments.txt"
    env = {
        **os.environ,
        "OEL_TEST_BOOTSTRAP": str(bootstrap),
        "OEL_TEST_INSTALLER": str(install_ps1),
        "OEL_TEST_RECORD": str(record),
    }
    # A PowerShell launcher stub works on native Windows as well as POSIX;
    # an executable /bin/sh fixture cannot qualify the Windows script route.
    command = (
        "function global:py { "
        "if ($args[1] -ne '-c') { "
        "[System.IO.File]::WriteAllLines($env:OEL_TEST_RECORD, [string[]]$args) }; "
        "$global:LASTEXITCODE = 0 }; "
        "function global:Invoke-WebRequest { param([switch]$UseBasicParsing, $Uri, $OutFile) "
        "Copy-Item -LiteralPath $env:OEL_TEST_BOOTSTRAP -Destination $OutFile }; "
        "& $env:OEL_TEST_INSTALLER --data-root test-data"
    )
    completed = subprocess.run(
        ["pwsh", "-NoProfile", "-Command", command],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    arguments = record.read_text(encoding="utf-8")
    assert "--manifest-url\nhttps://downloads.example.test/oel/0.26.0/release-manifest.json" in arguments
    assert "--channel-url\nhttps://downloads.example.test/oel/stable/channel.json" in arguments


def test_trusted_key_rotation_and_sanitized_support_receipt(
    tmp_path: Path,
    signing_keys: tuple[object, dict[str, RSAPublicKey]],
) -> None:
    private, keys = signing_keys
    paths = _paths(tmp_path)
    paths.ensure()
    paths.trusted_release_keys.write_text(
        json.dumps({"keys": [public_key_to_json(next(iter(keys.values())))]}),
        encoding="utf-8",
    )
    successor = generate_rsa_private_key("successor", bits=2048)
    registry = sign_payload(
        {
            "schema_version": "oel.trusted-key-registry.v1",
            "published_at": "2026-08-19T00:00:00Z",
            "keys": [public_key_to_json(RSAPublicKey(key_id=successor.key_id, n=successor.n))],
        },
        private,  # type: ignore[arg-type]
    )
    registry_path = tmp_path / "new-keys.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")

    rotation = rotate_trusted_release_keys(registry_path, paths=paths, current_keys=keys)
    assert rotation["key_ids"] == ["successor"]
    receipt_path = tmp_path / "support.json"
    support = write_support_receipt(receipt_path, paths=paths)
    serialized = receipt_path.read_text(encoding="utf-8")
    assert support["receipt"]["privacy"]["user_source_included"] is False
    assert str(tmp_path) not in serialized


def test_workspace_includes_hash_bound_relative_study_example(tmp_path: Path) -> None:
    from sim.installation.resources import resource_path

    source = resource_path("configs", "acceptance_relative_coast.yaml")
    root = tmp_path / "study"
    init_workspace(root, engine_version="0.28.0", example_configs=(source,))
    target = root / "configs" / source.name
    raw = yaml.safe_load(target.read_text())
    assert raw["scenario_name"] == "acceptance_relative_coast"
    assert raw["outputs"]["output_dir"] == "outputs/acceptance_relative_coast"
    receipt = json.loads((root / ".oel/template-manifest.json").read_text())
    assert receipt["files"] == [
        {"path": "AGENTS.md", "sha256": sha256_file(root / "AGENTS.md"), "user_editable": True},
        {"path": "configs/acceptance_relative_coast.yaml", "sha256": sha256_file(target), "user_editable": True},
    ]
