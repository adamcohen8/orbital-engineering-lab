"""Standard-library-only argument parser for the OEL installation launcher."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def _optional_module_available(name: str) -> bool:
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
    if spec is None or spec.origin is None:
        return False
    package_root = Path(__file__).resolve().parents[1]
    try:
        return Path(spec.origin).resolve().is_relative_to(package_root)
    except (OSError, RuntimeError, ValueError):
        return False


def dispatch_commands(optional_module_available=None) -> tuple[str, ...]:
    available = optional_module_available or _optional_module_available
    commands = [
        "sim", "review", "orbint", "fusion", "io", "data", "runs", "study", "power",
        "lifetime", "fsw", "hosted", "trainer",
    ]
    if available("sim.knowledge_graph"):
        commands.append("knowledge")
    if available("sim.fswdk"):
        commands.append("fswdk")
    if available("sim.spacecraft_twin"):
        commands.append("twin")
    commands.append("mcp")
    return tuple(commands)


def installation_editions(optional_module_available=None) -> tuple[str, ...]:
    available = optional_module_available or _optional_module_available
    return ("public", "pro") if available("sim.licensing.offline") else ("public",)


def build_top_level_parser() -> argparse.ArgumentParser:
    """Build the launcher-only parser used before importing command handlers."""

    parser = argparse.ArgumentParser(description="Install, update, and run Orbital Engineering Lab.")
    parser.add_argument("--data-root", type=Path, help="Override the managed OEL data root.")
    parser.add_argument("--config-root", type=Path, help="Override the managed OEL config root.")
    parser.add_argument("--workspace", type=Path, help="Explicit OEL workspace or workspace manifest.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in dispatch_commands():
        command = sub.add_parser(name, add_help=False)
        command.add_argument("arguments", nargs=argparse.REMAINDER)
    for name in ("doctor", "version", "support-receipt", "update", "workspace"):
        command = sub.add_parser(name, add_help=False)
        command.add_argument("arguments", nargs=argparse.REMAINDER)
    return parser


def build_parser(*, dispatch_commands_fn=dispatch_commands, installation_editions_fn=installation_editions) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Install, update, and run Orbital Engineering Lab.")
    parser.add_argument("--data-root", type=Path, help="Override the managed OEL data root.")
    parser.add_argument("--config-root", type=Path, help="Override the managed OEL config root.")
    parser.add_argument("--workspace", type=Path, help="Explicit OEL workspace or workspace manifest.")
    sub = parser.add_subparsers(dest="command", required=True)
    editions = installation_editions_fn()
    for name in dispatch_commands_fn():
        command = sub.add_parser(name, add_help=False)
        command.add_argument("arguments", nargs=argparse.REMAINDER)
    sub.add_parser("doctor")
    sub.add_parser("version")
    support = sub.add_parser("support-receipt")
    support.add_argument("output", type=Path)

    update = sub.add_parser("update")
    update_sub = update.add_subparsers(dest="update_command", required=True)
    update_sub.add_parser("status").add_argument("--full", action="store_true")
    check = update_sub.add_parser("check")
    check.add_argument("--channel-url")
    check.add_argument("--public-keys", type=Path)
    check.add_argument("--edition", choices=editions, default="public")
    check.add_argument("--channel", choices=("stable", "preview"), default="stable")
    download = update_sub.add_parser("download")
    download.add_argument("manifest_url")
    download.add_argument("--public-keys", type=Path)
    install = update_sub.add_parser("install")
    install.add_argument("manifest", help="Local signed manifest path, or 'latest' for the configured channel.")
    install.add_argument("--public-keys", type=Path)
    install.add_argument("--profile", default=None, help="Dependency profile; defaults to the active installation profile.")
    install.add_argument("--channel-url")
    install.add_argument("--edition", choices=editions, default="public")
    install.add_argument("--channel", choices=("stable", "preview"), default="stable")
    install.add_argument("--developer-unsigned", action="store_true")
    install.add_argument("--no-runtime", action="store_true", help=argparse.SUPPRESS)
    bundle = update_sub.add_parser("install-bundle")
    bundle.add_argument("bundle", type=Path)
    bundle.add_argument("--public-keys", type=Path)
    bundle.add_argument("--profile", default=None, help="Dependency profile; defaults to the active installation profile.")
    bundle.add_argument("--developer-unsigned", action="store_true")
    bundle.add_argument("--no-runtime", action="store_true", help=argparse.SUPPRESS)
    activate = update_sub.add_parser("activate")
    activate.add_argument("version")
    update_sub.add_parser("rollback")
    cleanup = update_sub.add_parser("cleanup")
    cleanup.add_argument("--apply", action="store_true")
    cleanup.add_argument("--keep", type=int, default=2)
    uninstall = update_sub.add_parser("uninstall")
    uninstall.add_argument("version")
    uninstall.add_argument("--apply", action="store_true")
    recover = update_sub.add_parser("recover-lock")
    recover.add_argument("--stale-after-s", type=float, default=3600.0)
    rotate = update_sub.add_parser("rotate-trusted-keys")
    rotate.add_argument("registry", type=Path)
    rotate.add_argument("--current-keys", type=Path)
    configure = update_sub.add_parser("configure-channel")
    configure.add_argument("channel_url")
    configure.add_argument("--edition", choices=("public",), default="public")
    configure.add_argument("--channel", choices=("stable", "preview"), default="stable")

    workspace = sub.add_parser("workspace")
    workspace_sub = workspace.add_subparsers(dest="workspace_command", required=True)
    init = workspace_sub.add_parser("init")
    init.add_argument("path", type=Path)
    init.add_argument("--id")
    init.add_argument("--engine-version")
    init.add_argument("--engine-requirement")
    init.add_argument("--quickstart-config", type=Path)
    register = workspace_sub.add_parser("register")
    register.add_argument("path", type=Path)
    status = workspace_sub.add_parser("status")
    status.add_argument("path", type=Path, nargs="?")
    audit = workspace_sub.add_parser("check")
    audit.add_argument("path", type=Path)
    audit.add_argument("--against", required=True)
    audit.add_argument("--release-manifest", type=Path)
    migrate = workspace_sub.add_parser("migrate")
    migrate.add_argument("path", type=Path, nargs="?")
    migrate.add_argument("--to")
    migrate.add_argument("--release-manifest", type=Path)
    migrate.add_argument("--apply-plan", type=Path)
    use = workspace_sub.add_parser("use")
    use.add_argument("path", type=Path)
    use.add_argument("version")
    rollback = workspace_sub.add_parser("rollback")
    rollback.add_argument("path", type=Path)
    template = workspace_sub.add_parser("template-check")
    template.add_argument("path", type=Path)
    template.add_argument("--target-manifest", type=Path, required=True)
    template.add_argument("--template-root", type=Path, required=True)
    return parser
