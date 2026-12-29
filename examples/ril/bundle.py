"""Build a local development folder from a reviewed runtime and locked public wheels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root):
    """Reject links outside the supplied tree. Pin content and link destinations."""
    rows = {}
    for entry in sorted(root.rglob("*")):
        name = entry.relative_to(root).as_posix()
        if entry.is_symlink():
            if entry.readlink().is_absolute() or not entry.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"Nonportable link: {name}")
            rows[name] = {"link": str(entry.readlink())}
        elif os.name == "nt" and entry.lstat().st_file_attributes & 0x400:
            raise ValueError(f"Unsupported reparse point: {name}")
        elif entry.is_file():
            rows[name] = {"bytes": entry.stat().st_size, "sha256": _sha(entry)}
        elif not entry.is_dir():
            raise ValueError(f"Unsupported file: {name}")
    return rows


def tree_digest(root):
    return hashlib.sha256(json.dumps(inventory(root), sort_keys=True).encode()).hexdigest()


def _install(python, lock, directory, target):
    requirements = []
    for wheel in lock["wheels"]:
        source = Path(wheel["path"]).resolve(strict=True)
        if source.suffix != ".whl" or _sha(source) != wheel["sha256"]:
            raise ValueError(f"Wheel mismatch: {source.name}")
        name, version, _ = source.name.split("-", 2)
        requirements.append(f"{name}=={version} --hash=sha256:{wheel['sha256']}")
        if os.name == "nt":
            shutil.copyfile(source, directory / source.name)
        else:
            (directory / source.name).symlink_to(source)
    pinned = directory / "requirements.txt"
    pinned.write_text("\n".join(requirements) + "\n", encoding="utf-8")
    pip = [python, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-cache-dir"]
    subprocess.run([*pip, "install", "--target", target, "--no-index", "--no-deps", "--no-compile", "--only-binary=:all:",
                    "--require-hashes", "--find-links", directory, "-r", pinned], check=True)
    check = "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"
    subprocess.run([python, "-I", "-B", "-c", check, target, "--isolated", "check"], check=True)


_LAUNCH = """#!/bin/sh
set -eu
dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
exec "$dir/runtime/bin/python3" -I -B -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from examples.ril.launcher import launch; launch()' "$dir/game" "$@"
"""


_WORKER = """#!/bin/sh
set -eu
dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
exec "$dir/runtime/bin/python3" -I -B -c 'import sys; sys.path.insert(0,sys.argv.pop(1)); from examples.ril.docking_sdk import pipe_main; pipe_main()' "$dir/game"
"""


def _scripts(output):
    """Relocatable Windows entry points. Invoke with runtime/python.exe -I -B."""
    command = output / "Docking Lab.py"
    for path, module, function in ((command, "launcher", "launch"),
                                   (output / "oel-worker.py", "docking_sdk", "pipe_main")):
        path.write_text("import sys\nfrom pathlib import Path\n"
                        "sys.path.insert(0, str(Path(__file__).resolve().parent / 'game'))\n"
                        f"from examples.ril.{module} import {function}\n{function}()\n", encoding="utf-8")
    return command


def build(runtime, lock, output):
    """Use a relocatable CPython containing only the trusted standard bootstrap tools."""
    runtime = runtime.resolve(strict=True)
    output = output.resolve()
    if os.name not in ("posix", "nt") or output.is_relative_to(runtime):
        raise ValueError("Expected a separate local destination")
    if tree_digest(runtime) != lock["runtime_sha256"]:
        raise ValueError("Runtime does not match the reviewed inventory")
    output.mkdir(exist_ok=False)
    root = output / "runtime"
    shutil.copytree(runtime, root, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    python = root / ("python.exe" if os.name == "nt" else "bin/python3")
    prefix = subprocess.check_output([python, "-I", "-B", "-X", "utf8", "-c", "import sys;print(sys.prefix)"],
                                     encoding="utf-8")
    if Path(prefix.strip()).resolve() != root:
        raise ValueError("Interpreter did not relocate")
    with tempfile.TemporaryDirectory() as scratch:
        _install(python, lock, Path(scratch), output / "game")
    # Package data belongs under the interpreter's data prefix, even when
    # the pure Python and extension modules use a dedicated --target tree.
    installed = root / "share/oel"
    if installed.exists():
        raise ValueError("Expected a clean Python runtime")
    installed.parent.mkdir(exist_ok=True)
    (output / "game/share/oel").rename(installed)
    if os.name == "nt":
        command = _scripts(output)
        check = [python, "-I", "-B", "-X", "utf8", command]
    else:
        command = output / "Docking Lab.command"
        command.write_text(_LAUNCH, encoding="utf-8")
        command.chmod(0o755)
        worker = output / "oel-worker"
        worker.write_text(_WORKER, encoding="utf-8")
        worker.chmod(0o755)
        check = [command]
    info = json.loads(subprocess.check_output([*check, "--info"], encoding="utf-8"))
    info.pop("saves")
    if not info["pygame"] or not info["worker"] or not all(info["profiles"].values()):
        raise ValueError("Incomplete trainer")
    info.update(schema="oel.ril.local-bundle.v1", runtime_sha256=lock["runtime_sha256"],
                wheels=[dict(name=Path(w["path"]).name, sha256=w["sha256"]) for w in lock["wheels"]],
                files=inventory(output))
    (output / "inventory.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(build(args.runtime, json.loads(args.lock.read_text(encoding="utf-8")), args.output))


if __name__ == "__main__":
    main()
