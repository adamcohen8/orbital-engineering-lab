"""Offline conformance runner. Use only trusted local tool and worker paths."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import jsonschema

from .docking_sdk import ASSETS, action, conform, request


def check_profile():
    validator = jsonschema.Draft202012Validator(json.loads(ASSETS.joinpath("profile.schema.json").read_text()))
    validator.validate(json.loads(ASSETS.joinpath("axes.json").read_text()))
    for tick, frame in enumerate(ASSETS.joinpath("golden.jsonl").read_text().splitlines()):
        validator.validate(json.loads(frame))
        if tick:
            validator.validate(request(tick, action(tick)))
    return {"embedded": conform(), "attached": conform(True)}


def check_blender(editor, root, sdk):
    from threading import Timer

    from sim.rendering.blender import build_library
    from sim.rendering.blender.process import _environment

    from .docking_sdk import Docking
    from .pilot import VIEW

    archive = build_library(root / "oel_blender.zip")
    scene = Path(__file__).with_name("blender_check.py")
    cmd = [editor, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
           "--python", scene, "--", archive, sdk / "golden.jsonl"]
    with Docking() as game:
        invitation = game.attempt.host.listen(VIEW)
        with subprocess.Popen(cmd, env=_environment(root), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as child:
            deadline = Timer(120, child.kill)
            deadline.start()
            try:
                child.stdin.write(invitation + "\n")
                child.stdin.flush()
                count = 0
                for line in child.stdout:
                    if line.startswith("OEL_POSE "):
                        if line.strip() != f"OEL_POSE {count}" or count >= 161:
                            raise RuntimeError("Out-of-order Blender sample")
                        count += 1
                        if count <= 160:
                            game.advance(request(count, action(count)))
                if child.wait() or count != 161:
                    raise RuntimeError(f"Blender stopped after {count} checked samples")
                print("Blender 161 poses and ordered events passed")
            finally:
                deadline.cancel()
                if child.poll() is None:
                    child.kill()


def scene_checks(root, *, scripts=False):
    """Create launchers and independent Python sessions for two trusted public fixtures."""
    from sim import ril
    from sim.api import SimulationConfig
    from sim.ril.transports.framing import encode

    from . import scene
    from .docking_sdk import ACTIONS
    from .launcher import ROOT

    actions = {k: v for k, v in ACTIONS.items() if v}
    for name, objects, origin, pilot in (
        ("public_ril_contact", ("bus",), "", None),
        ("public_docking_pilot", ("target", "chaser"), "target", "chaser"),
    ):
        config = ROOT / (name + ".yaml")
        worker = root / (name + (" worker Δ.py" if scripts else " worker"))
        trace = root / (name + ".jsonl")
        args = ["--config", str(config), "--objects", *objects, "--velocity", "--write-worker", str(worker)]
        if pilot:
            args += ["--origin", origin, "--docking", "--pilot", pilot, "--actions", json.dumps(actions)]
        scene.main(args)
        grant = ril.Grant("instructor", objects, velocity=True, docking=bool(pilot))
        with scene.Scene(SimulationConfig.from_yaml(config), grant, origin=origin, pilot=pilot,
                         actions=actions if pilot else None) as game, trace.open("wb") as out:
            while True:
                out.write(encode(game.frame)[4:] + b"\n")
                if game.host.done:
                    break
                key = action(int(game.frame["tick"]) + 1) if pilot else ""
                game.advance(scene.request(game.frame, key if key in actions else ""))
            count = int(game.frame["tick"]) + 1
            if count != (161 if pilot else 91) or game.frame["status"] != "completed":
                raise RuntimeError("Unexpected reference outcome")
        yield trace, worker, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for tool in ("worker", "node", "tsc", "dotnet", "cxx", "godot", "blender"):
        parser.add_argument("--" + tool, type=lambda p: Path(p).absolute())
    parser.add_argument("--scenes", action="store_true", help="Also run trusted scene worker fixtures")
    parser.add_argument("--python-workers", action="store_true", help="Exercise shell-free .py launchers")
    args = parser.parse_args()
    scripts = args.python_workers or os.name == "nt"
    if scripts and args.cxx:
        parser.error("The C++ worker targets macOS executables")
    if scripts:
        os.environ["OEL_PYTHON"] = sys.executable
    if any((args.dotnet, args.cxx, args.godot)) and not (args.worker or args.scenes):
        parser.error("Supply --worker for live child-process checks")
    if args.cxx and sys.platform != "darwin":
        parser.error("The C++ child-process example requires macOS")
    print(json.dumps(check_profile()), flush=True)
    sdk = Path(str(ASSETS)).resolve()
    with tempfile.TemporaryDirectory(prefix="sdk-check-") as temp:
        root = Path(temp)

        def run(*cmd, env=None):
            return subprocess.run(cmd, check=True, cwd=root, timeout=120, env=env)

        cases = list(scene_checks(root, scripts=scripts)) if args.scenes else []
        if args.blender:
            check_blender(args.blender, root, sdk)
        if args.node:
            run(args.node, sdk / "web/check.mjs")
        if args.tsc:
            run(args.tsc, "--noEmit", "--strict", "--target", "ES2022", "--module", "nodenext", sdk / "web/usage.mts")
        if args.cxx:
            run(args.cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", sdk / "cpp/check.cpp", "-o", root / "client")
            if args.worker:
                run(root / "client", sdk, args.worker)
            for trace, worker, _ in cases:
                run(root / "client", trace, worker, "--scene")
        if args.dotnet:
            shutil.copytree(sdk / "unity", root / "client-cs")
            (root / "empty").mkdir()
            run(
                args.dotnet,
                "publish",
                root / "client-cs/Check.csproj",
                "-c",
                "Release",
                "-o",
                root / "cs",
                "--source",
                root / "empty",
                "--disable-build-servers",
            )
            if args.worker:
                run(args.dotnet, root / "cs/Check.dll", sdk, args.worker)
            for trace, worker, _ in cases:
                run(args.dotnet, root / "cs/Check.dll", trace, worker, "--scene")
        if args.godot:
            shutil.copytree(sdk / "godot", root / "godot")
            for trace, worker, count in cases:
                result = subprocess.run(
                    [args.godot, "--headless", "--path", root / "godot", "--script", "res://SceneCheck.gd"],
                    cwd=root, timeout=120, check=True, capture_output=True, text=True,
                    env={**os.environ, "OEL_WORKER": str(worker), "OEL_TRACE": str(trace)},
                )
                print(result.stdout)
                if f"Godot scene passed {count}" not in result.stdout:
                    raise RuntimeError("Missing Godot scene completion marker")
            if not args.worker:
                return
            run(
                args.godot,
                "--headless",
                "--path",
                root / "godot",
                "--",
                "--check",
                sdk,
                env={**os.environ, "OEL_WORKER": str(args.worker)},
            )
            run(
                args.godot,
                "--headless",
                "--path",
                root / "godot",
                "--script",
                "res://Exercise.gd",
                env={**os.environ, "OEL_WORKER": str(args.worker)},
            )


if __name__ == "__main__":
    main()
