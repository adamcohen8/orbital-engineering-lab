"""Create source-only RIL kits. No editor downloads, network listeners or license activation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from sim import ril

from .docking_sdk import ASSETS, VERSION
from .scene import VERSION as SCENE_VERSION

# Keep the inventory explicit. Never import local editor caches, credentials or binaries.
FIXTURES = {name: "Fixtures/" + name for name in ("axes.json", "golden.jsonl", "scene.schema.json")}
KITS = {
    "unity": {
        **FIXTURES,
        "unity/Docking.cs": "Assets/OEL/Docking.cs",
        "unity/SceneClient.cs": "Assets/OEL/SceneClient.cs",
        "unity/Probe.cs": "Assets/OEL/Probe.cs",
        "unity/ReferenceFlight.cs": "Assets/Editor/ReferenceFlight.cs",
        "unity/OelEditorCheck.cs": "Assets/Editor/OelEditorCheck.cs",
        "unity/OelInstrument.cs": "Assets/Editor/OelInstrument.cs",
    },
    "unreal": {
        **FIXTURES,
        "unreal/RilProbe.uproject": "RilProbe.uproject",
        "unreal/RilProbeEditor.Target.cs": "Source/RilProbeEditor.Target.cs",
        "unreal/RilProbe.cpp": "Source/RilProbe/RilProbe.cpp",
        "unreal/RilProbe.Build.cs": "Source/RilProbe/RilProbe.Build.cs",
        **{name: "Source/RilProbe/Private/" + name for name in
           ("unreal/OelDockComponent.cpp", "unreal/OelDockComponent.h",
            "cpp/docking.hpp", "cpp/worker.hpp", "cpp/reference.hpp", "cpp/scene.hpp", "unreal/OelScene.h", "unreal/OelInstrument.h")},
    },
    "godot": {
        **FIXTURES,
        **{"godot/" + name: name for name in ("Instrument.gd", "SceneClient.gd", "Dock.tscn", "Dock.gd", "Link.gd", "Panel.gd", "Station.gd",
                                               "Orbit.gdshader", "project.godot", "Exercise.gd", "port.svg")},
    },
    "web": {"web/" + name: name for name in ("client.mjs", "client.d.mts", "index.html")},
}


def catalog():
    """Availability of examples is separate from editor qualification or a live grant."""
    return {
        "schema": "oel.ril.starters.v1", "protocol": ril.VERSION, "exercise": VERSION,
        "instrument": {"version": "oel.ril.instrument.v1", "encoding": "rgb8",
                       "source": ["godot", "unity", "unreal"], "fixture": ["godot", "unity"],
                       "check": "python -m examples.ril.instrument_check"},
        "scene": {"version": SCENE_VERSION, "clients": ["unity", "unreal", "godot"],
                  "transport": "windows_child" if os.name == "nt" else "posix_child",
                  "windows_clients": ["unity", "godot"], "launcher": "python -m examples.ril.scene"},
        "trace_sha256": hashlib.sha256(ASSETS.joinpath("golden.jsonl").read_bytes()).hexdigest(),
        "paths": {
            "python": ["embedded", "attached", "pilot", "record", "replay", "camera_input"],
            "blender": ["attached", "synthetic_camera"],
            "web": ["read_only_loopback"],
            "unity": ["worker", "editor_check", "scene"],
            "unreal": ["macos_worker", "editor_check", "scene"],
            "godot": ["worker", "project_check", "scene"],
        },
        "kits": sorted(KITS), "posix_host": os.name == "posix",
        "scope": "Example inventory only. Check the live session grant and run the applicable client checks.",
    }


def create(kind: str, target: Path):
    """Create a fresh trusted project, refusing existing directories and symlinks."""
    target.mkdir(parents=True, exist_ok=False)
    for src, dst in KITS[kind].items():
        output = target / dst
        output.parent.mkdir(parents=True, exist_ok=True)
        data = ASSETS.joinpath(*src.split("/")).read_bytes()
        if src == "web/index.html":
            data = data.replace(b"/*SDK*/", b'import {observe} from "./client.mjs";')
        output.write_bytes(data)
    if kind == "unity":
        (target / "ProjectSettings").mkdir()
        (target / "Packages").mkdir()
        (target / "Packages/manifest.json").write_text(json.dumps({"dependencies": {
            "com.unity.modules.jsonserialize": "1.0.0"}}) + "\n")
    if kind == "unreal":
        (target / "Content").mkdir()
    return target


def check(kind, target, editor, worker, build=None):
    """Only run a new kit. Never launch arbitrary existing project scripts."""
    editor = editor.resolve(strict=True)
    worker = worker.resolve(strict=True)
    if not all(p.is_file() and os.access(p, os.X_OK) for p in (editor, worker)):
        raise ValueError("Executable editor and worker required")
    if kind == "unreal":
        if sys.platform != "darwin" or not build:
            raise ValueError("Unreal requires macOS and --build /path/to/Build.sh")
        build = build.resolve(strict=True)
    project = create(kind, target.absolute())
    log = project / "editor.log"
    env = {**os.environ, "OEL_WORKER": str(worker)}
    # A cold Unreal editor can spend over ten minutes loading engine plugins
    # from external storage before automation starts. Bound each phase separately.
    timeout = 1800 if kind == "unreal" else 600
    if kind == "unity":
        cmd = [editor, "-batchmode", "-nographics", "-projectPath", project,
               "-executeMethod", "OelEditorCheck.Run", "-logFile", log]
    else:
        uproject = project / "RilProbe.uproject"
        subprocess.run([build, "RilProbeEditor", "Mac", "Development", "-Project=" + str(uproject),
                        "-WaitMutex"], check=True, timeout=timeout, env=env)
        cmd = [editor, uproject, "-unattended", "-nop4", "-NullRHI", "-nosound",
               "-ExecCmds=Automation RunTests OEL.RIL.Docking", "-TestExit=Automation Test Queue Empty",
               "-abslog=" + str(log)]
    subprocess.run(cmd, check=True, timeout=timeout, env=env)
    marker = "OEL_" + kind.upper() + "_PASS 161"
    if not log.is_file() or marker not in log.read_text(encoding="utf-8", errors="replace"):
        raise RuntimeError(f"No editor completion marker in {log}")
    return {"client": kind, "frames": 161, "trace_sha256": catalog()["trace_sha256"], "log": str(log)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for verb in ("create", "check"):
        sub = commands.add_parser(verb)
        sub.add_argument("kind", choices=sorted(KITS) if verb == "create" else ["unity", "unreal"])
        sub.add_argument("target", type=Path, help="New directory")
        if verb == "check":
            sub.add_argument("--editor", required=True, type=Path)
            sub.add_argument("--worker", required=True, type=Path)
            sub.add_argument("--build", type=Path, help="Unreal Mac Build.sh")
    args = parser.parse_args(argv)
    if args.command == "list":
        print(json.dumps(catalog(), indent=2))
    elif args.command == "create":
        print(create(args.kind, args.target))
    else:
        print(json.dumps(check(args.kind, args.target, args.editor, args.worker, args.build)))


if __name__ == "__main__":
    main()
