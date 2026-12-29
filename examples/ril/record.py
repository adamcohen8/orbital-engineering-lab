"""Record a docking exercise, play stored data, repeat controls or export the completed review."""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path

from sim import ril
from sim.ril.recording import DOCKING


def _config(profile):
    from sim.api import SimulationConfig
    from sim.security import ConfigPathPolicy

    from .launcher import PROFILES

    source = PROFILES[profile]
    policy = ConfigPathPolicy.default(config_path=source, workspace_root=Path.cwd())
    return SimulationConfig.from_yaml(source, path_policy=policy)


def capture(root, mode="corrected", profile=20):
    from sim.ril.pilot import CONTROLS, PilotGrant

    from .pilot import scripted

    cfg = _config(profile).with_output_dir(root / "run")
    root.mkdir(parents=True, exist_ok=False)
    full = ril.ViewGrant("recorder", ("target", "chaser"), DOCKING)
    light = ril.ViewGrant("spectator", ("chaser",), ("pose",), minimum_ticks=8)
    with ril.Runtime.open(cfg, seed=123) as host:
        flight = host.enable_pilot(PilotGrant("chaser", CONTROLS, 8 * profile))
        with (flight.local() as writer,
              ril.Recorder(host, root / "recording", full, reproduce=True) as recorder,
              ril.Recorder(host, root / "spectator", light) as spectator):
            for tick in range(1, 8 * profile + 1):
                controls = scripted(mode, 1 + (tick - 1) * 20 // profile)
                if controls:
                    writer.submit(str(tick), controls, for_tick=tick)
                host.step()
            return dict(recording=recorder.finish(), spectator=spectator.finish())


def playback(recording, path):
    """Render an offline instrument display from the selected role's stored samples."""
    from sim.security.output_writes import write_output_text

    if recording.manifest["mode"] != "reproducible" or recording.manifest["terminal"]["rows"] > 2048:
        raise ril.Error("short_docking_recording_required")
    samples = []
    for row in recording.frames():
        flight = row["flight"]
        current = flight["observation"]["current"]
        samples.append(dict(tick=row["tick"], time=row["time_s"], phase=row["phase"],
                            gap=current["gap_m"], offset=current["offset_receiver_m"][:2],
                            closing=-current["normal_speed_m_s"], events=row["events"],
                            release=(flight["release"] or {}).get("output")))
    data = json.dumps(samples, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = files("examples.ril").joinpath("recording.html").read_text(encoding="utf-8")
    write_output_text(path, template.replace("/*SAMPLES*/", data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("capture", "seek", "playback", "repeat", "export"):
        command = sub.add_parser(action)
        if action != "capture":
            command.add_argument("recording", type=Path)
            command.add_argument("pin")
        if action == "capture":
            command.add_argument("--mode", choices=("armed", "coast", "corrected"), default="corrected")
        if action in ("capture", "repeat"):
            command.add_argument("--profile", type=int, choices=(20, 60), default=20)
        if action == "export":
            command.add_argument("run", type=Path)
        if action == "seek":
            command.add_argument("tick", type=int)
        else:
            command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        result = capture(args.output, args.mode, args.profile)
    else:
        recording = ril.Recording(args.recording, args.pin)
        if args.action == "seek":
            result = recording.seek(recording.manifest["run_id"], args.tick)
        elif args.action == "playback":
            return playback(recording, args.output)
        elif args.action == "repeat":
            result = ril.reexecute(recording, _config(args.profile), args.output)
        else:
            result = ril.export_review(recording, args.run, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
