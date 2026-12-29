"""A first local RIL integration with a custom approach, recording and repeat."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import yaml

from sim import ril
from sim.api import SimulationConfig
from sim.ril.pilot import CONTROLS, PilotGrant
from sim.ril.recording import DOCKING
from sim.security import ConfigPathPolicy

from .launcher import PROFILES
from .pilot import scripted


def create(folder: Path) -> Path:
    """Write editable YAML only. Validate and inspect before running."""
    raw = yaml.safe_load(PROFILES[20].read_text(encoding="utf-8"))
    raw.update(scenario_name="offset_approach", scenario_description="Approach from a 3 cm radial offset.")
    raw["objects"]["chaser"]["initial_state"]["position_eci_km"][0] = 7000.00003
    raw["outputs"]["output_dir"] = "outputs/offset_approach"
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "approach.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def bind(update, mapping):
    """Bind by stable ID. Origins and axis conversions belong to the display."""
    poses = {row["id"]: row for row in update["objects"]}
    return {node: poses[oid]["position_eci_km"] for node, oid in mapping.items()}


def exercise(path: Path, output: Path, mode="corrected"):
    """Run a trusted, validated variant of the 20 Hz manual docking profile."""
    path = path.absolute()
    policy = ConfigPathPolicy.default(config_path=path, workspace_root=Path.cwd())
    config = SimulationConfig.from_yaml(path, path_policy=policy)
    if (config.scenario.simulator.dt_s, config.scenario.simulator.duration_s) != (0.05, 8.0):
        raise ValueError("This input script needs the 8-second, 20 Hz profile.")
    config = config.with_seed(123).with_output_dir(output / "run")
    output.mkdir(parents=True, exist_ok=False)
    nodes = {"port": "target", "vehicle": "chaser"}
    ids = tuple(nodes.values())
    grant = ril.Grant("instructor", ids, docking=True)
    archive = ril.ViewGrant("recorder", ids, DOCKING)
    with ril.Runtime.open(config) as owner, owner.local_client(grant) as reader:
        caps = reader.capabilities
        try:
            reader.subscribe(objects=ids, channels=("pose", "velocity"))
        except ril.Error as exc:
            if str(exc) != "channel_denied":
                raise
            reason = str(exc)
        else:
            raise RuntimeError("Unexpected access to velocity")
        start = bind(reader.subscribe(objects=ids, channels=caps["channels"]), nodes)
        flight = owner.enable_pilot(PilotGrant("chaser", CONTROLS, 160))
        with (flight.local() as pilot,
              ril.Recorder(owner, output / "recording", archive, reproduce=True) as recorder):
            for tick in range(1, 161):
                values = scripted(mode, tick)
                if values:
                    pilot.submit(str(tick), values, for_tick=tick)
                owner.step()
                update = reader.poll()
                if update is None or int(update["tick"]) != tick:
                    raise RuntimeError("Missing owner tick")
                end = bind(update, nodes)
            pin = recorder.finish()
    # Store the pin before attempting re-execution so a failed repeat is inspectable.
    (output / "recording.sha256").write_text(pin + "\n", encoding="ascii")
    tape = ril.Recording(output / "recording", pin)
    terminal = tape.seek(tape.manifest["run_id"], 160)["baseline"]
    if terminal["phase"] != update["phase"] or terminal["status"] != "completed":
        raise RuntimeError("Terminal playback differs")
    result = ril.reexecute(tape, config, output / "repeat")
    receipt = dict(schema="oel.ril.walkthrough.v1", engine=caps["engine"], protocol=caps["version"],
                   python=sys.version.split()[0], platform=platform.platform(), seed=123, mode=mode,
                   scenario_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), config_sha256=caps["config_sha256"],
                   rejection=reason, channels=caps["channels"], nodes=nodes, first_eci_km=start,
                   final_eci_km=end, recording_sha256=pin, replay=result)
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("create").add_argument("folder", type=Path)
    run = commands.add_parser("run", help="Use only with a trusted, validated scenario")
    run.add_argument("scenario", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--mode", choices=("corrected", "armed"), default="corrected")
    args = parser.parse_args()
    if args.action == "create":
        print(create(args.folder))
    else:
        print(json.dumps(exercise(args.scenario, args.output, args.mode), indent=2))


if __name__ == "__main__":
    main()
