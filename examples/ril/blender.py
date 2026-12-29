"""Run python -m examples.ril.blender /path/to/blender [--case rebound]."""

import argparse
import os
import subprocess
import tempfile
import time
from pathlib import Path

from sim import ril
from sim.api import SimulationConfig
from sim.rendering.blender import build_library

from .launcher import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blender", help="Trusted Blender executable")
    parser.add_argument("--case", choices=("mate", "rebound"), default="mate")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    config = SimulationConfig.from_yaml(ROOT / f"public_docking_{args.case}.yaml")
    grant = ril.Grant("instructor", ("target", "chaser"), docking=True, velocity=True)
    with tempfile.TemporaryDirectory() as folder, ril.Runtime.open(config, seed=123) as host:
        archive = build_library(Path(folder) / "oel_blender.zip")
        ready = Path(folder) / "ready"
        cmd = [args.blender, "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
               "--python", here / "blender_scene.py", "--", archive, ready]
        invitation = host.listen(grant)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True, env=env) as child:
            child.stdin.write(invitation + "\n")
            child.stdin.close()
            while not ready.exists() and not ready.with_name("failed").exists() and child.poll() is None:
                time.sleep(.05)
            if not ready.exists():
                print("No baseline received. Check Blender and close the example window.", flush=True)
            else:
                print("Live view connected. Close the example window when finished.", flush=True)
                start = time.monotonic() + 1
                while not host.done:
                    start += config.scenario.simulator.dt_s
                    time.sleep(max(0., start - time.monotonic()))
                    host.step()
            if child.wait() or not ready.exists():
                raise RuntimeError("Blender did not complete the example")


if __name__ == "__main__":
    main()
