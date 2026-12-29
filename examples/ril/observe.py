"""Run from the source root with python -m examples.ril.observe [--attached]."""

import argparse
import subprocess
import sys
import time

from sim import ril
from sim.api import SimulationConfig

from .launcher import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attached", action="store_true")
    args = parser.parse_args()
    path = ROOT / "public_docking_mate.yaml"
    config = SimulationConfig.from_yaml(path)
    grant = ril.Grant("instructor", ("target", "chaser"), docking=True)
    with ril.Runtime.open(config, seed=123) as host:
        if args.attached:
            invitation = host.listen(grant)
            with subprocess.Popen([sys.executable, "-m", "sim.ril.inspect"], stdin=subprocess.PIPE,
                                  text=True) as observer:
                try:
                    observer.stdin.write(invitation + "\n")
                    observer.stdin.close()
                    while not host.done:
                        time.sleep(config.scenario.simulator.dt_s)
                        host.step()
                    if observer.wait(timeout=5):
                        raise RuntimeError("Inspector failed")
                finally:
                    if observer.poll() is None:
                        observer.terminate()
        else:
            with host.local_client(grant) as view:
                update = view.subscribe(objects=grant.objects, channels=("pose", "docking"))
                while True:
                    print(update["tick"], update["time_s"], update["events"], update["status"])
                    if host.done:
                        break
                    host.step()
                    update = view.poll()


if __name__ == "__main__":
    main()
