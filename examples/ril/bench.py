"""Observe a trusted ADCS run and save the very same samples for review."""

from __future__ import annotations

import argparse
import time
import webbrowser
from contextlib import ExitStack, suppress
from pathlib import Path

from sim.api import SimulationConfig, SimulationSession
from sim.ril.bench import BenchObserver
from sim.ril.browser import BenchMonitor

from .contact import CONTACT


def observe(session, key, output, *, browser=False):
    with ExitStack() as stack:
        tap = stack.enter_context(BenchObserver(session, key))
        if browser:
            server = stack.enter_context(BenchMonitor(tap))
            if not webbrowser.open(server.url) or not server.ready.wait(30):
                raise RuntimeError("The local browser did not attach")
        while not session.done:
            if browser:
                # An illustrative software demonstration. Never pace a hardware harness here.
                time.sleep(.1)
            started = time.monotonic_ns()
            try:
                session.step()
            except Exception as exc:
                tap.failed(exc)
                with suppress(Exception):  # Preserve the original owner exception.
                    tap.render(output)
                raise
            tap.capture(started)
        tap.render(output)
        if browser:
            time.sleep(1)
        return tap.window()["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    case = parser.add_mutually_exclusive_group()
    case.add_argument("--trusted-native-smoke", type=Path, help="Reviewed C ADCS starter smoke YAML")
    case.add_argument("--trusted-cfs-mock", type=Path, help="Reviewed single-satellite cFS mock YAML")
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.trusted_native_smoke or args.trusted_cfs_mock or CONTACT
    # The native starter's verified build and manifest are siblings of its configs directory.
    config = SimulationConfig.from_yaml(path, allow_external_config_paths=args.trusted_native_smoke is not None)
    session = SimulationSession.from_config(config)
    try:
        session.reset()
        status = observe(session, "bus" if path == CONTACT else "target", args.output, browser=args.browser)
        if status != "completed":
            raise RuntimeError(f"Incomplete display history ({status})")
    finally:
        session.close()


if __name__ == "__main__":
    main()
