"""Installed entry point and discovery for the offline docking trainer."""

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

from sim.ril import VERSION
from sim.ril.runtime import engine_version

ROOT = Path(__file__).resolve().parents[1] / "configs"
if not (ROOT / "public_docking_pilot.yaml").is_file():
    ROOT = Path(sys.prefix) / "share/oel/examples/configs"

PROFILES = {20: ROOT / "public_docking_pilot.yaml", 60: ROOT / "public_docking_pilot_60hz.yaml"}
SAVES = Path.home() / "OEL" / "Docking"


def discover():
    return dict(engine=engine_version(), protocol=VERSION, python=sys.version.split()[0],
                worker=os.name in ("posix", "nt"), pygame=importlib.util.find_spec("pygame") is not None,
                saves=str(SAVES), profiles={hz: hashlib.sha256(p.read_bytes()).hexdigest()
                                            if p.is_file() else None for hz, p in PROFILES.items()})


def launch():
    """Scope relative simulator outputs to this process. Persistent saves stay outside the install."""
    from .pilot import main

    here = Path.cwd()
    try:
        with tempfile.TemporaryDirectory(prefix="oel-docking-") as work:
            try:
                args = sys.argv[1:]
                if not args:
                    args = ["--menu"]
                main(args, working_dir=work)
            finally:
                os.chdir(here)
    except (OSError, ImportError, ValueError, RuntimeError, EOFError, KeyError, TypeError) as exc:
        print(f"Docking stopped ({type(exc).__name__}): {exc}", file=sys.stderr)
        print("Check oel-docking --info, the game extra, and the save directory.", file=sys.stderr)
        raise SystemExit(1) from None


def menu(pg, args):
    from .display import BG, GOLD, GREEN, MUTED, PANEL, SIZE, WHITE, Display

    display = Display(pg.display.set_mode(SIZE))
    info = discover()
    while True:
        win = display.screen
        win.fill(BG)
        display.text((64, 66), "OEL    /    DOCKING LAB", GREEN, 39)
        display.text((66, 120), "Manual approach     •     Instructor view", MUTED, 26)
        for i, (key, label, value) in enumerate((
            ("W", "Simulation", "Worker" if args.worker else "Embedded"),
            ("F", "Flight software", f"{args.profile} Hz"),
            ("I", "Presentation", "Interpolated" if args.interpolate else "Latest sample"),
        )):
            y = 197 + i * 81
            pg.draw.rect(win, PANEL, (62, y, 956, 66), border_radius=10)
            display.text((86, y + 21), key, GOLD, 26)
            display.text((140, y + 21), label, WHITE, 26)
            display.text((994, y + 21), value, GREEN, 26, True)
        build = "Development build" if "dev" in info["engine"] else f"OEL {info['engine']}"
        display.text((66, 480), f"{build}    /    RIL {info['protocol']}    /    Python {info['python']}", MUTED)
        display.text((66, 516), "Saves    " + str(args.output)[-79:], MUTED, 20)
        display.text((66, 605), "Enter    Fly         D    Watch a corrected approach         Esc    Exit", GREEN, 26)
        display.flip()
        event = pg.event.wait()
        if event.type == pg.QUIT:
            return False
        if event.type != pg.KEYDOWN:
            continue
        if event.key == pg.K_ESCAPE:
            return False
        if event.key in (pg.K_RETURN, pg.K_d):
            if event.key == pg.K_d:
                args.script = "corrected"
            return True
        if event.key == pg.K_w and info["worker"]:
            args.worker = not args.worker
        if event.key == pg.K_f:
            args.profile = 60 if args.profile == 20 else 20
        if event.key == pg.K_i:
            args.interpolate = not args.interpolate


def info():
    print(json.dumps(discover(), indent=2))
