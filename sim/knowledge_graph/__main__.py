"""Read the installed public catalog without Git or a source checkout."""

import json
import sys
from importlib.resources import files

from .commands import dispatch
from .reader import Reader, digest


def installed():
    location = files("sim.knowledge_graph")
    data = location.joinpath("catalog.json").read_bytes()
    if digest(data) != location.joinpath("catalog.sha256").read_text(encoding="ascii"):
        raise ValueError("Damaged knowledge catalog")
    manifest = json.loads(data)["manifest"]
    if manifest.get("audience") != "public" or manifest.get("schema") != "oel.knowledge.public.v1":
        raise ValueError("Incompatible catalog")
    return Reader.memory(data)


if __name__ == "__main__":
    try:
        if files("sim.knowledge_graph").joinpath("_development.py").is_file():
            from ._development import run

            sys.exit(run())
        sys.exit(dispatch(installed))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Offline catalog unavailable. Check the installed package. {exc}")
