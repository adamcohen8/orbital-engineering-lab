"""Local, JSON-speaking export and inspection helpers. No arbitrary script runner."""

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import asdict
from importlib import metadata, util
from pathlib import Path

from sim.review import scene

from . import SUPPORTED_BUILD, SUPPORTED_VERSION, BlenderError, probe, record_schemas, verify_delivery
from .package import library_bytes
from .process import discover

HERE = Path(__file__).resolve().parent
STUDY = "configs/agent_auto_02_rendezvous_demo.yaml"


def _study():
    source = HERE.parents[2] / STUDY
    if (HERE.parents[2] / "pyproject.toml").is_file() and source.is_file():
        return source
    for file in metadata.files("orbital-engineering-lab") or ():
        if file.as_posix().endswith("/share/oel/" + STUDY) or file.as_posix() == "share/oel/" + STUDY:
            return file.locate()
    raise FileNotFoundError("Reinstall the OEL wheel with the rendezvous config")


def _example(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError("Choose a new example directory")
    files = {"rendezvous.yaml": _study().read_bytes(), "oel_blender.zip": library_bytes()}
    for name in ("wide.py", "chase.py", "studio.py"):
        files[name] = (HERE / "examples" / name).read_bytes()
    for name, schema in record_schemas().items():
        files["schemas/" + name.replace(".json", ".schema.json")] = json.dumps(schema, indent=2).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp) / "example"
        (root / "schemas").mkdir(parents=True)
        for name, raw in files.items():
            (root / name).write_bytes(raw)
        root.rename(path)
    return dict(directory=str(path), sha256={k: hashlib.sha256(v).hexdigest() for k, v in files.items()})


def _summary(data):
    result = dict(
        manifest_sha256=data.verified_digest(),
        objects=data.objects,
        interval_s=data.interval_s,
        samples=len(data.samples),
        events=[asdict(e) for e in data.events],
        source=asdict(data.source),
        limitations=["Recorded samples only. No interpolation or continuous closest-approach search."],
    )
    if not data.source.attitude_enabled:
        result["limitations"].append("No recorded attitude. Use markers and an external camera.")
    if len(data.objects) == 2:
        closest = data.minimum_sampled_range()
        result["minimum_sampled_range"] = dict(
            metres=closest.range_m,
            time_s=closest.time_s,
            sample_index=closest.sample_index,
            endpoint=closest in (data.samples[0], data.samples[-1]),
        )
    return result


def _run(args):
    if args.command == "doctor":
        worker = HERE / "worker.py"
        candidate = discover(args.executable)
        result = dict(
            blender=str(candidate) if candidate else None,
            required_version=SUPPORTED_VERSION,
            required_build=SUPPORTED_BUILD,
            worker=worker.is_file(),
            library_sha256=hashlib.sha256(library_bytes()).hexdigest(),
            movie_dependency=util.find_spec("imageio_ffmpeg") is not None,
            commands=["example", "inspect", "export", "verify", "verify-delivery"],
            arbitrary_script_runner=False,
        )
        if args.executable:
            result["probe"] = probe(executable=args.executable)
        return result
    if args.command == "example":
        return _example(args.path)
    if args.command == "verify-delivery":
        return verify_delivery(args.path, expected_sha256=args.expected_sha256)
    if args.command == "verify":
        return _summary(scene.load_bundle(args.path, expected_sha256=args.expected_sha256))
    run = scene.open_run(args.path)
    if not args.objects:
        if args.window or args.relative or args.thrust:
            raise ValueError("Select --objects before choosing a window or optional columns")
        return dict(source=asdict(run.source), objects=run.objects)
    selected = run.select(
        objects=tuple(args.objects),
        window_s=tuple(args.window) if args.window else None,
        include_relative=args.relative,
        include_thrust=args.thrust,
    )
    result = _summary(selected)
    if args.command == "export":
        if result["manifest_sha256"] != args.expected_sha256:
            raise BlenderError("stale_selection", "Run or selection changed. Inspect again before exporting")
        selected.export(args.destination)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Inspect local resources. Only --executable launches a trusted probe.")
    doctor.add_argument("--executable", type=Path)
    for name, help_text in (
        ("example", "Copy trusted scripts, ZIP, schemas and study to a fresh directory"),
        ("inspect", "Read a run, optionally preview a selection and obtain its digest"),
        ("export", "Write the exact inspected selection"),
        ("verify", "Verify a two-file scene"),
        ("verify-delivery", "Check a delivery using the digest of hashes.json"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("path", type=Path)
        if name == "export":
            cmd.add_argument("destination", type=Path)
        if name in ("inspect", "export"):
            cmd.add_argument("--objects", nargs="+", required=name == "export")
            cmd.add_argument("--window", type=float, nargs=2, metavar=("START_S", "END_S"))
            cmd.add_argument("--relative", action="store_true")
            cmd.add_argument("--thrust", action="store_true")
        if name in ("export", "verify", "verify-delivery"):
            cmd.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        output = json.dumps(dict(ok=True, **_run(args)), allow_nan=False)
    except (
        BlenderError,
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        metadata.PackageNotFoundError,
        ZeroDivisionError,
    ) as exc:
        print(json.dumps(dict(ok=False, code=getattr(exc, "code", type(exc).__name__), message=str(exc))))
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
