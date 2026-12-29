"""CLI additions for the ordinary configuration entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import api, od


def _nonempty_option(value: str) -> str:
    # An empty shell expansion must not turn an authoring request into a run.
    if not value.strip():
        raise argparse.ArgumentTypeError("a nonempty value is required")
    return value


def add_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--save-study",
        type=_nonempty_option,
        metavar="YAML",
        help="Resolve and save a validated executable YAML without running",
    )
    group.add_argument(
        "--export-study",
        type=_nonempty_option,
        metavar="DIR",
        help="Export only executable YAML and its input dependencies",
    )
    parser.add_argument(
        "--study-input-root",
        type=_nonempty_option,
        metavar="DIR",
        help="Authorize an additional input directory for a moved receipt",
    )
    parser.add_argument(
        "--study-output",
        type=_nonempty_option,
        metavar="DIR",
        help="Redirect study output without changing scientific identity",
    )
    parser.add_argument(
        "--study-set",
        action="append",
        default=[],
        type=_nonempty_option,
        metavar="FIELD=JSON",
        help="Override a study field before validation, e.g. simulator.dt_s=5",
    )
    parser.add_argument(
        "--new-od", type=_nonempty_option, metavar="METHOD", help="Create a standalone OD study with --save-study"
    )
    parser.add_argument(
        "--data-source",
        type=_nonempty_option,
        metavar="NAME=PATH",
        action="append",
        default=[],
        help="Add an input relative to the new OD study",
    )


def _override(data, option):
    key, sep, value = option.partition("=")
    parts = key.split(".")
    if not sep or parts[0] == "receipt" or not all(parts):
        raise ValueError("expected a study field and JSON value")
    for k in parts[:-1]:
        data = data.setdefault(k, {})
        if not isinstance(data, dict):
            raise ValueError(f"not a mapping: {k}")
    data[parts[-1]] = json.loads(value)


def report(payload):
    result = payload.get("receipt_verification")
    if result:
        summary = {
            k: result[k]
            for k in ("status", "reason", "environment", "changed_sections", "observed_semantic_sha256", "limitations")
            if result.get(k)
        }
        print("Study receipt", json.dumps(summary, sort_keys=True))
        if result["status"] == "mismatch":
            raise SystemExit(2)


def requested(args, data):
    return bool(
        args.new_od
        or args.study_input_root
        or args.data_source
        or args.study_output
        or args.study_set
        or args.save_study
        or args.export_study
        or od.is_od(data)
    )


def handle(args, data, *, before_run):
    from sim.security.sealed_mode import sealed_mode_enabled

    if args.sealed_mode or sealed_mode_enabled():
        raise ValueError(
            "Use ordinary scenario execution for sealed-mode runs. Standalone OD and study authoring are unavailable in sealed mode."
        )
    source = Path(args.config).resolve()
    if args.new_od:
        if not args.save_study:
            raise ValueError("--new-od requires --save-study")
        source = Path(args.save_study).resolve()
        sources = {}
        for option in args.data_source:
            name, sep, value = option.partition("=")
            if not sep or not name or name in sources:
                raise ValueError("expected a unique NAME=PATH for --data-source")
            sources[name] = {"path": value}
        data = api.create(source.stem, method=args.new_od, data_sources=sources)
    elif args.data_source:
        raise ValueError("--data-source requires --new-od")
    for value in args.study_set:
        _override(data, value)
    if args.study_set:
        print("Study overrides", json.dumps([item.partition("=")[0] for item in args.study_set]))
    if args.study_output:
        data.setdefault("outputs", {})["output_dir"] = str(Path(args.study_output).expanduser().resolve())
    if args.safe_validate or args.validate_only:
        if args.save_study or args.export_study:
            raise ValueError("validation-only mode cannot write a study")
        print(
            json.dumps(
                api.validate(data, source_path=source, input_root=args.study_input_root, safe=args.safe_validate)
            )
        )
    elif args.save_study:
        target = Path(args.save_study).resolve()
        resolved = api.prepare(data, source_path=source, input_root=args.study_input_root, destination=target.parent)
        print(api.save(resolved, target))
    elif args.export_study:
        print(api.export(data, args.export_study, source_path=source, input_root=args.study_input_root))
    else:
        if not od.is_od(data):
            before_run(api._config(*api._read(data, source, args.study_input_root)))
        payload = api.run(data, source_path=source, input_root=args.study_input_root)
        report(payload)
        if od.is_od(data):
            print("OD output", payload["output_dir"])
