from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sim.review import (
    ReviewQueryError,
    ReviewStoreNotFoundError,
    ReviewWorkspace,
    get_saved_review_query,
    list_saved_review_queries,
    load_workflow_manifest,
)
from sim.review.precision import add_precision_arguments, format_query_rows, parse_column_places
from sim.review.workspace import json_safe_query_number


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "compare-observations":
        from sim.review.observation_comparison import main as compare_observations

        return compare_observations(argv[1:])
    if argv and argv[0] == "access-chains":
        from sim.review.access_chains import main as access_chains_main

        return access_chains_main(argv[1:])
    if argv and argv[0] == "cr3bp":
        from sim.review.cr3bp import main as cr3bp_main

        return cr3bp_main(argv[1:])
    if argv and argv[0] == "plot":
        from sim.review.plot import main as plot_main

        return plot_main(argv[1:])
    if argv and argv[0] == "slice":
        from sim.review.slice import main as slice_main

        return slice_main(argv[1:])
    if argv and argv[0] == "imaging":
        if importlib.util.find_spec("sim.imaging") is None:
            raise SystemExit("The imaging review command is not available in this OEL distribution.")
        from sim.review.imaging_cli import main as imaging_main

        return imaging_main(argv[1:])
    parser = argparse.ArgumentParser(description="Query an OEL output review store.")
    parser.add_argument("output_dir", nargs="?", help="Output directory or review/run.sqlite path.")
    query_group = parser.add_mutually_exclusive_group()
    query_group.add_argument("--scientific", help="One scientific evidence request as JSON.")
    query_group.add_argument("--scientific-schema", action="store_true", help="Print the scientific request schema.")
    query_group.add_argument("--query", "-q", help="Read-only SELECT query to run.")
    query_group.add_argument("--saved-query", help="Named built-in or workflow-local review query to run.")
    query_group.add_argument("--manifest", action="store_true", help="Print workflow review manifest summary.")
    query_group.add_argument("--list-artifacts", action="store_true", help="List workflow review artifacts.")
    query_group.add_argument("--products", action="store_true", help="Discover review products and their read-only inspection routes as JSON.")
    query_group.add_argument("--list-saved-queries", action="store_true", help="List built-in and workflow-local named review queries available in the output store.")
    parser.add_argument("--max-rows", type=int, default=50, help="Maximum rows to print.")
    parser.add_argument(
        "--max-vm-steps",
        type=int,
        help="SQLite virtual-machine step budget (default: 250000, or the vetted saved-query budget).",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    add_precision_arguments(parser)
    args = parser.parse_args(argv)
    if (args.decimal_places is not None or args.column_decimal_places) and (
        args.list_saved_queries or not (args.query or args.saved_query)
    ):
        parser.error("output precision requires --query or --saved-query")

    if args.scientific_schema:
        from sim.review.scientific import operation_schema

        print(json.dumps(operation_schema(), sort_keys=True))
        return 0
    if args.scientific is not None:
        from sim.review import read_scientific_evidence

        if not args.output_dir:
            parser.error("output_dir is required for scientific evidence")
        try:
            result = read_scientific_evidence(args.output_dir, json.loads(args.scientific))
        except ValueError as exc:
            parser.error(str(exc))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    if args.products:
        from sim.review import discover_review_products

        if not args.output_dir:
            parser.error("output_dir is required for product discovery")
        try:
            products = discover_review_products(args.output_dir)
        except (OSError, ValueError) as exc:
            print(f"review product discovery failed: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(products, sort_keys=True, allow_nan=False))
        return 0
    if args.list_saved_queries:
        queries = list_saved_review_queries()
        if args.output_dir:
            try:
                with ReviewWorkspace.open(args.output_dir) as workspace:
                    queries = list_saved_review_queries(workspace=workspace)
            except (ReviewStoreNotFoundError, ReviewQueryError) as exc:
                print(f"review query discovery failed: {exc}", file=sys.stderr)
                return 2
        if args.json:
            print(json.dumps({"queries": [asdict(item) for item in queries]}, indent=2))
            return 0
        for item in queries:
            tables = ",".join(item.source_tables)
            print(f"{item.name}: {item.description} [{item.maturity}; tables={tables}]")
        return 0

    if args.manifest or args.list_artifacts:
        if not args.output_dir:
            parser.error("output_dir is required when reading workflow review metadata")
        try:
            manifest = load_workflow_manifest(Path(args.output_dir))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            print(f"review manifest failed: {exc}", file=sys.stderr)
            return 2
        if args.json:
            if args.list_artifacts:
                print(json.dumps({"artifacts": list(manifest.get("artifacts", []) or [])}, indent=2))
            else:
                print(json.dumps(manifest, indent=2))
        elif args.list_artifacts:
            _print_artifacts(list(manifest.get("artifacts", []) or []))
        else:
            _print_manifest(manifest)
        return 0

    sql = args.query
    saved_query = None
    if not sql and not args.saved_query:
        parser.error("one of --query, --saved-query, or --list-saved-queries is required")
    if not args.output_dir:
        parser.error("output_dir is required when running a query")

    try:
        with ReviewWorkspace.open(Path(args.output_dir)) as workspace:
            if args.saved_query:
                saved_query = get_saved_review_query(args.saved_query, workspace=workspace)
                if saved_query is None:
                    raise ReviewQueryError(
                        f"Unknown saved review query {args.saved_query!r}. Use --list-saved-queries on this output."
                    )
                sql = saved_query.sql
            max_vm_steps = (
                max(int(args.max_vm_steps), 1)
                if args.max_vm_steps is not None
                else (saved_query.max_vm_steps if saved_query is not None else 250_000)
            )
            result = workspace.query(
                sql,
                max_rows=max(int(args.max_rows), 1),
                max_vm_steps=max_vm_steps,
            )
        overrides = parse_column_places(args.column_decimal_places)
        rows, precision = format_query_rows(result, decimal_places=args.decimal_places, column_decimal_places=overrides)
    except (ReviewStoreNotFoundError, ReviewQueryError) as exc:
        print(f"review query failed: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(
            json.dumps(
                {
                    "columns": result.columns,
                    "rows": _json_safe(rows),
                    **precision,
                    "row_count": result.row_count,
                    "truncated": result.truncated,
                },
                indent=2,
                allow_nan=False,
            )
        )
    else:
        if precision:
            print("precision: " + json.dumps(precision["precision"], ensure_ascii=False))
        selected = set(result.columns if args.decimal_places is not None else overrides)
        _print_table(result.columns, rows, truncated=result.truncated, selected=selected)
    return 0


def _print_table(columns: list[str], rows: list[dict[str, Any]], *, truncated: bool, selected: set[str]) -> None:
    if not columns:
        print("(no columns)")
        return
    widths = {col: len(col) for col in columns}
    for row in rows:
        for col in columns:
            widths[col] = min(max(widths[col], len(_fmt(row.get(col), col in selected))), 80)
    header = "  ".join(col.ljust(widths[col]) for col in columns)
    print(header)
    print("  ".join("-" * widths[col] for col in columns))
    for row in rows:
        print("  ".join(_fmt(row.get(col), col in selected)[: widths[col]].ljust(widths[col]) for col in columns))
    if truncated:
        print("(truncated)")


def _print_manifest(manifest: dict[str, Any]) -> None:
    print(f"workflow_type: {manifest.get('workflow_type', '')}")
    print(f"scenario_name: {manifest.get('scenario_name', '')}")
    print(f"status: {manifest.get('status', '')}")
    print(f"generated_utc: {manifest.get('generated_utc', '')}")
    sqlite = str(manifest.get("sqlite", "") or "")
    if sqlite:
        print(f"sqlite: {sqlite}")
    queries = list(manifest.get("recommended_queries", []) or [])
    if queries:
        print("recommended_queries:")
        for item in queries:
            row = dict(item or {})
            print(f"- {row.get('name', '')}: {row.get('description', '')}")


def _print_artifacts(artifacts: list[Any]) -> None:
    if not artifacts:
        print("(no artifacts)")
        return
    for item in artifacts:
        row = dict(item or {})
        print(f"{row.get('artifact_key', '')}\t{row.get('artifact_type', '')}\t{row.get('path', '')}")


def _fmt(value: Any, precision_selected: bool) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not precision_selected:
        return f"{value:.9g}"
    return str(value)


def _json_safe(value: Any) -> Any:
    """Serialize review values without exposing the contents of opaque SQLite BLOBs."""

    if isinstance(value, bytes):
        return {
            "type": "sqlite_blob",
            "byte_count": len(value),
            "sha256": hashlib.sha256(value).hexdigest(),
        }
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return json_safe_query_number(value)


if __name__ == "__main__":
    raise SystemExit(main())
