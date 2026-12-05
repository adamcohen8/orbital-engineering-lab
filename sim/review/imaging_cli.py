"""Command-line entry points for completed-run imaging review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sim.review.imaging import (
    analyze_fleet_variants,
    analyze_fleet_windows,
    derive_imaging,
    derive_imaging_intervals,
    evaluate_imaging_point,
    plot_imaging_intervals,
    plot_imaging_map,
    query_imaging,
    query_imaging_fleet,
    query_imaging_intervals,
    query_imaging_map,
    write_imaging_inspection,
)


def _request(value: str | None, path: str | None) -> dict[str, Any]:
    if (value is None) == (path is None):
        raise ValueError("Provide exactly one of --request-json or --request-file.")
    if path is not None:
        raw = Path(path).read_text(encoding="utf-8")
    else:
        raw = str(value)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Imaging request must be a JSON object.")
    return parsed


def _add_request_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--request-json", help="Inline imaging request JSON object.")
    group.add_argument("--request-file", help="Path to a JSON imaging request object.")


def _print_result(result: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    else:
        if isinstance(result, dict):
            for key, value in result.items():
                print(f"{key}: {json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, (dict, list)) else value}")
        else:
            print(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Derive and query OEL Earth-imaging evidence.")
    sub = parser.add_subparsers(dest="operation", required=True)

    derive = sub.add_parser("derive", help="Derive imaging evidence from a completed OEL run.")
    derive.add_argument("run_dir", help="Completed output directory or review source directory.")
    derive.add_argument("--output-dir", required=True, help="New or empty derived imaging directory.")
    _add_request_options(derive)
    derive.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    query = sub.add_parser("query", help="Query an existing derived imaging product.")
    query.add_argument("product_dir", help="Derived imaging product directory.")
    _add_request_options(query)
    query.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    map_query = sub.add_parser("map", help="Query one derived imaging product as a ground-track map.")
    map_query.add_argument("product_dir", help="Derived imaging product directory.")
    _add_request_options(map_query)
    map_query.add_argument(
        "--plot",
        metavar="PATH",
        help="Also render the selected metric map and retained ground track to PATH.",
    )
    map_query.add_argument(
        "--interactive",
        metavar="PATH",
        help="Also write a standalone offline click-through HEALPix inspection HTML to PATH.",
    )
    map_query.add_argument(
        "--interactive-max-rows",
        type=int,
        default=20_000,
        help="Maximum stored cell rows embedded in an offline inspection (default: 20000).",
    )
    map_query.add_argument(
        "--interactive-source-run-dir",
        metavar="PATH",
        help="Completed-run directory to place in the exact-coordinate command shown by the HTML.",
    )
    map_query.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    fleet = sub.add_parser("fleet", help="Union matching derived imaging products into one fleet map.")
    fleet.add_argument("product_dirs", nargs="+", help="Derived imaging product directories.")
    _add_request_options(fleet)
    fleet.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    fleet_windows = sub.add_parser(
        "fleet-windows",
        help="Analyze explicit completed-product fleet subsets over rolling windows.",
    )
    _add_request_options(fleet_windows)
    fleet_windows.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    point = sub.add_parser("point", help="Evaluate one literal WGS84 point from a completed run.")
    point.add_argument("run_dir", help="Completed output directory or review source directory.")
    point.add_argument("product_dir", help="Existing product directory, or '-' to create one.")
    point.add_argument("latitude_deg", type=float)
    point.add_argument("longitude_deg", type=float)
    point.add_argument("--output-dir", help="New derived point-product directory.")
    _add_request_options(point)
    point.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    quality_derive = sub.add_parser(
        "quality-derive",
        help="Derive quality-qualified imaging intervals from a completed trajectory.",
    )
    quality_derive.add_argument("run_dir", help="Completed output directory or review source directory.")
    quality_derive.add_argument(
        "product_dir",
        help="Existing parent imaging product to bind, or '-' when deriving directly from the run.",
    )
    quality_derive.add_argument("--output-dir", required=True, help="New or empty interval-product directory.")
    _add_request_options(quality_derive)
    quality_derive.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    quality_query = sub.add_parser(
        "quality-query",
        help="Query quality-qualified imaging intervals and bounding opportunities.",
    )
    quality_query.add_argument("product_dir", help="Quality interval product directory.")
    quality_query.add_argument("--latitude-deg", type=float)
    quality_query.add_argument("--longitude-deg", type=float)
    quality_query.add_argument("--altitude-km", type=float, default=0.0)
    quality_query.add_argument("--cell-index", type=int)
    quality_query.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    quality_plot = sub.add_parser(
        "quality-plot",
        help="Render a quality-gap map or exact-target interval timeline.",
    )
    quality_plot.add_argument("product_dir", help="Quality interval product directory.")
    quality_plot.add_argument("--output", required=True, help="PNG output path.")
    quality_plot.add_argument("--latitude-deg", type=float)
    quality_plot.add_argument("--longitude-deg", type=float)
    quality_plot.add_argument("--altitude-km", type=float, default=0.0)
    quality_plot.add_argument("--cell-index", type=int)
    quality_plot.add_argument("--title")
    quality_plot.add_argument("--no-earth-map", action="store_true")
    quality_plot.add_argument("--scenario-name", default="")
    quality_plot.add_argument("--style-name", default="oel_light")
    quality_plot.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    args = parser.parse_args(argv)
    try:
        request = _request(getattr(args, "request_json", None), getattr(args, "request_file", None)) \
            if hasattr(args, "request_json") else {}
        if args.operation == "derive":
            result = derive_imaging(args.run_dir, request, output_dir=args.output_dir)
        elif args.operation == "query":
            result = query_imaging(args.product_dir, request)
        elif args.operation == "map":
            result = query_imaging_map(args.product_dir, request)
            if args.plot:
                rendered = plot_imaging_map(args.product_dir, request, args.plot)
                result["plot"] = rendered
                # These explicit aliases make the path and receipt easy to
                # consume from a shell without knowing the nested result
                # shape, while retaining the structured plot object.
                result["plot_path"] = rendered["path"]
                result["plot_receipt"] = rendered["receipt"]
            if args.interactive:
                rendered = write_imaging_inspection(
                    args.product_dir,
                    args.interactive,
                    request=request,
                    source_run_dir=args.interactive_source_run_dir,
                    max_rows=args.interactive_max_rows,
                )
                result["interactive"] = rendered
                result["interactive_path"] = rendered["path"]
        elif args.operation == "fleet":
            result = query_imaging_fleet(args.product_dirs, request)
        elif args.operation == "fleet-windows":
            required = {"products", "tested_subsets", "windows"}
            missing = sorted(required - set(request))
            if missing:
                raise ValueError(f"fleet-windows request requires {missing}.")
            options = {
                key: request[key]
                for key in (
                    "variant", "order", "region_cell_indices", "denominator_cell_indices",
                    "target_area_fraction", "target_window_fraction", "allow_opportunity_products",
                )
                if key in request
            }
            if "variants" in request:
                if "variant" in request:
                    raise ValueError("fleet-windows accepts either variant or variants, not both.")
                result = analyze_fleet_variants(
                    request["products"], request["tested_subsets"], request["windows"],
                    request["variants"], **options,
                )
            else:
                result = analyze_fleet_windows(
                    request["products"], request["tested_subsets"], request["windows"], **options,
                )
        elif args.operation == "quality-derive":
            result = derive_imaging_intervals(
                args.run_dir,
                None if args.product_dir == "-" else args.product_dir,
                request,
                output_dir=args.output_dir,
            )
        elif args.operation == "quality-query":
            # With no spatial selector the native query returns the complete
            # global interval map. A literal coordinate still requires both
            # latitude and longitude, while a cell index remains exclusive.
            if (
                args.cell_index is None
                and ((args.latitude_deg is None) != (args.longitude_deg is None))
            ):
                raise ValueError("quality-query requires both latitude and longitude for a literal point.")
            if args.cell_index is not None and (args.latitude_deg is not None or args.longitude_deg is not None):
                raise ValueError("quality-query accepts either --cell-index or latitude/longitude.")
            result = query_imaging_intervals(
                args.product_dir,
                latitude_deg=args.latitude_deg,
                longitude_deg=args.longitude_deg,
                altitude_km=args.altitude_km,
                cell_index=args.cell_index,
            )
        elif args.operation == "quality-plot":
            if args.cell_index is not None and (args.latitude_deg is not None or args.longitude_deg is not None):
                raise ValueError("quality-plot accepts either --cell-index or latitude/longitude.")
            if (args.latitude_deg is None) != (args.longitude_deg is None):
                raise ValueError("quality-plot requires both latitude and longitude for a literal point.")
            result = plot_imaging_intervals(
                args.product_dir,
                args.output,
                latitude_deg=args.latitude_deg,
                longitude_deg=args.longitude_deg,
                altitude_km=args.altitude_km,
                cell_index=args.cell_index,
                title=args.title,
                draw_earth_map=not args.no_earth_map,
                scenario_name=args.scenario_name,
                style_name=args.style_name,
            )
        else:
            result = evaluate_imaging_point(
                args.run_dir,
                None if args.product_dir == "-" else args.product_dir,
                args.latitude_deg,
                args.longitude_deg,
                output_dir=args.output_dir,
                **request,
            )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"imaging review failed: {exc}", file=sys.stderr)
        return 2
    _print_result(result, as_json=bool(args.json))
    return 0


__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
