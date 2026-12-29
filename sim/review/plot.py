from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from sim.review.plotting import (
    EVIDENCE_PLOT_RECIPES,
    EvidencePlotter,
    ReviewPlotSpec,
    _adapt_thermal_recipe,
    _dry_run_from_result,
    _normalize_style_alias,
    _probe_recipe_series,
    _resolve_output_path,
    _save_review_plot_from_result,
    default_plot_spec,
)
from sim.review.workspace import ReviewQueryError, ReviewQueryResult, ReviewStoreNotFoundError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create OEL-styled custom plots from a completed review store.")
    parser.add_argument("output_dir", nargs="?", help="Output directory or review/run.sqlite path.")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--sql", help="Read-only SELECT/WITH query to plot.")
    source_group.add_argument("--table", help="Plot from a review table.")
    source_group.add_argument("--saved-query", help="Plot from a built-in saved review query.")
    source_group.add_argument("--recipe", help="Run a built-in evidence plot recipe.")
    parser.add_argument("--list-recipes", action="store_true", help="List built-in plot recipes and exit.")
    parser.add_argument("--x", help="X-axis column.")
    parser.add_argument("--y", action="append", help="Y/value column. Repeat for multi-series plots.")
    parser.add_argument("--group", default="", help="Grouping column, or heatmap y-axis category.")
    parser.add_argument("--type", default="line", choices=("line", "scatter", "bar", "histogram", "heatmap"))
    parser.add_argument("--style", default="dark", choices=("dark", "light", "oel_dark", "oel_light"))
    parser.add_argument("--title", default="")
    parser.add_argument("--subtitle", default="")
    parser.add_argument("--x-label", default="")
    parser.add_argument("--y-label", default="")
    parser.add_argument("--format", default="png", choices=("png", "svg", "pdf"))
    parser.add_argument("--artifact-id", default="")
    parser.add_argument(
        "--surface-mesh",
        help="Explicit JSON face-to-node layout for the thermal surface recipe.",
    )
    parser.add_argument("--output", help="Output path, relative to the run output folder unless absolute.")
    parser.add_argument("--max-rows", type=int, default=5000)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the plot spec without writing.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args(argv)

    if args.list_recipes:
        payload = {"recipes": [_recipe_payload(item) for item in EVIDENCE_PLOT_RECIPES.values()]}
        _print_payload(payload, json_mode=args.json)
        return 0
    if not args.output_dir:
        parser.error("output_dir is required unless --list-recipes is used")

    plotter = None
    try:
        plotter = EvidencePlotter(Path(args.output_dir))
        spec, result = _spec_from_args(plotter, args)
        if result is None:
            result = plotter.workspace.query(spec.sql, max_rows=max(int(spec.max_rows), 1))
        if args.dry_run:
            payload = _dry_run_from_result(spec, result)
            _print_payload(payload, json_mode=True if args.json else False)
            return 0
        artifact = _save_review_plot_from_result(
            plotter.workspace,
            spec,
            result=result,
            path=_resolve_output_path(plotter.workspace, args.output),
        )
    except (ReviewStoreNotFoundError, ReviewQueryError, ValueError) as exc:
        print(f"review plot failed: {exc}", file=sys.stderr)
        return 2
    finally:
        if plotter is not None:
            plotter.workspace.close()

    payload = {
        "artifact_id": artifact.artifact_id,
        "path": str(artifact.path),
        "relative_path": artifact.relative_path,
        "row_count": artifact.row_count,
        "truncated": artifact.truncated,
        "spec": _spec_payload(artifact.spec),
    }
    _print_payload(payload, json_mode=args.json)
    return 0


def _spec_from_args(
    plotter: EvidencePlotter, args: argparse.Namespace,
) -> tuple[ReviewPlotSpec, ReviewQueryResult | None]:
    style = _normalize_style_alias(args.style)
    if args.recipe:
        recipe = EVIDENCE_PLOT_RECIPES.get(args.recipe)
        if recipe is None:
            raise ValueError(
                f"Unknown evidence plot recipe '{args.recipe}'. "
                f"Available recipes: {', '.join(sorted(EVIDENCE_PLOT_RECIPES))}."
            )
        plotter._require_tables(recipe.required_tables, recipe_id=recipe.recipe_id)
        recipe, result = _probe_recipe_series(
            plotter.workspace,
            _adapt_thermal_recipe(plotter.workspace, recipe),
            max_rows=max(int(args.max_rows), 1),
        )
        recipe_extra = {
            "source": "oel_review_plot_cli",
            "recipe_id": recipe.recipe_id,
            "recipe_version": recipe.recipe_version,
        }
        if args.surface_mesh:
            recipe_extra["surface_mesh_path"] = str(args.surface_mesh)
        spec = ReviewPlotSpec(
            sql=recipe.sql,
            x_column=args.x or recipe.x_column,
            y_columns=args.y or list(recipe.y_columns),
            plot_type=args.type if args.type != "line" else recipe.plot_type,
            group_column=args.group or recipe.group_column,
            style_name=style,
            title=args.title or recipe.title,
            subtitle=args.subtitle,
            x_label=args.x_label or recipe.x_label,
            y_label=args.y_label or recipe.y_label,
            artifact_id=args.artifact_id or recipe.artifact_id,
            file_format=args.format,
            dpi=args.dpi,
            max_rows=args.max_rows,
            renderer_id=recipe.renderer_id,
            extra=recipe_extra,
        )
        # Series selection only changes the y columns, never the SQL or
        # row bound. Render or validate the same rows that were inspected.
        return spec, result
    if args.sql:
        sql = args.sql
    elif args.table:
        if not args.x and not args.y:
            return _auto_spec(plotter, table=args.table, args=args)
        # ReviewWorkspace reads one extra row to detect truncation.
        sql = f'SELECT * FROM "{args.table.replace(chr(34), chr(34) + chr(34))}"'
    elif args.saved_query:
        return _auto_spec(plotter, saved_query=args.saved_query, args=args)
    else:
        raise ValueError("Choose --sql, --table, --saved-query, or --recipe.")
    if not args.y:
        return _auto_spec(plotter, sql=sql, args=args)
    if args.type != "histogram" and not args.x:
        raise ValueError("--x is required unless using --type histogram or a source that can infer columns.")
    spec = ReviewPlotSpec(
        sql=sql,
        x_column=args.x or "",
        y_columns=list(args.y or []),
        plot_type=args.type,
        group_column=args.group,
        style_name=style,
        title=args.title,
        subtitle=args.subtitle,
        x_label=args.x_label,
        y_label=args.y_label,
        artifact_id=args.artifact_id,
        file_format=args.format,
        dpi=args.dpi,
        max_rows=args.max_rows,
        extra={"source": "oel_review_plot_cli"},
    )
    return spec, None


def _auto_spec(
    plotter: EvidencePlotter,
    *,
    args: argparse.Namespace,
    sql: str = "",
    table: str = "",
    saved_query: str = "",
) -> tuple[ReviewPlotSpec, ReviewQueryResult]:
    title = args.title
    query_options = {}
    if table:
        source_sql = f'SELECT * FROM "{table.replace(chr(34), chr(34) + chr(34))}"'
    elif saved_query:
        from sim.review.queries import get_saved_review_query

        saved = get_saved_review_query(saved_query)
        if saved is None:
            raise ValueError(f"Unknown saved review query '{saved_query}'.")
        saved = saved.for_workspace(plotter.workspace)
        source_sql = saved.sql
        query_options["max_vm_steps"] = saved.max_vm_steps
        title = title or saved.description
    else:
        source_sql = sql
    result = plotter.workspace.query(source_sql, max_rows=max(int(args.max_rows), 1), **query_options)
    spec = default_plot_spec(
        source_sql, result, x=args.x or "", y=args.y, artifact_id=args.artifact_id
    )
    return replace(
        spec,
        plot_type=args.type,
        group_column=args.group,
        style_name=_normalize_style_alias(args.style),
        title=title or spec.title,
        subtitle=args.subtitle,
        x_label=args.x_label,
        y_label=args.y_label,
        file_format=args.format,
        dpi=args.dpi,
        max_rows=args.max_rows,
        extra={"source": "oel_review_plot_cli"},
    ), result


def _recipe_payload(recipe: Any) -> dict[str, Any]:
    return {
        "recipe_id": recipe.recipe_id,
        "title": recipe.title,
        "description": recipe.description,
        "required_tables": list(recipe.required_tables),
        "required_columns": list(recipe.required_columns),
        "renderer_id": recipe.renderer_id,
        "maturity": recipe.maturity,
        "natural_language_triggers": list(recipe.natural_language_triggers),
    }


def _spec_payload(spec: ReviewPlotSpec) -> dict[str, Any]:
    return {
        "sql": spec.sql,
        "x_column": spec.x_column,
        "y_columns": list(spec.y_columns),
        "plot_type": spec.plot_type,
        "group_column": spec.group_column,
        "style_name": spec.style_name,
        "title": spec.title,
        "x_label": spec.x_label,
        "y_label": spec.y_label,
        "artifact_id": spec.artifact_id,
        "file_format": spec.file_format,
        "renderer_id": spec.renderer_id,
        "extra": dict(spec.extra or {}),
    }


def _print_payload(payload: dict[str, Any], *, json_mode: bool) -> None:
    if json_mode:
        print(json.dumps(payload, indent=2))
        return
    if "recipes" in payload:
        for item in payload["recipes"]:
            print(f"{item['recipe_id']}: {item['title']} - {item['description']}")
        return
    if "spec" in payload and "path" not in payload:
        print(json.dumps(payload, indent=2))
        return
    print(f"{payload['relative_path']} ({payload['row_count']} row(s))")


if __name__ == "__main__":
    raise SystemExit(main())
