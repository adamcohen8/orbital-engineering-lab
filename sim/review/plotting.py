from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from sim.plotting.quality import STRICT_AGENT_PLOT_QUALITY, PlotQualityReport, apply_plot_quality_policy
from sim.plotting.static_layout import layout_static_panels, panel_legend
from sim.plotting.style import add_artifact_footer, artifact_metadata, oel_plot_context, save_oel_figure
from sim.review.plot_recipes import REVIEW_PLOT_RECIPES, ReviewPlotRecipe
from sim.review.queries import get_saved_review_query
from sim.review.workspace import ReviewQueryError, ReviewQueryResult, ReviewWorkspace
from sim.runtime_environment import configure_headless_runtime

PLOT_TYPES = ("line", "scatter", "bar", "histogram", "heatmap")
STYLE_NAMES = ("oel_dark", "oel_light")
_MAX_HEATMAP_CELLS = 1_000_000
_MAX_HEATMAP_TICK_LABELS = 10


@dataclass(frozen=True)
class ReviewPlotSpec:
    sql: str
    x_column: str
    y_columns: list[str]
    plot_type: str = "line"
    group_column: str = ""
    style_name: str = "oel_dark"
    title: str = ""
    subtitle: str = ""
    x_label: str = ""
    y_label: str = ""
    artifact_id: str = ""
    file_format: str = "png"
    dpi: int = 150
    max_rows: int = 5000
    renderer_id: str = "generic"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewPlotArtifact:
    artifact_id: str
    path: Path
    relative_path: str
    row_count: int
    truncated: bool
    spec: ReviewPlotSpec
    qa: dict[str, Any] = field(default_factory=dict)
    # ``path`` remains the physical path used by the renderer and QA pass.
    # Protected MCP callers may render into private staging while publishing
    # the logical path in manifests and response payloads before hashing.
    logical_path: Path | None = None


EvidencePlotRecipe = ReviewPlotRecipe
EVIDENCE_PLOT_RECIPES = REVIEW_PLOT_RECIPES


class EvidencePlotter:
    """Agent-friendly OEL-styled plotting API for completed review stores."""

    def __init__(self, workspace: ReviewWorkspace | str | Path) -> None:
        self.workspace = workspace if isinstance(workspace, ReviewWorkspace) else ReviewWorkspace.open(workspace)

    def line(self, *, sql: str, x: str, y: str | Sequence[str], **kwargs: Any) -> ReviewPlotArtifact:
        return self.plot(sql=sql, x=x, y=y, plot_type="line", **kwargs)

    def scatter(self, *, sql: str, x: str, y: str | Sequence[str], **kwargs: Any) -> ReviewPlotArtifact:
        return self.plot(sql=sql, x=x, y=y, plot_type="scatter", **kwargs)

    def bar(self, *, sql: str, x: str, y: str | Sequence[str], **kwargs: Any) -> ReviewPlotArtifact:
        return self.plot(sql=sql, x=x, y=y, plot_type="bar", **kwargs)

    def histogram(self, *, sql: str, y: str | Sequence[str], x: str = "", **kwargs: Any) -> ReviewPlotArtifact:
        return self.plot(sql=sql, x=x, y=y, plot_type="histogram", **kwargs)

    def heatmap(self, *, sql: str, x: str, y: str, value: str, **kwargs: Any) -> ReviewPlotArtifact:
        y_columns = [value]
        return self.plot(sql=sql, x=x, y=y_columns, group=y, plot_type="heatmap", **kwargs)

    def table(
        self,
        table: str,
        *,
        x: str = "",
        y: str | Sequence[str] | None = None,
        limit: int = 1000,
        **kwargs: Any,
    ) -> ReviewPlotArtifact:
        # Leave one more row visible to ReviewWorkspace.query for truncation detection.
        sql = f"SELECT * FROM {_quote_identifier(table)}"
        max_rows = min(max(int(limit), 1), int(kwargs.pop("max_rows", 5000)))
        return self.auto(sql=sql, x=x, y=y, max_rows=max_rows, **kwargs)

    def saved_query(
        self,
        name: str,
        *,
        x: str = "",
        y: str | Sequence[str] | None = None,
        **kwargs: Any,
    ) -> ReviewPlotArtifact:
        saved = get_saved_review_query(name)
        if saved is None:
            raise ValueError(f"Unknown saved review query '{name}'.")
        saved = saved.for_workspace(self.workspace)
        result = self.workspace.query(
            saved.sql, max_rows=max(int(kwargs.get("max_rows", 5000)), 1), max_vm_steps=saved.max_vm_steps
        )
        kwargs.setdefault("title", saved.description)
        return self._auto_from_result(saved.sql, result, x, y, kwargs.pop("plot_type", "line"), kwargs)

    def recipe(self, recipe_id: str, **kwargs: Any) -> ReviewPlotArtifact:
        recipe = EVIDENCE_PLOT_RECIPES.get(recipe_id)
        if recipe is None:
            raise ValueError(
                f"Unknown evidence plot recipe '{recipe_id}'. "
                f"Available recipes: {', '.join(sorted(EVIDENCE_PLOT_RECIPES))}."
            )
        self._require_tables(recipe.required_tables, recipe_id=recipe.recipe_id)
        recipe = _finite_recipe_for_workspace(
            self.workspace,
            _adapt_thermal_recipe(self.workspace, recipe),
            max_rows=max(int(kwargs.get("max_rows", 5000)), 1),
        )
        extra = dict(kwargs.pop("extra", {}) or {})
        for option in ("surface_mesh_path", "surface_mesh"):
            value = kwargs.pop(option, None)
            if value is not None:
                extra[option] = value
        return self.plot(
            sql=recipe.sql,
            x=recipe.x_column,
            y=list(recipe.y_columns),
            group=kwargs.pop("group", recipe.group_column),
            plot_type=kwargs.pop("plot_type", recipe.plot_type),
            title=kwargs.pop("title", recipe.title),
            x_label=kwargs.pop("x_label", recipe.x_label),
            y_label=kwargs.pop("y_label", recipe.y_label),
            artifact_id=kwargs.pop("artifact_id", recipe.artifact_id),
            renderer_id=kwargs.pop("renderer_id", recipe.renderer_id),
            extra={
                **{"recipe_id": recipe.recipe_id, "recipe_version": recipe.recipe_version},
                **extra,
            },
            **kwargs,
        )

    def relative_range(self, **kwargs: Any) -> ReviewPlotArtifact:
        return self.recipe("relative_range", **kwargs)

    def relative_range_rate(self, **kwargs: Any) -> ReviewPlotArtifact:
        return self.recipe("relative_range_rate", **kwargs)

    def relative_velocity_components(self, **kwargs: Any) -> ReviewPlotArtifact:
        return self.recipe("relative_velocity_components", **kwargs)

    def relative_position_ric_2d(self, **kwargs: Any) -> ReviewPlotArtifact:
        return self.recipe("relative_position_ric_2d", **kwargs)

    def burn_activity(self, **kwargs: Any) -> ReviewPlotArtifact:
        return self.recipe("burn_activity", **kwargs)

    def ground_access(self, **kwargs: Any) -> ReviewPlotArtifact:
        return self.recipe("ground_access", **kwargs)

    def auto(
        self,
        *,
        sql: str,
        x: str = "",
        y: str | Sequence[str] | None = None,
        plot_type: str = "line",
        **kwargs: Any,
    ) -> ReviewPlotArtifact:
        result = self.workspace.query(sql, max_rows=max(int(kwargs.get("max_rows", 5000)), 1))
        return self._auto_from_result(sql, result, x, y, plot_type, kwargs)

    def _auto_from_result(
        self, sql: str, result: ReviewQueryResult, x: str, y: str | Sequence[str] | None,
        plot_type: str, kwargs: dict[str, Any],
    ) -> ReviewPlotArtifact:
        spec = default_plot_spec(
            sql, result, x=x, y=y, artifact_id=str(kwargs.pop("artifact_id", "") or "")
        )
        output = kwargs.pop("output", None)
        # ``result`` already contains the bounded, authorized query output
        # used to infer the automatic specification.  Reuse it during the
        # render so automatic plotting does not execute an expensive source
        # query a second time.
        spec = _replace_spec(spec, plot_type=plot_type, **_spec_kwargs(kwargs))
        return _save_review_plot_from_result(
            self.workspace,
            spec,
            result=result,
            path=_resolve_output_path(self.workspace, output),
        )

    def plot(
        self,
        *,
        sql: str,
        x: str,
        y: str | Sequence[str],
        plot_type: str = "line",
        group: str = "",
        style: str = "oel_dark",
        title: str = "",
        subtitle: str = "",
        x_label: str = "",
        y_label: str = "",
        artifact_id: str = "",
        file_format: str = "png",
        dpi: int = 150,
        max_rows: int = 5000,
        output: str | Path | None = None,
        renderer_id: str = "generic",
        extra: dict[str, Any] | None = None,
    ) -> ReviewPlotArtifact:
        spec = ReviewPlotSpec(
            sql=sql,
            x_column=x,
            y_columns=_coerce_y_columns(y),
            plot_type=plot_type,
            group_column=group,
            style_name=_normalize_style_alias(style),
            title=title,
            subtitle=subtitle,
            x_label=x_label,
            y_label=y_label,
            artifact_id=artifact_id,
            file_format=file_format,
            dpi=dpi,
            max_rows=max_rows,
            renderer_id=renderer_id,
            extra={"source": "oel_review_plot_api", **dict(extra or {})},
        )
        return self.save(spec, output=output)

    def save(self, spec: ReviewPlotSpec, *, output: str | Path | None = None) -> ReviewPlotArtifact:
        return save_review_plot(self.workspace, spec, path=_resolve_output_path(self.workspace, output))

    def preview(self, spec: ReviewPlotSpec, *, path: str | Path) -> ReviewPlotArtifact:
        return save_review_plot(self.workspace, spec, path=path, record=False)

    def dry_run(self, spec: ReviewPlotSpec) -> dict[str, Any]:
        result = self.workspace.query(spec.sql, max_rows=max(int(spec.max_rows), 1))
        return _dry_run_from_result(spec, result)

    def _require_tables(self, tables: Sequence[str], *, recipe_id: str) -> None:
        available = set(self.workspace.tables())
        if "planetary_environment" in available and "planetary_state" not in tables:
            raise ValueError(f"Recipe {recipe_id!r} cannot consume planetary evidence; select a planetary recipe or explicit neutral SQL")
        missing = [table for table in tables if table not in available]
        if missing:
            raise ValueError(
                f"Recipe '{recipe_id}' requires missing review table(s): {', '.join(missing)}. "
                f"Available tables: {', '.join(sorted(available)) or '(none)'}."
            )


def _adapt_thermal_recipe(workspace: ReviewWorkspace, recipe: ReviewPlotRecipe) -> ReviewPlotRecipe:
    """Adapt optional thermal columns while preserving evidence semantics.

    Thermal tables are additive across OEL 1.x.  Older stores can therefore
    lack battery or cumulative face fields.  A reduced recipe omits an absent
    series and records the table-compatible query in the plot metadata instead
    of substituting a fabricated zero.
    """

    rid = recipe.recipe_id
    if not rid.startswith("spacecraft_thermal_"):
        return recipe
    # table_columns() enumerates the same review tables as tables(). Use
    # that catalog for optional sources as well as available fields.
    tables = workspace.table_columns()
    table = {str(item["name"]) for item in tables.get(recipe.required_tables[0], [])}
    if rid == "spacecraft_thermal_energy_balance":
        fields = (
            "solar_heat_w", "internal_heat_w", "radiated_heat_w", "stored_heat_w",
            "atmospheric_heat_w", "electrical_heat_w", "thermal_balance_residual_w",
            "power_balance_residual_w",
        )
        available = [name for name in fields if name in table]
        if not available:
            return recipe
        selected = ["object_id", "time_s"]
        selected.extend(available)
        return replace(
            recipe,
            sql="SELECT " + ", ".join(selected) + " FROM spacecraft_resources ORDER BY object_id, time_s",
            y_columns=tuple(available),
        )
    if rid == "spacecraft_thermal_network" and "resource_link_flows" in tables:
        return replace(
            recipe,
            sql=(
                "SELECT object_id, node_id, temperature_k, conducted_heat_w, "
                "'node' AS row_kind, NULL AS source_node_id, NULL AS target_node_id, NULL AS link_id "
                "FROM (SELECT object_id, node_id, AVG(temperature_k) AS temperature_k, "
                "AVG(conducted_heat_w) AS conducted_heat_w FROM spacecraft_thermal_nodes "
                "GROUP BY object_id, node_id) "
                "UNION ALL "
                "SELECT object_id, NULL AS node_id, NULL AS temperature_k, "
                "AVG(COALESCE(conductive_heat_w, heat_w)) AS conducted_heat_w, "
                "'link' AS row_kind, source_node_id, target_node_id, link_id "
                "FROM resource_link_flows WHERE source_node_id IS NOT NULL AND target_node_id IS NOT NULL "
                "GROUP BY object_id, source_node_id, target_node_id, link_id "
                "ORDER BY object_id, row_kind, node_id, source_node_id, target_node_id"
            ),
        )
    if rid == "spacecraft_thermal_temperature_activity":
        record_blocks = []
        if "resource_events" in tables:
            record_blocks.append(
                "SELECT object_id, time_s, NULL AS node_id, NULL AS temperature_k, 'event' AS row_kind, "
                "event_id, kind AS event_kind, status AS event_status, component_id AS event_component_id, "
                "value AS event_value, NULL AS limit_id, NULL AS limit_component_id, NULL AS limit_metric, "
                "NULL AS limit_lower, NULL AS limit_upper, NULL AS limit_status, NULL AS activity_id, "
                "NULL AS activity_kind, NULL AS activity_status, NULL AS planned_start_s, NULL AS planned_end_s, "
                "NULL AS actual_start_s, NULL AS actual_end_s FROM resource_events "
                "WHERE units = 'K' OR (units IS NULL AND kind IN ('thermal_limit', 'thermal_restart', 'thermal_excursion'))"
            )
        if "resource_limits" in tables:
            record_blocks.append(
                "SELECT object_id, time_s, NULL AS node_id, NULL AS temperature_k, 'limit' AS row_kind, "
                "NULL AS event_id, NULL AS event_kind, NULL AS event_status, NULL AS event_component_id, "
                "NULL AS event_value, limit_id, component_id AS limit_component_id, metric AS limit_metric, "
                "lower AS limit_lower, upper AS limit_upper, status AS limit_status, NULL AS activity_id, "
                "NULL AS activity_kind, NULL AS activity_status, NULL AS planned_start_s, NULL AS planned_end_s, "
                "NULL AS actual_start_s, NULL AS actual_end_s FROM resource_limits "
                "WHERE units = 'K' OR (units IS NULL AND metric IN ('temperature', 'temperature_k'))"
            )
        if "resource_activities" in tables:
            record_blocks.append(
                "SELECT object_id, time_s, NULL AS node_id, NULL AS temperature_k, 'activity' AS row_kind, "
                "NULL AS event_id, NULL AS event_kind, NULL AS event_status, NULL AS event_component_id, "
                "NULL AS event_value, NULL AS limit_id, NULL AS limit_component_id, NULL AS limit_metric, "
                "NULL AS limit_lower, NULL AS limit_upper, NULL AS limit_status, activity_id, kind AS activity_kind, "
                "status AS activity_status, planned_start_s, planned_end_s, actual_start_s, actual_end_s "
                "FROM resource_activities"
            )
        if record_blocks:
            node_block = (
                "SELECT object_id, time_s, node_id, temperature_k, 'node' AS row_kind, "
                "NULL AS event_id, NULL AS event_kind, NULL AS event_status, NULL AS event_component_id, "
                "NULL AS event_value, NULL AS limit_id, NULL AS limit_component_id, NULL AS limit_metric, "
                "NULL AS limit_lower, NULL AS limit_upper, NULL AS limit_status, NULL AS activity_id, "
                "NULL AS activity_kind, NULL AS activity_status, NULL AS planned_start_s, NULL AS planned_end_s, "
                "NULL AS actual_start_s, NULL AS actual_end_s FROM spacecraft_thermal_nodes"
            )
            return replace(
                recipe,
                sql=(node_block + " UNION ALL " + " UNION ALL ".join(record_blocks)
                     + " ORDER BY object_id, time_s, row_kind, node_id"),
            )
    if rid == "spacecraft_thermal_comparison":
        fields = ("temperature_k", "battery_soc", "load_served_w", "unmet_load_w")
        available = [name for name in fields if name in table]
        if not available:
            return recipe
        return replace(
            recipe,
            sql=(
                "SELECT object_id, time_s, " + ", ".join(available)
                + " FROM spacecraft_resources ORDER BY object_id, time_s"
            ),
            y_columns=tuple(available),
        )
    if rid == "spacecraft_thermal_surface_loading":
        optional = (
            "applied_heat_w", "applied_heat_energy_j", "atmospheric_heat_w",
            "atmospheric_heat_energy_j",
        )
        available = [name for name in optional if name in table]
        selected = ["object_id", "time_s", "face_id", "area_m2", "applied_flux_w_m2", *available]
        return replace(
            recipe,
            sql="SELECT " + ", ".join(selected) + " FROM spacecraft_thermal_faces ORDER BY object_id, face_id, time_s",
        )
    if rid == "spacecraft_thermal_heat_flow" and "resource_link_flows" in tables:
        return replace(
            recipe,
            sql=(
                "SELECT object_id, time_s, SUM(absorbed_heat_w) AS absorbed_heat_w, "
                "SUM(internal_heat_w) AS internal_heat_w, SUM(conducted_heat_w) AS conducted_heat_w, "
                "SUM(radiated_heat_w) AS radiated_heat_w, NULL AS heat_energy_j "
                "FROM spacecraft_thermal_nodes GROUP BY object_id, time_s "
                "UNION ALL "
                "SELECT object_id, time_s, NULL AS absorbed_heat_w, NULL AS internal_heat_w, "
                "NULL AS conducted_heat_w, NULL AS radiated_heat_w, "
                "SUM(heat_energy_j) AS heat_energy_j FROM resource_link_flows "
                "WHERE heat_energy_j IS NOT NULL GROUP BY object_id, time_s "
                "ORDER BY object_id, time_s"
            ),
        )
    return recipe


def _finite_recipe_for_workspace(
    workspace: ReviewWorkspace,
    recipe: ReviewPlotRecipe,
    *,
    max_rows: int,
) -> ReviewPlotRecipe:
    """Drop optional recipe series that contain no finite recorded values."""
    return _probe_recipe_series(workspace, recipe, max_rows=max_rows)[0]


def _probe_recipe_series(
    workspace: ReviewWorkspace,
    recipe: ReviewPlotRecipe,
    *,
    max_rows: int,
) -> tuple[ReviewPlotRecipe, ReviewQueryResult | None]:
    """Return the selected series and the bounded query used for selection."""
    if len(recipe.y_columns) == 1 and not recipe.recipe_id.startswith("spacecraft_thermal_"):
        return recipe, None
    probe = workspace.query(recipe.sql, max_rows=max(int(max_rows), 1))
    usable = tuple(
        column for column in recipe.y_columns
        if any(
            (value := row.get(column)) is not None and _finite_float(value) is not None
            for row in probe.rows
        )
    )
    if usable == tuple(recipe.y_columns):
        return recipe, probe
    if not usable:
        raise ValueError(
            f"Recipe '{recipe.recipe_id}' has no finite values in its recorded thermal series."
        )
    return replace(recipe, y_columns=usable), probe


def numeric_columns(result: ReviewQueryResult) -> list[str]:
    numeric: list[str] = []
    for column in result.columns:
        saw_value = False
        for row in result.rows:
            value = row.get(column)
            if value is None:
                continue
            try:
                float(value)
            except (TypeError, ValueError):
                break
            saw_value = True
        else:
            if saw_value:
                numeric.append(column)
    return numeric


def categorical_columns(result: ReviewQueryResult) -> list[str]:
    numeric = set(numeric_columns(result))
    return [column for column in result.columns if column not in numeric]


def default_plot_spec(
    sql: str,
    result: ReviewQueryResult,
    *,
    x: str = "",
    y: str | Sequence[str] | None = None,
    artifact_id: str = "",
) -> ReviewPlotSpec:
    numeric = numeric_columns(result)
    y_columns = _coerce_y_columns(y) if y is not None else []
    if x:
        x_column = x
    elif len(numeric) >= 2:
        x_candidates = [column for column in numeric if column not in y_columns] or numeric
        x_column = "time_s" if "time_s" in x_candidates else x_candidates[0]
    else:
        x_column = result.columns[0] if result.columns else ""
    if y is None:
        y_columns = ([column for column in numeric if column != x_column] or numeric)[:1]
    return ReviewPlotSpec(
        sql=sql,
        x_column=x_column,
        y_columns=y_columns,
        title=_default_title(y_columns, x_column),
        artifact_id=artifact_id,
    )


def save_review_plot(
    workspace: ReviewWorkspace,
    spec: ReviewPlotSpec,
    *,
    path: str | Path | None = None,
    record: bool = True,
    writer: Any | None = None,
    logical_output_dir: str | Path | None = None,
) -> ReviewPlotArtifact:
    result = workspace.query(spec.sql, max_rows=max(int(spec.max_rows), 1))
    return _save_review_plot_from_result(
        workspace,
        spec,
        result=result,
        path=path,
        record=record,
        writer=writer,
        logical_output_dir=logical_output_dir,
    )


def _dry_run_from_result(spec: ReviewPlotSpec, result: ReviewQueryResult) -> dict[str, Any]:
    _validate_plot_spec(spec, result)
    return {
        "spec": _spec_to_dict(spec),
        "columns": result.columns,
        "row_count": result.row_count,
        "truncated": result.truncated,
        "numeric_columns": numeric_columns(result),
    }


def _save_review_plot_from_result(
    workspace: ReviewWorkspace,
    spec: ReviewPlotSpec,
    *,
    result: ReviewQueryResult,
    path: str | Path | None = None,
    record: bool = True,
    writer: Any | None = None,
    logical_output_dir: str | Path | None = None,
    _staging_call: bool = False,
) -> ReviewPlotArtifact:
    _validate_plot_spec(spec, result)
    spec = _replace_spec(spec, style_name=_normalize_style_alias(spec.style_name))
    artifact_id = _normalize_artifact_id(spec.artifact_id or _default_artifact_id(spec))
    extension = _normalize_extension(spec.file_format)
    active_writer = writer or _current_output_writer()
    if writer is None and active_writer is not None and not _staging_call:
        if path is None:
            raise ValueError("A protected review plot render requires an explicit logical path.")
        logical_target = Path(path)
        from sim.security.output_writes import staged_output_file

        with staged_output_file(logical_target) as staged_path:
            artifact = _save_review_plot_from_result(
                workspace,
                spec,
                result=result,
                path=staged_path,
                record=False,
                logical_output_dir=logical_target.parent,
                _staging_call=True,
            )
        artifact = replace(
            artifact,
            path=logical_target,
            relative_path=_relative_to_output(workspace, logical_target),
            logical_path=logical_target,
        )
        if record:
            record_generated_artifact(
                workspace,
                artifact,
                writer=active_writer,
                logical_output_dir=Path(active_writer.logical_root),
            )
        return artifact
    if path is None:
        if writer is not None:
            raise ValueError("A protected review plot render requires an explicit staging path.")
        figures_dir = workspace.output_dir / "review" / "figures"
        out_path = _unique_path(figures_dir / f"{artifact_id}.{extension}")
        artifact_id = _normalize_artifact_id(out_path.stem)
        spec = _replace_spec(spec, artifact_id=artifact_id)
    else:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    logical_path = _logical_artifact_path(
        out_path,
        writer=writer,
        logical_output_dir=logical_output_dir,
    )
    scenario_name = _scenario_name(workspace)
    plot_metadata = artifact_metadata(scenario_name=scenario_name, artifact_id=artifact_id)

    _ensure_matplotlib_cache_env()
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    with oel_plot_context(
        style_name=_normalize_style(spec.style_name),
        metadata=plot_metadata,
    ):
        if spec.renderer_id == "ric_rectangular_2d":
            fig = _draw_ric_rectangular_2d(plt, result, spec)
        elif spec.renderer_id == "directed_link_margin":
            fig = _draw_directed_link_margin(plt, result, spec)
        elif spec.renderer_id == "thermal_comparison":
            from sim.review.resource_comparison import draw_resource_comparison

            fig = draw_resource_comparison(plt, result, spec)
        elif spec.renderer_id == "thermal_network":
            fig = _draw_thermal_network(plt, result, spec)
        elif spec.renderer_id == "thermal_heat_flow":
            fig = _draw_thermal_heat_flow(plt, result, spec)
        elif spec.renderer_id == "thermal_surface":
            fig = _draw_thermal_surface(plt, result, spec)
        elif spec.renderer_id == "thermal_energy_balance":
            fig = _draw_thermal_energy_balance(plt, result, spec)
        elif spec.renderer_id == "thermal_temperature_activity":
            fig = _draw_thermal_temperature_activity(plt, result, spec)
        elif spec.renderer_id == "generic":
            fig, ax = plt.subplots(figsize=(9.5, 5.25))
            _draw_plot(ax, result, spec)
            ax.set_title(spec.title or _default_title(spec.y_columns, spec.x_column))
            if spec.subtitle:
                fig.suptitle(spec.subtitle, fontsize=9)
            default_x_label = spec.x_column
            default_y_label = _default_y_label(spec.y_columns)
            plot_type = _normalize_plot_type(spec.plot_type)
            if plot_type == "histogram":
                default_x_label, default_y_label = default_y_label, "Count"
            elif plot_type == "heatmap":
                default_y_label = spec.group_column
            ax.set_xlabel(spec.x_label or default_x_label)
            ax.set_ylabel(spec.y_label or default_y_label)
            ax.grid(True, alpha=0.35)
            if _needs_legend(spec):
                ax.legend(loc="best")
            layout_static_panels(fig)
            if str(spec.extra.get("recipe_id", "")).startswith("planetary_"):
                from matplotlib.ticker import MaxNLocator

                ax.yaxis.set_major_locator(MaxNLocator(nbins=7, prune="both"))
                fig.subplots_adjust(left=max(fig.subplotpars.left, 0.16))
        else:
            raise ValueError(f"Unsupported review plot renderer_id '{spec.renderer_id}'.")
        add_artifact_footer(fig, metadata=plot_metadata, artifact_id=artifact_id)
        presentation_qa = apply_plot_quality_policy(fig, policy=STRICT_AGENT_PLOT_QUALITY)
        save_oel_figure(
            fig,
            out_path,
            dpi=int(spec.dpi),
            metadata=plot_metadata,
            artifact_id=artifact_id,
            style_name=_normalize_style(spec.style_name),
            bbox_inches="tight",
        )
        plt.close(fig)

    qa = automated_plot_qa(out_path, result=result, spec=spec, presentation_qa=presentation_qa)
    artifact = ReviewPlotArtifact(
        artifact_id=artifact_id,
        path=out_path,
        relative_path=_relative_to_output(workspace, logical_path),
        row_count=result.row_count,
        truncated=result.truncated,
        spec=spec,
        qa=qa,
        logical_path=logical_path,
    )
    if record:
        record_generated_artifact(
            workspace,
            artifact,
            writer=writer,
            logical_output_dir=logical_output_dir,
        )
    return artifact


def record_generated_artifact(
    workspace: ReviewWorkspace,
    artifact: ReviewPlotArtifact,
    *,
    review_store_identity: dict[str, Any] | None = None,
    writer: Any | None = None,
    logical_output_dir: str | Path | None = None,
) -> None:
    writer = writer or _current_output_writer()
    index_path = workspace.output_dir / "review" / "generated_artifacts.json"
    index_relative: Path | None = None
    if writer is not None:
        logical_root = Path(logical_output_dir) if logical_output_dir is not None else Path(writer.logical_root)
        index_relative = _lexical_relative_path(index_path, logical_root)
        if index_relative is None:
            raise ValueError("A protected generated-artifact index must be below the logical output root.")
    else:
        index_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if writer is None and index_path.is_file():
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                existing = [dict(item) for item in list(data.get("artifacts", []) or []) if isinstance(item, dict)]
        except Exception:
            existing = []
    elif writer is not None:
        assert index_relative is not None
        try:
            # The descriptor-bound record and read keep this merge on the
            # writer-owned inode even if the visible output path is replaced.
            writer.file_record(index_relative)
            data = json.loads(writer.read_bytes(index_relative).decode("utf-8"))
            if isinstance(data, dict):
                existing = [dict(item) for item in list(data.get("artifacts", []) or []) if isinstance(item, dict)]
        except FileNotFoundError:
            existing = []
        except Exception:
            existing = []
    spec = artifact.spec
    try:
        metadata = workspace.query(
            "SELECT oel_version, review_schema_version FROM run_metadata LIMIT 1",
            max_rows=1,
        )
    except ReviewQueryError:
        version_row = {}
    else:
        version_row = metadata.rows[0] if metadata.rows else {}
    existing.append(
        {
            "artifact_id": artifact.artifact_id,
            "artifact_type": "figure",
            "path": artifact.relative_path,
            "created_utc": os.environ.get("OEL_GENERATED_UTC", "").strip()
            or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "source": str(dict(spec.extra or {}).get("source", "oel_review_plot_api") or "oel_review_plot_api"),
            "source_query": spec.sql,
            "plot_type": spec.plot_type,
            "renderer_id": spec.renderer_id,
            "style_name": _normalize_style(spec.style_name),
            "x_column": spec.x_column,
            "y_columns": list(spec.y_columns),
            "group_column": spec.group_column,
            "title": spec.title,
            "subtitle": spec.subtitle,
            "x_label": spec.x_label,
            "y_label": spec.y_label,
            "row_count": artifact.row_count,
            "max_rows": spec.max_rows,
            "truncated": artifact.truncated,
            "oel_version": str(version_row.get("oel_version") or "unknown"),
            "review_schema_version": str(
                version_row.get("review_schema_version") or "unknown"
            ),
            "query_sha256": hashlib.sha256(spec.sql.encode("utf-8")).hexdigest(),
            "review_store": review_store_identity or _review_store_identity(workspace),
            "qa": dict(artifact.qa),
            "extra": dict(spec.extra or {}),
        }
    )
    encoded = (json.dumps({"artifacts": existing}, indent=2) + "\n").encode("utf-8")
    if writer is None:
        index_path.write_bytes(encoded)
    else:
        assert index_relative is not None
        _write_protected_file(writer, index_relative, encoded)
    _refresh_output_index_generated_artifacts(workspace.output_dir, existing, writer=writer)


def _refresh_output_index_generated_artifacts(
    output_dir: Path,
    artifacts: list[dict[str, Any]],
    *,
    writer: Any | None = None,
) -> None:
    index_path = output_dir / "index.md"
    start = "<!-- OEL_REVIEW_GENERATED_ARTIFACTS_START -->"
    end = "<!-- OEL_REVIEW_GENERATED_ARTIFACTS_END -->"
    rows = [start, "## Review-Generated Artifacts", ""]
    for artifact in artifacts:
        relative = str(artifact.get("path", "") or "").strip()
        if not relative:
            continue
        artifact_id = str(artifact.get("artifact_id", "review figure") or "review figure")
        rows.append(f"- `{artifact_id}`: [`{relative}`]({relative})")
    rows.extend([end, ""])
    section = "\n".join(rows)
    if writer is None:
        if not index_path.is_file():
            return
        text = index_path.read_text(encoding="utf-8")
    else:
        logical_root = Path(writer.logical_root)
        relative = _lexical_relative_path(index_path, logical_root)
        if relative is None:
            return
        try:
            writer.file_record(relative)
            text = writer.read_bytes(relative).decode("utf-8")
        except FileNotFoundError:
            return
    if start in text and end in text:
        prefix, remainder = text.split(start, 1)
        _old, suffix = remainder.split(end, 1)
        updated = prefix.rstrip() + "\n\n" + section + suffix.lstrip("\n")
    else:
        updated = text.rstrip() + "\n\n" + section
    if writer is None:
        index_path.write_text(updated, encoding="utf-8")
        return
    logical_root = Path(writer.logical_root)
    relative = _lexical_relative_path(index_path, logical_root)
    if relative is None:
        return
    _write_protected_file(writer, relative, updated.encode("utf-8"), update=True)


def _review_store_identity(workspace: ReviewWorkspace) -> dict[str, Any]:
    return workspace.evidence_identity()


def automated_plot_qa(
    path: Path,
    *,
    result: ReviewQueryResult,
    spec: ReviewPlotSpec,
    presentation_qa: PlotQualityReport | None = None,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    exists = path.is_file()
    size_bytes = int(path.stat().st_size) if exists else 0
    checks.append({"check_id": "artifact_exists", "passed": exists, "value": exists})
    checks.append({"check_id": "artifact_nonempty", "passed": size_bytes >= 1000, "value": size_bytes})
    checks.append({"check_id": "query_has_rows", "passed": result.row_count > 0, "value": result.row_count})
    checks.append({"check_id": "query_not_truncated", "passed": not result.truncated, "value": result.truncated})

    if exists and path.suffix.lower() == ".png":
        try:
            from PIL import Image, ImageStat

            with Image.open(path) as image:
                width, height = image.size
                grayscale = image.convert("L")
                variation = float(ImageStat.Stat(grayscale).stddev[0])
            checks.append(
                {
                    "check_id": "image_dimensions",
                    "passed": width >= 600 and height >= 300,
                    "value": {"width": width, "height": height},
                }
            )
            checks.append({"check_id": "image_not_blank", "passed": variation >= 2.0, "value": variation})
        except Exception as exc:
            checks.append(
                {
                    "check_id": "image_decode",
                    "passed": False,
                    "value": type(exc).__name__,
                }
            )

    presentation = presentation_qa.to_dict() if presentation_qa is not None else {}
    if presentation:
        presentation_passed = presentation.get("automated_status") == "passed"
        checks.append(
            {
                "check_id": "presentation_quality",
                "passed": presentation_passed,
                "value": {
                    "policy_id": presentation.get("policy_id"),
                    "policy_version": presentation.get("policy_version"),
                    "failed_checks": list(presentation.get("failed_checks", []) or []),
                    "repairs": list(presentation.get("repairs", []) or []),
                },
            }
        )
    failed = [str(check["check_id"]) for check in checks if not bool(check["passed"])]
    if presentation.get("automated_status") == "failed":
        failed.extend(str(item) for item in list(presentation.get("failed_checks", []) or []))
    failed = list(dict.fromkeys(failed))
    return {
        "automated_status": "passed" if not failed else "failed",
        "checks": checks,
        "failed_checks": failed,
        "visual_qa_status": "pending_agent_review",
        "visual_review_required": True,
        "non_claim": "Automated checks do not replace agent visual inspection.",
        "renderer_id": spec.renderer_id,
        "presentation_quality": presentation,
    }


def _draw_ric_rectangular_2d(plt: Any, result: ReviewQueryResult, spec: ReviewPlotSpec) -> Any:
    required = {"r_radial_km", "i_intrack_km", "c_crosstrack_km"}
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(
            "The rectangular-RIC renderer requires query columns: " + ", ".join(sorted(required))
        )
    group_column = spec.group_column if spec.group_column in result.columns else ""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in result.rows:
        group = str(row.get(group_column) or "relative trajectory") if group_column else "relative trajectory"
        if group_column == "pair_id":
            group = _relative_pair_label(row, group)
        grouped.setdefault(group, []).append(row)

    planes = (
        ("i_intrack_km", "r_radial_km", "I-R Projection", "In-track, I (km)", "Radial, R (km)"),
        ("i_intrack_km", "c_crosstrack_km", "I-C Projection", "In-track, I (km)", "Cross-track, C (km)"),
        ("c_crosstrack_km", "r_radial_km", "C-R Projection", "Cross-track, C (km)", "Radial, R (km)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    palette = ("#38BDF8", "#F97316", "#A78BFA", "#22C55E", "#EAB308", "#EC4899")
    for axis, (x_column, y_column, title, x_label, y_label) in zip(axes, planes, strict=True):
        for index, (group, rows) in enumerate(sorted(grouped.items())):
            points = [
                (_finite_float(row.get(x_column)), _finite_float(row.get(y_column)))
                for row in rows
            ]
            finite_points = [point for point in points if point[0] is not None and point[1] is not None]
            if not finite_points:
                continue
            x_values = [point[0] if None not in point else np.nan for point in points]
            y_values = [point[1] if None not in point else np.nan for point in points]
            color = palette[index % len(palette)]
            axis.plot(x_values, y_values, linewidth=1.8, color=color, label=group, zorder=3)
            axis.scatter(
                [finite_points[0][0]],
                [finite_points[0][1]],
                marker="o",
                s=44,
                color="#22C55E",
                edgecolors="#0F172A",
                linewidths=0.7,
                label="start" if index == 0 else "_nolegend_",
                zorder=6,
            )
            axis.scatter(
                [finite_points[-1][0]],
                [finite_points[-1][1]],
                marker="X",
                s=56,
                color="#F97316",
                edgecolors="#0F172A",
                linewidths=0.7,
                label="end" if index == 0 else "_nolegend_",
                zorder=7,
            )
        axis.scatter(
            [0.0],
            [0.0],
            marker="*",
            s=95,
            color="#F8FAFC",
            edgecolors="#111827",
            linewidths=0.8,
            label="chief origin",
            zorder=8,
        )
        axis.axhline(0.0, color="#94A3B8", linewidth=0.8, alpha=0.5, zorder=1)
        axis.axvline(0.0, color="#94A3B8", linewidth=0.8, alpha=0.5, zorder=1)
        axis.set_title(title)
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.set_aspect("equal", adjustable="datalim")
        axis.margins(0.08)
        axis.grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    legend = panel_legend(fig, handles, labels, max_columns=5, frameon=False)
    fig.suptitle(spec.title or "Relative Trajectory in Rectangular RIC")
    subtitle = fig.text(0.5, 1, spec.subtitle, ha="center", va="top", fontsize=9) if spec.subtitle else None
    layout_static_panels(fig, subtitle=subtitle, legend=legend)
    return fig


def _draw_directed_link_margin(plt: Any, result: ReviewQueryResult, spec: ReviewPlotSpec) -> Any:
    required = {"analysis_id", "time_s", "margin_db", "available"}
    missing = sorted(required - set(result.columns))
    if missing:
        raise ValueError(
            "The directed-link margin renderer requires query columns: "
            + ", ".join(sorted(required))
        )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in result.rows:
        grouped.setdefault(str(row.get("analysis_id") or "directed link"), []).append(row)
    fig, ax = plt.subplots(figsize=(9.5, 5.25))
    palette = ("#38BDF8", "#F97316", "#A78BFA", "#22C55E", "#EAB308", "#EC4899")
    for index, (group, rows) in enumerate(sorted(grouped.items())):
        points = [
            (_finite_float(row.get("time_s")), _finite_float(row.get("margin_db")), bool(row["available"]))
            for row in rows
        ]
        if not any(point[0] is not None and point[1] is not None for point in points):
            continue
        # Keep incomplete evidence as a gap instead of handing ``None`` to
        # NumPy.  The plot validator intentionally permits sparse finite
        # histories, and Matplotlib can represent those gaps with NaNs while
        # preserving the recorded sample ordering.
        x_values = np.asarray(
            [np.nan if point[0] is None else point[0] for point in points], dtype=float
        )
        y_values = np.asarray(
            [np.nan if point[1] is None else point[1] for point in points], dtype=float
        )
        available = np.asarray([point[2] and point[0] is not None and point[1] is not None for point in points], dtype=bool)
        color = palette[index % len(palette)]
        ax.plot(x_values, y_values, color=color, linewidth=1.8, label=group, zorder=3)
        ax.fill_between(
            x_values,
            y_values,
            0.0,
            where=available,
            color=color,
            alpha=0.16,
            interpolate=False,
            label="RF-qualified samples" if index == 0 else "_nolegend_",
            zorder=2,
        )
    ax.axhline(0.0, color="#F59E0B", linewidth=1.2, linestyle="--", label="Closure threshold")
    ax.set_title(spec.title or "Directed-link margin")
    if spec.subtitle:
        fig.suptitle(spec.subtitle, fontsize=9)
    ax.set_xlabel(spec.x_label or "Analysis time (s)")
    ax.set_ylabel(spec.y_label or "Margin (dB)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    layout_static_panels(fig)
    return fig


def _draw_thermal_network(plt: Any, result: ReviewQueryResult, spec: ReviewPlotSpec) -> Any:
    from sim.review.thermal_plots import draw_thermal_network

    return draw_thermal_network(plt, result, spec)


def _draw_thermal_heat_flow(plt: Any, result: ReviewQueryResult, spec: ReviewPlotSpec) -> Any:
    from sim.review.thermal_plots import draw_thermal_heat_flow

    return draw_thermal_heat_flow(plt, result, spec)


def _draw_thermal_surface(plt: Any, result: ReviewQueryResult, spec: ReviewPlotSpec) -> Any:
    from sim.review.thermal_plots import draw_thermal_surface

    return draw_thermal_surface(plt, result, spec)


def _draw_thermal_energy_balance(plt: Any, result: ReviewQueryResult, spec: ReviewPlotSpec) -> Any:
    from sim.review.thermal_plots import draw_thermal_energy_balance

    return draw_thermal_energy_balance(plt, result, spec)


def _draw_thermal_temperature_activity(plt: Any, result: ReviewQueryResult, spec: ReviewPlotSpec) -> Any:
    from sim.review.thermal_plots import draw_thermal_temperature_activity

    return draw_thermal_temperature_activity(plt, result, spec)


def _draw_plot(ax: Any, result: ReviewQueryResult, spec: ReviewPlotSpec) -> None:
    plot_type = _normalize_plot_type(spec.plot_type)
    rows = result.rows
    if plot_type == "heatmap":
        _draw_heatmap(ax, rows, spec)
        return
    groups = _grouped_plot_rows(rows, spec.group_column)
    if plot_type == "bar":
        _draw_bar(ax, rows, spec, groups)
        return
    if plot_type == "histogram":
        _draw_histogram(ax, spec, groups)
        return
    for group, group_rows in groups.items():
        for y_column in spec.y_columns:
            label = _plot_series_label(spec, group, y_column)
            _draw_series(ax, group_rows, spec.x_column, y_column, plot_type, label=label)


def _relative_pair_label(row: dict[str, Any], label: str) -> str:
    # For ordinary IDs the single separator already identifies the pair.
    # Quote both IDs when either contains a colon so their boundary is unambiguous.
    if label.count(":") > 1 and "deputy_id" in row and "chief_id" in row:
        deputy, chief = row["deputy_id"], row["chief_id"]
        if label == f"{deputy}:{chief}":
            return f"{deputy!r}:{chief!r}"
    return label


def _grouped_plot_rows(
    rows: list[dict[str, Any]], group_column: str,
) -> dict[str | None, list[dict[str, Any]]]:
    if not group_column:
        return {None: rows}
    groups: dict[str | None, list[dict[str, Any]]] = {}
    for row in rows:
        value = row.get(group_column)
        group = "n/a" if value is None or value == "" else str(value)
        if group_column == "pair_id":
            group = _relative_pair_label(row, group)
        groups.setdefault(group, []).append(row)
    return groups


def _plot_series_label(spec: ReviewPlotSpec, group: str | None, column: str) -> str:
    if len(spec.y_columns) == 1:
        return group or ""
    return f"{group}:{column}" if group is not None else column


def _draw_series(
    ax: Any,
    rows: list[dict[str, Any]],
    x_column: str,
    y_column: str,
    plot_type: str,
    *,
    label: str = "",
) -> None:
    x_values = []
    y_values = []
    append_x = x_values.append
    append_y = y_values.append
    scatter = plot_type == "scatter"
    last_x = None
    has_x = False
    for row in rows:
        x_value = row.get(x_column)
        y_value = _finite_float(row.get(y_column))
        if not _is_plottable_x(x_value):
            if not scatter and has_x:
                append_x(last_x)
                append_y(np.nan)
            continue
        if y_value is None:
            if not scatter:
                append_x(x_value)
                append_y(np.nan)
                last_x = x_value
                has_x = True
            continue
        append_x(x_value)
        append_y(y_value)
        last_x = x_value
        has_x = True
    if scatter:
        ax.scatter(x_values, y_values, s=20, label=label or None)
    else:
        ax.plot(x_values, y_values, marker="o", markersize=3, label=label or None)


def _draw_bar(
    ax: Any,
    rows: list[dict[str, Any]],
    spec: ReviewPlotSpec,
    groups: dict[str | None, list[dict[str, Any]]],
) -> None:
    labels = [str(row.get(spec.x_column)) for row in rows]
    if spec.group_column:
        labels = _ordered_unique(labels)
    category_indices = {label: index for index, label in enumerate(labels)}
    centers = np.arange(len(labels), dtype=float)
    width = 0.8 / (len(groups) * len(spec.y_columns))
    for group_index, (group, group_rows) in enumerate(groups.items()):
        group_centers = centers if group is None else np.asarray([
            category_indices[str(row.get(spec.x_column))] for row in group_rows
        ], dtype=float)
        for column_index, y_column in enumerate(spec.y_columns):
            values = [_finite_float(row.get(y_column)) for row in group_rows]
            heights = [np.nan if value is None else value for value in values]
            series_index = group_index * len(spec.y_columns) + column_index
            offsets = group_centers - 0.4 + width * (series_index + 0.5)
            ax.bar(offsets, heights, width=width, label=_plot_series_label(spec, group, y_column) or None)
    ax.set_xticks(centers, labels)
    # Bars use numeric centers to support grouped series, but the axis remains
    # categorical.  Keep the presentation formatter from replacing labels
    # with the internal center indices.
    ax._oel_categorical_x = True
    if len(labels) > 8:
        ax.tick_params(axis="x", labelrotation=35)


def _draw_histogram(
    ax: Any, spec: ReviewPlotSpec, groups: dict[str | None, list[dict[str, Any]]],
) -> None:
    series = [
        (_plot_series_label(spec, group, y_column), [
            value for row in rows if (value := _finite_float(row.get(y_column))) is not None
        ])
        for group, rows in groups.items()
        for y_column in spec.y_columns
    ]
    if spec.group_column:
        # One Matplotlib histogram call computes shared bins and puts each
        # series side by side, including when counts are identical.
        labels, values = zip(*series)
        ax.hist(values, bins="auto", alpha=0.72, label=labels)
    else:
        for label, values in series:
            ax.hist(values, bins="auto", alpha=0.72, label=label or None)


def _draw_heatmap(ax: Any, rows: list[dict[str, Any]], spec: ReviewPlotSpec) -> None:
    x_column = spec.x_column
    y_column = spec.group_column
    value_column = spec.y_columns[0]
    x_labels = _ordered_unique(
        str(row.get(x_column)) for row in rows if _is_plottable_x(row.get(x_column))
    )
    y_labels = _ordered_unique(
        str(row.get(y_column)) for row in rows if _is_plottable_x(row.get(y_column))
    )
    x_index = {value: idx for idx, value in enumerate(x_labels)}
    y_index = {value: idx for idx, value in enumerate(y_labels)}
    matrix = np.full((len(y_labels), len(x_labels)), np.nan)
    for row in rows:
        x_value = row.get(x_column)
        y_value = row.get(y_column)
        z_value = row.get(value_column)
        if not _is_plottable_x(x_value) or not _is_plottable_x(y_value) or z_value is None:
            continue
        finite_z = _finite_float(z_value)
        if finite_z is None:
            continue
        matrix[y_index[str(y_value)], x_index[str(x_value)]] = finite_z
    image = ax.imshow(matrix, aspect="auto")
    x_ticks = np.linspace(0, len(x_labels) - 1, min(len(x_labels), _MAX_HEATMAP_TICK_LABELS), dtype=int)
    y_ticks = np.linspace(0, len(y_labels) - 1, min(len(y_labels), _MAX_HEATMAP_TICK_LABELS), dtype=int)
    ax.set_xticks(x_ticks, [x_labels[index] for index in x_ticks])
    ax.set_yticks(y_ticks, [y_labels[index] for index in y_ticks])
    # ``imshow`` uses numeric pixel centers while both displayed axes are
    # categorical review dimensions.
    ax._oel_categorical_x = True
    ax._oel_categorical_y = True
    if len(x_labels) > 6:
        ax.tick_params(axis="x", labelrotation=35)
    ax.figure.colorbar(image, ax=ax, label=value_column)


def _validate_plot_spec(spec: ReviewPlotSpec, result: ReviewQueryResult) -> None:
    if result.row_count <= 0:
        raise ValueError("The review query returned no rows to plot.")
    if int(spec.max_rows) <= 0:
        raise ValueError("max_rows must be a positive integer.")
    if int(spec.dpi) <= 0:
        raise ValueError("dpi must be a positive integer.")
    plot_type = _normalize_plot_type(spec.plot_type)
    columns = set(result.columns)
    if spec.renderer_id in {
        "thermal_network", "thermal_surface", "thermal_temperature_activity",
        "thermal_heat_flow", "thermal_energy_balance",
    }:
        if "object_id" in columns and len({row.get("object_id") for row in result.rows}) > 1:
            raise ValueError("Select one object in the thermal query or review slice, or use the comparison recipe.")
        if result.truncated and spec.renderer_id in {"thermal_surface", "thermal_network"}:
            raise ValueError("Thermal diagram data is truncated. Increase max_rows or select a smaller review slice.")
    if spec.x_column not in columns:
        if plot_type != "histogram" or spec.x_column:
            raise ValueError(
                f"x_column '{spec.x_column}' is not in the query result. "
                f"Available columns: {', '.join(result.columns) or '(none)'}."
            )
    if not spec.y_columns:
        raise ValueError("At least one y_column is required.")
    if plot_type == "heatmap" and len(spec.y_columns) != 1:
        raise ValueError("Heatmap plots require exactly one y_column as the color value.")
    for column in spec.y_columns:
        if column not in columns:
            raise ValueError(
                f"y_column '{column}' is not in the query result. "
                f"Available columns: {', '.join(result.columns) or '(none)'}."
            )
    if spec.group_column and spec.group_column not in columns:
        raise ValueError(
            f"group_column '{spec.group_column}' is not in the query result. "
            f"Available columns: {', '.join(result.columns) or '(none)'}."
        )
    numeric = set(numeric_columns(result))
    for column in spec.y_columns:
        if column not in numeric:
            raise ValueError(
                f"y_column '{column}' must contain numeric values. "
                f"Numeric columns: {', '.join(numeric_columns(result)) or '(none)'}."
            )
        if not any(_finite_float(row.get(column)) is not None for row in result.rows):
            raise ValueError(f"y_column '{column}' must contain at least one finite numeric value.")
    if plot_type == "bar" and spec.group_column:
        for group_rows in _grouped_plot_rows(result.rows, spec.group_column).values():
            categories = [str(row.get(spec.x_column)) for row in group_rows]
            if len(categories) != len(set(categories)):
                raise ValueError("Grouped bar plots require one row per x category and group. Aggregate duplicate rows in the query.")
    if plot_type == "heatmap" and not spec.group_column:
        raise ValueError("Heatmap plots require a group_column for the y-axis category.")
    if plot_type == "heatmap":
        x_values = {
            str(row.get(spec.x_column))
            for row in result.rows
            if _is_plottable_x(row.get(spec.x_column))
        }
        y_values = {
            str(row.get(spec.group_column))
            for row in result.rows
            if _is_plottable_x(row.get(spec.group_column))
        }
        finite_cells: set[tuple[str, str]] = set()
        for row in result.rows:
            x_value = row.get(spec.x_column)
            y_value = row.get(spec.group_column)
            if (
                not _is_plottable_x(x_value)
                or not _is_plottable_x(y_value)
                or _finite_float(row.get(spec.y_columns[0])) is None
            ):
                continue
            cell = (str(x_value), str(y_value))
            if cell in finite_cells:
                raise ValueError(
                    "Heatmap plots require at most one finite value per x and y category. "
                    "Aggregate duplicate cells in the query."
                )
            finite_cells.add(cell)
        if not x_values or not y_values or not finite_cells:
            raise ValueError(
                "Heatmap plots require at least one non-null x category, y category, "
                "and finite value."
            )
        if len(x_values) * len(y_values) > _MAX_HEATMAP_CELLS:
            raise ValueError(
                f"Heatmap grid has {len(x_values)} x categories and {len(y_values)} y categories. "
                f"Filter or bin categories in the query to stay within {_MAX_HEATMAP_CELLS:,} cells."
            )
    elif plot_type != "histogram":
        for y_column in spec.y_columns:
            if not any(
                _is_plottable_x(row.get(spec.x_column))
                and _finite_float(row.get(y_column)) is not None
                for row in result.rows
            ):
                raise ValueError(
                    f"y_column '{y_column}' has no finite value paired with a plottable x value."
                )
    if spec.renderer_id == "ric_rectangular_2d":
        required = {"r_radial_km", "i_intrack_km", "c_crosstrack_km"}
        missing = sorted(required - columns)
        if missing:
            raise ValueError(
                "The rectangular-RIC renderer requires query columns: " + ", ".join(sorted(required))
            )
        nonnumeric = sorted(required - numeric)
        if nonnumeric:
            raise ValueError("Rectangular-RIC columns must contain numeric values: " + ", ".join(nonnumeric))
    elif spec.renderer_id == "directed_link_margin":
        required = {"analysis_id", "time_s", "margin_db", "available"}
        missing = sorted(required - columns)
        if missing:
            raise ValueError(
                "The directed-link margin renderer requires query columns: "
                + ", ".join(sorted(required))
            )
        nonnumeric = sorted({"time_s", "margin_db", "available"} - numeric)
        if nonnumeric:
            raise ValueError(
                "Directed-link margin numeric columns must contain numeric values: "
                + ", ".join(nonnumeric)
            )
    elif spec.renderer_id == "thermal_network":
        required = {"node_id", "temperature_k"}
        missing = sorted(required - columns)
        if missing:
            raise ValueError(
                "The thermal-network renderer requires query columns: "
                + ", ".join(missing)
            )
        if "temperature_k" not in numeric:
            raise ValueError("Thermal-network temperatures must contain numeric values.")
    elif spec.renderer_id == "thermal_heat_flow":
        if "time_s" not in columns:
            raise ValueError("The thermal-heat renderer requires a time_s column.")
        if not any(column in numeric for column in spec.y_columns):
            raise ValueError("The thermal-heat renderer requires a finite numeric rate or energy term.")
    elif spec.renderer_id == "thermal_surface":
        required = {"face_id", "area_m2", "applied_flux_w_m2"}
        missing = sorted(required - columns)
        if missing:
            raise ValueError(
                "The thermal-surface renderer requires query columns: "
                + ", ".join(missing)
            )
        nonnumeric = sorted({"area_m2", "applied_flux_w_m2"} - numeric)
        if nonnumeric:
            raise ValueError(
                "Thermal-surface numeric columns must contain numeric values: "
                + ", ".join(nonnumeric)
            )
    elif spec.renderer_id == "thermal_energy_balance":
        if "time_s" not in columns:
            raise ValueError("The thermal-energy renderer requires a time_s column.")
        if not any(column in numeric for column in spec.y_columns):
            raise ValueError("The thermal-energy renderer requires a finite numeric power term.")
    elif spec.renderer_id == "thermal_temperature_activity":
        required = {"time_s", "node_id", "temperature_k"}
        missing = sorted(required - columns)
        if missing:
            raise ValueError(
                "The thermal-temperature renderer requires query columns: "
                + ", ".join(missing)
            )
        if "temperature_k" not in numeric:
            raise ValueError("Thermal-temperature values must contain numeric values.")
    elif spec.renderer_id == "thermal_comparison":
        from sim.review.resource_comparison import FIELDS

        if not {"object_id", "time_s"} <= columns or not set(spec.y_columns) <= set(FIELDS):
            raise ValueError("Comparison needs elapsed time and supported resource quantities.")
    elif spec.renderer_id != "generic":
        raise ValueError(f"Unsupported review plot renderer_id '{spec.renderer_id}'.")
    _normalize_style(spec.style_name)
    _normalize_extension(spec.file_format)


def _scenario_name(workspace: ReviewWorkspace) -> str:
    for table in ("run_metadata", "workflow_metadata"):
        try:
            result = workspace.query(f"SELECT scenario_name FROM {table}", max_rows=1)
        except Exception:
            continue
        if result.rows:
            return str(result.rows[0].get("scenario_name") or "")
    return ""


def _default_title(y_columns: list[str], x_column: str) -> str:
    if not y_columns:
        return "Review Plot"
    if len(y_columns) == 1:
        return f"{y_columns[0]} vs {x_column}"
    return f"{', '.join(y_columns[:3])} vs {x_column}"


def _default_y_label(y_columns: list[str]) -> str:
    if len(y_columns) == 1:
        return y_columns[0]
    return "value"


def _default_artifact_id(spec: ReviewPlotSpec) -> str:
    return f"evidence_{spec.plot_type}_{spec.y_columns[0] if spec.y_columns else 'plot'}"


def _coerce_y_columns(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        out = [value]
    else:
        out = [str(item) for item in value]
    return [item.strip() for item in out if item and item.strip()]


def _replace_spec(spec: ReviewPlotSpec, **kwargs: Any) -> ReviewPlotSpec:
    return replace(spec, **{key: value for key, value in kwargs.items() if value is not None})


def _spec_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    mapping = {
        "group": "group_column",
        "style": "style_name",
        "title": "title",
        "subtitle": "subtitle",
        "x_label": "x_label",
        "y_label": "y_label",
        "file_format": "file_format",
        "dpi": "dpi",
        "max_rows": "max_rows",
        "renderer_id": "renderer_id",
    }
    out: dict[str, Any] = {}
    if "extra" in kwargs:
        out["extra"] = {"source": "oel_review_plot_api", **dict(kwargs["extra"] or {})}
    for source, target in mapping.items():
        if source not in kwargs:
            continue
        value = kwargs[source]
        if target == "style_name":
            value = _normalize_style_alias(str(value))
        out[target] = value
    return out


def _resolve_output_path(workspace: ReviewWorkspace, output: str | Path | None) -> Path | None:
    if output is None or str(output).strip() == "":
        return None
    path = Path(output)
    if path.is_absolute():
        return path
    return workspace.output_dir / path


def _spec_to_dict(spec: ReviewPlotSpec) -> dict[str, Any]:
    return {
        "sql": spec.sql,
        "x_column": spec.x_column,
        "y_columns": list(spec.y_columns),
        "plot_type": spec.plot_type,
        "group_column": spec.group_column,
        "style_name": spec.style_name,
        "title": spec.title,
        "subtitle": spec.subtitle,
        "x_label": spec.x_label,
        "y_label": spec.y_label,
        "artifact_id": spec.artifact_id,
        "file_format": spec.file_format,
        "dpi": spec.dpi,
        "max_rows": spec.max_rows,
        "renderer_id": spec.renderer_id,
        "extra": dict(spec.extra or {}),
    }


def _quote_identifier(value: str) -> str:
    return '"' + str(value).replace('"', '""') + '"'


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


def _is_plottable_x(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        return _finite_float(value) is not None
    return True


def _ordered_unique(values: Sequence[str] | Any) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value)
        if text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _normalize_artifact_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip()).strip("._-")
    return cleaned[:80] or f"evidence_plot_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def _normalize_plot_type(value: str) -> str:
    plot_type = str(value or "line").strip().lower()
    if plot_type not in PLOT_TYPES:
        raise ValueError(f"Unsupported plot type '{value}'. Valid plot types: {', '.join(PLOT_TYPES)}.")
    return plot_type


def _normalize_style(value: str) -> str:
    style = str(value or "oel_dark").strip().lower()
    if style not in STYLE_NAMES:
        raise ValueError(f"Unsupported style '{value}'. Valid styles: {', '.join(STYLE_NAMES)}.")
    return style


def _normalize_style_alias(value: str) -> str:
    style = str(value or "oel_dark").strip().lower()
    if style == "dark":
        return "oel_dark"
    if style == "light":
        return "oel_light"
    return style


def _normalize_extension(value: str) -> str:
    extension = str(value or "png").strip().lower().lstrip(".")
    if extension not in {"png", "svg", "pdf"}:
        raise ValueError("Review plot exports support png, svg, or pdf.")
    return extension


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(2, 1000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise ValueError(f"Could not find an available artifact filename for {path.name}.")


def _relative_to_output(workspace: ReviewWorkspace, path: Path) -> str:
    try:
        return path.relative_to(workspace.output_dir).as_posix()
    except ValueError:
        return str(path)


def _logical_artifact_path(
    path: Path,
    *,
    writer: Any | None,
    logical_output_dir: str | Path | None,
) -> Path:
    """Resolve a physical staging path to its persisted logical path."""

    if writer is None:
        if logical_output_dir is None:
            return Path(path)
        return Path(logical_output_dir) / Path(path).name
    relative = _lexical_relative_path(path, Path(writer.path))
    if relative is None:
        raise ValueError("The review artifact path must be below the protected writer root.")
    logical_root = Path(logical_output_dir) if logical_output_dir is not None else Path(writer.logical_root)
    return logical_root / relative


def _current_output_writer() -> Any | None:
    try:
        from sim.security.output_writes import current_output_writer
    except ImportError:
        return None
    return current_output_writer()


def _absolute_lexical(path: str | Path) -> Path:
    """Normalize a path without following symlinks."""

    return Path(os.path.abspath(os.fspath(Path(path).expanduser())))


def _lexical_relative_path(path: str | Path, root: str | Path) -> Path | None:
    candidate = _absolute_lexical(path)
    base = _absolute_lexical(root)
    try:
        return candidate.relative_to(base)
    except ValueError:
        return None


def _write_protected_file(
    writer: Any,
    relative: Path,
    payload: bytes,
    *,
    update: bool = False,
) -> Path:
    """Write an index through the descriptor-bound writer."""

    if update:
        return writer.update_existing_bytes(relative, payload)
    try:
        return writer.write_bytes(relative, payload)
    except FileExistsError:
        return writer.update_existing_bytes(relative, payload)


def _needs_legend(spec: ReviewPlotSpec) -> bool:
    return _normalize_plot_type(spec.plot_type) != "heatmap" and (
        bool(spec.group_column) or len(spec.y_columns) > 1
    )


def _ensure_matplotlib_cache_env() -> None:
    status = configure_headless_runtime(force=True)
    if not status.ok:
        raise RuntimeError("Could not prepare headless plotting caches: " + "; ".join(status.errors))
