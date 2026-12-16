"""Frame-preserving plots of portable OD review packets."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from sim.review.od import _digest, _frame, describe, verify


def series(packet):
    """Reconstruct each plotted value from its retained, typed source."""
    data = verify(packet)
    points = []
    for sample in data["samples"]:
        est = sample["estimate"]
        ref = sample["reference_position_km"]
        sigma = math.sqrt(math.fsum(est["covariance"][i][i] for i in range(3)))
        row = {"time_s": est["frame"]["elapsed_s"], "RSS sigma": sigma * 1000}
        if ref is not None:
            row["Position error"] = math.dist(est["state"][:3], ref) * 1000
        points.append(row)
    tables = {"position": dict(rows=points, x="time_s", y=["RSS sigma"], unit="m")}
    if any("Position error" in r for r in points):
        tables["position"]["y"].append("Position error")
    groups = defaultdict(list)
    for row in data["observations"]:
        groups[row["component"], row["unit"], row["normalization"]].append(
            {
                "time_s": row["time_s"],
                "residual": row["residual"],
                "normalized": row["normalized"],
                "series": " · ".join([row["station"], row["pass_id"], row["decision"]]),
                "measurement_id": row["measurement_id"],
            }
        )
    for i, ((component, unit, normalization), rows) in enumerate(sorted(groups.items())):
        for kind in ("residual", "normalized"):
            tables[f"{kind}-{i}"] = dict(
                rows=rows,
                x="time_s",
                y=[kind],
                component=component,
                unit=unit if kind == "residual" else normalization,
                group="series",
            )
    for k, name, x, y in (
        ("intervals", "mission_timeline", "time_s", "phase"),
        ("schedules", "pareto_frontier", "cost_s", "error_m"),
        ("margins", "requirement_margins", "case", "margin"),
    ):
        if data[k]:
            rows = data[k]
            if k == "intervals":
                rows = [dict(r, label=f"{r['phase']} · {r['status']}") for r in rows]
            tables[name] = dict(rows=rows, x=x, y=[y])
    return tables


def _review(path, table, title):
    import matplotlib.pyplot as plt

    from sim.plotting.quality import apply_plot_quality_policy
    from sim.plotting.style import artifact_metadata, oel_plot_context, save_oel_figure
    from sim.review.plotting import ReviewPlotSpec, ReviewQueryResult, _draw_plot, _validate_plot_spec

    rows = table["rows"]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    result = ReviewQueryResult(columns, rows, len(rows))
    spec = ReviewPlotSpec("", table["x"], table["y"], plot_type="scatter", group_column=table.get("group", ""))
    _validate_plot_spec(spec, result)
    meta = artifact_metadata(scenario_name="OD review", artifact_id=path.stem)
    with oel_plot_context(style_name="oel_dark", metadata=meta):
        fig, ax = plt.subplots(figsize=(9.6, 5.6), constrained_layout=True)
        try:
            _draw_plot(ax, result, spec)
            ax.set(xlabel="Elapsed time (s)", ylabel=table["unit"].replace("_", " "), title=title)
            if spec.group_column or len(spec.y_columns) > 1:
                ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
            fig.get_layout_engine().set(rect=(0, 0.065, 1, 0.935))
            quality = apply_plot_quality_policy(fig)
            save_oel_figure(fig, path, dpi=130, metadata=meta, artifact_id=path.stem, style_name="oel_dark")
            return quality.to_dict()
        finally:
            plt.close(fig)


def render(packet, output_dir):
    from sim.plotting.confidence import PLOT_KINDS, render_confidence_plot

    data = verify(packet)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    frame = _frame(data["samples"][0]["estimate"])
    context = {key: data[key] for key in ("solution", "direction", "reference", "uncertainty", "object_id")}
    manifest = dict(packet_sha256=packet["sha256"], frame=frame, **context, figures={})
    for kind, table in series(packet).items():
        path = root / f"{kind}.png"
        if kind in PLOT_KINDS:
            payload = dict(rows=table["rows"], source_sha256=packet["sha256"])
            options = {}
            if kind == "requirement_margins":
                options["title"] = table["rows"][0]["requirement"]
            result = render_confidence_plot(kind, payload, path, x=table["x"], y=table["y"][0], **options)
            quality = result["quality"]
        else:
            title = "Position uncertainty" if kind == "position" else f"{table['component']} · {table['y'][0]}"
            quality = _review(path, table, f"{title}  |  {data['solution']} · {frame['origin']} · {frame['axes']}")
        manifest["figures"][path.name] = dict(
            **table,
            table_sha256=_digest(table),
            quality=quality,
            png_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    (root / "figures.json").write_text(json.dumps(manifest, allow_nan=False, indent=2) + "\n", encoding="utf8")
    (root / "summary.md").write_text(describe(packet), encoding="utf8")
    return manifest


def verify_figures(packet, output_dir):
    """Rebuild plot tables from the verified packet and compare the saved files."""
    from sim.review.od import _unique

    root = Path(output_dir)
    data = verify(packet)
    manifest = json.loads((root / "figures.json").read_text(encoding="utf8"), object_pairs_hook=_unique)
    if manifest["packet_sha256"] != packet["sha256"] or manifest["frame"] != _frame(data["samples"][0]["estimate"]):
        raise ValueError("Figure source or frame changed")
    for key in ("solution", "direction", "reference", "uncertainty", "object_id"):
        if manifest[key] != data[key]:
            raise ValueError("Figure context changed")
    expected = series(packet)
    if set(manifest["figures"]) != {f"{kind}.png" for kind in expected}:
        raise ValueError("Incomplete figure set")
    for kind, table in expected.items():
        path = root / f"{kind}.png"
        record = manifest["figures"][path.name]
        if _digest(table) != record["table_sha256"] or _digest({k: record[k] for k in table}) != _digest(table):
            raise ValueError("Figure data changed")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["png_sha256"]:
            raise ValueError("Figure image changed")
    return len(expected)
