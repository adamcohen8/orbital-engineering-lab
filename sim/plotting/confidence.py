"""Evidence-bound plots for engineering-confidence study records.

The renderer consumes retained JSON-like records only.  It never imports a
simulation owner or invokes a solver.  Each output has a sidecar manifest
containing the input and selection digests, so a figure remains reviewable
after the source study is moved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sim.plotting.quality import apply_plot_quality_policy
from sim.plotting.style import artifact_metadata, oel_plot_context, save_oel_figure

PLOT_SCHEMA = "oel.confidence.plot.v1"
PLOT_KINDS = (
    "feasibility_map",
    "requirement_margins",
    "failure_overlap",
    "reliability_bound",
    "numerical_convergence",
    "pareto_frontier",
    "mission_timeline",
)


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Plot data must contain finite JSON values.") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _rows(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, Mapping):
        value = data.get("rows", data.get("records", data.get("cases", [])))
    else:
        value = data
    if not isinstance(value, list) or not all(isinstance(row, Mapping) for row in value):
        raise ValueError("Confidence plot data must contain a list of mapping rows.")
    return [dict(row) for row in value]


def _path_value(row: Mapping[str, Any], name: str) -> Any:
    """Read a simple dotted path so a report can be plotted without reshaping it."""
    current: Any = row
    for token in str(name).split("."):
        if isinstance(current, Mapping) and token in current:
            current = current[token]
        elif isinstance(current, list) and token.isdigit() and int(token) < len(current):
            current = current[int(token)]
        else:
            return None
    return current


def _value(row: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        value = _path_value(row, name)
        if value is not None:
            return value
    return default


def _number(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected a finite number for {name}.") from exc
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite number for {name}.")
    return result


def _label(value: Any, fallback: str) -> str:
    return fallback if value is None else str(value)


def _flatten_requirements(data: Any) -> list[dict[str, Any]]:
    rows = _rows(data)
    flattened: list[dict[str, Any]] = []
    for row in rows:
        requirements = row.get("requirements")
        if isinstance(requirements, list):
            for requirement in requirements:
                if isinstance(requirement, Mapping):
                    item = dict(requirement)
                    item.setdefault("case", _value(row, "case", "label", "id", default="case"))
                    flattened.append(item)
        elif isinstance(row.get("results"), list):
            for requirement in row["results"]:
                if isinstance(requirement, Mapping):
                    item = dict(requirement)
                    item.setdefault("case", _value(row, "case", "label", "id", default="case"))
                    flattened.append(item)
        else:
            flattened.append(row)
    return flattened


def _style_key(data: Any, style: str) -> str:
    if isinstance(data, Mapping):
        return str(data.get("style", style) or style)
    return style


def _title(ax: Any, title: str, subtitle: str = "") -> None:
    # Keep the title in the normal title box.  The evidence qualification and
    # source digest belong in the sidecar manifest, which avoids placing a
    # second text artist over data near the top of a small figure.
    ax.set_title(title, pad=22)


def _feasibility(data: Any, ax: Any, *, x: str, y: str, classification: str) -> None:
    rows = _rows(data)
    if not rows:
        raise ValueError("Feasibility map requires at least one row.")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        group = _label(_value(row, classification, "status", "category", "disposition"), "unknown").lower()
        groups.setdefault(group, []).append(row)
    colors = {
        "pass": "#34D399",
        "passed": "#34D399",
        "feasible": "#34D399",
        "fail": "#FB7185",
        "failed": "#FB7185",
        "infeasible": "#FB7185",
        "unknown": "#FBBF24",
        "unresolved": "#FBBF24",
        "holdout": "#A78BFA",
    }
    for group, points in sorted(groups.items()):
        xs = [_number(_value(row, x), x) for row in points]
        ys = [_number(_value(row, y), y) for row in points]
        ax.scatter(xs, ys, label=group, color=colors.get(group, "#38BDF8"), edgecolors="white", linewidths=0.35, s=40)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend(title="classification")
    _title(ax, "Feasibility map", "Sampled rows are shown individually; untested regions are not inferred.")


def _margins(data: Any, ax: Any, *, requirement: str) -> None:
    rows = _flatten_requirements(data)
    if not rows:
        raise ValueError("Requirement margin plot requires at least one row.")
    selected = [
        r
        for r in rows
        if requirement == "" or str(_value(r, "requirement", "requirement_id", "id", default="")) == requirement
    ]
    if not selected:
        raise ValueError(f"No rows match requirement {requirement!r}.")
    labels = [_label(_value(row, "case", "label", "id"), f"case-{i}") for i, row in enumerate(selected)]
    if len({_value(row, "units", "margin_units") for row in selected}) > 1:
        raise ValueError("Select a single unit for a requirement margin plot.")
    margins = [_number(_value(row, "margin", "signed_margin"), "margin") for row in selected]
    colors = ["#34D399" if value >= 0 else "#FB7185" for value in margins]
    positions = np.arange(len(labels))
    ax.bar(positions, margins, color=colors)
    ax.axhline(0.0, color="#FBBF24", linewidth=1.0)
    ax.set_xticks(positions, labels, fontsize=8)
    units = _label(_value(selected[0], "units", "margin_units"), "")
    ax.set_ylabel(f"signed margin{f' ({units})' if units else ''}")
    ax.set_xlabel("case")
    _title(ax, "Requirement margins", requirement or "selected requirement")


def _overlap(data: Any, ax: Any) -> None:
    rows = _rows(data)
    counts: dict[str, int] = {}
    for row in rows:
        failures = _value(row, "failures", "violations", "failed_requirements", default=[])
        if not failures and isinstance(row.get("results"), list):
            failures = [
                _value(result, "requirement", "requirement_id", "metric", default="unknown")
                for result in row["results"]
                if str(_value(result, "status", default="")).lower() in {"failed", "violated", "fail"}
            ]
        if isinstance(failures, Mapping):
            failures = [key for key, value in failures.items() if value]
        if not isinstance(failures, (list, tuple, set)):
            failures = []
        names = tuple(sorted(str(value) for value in failures))
        missing = str(row.get("status", "")).lower() in {
            "missing", "unknown", "unavailable", "unresolved", "error", "unattempted", "not_evaluated",
        }
        key = " + ".join(names) if names else ("unresolved" if missing else "pass")
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        raise ValueError("Failure overlap plot requires failure classifications.")
    labels = list(sorted(counts))
    ax.bar(np.arange(len(labels)), [counts[label] for label in labels], color="#38BDF8")
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel("cases")
    ax.set_xlabel("failure intersection")
    _title(ax, f"Failure overlap · {len(rows)} cases", "Counts retain the complete case denominator.")


def _reliability(data: Any, ax: Any) -> None:
    if not isinstance(data, Mapping):
        raise ValueError("Reliability bound plot requires a mapping.")
    statistics = data.get("statistics", {}) if isinstance(data.get("statistics"), Mapping) else {}
    joint = data.get("joint", {}) if isinstance(data.get("joint"), Mapping) else {}
    counts = data.get("counts", {}) if isinstance(data.get("counts"), Mapping) else {}
    plan = data.get("plan", {}) if isinstance(data.get("plan"), Mapping) else {}
    trials = int(
        _number(
            _value(
                data,
                "trials",
                "n",
                default=_value(
                    statistics, "trials", default=counts.get("planned", counts.get("completed", joint.get("planned")))
                ),
            ),
            "trials",
        )
    )
    successes = int(
        _number(_value(data, "successes", "passed", default=counts.get("passed", joint.get("passed"))), "successes")
    )
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("Reliability successes and trials are inconsistent.")
    observed = successes / trials
    lower = _value(data, "lower_bound", "bound", default=_value(statistics, "lower_bound", "bound"))
    target = _value(data, "target", default=_value(statistics, "target", default=plan.get("target")))
    # A tight bound and a target can be visually indistinguishable.
    # Separate the categories and print their values at the plotted points.
    complete = (
        counts.get("eligible", trials) == trials
        and counts.get("completed", trials) == trials
        and joint.get("unresolved", 0) == 0
    )
    label = "Observed" if complete else "Confirmed passes / planned"
    items = [(label, observed, "#38BDF8", "o")]
    if lower is not None and data.get("eligible", True) and complete:
        bound = _number(lower, "lower_bound")
        if not 0 <= bound <= observed:
            raise ValueError("Invalid lower bound")
        items.append(("One-sided lower bound", bound, "#34D399", "D"))
    if target is not None:
        value = _number(target, "target")
        if not 0 <= value <= 1:
            raise ValueError("Invalid target")
        items.append(("Target", value, "#FBBF24", "s"))
    for i, (_, value, color, marker) in enumerate(items):
        ax.scatter([i], [value], color=color, marker=marker, s=65, zorder=3)
        ax.annotate(f"{value:.4%}", (i, value), xytext=(0, 14), ha="center", textcoords="offset points")
    values = [row[1] for row in items]
    span = max(0.02, max(values) - min(values))
    ax.set_ylim(max(0, min(values) - 0.25 * span), max(values) + 0.28 * span)
    ax.set_xlim(-0.5, len(items) - 0.5)
    ax.set_xticks(range(len(items)), [row[0] for row in items])
    ax.set_ylabel("Success fraction")
    _title(ax, f"Reliability evidence · {successes} of {trials} trials passed")


def _convergence(data: Any, ax: Any, *, metric: str) -> None:
    rows = _rows(data)
    if isinstance(data, Mapping) and isinstance(data.get("numerics"), Mapping):
        rows = list(data["numerics"].get("cases", []))
    if len(rows) == 1 and isinstance(rows[0].get("levels"), list):
        rows = [dict(level) for level in rows[0]["levels"]]
    elif any(isinstance(row.get("levels"), list) for row in rows):
        expanded = []
        for row in rows:
            for level in row.get("levels", []):
                level = dict(level)
                level.setdefault("case", row.get("case_id", row.get("config_hash", "case")))
                expanded.append(level)
        rows = expanded

    def metric_value(row: Mapping[str, Any]) -> Any:
        value = _value(row, metric, "value", "observed")
        if value is None and isinstance(row.get("metrics"), Mapping):
            metric_record = row["metrics"].get(metric)
            if isinstance(metric_record, Mapping):
                value = metric_record.get("value")
            elif metric_record is not None:
                value = metric_record
            if value is None and metric == "value" and row["metrics"]:
                metric_record = next(iter(row["metrics"].values()))
                value = metric_record.get("value") if isinstance(metric_record, Mapping) else metric_record
        return value

    rows = [row for row in rows if metric_value(row) is not None]
    if not rows:
        raise ValueError("Numerical convergence plot requires levels with values.")
    ys = [_number(metric_value(row), metric) for row in rows]
    labels = []
    for i, row in enumerate(rows):
        level_label = _label(_value(row, "label", "level"), str(_value(row, "step", "resolution", default=i)))
        case_label = _value(row, "case")
        case_text = str(case_label)[:8] if case_label else ""
        labels.append(f"{case_text}:{level_label}" if case_text else level_label)
    # These cases can represent different designs or step combinations.
    # Joining adjacent records would imply a continuous refinement sequence.
    for status, marker, color in (("passed", "o", "#34D399"), ("failed", "X", "#FB7185"), ("recorded", "D", "#38BDF8")):
        idx = [i for i, r in enumerate(rows) if r.get("decision", "recorded") == status]
        if idx:
            ax.scatter(idx, [ys[i] for i in idx], marker=marker, color=color, label=status, s=55)
    if any("decision" in row for row in rows):
        ax.legend(loc="center right")
    stride = max(1, (len(labels) + 9) // 10)
    ax.set_xticks(range(0, len(labels), stride), labels[::stride], fontsize=8)
    ax.set_xlabel(str(rows[0].get("axis_label", "Effective resolution")))
    ax.set_ylabel(metric)
    _title(ax, "Numerical convergence")


def _pareto(data: Any, ax: Any, *, x: str, y: str) -> None:
    rows = _rows(data)
    if not rows:
        raise ValueError("Pareto plot requires at least one candidate.")

    def is_feasible(row: Mapping[str, Any]) -> bool:
        value = _value(row, "feasible", "status", default=False)
        if isinstance(value, str):
            return value.lower() in {"passed", "pass", "feasible", "true", "1"}
        return bool(value)

    points = [(_number(_value(row, x), x), _number(_value(row, y), y), row) for row in rows]
    feasible = [point for point in points if is_feasible(point[2])]
    eligible = feasible
    nondominated = []
    for px, py, row in eligible:
        if not any(qx <= px and qy <= py and (qx < px or qy < py) for qx, qy, _ in eligible):
            nondominated.append((px, py, row))
    ax.scatter([p[0] for p in points], [p[1] for p in points], color="#94A3B8", label="candidate")
    if feasible:
        ax.scatter([p[0] for p in feasible], [p[1] for p in feasible], color="#38BDF8", label="feasible")
    ax.scatter([p[0] for p in nondominated], [p[1] for p in nondominated], color="#34D399", label="nondominated")
    ax.set_xlabel(f"{x} (minimize)")
    ax.set_ylabel(f"{y} (minimize)")
    ax.legend()
    _title(ax, "Pareto trade space", "Lower values are treated as preferable for both objectives.")


def _timeline(data: Any, ax: Any) -> None:
    rows = _rows(data)
    if not rows:
        raise ValueError("Mission timeline requires phase or event rows.")
    labels, starts, ends, colors = [], [], [], []
    palette = {"completed": "#34D399", "failed": "#FB7185", "unavailable": "#FBBF24", "reset": "#A78BFA"}
    for i, row in enumerate(rows):
        start = _number(_value(row, "start_s", "start", "time_s", default=0), "start")
        end = _number(_value(row, "end_s", "end", default=start), "end")
        if end < start:
            raise ValueError("Timeline end precedes start.")
        labels.append(_label(_value(row, "label", "phase", "event", "name"), f"phase-{i}"))
        starts.append(start)
        ends.append(end)
        status = str(_value(row, "status", "disposition", default="completed")).lower()
        colors.append(palette.get(status, "#38BDF8"))
    y = np.arange(len(labels))
    ax.barh(y, np.subtract(ends, starts), left=starts, color=colors)
    ax.set_yticks(y, labels)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("phase or event")
    _title(ax, "Mission timeline", "Gaps and unavailable phases remain visible in the source records.")


def render_confidence_plot(
    kind: str, data: Any, output: str | Path, *, title: str = "", style: str = "oel_dark", **options: Any
) -> dict[str, Any]:
    """Render one named confidence plot and return its verified artifact record."""
    if kind not in PLOT_KINDS:
        raise ValueError(f"Unknown confidence plot kind {kind!r}; expected one of {PLOT_KINDS}.")
    import matplotlib.pyplot as plt

    source = data if isinstance(data, Mapping) else {}
    source_identity_key = next(
        (key for key in ("report_sha256", "assessment_sha256") if isinstance(source, Mapping) and source.get(key)), None
    )
    if source_identity_key:
        expected = str(source[source_identity_key])
        candidate = dict(source)
        candidate.pop(source_identity_key, None)
        actual = _digest(candidate)
        if expected != actual:
            raise ValueError("Confidence evidence digest does not match its retained payload.")
    source_digest = str(source.get("source_sha256", "")) if isinstance(source, Mapping) else ""
    payload = (
        source.get("rows", source.get("records", source.get("cases", data))) if isinstance(source, Mapping) else data
    )
    if kind == "failure_overlap" and source.get("schema_version") == "oel.confidence.assessment.v1":
        # Raw cases omit unattempted trials and carry no requirement decisions.
        payload = source["findings"]
        data = dict(source, rows=payload)
    elif kind == "reliability_bound":
        # The plotted evidence is the count summary, not the individual trials.
        keys = ("counts", "statistics", "joint", "eligible", "trials", "n", "successes", "passed",
                "lower_bound", "bound", "target", "observed_fraction")
        payload = {key: source[key] for key in keys if key in source}
        if isinstance(source.get("plan"), Mapping) and "target" in source["plan"]:
            payload["plan"] = {"target": source["plan"]["target"]}
    elif kind == "numerical_convergence" and isinstance(source.get("numerics"), Mapping):
        payload = source["numerics"].get("cases", [])
        data = dict(source, rows=payload)
    data_digest = _digest(payload)
    output_path = Path(output)
    artifact_id = f"confidence-{kind}"
    metadata = artifact_metadata(scenario_name=str(source.get("study_id", "confidence")), artifact_id=artifact_id)
    with oel_plot_context(style_name=_style_key(data, style), metadata=metadata):
        fig, ax = plt.subplots(figsize=(9.6, 5.6), constrained_layout=True)
        if kind == "feasibility_map":
            _feasibility(
                data,
                ax,
                x=str(options.get("x", "x")),
                y=str(options.get("y", "y")),
                classification=str(options.get("classification", "status")),
            )
        elif kind == "requirement_margins":
            _margins(data, ax, requirement=str(options.get("requirement", "")))
        elif kind == "failure_overlap":
            _overlap(data, ax)
        elif kind == "reliability_bound":
            _reliability(data, ax)
        elif kind == "numerical_convergence":
            _convergence(data, ax, metric=str(options.get("metric", "value")))
        elif kind == "pareto_frontier":
            _pareto(data, ax, x=str(options.get("x", "x")), y=str(options.get("y", "y")))
        elif kind == "mission_timeline":
            _timeline(data, ax)
        if title:
            ax.set_title(title)
        # The shared tick formatter must preserve evidence categories.
        ax._oel_categorical_x = kind in {
            "requirement_margins",
            "failure_overlap",
            "reliability_bound",
            "numerical_convergence",
        }
        ax._oel_categorical_y = kind == "mission_timeline"
        fig.get_layout_engine().set(rect=(0, 0.065, 1, 0.935))
        quality = apply_plot_quality_policy(fig)
        save_oel_figure(
            fig,
            output_path,
            dpi=int(options.get("dpi", 150)),
            metadata=metadata,
            artifact_id=artifact_id,
            style_name=_style_key(data, style),
        )
        plt.close(fig)
    manifest = {
        "schema_version": PLOT_SCHEMA,
        "kind": kind,
        "artifact_id": artifact_id,
        "source_sha256": source_digest,
        "source_report_sha256": str(source.get("report_sha256", "")) if isinstance(source, Mapping) else "",
        "source_assessment_sha256": str(source.get("assessment_sha256", "")) if isinstance(source, Mapping) else "",
        "data_sha256": data_digest,
        "rows": len(_rows(data)) if kind != "reliability_bound" else None,
        "selection": {key: options[key] for key in sorted(options)},
        "recorded_data": payload,
        "quality": quality.to_dict(),
        "path": str(output_path),
    }
    sidecar = output_path.with_suffix(output_path.suffix + ".json")
    sidecar.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def plot_confidence(kind: str, data: Any, output: str | Path, **options: Any) -> dict[str, Any]:
    """Short alias for :func:`render_confidence_plot`."""
    return render_confidence_plot(kind, data, output, **options)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render an OEL engineering-confidence plot from retained JSON evidence."
    )
    parser.add_argument("kind", choices=PLOT_KINDS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--x", default="x")
    parser.add_argument("--y", default="y")
    parser.add_argument("--metric", default="value")
    parser.add_argument("--requirement", default="")
    parser.add_argument("--classification", default="status")
    args = parser.parse_args(argv)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    manifest = render_confidence_plot(
        args.kind,
        data,
        args.output,
        x=args.x,
        y=args.y,
        metric=args.metric,
        requirement=args.requirement,
        classification=args.classification,
    )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in ("schema_version", "kind", "path", "data_sha256", "source_report_sha256", "quality")
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
