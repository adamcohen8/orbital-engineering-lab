"""Content-bound, elapsed-time comparison of completed resource reviews."""

from __future__ import annotations

import math
import os
import sqlite3
import tempfile
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

from sim.reporting.review_store import refresh_review_schema
from sim.review.workspace import ReviewWorkspace

FIELDS = {
    "temperature_k": "Bulk temperature (K)",
    "battery_soc": "Battery fraction",
    "load_served_w": "Served (W)",
    "unmet_load_w": "Unmet (W)",
}


def materialize_resource_comparison(
    sources: Mapping[str, Path | str], output_dir: Path | str, *, expected_digests: Mapping[str, str] | None = None
) -> dict:
    """Retain actual samples only, on their original elapsed simulation clocks."""
    labels = [key.strip().casefold() for key in sources]
    if not 2 <= len(labels) <= 8 or len(labels) != len(set(labels)) or not all(labels):
        raise ValueError("Choose two to eight distinct, nonempty comparison labels.")
    if expected_digests is not None and set(expected_digests) != set(sources):
        raise ValueError("Expected source identities must cover all labels.")
    output = Path(output_dir).absolute()
    if output.is_symlink() or output.exists():
        raise ValueError("Choose an absent comparison destination.")
    runs, receipts, common = {}, [], set(FIELDS)
    for label, path in sources.items():
        if len(label) > 50 or not label.isprintable():
            raise ValueError("Use a printable comparison label up to 50 characters.")
        with ReviewWorkspace.open(path) as review:
            if output.resolve().is_relative_to(review.output_dir.resolve()):
                raise ValueError("Write the comparison outside all source directories.")
            review.freeze_source()
            identity = review.evidence_identity()["sha256"]
            if expected_digests is not None and expected_digests[label] != identity:
                raise ValueError(f"Review identity changed for {label}.")
            tables = review.table_columns()
            columns = {row["name"] for row in tables.get("spacecraft_resources", [])}
            names = [name for name in FIELDS if name in columns]
            if not names or not {"time_s", "object_id"} <= columns:
                raise ValueError(f"{label} has no comparable resource history.")
            result = review.query(
                "SELECT object_id, time_s, " + ", ".join(names) + " FROM spacecraft_resources ORDER BY time_s",
                max_rows=25000,
                max_vm_steps=3000000,
            )
            if result.truncated or len(result.rows) < 2:
                raise ValueError(f"{label} must have 2 to 25,000 complete samples.")
            ids = {row["object_id"] for row in result.rows}
            if len(ids) != 1:
                raise ValueError(f"{label} must represent one object. Select a review slice first.")
            object_id = ids.pop()
            if not isinstance(object_id, str) or not object_id.strip():
                raise ValueError(f"{label} has no recorded object identity.")
            times = [row["time_s"] for row in result.rows]
            if any(not math.isfinite(t) for t in times) or any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError(f"{label} has invalid elapsed times.")
            common.intersection_update(name for name in names if any(r[name] is not None for r in result.rows))
            margin = None
            limit_columns = {row["name"] for row in tables.get("resource_limits", [])}
            if {"object_id", "units", "margin"} <= limit_columns:
                margin = review.query(
                    "SELECT MIN(margin) AS minimum_k FROM resource_limits WHERE units='K' AND object_id=?",
                    (object_id,),
                ).rows[0]["minimum_k"]
            try:
                review.assert_source_unchanged()
            except OSError as exc:
                raise ValueError(f"{label} changed while reading.") from exc
            runs[label] = result.rows
            receipts.append((label, object_id, identity, times[0], times[-1], margin))
    if not common:
        raise ValueError("No shared recorded quantities in compatible units.")
    if max(r[3] for r in receipts) >= min(r[4] for r in receipts):
        raise ValueError("Comparison requires overlapping elapsed times.")
    fields = [name for name in FIELDS if name in common]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "comparison"
        folder = root / "review"
        folder.mkdir(parents=True)
        database = folder / "run.sqlite"
        with closing(sqlite3.connect(database)) as db, db:
            db.execute(
                "CREATE TABLE resource_sources (label TEXT PRIMARY KEY, source_object_id TEXT, source_sha256 TEXT, start_s REAL, end_s REAL, minimum_margin_k REAL)"
            )
            db.executemany("INSERT INTO resource_sources VALUES (?,?,?,?,?,?)", receipts)
            db.execute(
                "CREATE TABLE spacecraft_resources (object_id TEXT, time_s REAL, "
                + ", ".join(name + " REAL" for name in fields)
                + ", PRIMARY KEY (object_id, time_s))"
            )
            db.executemany(
                "INSERT INTO spacecraft_resources VALUES (" + ",".join("?" for _ in range(len(fields) + 2)) + ")",
                ((label, row["time_s"], *(row[col] for col in fields)) for label, rows in runs.items() for row in rows),
            )
        refresh_review_schema(database)
        os.rename(root, output)
    return {
        "review_db": str(output / "review/run.sqlite"),
        "sources": {r[0]: r[2] for r in receipts},
        "quantities": fields,
    }


def draw_resource_comparison(plt, result, spec):
    if result.truncated:
        raise ValueError("Comparison exceeds the plot row limit. Select a smaller complete review slice.")
    fields = [name for name in FIELDS if name in spec.y_columns]
    labels = sorted({row["object_id"] for row in result.rows})
    fig, axes = plt.subplots(len(fields), 1, sharex=True, squeeze=False, figsize=(10, 2.2 * len(fields) + 1.4))
    for index, field in enumerate(fields):
        ax = axes[index, 0]
        for series_index, label in enumerate(labels):
            rows = [row for row in result.rows if row["object_id"] == label]
            ax.plot(
                [r["time_s"] for r in rows],
                [r[field] if r[field] is not None else math.nan for r in rows],
                label=label,
                linestyle=("-", "--", ":", "-.")[series_index % 4],
                linewidth=1.6,
                drawstyle="steps-pre" if field.endswith("_w") else "default",
            )
        ax.set_ylabel(FIELDS[field])
        ax.grid(alpha=0.24)
    axes[-1, 0].set_xlabel("Elapsed simulation time (s)")
    fig.suptitle(spec.title or "Resource comparison")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=min(2, len(labels)),
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.92 - 0.045 * math.ceil(len(labels) / 2)))
    return fig
