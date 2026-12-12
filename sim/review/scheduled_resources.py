"""Materialize a separate review store from a verified fixed-plan result."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from sim.analysis.scheduled_resources import inspect_scheduled_resource_artifacts
from sim.reporting.review_store import refresh_review_schema
from sim.spacecraft_resources.artifacts import insert_resource_review
from sim.utils.io import read_regular_file_nofollow


def materialize_resource_review(source: Path | str, output_dir: Path | str) -> dict[str, str]:
    """Verify all source files, then index retained values without running the model."""
    root = Path(source).resolve(strict=True)
    output = Path(output_dir).expanduser().absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(root):
        raise ValueError("Choose an absent review destination outside the completed evidence directory.")
    report = inspect_scheduled_resource_artifacts(root)
    name = "scheduled_resources_history.json"
    receipt = next(entry for entry in report["artifacts"] if entry["path"] == name)
    data = read_regular_file_nofollow(root / name, min_bytes=1, max_bytes=receipt["bytes"])
    if hashlib.sha256(data).hexdigest() != receipt["sha256"]:
        raise ValueError("Scheduled history changed after verification.")
    history = json.loads(data)
    if any('"' in key or "\x00" in key for row in history for key in row):
        raise ValueError("Invalid resource column name.")
    asset = report["asset_id"]
    activities = [
        {
            "object_id": asset,
            "time_s": item["end_s"],
            "activity_id": item["activity_id"],
            "kind": item["kind"],
            "status": item["disposition"],
            "reason": item.get("limiting_reason"),
            "planned_start_s": item["start_s"],
            "planned_end_s": item["end_s"],
            "actual_start_s": item["start_s"] if item["disposition"] == "completed" else None,
            "actual_end_s": item["end_s"] if item["disposition"] == "completed" else None,
            "requested_energy_j": 3600.0 * item["requested_energy_wh"],
            "served_energy_j": 3600.0 * item["served_energy_wh"],
            "data_bytes": item["data_realized_bytes"],
            "detail_json": json.dumps(item, sort_keys=True, allow_nan=False),
        }
        for item in report["activities"]
    ]
    identity = {
        key: report[key]
        for key in (
            "asset_id",
            "schedule_semantic_sha256",
            "history_semantic_sha256",
            "resource_specs_sha256",
            "result_semantic_sha256",
        )
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".resource-review-") as temporary:
        stage = Path(temporary) / "store"
        folder = stage / "review"
        folder.mkdir(parents=True)
        database = folder / "run.sqlite"
        with closing(sqlite3.connect(database)) as connection, connection:
            connection.execute(
                "CREATE TABLE workflow_metadata (scenario_name TEXT, asset_id TEXT, schedule_semantic_sha256 TEXT, "
                "history_semantic_sha256 TEXT, resource_specs_sha256 TEXT, result_semantic_sha256 TEXT)"
            )
            connection.execute(
                "INSERT INTO workflow_metadata VALUES (?,?,?,?,?,?)", ("scheduled_resources", *identity.values())
            )
            insert_resource_review(connection, {"objects": {asset: history}, "resource_activities": activities})
            connection.execute(
                "CREATE TABLE resource_deliveries (object_id TEXT, opportunity_id TEXT, produced_bytes REAL, "
                "delivered_bytes REAL, undelivered_bytes REAL, fully_delivered INTEGER, "
                "delivery_time_s REAL, delivery_deadline_s REAL)"
            )
            connection.executemany(
                "INSERT INTO resource_deliveries VALUES (?,?,?,?,?,?,?,?)",
                (
                    (
                        asset,
                        row["opportunity_id"],
                        row["produced_bytes"],
                        row["delivered_bytes"],
                        row["undelivered_bytes"],
                        row["fully_delivered"],
                        row.get("delivery_time_s"),
                        row.get("delivery_deadline_s"),
                    )
                    for row in report["deliveries"]
                ),
            )
        refresh_review_schema(database)
        if output.exists() or output.is_symlink():
            raise ValueError("Review destination already exists.")
        os.rename(stage, output)
    return {**identity, "review_db": str(output / "review" / "run.sqlite")}
