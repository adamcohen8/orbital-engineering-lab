from __future__ import annotations

import json
import sqlite3

from sim.review.queries import get_saved_review_query
from sim.spacecraft_resources.artifacts import (
    insert_resource_review,
    normalize_resource_histories,
    resource_records_snapshot,
    resource_snapshot,
    write_resource_artifacts,
)


def _records() -> dict:
    return {
        "objects": {
            "vehicle": [
                {
                    "time_s": 0.0,
                    "temperature_k": 300.0,
                    "resource_events": [
                        {"event_id": "trip-1", "kind": "thermal_limit", "status": "suspended", "component_id": "payload"}
                    ],
                    "resource_loads": [
                        {"load_id": "payload", "requested_w": 20.0, "served_w": 0.0, "status": "suspended"}
                    ],
                },
                {"time_s": 10.0, "temperature_k": 302.0},
            ]
        },
        "resource_limits": {
            "vehicle": [
                {"time_s": 0.0, "limit_id": "payload-hot", "value": 300.0, "upper": 290.0, "margin": -10.0, "units": "K", "status": "failed"}
            ]
        },
        "resource_activities": [
            {"object_id": "vehicle", "time_s": 0.0, "activity_id": "image-1", "status": "interrupted", "reason": "thermal_limit"}
        ],
        "resource_link_flows": [
            {"object_id": "vehicle", "time_s": 0.0, "source_node_id": "payload", "target_node_id": "radiator", "heat_w": 4.0, "heat_energy_j": 40.0}
        ],
    }


def test_sparse_records_are_additive_and_scalar_rows_remain_snapshottable(tmp_path):
    objects, records = normalize_resource_histories(_records())
    assert list(objects) == ["vehicle"]
    assert "resource_events" not in objects["vehicle"][0]
    assert records["resource_events"][0]["object_id"] == "vehicle"
    assert resource_snapshot(_records(), 0.0)["vehicle"]["temperature_k"] == 300.0

    paths = write_resource_artifacts(tmp_path, _records())
    payload = json.loads((tmp_path / "spacecraft_resources.json").read_text())
    assert payload["schema_version"] == 2
    assert payload["objects"]["vehicle"][0]["temperature_k"] == 300.0
    assert paths["spacecraft_resource_records_json"].endswith("spacecraft_resource_records.json")


def test_sparse_records_have_read_only_review_tables_and_queries():
    conn = sqlite3.connect(":memory:")
    insert_resource_review(conn, _records())
    names = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
    assert {"resource_events", "resource_loads", "resource_limits", "resource_activities", "resource_link_flows"} <= names
    assert conn.execute("SELECT event_id, status FROM resource_events").fetchone() == ("trip-1", "suspended")
    assert conn.execute("SELECT source_node_id, target_node_id, heat_energy_j FROM resource_link_flows").fetchone() == ("payload", "radiator", 40.0)
    for name in (
        "spacecraft_resource_event_timeline",
        "spacecraft_resource_load_timeline",
        "spacecraft_resource_limit_timeline",
        "spacecraft_resource_activity_timeline",
        "spacecraft_resource_link_flow_timeline",
    ):
        query = get_saved_review_query(name)
        assert query is not None
        assert query.sql.lstrip().upper().startswith("SELECT")


def test_legacy_flat_history_keeps_schema_version_and_review_contract(tmp_path):
    histories = {"vehicle": [{"time_s": 0.0, "temperature_k": 300.0}]}
    write_resource_artifacts(tmp_path, histories)
    payload = json.loads((tmp_path / "spacecraft_resources.json").read_text())
    assert payload["schema_version"] == 1
    assert "records" not in payload
    conn = sqlite3.connect(":memory:")
    insert_resource_review(conn, histories)
    assert conn.execute("SELECT temperature_k FROM spacecraft_resources").fetchone() == (300.0,)


def test_control_state_keys_expand_into_load_and_event_records():
    histories = {
        "vehicle": [
            {
                "time_s": 0.0,
                "resource_load.payload.nominal_load_w": 20.0,
                "resource_load.payload.load_demand_w": 20.0,
                "resource_load.payload.load_served_w": 20.0,
                "resource_load.payload.unmet_load_w": 0.0,
                "resource_control.payload.last_event_code": 0.0,
            },
            {
                "time_s": 1.0,
                "resource_load.payload.nominal_load_w": 20.0,
                "resource_load.payload.load_demand_w": 0.0,
                "resource_load.payload.load_served_w": 0.0,
                "resource_load.payload.unmet_load_w": 0.0,
                "resource_control.payload.last_event_code": 1.0,
                "resource_control.payload.last_event_time_s": 0.75,
                "resource_control.payload.active_fraction": 0.0,
                "resource_control.payload.peak_temperature_k": 340.0,
            },
        ]
    }
    _, records = normalize_resource_histories(histories)
    assert len(records["resource_loads"]) == 2
    assert records["resource_loads"][1]["status"] == "served"
    assert records["resource_events"][0]["time_s"] == 0.75
    assert records["resource_events"][0]["status"] == "suspended"
    snapshot_records = resource_records_snapshot(histories, 0.75)
    assert snapshot_records["resource_events"][0]["event_id"].startswith("payload-trip")


def test_resource_history_only_scans_deduplicated_ledgers():
    from types import SimpleNamespace

    from sim.single_run import _SingleRunEngine

    class AppendOnly(list):
        def __iter__(self):
            raise AssertionError("An append-only resource batch scanned its prior records")

    batches = {
        "resource_link_flows": {"link_id": "a__b", "heat_w": 2.0},
        "resource_activities": {"activity_id": "image"},
        "resource_loads": {"load_id": "payload"},
    }
    records = {field: AppendOnly() for field in batches}
    owner = SimpleNamespace(resource_records=records, resource_hist={})
    row = {
        "time_s": 3.0,
        "resource_events": [{"event_id": "trip-1"}],
        "resource_limits": [{"limit_id": "payload", "metric": "temperature"}],
        **{field: [item] for field, item in batches.items()},
    }
    for oid in ("a", "a", "b"):
        _SingleRunEngine._append_resource_history(owner, oid, row)
    for field, item in batches.items():
        assert records[field] == [dict(item, time_s=3.0, object_id=oid) for oid in ("a", "a", "b")]
    for field in ("resource_events", "resource_limits"):
        assert [item["object_id"] for item in records[field]] == ["a", "b"]
    assert owner.resource_hist == {"a": [{"time_s": 3.0}] * 2, "b": [{"time_s": 3.0}]}
