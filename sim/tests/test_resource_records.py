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


def test_resource_review_keeps_sparse_layouts_signed_flows_and_nested_details():
    histories = {
        "objects": {
            "vehicle": [
                {"time_s": 0., "thermal_node.z.temperature_k": 300.},
                {"time_s": 1., "thermal_node.a.temperature_k": 302.,
                 "thermal_node.a.peak_temperature_k": 303.,
                 "thermal_face.top.atmospheric_heat_w": 0.125},
            ],
            "other": [{"time_s": 2., "thermal_node.x.temperature_k": 280.}],
        },
        "resource_link_flows": [
            {"object_id": "vehicle", "time_s": 1., "link_id": "z-a", "heat_w": -2.5},
            {"object_id": "vehicle", "time_s": 1., "link_id": "a-x", "heat_w": 1.,
             "detail_json": {"z": 2, "a": [1, None]}, "units": ["W"]},
        ],
    }
    with sqlite3.connect(":memory:") as conn:
        insert_resource_review(conn, histories)
        assert conn.execute(
            "SELECT object_id, time_s, node_id, temperature_k, peak_temperature_k "
            "FROM spacecraft_thermal_nodes ORDER BY rowid"
        ).fetchall() == [
            ("vehicle", 0., "a", None, None), ("vehicle", 0., "z", 300., None),
            ("vehicle", 1., "a", 302., 303.), ("vehicle", 1., "z", None, None),
            ("other", 2., "x", 280., None),
        ]
        assert conn.execute(
            "SELECT time_s, face_id, atmospheric_heat_w FROM spacecraft_thermal_faces ORDER BY rowid"
        ).fetchall() == [(0., "top", None), (1., "top", 0.125)]
        assert conn.execute(
            "SELECT record_index, link_id, heat_w, units, detail_json FROM resource_link_flows ORDER BY rowid"
        ).fetchall() == [
            (0, "z-a", -2.5, None, None),
            (1, "a-x", 1., '["W"]', '{"a":[1,null],"z":2}'),
        ]


def test_resource_review_rejects_invalid_nested_flow_detail_after_scalar_rows():
    import pytest

    records = {"resource_link_flows": [
        {"object_id": "sat", "time_s": 0., "link_id": "a", "heat_w": 1.},
        {"object_id": "sat", "time_s": 1., "link_id": "a", "detail_json": {"bad": float("nan")}},
    ]}
    with sqlite3.connect(":memory:") as conn:
        with pytest.raises(ValueError, match="Out of range float values"):
            insert_resource_review(conn, records)
        assert conn.execute(
            "SELECT record_index, time_s, heat_w FROM resource_link_flows ORDER BY rowid"
        ).fetchall() == [(0, 0., 1.)]


def test_resource_review_custom_thermal_keys_preserve_partial_insert_order():
    from contextlib import closing

    import pytest

    class Identifier(str):
        def __format__(self, spec):
            raise RuntimeError("formatted late identifier")

    class Key(str):
        def split(self, sep=None, maxsplit=-1):
            parts = super().split(sep, maxsplit)
            if sep == "." and len(parts) == 3:
                parts[1] = Identifier(parts[1])
            return parts

    # Python's SQLite binding error class varies with the interpreter.
    with closing(sqlite3.connect(":memory:")) as conn:
        with pytest.raises(sqlite3.Error) as binding:
            conn.execute("SELECT ?", (object(),))

    key = Key("thermal_node.z.temperature_k")
    for first, error, expected in (
        ({}, KeyError, [("first", "x")]),
        ({"time_s": 0., "thermal_node.a.temperature_k": object()},
         type(binding.value), [("first", "x")]),
        ({"time_s": 0., "thermal_node.a.temperature_k": 302.},
         RuntimeError, [("first", "x"), ("second", "a")]),
    ):
        histories = {
            "first": [{"time_s": 0., "thermal_node.x.temperature_k": 300.}],
            "second": [first, {"time_s": 1., key: 301.}],
        }
        with closing(sqlite3.connect(":memory:")) as conn:
            with pytest.raises(error):
                insert_resource_review(conn, histories)
            assert conn.execute(
                "SELECT object_id, node_id FROM spacecraft_thermal_nodes ORDER BY rowid"
            ).fetchall() == expected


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


def test_saved_scalar_snapshot_rechecks_all_rows_for_late_record_edits(monkeypatch):
    from sim.public_api.results import SimulationResult
    from sim.spacecraft_resources import artifacts

    rows = [{"time_s": float(t), "temperature_k": 300.0, "battery_soc": 0.75} for t in range(4)]
    payload = {"time_s": [0.0, 1.0, 2.0, 3.0], "spacecraft_resources": {"sat": rows}}
    result = SimulationResult(config=None, payload=payload)

    def unexpected_normalization(*args):
        raise AssertionError("copied a scalar-only history")

    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "_records_from_histories", unexpected_normalization)
        snapshot = result.snapshot(1)
        assert snapshot.spacecraft_resource_records == {}
        assert snapshot.spacecraft_resources["sat"] == rows[1]

    # A nested record can lie outside its enclosing row's timestamp.
    rows[-1]["events"] = [{"event_id": "trip", "time_s": 1.0}]
    assert result.snapshot(1).spacecraft_resource_records == {
        "resource_events": [{"event_id": "trip", "time_s": 1.0, "object_id": "sat"}]
    }
    del rows[-1]["events"]
    rows[-1]["resource_control.payload.last_event_code"] = 1.0
    rows[-1]["resource_control.payload.last_event_time_s"] = 1.0
    rows[1]["resource_load.payload.nominal_load_w"] = 10.0
    rows[1]["thermal_link.bus.heat_w"] = -1.0
    rows[1]["resource_link.panel.heat_w"] = 2.0
    records = result.snapshot(1).spacecraft_resource_records
    assert records["resource_events"][0]["event_id"] == "payload-trip-1"
    assert records["resource_loads"][0]["requested_w"] == 10.0
    assert [link["heat_w"] for link in records["resource_link_flows"]] == [-1.0, 2.0]


def test_saved_scalar_snapshot_preserves_nonstandard_row_errors():
    import pytest

    with pytest.raises(AttributeError, match="startswith"):
        resource_records_snapshot({"objects": {"sat": [{"time_s": 0.0, 5: "invalid key"}]}}, 0.0)
    with pytest.raises(OverflowError):
        resource_records_snapshot({"objects": {"sat": [{"time_s": 10**400}]}}, 0.0)


def test_resource_json_reuses_plain_record_bytes(tmp_path, monkeypatch):
    import os

    histories = _records()
    histories["objects"]["records"] = [{"time_s": 0.0, "temperature_k": 270.0}]
    histories["resource_activities"][0].update(
        note='\n  "records": è\n"\\', records="duplicate name", count=4, active=False, extra=None,
    )
    histories["resource_link_flows"][0]["heat_w"] = -0.0
    objects, records = normalize_resource_histories(histories)
    dumps = json.dumps
    encodings = []

    def observe(data, **kwargs):
        if "records" in data:
            encodings.append(data["schema_version"])
        return dumps(data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(json, "dumps", observe)
        paths = write_resource_artifacts(tmp_path, histories)
    assert encodings == [2]

    def expected(data):
        text = dumps(data, indent=2, allow_nan=False) + "\n"
        return text.replace("\n", os.linesep).encode("ascii")

    header = {"schema_version": 2, "semantics": "simulation_truth"}
    assert (tmp_path / "spacecraft_resources.json").read_bytes() == expected(
        dict(header, objects=objects, records=records)
    )
    assert (tmp_path / "spacecraft_resource_records.json").read_bytes() == expected(
        dict(header, schema_version=1, records=records)
    )
    assert list(paths) == ["spacecraft_resources_json", "spacecraft_resources_csv", "spacecraft_resource_records_json"]


def test_resource_json_rechecks_nested_records_after_csv(tmp_path, monkeypatch):
    from pathlib import Path

    import pytest

    histories = _records()
    detail = {"value": 1.0}
    histories["resource_activities"][0]["detail_json"] = detail
    original = Path.write_text

    def write_then_mutate(path, *args, **kwargs):
        written = original(path, *args, **kwargs)
        if path.name == "spacecraft_resources.json":
            detail["value"] = float("inf")
        return written

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", write_then_mutate)
        with pytest.raises(ValueError, match="Out of range float"):
            write_resource_artifacts(tmp_path, histories)
    assert (tmp_path / "spacecraft_resources.csv").is_file()
    assert not (tmp_path / "spacecraft_resource_records.json").exists()
    saved = json.loads((tmp_path / "spacecraft_resources.json").read_text())
    assert saved["records"]["resource_activities"][0]["detail_json"] == {"value": 1.0}


def test_resource_json_rejects_nonfinite_before_any_write(tmp_path):
    import pytest

    histories = _records()
    histories["resource_link_flows"][0]["heat_w"] = float("nan")
    with pytest.raises(ValueError, match="Out of range float"):
        write_resource_artifacts(tmp_path, histories)
    assert not list(tmp_path.iterdir())


def test_normalize_plain_thermal_rows_keeps_copies_and_detached_tables(monkeypatch):
    from sim.spacecraft_resources import artifacts

    node_key = "thermal_node.bus.temperature_k"
    detail = {"channels": ["a"]}
    row = {"time_s": 1.0, node_key: 271.0, "detail": detail}
    loads = [{"object_id": "sat", "time_s": t, "load_id": "radio"} for t in (2.0, 1.0, 1.0)]
    histories = {
        "objects": {"sat": [row, row], "relay": ({"time_s": 2.0, node_key: 272.0},)},
        "records": {"resource_loads": loads},
    }

    def unexpected_derivation(*args, **kwargs):
        raise AssertionError("attempted legacy record expansion on plain thermal rows")

    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "_derive_resource_records", unexpected_derivation)
        objects, records = normalize_resource_histories(histories)

    assert list(objects) == ["sat", "relay"]
    assert objects["sat"] == [row, row]
    assert objects["relay"] == list(histories["objects"]["relay"])
    assert objects["sat"][0] is not row and objects["sat"][0] is not objects["sat"][1]
    assert objects["sat"][0]["detail"] is detail
    assert records["resource_loads"] == [loads[1], loads[0]]
    assert records["resource_loads"][0] is not loads[1]

    # Replacing a key without changing row width must re-enable expansion,
    # including on a later vehicle that owns no detached load records.
    late = histories["objects"]["relay"][0]
    del late[node_key]
    late["resource_load.radio.nominal_load_w"] = 17.0
    _, updated = normalize_resource_histories(histories)
    assert updated["resource_loads"][0]["object_id"] == "relay"
    assert updated["resource_loads"][0]["requested_w"] == 17.0
    assert updated["resource_loads"][1:] == [loads[1], loads[0]]
