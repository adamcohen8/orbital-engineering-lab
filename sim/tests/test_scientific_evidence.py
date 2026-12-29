"""Recorded evidence semantics with independently specified rows."""

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sim.reporting.review_store import _create_schema, refresh_review_schema, write_single_run_review_store
from sim.review import ReviewWorkspace, read_scientific_evidence, scientific_evidence
from sim.review.slice import create_review_slice, query_review_slice


@pytest.fixture
def saved(tmp_path):
    review = tmp_path / "review"
    review.mkdir()
    db = review / "run.sqlite"
    config = json.dumps({"simulator": {"initial_jd_utc": 2462000.5}})
    with sqlite3.connect(db) as conn:
        _create_schema(conn)
        conn.execute("INSERT INTO run_metadata(run_id, oel_version, review_schema_version, config_sha256, config_json) "
                     "VALUES ('frozen-run', '1.0.0', 'test', ?, ?)",
                     (hashlib.sha256(config.encode()).hexdigest(), config))
        conn.execute("INSERT INTO objects(object_id) VALUES ('target')")
        conn.execute("INSERT INTO object_state_frame VALUES ('target', 'eci')")
        conn.execute("INSERT INTO frame_provenance(scope, model, time_scale_model) VALUES ('scenario', 'simple', 'utc')")
        conn.executemany("INSERT INTO object_state(sample_index, time_s, object_id, pos_x_eci_km) "
                         "VALUES (?, ?, 'target', ?)", [(0, 0, 6.0), (1, 7, -4.0), (2, 13, -4.0), (3, 23, 3.0)])
    refresh_review_schema(db)
    return tmp_path


def request(operation, **values):
    return {"operation": operation, "quantity_ids": ["pos_x_eci_km"], **values}


@pytest.mark.parametrize("spec", [request("describe"), request("exact", sample_index=1)])
def test_one_database_column_inventory_per_scientific_request(saved, monkeypatch, spec):
    # Even a stale sidecar cannot replace the frozen database inventory.
    path = saved / "review/schema.json"
    sidecar = json.loads(path.read_text(encoding="utf-8"))
    sidecar["columns"] = {"object_state": []}
    path.write_text(json.dumps(sidecar), encoding="utf-8")
    with ReviewWorkspace.open(saved) as workspace:
        reads = 0
        original = workspace._read_table_columns

        def counted():
            nonlocal reads
            reads += 1
            return original()

        monkeypatch.setattr(workspace, "_read_table_columns", counted)
        result = scientific_evidence(workspace, spec)
        assert result["status"] == "available"
        assert result["quantities"]["pos_x_eci_km"]["recorded_unit"] == "km"
        if spec["operation"] == "exact":
            assert result["rows"][0]["pos_x_eci_km"] == -4.0
        assert reads == 1


def test_provenance_failure_precedes_malformed_schema_metadata(saved):
    with sqlite3.connect(saved / "review/run.sqlite") as conn:
        conn.execute("DELETE FROM run_metadata")
    (saved / "review/schema.json").write_text("null", encoding="utf-8")
    result = read_scientific_evidence(saved, request("exact", sample_index=1))
    assert result["blocker"]["code"] == "run_provenance_unavailable"


@pytest.mark.parametrize("raw", [
    b"", b"{", bytes([255]), b"null", b"[]", b'{"tables":null}',
    b'{"tables":{"object_state":null}}',
    b'{"tables":{"object_state":{"columns":{}}}}',
    b'{"tables":{"object_state":{"columns":[{}]}}}',
    b'{"tables":{"object_state":{"columns":[{"name":"pos_x_eci_km"},{"name":"pos_x_eci_km"}]}}}',
    b'{"tables":{"object_state":{"columns":[{"name":"pos_x_eci_km","unit_corrected":"false"}]}}}',
    b'{"tables":{"object_state":{"columns":[{"name":"pos_x_eci_km","unit":[]}]}}}',
])
def test_malformed_scientific_sidecar_returns_bound_blocker(saved, raw):
    (saved / "review/schema.json").write_bytes(raw)
    result = read_scientific_evidence(saved, request("exact", sample_index=1))
    assert result["status"] == "unavailable"
    assert result["blocker"]["code"] == "invalid_schema_metadata"
    assert result["rows"] == []
    assert result["source"]["schema_file"]["sha256"] == hashlib.sha256(raw).hexdigest()
    receipt = result.pop("receipt_sha256")
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    assert receipt == hashlib.sha256(encoded).hexdigest()


def test_missing_scientific_sidecar_still_uses_recorded_samples(saved):
    (saved / "review/schema.json").unlink()
    result = read_scientific_evidence(saved, request("exact", sample_index=1))
    assert result["status"] == "available"
    assert result["rows"][0]["pos_x_eci_km"] == -4.0
    assert result["source"]["schema_file"] is None
    assert result["quantities"]["pos_x_eci_km"]["recorded_unit"] is None


def test_brackets_ties_and_scope(saved):
    exact = read_scientific_evidence(saved, request("exact", time_s=10))
    assert exact["blocker"]["code"] == "epoch_not_recorded"
    assert exact["blocker"]["facts"]["object_id"] == "target"
    assert exact["blocker"]["facts"]["neighbor_times_s"] == [7, 13]
    absent_index = read_scientific_evidence(saved, request("exact", sample_index=99))
    assert absent_index["blocker"]["code"] == "sample_not_recorded"
    assert absent_index["blocker"]["facts"] == {"object_id": "target", "sample_index": 99}
    bracket = read_scientific_evidence(saved, request("bracket", time_s=10))
    assert [r["sample_index"] for r in bracket["rows"]] == [1, 2]
    for tie, time in [("earlier", 7), ("later", 13)]:
        result = read_scientific_evidence(saved, request("nearest", time_s=10, tie=tie))
        assert result["rows"][0]["time_s"] == time
        assert result["sampling"]["separation_s"] == 3
        assert result["sampling"]["sample_minus_requested_s"] == time - 10
    on_sample = read_scientific_evidence(saved, request("nearest", time_s=13, tie="earlier"))
    assert on_sample["sampling"]["sample_minus_requested_s"] == 0
    limited = read_scientific_evidence(saved, request("nearest", time_s=10, tie="earlier", max_separation_s=2))
    assert limited["blocker"]["code"] == "nearest_outside_tolerance"
    minimum = read_scientific_evidence(saved, request("extremum", start_s=7, stop_s=23, direction="min", tie="later"))
    assert minimum["rows"][0]["time_s"] == 13
    assert minimum["sampling"]["samples"] == 3
    assert minimum["sampling"]["kind"] == "saved_samples"
    assert minimum["quantities"]["pos_x_eci_km"]["recorded_unit"] == "km"


def test_signed_difference_uses_attributed_compatible_reference(saved):
    spec = request("difference", time_s=7, output_units="m", order="reference_minus_saved")
    assert read_scientific_evidence(saved, spec)["blocker"]["code"] == "reference_missing"
    reference = {"source": "synthetic control", "quantity_id": "pos_x_eci_km",
                 "value": 500, "units": "m", "object_id": "target", "frame": "ECI",
                 "frame_model": "simple", "epoch_jd_utc": 2462000.5 + 7 / 86400}
    result = read_scientific_evidence(saved, {**spec, "reference": reference})
    assert result["rows"][0]["difference"] == 4500
    assert result["rows"][0]["reference"]["verification"] == "caller_supplied"
    assert result["source"]["run_id"] == "frozen-run"
    assert result["rows"][0]["epoch_jd_utc"] == reference["epoch_jd_utc"]
    for field, value, code in [
        ("frame", "TEME", "reference_frame_mismatch"),
        ("epoch_jd_utc", 2462000.5, "reference_epoch_mismatch"),
        ("units", "m/s", "incompatible_units"),
    ]:
        reply = read_scientific_evidence(saved, {**spec, "reference": {**reference, field: value}})
        assert reply["blocker"]["code"] == code


def test_ambiguous_selection_and_incomplete_interval(saved):
    db = saved / "review/run.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO object_state(sample_index, time_s, object_id) VALUES (4, 7, 'target')")
    assert read_scientific_evidence(saved, request("exact", time_s=7))["blocker"]["code"] == "ambiguous_sample"
    assert read_scientific_evidence(saved, request("exact", sample_index=1))["rows"][0]["pos_x_eci_km"] == -4
    result = read_scientific_evidence(saved, request("extremum", direction="max", tie="later"))
    assert result["blocker"]["code"] == "incomplete_quantity"
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO objects(object_id) VALUES ('other')")
    assert read_scientific_evidence(saved, request("exact", time_s=0))["blocker"]["code"] == "object_ambiguous"


def test_cli_api_parity_and_changed_snapshot(saved):
    spec = request("exact", sample_index=2)
    result = read_scientific_evidence(saved, spec)
    cli = subprocess.check_output([sys.executable, "-m", "sim.review", str(saved), "--scientific", json.dumps(spec)])
    assert json.loads(cli) == result
    with ReviewWorkspace.open(saved) as workspace:
        workspace.freeze_source()
        with sqlite3.connect(saved / "review/run.sqlite") as conn:
            conn.execute("UPDATE object_state SET pos_x_eci_km = 55 WHERE sample_index = 2")
        reply = scientific_evidence(workspace, spec)
        assert reply["blocker"]["code"] == "evidence_changed"
        assert reply["rows"] == []


def test_public_local_mcp_returns_same_receipt(saved):
    from integrations.oel_mcp import PublicOELMCPHandlers

    spec = request("nearest", time_s=10, tie="earlier")
    handlers = PublicOELMCPHandlers(profile="public_local", read_roots=(saved,), write_roots=(saved,))
    reply = handlers.call("oel.review_scientific.v1", {
        "output_dir": str(saved), "request": spec,
        "handling": {"marking": "PUBLIC", "release_scope": "local_only"},
    })
    assert reply["status"] == "completed", reply
    assert reply["result"] == read_scientific_evidence(saved, spec)
    missing = handlers.call("oel.review_scientific.v1", {
        "output_dir": str(saved), "request": request("exact", time_s=10),
        "handling": {"marking": "PUBLIC", "release_scope": "local_only"},
    })
    assert missing["status"] == "partial"
    assert missing["result"]["blocker"]["code"] == "epoch_not_recorded"


@pytest.mark.parametrize("selector", [{"time_s": 7}, {"sample_index": 1}])
def test_mcp_exact_sample_matches_native_receipt(saved, selector):
    from integrations.oel_mcp import PublicOELMCPHandlers

    handlers = PublicOELMCPHandlers(read_roots=(saved,))
    args = {"output_dir": str(saved), "handling": {"marking": "PUBLIC", "release_scope": "public"},
            "request": request("exact", **selector)}
    reply = handlers.call("oel.review_scientific.v1", args)
    assert reply["status"] == "completed", reply
    assert reply["result"] == read_scientific_evidence(saved, args["request"])


@pytest.mark.parametrize("spec", [
    request("exact"), request("exact", time_s=7, sample_index=1),
    request("exact", time_s=7, quantity_ids=["pos_x_eci_km", "pos_x_eci_km"]),
])
def test_mcp_rejects_ambiguous_scientific_request(saved, spec):
    from integrations.oel_mcp import PublicOELMCPHandlers

    handlers = PublicOELMCPHandlers(read_roots=(saved,))
    with pytest.raises(ValueError, match="exactly one"):
        handlers.call("oel.review_scientific.v1", {
            "output_dir": str(saved), "request": spec, "handling": {"marking": "PUBLIC", "release_scope": "public"},
        })


def test_scientific_evidence_reads_resource_quantities_without_sample_index(saved):
    db = saved / "review/run.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE spacecraft_resources (object_id TEXT, time_s REAL, temperature_k REAL, "
            "battery_soc REAL, battery_energy_wh REAL, load_demand_w REAL, load_served_w REAL, "
            "unmet_load_w REAL, PRIMARY KEY(object_id, time_s))"
        )
        conn.executemany(
            "INSERT INTO spacecraft_resources VALUES ('target', ?, ?, ?, ?, ?, ?, ?)",
            [(0.0, 290.0, 0.8, 80.0, 12.0, 12.0, 0.0),
             (7.0, 295.0, 0.6, 60.0, 14.0, 13.0, 1.0)],
        )
    refresh_review_schema(db)

    result = read_scientific_evidence(
        saved,
        {"operation": "exact", "object_id": "target", "quantity_ids": ["resource_battery_soc"], "time_s": 7.0},
    )
    assert result["status"] == "available"
    assert result["rows"][0]["battery_soc"] == pytest.approx(0.6)
    assert result["rows"][0]["epoch_jd_utc"] == pytest.approx(2462000.5 + 7.0 / 86400.0)
    assert result["quantities"]["resource_battery_soc"]["units"] == "1"
    assert result["coordinate_context"]["frame"] is None

    minimum = read_scientific_evidence(
        saved,
        {"operation": "extremum", "object_id": "target", "quantity_ids": ["resource_temperature_k"],
         "direction": "min", "tie": "earlier"},
    )
    assert minimum["rows"][0]["temperature_k"] == pytest.approx(290.0)

    by_index = read_scientific_evidence(
        saved,
        {"operation": "exact", "object_id": "target", "quantity_ids": ["resource_battery_soc"], "sample_index": 1},
    )
    assert by_index["status"] == "unavailable"
    assert by_index["blocker"]["code"] == "sample_index_unavailable"


def test_exact_thermal_read_does_not_inventory_every_sample(saved):
    with sqlite3.connect(saved / "review/run.sqlite") as conn:
        conn.execute(
            "CREATE TABLE spacecraft_thermal_nodes (object_id TEXT, time_s REAL, node_id TEXT, "
            "temperature_k REAL, PRIMARY KEY(object_id, time_s, node_id))"
        )
        conn.executemany(
            "INSERT INTO spacecraft_thermal_nodes VALUES ('target', ?, 'bus', 300)",
            ((i,) for i in range(30_000)),
        )
    result = read_scientific_evidence(saved, {
        "operation": "exact", "quantity_ids": ["thermal_node_temperature_k"],
        "component_id": "bus", "time_s": 29_999,
    })
    assert result["status"] == "available"
    assert result["rows"][0]["temperature_k"] == 300


def test_scientific_evidence_selects_thermal_component_ledgers_by_identity(saved):
    db = saved / "review/run.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE spacecraft_thermal_nodes ("
            "object_id TEXT, time_s REAL, node_id TEXT, temperature_k REAL, "
            "internal_heat_w REAL, absorbed_heat_w REAL, conducted_heat_w REAL, "
            "radiated_heat_w REAL, stored_heat_w REAL, applied_heat_w REAL, "
            "peak_temperature_k REAL, peak_time_s REAL, "
            "PRIMARY KEY(object_id, time_s, node_id))"
        )
        conn.executemany(
            "INSERT INTO spacecraft_thermal_nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("target", 0.0, "core", 290.0, 2.0, 3.0, -1.0, 4.0, 0.5, 0.0, 290.0, 0.0),
                ("target", 7.0, "core", 295.0, 2.0, 3.0, -1.0, 4.0, 0.5, 1.0, 295.0, 7.0),
                ("target", 0.0, "skin", 280.0, 1.0, 2.0, -0.5, 3.0, 0.2, 0.0, 280.0, 0.0),
                ("target", 7.0, "skin", 283.0, 1.0, 2.0, -0.5, 3.0, 0.2, 0.5, 283.0, 7.0),
            ],
        )
        conn.execute(
            "CREATE TABLE spacecraft_thermal_faces ("
            "object_id TEXT, time_s REAL, face_id TEXT, area_m2 REAL, "
            "applied_flux_w_m2 REAL, applied_heat_w REAL, applied_heat_energy_j REAL, "
            "PRIMARY KEY(object_id, time_s, face_id))"
        )
        conn.executemany(
            "INSERT INTO spacecraft_thermal_faces VALUES (?, ?, ?, ?, ?, ?, ?)",
            [("target", 0.0, "panel", 2.5, 0.0, 0.0, 0.0),
             ("target", 7.0, "panel", 2.5, 20.0, 50.0, 350.0)],
        )
    refresh_review_schema(db)

    missing = read_scientific_evidence(
        saved,
        {"operation": "exact", "object_id": "target", "quantity_ids": ["thermal_node_temperature_k"], "time_s": 7.0},
    )
    assert missing["status"] == "unavailable"
    assert missing["blocker"]["code"] == "component_ambiguous"

    node = read_scientific_evidence(
        saved,
        {
            "operation": "exact", "object_id": "target", "component_id": "core",
            "quantity_ids": ["thermal_node_temperature_k", "thermal_node_radiated_heat_w"], "time_s": 7.0,
        },
    )
    assert node["status"] == "available"
    assert node["rows"][0]["component_id"] == "core"
    assert node["rows"][0]["temperature_k"] == pytest.approx(295.0)
    assert node["rows"][0]["radiated_heat_w"] == pytest.approx(4.0)
    assert node["quantities"]["thermal_node_temperature_k"]["identity_kind"] == "thermal_node"
    assert node["quantities"]["thermal_node_temperature_k"]["recorded_unit"] == "K"

    peak = read_scientific_evidence(
        saved,
        {
            "operation": "extremum", "object_id": "target", "component_id": "core",
            "quantity_ids": ["thermal_node_temperature_k"], "direction": "max", "tie": "later",
        },
    )
    assert peak["status"] == "available"
    assert peak["rows"][0]["component_id"] == "core"
    assert peak["rows"][0]["temperature_k"] == pytest.approx(295.0)
    assert peak["sampling"]["component_id"] == "core"

    face = read_scientific_evidence(
        saved,
        {
            "operation": "exact", "object_id": "target", "component_id": "panel",
            "quantity_ids": ["thermal_face_area_m2", "thermal_face_applied_flux_w_m2"], "time_s": 7.0,
        },
    )
    assert face["status"] == "available"
    assert face["rows"][0]["component_id"] == "panel"
    assert face["rows"][0]["area_m2"] == pytest.approx(2.5)
    assert face["quantities"]["thermal_face_area_m2"]["recorded_unit"] == "m^2"
    assert face["quantities"]["thermal_face_applied_flux_w_m2"]["recorded_unit"] == "W/m^2"

    with sqlite3.connect(db) as conn:
        conn.executemany("INSERT INTO time_samples(sample_index, time_s) VALUES (?, ?)", [(0, 0.0), (1, 7.0)])
    sliced = saved.parent / "thermal-slice"
    create_review_slice(saved, sliced, start_s=0.0, end_s=7.0, object_ids=["target"], families=["state"])
    slice_rows = query_review_slice(
        sliced,
        "SELECT object_id, time_s, node_id, temperature_k FROM spacecraft_thermal_nodes "
        "WHERE time_s = 7.0 ORDER BY object_id, time_s, node_id",
    ).rows
    assert slice_rows == [{
        "object_id": "target", "time_s": 7.0, "node_id": "core", "temperature_k": 295.0,
    }, {
        "object_id": "target", "time_s": 7.0, "node_id": "skin", "temperature_k": 283.0,
    }]


def test_scientific_evidence_exposes_atmospheric_heating_resource_ledger(saved):
    db = saved / "review/run.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE spacecraft_resources ("
            "object_id TEXT, time_s REAL, atmospheric_heat_rate_w_m2 REAL, "
            "atmospheric_heat_w REAL, atmospheric_heat_energy_j REAL, "
            "atmospheric_heat_load_j_m2 REAL, PRIMARY KEY(object_id, time_s))"
        )
        conn.executemany(
            "INSERT INTO spacecraft_resources VALUES ('target', ?, ?, ?, ?, ?)",
            [(0.0, 0.0, 0.0, 0.0, 0.0), (7.0, 30.0, 12.0, 84.0, 210.0)],
        )
    refresh_review_schema(db)

    exact = read_scientific_evidence(
        saved,
        {
            "operation": "exact",
            "object_id": "target",
            "quantity_ids": [
                "resource_atmospheric_heat_rate_w_m2",
                "resource_atmospheric_heat_energy_j",
            ],
            "time_s": 7.0,
        },
    )
    assert exact["status"] == "available"
    assert exact["rows"][0]["atmospheric_heat_rate_w_m2"] == pytest.approx(30.0)
    assert exact["rows"][0]["atmospheric_heat_energy_j"] == pytest.approx(84.0)
    assert exact["quantities"]["resource_atmospheric_heat_rate_w_m2"]["recorded_unit"] == "W/m^2"
    assert exact["quantities"]["resource_atmospheric_heat_energy_j"]["recorded_unit"] == "J"

    energy_id = "resource_atmospheric_heat_energy_j"
    delta = read_scientific_evidence(saved, {
        "operation": "difference", "object_id": "target", "quantity_ids": [energy_id],
        "time_s": 7.0, "output_units": "J", "order": "reference_minus_saved",
        "reference": {"source": "unit test", "object_id": "target", "quantity_id": energy_id,
                      "value": 1.0, "units": "Wh", "epoch_jd_utc": exact["rows"][0]["epoch_jd_utc"]},
    })
    assert delta["rows"][0]["difference"] == pytest.approx(3600 - 84)

    peak = read_scientific_evidence(
        saved,
        {
            "operation": "extremum",
            "object_id": "target",
            "quantity_ids": ["resource_atmospheric_heat_load_j_m2"],
            "direction": "max",
            "tie": "later",
        },
    )
    assert peak["status"] == "available"
    assert peak["rows"][0]["atmospheric_heat_load_j_m2"] == pytest.approx(210.0)

    from sim.review.queries import SAVED_REVIEW_QUERIES

    with ReviewWorkspace.open(saved) as workspace:
        timeline = workspace.query(
            SAVED_REVIEW_QUERIES["spacecraft_atmospheric_heating_timeline"].for_workspace(workspace).sql
        )
        assert timeline.rows[-1]["atmospheric_heat_energy_j"] == pytest.approx(84.0)


def test_atmospheric_heating_quantity_remains_unavailable_on_legacy_resource_table(saved):
    db = saved / "review/run.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE spacecraft_resources (object_id TEXT, time_s REAL, temperature_k REAL, "
            "PRIMARY KEY(object_id, time_s))"
        )
        conn.execute("INSERT INTO spacecraft_resources VALUES ('target', 0.0, 290.0)")
    refresh_review_schema(db)
    result = read_scientific_evidence(
        saved,
        {
            "operation": "exact",
            "object_id": "target",
            "quantity_ids": ["resource_atmospheric_heat_w"],
            "time_s": 0.0,
        },
    )
    assert result["status"] == "unavailable"
    assert result["quantities"]["resource_atmospheric_heat_w"]["availability"] == "column_unavailable"

    from sim.review.queries import SAVED_REVIEW_QUERIES

    with ReviewWorkspace.open(saved) as workspace:
        for name in (
            "spacecraft_atmospheric_heating_timeline",
            "spacecraft_atmospheric_heating_extrema",
        ):
            query = SAVED_REVIEW_QUERIES[name].for_workspace(workspace)
            rows = workspace.query(query.sql).rows
            assert rows
            fields = (
                (
                    "atmospheric_heat_rate_w_m2",
                    "atmospheric_heat_w",
                    "atmospheric_heat_energy_j",
                    "atmospheric_heat_load_j_m2",
                )
                if name.endswith("timeline")
                else (
                    "maximum_atmospheric_heat_rate_w_m2",
                    "maximum_atmospheric_heat_w",
                    "final_atmospheric_heat_energy_j",
                    "final_atmospheric_heat_load_j_m2",
                )
            )
            assert all(row[field] is None for row in rows for field in fields)


@pytest.mark.parametrize("units", [
    '"unit":"m","effective_unit":null',
    '"unit":"m","effective_unit":""',
    '"unit":"m","effective_unit":"km"',
    '"unit":"km","stored_unit":"m","unit_corrected":true',
    '"unit":"m","unit":"km"',
])
def test_ambiguous_external_units_cannot_hide_a_conflict(saved, units):
    column = '{"name":"pos_x_eci_km",' + units + '}'
    sidecar = '{"format":"external","tables":{"object_state":{"columns":[' + column + ']}}}'
    (saved / "review/schema.json").write_text(sidecar, encoding="utf-8")
    result = read_scientific_evidence(saved, request("exact", sample_index=1))
    assert result["status"] == "unavailable"
    assert result["blocker"]["code"] == "invalid_schema_metadata"
    assert result["rows"] == []


def test_scientific_units_accept_matching_declarations(saved):
    schema_path = saved / "review/schema.json"
    column = {"name": "pos_x_eci_km", "unit": "km", "stored_unit": "km", "effective_unit": "km"}
    schema_path.write_text(json.dumps({"tables": {"object_state": {"columns": [column]}}}), encoding="utf-8")
    assert read_scientific_evidence(saved, request("exact", sample_index=1))["status"] == "available"


@pytest.mark.parametrize("source", ["external", None])
@pytest.mark.parametrize(("declarations", "blocker"), [
    ({"unit": "km", "stored_unit": "m"}, "invalid_schema_metadata"),
    ({"unit": "km", "effective_unit": "m", "unit_corrected": True}, "invalid_schema_metadata"),
    ({"stored_unit": "m"}, "quantity_unavailable"),
    ({"effective_unit": "m"}, "quantity_unavailable"),
])
def test_legacy_reader_preserves_raw_scientific_unit_conflicts(saved, source, declarations, blocker):
    column = {"name": "pos_x_eci_km", **declarations}
    if source:
        column["source"] = source
    schema_path = saved / "review/schema.json"
    raw = json.dumps({
        "format": "sqlite", "database": "run.sqlite", "schema_version": "0.14",
        "compatibility": {"policy": "stable_1_x_additive"},
        "tables": {"object_state": {"columns": [column]}},
    }).encode()
    schema_path.write_bytes(raw)
    result = read_scientific_evidence(saved, request("exact", sample_index=1))
    assert result["status"] == "unavailable"
    assert result["blocker"]["code"] == blocker
    assert result["rows"] == []
    assert result["source"]["schema_file"]["sha256"] == hashlib.sha256(raw).hexdigest()
    if blocker == "quantity_unavailable":
        item = result["quantities"]["pos_x_eci_km"]
        assert item["recorded_unit"] == "m"
        assert item["availability"] == "metadata_conflict"


def test_scientific_units_accept_real_legacy_repairs(saved):
    schema_path = saved / "review/schema.json"
    with sqlite3.connect(saved / "review/run.sqlite") as conn:
        conn.execute("CREATE TABLE spacecraft_resources (object_id TEXT, time_s REAL, temperature_k REAL)")
        conn.execute("INSERT INTO spacecraft_resources VALUES ('target', 0, 290)")
    schema_path.write_text(json.dumps({
        "format": "sqlite", "database": "run.sqlite", "schema_version": "0.14",
        "compatibility": {"policy": "stable_1_x_additive"},
        "tables": {"spacecraft_resources": {"columns": [{"name": "temperature_k", "unit": None}]}},
    }), encoding="utf-8")
    result = read_scientific_evidence(saved, request("exact", time_s=0, quantity_ids=["resource_temperature_k"]))
    assert result["rows"][0]["temperature_k"] == 290
    quantity = result["quantities"]["resource_temperature_k"]
    assert quantity["unit_corrected"] is True
    assert quantity["stored_unit"] is None
    assert quantity["effective_unit"] == "K"


@pytest.mark.parametrize("field", ["unit", "stored_unit"])
def test_scientific_evidence_keeps_external_unit_conflicts_visible(saved, field):
    schema_path = saved / "review/schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["format"] = "external"
    column = next(
        item for item in schema["tables"]["object_state"]["columns"] if item["name"] == "pos_x_eci_km"
    )
    column.pop("unit")
    column[field] = "furlong"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    result = read_scientific_evidence(saved, request("exact", sample_index=1))
    assert result["quantities"]["pos_x_eci_km"]["availability"] == "metadata_conflict"
    assert result["quantities"]["pos_x_eci_km"]["recorded_unit"] == "furlong"
    assert result["quantities"]["pos_x_eci_km"]["stored_unit"] == "furlong"


def test_describe_without_quantity_ids_preserves_frame_context(saved):
    result = read_scientific_evidence(saved, {"operation": "describe", "object_id": "target"})
    assert result["status"] == "available"
    assert result["coordinate_context"]["frame"] == "eci"
    assert result["coordinate_context"]["frame_model"] == "simple"


def test_catalog_availability_is_scoped_to_selected_object(saved):
    db = saved / "review/run.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM object_state WHERE object_id = 'target'")
        conn.execute("INSERT INTO objects(object_id) VALUES ('other')")
        conn.execute(
            "INSERT INTO object_state(sample_index, time_s, object_id, pos_x_eci_km) "
            "VALUES (10, 0, 'other', 123.0)"
        )

    inventory = read_scientific_evidence(saved, request("describe"))
    assert inventory["quantities"]["pos_x_eci_km"]["availability"] == "column_present"
    result = read_scientific_evidence(saved, request("exact", time_s=0, object_id="target"))
    assert result["quantities"]["pos_x_eci_km"]["availability"] == "column_present_no_rows"
    assert result["blocker"]["code"] == "quantity_unavailable"


@pytest.mark.parametrize("mutation", ["delete_environment", "blank_body", "drop_environment"])
def test_planetary_receipt_requires_environment_and_central_body(tmp_path, mutation):
    run = _planetary_saved(tmp_path)
    db = run / "review/run.sqlite"
    with sqlite3.connect(db) as conn:
        if mutation == "delete_environment":
            conn.execute("DELETE FROM planetary_environment")
        elif mutation == "drop_environment":
            conn.execute("DROP TABLE planetary_environment")
        else:
            conn.execute("UPDATE planetary_environment SET central_body = ''")

    result = read_scientific_evidence(
        run,
        {
            "operation": "exact",
            "object_id": "probe",
            "quantity_ids": ["x_inertial_km"],
            "sample_index": 1,
        },
    )
    assert result["status"] == "unavailable"
    assert result["blocker"]["code"] == "planetary_coordinate_metadata_missing"


def _planetary_saved(tmp_path: Path):
    """Build a native planetary store through the production writer."""
    outdir = tmp_path / "planetary"
    cfg = SimpleNamespace(
        scenario_name="scientific-planetary-test",
        scenario_description="",
        objects={"probe": SimpleNamespace()},
        simulator=SimpleNamespace(central_body="mars"),
        outputs=SimpleNamespace(review=SimpleNamespace(enabled=True, detail="standard")),
        to_dict=lambda: {
            "simulator": {"initial_jd_utc": 2462000.5},
            "outputs": {"output_dir": str(outdir)},
        },
    )
    state = [4200.0, 0.0, 0.0, 0.0, 3.0, 0.0, 1.0, *([0.0] * 6), 100.0]
    diagnostic = {
        "altitude_km": 800.0,
        "density_kg_m3": 0.0,
        "relative_speed_m_s": 3000.0,
        "within_atmosphere_domain": False,
        "forces_km_s2": {},
    }
    payload = {
        "summary": {
            "scenario_name": cfg.scenario_name,
            "objects": ["probe"],
            "generated_utc": "2026-01-01T00:00:00Z",
            "passive_attitude_propagated": False,
        },
        "planetary_environment": {
            "origin_center_id": 499,
            "central_body": "mars",
            "environment_sha256": "model",
        },
        "planetary_diagnostics_by_object": {"probe": [diagnostic] * 3},
    }
    context = SimpleNamespace(
        cfg=cfg,
        outdir=outdir,
        t_s=np.asarray([0.0, 1.0, 2.0], dtype=float),
        truth_hist={"probe": np.asarray([state] * 3, dtype=float)},
    )
    config_json = json.dumps(cfg.to_dict(), sort_keys=True, separators=(",", ":"))
    outputs = write_single_run_review_store(
        payload=payload,
        context=context,
        artifacts={},
        config_json=config_json,
        config_sha256=hashlib.sha256(config_json.encode()).hexdigest(),
    )
    assert Path(outputs["sqlite"]).is_file()
    return outdir


def _planetary_reference(**overrides):
    reference = {
        "source": "native planetary check",
        "quantity_id": "x_inertial_km",
        "value": 4300000.0,
        "units": "m",
        "object_id": "probe",
        "epoch_jd_utc": 2462000.5 + 1.0 / 86400.0,
        "central_body": "mars",
        "origin_center_id": 499,
        "inertial_axes": "J2000",
    }
    return {**reference, **overrides}


def test_scientific_evidence_reads_native_planetary_state_with_identity(tmp_path):
    run = _planetary_saved(tmp_path)
    result = read_scientific_evidence(
        run,
        {
            "operation": "exact",
            "object_id": "probe",
            "quantity_ids": ["x_inertial_km", "vx_inertial_km_s", "altitude_km"],
            "sample_index": 1,
        },
    )
    assert result["status"] == "available"
    assert result["quantities"]["x_inertial_km"]["table"] == "planetary_state"
    assert result["quantities"]["altitude_km"]["origin_dependent"] is True
    assert result["coordinate_context"] == {
        "frame": "planetary_inertial",
        "frame_model": None,
        "time_scale_model": None,
        "central_body": "mars",
        "origin_center_id": 499,
        "inertial_axes": "J2000",
        "precision": "float64",
        "provenance": {
            "kind": "planetary_native_state",
            "environment": {
                "central_body": "mars",
                "origin_center_id": 499,
                "inertial_axes": "J2000",
            },
        },
    }
    row = result["rows"][0]
    assert row["x_inertial_km"] == 4200.0
    assert row["vx_inertial_km_s"] == 0.0
    assert row["altitude_km"] == 800.0
    assert row["central_body"] == "mars"
    assert row["origin_center_id"] == 499
    assert row["inertial_axes"] == "J2000"
    assert row["precision"] == "float64"


def test_native_planetary_difference_requires_and_checks_coordinate_identity(tmp_path):
    run = _planetary_saved(tmp_path)
    spec = {
        "operation": "difference",
        "object_id": "probe",
        "quantity_ids": ["x_inertial_km"],
        "time_s": 1.0,
        "output_units": "m",
        "order": "reference_minus_saved",
    }
    missing_reference = _planetary_reference()
    missing_reference.pop("inertial_axes")
    missing = read_scientific_evidence(run, {**spec, "reference": missing_reference})
    assert missing["blocker"]["code"] == "reference_coordinate_context_missing"

    mismatch = read_scientific_evidence(run, {**spec, "reference": _planetary_reference(origin_center_id=399)})
    assert mismatch["blocker"]["code"] == "reference_origin_mismatch"
    assert mismatch["blocker"]["facts"]["mismatches"]["origin_center_id"] == {
        "saved": 499,
        "reference": 399,
    }

    result = read_scientific_evidence(run, {**spec, "reference": _planetary_reference()})
    assert result["status"] == "available"
    assert result["rows"][0]["difference"] == 100000.0
    assert result["rows"][0]["difference_units"] == "m"


def test_all_registered_quantities_have_difference_units():
    from sim.review.scientific import _UNITS, QUANTITIES

    assert {quantity.units for quantity in QUANTITIES.values()} <= set(_UNITS)
