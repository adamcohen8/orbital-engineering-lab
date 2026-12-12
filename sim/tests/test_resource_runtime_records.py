"""Runtime acceptance checks for cadence-independent resource evidence."""

from __future__ import annotations

from pathlib import Path

import yaml

from sim.api import SimulationConfig, SimulationSession


def test_onp_resource_owner_keeps_each_physical_subinterval_and_snapshot_row(tmp_path: Path) -> None:
    source = Path(__file__).parents[2] / "examples" / "coupled_engineering" / "orbital_computing.yaml"
    document = yaml.safe_load(source.read_text())
    document["simulator"]["duration_s"] = 4.0
    document["outputs"]["output_dir"] = str(tmp_path / "run")
    document["outputs"]["review"] = {"enabled": True, "detail": "standard"}

    result = SimulationSession(SimulationConfig.from_dict(document)).run()
    records = result.payload["spacecraft_resource_records"]

    # The 2 s ONP output step is accepted by the resource owner as two 1 s
    # physical intervals.  Neither load nor signed link flow may be replaced
    # by the final substep.
    assert len(records["resource_loads"]) == 4
    assert len(records["resource_link_flows"]) == 4
    assert all(row["object_id"] == "spacecraft" for row in records["resource_loads"])
    assert [(row["time_s"], row["interval_start_s"]) for row in records["resource_loads"]] == [
        (1.0, 0.0), (2.0, 1.0), (3.0, 2.0), (4.0, 3.0)
    ]
    assert all(row["source_node_id"] == "payload" for row in records["resource_link_flows"])
    assert all(row["target_node_id"] == "radiator" for row in records["resource_link_flows"])

    snapshot = result.snapshot(result.num_steps - 1)
    assert snapshot.spacecraft_resource_records["resource_loads"][0]["time_s"] == 4.0
    assert snapshot.spacecraft_resource_records["resource_link_flows"][0]["interval_start_s"] == 3.0

    review = result.review()
    assert review.query("SELECT COUNT(*) AS n FROM resource_loads").rows == [{"n": 4}]
    assert review.query("SELECT COUNT(*) AS n FROM resource_link_flows").rows == [{"n": 4}]


def test_dynamic_window_trims_all_sparse_records_without_reimporting_old_events(tmp_path: Path) -> None:
    from sim.config.scenario_yaml import scenario_config_from_dict
    from sim.single_run import _SingleRunEngine

    source = Path(__file__).parents[2] / "examples" / "coupled_engineering" / "orbital_computing.yaml"
    document = yaml.safe_load(source.read_text())
    document["simulator"]["duration_s"] = 30.0
    document["outputs"]["output_dir"] = str(tmp_path / "bounded")
    engine = _SingleRunEngine(scenario_config_from_dict(document), history_mode="dynamic", max_history_samples=4)
    initial_event = {"time_s": 0.0, "event_id": "initial", "object_id": "spacecraft"}
    engine.resource_records["resource_events"] = [initial_event]
    for _ in range(12):
        snapshot = engine.step()
    assert engine.sample_offset > 0
    retained_start = float(engine.t_s[0])
    assert snapshot["spacecraft_resource_records"]["resource_loads"][0]["time_s"] == snapshot["time_s"]
    assert engine.resource_records["resource_link_flows"]
    assert all(row["time_s"] >= retained_start for rows in engine.resource_records.values() for row in rows)
    # The control owner can supply its cumulative ledger again at a later time.
    engine._append_resource_history(
        "spacecraft", {"time_s": snapshot["time_s"], "resource_events": [initial_event]},
    )
    assert not engine.resource_records["resource_events"]


def test_live_record_index_matches_full_expansion_for_mixed_legacy_and_sparse_owners():
    from types import SimpleNamespace

    from sim.single_run import _SingleRunEngine
    from sim.spacecraft_resources.artifacts import ResourceRecordIndex, resource_records_snapshot

    index = ResourceRecordIndex()
    engine = SimpleNamespace(resource_hist={}, resource_records={}, _resource_record_index=index)

    def append(owner, row):
        _SingleRunEngine._append_resource_history(engine, owner, row)

    def verify(time_s):
        full = {"objects": engine.resource_hist, **engine.resource_records}
        snapshot = index.snapshot(engine.resource_hist, engine.resource_records, time_s)
        assert snapshot == resource_records_snapshot(full, time_s)
        return snapshot

    for time_s in [1.0, 2.0, 3.0]:
        append("modern", {
            "time_s": time_s, "resource_load.camera.load_demand_w": 5.0,
            "resource_loads": [{"load_id": "camera", "requested_w": 6.0}],
            "resource_events": [{"event_id": str(time_s), "time_s": 3.0 - time_s}],
        })
    # Detached events can be reported out of timestamp order.
    assert verify(1.0)["resource_events"][0]["event_id"] == "2.0"
    assert verify(3.0)["resource_loads"][0]["requested_w"] == 6.0
    assert verify(2.0 - 5e-10)["resource_loads"][0]["time_s"] == 2.0
    assert verify(2.0 + 2e-9) == {}
    append("legacy", {
        "time_s": 1.0, "resource_load.camera.load_demand_w": 7.0,
        "resource_control.camera.last_event_code": 1.0, "resource_control.camera.last_event_time_s": 0.75,
        "thermal_link.bus.heat_w": -0.1,
    })
    assert verify(0.75)["resource_events"][0]["object_id"] == "legacy"
    assert [r["requested_w"] for r in verify(1.0)["resource_loads"]] == [7.0, 6.0]
    assert verify(1.0)["resource_link_flows"][0]["heat_w"] == -0.1


def test_live_record_index_does_not_walk_ordered_histories():
    from sim.spacecraft_resources.artifacts import ResourceRecordIndex

    class IndexedOnly(list):
        def __iter__(self):
            raise AssertionError("snapshot walked the entire history")

    index = ResourceRecordIndex()
    rows = IndexedOnly()
    for i in range(1024):
        item = {"time_s": float(i), "load_id": "camera", "object_id": "sat"}
        index.observe_record("resource_loads", rows, item)
        rows.append(item)
    snapshot = index.snapshot({"sat": IndexedOnly([{}])}, {"resource_loads": rows}, 101.0)
    assert snapshot == {"resource_loads": [rows[101]]}
    snapshot["resource_loads"][0]["load_id"] = "modified"
    assert rows[101]["load_id"] == "camera"
