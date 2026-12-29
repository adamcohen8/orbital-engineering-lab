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


def test_interleaved_resource_snapshots_use_a_bounded_suffix_for_new_endpoints():
    from sim.spacecraft_resources.artifacts import ResourceRecordIndex, resource_records_snapshot

    class RecentOnly(list):
        def __iter__(self):
            raise AssertionError("snapshot walked the entire interleaved ledger")

        def __getitem__(self, key):
            if isinstance(key, slice):
                assert key == slice(-3, None)
            return super().__getitem__(key)

    index = ResourceRecordIndex()
    field = "resource_link_flows"
    ledger = RecentOnly()
    for step in range(1, 101):
        for owner in ("b", "a"):
            for t in (step - 0.5, float(step)):
                row = {"object_id": owner, "time_s": t, "link_id": "panel", "heat_w": -1.0}
                index.observe_record(field, ledger, row)
                ledger.append(row)
    records = {field: ledger}
    snapshot = index.snapshot({}, records, 100.0)
    assert snapshot == resource_records_snapshot({field: ledger.copy()}, 100.0)
    assert [row["object_id"] for row in snapshot[field]] == ["a", "b"]


def test_interleaved_resource_snapshots_match_full_scan_across_retention_and_ties():
    from sim.spacecraft_resources.artifacts import ResourceRecordIndex, resource_records_snapshot

    index = ResourceRecordIndex()
    field = "resource_loads"
    records = {field: []}

    def append(t):
        ledger = records[field]
        row = {"object_id": "sat", "time_s": t, "load_id": f"load-{len(ledger)}"}
        index.observe_record(field, ledger, row)
        ledger.append(row)

    def check():
        for target in (1.0, 2.0, 2.5, 3.0, 4.0, 4.5):
            for tolerance in (0.0, 1e-9, 0.5, 1.0):
                assert index.snapshot({}, records, target, tolerance=tolerance) == (
                    resource_records_snapshot(records, target, tolerance=tolerance)
                )

    for t in (2.0, 1.0, 2.0, 3.0, 1.0, 3.0, 2.5):
        append(t)
        check()
    records[field] = [row for row in records[field] if row["time_s"] >= 2.5]
    check()
    append(3.0)
    append(4.0)
    check()
    records[field].clear()
    for t in (1.0, 2.0, 1.0, 3.0):
        append(t)
        check()


def _ledger_owner():
    from types import SimpleNamespace

    from sim.execution.single_run_history import SingleRunHistoryStore
    from sim.spacecraft_resources.artifacts import ResourceRecordIndex

    owner = SimpleNamespace(resource_hist={}, resource_records={}, _resource_record_index=ResourceRecordIndex())
    owner.history_store = SingleRunHistoryStore(owner)
    return owner


def test_resource_keys_deduplicate_detached_rows_without_rescanning():
    from sim.single_run import _SingleRunEngine

    class Counted(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    owner = _ledger_owner()
    events, limits = Counted(), Counted()
    owner.resource_records.update(resource_events=events, resource_limits=limits)
    event = {"event_id": "x"}
    limit = {"limit_id": "y", "metric": "temperature"}

    def append(oid, t):
        _SingleRunEngine._append_resource_history(owner, oid, {
            "time_s": t, "resource_events": [event, event], "resource_limits": [limit, limit],
        })

    append("a", 1.0)
    events.scans = limits.scans = 0
    append("a", 1.0)
    append("b", 1.0)
    append("a", 2.0)
    assert events.scans == limits.scans == 0
    assert [(r["object_id"], r["time_s"]) for r in events] == [("a", 1.0), ("b", 1.0)]
    assert [(r["object_id"], r["time_s"]) for r in limits] == [("a", 1.0), ("b", 1.0), ("a", 2.0)]
    assert event == {"event_id": "x"} and limit == {"limit_id": "y", "metric": "temperature"}


def test_resource_keys_rebuild_after_ledger_replacement_partial_failure_and_mutable_ids():
    import pytest

    from sim.single_run import _SingleRunEngine

    owner = _ledger_owner()

    def append(**batch):
        _SingleRunEngine._append_resource_history(owner, "a", {"time_s": 1.0, **batch})

    append(resource_events=[{"event_id": "first"}])
    owner.resource_records["resource_events"] = [{"object_id": "a", "time_s": 1.0, "event_id": "second"}]
    append(resource_events=[{"event_id": "second"}, {"event_id": "first"}])
    mutable = ["x"]
    append(resource_events=[{"event_id": mutable}])
    mutable.append("y")
    append(resource_events=[{"event_id": ["x"]}])
    assert [r["event_id"] for r in owner.resource_records["resource_events"]] == [
        "second", "first", ["x", "y"], ["x"],
    ]
    append(resource_limits=[{"limit_id": "one"}])
    with pytest.raises(TypeError, match="unhashable"):
        append(resource_limits=[{"limit_id": "two"}, {"limit_id": []}])
    append(resource_limits=[{"limit_id": "two"}, {"limit_id": "three"}])
    assert [r["limit_id"] for r in owner.resource_records["resource_limits"]] == ["one", "two", "three"]
