"""Hand-counted controls for review, confidence and typed operations."""

import copy
import json
import runpy
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from sim.analysis.confidence import assess, make_plan, record_case
from sim.review.manifest import write_workflow_review
from sim.review.od import _digest
from sim.review.visualization import ConfidenceEvidence, inspect_source, main, plan, verify_plan
from sim.review.workspace import ReviewWorkspace


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "completed"
    (root / "review").mkdir(parents=True)
    with closing(sqlite3.connect(root / "review/run.sqlite")) as db:
        db.executescript("""
        CREATE TABLE run_metadata(run_id,scenario_name,config_sha256,samples,duration_s,review_schema_version);
        INSERT INTO run_metadata VALUES ('test','synthetic','frozen',4,6,'0.17');
        CREATE TABLE time_samples(sample_index INTEGER,time_s REAL);
        INSERT INTO time_samples VALUES (0,0),(1,2),(2,4),(3,6);
        CREATE TABLE spacecraft_thermal_nodes(object_id TEXT,node_id TEXT,time_s REAL,temperature_k REAL,internal_heat_w REAL);
        INSERT INTO spacecraft_thermal_nodes VALUES
          ('demo','a',0,300,NULL),('demo','a',2,305,200),('demo','a',4,310,400),('demo','a',6,312,600),
          ('demo','b',0,284,NULL),('demo','b',2,283,100),('demo','b',4,282,150),('demo','b',6,281,50);
        """)
    return root


def view(source):
    return inspect_source(source)["example_spec"]


def layer(spec):
    return spec["panels"][0]["layers"][0]


def result(spec, source):
    return plan(spec, {"arc": source})["data"]["panels"]["samples"][0]


def test_readonly_thermal_bounds_and_group_lineage(store):
    before = {p: p.stat().st_mtime_ns for p in store.rglob("*")}
    spec = view(store)
    layer(spec).update(
        group="node_id",
        order="descending",
        bin=dict(origin=0, width=4),
        summary="mean",
        y="internal_heat_w",
        units={"y": "kW"},
    )
    output = plan(spec, {"arc": store})
    values = output["data"]["panels"]["samples"][0]
    assert values["rows"] == [[2, 4, 0.5], [6, 4, 0.1], [0, 0, 0.2], [4, 0, 0.1]]
    assert values["groups"] == ["a", "b", "a", "b"]
    assert [m["indices"] for m in values["membership"]] == [[2, 3], [6, 7], [0, 1], [4, 5]]
    assert [m["valid"] for m in values["membership"]] == [2, 2, 1, 1]
    assert all(m["total"] == 2 for m in values["membership"])
    assert all(q["sql"].startswith("SELECT") for q in output["data"]["bindings"]["arc"]["queries"])
    assert verify_plan(output, {"arc": store}, expected_sha256=output["sha256"]) == output
    assert before == {p: p.stat().st_mtime_ns for p in store.rglob("*")}


@pytest.mark.parametrize(("op", "expected"), [("min", 200), ("max", 600), ("sum", 1200), ("count", 3), ("mean", 400)])
def test_summary_denominators(store, op, expected):
    spec = view(store)
    layer(spec).update(where={"node_id": "a"}, summary=op, y="internal_heat_w", bin=dict(origin=0, width=10))
    data = result(spec, store)
    assert data["rows"] == [[0, 0, expected]]
    assert data["membership"] == [dict(indices=[0, 1, 2, 3], valid=3, total=4)]


def test_select_convert_and_no_gap_bridge(store):
    spec = view(store)
    layer(spec).update(where={"node_id": "b"}, window_s=[2, 4], units=dict(x="min", y="degC"))
    values = result(spec, store)
    assert values["rows"][0] == pytest.approx([5, 2 / 60, 9.85])
    assert values["indices"] == [5, 6] and values["excluded"] == 6
    spec = view(store)
    layer(spec).update(mark="line", max_gap_s=1)
    assert result(spec, store)["segments"] == [[i] for i in range(8)]
    layer(spec).update(max_gap_s=2)
    assert result(spec, store)["segments"] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    saved = plan(spec, {"arc": store})
    with closing(sqlite3.connect(store / "review/run.sqlite")) as db:
        db.execute("UPDATE spacecraft_thermal_nodes SET temperature_k=299 WHERE node_id='a'")
        db.commit()
    with pytest.raises(ValueError, match="changed"):
        verify_plan(saved, {"arc": store}, expected_sha256=saved["sha256"])


@pytest.mark.parametrize(
    "change",
    [
        {"where": {"node_id": 3}},
        {"where": {"node_id": "missing"}},
        {"transform": "rotate"},
        {"units": {"y": "m"}},
        {"units": {"x": None}},
        {"mark": "line", "max_gap_s": None},
        {"bin": None, "summary": "mean"},
        {"sql": "ATTACH 'file'"},
        {"order": "arbitrary"},
        {"summary": "mean", "bin": {"origin": 0, "width": 0}},
        {"bin": {"origin": 0, "width": 2}},
        {"group": "missing"},
        {"mark": "line", "max_gap_s": -1},
    ],
)
def test_bad_operations(store, change):
    spec = view(store)
    layer(spec).update(change)
    with pytest.raises(ValueError):
        result(spec, store)


def test_incomplete_slice_remains_query_only(store):
    with closing(sqlite3.connect(store / "review/run.sqlite")) as db:
        db.execute("DELETE FROM time_samples WHERE sample_index=1")
        db.commit()
    with pytest.raises(ValueError, match="query-only"):
        inspect_source(store)
    with ReviewWorkspace.open(store) as workspace:
        assert workspace.query("SELECT * FROM time_samples").row_count == 3
    with pytest.raises(ValueError, match="query-only"):
        inspect_source(store / "review_slice.sqlite")


def test_workflow_completion_and_summary(tmp_path):
    def build(status):
        path = tmp_path / status
        write_workflow_review(
            output_dir=path,
            workflow_type="demo",
            status=status,
            scenario_name="study",
            summary={"peak_temperature_k": 311.25, "private_note": "excluded"},
        )
        return path

    root = build("complete")
    spec = view(root)
    assert result(spec, root)["rows"] == [[0, "peak_temperature_k", 311.25]]
    assert result(spec, root)["units"] == [None, "K"]
    assert "private_note" not in json.dumps(inspect_source(root))
    with pytest.raises(ValueError, match="query-only"):
        inspect_source(build("running"))


def test_model_recovery(store):
    spec = view(store)
    spec["panels"][0]["window_s"] = [0, 2]
    with pytest.raises(ValueError, match="Move .*window_s.*layer"):
        result(spec, store)


def assessment():
    study = make_plan(
        question="Which trials exceed the limit?",
        source={"test": "synthetic"},
        requirements=[dict(id="heat", metric="peak_temp_k", units="K", limit=335, operator="less_than_or_equal")],
        trials=[dict(iteration=i, config_hash=f"{i:064x}", seed=i, sampled_parameters={}) for i in range(4)],
    )
    cases = [
        record_case(study, i, config_hash=f"{i:064x}", evidence={"peak_temp_k": v}) for i, v in enumerate([332, 338])
    ]
    cases.append(record_case(study, 2, config_hash=f"{2:064x}", error="no observation"))
    return ConfidenceEvidence(assess(study, cases), study["plan_sha256"])


def test_confidence_pin_counts_and_replay(tmp_path, capsys):
    source = assessment()
    with pytest.raises(ValueError, match="separately"):
        inspect_source(source.packet)
    with pytest.raises(ValueError, match="plan identity"):
        inspect_source(ConfidenceEvidence(source.packet, "a" * 64))
    info = inspect_source(source)
    assert info["evidence"]["counts"]["planned"] == 4
    spec = copy.deepcopy(info["example_spec"])
    layer(spec)["y"] = "margin"
    data = result(spec, source)
    assert data["rows"] == [[0, 0, 3], [1, 1, -3], [2, 2, None], [3, 3, None]]
    assert data["status"] == ["passed", "violated", "not_evaluated", "not_evaluated"]
    path = tmp_path / "assessment.json"
    path.write_text(json.dumps(source.packet))
    assert main(["inspect", str(path), "--plan-sha256", source.plan_sha256]) == 0
    assert json.loads(capsys.readouterr().out) == info
    doc = tmp_path / "view.json"
    doc.write_text(json.dumps(spec))
    assert main(["plan", str(doc), "--source", f"arc={path}", "--confidence-plan", f"arc={source.plan_sha256}"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["panels"]["samples"][0] == data
    source.packet["findings"][0]["results"][0]["margin"] = 100
    with pytest.raises(ValueError, match="replay"):
        inspect_source(source)


def test_nonzero_tolerance_ambiguity_and_no_resampling():
    path = Path(__file__).resolve().parents[2] / "examples/tracking_od/od_review.py"
    a = runpy.run_path(str(path))["forecast"]()
    b = copy.deepcopy(a)
    for sample in b["data"]["samples"]:
        sample["estimate"]["frame"]["elapsed_s"] += 1
    b["sha256"] = _digest(b["data"])
    spec = view(a)
    spec["sources"]["other"] = view(b)["sources"]["arc"]
    spec["panels"][0]["layers"].append(dict(layer(spec), source="other"))
    spec["join"] = dict(
        left="arc", right="other", key="time_s", cardinality="one_to_one", tolerance_s=1, missing="reject"
    )
    packets = dict(arc=a, other=b)
    data = plan(spec, packets)["data"]
    assert data["crosswalk"]["matched"] == 13
    assert data["panels"]["samples"][1]["rows"][0][1] == 1
    spec["join"]["tolerance_s"] = 601
    with pytest.raises(ValueError, match="Ambiguous"):
        plan(spec, packets)


def test_workflow_sqlite_series_and_manifest_drift(tmp_path):
    write_workflow_review(
        output_dir=tmp_path,
        workflow_type="validation",
        scenario_name="sample",
        tables={
            "validation_benchmarks": [
                {"benchmark_name": "alpha", "duration_s": 0.5},
                {"benchmark_name": "beta", "duration_s": 2.5},
            ]
        },
    )
    spec = view(tmp_path)
    output = plan(spec, {"arc": tmp_path})
    assert output["data"]["panels"]["samples"][0]["rows"] == [[0, "alpha", 0.5], [1, "beta", 2.5]]
    path = tmp_path / "review/workflow_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["scenario_name"] = "another"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="no longer matches"):
        inspect_source(tmp_path)
