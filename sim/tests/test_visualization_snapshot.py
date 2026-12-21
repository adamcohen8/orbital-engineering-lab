"""Open synthetic controls for revision, selection and disclosure semantics."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from sim.review.od import _digest
from sim.review.visual_snapshot import CLOCKS, make_snapshot
from sim.review.visualization import _document, inspect_source, main, plan, verify_plan

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/tracking_od"
VIEW = EXAMPLE / "linked_view.yaml"


@pytest.fixture
def source():
    return runpy.run_path(str(EXAMPLE / "linked_evidence.py"))["fixtures"]()


@pytest.fixture
def spec():
    return _document(VIEW)


def test_public_spec_round_trip(spec, source, tmp_path, capsys, monkeypatch):
    from sim.estimation.od_dynamics import CircularEarthMoon

    monkeypatch.setattr(CircularEarthMoon, "propagate", lambda *a: pytest.fail("Unexpected physics"))
    spec.update(
        style=dict(theme="dark"),
        camera=dict(azimuth_deg=10, elevation_deg=-30, projection="orthographic"),
        interactions=["select", "inspect", "seek"],
    )
    saved = plan(spec, source)
    data = saved["data"]
    assert data["spec"] == spec
    assert data["selection"]["members"] == {
        "a": {"tracks": [0, 1, 2], "errors": [0, 1, 2]},
        "b": {"tracks": [3, 4, 5], "errors": [3, 4, 5]},
    }
    geom = data["panels"]["geometry"][0]
    assert geom["rows"] == [
        [0, 100, 10, 0],
        [1, 100, 10, 1],
        [2, 100, 10, 2],
        [3, 90, -10, 0],
        [4, 90, -10, 1],
        [5, 90, -10, 2],
    ]
    assert geom["groups"] == geom["highlight"] == ["a"] * 3 + ["b"] * 3
    assert geom["color"] == ["A"] * 3 + ["B"] * 3
    assert geom["segments"] == [[0, 1, 2], [3, 4, 5]]
    scores = data["panels"]["prediction"][0]
    assert scores["rows"] == [[0, 0, 0.4], [1, 60, 0.4], [2, 120, None], [3, 0, 0.1], [4, 60, 0.1], [5, 120, None]]
    assert scores["segments"] == [[0, 1], [3, 4]]
    assert scores["status"] == ["scored", "scored", "pending"] * 2
    assert data["resources"]["row_slots"] == 12
    assert verify_plan(json.loads(json.dumps(saved)), source, expected_sha256=saved["sha256"]) == saved
    argv = []
    for name, packet in source.items():
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(packet))
        argv.extend(["--source", f"{name}={path}"])
    assert main(["plan", str(VIEW), *argv]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output == plan(_document(VIEW), source)
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize(
    ("clock", "expected"), list(zip(CLOCKS, ([0, 60, 120], [100], [90], ["issued_03"], [0, 60, 120], [3]), strict=True))
)
def test_clock_domain(spec, source, clock, expected):
    spec["clock"]["field"] = clock
    assert plan(spec, source)["data"]["timeline"]["ticks"] == expected


def rehash(packet):
    packet["sha256"] = _digest(packet["data"])


def test_future_invariance_and_pending_disclosure(source, spec):
    original = source["errors"]["data"]
    args = {k: v for k, v in original.items() if k not in ("schema", "rows", "status")}
    rows = [{k: v for k, v in r.items() if k != "status"} for r in original["rows"]]
    for r in rows:
        if r["horizon_s"] == 120:
            r.update(scored_error_km=9182.75, scored_at_s=125)
    rows.append(dict(rows[0], candidate_id="hidden_member", available_s=200, scored_at_s=210))
    projected = make_snapshot(**args, rows=rows)
    assert projected == source["errors"]
    assert "hidden_member" not in json.dumps(inspect_source(projected))
    assert "9182.75" not in json.dumps(plan(spec, source))
    later = make_snapshot(**dict(args, cutoff_s=250, mode="retrospective"), rows=rows)
    assert later["data"]["rows"][2]["scored_error_km"] == 9182.75
    assert inspect_source(later)["evidence"]["role"] == "retrospective"
    source["errors"] = later
    with pytest.raises(ValueError, match="Incompatible"):
        plan(spec, source)


@pytest.mark.parametrize("field", ["truth", "available_s", "scored_error_km", "status"])
def test_even_resealed_restricted_rows_are_rejected(source, field):
    packet = source["errors"]
    packet["data"]["rows"][2][field] = "scored" if field == "status" else 888
    rehash(packet)
    with pytest.raises(ValueError, match="restricted"):
        inspect_source(packet)


@pytest.mark.parametrize(
    "case",
    [
        "schema",
        "mark",
        "rotation",
        "constants",
        "frame",
        "revision",
        "receipt",
        "duplicate",
        "units",
        "output",
        "clock",
        "inputs",
        "style",
        "overlay",
    ],
)
def test_bad_bindings(case, source, spec):
    geometry = spec["panels"][0]
    forecast = spec["panels"][1]
    packet = source["tracks"]
    if case == "schema":
        spec["schema"] = "other"
    elif case == "mark":
        geometry["layers"][0]["mark"] = "custom_code"
    elif case == "rotation":
        geometry["frame"] = "inertial"
    elif case == "constants":
        packet["data"]["constants"]["mass_ratio"] = 0.01
    elif case == "frame":
        packet["data"]["frame"]["epoch"] = "different"
    elif case == "revision":
        spec["sources"]["errors"]["revision"] = "issued_02"
    elif case == "receipt":
        packet["data"]["receipt_s"] = 110
    elif case == "duplicate":
        packet["data"]["rows"].append(packet["data"]["rows"][0])
    elif case == "units":
        forecast["layers"][0]["units"] = {"y": "s"}
    elif case == "output":
        spec["outputs"] = ["html", "exe"]
    elif case == "clock":
        spec["clock"]["mode"] = "retrospective"
    elif case == "inputs":
        spec["sources"]["tracks"]["path"] = "/unexpected"
    elif case == "style":
        geometry["layers"][0]["style"] = {"color": "eval(1)"}
    else:
        spec["join"] = dict(
            left="tracks", right="errors", key="candidate_id", tolerance_s=0, missing="retain", cardinality="one_to_one"
        )
    rehash(packet)
    with pytest.raises(ValueError):
        plan(spec, source)


def test_source_mutation_after_issue(source, spec):
    saved = plan(spec, source)
    source["tracks"]["data"]["rows"][0]["x_km"] = 999
    rehash(source["tracks"])
    with pytest.raises(ValueError, match="reproduces"):
        verify_plan(saved, source, expected_sha256=saved["sha256"])


def test_identity_join_and_masks(source, spec):
    for packet in source.values():
        packet["data"]["rows"] = packet["data"]["rows"][::3]
        rehash(packet)
    spec["join"] = dict(
        left="tracks", right="errors", key="candidate_id", tolerance_s=0, missing="retain", cardinality="one_to_one"
    )
    source["errors"]["data"]["rows"].reverse()
    rehash(source["errors"])
    assert plan(spec, source)["data"]["crosswalk"]["rows"] == [["a", 0, 1], ["b", 1, 0]]


@pytest.mark.parametrize("raw", ["a: 1\na: 2", "x: &a 3\ny: *a", "!!python/object:os.system {}"])
def test_yaml_data_only(raw, tmp_path):
    doc = tmp_path / "invalid.yaml"
    doc.write_text(raw)
    with pytest.raises(ValueError):
        _document(doc)


def test_all_pending(source):
    packet = deepcopy(source["errors"])
    packet["data"]["rows"] = packet["data"]["rows"][2::3]
    rehash(packet)
    view = inspect_source(packet)["example_spec"]
    values = plan(view, {"arc": packet})["data"]["panels"]["samples"][0]
    assert values["visible"] == 0 and values["status"] == ["pending", "pending"]


def test_early_score_and_late_availability(source):
    packet = source["errors"]
    packet["data"]["rows"][1]["scored_at_s"] = 59
    rehash(packet)
    with pytest.raises(ValueError, match="realization"):
        inspect_source(packet)
    data = packet["data"]
    args = {k: v for k, v in data.items() if k not in ("schema", "rows", "status")}
    delayed = dict(candidate_id="late", family="A", available_s=40, horizon_s=60, scored_at_s=115, scored_error_km=87.1)
    projected = make_snapshot(**args, rows=[delayed])
    assert projected["data"]["rows"][0]["status"] == "pending"
    assert "87.1" not in json.dumps(projected)
    with pytest.raises(ValueError, match="issuance"):
        make_snapshot(**dict(args, issued_s=105), rows=[delayed])
