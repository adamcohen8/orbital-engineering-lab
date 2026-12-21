"""Open development controls for scientific view planning."""

import copy
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.review import od
from sim.review.visualization import inspect_source, main, plan, verify_plan


@pytest.fixture(scope="module")
def example():
    path = Path(__file__).resolve().parents[2] / "examples/tracking_od/od_review.py"
    return runpy.run_path(str(path))["forecast"]()


def revision(packet, *, omit=(), no_reference=(), **changes):
    data = copy.deepcopy(packet["data"])
    data.update(changes)
    for i in no_reference:
        data["samples"][i]["reference_position_km"] = None
    data["samples"] = [r for i, r in enumerate(data["samples"]) if i not in omit]
    return dict(data=data, sha256=od._digest(data))


def specification(packet):
    return dict(
        schema="oel.visualization.v1",
        sources={"arc": dict(table="position", sha256=packet["sha256"])},
        layout=dict(columns=1),
        outputs=["png"],
        panels=[
            dict(
                id="comparison",
                type="cartesian",
                layers=[dict(mark="point", source="arc", x="time_s", y=y) for y in ("Position error", "RSS sigma")],
            )
        ],
    )


def paired(a, b):
    spec = specification(a)
    spec["sources"]["other"] = dict(table="position", sha256=b["sha256"])
    spec["panels"][0]["layers"][1]["source"] = "other"
    spec["join"] = dict(
        left="arc", right="other", key="time_s", cardinality="one_to_one", tolerance_s=0, missing="retain"
    )
    return spec, {"arc": a, "other": b}


def test_open_forecast_control(example, monkeypatch):
    from sim.estimation.od_dynamics import CircularEarthMoon

    monkeypatch.setattr(CircularEarthMoon, "transition", lambda *args: pytest.fail("propagation"))
    metadata = inspect_source(example)["evidence"]
    assert metadata["sampling"]["step_s"] == 600
    assert metadata["frame"]["axes"] == "rotating"
    assert metadata["source_sha256"] == example["data"]["source_sha256"]
    fields = metadata["tables"]["position"]["fields"]
    assert fields["Position error"]["unit"] == "m"
    assert "no coverage guarantee" in fields["RSS sigma"]["definition"]
    spec = specification(example)
    spec["sources"]["limits"] = dict(table="margins", sha256=example["sha256"])
    spec["panels"].append(
        dict(id="limits", type="cartesian", layers=[dict(source="limits", mark="point", x="case", y="margin")])
    )
    saved = plan(spec, {"arc": example, "limits": example})
    panels = saved["data"]["panels"]
    errors, sigma = panels["comparison"]
    for i, row in enumerate(example["data"]["samples"]):
        est = row["estimate"]
        error = 1000 * np.linalg.norm(np.subtract(est["state"][:3], row["reference_position_km"]))
        rss = 1000 * np.sqrt(np.trace(np.array(est["covariance"])[:3, :3]))
        assert errors["rows"][i] == pytest.approx([i, i * 600, error], rel=0, abs=1e-10)
        assert sigma["rows"][i] == pytest.approx([i, i * 600, rss], rel=0, abs=1e-10)
    assert [t for _, t, v in errors["rows"] if v <= 200] == list(range(0, 6001, 600))
    assert len(panels["limits"][0]["rows"]) == 5
    for i, label, margin in panels["limits"][0]["rows"]:
        assert label == f"{i * 30} min"
        assert margin == pytest.approx(200 - errors["rows"][i * 3][2], abs=1e-10)


def test_null_reference_and_unmatched_epoch(example):
    other = revision(example, omit=[2], no_reference=[3])
    spec, packets = paired(example, other)
    spec["panels"][0]["layers"][1]["y"] = "Position error"
    data = plan(spec, packets)["data"]
    assert data["bindings"]["other"]["sampling"]["step_s"] is None
    assert data["crosswalk"]["rows"][2:4] == [[1200, 2, None], [1800, 3, 2]]
    assert [data["crosswalk"][k] for k in ("matched", "left_only", "right_only")] == [12, 1, 0]
    layer = data["panels"]["comparison"][1]
    assert (layer["visible"], layer["missing"]) == (11, 1)
    assert layer["rows"][2] == [2, 1800, None]
    spec["join"]["missing"] = "reject"
    with pytest.raises(ValueError, match="Unmatched"):
        plan(spec, packets)
    del spec["join"]
    with pytest.raises(ValueError, match="explicit epoch"):
        plan(spec, packets)


@pytest.mark.parametrize(
    "change", ["frame", "reference", "object_id", "direction", "duplicate", "cardinality", "tolerance_s"]
)
def test_reject_unsafe_pair(example, change):
    other = revision(example, omit=[1])
    if change == "frame":
        for row in other["data"]["samples"]:
            row["estimate"]["frame"]["axes"] = "inertial"
    elif change in ("reference", "object_id", "direction"):
        other["data"][change] = "geometric"
    elif change == "duplicate":
        other = revision(example)
    other["sha256"] = od._digest(other["data"])
    spec, packets = paired(example, other)
    if change in ("cardinality", "tolerance_s"):
        spec["join"][change] = True
    with pytest.raises(ValueError, match="Incompatible|Duplicate|one_to_one"):
        plan(spec, packets)


def test_recheck_detached_plan_and_sources(example):
    spec = specification(example)
    saved = plan(spec, {"arc": example})
    expected = saved["sha256"]
    spec["layout"]["columns"] = 4
    assert verify_plan(saved, {"arc": example}, expected_sha256=expected) == saved
    with pytest.raises(ValueError, match="changed"):
        verify_plan(saved, {"arc": revision(example, omit=[0])}, expected_sha256=expected)
    with pytest.raises(ValueError, match="declared sources"):
        verify_plan(saved, {}, expected_sha256=expected)
    saved["data"]["panels"]["comparison"][0]["rows"][0][2] = 0
    with pytest.raises(ValueError, match="digest"):
        verify_plan(saved, {"arc": example}, expected_sha256=expected)
    saved["sha256"] = od._digest(saved["data"])
    with pytest.raises(ValueError, match="no longer reproduces"):
        verify_plan(saved, {"arc": example}, expected_sha256=saved["sha256"])


def test_scope_and_limits(example):
    spec = specification(example)
    missing = revision(example, no_reference=range(13))
    with pytest.raises(ValueError, match="compatible fields"):
        plan(specification(missing), {"arc": missing})
    with pytest.raises(ValueError, match="digest"):
        inspect_source(dict(example, sha256="a" * 64))
    with pytest.raises(ValueError, match="Expected fields"):
        plan(dict(spec, script="ignored"), {"arc": example})
    with pytest.raises(ValueError, match="Expected fields"):
        plan(dict(spec, sources={"arc": dict(spec["sources"]["arc"], path="elsewhere")}), {"arc": example})
    spec["panels"][0]["layers"] *= 9
    with pytest.raises(ValueError, match="at most"):
        plan(spec, {"arc": example})


def test_cli_inspection_plan_and_replay(example, tmp_path, capsys):
    path, doc, receipt = [tmp_path / name for name in ("input", "spec", "saved")]
    path.write_text(json.dumps(example))
    doc.write_text(json.dumps(specification(example)))
    assert main(["inspect", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["capabilities"]["render"]
    sources = ["--source", f"arc={path}"]
    assert main(["plan", str(doc), *sources]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert set(tmp_path.iterdir()) == {path, doc}
    receipt.write_text(json.dumps(saved))
    assert main(["verify", str(receipt), "--sha256", saved["sha256"], *sources]) == 0
    assert json.loads(capsys.readouterr().out)["verified"]
    for argv in (["plan", str(doc), *sources, *sources], ["inspect", str(tmp_path / "missing")]):
        with pytest.raises(SystemExit, match="2"):
            main(argv)
    path.write_text('{"key":1,"key":2}')
    with pytest.raises(SystemExit, match="2"):
        main(["inspect", str(path)])
    assert "Duplicate JSON key" in capsys.readouterr().err


def test_discovery_and_window(example):
    spec = inspect_source(example)["example_spec"]
    sources = {"arc": example}
    assert plan(spec, sources)["data"]["resources"]["row_slots"] == 13
    layer = spec["panels"][0]["layers"][0]
    layer["window_s"] = [600, 1200]
    result = plan(spec, sources)["data"]["panels"]["samples"][0]
    assert result["excluded"] == 11
    assert [r[:2] for r in result["rows"]] == [[1, 600], [2, 1200]]
    for window in ([False, 1], [0, float("inf")], [900, 850], [1, 599]):
        layer["window_s"] = window
        with pytest.raises(ValueError, match="window_s|No available"):
            plan(spec, sources)
