"""Replay-free review of continuous and ideal multi-body OD evidence."""

import copy
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.review.od import _digest, compare, describe, from_issued, main, read_packet, verify
from sim.review.od_plots import render, series, verify_figures

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/tracking_od"


@pytest.fixture(scope="module")
def packet():
    return runpy.run_path(str(EXAMPLES / "od_review.py"))["forecast"]()


def test_review_without_replay(packet, tmp_path, monkeypatch):
    from sim.estimation.od_dynamics import CircularEarthMoon

    monkeypatch.setattr(CircularEarthMoon, "transition", lambda *a: pytest.fail("solver called"))
    path = tmp_path / "review.json"
    path.write_text(json.dumps(packet))
    restored = read_packet(path)
    assert "barycenter · rotating" in describe(restored)
    assert main(["verify", str(path), "--sha256", packet["sha256"]]) == 0
    assert main(["inspect", str(path)]) == 0
    assert main(["compare", str(path), str(path)]) == 0
    assert all(d["position_m"] == 0 for d in compare(restored, packet)["differences"])
    with pytest.raises(ValueError, match="digest"):
        verify(restored, "0" * 64)
    restored["data"]["samples"][0]["estimate"]["state"][0] += 10
    with pytest.raises(ValueError, match="digest"):
        verify(restored)
    path.write_text('{"data":1,"data":2}')
    with pytest.raises(ValueError, match="Duplicate"):
        read_packet(path)


@pytest.mark.parametrize(
    "field,value", [("origin", "Earth"), ("time_scale", "UTC"), ("axes", "J2000"), ("epoch", ""), ("elapsed_s", True)]
)
def test_frame_corruption(packet, field, value):
    other = copy.deepcopy(packet)
    other["data"]["samples"][0]["estimate"]["frame"][field] = value
    other["sha256"] = _digest(other["data"])
    with pytest.raises(ValueError):
        verify(other)


@pytest.mark.parametrize("origin", ["NAIF:499", "NAIF:10"])
def test_planetary_labels_and_comparison(packet, origin):
    other = copy.deepcopy(packet)
    for row in other["data"]["samples"]:
        row["estimate"]["frame"].update(
            origin=origin,
            axes="J2000",
            epoch="2451545.0",
            time_scale="UTC JD anchor + TT seconds",
            provenance="metadata fixture",
        )
    other["sha256"] = _digest(other["data"])
    assert origin in describe(other)
    with pytest.raises(ValueError, match="frames"):
        compare(packet, other)


def test_plotted_series(packet, tmp_path):
    other = copy.deepcopy(packet)
    other["data"]["schedules"] = [
        dict(case="a", cost_s=20, error_m=300, feasible=False),
        dict(case="b", cost_s=40, error_m=190, feasible=True),
    ]
    other["sha256"] = _digest(other["data"])
    plots = render(other, tmp_path / "plots")
    figures = plots["figures"]
    assert verify_figures(other, tmp_path / "plots") == 4
    (tmp_path / "plots" / "position.png").write_bytes(b"bad")
    with pytest.raises(ValueError, match="image changed"):
        verify_figures(other, tmp_path / "plots")
    for table in series(other):
        row = figures[table + ".png"]
        assert row["table_sha256"] == _digest(series(other)[table])
        assert row["quality"]["automated_status"] == "passed"
    assert "pareto_frontier.png" in figures
    for sample, row in zip(packet["data"]["samples"], figures["position.png"]["rows"], strict=True):
        est = sample["estimate"]
        assert row["RSS sigma"] == pytest.approx(1000 * np.sqrt(np.trace(np.array(est["covariance"])[:3, :3])))
        delta = np.subtract(est["state"][:3], sample["reference_position_km"])
        assert row["Position error"] == pytest.approx(1000 * np.linalg.norm(delta))


def test_issued_report(tmp_path):
    from sim.pro_tracking_od.continuous import run_continuous_tracking_od

    raw = runpy.run_path(str(EXAMPLES / "maneuver_tracking.py"))["maneuver_problem"]()
    report = run_continuous_tracking_od(raw, tmp_path)
    issued = from_issued(tmp_path)
    assert len(verify(issued)["samples"]) == len(report["holdout"])
    assert all(row["decision"] == "withheld" for row in issued["data"]["observations"])
    for epoch in report["holdout"]:
        rows = [r for r in issued["data"]["observations"] if r["time_s"] == epoch["time_s"]]
        expected = epoch["innovation"] / np.sqrt(np.diag(epoch["innovation_covariance"]))
        np.testing.assert_allclose([r["normalized"] for r in rows], expected)
    assert compare(from_issued(tmp_path, "filtered"), from_issued(tmp_path, "smoothed"))["differences"]
