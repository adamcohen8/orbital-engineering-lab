"""Installed-compatible issue, relocation, independent station checks and frozen parents."""

import json
import shutil
from copy import deepcopy

import numpy as np
import pytest

from sim.estimation import forecast_tools
from sim.orbint import investigation as c
from sim.tests.test_orbint_investigation import brief, initial


def analysis():
    model = dict(
        epoch_utc="2000-01-01T12:00:00Z",
        issue_cutoff_s=900,
        trajectory=dict(
            object_id="OEL-SAT", frame="EME2000", times_s=[901, 902, 903], states=[[6878.0, 0, 0, 0, 7, 0]] * 3
        ),
        requests=[
            dict(
                measurement_id=f"s{i}",
                time_s=i,
                kind="ground",
                available_s=0,
                station_id="S",
                station=dict(id="S", lat_deg=10.0, lon_deg=79.0, alt_km=0.0),
                components=["range_km"],
                units=["km"],
                uncertainty={"matrix": [[0.01]]},
                mask=i != 902,
                measurement_semantics="reduced_geometric",
            )
            for i in [901, 902, 903]
        ],
    )
    return dict(
        models=model,
        uncertainty=dict(common_station_sigma={"range_km": 0.01}),
        forecast=dict(cutoff_s=900, horizon_s=3, falsifier="Test the next range", limits="Geometry control only"),
    )


def test_analyst_replay_and_recalibration(tmp_path, monkeypatch):
    root = tmp_path / "parent"
    request = initial(tmp_path)
    request["analysis"] = analysis()
    request["annotations"]["claims"][0]["counterevidence"].append(
        dict(product="uncertainty", pointer="/result/forecast/covariance/0/1")
    )
    pin = c.save_investigation(root, **request)
    original = c.inspect_investigation(root)
    assert "2 of 3" in original["assessment"]
    first = c.read_product(root, pin, "models")
    assert [r["mask"] for r in first["result"]["rows"]] == [True, False, True]
    result = c.read_product(root, pin, "uncertainty")["result"]
    np.testing.assert_allclose(result["forecast"]["covariance"], [[0.0101, 0.0001], [0.0001, 0.0101]])
    assert result["metadata"]["order"] == [["s901", "range_km"], ["s903", "range_km"]]
    new = c.save_investigation(
        root, brief(), parent=pin, annotations=dict(calibration=dict(id="updated", scope="new bias", available_s=899))
    )
    assert set(c.compare_investigations(root, pin, new)["changes"]) == {
        "calibration",
        "uncertainty",
        "forecast",
        "claims",
    }
    assert c.inspect_investigation(root)["inventory"]["forecast"]["status"] == "stale"
    with pytest.raises(ValueError, match="No current"):
        c.replay_investigation(root, new)
    revised = analysis()
    revised["uncertainty"]["common_station_sigma"]["range_km"] = 0.02
    third = c.save_investigation(root, brief(), parent=new, analysis=revised)
    assert not (root / "main/000002/models.json").exists()
    assert c.read_product(root, third, "uncertainty")["result"]["forecast"]["covariance"][0][1] == pytest.approx(0.0004)
    assert c.inspect_investigation(root, revision=0) == original
    target = tmp_path / "relocated"
    c.export_investigation(root, target, pin)
    shutil.move(root, tmp_path / "archived")
    assert c.inspect_investigation(target) == original
    assert c.replay_investigation(target, pin)["verified"] == ["forecast", "models", "uncertainty"]

    def altered(history, request):
        return {"models": dict(first, result={})}

    monkeypatch.setattr(c, "_analysis", altered)
    with pytest.raises(ValueError, match="replay mismatch"):
        c.replay_investigation(target, pin)


@pytest.mark.parametrize(
    "fault",
    [
        "values",
        "record_sha256",
        "time_system",
        "time_jd_utc",
        "units",
        "available_s",
        "station",
        "cutoff",
        "object",
        "clock",
        "duplicate",
        "horizon",
        "epoch",
        "late",
        "negative",
    ],
)
def test_invalid_issue(tmp_path, fault):
    args = initial(tmp_path)
    a = analysis()
    model = a["models"]
    row = model["requests"][0]
    if fault in ("values", "record_sha256"):
        row[fault] = "evaluator"
    elif fault == "time_system":
        row[fault] = "GPS"
    elif fault == "time_jd_utc":
        row[fault] = 0
    elif fault == "units":
        row[fault] = ["m"]
    elif fault == "available_s":
        row[fault] = 901
    elif fault == "station":
        row[fault]["lat_deg"] = 5
    elif fault == "cutoff":
        model["issue_cutoff_s"] = 901
    elif fault == "object":
        model["trajectory"]["object_id"] = "other"
    elif fault == "clock":
        del row["available_s"]
    elif fault == "duplicate":
        model["requests"].append(dict(row, measurement_id="duplicate"))
    elif fault == "horizon":
        a["forecast"]["horizon_s"] = 1
    elif fault == "epoch":
        model["epoch_utc"] = "2000-01-01T11:00:00Z"
    elif fault == "late":
        args["annotations"]["calibration"] = dict(id="new", scope="station", available_s=901)
    else:
        a["uncertainty"]["common_station_sigma"]["range_km"] = -1
    with pytest.raises((KeyError, ValueError)):
        c.save_investigation(tmp_path / "record", analysis=a, **args)
    assert not (tmp_path / "record").exists()


def test_direct_engineering_cli(tmp_path, capsys):
    a = analysis()

    def cli(action, packet):
        path = tmp_path / "request.json"
        path.write_text(json.dumps(packet))
        forecast_tools.main([action, str(path)])
        return json.loads(capsys.readouterr().out)

    result = cli("predict", a["models"])
    assert result == forecast_tools.predict(a["models"])
    assert cli("propagate", dict(prediction=result, request=a["uncertainty"])) == forecast_tools.propagate(
        result, a["uncertainty"]
    )
    bad = deepcopy(result)
    bad["rows"][0]["predicted"][0] *= -1
    with pytest.raises(ValueError, match="identity"):
        forecast_tools.propagate(bad, a["uncertainty"])


@pytest.mark.parametrize("file", ["models", "uncertainty", "forecast"])
def test_interrupted_forecast(tmp_path, monkeypatch, file):
    args = initial(tmp_path)
    root = tmp_path / "record"
    pin = c.save_investigation(root, **args)
    real = c.store._write

    def stop(path, data):
        real(path, data)
        if path.name == file + ".json":
            raise InterruptedError()

    monkeypatch.setattr(c.store, "_write", stop)
    with pytest.raises(InterruptedError):
        c.save_investigation(root, brief(), parent=pin, analysis=analysis())
    assert c.inspect_investigation(root)["pin"] == pin
    monkeypatch.setattr(c.store, "_write", real)
    child = c.save_investigation(root, brief(), parent=pin, analysis=analysis())
    assert c.replay_investigation(root, child)["verification"] == "recomputed"


def test_above_horizon_independent_range_and_opposite_station():
    # WGS84 equatorial station at J2000 noon. The given Greenwich sidereal
    # angle puts this station under the positive inertial X axis.
    model = analysis()["models"]
    model["issue_cutoff_s"] = -1
    model["trajectory"].update(times_s=[0], states=[[6878.137, 0.0, 0.0, 0.0, 7.0, 0.0]])
    r = model["requests"][0]
    r.update(
        available_s=-1,
        time_s=0,
        components=["elevation_deg", "range_km"],
        units=["deg", "km"],
        uncertainty={"matrix": [[1e-6, 0], [0, 1e-4]]},
    )
    r["station"].update(lat_deg=0.0, lon_deg=79.53938163)
    model["requests"] = [r]
    above = forecast_tools.predict(model)["rows"][0]
    assert above["above_geometric_horizon"]
    assert above["predicted"][0] > 89.99
    assert above["predicted"][1] == pytest.approx(500.0, abs=1e-6)
    r["station"]["lon_deg"] -= 180
    below = forecast_tools.predict(model)["rows"][0]
    assert not below["above_geometric_horizon"]
    assert below["predicted"][1] == pytest.approx(13256.274, abs=1e-6)


def test_five_epoch_investigation(tmp_path):
    import runpy
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / "examples/tracking_od/portable_investigation.py"
    args = runpy.run_path(str(example))["request"]()
    root = tmp_path / "case"
    pin = c.save_investigation(root, **args)
    assert c.read_product(root, pin, "history")["total"] == 24
    result = c.read_product(root, pin, "models")["result"]
    assert result["summary"]["predicted"] == result["summary"]["below_horizon"] == 5
    assert c.replay_investigation(root, pin)["verification"] == "recomputed"
