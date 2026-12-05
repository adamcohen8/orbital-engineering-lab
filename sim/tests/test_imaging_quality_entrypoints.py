from __future__ import annotations

import json
import sys
import types

from sim.review import derive_imaging_intervals, imaging_cli, query_imaging_intervals


def _install_quality_stub(monkeypatch):
    calls = []
    module = types.ModuleType("sim.imaging.quality_api")

    def derive(run_dir, product_dir, request, *, output_dir=None):
        calls.append(("derive", run_dir, product_dir, request, output_dir))
        return {"product_dir": output_dir, "status": "complete"}

    def query(product_dir, **kwargs):
        calls.append(("query", product_dir, kwargs))
        return {"status": "complete", "cell": kwargs.get("cell_index"), "map": kwargs.get("cell_index") is None and kwargs.get("latitude_deg") is None}

    module.derive_imaging_intervals = derive
    module.query_imaging_intervals = query
    monkeypatch.setitem(sys.modules, "sim.imaging.quality_api", module)
    return calls


def test_quality_facade_delegates_request_without_rewriting(monkeypatch):
    calls = _install_quality_stub(monkeypatch)
    request = {
        "thresholds": {"coarser_axis_m": 1.0, "snr_db": 10.0},
        "resolution_criterion": "fwhm",
        "ground_resolution_convention": "range_projection",
        "start_s": 0.0,
        "end_s": 100.0,
        "include_end_gaps": False,
        "cadence_s": 1.0,
        "tolerance_s": 1.0e-3,
        "max_evaluations": 1000,
    }

    result = derive_imaging_intervals("run", "parent", request, output_dir="child")
    queried = query_imaging_intervals("child", latitude_deg=34.2, longitude_deg=-119.4)

    assert result["status"] == "complete"
    assert queried["status"] == "complete"
    assert calls[0] == ("derive", "run", "parent", request, "child")
    assert calls[1] == (
        "query", "child", {"latitude_deg": 34.2, "longitude_deg": -119.4, "altitude_km": 0.0, "cell_index": None}
    )


def test_quality_query_rejects_partial_and_conflicting_selectors(monkeypatch):
    _install_quality_stub(monkeypatch)
    assert imaging_cli.main(["quality-query", "product", "--json"]) == 0

    assert imaging_cli.main([
        "quality-query", "product", "--latitude-deg", "34.2", "--json",
    ]) == 2

    assert imaging_cli.main([
        "quality-query", "product", "--cell-index", "4",
        "--latitude-deg", "34.2", "--longitude-deg", "-119.4", "--json",
    ]) == 2


def test_quality_query_without_spatial_selector_returns_global_map(monkeypatch, capsys):
    calls = _install_quality_stub(monkeypatch)
    assert imaging_cli.main(["quality-query", "product", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["map"] is True
    assert calls[-1] == (
        "query", "product", {"latitude_deg": None, "longitude_deg": None, "altitude_km": 0.0, "cell_index": None}
    )


def test_quality_cli_derives_and_queries_json(monkeypatch, tmp_path, capsys):
    calls = _install_quality_stub(monkeypatch)
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps({
        "imaging_request": {"object_id": "satellite_a", "payload": {"mode": "stripmap"}},
        "thresholds": {"coarser_axis_m": 1.0, "snr_db": 10.0},
    }), encoding="utf-8")

    assert imaging_cli.main([
        "quality-derive", "run", "-", "--output-dir", "out",
        "--request-file", str(request_path), "--json",
    ]) == 0
    assert imaging_cli.main([
        "quality-query", "product", "--cell-index", "7", "--json",
    ]) == 0
    output = capsys.readouterr().out
    assert '"product_dir": "out"' in output
    assert '"cell": 7' in output
    assert calls[0][0] == "derive"
    assert calls[0][2] is None
    assert calls[0][3]["imaging_request"]["object_id"] == "satellite_a"
    assert calls[1][0] == "query"
