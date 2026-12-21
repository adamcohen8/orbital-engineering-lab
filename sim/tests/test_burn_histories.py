"""Bounded event timing and absolute-scale removal with OEL mass flow."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from sim.orbint.__main__ import main
from sim.orbint.burn_histories import infer_burns, verify_burns
from sim.orbint.delivery import _seal

generate = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/burn_histories.py"))[
    "generate"
]


def test_timing_and_absolute_scale_require_different_data():
    dense = infer_burns(generate())["data"]
    sparse = infer_burns(generate(sparse=True, telemetry=False))["data"]
    assert dense["supported_windows_s"] == [[60.0, 100.0]]
    assert sparse["compatible_histories"] == ["continuous", "pulsed"]
    assert sparse["supported_windows_s"] is None
    assert sparse["mass_history_kg"] is sparse["thrust_N"] is None
    assert sparse["scale_family"] and not sparse["intent_established"]
    assert sparse["integrated_dv_m_s"] == pytest.approx([0.08000148] * 2, abs=1e-7)
    assert dense["mass_history_kg"][0][0] > dense["mass_history_kg"][-1][0]
    assert dense["thrust_N"][0] < 0.2 < dense["thrust_N"][1]
    scaled = generate()
    scaled["mass_telemetry"].update(initial_mass_kg=200.0, sigma_kg=1.0)
    alt = infer_burns(scaled)["data"]
    assert alt["integrated_dv_m_s"] == pytest.approx(dense["integrated_dv_m_s"])
    assert alt["thrust_N"] == pytest.approx([2 * x for x in dense["thrust_N"]])


def test_inadequate_or_edge_no_release():
    q = generate()
    q["acceleration_grid_m_s2"] = [0.0, 0.001, 0.002]
    assert "grid_edge_or_passive" in infer_burns(q)["data"]["limitations"]
    q = generate()
    q["states"][-1][0] += 1.0
    bad = infer_burns(q)["data"]
    assert "inadequate_fit" in bad["limitations"]
    assert bad["integrated_dv_m_s"] is None
    q["histories"]["continuous"] = [[60.0, 80.0], [70.0, 100.0]]
    with pytest.raises(ValueError, match="disjoint"):
        infer_burns(q)


def test_burn_replay_cli(tmp_path, capsys):
    q = generate()
    path = tmp_path / "request.json"
    report = tmp_path / "receipt.json"
    path.write_text(json.dumps(q))
    main(["properties", "burns", str(path)])
    result = json.loads(capsys.readouterr().out)
    report.write_text(json.dumps(result))
    main(["verify-properties", "burns", str(path), str(report), "--sha256", result["sha256"]])
    assert json.loads(capsys.readouterr().out)["verified"]
    altered = deepcopy(result["data"])
    del altered["observability"]["continuous"]
    forged = _seal(altered)
    with pytest.raises(ValueError, match="replay"):
        verify_burns(q, forged, expected_sha256=forged["sha256"])
