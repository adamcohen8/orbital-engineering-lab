import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

from sim.orbint.investigation import export_investigation, read_product, save_investigation
from sim.orbint.investigation_observability import forecast_observability, verify_forecast_observability


def make(root, visible=True):
    m = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/portable_investigation.py"))
    pin = save_investigation(root, **m["request"](visible=visible))
    meta = read_product(root, pin, "uncertainty")["result"]["metadata"]
    # Constant range bias and increasing drift. Angle sensitivities are zero.
    design = dict(
        row_ids=meta["order"],
        row_units=meta["units"],
        parameter_names=["bias", "drift"],
        parameter_units=["km", "km/min"],
        nuisance_names=["bias"],
        model=dict(family="station linear drift"),
        design=[[1.0, i // 3 + 1.0] if row[1] == "range_km" else [0.0, 0.0] for i, row in enumerate(meta["order"])],
    )
    return pin, design


def test_visible_planning_replays_after_relocation(tmp_path):
    root = tmp_path / "original"
    pin, design = make(root)
    receipt = forecast_observability(root, pin, design)
    data = receipt["data"]
    assert not data["measured_properties_established"]
    assert data["result"]["data_only"]["individually_supported_parameters"] == ["drift"]
    copy = tmp_path / "copy"
    export_investigation(root, copy, pin)
    assert verify_forecast_observability(copy, pin, json.loads(json.dumps(receipt)), expected_sha256=receipt["sha256"])
    for field in ("row_ids", "row_units"):
        altered = deepcopy(design)
        altered[field].reverse()
        with pytest.raises(ValueError, match="exact forecast"):
            forecast_observability(root, pin, altered)
    with pytest.raises(ValueError, match="owns"):
        forecast_observability(root, pin, dict(design, measurement_covariance=[1] * 15))
    changed = deepcopy(receipt)
    changed["data"]["design"]["design"][2][0] = 0.0
    with pytest.raises(ValueError, match="digest"):
        verify_forecast_observability(root, pin, changed, expected_sha256=receipt["sha256"])


def test_no_observability_from_negative_elevations(tmp_path):
    pin, design = make(tmp_path, False)
    with pytest.raises(ValueError, match="visible"):
        forecast_observability(tmp_path, pin, design)
