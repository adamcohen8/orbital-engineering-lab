import json
import shutil
from copy import deepcopy

import pytest

from examples.engineering_confidence.imaging import extract, study
from sim.analysis.scheduled_resources import inspect_scheduled_resource_artifacts


def test_fixed_windows_and_storage_replay(tmp_path):
    result = study("run", tmp_path)
    assert study("verify", tmp_path) == result
    assert result["decision"] == "descriptive" and result["lower_bound"] is None
    assert result["counts"]["passed"] == 1 and result["counts"]["failed"] == 3
    ample, power, thermal, deadline = [c["evidence"] for c in result["cases"]]
    produced = ample["produced_bytes"]
    assert produced == ample["delivered_bytes"] > 90_000_000
    for interrupted in [thermal, power]:
        assert interrupted["produced_bytes"] == interrupted["delivered_bytes"] == 0
        assert any(a["kind"] == "observation" and a["disposition"] == "interrupted" for a in interrupted["activities"])
    assert deadline["produced_bytes"] == deadline["final_storage_bytes"] == produced
    assert deadline["delivered_bytes"] == 0
    assert all(c["evidence"]["residual_bytes"] == 0 for c in result["cases"])
    checks = {c["id"]: c for c in result["checks"]}
    assert checks["accounting"]["status"] == "passed" and checks["all-windows"]["counterexamples"] == [1, 2, 3]
    assert checks["power-delta"]["observed"] == produced and checks["reliability"]["status"] == "inconclusive"

    path = tmp_path / "assessment.json"
    saved = json.loads(path.read_text())
    saved["checks"][0]["status"] = "violated"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        study("verify", tmp_path)


def test_storage_rejects_missing_inconsistent_or_unearned_credit(tmp_path):
    study("run", tmp_path)
    original = inspect_scheduled_resource_artifacts(tmp_path / "scheduled_resources" / "unconstrained")
    for edit in (
        lambda p: p["summary"].update(final_storage_bytes=1),
        lambda p: p["summary"].update(initial_storage_bytes=1),
        lambda p: p["activities"][0].update(disposition="interrupted"),
        lambda p: p["activities"][1].update(served_duration_s=12),
        lambda p: p["deliveries"].clear(),
        lambda p: p["deliveries"].append(p["deliveries"][0]),
        lambda p: p["deliveries"][0].update(delivery_time_s=99),
        lambda p: p["deliveries"][0].update(produced_bytes=float("nan")),
    ):
        raw = deepcopy(original)
        edit(raw)
        with pytest.raises(ValueError):
            extract(raw)
    path = tmp_path / "summary.json"
    index = json.loads(path.read_text())
    rows = index["resource_assessments"]
    rows["power_limited"] = rows["unconstrained"]
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="different case"):
        study("verify", tmp_path)
    # Even relabeling both the packet directory and its index entry must fail.
    directory = tmp_path / "scheduled_resources"
    (directory / "power_limited").rename(tmp_path / "power")
    (directory / "unconstrained").rename(directory / "power_limited")

    shutil.copytree(directory / "power_limited", directory / "unconstrained")
    with pytest.raises(ValueError, match="configuration differs"):
        study("verify", tmp_path)
