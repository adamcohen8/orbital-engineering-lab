"""Exercise the source benchmark with an installed OGP solver and full native wheel."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def driver():
    native = pytest.importorskip("oel_rust_orbit")
    if not hasattr(native, "OGPObservationBatch"):
        pytest.skip("Fused observation batch requires the full native wheel")
    path = Path(__file__).resolve().parents[2] / "rust/oel-orbit/benchmarks/compare_ogp_od.py"
    spec = importlib.util.spec_from_file_location("compare_ogp_od", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_contract_and_real_work_counts(driver):
    raw = driver.CONTRACT.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "64b6fa22a630ef424af3d4995cf0b008ba64c75f3e857a7168adffa29dc49111"
    protocol = json.loads(raw)
    inputs = driver.observations(protocol)
    for backend in driver.BACKENDS:
        report, work = driver.audit_work(backend, inputs)
        driver.verify(report, protocol["fit"], backend)
        assert work["residual_calls"] > report["solver"]["nfev"]
        assert work["propagation_calls"] == work["batch_calls"] + work["fused_calls"]
        if backend == "rust_fused":
            assert work["fused_calls"] == work["residual_calls"]
            assert work["batch_calls"] == 2
            assert work["propagated_states"] == 121 * work["fused_calls"] + 2 * 181
        else:
            assert work["fused_calls"] == 0


def test_holdout_cannot_improve_the_fit(driver):
    protocol = json.loads(driver.CONTRACT.read_bytes())
    inputs = driver.observations(protocol)
    original = driver.run_fit("rust_fused", inputs)
    held = inputs["times_jd_utc"] > inputs["fit_until_jd_utc"]
    inputs["positions_teme_km"][held, 0] += 1.0
    changed = driver.run_fit("rust_fused", inputs)
    assert original["estimated_elements"] == changed["estimated_elements"]
    metrics = changed["state_space_metrics"]
    assert metrics["final_fit"] == original["state_space_metrics"]["final_fit"]
    assert metrics["final_holdout"]["position_rms_m"] > 999.0
    metrics["final_holdout"]["position_rms_m"] = np.nan
    with pytest.raises(RuntimeError, match="final_holdout"):
        driver.verify(changed, protocol["fit"], "rust_fused")
