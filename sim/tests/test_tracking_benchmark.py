import copy
import json

import numpy as np
import pytest

from sim.estimation.tracking_benchmark import compare_tracking_benchmarks


def packet():
    return dict(
        producer="test",
        version="1",
        origin="499",
        axes="J2000",
        time_scale="TDB",
        epoch="J2000",
        case="arc_1",
        samples=[
            dict(kind="state_km_km_s", epoch_s=1, channel="orbit", value=[1, 2, 3, 4, 5, 6]),
            dict(kind="covariance_km_km_s", epoch_s=2, channel="posterior", value=np.eye(6).tolist()),
            dict(kind="doppler_hz", epoch_s=3, channel="station-A", value=123),
            dict(kind="acceleration_km_s2", epoch_s=1, channel="gravity", value=[1, 2, 3]),
        ],
    )


def test_aligned_numeric_comparisons():
    a = packet()
    b = copy.deepcopy(a)
    b["producer"] = "control"
    b["samples"][0]["value"] = [4, 6, 3, 4, 5, 4]
    b["samples"][1]["value"][0][0] = 0.25
    b["samples"][2]["value"] = 126
    b["samples"].reverse()
    a.update(runtime_s=2.0, platform="local")
    report = compare_tracking_benchmarks(a, b)
    assert json.loads(json.dumps(report)) == report
    groups = {r["kind"]: r["metrics"] for r in report["comparisons"]}
    assert groups["state_km_km_s"]["position_km"]["rms"] == 5
    assert groups["state_km_km_s"]["velocity_km_s"]["rms"] == 2
    assert groups["covariance_km_km_s"] == dict(min_variance_ratio=1.0, max_variance_ratio=4.0)
    assert groups["doppler_hz"]["signed_mean"] == -3
    assert groups["acceleration_km_s2"]["max_absolute"] == 0
    assert report["candidate"]["samples_sha256"] != report["reference"]["samples_sha256"]


@pytest.mark.parametrize("name", ["axes", "origin", "epoch", "case", "time_scale"])
def test_contract(name):
    with pytest.raises(ValueError, match=name):
        compare_tracking_benchmarks(packet(), dict(packet(), **{name: "changed"}))


@pytest.mark.parametrize(
    "key,value",
    [
        ("kind", "range_m"),
        ("channel", "station-B"),
        ("value", np.nan),
        ("epoch_s", 2),
        ("value", ["1"]),
        ("epoch_s", True),
    ],
)
def test_bad_or_unpaired_samples(key, value):
    b = packet()
    b["samples"][2][key] = value
    with pytest.raises(ValueError):
        compare_tracking_benchmarks(packet(), b)


def test_refuse_incomplete_duplicate_and_invalid_covariance():
    b = packet()
    b["samples"].pop()
    with pytest.raises(ValueError, match="identities"):
        compare_tracking_benchmarks(packet(), b)
    b["samples"].append(b["samples"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        compare_tracking_benchmarks(packet(), b)
    b = packet()
    b["samples"][1]["value"][0][0] = -1
    with pytest.raises(ValueError, match="positive definite"):
        compare_tracking_benchmarks(packet(), b)
