"""Causal first joint B/U1/U2 increment for the public reduced pass."""

from __future__ import annotations

import json
import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest

from sim.estimation.augmented_dynamics import canonical_digest
from sim.interchange.ccsds_tdm import read_tdm_kvn

ROOT = Path(__file__).resolve().parents[2]
TDM = ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm"


example = runpy.run_path(str(TDM.with_name("portable_pass.py")))
generate = example["generate"]


def test_generate_is_causal_and_retains_shared_u2_covariance() -> None:
    packet = generate()
    assert packet["schema"] == example["SCHEMA"]
    assert packet["issue_cutoff_s"] == 420.0
    assert packet["sha256"] == canonical_digest({k: v for k, v in packet.items() if k != "sha256"})

    history = packet["history"]
    assert history["data"]["mode"] == "declared_delivery_cutoff"
    assert history["data"]["cutoff_s"] == 420.0
    assert history["data"]["counts"] == {"unique": 24}
    assert len(history["data"]["rows"]) == 24
    assert all(float(row["time_s"]) <= 420.0 for row in history["data"]["rows"])

    request = packet["models"]["request"]
    assert request["trajectory"]["frame"] == "EME2000"
    assert [row["time_s"] for row in request["requests"]] == [480.0, 540.0, 600.0, 660.0, 720.0]
    assert all(row["available_s"] == 420.0 for row in request["requests"])
    assert all(row["time_s"] > row["available_s"] for row in request["requests"])
    assert all("observed" not in row and "value" not in row for row in request["requests"])
    assert packet["science"]["future_observation_values_included"] is False

    prediction = packet["models"]["result"]
    assert prediction["summary"]["requested"] == 5
    assert prediction["summary"]["predicted"] == 5
    assert prediction["summary"]["masked"] == 0
    assert prediction["summary"]["unavailable"] == 0
    assert all(row["status"] == "predicted" for row in prediction["rows"])
    assert all("observed" not in row for row in prediction["rows"])

    uncertainty = packet["uncertainty"]
    assert uncertainty["request"] == {
        "common_station_sigma": {
            "azimuth_deg": 0.002,
            "elevation_deg": 0.002,
            "range_km": 0.005,
        }
    }
    covariance = np.asarray(uncertainty["result"]["forecast"]["covariance"], dtype=float)
    assert covariance.shape == (15, 15)
    assert np.allclose(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance).min() > 0.0
    assert covariance[0, 3] == 0.002**2
    assert covariance[0, 1] == 0.0
    assert covariance[0, 0] == 0.002**2 + 0.005**2


def test_replay_is_independent_of_relocated_source_files(tmp_path: Path) -> None:
    bundle = tmp_path / "first"
    packet = generate(bundle)
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    relocated_packet = relocated / "investigation.json"
    relocated_packet.write_text((bundle / "investigation.json").read_text(encoding="utf-8"), encoding="utf-8")
    shutil.rmtree(bundle)
    loaded = json.loads(relocated_packet.read_text(encoding="utf-8"))

    replay = example["replay"](loaded)
    assert replay["models"] == packet["models"]["result"]
    assert replay["uncertainty"] == packet["uncertainty"]["result"]


@pytest.mark.parametrize("visible", [True, False])
def test_future_prediction_matches_reserved_synthetic_tdm_geometry(visible) -> None:
    packet = generate(visible=visible)
    cutoff = 120 if visible else 420
    assert max(r["time_s"] for r in packet["history"]["data"]["rows"]) == cutoff
    assert packet["history"]["data"]["counts"]["unique"] == 3 * (cutoff // 60 + 1)
    prediction = example["replay"](json.loads(json.dumps(packet)))["models"]
    assert len(prediction["rows"]) == 5
    assert all(r["above_geometric_horizon"] is visible and r["time_s"] > cutoff for r in prediction["rows"])
    message = read_tdm_kvn(TDM)
    first_epoch = float(message.segments[0].observations[0].epoch_tai_seconds)
    observed = {}
    for observation in message.segments[0].observations:
        if observation.keyword not in {"ANGLE_1", "ANGLE_2", "RANGE"}:
            continue
        time_s = float(observation.epoch_tai_seconds) - first_epoch
        observed.setdefault(round(time_s), {})[observation.keyword] = float(observation.value)
    by_component = ("ANGLE_1", "ANGLE_2", "RANGE")
    for row in packet["models"]["result"]["rows"]:
        expected = [observed[round(row["time_s"])][name] for name in by_component]
        predicted = row["predicted"]
        assert abs(predicted[0] - expected[0]) < 1e-8
        assert abs(predicted[1] - expected[1]) < 1e-8
        assert abs(predicted[2] - expected[2]) < 1e-8


def test_late_input_mutation_does_not_change_discovery_packet(tmp_path: Path) -> None:
    mutated = tmp_path / "late-mutated.tdm"
    text = TDM.read_text(encoding="utf-8")
    mutated.write_text(text.replace("4409.592311660437", "4412.592311660437"), encoding="utf-8")
    first = generate()
    second = generate(tdm_path=mutated)
    assert first == second
