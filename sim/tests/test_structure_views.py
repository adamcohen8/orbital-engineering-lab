"""Regression checks for the ORBINT structure-study visualization adapter."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

from sim.review.od import _digest
from sim.review.visual_exploration import replay
from sim.review.visual_playback import seek, states
from sim.review.visual_rendering import render, verify_bundle
from sim.review.visualization import plan

_VIEWS = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/tracking_od/structure_views.py"))
VIEW_NAMES = _VIEWS["VIEW_NAMES"]
_build_ensemble = _VIEWS["_build_ensemble"]
_run_inquiry = _VIEWS["_run_inquiry"]
build_packets = _VIEWS["build_packets"]
build_specs = _VIEWS["build_specs"]


def _study(domain: str) -> dict:
    times = [10.0, 20.0, 30.0, 40.0]
    states0 = [
        [1.0, 2.0, 3.0, 0.01, 0.02, 0.03],
        [1.2, 2.2, 3.2, 0.01, 0.02, 0.03],
        [1.4, 2.4, 3.4, 0.01, 0.02, 0.03],
        [1.6, 2.6, 3.6, 0.01, 0.02, 0.03],
    ]
    models, scores = [], []
    for index, model_id in enumerate(("free", "family")):
        predictions = [[value + 0.05 * index for value in row] for row in states0]
        models.append(
            {
                "id": model_id,
                "status": "fitted",
                "predictions": predictions,
                "prediction_covariance": np.eye(24).tolist(),
            }
        )
        scores.append(
            {
                "id": model_id,
                "log_score": 10.0 - index,
                "adequate": True,
                "upper_tail": 0.5,
                "residuals": [[0.0] * 6 for _ in times],
                "row_ids": [f"pv-{i}" for i in range(len(times))],
            }
        )
    request = {
        "domain": domain,
        "future_s": times,
        "discovery": {"epoch_utc": "2025-01-01T00:00:00Z"},
    }
    observations = {
        "rows": [
            {
                "id": f"pv-{i}",
                "time_s": time_s,
                "available_s": time_s,
                "state": state,
                "covariance": np.eye(6).tolist(),
            }
            for i, (time_s, state) in enumerate(zip(times, states0, strict=True))
        ]
    }
    fit_data = {"models": models}
    comparison_data = {"scores": scores}
    return {
        "request": request,
        "fit": {"data": fit_data, "sha256": _digest(fit_data)},
        "observations": observations,
        "comparison": {"data": comparison_data, "sha256": _digest(comparison_data)},
    }


@pytest.mark.parametrize("domain", ("formation", "cislunar"))
def test_structure_packets_and_plans_bind_actual_model_ids(domain):
    packets = build_packets(_study(domain))
    assert set(packets) == {"metrics", "scores", "geometry"}
    assert all(packet["sha256"] == _digest(packet["data"]) for packet in packets.values())
    assert {row["model_id"] for row in packets["metrics"]["data"]["rows"]} == {"free", "family"}
    specs = build_specs(domain, packets)
    assert set(specs) == set(VIEW_NAMES)
    assert plan(specs["v2_static"], {"metrics": packets["metrics"], "scores": packets["scores"]})["data"]["schema"] == "oel.visualization.plan.v1"
    assert plan(specs["v3_spatial"], {"geometry": packets["geometry"]})["data"]["schema"] == "oel.visualization.plan.v1"
    assert plan(specs["v4_playback"], {"metrics": packets["metrics"]})["data"]["schema"] == "oel.visualization.playback.v1"
    assert plan(specs["v5_linked"], {"metrics": packets["metrics"]})["data"]["schema"] == "oel.visualization.linked.v1"


def test_static_spatial_and_playback_replay_are_source_bound(tmp_path: Path):
    study = _study("formation")
    packets = build_packets(study)
    specs = build_specs("formation", packets)
    static = plan(specs["v2_static"], {"metrics": packets["metrics"], "scores": packets["scores"]})
    static_root = tmp_path / "static"
    receipt = render(static, {"metrics": packets["metrics"], "scores": packets["scores"]}, expected_sha256=static["sha256"], output=static_root)
    verify_bundle(static_root, {"metrics": packets["metrics"], "scores": packets["scores"]}, expected_receipt_sha256=receipt["receipt_sha256"])
    spatial = plan(specs["v3_spatial"], {"geometry": packets["geometry"]})
    spatial_root = tmp_path / "spatial"
    spatial_receipt = render(spatial, {"geometry": packets["geometry"]}, expected_sha256=spatial["sha256"], output=spatial_root)
    verify_bundle(spatial_root, {"geometry": packets["geometry"]}, expected_receipt_sha256=spatial_receipt["receipt_sha256"])
    playback = plan(specs["v4_playback"], {"metrics": packets["metrics"]})
    frames = list(states(playback, {"metrics": packets["metrics"]}))
    assert frames and all(frame["state_id"] == playback["data"]["frames"][i]["state_id"] for i, frame in enumerate(frames))
    tick = specs["v4_playback"]["playback"]["ticks"][1]
    assert seek(playback, {"metrics": packets["metrics"]}, expected_sha256=playback["sha256"], tick=tick)["tick"] == tick


def test_linked_selection_ensemble_and_inquiry_replay(tmp_path: Path):
    packets = build_packets(_study("cislunar"))
    specs = build_specs("cislunar", packets)
    linked_spec = specs["v5_linked"]
    linked = plan(linked_spec, {"metrics": packets["metrics"]})
    linked_root = tmp_path / "linked"
    receipt = render(linked, {"metrics": packets["metrics"]}, expected_sha256=linked["sha256"], output=linked_root)
    assert (linked_root / "selection.json").exists()
    assert (linked_root / "viewer.html").exists() and (linked_root / "embed.html").exists()
    assert "connect-src 'none'" in (linked_root / "viewer.html").read_text()
    assert replay(linked, {"metrics": packets["metrics"]}, linked["data"]["model"]["initial"], expected_sha256=linked["sha256"])["data"]["schema"] == "oel.visualization.linked.v1"
    assert receipt["visual_review_required"]
    ensemble = _build_ensemble("cislunar", packets, tmp_path / "ensemble")
    assert ensemble["inspect"]["rows"] == len(packets["metrics"]["data"]["rows"])
    assert ensemble["overview"]["population"]["rows"] == ensemble["inspect"]["rows"]
    inquiry = _run_inquiry("cislunar", packets, tmp_path / "inquiry")
    assert inquiry["replay"]["state"] == "proposed"
    assert len(inquiry["history"]) == 4
