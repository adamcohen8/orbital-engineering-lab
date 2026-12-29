from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim.receipts import od_batch

ROOT = Path(__file__).resolve().parents[2]


def _write_json(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _observation_packet() -> dict:
    return {
        "packet_version": 1,
        "observation_schema_version": 1,
        "kind": "oel.observation_packet",
        "object_id": "target",
        "frame": "ECI",
        "normalized_units": {"position": "km", "velocity": "km/s", "time": "s"},
        "observations": [
            {"observation_id": "obs-0", "time_s": 0.0, "position_eci_km": [7000.0, 0.0, 0.0]},
            {"observation_id": "obs-1", "time_s": 60.0, "position_eci_km": [6998.0, 130.0, 0.0]},
        ],
    }


def _ogp_packet() -> dict:
    return {
        "schema_version": 1,
        "kind": "oel.ogp_pv_observation_packet",
        "measurement_contract": "oel_ogp_teme_pv_observations_v1",
        "template_tle": {
            "line1": "1 25544U 98067A   24001.00000000  .00016717  00000+0  10270-3 0  9003",
            "line2": "2 25544  51.6416  43.6012 0005423  52.3066  50.1234 15.50000000  1004",
        },
        "observations": [
            {
                "jd_utc": 2460000.5,
                "position_teme_km": [7000.0, 0.0, 0.0],
                "velocity_teme_km_s": [0.0, 7.5, 1.0],
            },
            {
                "jd_utc": 2460000.51,
                "position_teme_km": [6998.0, 130.0, 1.0],
                "velocity_teme_km_s": [-0.14, 7.498, 1.0],
            },
        ],
    }


def test_methods_are_unique_and_defaults_are_explicit(tmp_path: Path) -> None:
    assert od_batch.METHODS == ("onp_batch", "ogp_batch", "tdm_batch", "optical_batch")
    assert len(set(od_batch.METHODS)) == len(od_batch.METHODS)
    source = _write_json(tmp_path / "observations.json", _observation_packet())
    settings = od_batch.resolve_settings("onp_batch", {}, {"observations": source})
    assert settings["observations"] == "observations"
    assert settings["propagator"] == "onp"
    assert settings["solver"]["max_nfev"] == 24
    assert settings["numeric_backend"] == "rust"


def test_onp_adapter_preserves_direct_solver_report_and_call_contract(monkeypatch, tmp_path: Path) -> None:
    source = _write_json(tmp_path / "observations.json", _observation_packet())
    captured: dict[str, object] = {}

    def fake_solver(packet, **options):
        captured["packet"] = packet
        captured["options"] = options
        return {
            "method": "dynamics_orbit_least_squares",
            "observation_partition": {"holdout_status": "evaluated"},
            "fit_observation_count": 1,
            "holdout_observation_count": 1,
            "parameter_names": ["x_km"],
            "covariance": [[1.0]],
            "fit_metrics": {"count": 1},
            "holdout_metrics": {"count": 1},
            "residual_audit": [{"measurement_id": "obs-0"}],
        }

    import sim.receipts.od_batch_onp as owner

    monkeypatch.setattr(owner, "solve_dynamics_orbit_determination", fake_solver)
    result = od_batch.run(
        "onp_batch",
        {"observations": "observations", "numeric_backend": "python", "max_nfev": 3},
        {"observations": source},
        tmp_path / "out",
    )
    assert captured["options"]["output_dir"] == (tmp_path / "out").resolve()
    assert captured["options"]["object_id"] == "target"
    assert result["direct_report"]["method"] == "dynamics_orbit_least_squares"
    assert result["covariance"] == [[1.0]]
    assert [row["sample_id"] for row in result["observations"]] == ["obs-0", "obs-1"]
    assert result["observations"][0]["partition"] == "fit"
    assert result["observations"][1]["partition"] == "holdout"


def test_ogp_adapter_forwards_native_packet_without_frame_substitution(monkeypatch, tmp_path: Path) -> None:
    source = _write_json(tmp_path / "ogp.json", _ogp_packet())
    captured: dict[str, object] = {}

    def fake_solver(packet, *, output_dir):
        captured["packet"] = packet
        captured["output_dir"] = output_dir
        return {
            "method": "ogp_mean_elements_least_squares",
            "fit_sample_count": 1,
            "holdout_sample_count": 1,
            "observation_partition": {"holdout_status": "evaluated"},
            "parameter_names": ["mean_motion_rev_per_day"],
            "covariance_native": [[2.0]],
            "residual_records": [{"measurement_id": "obs-0", "residual": 0.0}],
            "state_space_metrics": {"final_fit": {"rms": 0.0}, "final_holdout": {"rms": 1.0}},
        }

    import sim.receipts.od_batch_ogp as owner

    monkeypatch.setattr(owner, "run_ogp_pv_packet", fake_solver)
    result = od_batch.run(
        "ogp_batch",
        {"observations": "ogp", "fit_until_jd_utc": 2460000.505},
        {"ogp": source},
        tmp_path / "out",
    )
    packet = captured["packet"]
    assert packet["observations"] == _ogp_packet()["observations"]
    assert packet["fit_options"]["fit_until_jd_utc"] == 2460000.505
    assert captured["output_dir"] == (tmp_path / "out").resolve()
    assert result["covariance"] == [[2.0]]
    assert result["holdout"]["status"] == "evaluated"


def test_tdm_adapter_matches_public_tracking_solver_evidence(tmp_path: Path) -> None:
    sources = {
        "tdm": (ROOT / "examples/tracking_od/public_reduced_geometric_azel_range.tdm").resolve(),
        "problem": (ROOT / "examples/tracking_od/public_tdm_fit_holdout_problem.json").resolve(),
    }
    result = od_batch.run("tdm_batch", {"tdm": "tdm", "problem": "problem"}, sources, tmp_path / "out")
    assert result["schema_version"] == "oel.receipt.od_batch.v1"
    assert result["holdout"]["status"] == "evaluated"
    assert result["covariance"] is not None
    assert len(result["observations"]) == 13
    assert all(row["partition"] in {"fit", "holdout"} for row in result["observations"])
    assert result["direct_evidence"]["input"]["measurement_semantics"] == "reduced_geometric"


def test_optical_receipt_without_a_solution_requires_review(tmp_path: Path) -> None:
    source = (ROOT / "examples/tracking_od/synthetic_optical_holdout.json").resolve()
    result = od_batch.run(
        "optical_batch",
        {"fit_observation_count": 4, "solver": {"max_refinement_nfev": 1}},
        {"optical": source},
        tmp_path / "out",
    )
    assert result["direct_evidence"]["iod_status"] == "insufficiently_constrained"
    assert result["holdout"]["status"] == "not_evaluated"
    assert result["evidence_status"] == "review_required"


def test_optical_adapter_returns_fit_holdout_and_local_covariance(tmp_path: Path) -> None:
    source = (ROOT / "examples/tracking_od/synthetic_optical_holdout.json").resolve()
    result = od_batch.run(
        "optical_batch",
        {
            "observations": "optical",
            "fit_observation_count": 4,
            "solver": {"max_hypotheses_to_refine": 2, "max_refinement_nfev": 8},
        },
        {"optical": source},
        tmp_path / "out",
    )
    assert result["holdout"]["status"] == "evaluated"
    assert result["fit"]["metrics"]["count"] == 4
    assert result["holdout"]["metrics"]["count"] == 2
    assert result["covariance"] is not None
    assert result["observations"][4]["partition"] == "holdout"


def test_optical_fit_only_respects_solver_settings(tmp_path: Path) -> None:
    source = (ROOT / "examples/tracking_od/synthetic_optical_holdout.json").resolve()
    sources = {"optical": source}
    settings = {
        "fit_only": True,
        "solver": {"max_hypotheses_to_refine": 1, "max_refinement_nfev": 1, "ambiguity_score_delta": 0.1},
    }
    assert od_batch.resolve_settings("optical_batch", settings, sources)["fit_observation_count"] == 6
    direct = od_batch.run("optical_batch", settings, sources, tmp_path / "out")["direct_evidence"]
    assert direct["refinement_limit"] == 1
    assert direct["ambiguity_policy"]["score_delta"] == 0.1
    assert direct["observation_partition"]["fit_count"] == 6
    assert [h["refinement"]["nfev"] for h in direct["hypotheses"]] == [1]


@pytest.mark.parametrize("settings", [{"fit_only": "false"}, {"ambiguity_score_delta": -0.1}])
def test_optical_receipt_rejects_invalid_selection_settings(settings) -> None:
    source = (ROOT / "examples/tracking_od/synthetic_optical_holdout.json").resolve()
    with pytest.raises(ValueError, match="fit_only|ambiguity_score_delta"):
        od_batch.validate("optical_batch", settings, {"optical": source})


def test_ogp_validation_rejects_mixed_frames(tmp_path: Path) -> None:
    packet = _ogp_packet()
    packet["observations"][1]["frame"] = "ITRF"
    source = _write_json(tmp_path / "ogp.json", packet)
    with pytest.raises(ValueError, match="native TEME"):
        od_batch.validate("ogp_batch", {"observations": "ogp"}, {"ogp": source})


def test_ogp_validation_rejects_unknown_partitions(tmp_path: Path) -> None:
    packet = _ogp_packet()
    packet["observations"][1]["partition"] = "not-a-partition"
    source = _write_json(tmp_path / "ogp.json", packet)
    with pytest.raises(ValueError, match="partition"):
        od_batch.validate("ogp_batch", {"observations": "ogp"}, {"ogp": source})


def test_validation_rejects_unknown_methods(tmp_path: Path) -> None:
    source = _write_json(tmp_path / "observations.json", _observation_packet())
    with pytest.raises(ValueError, match="unsupported"):
        od_batch.validate("not_a_method", {}, {"observations": source})
