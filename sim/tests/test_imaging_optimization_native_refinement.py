from __future__ import annotations

from pathlib import Path

import pytest

from sim.imaging import constellation_optimization as optimizer
from sim.imaging.constellation_optimization import _execute, _normalize, _stage_spec, query, replay
from sim.imaging.quality_store import write_quality_product


def _product(path: Path, *, order: int, qualifying: bool) -> Path:
    events = []
    if qualifying:
        events = [
            {"start_s": 20.0, "end_s": 20.0, "completion_s": 20.0, "completion_source": "declared_event", "witness_id": "e20", "metrics": {"coarser_axis_m": 0.5}},
            {"start_s": 70.0, "end_s": 70.0, "completion_s": 70.0, "completion_source": "declared_event", "witness_id": "e70", "metrics": {"coarser_axis_m": 0.5}},
        ]
    write_quality_product(
        path,
        {
            "analysis_id": path.name,
            "source_run_id": "native-fixture",
            "initial_jd_utc": 2460000.5,
            "time_start_s": 0.0,
            "time_end_s": 100.0,
            "view_kind": "collection_opportunities",
            "grid": {"kind": "healpix", "order": order, "cell_indices": [4], "cell_area_km2": 1.0},
            "request": {
                "view_kind": "collection_opportunities",
                "resolution_criterion": "coarser_axis_m",
                "ground_resolution_convention": "range_projection",
                "thresholds": {"max_resolution_m": 1.0},
            },
        },
        [
            {
                "cell_index": 4,
                "latitude_deg": 0.0,
                "longitude_deg": 0.0,
                "result": {"status": "complete", "completeness_disposition": "complete", "completion_events": events},
            }
        ],
    )
    return path


def test_native_stage_products_replace_coarse_products_and_replay(tmp_path: Path, monkeypatch) -> None:
    coarse_a = _product(tmp_path / "coarse-a", order=2, qualifying=True)
    coarse_b = _product(tmp_path / "coarse-b", order=2, qualifying=False)
    fine_a = _product(tmp_path / "fine-a", order=4, qualifying=False)
    fine_b = _product(tmp_path / "fine-b", order=4, qualifying=True)
    problem = {
        "schema_version": "oel.imaging_constellation_optimization.v1",
        "analysis_id": "native-refinement-reversal",
        "service": {"window_s": 50.0, "required_fraction": 1.0, "selector": "same_cells", "semantics": "independent_opportunity"},
        "members": {"member-a": str(coarse_a), "member-b": str(coarse_b)},
        "design_space": {"designs": [
            {"design_id": "design-a", "member_ids": ["member-a"]},
            {"design_id": "design-b", "member_ids": ["member-b"]},
        ]},
        "cost_model": {},
        "search": {"method": "exhaustive", "max_evaluations": 2},
        "refinement": {"stages": [
            {"stage_id": "coarse", "grid_order": 2, "cadence_s": 2.0, "duration_s": 100.0, "epoch_jd_utc": 2460000.5, "propagator": "ONP", "physics_model": "quality-fixture", "mode": "quality"},
            {"stage_id": "fine", "grid_order": 4, "cadence_s": 1.0, "duration_s": 100.0, "epoch_jd_utc": 2460000.5, "propagator": "ONP", "physics_model": "quality-fixture", "mode": "quality", "member_products": {"design-a": [str(fine_a)], "design-b": [str(fine_b)]}},
        ]},
    }
    output = tmp_path / "result"
    import sim.imaging.optimization_stages as optimization_stages

    captured_scope = {}
    original_run_refinement = optimization_stages.run_refinement

    def capture_scope(problem, initial_summary, **kwargs):
        captured_scope.update(initial_summary.get("proof_scope", {}))
        return original_run_refinement(problem, initial_summary, **kwargs)

    monkeypatch.setattr(optimization_stages, "run_refinement", capture_scope)
    result = _execute(_normalize(problem), tmp_path, output, cache=tmp_path / "cache", resume=False, limit=None)
    assert captured_scope["complete"] is True
    assert captured_scope["declared_by_count"] == {"1": 2}
    assert result["recommended_design_id"] == "design-b"
    assert result["refinement"]["final_stage_id"] == "fine"
    assert result["refinement"]["proof_status"] == "verified"
    assert result["coarse_result"]["recommended_design_id"] == "design-a"
    for row in result["candidates"]:
        final = result["refinement"]["scores"][row["id"]]
        for key in ("limiting_cell_id", "worst_gap_is_observed_side_bound", "score_sha256"):
            assert row[key] == final[key]
    assert (output / "coarse-maps").is_dir()
    assert len(list((output / "coarse-maps").iterdir())) == 2
    with monkeypatch.context() as patch:
        requested_features = []
        patch.setattr(optimizer, "require_pro_feature", requested_features.append)
        assert query(output, "design-b", cell_id="4")["cell"]["status"] == "pass"
        assert replay(output)["recommended_design_id"] == "design-b"
        assert requested_features == [optimizer.FEATURE_CONSTELLATION_OPTIMIZATION] * 2
    for evidence in result["refinement"]["stage_evidence"]:
        map_path = (
            tmp_path
            / "cache"
            / "refinement-runs"
            / evidence["cache_key"]
            / "maps"
            / evidence["map_detail"]["filename"]
        )
        map_path.unlink()
    with pytest.raises(ValueError, match="missing"):
        _execute(_normalize(problem), tmp_path, tmp_path / "second-result", cache=tmp_path / "cache", resume=False, limit=None)


def test_refinement_checkpoint_keeps_coarse_maps_until_resume_is_safe(tmp_path: Path, monkeypatch) -> None:
    coarse_a = _product(tmp_path / "coarse-a", order=2, qualifying=True)
    coarse_b = _product(tmp_path / "coarse-b", order=2, qualifying=False)
    fine_a = _product(tmp_path / "fine-a", order=4, qualifying=False)
    fine_b = _product(tmp_path / "fine-b", order=4, qualifying=True)
    problem = {
        "schema_version": "oel.imaging_constellation_optimization.v1",
        "analysis_id": "native-refinement-resume",
        "service": {"window_s": 50.0, "required_fraction": 1.0, "selector": "same_cells", "semantics": "independent_opportunity"},
        "members": {"member-a": str(coarse_a), "member-b": str(coarse_b)},
        "design_space": {"designs": [
            {"design_id": "design-a", "member_ids": ["member-a"]},
            {"design_id": "design-b", "member_ids": ["member-b"]},
        ]},
        "cost_model": {},
        "search": {"method": "exhaustive", "max_evaluations": 2},
        "refinement": {"stages": [
            {"stage_id": "coarse", "grid_order": 2, "cadence_s": 2.0, "duration_s": 100.0, "epoch_jd_utc": 2460000.5, "propagator": "ONP", "physics_model": "quality-fixture", "mode": "quality"},
            {"stage_id": "fine", "grid_order": 4, "cadence_s": 1.0, "duration_s": 100.0, "epoch_jd_utc": 2460000.5, "propagator": "ONP", "physics_model": "quality-fixture", "mode": "quality", "member_products": {"design-a": [str(fine_a)], "design-b": [str(fine_b)]}},
        ]},
    }
    output = tmp_path / "result"
    original_verify = optimizer._verify_stage_domain
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise RuntimeError("injected refinement interruption")
        return original_verify(*args, **kwargs)

    monkeypatch.setattr(optimizer, "_verify_stage_domain", fail_once)
    with pytest.raises(RuntimeError, match="refinement interruption"):
        optimizer._execute(_normalize(problem), tmp_path, output, cache=tmp_path / "cache", resume=False, limit=None)
    work = tmp_path / ".result.imaging-work"
    assert (work / "checkpoint.json").is_file()
    assert (work / "maps").is_dir() and list((work / "maps").iterdir())
    assert (work / "coarse-maps").is_dir()

    monkeypatch.setattr(optimizer, "_verify_stage_domain", original_verify)
    resumed = optimizer._execute(_normalize(problem), tmp_path, output, cache=tmp_path / "cache", resume=True, limit=None)
    assert resumed["status"] == "complete"
    assert resumed["recommended_design_id"] == "design-b"


def test_generated_stage_epoch_override_reanchors_native_mean_elements() -> None:
    old_epoch = 2460000.5
    new_epoch = 2460100.5
    spec = {
        "design_id": "generated-a",
        "member_ids": ["slot-a"],
        "members": [{"member_id": "slot-a", "ogp_mean_elements": {"epoch_jd_utc": old_epoch, "mean_anomaly_deg": 10.0}}],
        "propagation_inputs": {
            "mode": "ogp",
            "epoch_jd_utc": old_epoch,
            "settings": {"model": "sgp4"},
            "members": [{"member_id": "slot-a", "ogp_mean_elements": {"epoch_jd_utc": old_epoch, "mean_anomaly_deg": 10.0}}],
        },
    }
    bound = _stage_spec(
        {},
        spec,
        {"propagation_overrides": {"initial_jd_utc": new_epoch}},
    )
    assert bound["propagation_inputs"]["epoch_jd_utc"] == new_epoch
    assert bound["propagation_inputs"]["members"][0]["ogp_mean_elements"]["epoch_jd_utc"] == new_epoch
    assert bound["members"][0]["ogp_mean_elements"]["epoch_jd_utc"] == new_epoch


def test_tle_stage_epoch_override_is_rejected_without_regeneration() -> None:
    spec = {
        "design_id": "catalog-a",
        "member_ids": ["slot-a"],
        "members": [{"member_id": "slot-a", "tle": {"line1": "x", "line2": "y"}}],
        "propagation_inputs": {"mode": "ogp", "epoch_jd_utc": 2460000.5, "members": [{"member_id": "slot-a", "tle": {"line1": "x", "line2": "y"}}]},
    }
    import pytest

    with pytest.raises(ValueError, match="epoch override"):
        _stage_spec({}, spec, {"propagation_overrides": {"initial_jd_utc": 2460100.5}})
