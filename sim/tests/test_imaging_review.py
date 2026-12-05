from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sim.imaging.query import best_point_resolution, imaging_point_query_schema
from sim.imaging.store import (
    IMAGING_MAX_MANIFEST_BYTES,
    ImagingReviewStore,
    ImagingStoreError,
    read_imaging_manifest,
    validate_imaging_product,
    write_imaging_product,
)


def _product(tmp_path: Path, *, evaluated: bool = True) -> Path:
    root = tmp_path / "imaging"
    analysis = {
        "analysis_id": "analysis-1",
        "source_run_id": "run-1",
        "source_database_sha256": "a" * 64,
        "source_config_sha256": "b" * 64,
        "model_version": "test-model-1",
        "request": {"payload_id": "sar", "mode": "spotlight"},
        "time_start_s": 0,
        "time_end_s": 100,
    }
    collections = [
        {"collection_id": "a", "spacecraft_id": "sat", "payload_id": "sar", "mode": "spotlight", "start_s": 0, "end_s": 8},
        {"collection_id": "b", "spacecraft_id": "sat", "payload_id": "sar", "mode": "spotlight", "start_s": 17, "end_s": 25},
    ]
    observations = [
        {"observation_id": "obs-a", "acquisition_id": "a", "spacecraft_id": "sat", "payload_id": "sar", "mode": "spotlight", "point_lat_deg": 10, "point_lon_deg": 20, "start_s": 0, "end_s": 8, "resolution_axis_1_m": 0.5, "resolution_axis_2_m": 2.0, "snr_db": 11, "cnr_db": 4, "scr_db": 7},
        {"observation_id": "obs-b", "acquisition_id": "b", "spacecraft_id": "sat", "payload_id": "sar", "mode": "spotlight", "point_lat_deg": 10, "point_lon_deg": 20, "start_s": 17, "end_s": 25, "resolution_axis_1_m": 1.0, "resolution_axis_2_m": 1.0, "snr_db": 12, "cnr_db": 3, "scr_db": 9},
    ]
    metadata = {"initial_jd_utc": 2441318.5, "evaluated_points": [{"latitude_deg": 10, "longitude_deg": 20}]} if evaluated else {"initial_jd_utc": 2441318.5}
    write_imaging_product(root, analysis=analysis, collections=collections, point_observations=observations, metadata=metadata)
    return root


def test_product_is_verified_and_point_query_ranks_same_observation(tmp_path: Path):
    root = _product(tmp_path)
    manifest = validate_imaging_product(root)
    assert manifest["counts"]["point_observations"] == 2
    whole = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20})
    assert whole["status"] == "available"
    assert whole["winner"]["observation_id"] == "obs-b"
    assert whole["winner"]["coarser_axis_m"] == 1.0
    ground_range = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "ranking_metric": "resolution_axis_1_m"})
    assert ground_range["winner"]["observation_id"] == "obs-a"


def test_point_time_semantics_are_half_open_and_full_window(tmp_path: Path):
    root = _product(tmp_path)
    assert best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "at_time", "time_s": 8})["status"] == "no_qualifying_observation"
    assert best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "at_time", "time_s": 7})["winner"]["observation_id"] == "obs-a"
    assert best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "completed_by", "time_s": 8})["winner"]["observation_id"] == "obs-a"
    assert best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "range", "from_s": 8, "to_s": 17})["status"] == "no_qualifying_observation"
    overlap = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "overlap", "from_s": 7, "to_s": 18})
    assert {row["observation_id"] for row in overlap["candidates"]} == {"obs-a", "obs-b"}


def test_quality_thresholds_are_joint_and_missing_metric_is_unavailable(tmp_path: Path):
    root = _product(tmp_path)
    result = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "min_snr_db": 11.5, "min_scr_db": 8.5})
    assert result["winner"]["observation_id"] == "obs-b"
    unavailable = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "ranking_metric": "gsd_axis_1_m"})
    assert unavailable["status"] == "unavailable"
    assert unavailable["blocker"]["code"] == "metric_unavailable"


def test_materialized_point_is_distinct_from_unmaterialized_point(tmp_path: Path):
    evaluated = _product(tmp_path / "evaluated", evaluated=True)
    assert best_point_resolution(evaluated, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "range", "from_s": 8, "to_s": 17})["status"] == "no_qualifying_observation"
    unmaterialized = _product(tmp_path / "unmaterialized", evaluated=False)
    assert best_point_resolution(unmaterialized, {"latitude_deg": 10, "longitude_deg": 30})["status"] == "point_not_evaluated"


def test_source_and_database_digests_are_checked_on_reuse(tmp_path: Path):
    root = _product(tmp_path)
    with pytest.raises(ImagingStoreError):
        write_imaging_product(root, analysis={"analysis_id": "analysis-1", "source_run_id": "run-1", "source_database_sha256": "c" * 64, "source_config_sha256": "b" * 64, "model_version": "test-model-1", "request": {"payload_id": "sar", "mode": "spotlight"}})
    manifest_path = root / "imaging_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["database_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ImagingStoreError, match="(manifest|database) digest"):
        validate_imaging_product(root)


def test_product_rejects_invalid_cell_coordinates_and_duplicate_points(tmp_path: Path):
    analysis = {
        "analysis_id": "malformed",
        "source_run_id": "run-malformed",
        "request": {},
    }
    with pytest.raises(ImagingStoreError, match="latitude"):
        write_imaging_product(
            tmp_path / "bad-cell",
            analysis=analysis,
            cell_observations=[
                {"cell_index": 0, "start_s": 0.0, "end_s": 1.0, "point_lat_deg": 91.0, "point_lon_deg": 0.0}
            ],
        )
    with pytest.raises(ImagingStoreError, match="duplicate"):
        write_imaging_product(
            tmp_path / "duplicate-points",
            analysis=analysis,
            metadata={
                "evaluated_points": [
                    {"latitude_deg": 10.0, "longitude_deg": 20.0, "point_product_id": "p-1"},
                    {"latitude_deg": 10.0, "longitude_deg": 20.0, "point_product_id": "p-2"},
                ]
            },
        )


def test_reuse_rejects_a_rehashed_manifest_with_a_tampered_source_identity(tmp_path: Path):
    root = _product(tmp_path)
    manifest_path = root / "imaging_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source_database_sha256"] = "c" * 64
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = __import__("hashlib").sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ImagingStoreError, match="identity disagree"):
        write_imaging_product(
            root,
            analysis={
                "analysis_id": "analysis-1", "source_run_id": "run-1",
                "source_database_sha256": "c" * 64, "source_config_sha256": "b" * 64,
                "model_version": "test-model-1", "request": {"payload_id": "sar", "mode": "spotlight"},
            },
        )


def test_product_query_schema_has_explicit_time_and_point_fields():
    schema = imaging_point_query_schema()
    assert {"latitude_deg", "longitude_deg"} <= set(schema["required"])
    assert set(schema["properties"]["time_selector"]["enum"]) == {"whole_run", "at_time", "completed_by", "range", "overlap"}


def test_utc_selectors_convert_against_manifest_epoch_and_report_out_of_run(tmp_path: Path):
    root = _product(tmp_path)
    at = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "at_time", "time_utc": "1972-01-02T00:00:07Z"})
    assert at["status"] == "available"
    assert at["winner"]["observation_id"] == "obs-a"
    assert at["search"]["time_basis"] == "utc"
    outside = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "at_time", "time_utc": "1972-01-01T23:59:00Z"})
    assert outside["status"] == "time_outside_run"


def test_indexed_result_matches_an_independent_full_scan(tmp_path: Path):
    root = _product(tmp_path)
    result = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "overlap", "from_s": 7, "to_s": 18})
    with sqlite3.connect(root / "imaging_review.sqlite") as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute("SELECT * FROM imaging_point_observations")]
    full_scan = [row for row in rows if row["point_lat_deg"] == 10 and row["point_lon_deg"] == 20 and row["start_s"] < 18 and 7 < row["end_s"] and row["disposition"] == "qualifying"]
    expected = min(full_scan, key=lambda row: (row["coarser_axis_m"], row["end_s"], row["observation_id"]))
    assert result["winner"]["observation_id"] == expected["observation_id"]
    assert {row["observation_id"] for row in result["candidates"]} == {row["observation_id"] for row in full_scan}


def test_sar_quality_normalization_fields_survive_into_review_row(tmp_path: Path):
    root = tmp_path / "quality-fields"
    write_imaging_product(
        root,
        analysis={
            "analysis_id": "analysis-quality-fields",
            "source_run_id": "run-quality-fields",
            "source_database_sha256": "a" * 64,
            "source_config_sha256": "b" * 64,
            "model_version": "test-model-1",
            "request": {"payload_id": "sar", "mode": "spotlight"},
        },
        point_observations=[
            {
                "observation_id": "obs-quality-fields",
                "acquisition_id": "collection-quality-fields",
                "spacecraft_id": "sat",
                "payload_id": "sar",
                "mode": "spotlight",
                "point_lat_deg": 10.0,
                "point_lon_deg": 20.0,
                "start_s": 0.0,
                "end_s": 8.0,
                "resolution_axis_1_m": 1.0,
                "resolution_axis_2_m": 2.0,
                "quality": {
                    "resolution_cell_area_m2": 12.5,
                    "resolution_cell_area_model": "integrated_unit_peak_power_irf",
                    "coherent_weighting_loss_linear": 0.5384176817152458,
                    "coherent_weighting_loss_provenance": "standard_window_model_applied",
                },
            }
        ],
    )
    with sqlite3.connect(root / "imaging_review.sqlite") as connection:
        raw = connection.execute(
            "SELECT quality_json FROM imaging_point_observations WHERE observation_id = ?",
            ("obs-quality-fields",),
        ).fetchone()[0]
    quality = json.loads(raw)
    assert quality["resolution_cell_area_model"] == "integrated_unit_peak_power_irf"
    assert quality["coherent_weighting_loss_linear"] == pytest.approx(0.5384176817152458)
    assert quality["coherent_weighting_loss_provenance"] == "standard_window_model_applied"


def test_protected_store_uses_select_only_snapshot_and_bounds_rows(tmp_path: Path):
    root = _product(tmp_path)
    with ImagingReviewStore(root) as store:
        assert store.query("SELECT COUNT(*) AS n FROM imaging_point_observations")[0]["n"] == 2
        with pytest.raises(sqlite3.DatabaseError):
            store.connection.execute("INSERT INTO imaging_product_metadata VALUES ('bad', '1')")
        with pytest.raises(sqlite3.DatabaseError):
            store.connection.execute("CREATE VIRTUAL TABLE injected USING fts5(value)")
        with pytest.raises(sqlite3.DatabaseError):
            store.connection.execute("ANALYZE")
        with pytest.raises(ImagingStoreError, match="SELECT or WITH"):
            store.query("DELETE FROM imaging_point_observations")
        with pytest.raises(ImagingStoreError, match="row budget"):
            store.query("SELECT observation_id FROM imaging_point_observations", max_rows=1)


def test_protected_store_rejects_symlinked_product_and_database(tmp_path: Path):
    root = _product(tmp_path)
    product_alias = tmp_path / "product-alias"
    product_alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ImagingStoreError, match="missing or symbolic"):
        read_imaging_manifest(product_alias)

    database = root / "imaging_review.sqlite"
    preserved = tmp_path / "database-copy.sqlite"
    preserved.write_bytes(database.read_bytes())
    database.unlink()
    database.symlink_to(preserved)
    with pytest.raises(ImagingStoreError, match="missing or symbolic"):
        read_imaging_manifest(root)


def test_protected_store_rejects_database_tamper_and_live_sidecars(tmp_path: Path):
    root = _product(tmp_path)
    database = root / "imaging_review.sqlite"
    database.write_bytes(database.read_bytes() + b"tampered")
    with pytest.raises(ImagingStoreError, match="database digest"):
        read_imaging_manifest(root)

    root = _product(tmp_path / "sidecar")
    (root / "imaging_review.sqlite-wal").write_bytes(b"not-a-wal")
    with pytest.raises(ImagingStoreError, match="sidecars"):
        read_imaging_manifest(root)


def test_manifest_identity_is_bound_to_analysis_row_and_manifest_is_bounded(tmp_path: Path):
    root = _product(tmp_path / "identity")
    manifest_path = root / "imaging_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["source_database_sha256"] = "c" * 64
    unsigned = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = __import__("hashlib").sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ImagingStoreError, match="identity disagree"):
        read_imaging_manifest(root)
    with pytest.raises(ImagingStoreError, match="identity disagree"):
        with ImagingReviewStore(root):
            pass

    huge = _product(tmp_path / "huge")
    (huge / "imaging_manifest.json").write_bytes(b"x" * (IMAGING_MAX_MANIFEST_BYTES + 1))
    with pytest.raises(ImagingStoreError, match="read budget"):
        read_imaging_manifest(huge)


def _typed_product(tmp_path: Path, *, analysis: dict | None = None, observations: list[dict] | None = None, metadata: dict | None = None) -> Path:
    root = tmp_path / "typed-imaging"
    analysis = analysis or {
        "analysis_id": "typed-analysis",
        "source_run_id": "typed-run",
        "model_version": "typed-model",
        "request": {"payload_id": "mixed"},
        "time_start_s": 0.0,
        "time_end_s": 10.0,
    }
    rows = observations or []
    write_imaging_product(root, analysis=analysis, point_observations=rows, metadata=metadata or {})
    return root


def _typed_observation(observation_id: str, *, longitude: float = 20.0, height: float = 0.0, start: float = 0.0, end: float = 2.0, disposition: str = "qualifying", **metrics: float) -> dict:
    return {
        "observation_id": observation_id,
        "acquisition_id": observation_id,
        "spacecraft_id": "sat",
        "payload_id": "mixed",
        "mode": "test",
        "point_lat_deg": 10.0,
        "point_lon_deg": longitude,
        "point_height_km": height,
        "start_s": start,
        "end_s": end,
        "disposition": disposition,
        **metrics,
    }


def test_max_resolution_always_uses_coarser_ground_axis(tmp_path: Path):
    root = _typed_product(tmp_path, observations=[
        _typed_observation("narrow-axis", resolution_axis_1_m=0.5, resolution_axis_2_m=2.0, gsd_axis_1_m=0.1, gsd_axis_2_m=0.2),
        _typed_observation("coarser-pass", start=3.0, end=5.0, resolution_axis_1_m=1.0, resolution_axis_2_m=1.0, gsd_axis_1_m=0.3, gsd_axis_2_m=0.3),
    ])
    result = best_point_resolution(root, {
        "latitude_deg": 10,
        "longitude_deg": 20,
        "ranking_metric": "resolution_axis_1_m",
        "max_resolution_m": 1.5,
    })
    assert result["status"] == "available"
    assert result["winner"]["observation_id"] == "coarser-pass"
    gsd = best_point_resolution(root, {
        "latitude_deg": 10,
        "longitude_deg": 20,
        "ranking_metric": "gsd_axis_1_m",
        "metric_group": "gsd",
        "max_resolution_m": 1.5,
    })
    assert gsd["winner"]["observation_id"] == "coarser-pass"


def test_literal_radiometry_rankings_use_metric_defaults_and_map_tie_policy(tmp_path: Path):
    root = _typed_product(tmp_path, observations=[
        _typed_observation(
            "zulu", end=4.0, snr_db=12.0, cnr_db=8.0, scr_db=6.0, nesz_db=-8.0,
            resolution_axis_1_m=2.0, resolution_axis_2_m=2.0,
        ),
        _typed_observation(
            "alpha", end=4.0, snr_db=12.0, cnr_db=8.0, scr_db=6.0, nesz_db=-8.0,
            resolution_axis_1_m=1.0, resolution_axis_2_m=1.0,
        ),
        _typed_observation(
            "later", start=5.0, end=6.0, snr_db=11.0, cnr_db=7.0, scr_db=5.0, nesz_db=-7.0,
            resolution_axis_1_m=0.1, resolution_axis_2_m=0.1,
        ),
    ])
    for metric in ("snr_db", "cnr_db", "scr_db", "nesz_db"):
        result = best_point_resolution(root, {
            "latitude_deg": 10.0,
            "longitude_deg": 20.0,
            "ranking_metric": metric,
        })
        assert result["status"] == "available"
        assert result["winner"]["observation_id"] == "alpha"
        assert result["request"]["metric_group"] == "radiometry"
        assert result["request"]["rank_direction"] == ("min" if metric.startswith("nesz") else "max")
    assert result["search"]["metric_groups"]["radiometry"] == 3


def test_literal_radiometry_query_reports_missing_metric_as_incomplete(tmp_path: Path):
    root = _typed_product(tmp_path, observations=[
        _typed_observation(
            "resolution-only", resolution_axis_1_m=1.0, resolution_axis_2_m=1.0,
        ),
    ])
    result = best_point_resolution(root, {
        "latitude_deg": 10.0,
        "longitude_deg": 20.0,
        "ranking_metric": "snr_db",
    })
    assert result["status"] == "unavailable"
    assert result["disposition"] == "incomplete_point"
    assert result["blocker"]["code"] == "metric_unavailable"


def test_grouped_resolution_rankings_share_the_same_max_tie_policy(tmp_path: Path):
    root = _typed_product(tmp_path, observations=[
        _typed_observation(
            "zulu-fwhm", end=4.0, resolution_axis_1_m=2.0, resolution_axis_2_m=2.0,
            resolution_criterion="fwhm",
        ),
        _typed_observation(
            "alpha-fwhm", end=4.0, resolution_axis_1_m=2.0, resolution_axis_2_m=2.0,
            resolution_criterion="fwhm",
        ),
        _typed_observation(
            "zulu-sampling", end=4.0, resolution_axis_1_m=3.0, resolution_axis_2_m=3.0,
            resolution_criterion="sampling",
        ),
        _typed_observation(
            "alpha-sampling", end=4.0, resolution_axis_1_m=3.0, resolution_axis_2_m=3.0,
            resolution_criterion="sampling",
        ),
    ])
    result = best_point_resolution(root, {
        "latitude_deg": 10.0,
        "longitude_deg": 20.0,
        "ranking_metric": "coarser_axis_m",
        "rank_direction": "max",
        "group_incompatible_criteria": True,
    })
    assert result["status"] == "grouped"
    assert result["groups"]["fwhm"]["winner"]["observation_id"] == "alpha-fwhm"
    assert result["groups"]["sampling"]["winner"]["observation_id"] == "alpha-sampling"


def test_mixed_ground_resolution_conventions_never_rank_silently(tmp_path: Path):
    """Rows with one criterion still need one physical ground convention."""

    root = _typed_product(tmp_path, observations=[
        # No typed convention is the legacy range-projection contract.
        _typed_observation(
            "legacy-range",
            end=2.0,
            resolution_axis_1_m=4.0,
            resolution_axis_2_m=4.0,
            coarser_axis_m=4.0,
            ground_range_m=4.0,
            range_projection_m=4.0,
            slant_azimuth_m=3.0,
            snr_db=10.0,
            resolution_criterion="three_db_width",
            quality={"ground_resolution_convention": "range_projection"},
        ),
        _typed_observation(
            "directional-first",
            start=3.0,
            end=5.0,
            resolution_axis_1_m=1.5,
            resolution_axis_2_m=2.0,
            coarser_axis_m=2.0,
            ground_range_m=1.5,
            range_projection_m=3.5,
            slant_azimuth_m=3.0,
            snr_db=12.0,
            resolution_criterion="three_db_width",
            ground_resolution_convention="directional_half_power",
        ),
        _typed_observation(
            "directional-best",
            start=6.0,
            end=8.0,
            resolution_axis_1_m=1.0,
            resolution_axis_2_m=1.0,
            coarser_axis_m=1.0,
            ground_range_m=1.0,
            range_projection_m=3.0,
            slant_azimuth_m=3.0,
            snr_db=11.0,
            resolution_criterion="three_db_width",
            ground_resolution_convention="directional_half_power",
        ),
    ])

    mixed = best_point_resolution(root, {
        "latitude_deg": 10.0,
        "longitude_deg": 20.0,
        "ranking_metric": "ground_range_m",
    })
    assert mixed["status"] == "unavailable"
    assert mixed["disposition"] == "incompatible_ground_resolution_conventions"
    assert mixed["blocker"]["code"] == "ground_resolution_convention_required"
    assert mixed["winner"] is None
    assert mixed["search"]["ground_resolution_conventions"] == [
        "directional_half_power", "range_projection",
    ]
    assert mixed["search"]["resolution_criteria"] == ["three_db_width"]

    directional = best_point_resolution(root, {
        "latitude_deg": 10.0,
        "longitude_deg": 20.0,
        "ranking_metric": "ground_range_m",
        "ground_resolution_convention": "directional_half_power",
        "resolution_criterion": "three_db_width",
    })
    assert directional["status"] == "available"
    assert directional["winner"]["observation_id"] == "directional-best"
    assert directional["winner"]["ground_resolution_convention"] == "directional_half_power"
    assert directional["search"]["ground_resolution_conventions"] == ["directional_half_power"]
    assert directional["search"]["convention_filter_rejected_count"] == 1

    legacy = best_point_resolution(root, {
        "latitude_deg": 10.0,
        "longitude_deg": 20.0,
        "ranking_metric": "ground_range_m",
        "ground_resolution_convention": "range_projection",
    })
    assert legacy["status"] == "available"
    assert legacy["winner"]["observation_id"] == "legacy-range"
    assert legacy["winner"]["ground_resolution_convention"] == "range_projection"


def test_explicitly_comparable_axes_and_quality_survive_mixed_conventions(tmp_path: Path):
    root = _typed_product(tmp_path, observations=[
        _typed_observation(
            "legacy",
            resolution_axis_1_m=4.0,
            resolution_axis_2_m=4.0,
            coarser_axis_m=4.0,
            ground_range_m=4.0,
            range_projection_m=4.0,
            slant_azimuth_m=2.0,
            snr_db=10.0,
            resolution_criterion="three_db_width",
        ),
        _typed_observation(
            "directional",
            start=3.0,
            end=5.0,
            resolution_axis_1_m=1.0,
            resolution_axis_2_m=1.0,
            coarser_axis_m=1.0,
            ground_range_m=1.0,
            range_projection_m=3.0,
            slant_azimuth_m=1.5,
            snr_db=12.0,
            resolution_criterion="three_db_width",
            ground_resolution_convention="directional_half_power",
        ),
    ])

    for metric, expected in (
        ("slant_azimuth_m", "directional"),
        ("snr_db", "directional"),
    ):
        result = best_point_resolution(root, {
            "latitude_deg": 10.0,
            "longitude_deg": 20.0,
            "ranking_metric": metric,
            "resolution_criterion": "three_db_width",
        })
        assert result["status"] == "available"
        assert result["winner"]["observation_id"] == expected
        assert "ground_resolution_convention_required" not in result.get("blocker", {}).get("code", "")

    range_projection = best_point_resolution(root, {
        "latitude_deg": 10.0,
        "longitude_deg": 20.0,
        "ranking_metric": "range_projection_m",
        "resolution_criterion": "three_db_width",
    })
    assert range_projection["status"] == "unavailable"
    assert range_projection["blocker"]["code"] == "ground_resolution_convention_required"


def test_requested_convention_does_not_fall_back_to_another_convention(tmp_path: Path):
    root = _typed_product(tmp_path, observations=[
        _typed_observation(
            "legacy-only",
            ground_range_m=2.0,
            coarser_axis_m=2.0,
            resolution_criterion="three_db_width",
        ),
    ])
    result = best_point_resolution(root, {
        "latitude_deg": 10.0,
        "longitude_deg": 20.0,
        "ranking_metric": "ground_range_m",
        "ground_resolution_convention": "directional_half_power",
    })
    assert result["status"] == "unavailable"
    assert result["blocker"]["code"] == "ground_resolution_convention_unavailable"
    assert result["winner"] is None
    assert result["blocker"]["facts"]["available_ground_resolution_conventions"] == ["range_projection"]


def test_literal_point_identity_requires_unique_location_and_canonicalizes_antipode(tmp_path: Path):
    antipodal = _typed_product(tmp_path / "antipodal", observations=[
        _typed_observation("west", longitude=-180.0, resolution_axis_1_m=2.0, resolution_axis_2_m=2.0),
        _typed_observation("east", longitude=180.0, start=3.0, end=5.0, resolution_axis_1_m=1.0, resolution_axis_2_m=1.0),
        _typed_observation("unrelated", longitude=20.0, start=6.0, end=8.0, resolution_axis_1_m=0.1, resolution_axis_2_m=0.1),
    ])
    assert best_point_resolution(antipodal, {"latitude_deg": 10, "longitude_deg": 180})["winner"]["observation_id"] == "east"
    assert best_point_resolution(antipodal, {"latitude_deg": 10, "longitude_deg": -180})["winner"]["observation_id"] == "east"
    ambiguous = _typed_product(tmp_path / "ambiguous", observations=[
        _typed_observation("one", resolution_axis_1_m=1.0, resolution_axis_2_m=1.0),
        _typed_observation("two", start=3.0, end=5.0, longitude=20.0001, resolution_axis_1_m=0.5, resolution_axis_2_m=0.5),
    ])
    result = best_point_resolution(ambiguous, {"latitude_deg": 10, "longitude_deg": 20, "point_tolerance_deg": 0.001})
    assert result["status"] == "ambiguous_point"
    assert result["blocker"]["facts"]["location_count"] == 2


def test_incomplete_source_is_not_reported_as_threshold_failure(tmp_path: Path):
    threshold = _typed_product(tmp_path / "threshold", observations=[
        _typed_observation("threshold", snr_db=1.0, resolution_axis_1_m=1.0, resolution_axis_2_m=1.0),
    ])
    failed = best_point_resolution(threshold, {"latitude_deg": 10, "longitude_deg": 20, "min_snr_db": 10.0})
    assert failed["status"] == "no_qualifying_observation"
    assert failed["blocker"]["code"] == "quality_threshold_failed"
    incomplete = _typed_product(
        tmp_path / "gap",
        analysis={"analysis_id": "gap", "source_run_id": "gap-run", "model_version": "m", "request": {}, "time_start_s": 0.0, "time_end_s": 10.0, "completeness_disposition": "source_gap"},
        observations=[_typed_observation("gap", disposition="source_gap")],
        metadata={"evaluated_points": [{"latitude_deg": 10.0, "longitude_deg": 20.0}]},
    )
    result = best_point_resolution(incomplete, {"latitude_deg": 10, "longitude_deg": 20})
    assert result["status"] == "unavailable"
    assert result["disposition"] == "incomplete_point"
    assert result["blocker"]["code"] == "source_gap"


def test_incomplete_history_row_is_not_reported_as_a_complete_miss(tmp_path: Path):
    root = _typed_product(
        tmp_path,
        observations=[_typed_observation(
            "history-gap",
            disposition="incomplete_history",
            reason_code="history_gap",
        )],
        metadata={"evaluated_points": [{"latitude_deg": 10.0, "longitude_deg": 20.0}]},
    )
    result = best_point_resolution(root, {"latitude_deg": 10.0, "longitude_deg": 20.0})
    assert result["status"] == "unavailable"
    assert result["disposition"] == "incomplete_point"
    assert result["blocker"]["code"] == "source_gap"


def test_complete_geometric_misses_do_not_create_resolution_criterion_groups(tmp_path: Path):
    root = _typed_product(tmp_path, observations=[
        _typed_observation(
            "fwhm-miss", disposition="no_observation", resolution_criterion="fwhm",
        ),
        _typed_observation(
            "sampling-miss", start=3.0, end=5.0, disposition="no_observation",
            resolution_criterion="sampling",
        ),
    ], metadata={"evaluated_points": [{"latitude_deg": 10.0, "longitude_deg": 20.0}]})
    result = best_point_resolution(root, {"latitude_deg": 10.0, "longitude_deg": 20.0})
    assert result["status"] == "no_qualifying_observation"
    assert "blocker" not in result or result["blocker"]["code"] != "resolution_criterion_required"


def test_source_receipt_is_digest_summary_not_full_track_metadata(tmp_path: Path):
    root = _typed_product(
        tmp_path,
        observations=[_typed_observation("obs", resolution_axis_1_m=1.0, resolution_axis_2_m=1.0)],
        metadata={
            "evaluated_points": [{"latitude_deg": 10.0, "longitude_deg": 20.0}],
            "ground_track": [{"time_s": 0.0, "latitude_deg": 1.0, "longitude_deg": 2.0}],
        },
    )
    result = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20})
    assert "manifest" not in result["source"]
    assert "ground_track" not in result["source"]
    assert "evaluated_points" not in result["source"]
    assert result["source"]["manifest_sha256"]


def test_point_query_reports_partial_opportunity_receipt(tmp_path: Path):
    root = _typed_product(
        tmp_path,
        metadata={
            "evaluated_points": [{
                "latitude_deg": 10.0,
                "longitude_deg": 20.0,
                "opportunity_search": {
                    "status": "partial",
                    "partial": True,
                    "searched_start_s": 0.0,
                    "searched_end_s": 10.0,
                    "candidates": [{"candidate_id": "bounded"}],
                    "intervals": [{"start_s": 0.0, "end_s": 10.0}],
                    "budget": {"max_windows_per_interval": 1},
                    "provenance": {"per_interval_limit_applied": True},
                },
            }],
        },
    )
    result = best_point_resolution(root, {"latitude_deg": 10.0, "longitude_deg": 20.0})
    receipt = result["search"]["opportunity_search"]
    assert result["status"] == "no_qualifying_observation"
    assert receipt["status"] == "partial"
    assert receipt["partial"] is True
    assert receipt["candidate_count"] == 1
    assert receipt["provenance"]["per_interval_limit_applied"] is True


def test_bulk_point_and_track_metadata_is_stored_in_indexed_relations(tmp_path: Path):
    root = _typed_product(
        tmp_path,
        observations=[_typed_observation(
            "obs", resolution_axis_1_m=1.0, resolution_axis_2_m=1.0,
            resolution_criterion="first_order_directional",
        )],
        metadata={
            "evaluated_points": [
                {"latitude_deg": 10.0, "longitude_deg": 20.0, "point_product_id": "p-1"},
                {"latitude_deg": 11.0, "longitude_deg": 21.0, "point_product_id": "p-2"},
            ],
            "ground_track": [
                {"time_s": 0.0, "latitude_deg": 1.0, "longitude_deg": 2.0},
                {"time_s": 1.0, "latitude_deg": 1.1, "longitude_deg": 2.1},
            ],
        },
    )
    manifest = validate_imaging_product(root)
    assert manifest["counts"]["evaluated_points"] == 2
    assert manifest["counts"]["ground_track"] == 2
    assert "evaluated_points" not in manifest["metadata"]
    assert "ground_track" not in manifest["metadata"]
    with ImagingReviewStore(root) as store:
        assert store.has_resolution_criterion
        assert store.resolution_criterion_state == "typed"
        assert store.query(
            "SELECT point_product_id FROM imaging_evaluated_points "
            "WHERE analysis_id = ? AND point_lat_deg BETWEEN ? AND ? "
            "ORDER BY point_lat_deg",
            ("typed-analysis", 9.0, 10.5),
        ) == [{"point_product_id": "p-1"}]
        assert store.query(
            "SELECT resolution_criterion FROM imaging_point_observations"
        ) == [{"resolution_criterion": "first_order_directional"}]


def test_point_query_caps_large_metadata_values_and_response_bytes(tmp_path: Path):
    root = _typed_product(
        tmp_path,
        observations=[_typed_observation("obs", resolution_axis_1_m=1.0, resolution_axis_2_m=1.0)],
        metadata={"initial_epoch_utc": "x" * 4096},
    )
    result = best_point_resolution(
        root,
        {"latitude_deg": 10, "longitude_deg": 20},
        max_value_bytes=128,
        max_result_bytes=256,
    )
    assert result["status"] == "unavailable"
    assert result["blocker"]["code"] == "imaging_product_unavailable"

def test_utc_selectors_use_physical_elapsed_seconds_through_leap_second(tmp_path: Path):
    root = _typed_product(
        tmp_path,
        analysis={"analysis_id": "leap", "source_run_id": "leap-run", "model_version": "m", "request": {}, "time_start_s": 0.0, "time_end_s": 5.0},
        observations=[_typed_observation("leap", start=1.25, end=1.75, resolution_axis_1_m=1.0, resolution_axis_2_m=1.0)],
        metadata={"initial_epoch_utc": "2016-12-31T23:59:59Z", "evaluated_points": [{"latitude_deg": 10.0, "longitude_deg": 20.0}]},
    )
    leap = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "at_time", "time_utc": "2016-12-31T23:59:60.250000Z"})
    assert leap["status"] == "available"
    end = best_point_resolution(root, {"latitude_deg": 10, "longitude_deg": 20, "time_selector": "at_time", "time_utc": "2016-12-31T23:59:60.750000Z"})
    assert end["status"] == "no_qualifying_observation"
