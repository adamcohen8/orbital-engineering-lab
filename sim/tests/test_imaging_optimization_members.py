from __future__ import annotations

import pytest

from sim.imaging.optimization_members import (
    OptimizationMemberError,
    _literal_id,
    load_member,
    validate_member_compatibility,
)
from sim.imaging.quality_store import write_quality_product
from sim.imaging.store import write_imaging_product


def _quality_product(path, *, epoch=2451545.0, mode=None, criterion="coarser_axis_m", convention="range_projection", run_id="run-a"):
    request = {
        "view_kind": "collection_opportunities",
        "thresholds": {"max_resolution_m": 2.0, "min_snr_db": 10.0},
    }
    if criterion is not None:
        request["resolution_criterion"] = criterion
    if convention is not None:
        request["ground_resolution_convention"] = convention
    if mode is not None:
        request["payload"] = {"mode": mode}
    return write_quality_product(
        path,
        {
            "analysis_id": "quality-member",
            "source_run_id": run_id,
            "initial_jd_utc": epoch,
            "time_start_s": 0.0,
            "time_end_s": 100.0,
            "view_kind": "collection_opportunities",
            "grid": {"kind": "healpix", "order": 0, "cell_indices": [4], "cell_area_km2": 10.0},
            "request": request,
        },
        [
            {
                "cell_index": 4,
                "latitude_deg": 10.0,
                "longitude_deg": 20.0,
                "result": {
                    "status": "complete",
                    "completeness_disposition": "complete",
                    "qualifying_intervals": [
                        {"start_s": 10.0, "end_s": 20.0, "evidence": {"observation_id": "q-1"}}
                    ],
                },
            }
        ],
    )


def _imaging_product(path, *, epoch=2451545.0, thresholds=None, include_snr=True):
    request = {
        "view_kind": "simulated_acquisitions",
        "pointing": {"mode": "trajectory"},
        "payload": {"mode": "stripmap"},
    }
    if thresholds is not None:
        request["thresholds"] = thresholds
    return write_imaging_product(
        path,
        analysis={
            "analysis_id": "imaging-member",
            "source_run_id": "run-a",
            "model_version": "test",
            "request": request,
            "time_start_s": 0.0,
            "time_end_s": 100.0,
        },
        point_observations=[
            {
                "observation_id": "o-1",
                "point_product_id": "p-1",
                "acquisition_id": "a-1",
                "spacecraft_id": "sat-1",
                "payload_id": "sar-1",
                "mode": "stripmap",
                "view_kind": "simulated_acquisitions",
                "point_lat_deg": 10.0,
                "point_lon_deg": 20.0,
                "start_s": 30.0,
                "end_s": 40.0,
                "coarser_axis_m": 1.0,
                "disposition": "qualifying",
                **({"snr_db": 12.0} if include_snr else {}),
            }
        ],
        metadata={
            "initial_jd_utc": epoch,
            "grid": {"kind": "literal", "cell_area_km2": 2.0},
            "evaluated_points": [{"point_product_id": "p-1", "latitude_deg": 10.0, "longitude_deg": 20.0}],
        },
    )


def test_quality_member_preserves_completion_witness_and_semantics(tmp_path):
    product = tmp_path / "quality"
    _quality_product(product)
    member = load_member(product, member_id="sat-a")
    assert member["member_id"] == "sat-a"
    assert member["epoch"] == 2451545.0
    assert member["semantics"] == "independent_opportunity"
    assert member["grid"]["order"] == 0
    assert member["cells"][0]["weight"] == 10.0
    interval = member["cells"][0]["qualified"][0]
    assert interval["completion_event"] is False
    assert member["cells"][0]["completion_events"] == []


def test_imaging_member_retains_recorded_observation(tmp_path):
    product = tmp_path / "imaging"
    _imaging_product(product)
    member = load_member(product, member_id="sat-a")
    assert member["semantics"] == "recorded"
    assert len(member["cells"]) == 1
    assert member["cells"][0]["id"].startswith("point:+10.000000000,+20.000000000")
    assert member["cells"][0]["qualified"][0]["completion_s"] == 40.0


def test_imaging_completion_missing_same_row_gate_metric_is_unknown(tmp_path):
    """A qualifying disposition cannot satisfy a conjunction with a missing metric."""

    product = tmp_path / "imaging-missing-metric"
    _imaging_product(
        product,
        thresholds={"coarser_axis_m": 1.0, "snr_db": 10.0},
        include_snr=False,
    )
    member = load_member(product, member_id="sat-a")
    cell = member["cells"][0]

    assert cell["completion_events"] == []
    assert cell["qualified"] == []
    assert cell["unknown"][0]["evidence"]["reason"] == "completion_metric_unavailable"
    assert cell["unknown"][0]["evidence"]["missing_metrics"] == ["snr_db"]


def test_imaging_member_reapplies_gate_to_stored_qualifying_row(tmp_path):
    """A geometry-qualified row that misses a requested threshold is not a look."""

    product = tmp_path / "imaging-threshold-failure"
    _imaging_product(product, thresholds={"coarser_axis_m": 0.5})
    member = load_member(product, member_id="sat-a")
    cell = member["cells"][0]

    assert cell["completion_events"] == []
    assert cell["qualified"] == []
    assert cell["evidence"]["nonqualifying"][0]["evidence"]["reason"] == "quality_threshold_failed"


def test_imaging_member_normalizes_evaluator_threshold_aliases(tmp_path):
    product = tmp_path / "imaging-evaluator-alias"
    # These are the names accepted by the native imaging evaluator, rather
    # than the canonical quality-request aliases.
    request = {
        "view_kind": "simulated_acquisitions",
        "pointing": {"mode": "trajectory"},
        "payload": {"mode": "stripmap"},
        "minimum_snr_db": 13.0,
    }
    write_imaging_product(
        product,
        analysis={
            "analysis_id": "imaging-member-alias",
            "source_run_id": "run-a",
            "model_version": "test",
            "request": request,
            "time_start_s": 0.0,
            "time_end_s": 100.0,
        },
        point_observations=[{
            "observation_id": "o-1",
            "point_product_id": "p-1",
            "acquisition_id": "a-1",
            "spacecraft_id": "sat-1",
            "payload_id": "sar-1",
            "mode": "stripmap",
            "view_kind": "simulated_acquisitions",
            "point_lat_deg": 10.0,
            "point_lon_deg": 20.0,
            "start_s": 30.0,
            "end_s": 40.0,
            "coarser_axis_m": 1.0,
            "snr_db": 12.0,
            "disposition": "qualifying",
        }],
        metadata={
            "initial_jd_utc": 2451545.0,
            "grid": {"kind": "literal", "cell_area_km2": 2.0},
            "evaluated_points": [{"point_product_id": "p-1", "latitude_deg": 10.0, "longitude_deg": 20.0}],
        },
    )
    member = load_member(product, member_id="sat-a")
    assert member["gate"]["thresholds"] == {"snr_db": 13.0}
    assert member["cells"][0]["completion_events"] == []


def test_literal_id_preserves_legacy_precision_and_distinguishes_finer_points():
    assert _literal_id(10.0, 20.0) == "point:+10.000000000,+20.000000000,+0.000000"
    assert _literal_id(10.0000000001, 20.0) != _literal_id(10.0000000002, 20.0)


def test_quality_completion_ledger_keeps_each_physical_end(tmp_path):
    product = tmp_path / "quality-events"
    write_quality_product(
        product,
        {
            "analysis_id": "quality-events",
            "source_run_id": "run-a",
            "initial_jd_utc": 2451545.0,
            "time_start_s": 0.0,
            "time_end_s": 100.0,
            "view_kind": "collection_opportunities",
            "request": {"view_kind": "collection_opportunities", "thresholds": {"snr_db": 1.0}},
        },
        [{
            "latitude_deg": 1.0,
            "longitude_deg": 2.0,
            "result": {
                "status": "partial",
                "completeness_disposition": "partial",
                "completion_events": [
                    {"start_s": 10.0, "end_s": 12.0, "completion_s": 12.0, "completion_source": "native_candidate",
                     "observation_id": "a", "metrics": {"snr_db": 8.0}},
                    {"start_s": 20.0, "end_s": 22.0, "completion_s": 22.0, "completion_source": "native_candidate",
                     "observation_id": "b", "metrics": {"snr_db": 9.0}},
                ],
                "qualifying_intervals": [{"start_s": 10.0, "end_s": 22.0}],
                "unknown_intervals": [{"start_s": 12.0, "end_s": 20.0, "reason": "not_evaluated"}],
            },
        }],
    )
    member = load_member(product, member_id="sat-a")
    cell = member["cells"][0]
    assert [event["completion_s"] for event in cell["completion_events"]] == [12.0, 22.0]
    assert [event["evidence"]["observation_id"] for event in cell["completion_events"]] == ["a", "b"]
    assert cell["unknown"][0]["start_s"] == 12.0


def test_scientific_digest_ignores_transport_run_identity(tmp_path):
    def make(path, run_id):
        write_quality_product(
            path,
            {
                "analysis_id": f"analysis-{run_id}",
                "source_run_id": run_id,
                "source_database_sha256": "a" * 64,
                "source_config_sha256": "b" * 64,
                "initial_jd_utc": 2451545.0,
                "time_start_s": 0.0,
                "time_end_s": 10.0,
                "request": {"view_kind": "collection_opportunities", "thresholds": {"snr_db": 1.0}},
            },
            [{"latitude_deg": 1.0, "longitude_deg": 2.0, "result": {
                "status": "complete", "completeness_disposition": "complete",
                "completion_events": [{"start_s": 2.0, "end_s": 3.0, "completion_s": 3.0,
                                       "observation_id": "logical-look", "metrics": {"snr_db": 5.0}}],
            }}],
        )
    one, two = tmp_path / "one", tmp_path / "two"
    make(one, "run-one")
    make(two, "run-two")
    first = load_member(one, member_id="a")
    second = load_member(two, member_id="b")
    assert first["scientific_records_sha256"] == second["scientific_records_sha256"]
    assert first["product_manifest_sha256"] != second["product_manifest_sha256"]


def test_unverified_or_censored_completion_is_unknown(tmp_path):
    product = tmp_path / "quality-unverified"
    write_quality_product(
        product,
        {
            "analysis_id": "quality-unverified",
            "source_run_id": "run-a",
            "initial_jd_utc": 2451545.0,
            "time_start_s": 0.0,
            "time_end_s": 10.0,
            "request": {"view_kind": "collection_opportunities", "thresholds": {"snr_db": 1.0}},
        },
        [{"latitude_deg": 1.0, "longitude_deg": 2.0, "result": {
            "status": "partial", "completeness_disposition": "partial",
            "completion_events": [
                {"start_s": 2.0, "end_s": 3.0, "completion_s": 3.0,
                 "observation_id": "legacy", "metrics": {"snr_db": 5.0}},
                {"start_s": 4.0, "end_s": 5.0, "completion_s": 5.0,
                 "completion_source": "native_candidate", "start_censored": True,
                 "observation_id": "censored", "metrics": {"snr_db": 5.0}},
            ],
        }}],
    )
    cell = load_member(product, member_id="sat-a")["cells"][0]
    assert cell["completion_events"] == []
    assert {item["evidence"]["reason"] for item in cell["unknown"]} >= {
        "completion_source_unverified", "completion_support_censored"
    }


def test_native_completion_missing_same_row_metric_is_unknown(tmp_path):
    product = tmp_path / "quality-missing-metric"
    write_quality_product(
        product,
        {
            "analysis_id": "quality-missing-metric",
            "source_run_id": "run-a",
            "initial_jd_utc": 2451545.0,
            "time_start_s": 0.0,
            "time_end_s": 10.0,
            "request": {
                "view_kind": "collection_opportunities",
                "thresholds": {"coarser_axis_m": 1.0, "snr_db": 10.0},
                "resolution_criterion": "ideal",
                "ground_resolution_convention": "range_projection",
            },
        },
        [{
            "latitude_deg": 1.0,
            "longitude_deg": 2.0,
            "result": {
                "status": "complete",
                "completeness_disposition": "complete",
                "completion_events": [{
                    "start_s": 2.0,
                    "end_s": 3.0,
                    "completion_s": 3.0,
                    "completion_source": "native_candidate",
                    "observation_id": "native-look",
                    "metrics": {"coarser_axis_m": 0.5},
                }],
            },
        }],
    )
    cell = load_member(product, member_id="sat-a")["cells"][0]
    assert cell["completion_events"] == []
    assert cell["unknown"][0]["evidence"]["reason"] == "completion_metric_unavailable"
    assert cell["unknown"][0]["evidence"]["missing_metrics"] == ["snr_db"]


def test_incomplete_quality_target_becomes_unknown_horizon(tmp_path):
    product = tmp_path / "quality"
    write_quality_product(
        product,
        {
            "analysis_id": "quality-member",
            "source_run_id": "run-a",
            "initial_jd_utc": 2451545.0,
            "time_start_s": 0.0,
            "time_end_s": 100.0,
            "request": {"view_kind": "simulated_acquisitions"},
        },
        [{"latitude_deg": 1.0, "longitude_deg": 2.0, "result": {"status": "partial", "completeness_disposition": "partial"}}],
    )
    member = load_member(product, member_id="sat-a")
    assert member["cells"][0]["qualified"] == []
    assert member["cells"][0]["unknown"][0]["start_s"] == 0.0
    assert member["cells"][0]["unknown"][0]["end_s"] == 100.0


def test_compatibility_rejects_elapsed_only_and_mismatched_grid():
    member = {"grid": {"kind": "literal"}, "epoch": None, "start_s": 0.0, "end_s": 1.0, "semantics": "recorded", "gate": {}, "cells": []}
    with pytest.raises(OptimizationMemberError, match="epoch"):
        validate_member_compatibility([member])
    first = {**member, "epoch": 2451545.0}
    second = {**first, "grid": {"kind": "healpix"}}
    with pytest.raises(OptimizationMemberError, match="grid"):
        validate_member_compatibility([first, second])


def test_comparable_payload_modes_share_quality_gate_but_keep_mode_provenance(tmp_path):
    """Stripmap and spotlight may share one physical metric definition.

    Sensor mode is deliberately retained on each member for witness and
    provenance review.  It is not, by itself, a reason to reject a fleet when
    the requested metric, resolution criterion, convention, and thresholds
    are the same.
    """

    stripmap = tmp_path / "stripmap"
    spotlight = tmp_path / "spotlight"
    _quality_product(stripmap, mode="stripmap", run_id="stripmap-run")
    _quality_product(spotlight, mode="spotlight", run_id="spotlight-run")

    one = load_member(stripmap, member_id="stripmap")
    two = load_member(spotlight, member_id="spotlight")
    common = validate_member_compatibility([one, two])

    assert common["member_count"] == 2
    assert one["gate"]["sensor_mode"] == "stripmap"
    assert two["gate"]["sensor_mode"] == "spotlight"
    assert one["gate"]["resolution_criterion"] == two["gate"]["resolution_criterion"]
    assert one["gate"]["ground_resolution_convention"] == two["gate"]["ground_resolution_convention"]


def test_incompatible_resolution_criterion_is_rejected_from_native_metadata(tmp_path):
    """A mode change is compatible; a change in physical criterion is not."""

    reference = tmp_path / "reference"
    incompatible = tmp_path / "incompatible"
    _quality_product(reference, mode="stripmap", criterion="coarser_axis_m", run_id="reference-run")
    _quality_product(incompatible, mode="spotlight", criterion="three_db_width", run_id="incompatible-run")

    one = load_member(reference, member_id="reference")
    two = load_member(incompatible, member_id="incompatible")
    with pytest.raises(OptimizationMemberError, match="gate"):
        validate_member_compatibility([one, two])


def test_unresolved_legacy_gate_is_allowed_for_one_member_but_not_a_fleet(tmp_path):
    """A legacy single product remains inspectable; fleet comparison is conservative."""

    first_dir = tmp_path / "legacy-one"
    second_dir = tmp_path / "legacy-two"
    _quality_product(first_dir, criterion=None, convention=None, run_id="legacy-one")
    _quality_product(second_dir, criterion=None, convention=None, run_id="legacy-two")
    one = load_member(first_dir, member_id="one")
    two = load_member(second_dir, member_id="two")

    # A historical product can still be scored as a one-member design; no
    # physical definition is invented by the adapter.
    assert validate_member_compatibility([one])["member_count"] == 1
    with pytest.raises(OptimizationMemberError, match="criterion"):
        validate_member_compatibility([one, two])


def test_map_cell_joins_the_point_observation_by_coordinates(tmp_path):
    """A shared collection may have multiple point observations at one epoch."""

    product = tmp_path / "imaging"
    analysis = {
        "analysis_id": "map-member",
        "source_run_id": "run-map",
        "model_version": "test",
        "request": {
            "view_kind": "simulated_acquisitions",
            "pointing": {"mode": "trajectory"},
            "payload": {"mode": "stripmap"},
        },
        "time_start_s": 0.0,
        "time_end_s": 10.0,
    }
    collection = {
        "collection_id": "shared-collection",
        "spacecraft_id": "sat",
        "payload_id": "sar",
        "mode": "stripmap",
        "view_kind": "simulated_acquisitions",
        "start_s": 1.0,
        "end_s": 2.0,
    }
    observations = [
        {
            "observation_id": "point-a",
            "point_product_id": "product-a",
            "acquisition_id": "shared-collection",
            "spacecraft_id": "sat",
            "payload_id": "sar",
            "mode": "stripmap",
            "view_kind": "simulated_acquisitions",
            "point_lat_deg": 2.0,
            "point_lon_deg": 3.0,
            "point_height_km": 1.0,
            "start_s": 1.0,
            "end_s": 2.0,
            "coarser_axis_m": 1.0,
            "snr_db": 15.0,
            "disposition": "qualifying",
        },
        {
            "observation_id": "point-b",
            "point_product_id": "product-b",
            "acquisition_id": "shared-collection",
            "spacecraft_id": "sat",
            "payload_id": "sar",
            "mode": "stripmap",
            "view_kind": "simulated_acquisitions",
            "point_lat_deg": 1.0,
            "point_lon_deg": 3.0,
            "point_height_km": 0.0,
            "start_s": 1.0,
            "end_s": 2.0,
            "coarser_axis_m": 1.0,
            "snr_db": 5.0,
            "disposition": "qualifying",
        },
    ]
    cells = [{
        "cell_index": 0,
        "collection_id": "shared-collection",
        "view_kind": "simulated_acquisitions",
        "start_s": 1.0,
        "end_s": 2.0,
        "point_lat_deg": 2.0,
        "point_lon_deg": 3.0,
        "point_height_km": 1.0,
        "point_product_id": "product-a",
        "observation_id": "point-a",
        "metrics": {"coarser_axis_m": 1.0, "snr_db": 99.0},
        "disposition": "qualifying",
    }]
    write_imaging_product(
        product,
        analysis=analysis,
        collections=[collection],
        point_observations=observations,
        cell_observations=cells,
        metadata={"initial_jd_utc": 2451545.0, "grid": {"kind": "healpix", "order": 0}},
    )

    event = load_member(product, member_id="member")["cells"][0]["completion_events"][0]
    assert event["evidence"]["observation_id"] == "point-a"
    assert event["evidence"]["snr_db"] == pytest.approx(15.0)


def test_map_cell_with_ambiguous_legacy_witness_stays_unknown(tmp_path):
    """Legacy cells without a witness ID must not pick one of two heights."""

    product = tmp_path / "ambiguous-imaging"
    analysis = {
        "analysis_id": "ambiguous-member",
        "source_run_id": "run-ambiguous",
        "model_version": "test",
        "request": {"view_kind": "simulated_acquisitions", "payload": {"mode": "stripmap"}},
        "time_start_s": 0.0,
        "time_end_s": 10.0,
    }
    collection = {
        "collection_id": "shared-collection",
        "spacecraft_id": "sat",
        "payload_id": "sar",
        "mode": "stripmap",
        "view_kind": "simulated_acquisitions",
        "start_s": 1.0,
        "end_s": 2.0,
    }
    observations = [
        {
            "observation_id": "point-low",
            "point_product_id": "product-low",
            "acquisition_id": "shared-collection",
            "spacecraft_id": "sat",
            "payload_id": "sar",
            "mode": "stripmap",
            "view_kind": "simulated_acquisitions",
            "point_lat_deg": 2.0,
            "point_lon_deg": 3.0,
            "point_height_km": 1.0,
            "start_s": 1.0,
            "end_s": 2.0,
            "coarser_axis_m": 1.0,
            "snr_db": 15.0,
            "disposition": "qualifying",
        },
        {
            "observation_id": "point-high",
            "point_product_id": "product-high",
            "acquisition_id": "shared-collection",
            "spacecraft_id": "sat",
            "payload_id": "sar",
            "mode": "stripmap",
            "view_kind": "simulated_acquisitions",
            "point_lat_deg": 2.0,
            "point_lon_deg": 3.0,
            "point_height_km": 2.0,
            "start_s": 1.0,
            "end_s": 2.0,
            "coarser_axis_m": 1.0,
            "snr_db": 25.0,
            "disposition": "qualifying",
        },
    ]
    cells = [{
        "cell_index": 0,
        "collection_id": "shared-collection",
        "view_kind": "simulated_acquisitions",
        "start_s": 1.0,
        "end_s": 2.0,
        "point_lat_deg": 2.0,
        "point_lon_deg": 3.0,
        "metrics": {"coarser_axis_m": 1.0, "snr_db": 99.0},
        "disposition": "qualifying",
    }]
    write_imaging_product(
        product,
        analysis=analysis,
        collections=[collection],
        point_observations=observations,
        cell_observations=cells,
        metadata={"initial_jd_utc": 2451545.0, "grid": {"kind": "healpix", "order": 0}},
    )

    cell = load_member(product, member_id="member")["cells"][0]
    assert cell["completion_events"] == []
    assert cell["unknown"][0]["evidence"]["reason"] == "physical_completion_witness_unavailable"

    height_bound_product = tmp_path / "height-bound-imaging"
    height_bound_cell = {**cells[0], "point_height_km": 2.0}
    write_imaging_product(
        height_bound_product,
        analysis=analysis,
        collections=[collection],
        point_observations=observations,
        cell_observations=[height_bound_cell],
        metadata={"initial_jd_utc": 2451545.0, "grid": {"kind": "healpix", "order": 0}},
    )
    event = load_member(height_bound_product, member_id="member")["cells"][0]["completion_events"][0]
    assert event["evidence"]["observation_id"] == "point-high"
    assert event["evidence"]["snr_db"] == pytest.approx(25.0)


def test_map_cell_unknown_explicit_witness_fails_closed(tmp_path):
    product = tmp_path / "unknown-witness"
    analysis = {
        "analysis_id": "unknown-witness-member",
        "source_run_id": "run-unknown-witness",
        "model_version": "test",
        "request": {"view_kind": "simulated_acquisitions", "payload": {"mode": "stripmap"}},
        "time_start_s": 0.0,
        "time_end_s": 10.0,
    }
    collection = {
        "collection_id": "collection",
        "spacecraft_id": "sat",
        "payload_id": "sar",
        "mode": "stripmap",
        "view_kind": "simulated_acquisitions",
        "start_s": 1.0,
        "end_s": 2.0,
    }
    observation = {
        "observation_id": "actual",
        "point_product_id": "product",
        "acquisition_id": "collection",
        "spacecraft_id": "sat",
        "payload_id": "sar",
        "mode": "stripmap",
        "view_kind": "simulated_acquisitions",
        "point_lat_deg": 2.0,
        "point_lon_deg": 3.0,
        "start_s": 1.0,
        "end_s": 2.0,
        "coarser_axis_m": 1.0,
        "snr_db": 15.0,
        "disposition": "qualifying",
    }
    cell = {
        "cell_index": 0,
        "collection_id": "collection",
        "view_kind": "simulated_acquisitions",
        "start_s": 1.0,
        "end_s": 2.0,
        "point_lat_deg": 2.0,
        "point_lon_deg": 3.0,
        "observation_id": "missing",
        "metrics": {"coarser_axis_m": 1.0, "snr_db": 99.0},
        "disposition": "qualifying",
    }
    write_imaging_product(
        product,
        analysis=analysis,
        collections=[collection],
        point_observations=[observation],
        cell_observations=[cell],
        metadata={"initial_jd_utc": 2451545.0, "grid": {"kind": "healpix", "order": 0}},
    )
    with pytest.raises(OptimizationMemberError, match="unknown observation_id"):
        load_member(product, member_id="member")
