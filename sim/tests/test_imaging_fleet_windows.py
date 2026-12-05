from __future__ import annotations

from pathlib import Path

import pytest

from sim.analysis.healpix import WGS84_SURFACE_AREA_KM2, healpix_npix
from sim.imaging.fleet_windows import (
    FleetVariant,
    FleetWindowsError,
    analyze_fleet_variants,
    analyze_fleet_windows,
    rolling_windows,
)
from sim.imaging.store import write_imaging_product


def _product(
    root: Path,
    name: str,
    spacecraft_id: str,
    rows: list[tuple[float, float, dict[str, float]]],
    *,
    epoch: float = 2451545.0,
    time_end_s: float = 20.0,
) -> Path:
    path = root / name
    write_imaging_product(
        path,
        analysis={
            "analysis_id": name,
            "source_run_id": f"run-{name}",
            "source_database_sha256": (name.encode().hex() * 64)[:64],
            "source_config_sha256": ("c" + name.encode().hex() * 64)[:64],
            "model_version": "fleet-test-v1",
            "request": {},
            "time_start_s": 0.0,
            "time_end_s": time_end_s,
        },
        collections=[
            {
                "collection_id": f"collection-{name}",
                "spacecraft_id": spacecraft_id,
                "payload_id": "sar",
                "mode": "spotlight",
                "view_kind": "simulated_acquisitions",
                "start_s": 0.0,
                "end_s": time_end_s,
            }
        ],
        cell_observations=[
            {
                "cell_index": 0,
                "collection_id": f"collection-{name}",
                "view_kind": "simulated_acquisitions",
                "start_s": start,
                "end_s": end,
                "metrics": metrics,
            }
            for start, end, metrics in rows
        ],
        metadata={"initial_jd_utc": epoch},
    )
    return path


def _windows() -> tuple[dict[str, float | str], ...]:
    return (
        {"id": "w0", "start_s": 0.0, "end_s": 10.0},
        {"id": "w1", "start_s": 10.0, "end_s": 20.0},
    )


def _rows(*, snr_db: float) -> list[tuple[float, float, dict[str, float]]]:
    return [
        (0.0, 10.0, {"coarser_axis_m": 2.0, "snr_db": snr_db}),
        (10.0, 20.0, {"coarser_axis_m": 2.0, "snr_db": snr_db}),
    ]


def test_rolling_windows_are_explicit_and_omit_partial_tail() -> None:
    windows = rolling_windows(0.0, 25.0, 10.0, 10.0, prefix="pass")
    assert [(item.window_id, item.start_s, item.end_s) for item in windows] == [
        ("pass_0000", 0.0, 10.0),
        ("pass_0001", 10.0, 20.0),
    ]


def test_fleet_requires_same_collection_thresholds_and_returns_smallest_tested_subset(tmp_path: Path) -> None:
    first = _product(tmp_path, "one", "sat-one", _rows(snr_db=5.0))
    second = _product(tmp_path, "two", "sat-two", _rows(snr_db=12.0))
    report = analyze_fleet_windows(
        {"one": first, "two": second},
        [
            {"id": "one-only", "members": ["one"]},
            {"id": "two-only", "members": ["two"]},
            {"id": "tested-pair", "members": ["one", "two"]},
        ],
        _windows(),
        variant=FleetVariant("quality", thresholds={"snr_db": 10.0}),
        order=0,
        region_cell_indices=(0,),
        denominator_cell_indices=(0,),
        target_area_fraction=1.0,
        target_window_fraction=1.0,
    )
    assert report.status == "qualifying"
    assert report.smallest_tested_qualifying_fleet is not None
    assert report.smallest_tested_qualifying_fleet.subset_id == "two-only"
    assert report.smallest_tested_qualifying_fleet.fleet_size == 1
    assert report.smallest_tested_qualifying_fleet.area_window_fraction == pytest.approx(1.0)
    assert report.evidence["same_collection_gate"] is True
    assert report.evidence["tested_subsets_only"] is True


def test_equal_area_region_denominator_and_full_window_availability(tmp_path: Path) -> None:
    complete = _product(tmp_path, "complete", "sat-complete", _rows(snr_db=12.0))
    short = _product(tmp_path, "short", "sat-short", _rows(snr_db=12.0), time_end_s=15.0)
    report = analyze_fleet_windows(
        {"complete": complete, "short": short},
        [{"id": "pair", "members": ["complete", "short"]}],
        _windows(),
        variant=FleetVariant("geometry", variant_kind="geometry"),
        order=0,
        region_cell_indices=(0,),
        denominator_cell_indices=(0, 1),
        target_area_fraction=0.5,
        target_window_fraction=1.0,
    )
    result = report.subset_results[0]
    assert result.status == "unavailable"
    assert result.reason_code == "full_window_availability_not_recorded"
    assert result.windows[0].covered_fraction == pytest.approx(0.5)
    assert result.windows[1].status == "unavailable"
    expected_area = 2.0 * WGS84_SURFACE_AREA_KM2 / healpix_npix(0)
    assert result.windows[0].denominator_area_km2 == pytest.approx(expected_area)
    assert report.denominator_area_km2 == pytest.approx(expected_area)


def test_different_epochs_and_repeated_spacecraft_cannot_form_a_fleet(tmp_path: Path) -> None:
    first = _product(tmp_path, "first", "same-satellite", _rows(snr_db=12.0))
    second = _product(tmp_path, "second", "same-satellite", _rows(snr_db=12.0), epoch=2451546.0)
    with pytest.raises(FleetWindowsError, match="different absolute UTC"):
        analyze_fleet_windows(
            {"first": first, "second": second},
            [{"id": "pair", "members": ["first", "second"]}],
            _windows(),
            order=0,
            region_cell_indices=(0,),
            denominator_cell_indices=(0,),
        )

    second_same_epoch = _product(tmp_path, "second_same_epoch", "same-satellite", _rows(snr_db=12.0))
    report = analyze_fleet_windows(
        {"first": first, "second": second_same_epoch},
        [{"id": "pair", "members": ["first", "second"]}],
        _windows(),
        order=0,
        region_cell_indices=(0,),
        denominator_cell_indices=(0,),
    )
    assert report.status == "no_tested_fleet_qualifies"
    assert report.subset_results[0].reason_code == "repeated_spacecraft_member"
    assert report.evidence["simultaneous_spotlight_claim"] is False


def test_variant_requires_recorded_aperture_evidence_and_rejects_opportunity_union(tmp_path: Path) -> None:
    product = _product(tmp_path, "one", "sat-one", _rows(snr_db=12.0))
    with pytest.raises(FleetWindowsError, match="not simultaneous"):
        analyze_fleet_windows(
            {"one": product},
            [{"id": "one", "members": ["one"]}],
            _windows(),
            variant=FleetVariant("opportunities", view_kind="collection_opportunities"),
            order=0,
            region_cell_indices=(0,),
            denominator_cell_indices=(0,),
        )
    report = analyze_fleet_windows(
        {"one": product},
        [{"id": "one", "members": ["one"]}],
        _windows(),
        variant=FleetVariant(
            "aperture",
            variant_kind="aperture",
            required_metrics=("effective_aperture_angle_rad",),
        ),
        order=0,
        region_cell_indices=(0,),
        denominator_cell_indices=(0,),
    )
    assert report.status == "unsupported_evidence"
    assert report.evidence["unsupported_members"] == {"one": ["effective_aperture_angle_rad"]}


def test_region_must_be_inside_equal_area_denominator(tmp_path: Path) -> None:
    product = _product(tmp_path, "one", "sat-one", _rows(snr_db=12.0))
    with pytest.raises(FleetWindowsError, match="subset of denominator"):
        analyze_fleet_windows(
            {"one": product},
            [{"id": "one", "members": ["one"]}],
            _windows(),
            order=0,
            region_cell_indices=(0, 1),
            denominator_cell_indices=(0,),
        )


def test_allowed_opportunity_products_are_never_reported_as_simultaneous(tmp_path: Path) -> None:
    product = _product(tmp_path, "one", "sat-one", _rows(snr_db=12.0))
    report = analyze_fleet_windows(
        {"one": product},
        [{"id": "one", "members": ["one"]}],
        _windows(),
        variant=FleetVariant("opportunities", view_kind="collection_opportunities"),
        allow_opportunity_products=True,
        order=0,
        region_cell_indices=(0,),
        denominator_cell_indices=(0,),
    )
    assert report.status == "not_simultaneous_evidence"
    assert report.smallest_tested_qualifying_fleet is None
    assert report.evidence["simultaneous_spotlight_claim"] is False


def test_variant_analysis_reuses_generator_inputs(tmp_path: Path) -> None:
    product = _product(tmp_path, "one", "sat-one", _rows(snr_db=12.0))
    reports = analyze_fleet_variants(
        {"one": product},
        (subset for subset in [{"id": "one", "members": ["one"]}]),
        (window for window in _windows()),
        (variant for variant in [
            FleetVariant("quality", thresholds={"snr_db": 10.0}),
            FleetVariant("geometry", variant_kind="geometry"),
        ]),
        order=0,
        region_cell_indices=(0,),
        denominator_cell_indices=(0,),
    )
    assert [report.variant.variant_id for report in reports] == ["quality", "geometry"]
    assert all(report.subset_results[0].requested_window_count == 2 for report in reports)


def test_variant_mapping_treats_single_mode_and_metric_as_one_name() -> None:
    variant = FleetVariant.from_mapping(
        {
            "id": "single-mode",
            "allowed_modes": "spotlight",
            "required_metrics": "snr_db",
        }
    )
    assert variant.allowed_modes == ("spotlight",)
    assert "snr_db" in variant.required_metrics
    assert all(len(name) > 1 for name in variant.allowed_modes)
