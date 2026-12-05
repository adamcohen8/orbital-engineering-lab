"""Ground-plane SAR impulse-response regressions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim.imaging.sar_ground_response import (
    _normal_ecef,
    compute_sar_ground_response,
    derive_orthogonal_slant_image_basis,
    derive_sar_ground_response,
    derive_slant_image_basis_from_arp,
    wgs84_geodetic_normal_ecef,
)
from sim.utils.geodesy import geodetic_to_ecef_km


def _response(**overrides):
    values = {
        "row_axis_ecef": (0.6, 0.0, 0.8),
        "col_axis_ecef": (0.0, 1.0, 0.0),
        "surface_normal_ecef": (0.0, 0.0, 1.0),
        "slant_range_resolution_m": 3.0,
        "slant_azimuth_resolution_m": 4.0,
        "resolution_criterion": "three_db_width",
        "processing_weight": "uniform",
    }
    values.update(overrides)
    return compute_sar_ground_response(**values)


def test_wgs84_geodetic_normal_is_latitude_longitude_direction() -> None:
    normal = wgs84_geodetic_normal_ecef(45.0, 30.0)
    expected = np.array(
        [math.cos(math.radians(45.0)) * math.cos(math.radians(30.0)),
         math.cos(math.radians(45.0)) * math.sin(math.radians(30.0)),
         math.sin(math.radians(45.0))]
    )
    assert normal == pytest.approx(expected)
    assert np.linalg.norm(normal) == pytest.approx(1.0)


def test_elevated_high_latitude_target_uses_geodetic_not_ecef_radius_normal() -> None:
    latitude, longitude, altitude_km = 82.0, -130.0, 2.4
    target = geodetic_to_ecef_km(latitude, longitude, altitude_km)
    assert _normal_ecef(target) == pytest.approx(
        wgs84_geodetic_normal_ecef(latitude, longitude), abs=1.0e-12
    )


def test_broadside_ground_cuts_match_scalar_projection_and_jacobian() -> None:
    result = _response()
    # The row/LOS axis has horizontal projection sin(i)=0.6; the col axis is
    # already horizontal and perpendicular to physical ground range.
    assert result.ground_range_resolution_m == pytest.approx(3.0 / 0.6)
    assert result.ground_azimuth_resolution_m == pytest.approx(4.0)
    assert result.legacy_ground_range_resolution_m == pytest.approx(3.0 / 0.6)
    assert result.ground_area_jacobian == pytest.approx(1.0 / 0.6)
    assert result.ground_response_area_m2 == pytest.approx(3.0 * 4.0 / 0.6)
    assert result.coarser_resolution_m == pytest.approx(5.0)
    assert result.coarser_resolution_label == "max_ground_range_and_ground_azimuth_named_cuts"


@pytest.mark.parametrize("azimuth_width_factor", [0.65, 1.7])
def test_calibrated_pure_azimuth_cut_preserves_supplied_fwhm(
    azimuth_width_factor: float,
) -> None:
    """A pure image-Col cut must equal the supplied calibrated FWHM."""

    result = compute_sar_ground_response(
        row_axis_ecef=(1.0, 0.0, 0.0),
        col_axis_ecef=(0.0, 1.0, 0.0),
        surface_normal_ecef=(0.0, 0.0, 1.0),
        slant_range_resolution_m=2.0,
        slant_azimuth_resolution_m=0.4,
        resolution_criterion="three_db_width",
        processing_weight="uniform",
        range_width_factor=1.25,
        azimuth_width_factor=azimuth_width_factor,
    )
    assert result.available
    # The ground azimuth direction is exactly the image Col.  The expected
    # width is therefore the independent supplied FWHM, not a re-scaled
    # intrinsic-window width.
    assert result.ground_azimuth_resolution_m == pytest.approx(0.4, abs=1.0e-12)


def test_oblique_los_coupling_changes_true_ground_range_cut() -> None:
    # The LOS row contains both horizontal components while the finite
    # aperture col is the ECEF y direction.  The physical ground-range cut
    # therefore has nonzero projections into both separable slant axes.
    row = (0.6, 0.3, math.sqrt(0.55))
    result = _response(row_axis_ecef=row)
    assert np.asarray(result.projection_matrix) == pytest.approx(
        np.array(((math.sqrt(0.45), math.sqrt(0.20)), (0.0, math.sqrt(0.80))))
    )
    assert result.legacy_ground_range_resolution_m == pytest.approx(3.0 / math.sqrt(0.45))
    # Independent uniform sinc^2 product solve for this exact projection.
    assert result.ground_range_resolution_m == pytest.approx(4.045566193891041, rel=1.0e-10)
    assert result.ground_range_resolution_m < result.legacy_ground_range_resolution_m
    assert result.ground_azimuth_resolution_m == pytest.approx(4.0 / math.sqrt(0.80))


def test_squint_sign_reversal_preserves_widths_and_area() -> None:
    values = []
    for squint in (0.2, -0.2):
        incidence = 0.6
        values.append(
            _response(
                row_axis_ecef=(
                    math.sin(incidence) * math.cos(squint),
                    math.sin(incidence) * math.sin(squint),
                    math.cos(incidence),
                ),
            )
        )
    positive, negative = values
    assert positive.ground_range_resolution_m == pytest.approx(negative.ground_range_resolution_m)
    assert positive.ground_azimuth_resolution_m == pytest.approx(negative.ground_azimuth_resolution_m)
    assert positive.ground_area_jacobian == pytest.approx(negative.ground_area_jacobian)
    assert positive.projection_matrix[0][1] == pytest.approx(-negative.projection_matrix[0][1])


@pytest.mark.parametrize("processing_weight", ["uniform", "hamming", "hann"])
def test_standard_window_ground_cuts_remain_available(processing_weight: str) -> None:
    result = _response(processing_weight=processing_weight)
    assert result.available
    assert result.ground_range_resolution_m is not None
    assert result.ground_azimuth_resolution_m is not None
    assert result.ground_response_area_m2 is not None


def test_custom_response_is_unavailable_but_legacy_ground_range_is_retained() -> None:
    result = _response(
        processing_weight="measured_ipf_v3",
        resolution_criterion="custom",
        range_width_factor=1.25,
        azimuth_width_factor=0.8,
    )
    assert not result.available
    assert result.reason is not None
    assert result.ground_range_resolution_m is None
    assert result.ground_azimuth_resolution_m is None
    assert result.legacy_ground_range_resolution_m == pytest.approx(5.0)
    assert result.ground_area_jacobian == pytest.approx(1.0 / 0.6)


def test_nadir_and_degenerate_axes_fail_closed() -> None:
    with pytest.raises(ValueError, match="ground range is undefined"):
        _response(row_axis_ecef=(0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="nonzero magnitude"):
        _response(col_axis_ecef=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="surface_normal_ecef"):
        _response(surface_normal_ecef=(0.0, 0.0, 0.0))


def test_geodetic_normal_entrypoint_matches_explicit_normal() -> None:
    from_lat_lon = compute_sar_ground_response(
        row_axis_ecef=(0.5, 0.0, math.sqrt(0.75)),
        col_axis_ecef=(0.0, 1.0, 0.0),
        latitude_deg=45.0,
        longitude_deg=30.0,
        slant_range_resolution_m=3.0,
        slant_azimuth_resolution_m=4.0,
        resolution_criterion="three_db_width",
    )
    explicit = compute_sar_ground_response(
        row_axis_ecef=(0.5, 0.0, math.sqrt(0.75)),
        col_axis_ecef=(0.0, 1.0, 0.0),
        surface_normal_ecef=wgs84_geodetic_normal_ecef(45.0, 30.0),
        slant_range_resolution_m=3.0,
        slant_azimuth_resolution_m=4.0,
        resolution_criterion="three_db_width",
    )
    assert from_lat_lon.ground_range_direction_ecef == pytest.approx(explicit.ground_range_direction_ecef)
    assert from_lat_lon.ground_azimuth_direction_ecef == pytest.approx(explicit.ground_azimuth_direction_ecef)
    assert np.asarray(from_lat_lon.projection_matrix) == pytest.approx(np.asarray(explicit.projection_matrix))
    assert from_lat_lon.ground_range_resolution_m == pytest.approx(explicit.ground_range_resolution_m)
    assert from_lat_lon.ground_azimuth_resolution_m == pytest.approx(explicit.ground_azimuth_resolution_m)


def test_pure_radial_arp_motion_does_not_rotate_doppler_col() -> None:
    target = (0.0, 0.0, 0.0)
    transverse_history = ((6.0, -0.1, 8.0), (6.0, 0.0, 8.0), (6.0, 0.1, 8.0))
    radial_history = ((60.0, -1.0, 80.0), (6.0, 0.0, 8.0), (60.0, 1.0, 80.0))
    _, transverse_col = derive_slant_image_basis_from_arp(
        target_ecef_km=target,
        arp_ecef_km=(6.0, 0.0, 8.0),
        arp_history_ecef_km=transverse_history,
    )
    _, radial_col = derive_slant_image_basis_from_arp(
        target_ecef_km=target,
        arp_ecef_km=(6.0, 0.0, 8.0),
        arp_history_ecef_km=radial_history,
    )
    assert radial_col == pytest.approx(transverse_col)
    assert radial_col @ np.array((-0.6, 0.0, -0.8)) == pytest.approx(0.0, abs=1.0e-12)


def test_trajectory_entrypoint_uses_unit_los_gradient_not_observer_radial_baseline() -> None:
    target = (6378.137, 0.0, 0.0)
    los_history = (
        (0.6, -0.075, 0.8),
        (0.6, 0.0, 0.8),
        (0.6, 0.075, 0.8),
    )
    observer_history = ((7000.0, 0.0, 0.0), (7500.0, 1.0, 0.0), (8000.0, 2.0, 0.0))
    result = derive_sar_ground_response(
        convention="directional_half_power",
        target_ecef_km=target,
        observer_ecef_history_km=observer_history,
        line_of_sight_ecef_history=los_history,
        aperture_sample_times_s=(0.0, 1.0, 2.0),
        slant_range_resolution_m=3.0,
        slant_azimuth_resolution_m=4.0,
        resolution_criterion="three_db_width",
        processing_weight="uniform",
        aperture_start_s=0.0,
        aperture_end_s=2.0,
    )
    assert result.available
    assert result.slant_azimuth_axis_ecef[0] == pytest.approx(0.0, abs=1.0e-12)
    assert result.slant_azimuth_axis_ecef[1] == pytest.approx(1.0, abs=1.0e-12)
    assert result.slant_azimuth_axis_ecef[2] == pytest.approx(0.0, abs=1.0e-12)
    assert np.dot(result.slant_range_axis_ecef, result.slant_azimuth_axis_ecef) == pytest.approx(
        0.0, abs=1.0e-12
    )


def test_trajectory_row_uses_interpolated_aperture_midpoint_for_even_nonuniform_history() -> None:
    target = (6378.137, 0.0, 0.0)
    times = (0.0, 0.1, 0.9, 2.0)
    los_history = (
        (0.6, -0.1, 0.8),
        (0.6, -0.05, 0.8),
        (0.6, 0.0, 0.8),
        (0.6, 0.2, 0.8),
    )
    observers = tuple((7000.0 + index, 0.0, 0.0) for index in range(len(times)))
    result = derive_sar_ground_response(
        convention="directional_half_power",
        target_ecef_km=target,
        observer_ecef_history_km=observers,
        line_of_sight_ecef_history=los_history,
        aperture_sample_times_s=times,
        slant_range_resolution_m=3.0,
        slant_azimuth_resolution_m=4.0,
        resolution_criterion="three_db_width",
        processing_weight="uniform",
        aperture_start_s=0.0,
        aperture_end_s=2.0,
    )
    unit_history = np.asarray(los_history, dtype=float)
    unit_history /= np.linalg.norm(unit_history, axis=1)[:, None]
    midpoint_los = unit_history[2] + (unit_history[3] - unit_history[2]) * (1.0 - 0.9) / (2.0 - 0.9)
    midpoint_los /= np.linalg.norm(midpoint_los)
    assert np.asarray(result.slant_range_axis_ecef) == pytest.approx(-midpoint_los)
    assert result.provenance["midpoint_time_s"] == pytest.approx(1.0)


def test_physical_basis_can_be_required_while_custom_axes_remain_explicit() -> None:
    with pytest.raises(ValueError, match="must be orthogonal"):
        _response(
            row_axis_ecef=(0.6, 0.3, math.sqrt(0.55)),
            require_orthogonal_slant_axes=True,
        )
    row, col = derive_orthogonal_slant_image_basis(
        line_of_sight_ecef=(0.6, 0.0, 0.8),
        relative_velocity_ecef=(10.0, 3.0, 0.0),
    )
    assert row @ col == pytest.approx(0.0, abs=1.0e-12)
