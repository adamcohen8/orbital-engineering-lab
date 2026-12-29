"""Focused unit checks for the directional EO post-processing model."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from sim.imaging.electro_optical import (
    DetectorFootprintUnavailableError,
    EOPayload,
    MeasuredResponse,
    detector_surface_projection,
    evaluate_eo_optics_acceptance,
    evaluate_eo_quality,
    evaluate_eo_resolution,
    framing_timing,
    pushbroom_timing,
)


def _payload(**overrides: object) -> EOPayload:
    raw: dict[str, object] = {
        "sensor_id": "eo_fixture",
        "mode": "framing",
        "wavelength_nm": 550.0,
        "aperture_m": 0.2,
        "focal_length_m": 0.5,
        "detector_pitch_um": 5.0,
        "nominal_exposure_s": 0.01,
    }
    raw.update(overrides)
    if "aperture_cross_m" in overrides or "aperture_along_m" in overrides:
        raw.pop("aperture_m", None)
    if "detector_pitch_cross_um" in overrides or "detector_pitch_along_um" in overrides:
        raw.pop("detector_pitch_um", None)
    return EOPayload.from_mapping(raw)


def test_nadir_directional_quality_matches_existing_first_order_equations() -> None:
    payload = _payload()
    result = evaluate_eo_resolution(slant_range_km=500.0, incidence_angle_rad=0.0, payload=payload)
    assert result.cross_track_gsd_m == pytest.approx(5.0)
    assert result.along_track_gsd_m == pytest.approx(5.0)
    assert result.cross_track_diffraction_m == pytest.approx(1.22 * 550e-9 * 500_000.0 / 0.2)
    assert result.cross_track_sampling_m == pytest.approx(10.0)
    assert result.cross_track_resolution_m == pytest.approx(10.0)
    assert result.along_track_resolution_m == pytest.approx(10.0)
    assert result.coarser_axis_m == pytest.approx(10.0)
    assert result.limiting_cross_track == "sampling"


def test_oblique_projection_and_directional_detector_pitch_are_retained() -> None:
    payload = _payload(
        detector_pitch_cross_um=4.0,
        detector_pitch_along_um=8.0,
        aperture_cross_m=0.4,
        aperture_along_m=0.1,
    )
    result = evaluate_eo_resolution(
        slant_range_km=500.0,
        incidence_angle_rad=math.radians(60.0),
        payload=payload,
    )
    assert result.projection_cross_track == pytest.approx(2.0)
    assert result.projection_along_track == pytest.approx(2.0)
    assert result.cross_track_gsd_m == pytest.approx(8.0)
    assert result.along_track_gsd_m == pytest.approx(16.0)
    assert result.cross_track_resolution_m == pytest.approx(16.0)
    assert result.along_track_resolution_m == pytest.approx(32.0)


def test_smear_and_jitter_are_quadrature_terms() -> None:
    payload = _payload(nominal_exposure_s=None)
    result = evaluate_eo_resolution(
        slant_range_km=500.0,
        incidence_angle_rad=0.0,
        payload=payload,
        exposure_s=0.1,
        ground_velocity_along_m_s=20.0,
        jitter_along_rad=3.0e-5,
    )
    base = 10.0
    smear = 2.0
    jitter = 500_000.0 * 3.0e-5
    assert result.along_track_smear_m == pytest.approx(smear)
    assert result.along_track_jitter_m == pytest.approx(jitter)
    assert result.along_track_resolution_m == pytest.approx(math.sqrt(base**2 + smear**2 + jitter**2))
    assert result.limiting_along_track == "jitter"


def test_framing_and_pushbroom_timing_use_point_specific_half_open_intervals() -> None:
    framing = framing_timing(start_s=10.0, exposure_s=2.0)
    assert framing.start_s == pytest.approx(10.0)
    assert framing.end_s == pytest.approx(12.0)
    assert framing.line_start_times_s.tolist() == [10.0]
    assert framing.line_end_times_s.tolist() == [12.0]

    pushbroom = pushbroom_timing(start_s=10.0, line_count=3, line_period_s=2.0, line_exposure_s=1.0)
    assert pushbroom.start_s == pytest.approx(10.0)
    assert pushbroom.end_s == pytest.approx(15.0)
    np.testing.assert_allclose(pushbroom.line_start_times_s, [10.0, 12.0, 14.0])
    np.testing.assert_allclose(pushbroom.line_end_times_s, [11.0, 13.0, 15.0])
    with pytest.raises(ValueError, match="must not exceed"):
        pushbroom_timing(start_s=0.0, line_count=2, line_period_s=1.0, line_exposure_s=1.1)


def test_pushbroom_along_track_gsd_uses_projected_scene_motion_and_line_period() -> None:
    payload = _payload(mode="pushbroom", line_period_s=0.02)
    timing = pushbroom_timing(start_s=0.0, line_count=4, line_period_s=0.02)
    result = evaluate_eo_resolution(
        slant_range_km=500.0,
        incidence_angle_rad=0.0,
        payload=payload,
        timing=timing,
        ground_velocity_along_m_s=120.0,
    )
    assert result.along_track_gsd_m == pytest.approx(120.0 * 0.02)
    implicit = evaluate_eo_resolution(
        slant_range_km=500., incidence_angle_rad=0., payload=payload, ground_velocity_along_m_s=120.,
    )
    assert implicit.along_track_smear_m == pytest.approx(result.along_track_smear_m)
    assert result.along_track_gsd_m != pytest.approx(
        payload.detector_pitch_along_m * 500_000.0 / payload.focal_length_m
    )
    with pytest.raises(ValueError, match="projected scene along-track speed"):
        evaluate_eo_resolution(
            slant_range_km=500.0,
            incidence_angle_rad=0.0,
            payload=payload,
            timing=timing,
        )


def test_measured_fwhm_requires_half_maximum() -> None:
    profile = {
        "cross_track_offsets_m": [-2.0, 0.0, 2.0],
        "cross_track_values": [0.0, 1.0, 0.0],
        "along_track_width_m": 0.8,
    }
    assert MeasuredResponse(**profile).width("cross_track") == pytest.approx(2.0)
    explicit = MeasuredResponse.from_mapping({**profile, "criterion": "fwhm", "level": 0.5})
    assert explicit.width("cross_track") == pytest.approx(2.0)
    assert explicit.width("along_track") == 0.8
    with pytest.raises(ValueError, match="width_at_level"):
        MeasuredResponse(**profile, level=0.9)
    with pytest.raises(ValueError, match="width_at_level"):
        MeasuredResponse.from_mapping({**profile, "criterion": " FWHM ", "level": 0.9})
    response = MeasuredResponse(**profile, criterion="width_at_level", level=0.9)
    assert response.width("cross_track") == pytest.approx(0.4)
    assert response.width("along_track") == 0.8


def test_measured_profile_width_replaces_analytic_baseline_per_axis() -> None:
    response = MeasuredResponse(
        criterion="fwhm",
        cross_track_offsets_m=np.array([-2.0, -1.0, 0.0, 1.0, 2.0]),
        cross_track_values=np.array([0.0, 0.5, 1.0, 0.5, 0.0]),
        along_track_width_m=7.0,
        source_id="fixture-response",
    )
    assert response.width("cross_track") == pytest.approx(2.0)
    assert response.width("along_track") == pytest.approx(7.0)
    result = evaluate_eo_resolution(
        slant_range_km=500.0,
        incidence_angle_rad=0.0,
        payload=_payload(nominal_exposure_s=None),
        response=response,
    )
    assert result.cross_track_measured_m == pytest.approx(2.0)
    assert result.along_track_measured_m == pytest.approx(7.0)
    assert result.cross_track_resolution_m == pytest.approx(2.0)
    assert result.along_track_resolution_m == pytest.approx(7.0)


def test_measured_profile_requires_level_crossings_inside_both_boundaries() -> None:
    with pytest.raises(ValueError, match="does not cross"):
        MeasuredResponse(
            cross_track_offsets_m=np.array([-1.0, 0.0, 1.0]),
            cross_track_values=np.array([0.75, 1.0, 0.75]),
        ).width("cross_track")


def test_measured_profile_width_uses_main_lobe_when_sidelobe_exceeds_level() -> None:
    response = MeasuredResponse(
        level=0.5,
        cross_track_offsets_m=np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]),
        cross_track_values=np.array([0.6, 0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.6]),
    )
    assert response.width("cross_track") == pytest.approx(2.0)


def test_pushbroom_resolution_uses_payload_line_exposure_without_timing() -> None:
    payload = _payload(
        mode="pushbroom",
        nominal_exposure_s=None,
        line_period_s=0.02,
        line_exposure_s=0.01,
    )
    result = evaluate_eo_resolution(
        slant_range_km=500.0,
        incidence_angle_rad=0.0,
        payload=payload,
        ground_velocity_along_m_s=120.0,
    )
    assert result.along_track_smear_m == pytest.approx(1.2)


def test_explicit_optics_detector_motion_fwhm_keeps_ifov_separate_from_sampling_pitch() -> None:
    payload = _payload(
        detector_pitch_um=18.93617,
        detector_ifov_cross_urad=19.5,
        detector_ifov_along_urad=20.2,
        wavelength_nm=590.0,
        aperture_m=0.135,
        focal_length_m=0.89,
        nominal_exposure_s=0.00066,
        resolution_criterion="optics_detector_motion_fwhm",
    )
    result = evaluate_eo_resolution(
        slant_range_km=705.0,
        incidence_angle_rad=0.0,
        payload=payload,
        ground_velocity_along_m_s=7_500.0,
    )
    assert payload.detector_pitch_cross_m * 705_000.0 / payload.focal_length_m == pytest.approx(15.0)
    assert result.cross_track_detector_ifov_m == pytest.approx(13.7475)
    assert result.along_track_detector_ifov_m == pytest.approx(14.241)
    assert result.along_track_smear_m == pytest.approx(4.95)
    assert result.resolution_criterion == "optics_detector_motion_fwhm"
    assert result.smear_treatment == "convolved_into_optics_detector_motion_fwhm"
    assert result.cross_track_resolution_m == pytest.approx(13.770436406776192)
    assert result.along_track_resolution_m == pytest.approx(14.264155773787529)
    assert result.cross_track_resolution_m != pytest.approx(result.cross_track_sampling_m)


def test_measured_system_response_does_not_receive_exposure_smear_twice() -> None:
    response = MeasuredResponse(cross_track_width_m=2.0, along_track_width_m=7.0, source_id="complete-system")
    result = evaluate_eo_resolution(
        slant_range_km=500.0,
        incidence_angle_rad=0.0,
        payload=_payload(nominal_exposure_s=0.1),
        response=response,
        ground_velocity_along_m_s=20.0,
    )
    assert result.cross_track_resolution_m == pytest.approx(2.0)
    assert result.along_track_resolution_m == pytest.approx(7.0)
    assert result.along_track_smear_m == pytest.approx(2.0)
    assert result.smear_treatment == "excluded_on_measured_axes_system_response_includes_smear"
    assert result.limiting_cross_track == result.limiting_along_track == "measured_response"


def test_explicit_fwhm_includes_directional_jitter() -> None:
    payload = _payload(detector_ifov_urad=1.0, resolution_criterion="optics_detector_motion_fwhm")
    result = evaluate_eo_resolution(
        slant_range_km=500.0, incidence_angle_rad=0.0, payload=payload, jitter_cross_rad=2e-5,
    )
    # 10 m RMS jitter is independent of the Gaussian optical response.
    combined = math.hypot(result.cross_track_optics_fwhm_m, 2 * math.sqrt(2 * math.log(2)) * 10)
    assert result.cross_track_resolution_m == pytest.approx(combined, abs=0.01)
    assert result.along_track_resolution_m < 4.0


def test_payload_validation_rejects_unknown_fields_and_missing_pushbroom_timing() -> None:
    with pytest.raises(ValueError, match="unknown fields"):
        _payload(unexpected=1.0)
    with pytest.raises(ValueError, match="line_period_s"):
        _payload(mode="pushbroom", line_period_s=None)
    with pytest.raises(ValueError, match="strictly increasing"):
        MeasuredResponse(cross_track_offsets_m=[-1.0, 0.0, 0.0], cross_track_values=[0.0, 1.0, 0.0])


def test_hard_fov_accepts_the_scene_edge_and_rejects_outside_optics() -> None:
    payload = _payload(
        fov={
            "kind": "rectangular_hard_fov",
            "horizontal_half_angle_deg": 10.0,
            "vertical_half_angle_deg": 6.0,
        }
    )
    assert payload.fov_kind == "rectangular_hard_fov"
    assert payload.fov_horizontal_half_angle_rad == pytest.approx(math.radians(10.0))
    assert payload.fov_vertical_half_angle_rad == pytest.approx(math.radians(6.0))
    accepted, reason = evaluate_eo_optics_acceptance(
        payload=payload,
        visible=True,
        sensor_horizontal_rad=math.radians(10.0),
        sensor_vertical_rad=math.radians(6.0),
        sensor_off_axis_rad=math.radians(11.6),
    )
    assert accepted is True
    assert reason is None
    rejected, reason = evaluate_eo_optics_acceptance(
        payload=payload,
        visible=True,
        sensor_horizontal_rad=math.radians(10.01),
        sensor_vertical_rad=0.0,
        sensor_off_axis_rad=math.radians(10.01),
    )
    assert rejected is False
    assert reason == "outside_fov"
    rejected, reason = evaluate_eo_optics_acceptance(
        payload=payload,
        visible=False,
        sensor_horizontal_rad=0.0,
        sensor_vertical_rad=0.0,
        sensor_off_axis_rad=0.0,
    )
    assert rejected is False
    assert reason == "target_not_visible"


def test_quality_result_carries_scene_edge_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """The EO quality surface preserves optics rejection after geometry evaluation."""

    import sim.imaging.electro_optical as eo

    payload = _payload(
        fov={
            "kind": "rectangular_hard_fov",
            "horizontal_half_angle_deg": 1.0,
            "vertical_half_angle_deg": 1.0,
        }
    )
    fake_geometry = SimpleNamespace(
        visible=True,
        sensor_horizontal_rad=math.radians(1.01),
        sensor_vertical_rad=0.0,
        sensor_off_axis_rad=math.radians(1.01),
        incidence_rad=0.0,
        observer_ecef_km=np.array([6878.137, 0.0, 0.0]),
        target_ecef_km=np.array([6378.137, 0.0, 0.0]),
        pointing=SimpleNamespace(
            earth_relative_velocity_ecef_km_s=np.array([0.0, 7.5, 0.0]),
            sensor_from_ecef=np.eye(3),
        ),
    )
    monkeypatch.setattr("sim.imaging.geometry.evaluate_point_geometry", lambda *args, **kwargs: fake_geometry)
    monkeypatch.setattr(
        eo,
        "evaluate_eo_resolution_at_target",
        lambda **kwargs: evaluate_eo_resolution(
            slant_range_km=500.0,
            incidence_angle_rad=kwargs["incidence_angle_rad"],
            payload=kwargs["payload"],
        ),
    )
    quality = evaluate_eo_quality(
        history=object(),
        frame_context=object(),
        point=object(),
        pointing=object(),
        start_s=0.0,
        end_s=1.0,
        payload=payload,
    )
    assert quality.metrics is None
    assert quality.disposition == "outside_fov"
    assert quality.reason == "outside_fov"
    assert quality.to_dict()["disposition"] == "outside_fov"


def test_framing_detector_limb_is_resolution_unavailable_not_a_run_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing neighboring footprint is a sample-level quality disposition."""

    import sim.imaging.electro_optical as eo

    payload = _payload()
    fake_geometry = SimpleNamespace(
        visible=True,
        sensor_horizontal_rad=0.0,
        sensor_vertical_rad=0.0,
        sensor_off_axis_rad=0.0,
        incidence_rad=0.0,
        observer_ecef_km=np.array([6878.137, 0.0, 0.0]),
        target_ecef_km=np.array([6378.137, 0.0, 0.0]),
        pointing=SimpleNamespace(
            earth_relative_velocity_ecef_km_s=np.array([0.0, 7.5, 0.0]),
            sensor_from_ecef=np.eye(3),
        ),
    )
    monkeypatch.setattr("sim.imaging.geometry.evaluate_point_geometry", lambda *args, **kwargs: fake_geometry)

    def missing_neighbor(**kwargs):
        raise DetectorFootprintUnavailableError("Detector ray did not intersect WGS84 at indices [4].")

    monkeypatch.setattr(eo, "evaluate_eo_resolution_at_target", missing_neighbor)
    quality = evaluate_eo_quality(
        history=object(),
        frame_context=object(),
        point=object(),
        pointing=object(),
        start_s=0.0,
        end_s=1.0,
        payload=payload,
    )
    assert quality.metrics is None
    assert quality.disposition == "resolution_unavailable"
    assert quality.reason.startswith("detector_footprint_unavailable:")


def test_framing_invalid_resolution_error_is_not_suppressed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the typed no-footprint condition is converted to a disposition."""

    import sim.imaging.electro_optical as eo

    payload = _payload()
    fake_geometry = SimpleNamespace(
        visible=True,
        sensor_horizontal_rad=0.0,
        sensor_vertical_rad=0.0,
        sensor_off_axis_rad=0.0,
        incidence_rad=0.0,
        observer_ecef_km=np.array([6878.137, 0.0, 0.0]),
        target_ecef_km=np.array([6378.137, 0.0, 0.0]),
        pointing=SimpleNamespace(
            earth_relative_velocity_ecef_km_s=np.array([0.0, 7.5, 0.0]),
            sensor_from_ecef=np.eye(3),
        ),
    )
    monkeypatch.setattr("sim.imaging.geometry.evaluate_point_geometry", lambda *args, **kwargs: fake_geometry)
    monkeypatch.setattr(eo, "evaluate_eo_resolution_at_target", lambda **kwargs: (_ for _ in ()).throw(ValueError("bad payload")))
    with pytest.raises(ValueError, match="bad payload"):
        evaluate_eo_quality(
            history=object(),
            frame_context=object(),
            point=object(),
            pointing=object(),
            start_s=0.0,
            end_s=1.0,
            payload=payload,
        )


def test_wgs84_detector_jacobian_preserves_oblique_and_rolled_axes() -> None:
    earth_radius_km = 6378.137
    observer = np.array([earth_radius_km + 500.0, 0.0, 0.0])
    # Rows map ECEF vectors into sensor coordinates. +Z is nadir, +X and +Y
    # are the two focal-plane directions.
    sensor_from_ecef = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    central = np.array([math.sin(math.radians(40.0)), 0.0, math.cos(math.radians(40.0))])
    projection = detector_surface_projection(
        observer_ecef_km=observer,
        dcm_sensor_from_ecef=sensor_from_ecef,
        central_direction_sensor=central,
        cross_track_angular_pitch_rad=1.0e-5,
        along_track_angular_pitch_rad=1.0e-5,
    )
    scalar_secant_spacing = 5.0 / math.cos(math.radians(40.0))
    assert projection.cross_track_spacing_m != pytest.approx(scalar_secant_spacing, rel=1.0e-3)
    assert projection.along_track_spacing_m != pytest.approx(scalar_secant_spacing, rel=1.0e-3)
    assert projection.cross_track_spacing_m > projection.along_track_spacing_m
    assert np.linalg.norm(projection.jacobian_enu_m_per_rad[:, 0]) == pytest.approx(
        projection.cross_track_spacing_m / 1.0e-5
    )
    assert np.linalg.norm(projection.jacobian_enu_m_per_rad[:, 1]) == pytest.approx(
        projection.along_track_spacing_m / 1.0e-5
    )
    assert projection.projection_cross_track == pytest.approx(
        projection.cross_track_spacing_m / (1.0e-5 * projection.slant_range_km * 1000.0)
    )
    assert projection.projection_along_track == pytest.approx(
        projection.along_track_spacing_m / (1.0e-5 * projection.slant_range_km * 1000.0)
    )
