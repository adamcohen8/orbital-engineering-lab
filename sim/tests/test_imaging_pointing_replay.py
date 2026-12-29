from __future__ import annotations

import math

import numpy as np
import pytest

from sim.analysis.history_adapters import AnalysisHistory
from sim.dynamics.orbit.frames import FrameContext, eci_to_ecef_rotation_context
from sim.imaging.evaluator import _pointing, evaluate_point
from sim.imaging.geometry import (
    EarthPoint,
    ImagingPointing,
    InstrumentPointingReplay,
    compute_pointing,
)
from sim.utils.quaternion import quaternion_to_dcm_bn


def _history() -> AnalysisHistory:
    times = np.array([0.0, 2.0, 4.0])
    return AnalysisHistory(
        object_id="replay_sat",
        product_kind="test",
        state_provider_id="test:trajectory",
        frame="eci",
        initial_jd_utc=2451545.0,
        times_s=times,
        position_eci_km=np.repeat([[6878.137, 0.0, 0.0]], times.size, axis=0),
        velocity_eci_km_s=np.repeat([[0.0, 7.612608, 0.0]], times.size, axis=0),
        attitude_quat_bn=np.repeat([[1.0, 0.0, 0.0, 0.0]], times.size, axis=0),
        attitude_source_kind="achieved",
        attitude_provider_id="test:attitude",
    )


def _z_quaternion(angle_rad: float) -> tuple[float, float, float, float]:
    return (math.cos(angle_rad / 2.0), 0.0, 0.0, math.sin(angle_rad / 2.0))


def test_constant_instrument_replay_is_fixed_mount_equivalent() -> None:
    history = _history()
    frame = FrameContext()
    mount = _z_quaternion(math.radians(12.0))
    fixed = ImagingPointing.achieved(quat_body_from_sensor=mount)
    replay = InstrumentPointingReplay(
        provider_id="gimbal:constant",
        times_s=[0.0, 4.0],
        quaternions_body_from_sensor=[mount, mount],
    )
    dynamic = ImagingPointing.instrument_replayed(replay)

    fixed_result = compute_pointing(history, frame, 2.0, fixed)
    replay_result = compute_pointing(history, frame, 2.0, dynamic)
    np.testing.assert_allclose(replay_result.sensor_from_ecef, fixed_result.sensor_from_ecef, atol=1.0e-14)
    np.testing.assert_allclose(replay_result.boresight_ecef, fixed_result.boresight_ecef, atol=1.0e-14)
    assert replay_result.instrument_replay_provider_id == "gimbal:constant"
    assert replay_result.instrument_replay_bounds_s == (0.0, 4.0)


def test_instrument_replay_uses_shortest_arc_slerp_and_is_bounded() -> None:
    replay = InstrumentPointingReplay(
        provider_id="beam:measured",
        times_s=[0.0, 2.0],
        # The negative sign is the same rotation. Continuity normalization
        # must keep midpoint interpolation on the short arc.
        quaternions_body_from_sensor=[_z_quaternion(0.0), tuple(-item for item in _z_quaternion(math.pi / 2.0))],
    )
    midpoint = replay.quaternion_at(1.0)
    expected = np.asarray(_z_quaternion(math.pi / 4.0))
    assert abs(float(np.dot(midpoint, expected))) == pytest.approx(1.0, abs=1.0e-12)
    with pytest.raises(ValueError, match="has no evidence"):
        replay.quaternion_at(-1.0e-9)
    with pytest.raises(ValueError, match="has no evidence"):
        replay.quaternion_at(2.0 + 1.0e-9)


def test_instrument_replay_rejects_interpolation_across_declared_gap() -> None:
    replay = InstrumentPointingReplay(
        provider_id="beam:gapped",
        times_s=[0.0, 1.0, 10.0, 11.0],
        quaternions_body_from_sensor=[
            _z_quaternion(0.0), _z_quaternion(0.1), _z_quaternion(0.2), _z_quaternion(0.3),
        ],
        maximum_interpolation_gap_s=2.0,
    )
    assert replay.supports_interval(0.0, 1.0)
    assert not replay.supports_interval(1.0, 10.0)
    with pytest.raises(ValueError, match="unsupported interpolation gap"):
        replay.quaternion_at(5.0)

    segmented = InstrumentPointingReplay(
        provider_id="beam:segments",
        times_s=[0.0, 1.0, 10.0, 11.0],
        quaternions_body_from_sensor=[
            _z_quaternion(0.0), _z_quaternion(0.1), _z_quaternion(0.2), _z_quaternion(0.3),
        ],
        segments_s=[(0.0, 1.0), (10.0, 11.0)],
    )
    assert not segmented.supports_interval(0.5, 10.5)
    with pytest.raises(ValueError, match="no supported segment"):
        segmented.quaternion_at(5.0)


def test_replay_support_checks_both_gap_edges_with_tolerance() -> None:
    times = np.array([0.0, 1.0, 4.0, 5.0, 6.0, 10.0, 11.0])
    replay = InstrumentPointingReplay(
        "gimbal:two-gaps", times, [_z_quaternion(0.0)] * times.size,
        maximum_interpolation_gap_s=1.0,
    )
    assert replay.supports_interval(4.0, 6.0) is True
    assert replay.supports_interval(4.0 - 0.5e-12, 6.0 + 0.5e-12) is True
    assert replay.supports_interval(4.0 - 2.0e-12, 6.0) is False
    assert replay.supports_interval(4.0, 6.0 + 2.0e-12) is False
    assert replay.supports_interval(2.0, 3.0) is False
    assert replay.supports_interval(0.0, 11.0) is False
    # The replay retains a view of the provided epochs. Recheck the actual
    # samples rather than keeping a stale gap mask between acquisitions.
    times[3] += 0.5e-12
    assert replay.supports_interval(4.0, 6.0) is True
    times[3] += 2.0e-12
    assert replay.supports_interval(4.0, 6.0) is False
    with pytest.raises(ValueError, match="end_s must exceed start_s"):
        replay.supports_interval(5.0, 5.0)


def test_replay_composes_mount_with_retained_spacecraft_attitude() -> None:
    history = _history()
    frame = FrameContext()
    body_attitude = _z_quaternion(math.radians(30.0))
    history = AnalysisHistory(
        object_id=history.object_id,
        product_kind=history.product_kind,
        state_provider_id=history.state_provider_id,
        frame=history.frame,
        initial_jd_utc=history.initial_jd_utc,
        times_s=history.times_s,
        position_eci_km=history.position_eci_km,
        velocity_eci_km_s=history.velocity_eci_km_s,
        attitude_quat_bn=np.repeat([body_attitude], history.times_s.size, axis=0),
        attitude_source_kind="achieved",
        attitude_provider_id=history.attitude_provider_id,
    )
    mount = _z_quaternion(math.radians(20.0))
    pointing = ImagingPointing.instrument_replayed(
        InstrumentPointingReplay("gimbal:composition", [0.0, 4.0], [mount, mount])
    )
    result = compute_pointing(history, frame, 2.0, pointing)
    rotation = eci_to_ecef_rotation_context(2.0, frame)
    expected_sensor_from_eci = quaternion_to_dcm_bn(np.asarray(mount)).T @ quaternion_to_dcm_bn(np.asarray(body_attitude))
    expected_sensor_from_ecef = expected_sensor_from_eci @ rotation.T
    np.testing.assert_allclose(result.sensor_from_ecef, expected_sensor_from_ecef, atol=1.0e-12)


def test_mapping_parser_accepts_gimbal_alias_and_rejects_unknown_fields() -> None:
    replay = {
        "provider_id": "provider:1",
        "times_s": [0.0, 10.0],
        "quaternions_body_from_sensor": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    }
    parsed = _pointing({"mode": "attitude", "gimbal_replay": replay}, EarthPoint.from_lat_lon(0.0, 0.0))
    assert parsed.instrument_replay is not None
    assert parsed.instrument_replay.provider_id == "provider:1"
    with pytest.raises(ValueError, match="Unknown pointing fields"):
        _pointing({"mode": "attitude", "unexpected": 1}, EarthPoint.from_lat_lon(0.0, 0.0))


def test_evaluator_records_missing_replay_support_without_extrapolation() -> None:
    history = _history()
    request = {
        "analysis_id": "replay_bounds",
        "object_id": "replay_sat",
        "payload_id": "camera",
        "pointing": {
            "mode": "attitude",
            "gimbal_replay": {
                "provider_id": "gimbal:bounded",
                "times_s": [0.0, 1.0, 10.0, 11.0],
                "quaternions_body_from_sensor": [
                    [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                ],
                "maximum_interpolation_gap_s": 2.0,
            },
        },
        "payload": {
            "sensor_id": "camera",
            "mode": "framing",
            "wavelength_nm": 550.0,
            "aperture_m": 0.2,
            "focal_length_m": 0.5,
            "detector_pitch_um": 5.0,
            "nominal_exposure_s": 0.1,
            "fov": {"kind": "axisymmetric_hard_cone", "half_angle_rad": 0.2},
        },
        "acquisitions": [{"acquisition_id": "a", "start_s": 0.0, "end_s": 11.0}],
    }
    rows = evaluate_point(history, FrameContext(), EarthPoint.from_lat_lon(0.0, 0.0), request)
    assert len(rows) == 1
    assert rows[0]["disposition"] == "incomplete_history"
    assert rows[0]["reason_code"] == "instrument_replay_gap_or_segment"
