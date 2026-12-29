from __future__ import annotations

import numpy as np
import pytest

from sim.core.models import Measurement, StateBelief, StateTruth
from sim.dynamics.orbit.frames import FrameContext, eci_to_ecef_rotation_context
from sim.knowledge.object_tracking import (
    KnowledgeConditionConfig,
    KnowledgeEKFConfig,
    KnowledgeNoiseConfig,
    ObjectKnowledgeBase,
    TrackedObjectConfig,
)
from sim.sensors.access import AccessConfig, AccessModel, GroundSite
from sim.sensors.composite import CompositeSensorModel
from sim.sensors.joint_state import JointStateSensor
from sim.sensors.models import OwnStateSensor, RelativeSensor, SensorNoiseConfig
from sim.sensors.noisy_own_state import NoisyOwnStateSensor
from sim.utils.frames import ric_rect_state_to_eci
from sim.utils.geodesy import enu_to_ecef_rotation, geodetic_to_ecef_km


def _truth(
    *,
    position: np.ndarray | None = None,
    velocity: np.ndarray | None = None,
    angular_rate: np.ndarray | None = None,
    t_s: float = 0.0,
) -> StateTruth:
    return StateTruth(
        position_eci_km=np.array(position if position is not None else [7000.0, 0.0, 0.0], dtype=float),
        velocity_eci_km_s=np.array(velocity if velocity is not None else [0.0, 7.5, 0.0], dtype=float),
        attitude_quat_bn=np.array([1.0, 0.0, 0.0, 0.0], dtype=float),
        angular_rate_body_rad_s=np.array(
            angular_rate if angular_rate is not None else [0.01, -0.02, 0.03],
            dtype=float,
        ),
        mass_kg=100.0,
        t_s=float(t_s),
    )


def test_own_state_sensor_zero_noise_returns_truth_state() -> None:
    truth = _truth()
    sensor = OwnStateSensor(
        noise=SensorNoiseConfig(sigma=np.zeros(6), bias=np.zeros(6)),
        rng=np.random.default_rng(1),
    )

    meas = sensor.measure(truth, env={}, t_s=truth.t_s)

    assert meas is not None
    assert np.allclose(meas.vector, np.hstack((truth.position_eci_km, truth.velocity_eci_km_s)))
    assert meas.t_s == truth.t_s


def test_own_state_sensor_latency_preserves_acquisition_time() -> None:
    sensor = OwnStateSensor(
        noise=SensorNoiseConfig(sigma=np.zeros(6), bias=np.zeros(6), latency_s=2.0),
        rng=np.random.default_rng(11),
    )

    first = sensor.measure(_truth(t_s=0.0), env={}, t_s=0.0)
    second = sensor.measure(_truth(position=np.array([7002.0, 0.0, 0.0]), t_s=2.0), env={}, t_s=2.0)

    assert first is None
    assert second is not None
    assert np.isclose(second.t_s, 0.0)
    assert np.allclose(second.vector[:3], np.array([7000.0, 0.0, 0.0]))


def test_own_state_sensor_releases_acquired_sample_during_dropout() -> None:
    sensor = OwnStateSensor(
        noise=SensorNoiseConfig(sigma=np.zeros(6), latency_s=2.0, dropout_prob=0.5),
        rng=np.random.default_rng(1),
    )
    assert sensor.measure(_truth(), {}, 0.0) is None
    release = sensor.measure(_truth(position=[7010, 0, 0], t_s=2.0), {}, 2.0)
    assert release is not None
    assert release.t_s == 0.0
    assert release.vector[0] == 7000.0
    assert not sensor._latency_queue


def test_relative_sensor_releases_when_target_is_no_longer_available() -> None:
    sensor = RelativeSensor(
        "deputy", "range", SensorNoiseConfig(sigma=np.zeros(1), latency_s=2.0), np.random.default_rng(1)
    )
    env = {"world_truth": {"deputy": _truth(position=[7003, 0, 0])}}
    assert sensor.measure(_truth(), env, 0.0) is None
    assert sensor.measure(_truth(), {}, 1.99) is None
    release = sensor.measure(_truth(), {}, 2.0)
    assert release is not None
    assert release.t_s == 0.0
    np.testing.assert_array_equal(release.vector, [3.0])


@pytest.mark.parametrize("relative", [False, True])
def test_millisecond_latency_on_independently_rounded_long_clock_ticks(relative: bool) -> None:
    noise = SensorNoiseConfig(sigma=np.zeros(1), latency_s=0.001)
    rng = np.random.default_rng(1)
    sensor = RelativeSensor("target", "range", noise, rng) if relative else OwnStateSensor(noise, rng)
    env = {"world_truth": {"target": _truth(position=np.array([7003.0, 0.0, 0.0]))}}
    sample, due = 86400.001, 86400.002
    early = float(np.nextafter(due, sample))
    assert sensor.measure(_truth(t_s=sample), env, sample) is None
    assert sensor.measure(_truth(t_s=early), env, early) is None
    delivered = sensor.measure(_truth(t_s=due), env, due)
    assert delivered is not None and delivered.t_s == sample


@pytest.mark.parametrize("relative", [False, True])
def test_delayed_sensor_matches_first_ready_scan(relative: bool) -> None:
    def make_sensor():
        noise = SensorNoiseConfig(sigma=np.array([1e-3]), latency_s=0.2)
        rng = np.random.default_rng(37)
        return RelativeSensor("target", "range_rate", noise, rng) if relative else OwnStateSensor(noise, rng)

    sensor, reference = make_sensor(), make_sensor()

    class UntrackedList(list):
        pass

    reference._latency_queue = UntrackedList()
    observer = _truth()
    env = {"world_truth": {"target": _truth(position=[7003, 0, 0])}}

    def compare(t_s: float, latency_s: float, dropout: float = 0.0) -> None:
        for model in (sensor, reference):
            model.noise.latency_s = latency_s
            model.noise.dropout_prob = dropout
        actual = sensor.measure(observer, env, t_s)
        expected = reference.measure(observer, env, t_s)
        if expected is None:
            assert actual is None
        else:
            assert actual is not None and actual.t_s == expected.t_s
            assert actual.vector.tobytes() == expected.vector.tobytes()

    for i in range(180):
        compare(0.9 + i / 100, 0.2, 0.25)
    for _ in range(25):
        compare(3.0, 0.2, 1.0)
    assert not sensor._latency_queue
    # Newer samples with a shorter latency, or earlier timestamps on a
    # rewound clock, may be delivered before the original head.
    for t_s, delay in [(4.0, 3.0), (4.1, 0.1), (4.2, 0.0), (4.3, 3.0)]:
        compare(t_s, delay)
    for _ in range(5):
        compare(8.0, 3.0, 1.0)
    for t_s in (9.0, 8.0, 8.2):
        compare(t_s, 0.2)
    for _ in range(3):
        compare(10.0, 0.2, 1.0)
    assert not sensor._latency_queue and not reference._latency_queue
    assert sensor.rng.bit_generator.state == reference.rng.bit_generator.state


@pytest.mark.parametrize("drop", [False, True])
def test_delayed_sensor_releases_cached_references_after_shared_queue_drains(drop):
    import copy
    import weakref

    sensor = OwnStateSensor(SensorNoiseConfig(np.zeros(6), latency_s=1.0), np.random.default_rng(1))
    for i in range(4):
        assert sensor.measure(_truth(), {}, i / 10) is None
    vector = weakref.ref(sensor._latency_queue[0][2])
    other = copy.copy(sensor)
    other.noise.dropout_prob = 1.0
    for _ in range(4):
        assert other.measure(_truth(), {}, 4.0) is not None
    assert not sensor._latency_queue
    sensor.noise.dropout_prob = float(drop)
    sensor.noise.latency_s = 0.0
    sensor.measure(_truth(), {}, 5.0)
    assert vector() is None


def test_delayed_queue_skips_repeated_cadence_checks_and_handles_replacement(monkeypatch) -> None:
    from sim.sensors import models

    sensor = OwnStateSensor(SensorNoiseConfig(np.zeros(6), latency_s=10.0), np.random.default_rng(1))
    due = models._cadence_due
    checks = 0

    def count_check(*args):
        nonlocal checks
        checks += 1
        return due(*args)

    monkeypatch.setattr(models, "_cadence_due", count_check)
    for i in range(100):
        assert sensor.measure(_truth(), {}, i / 100) is None
    assert checks == 100

    sensor._latency_queue[50] = (0.1, 0.5, np.zeros(6))
    released = sensor.measure(_truth(), {}, 1.0)
    assert released is not None and released.t_s == 0.5
    with pytest.raises(ValueError, match="sensor time_s must be finite"):
        sensor.measure(_truth(), {}, float("nan"))


@pytest.mark.parametrize("relative", [False, True])
def test_delayed_sensor_preserves_plain_list_state_and_copies(relative: bool) -> None:
    import copy
    import dataclasses
    import pickle

    noise = SensorNoiseConfig(sigma=np.array([1e-4]), latency_s=0.5)
    rng = np.random.default_rng(2026)
    sensor = RelativeSensor("target", "range", noise, rng) if relative else OwnStateSensor(noise, rng)
    observer = _truth()
    env = {"world_truth": {"target": _truth(position=[7003, 0, 0])}}
    for t_s in (0.0, 0.1, 0.2):
        assert sensor.measure(observer, env, t_s) is None
    assert type(sensor._latency_queue) is list
    state = dataclasses.asdict(sensor)
    assert type(state["_latency_queue"]) is list
    assert "_ordered_samples" not in state and "_ordered_samples" not in repr(sensor)
    assert f"_latency_queue={sensor._latency_queue!r}" in repr(sensor)
    shared = copy.copy(sensor)
    assert shared._latency_queue is sensor._latency_queue
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        assert pickle.dumps(sensor, protocol) == pickle.dumps(shared, protocol)
    for restored in (copy.deepcopy(sensor), pickle.loads(pickle.dumps(sensor))):
        assert restored._latency_queue is not sensor._latency_queue
        assert type(restored._latency_queue) is list
        assert "_ordered_samples" not in vars(restored)
        assert restored.measure(observer, env, 0.3) is None
        restored._latency_queue.reverse()
        delivered = restored.measure(observer, env, 0.55)
        assert delivered is not None and delivered.t_s == 0.0
    list.__setitem__(shared._latency_queue, 1, (0.1, 0.1, np.zeros(6)))
    delivered = sensor.measure(observer, env, 0.3)
    assert delivered is not None and delivered.t_s == 0.1


def test_delayed_sensor_rechecks_edited_queue_in_original_order() -> None:
    sensor = OwnStateSensor(SensorNoiseConfig(np.zeros(6), latency_s=5.0), np.random.default_rng(8))
    for time_s in (0.0, 0.1, 0.2):
        assert sensor.measure(_truth(), {}, time_s) is None
    queue = sensor._latency_queue
    # Changing the vector alone must not invoke NumPy array equality.
    queue[1] = (5.0, 0.1, np.ones(6))
    assert sensor.measure(_truth(), {}, 0.3) is None
    queue[1:3] = [(0.0, 0.1, np.ones(6)), (1.0,)]
    released = sensor.measure(_truth(), {}, 0.4)
    assert released is not None and released.t_s == 0.1
    with pytest.raises(ValueError, match="not enough values to unpack"):
        sensor.measure(_truth(), {}, 0.5)


def test_composite_acquires_all_delayed_channels_on_same_clock() -> None:
    noise = SensorNoiseConfig(sigma=np.zeros(1), latency_s=2.0)
    sensor = CompositeSensorModel([
        OwnStateSensor(noise, np.random.default_rng(1)),
        RelativeSensor("deputy", "range", noise, np.random.default_rng(2)),
    ])
    env = {"world_truth": {"deputy": _truth(position=[7003, 0, 0])}}
    assert sensor.measure(_truth(), env, 0.0) is None
    release = sensor.measure(_truth(), {}, 2.0)
    assert release is not None
    assert release.t_s == 0.0
    np.testing.assert_array_equal(release.vector, [7000.0, 0.0, 0.0, 0.0, 7.5, 0.0, 3.0])


def test_sensor_models_reject_invalid_noise_and_timing_domains() -> None:
    with pytest.raises(ValueError, match="sigma"):
        SensorNoiseConfig(sigma=np.array([]))
    with pytest.raises(ValueError, match="sigma"):
        SensorNoiseConfig(sigma=np.array([-1.0]))
    with pytest.raises(ValueError, match="dropout_prob"):
        SensorNoiseConfig(sigma=np.ones(1), dropout_prob=1.01)
    with pytest.raises(ValueError, match="latency_s"):
        SensorNoiseConfig(sigma=np.ones(1), latency_s=-1.0)
    with pytest.raises(ValueError, match="pos_sigma_km"):
        NoisyOwnStateSensor(-1.0, 0.0, np.random.default_rng(1))
    with pytest.raises(ValueError, match="dropout_prob"):
        JointStateSensor(dropout_prob=-0.1)


class _FixedSensor:
    def __init__(self, vector: list[float], sample_t_s: float) -> None:
        self.vector = np.array(vector, dtype=float)
        self.sample_t_s = float(sample_t_s)

    def measure(self, truth: StateTruth, env: dict, t_s: float) -> Measurement:
        return Measurement(vector=self.vector, t_s=self.sample_t_s)


def test_composite_sensor_rejects_negative_time_tolerance() -> None:
    with pytest.raises(ValueError, match="time_tolerance_s"):
        CompositeSensorModel(sensors=[], time_tolerance_s=-1.0)


def test_composite_sensor_rejects_mixed_acquisition_times() -> None:
    sensor = CompositeSensorModel(
        sensors=[
            _FixedSensor([1.0, 2.0, 3.0], sample_t_s=8.0),
            _FixedSensor([4.0, 5.0, 6.0], sample_t_s=10.0),
        ]
    )

    meas = sensor.measure(_truth(t_s=10.0), env={}, t_s=10.0)

    assert meas is None


def test_composite_sensor_concatenates_synchronized_measurements() -> None:
    sensor = CompositeSensorModel(
        sensors=[
            _FixedSensor([1.0, 2.0, 3.0], sample_t_s=8.0),
            _FixedSensor([4.0, 5.0, 6.0], sample_t_s=8.0),
        ]
    )

    meas = sensor.measure(_truth(t_s=10.0), env={}, t_s=10.0)

    assert meas is not None
    assert np.isclose(meas.t_s, 8.0)
    assert np.allclose(meas.vector, np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))


class _DropoutSensor:
    def measure(self, truth: StateTruth, env: dict, t_s: float) -> None:
        return None


def test_composite_sensor_dropout_preserves_fixed_layout_by_dropping_sample() -> None:
    sensor = CompositeSensorModel(
        sensors=[
            _FixedSensor([1.0, 2.0, 3.0], sample_t_s=8.0),
            _DropoutSensor(),
        ]
    )

    assert sensor.measure(_truth(t_s=10.0), env={}, t_s=10.0) is None


def test_relative_sensor_range_rate_matches_truth_geometry() -> None:
    observer = _truth(position=np.array([7000.0, 0.0, 0.0]), velocity=np.array([0.0, 7.5, 0.0]))
    target = _truth(position=np.array([7003.0, 4.0, 0.0]), velocity=np.array([0.0, 7.4, 0.0]))
    sensor = RelativeSensor(
        target_id="target",
        mode="range_rate",
        noise=SensorNoiseConfig(sigma=np.zeros(2), bias=np.zeros(2)),
        rng=np.random.default_rng(2),
    )

    meas = sensor.measure(observer, env={"world_truth": {"target": target}}, t_s=0.0)

    rel_r = target.position_eci_km - observer.position_eci_km
    rel_v = target.velocity_eci_km_s - observer.velocity_eci_km_s
    expected_range = np.linalg.norm(rel_r)
    expected_range_rate = float(np.dot(rel_v, rel_r / expected_range))
    assert meas is not None
    assert np.allclose(meas.vector, np.array([expected_range, expected_range_rate]))


def test_access_model_enforces_cadence_range_and_fov() -> None:
    access = AccessModel(
        AccessConfig(
            update_cadence_s=10.0,
            max_range_km=5.0,
            fov_half_angle_rad=np.deg2rad(20.0),
        )
    )
    observer = np.array([7000.0, 0.0, 0.0], dtype=float)

    assert access.can_update(observer, observer + np.array([3.0, 0.0, 0.0]), 0.0, boresight_eci=np.array([1.0, 0.0, 0.0]))
    assert not access.can_update(
        observer,
        observer + np.array([3.0, 0.0, 0.0]),
        5.0,
        boresight_eci=np.array([1.0, 0.0, 0.0]),
    )
    assert not access.can_update(
        observer,
        observer + np.array([6.0, 0.0, 0.0]),
        11.0,
        boresight_eci=np.array([1.0, 0.0, 0.0]),
    )
    assert not access.can_update(
        observer,
        observer + np.array([0.0, 3.0, 0.0]),
        12.0,
        boresight_eci=np.array([1.0, 0.0, 0.0]),
    )


def test_access_model_uses_configured_ground_site_and_elevation_mask() -> None:
    context = FrameContext(jd_utc_start=2451545.0)
    ecef_from_eci = eci_to_ecef_rotation_context(0.0, context)
    target = ecef_from_eci.T @ (
        geodetic_to_ecef_km(0.0, 0.0, 0.0) + np.array([500.0, 0.0, 0.0])
    )
    overhead = AccessModel(
        AccessConfig(
            require_ground_visibility=True,
            ground_site=GroundSite(lat_rad=0.0, lon_rad=0.0, min_elevation_rad=np.deg2rad(10.0)),
            frame_context=context,
        )
    )
    far_side = AccessModel(
        AccessConfig(
            require_ground_visibility=True,
            ground_site=GroundSite(lat_rad=0.0, lon_rad=np.pi, min_elevation_rad=np.deg2rad(10.0)),
            frame_context=context,
        )
    )

    assert overhead.evaluate(np.zeros(3), target, 0.0) == (True, "ok")
    assert far_side.evaluate(np.zeros(3), target, 0.0) == (False, "ground_elevation")


def test_access_model_preserves_near_zenith_ground_mask() -> None:
    context = FrameContext(jd_utc_start=2451545.0)
    station_ecef = geodetic_to_ecef_km(45.0, 0.0, 0.0)
    enu_to_ecef = enu_to_ecef_rotation(45.0, 0.0)
    target_ecef = station_ecef + enu_to_ecef @ np.array(
        [0.0, 500.0 * np.cos(np.deg2rad(90.0 - 1.0e-7)), 500.0 * np.sin(np.deg2rad(90.0 - 1.0e-7))]
    )
    target_eci = eci_to_ecef_rotation_context(0.0, context).T @ target_ecef
    access = AccessModel(
        AccessConfig(
            require_ground_visibility=True,
            ground_site=GroundSite(
                lat_rad=np.deg2rad(45.0),
                lon_rad=0.0,
                min_elevation_rad=np.deg2rad(90.0 - 5.0e-8),
            ),
            frame_context=context,
        )
    )

    assert access.evaluate(np.zeros(3), target_eci, 0.0) == (False, "ground_elevation")


def test_joint_sensor_seeded_error_is_independent_of_attitude_representation() -> None:
    def sample(quaternion: list[float]) -> np.ndarray:
        truth = _truth()
        truth.attitude_quat_bn = np.asarray(quaternion)
        measurement = JointStateSensor(rng=np.random.default_rng(3)).measure(truth, {}, 0.0)
        assert measurement is not None
        return measurement.vector[6:10]

    identity = sample([1.0, 0.0, 0.0, 0.0])
    antipode = sample([-1.0, 0.0, 0.0, 0.0])
    half_turn = sample([0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(antipode, -identity, atol=1e-14)
    # At a half turn about X the X error appears in the scalar component.
    assert abs(identity[1]) > 1e-8
    assert half_turn[0] == pytest.approx(-identity[1], abs=1e-14)


def test_joint_state_sensor_zero_noise_preserves_normalized_attitude_and_cadence() -> None:
    truth = _truth()
    sensor = JointStateSensor(
        pos_sigma_km=0.0,
        vel_sigma_km_s=0.0,
        quat_sigma=0.0,
        omega_sigma_rad_s=0.0,
        update_cadence_s=2.0,
        rng=np.random.default_rng(3),
    )

    first = sensor.measure(truth, env={}, t_s=0.0)
    skipped = sensor.measure(truth, env={}, t_s=1.0)
    second = sensor.measure(truth, env={}, t_s=2.0)

    assert first is not None
    assert skipped is None
    assert second is not None
    assert np.allclose(first.vector[:6], np.hstack((truth.position_eci_km, truth.velocity_eci_km_s)))
    assert np.allclose(first.vector[6:10], truth.attitude_quat_bn)
    assert np.isclose(np.linalg.norm(first.vector[6:10]), 1.0)
    assert np.allclose(first.vector[10:13], truth.angular_rate_body_rad_s)


def test_noisy_own_state_sensor_noise_statistics_are_centered() -> None:
    truth = _truth()
    sensor = NoisyOwnStateSensor(pos_sigma_km=0.01, vel_sigma_km_s=0.001, rng=np.random.default_rng(4))

    samples = np.array([sensor.measure(truth, env={}, t_s=float(i)).vector for i in range(512)], dtype=float)
    errors = samples - np.hstack((truth.position_eci_km, truth.velocity_eci_km_s))

    assert np.all(np.abs(np.mean(errors[:, :3], axis=0)) < 0.002)
    assert np.all(np.abs(np.mean(errors[:, 3:], axis=0)) < 0.0002)
    assert np.all(np.std(errors[:, :3], axis=0) > 0.005)
    assert np.all(np.std(errors[:, 3:], axis=0) > 0.0005)


def test_knowledge_duplicate_ids_sorted_once_before_rng_and_estimator_setup() -> None:
    configs = [
        TrackedObjectConfig(target_id=name, estimator="invalid")
        for name in ("z", "observer", "a", "z", "a", "observer", "a", "unique")
    ]
    rng = np.random.default_rng(5)
    initial_state = rng.bit_generator.state
    with pytest.raises(ValueError) as err:
        ObjectKnowledgeBase("observer", configs, dt_s=1.0, rng=rng)
    assert str(err.value) == "tracked object target_id values must be unique; duplicates: a, z."
    assert rng.bit_generator.state == initial_state


def test_knowledge_excludes_repeated_self_and_retains_track_insertion_order() -> None:
    configs = [TrackedObjectConfig(name) for name in ("observer", "z", "observer", "a")]
    knowledge = ObjectKnowledgeBase("observer", configs, dt_s=1.0, rng=np.random.default_rng(5))
    assert knowledge.target_ids() == ["a", "z"]
    beliefs = knowledge.update(_truth(), {"a": _truth(), "z": _truth()}, 0.0)
    assert list(beliefs) == ["z", "a"]


def test_object_knowledge_base_exposes_raw_state_measurement_snapshot() -> None:
    observer = _truth(position=np.array([7000.0, 0.0, 0.0]), velocity=np.array([0.0, 7.5, 0.0]))
    target = _truth(position=np.array([7001.0, 2.0, 3.0]), velocity=np.array([0.01, 7.49, -0.02]))
    target_state = np.hstack((target.position_eci_km, target.velocity_eci_km_s))
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=1.0),
                sensor_noise=KnowledgeNoiseConfig(
                    pos_sigma_km=np.zeros(3),
                    vel_sigma_km_s=np.zeros(3),
                ),
                ekf=KnowledgeEKFConfig(
                    process_noise_diag=np.ones(6) * 1e-12,
                    meas_noise_diag=np.ones(6) * 1e-12,
                    init_cov_diag=np.ones(6) * 1e-6,
                ),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    beliefs = knowledge.update(observer, {"target": target}, t_s=0.0)
    measurements = knowledge.measurement_snapshot()

    assert "target" in beliefs
    assert "target" in measurements
    assert np.allclose(measurements["target"], target_state)


def test_missing_target_does_not_republish_raw_measurement() -> None:
    knowledge = ObjectKnowledgeBase(
        "chaser", [TrackedObjectConfig("target")], dt_s=1.0, rng=np.random.default_rng(5)
    )
    target = _truth(position=np.array([7001.0, 0.0, 0.0]))
    first = knowledge.update(_truth(), {"target": target}, 0.0)["target"]
    assert "target" in knowledge.measurement_snapshot()

    knowledge.update(_truth(t_s=1.0), {}, 1.0)
    assert knowledge.measurement_snapshot() == {}
    np.testing.assert_array_equal(knowledge.snapshot()["target"].state, first.state)


def test_knowledge_sensor_offset_velocity_includes_body_rotation() -> None:
    observer = _truth(
        position=np.array([7000.0, 0.0, 0.0]),
        velocity=np.zeros(3),
        angular_rate=np.array([0.0, 0.0, 1.0]),
    )
    target = _truth(position=np.array([7001.0, 2.0, 0.0]), velocity=np.zeros(3))
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(
                    refresh_rate_s=1.0,
                    sensor_position_body_m=np.array([1000.0, 0.0, 0.0]),
                ),
                sensor_noise=KnowledgeNoiseConfig(range_sigma_km=0.0, range_rate_sigma_km_s=0.0),
                measurement_model="relative_range_rate",
                ekf=KnowledgeEKFConfig(initial_state_eci_km_s=np.hstack((target.position_eci_km, target.velocity_eci_km_s))),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    knowledge.update(observer, {"target": target}, t_s=0.0)

    np.testing.assert_allclose(knowledge.measurement_snapshot()["target"], [2.0, -1.0], atol=1.0e-12)


def test_knowledge_dropout_consumes_refresh_slot() -> None:
    observer = _truth()
    target = _truth(position=np.array([7001.0, 0.0, 0.0]))
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=10.0, dropout_prob=1.0),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    knowledge.update(observer, {"target": target}, t_s=0.0)
    knowledge.update(observer, {"target": target}, t_s=1.0)

    counts = knowledge.detection_summary()["target"]["status_counts"]
    assert counts == {"cadence": 1, "dropout": 1}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"pos_sigma_km": np.array([-1.0])}, "pos_sigma_km"),
        ({"vel_sigma_km_s": np.array([np.nan])}, "vel_sigma_km_s"),
        ({"range_sigma_km": np.inf}, "range_sigma_km"),
        ({"az_bias_rad": np.nan}, "az_bias_rad"),
    ],
)
def test_knowledge_noise_rejects_invalid_domains(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        KnowledgeNoiseConfig(**kwargs)


def test_measured_state_estimator_trusts_latest_state_measurement() -> None:
    observer = _truth(position=np.array([7000.0, 0.0, 0.0]), velocity=np.array([0.0, 7.5, 0.0]))
    target0 = _truth(position=np.array([7001.0, 2.0, 3.0]), velocity=np.array([0.01, 7.49, -0.02]))
    target1 = _truth(position=np.array([7002.0, 2.5, 3.5]), velocity=np.array([0.02, 7.48, -0.01]))
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=1.0),
                sensor_noise=KnowledgeNoiseConfig(
                    pos_sigma_km=np.zeros(3),
                    vel_sigma_km_s=np.zeros(3),
                ),
                estimator="measured_state",
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    first = knowledge.update(observer, {"target": target0}, t_s=0.0)["target"]
    second = knowledge.update(observer, {"target": target1}, t_s=1.0)["target"]

    np.testing.assert_allclose(first.state, np.hstack((target0.position_eci_km, target0.velocity_eci_km_s)))
    np.testing.assert_allclose(second.state, np.hstack((target1.position_eci_km, target1.velocity_eci_km_s)))
    assert np.all(np.diag(second.covariance) > 0.0)
    assert knowledge.consistency_summary()["target"]["update_count"] == 2


def test_measured_state_consistency_includes_held_samples() -> None:
    knowledge = ObjectKnowledgeBase(
        "chaser",
        [TrackedObjectConfig(
            "target",
            conditions=KnowledgeConditionConfig(refresh_rate_s=2.0),
            sensor_noise=KnowledgeNoiseConfig(pos_sigma_km=np.zeros(3), vel_sigma_km_s=np.zeros(3)),
            estimator="measured_state",
        )],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )
    for t in (0.0, 1.0, 2.0):
        target = _truth(position=np.array([7001.0, 7.5 * t, 0.0]), t_s=t)
        belief = knowledge.update(_truth(t_s=t), {"target": target}, t)["target"]
        if t == 1.0:
            assert belief.last_update_t_s == 0.0
            assert belief.state[1] == 0.0
            assert knowledge.measurement_snapshot() == {}

    summary = knowledge.consistency_summary()["target"]
    assert summary["measurement_count"] == summary["update_count"] == 2
    assert summary["track_age_s_mean"] == pytest.approx(1.0 / 3.0)
    assert summary["pos_error_rms_km"] == pytest.approx(7.5 / np.sqrt(3.0))


def test_measured_state_estimator_requires_state_measurement_model() -> None:
    with pytest.raises(ValueError, match="measured_state requires measurement_model='state'"):
        ObjectKnowledgeBase(
            observer_id="chaser",
            tracked_objects=[
                TrackedObjectConfig(
                    target_id="target",
                    estimator="measured_state",
                    measurement_model="relative_range_rate",
                )
            ],
            dt_s=1.0,
            rng=np.random.default_rng(5),
        )


def test_relative_knowledge_requires_explicit_initial_state_prior() -> None:
    observer = _truth(position=np.array([7000.0, 0.0, 0.0]), velocity=np.array([0.0, 7.5, 0.0]))
    target = _truth(position=np.array([7001.0, 2.0, 3.0]), velocity=np.array([0.01, 7.49, -0.02]))
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=1.0),
                sensor_noise=KnowledgeNoiseConfig(range_sigma_km=0.0, range_rate_sigma_km_s=0.0),
                measurement_model="relative_range_rate",
                ekf=KnowledgeEKFConfig(init_cov_diag=np.ones(6)),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    with pytest.raises(ValueError, match="initial_state_eci_km_s"):
        knowledge.update(observer, {"target": target}, t_s=0.0)


def test_relative_hcw_knowledge_estimator_tracks_target_from_relative_state_measurement() -> None:
    target = _truth(position=np.array([7000.0, 0.0, 0.0]), velocity=np.array([0.0, 7.546, 0.0]))
    chaser_rel_ric = np.array([0.1, -0.2, 0.05, 0.00001, -0.00002, 0.00003], dtype=float)
    chaser_state = ric_rect_state_to_eci(
        chaser_rel_ric,
        target.position_eci_km,
        target.velocity_eci_km_s,
    )
    observer = _truth(position=chaser_state[:3], velocity=chaser_state[3:])
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=1.0),
                sensor_noise=KnowledgeNoiseConfig(
                    pos_sigma_km=np.zeros(3),
                    vel_sigma_km_s=np.zeros(3),
                ),
                estimator="relative_hcw_ekf",
                measurement_model="relative_state",
                ekf=KnowledgeEKFConfig(
                    process_noise_diag=np.ones(6) * 1e-12,
                    meas_noise_diag=np.ones(6) * 1e-12,
                    init_cov_diag=np.ones(6) * 1e-6,
                ),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    belief = knowledge.update(observer, {"target": target}, t_s=0.0)["target"]

    assert np.allclose(knowledge.measurement_snapshot()["target"], -chaser_rel_ric, atol=1e-10)
    assert np.linalg.norm(belief.state[:3] - target.position_eci_km) < 1e-3
    assert np.linalg.norm(belief.state[3:6] - target.velocity_eci_km_s) < 1e-5
    assert np.allclose(belief.covariance, belief.covariance.T, atol=1e-14)
    assert np.max(np.abs(belief.covariance - np.diag(np.diag(belief.covariance)))) > 1e-12
    assert knowledge.consistency_summary()["target"]["initialization_count"] == 1


def test_relative_target_publication_uses_observer_belief_and_covariance() -> None:
    target = _truth(position=np.array([7000.0, 0.0, 0.0]), velocity=np.array([0.0, 7.546, 0.0]))
    observer = _truth(position=np.array([7000.1, -0.2, 0.05]), velocity=np.array([0.0, 7.546, 0.0]))
    observer_state = np.hstack((observer.position_eci_km, observer.velocity_eci_km_s))
    observer_belief = StateBelief(
        state=observer_state + np.array([1.0, -2.0, 0.5, 0.001, -0.002, 0.0005]),
        covariance=np.eye(6) * 0.25,
        last_update_t_s=0.0,
    )
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=1.0),
                sensor_noise=KnowledgeNoiseConfig(pos_sigma_km=np.zeros(3), vel_sigma_km_s=np.zeros(3)),
                estimator="relative_hcw_ekf",
                measurement_model="relative_state",
                ekf=KnowledgeEKFConfig(init_cov_diag=np.ones(6) * 1.0e-9),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    published = knowledge.update(
        observer,
        {"target": target},
        t_s=0.0,
        observer_belief=observer_belief,
    )["target"]
    relative_state = knowledge._tracks["target"].relative_belief
    assert relative_state is not None
    expected = ric_rect_state_to_eci(
        -relative_state.state,
        observer_belief.state[:3],
        observer_belief.state[3:6],
    )

    np.testing.assert_allclose(published.state, expected, atol=1.0e-12)
    assert np.trace(published.covariance) > 1.0


def test_relative_hcw_knowledge_estimator_updates_from_angles_range_rate_measurement() -> None:
    target = _truth(position=np.array([7000.0, 0.0, 0.0]), velocity=np.array([0.0, 7.546, 0.0]))
    chaser_rel_ric = np.array([0.1, -0.2, 0.05, 0.00001, -0.00002, 0.00003], dtype=float)
    prior_rel_ric = chaser_rel_ric + np.array([0.02, -0.01, 0.01, 0.00001, -0.00001, 0.0], dtype=float)
    chaser_state = ric_rect_state_to_eci(
        chaser_rel_ric,
        target.position_eci_km,
        target.velocity_eci_km_s,
    )
    observer = _truth(position=chaser_state[:3], velocity=chaser_state[3:])
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=1.0),
                sensor_noise=KnowledgeNoiseConfig(
                    angle_sigma_rad=0.0,
                    range_sigma_km=0.0,
                    range_rate_sigma_km_s=0.0,
                ),
                estimator="relative_hcw_ekf",
                measurement_model="relative_angles_range_rate",
                ekf=KnowledgeEKFConfig(
                    process_noise_diag=np.ones(6) * 1e-12,
                    init_cov_diag=np.array([1e-2, 1e-2, 1e-2, 1e-6, 1e-6, 1e-6], dtype=float),
                    initial_state_ric=prior_rel_ric,
                ),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    prior_belief = knowledge.update(observer, {"target": target}, t_s=0.0)["target"]
    updated = knowledge.update(observer, {"target": target}, t_s=1.0)["target"]

    assert knowledge.measurement_snapshot()["target"].shape == (4,)
    assert np.linalg.norm(updated.state[:3] - target.position_eci_km) < np.linalg.norm(
        prior_belief.state[:3] - target.position_eci_km
    )
    assert knowledge.consistency_summary()["target"]["update_count"] == 1


def test_relative_hcw_knowledge_range_rate_requires_relative_prior() -> None:
    observer = _truth(position=np.array([7000.1, 0.0, 0.0]), velocity=np.array([0.0, 7.5, 0.0]))
    target = _truth(position=np.array([7000.0, 0.0, 0.0]), velocity=np.array([0.0, 7.5001, 0.0]))
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=1.0),
                sensor_noise=KnowledgeNoiseConfig(range_sigma_km=0.0, range_rate_sigma_km_s=0.0),
                estimator="relative_hcw_ekf",
                measurement_model="relative_range_rate",
                ekf=KnowledgeEKFConfig(init_cov_diag=np.ones(6)),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    with pytest.raises(ValueError, match="initial_state_ric"):
        knowledge.update(observer, {"target": target}, t_s=0.0)


def test_relative_th_knowledge_estimator_updates_from_angles_range_rate_measurement() -> None:
    target = _truth(position=np.array([6650.0, 0.0, 0.0]), velocity=np.array([0.0, 8.1, 0.5]))
    chaser_rel_ric = np.array([0.04, -0.06, 0.025, 0.000005, -0.000003, 0.000002], dtype=float)
    prior_rel_ric = chaser_rel_ric + np.array([0.01, -0.008, 0.006, 0.000004, -0.000002, 0.000001], dtype=float)
    chaser_state = ric_rect_state_to_eci(
        chaser_rel_ric,
        target.position_eci_km,
        target.velocity_eci_km_s,
    )
    observer = _truth(position=chaser_state[:3], velocity=chaser_state[3:])
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=1.0),
                sensor_noise=KnowledgeNoiseConfig(
                    angle_sigma_rad=0.0,
                    range_sigma_km=0.0,
                    range_rate_sigma_km_s=0.0,
                ),
                estimator="relative_th_ekf",
                measurement_model="relative_angles_range_rate",
                ekf=KnowledgeEKFConfig(
                    process_noise_diag=np.ones(6) * 1e-12,
                    init_cov_diag=np.array([1e-2, 1e-2, 1e-2, 1e-6, 1e-6, 1e-6], dtype=float),
                    initial_state_ric=prior_rel_ric,
                    integration_substep_s=1.0,
                ),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    prior_belief = knowledge.update(observer, {"target": target}, t_s=0.0)["target"]
    track = knowledge._tracks["target"]
    assert track.estimator is not None
    np.testing.assert_allclose(track.estimator.chief_state_eci_km_s, prior_belief.state)
    assert np.linalg.norm(track.estimator.chief_state_eci_km_s[:3] - target.position_eci_km) > 1e-3
    updated = knowledge.update(observer, {"target": target}, t_s=1.0)["target"]

    assert knowledge.measurement_snapshot()["target"].shape == (4,)
    assert np.linalg.norm(updated.state[:3] - target.position_eci_km) < np.linalg.norm(
        prior_belief.state[:3] - target.position_eci_km
    )
    assert knowledge.consistency_summary()["target"]["update_count"] == 1


def test_relative_ya_knowledge_estimator_updates_from_angles_range_rate_measurement() -> None:
    target = _truth(position=np.array([6650.0, 0.0, 0.0]), velocity=np.array([0.0, 8.1, 0.5]))
    chaser_rel_ric = np.array([0.04, -0.06, 0.025, 0.000005, -0.000003, 0.000002], dtype=float)
    prior_rel_ric = chaser_rel_ric + np.array([0.01, -0.008, 0.006, 0.000004, -0.000002, 0.000001], dtype=float)
    chaser_state = ric_rect_state_to_eci(
        chaser_rel_ric,
        target.position_eci_km,
        target.velocity_eci_km_s,
    )
    observer = _truth(position=chaser_state[:3], velocity=chaser_state[3:])
    knowledge = ObjectKnowledgeBase(
        observer_id="chaser",
        tracked_objects=[
            TrackedObjectConfig(
                target_id="target",
                conditions=KnowledgeConditionConfig(refresh_rate_s=1.0),
                sensor_noise=KnowledgeNoiseConfig(
                    angle_sigma_rad=0.0,
                    range_sigma_km=0.0,
                    range_rate_sigma_km_s=0.0,
                ),
                estimator="relative_ya_ekf",
                measurement_model="relative_angles_range_rate",
                ekf=KnowledgeEKFConfig(
                    process_noise_diag=np.ones(6) * 1e-12,
                    init_cov_diag=np.array([1e-2, 1e-2, 1e-2, 1e-6, 1e-6, 1e-6], dtype=float),
                    initial_state_ric=prior_rel_ric,
                    integration_substep_s=1.0,
                ),
            )
        ],
        dt_s=1.0,
        rng=np.random.default_rng(5),
    )

    prior_belief = knowledge.update(observer, {"target": target}, t_s=0.0)["target"]
    updated = knowledge.update(observer, {"target": target}, t_s=1.0)["target"]

    assert knowledge.measurement_snapshot()["target"].shape == (4,)
    assert np.linalg.norm(updated.state[:3] - target.position_eci_km) < np.linalg.norm(
        prior_belief.state[:3] - target.position_eci_km
    )
    assert knowledge.consistency_summary()["target"]["update_count"] == 1


@pytest.mark.parametrize("sensor_kind", ["access", "joint", "own"])
@pytest.mark.parametrize("start_s", [0.0, 86400.0])
def test_fractional_sensor_cadence_does_not_drop_due_samples(sensor_kind, start_s) -> None:
    truth = _truth()
    if sensor_kind == "access":
        sensor = AccessModel(AccessConfig(update_cadence_s=0.3))
    elif sensor_kind == "joint":
        sensor = JointStateSensor(update_cadence_s=0.3)
    else:
        sensor = NoisyOwnStateSensor(0.0, 0.0, np.random.default_rng(0), update_cadence_s=0.3)
    def sample(t):
        if isinstance(sensor, AccessModel):
            return sensor.can_update(truth.position_eci_km, truth.position_eci_km, t)
        return sensor.measure(truth, {}, t) is not None

    for index in range(20):
        t_s = start_s + index * 0.3
        assert sample(t_s), f"due sample lost at {t_s}"
        assert not sample(t_s)
        assert not sample(t_s + 0.15)


def test_default_joint_sensor_rng_is_local_to_each_instance() -> None:
    first = JointStateSensor()
    second = JointStateSensor()
    assert first.rng is not second.rng
    np.testing.assert_array_equal(first.measure(_truth(), {}, 0.0).vector, second.measure(_truth(), {}, 0.0).vector)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_access_rejects_nonfinite_epoch_without_consuming_cadence(value) -> None:
    access = AccessModel(AccessConfig())
    position = np.array([7000.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="time_s must be finite"):
        access.can_update(position, position, value)
    assert access.can_update(position, position, 0.0)


@pytest.mark.parametrize("field", ["observer", "target", "boresight"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_access_rejects_nonfinite_geometry_without_consuming_cadence(field, value) -> None:
    access = AccessModel(AccessConfig(max_range_km=10.0, fov_half_angle_rad=0.5))
    vectors = {
        "observer": np.array([7000.0, 0.0, 0.0]),
        "target": np.array([7001.0, 0.0, 0.0]),
        "boresight": np.array([1.0, 0.0, 0.0]),
    }
    vectors[field][1] = value
    with pytest.raises(ValueError, match="finite"):
        access.can_update(vectors["observer"], vectors["target"], 0.0, boresight_eci=vectors["boresight"])
    assert access.can_update(np.array([7000.0, 0.0, 0.0]), np.array([7001.0, 0.0, 0.0]), 0.0)
