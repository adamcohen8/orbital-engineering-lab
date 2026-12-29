"""Multi-arc mapping, restart and fixed-interval smoothing contracts."""

import json
from dataclasses import replace

import numpy as np
import pytest

from sim.interchange.estimate_handoff import ContinuationRejected, OriginMap, StateDistribution
from sim.interchange.multi_arc import (
    ArcNode,
    JointDistribution,
    MultiArcCheckpoint,
    apply_origin_change,
    fixed_interval_smooth,
    joint_from_distribution,
    map_joint_distribution,
    replay_with_late_observation,
    resume_forward,
)


def _joint(state_offset=0.0):
    covariance = np.diag([4.0, 4.0, 4.0, 0.04, 0.04, 0.04, 0.25])
    covariance[0, 6] = covariance[6, 0] = 0.2
    return JointDistribution(np.array([7000.0 + state_offset, 40.0, -5.0, -0.1, 7.5, 0.02, 1.2]), covariance, ("cr",))


def _node(epoch, state_offset=0.0, predicted=None, transition=None, process=None):
    return ArcNode(
        epoch,
        "NAIF:399",
        "J2000",
        _joint(state_offset),
        predicted=predicted,
        transition_from_previous=transition,
        process_noise_from_previous=process,
        measurement_ids=(f"m-{int(epoch)}",),
        force_plan_digest="force-a",
        ephemeris_digest="eph-a",
    )


def test_joint_origin_mapping_preserves_parameter_cross_terms_and_process_geometry():
    angle = 0.3
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    mapping = OriginMap(
        "NAIF:399",
        "NAIF:10",
        "J2000",
        "J2000",
        position_offset_km=[1.0e8, -2.0e7, 3.0e6],
        velocity_offset_km_s=[0.1, -0.2, 0.03],
        rotation=rotation,
        event_id="earth-sun",
    )
    mapped = map_joint_distribution(_joint(), mapping)
    assert mapped.parameter_ids == ("cr",)
    assert mapped.vector[6] == pytest.approx(1.2)
    assert mapped.covariance[:6, 6] == pytest.approx(mapping.jacobian @ _joint().covariance[:6, 6])

    transition = np.diag([1.01, 0.99, 1.02, 1.0, 1.0, 1.0, 1.0])
    process = np.eye(7) * 0.03
    node = _node(10.0, transition=transition, process=process)
    changed = apply_origin_change(node, mapping)
    extended = np.eye(7)
    extended[:6, :6] = mapping.jacobian
    np.testing.assert_allclose(changed.transition_from_previous, extended @ transition)
    np.testing.assert_allclose(changed.process_noise_from_previous, extended @ process @ extended.T, atol=1e-18)
    assert changed.events[-1]["event_id"] == "earth-sun"


def test_rts_smoothing_keeps_cross_time_covariance_and_parameters():
    p = np.diag([20.0, 20.0, 20.0, 0.2, 0.2, 0.2, 1.25])
    predicted = JointDistribution(_joint().vector + 0.5, p * 2.0, ("cr",))
    first = _node(0.0, predicted=predicted)
    second = _node(1.0, state_offset=0.5, predicted=predicted, transition=np.eye(7), process=np.eye(7) * 0.1)
    third = _node(2.0, state_offset=1.0, predicted=predicted, transition=np.eye(7), process=np.eye(7) * 0.1)
    result = fixed_interval_smooth((first, second, third))
    assert result[0].filtered.metadata["smoother"] == "rts"
    assert "cross_time_covariance_to_next" in result[0].filtered.metadata
    assert result[0].filtered.covariance[0, 0] <= first.filtered.covariance[0, 0]
    assert result[0].filtered.parameter_ids == ("cr",)


def test_checkpoint_round_trip_resume_and_late_revision(tmp_path):
    first = _node(0.0)
    second = _node(10.0, state_offset=1.0, predicted=_joint(), transition=np.eye(7), process=np.eye(7) * 0.02)
    checkpoint = MultiArcCheckpoint(
        "rev-1",
        (first, second),
        as_issued_forecasts={"arrival": {"state": [1.0, 2.0]}},
        measurement_ids=("m-0", "m-10"),
        events=({"event_id": "switch", "kind": "coordinate_change", "epoch_tai_s": 10.0},),
        force_plan_digest="force-a",
        ephemeris_digest="eph-a",
    )
    path = checkpoint.write(tmp_path / "checkpoint.json")
    restored = MultiArcCheckpoint.read(path)
    assert restored.digest == checkpoint.digest
    payload = json.loads(path.read_text())
    payload.pop("sha256")
    with pytest.raises(ValueError, match="sha256"):
        MultiArcCheckpoint.from_dict(payload)

    resumed = resume_forward(
        restored,
        [20.0],
        lambda current, epoch: _node(
            epoch, state_offset=2.0, predicted=_joint(), transition=np.eye(7), process=np.eye(7) * 0.02
        ),
        expected_force_plan_digest="force-a",
        expected_ephemeris_digest="eph-a",
    )
    assert resumed.status == "complete"
    assert resumed.nodes[-1].epoch_tai_s == 20.0
    revised = replay_with_late_observation(
        resumed,
        5.0,
        "late-5",
        as_issued_forecast={"state": [3.0]},
        recompute=lambda nodes, epoch, mid: (
            nodes[0],
            replace(
                _node(epoch, predicted=_joint(), transition=np.eye(7), process=np.eye(7) * 0.01), measurement_ids=(mid,)
            ),
            *(replace(n, filtered=_joint(0.25)) for n in nodes[1:]),
        ),
    )
    assert revised.status == "complete"
    assert revised.as_issued_forecasts["arrival"] == {"state": [1.0, 2.0]}
    assert revised.as_issued_forecasts["late-5"] == {"state": [3.0]}
    assert revised.nodes[-1].filtered.state[0] == pytest.approx(resumed.nodes[-1].filtered.state[0] - 1.75)

    with pytest.raises(ContinuationRejected, match="force-plan"):
        restored.resume(expected_force_plan_digest="changed")


def test_noninvertible_origin_change_is_rejected_for_smoothing():
    mapping = OriginMap("NAIF:399", "NAIF:10", "J2000", "J2000", invertible=False)
    with pytest.raises(ContinuationRejected, match="invertible"):
        apply_origin_change(_node(0.0), mapping)


def test_joint_from_existing_distribution_accepts_correlated_parameters():
    distribution = StateDistribution(np.zeros(6), np.eye(6), parameter_cross_covariance=np.ones((6, 1)) * 0.01)
    joint = joint_from_distribution(distribution, [0.4], np.array([[0.5]]), ["cr"])
    assert joint.vector.shape == (7,)
    assert joint.state_parameter_cross_covariance[0, 0] == pytest.approx(0.01)


def test_no_false_replay_or_restart():
    first = _node(0)
    last = _node(10, predicted=_joint(), transition=np.eye(7), process=np.eye(7) * 0.02)
    base = MultiArcCheckpoint(
        "first", (first, last), measurement_ids=("m-0", "m-10"), force_plan_digest="force-a", ephemeris_digest="eph-a"
    )
    pending = replay_with_late_observation(base, 5, "late")
    with pytest.raises(ContinuationRejected, match="status"):
        pending.resume()
    with pytest.raises(ContinuationRejected, match="omitted"):
        replay_with_late_observation(base, 5, "late", recompute=lambda nodes, *args: nodes)
    with pytest.raises(ContinuationRejected, match="ephemeris"):
        base.resume(expected_ephemeris_digest="changed")
    with pytest.raises(ContinuationRejected, match="process noise"):
        replace(base, nodes=(first, replace(last, process_noise_from_previous=None))).resume()
    with pytest.raises(ContinuationRejected, match="representation"):
        fixed_interval_smooth((first, replace(last, center_id="NAIF:10")))
    with pytest.raises(ValueError, match="more than once"):
        replace(base, nodes=(first, replace(last, measurement_ids=first.measurement_ids))).resume()
    with pytest.raises(ContinuationRejected, match="model change"):
        replace(base, nodes=(replace(first, force_plan_digest="stale"), last)).resume()


def test_replay_cannot_move_an_existing_measurement_to_the_late_epoch():
    first = _node(0)
    last = _node(10, predicted=_joint(), transition=np.eye(7), process=np.eye(7) * 0.02)
    base = MultiArcCheckpoint(
        "first", (first, last), measurement_ids=("m-0", "m-10"), force_plan_digest="force-a", ephemeris_digest="eph-a"
    )

    def retimed(nodes, epoch, mid):
        inserted = replace(nodes[-1], epoch_tai_s=epoch, measurement_ids=(mid, "m-10"))
        return nodes[0], inserted, replace(nodes[-1], measurement_ids=())

    with pytest.raises(ContinuationRejected, match="measurement epoch"):
        replay_with_late_observation(base, 5, "late", recompute=retimed)


def test_native_handoff_cross_blocks_and_singular_policy():
    from sim.interchange.estimate_handoff import EstimateHandoffError

    transition = np.eye(7)
    transition[0, 3], transition[1, 6] = 7., .25
    p = _joint()
    predicted = replace(p, covariance=transition @ p.covariance @ transition.T + np.eye(7))
    nodes = [_node(0.)] + [_node(float(i), i * .2, predicted, transition, np.eye(7)) for i in (1, 2, 3)]
    native = fixed_interval_smooth(nodes)
    oracle = fixed_interval_smooth(nodes, numeric_backend="python")
    for a, b in zip(native, oracle, strict=True):
        assert a.events == b.events and a.filtered.parameter_ids == b.filtered.parameter_ids
        np.testing.assert_allclose(a.filtered.vector, b.filtered.vector, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(a.filtered.covariance, b.filtered.covariance, rtol=1e-13, atol=1e-14)
    key = "cross_time_covariance_to_next"
    for a, b in zip(native[:-1], oracle[:-1], strict=True):
        np.testing.assert_allclose(a.filtered.metadata[key], b.filtered.metadata[key], rtol=1e-13, atol=1e-14)
    assert key not in native[-1].filtered.metadata
    singular = replace(predicted, covariance=np.zeros((7, 7)))
    for backend in ("rust", "python"):
        with pytest.raises(EstimateHandoffError, match="singular"):
            fixed_interval_smooth([nodes[0], replace(nodes[1], predicted=singular)], numeric_backend=backend)
