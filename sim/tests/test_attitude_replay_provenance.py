"""Exact replay interval selection and per-solution packet provenance."""

from __future__ import annotations

import numpy as np
import pytest

from sim.flight_software import canonical_json_bytes
from sim.gnc.attitude_v2 import (
    AttitudeNavigator,
    AttitudeReferenceConfig,
    AttitudeReferenceGenerator,
    AttitudeReferenceMode,
)
from sim.tests.fsw_v2_helpers import BODY_FRAME, INERTIAL_FRAME, clock, ideal_event
from sim.utils.quaternion import normalize_quaternion


def _replay(times: tuple[int, ...]) -> AttitudeReferenceGenerator:
    config = AttitudeReferenceConfig(
        mode=AttitudeReferenceMode.REPLAY,
        replay_times_ns=times,
        replay_quaternions_bn=(
            (1.0, 0.0, 0.0, 0.0),
            (-0.8, 0.6, 0.0, 0.0),
            (0.8, -0.6, 0.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
    )
    return AttitudeReferenceGenerator(config, inertial_frame=INERTIAL_FRAME)


@pytest.mark.parametrize("offset", [0, 2**63 - 100])
def test_replay_preserves_right_hand_knot_sign_and_interpolation_bytes(offset: int) -> None:
    times = tuple(offset + value for value in (3, 9, 31, 72))
    generator = _replay(times)
    first, second, third, last = (np.asarray(q) for q in generator.config.replay_quaternions_bn)
    # The middle pair is antipodal. At an exact knot its stored sign starts the next interval.
    cases = (
        (2, first),
        (3, first),
        (6, normalize_quaternion(0.5 * first + 0.5 * -second)),
        (9, normalize_quaternion(second + 0.0 * -third)),
        (20, normalize_quaternion(0.5 * second + 0.5 * -third)),
        (31, normalize_quaternion(third + 0.0 * last)),
        (72, last),
        (73, last),
    )
    for delta, expected in cases:
        value = generator._replay_quaternion(clock(offset + delta, period_ns=1))
        assert value.tobytes() == expected.tobytes()


def test_replay_retains_int64_overflow_only_for_interior_lookup() -> None:
    generator = _replay((0, 6, 11, 2**63))
    with pytest.raises(OverflowError):
        generator._replay_quaternion(clock(6, period_ns=1))
    endpoint = generator._replay_quaternion(clock(2**63, period_ns=1))
    np.testing.assert_array_equal(endpoint, [0.0, 0.0, 0.0, 1.0])


@pytest.mark.parametrize("full", [True, False])
def test_attitude_packet_history_survives_ingest_and_restore(full: bool) -> None:
    def navigator() -> AttitudeNavigator:
        return AttitudeNavigator(
            body_frame=BODY_FRAME, inertial_frame=INERTIAL_FRAME, retain_full_provenance=full
        )

    owner = navigator()
    first, second, third = (ideal_event(n, n) for n in range(3))
    owner.ingest((first, first, second))
    earlier = owner.solution(clock(1))
    expected = (first.packet_id, second.packet_id) if full else (second.packet_id,)
    assert earlier.belief.provenance == expected
    assert earlier.belief.attitude_state is not None
    assert earlier.belief.own_state is not None
    assert earlier.belief.attitude_state.source_packets == expected
    assert earlier.belief.own_state.source_packets == expected
    encoded = canonical_json_bytes(earlier)

    restored = navigator()
    restored.restore_state(owner.snapshot_state())
    assert canonical_json_bytes(restored.solution(clock(1))) == encoded
    for instance in (owner, restored):
        instance.ingest((second, third))
        current = instance.solution(clock(2))
        assert current.belief.provenance == (expected + (third.packet_id,) if full else (third.packet_id,))
    assert canonical_json_bytes(earlier) == encoded
    assert owner.snapshot_state() == restored.snapshot_state()
