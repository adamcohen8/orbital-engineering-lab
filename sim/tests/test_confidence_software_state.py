from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from sim.execution.confidence_software_state import (
    SoftwareStateError,
    SoftwareStateOwner,
    UnsupportedStateError,
    capture_controller_clock_state,
    capture_estimator_state,
    capture_measurement_rng_state,
    capture_software_state,
    compare_software_states,
    make_software_state,
    negotiate_software_state,
    restore_software_state,
    validate_software_state,
)
from sim.gnc.navigation_v2 import NavigationInitializationMode, OrbitFilterKind, OrbitNavigator
from sim.tests.fsw_v2_helpers import BODY_FRAME, INERTIAL_FRAME, clock, ideal_event
from sim.tests.fsw_v2_orbit_helpers import RELATIVE_FRAME


class _Estimator:
    """Small deterministic estimator with the same explicit owner contract."""

    implementation_id = "test.estimator.v1"

    def __init__(self) -> None:
        self.value = 0.0
        self.updates = 0

    def update(self, measurement: float) -> None:
        self.value = self.value * 0.75 + float(measurement)
        self.updates += 1

    def snapshot_state(self) -> dict[str, object]:
        return {"value": self.value, "updates": self.updates}

    def restore_state(self, state: dict[str, object]) -> None:
        self.value = float(state["value"])
        self.updates = int(state["updates"])


class _ControllerClock:
    implementation_id = "test.controller-clock.v1"

    def __init__(self) -> None:
        self.state = {
            "clock_id": "sat/onboard",
            "tick_period_ns": 100,
            "ticks": 0,
            "last_release_ns": None,
            "next_release_ns": 100,
            "phase_elapsed_ns": 0,
            "invocation_id": 0,
        }

    def step(self) -> None:
        now = self.state["next_release_ns"]
        self.state["last_release_ns"] = now
        self.state["next_release_ns"] = now + 100
        self.state["ticks"] += 1
        self.state["phase_elapsed_ns"] += 100
        self.state["invocation_id"] += 1

    def snapshot_state(self) -> dict[str, object]:
        return deepcopy(self.state)

    def restore_state(self, state: dict[str, object]) -> None:
        self.state = deepcopy(state)


def _record(*owners: SoftwareStateOwner, event_id: str = "boundary", sample_index: int = 2):
    return capture_software_state(
        producer_id="confidence-test",
        producer_sha256="a" * 64,
        object_id="sat",
        event_id=event_id,
        epoch_s=float(sample_index),
        epoch_jd_utc=2_460_000.5 + sample_index / 86_400.0,
        sample_index=sample_index,
        owners={owner_name(owner): owner for owner in owners},
    )


def owner_name(owner: SoftwareStateOwner) -> str:
    if owner.kind == "estimator":
        return "estimator"
    if owner.kind == "measurement_rng":
        return "measurement_rng"
    if owner.kind == "controller_clock":
        return "controller_clock"
    return owner.kind


def _navigator(*, filter_kind: OrbitFilterKind = OrbitFilterKind.EKF) -> OrbitNavigator:
    return OrbitNavigator(
        initialization=NavigationInitializationMode.COLD,
        body_frame=BODY_FRAME,
        inertial_frame=INERTIAL_FRAME,
        relative_frame=RELATIVE_FRAME,
        filter_kind=filter_kind,
        ekf_step_s=0.1,
    )


def _advance_navigator(navigator: OrbitNavigator, start: int, stop: int) -> None:
    for tick in range(start, stop + 1):
        navigator.ingest((ideal_event(tick, tick),))
        navigator.solution(clock(tick))


def test_real_navigation_snapshot_restoration_preserves_split_parity() -> None:
    uninterrupted = _navigator()
    _advance_navigator(uninterrupted, 1, 4)

    producer = _navigator()
    _advance_navigator(producer, 1, 2)
    handoff = capture_software_state(
        producer_id="navigation-phase-a",
        producer_sha256="b" * 64,
        object_id="sat",
        event_id="sample-2",
        epoch_s=2.0,
        epoch_jd_utc=2_460_000.5,
        sample_index=2,
        owners={"navigation": SoftwareStateOwner(producer, "navigation")},
    )

    consumer = _navigator()
    restore_software_state(handoff, {"navigation": consumer}, object_id="sat")
    _advance_navigator(consumer, 3, 4)

    expected = capture_software_state(
        producer_id="navigation-phase-a",
        producer_sha256="c" * 64,
        object_id="sat",
        event_id="sample-4",
        epoch_s=4.0,
        epoch_jd_utc=2_460_000.5,
        sample_index=4,
        owners={"navigation": SoftwareStateOwner(uninterrupted, "navigation")},
    )
    actual = capture_software_state(
        producer_id="navigation-phase-b",
        producer_sha256="d" * 64,
        object_id="sat",
        event_id="sample-4",
        epoch_s=4.0,
        epoch_jd_utc=2_460_000.5,
        sample_index=4,
        owners={"navigation": SoftwareStateOwner(consumer, "navigation")},
    )
    assert compare_software_states(expected, actual)["status"] == "passed"


def test_estimator_rng_and_controller_clock_continue_without_cold_start() -> None:
    estimator_a = _Estimator()
    rng_a = np.random.default_rng(42)
    clock_a = _ControllerClock()
    assert capture_controller_clock_state(clock_a)["kind"] == "controller_clock"
    for value in (1.0, 2.0, 3.0):
        estimator_a.update(value)
        rng_a.normal()
        clock_a.step()

    handoff = capture_software_state(
        producer_id="phase-a",
        producer_sha256="e" * 64,
        object_id="sat",
        event_id="mode-change",
        epoch_s=3.0,
        epoch_jd_utc=2_460_000.5,
        sample_index=3,
        owners={
            "estimator": SoftwareStateOwner(estimator_a, "estimator"),
            "measurement_rng": SoftwareStateOwner(rng_a, "measurement_rng"),
            "controller_clock": SoftwareStateOwner(clock_a, "controller_clock"),
        },
    )

    estimator_b = _Estimator()
    rng_b = np.random.default_rng(999)
    clock_b = _ControllerClock()
    restore_software_state(
        handoff,
        {
            "estimator": estimator_b,
            "measurement_rng": rng_b,
            "controller_clock": clock_b,
        },
        object_id="sat",
    )
    for value in (4.0, 5.0):
        estimator_a.update(value)
        estimator_b.update(value)
        assert rng_a.normal() == rng_b.normal()
        clock_a.step()
        clock_b.step()

    expected = _record(
        SoftwareStateOwner(estimator_a, "estimator"),
        SoftwareStateOwner(rng_a, "measurement_rng"),
        SoftwareStateOwner(clock_a, "controller_clock"),
        event_id="final",
        sample_index=5,
    )
    actual = _record(
        SoftwareStateOwner(estimator_b, "estimator"),
        SoftwareStateOwner(rng_b, "measurement_rng"),
        SoftwareStateOwner(clock_b, "controller_clock"),
        event_id="final",
        sample_index=5,
    )
    assert compare_software_states(expected, actual)["status"] == "passed"


def test_cold_start_is_a_real_counterexample_to_continuous_history() -> None:
    producer = _Estimator()
    rng = np.random.default_rng(7)
    clock_state = _ControllerClock()
    for value in (1.0, 2.0, 3.0):
        producer.update(value)
        rng.normal()
        clock_state.step()
    handoff = _record(
        SoftwareStateOwner(producer, "estimator"),
        SoftwareStateOwner(rng, "measurement_rng"),
        SoftwareStateOwner(clock_state, "controller_clock"),
    )

    cold_estimator = _Estimator()
    cold_rng = np.random.default_rng(7)
    cold_clock = _ControllerClock()
    for value in (4.0, 5.0):
        cold_estimator.update(value)
        cold_rng.normal()
        cold_clock.step()
    cold = _record(
        SoftwareStateOwner(cold_estimator, "estimator"),
        SoftwareStateOwner(cold_rng, "measurement_rng"),
        SoftwareStateOwner(cold_clock, "controller_clock"),
    )
    assert compare_software_states(handoff, cold)["status"] == "failed"


def test_missing_owner_contract_does_not_silently_cold_start() -> None:
    with pytest.raises(UnsupportedStateError, match="explicit snapshot"):
        capture_estimator_state(object())


def test_missing_and_incompatible_components_are_explicit_and_fail_required_restore() -> None:
    missing = make_software_state(
        producer_id="phase-a",
        producer_sha256="f" * 64,
        object_id="sat",
        event_id="separation",
        epoch_s=4.0,
        epoch_jd_utc=2_460_000.5,
        components={
            "estimator": {
                "kind": "estimator",
                "status": "unavailable",
                "required": True,
                "implementation": None,
                "state": None,
                "reason": "producer did not expose estimator memory",
                "metadata": {},
            }
        },
    )
    validate_software_state(missing)
    with pytest.raises(SoftwareStateError, match="required software state unavailable"):
        validate_software_state(missing, required_components=("estimator",))
    with pytest.raises(SoftwareStateError, match="required software component"):
        restore_software_state(missing, {}, object_id="sat")

    estimator = _Estimator()
    estimator.update(2.0)
    record = _record(SoftwareStateOwner(estimator, "estimator"))
    incompatible = negotiate_software_state(
        record,
        {"estimator": {"kind": "estimator", "implementation": "different.v2", "required": True}},
    )
    assert incompatible["status"] == "incompatible"
    assert incompatible["blockers"] == ["estimator"]


def test_digest_and_boundary_identity_are_checked() -> None:
    estimator = _Estimator()
    record = _record(SoftwareStateOwner(estimator, "estimator"))
    tampered = deepcopy(record)
    tampered["components"]["estimator"]["state"]["updates"] = 99
    with pytest.raises(SoftwareStateError, match="digest mismatch"):
        validate_software_state(tampered)
    with pytest.raises(SoftwareStateError, match="object identity"):
        validate_software_state(record, object_id="other")


def test_rng_helper_round_trips_state_without_reusing_seed() -> None:
    first = np.random.default_rng(123)
    first.normal(size=4)
    component = capture_measurement_rng_state(first)
    second = np.random.default_rng(321)
    record = make_software_state(
        producer_id="rng-test",
        producer_sha256="1" * 64,
        object_id="sat",
        event_id="sample",
        epoch_s=1.0,
        epoch_jd_utc=2_460_000.5,
        components={"measurement_rng": component},
    )
    restore_software_state(record, {"measurement_rng": second})
    np.testing.assert_array_equal(first.normal(size=10), second.normal(size=10))
