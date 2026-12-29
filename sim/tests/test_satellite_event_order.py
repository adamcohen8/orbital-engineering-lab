from __future__ import annotations

import pytest

from sim.flight_software.events import SatelliteEvent, SatelliteEventKernel, SatelliteEventPhase


def test_simultaneous_events_follow_normative_phase_order() -> None:
    kernel = SatelliteEventKernel()
    phases = (
        SatelliteEventPhase.OUTPUT_SAMPLE,
        SatelliteEventPhase.EVIDENCE,
        SatelliteEventPhase.COMMAND_EFFECTIVE,
        SatelliteEventPhase.COMMAND_PUBLICATION,
        SatelliteEventPhase.TASK_RELEASE,
        SatelliteEventPhase.INPUT_DELIVERY,
        SatelliteEventPhase.SAMPLE_AND_STATUS,
    )
    for index, phase in enumerate(phases):
        kernel.schedule(SatelliteEvent(1_000, phase, phase.name.lower(), order=index))
    handled: list[str] = []
    advances: list[tuple[int, int]] = []
    trace = kernel.run_until(
        1_000,
        advance_physics=lambda start, end: advances.append((start, end)),
        handle_event=lambda event: handled.append(event.event_id),
    )
    assert advances == [(0, 1_000)]
    assert handled == [phase.name.lower() for phase in reversed(phases)]
    assert [entry.phase for entry in trace] == [
        SatelliteEventPhase.PHYSICS_ADVANCE,
        SatelliteEventPhase.PHYSICAL_COMMIT,
        *reversed(phases),
    ]


def test_same_time_task_order_and_input_tie_break_are_deterministic() -> None:
    kernel = SatelliteEventKernel(start_time_ns=10)
    for source, sequence, order in (("z", 2, 1), ("a", 4, 1), ("a", 3, 1), ("task", 0, 0)):
        phase = SatelliteEventPhase.TASK_RELEASE if source == "task" else SatelliteEventPhase.INPUT_DELIVERY
        kernel.schedule(
            SatelliteEvent(10, phase, f"{source}-{sequence}", order=order, source_id=source, sequence=sequence)
        )
    handled: list[str] = []
    kernel.run_until(10, advance_physics=lambda *_: None, handle_event=lambda event: handled.append(event.event_id))
    assert handled == ["a-3", "a-4", "z-2", "task-0"]


def test_same_time_tasks_use_declared_task_order() -> None:
    kernel = SatelliteEventKernel()
    kernel.schedule(SatelliteEvent(10, SatelliteEventPhase.TASK_RELEASE, "allocation", order=3))
    kernel.schedule(SatelliteEvent(10, SatelliteEventPhase.TASK_RELEASE, "navigation", order=0))
    kernel.schedule(SatelliteEvent(10, SatelliteEventPhase.TASK_RELEASE, "control", order=2))
    handled: list[str] = []
    kernel.run_until(10, advance_physics=lambda *_: None, handle_event=lambda event: handled.append(event.event_id))
    assert handled == ["navigation", "control", "allocation"]


def test_command_generated_at_boundary_never_acts_retroactively() -> None:
    kernel = SatelliteEventKernel()
    intervals: list[tuple[int, int, str]] = []
    active = "old"

    def advance(start: int, end: int) -> None:
        intervals.append((start, end, active))

    def handle(event: SatelliteEvent) -> None:
        nonlocal active
        if event.phase is SatelliteEventPhase.COMMAND_EFFECTIVE:
            active = "new"

    kernel.schedule(SatelliteEvent(100, SatelliteEventPhase.COMMAND_EFFECTIVE, "new-command"))
    kernel.run_until(200, advance_physics=advance, handle_event=handle)
    assert intervals == [(0, 100, "old"), (100, 200, "new")]


@pytest.mark.parametrize("invalid_ns", [1.5, True])
def test_noninteger_kernel_boundaries_are_rejected_without_advancing(invalid_ns) -> None:
    with pytest.raises(ValueError, match="start_time_ns must be an integer"):
        SatelliteEventKernel(start_time_ns=invalid_ns)

    kernel = SatelliteEventKernel()
    kernel.schedule(SatelliteEvent(1, SatelliteEventPhase.OUTPUT_SAMPLE, "sample"))
    calls = []
    with pytest.raises(ValueError, match="end_time_ns must be an integer"):
        kernel.run_until(
            invalid_ns,
            advance_physics=lambda *interval: calls.append(interval),
            handle_event=calls.append,
        )

    assert calls == []
    assert kernel.current_time_ns == 0
    assert kernel.next_event_time_ns == 1


@pytest.mark.parametrize("field", ["order", "sequence"])
def test_event_tie_break_values_require_integers(field: str) -> None:
    with pytest.raises(ValueError, match="order and sequence must be integers"):
        SatelliteEvent(0, SatelliteEventPhase.OUTPUT_SAMPLE, "sample", **{field: 0.5})


def test_physics_callback_cannot_insert_work_inside_an_advancing_interval() -> None:
    kernel = SatelliteEventKernel()
    kernel.schedule(SatelliteEvent(10, SatelliteEventPhase.OUTPUT_SAMPLE, "sample"))

    def advance(start: int, end: int) -> None:
        with pytest.raises(ValueError, match="processed past"):
            kernel.schedule(SatelliteEvent(5, SatelliteEventPhase.TASK_RELEASE, "late"))

    trace = kernel.run_until(10, advance_physics=advance, handle_event=lambda _: None)
    assert [entry.time_ns for entry in trace] == [10, 10, 10]


def test_final_advance_drains_new_endpoint_events_and_preserves_phase_order_across_calls() -> None:
    kernel = SatelliteEventKernel()
    handled = []

    def advance(start: int, end: int) -> None:
        kernel.schedule(SatelliteEvent(end, SatelliteEventPhase.OUTPUT_SAMPLE, "sample"))

    kernel.run_until(10, advance_physics=advance, handle_event=handled.append)
    assert [event.event_id for event in handled] == ["sample"]
    assert kernel.next_event_time_ns is None
    with pytest.raises(ValueError, match="already processed phase"):
        kernel.schedule(SatelliteEvent(10, SatelliteEventPhase.TASK_RELEASE, "late"))
    kernel.schedule(SatelliteEvent(11, SatelliteEventPhase.TASK_RELEASE, "next"))
    kernel.run_until(11, advance_physics=advance, handle_event=handled.append)
    assert [event.event_id for event in handled] == ["sample", "next", "sample"]
