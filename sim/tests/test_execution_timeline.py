from __future__ import annotations

from types import SimpleNamespace

import pytest

from sim.execution.timeline import SimulationTimeline, TimelineInputError


def test_timeline_preserves_nominal_cadence_and_shortens_final_interval() -> None:
    timeline = SimulationTimeline(duration_s=2.5, dt_s=1.0)

    first = timeline.plan_step(
        sample_index=0, start_s=0.0, requested_dt_s=None,
    )
    second = timeline.plan_step(
        sample_index=1, start_s=1.0, requested_dt_s=None,
    )
    final = timeline.plan_step(
        sample_index=2, start_s=2.0, requested_dt_s=None,
    )

    assert first is not None and (first.start_s, first.end_s, first.dt_s) == (0.0, 1.0, 1.0)
    assert second is not None and (second.start_s, second.end_s, second.dt_s) == (1.0, 2.0, 1.0)
    assert final is not None and (final.start_s, final.end_s, final.dt_s) == (2.0, 2.5, 0.5)
    assert timeline.plan_step(sample_index=3, start_s=2.5, requested_dt_s=None) is None


@pytest.mark.parametrize("requested_dt_s", [0.0, -1.0, float("nan"), float("inf")])
def test_timeline_rejects_invalid_intervals(requested_dt_s: float) -> None:
    timeline = SimulationTimeline(duration_s=2.0, dt_s=1.0)

    with pytest.raises(TimelineInputError, match="step dt_s must be positive"):
        timeline.plan_step(sample_index=0, start_s=0.0, requested_dt_s=requested_dt_s)


def test_timeline_rejects_unrepresentable_and_fixed_cadence_intervals() -> None:
    timeline = SimulationTimeline(duration_s=2.0, dt_s=1.0)

    with pytest.raises(TimelineInputError, match="too small to advance"):
        timeline.plan_step(sample_index=1, start_s=1.0, requested_dt_s=5e-324)
    with pytest.raises(TimelineInputError, match="ground_segment"):
        timeline.plan_step(
            sample_index=0,
            start_s=0.0,
            requested_dt_s=0.5,
            fixed_cadence=True,
        )


def test_timeline_splits_only_interior_rocket_deployment_boundaries() -> None:
    timeline = SimulationTimeline(duration_s=10.0, dt_s=10.0)
    agents = [
        SimpleNamespace(
            kind="satellite",
            active=False,
            deploy_source="rocket_deployment",
            deploy_time_s=7.0,
        ),
        SimpleNamespace(
            kind="satellite",
            active=False,
            deploy_source="rocket_deployment",
            deploy_time_s=3.0,
        ),
        SimpleNamespace(
            kind="satellite",
            active=False,
            deploy_source="rocket_deployment",
            deploy_time_s=0.0,
        ),
    ]

    assert timeline.deployment_split_dt(
        start_s=0.0, end_s=10.0, agents=agents, rocket_present=True,
    ) == 3.0
    assert timeline.deployment_split_dt(
        start_s=3.0, end_s=10.0, agents=agents, rocket_present=True,
    ) == 4.0
    assert timeline.deployment_split_dt(
        start_s=0.0, end_s=3.0, agents=agents, rocket_present=True,
    ) is None
    assert timeline.deployment_split_dt(
        start_s=0.0, end_s=10.0, agents=agents, rocket_present=False,
    ) is None


@pytest.mark.parametrize("requested", [None, 1.0])
def test_off_grid_final_step_reaches_exact_duration(requested):
    timeline = SimulationTimeline(duration_s=0.9, dt_s=1.0)
    final = timeline.plan_step(sample_index=1, start_s=0.2, requested_dt_s=requested)
    assert final.end_s == timeline.duration_s
    assert final.dt_s == final.end_s - final.start_s
    assert timeline.plan_step(sample_index=2, start_s=final.end_s, requested_dt_s=None) is None


@pytest.mark.parametrize("start", [float("inf"), float("-inf"), float("nan")])
def test_timeline_rejects_nonfinite_epoch(start):
    timeline = SimulationTimeline(duration_s=2.0, dt_s=1.0)
    with pytest.raises(TimelineInputError, match="finite"):
        timeline.plan_step(sample_index=1, start_s=start, requested_dt_s=None)


@pytest.mark.parametrize(("start", "width", "delay"), [(1e9, 1.0, 0.5), (0.0, 1e9, 0.5)])
def test_deployment_tolerance_does_not_consume_interior_event(start, width, delay):
    timeline = SimulationTimeline(duration_s=start + width, dt_s=width)
    agent = SimpleNamespace(
        kind="satellite", active=False, deploy_source="rocket_deployment", deploy_time_s=start + delay,
    )
    planned = timeline.plan_step(sample_index=0, start_s=start, requested_dt_s=width)
    assert planned.boundary_epsilon_s < delay
    assert timeline.deployment_split_dt(
        start_s=start, end_s=planned.end_s, agents=[agent], rocket_present=True,
    ) == delay


@pytest.mark.parametrize("fixed_cadence", [False, True])
def test_explicit_configured_cadence_uses_the_same_grid_as_implicit_steps(fixed_cadence) -> None:
    timeline = SimulationTimeline(duration_s=10.0, dt_s=0.1)
    start = 0.0
    for index in range(100):
        step = timeline.plan_step(
            sample_index=index, start_s=start, requested_dt_s=0.1, fixed_cadence=fixed_cadence,
        )
        assert step is not None
        assert step.end_s == (index + 1) * timeline.dt_s
        assert step.dt_s == step.end_s - start
        start = step.end_s
    assert start == timeline.duration_s


def test_explicit_configured_cadence_after_deployment_stays_off_grid() -> None:
    timeline = SimulationTimeline(duration_s=10.0, dt_s=1.0)
    step = timeline.plan_step(sample_index=1, start_s=0.25, requested_dt_s=1.0)
    assert step is not None and (step.end_s, step.dt_s) == (1.25, 1.0)
