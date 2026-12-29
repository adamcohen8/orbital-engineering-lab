"""Owner-side simulation clock and event-boundary planning.

The timeline owner decides which interval is committed next.  Physics workers
consume the resulting interval, while this module keeps the clock policy,
short-final-step behavior, and event boundary splitting independent of the
single-run physics coordinator.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, ulp
from typing import Any, Iterable


class TimelineInputError(ValueError):
    """A requested interval cannot be represented by the owner clock."""


@dataclass(frozen=True)
class TimelineStep:
    """One validated owner-clock interval."""

    sample_index: int
    start_s: float
    end_s: float
    dt_s: float
    boundary_epsilon_s: float


class SimulationTimeline:
    """Plan deterministic sample intervals without owning simulation state."""

    def __init__(self, *, duration_s: float, dt_s: float, sampled_guidance: bool = False) -> None:
        duration = float(duration_s)
        cadence = float(dt_s)
        if not isfinite(duration) or duration < 0.0:
            raise ValueError("timeline duration_s must be finite and nonnegative")
        if not isfinite(cadence) or cadence <= 0.0:
            raise ValueError("timeline dt_s must be finite and positive")
        self.duration_s = duration
        self.dt_s = cadence
        self.sampled_guidance = sampled_guidance

    def plan_step(
        self,
        *,
        sample_index: int,
        start_s: float,
        requested_dt_s: float | None,
        sample_offset: int = 0,
        fixed_cadence: bool = False,
    ) -> TimelineStep | None:
        """Validate and plan one interval on the owner clock.

        Omitted or configured intervals follow the nominal cadence grid
        while on-grid. Intervals are clamped to the duration, including the final
        shortened interval. ``fixed_cadence`` is used by ground-segment
        owners that cannot consume caller-supplied sub-intervals.
        """

        index = int(sample_index)
        start = float(start_s)
        if not isfinite(start):
            raise TimelineInputError("step start_s must be finite.")
        requested = self.dt_s if requested_dt_s is None else float(requested_dt_s)
        if fixed_cadence and requested != self.dt_s:
            raise TimelineInputError("ground_segment requires the configured fixed simulator.dt_s")
        if not isfinite(requested) or requested <= 0.0:
            raise TimelineInputError("step dt_s must be positive.")
        remaining = max(self.duration_s - start, 0.0)
        interval = min(requested, remaining)
        if interval <= 0.0:
            return None

        # A single call issues one rocket command. Never skip a release or
        # strand the next one off-grid, even when a request reaches the end.
        if self.sampled_guidance and interval != min(self.dt_s, remaining):
            raise TimelineInputError("SampledGuidance requires the configured fixed simulator.dt_s")

        # Re-adding a rounded difference can leave a phantom final step
        # when an event or caller has moved the clock off the cadence grid.
        end = self.duration_s if interval == remaining else start + interval
        if requested == self.dt_s or self.sampled_guidance:
            global_step = int(sample_offset) + index
            nominal_start = float(global_step * self.dt_s)
            nominal_end = min(self.duration_s, float((global_step + 1) * self.dt_s))
            # Repeated addition of the configured dt can drift past event
            # boundaries or leave a phantom final step. Keep off-grid event
            # splits cumulative.
            if start == nominal_start and nominal_end > start:
                end = nominal_end
                interval = end - start
        if not end > start:
            raise TimelineInputError(
                "step dt_s is too small to advance simulation time at the current epoch."
            )
        # One ULP covers re-adding a rounded deployment split. A relative
        # tolerance can span multiple deployment times on a long timeline.
        epsilon = ulp(end)
        return TimelineStep(index, start, end, interval, epsilon)

    def deployment_split_dt(
        self,
        *,
        start_s: float,
        end_s: float,
        agents: Iterable[Any],
        rocket_present: bool,
    ) -> float | None:
        """Return a caller-supplied interval ending at the next deployment."""

        if not rocket_present:
            return None
        start = float(start_s)
        end = float(end_s)
        epsilon = ulp(end)
        deployment_times = [
            float(agent.deploy_time_s)
            for agent in agents
            if (
                getattr(agent, "kind", None) == "satellite"
                and not bool(getattr(agent, "active", False))
                and getattr(agent, "deploy_source", None) == "rocket_deployment"
                and getattr(agent, "deploy_time_s", None) is not None
                and start < float(agent.deploy_time_s) < end - epsilon
            )
        ]
        if not deployment_times:
            return None
        split = min(deployment_times) - start
        if split <= 0.0:
            raise TimelineInputError("deployment boundary must advance the simulation clock")
        return split


__all__ = ["SimulationTimeline", "TimelineInputError", "TimelineStep"]
