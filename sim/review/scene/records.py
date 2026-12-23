"""Immutable, renderer-independent review records. Source sample keys survive slicing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

Vector = tuple[float, float, float]
MAX_ROWS = 10_000
MAX_OBJECTS = 16
REVIEW_VERSION = "0.17"
FEATURES = ("earth_eci", "recorded_epochs", "attitude_bn", "events", "pair_range", "thrust_eci")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True)
class Source:
    run_id: str
    oel_version: str
    review_schema_version: str
    database_sha256: str
    schema_sha256: str
    config_sha256: str
    initial_jd_utc: float | None
    frame_model: str
    time_scale_model: str
    attitude_enabled: bool
    planned_duration_s: float
    samples: int
    last_time_s: float
    status: str
    reason: str | None


@dataclass(frozen=True)
class Event:
    event_id: str
    event_type: str
    object_id: str | None
    sample_index: int
    time_s: float


@dataclass(frozen=True)
class State:
    object_id: str
    position_km: Vector
    velocity_km_s: Vector
    q_bn: tuple[float, float, float, float] | None
    thrust_km_s2: Vector | None


@dataclass(frozen=True)
class Sample:
    sample_index: int
    time_s: float
    states: tuple[State, ...]
    range_rate_km_s: float | None

    @property
    def sample_ids(self) -> tuple[tuple[str, int], ...]:
        return tuple((s.object_id, self.sample_index) for s in self.states)

    @property
    def range_m(self) -> float:
        if len(self.states) != 2:
            raise ValueError("Choose exactly two objects for range")
        a, b = self.states
        return math.dist(a.position_km, b.position_km) * 1000


@dataclass(frozen=True)
class Selection:
    source: Source
    objects: tuple[str, ...]
    samples: tuple[Sample, ...]
    events: tuple[Event, ...]
    include_thrust: bool
    include_relative: bool
    prefix_reason: str | None
    _root: Path | None = field(default=None, repr=False, compare=False)

    _identity: str | None = field(default=None, repr=False, compare=False)

    def _bind(self) -> Selection:
        from .codec import manifest_digest

        return replace(self, _identity=manifest_digest(self))

    def verified_digest(self) -> str:
        """Check the immutable selection against the manifest identity captured at load or selection."""
        from .codec import manifest_digest

        if not self._identity or self._identity != manifest_digest(self):
            raise ValueError("Selection changed. Select again from the run")
        return self._identity

    @property
    def interval_s(self) -> tuple[float, float]:
        return self.samples[0].time_s, self.samples[-1].time_s

    def at(self, sample_index: int) -> Sample:
        """Seek by the original key, never by an offset in the exported array."""
        if (
            type(sample_index) is not int
            or not self.samples[0].sample_index <= sample_index <= self.samples[-1].sample_index
        ):
            raise KeyError(sample_index)
        return self.samples[sample_index - self.samples[0].sample_index]

    def event(self, event_id: str) -> Event:
        for event in self.events:
            if event.event_id == event_id:
                return event
        raise KeyError(event_id)

    def minimum_sampled_range(self) -> Sample:
        return min(self.samples, key=lambda s: s.range_m)

    def window_around(self, sample: Sample, *, before_s: float, after_s: float, bounds: str = "error") -> Selection:
        if self.at(sample.sample_index) is not sample:
            raise ValueError("Choose a sample from this selection")
        if bounds not in ("error", "clip") or not all(finite(t) and t >= 0 for t in (before_s, after_s)):
            raise ValueError("Expected nonnegative finite durations and bounds='clip' or 'error'")
        lo, hi = sample.time_s - before_s, sample.time_s + after_s
        if bounds == "error" and (lo < self.interval_s[0] or hi > self.interval_s[1]):
            raise ValueError("Window exceeds retained history. Select bounds='clip' explicitly")
        samples = tuple(s for s in self.samples if lo <= s.time_s <= hi)
        events = tuple(e for e in self.events if samples[0].sample_index <= e.sample_index <= samples[-1].sample_index)
        result = replace(self, samples=samples, events=events)
        if self._identity is None:
            return result
        self.verified_digest()
        return result._bind()

    def export(self, destination: str | Path) -> str:
        """Recheck the source and write a portable directory. Return its manifest SHA-256."""
        if self._root is None:
            raise ValueError("Open the original run to create a fresh export")
        from .bundle import export

        return export(self, destination)
