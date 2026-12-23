"""Recorded-sample frame mapping for inspectable local playback."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from fractions import Fraction

from .clock import expand_ticks
from .geometry import local_m, origin_at, source_spacing_m
from .records import Selection, Vector, finite


@dataclass(frozen=True)
class Frame:
    index: int
    sample_index: int
    time_s: float
    origin_km: Vector
    segment: int
    cut: tuple[str, ...]
    hold: bool
    event_ids: tuple[str, ...]
    fps: int
    elapsed_step_s: float

    @property
    def number(self):
        """Blender starts at 1. The encoded index starts at 0."""
        return self.index + 1

    @property
    def pts(self):
        return Fraction(self.index, self.fps)


@dataclass(frozen=True)
class FrameMap:
    evidence: Selection = field(repr=False)
    digest: str
    origin: str | Vector
    frames: tuple[Frame, ...]
    resolution_m: float
    max_spacing_m: float
    max_gap_s: float

    def at(self, index):
        if type(index) is not int or not 0 <= index < len(self.frames):
            raise KeyError(index)
        return self.frames[index]

    def sample(self, sample_index):
        """Return the original occurrence, ahead of any holds."""
        self.evidence.at(sample_index)
        return next(f for f in self.frames if f.sample_index == sample_index)

    def event(self, event_id):
        return self.sample(self.evidence.event(event_id).sample_index)

    def state(self, object_id, index):
        if object_id not in self.evidence.objects:
            raise KeyError(object_id)
        sample = self.evidence.at(self.at(index).sample_index)
        return sample.states[self.evidence.objects.index(object_id)]

    def trail(self, object_id, index):
        """Separate polylines through this frame, all relative to its one current origin."""
        current = self.at(index)
        segments = []
        for frame in self.frames[: index + 1]:
            if frame.hold:
                continue
            if frame.cut or not segments:
                segments.append([])
            point = self.state(object_id, frame.index).position_km
            segments[-1].append(local_m(point, current.origin_km))
        return tuple(tuple(segment) for segment in segments)

    def to_json(self):
        selection = self.evidence
        rows = []
        for f in self.frames:
            rows.append(
                dict(
                    asdict(f),
                    number=f.number,
                    pts=[f.pts.numerator, f.pts.denominator],
                    physical_s_per_film_s=f.elapsed_step_s * f.fps,
                    sample_ids=selection.at(f.sample_index).sample_ids,
                )
            )
        return json.dumps(
            dict(
                version="oel.scene.frames.v1",
                sampling="recorded",
                manifest_sha256=self.digest,
                source=asdict(selection.source),
                prefix_reason=selection.prefix_reason,
                origin=self.origin,
                axes="ECI",
                units="m",
                resolution_m=self.resolution_m,
                max_source_spacing_m=self.max_spacing_m,
                max_gap_s=self.max_gap_s,
                events=[asdict(e) for e in selection.events],
                frames=rows,
            ),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )


def schedule(
    evidence, *, sampling="recorded", fps=10, holds=None, origin=None, max_gap_s=None, cuts=(), resolution_m=0.001
):
    """Keep every recorded key. Holds and cuts are keyed by original sample indices."""
    digest = evidence.verified_digest()
    samples = evidence.samples
    if sampling != "recorded" or type(fps) is not int or not 1 <= fps <= 60 or len(samples) < 2:
        raise ValueError("Use recorded playback with at least two samples and integer fps from 1 to 60")
    # Planet-scale translations cannot generally retain local millimetre precision.
    limit = 1.0 if origin == (0, 0, 0) else 0.001
    if not finite(resolution_m) or not 0 < resolution_m <= limit:
        raise ValueError(f"Choose a positive resolution_m up to {limit} m")
    for a, b in zip(samples, samples[1:]):
        if b.sample_index != a.sample_index + 1:
            raise ValueError(f"Missing recorded sample before {b.sample_index}")
    if max_gap_s is None:
        max_gap_s = min(b.time_s - a.time_s for a, b in zip(samples, samples[1:]))
    if not finite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("A positive maximum gap in seconds is required")
    if origin is None:
        origin = evidence.objects[0]
    holds = {} if holds is None else holds
    if not isinstance(holds, dict) or any(type(n) is not int or not 1 <= n <= 600 for n in holds.values()):
        raise ValueError("Holds map sample keys to positive counts of additional frames")
    cuts = tuple(cuts)
    for key in (*holds, *cuts):
        evidence.at(key)
    by_sample = defaultdict(list)
    after_tick = set()
    for event in evidence.events:
        if event.time_s > evidence.at(event.sample_index).time_s:
            after_tick.add(event.sample_index)
        by_sample[event.sample_index].append(event.event_id)
    clock = expand_ticks([s.sample_index for s in samples], fps, holds, by_sample, max_frames=600, max_duration_s=30)
    frames = []
    segment = 0
    max_spacing = 0.0
    previous = None
    for tick in clock:
        sample = evidence.at(tick["tick"])
        key = sample.sample_index
        ref = origin_at(sample, origin)
        spacing = source_spacing_m(sample, ref)
        max_spacing = max(max_spacing, spacing)
        if spacing >= resolution_m:
            raise ValueError(
                f"Source resolution at sample {key} is {spacing:g} m. Choose better resolved source coordinates"
            )
        if evidence.source.attitude_enabled and any(s.q_bn is None for s in sample.states):
            raise ValueError(f"Missing attitude at sample {key}. Export a continuous interval")
        dt = sample.time_s - previous.time_s if previous else 0.0
        reasons = []
        if previous and not tick["hold"]:
            if key in cuts:
                reasons.append("explicit")
            if dt > max_gap_s and not math.isclose(dt, max_gap_s, rel_tol=1e-12):
                reasons.append("gap")
            if key in by_sample:
                reasons.append("event")
            if previous.sample_index in after_tick:
                reasons.append("off_grid_event")
        if reasons:
            segment += 1
        frames.append(
            Frame(
                tick["index"],
                key,
                sample.time_s,
                ref,
                segment,
                tuple(reasons),
                tick["hold"],
                tuple(tick["event"] or ()),
                fps,
                dt,
            )
        )
        previous = sample
    return FrameMap(evidence, digest, origin, tuple(frames), resolution_m, max_spacing, max_gap_s)
