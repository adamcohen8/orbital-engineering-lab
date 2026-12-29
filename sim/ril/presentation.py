"""Bounded, read-only presentation of authorized RIL updates."""

from __future__ import annotations

import math
from copy import deepcopy

from .contracts import Error


def linear(a, b, fraction):
    return [x + fraction * (y - x) for x, y in zip(a, b, strict=True)]


def _rotation(a, b, fraction):
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    if dot < 0:
        b = [-v for v in b]
        dot = -dot
    if dot > .9995:
        result = linear(a, b, fraction)
    else:
        angle = math.acos(dot)
        left, right = math.sin((1 - fraction) * angle), math.sin(fraction * angle)
        result = [left * x + right * y for x, y in zip(a, b, strict=True)]
    norm = math.hypot(*result)
    return [v / norm for v in result]


class Presentation:
    """Two poses at most. A new baseline replaces all history, including on reset."""

    def __init__(self, *, interpolate=False, max_gap_s=.1):
        if (type(interpolate) is not bool or type(max_gap_s) not in (float, int)
                or not math.isfinite(max_gap_s) or max_gap_s <= 0):
            raise Error("invalid_presentation")
        self.interpolate = interpolate
        self.max_gap_s = max_gap_s
        self._previous = self._latest = self._frame = None

    def cut(self):
        """Stop blending on pause, seek or an out-of-band discontinuity."""
        self._previous = None

    def push(self, sample, *, frame="ECI", discontinuity=False):
        old = self._latest
        blend = (self.interpolate and old is not None and not discontinuity and frame == self._frame
                 and sample["kind"] == "pose" and sample["status"] == old["status"] == "running"
                 and all(sample[k] == old[k] for k in ("session", "generation", "phase", "cursor"))
                 and not sample["events"] and not sample["skipped"]
                 and int(sample["tick"]) == int(old["tick"]) + 1
                 # Subtracting rounded absolute timestamps can add one time ULP.
                 and 0 < sample["time_s"] - old["time_s"] <= self.max_gap_s + math.ulp(sample["time_s"])
                 and [(o["id"], o.keys()) for o in sample["objects"]]
                 == [(o["id"], o.keys()) for o in old["objects"]])
        self._previous = old if blend else None
        self._latest = deepcopy(sample)
        self._frame = frame

    def draw(self, fraction=1.):
        if self._latest is None or type(fraction) not in (int, float) or not 0 <= fraction <= 1:
            raise Error("invalid_presentation")
        b = self._latest
        a = self._previous or b
        f = fraction if a is not b else 1.
        delay = (1 - f) * (b["time_s"] - a["time_s"])
        objects = []
        for x, y in zip(a["objects"], b["objects"], strict=True):
            position, q = y["position_eci_km"], y["q_bn_wxyz"]
            if f < 1:
                position = linear(x["position_eci_km"], position, f)
                q = _rotation(x["q_bn_wxyz"], q, f)
            row = dict(id=y["id"], position_eci_km=list(position), q_bn_wxyz=list(q))
            if "velocity_eci_km_s" in y:
                velocity = y["velocity_eci_km_s"]
                if f < 1:
                    velocity = linear(x["velocity_eci_km_s"], velocity, f)
                row["velocity_eci_km_s"] = list(velocity)
            objects.append(row)
        return dict(ticks=[a["tick"], b["tick"]], fraction=f, delay_s=delay,
                    time_s=b["time_s"] - delay, frame=self._frame, objects=objects)
