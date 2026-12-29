"""RIL 1.0 local observer contract. No simulator or renderer imports."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TypedDict

VERSION = "1.0"
MAX_BYTES = 262144
MAX_OBJECTS = 64
MAX_EVENTS = 256


class Error(ValueError):
    """Stable protocol diagnostic without configuration or connection details."""


def index(value: object) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"0|[1-9][0-9]{0,18}", value):
        raise Error("invalid_index")
    return int(value)


def names(values: object) -> tuple[str, ...]:
    if (not isinstance(values, (tuple, list)) or len(values) > MAX_OBJECTS
            or any(not isinstance(v, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,96}", v)
                   for v in values) or len(set(values)) != len(values)):
        raise Error("invalid_selection")
    return tuple(values)


@dataclass(frozen=True)
class Grant:
    """An explicit owner grant. An instruments-only pilot has no R1 truth access."""

    role: str
    objects: tuple[str, ...] = ()
    docking: bool = False
    velocity: bool = False

    def __post_init__(self):
        object.__setattr__(self, "objects", names(self.objects))
        if self.role not in ("instructor", "pilot") or type(self.docking) is not bool or type(self.velocity) is not bool:
            raise Error("invalid_grant")
        if self.role != "instructor" and (self.objects or self.docking or self.velocity):
            raise Error("truth_denied")


class _Velocity(TypedDict, total=False):
    velocity_eci_km_s: list[float]


class Pose(_Velocity):
    id: str
    position_eci_km: list[float]
    q_bn_wxyz: list[float]


class Event(TypedDict):
    id: str
    tick: str
    event: str
    phase: str
    time_s: float


class Update(TypedDict):
    kind: str
    session: str
    generation: str
    tick: str
    time_s: float
    status: str
    age_s: float
    skipped: int
    objects: list[Pose]
    events: list[Event]
    cursor: str
    phase: str | None
    history_excluded: bool
