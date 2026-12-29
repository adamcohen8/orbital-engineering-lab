"""Shared body-axis bindings for the docking trainer."""

import math

from sim.flight_software.manual_docking import AXES

KEYS = ("ad", "sw", "fq", "jl", "ki", "uo")


def deadzone(value, width=.15):
    if not math.isfinite(value) or not 0 <= width < 1:
        raise ValueError("Invalid controller sample")
    return math.copysign(max(0., (min(abs(value), 1.) - width) / (1. - width)), value)


def controls(keys, axes=(), buttons=()):
    """Keyboard has precedence on each axis. Capture and hard mate are levels."""
    axes = [deadzone(a) for a in axes]
    axes += [0.] * max(0, 6 - len(axes))
    out = {}
    for i, (name, (minus, plus)) in enumerate(zip(AXES, KEYS)):
        value = ((plus in keys) - (minus in keys) if plus in keys or minus in keys
                 else axes[i] * (-1 if i in (1, 4) else 1))
        if value:
            out[name] = value
    if "h" in keys or 1 in buttons:
        out["hard_mate"] = True
    elif "c" in keys or 0 in buttons:
        out["arm_capture"] = True
    return out


class Interlock:
    """Require all controls to return to neutral after an interruption."""

    def __init__(self):
        self.locked = True

    def sample(self, values, *, inhibit=False):
        if inhibit:
            self.locked = True
        elif not values:
            self.locked = False
        return {} if self.locked else values
