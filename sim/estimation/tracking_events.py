"""Explicit Earth OD command schedule. All accelerations go through ONP."""

from __future__ import annotations

import copy

import numpy as np

from sim.estimation.covariance import validate_covariance

SCHEMA = "oel.tracking_maneuvers.v1"


def _positive(value):
    return type(value) in (float, int) and np.isfinite(value) and value > 0


def _vector(value):
    x = np.asarray(value, float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError("Expected a finite ECI three-vector")
    return x


def _epoch(value, label):
    try:
        time = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} epoch must be finite") from exc
    if not np.isfinite(time):
        raise ValueError(f"{label} epoch must be finite")
    return time


class CommandSchedule:
    """A fixed state basis preserves all cross terms through activation/retirement."""

    def __init__(self, control, parameters):
        if (
            not isinstance(control, dict)
            or control.get("schema") != SCHEMA
            or set(control) - {"schema", "commands", "lag_epochs"}
        ):
            raise ValueError("Expected oel.tracking_maneuvers.v1 control")
        self.control = copy.deepcopy(control)
        self.lag = control.get("lag_epochs")
        if self.lag is not None and (type(self.lag) is not int or not 0 <= self.lag <= 256):
            raise ValueError("lag_epochs must be an integer from zero to 256")
        commands = self.control.get("commands")
        if not isinstance(commands, list) or len(commands) > 128:
            raise ValueError("Supply at most 128 commands")
        slots = {p.name: i for i, p in enumerate(parameters, 6) if p.kind == "execution_error"}
        self.activation = {}
        self.commands = {}
        self.breakpoints = set()
        self.segments = []
        self.jumps = {}
        self.windows = {}
        for i, p in enumerate(parameters, 6):
            if p.active_from_s or p.retire_s is not None or p.signal_id:
                self.windows[i] = p
                self.breakpoints.update(t for t in (p.active_from_s, p.retire_s) if t is not None and t > 0)
        last = 0.0
        for entry in commands:
            if not isinstance(entry, dict) or set(entry) - {
                "id",
                "time_s",
                "delta_v_eci_km_s",
                "segments",
                "correction_slots",
                "disturbance_covariance_km2_s2",
                "origin",
            }:
                raise ValueError("Unknown maneuver control field")
            if entry.get("origin", "commanded") not in ("commanded", "inferred"):
                raise ValueError("Expected a commanded or inferred event")
            key, t = entry.get("id"), entry.get("time_s")
            if (
                not isinstance(key, str)
                or not key.strip()
                or key in self.commands
                or not _positive(t)
                or t < last
                or t in self.jumps
            ):
                raise ValueError("Require unique IDs and ordered nonoverlapping commands")
            names = entry.get("correction_slots", [])
            if not isinstance(names, list) or len(names) not in (0, 3) or any(n not in slots for n in names):
                raise ValueError("Execution errors require three declared correction slots")
            indices = [slots[n] for n in names]
            for i in indices:
                if i in self.activation:
                    raise ValueError("Cannot reuse an execution error slot")
                self.activation[i] = t
            self.breakpoints.add(t)
            last = t
            if ("segments" in entry) == ("delta_v_eci_km_s" in entry):
                raise ValueError("Choose impulse or finite command history")
            if "segments" in entry:
                segments = entry["segments"]
                if (
                    "disturbance_covariance_km2_s2" in entry
                    or not isinstance(segments, list)
                    or not 1 <= len(segments) <= 256
                ):
                    raise ValueError("Finite burn requires 1 to 256 segments and uses execution slots for uncertainty")
                for seg in segments:
                    if (
                        not isinstance(seg, dict)
                        or set(seg) != {"duration_s", "acceleration_eci_km_s2"}
                        or not _positive(seg["duration_s"])
                    ):
                        raise ValueError("Each command segment requires duration and ECI acceleration")
                    stop = last + seg["duration_s"]
                    self.segments.append((last, stop, _vector(seg["acceleration_eci_km_s2"]), key))
                    self.breakpoints.add(stop)
                    last = stop
            else:
                q = validate_covariance(
                    entry.get("disturbance_covariance_km2_s2", np.zeros((3, 3))), 3, name="impulse disturbance"
                )
                self.jumps[t] = (_vector(entry["delta_v_eci_km_s"]), indices, q)
            self.commands[key] = (t, last, indices)
        if set(slots.values()) != set(self.activation):
            raise ValueError("Unbound execution error state")
        edges = sorted({0.0, *self.breakpoints})
        if any(b - a <= 1e-9 for a, b in zip(edges, edges[1:])):
            raise ValueError("Maneuver boundaries are below time resolution")

    def acceleration(self, x, t):
        time = _epoch(t, "event")
        for start, stop, nominal, key in self.segments:
            if start <= time < stop:
                a, b, idx = self.commands[key]
                return nominal + x[idx] / (b - a) if idx else nominal
        return np.zeros(3)

    def jump(self, x, t, direction, transition=None, noise=None):
        time = _epoch(t, "event")
        try:
            sign = float(direction)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("event direction must be +1 or -1") from exc
        if not np.isfinite(sign) or sign not in (-1.0, 1.0):
            raise ValueError("event direction must be +1 or -1")
        if (transition is None) != (noise is None):
            raise ValueError("transition and noise must be supplied together")
        for epoch, (dv, idx, q) in self.jumps.items():
            if abs(time - epoch) > 1e-10:
                continue
            x[3:6] += sign * (dv + x[idx] if idx else dv)
            if transition is not None:
                if idx:
                    j = np.eye(len(x))
                    j[3:6, idx] = sign * np.eye(3)
                    transition[:] = j @ transition
                    noise[:] = j @ noise @ j.T
                noise[3:6, 3:6] += q

    def status(self, t):
        time = _epoch(t, "status")
        return {
            k: ("pending" if time < a else "active" if time < b else "executed")
            for k, (a, b, _) in self.commands.items()
        }

    def receipt(self, records):
        last = records[-1]
        x, p = np.array(last["filtered_state"]), np.array(last["filtered_covariance"])
        corrections = {}
        for key, (a, b, idx) in self.commands.items():
            if idx and last["time_s"] >= a:
                corrections[key] = dict(
                    delta_v_error_km_s=x[idx].tolist(),
                    covariance_km2_s2=p[np.ix_(idx, idx)].tolist(),
                    orbit_cross_covariance=p[:6, idx].tolist(),
                    complete=last["time_s"] >= b,
                )
        return dict(
            schema=SCHEMA,
            commands=self.control["commands"],
            status=self.status(last["time_s"]),
            corrections=corrections,
            order="end previous segment, apply jump, begin next segment, observe",
            state_mapping="fixed slots, identity across activation and retirement",
            lag_epochs=self.lag,
            segment_breaks=[r["time_s"] for r in records if r["smoothing_boundary"]],
            anomalies=[
                dict(time_s=r["time_s"], nis=r["nis"], confirmed=r["maneuver_confirmed"])
                for r in records
                if r["maneuver_warning"] or r["maneuver_confirmed"]
            ],
        )
