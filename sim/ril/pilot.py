"""One writer, fixed interval samples and bounded, generation-bound pilot receipts."""

from __future__ import annotations

import math
import secrets
from collections import OrderedDict
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from time import monotonic, monotonic_ns

from sim.flight_software.manual_docking import ACTIONS, AXES, FORCE_N, TORQUE_N_M

from .contracts import VERSION, Error, index, names

CONTROLS = AXES + ACTIONS
HORIZON = 32
HISTORY = 256
MAX_HOLD = 4


@dataclass(frozen=True)
class PilotGrant:
    vehicle: str
    controls: tuple[str, ...]
    through_tick: int

    def __post_init__(self):
        names([self.vehicle])
        object.__setattr__(self, "controls", names(self.controls))
        if (not self.controls or not set(self.controls) <= set(CONTROLS)
                or type(self.through_tick) is not int or not 1 <= self.through_tick < 10**19):
            raise Error("invalid_pilot_grant")

    def validate_sample(self, values):
        """Use the live queue rules when declaring named pilot actions too."""
        if not isinstance(values, dict) or not values or not values.keys() <= set(self.controls):
            raise Error("control_denied")
        for k, v in values.items():
            if k in AXES:
                if type(v) not in (int, float) or not -1 <= v <= 1 or not math.isfinite(v):
                    raise Error("invalid_axis")
            elif type(v) is not bool:
                raise Error("invalid_action")
        if sum(bool(values.get(k)) for k in ACTIONS) > 1:
            raise Error("conflicting_actions")

    def check(self, cfg):
        from sim.config.object_refs import configured_objects

        docking = cfg.simulator.docking
        if not docking.get("commanded") or docking["probe"]["object_id"] != self.vehicle:
            raise Error("manual_probe_required")
        obj = configured_objects(cfg)[self.vehicle]
        stack = obj.flight_software
        hardware = obj.specs["flight_software_hardware"]
        dt = cfg.simulator.dt_s
        if (stack.module != "sim.flight_software.manual_docking" or stack.class_name != "ManualDockingStack"
                or stack.hardware_profile != "hardware.ideal_wrench.v1"
                or hardware.get("actuator_id", "wrench") != "wrench"
                or hardware.get("max_force_n", 0) < FORCE_N
                or hardware.get("max_torque_n_m", 0) < TORQUE_N_M
                or not 0 < dt <= .1 or stack.task_period_s != dt):
            raise Error("incompatible_manual_stack")
        if "hard_mate" in self.controls and not docking.get("hard_mate"):
            raise Error("hard_mate_unavailable")
        if "arm_capture" in self.controls and not docking.get("latch"):
            raise Error("capture_unavailable")


class Rejected(Error):
    """A negative receipt is distinct from an uncertain transport failure."""

    def __init__(self, command_id, reason):
        super().__init__(reason)
        self.receipt = dict(id=command_id, status="rejected", reason=reason)


class PilotClient(AbstractContextManager):
    """Pilot credentials are separate from any display invitation or owner rights."""

    def __init__(self, exchange):
        self._exchange = exchange
        hello = exchange(dict(op="claim", version=VERSION))
        self._lease = hello.pop("lease")
        self.capabilities = hello
        self._identity = {k: hello[k] for k in ("session", "generation", "vehicle")}

    @classmethod
    def connect(cls, invitation):
        from .transports.local import connection

        return cls(connection(invitation))

    def _call(self, op, **fields):
        if not self._lease:
            raise Error("pilot_closed")
        return self._exchange(dict(self._identity, version=VERSION, lease=self._lease, op=op, **fields))

    def submit(self, command_id: str, controls: dict, *, for_tick: int, ttl_ticks: int = 1):
        try:
            if type(for_tick) is not int:
                raise Error("invalid_index")
            if not isinstance(controls, dict) or any(not isinstance(k, str) for k in controls):
                raise Error("control_denied")
            if any(type(v) is float and not math.isfinite(v) for v in controls.values()):
                raise Error("invalid_axis")
            return self._call("submit", id=command_id, tick=str(for_tick), ttl=ttl_ticks, controls=controls)
        except Error as exc:
            raise Rejected(command_id, str(exc)) from exc

    def receipt(self, command_id: str):
        return self._call("receipt", id=command_id)

    def release(self):
        """Discard held and future commands without giving up the grant."""
        return self._call("neutral")

    def close(self):
        if self._lease:
            try:
                self._call("disconnect")
            except (Error, OSError, EOFError):
                pass  # A revoked or closed owner cannot accept any further input.
            finally:
                self._lease = None

    def __exit__(self, *exc):
        self.close()


class PilotQueue:
    """Only the owner calls take and finish. No solver or socket work under the lock."""

    def __init__(self, grant, identity, tick, last_tick):
        self.grant = grant
        self.identity = dict(session=identity["session"], generation=identity["generation"], vehicle=grant.vehicle)
        self.tick = tick
        self.last = min(grant.through_tick, last_tick)
        self._lock = Lock()
        self._lease = None
        self._high = -1
        self._pending = {}
        self._history = OrderedDict()
        self._active = set()
        self._journal = None
        self.arrival_ns = None
        self.paused = False
        self.ended = False

    def _audit(self, status, **fields):
        if self._journal is not None and len(self._journal) <= HISTORY:
            self._journal.append(dict(status=status, at=str(self.tick), **fields))

    def recording(self, enabled):
        """Switch a bounded disposition journal under the existing queue lock."""
        with self._lock:
            if enabled and (self._journal is not None or self._high >= 0):
                raise Error("record_before_commands")
            self._journal = [] if enabled else None

    def drain(self):
        with self._lock:
            if self._journal is None or len(self._journal) > HISTORY:
                raise Error("command_history_lost")
            rows, self._journal = self._journal, []
            return rows

    def exchange(self, request):
        with self._lock:
            try:
                return deepcopy(self._handle(request))
            except Error as exc:
                if (self._journal is not None and self._lease and request.get("lease") == self._lease
                        and request.get("op") == "submit"):
                    cid = request.get("id")
                    valid = isinstance(cid, str) and len(cid) <= 19 and cid.isascii() and cid.isdigit()
                    self._audit("rejected", id=cid if valid else None, reason=str(exc))
                raise

    def _handle(self, request):
        if request.get("version") != VERSION:
            raise Error("incompatible_version")
        if request == {"op": "claim", "version": VERSION}:
            if self._lease or self.ended or self.tick >= self.last:
                raise Error("pilot_unavailable")
            self._lease = secrets.token_hex(24)
            return dict(self.identity, lease=self._lease, role="pilot", version=VERSION,
                        controls=list(self.grant.controls), tick=str(self.tick), through_tick=str(self.last),
                        horizon=HORIZON, max_hold=MAX_HOLD)
        if not self._lease or request.get("lease") != self._lease:
            raise Error("pilot_denied")
        if any(request.get(k) != v for k, v in self.identity.items()):
            raise Error("stale_or_unauthorized")
        fields = request.keys() - self.identity.keys() - {"op", "version", "lease"}
        op = request.get("op")
        self._expire()
        if op in ("disconnect", "neutral") and not fields:
            self._clear("disconnected" if op == "disconnect" else "released")
            if op == "disconnect":
                self._lease = None
                self.ended = True
            return {"status": "neutral"}
        if op == "receipt" and fields == {"id"}:
            index(request["id"])
            if request["id"] not in self._history:
                raise Error("receipt_unavailable")
            return self._history[request["id"]]
        if op != "submit" or fields != {"id", "tick", "ttl", "controls"}:
            raise Error("invalid_request")
        cid = request["id"]
        seq = index(cid)
        start = index(request["tick"])
        ttl = request["ttl"]
        values = request["controls"]
        if type(ttl) is not int or not 1 <= ttl <= MAX_HOLD:
            raise Error("invalid_duration")
        self.grant.validate_sample(values)
        payload = dict(id=cid, tick=str(start), ttl=ttl, controls=dict(values))
        if cid in self._history:
            previous = self._history[cid]
            if previous["input"] != payload:
                raise Error("duplicate_conflict")
            return previous
        if seq <= self._high:
            raise Error("old_command")
        if self.ended or self.paused:
            raise Error("pilot_inactive")
        if start <= self.tick:
            raise Error("late_input")
        end = start + ttl - 1
        if end > self.last:
            raise Error("grant_expired")
        if end > self.tick + HORIZON:
            raise Error("too_far_ahead")
        if any(t in self._pending for t in range(start, end + 1)):
            raise Error("tick_reserved")
        self._high = seq
        record = dict(input=payload, accepted_at=str(self.tick), status="accepted", releases=[])
        self._history[cid] = record
        self._audit("accepted", id=cid, input=payload)
        if len(self._history) > HISTORY:
            oldest = next(k for k in self._history if k not in self._active and
                          self._history[k]["status"] not in ("accepted", "dispatched"))
            del self._history[oldest]
        expires = monotonic() + .5
        arrival = monotonic_ns()
        for tick in range(start, end + 1):
            self._pending[tick] = (cid, expires, arrival)
        return record

    def _expire(self):
        """Retire a hold once, including every future slot sharing its deadline."""
        if not self._pending:
            return
        now = monotonic()
        expired = {}
        for tick, (cid, deadline, _) in tuple(self._pending.items()):
            if now >= deadline:
                del self._pending[tick]
                expired[cid] = None
        for cid in expired:
            self._audit("expired", id=cid)
            self._history[cid]["status"] = "expired"

    def _clear(self, reason):
        for cid in dict.fromkeys(entry[0] for entry in self._pending.values()):
            self._audit(reason, id=cid)
            self._history[cid]["status"] = reason
        self._pending.clear()

    def pause(self, paused):
        with self._lock:
            self.paused = paused
            if paused:
                self._expire()
                self._clear("paused")

    def stop(self, reason):
        with self._lock:
            self.ended = True
            if reason != "completed":
                self._lease = None
            self._expire()
            self._clear(reason)
            for cid in self._active:
                self._history[cid]["status"] = reason
            self._active.clear()

    def take(self, tick):
        with self._lock:
            self.tick = tick
            self._expire()
            entry = self._pending.pop(tick, None)
            if entry is None:
                return None
            cid, _, self.arrival_ns = entry
            row = self._history[cid]
            self._audit("dispatched", id=cid)
            row["status"] = "dispatched"
            self._active.add(cid)
            return dict(deepcopy(row["input"]), accepted_at=row["accepted_at"])

    def finish(self, cid, release):
        with self._lock:
            self._active.discard(cid)
            row = self._history[cid]
            row["releases"].append(deepcopy(release))
            self._audit("released_to_stack", id=cid)
            if row["status"] == "dispatched" and not any(k == cid for k, _, _ in self._pending.values()):
                row["status"] = "released_to_stack"
