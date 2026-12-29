"""Owner-side capture before client coalescing. No command or renderer endpoint."""

from __future__ import annotations

import hashlib
import math
from contextlib import AbstractContextManager
from dataclasses import asdict
from time import monotonic_ns
from uuid import uuid4

from .archive import MAX_BYTES, SCHEMA, Blocks, pack
from .contracts import Error, names
from .views import PROFILE, ViewGrant

DOCKING = ("pose", "velocity", "docking")


def _assets(assets):
    if not isinstance(assets, dict):
        raise Error("invalid_assets")
    names(tuple(assets))
    for value in assets.values():
        if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise Error("invalid_assets")
    return dict(assets)


class Recorder(AbstractContextManager):
    """One run generation. Explicitly finish on the owner after its final step."""

    def __init__(self, host, destination, grant, *, reproduce=False, assets=None, max_bytes=MAX_BYTES):
        host._check_open()
        stream = host._stream
        if (not isinstance(grant, ViewGrant) or type(reproduce) is not bool or stream.latest.tick != 0
                or stream.latest.status != "running" or len(host._recorders) >= 4):
            raise Error("recording_start")
        self._host = host
        self._journal = None
        self._changes = []
        self._reader = host.local_client(grant)
        self._pending = []
        self._inputs = hashlib.sha256()
        self._pilot_ticks = []
        self._count = self._lost = 0
        self._last_event = None
        self._start = monotonic_ns()
        self._closed = False
        self.status = "recording"
        self.pin = None
        cfg = host.session.config
        identity = stream.identity
        privileged = grant.role in ("recorder", "instructor")
        self._header = dict(
            schema=SCHEMA, view_schema=PROFILE, mode="reproducible" if reproduce else "presentation",
            run_id=uuid4().hex, generation=identity["generation"], engine=identity["engine"],
            scenario=cfg.scenario_name if privileged else None,
            config_sha256=identity["config_sha256"] if privileged else None,
            seed=identity["seed"] if privileged else None, assets=_assets({} if assets is None else assets),
            origin="earth_center", frame=identity["frame"], attitude=identity["attitude"],
            clock=dict(basis=identity["time_basis"], dt_s=identity["dt_s"], owner="fixed_step"),
            precision="binary64_round_trip", role=grant.role, minimum_ticks=grant.minimum_ticks,
            catalog=self._reader.capabilities["catalog"], channels=grant.channels,
        )
        if reproduce:
            from .reproduction import check_profile, source_identity

            if (grant.role != "recorder" or grant.minimum_ticks != 1 or grant.channels != DOCKING
                    or set(grant.objects) != set(stream.catalog) or host._flight is None
                    or host._generation != 1 or host._paused):
                raise Error("docking_recorder_required")
            if host.session.history_mode != "full":
                raise Error("full_history_required")
            check_profile(cfg)
            self._header.update(source_sha256=source_identity(), pilot=asdict(host._flight.queue.grant),
                                external_input="ril/pilot", sensors="review/fsw_input_events")
            host._flight.queue.recording(True)
            self._journal = host._flight.queue
        try:
            self._blocks = Blocks(destination, max_bytes)
            host._recorders.append(self)
            self._sample(self._reader.subscribe(objects=grant.objects, channels=grant.channels))
            if self.status != "recording":
                raise Error(self.status)
        except BaseException:
            self.close()
            raise

    def _stop(self, reason):
        if self.status == "recording":
            self.status = reason

    def _clock(self, event, **fields):
        if len(self._changes) >= 128:
            self._stop("clock_history_lost")
        elif self.status == "recording":
            self._changes.append(dict(event=event, after_tick=self._host._stream.latest.tick,
                                      elapsed_ns=str(monotonic_ns() - self._start), **fields))

    def speed(self, factor):
        """Log an external pacer's rate change. Does not change the clock."""
        if type(factor) not in (float, int) or not 0 < factor <= 1e6 or not math.isfinite(factor):
            raise Error("invalid_speed")
        self._clock("speed", factor=factor)

    def _transfer(self, receipt):
        if self._journal is None or self.status != "recording":
            return
        try:
            self._pending.extend(self._journal.drain())
            self._journal.recording(False)
            self._pending.append(dict(status="transferred", **receipt))
            if len(self._pending) > 256:
                raise Error("command_history_lost")
            self._journal = self._host._flight.queue
            self._journal.recording(True)
        except Exception:
            self._stop("command_history_lost")

    def _sample(self, row=None):
        if self.status != "recording":
            return
        try:
            if row is None:
                row = self._reader.poll()
            if row is None:
                return
            for name in ("session", "generation", "profile", "age_s"):
                row.pop(name)
            row["clock_changes"], self._changes = self._changes, []
            if row["events"]:
                self._last_event = row["events"][-1]
            row["last_event"] = self._last_event
            if self._journal:
                frame = self._host._flight.frame
                if row["tick"] != frame["tick"] or row["skipped"]:
                    raise Error("recording_input_gap")
                row["flight"] = frame
                row["commands"], self._pending = self._pending + self._journal.drain(), []
                if frame["input"] is not None:
                    self._pilot_ticks.append(int(row["tick"]))
                    self._inputs.update(pack([int(row["tick"]), frame["input"]]))
            self._blocks.append(row)
            self._count += 1
            self._lost += row["skipped"]
        except Error as exc:
            self._stop(str(exc))
        except Exception:
            self._stop("recording_error")

    def finish(self):
        """Commit the index last. Full capture finalizes the owner's normal review."""
        if self.pin:
            return self.pin
        if self.status != "recording":
            raise Error(self.status)
        self._host._check_open()
        last = self._host._stream.latest
        if last.status != "completed":
            raise Error("incomplete_recording")
        terminal = dict(status=last.status, rows=self._count, tick=last.tick, omitted_ticks=self._lost,
                        events=last.cursor if "docking" in self._header["channels"] else 0)
        try:
            if self._journal:
                from .reproduction import completed

                terminal.update(completed(self._host, self._count))
                if terminal["pilot_ticks"] != self._pilot_ticks:
                    raise Error("recording_input_gap")
                terminal.update(input_sha256=self._inputs.hexdigest(), phase=last.phase)
            self.pin = self._blocks.seal(self._header, terminal)
            self.status = "completed"
            return self.pin
        except Exception:
            self._stop("recording_finalize_failed")
            raise
        finally:
            self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop("incomplete_recording")
        if self in self._host._recorders:
            self._host._recorders.remove(self)
        if self._journal:
            self._journal.recording(False)
        self._reader.close()
        if hasattr(self, "_blocks"):
            self._blocks.close()

    def __exit__(self, *exc):
        self.close()
