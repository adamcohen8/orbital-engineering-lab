"""Owner-thread bridge from a trusted OEL session to independent observers."""

from __future__ import annotations

import math
from contextlib import AbstractContextManager
from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

from .client import Client
from .contracts import MAX_EVENTS, Error, Grant
from .stream import Sample, Stream, pose
from .telemetry import Telemetry
from .views import MAX_VIEWS, ViewGrant, revisions

if TYPE_CHECKING:
    from pathlib import Path

    from sim.api import SimulationConfig, SimulationSession, SimulationSnapshot

    from .camera_input import CameraInput


def engine_version() -> str:
    from sim.project_version import installed_project_version, source_project_version

    return source_project_version() or installed_project_version() or "unknown"


def _check_history_samples(samples):
    if samples is not None and (type(samples) is not int or samples < 2):
        raise ValueError("history_samples must be an integer of at least two")


def _check(session, limit):
    if type(limit) is not int or not 1 <= limit <= MAX_EVENTS:
        raise Error("invalid_event_limit")
    cfg = session.config.scenario
    if session.sealed or cfg.monte_carlo.enabled or cfg.analysis.enabled:
        raise Error("trusted_single_run_required")
    if cfg.simulator.central_body != "earth":
        raise Error("unsupported_frame")
    orbit = (cfg.simulator.dynamics or {}).get("orbit") or {}
    if str(orbit.get("model", "")).strip().lower() == "cr3bp":
        from sim.config.object_refs import iter_object_sections
        from sim.single_run import _effective_propagation_method

        # RIL 1.0 advertises a single ECI frame for the whole session.
        # OGP uses canonical ECI history even for native TEME products.
        satellites = iter_object_sections(cfg, enabled_only=True, kind="satellite")
        if any(_effective_propagation_method(cfg, obj) == "special" for _, obj in satellites):
            raise Error("unsupported_frame")


class Publisher(AbstractContextManager):
    """Observe an existing session. Its original owner still advances and closes it."""

    def __init__(self, session: SimulationSession, *, event_limit: int = 64, telemetry=()):
        _check(session, event_limit)
        self.session = session
        self._limit = event_limit
        self._id = uuid4().hex
        self._flight = None
        self._paused = False
        self._endpoints = {}
        self._recorders = []
        self._channels = tuple(telemetry)
        self._closed = False
        self._start(session.current_snapshot())

    def _start(self, snapshot):
        from sim.config.object_refs import configured_objects
        from sim.receipts.scenario import effective_identity_digest

        cfg = self.session.config.scenario
        self._camera_inputs = {}
        self._generation = self.session.generation
        identity = dict(session=self._id, generation=str(self._generation),
                        engine=engine_version(), config_sha256=effective_identity_digest(cfg),
                        seed=str(cfg.metadata.get("seed", 123)), dt_s=float(cfg.simulator.dt_s),
                        frame="ECI", time_basis="simulation_seconds", attitude="passive_bn_wxyz")
        objects = configured_objects(cfg)
        catalog = {k: str(obj.kind) for k, obj in objects.items()}
        docking = cfg.simulator.docking
        pair = {docking[role]["object_id"] for role in ("probe", "receiver")} if docking else set()
        self._telemetry = Telemetry(self.session, self._channels, objects)
        self._stream = Stream(identity, catalog, pair, self._limit, self._channels)
        self._emit(snapshot)

    def _emit(self, snapshot):
        stream = self._stream
        previous = stream.latest
        tick = snapshot.step_index
        if previous and tick != previous.tick + 1:
            raise Error("missed_owner_tick")
        if not math.isfinite(snapshot.time_s):
            raise Error("invalid_time")
        cursor, events, phase = 0, (), None
        if stream.pair:
            if previous is None:
                cursor, _ = self.session.docking_events_since(0, limit=1)
                phase = self.session.docking_phase
            else:
                cursor, rows = self.session.docking_events_since(previous.cursor, limit=self._limit)
                if cursor - previous.cursor > self._limit:
                    _, rows = self.session.docking_events_since(cursor - self._limit, limit=self._limit)
                events = (previous.events + tuple((*row, tick) for row in rows))[-self._limit:]
                phase = self.session.docking_phase
        poses = {}
        for key in stream.catalog:
            if key not in snapshot.truth:
                continue
            state = snapshot.truth[key]
            # The owner reserves an all-NaN truth row until deployment.
            # Confirm inactivity before omitting it from the live pose set.
            if len(state) == 14 and math.isnan(state[0]) and all(map(math.isnan, state)):
                engine = getattr(self.session, "_engine", None)
                agent = engine.agents.get(key) if engine is not None else None
                if (agent is not None and not agent.active and agent.kind == "satellite"
                        and agent.deploy_source in {"rocket_deployment", "rocket_insertion"}):
                    continue
            poses[key] = pose(state)
        fields = self._telemetry.capture(snapshot, poses, stream.pair, previous)
        changes = revisions(previous, fields, poses, stream.catalog, tick)
        stream.replace(Sample(tick, snapshot.time_s, "completed" if self.session.done else "running",
                              monotonic(), poses, cursor, events, phase, fields, changes))

        for recorder in self._recorders:
            recorder._sample()

    def _end_recordings(self):
        # Closing removes the recorder from the host and joins its block writer.
        for recorder in tuple(self._recorders):
            recorder.close()

    def _check_open(self):
        if self._closed:
            raise Error("publisher_closed")
        if self.session.generation != self._generation:
            self.close()
            raise Error("stale_generation")

    def capture(self) -> None:
        """Call once immediately after each successful external owner step."""
        self._check_open()
        if self._stream.latest.status != "running":
            raise Error("run_ended")
        try:
            self._emit(self.session.current_snapshot())
        except BaseException:
            self._terminal("failed")
            raise

    def _terminal(self, status):
        self._end_recordings()
        latest = self._stream.latest
        if latest and latest.status == "running":
            self._stream.replace(replace(latest, status=status))

    def navigation_link(self, object_id: str, available: bool):
        """Affect delivery from the next sample, never a sensor or controller."""
        self._check_open()
        self._telemetry.link(object_id, available)

    def local_client(self, grant: Grant | ViewGrant) -> Client:
        self._check_open()
        return Client(self._stream.reader(grant, "embedded"))

    def listen(self, grant: Grant | ViewGrant, *, directory: str | None = None) -> str:
        """Explicitly open one private local endpoint. The invitation is a secret."""
        from .transports.local import TRANSPORT, Endpoint

        self._check_open()
        if len(self._endpoints) >= MAX_VIEWS:
            raise Error("view_limit")
        endpoint = Endpoint(self._stream.reader(grant, TRANSPORT), directory=directory)
        self._endpoints[endpoint.invitation] = endpoint
        return endpoint.invitation

    def stop_listening(self, invitation=None):
        """Revoke one attachment or all of them, leaving other subscriptions intact."""
        if invitation is None:
            while self._endpoints:
                self._endpoints.popitem()[1].close()
        elif invitation in self._endpoints:
            self._endpoints.pop(invitation).close()
        else:
            raise Error("unknown_invitation")

    def close(self):
        self._end_recordings()
        self._closed = True
        self._stream.replace(None)
        self.stop_listening()

    def __exit__(self, *exc):
        self.close()


class Runtime(Publisher):
    """Fixed-step local session owner. Use a context manager for deterministic cleanup."""

    @classmethod
    def open(cls, config: SimulationConfig, *, seed: int | None = None,
             event_limit: int = 64, telemetry=(), history_samples: int | None = None) -> Runtime:
        """Use full history unless a step-only live window is requested."""
        from sim.api import SimulationSession

        _check_history_samples(history_samples)
        if history_samples is None:
            session = SimulationSession.from_config(config)
        else:
            session = SimulationSession.from_config(config, history_mode="live", max_history_samples=history_samples)
        _check(session, event_limit)
        try:
            session.reset(seed=seed)
            return cls(session, event_limit=event_limit, telemetry=telemetry)
        except BaseException:
            session.close()
            raise

    @property
    def done(self) -> bool:
        return self._closed or self._stream.latest.status != "running"

    def camera_input(
        self, object_id: str, name: str, *, width: int, height: int,
        latency_ticks: int = 1, record_to: Path | None = None,
    ) -> CameraInput:
        """Bind a local camera to one opted-in satellite for this generation."""
        from .camera_input import CameraInput

        self._check_open()
        if self.done:
            raise Error("run_ended")
        return CameraInput(self, object_id, name, width=width, height=height,
                           latency_ticks=latency_ticks, record_to=record_to)

    def enable_pilot(self, grant):
        """Offer exactly one manual probe writer in this generation."""
        from .flight import Flight

        self._check_open()
        if self.done or self._flight is not None:
            raise Error("pilot_unavailable")
        self._flight = Flight(self, grant)
        self._flight.queue.pause(self._paused)
        return self._flight

    def transfer_pilot(self, grant):
        """Owner-only handoff after a completed tick. Revoke the old lease and invitation."""
        self._check_open()
        if self.done or self._flight is None:
            raise Error("pilot_unavailable")
        receipt = self._flight.transfer(grant, self._stream.latest.tick, self._paused)
        for recorder in self._recorders:
            recorder._transfer(receipt)
        return receipt

    def pause(self, paused=True):
        self._check_open()
        if type(paused) is not bool:
            raise Error("invalid_pause")
        if paused != self._paused:
            for recorder in self._recorders:
                recorder._clock("pause" if paused else "resume")
        self._paused = paused
        if self._flight:
            self._flight.queue.pause(paused)

    def _stop_pilot(self, reason):
        if self._flight:
            self._flight.close(reason)
            self._flight = None

    def step(self) -> SimulationSnapshot:
        self._check_open()
        if self.done:
            raise Error("run_ended")
        if self._paused:
            raise Error("paused")
        try:
            if self._flight:
                self._flight.prepare(self._stream.latest)
            snapshot = self.session.step()
            if self._flight:
                self._flight.record(snapshot)
                if self.session.done:
                    self._flight.queue.stop("completed")
            self._emit(snapshot)
            return snapshot
        except BaseException:
            self._terminal("failed")
            self._stop_pilot("failed")
            self.session.close()
            raise

    def reset(self, *, seed: int | None = None) -> None:
        self._check_open()
        self._end_recordings()
        self._stop_pilot("reset")
        self._paused = False
        self._stream.replace(None)
        self.stop_listening()
        try:
            self._start(self.session.reset(seed=seed))
        except BaseException:
            self.close()
            raise

    def cancel(self):
        """Leave the last valid tick readable until the owner closes or resets."""
        self._check_open()
        if not self.done:
            self._stop_pilot("cancelled")
            self._terminal("cancelled")
            self.session.close()

    def close(self):
        try:
            self._stop_pilot("closed")
            super().close()
        finally:
            self.session.close()
