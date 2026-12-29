"""Owner-only dispatch, realized interval evidence and instructor port observations."""

from __future__ import annotations

from collections import deque
from time import monotonic_ns

from sim.flight_software.contracts import (
    ControlAxisSample,
    InputEvent,
    InputKind,
    PacketId,
    PilotInputPayload,
    Quality,
)
from sim.flight_software.manual_docking import ACTIONS, AXES, PROFILE
from sim.resource_limits import _planned_step_count

from .contracts import Error
from .pilot import PilotClient, PilotGrant, PilotQueue


class Flight:
    def __init__(self, host, grant):
        if not isinstance(grant, PilotGrant):
            raise Error("invalid_pilot_grant")
        self.session = host.session
        cfg = self.session.config.scenario
        grant.check(cfg)
        self.vehicle = grant.vehicle
        self.endpoint = None
        sample = host._stream.latest
        final = _planned_step_count(cfg.simulator.duration_s, cfg.simulator.dt_s)
        self._final = final
        self._identity = host._stream.identity
        self.transfers = deque(maxlen=256)
        self.queue = PilotQueue(grant, self._identity, sample.tick, final)
        self._boot = str(self.session.generation)
        self._packet = None
        self.timing = None
        self.frame = dict(tick=str(sample.tick), observation=self.session.docking_observation(),
                          input=None, release=None, applied=None)
        self.session.add_fsw_input_publisher(self.vehicle, self._publish)

    def transfer(self, grant, tick, paused):
        if (not isinstance(grant, PilotGrant) or grant.vehicle != self.vehicle
                or grant.through_tick <= tick or tick != self.queue.tick):
            raise Error("invalid_pilot_grant")
        grant.check(self.session.config.scenario)
        replacement = PilotQueue(grant, self._identity, tick, self._final)
        replacement.pause(paused)
        old = self.queue
        self.close("transferred")
        self.queue = replacement
        receipt = dict(after_tick=str(tick), vehicle=self.vehicle, generation=self._boot,
                       previous_controls=old.grant.controls, controls=grant.controls,
                       through_tick=str(replacement.last))
        self.transfers.append(receipt.copy())
        return receipt

    def local(self):
        return PilotClient(self.queue.exchange)

    def listen(self, *, directory=None):
        from .transports.local import Endpoint

        if self.endpoint is not None:
            raise Error("already_listening")
        if self.queue.ended:
            raise Error("pilot_unavailable")
        self.endpoint = Endpoint(self.queue.exchange, directory=directory)
        return self.endpoint.invitation

    def close(self, reason):
        self.queue.stop(reason)
        if self.endpoint:
            self.endpoint.close()
            self.endpoint = None

    def prepare(self, sample):
        self._tick = sample.tick + 1
        self._time_ns = round(sample.time_s * 1e9)
        self._packet = self.queue.take(self._tick)
        self._sent = False
        self.timing = (dict(received_ns=self.queue.arrival_ns, eligible_ns=monotonic_ns())
                       if self._packet else None)
        if self._packet:
            self.session.request_fsw_input_publisher_poll(self.vehicle)

    def _publish(self, now):
        # The scheduler can also call us at the *end* of this interval.
        if not self._packet or self._sent or now.ticks * now.tick_period_ns != self._time_ns:
            return ()
        self._sent = True
        self.timing["published_ns"] = monotonic_ns()
        values = self._packet["controls"]
        payload = PilotInputPayload(
            PROFILE, tuple(ControlAxisSample(k, float(values[k])) for k in AXES if k in values),
            tuple(k for k in ACTIONS if values.get(k)),
        )
        return (InputEvent(PacketId("ril/pilot", self._boot, self._tick), InputKind.PILOT_INPUT,
                           now, now, Quality(), payload),)

    def record(self, snapshot):
        observed = monotonic_ns()
        release = None
        if self._packet:
            published = self.session.flight_software_observations(self.vehicle)["telemetry"]
            output = next((r for r in published if r["topic"] == PROFILE), None)
            if not self._sent or output is None:
                raise Error("pilot_release_missing")
            tag = output["generated_at"]
            if tag["ticks"] * tag["tick_period_ns"] != self._time_ns:
                raise Error("pilot_release_mismatch")
            release = dict(tick=str(self._tick), onboard_ns=str(self._time_ns),
                           output={field["name"]: field["value"] for field in output["fields"]})
            self.queue.finish(self._packet["id"], release)
            self.timing["observed_ns"] = observed
        self.frame = dict(
            tick=str(snapshot.step_index), input=self._packet, release=release,
            applied=dict(accel_eci_km_s2=snapshot.applied_thrust[self.vehicle].tolist(),
                         torque_body_n_m=snapshot.applied_torque[self.vehicle].tolist()),
            observation=self.session.docking_observation(),
        )
        self._packet = None
