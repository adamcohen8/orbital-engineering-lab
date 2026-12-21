"""Simulated own-state delivery. No analyst measurements enter the flight software."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from sim.flight_software import (
    ClockScale,
    ClockTag,
    FrameId,
    GnssOwnStateMeasurement,
    InputEvent,
    InputKind,
    MeasurementEvent,
    PacketId,
    Quality,
)
from sim.flight_software.delivery import InputDeliveryQueue
from sim.gnc.navigation_v2 import NavigationInitializationMode, OrbitNavigator
from sim.pro_tracking_od.continuous import validate_problem


def _clock(t):
    return ClockTag("mapping/onboard", int(t), 1_000_000_000, ClockScale.ONBOARD)


@dataclass(frozen=True)
class Belief:
    state: tuple[float, ...] | None
    acquisition_s: int | None
    delivery_s: int | None
    estimate_s: int | None
    decision_s: int
    status: str
    reference: str


class Onboard:
    """Deterministic GNSS observations from a candidate's own trajectory, before its tick action."""

    def __init__(self, config, problem):
        self.config = config
        self.queue = InputDeliveryQueue()
        self.frame = FrameId("OEL/ECI/J2000", "frames-v1")
        self.stack = OrbitNavigator(
            initialization=NavigationInitializationMode.COLD,
            body_frame=FrameId("OEL/BODY/mapping", "frames-v1"),
            inertial_frame=self.frame,
            relative_frame=FrameId("OEL/RIC/mapping", "frames-v1"),
        )
        scenario = deepcopy(problem)
        env = scenario["scenario"]["simulator"]["environment"]
        if config["internal_density_factor"] != 1:
            if "density_kg_m3" not in env:
                raise ValueError("Internal density assumption requires an explicit density")
            env["density_kg_m3"] *= config["internal_density_factor"]
        self.dynamics = validate_problem(scenario)[2]

    def acquire(self, state, t):
        c = self.config
        if t % c["cadence_s"] or t in c["drop_s"]:
            return
        values = (np.asarray(state) + c["bias_km_km_s"]) * 1000.0
        payload = GnssOwnStateMeasurement(tuple(values[:3]), tuple(values[3:]))
        measurement = MeasurementEvent("gnss", payload.schema, _clock(t), self.frame, payload)
        self.queue.enqueue(
            InputEvent(
                PacketId("gnss", "forecast", int(t)),
                InputKind.MEASUREMENT,
                _clock(t),
                _clock(t + c["latency_s"]),
                Quality(),
                measurement,
            )
        )

    def estimate(self, t):
        c = self.config
        self.stack.ingest(self.queue.deliver_due(int(t) * 1_000_000_000))
        solution = self.stack.control_solution(_clock(t))
        if not solution.own_state_valid or solution.own_state_epoch is None:
            return Belief(None, None, None, None, t, "unavailable", c["reference"])
        at = solution.own_state_epoch.ticks
        delivered = at + c["latency_s"]
        if t - at > c["max_age_s"]:
            return Belief(None, at, delivered, None, t, "stale", c["reference"])
        state = np.asarray((*solution.position_eci_m, *solution.velocity_eci_m_s)) / 1000.0
        epoch = at
        if at < t and c["estimator"] == "onp_prediction":
            state = self.dynamics.propagate_mean(state, at, t - at)
            epoch = t
            status = "propagated"
        else:
            status = "updated" if at == t else "held"
        return Belief(tuple(state.tolist()), at, delivered, epoch, t, status, c["reference"])
