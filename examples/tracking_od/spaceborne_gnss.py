"""Deterministic geometry control for GPS and Galileo. No external data required."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from sim.data_io.contracts import Trajectory
from sim.data_io.rinex import parse_rinex
from sim.data_io.time import parse_time
from sim.dynamics.orbit.accelerations import OrbitContext
from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.propagator import OrbitPropagator
from sim.estimation.augmented_dynamics import AugmentedONPDynamics
from sim.estimation.gnss_measurements import SignalPair, observations
from sim.estimation.gnss_od import recover
from sim.estimation.gnss_products import OMEGA, C, Precise

PAIRS = {
    "G": SignalPair(("C1W", "C2W"), ("L1C", "L2W"), 1.0, 0.01),
    "E": SignalPair(("C1C", "C5Q"), ("L1C", "L5Q"), 1.0, 0.01),
}


def rotation(t):
    # Simple aligned axes at the initial epoch for this geometry control only.
    c, s = np.cos(OMEGA * t), np.sin(OMEGA * t)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def fixture(systems=("G", "E"), *, clock_step=False, loss=False):
    orbit = AugmentedONPDynamics(
        propagator=OrbitPropagator(numeric_backend="python"),
        context=OrbitContext(EARTH_MU_KM3_S2, 100.0),
        environment={},
        parameters=(),
        step_s=10.0,
    )
    pairs = {k: PAIRS[k] for k in systems}
    lines = ["     3.04           OBSERVATION DATA    M".ljust(60) + "RINEX VERSION / TYPE"]
    trajectories = []
    for system, pair in pairs.items():
        lines.append((system + "    4 " + " ".join(pair.code + pair.phase)).ljust(60) + "SYS / # / OBS TYPES")
        # Fixed transmitters isolate observation signs and geometry from orbit interpolation.
        for i, xyz in enumerate([[1, 0, 0], [1, 2, 0], [1, -1, 1], [1, 0, -2], [1, 1, 2]], 1):
            position = np.array(xyz) * (26560 if system == "G" else 29600) / np.linalg.norm(xyz)
            trajectories.append(
                Trajectory(
                    f"{system}{i:02}",
                    "EARTH",
                    "ITRF",
                    parse_time("2020-01-05T00:00:00", "GPS"),
                    np.arange(15) * 60.0,
                    np.tile(np.r_[position, 0.0, 0.0, 0.0], (15, 1)),
                    metadata=dict(
                        sp3_time_system="GPS",
                        sp3_header=" " * 46 + "SYNTH",
                        sp3_flags=[""] * 15,
                        sp3_clock_records=[dict(clock_microseconds=2.0) for _ in range(15)],
                    ),
                )
            )
    lines += [" " * 48 + "GPS" + " " * 9 + "TIME OF FIRST OBS", " " * 60 + "END OF HEADER"]
    truth = []
    state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.6])
    for i in range(15):
        t = 10 * i
        if t:
            state = orbit.propagate_mean(state, t - 10.0, 10.0)
        truth.append(state.copy())
        rx = rotation(t) @ state[:3] * 1000
        clock = 120.0 + 0.05 * t + (C * 0.001 if clock_step and i >= 10 else 0.0)
        lines.append(f"> 2020 01 05 00 {5 + t // 60:02} {t % 60:02}.0000000  0{len(trajectories):3}")
        for tr in trajectories:
            sv = tr.object_id
            tx = tr.states[0, :3] * 1000
            # Independent first-order Sagnac and dispersive delay control.
            sagnac = OMEGA / C * (tx[0] * rx[1] - tx[1] * rx[0])
            base = np.linalg.norm(tx - rx) + sagnac + clock - 2.0e-6 * C + (12.0 if sv[0] == "E" else 0.0)
            f, _ = pairs[sv[0]].weights(sv[0])
            iono = 4.0 * (f[0] / f) ** 2
            codes = base + iono
            cycles = (base - iono) * f / C + [100.0 + (20 if loss and sv == "G01" and i >= 8 else 0), 200.0]
            fields = [f"{v:14.3f}  " for v in [*codes, *cycles]]
            if loss and sv == "G01" and i == 8:
                fields[2] = fields[2][:14] + "1 "
            lines.append(sv + "".join(fields))
    document = parse_rinex("\n".join(lines) + "\n")
    rows = observations(document, pairs, receipt="synthetic-rinex", source_corrections=[], receiver_clock_applied=True)
    precise = Precise(
        trajectories, receipt="fixed-geometry", realization="SYNTH", relativity_in_clock=True, orbit_step_s=60.0
    )
    return rows, precise, orbit, np.array(truth)


if __name__ == "__main__":
    rows, precise, orbit, _ = fixture()
    result = recover(rows, precise, orbit, rotation, fit_count=13, mode="phase", systems=("G", "E"))
    dest = Path(sys.argv[1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
