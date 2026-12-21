"""Generate synthetic civilian mapping observations. Keep the optional truth file separate."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq

from sim.dynamics.orbit.frames import eci_to_ecef_rotation
from sim.estimation.tracking_events import SCHEMA, CommandSchedule
from sim.orbint.delivery import delivery_packet
from sim.orbital_calculator.core import rv_to_robust_elements
from sim.pro_tracking_od.continuous import validate_problem

CASES = (
    "altitude",
    "period",
    "ground_track",
    "precise_track",
    "fixed_schedule",
    "passive_drift",
    "unexpected",
    "sparse",
    "equivalent",
    "quiet",
    "navigation_fault",
)


def generate(case, seed=170):
    if case not in CASES:
        raise ValueError("Unknown mapping exercise")
    template = runpy.run_path(str(Path(__file__).with_name("long_history.py")))["generate"]
    p, _, key = template("passive", seed=seed)
    model = validate_problem(p)[2]
    x = np.asarray(key["initial_state"])
    nodes = []
    rows = []
    rng = np.random.default_rng(seed)
    for t in range(0, 32401, 30):
        if t:
            last = x
            x = model.propagate_mean(last, t - 30, 30)
            if last[2] < 0 <= x[2]:
                # Independent evaluator: interpolate dense truth, never the analyst's trajectory.
                arc = CubicHermiteSpline([t - 30, t], [last[:3], x[:3]], [last[3:], x[3:]])
                at = brentq(lambda time, arc=arc: arc(time)[2], t - 30, t)
                east, north, _ = eci_to_ecef_rotation(at, p["epoch_jd_utc"]) @ arc(at)
                nodes.append(dict(time_s=at, longitude_deg=float(np.rad2deg(np.arctan2(north, east)))))
        if t and t % 6000 == 0:
            elements = rv_to_robust_elements(*x)
            if case == "navigation_fault" and t > 19200:
                # A low radial position bias affects only the simulated controller.
                believed = x.copy()
                believed[:3] -= 2.0 * x[:3] / np.linalg.norm(x[:3])
                request = 0.3 * (407.22 - rv_to_robust_elements(*believed).perigee_altitude_km)
            elif case in ("altitude", "navigation_fault"):
                request = 0.3 * (407.22 - elements.perigee_altitude_km)
            elif case in ("period", "equivalent"):
                request = 0.75 * (5571.48 - elements.period_s)
            elif case in ("ground_track", "precise_track"):
                target = nodes[0]["longitude_deg"] - 0.0003 - (len(nodes) - 1) * 360 * 43 / 665
                request = 45 * ((nodes[-1]["longitude_deg"] - target + 180) % 360 - 180)
            elif case == "quiet" or (case == "passive_drift" and t > 18000):
                request = 0
            elif case == "unexpected" and t > 18000:
                request = 0.09
            else:
                request = 0.024
            magnitude = np.clip(np.rint(request / 0.002), 0, 60) * 0.002
            if magnitude:
                delta = (x[3:] * magnitude / (1000 * np.linalg.norm(x[3:]))).tolist()
                command = dict(id=f"map-{t}", time_s=t, delta_v_eci_km_s=delta)
                CommandSchedule(dict(schema=SCHEMA, commands=[command]), ()).jump(x, t, 1)
                key["commands"].append(command)
        if t % 600 == 0:
            row = p["measurements"][t // 600]
            if case == "precise_track":
                row["covariance"] = (np.asarray(row["covariance"]) / 400).tolist()
            row["vector"] = (x + rng.normal(size=6) * np.sqrt(np.diag(row["covariance"]))).tolist()
            if case != "sparse" or t not in (4200, 10200, 16200):
                rows.append(row)
    p.update(measurements=rows, fit_through_s=t, closed_through_s=t)
    validate_problem(p)
    arrivals = {r["measurement_id"]: r["time_s"] for r in rows}
    packet = delivery_packet(p, available_s=arrivals, model_available_s=0, independent_epochs=True)
    return packet, dict(key, case=case, nodes=nodes, archive_sha256=packet["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--seed", type=int, default=170)
    parser.add_argument("--key", type=Path)
    args = parser.parse_args()
    archive, truth = generate(args.case, args.seed)
    for path, value in ((args.archive, archive), (args.key, truth)):
        if path:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(value, stream, indent=2, allow_nan=False)
