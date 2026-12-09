"""Offline design of a Mars departure orbit using scalar orbital conditions at cutoff."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from sim.config.scenario.primitives import _parse_float, _parse_int
from sim.dynamics.planetary.resources import publish_json, read_json
from sim.pro_features import FEATURE_TRAJECTORY_OPTIMIZATION, require_pro_feature
from sim.rocket.mars_ascent import MARS, MarsAscentProblem, _fields, _positive


def orbit_conditions(state):
    r, v = np.reshape(state, (2, 3))
    radius = np.linalg.norm(r)
    h = np.cross(r, v)
    eccentricity = np.linalg.norm(np.cross(v, h) / MARS.mu_km3_s2 - r / radius)
    periapsis = np.dot(h, h) / (MARS.mu_km3_s2 * (1 + eccentricity))
    return np.array([periapsis, np.dot(r, v) / radius])


def fit_insertion(path, output):
    require_pro_feature(FEATURE_TRAJECTORY_OPTIMIZATION)
    _, data = read_json(path)
    _fields(
        data,
        "schema ascent_path elevation_variables periapsis_radius_km radial_speed_km_s "
        "radius_tolerance_km speed_tolerance_km_s max_evaluations",
        "orbit design",
    )
    if data.get("schema") != "oel.mars_insertion_design.v1":
        raise ValueError("Expected oel.mars_insertion_design.v1")
    problem = MarsAscentProblem(Path(path).parent / data["ascent_path"])
    if problem.target is None:
        raise ValueError("Orbit design requires an explicit cutoff energy")
    target = np.array(
        [_positive(data["periapsis_radius_km"], "periapsis"), _parse_float(data["radial_speed_km_s"], "radial speed")]
    )
    tolerance = np.array(
        [
            _positive(data["radius_tolerance_km"], "radius tolerance"),
            _positive(data["speed_tolerance_km_s"], "speed tolerance"),
        ]
    )
    budget = _parse_int(data["max_evaluations"], "max_evaluations")
    if not 1 <= budget <= 1000:
        raise ValueError("Specify 1 to 1000 solver iterations")
    groups, initial, lower, upper = [], [], [], []
    used = set()
    for variable in data["elevation_variables"]:
        _fields(variable, "rows lower_deg upper_deg", "elevation variable")
        rows = [_parse_int(i, "program row") for i in variable["rows"]]
        lo, hi = (_parse_float(variable[k], k) for k in ("lower_deg", "upper_deg"))
        if (
            not rows
            or len(set(rows)) != len(rows)
            or used.intersection(rows)
            or min(rows) < 0
            or max(rows) >= len(problem.program)
            or not -90 <= lo < hi <= 90
        ):
            raise ValueError("Supply distinct pitch program rows and ordered elevation bounds")
        angles = problem.program[rows, 1]
        if not np.all(angles == angles[0]) or not lo <= angles[0] <= hi:
            raise ValueError("Grouped elevation rows require the same in-bounds initial angle")
        groups.append(rows)
        used.update(rows)
        initial.append(angles[0])
        lower.append(lo)
        upper.append(hi)
    if len(groups) != 2:
        raise ValueError("Select two independent elevation variables for the two orbit conditions")

    def evaluate(angles):
        program = problem.program.copy()
        for rows, angle in zip(groups, angles):
            program[rows, 1] = angle
        result = problem._fly(program)
        return result, (orbit_conditions(result["state_km_km_s"]) - target) / tolerance

    solution = least_squares(lambda x: evaluate(x)[1], initial, bounds=(lower, upper), max_nfev=budget, diff_step=1e-4)
    result, residual = evaluate(solution.x)
    passed = result["energy_target_met"] and np.max(np.abs(residual)) <= 1
    summary = {
        "converged": bool(passed),
        "periapsis_error_km": float(residual[0] * tolerance[0]),
        "radial_speed_error_km_s": float(residual[1] * tolerance[1]),
        "cutoff_reason": result["reason"],
    }
    if passed:
        # Freeze the design as an ordinary forward problem with pinned resources.
        _, ascent = read_json(problem.path, problem.receipt.sha256)
        for key, receipt in (
            ("rotation", problem.flight.rotation.receipt),
            ("atmosphere", problem.flight.atmosphere.receipt),
        ):
            ascent[key].update(data_path=receipt.path, sha256=receipt.sha256)
        for rows, angle in zip(groups, solution.x):
            for row in rows:
                ascent["program"][row][1] = float(angle)
        publish_json(output, ascent)
    return summary


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    summary = fit_insertion(args.design, args.output)
    print(json.dumps(summary))
    return 0 if summary["converged"] else 2
