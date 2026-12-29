"""Enumerate elliptic two-body Lambert solutions at a fixed positive revolution count."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from sim.dynamics.orbit.environment import EARTH_MU_KM3_S2
from sim.dynamics.orbit.lambert import LambertSolution, _validated_endpoint, _validated_tolerance
from sim.numeric_backend import normalize_numeric_backend


@dataclass(frozen=True)
class MultiRevolutionLambertBranch(LambertSolution):
    branch: str
    phase_rad: float


@dataclass(frozen=True)
class MultiRevolutionLambertResult:
    minimum_time_s: float
    branches: tuple[MultiRevolutionLambertBranch, ...]


def solve_multi_revolution_lambert(
    r1_km: np.ndarray,
    r2_km: np.ndarray,
    time_of_flight_s: float,
    *,
    revolutions: int,
    mu_km3_s2: float = EARTH_MU_KM3_S2,
    short_way: bool = True,
    tolerance_s: float = 1.0e-7,
    backend: str = "rust",
) -> MultiRevolutionLambertResult:
    """Return all branches at the given geometry, orientation and revolution count.

    Phase is the elliptic eccentric-anomaly increment modulo 2π. Branches are
    ordered by phase. Times within tolerance_s of the minimum yield one
    tangent branch. Collinear endpoints require a separate plane convention.
    """
    if isinstance(revolutions, bool) or not isinstance(revolutions, Integral) or revolutions < 1:
        raise ValueError("Multi-revolution Lambert requires a positive integer revolution count.")
    if not isinstance(short_way, (bool, np.bool_)):
        raise ValueError("short_way must be a boolean.")
    tof = float(time_of_flight_s)
    mu = float(mu_km3_s2)
    tolerance = _validated_tolerance(tolerance_s)
    if not math.isfinite(tof) or not math.isfinite(mu) or min(tof, mu) <= 0:
        raise ValueError("Lambert flight time and gravitational parameter must be finite and positive.")
    r1 = _validated_endpoint(r1_km, "r1_km")
    r2 = _validated_endpoint(r2_km, "r2_km")
    selected_backend = normalize_numeric_backend(
        backend, error_message="Lambert backend must be python or rust."
    )
    if selected_backend == "rust":
        from sim import rust_lambert_backend

        minimum_time, rows = rust_lambert_backend.lambert_multi_revolution(
            r1,
            r2,
            tof,
            revolutions=int(revolutions),
            mu_km3_s2=mu,
            short_way=bool(short_way),
            tolerance_s=tolerance,
        )
        labels = {0: "minimum", 1: "lower_phase", 2: "higher_phase"}
        branches = []
        for label, values in rows:
            if values.shape != (9,) or label not in labels:
                raise ValueError("Rust Lambert returned an invalid multirevolution branch")
            branches.append(
                MultiRevolutionLambertBranch(
                    v1_km_s=values[:3].copy(),
                    v2_km_s=values[3:6].copy(),
                    time_of_flight_s=tof,
                    short_way=bool(short_way),
                    revolutions=int(revolutions),
                    converged=True,
                    iterations=int(values[8]),
                    residual_s=float(values[7]),
                    branch=labels[label],
                    phase_rad=float(values[6]),
                )
            )
        return MultiRevolutionLambertResult(float(minimum_time), tuple(branches))
    n1, n2 = float(np.linalg.norm(r1)), float(np.linalg.norm(r2))
    u1, u2 = r1 / n1, r2 / n2
    normal = np.cross(u1, u2)
    sine = float(np.linalg.norm(normal))
    if sine <= 1.0e-14:
        raise ValueError("Multi-revolution Lambert requires noncollinear endpoints.")
    angle = math.atan2(sine, float(np.dot(u1, u2)))
    # Resolve the unit bisector in the transfer plane. Adding nearly
    # antipodal unit vectors directly would discard its radial component.
    tangent = np.cross(normal, u1)
    tangent /= np.linalg.norm(tangent)
    root1, root2 = math.sqrt(n1), math.sqrt(n2)
    delta_root = (n2 - n1) / (root1 + root2)
    geometric_mean = root1 * root2
    sign = 1.0 if short_way else -1.0
    half_cos = math.cos(angle / 2)
    quarter_sin_sq = math.sin(angle / 4) ** 2
    k = 2.0 * geometric_mean * half_cos
    y_floor = delta_root**2 + 4 * geometric_mean * quarter_sin_sq
    a = sign * k / math.sqrt(2.0)
    sqrt_mu = math.sqrt(mu)
    turns = math.tau * int(revolutions)

    def evaluate(distance, upper=False):
        # Solve from the adjacent pole. Rounding a phase near 2π before
        # evaluating sin(phase/2) would lose the gap needed for flight time.
        half_sin = math.sin(distance / 2)
        phase_cos = (-1 if upper else 1) * math.cos(distance / 2)
        offset = (math.sin(distance / 4) if short_way != upper else math.cos(distance / 4)) ** 2
        y = y_floor + 2 * k * offset
        root_y = math.sqrt(y)
        scale = root_y / (math.sqrt(2.0) * half_sin)
        increment = distance - math.sin(distance)
        d = turns + math.tau - increment if upper else turns + increment
        time = (scale**3 * d + a * root_y) / sqrt_mu
        dy = sign * k * half_sin / 2
        # Sign of dT/dphase after removal of its positive scale factor.
        slope = 2 * half_sin**2 + 1.5 * d * (dy / y - phase_cos / half_sin) + a * dy / (2 * root_y * scale**3)
        return time, slope, y, offset

    # On each positive-revolution interval time diverges at both ends and
    # has a single minimum. Bracket it before searching either monotone side.
    lo, hi = 0.0, math.tau
    for _ in range(64):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if evaluate(mid)[1] < 0:
            lo = mid
        else:
            hi = mid
    minimum_phase = (lo + hi) / 2
    minimum_time = evaluate(minimum_phase)[0]

    def branch(distance, label, iterations, upper=False):
        actual, _, y, offset = evaluate(distance, upper)
        # Resolve the bisector in each local frame before scaling. The
        # difference of half-angle cosines equals 2*(offset-quarter_sin_sq)
        # even when both cosines would round to one.
        speed = sign * math.sqrt(2.0 * mu / y)
        delta_cos = 2 * (offset - quarter_sin_sq)
        radial1 = speed * (delta_root / root1 * half_cos + delta_cos)
        radial2 = speed * (delta_root / root2 * half_cos - delta_cos)
        transverse = speed * math.sin(angle / 2)
        tangent2 = math.cos(angle) * tangent - sine * u1
        return MultiRevolutionLambertBranch(
            v1_km_s=radial1 * u1 + transverse * (root2 / root1) * tangent,
            v2_km_s=radial2 * u2 + transverse * (root1 / root2) * tangent2,
            time_of_flight_s=tof,
            short_way=short_way,
            revolutions=int(revolutions),
            converged=True,
            iterations=iterations,
            residual_s=actual - tof,
            branch=label,
            phase_rad=math.tau - distance if upper else distance,
        )

    if abs(minimum_time - tof) <= tolerance:
        branches = (branch(minimum_phase, "minimum", 0),)
    elif tof < minimum_time:
        branches = ()
    else:

        def root(right, upper, label):
            left = 0.0
            for iteration in range(1, 129):
                distance = (left + right) / 2
                if distance in (left, right):
                    break
                error = evaluate(distance, upper)[0] - tof
                if abs(error) <= tolerance:
                    return branch(distance, label, iteration, upper)
                if error > 0:
                    left = distance
                else:
                    right = distance
            raise ValueError("Lambert time tolerance is below the attainable precision on this branch.")

        branches = (root(minimum_phase, False, "lower_phase"), root(math.tau - minimum_phase, True, "higher_phase"))
    return MultiRevolutionLambertResult(minimum_time_s=minimum_time, branches=branches)
