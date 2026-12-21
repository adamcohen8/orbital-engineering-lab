"""Generate an open one-day tracking exercise. Keep the evaluator key separate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sim.estimation.tracking_events import SCHEMA as CONTROL
from sim.estimation.tracking_events import CommandSchedule
from sim.orbint.delivery import delivery_packet
from sim.pro_tracking_od.continuous import SCHEMA, dynamics_from_scenario, validate_problem

HOUR = 3600
CADENCE = 600
CASES = ("passive", "trims", "density", "combined")


def _epochs(duration, irregular):
    if not irregular:
        return set(range(0, duration + 1, CADENCE))
    # A clock independent of the truth schedule, with one missing pass.
    times = {0, duration}
    t = 0
    rng = np.random.default_rng(148)
    while t < duration:
        t += int(rng.choice([300, 450, 600, 750, 900]))
        if t < duration and not 42120 < t < 44160:
            times.add(t)
    return times


def generate(
    case,
    *,
    seed=170,
    trim_m_s=0.12,
    trim_offset_s=0,
    trim_epochs_s=None,
    density_factor=14.0,
    irregular=False,
    common_seed=None,
    shared_fraction=0.0,
):
    """Return observations, delivery times and an evaluator-only record."""
    if case not in CASES:
        raise ValueError("Unknown synthetic history")
    if type(trim_offset_s) is not int or trim_offset_s not in range(0, CADENCE, 30):
        raise ValueError("Use a trim offset from 0 to 570 seconds in 30-second increments")
    if trim_offset_s and case not in ("trims", "combined"):
        raise ValueError("A trim offset requires a case with trims")
    if not np.isfinite(trim_m_s) or not 0 < trim_m_s <= 0.12:
        raise ValueError("Choose a trim magnitude in (0, 0.12] m/s")
    if not np.isfinite(density_factor) or not 1 < density_factor <= 14:
        raise ValueError("Choose a density factor in (1, 14]")
    if not 0 <= shared_fraction <= 1 or (common_seed is None) != (shared_fraction == 0) or common_seed == seed:
        raise ValueError("Use a distinct common seed for a shared variance fraction in (0, 1]")
    common = np.random.default_rng(common_seed) if common_seed is not None else None
    scene = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/automation_smoke.yaml").read_text())
    target = scene["objects"]["target"]
    scene["objects"] = {"target": target}
    x = np.array([6800.0, 0.0, 0.0, 0.0, 7.62, 0.7])
    prior = [6800.005, -0.003, 0.004, 0.00001, 7.62, 0.7]
    target["initial_state"] = dict(position_eci_km=prior[:3], velocity_eci_km_s=prior[3:])
    target["specs"].update(mass_kg=300.0, drag_area_m2=20.0, cd=2.2)
    duration = 24 * HOUR
    sim = scene["simulator"]
    sim.update(duration_s=duration, initial_jd_utc=2459580.5)
    sim["dynamics"]["attitude"]["enabled"] = False
    sim["dynamics"]["orbit"].update(numeric_backend="python", drag=True, drag_frame_model="simple")
    sim["environment"] = dict(density_kg_m3=1e-12, drag_frame_model="simple")
    step = 30.0
    model = dynamics_from_scenario(scene, "target", step_s=step)
    ctx, env = model.force_inputs(x)
    elevated = case in ("density", "combined")
    burns = [hour * HOUR + trim_offset_s for hour in (4, 12, 20)] if case in ("trims", "combined") else []
    if trim_epochs_s is not None:
        if (
            not burns
            or trim_offset_s
            or not isinstance(trim_epochs_s, list)
            or not 1 <= len(trim_epochs_s) <= 128
            or any(type(t) is not int or not 0 < t <= duration or t % int(step) for t in trim_epochs_s)
            or trim_epochs_s != sorted(set(trim_epochs_s))
        ):
            raise ValueError("Use ordered unique 30-second trim epochs within a trim case and no offset")
        burns = trim_epochs_s
    rng = np.random.default_rng(seed)
    sigma = np.array([0.001] * 3 + [0.000002] * 3)
    cov = np.diag(sigma**2).tolist()
    rows = []
    arrivals = {}
    key = dict(
        seed=seed,
        initial_state=x.tolist(),
        commands=[],
        elevated_density_kg_m3=density_factor * 1e-12 if elevated else None,
        density_intervals_s=[[7 * HOUR, 9 * HOUR]] if elevated else [],
    )
    if common is not None:
        key.update(common_seed=common_seed, shared_fraction=shared_fraction)
    epochs = _epochs(duration, irregular)
    # Advance on the same force grid even for unsampled commands and density boundaries.
    for t in range(0, duration + 1, int(step)):
        if t:
            high = elevated and 7 * HOUR <= t - step < 9 * HOUR
            inputs = dict(env, density_kg_m3=key["elevated_density_kg_m3"] if high else env["density_kg_m3"])
            x = model.propagator.propagate(x.copy(), step, t - step, np.zeros(3), inputs, ctx)
        if t in burns:
            change = (trim_m_s / 1000) * x[3:] / np.linalg.norm(x[3:])
            cmd = dict(id=f"trim-{t}", time_s=t, delta_v_eci_km_s=change.tolist())
            CommandSchedule(dict(schema=CONTROL, commands=[cmd]), ()).jump(x, t, 1)
            key["commands"].append(cmd)
        if t not in epochs:
            continue
        noise = rng.normal(size=6)
        if common is not None:
            noise = np.sqrt(shared_fraction) * common.normal(size=6) + np.sqrt(1 - shared_fraction) * noise
        mid = f"pv-{t}"
        rows.append(
            dict(
                kind="pv",
                measurement_id=mid,
                time_s=float(t),
                vector=(x + noise * sigma).tolist(),
                covariance=cov,
            )
        )
        arrivals[mid] = 14 * HOUR if 12 * HOUR <= t < 12 * HOUR + 3 * CADENCE else t
    problem = dict(
        schema=SCHEMA,
        scenario=scene,
        object_id="target",
        initial_state=prior,
        initial_covariance=np.diag(np.square([0.05] * 3 + [0.0005] * 3)).tolist(),
        parameters=[],
        measurements=rows,
        epoch_jd_utc=sim["initial_jd_utc"],
        inertial_frame="EME2000",
        independent_measurements=True,
        step_s=step,
        acceleration_spectral_density=[0.0] * 3,
        maneuver_control=dict(schema=CONTROL, commands=[]),
        analysis_mode="continuous",
        fit_through_s=duration,
        closed_through_s=duration,
    )
    validate_problem(problem)
    return problem, arrivals, key


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--seed", type=int, default=170)
    parser.add_argument("--trim-m-s", type=float, default=0.12)
    parser.add_argument(
        "--trim-offset-s", type=int, default=0, help="Delay each synthetic trim by a multiple of 30 s below 600 s"
    )
    parser.add_argument("--trim-epochs-s", type=int, nargs="+", help="Evaluator-only synthetic trim times in seconds")
    parser.add_argument("--density-factor", type=float, default=14.0)
    parser.add_argument("--irregular", action="store_true")
    parser.add_argument("--common-seed", type=int)
    parser.add_argument(
        "--shared-fraction", type=float, default=0.0, help="Fraction of measurement variance shared across products"
    )
    parser.add_argument("--key", type=Path, help="Optional separate evaluator truth file")
    args = parser.parse_args(argv)
    try:
        problem, arrivals, key = generate(
            args.case,
            seed=args.seed,
            trim_m_s=args.trim_m_s,
            trim_offset_s=args.trim_offset_s,
            trim_epochs_s=args.trim_epochs_s,
            density_factor=args.density_factor,
            irregular=args.irregular,
            common_seed=args.common_seed,
            shared_fraction=args.shared_fraction,
        )
    except ValueError as exc:
        parser.error(str(exc))
    archive = delivery_packet(problem, available_s=arrivals, model_available_s=0, independent_epochs=True)
    with args.archive.open("x", encoding="utf-8") as stream:
        json.dump(archive, stream, allow_nan=False, indent=2)
    if args.key:
        with args.key.open("x", encoding="utf-8") as stream:
            json.dump(dict(key, archive_sha256=archive["sha256"]), stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
