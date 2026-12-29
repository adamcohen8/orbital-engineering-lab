"""Plan the launch time from separation geometry and test a fixed recovery design."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from oel_rust_orbit import oel_rust_orbit

from sim.analysis.confidence_evidence import read_object
from sim.analysis.study_lifecycle import _canonical_bytes, _semantic_sha256
from sim.execution.confidence_campaign import file_digest
from sim.execution.confidence_phases import phase

from . import launch_guidance, mission_audit
from . import launch_resolution as flight
from . import mission_cases as cases
from .mission import LIMITS, SEED, source

PERIOD = 2.0
STEP = 0.0625
DELAYS = [i / 8 for i in range(68, 101)]
THRUST_PPM = list(range(-12000, 12001, 1000))
# Adjacent-resolution differences, separate from the five mission gates.
TOLERANCES = dict(separation_s=0.25, range_km=0.3, speed_m_s=0.15, fuel_used_kg=0.1)
TOLERANCES[flight.PERIGEE] = 1.0
CLOCKS = [(0.125, 1.0), (STEP, 1.0), (STEP / 2, 1.0), (STEP / 2, 0.5), (STEP / 2, 0.25)]


def protocol():
    files = [Path(__file__), *(Path(m.__file__) for m in (flight, launch_guidance, mission_audit, oel_rust_orbit))]
    return dict(
        source=source("boundary"),
        implementation={p.name: file_digest(p) for p in files},
        epoch_jd_utc=cases.EPOCH,
        reference=flight.reference(),
        requirements=flight.requirements(),
        guidance_period_s=PERIOD,
        acceleration_m_s2=LIMITS[0],
        sensor_seed=SEED,
        objective="Minimize absolute along-track error to the -2 km waypoint at separation, earliest tie.",
        delay_s=DELAYS,
        thrust_ppm=THRUST_PPM,
        clocks_s=[list(c) for c in CLOCKS],
        difference_limits=TOLERANCES,
        confirmation="Fixed schedule, unseen offsets and new seeds. No fitting after discovery.",
    )


def choose_delay(rows):
    """Use only nominal OEL separation predictions. Never optimize on recovery truth."""

    def objective(row):
        error = row["diagnostics"]["delivery_error_ric_km"]
        if error is None:
            raise ValueError("Missing separation prediction")
        return abs(error[1]), row["delay_s"]

    return min(rows, key=objective)["delay_s"]


def edges(rows, axis, center):
    """Return the nearest tested pass/fail pair on either side, even with other pass islands."""
    by_value = {r[axis]: r["status"] for r in rows}
    if len(by_value) != len(rows) or by_value.get(center) != "passed":
        raise ValueError("Need distinct axis samples and a passing design point")
    if set(by_value.values()) - {"passed", "violated"}:
        raise ValueError("Unresolved axis sample")
    pairs = []
    for sign in (-1, 1):
        inside = center
        for x in sorted(by_value, reverse=sign < 0):
            if sign * (x - center) <= 0:
                continue
            if by_value[x] == "violated":
                pairs.append([inside, x])
                break
            inside = x
        else:
            raise ValueError(f"No observed failure on side {sign} of {axis}")
    return pairs


def differences(rows):
    """Change one propagation clock at a time with guidance and measurement clocks fixed."""
    if [(r["launch_step_s"], r["recovery_step_s"]) for r in rows] != CLOCKS:
        raise ValueError("Incomplete refinement")
    values = [dict(**r["metrics"], separation_s=r["separation_s"]) for r in rows]
    changes = [{k: abs(a[k] - b[k]) for k in TOLERANCES} for a, b in zip(values, values[1:])]
    stable = len({r["status"] for r in rows}) == 1 and all(
        d[k] <= limit for d in changes for k, limit in TOLERANCES.items()
    )
    return dict(status=[r["status"] for r in rows], changes=changes, stable=stable)


def trial(delay, ppm=0, step=STEP, seed=SEED):
    steps = [1.0, 0.5, 0.25] if step == STEP / 2 else [1.0]
    return dict(delay_s=delay, thrust_ppm=ppm, launch_step_s=step, sensor_seed=seed, recovery_steps_s=steps)


def evaluate(root, spec, *, run):
    delay, step = spec["delay_s"], spec["launch_step_s"]
    scale = (1_000_000 + spec["thrust_ppm"]) / 1_000_000
    cfg = flight.launch(scale, step, PERIOD, delay_s=delay)
    producer = phase(root / "launch", cfg, run=run)
    changes = flight.verify_attitude_updates(producer, PERIOD, delay_s=delay)
    rows = []
    for substep in spec["recovery_steps_s"]:
        evidence = cases.recover(
            producer, root / f"recovery-{substep}", LIMITS[0], spec["sensor_seed"], run=run, orbit_step=substep
        )
        row = flight.assessment(producer, evidence, changes)
        if row["status"] not in ("passed", "violated") or any(v is None for v in row["metrics"].values()):
            raise ValueError(f"Incomplete flight at {root}")
        rows.append(dict(**spec, scale=scale, recovery_step_s=substep, **row))
    return rows


def retain(path, value, run):
    if run:
        with path.open("xb") as out:
            out.write(_canonical_bytes(value))
    if _semantic_sha256(read_object(path)) != _semantic_sha256(value):
        raise ValueError(f"Evidence mismatch at {path}")


def batch(root, name, specs, *, run, workers, parent):
    directory = root / name
    if run:
        directory.mkdir()
    plan = dict(parent_sha256=parent, trials=specs)
    retain(directory / "plan.json", plan, run)

    def execute(item):
        i, spec = item
        return evaluate(directory / str(i), spec, run=run)

    # Separate producer directories. Recoveries sharing one launch run serially.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [r for group in pool.map(execute, enumerate(specs)) for r in group]
    result = dict(plan_sha256=_semantic_sha256(plan), rows=rows)
    retain(directory / "results.json", result, run)
    print(name, len(specs), "launches,", len(rows), "assessments", flush=True)
    return rows, _semantic_sha256(result)


def confirmation(delay, brackets):
    """Fresh sensor streams, joint interior challenges and independent edge predictions."""
    tests = []
    for offset, ppm in [(0, 0), (-0.0625, 0), (0.0625, 0), (0, -187.5), (0, 187.5)]:
        tests.append((delay + offset, ppm, "passed", "interior"))
    for offset in (-0.0625, 0.0625, -0.1875, 0.1875):
        for ppm in (-312.5, 312.5):
            tests.append((delay + offset, ppm, "passed", "interior"))
    for axis, pairs in brackets.items():
        for sign, (inside, outside) in zip((-1, 1), pairs, strict=True):
            half = abs(outside - inside) / 2
            for value, expected in [(inside - sign * half, "passed"), (outside + sign * half, "violated")]:
                point = (value, 0) if axis == "delay_s" else (delay, value)
                tests.append((*point, expected, axis))
    return [
        dict(**trial(d, p, seed=71101 + i), expected=status, check=group)
        for i, (d, p, status, group) in enumerate(tests)
    ]


def study(root, *, run, workers):
    root = Path(root).resolve()
    if run:
        root.mkdir(parents=True, exist_ok=False)
    plan = protocol()
    retain(root / "plan.json", plan, run)
    parent = _semantic_sha256(plan)
    stages = {}

    def collect(name, specs):
        nonlocal parent
        rows, parent = batch(root, name, specs, run=run, workers=workers, parent=parent)
        stages[name] = parent
        return rows

    control, *timing = collect("timing", [trial(d) for d in [0.0, *DELAYS]])
    delay = choose_delay(timing)
    nominal = next(r for r in timing if r["delay_s"] == delay)
    window = edges(timing, "delay_s", delay)
    coarse = [nominal, *collect("thrust", [trial(delay, p) for p in THRUST_PPM if p])]
    offsets = [a + (b - a) * i // 8 for a, b in edges(coarse, "thrust_ppm", 0) for i in range(1, 8)]
    thrust = [*coarse, *collect("subdivide", [trial(delay, p) for p in offsets])]
    brackets = dict(delay_s=window, thrust_ppm=edges(thrust, "thrust_ppm", 0))
    witnesses = {(delay, 0): nominal}
    for axis, rows in [("delay_s", timing), ("thrust_ppm", thrust)]:
        ordered = sorted(rows, key=lambda r: r[axis])
        grid = [r[axis] for r in ordered]
        for sign, (a, b) in zip((-1, 1), brackets[axis], strict=True):
            # Retain one additional witness on each side in case a near-limit result flips.
            for index in (grid.index(a) - sign, grid.index(a), grid.index(b), grid.index(b) + sign):
                if 0 <= index < len(grid):
                    row = ordered[index]
                    witnesses[row["delay_s"], row["thrust_ppm"]] = row
    specs = [trial(d, p, dt) for d, p in witnesses for dt in (STEP * 2, STEP / 2)]
    refined = collect("refinement", specs)
    checks = []
    for (d, p), row in witnesses.items():
        group = [r for r in refined if (r["delay_s"], r["thrust_ppm"]) == (d, p)]
        checks.append(dict(delay_s=d, thrust_ppm=p, **differences([group[0], row, *group[1:]])))
    held = collect("confirmation", confirmation(delay, brackets))
    if protocol() != plan:
        raise ValueError("Study source changed during execution")
    result = dict(
        stages=stages,
        immediate=control["status"],
        selected_delay_s=delay,
        predicted_error_ric_km=nominal["diagnostics"]["delivery_error_ric_km"],
        brackets=brackets,
        refinement=checks,
        mismatches=[r["sensor_seed"] for r in held if r["status"] != r["expected"]],
    )
    retain(root / "results.json", result, run)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result = study(args.root, run=args.action == "run", workers=args.workers)
    print(result["selected_delay_s"], result["brackets"], result["mismatches"], _semantic_sha256(result))
