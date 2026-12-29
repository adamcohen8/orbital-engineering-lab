"""Resolve the high-thrust reversal on three finer grids with fresh recovery seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sim.analysis.study_lifecycle import _semantic_sha256
from sim.execution.confidence_campaign import file_digest
from sim.execution.confidence_phases import Phase, phase
from sim.review import ReviewWorkspace

from . import launch_resolution as flight
from . import launch_window as window
from . import mission_cases as cases

DELAY = 10.5
STEPS = (1 / 32, 1 / 64, 1 / 128)


class FineLaunch(Phase):
    """Allow the indexed stage search to reach burnout in a 76,801-sample review."""

    def rows(self, sql):
        with ReviewWorkspace.open(self.directory) as ws:
            return ws.query(sql, max_rows=10000, max_vm_steps=1_500_000).rows


def design():
    # Pair each sensor stream across launch grids. Do not count the repeats as fresh seeds.
    return [
        dict(thrust_ppm=i * 62.5, sensor_seed=73101 + i - 25, launch_step_s=dt) for i in range(25, 32) for dt in STEPS
    ]


def compare(group):
    if [r["launch_step_s"] for r in group] != list(STEPS) or len(
        {(r["sensor_seed"], r["thrust_ppm"]) for r in group}
    ) != 1:
        raise ValueError("Expected one matched thrust and seed across all launch steps")
    values = [dict(**r["metrics"], separation_s=r["separation_s"]) for r in group]
    deltas = [{k: abs(a[k] - b[k]) for k in window.TOLERANCES} for a, b in zip(values, values[1:])]
    statuses = [r["status"] for r in group]
    stable = (
        len(set(statuses)) == 1
        and statuses[0] in ("passed", "violated")
        and all(d[k] <= tol for d in deltas for k, tol in window.TOLERANCES.items())
    )
    return dict(thrust_ppm=group[0]["thrust_ppm"], statuses=statuses, changes=deltas, stable=stable)


def study(root, *, run, workers):
    root = Path(root).resolve()
    if run:
        root.mkdir(parents=True, exist_ok=False)
    plan = dict(
        base=window.protocol(),
        study_sha256=file_digest(Path(__file__)),
        delay_s=DELAY,
        recovery_step_s=1.0,
        trials=design(),
    )
    window.retain(root / "plan.json", plan, run)

    def execute(item):
        index, spec = item
        directory = root / str(index)
        scale = (1_000_000 + spec["thrust_ppm"]) / 1_000_000
        cfg = flight.launch(scale, spec["launch_step_s"], window.PERIOD, delay_s=DELAY)
        raw = phase(directory / "launch", cfg, run=run)
        producer = FineLaunch(raw.directory, raw.config, raw.receipt)
        updates = flight.verify_attitude_updates(producer, window.PERIOD, delay_s=DELAY)
        evidence = cases.recover(
            producer,
            directory / "recovery",
            window.LIMITS[0],
            spec["sensor_seed"],
            run=run,
            orbit_step=plan["recovery_step_s"],
        )
        return dict(**spec, scale=scale, **flight.assessment(producer, evidence, updates))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(execute, enumerate(plan["trials"])))
    checks = [compare(rows[i : i + len(STEPS)]) for i in range(0, len(rows), len(STEPS))]
    if window.protocol() != plan["base"] or file_digest(Path(__file__)) != plan["study_sha256"]:
        raise ValueError("Study source changed during execution")
    result = dict(plan_sha256=_semantic_sha256(plan), rows=rows, checks=checks)
    window.retain(root / "results.json", result, run)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    result = study(args.root, run=args.action == "run", workers=args.workers)
    print([(c["thrust_ppm"], c["statuses"], c["stable"]) for c in result["checks"]], _semantic_sha256(result))
